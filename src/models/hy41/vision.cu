#include <algorithm>
#include <cmath>
#include <math_constants.h>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/add_rmsnorm.hpp"
#include "kernels/gemm.hpp"
#include "kernels/pdl.cuh"
#include "kernels/qwen_vision.hpp"
#include "models/hy41/vision.hpp"

namespace dgpp::hy41 {
namespace {
constexpr int dim = 1152, heads = 16, hd = dim / heads, ff = 4304;
constexpr int patch = kHy41Patch, pixels = 3 * patch * patch, edge = 2048 / patch;
constexpr int language = 3072, merged = 4 * dim;
constexpr int max_patches = 4 * kHy41MaxCells;
constexpr int flat = max_patches * dim, scores_per_head = max_patches * 128;
constexpr float eps = 1e-5f;
// During attention we need the residual, head-major Q/K/V, token-major
// output and a BF16 tile of probabilities. The same two 3*flat buffers
// hold the interleaved QKV, the wider MLP, and the cached image in turn.
static_assert(2 * flat >= scores_per_head * heads);
static_assert(4 * dim >= ff && dim >= pixels && merged >= language);
static_assert(max_patches >= hd && max_patches == edge * edge);

__global__ void patchify(const uint8_t* rgb, B* patches, int cols) {
  dgpp_pdl_wait();
  const int i = threadIdx.x;
  const int y = blockIdx.x / cols * patch + i / patch;
  const int x = blockIdx.x % cols * patch + i % patch;
  const auto* p = rgb + (y * cols * patch + x) * 3;
#pragma unroll
  for (int c = 0; c < 3; ++c)
    patches[blockIdx.x * pixels + c * patch * patch + i] =
        float_to_bf16_bits(p[c] * (2.f / 255.f) - 1.f);
}

// The scale in interpolate is specified explicitly as (side + 0.1) / 128.
// Skip the reserved CLS row and round the interpolation before the residual.
__global__ void add_position(B* x, const B* table, int cols, float sy, float sx) {
  dgpp_pdl_wait();
  const int i = blockIdx.x;
  const float y = fmaxf(0.f, (i / cols + 0.5f) * sy - 0.5f);
  const float u = fmaxf(0.f, (i % cols + 0.5f) * sx - 0.5f);
  const int y0 = int(y), x0 = int(u);
  const float dy = y - y0, dx = u - x0;
  const auto* a = table + (1 + y0 * edge + x0) * dim;
  const auto* b = a + (x0 + 1 < edge ? dim : 0);
  const int step = y0 + 1 < edge ? dim * edge : 0;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float top = (1.f - dx) * bf16_bits_to_float(a[j]) + dx * bf16_bits_to_float(b[j]);
    const float bot =
        (1.f - dx) * bf16_bits_to_float(a[j + step]) + dx * bf16_bits_to_float(b[j + step]);
    const B pos = float_to_bf16_bits((1.f - dy) * top + dy * bot);
    auto& v = x[i * dim + j];
    v = float_to_bf16_bits(bf16_bits_to_float(v) + bf16_bits_to_float(pos));
  }
}

// [n,3,heads,hd] -> [3,heads,n,hd]. The tower has no rotary embedding.
__global__ void split_qkv(const uint4* qkv, uint4* out, int n) {
  dgpp_pdl_wait();
  constexpr int row = 3 * dim / 8;
  const int i = blockIdx.x;
  for (int c = threadIdx.x; c < row; c += blockDim.x) {
    const int h = c / (hd / 8);
    out[(h * n + i) * (hd / 8) + c % (hd / 8)] = qkv[i * row + c];
  }
}

// Convert P@V to BF16 directly in the next projection's token order.
__global__ void store_tile(const float* tile, B* out, int rows) {
  dgpp_pdl_wait();
  const int i = blockIdx.x;
  for (int c = threadIdx.x; c < dim; c += blockDim.x)
    out[i * dim + c] = float_to_bf16_bits(tile[(c / hd * rows + i) * hd + c % hd]);
}

// Keep the bias out of Lt's plan selection at medium sizes. Round to
// BF16 between the bias and residual additions just as in the two calls.
__global__ void add_mlp(B* residual, const float* projected, const B* bias) {
  dgpp_pdl_wait();
  const int i = blockIdx.x;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const B delta = float_to_bf16_bits(projected[i * dim + c] + bf16_bits_to_float(bias[c]));
    B& value = residual[i * dim + c];
    value = float_to_bf16_bits(bf16_bits_to_float(value) + bf16_bits_to_float(delta));
  }
}

// Four warps, each with one complete score row in registers. The reduction
// and BF16 normalization order match qwen_vision_softmax's warp path.
template <int Items>
__global__ void softmax_rows(const float* scores, B* probs, int n) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x;
  const int base = (blockIdx.x * 4 + threadIdx.y) * n + lane;
  float values[Items];
  float largest = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const auto x = lane + 32 * i < n ? __fmul_rn(scores[base + 32 * i], 1.f / sqrtf(float(hd)))
                                     : -CUDART_INF_F;
    values[i] = x;
    largest = fmaxf(largest, x);
  }
  for (int s = 16; s; s >>= 1) largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, s));
  float sum = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    values[i] = expf(values[i] - largest);
    sum += values[i];
  }
  for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
#pragma unroll
  for (int i = 0; i < Items; ++i)
    if (lane + 32 * i < n) probs[base + 32 * i] = float_to_bf16_bits(values[i] / sum);
}

// The stride-2 Conv2d consumes channel-major groups of 2x2 patches.
__global__ void gather_cells(const B* patches, ushort4* out, int cols) {
  dgpp_pdl_wait();
  const int x = blockIdx.x % (cols / 2), y = blockIdx.x / (cols / 2);
  const auto* cell = patches + (2 * y * cols + 2 * x) * dim;
  for (int c = threadIdx.x; c < dim; c += blockDim.x)
    out[blockIdx.x * dim + c] =
        make_ushort4(cell[c], cell[c + dim], cell[c + cols * dim], cell[c + (cols + 1) * dim]);
}

// Broadcast only this fragment, including any learned newline rows. There
// is no intermediate copy of the padded image and no write to text rows.
__global__ void broadcast(const B* cells, const B* newline, B* streams, int cols, int start) {
  dgpp_pdl_wait();
  const int i = start + blockIdx.x;
  const B* row = i % (cols + 1) == cols ? newline : cells + (i - i / (cols + 1)) * language;
  const uint4 value = reinterpret_cast<const uint4*>(row)[threadIdx.x];
#pragma unroll
  for (int branch = 0; branch < 4; ++branch)
    reinterpret_cast<uint4*>(streams + (4 * blockIdx.x + branch) * language)[threadIdx.x] = value;
}

void encode(const ImageInput& im, B* x, B* a, B* b, float* scores, const Weights& w,
            CublasLtGemm& gemm, void* workspace, size_t ws_bytes, cudaStream_t stream) {
  const int cols = im.width / patch, rows = im.height / patch, n = cols * rows;
  const auto linear = [&](const B* src, const std::string& p, B* dst, int m, int width, int k) {
    gemm.matmul_linear_bf16(src, w[p + ".weight"], w[p + ".bias"], dst, m, width, k, workspace,
                            ws_bytes, stream);
  };
  const auto norm = [&](const std::string& p) {
    qwen_vision_layernorm(x, w[p + ".weight"], w[p + ".bias"], a, n, dim, eps, stream);
  };
  DGPP_CUDA_OK(cudaMemcpyAsync(b, im.rgb.data(), im.rgb.size(), cudaMemcpyHostToDevice, stream));
  patchify<<<n, patch * patch, 0, stream>>>(reinterpret_cast<const uint8_t*>(b), a, cols);
  linear(a, "vit.embeddings.patch_embedding", x, n, dim, pixels);
  const auto scale = [](int size) { return size == edge ? 1.f : float(edge / (size + 0.1)); };
  add_position<<<n, 256, 0, stream>>>(x, w["vit.embeddings.position_embedding.weight"], cols,
                                      scale(rows), scale(cols));
  // Through 2,048 patches, 128 queries keep the active scores and
  // probabilities within GB10's 24 MiB L2. At 4,096 even the scores
  // exceed L2. Use larger tiles there to reduce KV rereads.
  const bool medium = n >= 384 && n <= 2048;
  const int tile = n < 4096 ? 128 : scores_per_head / n / 128 * 128;
  B* probs = b + flat;
  for (int i = 0; i < 27; ++i) {
    const std::string layer = "vit.layers." + std::to_string(i) + ".";
    norm(layer + "input_layernorm");
    linear(a, layer + "self_attn.q_proj", b, n, 3 * dim, dim);
    split_qkv<<<n, 256, 0, stream>>>(reinterpret_cast<const uint4*>(b), reinterpret_cast<uint4*>(a),
                                     n);
    const B *q = a, *k = q + n * dim, *v = k + n * dim;
    for (int first = 0; first < n; first += tile) {
      const int t = std::min(n - first, tile);
      gemm.matmul_batched_bf16(q + first * hd, k, scores, t, n, hd, heads, n * hd, n * hd, t * n,
                               workspace, ws_bytes, stream, n);
      if (!medium)
        qwen_vision_softmax(scores, probs, heads * t, n, 1.f / std::sqrt(float(hd)), stream);
      else if (n <= 1024)
        softmax_rows<32><<<heads * t / 4, dim3(32, 4), 0, stream>>>(scores, probs, n);
      else
        softmax_rows<64><<<heads * t / 4, dim3(32, 4), 0, stream>>>(scores, probs, n);
      gemm.matmul_batched_bf16(probs, v, scores, t, hd, n, heads, t * n, n * hd, t * hd, workspace,
                               ws_bytes, stream, n, true);
      store_tile<<<t, 256, 0, stream>>>(scores, b + first * dim, t);
    }
    linear(b, layer + "self_attn.o_proj", a, n, dim, dim);
    qwen_vision_residual_add(x, a, n * dim, stream);
    norm(layer + "post_attention_layernorm");
    B* hidden = a + 2 * flat;
    linear(a, layer + "mlp.dense_h_to_4h", hidden, n, ff, dim);
    qwen_vision_gelu_exact(hidden, n * ff, stream);
    if (medium && n < 2048) {
      auto* projected = reinterpret_cast<float*>(a);
      gemm.matmul_batched_bf16(hidden, w[layer + "mlp.dense_4h_to_h.weight"], projected, n, dim, ff,
                               1, n * ff, dim * ff, n * dim, workspace, ws_bytes, stream);
      add_mlp<<<n, 256, 0, stream>>>(x, projected, w[layer + "mlp.dense_4h_to_h.bias"]);
    } else {
      linear(hidden, layer + "mlp.dense_4h_to_h", a, n, dim, ff);
      qwen_vision_residual_add(x, a, n * dim, stream);
    }
  }
  add_rmsnorm_bf16(x, nullptr, w["vit.perceive.norm.weight"], a, n, dim, eps, stream);
  const int cells = n / 4;
  gather_cells<<<cells, 256, 0, stream>>>(a, reinterpret_cast<ushort4*>(b), cols);
  linear(b, "vit.perceive.proj.0", a, cells, merged, merged);
  qwen_vision_gelu_exact(a, cells * merged, stream);
  linear(a, "vit.perceive.proj.2", b, cells, language, merged);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace

size_t Vision::scratch_bytes() {
  return 7 * flat * sizeof(B) + scores_per_head * heads * sizeof(float);
}

Vision::Vision() : scratch_(allocate(scratch_bytes())) {}

void Vision::apply(const std::vector<ImageInput>& images, int64_t first, int rows, B* streams,
                   const Weights& globals, CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes,
                   cudaStream_t stream) {
  B* x = reinterpret_cast<B*>(scratch_.get());
  B *a = x + flat, *b = a + 3 * flat;
  float* scores = reinterpret_cast<float*>(b + 3 * flat);
  for (const auto& im : images) {
    const int64_t lo = std::max(first, im.offset);
    const int64_t hi = std::min(first + rows, im.offset + im.tokens);
    if (lo >= hi) continue;
    validate_image_pixels(im, true);
    if (im.grid != kHy41Patch) throw std::invalid_argument("Hy4.1: unexpected image grid");
    // Each Vision belongs to one model and stream. The width and exact RGB
    // bytes (including size) distinguish rectangular reshapes and slot reuse.
    if (last_width_ != im.width || last_rgb_ != im.rgb) {
      last_width_ = 0;
      encode(im, x, a, b, scores, globals, gemm, gemm_ws, gemm_ws_bytes, stream);
      last_rgb_ = im.rgb;
      last_width_ = im.width;
    }
    broadcast<<<hi - lo, language / 8, 0, stream>>>(b, globals["vit.perceive.image_newline"],
                                                    streams + (lo - first) * 4 * language,
                                                    im.width / kHy41ImageGrid, lo - im.offset);
    DGPP_CUDA_OK(cudaGetLastError());
  }
}
}  // namespace dgpp::hy41
