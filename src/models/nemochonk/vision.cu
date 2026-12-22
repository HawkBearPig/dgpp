#include "models/nemochonk/vision.hpp"

#include <algorithm>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/add_rmsnorm.hpp"
#include "kernels/gemm.hpp"
#include "kernels/pdl.cuh"
#include "kernels/qwen_vision.hpp"

namespace dgpp::nemo {
namespace {
constexpr int dim = 2048, heads_v = 16, hd = dim / heads_v, intermediate = 6144;
constexpr int patches = kPixtralTokens * 4, tile = 256, pixels = 3 * 14 * 14;
constexpr size_t workspace = 64u << 20;

// Adjacent complex pairs. The height frequencies are the even entries
// and the width frequencies are the odd entries of the 1-D RoPE table.
__global__ void rotate(const uint16_t* src, uint16_t* q, uint16_t* k, uint16_t* v, int cols, int n) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, h = blockIdx.y, pair = threadIdx.x;
  const int off = row * dim + h * hd + pair * 2;
  const int dst = (h * n + row) * hd + pair * 2;
  const int axis = pair / 32;
  const int pos = axis ? row % cols : row / cols;
  float c, s;
  sincosf(pos * powf(10000.f, -(2 * (pair % 32) + axis) / 64.f), &s, &c);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto* in = src + i * n * dim + off;
    auto* out = (i == 0 ? q : k) + dst;
    const float a = bf16_bits_to_float(in[0]), b = bf16_bits_to_float(in[1]);
    out[0] = float_to_bf16_bits(a * c - b * s);
    out[1] = float_to_bf16_bits(a * s + b * c);
  }
  v[dst] = src[2 * n * dim + off];
  v[dst + 1] = src[2 * n * dim + off + 1];
}
__global__ void swiglu(uint16_t* values, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float x = bf16_bits_to_float(values[i]);
  values[i] = float_to_bf16_bits((x / (1.f + expf(-x))) * bf16_bits_to_float(values[i + count]));
}
__global__ void merge(const uint16_t* in, uint16_t* out, int cols) {
  dgpp_pdl_wait();
  // Pixtral trains the projection with F.unfold: four neighboring
  // patches are contiguous within each channel of the merged token.
  const int y = blockIdx.x / (cols / 2), x = blockIdx.x % (cols / 2);
  const auto* row = in + (2 * y * cols + 2 * x) * dim;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const auto* p = row + c;
    reinterpret_cast<ushort4*>(out)[blockIdx.x * dim + c] =
        make_ushort4(p[0], p[dim], p[cols * dim], p[(cols + 1) * dim]);
  }
}
}  // namespace

void pixtral_merge(const uint16_t* in, uint16_t* out, int cols, int tokens, cudaStream_t stream) {
  merge<<<tokens, 256, 0, stream>>>(in, out, cols);
  DGPP_CUDA_OK(cudaGetLastError());
}

struct Vision::Impl {
  explicit Impl(const Config& c) : cfg(c) {}
  const Config cfg;
  std::unique_ptr<CublasLtGemm> gemm;
  std::vector<uint8_t> last;
  int cols = 0;
  uint8_t* base = nullptr;
  uint16_t *x, *norm, *tmp, *q, *k, *v, *ff, *probs, *output;
  float* scores;
  size_t bytes = workspace;
  template <typename T> T* take(size_t n) {
    auto* result = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
    bytes = (bytes + n * sizeof(T) + 255) & ~size_t(255);
    return result;
  }
  void layout() {
    bytes = workspace;
    const size_t rows = size_t(patches) * dim;
    for (auto** ptr : {&x, &norm, &tmp, &q, &k, &v}) *ptr = take<uint16_t>(rows);
    ff = take<uint16_t>(size_t(patches) * intermediate * 2);
    scores = take<float>(size_t(tile) * heads_v * patches);
    probs = take<uint16_t>(size_t(tile) * heads_v * patches);
    output = take<uint16_t>(size_t(kPixtralTokens) * cfg.hidden);
  }
  ~Impl() { if (base) cudaFree(base); }
};

size_t Vision::scratch_bytes(const Config& cfg) {
  Impl p(cfg);
  p.layout();
  return p.bytes;
}
Vision::Vision(const Config& cfg) : impl_(std::make_unique<Impl>(cfg)) {
  impl_->gemm = std::make_unique<CublasLtGemm>();
  impl_->layout();
  DGPP_CUDA_OK(cudaMalloc(&impl_->base, impl_->bytes));
  impl_->layout();
}
Vision::~Vision() = default;

const uint16_t* Vision::encode(const ImageInput& image, const Lookup& weight, cudaStream_t stream) {
  auto& p = *impl_;
  const int hidden = p.cfg.hidden, vision_global = p.cfg.vision_global, vision_first = p.cfg.vision_first;
  const int n = 4 * image.tokens;
  const int cols = image.width / 14;
  if (!image.pixtral || n <= 0 || n > patches || image.rgb.size() != size_t(n) * pixels * 2)
    throw std::invalid_argument("NemoChonk: invalid Pixtral input");
  if (p.cols == cols && p.last == image.rgb) return p.output;
  p.cols = 0;
  const auto linear = [&](const uint16_t* src, const uint16_t* w, uint16_t* dst, int m, int a, int b) {
    p.gemm->matmul_linear_bf16(src, w, nullptr, dst, m, a, b, p.base, workspace, stream);
  };
  DGPP_CUDA_OK(cudaMemcpyAsync(p.tmp, image.rgb.data(), image.rgb.size(), cudaMemcpyHostToDevice, stream));
  linear(p.tmp, weight(vision_global, "vision_encoder.patch_conv.weight"), p.x, n, dim, pixels);
  add_rmsnorm_bf16_one(p.x, nullptr, weight(vision_global, "vision_encoder.ln_pre.weight"), p.norm, n, dim, 1e-5f, stream);
  for (int i = vision_first; i < vision_global; ++i) {
    add_rmsnorm_bf16_one(p.norm, nullptr, weight(i, "attention_norm.weight"), p.tmp, n, dim, 1e-5f, stream);
    linear(p.tmp, weight(i, "attention.wq.weight"), p.ff, n, dim, dim);
    linear(p.tmp, weight(i, "attention.wk.weight"), p.ff + n * dim, n, dim, dim);
    linear(p.tmp, weight(i, "attention.wv.weight"), p.ff + n * 2 * dim, n, dim, dim);
    rotate<<<dim3(n, heads_v), hd / 2, 0, stream>>>(p.ff, p.q, p.k, p.v, cols, n);
    // Bidirectional attention within one image. Only a tile of FP32
    // scores and BF16 probabilities lives at once, even at 1540 px.
    for (int first = 0; first < n; first += tile) {
      const int t = std::min(tile, n - first);
      p.gemm->matmul_batched_bf16(p.q + first * hd, p.k, p.scores, t, n, hd, heads_v, n * hd, n * hd,
                                 t * n, p.base, workspace, stream, n);
      qwen_vision_softmax(p.scores, p.probs, heads_v * t, n, 1.f / sqrtf(float(hd)), stream);
      p.gemm->matmul_batched_bf16(p.probs, p.v, p.scores, t, hd, n, heads_v, t * n, n * hd,
                                 t * hd, p.base, workspace, stream, n, true);
      qwen_vision_store_attention(p.scores, p.ff, t, n, dim, heads_v, first, stream);
    }
    qwen_vision_unhead(p.ff, p.tmp, n, dim, heads_v, stream);
    linear(p.tmp, weight(i, "attention.wo.weight"), p.x, n, dim, dim);
    qwen_vision_residual_add(p.norm, p.x, n * dim, stream);
    add_rmsnorm_bf16_one(p.norm, nullptr, weight(i, "ffn_norm.weight"), p.tmp, n, dim, 1e-5f, stream);
    linear(p.tmp, weight(i, "feed_forward.w1.weight"), p.ff, n, intermediate, dim);
    linear(p.tmp, weight(i, "feed_forward.w3.weight"), p.ff + n * intermediate, n, intermediate, dim);
    swiglu<<<n * intermediate / 256, 256, 0, stream>>>(p.ff, n * intermediate);
    linear(p.ff, weight(i, "feed_forward.w2.weight"), p.x, n, dim, intermediate);
    qwen_vision_residual_add(p.norm, p.x, n * dim, stream);
  }
  add_rmsnorm_bf16_one(p.norm, nullptr, weight(vision_global, "pre_mm_projector_norm.weight"), p.x, n, dim, 1e-5f, stream);
  pixtral_merge(p.x, p.tmp, cols, image.tokens, stream);
  linear(p.tmp, weight(vision_global, "patch_merger.merging_layer.weight"), p.x, image.tokens, dim, 4 * dim);
  linear(p.x, weight(vision_global, "vision_language_adapter.w_in.weight"), p.tmp, image.tokens, hidden, dim);
  qwen_vision_gelu(p.tmp, image.tokens * hidden, stream);
  linear(p.tmp, weight(vision_global, "vision_language_adapter.w_out.weight"), p.output, image.tokens, hidden, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
  p.last = image.rgb;
  p.cols = cols;
  return p.output;
}
}  // namespace dgpp::nemo
