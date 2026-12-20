#include <math_constants.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/image_input.hpp"
#include "kernels/dsv41_vision.hpp"
#include "kernels/pdl.cuh"
#include "kernels/sink_attn_tc.cuh"

namespace dgpp {
namespace {
constexpr int kPatch = kDsv41Patch;
constexpr int kInput = 3 * kPatch * kPatch;
int blocks(int count) {
  return (count + 255) / 256;
}

__global__ void patchify(const uint8_t* rgb, uint16_t* patches, int pw, int n) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * kInput) return;
  const int patch = i / kInput, channel = (i % kInput) / (kPatch * kPatch);
  const int x = patch % pw * kPatch + i % kPatch;
  const int y = patch / pw * kPatch + i / kPatch % kPatch;
  patches[i] = float_to_bf16_bits(rgb[(y * pw * kPatch + x) * 3 + channel] / 255.0f * 2.0f - 1.0f);
}

// The first half of the frequencies is vertical and the second horizontal.
// split_rope reads a copy for each half of the head being rotated.
__global__ void angles(float* cosine, float* sine, int pw, int dim, int n, float theta) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * dim / 2) return;
  const int patch = i / (dim / 2), j = i % (dim / 2);
  const int pos = j < dim / 4 ? patch / pw : patch % pw;
  const float angle = pos * (1.f / powf(theta, float(j % (dim / 4)) / (dim / 4)));
  const int at = patch * dim + j;
  cosine[at] = cosine[at + dim / 2] = cosf(angle);
  sine[at] = sine[at + dim / 2] = sinf(angle);
}

// Match the FP32 square().mean(-1) on a 1024-channel row. Accumulate
// four separate sums per lane before reducing the row across the warp.
__global__ void vision_rms(const uint16_t* x, const uint16_t* weight, uint16_t* y, int n, int h) {
  dgpp_pdl_wait();
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= n) return;
  const int lane = threadIdx.x % 32;
  x += row * h;
  y += row * h;
  float part[4] = {};
  for (int j = lane * 4; j < h; j += 128) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float v = bf16_bits_to_float(x[j + i]);
      part[i] += __fmul_rn(v, v);
    }
  }
  float sum = part[0] + part[1] + part[2] + part[3];
  for (int i = 16; i > 0; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
  const float inv = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / h + 1e-6f);
  for (int i = lane; i < h; i += 32) {
    const float norm = bf16_bits_to_float(x[i]) * inv;
    y[i] = float_to_bf16_bits(norm * bf16_bits_to_float(weight[i]));
  }
}

// One warp computes 16 queries of one 64-wide head. The reference's
// FlashAttention iterates over 128-key tiles from right to left. Keep the
// running maximum, denominator and output in FP32. The tensor cores consume
// BF16 *unnormalized* weights, with a single normalization after the last tile.
__global__ void vision_attn(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                            int n) {
  dgpp_pdl_wait();
  constexpr int stride = 72;
  constexpr float scale = 1.4426950408889634f / 8.f;
  __shared__ __align__(16) uint16_t keys[128 * stride], values[128 * stride];
  const int t = threadIdx.x, lane = t % 32, col = (lane % 4) * 2;
  const int row = blockIdx.x * 64 + t / 32 * 16 + lane / 4;
  const int head = blockIdx.y;
  q += head * n * 64;
  k += head * n * 64;
  v += head * n * 64;
  uint32_t query[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = row + (j % 2) * 8;
      query[i][j] =
          r < n ? *reinterpret_cast<const uint32_t*>(q + r * 64 + i * 16 + j / 2 * 8 + col) : 0;
    }
  }
  float acc[8][4] = {};
  float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};
  for (int base = (n - 1) / 128 * 128; base >= 0; base -= 128) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 128; i += 16) {
      const int r = i + t / 8;
      const int offset = (base + r) * 64 + t % 8 * 8;
      const int to = r * stride + t % 8 * 8;
      *reinterpret_cast<uint4*>(keys + to) =
          base + r < n ? *reinterpret_cast<const uint4*>(k + offset) : uint4{};
      *reinterpret_cast<uint4*>(values + to) =
          base + r < n ? *reinterpret_cast<const uint4*>(v + offset) : uint4{};
    }
    __syncthreads();
    float scores[16][4] = {};
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int j = 0; j < 16; j++) {
        uint32_t key[2];
        sink_tc::ldmatrix_b(key, keys + j * 8 * stride + i * 16, stride, 8, lane);
        sink_tc::mma_bf16_16816(scores[j], query[i], key);
      }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      // Four adjacent lanes each own two columns of every 8-key fragment.
      float mx = maximum[r];
#pragma unroll
      for (int j = 0; j < 32; j++) {
        float& s = scores[j / 2][r * 2 + j % 2];
        if (base + j / 2 * 8 + col + j % 2 >= n) s = -CUDART_INF_F;
        mx = fmaxf(mx, s);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      const float rescale = exp2f((maximum[r] - mx) * scale);
      sum[r] *= rescale;
      maximum[r] = mx;
      // Keep the score and maximum products separate, as in PyTorch SDPA.
#pragma unroll
      for (int j = 0; j < 16; j++) acc[j / 2][r * 2 + j % 2] *= rescale;
#pragma unroll
      for (int j = 0; j < 32; j++) {
        float& s = scores[j / 2][r * 2 + j % 2];
        s = exp2f(__fmul_rn(s, scale) - __fmul_rn(mx, scale));
        sum[r] += s;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      uint32_t probs[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float* p = &scores[i * 2 + j / 2][(j % 2) * 2];
        probs[j] = sink_tc::pack_bf16x2(p[0], p[1]);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint32_t val[2];
        sink_tc::ldmatrix_b_trans(val, values + i * 16 * stride + j * 8, stride, 8 * stride, lane);
        sink_tc::mma_bf16_16816(acc[j], probs, val);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 2);
    sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 1);
    const float inv = __frcp_rn(sum[r]);
    const int y = row + r * 8;
    if (y < n) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        auto* dst = out + (y * gridDim.y + head) * 64 + j * 8 + col;
        *reinterpret_cast<uint32_t*>(dst) =
            sink_tc::pack_bf16x2(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
      }
    }
  }
}

__global__ void swiglu(const uint16_t* both, uint16_t* out, int width, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int at = i + i / width * width;
  const float x = bf16_bits_to_float(both[at]);
  const auto gate = float_to_bf16_bits(x / (1.f + expf(-x)));
  out[i] = float_to_bf16_bits(bf16_bits_to_float(gate) * bf16_bits_to_float(both[at + width]));
}

// F.unfold after the final RMSNorm, channel first within each cell.
// The transformer never attends to the zero padding at the right/bottom.
__global__ void unfold(const uint16_t* x, uint16_t* cells, int pw, int ph, int hidden, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int cols = (pw + 2) / 3, size = cols * ((ph + 2) / 3);
  const int cell = i % size, feature = i / size;
  const int col = cell % cols * 3 + feature % 3;
  const int row = cell / cols * 3 + feature / 3 % 3;
  cells[i] = col < pw && row < ph ? x[(row * pw + col) * hidden + feature / 9] : 0;
}

__global__ void delimit(const uint16_t* x, const uint16_t* start, const uint16_t* newline,
                        const uint16_t* end, uint16_t* out, int tokens, int cols, int hidden) {
  dgpp_pdl_wait();
  const int t = blockIdx.x;
  const int row = (t - 1) / (cols + 1), col = (t - 1) % (cols + 1);
  const auto* src = t == 0            ? start
                    : t == tokens - 1 ? end
                    : col == cols     ? newline
                                      : x + (row * cols + col) * hidden;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[t * hidden + i] = src[i];
}

}  // namespace

void dsv41_vision_prepare(const uint8_t* rgb, uint16_t* patches, float* rope, int pw, int n,
                          int dim, float theta, cudaStream_t stream) {
  patchify<<<blocks(n * kInput), 256, 0, stream>>>(rgb, patches, pw, n);
  angles<<<blocks(n * dim / 2), 256, 0, stream>>>(rope, rope + n * dim, pw, dim, n, theta);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_vision_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                            int n, int heads, cudaStream_t stream) {
  vision_attn<<<dim3((n + 63) / 64, heads), 128, 0, stream>>>(q, k, v, out, n);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_vision_rmsnorm(const uint16_t* x, const uint16_t* weight, uint16_t* y, int n, int h,
                          cudaStream_t stream) {
  vision_rms<<<(n + 3) / 4, 128, 0, stream>>>(x, weight, y, n, h);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_vision_swiglu(const uint16_t* both, uint16_t* out, int width, int rows,
                         cudaStream_t stream) {
  swiglu<<<blocks(rows * width), 256, 0, stream>>>(both, out, width, rows * width);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_vision_unfold(const uint16_t* x, uint16_t* cells, int pw, int ph, int hidden,
                         cudaStream_t stream) {
  const int count = ((pw + 2) / 3) * ((ph + 2) / 3) * 9 * hidden;
  unfold<<<blocks(count), 256, 0, stream>>>(x, cells, pw, ph, hidden, count);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsv41_vision_delimit(const uint16_t* x, const uint16_t* start, const uint16_t* newline,
                          const uint16_t* end, uint16_t* out, int tokens, int cols, int hidden,
                          cudaStream_t stream) {
  delimit<<<tokens, 256, 0, stream>>>(x, start, newline, end, out, tokens, cols, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp
