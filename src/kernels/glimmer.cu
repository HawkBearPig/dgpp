#include <cuda_fp4.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/glimmer.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {
__device__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
  return x;
}

__device__ float rounded(float x) {
  return bf16_bits_to_float(float_to_bf16_bits(x));
}

__global__ void expand_kernel(Fp4Matrix w, const int64_t* ids, uint16_t* out, int64_t pairs) {
  dgpp_pdl_wait();
  const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= pairs) return;
  const int stride = static_cast<int>(w.cols / 2);
  const auto i = ids ? ids[j / stride] * stride + j % stride : j;
  const __half2 x(__nv_cvt_fp4x2_to_halfraw2(w.payload[i], __NV_E2M1));
  const float scale = fp8_e4m3_bits_to_float(w.scales[i / 8]) / *w.global_scale;
  out[2 * j] = float_to_bf16_bits(__low2float(x) * scale);
  out[2 * j + 1] = float_to_bf16_bits(__high2float(x) * scale);
}

__device__ float inverse_rms(float sum, int h, float eps) {
  __shared__ float partial[8];
  sum = warp_sum(sum);
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
  __syncthreads();
  sum = warp_sum(threadIdx.x % 32 < 8 ? partial[threadIdx.x % 32] : 0.f);
  __syncthreads();
  return rsqrtf(sum / h + eps);
}

// Retain the 26 elements of a lane through both reductions. The
// intermediate rounding is part of the residual stream seen by DFlash.
template <int Items, bool Add>
__global__ void norm_kernel(uint16_t* resid, const uint16_t* __restrict__ branch,
                            const uint16_t* __restrict__ post, const uint16_t* __restrict__ pre,
                            uint16_t* out, int h, float eps, float post_eps) {
  dgpp_pdl_wait();
  const int64_t base = static_cast<int64_t>(blockIdx.x) * h;
  resid += base;
  const auto* source = Add ? branch + base : resid;
  // Read both residual inputs before the first barrier. With one block
  // per token there are few other warps to hide a second round of loads.
  float previous[Items], gain[Items];
  float x[Items], sum = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int j = threadIdx.x + 256 * i;
    if (Items != 26 && j >= h) continue;
    x[i] = bf16_bits_to_float(source[j]);
    if constexpr (Add) {
      previous[i] = bf16_bits_to_float(resid[j]);
      gain[i] = 1.f + bf16_bits_to_float(post[j]);
    }
    sum += x[i] * x[i];
  }
  const float scale = inverse_rms(sum, h, Add ? post_eps : eps);
  sum = 0;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int j = threadIdx.x + 256 * i;
    if (Items != 26 && j >= h) continue;
    float y = x[i] * scale;
    if constexpr (Add) y = previous[i] + rounded(y * gain[i]);
    resid[j] = float_to_bf16_bits(y);
    x[i] = rounded(y);
    sum += x[i] * x[i];
  }
  if (!pre) return;
  const float inv = inverse_rms(sum, h, eps);
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int j = threadIdx.x + 256 * i;
    if (Items == 26 || j < h)
      out[base + j] = float_to_bf16_bits(x[i] * inv * (1.f + bf16_bits_to_float(pre[j])));
  }
}

// A warp owns one head. Lane i holds (i,i+64) and (i+32,i+96).
__global__ void qkv_kernel(GlimmerQkv a, int rows) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * 8 + threadIdx.x / 32;
  const int width = a.heads + 2 * a.kv_heads;
  const int r = i / width, h = i % width, lane = threadIdx.x % 32;
  if (r >= rows || a.pos[r] < 0) return;
  const int64_t pos = a.pos[r];
  const auto* src = a.qkvg + (static_cast<int64_t>(r) * (width + a.heads) + h) * 128;
  uint16_t* dst;
  if (h < a.heads) {
    dst = a.q + (static_cast<int64_t>(r) * a.heads + h) * 128;
  } else {
    const int block =
        a.table[static_cast<int64_t>(a.req[r]) * a.blocks_per_request + pos / a.block_tokens];
    const auto slot = static_cast<int64_t>(block) * a.block_tokens + pos % a.block_tokens;
    const auto off = (slot * a.kv_heads + (h - a.heads) % a.kv_heads) * 128;
    if (h >= a.heads + a.kv_heads) {
      reinterpret_cast<uint2*>(a.v_cache + off)[lane] = reinterpret_cast<const uint2*>(src)[lane];
      return;
    }
    dst = a.k_cache + off;
  }
  float x[4], sum = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = bf16_bits_to_float(src[lane + j * 32]);
    sum += x[j] * x[j];
  }
  const float inv = rsqrtf(warp_sum(sum) / 128.f + a.eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    x[j] = rounded(x[j] * inv);
    if (h < a.heads) x[j] = rounded(x[j] * a.q_scale);
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int d = lane + 32 * j;
    float s = 0, c = 1;
    if (a.freq) sincosf(static_cast<float>(pos) * a.freq[d], &s, &c);
    dst[d] = float_to_bf16_bits(x[j] * c - x[j + 2] * s);
    dst[d + 64] = float_to_bf16_bits(x[j + 2] * c + x[j] * s);
  }
}

__global__ void gate_kernel(uint16_t* v, const uint16_t* g, int count, int q, int stride) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float x = bf16_bits_to_float(g[(i / q) * stride + i % q]);
    v[i] = float_to_bf16_bits(bf16_bits_to_float(v[i]) / (1.f + expf(-x)));
  }
}

__global__ void mx_kernel(const uint8_t* codes, const uint8_t* scales, uint16_t* out, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float x = fp8_e4m3_bits_to_float(codes[i]);
  out[i] = float_to_bf16_bits(ldexpf(x, static_cast<int>(scales[i / 32]) - 127));
}

// Window-major order inside the tower. A patch flattens time, channel,
// y and x. A still supplies both frames of its temporal patch.
__global__ void patch_kernel(const uint8_t* rgb, const int32_t* order, uint16_t* patches, int w,
                             int h, bool video) {
  dgpp_pdl_wait();
  const int patch = order[blockIdx.x];
  const int top = patch / (w / 14) * 14, left = patch % (w / 14) * 14;
  for (int i = threadIdx.x; i < 1176; i += blockDim.x) {
    const int x = left + i % 14, y = top + i / 14 % 14;
    const int frame = video ? i / 588 : 0;
    const int value = rgb[((frame * h + y) * w + x) * 3 + i / 196 % 3];
    patches[blockIdx.x * 1176 + i] = float_to_bf16_bits(value * (2.f / 255.f) - 1.f);
  }
}

// Position table uses half-pixel centers, swapped axes and zero padding.
__global__ void position_kernel(uint16_t* x, const uint16_t* table, const int32_t* order,
                                float* cos, float* sin, int w, int h) {
  dgpp_pdl_wait();
  const int index = order[blockIdx.x];
  const int col = index % w, row = index / w;
  const float y = (row + .5f) * 32 / h - .5f, u = (col + .5f) * 32 / w - .5f;
  const int y0 = static_cast<int>(floorf(y)), u0 = static_cast<int>(floorf(u));
  for (int j = threadIdx.x; j < 1536; j += blockDim.x) {
    float value = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int a = y0 + (i & 1), b = u0 + (i >> 1);
      if (a >= 0 && a < 32 && b >= 0 && b < 32)
        value += bf16_bits_to_float(table[(b * 32 + a) * 1536 + j]) * (1 - fabsf(y - a)) *
                 (1 - fabsf(u - b));
    }
    const int at = blockIdx.x * 1536 + j;
    x[at] = float_to_bf16_bits(bf16_bits_to_float(x[at]) + rounded(value));
  }
  const int e = threadIdx.x;
  if (e < 96) {
    const int coordinate = e % 48 < 24 ? col : row;
    const float theta = (coordinate + 1) * powf(10000.f, -(e % 24) / 24.f);
    const int j = blockIdx.x * 96 + e;
    cos[j] = rounded(cosf(theta));
    sin[j] = rounded(sinf(theta));
  }
}

__global__ void shuffle_kernel(const uint16_t* x, const int32_t* order, uint16_t* out, int w) {
  dgpp_pdl_wait();
  const int index = order[blockIdx.x], row = index / w, col = index % w;
  const int merged = row / 2 * (w / 2) + col / 2, sub = (row % 2) * 2 + col % 2;
  for (int j = threadIdx.x; j < 1536; j += blockDim.x)
    out[merged * 6144 + j * 4 + sub] = x[blockIdx.x * 1536 + j];
}

__global__ void logits_kernel(float* out, int64_t count, float mult, float cap) {
  dgpp_pdl_wait();
  const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < count) out[j] = cap * tanhf(out[j] * mult / cap);
}
}  // namespace

void glimmer_expand(const Fp4Matrix& w, uint16_t* out, cudaStream_t stream) {
  glimmer_embed(w, nullptr, out, static_cast<int>(w.rows), stream);
}
void glimmer_embed(const Fp4Matrix& w, const int64_t* ids, uint16_t* out, int rows,
                   cudaStream_t stream) {
  const int64_t n = rows * w.cols / 2;
  expand_kernel<<<(n + 255) / 256, 256, 0, stream>>>(w, ids, out, n);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_norm(uint16_t* resid, const uint16_t* branch, const uint16_t* post,
                  const uint16_t* pre, uint16_t* out, int rows, int h, float eps, float post_eps,
                  cudaStream_t stream) {
  auto launch = [&]<bool Add>() {
    if (h == 6656)
      norm_kernel<26, Add>
          <<<rows, 256, 0, stream>>>(resid, branch, post, pre, out, h, eps, post_eps);
    else if (h > 0 && h <= 8192)
      norm_kernel<32, Add>
          <<<rows, 256, 0, stream>>>(resid, branch, post, pre, out, h, eps, post_eps);
    else
      throw std::invalid_argument("glimmer_norm: unsupported width");
  };
  if (branch)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_qkv(const GlimmerQkv& a, int rows, cudaStream_t stream) {
  qkv_kernel<<<(rows * (a.heads + 2 * a.kv_heads) + 7) / 8, 256, 0, stream>>>(a, rows);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_gate(uint16_t* values, const uint16_t* gate, int rows, int q, int stride,
                  cudaStream_t stream) {
  gate_kernel<<<(rows * q + 255) / 256, 256, 0, stream>>>(values, gate, rows * q, q, stride);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_logits(float* logits, int64_t count, float multiplier, float cap,
                    cudaStream_t stream) {
  logits_kernel<<<(count + 255) / 256, 256, 0, stream>>>(logits, count, multiplier, cap);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_mxfp8(const uint8_t* codes, const uint8_t* scales, uint16_t* out, int count,
                   cudaStream_t stream) {
  mx_kernel<<<(count + 255) / 256, 256, 0, stream>>>(codes, scales, out, count);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_patch(const uint8_t* rgb, const int32_t* order, uint16_t* patches, int w, int h,
                   bool video, cudaStream_t stream) {
  patch_kernel<<<w * h / 196, 256, 0, stream>>>(rgb, order, patches, w, h, video);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_position(uint16_t* x, const uint16_t* table, const int32_t* order, float* cos,
                      float* sin, int w, int h, cudaStream_t stream) {
  position_kernel<<<w * h, 256, 0, stream>>>(x, table, order, cos, sin, w, h);
  DGPP_CUDA_OK(cudaGetLastError());
}
void glimmer_shuffle(const uint16_t* x, const int32_t* order, uint16_t* out, int w, int h,
                     cudaStream_t stream) {
  shuffle_kernel<<<w * h, 256, 0, stream>>>(x, order, out, w);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp
