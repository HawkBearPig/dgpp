// DSA/MLA forward kernels (see dsa.hpp for the layout and determinism
// contract). The streaming top-k selection is shared by the decode, prefill,
// and merge paths through a key-source functor: every path produces the same
// composite keys ((sortable_fp32 << 21) | pool_idx), so the selection spec —
// highest logit, exact ties to the lower pool index, ascending output — is
// implemented exactly once.
//
// expf (not __expf) everywhere exp appears: reference parity comes before
// the ~2 ulp a fast intrinsic would save; revisit only with M9 profiling
// evidence.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "kernels/position_guard.hpp"
#include "common/dtypes.hpp"
#include "kernels/dsa.hpp"
#include "kernels/bf16_gemv.cuh"
#include "kernels/csa2_finish.cuh"
#include "kernels/latent_format.hpp"
#include "kernels/mxfp8_scale.cuh"
#include "kernels/topk_select.cuh"

namespace dgpp {

static_assert(kDsaSelectMaxK == kSelectMaxK, "the select bound is one number");

namespace {

using dgpp::bf16_bits_to_float;
using dgpp::float_to_bf16_bits;
using dgpp::float_to_fp8_e4m3_bits;
using dgpp::fp8_e4m3_bits_to_float;

// ---- native conversion helpers ----------------------------------------
// The GB10 has hardware e4m3->f16 and bf16->f32 conversions; the software
// decoders in dtypes.hpp are branchy (NaN/denormal special cases) and were
// ~90% of the select kernel's cycles. Both paths are EXACT — e4m3 fits
// entirely inside f16, bf16 inside f32 — so these are bit-identical
// replacements, verified by the bitwise select fuzz.

__device__ inline float2 fp8x2_to_float2(uint16_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
  return __half22float2(__half2(h));
}

__device__ inline float2 bf16x2_to_float2(uint32_t v) {
  __nv_bfloat16_raw lo, hi;
  lo.x = static_cast<unsigned short>(v & 0xFFFFu);
  hi.x = static_cast<unsigned short>(v >> 16);
  return __bfloat1622float2(
      __nv_bfloat162(__nv_bfloat16(lo), __nv_bfloat16(hi)));
}

// acc += sum(element-wise products of 8 bf16 pairs), accumulated in element
// order (same sequence as the scalar loop it replaces — FFMA-friendly; the
// attention path is tolerance-pinned, not bitwise).
__device__ inline float dot8_bf16(uint4 a, uint4 b, float acc) {
  const uint32_t* a32 = reinterpret_cast<const uint32_t*>(&a);
  const uint32_t* b32 = reinterpret_cast<const uint32_t*>(&b);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 x = bf16x2_to_float2(a32[j]);
    const float2 y = bf16x2_to_float2(b32[j]);
    acc += x.x * y.x;
    acc += x.y * y.y;
  }
  return acc;
}

// ---- the latent cache's formats (kernels/latent_format.hpp) ------------
// The attention kernels gather a latent tile into bf16 shared memory; a
// quantized cache dequantizes on the way in (the codes and the row scale
// -> the bf16 the host oracle sees, bitwise) and the math past the load
// is the bf16 kernel's. load8 fills 8 consecutive elements at element
// offset `e` (a multiple of 8) of physical row `phys`; load1 one element.
// A row is `row_bytes` long: the format's payload of kv_lora elements
// (latent_row_bytes) then the bf16 rope tail (plan D3) — an element
// offset at or past kv_lora reads the tail, in every format.
__device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <LatentFormat F>
struct LatentTile;

template <>
struct LatentTile<LatentFormat::kBf16> {
  // The payload and the tail are one bf16 row: no branch.
  static __device__ __forceinline__ uint4 load8(const uint8_t* cache,
                                                const float*, int64_t phys,
                                                size_t row_bytes, int, int e) {
    return *reinterpret_cast<const uint4*>(cache + phys * int64_t(row_bytes) + e * 2);
  }
  static __device__ __forceinline__ uint16_t load1(const uint8_t* cache,
                                                   const float*, int64_t phys,
                                                   size_t row_bytes, int, int e) {
    return *reinterpret_cast<const uint16_t*>(cache + phys * int64_t(row_bytes) + e * 2);
  }
};

template <>
struct LatentTile<LatentFormat::kFp8> {
  // The hardware e4m3 -> f16 conversion is exact (the select kernel's pin);
  // one fp32 multiply by the row scale and a bf16 rounding follow, exactly
  // latent_fp8_decode_bf16.
  static __device__ __forceinline__ uint32_t decode2(uint16_t codes, float s) {
    const float2 v = fp8x2_to_float2(codes);
    return pack_bf16x2(float_to_bf16_bits(v.x * s), float_to_bf16_bits(v.y * s));
  }
  static __device__ __forceinline__ uint4 load8(const uint8_t* cache,
                                                const float* scales,
                                                int64_t phys, size_t row_bytes,
                                                int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint4*>(row + kv_lora + (e - kv_lora) * 2);
    const uint2 raw = *reinterpret_cast<const uint2*>(row + e);
    const float s = scales[phys];
    uint4 out;
    out.x = decode2(static_cast<uint16_t>(raw.x & 0xFFFFu), s);
    out.y = decode2(static_cast<uint16_t>(raw.x >> 16), s);
    out.z = decode2(static_cast<uint16_t>(raw.y & 0xFFFFu), s);
    out.w = decode2(static_cast<uint16_t>(raw.y >> 16), s);
    return out;
  }
  static __device__ __forceinline__ uint16_t load1(const uint8_t* cache,
                                                   const float* scales,
                                                   int64_t phys, size_t row_bytes,
                                                   int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint16_t*>(row + kv_lora + (e - kv_lora) * 2);
    return latent_fp8_decode_bf16(row[e], scales[phys]);
  }
};

template <>
struct LatentTile<LatentFormat::kFp4> {
  // Both e2m1 values and finite e4m3 block scales fit exactly in fp16.
  // Decode pairs in hardware, preserving the codec's two fp32 multiplies
  // and final bf16 rounding. Scalar software conversion inside every
  // gathered tile was a substantial full-GLM prefill cost.
  static __device__ __forceinline__ uint32_t decode2(uint8_t codes, float s) {
    const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2(codes, __NV_E2M1);
    const float2 v = __half22float2(__half2(h));
    return pack_bf16x2(float_to_bf16_bits(v.x * s), float_to_bf16_bits(v.y * s));
  }
  static __device__ __forceinline__ float block_scale(uint8_t code, float s) {
    return fp8x2_to_float2(code).x * s;
  }
  static __device__ __forceinline__ uint4 load8(const uint8_t* cache,
                                                const float* scales,
                                                int64_t phys, size_t row_bytes,
                                                int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint4*>(
          row + latent_row_bytes(LatentFormat::kFp4, kv_lora) + (e - kv_lora) * 2);
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(row + (e >> 1));
    const float S = block_scale(
        row[latent_fp4_scale_offset(kv_lora) + (e / kLatentFp4Block)], scales[phys]);
    uint4 out;
    out.x = decode2(static_cast<uint8_t>(raw), S);
    out.y = decode2(static_cast<uint8_t>(raw >> 8), S);
    out.z = decode2(static_cast<uint8_t>(raw >> 16), S);
    out.w = decode2(static_cast<uint8_t>(raw >> 24), S);
    return out;
  }
  static __device__ __forceinline__ uint16_t load1(const uint8_t* cache,
                                                   const float* scales,
                                                   int64_t phys, size_t row_bytes,
                                                   int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint16_t*>(
          row + latent_row_bytes(LatentFormat::kFp4, kv_lora) + (e - kv_lora) * 2);
    const float S = block_scale(
        row[latent_fp4_scale_offset(kv_lora) + (e / kLatentFp4Block)], scales[phys]);
    const uint8_t byte = row[e >> 1];
    const uint32_t pair = decode2(byte, S);
    return static_cast<uint16_t>((e & 1) ? (pair >> 16) : pair);
  }
};

// fp8_block (2026-09-13, DeepSeek-V4.1's window rows): e4m3 codes with an
// e8m0 scale per 32 inside the row, no row scale — the decode is one
// exact fp32 multiply by a power of two and a bf16 rounding that changes
// nothing (latent_fp8_block_decode_bf16).
template <>
struct LatentTile<LatentFormat::kFp8Block> {
  static __device__ __forceinline__ uint32_t decode2(uint16_t codes, float s) {
    const float2 v = fp8x2_to_float2(codes);
    return pack_bf16x2(float_to_bf16_bits(v.x * s), float_to_bf16_bits(v.y * s));
  }
  static __device__ __forceinline__ uint4 load8(const uint8_t* cache,
                                                const float*, int64_t phys,
                                                size_t row_bytes, int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint4*>(
          row + latent_row_bytes(LatentFormat::kFp8Block, kv_lora) + (e - kv_lora) * 2);
    const uint2 raw = *reinterpret_cast<const uint2*>(row + e);
    const float s = e8m0_byte_to_float(
        row[latent_fp8_block_scale_offset(kv_lora) + (e / kLatentFp8BlockGroup)]);
    uint4 out;
    out.x = decode2(static_cast<uint16_t>(raw.x & 0xFFFFu), s);
    out.y = decode2(static_cast<uint16_t>(raw.x >> 16), s);
    out.z = decode2(static_cast<uint16_t>(raw.y & 0xFFFFu), s);
    out.w = decode2(static_cast<uint16_t>(raw.y >> 16), s);
    return out;
  }
  static __device__ __forceinline__ uint16_t load1(const uint8_t* cache,
                                                   const float*, int64_t phys,
                                                   size_t row_bytes, int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint16_t*>(
          row + latent_row_bytes(LatentFormat::kFp8Block, kv_lora) + (e - kv_lora) * 2);
    const float s = e8m0_byte_to_float(
        row[latent_fp8_block_scale_offset(kv_lora) + (e / kLatentFp8BlockGroup)]);
    return latent_fp8_block_decode_bf16(row[e], s);
  }
};

// fp4_block (DeepSeek-V4.1's compressed main KV): e2m1 codes with an
// ABSOLUTE e4m3 scale per 16 (no row scale); the product of two short
// mantissas is exact in fp32 and in bf16.
template <>
struct LatentTile<LatentFormat::kFp4Block> {
  static __device__ __forceinline__ uint4 load8(const uint8_t* cache,
                                                const float*, int64_t phys,
                                                size_t row_bytes, int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint4*>(
          row + latent_row_bytes(LatentFormat::kFp4Block, kv_lora) + (e - kv_lora) * 2);
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(row + (e >> 1));
    const float S = latent_fp4_block_scale_abs(row[latent_fp4_scale_offset(kv_lora) + (e / kLatentFp4Block)]);
    uint16_t v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = latent_fp4_decode_bf16(static_cast<uint8_t>((raw >> (4 * j)) & 0xFu), S);
    uint4 out;
    out.x = pack_bf16x2(v[0], v[1]);
    out.y = pack_bf16x2(v[2], v[3]);
    out.z = pack_bf16x2(v[4], v[5]);
    out.w = pack_bf16x2(v[6], v[7]);
    return out;
  }
  static __device__ __forceinline__ uint16_t load1(const uint8_t* cache,
                                                   const float*, int64_t phys,
                                                   size_t row_bytes, int kv_lora, int e) {
    const uint8_t* row = cache + phys * int64_t(row_bytes);
    if (e >= kv_lora)
      return *reinterpret_cast<const uint16_t*>(
          row + latent_row_bytes(LatentFormat::kFp4Block, kv_lora) + (e - kv_lora) * 2);
    const float S = latent_fp4_block_scale_abs(row[latent_fp4_scale_offset(kv_lora) + (e / kLatentFp4Block)]);
    const uint8_t byte = row[e >> 1];
    return latent_fp4_decode_bf16(
        static_cast<uint8_t>((e & 1) ? (byte >> 4) : (byte & 0xFu)), S);
  }
};

// The cache row's stride: the format's payload plus the bf16 rope tail.
__host__ __device__ constexpr size_t latent_cache_row_bytes(LatentFormat f, int kv_lora,
                                                            int rope) {
  return latent_row_bytes(f, kv_lora) + static_cast<size_t>(rope) * 2;
}

constexpr float kFp8Max = 448.0f;
constexpr float kAbsmaxFloor = 1e-4f;
constexpr int kAttnTile = 32;  // latent rows per attention tile
constexpr int kAttnMaxDslice = 64;  // a thread's dim window (registers)
constexpr int kAttnMaxRopeSlice = 8;  // a thread's share of the 64-wide rope tail

// Smallest power of two >= v; exact powers map to themselves (see the
// reference header for why this replaces exp2f(ceilf(log2f(v)))).
__device__ inline float next_pow2_dev(float v) {
  uint32_t b = __float_as_uint(v);
  int e = int((b >> 23) & 0xFFu) - 127;
  bool exact = (b & 0x7FFFFFu) == 0;
  return exp2f(float(exact ? e : e + 1));
}

// Block-wide max over one value per thread (blockDim <= 1024).
__device__ inline float block_max(float v, float* scratch) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) / 32;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = (threadIdx.x < nwarps) ? scratch[threadIdx.x] : -INFINITY;
  if (warp == 0) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
    if (lane == 0) scratch[0] = v;
  }
  __syncthreads();
  return scratch[0];
}

// In-place Hadamard-128 over smem, cooperative across the block.
__device__ inline void fwht128_smem(float* x) {
  for (int stride = 1; stride < 128; stride <<= 1) {
    for (int t = threadIdx.x; t < 64; t += blockDim.x) {
      const int p = (t / stride) * (2 * stride) + (t % stride);
      const float a = x[p];
      const float b = x[p + stride];
      x[p] = a + b;
      x[p + stride] = a - b;
    }
    __syncthreads();
  }
  if (threadIdx.x < 128) x[threadIdx.x] *= 0.08838834764831845f;  // 1/sqrt(128)
  __syncthreads();
}


// ---------------------------------------------------------------------
// Elementwise paths
// ---------------------------------------------------------------------

__global__ void fwht_quant_rows_kernel(const uint16_t* q, uint8_t* q_fp8,
                                       float* q_scale) {
  dgpp_pdl_wait();
  extern __shared__ float xs[];  // [128]
  const int64_t r = blockIdx.x;
  const uint16_t* row = q + r * 128;
  if (threadIdx.x < 128)
    xs[threadIdx.x] = bf16_bits_to_float(row[threadIdx.x]);
  __syncthreads();
  fwht128_smem(xs);
  // bf16 round before quantization (pinned boundary).
  if (threadIdx.x < 128)
    xs[threadIdx.x] =
        bf16_bits_to_float(float_to_bf16_bits(xs[threadIdx.x]));
  __syncthreads();
  float absmax = (threadIdx.x < 128) ? fabsf(xs[threadIdx.x]) : 0.0f;
  __shared__ float red[32];
  absmax = block_max(absmax, red);
  absmax = fmaxf(absmax, kAbsmaxFloor);
  const float scale = next_pow2_dev(absmax * (1.0f / kFp8Max));
  if (threadIdx.x == 0) q_scale[r] = scale;
  if (threadIdx.x < 128)
    q_fp8[r * 128 + threadIdx.x] =
        float_to_fp8_e4m3_bits(xs[threadIdx.x] / scale);
}

__global__ void fold_weights_kernel(const float* weights, const float* q_scale,
                                    float* out, int64_t n, float scale) {
  dgpp_pdl_wait();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (weights[i] * q_scale[i]) * scale;
}

__global__ void k_layernorm_kernel(const uint16_t* k_raw, int64_t k_stride,
                                   const uint16_t* w, const uint16_t* b,
                                   uint16_t* k_out, int dim, float eps) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const uint16_t* row = k_raw + r * k_stride;
  __shared__ float red[32];
  float v = (threadIdx.x < dim) ? bf16_bits_to_float(row[threadIdx.x]) : 0.0f;
  float sum = warp_sum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < (dim + 31) / 32; ++i) t += red[i];
    red[0] = t / dim;
  }
  __syncthreads();
  const float d0 = (threadIdx.x < dim) ? v - red[0] : 0.0f;
  // Everyone has the mean now; red is reused for the variance partials.
  __syncthreads();
  float var = warp_sum(d0 * d0);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = var;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < (dim + 31) / 32; ++i) t += red[i];
    red[0] = t / dim;
  }
  __syncthreads();
  if (threadIdx.x < dim) {
    const float inv = rsqrtf(red[0] + eps);
    const float y = d0 * inv * bf16_bits_to_float(w[threadIdx.x]) +
                    bf16_bits_to_float(b[threadIdx.x]);
    k_out[r * dim + threadIdx.x] = float_to_bf16_bits(y);
  }
}

// Xylolabs TP4, [rank, row, 768]. Only immutable scale vectors may be
// read while the quarter gather is finishing. Reduce Q and KV side by
// side, with the same order of adds inside each reduction as the general
// kernel. The unused tail of rank 2 is never read.
__global__ void glm_quarter_norm_kernel(const uint16_t* qkv, uint16_t* q, uint16_t* kv,
                                        const uint16_t* qw, const uint16_t* kvw, float eps) {
  dgpp_pdl_preamble();
  const int tid = threadIdx.x, r = blockIdx.x;
  uint16_t scale[10];
#pragma unroll
  for (int i = 0; i < 8; ++i) scale[i] = qw[i * 256 + tid];
#pragma unroll
  for (int i = 0; i < 2; ++i) scale[i + 8] = kvw[i * 256 + tid];
  dgpp_pdl_wait();
  __shared__ float red[2][8], inv[2];
  float value[10], sum[2] = {};
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int rank = i < 8 ? i / 3 : 3;
    const int col = i < 8 ? i % 3 : i - 8;
    value[i] = bf16_bits_to_float(qkv[(rank * gridDim.x + r) * 768 + col * 256 + tid]);
    sum[i >= 8] += value[i] * value[i];
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float s = warp_sum(sum[j]);
    if ((tid & 31) == 0) red[j][tid >> 5] = s;
  }
  __syncthreads();
  if (tid < 2) {
    float s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += red[tid][i];
    inv[tid] = rsqrtf(s / (tid == 0 ? 2048 : 512) + eps);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    auto* out = i < 8 ? q + r * 2048 + i * 256 : kv + r * 512 + (i - 8) * 256;
    out[tid] = float_to_bf16_bits(value[i] * inv[i >= 8] * bf16_bits_to_float(scale[i]));
  }
}

template <bool Quartered, bool Exl = false>
__global__ void fused_qkv_rmsnorm_kernel(const uint16_t* qkv, int64_t row_stride,
                                         uint16_t* q_c, uint16_t* kv_c, int q_dim,
                                         int kv_dim, const uint16_t* q_w,
                                         const uint16_t* kv_w, float eps) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  // TP4 GLM gather is [rank, row, 656]. Read it in place, keeping the
  // reduction order of the ordinary [row, 2624] projection.
  const auto element = [&](int d) {
    if constexpr (Exl) {
      // The fourth rank owns KV-A. Rank 2 ends with an unused 256-wide tail.
      const int rank = d < 2048 ? d / 768 : 3;
      return qkv[(rank * gridDim.x + r) * 768 + (rank == 3 ? d - 2048 : d % 768)];
    }
    if constexpr (Quartered) return qkv[((d / 656) * gridDim.x + r) * 656 + d % 656];
    return qkv[r * row_stride + d];
  };
  __shared__ float red[32];
  __shared__ float inv[2];
  float ss = 0.0f;
  for (int d = threadIdx.x; d < q_dim; d += blockDim.x) {
    const float v = bf16_bits_to_float(element(d));
    ss += v * v;
  }
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < (int)((blockDim.x + 31) / 32); ++i) t += red[i];
    inv[0] = rsqrtf(t / q_dim + eps);
  }
  // red is reused for the kv-half partials only after thread 0 has read it.
  __syncthreads();
  ss = 0.0f;
  for (int d = threadIdx.x; d < kv_dim; d += blockDim.x) {
    const float v = bf16_bits_to_float(element(q_dim + d));
    ss += v * v;
  }
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < (int)((blockDim.x + 31) / 32); ++i) t += red[i];
    inv[1] = rsqrtf(t / kv_dim + eps);
  }
  __syncthreads();
  for (int d = threadIdx.x; d < q_dim; d += blockDim.x)
    q_c[r * q_dim + d] = float_to_bf16_bits(
        bf16_bits_to_float(element(d)) * inv[0] * bf16_bits_to_float(q_w[d]));
  for (int d = threadIdx.x; d < kv_dim; d += blockDim.x)
    kv_c[r * kv_dim + d] =
        float_to_bf16_bits(bf16_bits_to_float(element(q_dim + d)) * inv[1] *
                           bf16_bits_to_float(kv_w[d]));
}

// ---------------------------------------------------------------------
// Index cache + tail machinery
// ---------------------------------------------------------------------

// Shared compression tail: bf16 round -> Hadamard-128 -> bf16 round ->
// absmax fp8 quant, writing the fp8 row and its power-of-two scale.
// xs (smem, [dim]) holds the per-dim softmax-weighted sum on entry.
__device__ inline void compress_write_quant(float* xs, uint8_t* slot_k,
                                            float* slot_scale, int dim) {
  __shared__ float red[32];
  fwht128_smem(xs);
  if (threadIdx.x < 128)
    xs[threadIdx.x] =
        bf16_bits_to_float(float_to_bf16_bits(xs[threadIdx.x]));
  __syncthreads();
  float absmax = (threadIdx.x < dim) ? fabsf(xs[threadIdx.x]) : 0.0f;
  absmax = block_max(absmax, red);
  absmax = fmaxf(absmax, kAbsmaxFloor);
  const float scale = next_pow2_dev(absmax * (1.0f / kFp8Max));
  if (threadIdx.x == 0) *slot_scale = scale;
  if (threadIdx.x < dim)
    slot_k[threadIdx.x] = float_to_fp8_e4m3_bits(xs[threadIdx.x] / scale);
}

__global__ void kpool_compress_write_kernel(
    const uint16_t* k, int64_t k_stride, const uint16_t* gate,
    int64_t gate_stride, const float* ape, const int32_t* block_table,
    int pools_per_block, int64_t first_pool, int n_pools, uint8_t* index_k,
    float* index_scale, int kpool, int dim) {
  dgpp_pdl_wait();
  const int i = blockIdx.x;
  if (i >= n_pools) return;
  const int64_t pool = first_pool + i;
  const int32_t blk = block_table[pool / pools_per_block];
  const int64_t slot =
      int64_t(blk) * pools_per_block + (pool % pools_per_block);

  extern __shared__ float xs[];  // [dim]
  const int d = threadIdx.x;
  float scores[8];
  float maxs = -INFINITY;
  // kpool 1 (the full model): no gate, no positional bias — the softmax
  // over one slot is exactly 1 and the entry is the token's key.
  if (d < dim) {
    for (int s = 0; s < kpool; ++s) {
      const float g = gate ? bf16_bits_to_float(gate[int64_t(i * kpool + s) * gate_stride + d])
                           : 0.0f;
      const float score = g + (ape ? ape[int64_t(s) * dim + d] : 0.0f);
      scores[s] = score;
      maxs = fmaxf(maxs, score);
    }
  }
  float acc = 0.0f;
  float denom = 0.0f;
  if (d < dim) {
    for (int s = 0; s < kpool; ++s) {
      const float prob = expf(scores[s] - maxs);
      denom += prob;
      acc +=
          bf16_bits_to_float(k[int64_t(i * kpool + s) * k_stride + d]) * prob;
    }
    xs[d] = acc / denom;
  }
  __syncthreads();
  compress_write_quant(xs, index_k + slot * dim, index_scale + slot, dim);
}

__global__ void kpool_tail_seed_kernel(const uint16_t* k, int64_t k_stride,
                                       const uint16_t* gate,
                                       int64_t gate_stride,
                                       const int32_t* req_ids,
                                       const int64_t* pos, int64_t tokens,
                                       uint16_t* tail, int kpool, int dim) {
  dgpp_pdl_wait();
  const int64_t i = blockIdx.x;
  if (i >= tokens) return;
  const int32_t req = req_ids[i];
  const int64_t p = pos[i];
  if (p < 0) return;
  // Seed iff the token kpool ahead is the same request still in this batch
  // (the reference's ahead-check): only the request's last kpool tokens
  // survive in the ring. The ahead index is arithmetically clamped — the
  // compiler speculates both ternary arms' loads past any bounds check, and
  // a speculated OOB read of garbage would corrupt the seeding decision.
  const int64_t ahead_idx = min(i + kpool, tokens - 1);
  const bool ahead_in_batch = (i + kpool < tokens);
  const bool ahead_same = ahead_in_batch &&
                          req_ids[ahead_idx] == req &&
                          pos[ahead_idx] >= 0;
  if (ahead_same) return;
  const int slot = int(p % kpool);
  const int64_t kbase = (int64_t(req) * 2 * kpool + slot) * dim;
  const int64_t gbase = (int64_t(req) * 2 * kpool + kpool + slot) * dim;
  const int d = threadIdx.x;
  if (d < dim) {
    tail[kbase + d] = k[i * k_stride + d];
    tail[gbase + d] = gate ? gate[i * gate_stride + d] : uint16_t(0);
  }
}

__global__ void kpool_decode_update_kernel(
    const uint16_t* k, int64_t k_stride, const uint16_t* gate,
    int64_t gate_stride, const float* ape, const int32_t* req_ids,
    const int64_t* pos, const int32_t* req_spans,
    const int32_t* block_tables,
    int blocks_per_request, uint16_t* tail, uint8_t* index_k,
    float* index_scale, int pools_per_block, int kpool, int dim,
    uint16_t* tail_snapshots) {
  dgpp_pdl_wait();
  const int span = blockIdx.x;
  const int t0 = req_spans[span * 2];
  const int t1 = t0 + req_spans[span * 2 + 1];
  int first_real = t0;
  while (first_real < t1 && pos[first_real] < 0) ++first_real;
  if (first_real == t1) return;
  const int req = req_ids[first_real];
  const int d = threadIdx.x;
  extern __shared__ float xs[];  // [dim]
  const int ring_elems = 2 * kpool * dim;

  for (int t = t0; t < t1; ++t) {
    const int64_t p = pos[t];
    if (p < 0) continue;  // uniform across threads (p is batch metadata)
    const int slot = int(p % kpool);
    const bool completing = (slot == kpool - 1);

    if (completing) {
      // The pool spans [p-kpool+1, p]; ring slot of member s is
      // (pool_start+s) % kpool; the current token overrides its own slot
      // (which still holds one pool's stale stash — the reference's
      // is_current rule).
      const int64_t pool_start = p - (kpool - 1);
      float scores[8];
      float maxs = -INFINITY;
      if (d < dim) {
        for (int s = 0; s < kpool; ++s) {
          const int ring = int((pool_start + s) % kpool);
          float g = 0.0f;
          if (gate)
            g = (s == kpool - 1)
                    ? bf16_bits_to_float(gate[int64_t(t) * gate_stride + d])
                    : bf16_bits_to_float(
                          tail[(int64_t(req) * 2 * kpool + kpool + ring) * dim +
                               d]);
          const float score = g + (ape ? ape[int64_t(s) * dim + d] : 0.0f);
          scores[s] = score;
          maxs = fmaxf(maxs, score);
        }
      }
      float acc = 0.0f;
      float denom = 0.0f;
      if (d < dim) {
        for (int s = 0; s < kpool; ++s) {
          const int ring = int((pool_start + s) % kpool);
          const float kk =
              (s == kpool - 1)
                  ? bf16_bits_to_float(k[int64_t(t) * k_stride + d])
                  : bf16_bits_to_float(
                        tail[(int64_t(req) * 2 * kpool + ring) * dim + d]);
          const float prob = expf(scores[s] - maxs);
          denom += prob;
          acc += kk * prob;
        }
        xs[d] = acc / denom;
      }
      __syncthreads();
      const int64_t pool = p / kpool;
      const int32_t blk = block_tables[int64_t(req) * blocks_per_request +
                                       pool / pools_per_block];
      const int64_t phys =
          int64_t(blk) * pools_per_block + (pool % pools_per_block);
      compress_write_quant(xs, index_k + phys * dim, index_scale + phys, dim);
      __syncthreads();  // ring reads done; the stash may overwrite
    }

    // Stash AFTER the completion read (ordering pinned by the reference).
    if (d < dim) {
      tail[(int64_t(req) * 2 * kpool + slot) * dim + d] =
          k[int64_t(t) * k_stride + d];
      tail[(int64_t(req) * 2 * kpool + kpool + slot) * dim + d] =
          gate ? gate[int64_t(t) * gate_stride + d] : uint16_t(0);
    }
    // Speculative rows: the ring after batch row t is the state to restore
    // if rows > t are rejected (the last row's ring stays in place). The
    // ring is the one non-idempotent DSA write — latent rows and completed
    // pools are positional and a rewound position simply overwrites them.
    if (tail_snapshots && t + 1 < t1) {
      __syncthreads();  // every thread's stash is visible before the copy
      const uint16_t* ring = tail + int64_t(req) * ring_elems;
      uint16_t* snap = tail_snapshots + int64_t(t) * ring_elems;
      for (int e = threadIdx.x; e < ring_elems; e += blockDim.x)
        snap[e] = ring[e];
    }
  }
}

__device__ __forceinline__ int64_t latent_physical_slot(
    const int32_t* req_ids, const int64_t* pos, const int32_t* block_tables,
    int blocks_per_request, int block_tokens, int64_t i) {
  const int64_t p = pos[i];
  if (p < 0) return -1;
  const int32_t req = req_ids[i];
  const int32_t blk =
      block_tables[int64_t(req) * blocks_per_request + p / block_tokens];
  return int64_t(blk) * block_tokens + (p % block_tokens);
}

// The bf16 rope tail after the row's payload (rope a multiple of 8; the
// payload's byte length a multiple of 16 in every format).
__device__ __forceinline__ void latent_append_tail(const uint16_t* rope_rows,
                                                   int rope, int64_t i,
                                                   uint8_t* row_tail) {
  if (rope <= 0) return;
  const uint4* s4 = reinterpret_cast<const uint4*>(rope_rows + i * rope);
  uint4* d4 = reinterpret_cast<uint4*>(row_tail);
  for (int j = threadIdx.x; j < rope / 8; j += blockDim.x) d4[j] = s4[j];
}

__global__ void latent_append_kernel(const uint16_t* latent_rows,
                                     const int32_t* req_ids,
                                     const int64_t* pos,
                                     const int32_t* block_tables,
                                     int blocks_per_request, int block_tokens,
                                     uint8_t* latent_cache, int kv_lora,
                                     size_t row_bytes, const uint16_t* rope_rows,
                                     int rope) {
  dgpp_pdl_wait();
  const int64_t i = blockIdx.x;
  const int64_t phys = latent_physical_slot(req_ids, pos, block_tables,
                                            blocks_per_request, block_tokens, i);
  if (phys < 0) return;
  uint8_t* row = latent_cache + phys * int64_t(row_bytes);
  const uint4* s4 = reinterpret_cast<const uint4*>(latent_rows + i * kv_lora);
  uint4* d4 = reinterpret_cast<uint4*>(row);
  for (int j = threadIdx.x; j < kv_lora / 8; j += blockDim.x) d4[j] = s4[j];
  latent_append_tail(rope_rows, rope, i, row + size_t(kv_lora) * 2);
}

// The row's absmax across the block's threads (max is exact and
// order-free, so the reduction is deterministic by construction).
constexpr int kLatentAppendThreads = 128;
__device__ __forceinline__ float latent_block_absmax(float mine, float* red) {
  red[threadIdx.x] = mine;
  __syncthreads();
  for (int s = kLatentAppendThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
    __syncthreads();
  }
  return red[0];
}

// fp8: thread t quantizes elements [8t, 8t+8) (kv_lora <= 1024, a
// multiple of 8 — validate_config's pin) with the row's scale.
__global__ void latent_append_fp8_kernel(const uint16_t* latent_rows,
                                         const int32_t* req_ids,
                                         const int64_t* pos,
                                         const int32_t* block_tables,
                                         int blocks_per_request,
                                         int block_tokens, uint8_t* latent_cache,
                                         float* latent_scale, int kv_lora,
                                         size_t row_bytes, const uint16_t* rope_rows,
                                         int rope) {
  dgpp_pdl_wait();
  __shared__ float red[kLatentAppendThreads];
  const int64_t i = blockIdx.x;
  const int64_t phys = latent_physical_slot(req_ids, pos, block_tables,
                                            blocks_per_request, block_tokens, i);
  if (phys < 0) return;
  uint8_t* row = latent_cache + phys * int64_t(row_bytes);
  latent_append_tail(rope_rows, rope, i, row + size_t(kv_lora));
  const int e0 = threadIdx.x * 8;
  const bool active = e0 < kv_lora;
  float v[8];
  float amax = 0.0f;
  if (active) {
    const uint4 raw = *reinterpret_cast<const uint4*>(latent_rows + i * kv_lora + e0);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = bf16_bits_to_float(static_cast<uint16_t>(w[j] & 0xFFFFu));
      v[2 * j + 1] = bf16_bits_to_float(static_cast<uint16_t>(w[j] >> 16));
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
  }
  const LatentFp8Scale s = latent_fp8_row_scale(latent_block_absmax(amax, red));
  if (threadIdx.x == 0) latent_scale[phys] = s.scale;
  if (!active) return;
  uint2 packed;
  packed.x = 0;
  packed.y = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    packed.x |= static_cast<uint32_t>(latent_fp8_encode(v[j], s.inv)) << (8 * j);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    packed.y |= static_cast<uint32_t>(latent_fp8_encode(v[4 + j], s.inv)) << (8 * j);
  *reinterpret_cast<uint2*>(row + e0) = packed;
}

// fp4: thread b quantizes block b (16 elements) with its own e4m3 scale in
// units of the row scale (kv_lora <= 2048, a multiple of 16).
__global__ void latent_append_fp4_kernel(const uint16_t* latent_rows,
                                         const int32_t* req_ids,
                                         const int64_t* pos,
                                         const int32_t* block_tables,
                                         int blocks_per_request,
                                         int block_tokens, uint8_t* latent_cache,
                                         float* latent_scale, int kv_lora,
                                         size_t cache_row_bytes,
                                         const uint16_t* rope_rows, int rope) {
  dgpp_pdl_wait();
  __shared__ float red[kLatentAppendThreads];
  const int64_t i = blockIdx.x;
  const int64_t phys = latent_physical_slot(req_ids, pos, block_tables,
                                            blocks_per_request, block_tokens, i);
  if (phys < 0) return;
  const int b = threadIdx.x;
  const int e0 = b * kLatentFp4Block;
  const bool active = e0 < kv_lora;
  float v[kLatentFp4Block];
  float bmax = 0.0f;
  if (active) {
    const uint4* src = reinterpret_cast<const uint4*>(latent_rows + i * kv_lora + e0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 raw = src[h];
      const uint32_t* w = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[8 * h + 2 * j] = bf16_bits_to_float(static_cast<uint16_t>(w[j] & 0xFFFFu));
        v[8 * h + 2 * j + 1] = bf16_bits_to_float(static_cast<uint16_t>(w[j] >> 16));
        bmax = fmaxf(bmax, fmaxf(fabsf(v[8 * h + 2 * j]), fabsf(v[8 * h + 2 * j + 1])));
      }
    }
  }
  const LatentFp4RowScale s = latent_fp4_row_scale(latent_block_absmax(bmax, red));
  if (threadIdx.x == 0) latent_scale[phys] = s.scale;
  const size_t row_bytes = latent_row_bytes(LatentFormat::kFp4, kv_lora);  // the payload
  uint8_t* row = latent_cache + phys * static_cast<int64_t>(cache_row_bytes);
  latent_append_tail(rope_rows, rope, i, row + row_bytes);
  const size_t scale_off = latent_fp4_scale_offset(kv_lora);
  // The row's alignment padding: written once so no byte of a row the block
  // copies is ever uninitialized (the initcheck discipline).
  if (threadIdx.x == 0)
    for (size_t k = scale_off + static_cast<size_t>(kv_lora / kLatentFp4Block); k < row_bytes; ++k)
      row[k] = 0;
  if (!active) return;
  const uint8_t sc = latent_fp4_block_scale_code(bmax, s.inv);
  row[scale_off + static_cast<size_t>(b)] = sc;
  const float inv = latent_fp4_block_inv(latent_fp4_block_scale(sc, s.scale));
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) w0 |= static_cast<uint32_t>(latent_fp4_encode(v[j], inv)) << (4 * j);
#pragma unroll
  for (int j = 0; j < 8; ++j) w1 |= static_cast<uint32_t>(latent_fp4_encode(v[8 + j], inv)) << (4 * j);
  *reinterpret_cast<uint32_t*>(row + (e0 >> 1)) = w0;
  *reinterpret_cast<uint32_t*>(row + (e0 >> 1) + 4) = w1;
}

// fp8_block: thread t quantizes elements [8t, 8t+8) with the e8m0 scale of
// its 32-element group (four consecutive lanes; kv_lora <= 1024, a
// multiple of 32) — the reference's act_quant(block 32, ue8m0) bitwise.
// One row's fp8-block append (the kernel's body, 2026-10-20: the decode
// tail kernel below runs it behind the row's rope and slot work).
__device__ __forceinline__ void latent_append_fp8block_row(const uint16_t* latent_rows, const int32_t* req_ids,
                                                           const int64_t* pos, const int32_t* block_tables,
                                                           int blocks_per_request, int block_tokens,
                                                           uint8_t* latent_cache, int kv_lora, size_t cache_row_bytes,
                                                           const uint16_t* rope_rows, int rope, int64_t i) {
  const int64_t phys = latent_physical_slot(req_ids, pos, block_tables,
                                            blocks_per_request, block_tokens, i);
  if (phys < 0) return;
  const size_t row_bytes = latent_row_bytes(LatentFormat::kFp8Block, kv_lora);  // the payload
  uint8_t* row = latent_cache + phys * static_cast<int64_t>(cache_row_bytes);
  latent_append_tail(rope_rows, rope, i, row + row_bytes);
  const size_t scale_off = latent_fp8_block_scale_offset(kv_lora);
  if (threadIdx.x == 0)
    for (size_t k = scale_off + static_cast<size_t>(kv_lora / kLatentFp8BlockGroup); k < row_bytes; ++k)
      row[k] = 0;
  const int e0 = threadIdx.x * 8;
  const bool active = e0 < kv_lora;
  float v[8];
  float amax = 0.0f;
  if (active) {
    const uint4 raw = *reinterpret_cast<const uint4*>(latent_rows + i * kv_lora + e0);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[2 * j] = bf16_bits_to_float(static_cast<uint16_t>(w[j] & 0xFFFFu));
      v[2 * j + 1] = bf16_bits_to_float(static_cast<uint16_t>(w[j] >> 16));
      amax = fmaxf(amax, fmaxf(fabsf(v[2 * j]), fabsf(v[2 * j + 1])));
    }
  }
  // The group's absmax across its four lanes (exact, order-free).
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  if (!active) return;
  const uint8_t sb = latent_fp8_block_scale_byte(amax);
  if ((threadIdx.x & 3) == 0) row[scale_off + static_cast<size_t>(e0 / kLatentFp8BlockGroup)] = sb;
  const float inverse = e8m0_byte_to_float(254 - sb);
  *reinterpret_cast<uint2*>(row + e0) =
      make_uint2(encode_e4m3_four(v, inverse), encode_e4m3_four(v + 4, inverse));
}

__global__ void latent_append_fp8block_kernel(const uint16_t* latent_rows,
                                              const int32_t* req_ids,
                                              const int64_t* pos,
                                              const int32_t* block_tables,
                                              int blocks_per_request,
                                              int block_tokens, uint8_t* latent_cache,
                                              int kv_lora, size_t cache_row_bytes,
                                              const uint16_t* rope_rows, int rope) {
  dgpp_pdl_wait();
  latent_append_fp8block_row(latent_rows, req_ids, pos, block_tables, blocks_per_request, block_tokens, latent_cache,
                             kv_lora, cache_row_bytes, rope_rows, rope, blockIdx.x);
}

// The decode walk's tail behind the q projection, one block per row
// (2026-10-20): the q rope (rope_apply_kernel's per-pair math), the row's
// ring slot (ring_slot_positions_kernel), its window slot list
// (window_slots_decode_kernel), its entry position when the layer has a
// ratio (entry_positions_kernel), then the latent row's fp8-block append
// into the ring at that slot — five launches of 1-4 us whose bodies are
// these, element for element in the same order: bitwise each kernel's.
__global__ void __launch_bounds__(256) decode_tail_fp8block_kernel(
    uint16_t* q, int64_t q_row_stride, int64_t q_head_stride, int q_heads, int q_half, const int64_t* pos,
    const float* inv_freq, int64_t* slots, int ring_slots, int window, int32_t* wlist, int32_t* wcounts,
    int64_t* entry_out, int ratio, const uint16_t* kv_rows, const int32_t* req_ids, const int32_t* ring_table,
    uint8_t* ring, int kv_lora, size_t cache_row_bytes) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const int64_t p = pos[r];
  if (p >= 0) {
    for (int idx = threadIdx.x; idx < q_heads * q_half; idx += blockDim.x) {
      const int i = idx % q_half;
      const int h = idx / q_half;
      uint16_t* v = q + r * q_row_stride + int64_t(h) * q_head_stride + 2 * i;
      const float ang = __fmul_rn(float(p), inv_freq[i]);
      const float c = cosf(ang);
      const float sn = sinf(ang);
      const float x0 = bf16_bits_to_float(v[0]), x1 = bf16_bits_to_float(v[1]);
      v[0] = float_to_bf16_bits(x0 * c - x1 * sn);
      v[1] = float_to_bf16_bits(x1 * c + x0 * sn);
    }
  }
  if (threadIdx.x == 0) {
    slots[r] = p < 0 ? -1 : p % ring_slots;
    if (entry_out != nullptr) entry_out[r] = p < 0 ? -1 : (p + 1) / ratio - 1;
  }
  {
    const int n = p < 0 ? 0 : int(min(int64_t(window), p + 1));
    for (int k = threadIdx.x; k < window; k += blockDim.x) {
      const int64_t qp = p - (n - 1) + k;  // ascending positions
      wlist[r * window + k] = k < n ? int32_t(qp % ring_slots) : -1;
    }
    if (threadIdx.x == 0) wcounts[r] = n;
  }
  __syncthreads();  // the slot is written for the append's lookup
  latent_append_fp8block_row(kv_rows, req_ids, slots, ring_table, 1, ring_slots, ring, kv_lora, cache_row_bytes,
                             nullptr, 0, r);
}

// fp4_block: thread b quantizes block b (16 elements) with its own
// absolute e4m3 scale (kv_lora <= 2048, a multiple of 16) — the
// reference's fp4_act_quant(block 16, e4m3 scales) bitwise.
__global__ void latent_append_fp4block_kernel(const uint16_t* latent_rows,
                                              const int32_t* req_ids,
                                              const int64_t* pos,
                                              const int32_t* block_tables,
                                              int blocks_per_request,
                                              int block_tokens, uint8_t* latent_cache,
                                              int kv_lora, size_t cache_row_bytes,
                                              const uint16_t* rope_rows, int rope) {
  dgpp_pdl_wait();
  const int64_t i = blockIdx.x;
  const int64_t phys = latent_physical_slot(req_ids, pos, block_tables,
                                            blocks_per_request, block_tokens, i);
  if (phys < 0) return;
  const int b = threadIdx.x;
  const int e0 = b * kLatentFp4Block;
  const bool active = e0 < kv_lora;
  const size_t row_bytes = latent_row_bytes(LatentFormat::kFp4Block, kv_lora);  // the payload
  uint8_t* row = latent_cache + phys * static_cast<int64_t>(cache_row_bytes);
  latent_append_tail(rope_rows, rope, i, row + row_bytes);
  const size_t scale_off = latent_fp4_scale_offset(kv_lora);
  if (threadIdx.x == 0)
    for (size_t k = scale_off + static_cast<size_t>(kv_lora / kLatentFp4Block); k < row_bytes; ++k)
      row[k] = 0;
  if (!active) return;
  float v[kLatentFp4Block];
  float bmax = 0.0f;
  const uint4* src = reinterpret_cast<const uint4*>(latent_rows + i * kv_lora + e0);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 raw = src[h];
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[8 * h + 2 * j] = bf16_bits_to_float(static_cast<uint16_t>(w[j] & 0xFFFFu));
      v[8 * h + 2 * j + 1] = bf16_bits_to_float(static_cast<uint16_t>(w[j] >> 16));
      bmax = fmaxf(bmax, fmaxf(fabsf(v[8 * h + 2 * j]), fabsf(v[8 * h + 2 * j + 1])));
    }
  }
  const uint8_t sc = latent_fp4_block_scale_code_abs(bmax);
  row[scale_off + static_cast<size_t>(b)] = sc;
  const float S = latent_fp4_block_scale_abs(sc);
  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) w0 |= static_cast<uint32_t>(latent_fp4_block_encode_abs(v[j], S)) << (4 * j);
#pragma unroll
  for (int j = 0; j < 8; ++j) w1 |= static_cast<uint32_t>(latent_fp4_block_encode_abs(v[8 + j], S)) << (4 * j);
  *reinterpret_cast<uint32_t*>(row + (e0 >> 1)) = w0;
  *reinterpret_cast<uint32_t*>(row + (e0 >> 1) + 4) = w1;
}

__global__ void gather_index_pools_kernel(const int32_t* block_table,
                                          int pools_per_block,
                                          const uint8_t* index_k,
                                          const float* index_scale,
                                          int64_t n_pools, uint8_t* out_k,
                                          float* out_scale, int dim) {
  dgpp_pdl_wait();
  const int64_t j = blockIdx.x;
  if (j >= n_pools) return;
  const int32_t blk = block_table[j / pools_per_block];
  const int64_t slot =
      int64_t(blk) * pools_per_block + (j % pools_per_block);
  const uint4* s = reinterpret_cast<const uint4*>(index_k + slot * dim);
  uint4* d = reinterpret_cast<uint4*>(out_k + j * dim);
  for (int i = threadIdx.x; i < dim / 16; i += blockDim.x) d[i] = s[i];
  if (threadIdx.x == 0) out_scale[j] = index_scale[slot];
}

// ---------------------------------------------------------------------
// Selection kernels
// ---------------------------------------------------------------------

template <bool kRelu>
struct PrefillKeyFn {
  static constexpr bool kWarpCooperative = true;  // warp computes one pool
  const float* dot;       // [rows * heads, dot_stride]
  const float* w_folded;  // [rows, heads]
  const float* k_scale;   // [n_pools]
  int64_t dot_stride;
  int heads;
  int row;

  __device__ uint64_t operator()(int64_t pool) const {
    const int lane = threadIdx.x & 31;
    float dv = dot[int64_t(row * heads + lane) * dot_stride + pool];
    if (kRelu) dv = fmaxf(dv, 0.0f);
    const float contrib = (w_folded[row * heads + lane] * k_scale[pool]) * dv;
    const float total = warp_sum(contrib);
    // ~sortable reverses the ascending float order: the smallest composite
    // key is then the HIGHEST logit (ties -> lower pool index from the idx
    // bits). Without the inversion the selection picks the worst pools.
    return (uint64_t(~sortable_f32_dev(total)) << kIdxBits) | uint64_t(pool);
  }
};

// Decode select (rewritten 2026-09-06): every block scores its stripe of
// each row's visible pools and publishes the composite keys to a global
// row (keys_ws) together with a coarse histogram of the keys' top radix
// digit; the last block to finish (a ticket on counter_ws) finds the
// select_k-th smallest key by radix refinement over that histogram — one
// pass over the row's keys per further digit, stopping when the boundary
// digit's bin holds at most kSelectStopCandidates keys — marks the keys
// below the boundary in the row's bitmap (the workspace's third region: a
// bit a pool), ranks only the boundary bin's keys and adds the chosen
// ones' bits, then writes the pool ids out of the bitmap by a prefix
// count, in order by construction (2026-11-14; until then the keys went
// to a shared-memory array in arrival order and the expansion rank-sorted
// their ids), and expands.
// The selection is a set under a total order (the key), so it is the
// streaming top-k's set bit for bit. What it replaces: a 2048-key bitonic
// sort per block per tile regardless of the stripe, and a serial merge of
// grid x select_k partials in the last block — 570-830 us at 4K-32K tokens
// on the 16-block grid, the decode step's only context-scaled kernel.
//
// The select counter's reset is a KERNEL, not cudaMemsetAsync. A memset
// node in the captured decode graph executes on the copy-engine queue, an
// in-order queue shared by every stream in the process; a queued node's
// dependency wait blocks everything behind it. In a one-process multi-rank
// world (the loopback gates) a peer rank's queued post-collective memset
// held this reset behind it while that peer's collective spun waiting on
// ours — the batched-MTP graph stall (docs/batched_mtp_graph_stall.md).
// Kernel nodes never share that queue; the graph engine rejects any
// non-kernel node at capture. The histogram rows reset the same way: the
// last block zeroes them after consuming them.
__global__ void select_counter_reset_kernel(int32_t* counter, int32_t* hist_rows,
                                            int hist_words) {
  dgpp_pdl_wait();
  if (threadIdx.x < 2) counter[threadIdx.x] = 0;
  // The rows' histograms start at zero every call: the
  // workspace is not zeroed at allocation, and a row's histogram used to
  // sit at a call-dependent offset (see dsa_select_decode).
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hist_words;
       i += gridDim.x * blockDim.x)
    hist_rows[i] = 0;
}

constexpr int kSelectRadixBits = 10;  // 1024 bins: 4 KB of smem, two blocks per SM
constexpr int kSelectHistBins = 1 << kSelectRadixBits;
// The key's live bits: the 32-bit inverted sortable logit above kIdxBits
// of pool index; the first radix digit sits just below.
constexpr int kSelectKeyBits = 32 + kIdxBits;
constexpr int kSelectTopShift = kSelectKeyBits - kSelectRadixBits;
// The boundary bin is sorted once it is this small (a 256-key bitonic sort
// is ~2 us; a further refinement pass costs a read of the row's keys).
constexpr int kSelectStopCandidates = 256;
constexpr int kSelectScan = 8;  // keys a thread of a phase-2 pass asks for together

// Phase stamps of the last block (globaltimer ns; thread 0; six stores per
// call): [0] entry, [1] phase 1 done, [2] phase 2 start, then accumulated
// over rows: [3] selection (histogram + refinement + gather + rank), [4]
// expansion. dsa_select_debug_phases reads them — the bench's breakdown.
__device__ unsigned long long g_select_phase[8];
__device__ __forceinline__ unsigned long long select_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int select_digit(uint64_t key, int shift, int bits) {
  return int((key >> shift) & ((1u << bits) - 1u));
}

// The bin of the block-shared histogram (kSelectHistBins, smem) holding
// the `remaining`-th smallest key, and the count below it: a chunk sum per
// thread, a block scan, one thread walks its chunk. Uniform on return.
template <bool LargeBlock = false>
__device__ inline void select_find_bin(const int32_t* hist, int remaining,
                                       int* s_bin, int* s_below) {
  __shared__ int warp_tot[LargeBlock ? 32 : 8];
  const int per = kSelectHistBins / int(blockDim.x);
  const int t0 = int(threadIdx.x) * per;
  int sum = 0;
  for (int i = 0; i < per; ++i) sum += hist[t0 + i];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = sum;
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) warp_tot[warp] = incl;
  if (threadIdx.x == 0) *s_bin = -1;
  __syncthreads();
  int wbase = 0;
  if constexpr (LargeBlock)
    wbase = __reduce_add_sync(0xffffffffu, lane < warp ? warp_tot[lane] : 0);
  else
    for (int wi = 0; wi < warp; ++wi) wbase += warp_tot[wi];
  const int excl = wbase + incl - sum;
  if (excl < remaining && remaining <= excl + sum) {
    int cum = excl;
    for (int i = 0; i < per; ++i) {
      const int h = hist[t0 + i];
      if (cum < remaining && remaining <= cum + h) {
        *s_bin = t0 + i;
        *s_below = cum;
        break;
      }
      cum += h;
    }
  }
  __syncthreads();
}

// The decode select's anomaly record (2026-09-06): a phase-2 fill whose
// scan disagreed with the histogram (defs != lower, or the boundary bin
// short of `remaining`), the first one's accounting and a count;
// dsa_select_anomalies() reads and clears it.
__device__ unsigned long long g_select_anomaly_count = 0;
__device__ long long g_select_anomaly[6] = {0, 0, 0, 0, 0, 0};
__device__ __forceinline__ void select_anomaly_record(int64_t visible, int lower,
                                                      int n_def, int remaining,
                                                      int cnt, int n_cand) {
  if (atomicAdd(&g_select_anomaly_count, 1ull) == 0ull) {
    g_select_anomaly[0] = visible;
    g_select_anomaly[1] = lower;
    g_select_anomaly[2] = n_def;
    g_select_anomaly[3] = remaining;
    g_select_anomaly[4] = cnt;
    g_select_anomaly[5] = n_cand;
    __threadfence();
  }
}

// ---- the decode select's scoring, on the tensor cores -----------------------
// An entry's logit is 32 or 64 heads x 128 dims of e4m3 codes against the
// row's q. Until 2026-11-15 the 32-head indexers (GLM-5.3, GLM-5.3-Flash,
// DeepSeek-V4) scored with a scalar chain, 128 separate multiply-adds a
// head a lane: 4.3 us per 1K tokens of context at two rows, 146 us of a
// 191 us launch at 32K tokens, 22 launches a pass on GLM-5.3 — the part of
// a decode pass that grows with the context.
//
// 32 heads: the prefill select's own arithmetic, instruction for
// instruction (prefill_fused_score_keys_kernel): the dots as
// mma.m16n8k32 e4m3 x e4m3 -> f32 on the staged codes, A the row's 32
// heads, B a tile's pools, four k steps; each head's dot clamped (relu),
// times (w * scale); the head sum folded at offsets 16 and 8 in a lane's
// registers and 4, 2, 1 between lanes. A decode step therefore scores an
// entry to the same bits as a prefill tile does, and selects the same
// tokens from the same state. Against the chain the scores agree to the
// fp32 sums' rounding (both are within 1.3e-7 of a row's score range of the
// exact logit), not bit for bit: entries that tie that closely at the
// selection's boundary can trade places.
//
// 64 heads (DeepSeek-V4-Flash, 2026-10-01): a warp scores a 16-entry tile
// widened exactly from e4m3 to f16 (cvt e4m3x2 -> f16x2), mma.m16n8k16
// f16 -> f32 — A the tile's 16 keys, B eight heads, eight k steps per head
// tile, eight head tiles; the head sum a fixed order (within a lane the two
// heads in index order, the head tiles in order, then the quad's lanes
// pairwise).
//
// Either way a score is its entry's alone: every rank and every replay
// derives the same keys, whatever the launch's grid or rows.
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t two) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3);
  return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}
__device__ __forceinline__ void mma_f16_16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                              uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int kMmaSelTile = 16;                                     // entries per warp tile
constexpr int kMmaSelWarps = 8;                                     // the kernel's 256 threads
constexpr size_t kMmaSelTileBytes = size_t(kMmaSelTile) * 128 * 2;  // a tile's keys as f16
// The scoring's shared memory: the current row's q as f16 [heads][128], the
// warps' key tiles and their scales.
constexpr size_t select_mma_q_bytes(int heads) { return size_t(heads) * 128 * 2; }
constexpr size_t kMmaSelKeyBytes = kMmaSelWarps * (kMmaSelTileBytes + kMmaSelTile * sizeof(float));
// The 32-head form's shared memory (the prefill kernel's layout): the
// row's q codes [32][kE4Stride] and, for each of the block's two four-warp
// groups, a tile of kE4Tile pools' codes [kE4Tile][kE4Stride] and their
// scales.
constexpr int kE4Stride = 144;  // a staged row: 128 codes and the ldmatrix rows' padding
constexpr int kE4Tile = 128;    // pools a four-warp group scores an iteration
constexpr int kE4Groups = 2;    // the block's 256 threads
constexpr size_t kE4QBytes = size_t(32) * kE4Stride;
constexpr size_t kE4GroupBytes = size_t(kE4Tile) * kE4Stride + kE4Tile * sizeof(float);
constexpr size_t kE4KeyBytes = kE4Groups * kE4GroupBytes;
// Rows of one request that score against the same staged tile (2026-11-16).
// A block used to score ONE row's stripe, so the rows of a request — a
// decode step's token and its drafts, a token apart in the same context —
// each read the whole index: three rows at 65K tokens of context were 25 MB
// of index a launch from DRAM for 8 MB of distinct bytes, and on the fabric
// (22 launches a pass, every layer's index evicted by the weights between
// its launches) a launch took 178 us against 96 us with the index resident.
// A block now stages a tile once and scores each of up to this many
// consecutive rows of the same request against it; the rows' share of the
// grid's blocks splits the request's context between them, so the scoring
// work a block does is what it was. The bound is shared memory: a row's q
// and a row's histogram a row, beside the tiles, within the block's 100 KB.
constexpr int kE4Share = 4;
constexpr int kWideShare = 2;  // the 64-head form: a row's q as f16 is 16 KB
constexpr int select_share_rows(bool wide) { return wide ? kWideShare : kE4Share; }
// The rows' histograms in phase 1 and, when they are flushed, one row's
// phase 2 (its histogram, the boundary bin's candidates, the ids) share
// the same bytes.
constexpr size_t select_tail_bytes(bool wide, int select_k) {
  const size_t p1 = size_t(select_share_rows(wide)) * kSelectHistBins * 4;
  const size_t p2 = size_t(kSelectHistBins) * 4 + size_t(kSelectStopCandidates) * 8 + size_t(select_k + 1) * 4;
  return p1 > p2 ? p1 : p2;
}

// Eight index heads occupy the N dimension of one m16n8k32 MMA.
// A warp scores 16 keys, retaining the query and weights through the scan.
// The reduction pairs heads 4 apart, then 2 and 1, just as the 32-head
// path would after summing its zero-padded upper heads.
constexpr int kIndexWarpBytes = 16 * kE4Stride;
// If the upper four heads are zero, the two halves of the MMA can
// score independent queries. Each query still uses its own four weights.
template <bool Paired, bool Wide>
__global__ void score_eight_kernel(const uint8_t* q, const float* weights, const int32_t* ids, const int64_t* pos,
                                   int rows, const int32_t* tables, int pages, const uint8_t* index, const float* scales,
                                   int block, int topk, uint32_t* scores, int64_t stride, int32_t* histograms) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int group = lane / 4, pair = lane % 4;
  constexpr int queries = Paired ? 2 : 1;
  constexpr int groups = Wide ? 8 : 4, kIndexGroup = groups * queries;
  // Consecutive queries of the same request divide up its stripes.
  // Share each load of the index, even across a partially padded prefix.
  const int row0 = blockIdx.y;
  const int id = ids[row0];
  int begin = row0, end = row0 + 1;
  while (begin % kIndexGroup && ids[begin - 1] == id) --begin;
  while (end % kIndexGroup && end < rows && ids[end] == id) ++end;
  const int n = end - begin;
  int visible = 0;
  int lengths[kIndexGroup]{};
#pragma unroll
  for (int j = 0; j < kIndexGroup; ++j) {
    if (j < n && pos[begin + j] >= topk) lengths[j] = int(pos[begin + j]) + 1;
    visible = max(visible, lengths[j]);
  }
  const int start = ((row0 - begin) * gridDim.x + blockIdx.x) * 128;
  if (start >= visible) return;
  const int32_t* table = tables + int64_t(id) * pages;
  __shared__ int32_t hist[kIndexGroup][kSelectHistBins];
  uint32_t query[groups][4][2];
  float w0[groups], w1[groups];
#pragma unroll
  for (int j = 0; j < kIndexGroup; ++j) {
    if (start >= lengths[j]) continue;
    for (int i = threadIdx.x; i < kSelectHistBins; i += blockDim.x) hist[j][i] = 0;
  }
  // The B fragment is distributed by lane / 4. Its output column
  // pairs (and therefore their weights) are distributed by lane % 4.
  constexpr int heads = 8 / queries;
#pragma unroll
  for (int j = 0; j < groups; ++j) {
    const int first = j * queries;
    if (start >= max(lengths[first], lengths[first + queries - 1])) continue;
    const int qr = begin + min(first + group / heads, n - 1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const auto* src = reinterpret_cast<const uint32_t*>(q + qr * 1024 + group % heads * 128 + k * 32);
      query[j][k][0] = src[pair];
      query[j][k][1] = src[pair + 4];
    }
    const int wr = begin + min(first + pair * 2 / heads, n - 1);
    w0[j] = weights[wr * 8 + pair * 2 % heads];
    w1[j] = weights[wr * 8 + pair * 2 % heads + 1];
  }
  __syncthreads();
  // The page length is a multiple of sixteen. A tile stays on one page.
  for (int base = start + warp * 16; base < visible; base += gridDim.x * n * 128) {
    const int first = table[base / block] * block + base % block;
    uint32_t fragments[4][4];
    if constexpr (Paired || Wide) {
      // Load the four 8 by 16 quadrants directly in ldmatrix order.
      // This leaves shared memory for eight independent histograms.
      const auto* src = reinterpret_cast<const uint32_t*>(index + int64_t(first + group) * 128) + pair;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        fragments[k][0] = src[k * 8];
        fragments[k][1] = src[8 * 32 + k * 8];
        fragments[k][2] = src[k * 8 + 4];
        fragments[k][3] = src[8 * 32 + k * 8 + 4];
      }
    } else {
      __shared__ __align__(16) uint8_t tiles[8 * kIndexWarpBytes];
      auto* tile = tiles + warp * kIndexWarpBytes;
      const int row = lane / 8, col = lane % 8 * 16;
#pragma unroll
      for (int i = 0; i < 16; i += 4)
        *reinterpret_cast<uint4*>(tile + (row + i) * kE4Stride + col) =
            *reinterpret_cast<const uint4*>(index + int64_t(first + row + i) * 128 + col);
      __syncwarp();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(
            tile + lane % 16 * kE4Stride + k * 32 + (lane / 16) * 16));
        auto& key = fragments[k];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(key[0]), "=r"(key[1]), "=r"(key[2]), "=r"(key[3]) : "r"(addr));
      }
    }
#pragma unroll
    for (int j = 0; j < groups; ++j) {
      const int row = j * queries;
      if (base >= max(lengths[row], lengths[row + queries - 1])) continue;
      const int target = row + pair * 2 / heads;
      float acc[4]{};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const auto& key = fragments[k];
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(key[0]), "r"(key[1]), "r"(key[2]), "r"(key[3]),
                       "r"(query[j][k][0]), "r"(query[j][k][1]));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = group + h * 8;
        const float scale = scales[first + r];
        float even = __fmul_rn(__fmul_rn(w0[j], scale), fmaxf(acc[2 * h], 0.f));
        float odd = __fmul_rn(__fmul_rn(w1[j], scale), fmaxf(acc[2 * h + 1], 0.f));
#pragma unroll
        for (int off = heads / 4; off; off >>= 1) {
          even = __fadd_rn(even, __shfl_xor_sync(0xffffffff, even, off));
          odd = __fadd_rn(odd, __shfl_xor_sync(0xffffffff, odd, off));
        }
        if (pair * 2 % heads == 0 && base + r < lengths[target]) {
          const float sum = __fadd_rn(__fadd_rn(even, odd), 0.f);
          const uint32_t score = ~sortable_f32_dev(sum);
          scores[(begin + target) * stride + base + r] = score;
          atomicAdd(&hist[target][score >> (32 - kSelectRadixBits)], 1);
        }
      }
    }
    if constexpr (!Paired && !Wide) __syncwarp();
  }
  __syncthreads();
  for (int j = 0; j < n; ++j) {
    if (start >= lengths[j]) continue;
    for (int i = threadIdx.x; i < kSelectHistBins; i += blockDim.x)
      if (hist[j][i]) atomicAdd(&histograms[(begin + j) * kSelectHistBins + i], hist[j][i]);
  }
}

// For a few long queries the single refinement block would reread
// hundreds of thousands of keys per radix digit. Use the score histogram
// to keep just the bins up to and including the one containing rank K.
// A later digit can only discard more of these keys. Preserve the full
// key, including the pool id, so arrival order cannot affect a tie.
constexpr int kCompactQueries = 8;
constexpr int kCompactMin = 131072;

__global__ void compact_eight_kernel(const int64_t* pos, int select_k, uint32_t* scores,
                                     int64_t stride, int32_t* histograms, uint32_t* bitmaps,
                                     int64_t bitmap_stride) {
  dgpp_pdl_wait();
  const int row = blockIdx.y;
  const int64_t visible = pos[row] + 1;
  if (visible < kCompactMin || visible <= select_k) return;
  __shared__ int hist[kSelectHistBins], bin, below;
  for (int i = threadIdx.x; i < kSelectHistBins; i += blockDim.x)
    hist[i] = histograms[row * kSelectHistBins + i];
  __syncthreads();
  select_find_bin(hist, select_k, &bin, &below);
  // A large tie or a flat distribution favors the original dense scan.
  if (bin < 0 || below + hist[bin] > visible / 4) return;
  // There is room in unused score and histogram rows for a compact
  // array of 64-bit keys and one counter per query.
  auto* keys = reinterpret_cast<uint64_t*>(scores + kCompactQueries * stride) + row * stride;
  auto* count = histograms + kCompactQueries * kSelectHistBins + row;
  const int start = blockIdx.x * blockDim.x + threadIdx.x;
  const int step = gridDim.x * blockDim.x;
  for (int p = start; p < (visible + 31) / 32; p += step)
    bitmaps[row * bitmap_stride + p] = 0;
  for (int p = start; p < visible; p += step) {
    const uint32_t score = scores[row * stride + p];
    if (int(score >> (32 - kSelectRadixBits)) <= bin) {
      const int i = atomicAdd(count, 1);
      keys[i] = (uint64_t(score) << kIdxBits) | uint64_t(p);
    }
  }
}

template <bool kRelu, bool kWide = false, bool kEight = false, bool kCompact = false>
__global__ __launch_bounds__(kEight ? 1024 : 256) void select_decode_kernel(
    const uint8_t* q_fp8, const float* w_folded, const int32_t* req_ids,
    const int64_t* pos, int rows, const int32_t* block_tables,
    int blocks_per_request, const uint8_t* index_k, const float* index_scale,
    int pools_per_block, int heads, int select_k, int kpool, int max_selected,
    int32_t* topk_out, int32_t* out_counts, uint64_t* keys_ws,
    int64_t keys_stride, int32_t* hist_ws, uint32_t* bitmap_ws,
    int64_t bitmap_stride, int32_t* counter_ws) {
  dgpp_pdl_wait();
  if constexpr (!kEight && !kWide) {
    // Decide across the entire grid before any block takes a ticket.
    if (heads == 32 && rows <= 8 && kpool == 1 && select_k == 2048 &&
        PositionGuard{pos, rows, select_k}.below_cutoff()) {
      if (blockIdx.x == 0) {
        const auto start = select_now();
        const int r = blockIdx.y, count = int(pos[r] + 1);
        if (threadIdx.x == 0) out_counts[r] = count;
        for (int i = threadIdx.x; i < max_selected; i += blockDim.x)
          topk_out[r * max_selected + i] = i < count ? i : -1;
        __syncthreads();
        if (r == 0 && threadIdx.x == 0) {
          const auto end = select_now();
          g_select_phase[0] = g_select_phase[1] = g_select_phase[2] = start;
          g_select_phase[3] = 0;
          g_select_phase[4] = end - start;
          g_select_phase[5] = end;
        }
      }
      return;
    }
  }
  extern __shared__ uint64_t smem_u64[];
  // Layout: [q: the block's rows (at most kShare) — kWide: as f16, heads x
  //         128 a row; else their codes, 32 x kE4Stride a row][key tiles —
  //         kWide: warps x (16 entries x 128 f16 + 16 scales); else two
  //         groups x (kE4Tile pools x kE4Stride + kE4Tile scales)]
  //         [w: rows*heads f32][phase 1: hist, kSelectHistBins i32 a row of
  //         the block's; phase 2, over the same bytes: hist: kSelectHistBins
  //         i32][cand_hi/cand_lo: kSelectStopCandidates each]
  //         [scratch: select_k + 1 i32].
  constexpr int kShare = select_share_rows(kWide);
  uint32_t* q16 = reinterpret_cast<uint32_t*>(smem_u64);
  uint32_t* krow_s = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(q16) +
                                                 size_t(kShare) * (kWide ? select_mma_q_bytes(heads) : kE4QBytes));
  float* w = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(krow_s) + (kWide ? kMmaSelKeyBytes : kE4KeyBytes));
  int32_t* hist = kEight ? reinterpret_cast<int32_t*>(smem_u64)
                         : reinterpret_cast<int32_t*>(w + int64_t(rows) * heads);
  uint32_t* cand_hi = reinterpret_cast<uint32_t*>(hist + kSelectHistBins);
  uint32_t* cand_lo = cand_hi + kSelectStopCandidates;
  int32_t* scratch = reinterpret_cast<int32_t*>(cand_lo + kSelectStopCandidates);
  __shared__ int s_bin, s_below, s_n_take, s_n_cand, s_n_sel;
  __shared__ int s_warp_sel[kEight ? 32 : 8];

  const unsigned long long t_entry = select_now();
  if constexpr (!kEight) {
    for (int64_t i = threadIdx.x; i < int64_t(rows) * heads; i += blockDim.x) w[i] = w_folded[i];
    __syncthreads();
  }

  // Phase 1: score the stripe, publish keys and the first radix digit's
  // histogram. Short contexts (visible <= select_k pools) select EVERY
  // pool and need no keys (the last block writes them directly).
  const int warp = threadIdx.x >> 5;
  const int nwarp = int(blockDim.x) >> 5;
  // The grid is (stripes, rows). A row's blocks used to score that row's
  // own stripes; the rows of a launch still score side by side (a four-row
  // verify batch was once four passes of every block: 35 us of a 48 us
  // launch at 512 entries), but consecutive rows of ONE request now share
  // their blocks: a group of n such rows (n <= kShare, a longer run is cut
  // into groups) splits the request's context into n x gridDim.x stripes,
  // and the block (x, the group's k-th row) scores stripe k * gridDim.x + x
  // for every row of the group from one staging of each tile. A score is
  // its row's and its entry's alone, so the keys do not depend on the
  // grouping (dsa_select_decode_row_does_not_depend_on_the_rows_beside_it).
  const int total_blocks = int(gridDim.x) * int(gridDim.y);
  if constexpr (!kEight) {
    const int r = int(blockIdx.y);
    const int32_t req = req_ids[r];
    int first = r, last = r;
    while (first > 0 && req_ids[first - 1] == req) --first;
    while (last + 1 < rows && req_ids[last + 1] == req) ++last;
    const int g0 = first + (r - first) / kShare * kShare;  // the group's first row
    const int gn = min(kShare, last + 1 - g0);              // its rows
    // A row's visible pools; a short context (visible <= select_k pools)
    // selects EVERY pool and needs no keys (phase 2 writes the ids
    // directly): it scores nothing, here zero.
    int64_t vis[kShare];
    int64_t vmax = 0;
#pragma unroll
    for (int j = 0; j < kShare; ++j) {
      vis[j] = j < gn ? (pos[g0 + j] + 1) / kpool : 0;
      if (vis[j] <= select_k) vis[j] = 0;
      vmax = max(vmax, vis[j]);
    }
    // The stripe is at least a block's tiles: a short context then runs in
    // its first blocks alone (the others have nothing to stage: 48 blocks
    // each converting the row's q for eleven entries was the 512-entry
    // launch's scoring).
    const int64_t stripes = int64_t(gn) * gridDim.x;
    const int64_t stripe = max((vmax + stripes - 1) / stripes,
                               int64_t(kWide ? kMmaSelWarps * kMmaSelTile : kE4Groups * kE4Tile));
    const int64_t lo = min(vmax, (int64_t(r - g0) * gridDim.x + blockIdx.x) * stripe);
    const int64_t hi = min(vmax, lo + stripe);
    if (lo < hi) {  // uniform across the block
    for (int i = threadIdx.x; i < gn * kSelectHistBins; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int32_t* bt = block_tables + int64_t(req) * blocks_per_request;
    if constexpr (!kWide) {
      // prefill_fused_score_keys_kernel's arithmetic over the blocked cache:
      // the same staging layout, fragments, mma and head-sum order, so the
      // keys are that kernel's bit for bit.
      constexpr int S = kE4Stride;
      uint8_t* a = reinterpret_cast<uint8_t*>(q16);  // [gn][32][S]: the rows' q codes
      const int grp = warp >> 2, gwarp = warp & 3, gtid = threadIdx.x & (kE4Tile - 1);
      uint8_t* b = reinterpret_cast<uint8_t*>(krow_s) + size_t(grp) * kE4GroupBytes;  // [kE4Tile][S]
      float* bks = reinterpret_cast<float*>(b + size_t(kE4Tile) * S);                  // [kE4Tile]
      for (int j = 0; j < gn; ++j) {
        const int row = threadIdx.x / 8, col = (threadIdx.x % 8) * 16;  // 32 heads x 8 uint4: one a thread
        *reinterpret_cast<uint4*>(a + (j * 32 + row) * S + col) =
            *reinterpret_cast<const uint4*>(q_fp8 + (int64_t(g0 + j) * 32 + row) * 128 + col);
      }
      for (int64_t p0 = lo; p0 < hi; p0 += kE4Groups * kE4Tile) {
        const int64_t t0 = p0 + int64_t(grp) * kE4Tile;  // this four-warp group's first pool
        // The tile's codes: kE4Tile pools x 8 uint4, eight a thread with
        // their loads in flight together, and a pool's scale a thread; a
        // pool past the stripe is zero and publishes nothing.
        {
          uint4 raw[8];
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int i = gtid + u * kE4Tile, row = i / 8, col = (i % 8) * 16;
            const int64_t pool = t0 + row;
            raw[u] = make_uint4(0u, 0u, 0u, 0u);
            if (pool < hi) {
              const int64_t slot = int64_t(bt[pool / pools_per_block]) * pools_per_block + (pool % pools_per_block);
              raw[u] = *reinterpret_cast<const uint4*>(index_k + slot * 128 + col);
            }
          }
          const int64_t mine = t0 + gtid;
          const float ks = mine < hi ? index_scale[int64_t(bt[mine / pools_per_block]) * pools_per_block +
                                                   (mine % pools_per_block)]
                                     : 0.f;
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int i = gtid + u * kE4Tile, row = i / 8, col = (i % 8) * 16;
            *reinterpret_cast<uint4*>(b + row * S + col) = raw[u];
          }
          bks[gtid] = ks;
        }
        __syncthreads();
        // The tile's fragments, once for every row of the group.
        uint32_t bf[4][4][2];
#pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int row = gwarp * 32 + jj * 16 + (lane / 16) * 8 + lane % 8;
            const int col = ki * 32 + ((lane / 8) % 2) * 16;
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(b + row * S + col));
            uint32_t v[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                         : "r"(addr));
            bf[ki][jj * 2][0] = v[0];
            bf[ki][jj * 2][1] = v[1];
            bf[ki][jj * 2 + 1][0] = v[2];
            bf[ki][jj * 2 + 1][1] = v[3];
          }
        }
        for (int j = 0; j < gn; ++j) {
          const int64_t hi_j = min(hi, vis[j]);  // the row's own visible pools
          if (t0 >= hi_j) continue;              // uniform across the warp
          const float* wr = w + int64_t(g0 + j) * heads;
          float weight[2][2];
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) weight[i][h] = wr[i * 16 + h * 8 + lane / 4];
          float acc[2][4][4];
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) acc[i][jj][0] = acc[i][jj][1] = acc[i][jj][2] = acc[i][jj][3] = 0.f;
#pragma unroll
          for (int ki = 0; ki < 4; ++ki) {
            uint32_t af[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(
                  a + (j * 32 + i * 16 + lane % 16) * S + ki * 32 + (lane / 16) * 16));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                           : "=r"(af[i][0]), "=r"(af[i][1]), "=r"(af[i][2]), "=r"(af[i][3])
                           : "r"(addr));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
              for (int jj = 0; jj < 4; ++jj)
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[i][jj][0]), "+f"(acc[i][jj][1]), "+f"(acc[i][jj][2]), "+f"(acc[i][jj][3])
                             : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]), "r"(bf[ki][jj][0]),
                               "r"(bf[ki][jj][1]));
          }
          // The fragments hold heads h, h+8, h+16, h+24 in each lane: offsets
          // 16 and 8 fold in registers, then 4, 2, 1 between four-lane groups.
          uint64_t* krow = keys_ws + int64_t(g0 + j) * keys_stride;
          int32_t* hrow = hist + j * kSelectHistBins;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
#pragma unroll
            for (int v = 0; v < 2; ++v) {
              const int e = gwarp * 32 + jj * 8 + (lane % 4) * 2 + v;  // the pool's place in the tile
              const int64_t pool = t0 + e;
              const float ks = bks[e];
              float c[2][2];
#pragma unroll
              for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  float d = acc[i][jj][h * 2 + v];
                  if (kRelu) d = fmaxf(d, 0.0f);
                  c[i][h] = __fmul_rn(__fmul_rn(weight[i][h], ks), d);
                }
              float sum = __fadd_rn(__fadd_rn(c[0][0], c[1][0]), __fadd_rn(c[0][1], c[1][1]));
#pragma unroll
              for (int off = 16; off >= 4; off >>= 1) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
              if (lane < 4 && pool < hi_j) {
                // ~sortable reverses the ascending float order: the smallest
                // composite key is the HIGHEST logit (ties -> the lower pool).
                const uint64_t key = (uint64_t(~sortable_f32_dev(sum)) << kIdxBits) | uint64_t(pool);
                krow[pool] = key;
                atomicAdd(&hrow[select_digit(key, kSelectTopShift, kSelectRadixBits)], 1);
              }
            }
        }
        __syncthreads();  // the tiles are overwritten next iteration
      }
    } else {
      // The rows' q as f16 [gn][heads][128] (two codes per conversion).
      for (int c = threadIdx.x; c < gn * heads * 64; c += blockDim.x)
        q16[c] = e4m3x2_to_f16x2(
            *reinterpret_cast<const uint16_t*>(q_fp8 + int64_t(g0) * heads * 128 + int64_t(c) * 2));
      __syncthreads();
      uint32_t* kt = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(krow_s) +
                                                 size_t(warp) * (kMmaSelTileBytes + kMmaSelTile * sizeof(float)));
      float* kscale = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(kt) + kMmaSelTileBytes);
      // Whole tiles per warp.
      const int64_t sub = ((hi - lo + nwarp - 1) / nwarp + kMmaSelTile - 1) / kMmaSelTile * kMmaSelTile;
      const int64_t wlo = min(hi, lo + int64_t(warp) * sub);
      const int64_t whi = min(hi, wlo + sub);
      const int mr = lane >> 2, mt = lane & 3;  // the fragment's row / column pair
      for (int64_t p = wlo; p < whi; p += kMmaSelTile) {
        // The tile's keys: lane l converts half hf of entry e (64 codes), all
        // four 16-byte loads in flight together; an entry past the stripe is
        // zero and publishes nothing.
        {
          const int e = lane >> 1, hf = lane & 1;
          const int64_t pool = p + e;
          const bool live = pool < whi;
          int64_t slot = 0;
          if (live) slot = int64_t(bt[pool / pools_per_block]) * pools_per_block + (pool % pools_per_block);
          uint4 raw[4];
#pragma unroll
          for (int v = 0; v < 4; ++v)
            raw[v] = live ? reinterpret_cast<const uint4*>(index_k + slot * 128 + hf * 64)[v]
                          : make_uint4(0u, 0u, 0u, 0u);
          if (hf == 0) kscale[e] = live ? index_scale[slot] : 0.f;
          uint32_t* dst = kt + e * 64 + hf * 32;  // 64 uint32 (128 f16) per entry
#pragma unroll
          for (int v = 0; v < 4; ++v) {
            const uint32_t wd[4] = {raw[v].x, raw[v].y, raw[v].z, raw[v].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dst[v * 8 + q * 2] = e4m3x2_to_f16x2(static_cast<uint16_t>(wd[q] & 0xFFFFu));
              dst[v * 8 + q * 2 + 1] = e4m3x2_to_f16x2(static_cast<uint16_t>(wd[q] >> 16));
            }
          }
        }
        __syncwarp();
        for (int j = 0; j < gn; ++j) {
          const int64_t whi_j = min(whi, vis[j]);  // the row's own visible pools
          if (p >= whi_j) continue;                // uniform across the warp
          const float* wr = w + int64_t(g0 + j) * heads;
          const uint32_t* qj = q16 + int64_t(j) * heads * 64;
          float s_lo = 0.f, s_hi = 0.f;  // entries p + mr and p + mr + 8: the weighted head sum so far
          // (TRIED 2026-11-15: the head tiles' chains four side by side, sharing
          // the key fragments. The same time at 32 and 64 heads: the tile's
          // staging above is the larger half of a 32-head tile, not the mmas.)
#pragma unroll 1
          for (int ht = 0; ht < heads / 8; ++ht) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const uint32_t* qh = qj + (ht * 8 + mr) * 64;  // head ht * 8 + mr: 64 uint32 of f16 pairs
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
              const int k0 = ks * 8 + mt;  // the pair (2t, 2t + 1) of this 16-k step
              mma_f16_16816(c, kt[mr * 64 + k0], kt[(mr + 8) * 64 + k0], kt[mr * 64 + k0 + 4],
                            kt[(mr + 8) * 64 + k0 + 4], qh[k0], qh[k0 + 4]);
            }
            if (kRelu) {
              c[0] = fmaxf(c[0], 0.f);
              c[1] = fmaxf(c[1], 0.f);
              c[2] = fmaxf(c[2], 0.f);
              c[3] = fmaxf(c[3], 0.f);
            }
            const float w0 = wr[ht * 8 + 2 * mt], w1 = wr[ht * 8 + 2 * mt + 1];
            s_lo = __fadd_rn(s_lo, __fmul_rn(w0, c[0]));
            s_lo = __fadd_rn(s_lo, __fmul_rn(w1, c[1]));
            s_hi = __fadd_rn(s_hi, __fmul_rn(w0, c[2]));
            s_hi = __fadd_rn(s_hi, __fmul_rn(w1, c[3]));
          }
          // The quad's four lanes hold the entry's eight column pairs: pairwise.
          s_lo = __fadd_rn(s_lo, __shfl_xor_sync(0xffffffffu, s_lo, 1));
          s_lo = __fadd_rn(s_lo, __shfl_xor_sync(0xffffffffu, s_lo, 2));
          s_hi = __fadd_rn(s_hi, __shfl_xor_sync(0xffffffffu, s_hi, 1));
          s_hi = __fadd_rn(s_hi, __shfl_xor_sync(0xffffffffu, s_hi, 2));
          if (mt == 0) {
            uint64_t* krow = keys_ws + int64_t(g0 + j) * keys_stride;
            int32_t* hrow = hist + j * kSelectHistBins;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const int e = mr + half * 8;
              const int64_t pool = p + e;
              if (pool < whi_j) {
                const float total = __fmul_rn(half == 0 ? s_lo : s_hi, kscale[e]);
                const uint64_t key = (uint64_t(~sortable_f32_dev(total)) << kIdxBits) | uint64_t(pool);
                krow[pool] = key;
                atomicAdd(&hrow[select_digit(key, kSelectTopShift, kSelectRadixBits)], 1);
              }
            }
          }
        }
        __syncwarp();  // the tile is overwritten next iteration
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < gn * kSelectHistBins; i += blockDim.x)
      if (hist[i] != 0) atomicAdd(&hist_ws[int64_t(g0) * kSelectHistBins + i], hist[i]);
    __syncthreads();
    }
  }
  const unsigned long long t_p1 = select_now();
  // Phase 2 is row-parallel: the last `rows` blocks to finish scoring each
  // take one row (ticket grid - rows + r), waiting until every block has
  // published (counter == grid); the others exit, so the waiters can never
  // starve a block that has not run yet. counter_ws[1] counts the rows
  // done; the last resets both counters for the next replay.
  // Eight heads arrive with completed scores from a separate launch.
  // Each query can select without waiting for another block.
  int my_row = blockIdx.y;
  if constexpr (!kEight) {
    __threadfence();
    if (threadIdx.x == 0) {
      const int ticket = atomicAdd(counter_ws, 1);
      s_bin = ticket - (total_blocks - rows);  // my row, or negative
    }
    __syncthreads();
    my_row = s_bin;
    if (my_row < 0) return;
    if (threadIdx.x == 0) {
      while (*reinterpret_cast<volatile int32_t*>(counter_ws) < int32_t(total_blocks)) {
      }
    }
    __syncthreads();
    __threadfence();
  }
  unsigned long long t_sel = 0, t_exp = 0;
  if (threadIdx.x == 0 && my_row == 0) {
    g_select_phase[0] = t_entry;
    g_select_phase[1] = t_p1;
    g_select_phase[2] = select_now();
  }

  // Phase 2 (this block's row): its select_k smallest keys, as ascending
  // pool ids in scratch[0, n_sel). The ids come out in order by
  // construction (2026-11-14): until then the keys were gathered in the
  // order their threads arrived and the ids rank-sorted, n^2 / 256 compares
  // a thread, which at the full model's 2,048 selected tokens was 108 us of
  // every launch at any context (the sort was sized for 512 pools), and ran
  // on a context short enough to select every pool as well.
  for (int r = my_row; r <= my_row; ++r) {
    const int64_t visible = (pos[r] + 1) / kpool;
    const unsigned long long t_row = select_now();
    int n_sel = 0;
    if (visible <= select_k) {
      // Every visible pool is selected: the ids in order, nothing to read.
      for (int i = threadIdx.x; i < int(visible); i += blockDim.x) scratch[i] = i;
      n_sel = int(visible);
      __syncthreads();
    } else {
      // Compact keys already include their original pool ids. For the
      // dense eight-head scan reconstruct that field from the offset.
      const int compact = kCompact && visible >= kCompactMin
                              ? hist_ws[kCompactQueries * kSelectHistBins + r] : 0;
      const int64_t scan = compact ? compact : visible;
      const auto load_key = [&](int64_t p) -> uint64_t {
        if (compact) return keys_ws[(kCompactQueries / 2 + r) * keys_stride + p];
        const int64_t i = int64_t(r) * keys_stride + p;
        if constexpr (kEight)
          return (uint64_t(reinterpret_cast<const uint32_t*>(keys_ws)[i]) << kIdxBits) | uint64_t(p);
        else
          return keys_ws[i];
      };
      int32_t* ghist = hist_ws + int64_t(r) * kSelectHistBins;
      // The first digit's histogram, built by every block; consumed and
      // reset for the next call.
      for (int i = threadIdx.x; i < kSelectHistBins; i += blockDim.x) {
        hist[i] = ghist[i];
        ghist[i] = 0;
      }
      __syncthreads();
      // Refinement: prefix = the boundary key's digits so far (the keys
      // whose bits above `shift` equal it form the boundary bin); lower =
      // keys below that bin (all selected); remaining = how many of the
      // bin's `cnt` keys complete the select_k. Uniform across the block.
      uint64_t prefix = 0;
      int shift = kSelectTopShift, bits = kSelectRadixBits;
      int lower = 0, remaining = select_k, cnt = 0;
      for (;;) {
        select_find_bin<kEight>(hist, remaining, &s_bin, &s_below);
        const int bin = s_bin < 0 ? kSelectHistBins - 1 : s_bin;
        const int below = s_bin < 0 ? 0 : s_below;
        cnt = hist[bin];
        lower += below;
        remaining -= below;
        prefix = (prefix << bits) | uint64_t(bin);
        if (cnt <= kSelectStopCandidates || shift == 0) break;
        const int pshift = shift;
        shift = shift >= kSelectRadixBits ? shift - kSelectRadixBits : 0;
        bits = pshift - shift;
        __syncthreads();
        for (int i = threadIdx.x; i < kSelectHistBins; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        // kSelectScan keys a thread in flight together (2026-11-15: a key an
        // iteration made every one a memory round trip of its own, and the
        // row's one block spent a pass over the keys per radix digit that
        // way — 35 us of a launch at 32K tokens, linear in the context).
        for (int64_t p0 = threadIdx.x; p0 < scan; p0 += int64_t(blockDim.x) * kSelectScan) {
          uint64_t key[kSelectScan];
#pragma unroll
          for (int u = 0; u < kSelectScan; ++u) {
            const int64_t p = p0 + int64_t(u) * blockDim.x;
            key[u] = p < scan ? load_key(p) : 0ull;
          }
#pragma unroll
          for (int u = 0; u < kSelectScan; ++u) {
            if (p0 + int64_t(u) * blockDim.x < scan && (key[u] >> pshift) == prefix)
              atomicAdd(&hist[select_digit(key[u], shift, bits)], 1);
          }
        }
        __syncthreads();
      }
      // Gather: the row's selection as a bitmap of its pools, in the
      // workspace. A warp reads 32 consecutive keys an iteration (the
      // index is the pool id), so the keys below the boundary bin are one
      // ballot — one word, written by its warp alone; the bin's keys go to
      // the candidate array, whose `remaining` smallest add their bits.
      // The filter or this gather initializes every visible word so the
      // bitmap carries nothing from an earlier launch (a
      // 62,600 in a 2,119-token context faulted the listed attention on
      // the fabric when a fill left shared memory's leftovers in the list);
      // a fill that disagrees with the histogram is recorded
      // (dsa_select_anomalies).
      uint32_t* sel = bitmap_ws + int64_t(r) * bitmap_stride;
      if (threadIdx.x == 0) {
        s_n_take = 0;
        s_n_cand = 0;
      }
      for (int i = threadIdx.x; i < kSelectStopCandidates; i += blockDim.x) {
        cand_hi[i] = 0xFFFFFFFFu;
        cand_lo[i] = 0xFFFFFFFFu;
      }
      __syncthreads();
      {
        const int gwarp = threadIdx.x >> 5, glane = threadIdx.x & 31;
        // kSelectScan words a warp an iteration, their keys asked for
        // together (the candidates' order in their array is their arrival's
        // and does not matter: they are ranked).
        for (int64_t base0 = int64_t(gwarp) * 32; base0 < scan; base0 += int64_t(blockDim.x) * kSelectScan) {
          uint64_t key[kSelectScan];
#pragma unroll
          for (int u = 0; u < kSelectScan; ++u) {
            const int64_t p = base0 + int64_t(u) * blockDim.x + glane;
            key[u] = p < scan ? load_key(p) : 0ull;
          }
#pragma unroll
          for (int u = 0; u < kSelectScan; ++u) {
            const int64_t base = base0 + int64_t(u) * blockDim.x;
            if (base >= scan) break;  // uniform across the warp
            bool below = false;
            if (base + glane < scan) {
              const uint64_t top = key[u] >> shift;
              below = top < prefix;
              if (top == prefix) {
                const int s = atomicAdd(&s_n_cand, 1);
                if (s < kSelectStopCandidates) {
                  cand_hi[s] = uint32_t(key[u] >> 32);
                  cand_lo[s] = uint32_t(key[u]);
                }
              }
            }
            const uint32_t word = __ballot_sync(0xffffffffu, below);
            if (compact) {
              // Compact entries arrive out of order. Set bits by the
              // original position into the bitmap cleared by the filter.
              if (below) {
                const unsigned pool = unsigned(key[u] & kIdxMask);
                atomicOr(&sel[pool >> 5], 1u << (pool & 31));
              }
            } else if (glane == 0) sel[base >> 5] = word;
          }
        }
      }
      __syncthreads();
      // The bin's `remaining` smallest keys by rank (unique keys: the
      // rank is a permutation) — cnt^2 / blockDim compares per thread, no
      // sorting network. Each one's pool joins the bitmap.
      {
        const int n = cnt < kSelectStopCandidates ? cnt : kSelectStopCandidates;
        const int i = threadIdx.x;
        const uint32_t vh = i < n ? cand_hi[i] : 0xFFFFFFFFu;
        const uint32_t vl = i < n ? cand_lo[i] : 0xFFFFFFFFu;
        int rank = 0;
#pragma unroll 8
        for (int j = 0; j < n; ++j) rank += key_less(cand_hi[j], cand_lo[j], vh, vl);
        const int64_t pool = int64_t(vl & uint32_t(kIdxMask));
        if (i < n && rank < remaining && (vh != 0xFFFFFFFFu || vl != 0xFFFFFFFFu) && pool < visible) {
          atomicOr(&sel[pool >> 5], 1u << int(pool & 31));
          atomicAdd(&s_n_take, 1);
        }
      }
      __syncthreads();
      // The ids in order: each thread counts a contiguous run of words,
      // the block's exclusive scan places it, and it writes its pools.
      {
        const int gwarp = threadIdx.x >> 5, glane = threadIdx.x & 31;
        const int words = int((visible + 31) >> 5);
        const int chunk = (words + int(blockDim.x) - 1) / int(blockDim.x);
        const int w0 = min(words, int(threadIdx.x) * chunk), w1 = min(words, w0 + chunk);
        int mine = 0;
        for (int wd = w0; wd < w1; ++wd) mine += __popc(sel[wd]);
        int incl = mine;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const int up = __shfl_up_sync(0xffffffffu, incl, off);
          if (glane >= off) incl += up;
        }
        if (glane == 31) s_warp_sel[gwarp] = incl;
        __syncthreads();
        int at = incl - mine;
        if constexpr (kEight)
          at += __reduce_add_sync(0xffffffffu, glane < gwarp ? s_warp_sel[glane] : 0);
        else
          for (int wp = 0; wp < gwarp; ++wp) at += s_warp_sel[wp];
        if (threadIdx.x == blockDim.x - 1) s_n_sel = at + mine;
        for (int wd = w0; wd < w1; ++wd) {
          uint32_t m = sel[wd];
          while (m != 0u) {
            const int b = __ffs(m) - 1;
            m &= m - 1u;
            if (at < select_k) scratch[at] = wd * 32 + b;
            ++at;
          }
        }
        __syncthreads();
        n_sel = s_n_sel < select_k ? s_n_sel : select_k;
        const int n_def = s_n_sel - s_n_take;
        if (threadIdx.x == 0 &&
            (n_def != lower || s_n_cand < remaining || cnt != s_n_cand))
          select_anomaly_record(visible, lower, n_def, remaining, cnt, s_n_cand);
      }
    }
    const unsigned long long t_mid = select_now();
    const int out_cnt = expand_sorted_ids(scratch, n_sel, pos[r], kpool, max_selected,
                                          topk_out + int64_t(r) * max_selected);
    if (threadIdx.x == 0) out_counts[r] = out_cnt;
    __syncthreads();
    t_sel += t_mid - t_row;
    t_exp += select_now() - t_mid;
  }
  if (threadIdx.x == 0) {
    if (my_row == 0) {
      g_select_phase[3] = t_sel;
      g_select_phase[4] = t_exp;
      g_select_phase[5] = select_now();
    }
    __threadfence();
    if constexpr (kEight) return;
    const int done = atomicAdd(counter_ws + 1, 1);
    if (done == rows - 1) {  // the last row finished: reset for the replay
      counter_ws[1] = 0;
      __threadfence();
      counter_ws[0] = 0;
    }
  }
}

// The old prefill selector gave a warp one pool, so adjacent lanes loaded
// different head rows. At long contexts only a few query rows fit the dot
// buffer: three blocks scanned 131K pools and repeatedly sorted tiles.
// Give each thread a pool instead. Head loads are coalesced across pools;
// the register tree preserves PrefillKeyFn's exact arithmetic and order.
template <bool kRelu>
__global__ void prefill_score_keys_kernel(
    const float* dot, int64_t stride, const float* w, const float* scales,
    const int64_t* pos, int64_t n_pools, int select_k, int kpool,
    uint64_t* keys) {
  dgpp_pdl_wait();
  const int r = blockIdx.y;
  const int64_t visible = min((pos[r] + 1) / kpool, n_pools);
  const int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (visible <= select_k || p >= visible) return;
  float v[32];
  const float ks = scales[p];
#pragma unroll
  for (int h = 0; h < 32; ++h) {
    float d = dot[(int64_t(r) * 32 + h) * stride + p];
    if (kRelu) d = fmaxf(d, 0.0f);
    v[h] = __fmul_rn(__fmul_rn(w[r * 32 + h], ks), d);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int h = 0; h < off; ++h) v[h] = __fadd_rn(v[h], v[h + off]);
  }
  keys[int64_t(r) * stride + p] =
      (uint64_t(~sortable_f32_dev(v[0])) << kIdxBits) | uint64_t(p);
}

__device__ inline void prefill_hist_add(int32_t* hist, int bin) {
  const unsigned peers = __match_any_sync(__activemask(), bin);
  if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(hist + bin, __popc(peers));
}

// One query's 32 indexer heads against 128 pools. Keep the per-head
// tensor-core dots in registers and write only the reduced keys.
// The old GEMM + score chain writes and rereads 32 floats per query/pool.
template <bool kRelu>
__global__ void prefill_fused_score_keys_kernel(
    const uint8_t* q, const uint8_t* k, const float* w, const float* scales,
    const int64_t* pos, int rows, int64_t pools, int64_t stride,
    int select_k, int kpool, uint64_t* keys) {
  dgpp_pdl_wait();
  constexpr int S = 144, N = 128;
  __shared__ __align__(16) uint8_t a[32 * S];
  __shared__ __align__(16) uint8_t b[N * S];
  const int r = blockIdx.x % rows;
  const int64_t p0 = int64_t(blockIdx.x / rows) * N;
  const int64_t visible = min((pos[r] + 1) / kpool, pools);
  if (visible <= select_k || p0 >= visible) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  for (int i = tid; i < 32 * 8; i += 128) {
    const int row = i / 8, col = (i % 8) * 16;
    *reinterpret_cast<uint4*>(a + row * S + col) =
        *reinterpret_cast<const uint4*>(q + (int64_t(r) * 32 + row) * 128 + col);
  }
  for (int i = tid; i < N * 8; i += 128) {
    const int row = i / 8, col = (i % 8) * 16;
    const int64_t p = p0 + row;
    *reinterpret_cast<uint4*>(b + row * S + col) = p < visible
        ? *reinterpret_cast<const uint4*>(k + p * 128 + col)
        : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  float acc[2][4][4] = {};
#pragma unroll
  for (int kk = 0; kk < 128; kk += 32) {
    uint32_t af[2][4], bf[4][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(
          a + (i * 16 + lane % 16) * S + kk + (lane / 16) * 16));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(af[i][0]), "=r"(af[i][1]), "=r"(af[i][2]), "=r"(af[i][3]) : "r"(addr));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row = warp * 32 + j * 16 + (lane / 16) * 8 + lane % 8;
      const int col = kk + ((lane / 8) % 2) * 16;
      const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(b + row * S + col));
      uint32_t v[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
      bf[j * 2][0] = v[0]; bf[j * 2][1] = v[1];
      bf[j * 2 + 1][0] = v[2]; bf[j * 2 + 1][1] = v[3];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
          : "r"(af[i][0]), "r"(af[i][1]), "r"(af[i][2]), "r"(af[i][3]),
            "r"(bf[j][0]), "r"(bf[j][1]));
  }
  // The MMA fragments hold heads h, h+8, h+16, h+24 in each lane.
  // Fold offsets 16 and 8 in registers, then offsets 4, 2, 1 between
  // four-lane groups. This is the original head-summation order without
  // a shared-memory dot matrix or a block-wide reduction barrier.
  float weight[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h)
      weight[i][h] = w[r * 32 + i * 16 + h * 8 + lane / 4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int64_t p = p0 + warp * 32 + j * 8 + (lane % 4) * 2 + v;
      const float ks = p < visible ? scales[p] : 0.0f;
      float c[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float d = acc[i][j][h * 2 + v];
          if (kRelu) d = fmaxf(d, 0.0f);
          c[i][h] = __fmul_rn(__fmul_rn(weight[i][h], ks), d);
        }
      float sum = __fadd_rn(__fadd_rn(c[0][0], c[1][0]),
                            __fadd_rn(c[0][1], c[1][1]));
#pragma unroll
      for (int off = 16; off >= 4; off >>= 1)
        sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, off));
      if (lane < 4 && p < visible)
        keys[int64_t(r) * stride + p] =
            (uint64_t(~sortable_f32_dev(sum)) << kIdxBits) | uint64_t(p);
    }
}

// The boundary key under the same total order as streaming top-k. Only
// its final <=256-key bin needs ranking; every smaller key is selected.
// Pool ids make even an all-equal-score row terminate exactly.
__global__ void prefill_select_keys_kernel(
    const uint64_t* keys, int64_t stride, const int64_t* pos,
    int64_t n_pools, int select_k, int kpool, int max_selected,
    int32_t* topk_out, int32_t* out_counts, int parts, uint64_t* partials) {
  dgpp_pdl_wait();
  extern __shared__ uint32_t smem[];
  uint32_t* best_hi = smem;
  uint32_t* best_lo = best_hi + select_k;
  uint32_t* cand_hi = best_lo + select_k;
  uint32_t* cand_lo = cand_hi + kSelectHistBins;
  int32_t* scratch = reinterpret_cast<int32_t*>(cand_lo + kSelectStopCandidates);
  int* smem_count = scratch + select_k;
  int32_t* hist = reinterpret_cast<int32_t*>(cand_hi);
  __shared__ int boundary, below, definite_count, candidate_count;
  const int r = blockIdx.x;
  const int part = blockIdx.y;
  // Before the first exclusion, every complete pool and the tail
  // are visible in order. Only one partition needs to write the row.
  const int64_t length = pos[r] + 1;
  if (length >= 0 && length / kpool <= select_k && length / kpool <= n_pools) {
    if (part == 0) {
      for (int i = threadIdx.x; i < max_selected; i += blockDim.x)
        topk_out[int64_t(r) * max_selected + i] = i < length ? i : -1;
      if (threadIdx.x == 0) out_counts[r] = int(length);
    }
    return;
  }
  const int64_t total_visible = min((pos[r] + 1) / kpool, n_pools);
  const int64_t lo = total_visible * part / parts;
  const int64_t visible = total_visible * (part + 1) / parts - lo;
  const uint64_t* row = keys + int64_t(r) * stride + lo;
  for (int i = threadIdx.x; i < select_k; i += blockDim.x) {
    const uint64_t key = visible <= select_k && i < visible
        ? (total_visible > select_k ? row[i] : uint64_t(lo + i)) : ~uint64_t(0);
    best_hi[i] = uint32_t(key >> 32);
    best_lo[i] = uint32_t(key);
  }
  __syncthreads();
  if (visible > select_k) {
    uint64_t prefix = 0;
    int prefix_shift = kSelectKeyBits;
    int remaining = select_k, lower = 0, count = 0, shift = 0;
    for (;;) {
      shift = max(0, prefix_shift - kSelectRadixBits);
      const int bits = prefix_shift - shift;
      for (int i = threadIdx.x; i < kSelectHistBins; i += blockDim.x) hist[i] = 0;
      __syncthreads();
      for (int64_t p = threadIdx.x; p < visible; p += blockDim.x) {
        const uint64_t key = row[p];
        if ((key >> prefix_shift) == prefix)
          prefill_hist_add(hist, select_digit(key, shift, bits));
      }
      __syncthreads();
      select_find_bin(hist, remaining, &boundary, &below);
      count = hist[boundary];
      lower += below;
      remaining -= below;
      prefix = (prefix << bits) | uint64_t(boundary);
      __syncthreads();
      if (count <= kSelectStopCandidates || shift == 0) break;
      prefix_shift = shift;
    }
    if (threadIdx.x == 0) definite_count = candidate_count = 0;
    __syncthreads();
    for (int64_t p = threadIdx.x; p < visible; p += blockDim.x) {
      const uint64_t key = row[p];
      const uint64_t top = key >> shift;
      if (top < prefix) {
        const int i = atomicAdd(&definite_count, 1);
        if (i < select_k) {
          best_hi[i] = uint32_t(key >> 32);
          best_lo[i] = uint32_t(key);
        }
      } else if (top == prefix) {
        const int i = atomicAdd(&candidate_count, 1);
        if (i < kSelectStopCandidates) {
          cand_hi[i] = uint32_t(key >> 32);
          cand_lo[i] = uint32_t(key);
        }
      }
    }
    __syncthreads();
    const int i = threadIdx.x;
    const uint32_t hi = i < count ? cand_hi[i] : 0xffffffffu;
    const uint32_t lo = i < count ? cand_lo[i] : 0xffffffffu;
    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < count; ++j) rank += key_less(cand_hi[j], cand_lo[j], hi, lo);
    if (i < count && rank < remaining) {
      best_hi[lower + rank] = hi;
      best_lo[lower + rank] = lo;
    }
    __syncthreads();
  }
  if (parts > 1) {
    // A pool outside its partition's top-k cannot enter the global top-k.
    // Sort only these survivors for the exact pairwise merge tree.
    bitonic_sort_asc(best_hi, best_lo, select_k);
    uint64_t* out = partials + (int64_t(r) * parts + part) * select_k;
    for (int i = threadIdx.x; i < select_k; i += blockDim.x)
      out[i] = (uint64_t(best_hi[i]) << 32) | best_lo[i];
    return;
  }
  const int cnt = expand_from_best(best_hi, best_lo, select_k, pos[r], kpool,
                                   max_selected, topk_out + int64_t(r) * max_selected,
                                   scratch, smem_count);
  if (threadIdx.x == 0) out_counts[r] = cnt;
}

// Each level owns disjoint ranges of the partial array and writes its
// winner into the left child's slot. Kernel boundaries order levels; no
// global spin barrier or second full workspace is needed. The final merge
// expands the selected pools. Its work is bounded by select_k, not context.
__global__ void prefill_merge_keys_kernel(
    uint64_t* partials, const int64_t* pos, int parts, int step,
    int select_k, int kpool, int max_selected, int32_t* topk_out, int32_t* out_counts) {
  dgpp_pdl_wait();
  extern __shared__ uint32_t smem[];
  uint32_t* hi = smem;
  uint32_t* lo = hi + 2 * select_k;
  int32_t* scratch = reinterpret_cast<int32_t*>(lo + 2 * select_k);
  const int r = blockIdx.x;
  // A partitioned launch always has more than select_k input pools.
  // Dense rows were completed by the first stage and have no partials.
  if (pos[r] >= -1 && (pos[r] + 1) / kpool <= select_k) return;
  const int part = blockIdx.y * 2 * step;
  uint64_t* left = partials + (int64_t(r) * parts + part) * select_k;
  const uint64_t* right = left + int64_t(step) * select_k;
  for (int i = threadIdx.x; i < select_k; i += blockDim.x) {
    const uint64_t a = left[i], b = right[select_k - 1 - i];
    hi[i] = uint32_t(a >> 32); lo[i] = uint32_t(a);
    hi[select_k + i] = uint32_t(b >> 32); lo[select_k + i] = uint32_t(b);
  }
  __syncthreads();
  bitonic_merge_asc(hi, lo, 2 * select_k);
  if (2 * step < parts) {
    for (int i = threadIdx.x; i < select_k; i += blockDim.x)
      left[i] = (uint64_t(hi[i]) << 32) | lo[i];
    return;
  }
  const int cnt = expand_from_best(hi, lo, select_k, pos[r], kpool, max_selected,
                                   topk_out + int64_t(r) * max_selected,
                                   scratch, scratch + select_k);
  if (threadIdx.x == 0) out_counts[r] = cnt;
}

// TILE: the streaming tile (kSelectTile for select_k <= 1024, twice that
// for the full model's 2048).
template <bool kRelu, int TILE>
__global__ void select_prefill_kernel(const float* dot, int64_t dot_stride,
                                      const float* w_folded,
                                      const float* k_scale, const int64_t* pos,
                                      int rows, int64_t n_pools, int heads,
                                      int select_k, int kpool,
                                      int max_selected, int32_t* topk_out,
                                      int32_t* out_counts) {
  dgpp_pdl_wait();
  extern __shared__ uint64_t smem_u64[];
  uint32_t* best_hi = reinterpret_cast<uint32_t*>(smem_u64);  // [select_k]
  uint32_t* best_lo = best_hi + select_k;                     // [select_k]
  uint32_t* tile_hi = best_lo + select_k;                     // [TILE]
  uint32_t* tile_lo = tile_hi + TILE;                         // [TILE]
  int32_t* scratch = reinterpret_cast<int32_t*>(tile_lo + TILE);
  int* smem_count = reinterpret_cast<int*>(scratch + select_k);

  const int r = blockIdx.x;
  const int64_t visible = (pos[r] + 1) / kpool;
  for (int i = threadIdx.x; i < select_k; i += blockDim.x) {
    best_hi[i] = 0xFFFFFFFFu;
    best_lo[i] = 0xFFFFFFFFu;
  }
  __syncthreads();
  PrefillKeyFn<kRelu> fn{dot, w_folded, k_scale, dot_stride, heads, r};
  select_topk_stream<TILE>(fn, 0, min(visible, n_pools), best_hi, best_lo, tile_hi,
                           tile_lo, select_k);
  __syncthreads();
  const int cnt = expand_from_best(best_hi, best_lo, select_k, pos[r], kpool,
                                   max_selected,
                                   topk_out + int64_t(r) * max_selected,
                                   scratch, smem_count);
  if (threadIdx.x == 0) out_counts[r] = cnt;
}

// ---------------------------------------------------------------------
// MLA absorbed attention
// ---------------------------------------------------------------------

// absorb_q: q_tilde[r, h, :] = q[r, h, :] (nope) x W_uk[h] (nope x kv_lora).
// One block of kAbsorbGroups x 128 threads per (row, head). Every thread
// owns 8 output columns (one uint4 of W per row it visits); the groups
// split the nope rows round-robin, so a block keeps kAbsorbGroups x 128 x
// (rows in flight) loads outstanding instead of 128 x 4 — the previous
// one-group form was latency-bound at ~40 us per layer for 2 MB of
// weights. The groups' partials meet in shared memory and are summed in
// group order (deterministic; the reassociation vs. the single-chain
// version is fp32 rounding, accepted 2026-09-02). kv_b is the
// checkpoint's interleaved layout: head h owns rows [h*(nope+v),
// h*(nope+v)+nope) of W_uk.
constexpr int kAbsorbGroups = 8;
constexpr int kAbsorbGroupThreads = 128;
constexpr int kAbsorbThreads = kAbsorbGroups * kAbsorbGroupThreads;

__global__ __launch_bounds__(kAbsorbThreads) void absorb_q_kernel(
    const uint16_t* q, const uint16_t* kv_b, uint16_t* q_tilde,
    int local_heads, int nope, int v, int kv_lora, int rope) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const int h = blockIdx.y;
  const int head_rows = nope + v;
  const uint16_t* qh = q + (r * local_heads + h) * (nope + rope);
  const uint16_t* wuk = kv_b + int64_t(h) * head_rows * kv_lora;
  uint16_t* out = q_tilde + (r * local_heads + h) * (kv_lora + rope);
  __shared__ float qs[256];
  __shared__ __align__(16) float partial[kAbsorbGroups][512];
  for (int d = threadIdx.x; d < nope; d += blockDim.x)
    qs[d] = bf16_bits_to_float(qh[d]);
  // The rope tail rides along unchanged (rotated upstream).
  for (int t = threadIdx.x; t < rope; t += blockDim.x) out[kv_lora + t] = qh[nope + t];
  __syncthreads();
  const int group = threadIdx.x / kAbsorbGroupThreads;
  const int col = (threadIdx.x % kAbsorbGroupThreads) * 8;
  // kv_lora % 8 == 0 and kv_lora <= 512 validated at launch; smaller ranks
  // idle their excess threads (an unguarded write would land in the next
  // head's row — silent corruption, not an error).
  if (col < kv_lora) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
    for (int d = group; d < nope; d += kAbsorbGroups) {
      const float qv = qs[d];
      const uint4 wv =
          *reinterpret_cast<const uint4*>(wuk + int64_t(d) * kv_lora + col);
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 wf = bf16x2_to_float2(w32[j]);
        acc[2 * j] += qv * wf.x;
        acc[2 * j + 1] += qv * wf.y;
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) partial[group][col + j] = acc[j];
  }
  __syncthreads();
  if (group == 0 && col < kv_lora) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float total = partial[0][col + j];
#pragma unroll
      for (int g = 1; g < kAbsorbGroups; ++g) total += partial[g][col + j];
      out[col + j] = float_to_bf16_bits(total);
    }
  }
}

// The row-batched decode form (2026-09-26): a block owns kTile rows of one
// head, so every W_uk load feeds kTile rows' FMAs — the one-row kernel
// above reads the head's 197 KB once per (row, head) block, and at eight
// or sixteen decode rows (the batched MTP verify) those re-reads, L2 hits
// though they are, were the layer's cost. Thread (group, col) keeps the
// one-row kernel's d chain (d = group, group + kAbsorbGroups, ...) and its
// eight columns, then the groups' partials are summed IN GROUP ORDER
// through one running row (group g adds its partial in phase g), which is
// the one-row kernel's `total = partial[0]; total += partial[g]` sequence
// — so every row's bits are the one-row kernel's, whatever rows share the
// block (the decode contract: a batched row bitwise the row alone), and
// the shared memory stays static (no dynamic opt-in on a capture path).
// Rows past `rows` in the last tile stage zeros and store nothing.
template <int kTile>
__global__ __launch_bounds__(kAbsorbThreads) void absorb_q_rows_kernel(
    const uint16_t* q, const uint16_t* kv_b, uint16_t* q_tilde, int rows,
    int local_heads, int nope, int v, int kv_lora, int rope) {
  dgpp_pdl_wait();
  const int r0 = blockIdx.x * kTile;
  const int h = blockIdx.y;
  const int head_rows = nope + v;
  const int nr = min(kTile, rows - r0);
  const uint16_t* wuk = kv_b + int64_t(h) * head_rows * kv_lora;
  __shared__ float qs[kTile][256];
  __shared__ __align__(16) float run[kTile][512];
  for (int i = threadIdx.x; i < kTile * nope; i += blockDim.x) {
    const int r = i / nope, d = i - r * nope;
    qs[r][d] = r < nr ? bf16_bits_to_float(
                            q[(int64_t(r0 + r) * local_heads + h) * (nope + rope) + d])
                      : 0.0f;
  }
  // The rope tail rides along unchanged (rotated upstream).
  for (int i = threadIdx.x; i < nr * rope; i += blockDim.x) {
    const int r = i / rope, t = i - r * rope;
    q_tilde[(int64_t(r0 + r) * local_heads + h) * (kv_lora + rope) + kv_lora + t] =
        q[(int64_t(r0 + r) * local_heads + h) * (nope + rope) + nope + t];
  }
  __syncthreads();
  const int group = threadIdx.x / kAbsorbGroupThreads;
  const int col = (threadIdx.x % kAbsorbGroupThreads) * 8;
  float acc[kTile][8];
#pragma unroll
  for (int r = 0; r < kTile; ++r)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[r][j] = 0.0f;
  if (col < kv_lora) {
#pragma unroll 4
    for (int d = group; d < nope; d += kAbsorbGroups) {
      const uint4 wv =
          *reinterpret_cast<const uint4*>(wuk + int64_t(d) * kv_lora + col);
      const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
      float wf[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = bf16x2_to_float2(w32[j]);
        wf[2 * j] = f.x;
        wf[2 * j + 1] = f.y;
      }
#pragma unroll
      for (int r = 0; r < kTile; ++r) {
        const float qv = qs[r][d];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[r][j] += qv * wf[j];
      }
    }
  }
  for (int g = 0; g < kAbsorbGroups; ++g) {
    if (group == g && col < kv_lora) {
#pragma unroll
      for (int r = 0; r < kTile; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j)
          run[r][col + j] = g == 0 ? acc[r][j] : run[r][col + j] + acc[r][j];
    }
    __syncthreads();
  }
  if (group == 0 && col < kv_lora) {
    for (int r = 0; r < nr; ++r) {
      uint16_t* out = q_tilde + (int64_t(r0 + r) * local_heads + h) * (kv_lora + rope);
#pragma unroll
      for (int j = 0; j < 8; ++j) out[col + j] = float_to_bf16_bits(run[r][col + j]);
    }
  }
}

// One block per (row, split, head-group). Thread (h, g) within the block:
// head h, dim group g (contiguous lanes, so the group reduce is shuffles).
//
// smem strides are PADDED to break bank conflicts: with the natural strides
// (row 512 floats, group 64) every thread's address is congruent mod 32
// banks — a 32-way conflict on every access (measured: 85% of this kernel's
// cycles). Padding (16B-aligned for uint4/float4 vector access):
//   gstride    = dslice + 8            (group windows in a padded row)
//   row_stride = groups*gstride - 8 + 16
//   scores_stride = kAttnTile + 1
// A group's logical dims [g*dslice, g*dslice+dslice) live at padded offset
// [g*gstride, g*gstride+dslice); the pad words between groups are never
// read as data. All loads/stores/publish use this one mapping.
// The rope tail (plan D3) is a separate window after the value windows:
// [rope_base, rope_base + rope), each thread scoring its slice of it
// (ceil(rope / groups) dims) on top of its value window; the value
// accumulation never touches it. Flash's rope 0 leaves every rope loop
// empty — the partials are bitwise the rope-free kernel's.
template <LatentFormat F>
__global__ void attn_partial_kernel(
    const uint16_t* q_tilde, const uint8_t* latent_cache,
    const float* latent_scale, const int32_t* req_ids, const int32_t* topk,
    int topk_stride, const int32_t* counts, int n_split, int local_heads,
    int kv_lora, int rope, int block_tokens, const int32_t* block_tables,
    int blocks_per_request, float scale, float* m_ws, float* l_ws,
    float* c_ws) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const int s = blockIdx.y;
  const int hpb = local_heads / gridDim.z;  // heads per block
  const int h0 = blockIdx.z * hpb;
  const int groups = blockDim.x / hpb;
  const int h = h0 + threadIdx.x / groups;
  const int g = threadIdx.x % groups;
  const int dslice = kv_lora / groups;
  const int gstride = dslice + 8;
  const int rope_base = groups * gstride + 8;  // the tail's window (padded row)
  const int row_stride = rope_base + (rope > 0 ? rope + 8 : 0);
  const size_t row_bytes = latent_cache_row_bytes(F, kv_lora, rope);
  const int sd = kv_lora + rope;      // a head's absorbed-query width
  const int rs = rope > 0 ? (rope + groups - 1) / groups : 0;  // rope dims per thread
  const int r0 = g * rs;
  const int rn = rope > 0 ? max(0, min(rope, r0 + rs) - r0) : 0;
  const int hl = h - h0;              // head local to this block
  const int d0 = g * gstride;         // group window start (padded row)

  const int cnt = counts[r];
  const int chunk = (cnt + n_split - 1) / n_split;
  const int t_begin = s * chunk;
  const int t_end = min(cnt, t_begin + chunk);

  // Empty split (padding rows, short contexts, counts far below the split
  // granularity): publish zeroed partials and exit before any smem traffic
  // — combine requires initialized values for every (row, split, head).
  if (t_begin >= t_end) {
    const int64_t base = (r * n_split + s) * local_heads;
    for (int dd = threadIdx.x; dd < hpb * kv_lora; dd += blockDim.x) {
      const int hh = dd / kv_lora;
      const int cc = dd % kv_lora;
      c_ws[(base + h0 + hh) * kv_lora + cc] = 0.0f;
    }
    if (threadIdx.x < hpb) {
      m_ws[base + h0 + threadIdx.x] = -INFINITY;
      l_ws[base + h0 + threadIdx.x] = 0.0f;
    }
    return;
  }

  // The thread's q window and its c accumulator live in REGISTERS
  //: the head's c row in smem (37 KB) and the q rows (19 KB)
  // put the block at 95 KB — one block per SM, the 64-block decode grid
  // in two waves at ~180 us per call. With both in registers the block
  // is ~40 KB, two per SM, one wave. Per-thread arithmetic and its order
  // are unchanged (each thread always owned exactly this window), so the
  // partials are bitwise the smem form's. The window is at most
  // kAttnMaxDslice dims (the launcher sizes the head groups so).
  extern __shared__ uint16_t sm16[];
  uint16_t* lat = sm16;  // [kAttnTile * row_stride] padded
  float* scores = reinterpret_cast<float*>(lat + kAttnTile * row_stride);
  float* l = scores + hpb * (kAttnTile + 1);  // [hpb], single writer
  const int scores_stride = kAttnTile + 1;
  const bool vec = (dslice % 8) == 0;  // vector paths need 8-wide groups
  const int ds8 = dslice / 8;

  // The running softmax max is per-lane register state: the group's
  // butterfly reduction leaves identical values in every lane, so no
  // shared m exists to order.
  float m_reg = -INFINITY;
  float creg[kAttnMaxDslice];
  uint4 qreg[kAttnMaxDslice / 8];
  float qrope[kAttnMaxRopeSlice];
#pragma unroll
  for (int i = 0; i < kAttnMaxDslice; ++i) creg[i] = 0.0f;
#pragma unroll
  for (int i = 0; i < kAttnMaxRopeSlice; ++i)
    qrope[i] = i < rn ? bf16_bits_to_float(
                            q_tilde[(r * local_heads + h) * sd + kv_lora + r0 + i])
                      : 0.0f;
  {
    const uint16_t* qrow = q_tilde + (r * local_heads + h) * sd + g * dslice;
    if (vec) {
#pragma unroll
      for (int u = 0; u < kAttnMaxDslice / 8; ++u)
        qreg[u] = u < ds8 ? *reinterpret_cast<const uint4*>(qrow + u * 8)
                          : make_uint4(0u, 0u, 0u, 0u);
    } else {
#pragma unroll
      for (int u = 0; u < kAttnMaxDslice / 8; ++u) {
        uint32_t wds[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (u * 8 + j < dslice)
            wds[j / 2] |= uint32_t(qrow[u * 8 + j]) << (16 * (j & 1));
        qreg[u] = make_uint4(wds[0], wds[1], wds[2], wds[3]);
      }
    }
  }
  const uint16_t* q16 = reinterpret_cast<const uint16_t*>(qreg);
  for (int i = threadIdx.x; i < hpb; i += blockDim.x) l[i] = 0.0f;
  __syncthreads();

  const int32_t req = req_ids[r];
  const int32_t* bt = block_tables + int64_t(req) * blocks_per_request;
  const int32_t* toks = topk + int64_t(r) * topk_stride;

  for (int t0 = t_begin; t0 < t_end; t0 += kAttnTile) {
    const int n = min(kAttnTile, t_end - t0);
    // Latent tile gather with the same padded mapping. Unrolled so the
    // token -> block-table -> row chains of several vectors overlap.
    if (vec) {
      const int total = n * groups * ds8;
#pragma unroll 4
      for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int tt = idx / (groups * ds8);
        const int gidx = (idx / ds8) % groups;
        const int c8 = idx % ds8;
        const int64_t tok = toks[t0 + tt];
        const int32_t blk = bt[tok / block_tokens];
        const int64_t phys =
            int64_t(blk) * block_tokens + (tok % block_tokens);
        *reinterpret_cast<uint4*>(&lat[int64_t(tt) * row_stride +
                                       gidx * gstride + c8 * 8]) =
            LatentTile<F>::load8(latent_cache, latent_scale, phys, row_bytes,
                                 kv_lora, gidx * dslice + c8 * 8);
      }
      if (rope > 0) {
        const int r8 = rope / 8;
        for (int idx = threadIdx.x; idx < n * r8; idx += blockDim.x) {
          const int tt = idx / r8, c8 = idx % r8;
          const int64_t tok = toks[t0 + tt];
          const int32_t blk = bt[tok / block_tokens];
          const int64_t phys =
              int64_t(blk) * block_tokens + (tok % block_tokens);
          *reinterpret_cast<uint4*>(&lat[int64_t(tt) * row_stride + rope_base + c8 * 8]) =
              LatentTile<F>::load8(latent_cache, latent_scale, phys, row_bytes,
                                   kv_lora, kv_lora + c8 * 8);
        }
      }
    } else {
      for (int i = threadIdx.x; i < n * groups * dslice; i += blockDim.x) {
        const int tt = i / (groups * dslice);
        const int gidx = (i / dslice) % groups;
        const int cc = i % dslice;
        const int64_t tok = toks[t0 + tt];
        const int32_t blk = bt[tok / block_tokens];
        const int64_t phys =
            int64_t(blk) * block_tokens + (tok % block_tokens);
        lat[tt * row_stride + gidx * gstride + cc] = LatentTile<F>::load1(
            latent_cache, latent_scale, phys, row_bytes, kv_lora, gidx * dslice + cc);
      }
      for (int i = threadIdx.x; i < n * rope; i += blockDim.x) {
        const int tt = i / rope, cc = i % rope;
        const int64_t tok = toks[t0 + tt];
        const int32_t blk = bt[tok / block_tokens];
        const int64_t phys =
            int64_t(blk) * block_tokens + (tok % block_tokens);
        lat[tt * row_stride + rope_base + cc] = LatentTile<F>::load1(
            latent_cache, latent_scale, phys, row_bytes, kv_lora, kv_lora + cc);
      }
    }
    __syncthreads();

    // Scores: each group lane dots its window, then a butterfly leaves the
    // full sum in every lane (keeps the running max per-lane consistent).
    float tile_max = -INFINITY;
    for (int tt = 0; tt < n; ++tt) {
      float partial = 0.0f;
      if (vec) {
        const uint4* l4 =
            reinterpret_cast<const uint4*>(lat + tt * row_stride + d0);
#pragma unroll
        for (int u = 0; u < kAttnMaxDslice / 8; ++u)
          if (u < ds8) partial = dot8_bf16(qreg[u], l4[u], partial);
      } else {
#pragma unroll
        for (int dd = 0; dd < kAttnMaxDslice; ++dd)
          if (dd < dslice)
            partial += bf16_bits_to_float(q16[dd]) *
                       bf16_bits_to_float(lat[tt * row_stride + d0 + dd]);
      }
      // The thread's slice of the rope tail (empty without one).
#pragma unroll
      for (int j = 0; j < kAttnMaxRopeSlice; ++j)
        if (j < rn)
          partial += qrope[j] *
                     bf16_bits_to_float(lat[tt * row_stride + rope_base + r0 + j]);
#pragma unroll
      for (int off = groups / 2; off > 0; off >>= 1)
        partial += __shfl_xor_sync(~0u, partial, off);
      const float score = partial * scale;
      if (g == 0) scores[hl * scores_stride + tt] = score;
      tile_max = fmaxf(tile_max, score);
    }
    __syncthreads();

    // Online softmax update; m in registers, l under its single writer.
    const float m_new = fmaxf(m_reg, tile_max);
    const float rescale = expf(m_reg - m_new);
#pragma unroll
    for (int dd = 0; dd < kAttnMaxDslice; ++dd)
      if (dd < dslice) creg[dd] *= rescale;
    if (g == 0) {
      float ladd = 0.0f;
      for (int tt = 0; tt < n; ++tt)
        ladd += expf(scores[hl * scores_stride + tt] - m_new);
      l[hl] = l[hl] * rescale + ladd;
    }
    // c accumulation: probs round to bf16 (pinned; l stays unrounded).
    // float4 RMW over the group window; element order preserved.
    for (int tt = 0; tt < n; ++tt) {
      const float p = bf16_bits_to_float(float_to_bf16_bits(
          expf(scores[hl * scores_stride + tt] - m_new)));
      if (vec) {
        const uint4* l4 =
            reinterpret_cast<const uint4*>(lat + tt * row_stride + d0);
#pragma unroll
        for (int u = 0; u < kAttnMaxDslice / 8; ++u) {
          if (u >= ds8) break;  // uniform across the group
          const uint4 lv = l4[u];
          const uint32_t* l32 = reinterpret_cast<const uint32_t*>(&lv);
          const float2 w0 = bf16x2_to_float2(l32[0]);  // elems 8u+0,1
          const float2 w1 = bf16x2_to_float2(l32[1]);  // 8u+2,3
          const float2 w2 = bf16x2_to_float2(l32[2]);  // 8u+4,5
          const float2 w3 = bf16x2_to_float2(l32[3]);  // 8u+6,7
          creg[u * 8 + 0] += p * w0.x;
          creg[u * 8 + 1] += p * w0.y;
          creg[u * 8 + 2] += p * w1.x;
          creg[u * 8 + 3] += p * w1.y;
          creg[u * 8 + 4] += p * w2.x;
          creg[u * 8 + 5] += p * w2.y;
          creg[u * 8 + 6] += p * w3.x;
          creg[u * 8 + 7] += p * w3.y;
        }
      } else {
#pragma unroll
        for (int dd = 0; dd < kAttnMaxDslice; ++dd)
          if (dd < dslice)
            creg[dd] += p * bf16_bits_to_float(lat[tt * row_stride + d0 + dd]);
      }
    }
    m_reg = m_new;
    __syncthreads();
  }

  // Publish partials: m/l by the group-0 lane, c by each thread for its
  // own window (the same values the smem form published, by the lanes
  // that computed them).
  const int64_t base_m = (r * n_split + s) * local_heads + h;
  if (g == 0) {
    m_ws[base_m] = m_reg;
    l_ws[base_m] = l[hl];
  }
  float* crow_ws = c_ws + (r * n_split + s) * local_heads * kv_lora +
                   int64_t(h) * kv_lora + g * dslice;
  if (vec) {
#pragma unroll
    for (int u = 0; u < kAttnMaxDslice / 8; ++u) {
      if (u >= ds8) break;
      *reinterpret_cast<float4*>(crow_ws + u * 8) =
          make_float4(creg[u * 8], creg[u * 8 + 1], creg[u * 8 + 2], creg[u * 8 + 3]);
      *reinterpret_cast<float4*>(crow_ws + u * 8 + 4) =
          make_float4(creg[u * 8 + 4], creg[u * 8 + 5], creg[u * 8 + 6], creg[u * 8 + 7]);
    }
  } else {
#pragma unroll
    for (int dd = 0; dd < kAttnMaxDslice; ++dd)
      if (dd < dslice) crow_ws[dd] = creg[dd];
  }
}

// ---------------------------------------------------------------------
// Dense causal attention on tensor cores (the prefill path, 2026-09-05)
// ---------------------------------------------------------------------
// Below index_topk tokens of context the selection is provably dense —
// every visible pool is selected and the tail appended, so a query at
// position p attends to tokens [0, p] — and the per-row gather kernel
// above spends ~130 scalar FMAs per token per thread re-reading the
// prefix once per row (a 2048-token prefill: 1,903 eight-row launches of
// 318 us per layer). This kernel is the dense case on mma.sync:
//   * the M dimension is (row, head) pairs — q_tilde is already the
//     [rows * local_heads, kv_lora] matrix — 32 M-rows per block as two
//     slabs of 16; the 8 warps are (slab, column quarter);
//   * per 32-token latent tile (gathered through the block table into
//     shared memory, shared by all 32 M-rows): S = Q~ . L^T over the
//     warp's k-quarter (16 x 32 per warp), the four quarters' partials
//     summed through shared memory in a FIXED order so every warp of a
//     slab holds identical S; then the FA2 online softmax on the C
//     fragments (row max by quad shuffles, l unrounded, probabilities
//     rounded to bf16 as the split kernel pins) and O += P . L over the
//     warp's 128 output columns, P re-used straight from the C fragments
//     as A fragments;
//   * causal masking per M-row against pos[row]; splits over the token
//     range exactly as the split kernel, publishing the same (m, l, c)
//     partials so dsa_attn_combine merges them unchanged.
// Numerics: bf16 inputs, fp32 accumulation, the same scale/exp/bf16-prob
// chain as the split kernel in a different summation order (the tensor
// core's) — tolerance-equal, not bitwise; deterministic (bitwise repeat).
namespace dense {
constexpr int kM = 32;             // (row, head) M-rows per block
constexpr int kTile = 32;          // latent tokens per tile
constexpr int kThreads = 256;      // 8 warps: 2 slabs x 4 column quarters
// KV: the value width (kv_lora); SD: the score width (kv_lora + rope, the
// cache row and the absorbed query — plan D3). Flash: SD == KV. NTOK: the
// tokens a slab's S tile spans (16 listed, kTile dense) — the exchange
// holds one warp's S partial in the C layout, 4 floats per n8 tile per
// lane. Shared memory holds the latent tile and the exchange; the Q~
// fragments live in registers (2026-10-18: 83 KB per block held one
// block per SM at the 512 widths, and the kernel was issue-latency-bound
// at two warps per scheduler; two blocks fit now).
template <int KV, int SD, int NTOK = kTile>
struct Geo {
  static_assert(SD >= KV && SD % 64 == 0 && KV % 32 == 0, "dsa flash geometry");
  static constexpr int SQ = SD + 8;        // padded smem row (u16 elements)
  static constexpr int CW = KV / 4;        // output columns per warp
  static constexpr int NT = CW / 8;        // n8 tiles per warp (PV)
  static constexpr int KW = SD / 4;        // k dims per warp (S)
  static constexpr int KS = KW / 16;       // k16 steps per warp (S)
  static constexpr int XF = NTOK * 16;     // one warp's S partial: NTOK/8 n8 tiles x 4 floats x 32 lanes
  static constexpr size_t smem_bytes = size_t(kTile) * SQ * 2 + size_t(8) * XF * 4;
};
}  // namespace dense

__device__ __forceinline__ void mma_bf16_16816(float (&c)[4], uint32_t a0,
                                               uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0,
                                               uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// kListed (2026-09-05, the sparse regime): instead of the causal range,
// each 16-row SLAB — one query row at local_heads >= 16 — walks its own
// selected-token list (topk[row], counts[row], the split kernel's inputs)
// into its own 16-token latent tile; the two slabs' loops run to the longer
// one's tile count. No union, no membership masks: the slab-is-a-row
// property makes the per-row selection the block's natural structure.
// The listed gather's anomaly record: the first out-of-range token or block
// (first writer wins) and a count; dsa_attn_anomalies() reads and clears it.
__device__ unsigned long long g_attn_anomaly_count = 0;
__device__ long long g_attn_anomaly[6] = {0, 0, 0, 0, 0, 0};
__device__ __forceinline__ void attn_anomaly_record(int64_t tok, int32_t blk,
                                                    int qrow, int split,
                                                    int index, int live) {
  if (atomicAdd(&g_attn_anomaly_count, 1ull) == 0ull) {
    g_attn_anomaly[0] = tok;
    g_attn_anomaly[1] = blk;
    g_attn_anomaly[2] = qrow;
    g_attn_anomaly[3] = split;
    g_attn_anomaly[4] = index;
    g_attn_anomaly[5] = live;
    __threadfence();
  }
}

// Grouped listed attention. A split covers at most one 16-key MMA tile.
// Keep its probabilities and gather indices instead of the 16 x 512
// floating-point output. The second kernel owns columns across all eight
// splits and folds them in registers in the original order.
// With 16 heads the normal C workspace reserves 32 KiB per split.
// Reuse its first 704 bytes per split, densely packed. This also avoids
// the cross-block ticket, the global fences and the L2 discard loop.
struct alignas(16) ListedSplit {
  uint4 p[32];
  int phys[16];
  float m[16], l[16];
};
static_assert(kAttnSplitGroup == 8 && sizeof(ListedSplit) <= 16 * 512 * sizeof(float));

// Each warp scores one quarter of the latent dimension. The fragment
// coordinates, quarter sum, masking, and softmax reduction order match
// attn_flash_kernel, including the separate FP32 sum and BF16 P.
template <LatentFormat F, int Slabs>
__global__ void listed_group_scores_kernel(const uint16_t* __restrict__ q,
                                           const uint8_t* __restrict__ cache,
                                           const int32_t* __restrict__ reqs,
                                           const int32_t* __restrict__ indices, int stride,
                                           const int32_t* __restrict__ counts, int splits,
                                           int block_tokens, const int32_t* __restrict__ tables,
                                           int pitch, int blocks, float scale,
                                           ListedSplit* __restrict__ tiles) {
  dgpp_pdl_wait();
  constexpr int bytes = latent_row_bytes(F, 512);
  const int slab = blockIdx.y, split = blockIdx.x;
  const int row = slab / Slabs;
  // The value kernel publishes one 16-head slab per group of eight
  // splits in [row, group, head] order. A packed score never straddles
  // a group boundary, so its neighbors are contiguous within a slab.
  const int group = (row * (splits / 8) + split / 8) * Slabs + slab % Slabs;
  const int first = group * 8 + split % 8;
  auto& tile = tiles[first];
  const int count = counts[row];
  const int span = (count + splits - 1) / splits;
  // A 16-key MMA can score two eight-key splits or four four-key
  // splits with the same Q loads. Only combine live neighbors within
  // a group. Keep one block per split for small grids to fill the SMs.
  int pack = 1;
  if (gridDim.y >= 8) {
    if (span <= 4 && (split | 3) * span < count)
      pack = 4;
    else if (span <= 8 && (split | 1) * span < count)
      pack = 2;
  }
  if (split & (pack - 1)) return;
  const int left = split * span, n = min(count - left, span);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid % 32, r = lane / 4, c = 2 * (lane % 4);
  if (n <= 0) {
    if (tid < 16) {
      tile.phys[tid] = -1;
      tile.m[tid] = -INFINITY;
      tile.l[tid] = 0;
    }
    if (tid < 32) tile.p[tid] = make_uint4(0, 0, 0, 0);
    return;
  }
  __shared__ int phys[16];
  __shared__ __align__(16) uint16_t keys[16][520];
  __shared__ float4 sums[4][2][32];
  if (tid < 16) {
    const int sub = tid * pack / 16;
    const int col = pack == 4 ? tid % 4 : pack == 2 ? tid % 8 : tid;
    const int begin = left + sub * span;
    int physical = -1;
    if (col < span && begin + col < count) {
      int tok = indices[row * stride + begin + col];
      int b = tok >= 0 ? tok / block_tokens : -1;
      int blk = b >= 0 && b < pitch ? tables[int64_t(reqs[row]) * pitch + b] : -1;
      if (blk >= 0 && blk < blocks)
        physical = blk * block_tokens + tok % block_tokens;
      else
        attn_anomaly_record(tok, blk, row, split + sub, begin + col, min(count - begin, span));
    }
    phys[tid] = physical;
    auto& part = tiles[first + sub];
    part.phys[col] = physical;
    if (pack > 1) part.phys[8 + col] = -1;
    if (pack == 4) {
      part.phys[4 + col] = -1;
      part.phys[12 + col] = -1;
    }
  }
  __syncthreads();

#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int t = i * 2 + tid / 64, e = tid % 64 * 8;
    const int off = phys[t];
    uint4 v =
        off < 0 ? make_uint4(0, 0, 0, 0) : LatentTile<F>::load8(cache, nullptr, off, bytes, 512, e);
    *reinterpret_cast<uint4*>(&keys[t][e]) = v;
  }
  // The lane owns the head pair r, r+8, two adjacent K values
  // and the pair eight columns farther along the fragment.
  q += (slab * 16 + r) * 512 + warp * 128 + c;
  __syncthreads();
  float dot[2][4]{};
#pragma unroll
  for (int k = 0; k < 128; k += 16) {
    uint32_t a0 = *reinterpret_cast<const uint32_t*>(q + k);
    uint32_t a1 = *reinterpret_cast<const uint32_t*>(q + k + 4096);
    uint32_t a2 = *reinterpret_cast<const uint32_t*>(q + k + 8);
    uint32_t a3 = *reinterpret_cast<const uint32_t*>(q + k + 4104);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const uint16_t* v = keys[j * 8 + r] + warp * 128 + k + c;
      mma_bf16_16816(dot[j], a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(v),
                     *reinterpret_cast<const uint32_t*>(v + 8));
    }
  }
#pragma unroll
  for (int j = 0; j < 2; j++)
    sums[warp][j][lane] = make_float4(dot[j][0], dot[j][1], dot[j][2], dot[j][3]);
  __syncthreads();
  // Each participating warp now normalizes its own split. Move the
  // selected key pairs back to columns starting at zero before reducing.
  if (warp >= pack) return;
  auto& result = tiles[first + warp];
  const int valid = min(count - left - warp * span, span);
  const int from = pack == 4 ? (lane & ~2) + 2 * (warp & 1) : lane;
  float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int fragment = pack == 4 ? warp / 2 : pack == 2 ? warp : j;
    float4 s = sums[0][fragment][from];
#pragma unroll
    for (int qtr = 1; qtr < 4; qtr++) {
      float4 u = sums[qtr][fragment][from];
      s.x += u.x;
      s.y += u.y;
      s.z += u.z;
      s.w += u.w;
    }
    float v[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float x = j * 8 + c + (i & 1) < valid ? v[i] * scale : -INFINITY;
      dot[j][i] = x;
      mx[i / 2] = fmaxf(mx[i / 2], x);
    }
  }
  uint32_t pa[4];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    float m = mx[h];
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    float l = 0.f;
#pragma unroll
    for (int j = 0; j < 2; j++) {
      float v[2];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        float a = dot[j][2 * h + i];
        v[i] = a == -INFINITY ? 0.f : expf(a - m);
        l += v[i];
      }
      pa[j * 2 + h] = pack_bf16x2(float_to_bf16_bits(v[0]), float_to_bf16_bits(v[1]));
    }
    l += __shfl_xor_sync(~0u, l, 1);
    l += __shfl_xor_sync(~0u, l, 2);
    if (c == 0) {
      result.m[r + h * 8] = m;
      result.l[r + h * 8] = l;
    }
  }
  result.p[lane] = make_uint4(pa[0], pa[1], pa[2], pa[3]);
}

// One warp owns 32 output columns across all eight splits. Only the
// 8 x 16 coefficients are shared between warps. Loading V again trades a
// second compressed read for the former FP32 partial stores and loads.
template <LatentFormat F, int kWarps>
__global__ void listed_group_values_kernel(const uint8_t* __restrict__ cache,
                                           const ListedSplit* __restrict__ tiles,
                                           float* __restrict__ group_max,
                                           float* __restrict__ group_sum,
                                           float* __restrict__ group_out) {
  dgpp_pdl_wait();
  constexpr int bytes = latent_row_bytes(F, 512);
  __shared__ __align__(16) uint16_t keys[kWarps][16][40];
  __shared__ float coeff[8][16];
  const int group = blockIdx.y;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, r = lane / 4, c = 2 * (lane % 4);
  const int col = (blockIdx.x * kWarps + warp) * 32;
  tiles += group * 8;
  if (tid < 16) {
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, tiles[i].m[tid]);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float x = tiles[i].m[tid];
      float w = x == -INFINITY ? 0.f : expf(x - m);
      coeff[i][tid] = w;
      s += w * tiles[i].l[tid];
    }
    if (blockIdx.x == 0) {
      group_max[group * 16 + tid] = m;
      group_sum[group * 16 + tid] = s;
    }
  }
  __syncthreads();
  float out[4][4]{};
#pragma unroll 2
  for (int i = 0; i < 8; i++) {
    const auto& t = tiles[i];
    uint4 p = t.p[lane];
    uint4 data[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int off = t.phys[j * 8 + r];
      data[j] = off < 0 ? make_uint4(0, 0, 0, 0)
                        : LatentTile<F>::load8(cache, nullptr, off, bytes, 512, col + lane % 4 * 8);
    }
    __syncwarp();  // finish the previous iteration's shared reads
    *reinterpret_cast<uint4*>(&keys[warp][r][lane % 4 * 8]) = data[0];
    *reinterpret_cast<uint4*>(&keys[warp][8 + r][lane % 4 * 8]) = data[1];
    __syncwarp();
    // Transpose four 8x8 tiles at a time. A neighboring pair of
    // registers supplies the top and bottom halves of one MMA B operand.
    uint32_t b[2][4];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      unsigned a = __cvta_generic_to_shared(&keys[warp][lane % 16][j * 16 + lane / 16 * 8]);
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j][2]), "=r"(b[j][3])
                   : "r"(a)
                   : "memory");
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      // Each split starts a fresh dot before the FP32 weighted fold.
      // Applying the coefficient to P first would change the BF16 round.
      float tmp[4]{};
      mma_bf16_16816(tmp, p.x, p.y, p.z, p.w, b[j / 2][j % 2 * 2], b[j / 2][j % 2 * 2 + 1]);
#pragma unroll
      for (int x = 0; x < 4; x++) out[j][x] += coeff[i][r + x / 2 * 8] * tmp[x];
    }
  }
#pragma unroll
  for (int h = 0; h < 2; h++) {
    float* dst = group_out + group * 8192 + (r + h * 8) * 512 + col + c;
#pragma unroll
    for (int j = 0; j < 4; j++)
      *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(out[j][2 * h], out[j][2 * h + 1]);
  }
}
template <LatentFormat F, int Slabs>
void launch_listed_grouped(const void* q, const void* cache, const int32_t* reqs,
                           const int32_t* list, int stride, const int32_t* counts, int rows,
                           int splits, int block_tokens, const int32_t* tables, int pitch,
                           int blocks, float scale, float* c, float* group_max, float* group_sum,
                           float* group_out, cudaStream_t stream) {
  constexpr int kWarps = 4;
  auto* tmp = reinterpret_cast<ListedSplit*>(c);
  listed_group_scores_kernel<F, Slabs><<<dim3(splits, rows * Slabs), 128, 0, stream>>>(
      (const uint16_t*)q, (const uint8_t*)cache, reqs, list, stride, counts, splits, block_tokens,
      tables, pitch, blocks, scale, tmp);
  DGPP_CUDA_OK(cudaGetLastError());
  listed_group_values_kernel<F, kWarps>
      <<<dim3(16 / kWarps, rows * Slabs * (splits / 8)), kWarps * 32, 0, stream>>>(
          (const uint8_t*)cache, tmp, group_max, group_sum, group_out);
  DGPP_CUDA_OK(cudaGetLastError());
}

// Two blocks per SM where two of the geometry's shared tiles fit (the 256
// widths); one at 512, where the 83 KB tile already allows one — the
// register budget then holds the prefetched tile beside the accumulators.
template <int KV, int SD, bool kListed>
constexpr int attn_flash_min_blocks() {
  // The dynamic tile, the listed walk's static address round (below) and
  // the driver's 1 KB per block, twice, within the SM's 100 KB — for the
  // rope-less widths only. The 512 + 64 tail's kernel holds nine k16 steps
  // of Q~ fragments and nine fetches per tile and does not fit the
  // two-block register budget without spilling; compiled that way it
  // faulted DeepSeek-V4's mixed walk (shared_prefill_test, 2026-10-18)
  // while the same source at one block, or the two-block build of the
  // 512-wide kernels, ran clean — so that geometry keeps one block.
  const size_t block_smem = dense::Geo<KV, SD, kListed ? 16 : dense::kTile>::smem_bytes +
                            (kListed ? size_t(2) * 512 * 4 : size_t(8)) + 1024;
  return (kListed && SD == KV && 2 * block_smem <= size_t(100) * 1024) ? 2 : 1;  // the dense tile spills at 128 too
}

// kGroup (2026-10-23, the decode batch past a few rows): the kGroup
// consecutive splits of a row pair also publish ONE merged partial per
// group (the epilogue below: the last of the group's blocks to arrive
// merges the eight per-split partials from L2 with the finish's formula,
// writes the group's partial and discards the eight dead rows from L2 so
// they never write back) — the per-split partials of forty rows at
// thirty-two main and eight window splits were fifty megabytes a layer,
// written by this kernel and read back by the finish, 160 us a layer each
// way at the DRAM rate. A cluster form (distributed shared memory) was
// measured first: it wins only past forty rows, since clusters beyond the
// twelve co-resident ones schedule in coarse waves (+35 us a layer at ten
// to twenty rows). 1 = a partial per split (the prefill tile and the
// scalar form's layout).
//
// kStaged (2026-11-16, the prefill tile's listed form): the rows of a tile
// are consecutive positions of one request and select nearly the same
// tokens — 128 rows of the full GLM-5.3 read 257,000 (row, token) pairs
// over 6,900 distinct tokens — and each pair was a cache row gathered and
// dequantized again. dsa_attn_listed_staged dequantizes each distinct row
// once into a contiguous bf16 copy (the staging kernels below) and this
// kernel gathers from the copy: a list entry resolves through
// stage_slot_of to its row there, and the fetch is the bf16 format's. The
// copy holds the bits the format's load8 produces, so the launch is bit
// for bit the unstaged one. A tile whose distinct rows exceed the copy
// (stage_state says so) reads the cache as before.
constexpr int kStageDistinct = 0, kStageOk = 1;  // stage_state's words

// The two 16-key slabs of the Flash prefill tile can instead hold the
// current and next keys of one query. Four warps then share one address
// list and each warp has enough registers for its Q and output fragments.
template <int KV, int SD, LatentFormat F, bool kStaged>
constexpr bool kPipelineListed = kStaged && KV == 512 && SD == 512 &&
                                 (F == LatentFormat::kFp8Block || F == LatentFormat::kFp4Block);

// One warp's two groups of eight heads, 128 columns apiece. Each
// lane owns two columns of each of 16 MMA fragments for two heads.
struct PrefillFragment {
  float maximum[2], sum[2], values[16][4];
};

template <int KV, int SD, bool kListed, LatentFormat F, int kGroup, bool kStaged,
          bool kCompensate, bool kDirect>
__device__ __forceinline__ void attn_flash_walk(
    const uint16_t* __restrict__ q_tilde, const uint8_t* __restrict__ latent,
    const float* __restrict__ latent_scale,
    const int32_t* __restrict__ req_ids, const int64_t* __restrict__ pos,
    const int32_t* __restrict__ topk, int topk_stride,
    const int32_t* __restrict__ counts, int rows, int n_split, int local_heads,
    int block_tokens, const int32_t* __restrict__ block_tables,
    int blocks_per_request, int blocks_total, float scale, float* __restrict__ m_ws,
    float* __restrict__ l_ws, float* __restrict__ c_ws, int32_t* __restrict__ tickets,
    float* __restrict__ mg_ws, float* __restrict__ lg_ws, float* __restrict__ cg_ws, int pair_splits,
    const uint8_t* __restrict__ stage_rows, const int32_t* __restrict__ stage_slot_of,
    const int32_t* __restrict__ stage_state, int stage_tokens, PrefillFragment* result) {
  static_assert(!kStaged || (kListed && kGroup == 1), "the staged form is the listed kernel's, a partial per split");
  constexpr int NTOK = kListed ? 16 : dense::kTile;  // tokens per tile (per slab when listed)
  constexpr size_t kStageRowBytes = latent_cache_row_bytes(LatentFormat::kBf16, KV, SD - KV);
  // Uniform across the grid: the staging kernels ran before this one.
  const bool staged = kStaged && stage_state[kStageOk] != 0;
  using G = dense::Geo<KV, SD, NTOK>;
  constexpr bool kPipe = kPipelineListed<KV, SD, F, kStaged>;
  static_assert(!kCompensate || kPipe);
  constexpr int SQ = kPipe ? SD : G::SQ, CW = G::CW, NT = G::NT, KW = G::KW, KS = G::KS, XF = G::XF;
  // Permute 16-byte vectors within each 128-byte line. Both ldmatrix
  // orientations then visit distinct banks without padding staged rows.
  const auto tile_col = [](int row, int col) {
    if constexpr (kPipe) return col ^ ((row & 7) * 8);
    return col;
  };
  constexpr int M = kPipe ? 16 : dense::kM;
  constexpr size_t kRowBytes = latent_cache_row_bytes(F, KV, SD - KV);
  constexpr int JT = NTOK / 8;    // n8 tiles of tokens in S
  constexpr int KK = NTOK / 16;   // k16 steps of tokens in P.L
  extern __shared__ __align__(16) uint8_t dsmem[];
  uint16_t* sLall = reinterpret_cast<uint16_t*>(dsmem);        // dense: [32][SQ]; listed: [2][16][SQ]
  float* sX = reinterpret_cast<float*>(sLall + dense::kTile * SQ);  // [8][XF]

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int slab = warp / 4, quarter = warp % 4;
  const int r = lane / 4, cc = (lane % 4) * 2;
  const int total_m = rows * local_heads;
  // The pipelined form has one slab of sixteen M-rows per block.
  // Otherwise a block holds two slabs of sixteen M-rows, and a slab
  // walks one split of its rows' selection. Rows paired (the grid's x a
  // pair of slabs, its y a split): the slabs are consecutive sixteens of
  // M-rows on the same split. Splits paired (listed form, pair_splits, the
  // grid's x one slab's M-rows, its y a pair of splits): the slabs are the
  // same sixteen M-rows on two consecutive splits — an odd count of slabs
  // then leaves no half-empty blocks (2026-11-15: three rows of sixteen
  // heads at 32 splits were 64 blocks where 48 SMs hold one each, so the
  // launch ran as two rounds of blocks; paired by split they are 48). A
  // slab's arithmetic is its own rows and its own split's tokens either
  // way, so a row's partials are bit for bit the same in both layouts.
  const bool pair = !kPipe && kListed && kGroup == 1 && pair_splits != 0;
  const int m0 = pair ? blockIdx.x * 16 : blockIdx.x * M;
  const int slab_m0 = pair ? m0 : m0 + slab * 16;  // this slab's first M-row
  const int s = pair ? blockIdx.y * 2 + slab : blockIdx.y;  // this slab's split
  uint16_t* const first = kListed ? sLall + slab * NTOK * SQ : sLall;

  // The lane's two M-rows (slab rows r and r+8): validity and positions.
  const int m_lo = slab_m0 + r;
  const int m_hi = m_lo + 8;
  const bool v_lo = m_lo < total_m, v_hi = m_hi < total_m;
  const int64_t p_lo = (!kListed && v_lo) ? pos[m_lo / local_heads] : -1;
  const int64_t p_hi = (!kListed && v_hi) ? pos[m_hi / local_heads] : -1;
  const int qrow_first = m0 / local_heads;
  const int32_t req = req_ids[qrow_first];
  const int32_t* bt = block_tables + int64_t(req) * blocks_per_request;

  // The split's token range: dense — the block's longest causal prefix,
  // split n ways, masked per M-row; listed — the slab's row's selection,
  // split n ways (the split kernel's formula), no mask beyond the count.
  int t_begin = 0, t_end = 0;
  const int32_t* list = nullptr;
  if constexpr (kListed) {
    const int slab_m = slab_m0;
    const int qrow = min(slab_m, total_m - 1) / local_heads;
    const int cnt = slab_m < total_m ? counts[qrow] : 0;
    const int chunk = (cnt + n_split - 1) / n_split;
    t_begin = s * chunk;
    t_end = min(cnt, t_begin + chunk);
    list = topk + int64_t(qrow) * topk_stride;
    // The slab's own request's block table (2026-09-06, the decode use:
    // a block's two slabs may be rows of different requests).
    bt = block_tables + int64_t(req_ids[qrow]) * blocks_per_request;
  } else {
    const int qrow_last = min(total_m, m0 + M) > m0
                              ? (min(total_m, m0 + M) - 1) / local_heads
                              : qrow_first;
    int64_t p_max = -1;
    for (int q = qrow_first; q <= qrow_last; ++q) p_max = max(p_max, pos[q]);
    const int count = static_cast<int>(p_max + 1);
    const int chunk = (count + n_split - 1) / n_split;
    t_begin = s * chunk;
    t_end = min(count, t_begin + chunk);
  }
  // The block's tile count: the longer slab's (listed) or the shared range's.
  int n_tiles = (t_end - t_begin + NTOK - 1) / NTOK;
  if (n_tiles < 0) n_tiles = 0;
  if constexpr (kListed && !kPipe) {
    // Both slabs must run the same number of barrier rounds.
    __shared__ int s_tiles[2];
    if (threadIdx.x % 128 == 0) s_tiles[slab] = n_tiles;
    __syncthreads();
    n_tiles = max(s_tiles[0], s_tiles[1]);
  }

  // Q~ fragments of this warp's two rows over its k-quarter, in the mma's
  // A layout, from global once per block (zero past the last M-row).
  uint32_t qa[KS][4];
  {
    const uint16_t* q_lo = q_tilde + int64_t(m_lo) * SD;
    const uint16_t* q_hi = q_tilde + int64_t(m_hi) * SD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = quarter * KW + ks * 16 + cc;
      qa[ks][0] = v_lo ? *reinterpret_cast<const uint32_t*>(q_lo + k0) : 0u;
      qa[ks][1] = v_hi ? *reinterpret_cast<const uint32_t*>(q_hi + k0) : 0u;
      qa[ks][2] = v_lo ? *reinterpret_cast<const uint32_t*>(q_lo + k0 + 8) : 0u;
      qa[ks][3] = v_hi ? *reinterpret_cast<const uint32_t*>(q_hi + k0 + 8) : 0u;
    }
  }

  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float m_lo_run = -INFINITY, m_hi_run = -INFINITY;
  float l_lo = 0.f, l_hi = 0.f;

  // ---- the gather (2026-10-18) ------------------------------------------------
  // A listed row cost three dependent global loads (the list, the block
  // table, the cache row), eight rows per thread in turn, with one block
  // resident per SM: the DeepSeek-V4.1 32K prefill's largest kernel ran at
  // a few percent of every limit. The listed addresses are now resolved
  // per round of kAddrRound tokens into shared memory — once per token,
  // not once per thread per token — and a tile's rows are fetched in two
  // halves whose loads issue together; the second block on the SM covers
  // the latency. The rows decoded and their placement are unchanged:
  // bitwise the previous walk.
  // One address per thread covers the usual eight 16-key tiles.
  constexpr int kAddrRound = kPipe ? 128 : 512;
  constexpr int kTilesPerRound = kAddrRound / NTOK;
  constexpr int GTHREADS = kListed ? 128 : dense::kThreads;  // the gather's threads (per slab when listed)
  constexpr int TPT = NTOK * (SD / 8) / GTHREADS;              // uint4 per thread per tile
  // uint4 per pass: four passes, the registers of two blocks per SM. (TRIED
  // 2026-11-15 for the one-block geometry: the whole tile in one pass. No
  // gain beside the requests ahead below, 43.8 against 42.8 us a launch at
  // two rows and 2,048 selected tokens.)
  constexpr int HALF = (TPT + 3) / 4;
  static_assert(NTOK * (SD / 8) % GTHREADS == 0, "the gather's uint4s divide its threads");
  __shared__ int32_t s_phys[kPipe ? 1 : 2][kListed ? kAddrRound : 1];
  const int gtid = threadIdx.x % GTHREADS;
  const auto resolve_round = [&](int t_round0) {
    if constexpr (kListed) {
      for (int i = gtid; i < kAddrRound; i += GTHREADS) {
        const int t = t_round0 + i;
        int32_t phys = -1;
        if (t < t_end) {
          // The gather is guarded: a token outside the table row or a
          // block outside the pool zero-fills the row and records the first
          // anomaly instead of faulting the context — the listed kernel
          // read an unmapped page on the fabric once in ~10 eager rows of
          // the fallback path; the record names the values.
          const int64_t tok = list[t];
          if (staged) {
            // The token's row in the staged copy (every listed token under
            // stage_tokens was given one; a row whose block is outside the
            // pool was staged as zeros and recorded there).
            if (tok >= 0 && tok < stage_tokens)
              phys = stage_slot_of[tok];
            else
              attn_anomaly_record(tok, -1, qrow_first, s, t, t_end - t_begin);
          } else {
          const int64_t bidx = tok >= 0 ? tok / block_tokens : -1;
          // The block must lie in the pool: blocks_total physical blocks
          // (the table's row width bounds the index into the row; a
          // one-entry table over many physical blocks — the decode
          // window's ring, request r's region r — is bounded by the
          // pool's count, 2026-10-19).
          const int32_t blk = (bidx >= 0 && bidx < blocks_per_request) ? bt[bidx] : -1;
          if (blk >= 0 && blk < blocks_total)
            phys = static_cast<int32_t>(int64_t(blk) * block_tokens + (tok % block_tokens));
          else
            attn_anomaly_record(tok, blk, qrow_first, s, t, t_end - t_begin);
          }
        }
        s_phys[slab][i] = phys;
      }
    }
  };
  // The tile's rows into the shared tile (zero-filled past the slab's live
  // tokens), HALF uint4 per thread per pass. `from_stage`: the rows are the
  // staged copy's (a compile-time tag, so each source has its own loop).
  const auto fetch_tile = [&](int tile, auto from_stage) {
    constexpr bool kFromStage = decltype(from_stage)::value;
    const int t0 = t_begin + tile * NTOK;
    const int n = max(0, min(NTOK, t_end - t0));
#pragma unroll
    for (int h = 0; h < TPT; h += HALF) {
      uint4 val[HALF];
#pragma unroll
      for (int k = 0; k < HALF; ++k) {
        const int idx = gtid + (h + k) * GTHREADS;
        const int tt = idx / (SD / 8), c8 = idx % (SD / 8);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (h + k < TPT && tt < n) {
          int64_t phys;
          if constexpr (kListed) {
            phys = s_phys[slab][(tile % kTilesPerRound) * NTOK + tt];
          } else {
            const int64_t tok = t0 + tt;
            const int32_t blk = bt[tok / block_tokens];
            phys = int64_t(blk) * block_tokens + (tok % block_tokens);
          }
          if (phys >= 0) {
            if constexpr (kFromStage)
              v = LatentTile<LatentFormat::kBf16>::load8(stage_rows, nullptr, phys, kStageRowBytes, KV, c8 * 8);
            else
              v = LatentTile<F>::load8(latent, latent_scale, phys, kRowBytes, KV, c8 * 8);
          }
        }
        val[k] = v;
      }
#pragma unroll
      for (int k = 0; k < HALF; ++k) {
        if (h + k >= TPT) break;
        const int idx = gtid + (h + k) * GTHREADS;
        const int tt = idx / (SD / 8), c8 = idx % (SD / 8);
        *reinterpret_cast<uint4*>(first + tt * SQ + tile_col(tt, c8 * 8)) = val[k];
      }
    }
  };
  // The listed walk asks for a tile's rows kAhead tiles before it fetches
  // them (2026-11-15): a selected row is wherever the selection put it, so
  // each tile's fetch found its rows in DRAM and the block, alone on its SM,
  // had nothing to run meanwhile. One request a 128-byte line of the row
  // (and the line of its last byte, for a cache that is not line-aligned)
  // and one for its scale; the requests do not wait.
  constexpr int kAhead = 4;
  const auto prefetch_tile = [&](int tile, auto from_stage) {
    if constexpr (kListed) {
      constexpr bool kFromStage = decltype(from_stage)::value;
      // The staged copy's rows are whole lines with no scale beside them.
      constexpr size_t kSrcRowBytes = kFromStage ? kStageRowBytes : kRowBytes;
      constexpr int kLines = static_cast<int>((kSrcRowBytes + 127) / 128);
      constexpr int kAsks = kFromStage ? kLines : kLines + 2;  // the row's lines, its last byte's, its scale's
      for (int i = gtid; i < NTOK * kAsks; i += GTHREADS) {
        const int tt = i / kAsks, part = i % kAsks;
        if (t_begin + tile * NTOK + tt >= t_end) continue;
        const int32_t phys = s_phys[slab][(tile % kTilesPerRound) * NTOK + tt];
        if (phys < 0) continue;
        const uint8_t* row = (kFromStage ? stage_rows : latent) + int64_t(phys) * int64_t(kSrcRowBytes);
        if (part < kLines) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(row + part * 128));
        } else if (part == kLines) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(row + kSrcRowBytes - 1));
        } else if (latent_scale != nullptr) {
          asm volatile("prefetch.global.L2 [%0];" ::"l"(latent_scale + phys));
        }
      }
    }
  };
  // A tile's requests ahead and its fetch, from the staged copy or the cache.
  const auto gather_tile = [&](int tile, auto from_stage) {
    if constexpr (kListed) {
      // A round's first tile asks for the tiles behind it; every other tile
      // for the one kAhead on, while it is in the round whose addresses are
      // resolved (the next round's first tiles are asked for when it is).
      const int in_round = tile % kTilesPerRound;
      const int last = min(tile + kAhead, tile - in_round + kTilesPerRound - 1);
      for (int pt = in_round == 0 ? tile + 1 : tile + kAhead; pt <= last; ++pt) prefetch_tile(pt, from_stage);
    }
    fetch_tile(tile, from_stage);
  };
  // The staged rows are aligned BF16. Each thread moves eight vectors
  // directly into the alternate slab. Short tails and unmapped rows use
  // cp.async zero fill, with the source address kept inside the copy.
  const auto copy_staged = [&](int tile) {
    if constexpr (kPipe) {
      uint16_t* dst = first + (tile % 2) * NTOK * SQ;
      const int col = (gtid % (SD / 8)) * 8;
#pragma unroll
      for (int i = 0; i < TPT; ++i) {
        const int tt = (gtid + i * GTHREADS) / (SD / 8);
        const int slot = s_phys[0][(tile % kTilesPerRound) * NTOK + tt];
        const uint8_t* src = stage_rows + int64_t(max(0, slot)) * kStageRowBytes + col * 2;
        const unsigned addr = __cvta_generic_to_shared(dst + tt * SQ + tile_col(tt, col));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     : : "r"(addr), "l"(src), "r"(slot >= 0 ? 16 : 0) : "memory");
      }
      asm volatile("cp.async.commit_group;" : : : "memory");
    }
  };
  resolve_round(t_begin);

  for (int tile = 0; tile < n_tiles; ++tile) {
    const int t0 = t_begin + tile * NTOK;
    const int n = max(0, min(NTOK, t_end - t0));  // this slab's live tokens
    (void)t0;  // the dense mask reads it
    const uint16_t* sL = first;
    if (tile > 0 && tile % kTilesPerRound == 0) resolve_round(t0);
    if (kPipe && staged) {
      if (tile % kTilesPerRound == 0) {
        __syncthreads();  // the address round is ready
        copy_staged(tile);
      }
      asm volatile("cp.async.wait_group 0;" : : : "memory");
      __syncthreads();  // the current slab is ready and the other can be reused
      sL += (tile % 2) * NTOK * SQ;
      if (tile + 1 < n_tiles && (tile + 1) % kTilesPerRound != 0) copy_staged(tile + 1);
    } else {
      __syncthreads();
      if constexpr (kStaged && !kPipe) {
        if (staged)
          gather_tile(tile, std::true_type{});
        else
          gather_tile(tile, std::false_type{});
      } else {
        gather_tile(tile, std::false_type{});
      }
      __syncthreads();
    }

    // S partial over this warp's k-quarter: 16 rows x NTOK tokens.
    float sp[JT][4];
#pragma unroll
    for (int j = 0; j < JT; ++j) sp[j][0] = sp[j][1] = sp[j][2] = sp[j][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int k0 = quarter * KW + ks * 16;
      const uint32_t a0 = qa[ks][0], a1 = qa[ks][1], a2 = qa[ks][2], a3 = qa[ks][3];
      if constexpr (kPipe) {
        // Two n8 operands. Each group of eight lanes supplies the
        // address of one 8x8 quadrant of the 16-token key matrix.
        const int token = lane / 16 * 8 + lane % 8;
        const unsigned addr = __cvta_generic_to_shared(sL + token * SQ + tile_col(token, k0 + (lane / 8 % 2) * 8));
        uint32_t b[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
        mma_bf16_16816(sp[0], a0, a1, a2, a3, b[0], b[1]);
        mma_bf16_16816(sp[1], a0, a1, a2, a3, b[2], b[3]);
      } else {
#pragma unroll
        for (int j = 0; j < JT; ++j) {
          const int tn = j * 8 + r;  // token within the tile (the n index)
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sL[tn * SQ + k0 + cc]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sL[tn * SQ + k0 + cc + 8]);
          mma_bf16_16816(sp[j], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    // Exchange: every warp of the slab sums the four quarters in the same
    // order, so the slab's warps hold bitwise-identical S.
    constexpr int lane_stride = kPipe ? 4 : JT * 4, tile_stride = kPipe ? 32 * 4 : 4;
    float* mine = sX + warp * XF + lane * lane_stride;
#pragma unroll
    for (int j = 0; j < JT; ++j) {
      if constexpr (kPipe) {
        *reinterpret_cast<float4*>(mine + j * tile_stride) = make_float4(sp[j][0], sp[j][1], sp[j][2], sp[j][3]);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) mine[j * tile_stride + i] = sp[j][i];
      }
    }
    __syncthreads();
    float sc[JT][4];
#pragma unroll
    for (int j = 0; j < JT; ++j) {
      const float* q0 = sX + slab * 4 * XF + lane * lane_stride + j * tile_stride;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = q0[i];
        v += q0[XF + i];
        v += q0[2 * XF + i];
        v += q0[3 * XF + i];
        sc[j][i] = v;
      }
    }
    // Scale and mask (causal per M-row when dense; the count when listed);
    // the row maxima of this tile.
    float mx_lo = -INFINITY, mx_hi = -INFINITY;
#pragma unroll
    for (int j = 0; j < JT; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tt = j * 8 + cc + (i & 1);
        const bool hi = i >= 2;
        bool ok = tt < n && (hi ? v_hi : v_lo);
        if constexpr (!kListed) {
          const int64_t tok = t0 + tt;
          ok = ok && (hi ? tok <= p_hi : tok <= p_lo);
        }
        const float val = ok ? sc[j][i] * scale : -INFINITY;
        sc[j][i] = val;
        if (hi) mx_hi = fmaxf(mx_hi, val); else mx_lo = fmaxf(mx_lo, val);
      }
    }
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(~0u, mx_lo, 1));
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(~0u, mx_lo, 2));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(~0u, mx_hi, 1));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(~0u, mx_hi, 2));
    const float mn_lo = fmaxf(m_lo_run, mx_lo);
    const float mn_hi = fmaxf(m_hi_run, mx_hi);
    const float rs_lo = mn_lo == -INFINITY ? 1.f : expf(m_lo_run - mn_lo);
    const float rs_hi = mn_hi == -INFINITY ? 1.f : expf(m_hi_run - mn_hi);
    // Probabilities: fp32 for l, bf16 for the c accumulation (the pin).
    // An empty row has a maximum of -infinity. A finite shift keeps
    // exp(-infinity) exactly zero without testing each masked score.
    const float shift_lo = mn_lo == -INFINITY ? 0.f : mn_lo;
    const float shift_hi = mn_hi == -INFINITY ? 0.f : mn_hi;
    uint32_t pa[KK][4], residual[4];
    float la_lo = 0.f, la_hi = 0.f;
#pragma unroll
    for (int j = 0; j < JT; ++j) {
      float pv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const bool hi = i >= 2;
        const float mn = hi ? shift_hi : shift_lo;
        pv[i] = expf(sc[j][i] - mn);
        if (hi) la_hi += pv[i]; else la_lo += pv[i];
      }
      uint32_t lo01, hi01;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo01) : "f"(pv[1]), "f"(pv[0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi01) : "f"(pv[3]), "f"(pv[2]));
      pa[j / 2][(j % 2) * 2 + 0] = lo01;
      pa[j / 2][(j % 2) * 2 + 1] = hi01;
      if constexpr (kCompensate) {
        // Keep the low part alongside P until both products have
        // consumed the same value fragment. No second cache read.
        static_assert(KK == 1 && JT == 2);
        const float r0 = pv[0] - __uint_as_float(lo01 << 16);
        const float r1 = pv[1] - __uint_as_float(lo01 & 0xffff0000u);
        const float r2 = pv[2] - __uint_as_float(hi01 << 16);
        const float r3 = pv[3] - __uint_as_float(hi01 & 0xffff0000u);
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(residual[2 * j]) : "f"(r1), "f"(r0));
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(residual[2 * j + 1]) : "f"(r3), "f"(r2));
      }
    }
    la_lo += __shfl_xor_sync(~0u, la_lo, 1);
    la_lo += __shfl_xor_sync(~0u, la_lo, 2);
    la_hi += __shfl_xor_sync(~0u, la_hi, 1);
    la_hi += __shfl_xor_sync(~0u, la_hi, 2);
    l_lo = l_lo * rs_lo + la_lo;
    l_hi = l_hi * rs_hi + la_hi;
    m_lo_run = mn_lo;
    m_hi_run = mn_hi;
    // O rescale, then O += P . L over the warp's columns.
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      acc[j][0] *= rs_lo;
      acc[j][1] *= rs_lo;
      acc[j][2] *= rs_hi;
      acc[j][3] *= rs_hi;
    }
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      if constexpr (kPipe) {
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
          const int col = quarter * CW + j * 8 + lane / 16 * 8;
          const unsigned addr = __cvta_generic_to_shared(sL + (lane % 16) * SQ + tile_col(lane % 16, col));
          uint32_t b[4];
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
          mma_bf16_16816(acc[j], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b[0], b[1]);
          mma_bf16_16816(acc[j + 1], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b[2], b[3]);
          if constexpr (kCompensate) {
            mma_bf16_16816(acc[j], residual[0], residual[1], residual[2], residual[3], b[0], b[1]);
            mma_bf16_16816(acc[j + 1], residual[0], residual[1], residual[2], residual[3], b[2], b[3]);
          }
        }
      } else {
        const int tb = kk * 16 + cc;  // the fragment's first token (k index)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const int d = quarter * CW + j * 8 + r;  // output column (n index)
          const uint32_t b0 = uint32_t(sL[tb * SQ + d]) | (uint32_t(sL[(tb + 1) * SQ + d]) << 16);
          const uint32_t b1 = uint32_t(sL[(tb + 8) * SQ + d]) | (uint32_t(sL[(tb + 9) * SQ + d]) << 16);
          mma_bf16_16816(acc[j], pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3], b0, b1);
        }
      }
    }
  }

  if constexpr (kDirect) {
    static_assert(kPipe && kGroup == 1 && NT == 16);
    result->maximum[0] = m_lo_run;
    result->maximum[1] = m_hi_run;
    result->sum[0] = l_lo;
    result->sum[1] = l_hi;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) result->values[j][i] = acc[j][i];
    return;
  }

  // Publish the split partials in the combine kernel's layout.
  auto publish = [&](int mrow, float mrun, float lrun, int which) {
    if (mrow >= total_m) return;
    const int qr = mrow / local_heads, h = mrow % local_heads;
    const int64_t idx = (int64_t(qr) * n_split + s) * local_heads + h;
    if (cc == 0) {
      m_ws[idx] = mrun;
      l_ws[idx] = lrun;
    }
    float* crow = c_ws + idx * KV;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int d = quarter * CW + j * 8 + cc;
      *reinterpret_cast<float2*>(crow + d) =
          which == 0 ? make_float2(acc[j][0], acc[j][1])
                     : make_float2(acc[j][2], acc[j][3]);
    }
  };
  publish(m_lo, m_lo_run, l_lo, 0);
  publish(m_hi, m_hi_run, l_hi, 1);
  if constexpr (kGroup > 1) {
    // The group merge: splits s0 .. s0 + kGroup - 1 of this row pair take a
    // ticket (tickets[blockIdx.x * n_groups + g], zero at rest, reset by
    // the last — replay-safe), and the LAST block to arrive merges the
    // group's partials from L2 with the finish kernel's formula — mhat =
    // max m_s, w_s = exp(m_s - mhat), l = sum w_s l_s, c = sum w_s c_s in
    // split order — into the group's partial at split index g of
    // n_split / kGroup (mg_ws / lg_ws / cg_ws), then discards the eight
    // dead c rows from L2. The grouping is fixed per request (kGroup
    // splits a group whatever the batch), so a row's output does not
    // depend on the rows beside it; an empty split (m = -inf, l = 0,
    // c = 0) weighs nothing and an empty group publishes m = -inf, which
    // the finish skips. The fence / ticket order is the router's: a block
    // fences its partial before its ticket; the last fences again before
    // reading them (L2 loads: the rows were written by other SMs).
    __shared__ int s_last;
    __shared__ float s_w[kGroup][M];
    const int g = s / kGroup;
    const int n_groups = n_split / kGroup;
    const int s0 = g * kGroup;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      int32_t* t = tickets + static_cast<int64_t>(blockIdx.x) * n_groups + g;
      const int ticket = atomicAdd(t, 1);
      s_last = ticket == kGroup - 1 ? 1 : 0;
      if (s_last) *t = 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int mrow = static_cast<int>(threadIdx.x); mrow < M; mrow += dense::kThreads) {
      const int m = m0 + mrow;
      if (m >= total_m) continue;
      const int qr = m / local_heads, h = m % local_heads;
      float mb[kGroup], lb[kGroup];
      float mhat = -INFINITY;
#pragma unroll
      for (int b = 0; b < kGroup; ++b) {
        const int64_t idx = (int64_t(qr) * n_split + s0 + b) * local_heads + h;
        mb[b] = __ldcg(m_ws + idx);
        lb[b] = __ldcg(l_ws + idx);
        mhat = fmaxf(mhat, mb[b]);
      }
      float lsum = 0.f;
#pragma unroll
      for (int b = 0; b < kGroup; ++b) {
        const float w = (mhat == -INFINITY || mb[b] == -INFINITY) ? 0.f : expf(mb[b] - mhat);
        lsum += w * lb[b];
        s_w[b][mrow] = w;
      }
      const int64_t gidx = (int64_t(qr) * n_groups + g) * local_heads + h;
      mg_ws[gidx] = mhat;
      lg_ws[gidx] = lsum;
    }
    __syncthreads();
    // The c rows: M rows x KV columns as float4s over the block, kPer
    // outputs a thread a round with every group vector of the round
    // loaded before the first add — 16 L2 loads in flight a thread (one
    // output a round left one block reading 512 KB at ~20 GB/s: a 25 us
    // tail on every launch, 2026-10-23). A dead output (an M-row past the
    // batch) loads the block's first row and stores nothing.
    constexpr int V4 = KV / 4;
    constexpr int kPer = 2;
    const int qr0 = m0 / local_heads, h0 = m0 % local_heads;
    for (int i0 = static_cast<int>(threadIdx.x); i0 < M * V4; i0 += kPer * dense::kThreads) {
      float4 v[kPer][kGroup];
      int mrow[kPer], col[kPer], qr[kPer], h[kPer];
      bool live[kPer];
#pragma unroll
      for (int u = 0; u < kPer; ++u) {
        const int i = i0 + u * dense::kThreads;
        live[u] = i < M * V4 && m0 + i / V4 < total_m;
        mrow[u] = live[u] ? i / V4 : 0;
        col[u] = live[u] ? (i % V4) * 4 : 0;
        const int m = m0 + mrow[u];
        qr[u] = live[u] ? m / local_heads : qr0;
        h[u] = live[u] ? m % local_heads : h0;
#pragma unroll
        for (int b = 0; b < kGroup; ++b)
          v[u][b] = __ldcg(reinterpret_cast<const float4*>(
              c_ws + ((int64_t(qr[u]) * n_split + s0 + b) * local_heads + h[u]) * KV + col[u]));
      }
#pragma unroll
      for (int u = 0; u < kPer; ++u) {
        if (!live[u]) continue;
        float4 csum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int b = 0; b < kGroup; ++b) {
          const float w = s_w[b][mrow[u]];
          csum.x += w * v[u][b].x;
          csum.y += w * v[u][b].y;
          csum.z += w * v[u][b].z;
          csum.w += w * v[u][b].w;
        }
        const int64_t gidx = (int64_t(qr[u]) * n_groups + g) * local_heads + h[u];
        *reinterpret_cast<float4*>(cg_ws + gidx * KV + col[u]) = csum;
      }
    }
    // The group's per-split c rows are dead: discard their 128-byte lines
    // from L2 (the rows are 2 KB on a 256-byte-aligned buffer) so the
    // fifty megabytes a layer never write back to DRAM — after every
    // thread's merge reads of them (a thread ahead discarded lines a
    // thread behind was still loading: the group-prefill invariance gate
    // and the 40-step decode budget caught it, 2026-10-23).
    __syncthreads();
    constexpr int kLines = KV * 4 / 128;
    for (int i = static_cast<int>(threadIdx.x); i < kGroup * M * kLines; i += dense::kThreads) {
      const int b = i / (M * kLines), rem = i % (M * kLines), mrow = rem / kLines, line = rem % kLines;
      const int m = m0 + mrow;
      if (m >= total_m) continue;
      const int qr = m / local_heads, h = m % local_heads;
      const float* row = c_ws + ((int64_t(qr) * n_split + s0 + b) * local_heads + h) * KV;
      asm volatile("discard.global.L2 [%0], 128;" ::"l"(row + line * 32) : "memory");
    }
  }
}

template <int KV, int SD, bool kListed, LatentFormat F, int kGroup = 1, bool kStaged = false,
          bool kCompensate = false>
__global__ __launch_bounds__((kPipelineListed<KV, SD, F, kStaged> ? 128 : dense::kThreads),
                             (attn_flash_min_blocks<KV, SD, kListed>()))
void attn_flash_kernel(
    const uint16_t* __restrict__ q_tilde, const uint8_t* __restrict__ latent,
    const float* __restrict__ latent_scale,
    const int32_t* __restrict__ req_ids, const int64_t* __restrict__ pos,
    const int32_t* __restrict__ topk, int topk_stride,
    const int32_t* __restrict__ counts, int rows, int n_split, int local_heads,
    int block_tokens, const int32_t* __restrict__ block_tables,
    int blocks_per_request, int blocks_total, float scale, float* __restrict__ m_ws,
    float* __restrict__ l_ws, float* __restrict__ c_ws, int32_t* __restrict__ tickets,
    float* __restrict__ mg_ws, float* __restrict__ lg_ws, float* __restrict__ cg_ws, int pair_splits,
    const uint8_t* __restrict__ stage_rows, const int32_t* __restrict__ stage_slot_of,
    const int32_t* __restrict__ stage_state, int stage_tokens) {
  dgpp_pdl_wait();
  attn_flash_walk<KV, SD, kListed, F, kGroup, kStaged, kCompensate, false>(
      q_tilde, latent, latent_scale, req_ids, pos, topk, topk_stride, counts, rows, n_split, local_heads,
      block_tokens, block_tables, blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws,
      lg_ws, cg_ws, pair_splits, stage_rows, stage_slot_of, stage_state, stage_tokens, nullptr);
}

// ---- the staged copy of a launch's distinct rows (dsa_attn_listed_staged) ----
// Three launches ahead of the attention's, in stream order:
//   mark:  every listed token's bit in a bitmap of the request's tokens;
//   scan:  the bitmap's set bits numbered in token order — the token's slot
//          (slot_of[token], slot_token[slot]) — and the bitmap left zero for
//          the next launch; the count and whether it fits the copy to
//          stage_state;
//   rows:  each slot's cache row through the format's load8 into the copy,
//          bf16 [slot][SD].
// The first tile's count of distinct tokens is not known to the host (the
// lists are device data and a prefill chunk is enqueued without a
// readback), so the copy has a fixed capacity and the attention kernel
// reads stage_state: a launch whose distinct tokens exceed it is the
// unstaged one, same bits.
__device__ unsigned long long g_attn_stage_stats[4] = {0, 0, 0, 0};  // launches, not staged, distinct summed, the most
// A row's tokens, one block a row. A bit is tested before it is set: the
// rows of a tile share most of their tokens, so nearly every test finds
// the bit and the atomics are the distinct tokens', not the pairs'. (A
// test that misses a bit another block set a moment ago sets it again.)
__global__ void attn_stage_mark_kernel(const int32_t* __restrict__ topk, int topk_stride,
                                       const int32_t* __restrict__ counts, uint32_t* bitmap, int stage_tokens) {
  dgpp_pdl_wait();
  constexpr int kPer = 4;  // list entries a thread asks for together
  const int cnt = max(counts[blockIdx.x], 0);
  const int32_t* list = topk + int64_t(blockIdx.x) * topk_stride;
  for (int i0 = threadIdx.x; i0 < cnt; i0 += kPer * int(blockDim.x)) {
    int32_t tok[kPer];
    uint32_t word[kPer];
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int i = i0 + u * int(blockDim.x);
      tok[u] = i < cnt ? list[i] : -1;
    }
#pragma unroll
    for (int u = 0; u < kPer; ++u)
      word[u] = (tok[u] >= 0 && tok[u] < stage_tokens) ? __ldcg(bitmap + (tok[u] >> 5)) : 0xFFFFFFFFu;
#pragma unroll
    for (int u = 0; u < kPer; ++u)
      if (((word[u] >> (tok[u] & 31)) & 1u) == 0u) atomicOr(bitmap + (tok[u] >> 5), 1u << (tok[u] & 31));
  }
}

constexpr int kStageScanThreads = 1024;
__global__ void attn_stage_scan_kernel(uint32_t* bitmap, int words, int32_t* slot_of, int32_t* slot_token,
                                       int32_t* stage_state, int slots) {
  dgpp_pdl_wait();
  __shared__ int s_warp[kStageScanThreads / 32];
  // A contiguous run of words a thread: its count, the block's exclusive
  // scan, then its tokens' slots in order.
  const int per = (words + int(blockDim.x) - 1) / int(blockDim.x);
  const int w0 = min(words, int(threadIdx.x) * per), w1 = min(words, w0 + per);
  int mine = 0;
  for (int w = w0; w < w1; ++w) mine += __popc(bitmap[w]);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = mine;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off) incl += up;
  }
  if (lane == 31) s_warp[warp] = incl;
  __syncthreads();
  int at = incl - mine;
  for (int wp = 0; wp < warp; ++wp) at += s_warp[wp];
  if (threadIdx.x == blockDim.x - 1) {
    const int total = at + mine;
    stage_state[kStageDistinct] = total;
    stage_state[kStageOk] = total <= slots ? 1 : 0;
    atomicAdd(&g_attn_stage_stats[0], 1ull);
    if (total > slots) atomicAdd(&g_attn_stage_stats[1], 1ull);
    atomicAdd(&g_attn_stage_stats[2], static_cast<unsigned long long>(total));
    atomicMax(&g_attn_stage_stats[3], static_cast<unsigned long long>(total));
  }
  for (int w = w0; w < w1; ++w) {
    uint32_t m = bitmap[w];
    bitmap[w] = 0u;  // zero at rest: the next launch marks into it
    while (m != 0u) {
      const int b = __ffs(m) - 1;
      m &= m - 1u;
      if (at < slots) {
        slot_token[at] = w * 32 + b;
        slot_of[w * 32 + b] = at;
      }
      ++at;
    }
  }
}

constexpr int kStageRowThreads = 256;
constexpr int kStageRowsPerRound = 32;  // rows a block decodes a round
template <int KV, int SD, LatentFormat F>
__global__ __launch_bounds__(kStageRowThreads) void attn_stage_rows_kernel(
    const uint8_t* __restrict__ latent, const float* __restrict__ latent_scale, const int32_t* __restrict__ bt,
    int block_tokens, int blocks_per_request, int blocks_total, const int32_t* __restrict__ slot_token,
    const int32_t* __restrict__ stage_state, uint8_t* __restrict__ stage_rows) {
  dgpp_pdl_wait();
  constexpr int kU4 = SD / 8;                                             // uint4 a row
  constexpr int kPer = kStageRowsPerRound * kU4 / kStageRowThreads;       // uint4 a thread a round
  static_assert(kStageRowsPerRound * kU4 % kStageRowThreads == 0, "a round's uint4s divide the block's threads");
  constexpr size_t kRowBytes = latent_cache_row_bytes(F, KV, SD - KV);
  constexpr size_t kStageRowBytes = latent_cache_row_bytes(LatentFormat::kBf16, KV, SD - KV);
  __shared__ int32_t s_phys[kStageRowsPerRound];
  if (stage_state[kStageOk] == 0) return;  // more distinct rows than the copy holds: the attention reads the cache
  const int n = stage_state[kStageDistinct];
  for (int s0 = int(blockIdx.x) * kStageRowsPerRound; s0 < n; s0 += int(gridDim.x) * kStageRowsPerRound) {
    if (threadIdx.x < kStageRowsPerRound) {
      const int slot = s0 + int(threadIdx.x);
      int32_t phys = -1;
      if (slot < n) {
        // The listed gather's guard: a block outside the pool stages a zero
        // row and records the anomaly, as the unstaged gather zero-fills.
        const int64_t tok = slot_token[slot];
        const int64_t bidx = tok / block_tokens;
        const int32_t blk = bidx < blocks_per_request ? bt[bidx] : -1;
        if (blk >= 0 && blk < blocks_total)
          phys = static_cast<int32_t>(int64_t(blk) * block_tokens + (tok % block_tokens));
        else
          attn_anomaly_record(tok, blk, -1, -1, slot, n);
      }
      s_phys[threadIdx.x] = phys;
    }
    __syncthreads();
    uint4 val[kPer];
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      const int idx = int(threadIdx.x) + k * kStageRowThreads;
      const int row = idx / kU4, c8 = idx % kU4;
      const int32_t phys = s_phys[row];
      uint4 v = make_uint4(0, 0, 0, 0);
      if (phys >= 0) v = LatentTile<F>::load8(latent, latent_scale, phys, kRowBytes, KV, c8 * 8);
      val[k] = v;
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      const int idx = int(threadIdx.x) + k * kStageRowThreads;
      const int row = idx / kU4, c8 = idx % kU4;
      if (s0 + row < n)
        *reinterpret_cast<uint4*>(stage_rows + int64_t(s0 + row) * int64_t(kStageRowBytes) + c8 * 16) = val[k];
    }
    __syncthreads();  // the round's addresses are rewritten next round
  }
}

constexpr int kCombineStagedSplits = 128;
__global__ void attn_combine_kernel(const float* m_ws, const float* l_ws,
                                    const float* c_ws, int n_split,
                                    int local_heads, int kv_lora,
                                    float* c_out) {
  dgpp_pdl_wait();
  // One block per (row, head): the old (row)-block form launched one block
  // for single-row decode — a single SM merging 64 heads x 512 dims.
  // Every split's m and l are staged once per block, one thread per split
  // (2026-10-20: every thread read every split's m for the maximum and its
  // m and l again per element, and recomputed the exponentials; thread 0
  // now forms the maximum, the weights p_s = exp(m_s - mhat) and the
  // denominator from shared memory — the same arithmetic in the same
  // order, so the outputs are bitwise; csa2's finish has the same form);
  // the element loop reads its n_split c values and the staged weights.
  __shared__ float s_m[kCombineStagedSplits];
  __shared__ float s_l[kCombineStagedSplits];
  __shared__ float s_p[kCombineStagedSplits];
  __shared__ float s_mhat;
  __shared__ float s_den;
  const int64_t r = blockIdx.x;
  const int h = blockIdx.y;
  const int64_t base_m = (r * n_split) * local_heads + h;
  const int64_t total = int64_t(local_heads) * kv_lora;
  const bool staged = n_split <= kCombineStagedSplits;
  float mhat = -INFINITY;
  if (staged) {
    for (int s = threadIdx.x; s < n_split; s += blockDim.x) {
      s_m[s] = m_ws[base_m + int64_t(s) * local_heads];
      s_l[s] = l_ws[base_m + int64_t(s) * local_heads];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float mx = -INFINITY;
      for (int s = 0; s < n_split; ++s) mx = fmaxf(mx, s_m[s]);
      float den = 0.0f;
      if (mx != -INFINITY) {
        for (int s = 0; s < n_split; ++s) {
          const float p = expf(s_m[s] - mx);
          s_p[s] = p;
          den += p * s_l[s];
        }
      }
      s_mhat = mx;
      s_den = den;
    }
    __syncthreads();
    mhat = s_mhat;
  } else {
    for (int s = 0; s < n_split; ++s)
      mhat = fmaxf(mhat, m_ws[base_m + int64_t(s) * local_heads]);
  }
  for (int64_t i = int64_t(h) * kv_lora + threadIdx.x;
       i < int64_t(h + 1) * kv_lora; i += blockDim.x) {
    if (mhat == -INFINITY) {
      c_out[r * total + i] = 0.0f;  // empty row (padding)
      continue;
    }
    float num = 0.0f;
    float den = 0.0f;
    if (staged) {
      for (int s = 0; s < n_split; ++s) num += s_p[s] * c_ws[(r * n_split + s) * total + i];
      den = s_den;
    } else {
      for (int s = 0; s < n_split; ++s) {
        const float p =
            expf(m_ws[base_m + int64_t(s) * local_heads] - mhat);
        num += p * c_ws[(r * n_split + s) * total + i];
        den += p * l_ws[base_m + int64_t(s) * local_heads];
      }
    }
    c_out[r * total + i] = (den > 0.0f) ? num / den : 0.0f;
  }
}

// vout: out[r, h, d] = <c[r, h, :], W_uv[h][d, :]> over kv_lora, for the v
// output rows of every head. One WARP per output row: the lanes read the
// row's kv_lora bf16 as consecutive uint4s (512 contiguous bytes per warp
// instruction), multiply by the shared c row, and a shuffle tree sums the
// 32 partials. Blocks are kVoutRowsPerBlock warps of one head. The
// previous thread-per-row form streamed each row through one thread's
// L1 (34 us per layer for 4 MB); the reassociation is fp32 rounding
// (accepted 2026-09-02). kv_b interleaved: head h's W_uv rows are
// [h*(nope+v)+nope, (h+1)*(nope+v)).
constexpr int kVoutRowsPerBlock = 8;
constexpr int kVoutThreads = 32 * kVoutRowsPerBlock;

__global__ __launch_bounds__(kVoutThreads) void vout_gemm_kernel(
    const float* c, const uint16_t* kv_b, uint16_t* out, int local_heads,
    int nope, int v, int kv_lora) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const int h = blockIdx.y;
  const int d0 = blockIdx.z * kVoutRowsPerBlock;
  const int head_rows = nope + v;
  __shared__ __align__(16) float cs[512];
  for (int cc = threadIdx.x; cc < kv_lora; cc += blockDim.x)
    cs[cc] = c[(r * local_heads + h) * kv_lora + cc];
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int d = d0 + warp;
  if (d >= v) return;
  const uint16_t* wuv =
      kv_b + (int64_t(h) * head_rows + nope) * kv_lora;
  const uint4* w4 = reinterpret_cast<const uint4*>(wuv + int64_t(d) * kv_lora);
  float acc = 0.0f;
  for (int u = lane; u < kv_lora / 8; u += 32) {
    const uint4 wv = w4[u];
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
    const float4 cs4 = *reinterpret_cast<const float4*>(cs + u * 8);
    const float4 cs4b = *reinterpret_cast<const float4*>(cs + u * 8 + 4);
    const float2 w0 = bf16x2_to_float2(w32[0]);
    const float2 w1 = bf16x2_to_float2(w32[1]);
    const float2 w2 = bf16x2_to_float2(w32[2]);
    const float2 w3 = bf16x2_to_float2(w32[3]);
    acc += w0.x * cs4.x;
    acc += w0.y * cs4.y;
    acc += w1.x * cs4.z;
    acc += w1.y * cs4.w;
    acc += w2.x * cs4b.x;
    acc += w2.y * cs4b.y;
    acc += w3.x * cs4b.z;
    acc += w3.y * cs4b.w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
  if (lane == 0) out[(r * local_heads + h) * v + d] = float_to_bf16_bits(acc);
}


// The row-batched decode form (2026-09-26): each warp loads its 1 KB
// W_uv row ONCE into registers (the lane's two uint4, sixteen values) and
// runs the tile's activation rows one after another, each the one-row
// kernel's chain over the staged c row — the lane / element order and the
// shuffle tree above — so every row's bits are the one-row kernel's. A
// block owns kVoutRowsPerBlock weight rows of one head for a tile of
// kVoutTileRows activation rows (grid z = the tiles): the one-row kernel's
// parallelism at a quarter of its W_uv traffic, c staged with float4
// loads, static shared memory as before.
constexpr int kVoutTileRows = 4;

__global__ __launch_bounds__(kVoutThreads) void vout_rows_kernel(
    const float* c, const uint16_t* kv_b, uint16_t* out, int rows,
    int local_heads, int nope, int v, int kv_lora) {
  dgpp_pdl_wait();
  const int h = blockIdx.y;
  const int d0 = blockIdx.x * kVoutRowsPerBlock;
  const int t0 = blockIdx.z * kVoutTileRows;
  const int nr = min(kVoutTileRows, rows - t0);
  const int head_rows = nope + v;
  __shared__ __align__(16) float cs[kVoutTileRows][512];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int d = d0 + warp;
  const bool live = d < v;
  const uint16_t* wuv = kv_b + (int64_t(h) * head_rows + nope) * kv_lora;
  const uint4* w4 = reinterpret_cast<const uint4*>(wuv + int64_t(d) * kv_lora);
  float wf[2][8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int u = lane + 32 * i;
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if (live && u < kv_lora / 8) wv = w4[u];
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = bf16x2_to_float2(w32[j]);
      wf[i][2 * j] = f.x;
      wf[i][2 * j + 1] = f.y;
    }
  }
  const int vec_per_row = kv_lora / 4;
  for (int i = threadIdx.x; i < nr * vec_per_row; i += blockDim.x) {
    const int r = i / vec_per_row, cc = i - r * vec_per_row;
    reinterpret_cast<float4*>(cs[r])[cc] = reinterpret_cast<const float4*>(
        c + (int64_t(t0 + r) * local_heads + h) * kv_lora)[cc];
  }
  __syncthreads();
  if (!live) return;
  for (int r = 0; r < nr; ++r) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int u = lane + 32 * i;
      if (u < kv_lora / 8) {
        const float4 cs4 = *reinterpret_cast<const float4*>(&cs[r][u * 8]);
        const float4 cs4b = *reinterpret_cast<const float4*>(&cs[r][u * 8 + 4]);
        acc += wf[i][0] * cs4.x;
        acc += wf[i][1] * cs4.y;
        acc += wf[i][2] * cs4.z;
        acc += wf[i][3] * cs4.w;
        acc += wf[i][4] * cs4b.x;
        acc += wf[i][5] * cs4b.y;
        acc += wf[i][6] * cs4b.z;
        acc += wf[i][7] * cs4b.w;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0)
      out[(int64_t(t0 + r) * local_heads + h) * v + d] = float_to_bf16_bits(acc);
  }
}

}  // namespace

// ---------------------------------------------------------------------
// The absorb and vout projections on tensor cores (the prefill path,
// 2026-09-05). Both are per-head GEMMs the warp kernels above ran as
// scalar dots — 56 and 67 ms per 2048-token prefill. Same tile plan as the
// MoE tensor-core kernel: 128 rows x 64 columns per block, 64-deep
// k-stages staged in shared memory, bf16 mma.sync m16n8k16 with fp32
// accumulation, eight warps of sixteen rows.
//   absorb: q_tilde[r,h,c] = sum_d q[r,h,d] W_uk[h][d][c] — B is W_uk read
//     transposed into the tile (k = d is W's row);
//   vout:   out[r,h,d] = sum_c c[r,h,c] W_uv[h][d][c] — c is fp32, carried
//     as a three-way bf16 split (c = hi + mid + lo, the full fp32 mantissa;
//     three mmas into one accumulator, so the products are exact and only
//     the fp32 summation order differs from the warp kernel's chain — a
//     two-way split left near-zero outputs formed by cancellation with
//     visible relative error), B is W_uv in its natural [d][c] layout.
// Tolerance-equal to the warp kernels (fp32 summation order); the rows
// path keeps them below 16 rows (decode).
namespace proj {
constexpr int BM = 128, BN = 64, BK = 64, BK_PAD = BK + 8, kThreads = 256;
// vout stages three A tiles (hi, mid, lo): a 32-deep k-stage keeps the
// static shared memory under 48 KB.
constexpr int VBK = 32, VBK_PAD = VBK + 8;
}  // namespace proj
// Rows at or above which the projections take the tensor-core kernels (the
// prefill tiles); the decode path passes tensor_cores=false (2026-09-13,
// its batch up to 16 rows): a batched row must be bitwise the same row
// run alone, and the tensor-core kernels are tolerance-equal, not bitwise,
// to the warp chain.
constexpr int kProjMmaMinRows = 16;

// Reproduce a cached row's reduction order without padding or reading
// extra rows. Decode always uses the warp chain regardless of the batch.
bool projection_mma(bool tensor_cores, int64_t rows, int replay_tile_rows) {
  return tensor_cores && (rows >= kProjMmaMinRows || (rows == 1 && replay_tile_rows >= kProjMmaMinRows));
}

__global__ __launch_bounds__(proj::kThreads) void absorb_q_mma_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kv_b,
    uint16_t* __restrict__ q_tilde, int rows, int local_heads, int nope, int v,
    int kv_lora, int rope) {
  dgpp_pdl_wait();
  using namespace proj;
  __shared__ __align__(16) uint16_t sA[BM][BK_PAD];
  __shared__ __align__(16) uint16_t sB[BN][BK_PAD];
  const int n0 = blockIdx.x * BN;
  const int h = blockIdx.y;
  const int m0 = blockIdx.z * BM;
  const int head_rows = nope + v;
  const int q_head = nope + rope;      // a head's q row
  const int out_head = kv_lora + rope; // a head's absorbed row
  const uint16_t* wuk = kv_b + int64_t(h) * head_rows * kv_lora;  // [nope][kv_lora]
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r = lane / 4, cc = (lane % 4) * 2;
  // The rope tail: the first column block of every head copies its rows'.
  if (n0 == 0)
    for (int i = threadIdx.x; i < BM * rope; i += kThreads) {
      const int mm = i / rope, t = i % rope;
      if (m0 + mm < rows)
        q_tilde[(int64_t(m0 + mm) * local_heads + h) * out_head + kv_lora + t] =
            q[(int64_t(m0 + mm) * local_heads + h) * q_head + nope + t];
    }
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int k0 = 0; k0 < nope; k0 += BK) {
    // A: q rows (bf16, contiguous nope per (row, head)).
    for (int i = threadIdx.x; i < BM * (BK / 8); i += kThreads) {
      const int mm = i / (BK / 8), kq = (i % (BK / 8)) * 8;
      uint4 val = make_uint4(0, 0, 0, 0);
      const int gm = m0 + mm, gk = k0 + kq;
      if (gm < rows && gk + 8 <= nope)
        val = *reinterpret_cast<const uint4*>(q + (int64_t(gm) * local_heads + h) * q_head + gk);
      *reinterpret_cast<uint4*>(&sA[mm][kq]) = val;
    }
    // B transposed: sB[c][d] = W_uk[d][n0 + c]; read W row d along c.
    for (int i = threadIdx.x; i < BK * (BN / 8); i += kThreads) {
      const int dd = i / (BN / 8), c8 = (i % (BN / 8)) * 8;
      const int gd = k0 + dd, gc = n0 + c8;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (gd < nope && gc + 8 <= kv_lora)
        val = *reinterpret_cast<const uint4*>(wuk + int64_t(gd) * kv_lora + gc);
      const uint16_t* e = reinterpret_cast<const uint16_t*>(&val);
#pragma unroll
      for (int t = 0; t < 8; ++t) sB[c8 + t][dd] = e[t];
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      const int ar = warp * 16 + r;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ar][kk + cc]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ar + 8][kk + cc]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ar][kk + cc + 8]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ar + 8][kk + cc + 8]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bn = j * 8 + r;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + cc]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + cc + 8]);
        mma_bf16_16816(acc[j], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }
  const int row_lo = m0 + warp * 16 + r;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int gc = n0 + j * 8 + cc;
    if (gc + 1 < kv_lora || gc < kv_lora) {
      if (row_lo < rows) {
        uint16_t* o = q_tilde + (int64_t(row_lo) * local_heads + h) * out_head + gc;
        o[0] = float_to_bf16_bits(acc[j][0]);
        if (gc + 1 < kv_lora) o[1] = float_to_bf16_bits(acc[j][1]);
      }
      if (row_lo + 8 < rows) {
        uint16_t* o = q_tilde + (int64_t(row_lo + 8) * local_heads + h) * out_head + gc;
        o[0] = float_to_bf16_bits(acc[j][2]);
        if (gc + 1 < kv_lora) o[1] = float_to_bf16_bits(acc[j][3]);
      }
    }
  }
}

__global__ __launch_bounds__(proj::kThreads) void vout_mma_kernel(
    const float* __restrict__ c, const uint16_t* __restrict__ kv_b,
    uint16_t* __restrict__ out, int rows, int local_heads, int nope, int v,
    int kv_lora) {
  dgpp_pdl_wait();
  using namespace proj;
  __shared__ __align__(16) uint16_t sHi[BM][VBK_PAD];
  __shared__ __align__(16) uint16_t sMid[BM][VBK_PAD];
  __shared__ __align__(16) uint16_t sLo[BM][VBK_PAD];
  __shared__ __align__(16) uint16_t sB[BN][VBK_PAD];
  const int n0 = blockIdx.x * BN;  // output columns d
  const int h = blockIdx.y;
  const int m0 = blockIdx.z * BM;
  const int head_rows = nope + v;
  const uint16_t* wuv = kv_b + (int64_t(h) * head_rows + nope) * kv_lora;  // [v][kv_lora]
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r = lane / 4, cc = (lane % 4) * 2;
  float acc[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  for (int k0 = 0; k0 < kv_lora; k0 += VBK) {
    // A: c rows (fp32) split into bf16 hi + lo.
    for (int i = threadIdx.x; i < BM * (VBK / 4); i += kThreads) {
      const int mm = i / (VBK / 4), kq = (i % (VBK / 4)) * 4;
      const int gm = m0 + mm, gk = k0 + kq;
      float4 cv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gm < rows && gk + 4 <= kv_lora)
        cv = *reinterpret_cast<const float4*>(c + (int64_t(gm) * local_heads + h) * kv_lora + gk);
      const float f[4] = {cv.x, cv.y, cv.z, cv.w};
      uint16_t hi[4], mid[4], lo[4];
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        hi[t] = float_to_bf16_bits(f[t]);
        const float r1 = f[t] - bf16_bits_to_float(hi[t]);
        mid[t] = float_to_bf16_bits(r1);
        lo[t] = float_to_bf16_bits(r1 - bf16_bits_to_float(mid[t]));
      }
      *reinterpret_cast<uint2*>(&sHi[mm][kq]) =
          make_uint2(uint32_t(hi[0]) | (uint32_t(hi[1]) << 16), uint32_t(hi[2]) | (uint32_t(hi[3]) << 16));
      *reinterpret_cast<uint2*>(&sMid[mm][kq]) =
          make_uint2(uint32_t(mid[0]) | (uint32_t(mid[1]) << 16), uint32_t(mid[2]) | (uint32_t(mid[3]) << 16));
      *reinterpret_cast<uint2*>(&sLo[mm][kq]) =
          make_uint2(uint32_t(lo[0]) | (uint32_t(lo[1]) << 16), uint32_t(lo[2]) | (uint32_t(lo[3]) << 16));
    }
    // B: W_uv rows d, k = c contiguous.
    for (int i = threadIdx.x; i < BN * (VBK / 8); i += kThreads) {
      const int dd = i / (VBK / 8), kq = (i % (VBK / 8)) * 8;
      const int gd = n0 + dd, gk = k0 + kq;
      uint4 val = make_uint4(0, 0, 0, 0);
      if (gd < v && gk + 8 <= kv_lora)
        val = *reinterpret_cast<const uint4*>(wuv + int64_t(gd) * kv_lora + gk);
      *reinterpret_cast<uint4*>(&sB[dd][kq]) = val;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < VBK; kk += 16) {
      const int ar = warp * 16 + r;
      const uint32_t h0 = *reinterpret_cast<const uint32_t*>(&sHi[ar][kk + cc]);
      const uint32_t h1 = *reinterpret_cast<const uint32_t*>(&sHi[ar + 8][kk + cc]);
      const uint32_t h2 = *reinterpret_cast<const uint32_t*>(&sHi[ar][kk + cc + 8]);
      const uint32_t h3 = *reinterpret_cast<const uint32_t*>(&sHi[ar + 8][kk + cc + 8]);
      const uint32_t m0_ = *reinterpret_cast<const uint32_t*>(&sMid[ar][kk + cc]);
      const uint32_t m1_ = *reinterpret_cast<const uint32_t*>(&sMid[ar + 8][kk + cc]);
      const uint32_t m2_ = *reinterpret_cast<const uint32_t*>(&sMid[ar][kk + cc + 8]);
      const uint32_t m3_ = *reinterpret_cast<const uint32_t*>(&sMid[ar + 8][kk + cc + 8]);
      const uint32_t l0 = *reinterpret_cast<const uint32_t*>(&sLo[ar][kk + cc]);
      const uint32_t l1 = *reinterpret_cast<const uint32_t*>(&sLo[ar + 8][kk + cc]);
      const uint32_t l2 = *reinterpret_cast<const uint32_t*>(&sLo[ar][kk + cc + 8]);
      const uint32_t l3 = *reinterpret_cast<const uint32_t*>(&sLo[ar + 8][kk + cc + 8]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int bn = j * 8 + r;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + cc]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + cc + 8]);
        // Small terms first: lo, mid, then hi (the classic order that keeps
        // the small parts from being absorbed by the large partial sums).
        mma_bf16_16816(acc[j], l0, l1, l2, l3, b0, b1);
        mma_bf16_16816(acc[j], m0_, m1_, m2_, m3_, b0, b1);
        mma_bf16_16816(acc[j], h0, h1, h2, h3, b0, b1);
      }
    }
    __syncthreads();
  }
  const int row_lo = m0 + warp * 16 + r;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int gd = n0 + j * 8 + cc;
    if (gd < v) {
      if (row_lo < rows) {
        uint16_t* o = out + (int64_t(row_lo) * local_heads + h) * v + gd;
        o[0] = float_to_bf16_bits(acc[j][0]);
        if (gd + 1 < v) o[1] = float_to_bf16_bits(acc[j][1]);
      }
      if (row_lo + 8 < rows) {
        uint16_t* o = out + (int64_t(row_lo + 8) * local_heads + h) * v + gd;
        o[0] = float_to_bf16_bits(acc[j][2]);
        if (gd + 1 < v) o[1] = float_to_bf16_bits(acc[j][3]);
      }
    }
  }
}

// ---------------------------------------------------------------------
// Shared-memory opt-in
// ---------------------------------------------------------------------

namespace {

// Populated by dsa_prepare_kernel_smem(); the launchers only read them.
int g_select_smem_cap = -1;
int g_attn_smem_cap = -1;

}  // namespace

void dsa_prepare_kernel_smem() {
  if (g_select_smem_cap < 0) {
    int cap = 0;
    DGPP_CUDA_OK(cudaDeviceGetAttribute(
        &cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    g_select_smem_cap = cap - 1024;  // leave room for static smem + alignment
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        select_decode_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        g_select_smem_cap));
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        select_decode_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        g_select_smem_cap));
    // The 64-head instantiations (DeepSeek-V4-Flash's indexer): the opt-in is per kernel symbol.
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        select_decode_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        g_select_smem_cap));
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        select_decode_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        g_select_smem_cap));
    // The prefill select at select_k 2048 (a 4096-key tile) needs ~56 KB.
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        select_prefill_kernel<false, 2 * kSelectTile>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, g_select_smem_cap));
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        select_prefill_kernel<true, 2 * kSelectTile>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, g_select_smem_cap));
  }
  if (g_attn_smem_cap < 0) {
    int cap = 0;
    DGPP_CUDA_OK(cudaDeviceGetAttribute(
        &cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    g_attn_smem_cap = cap - 1024;
    // Every format's instantiation: the opt-in is per kernel symbol.
    const auto opt_in = [&](auto tag) {
      constexpr LatentFormat F = decltype(tag)::value;
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_partial_kernel<F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          g_attn_smem_cap));
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_flash_kernel<512, 512, false, F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(dense::Geo<512, 512>::smem_bytes)));
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_flash_kernel<256, 256, false, F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(dense::Geo<256, 256>::smem_bytes)));
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_flash_kernel<512, 576, false, F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(dense::Geo<512, 576>::smem_bytes)));
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_flash_kernel<512, 512, true, F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(dense::Geo<512, 512>::smem_bytes)));
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_flash_kernel<256, 256, true, F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(dense::Geo<256, 256>::smem_bytes)));
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          attn_flash_kernel<512, 576, true, F>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(dense::Geo<512, 576>::smem_bytes)));
      // The staged forms (a quantized cache's): their own kernel symbols.
      if constexpr (F != LatentFormat::kBf16) {
        DGPP_CUDA_OK(cudaFuncSetAttribute(
            attn_flash_kernel<512, 512, true, F, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(dense::Geo<512, 512>::smem_bytes)));
        DGPP_CUDA_OK(cudaFuncSetAttribute(
            attn_flash_kernel<256, 256, true, F, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(dense::Geo<256, 256>::smem_bytes)));
        DGPP_CUDA_OK(cudaFuncSetAttribute(
            attn_flash_kernel<512, 576, true, F, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            int(dense::Geo<512, 576>::smem_bytes)));
      }
    };
    opt_in(std::integral_constant<LatentFormat, LatentFormat::kBf16>{});
    opt_in(std::integral_constant<LatentFormat, LatentFormat::kFp8>{});
    opt_in(std::integral_constant<LatentFormat, LatentFormat::kFp4>{});
    opt_in(std::integral_constant<LatentFormat, LatentFormat::kFp8Block>{});
    opt_in(std::integral_constant<LatentFormat, LatentFormat::kFp4Block>{});
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        attn_flash_kernel<512, 512, true, LatentFormat::kFp4Block, 1, true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, int(dense::Geo<512, 512, 16>::smem_bytes)));
  }
}

// ---------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------

void dsa_fwht_quant_rows(const void* q_bf16, int64_t rows, void* q_fp8,
                         float* q_scale, cudaStream_t stream) {
  fwht_quant_rows_kernel<<<unsigned(rows), 128, 128 * sizeof(float), stream>>>(
      static_cast<const uint16_t*>(q_bf16),
      static_cast<uint8_t*>(q_fp8), q_scale);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_fold_weights(const float* weights, const float* q_scale, float* out,
                      int64_t n, float scale, cudaStream_t stream) {
  const int blocks = unsigned((n + 255) / 256);
  fold_weights_kernel<<<blocks, 256, 0, stream>>>(weights, q_scale, out, n,
                                                  scale);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
// An index score can straddle the cutoff when its dot-product order
// changes with the verification width. Use the same GEMV chain for every
// width. Both matrices are small, so distribute the token rows across
// blocks and read the activation directly from the cache.
template <int Batch>
__global__ void glm_index_gemv_kernel(const uint16_t* hidden, const uint16_t* wk, const uint16_t* wp,
                                      uint16_t* keys, float* weights) {
  dgpp_pdl_wait();
  constexpr int H = 6144;
  const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.y * Batch;
  const uint16_t* w = col < 128 ? wk + col * H : wp + (col - 128) * H;
  float acc[Batch];
  bf16_gemv::row_dots<Batch>(w, hidden + row * H, H, lane, acc);
  if (lane != 0) return;
#pragma unroll
  for (int i = 0; i < Batch; ++i) {
    if (col < 128)
      keys[(row + i) * 128 + col] = float_to_bf16_bits(acc[i]);
    else
      weights[(row + i) * 32 + col - 128] = acc[i];
  }
}
}  // namespace

void dsa_glm_index_gemv(const void* hidden, const void* wk, const void* wp, void* keys,
                        float* weights, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  auto launch = [&](auto batch) {
    constexpr int n = decltype(batch)::value;
    constexpr int threads = 128;
    constexpr int blocks = (128 + 32) / (threads / 32);
    glm_index_gemv_kernel<n><<<dim3(blocks, rows / n), threads, 0, stream>>>(
        static_cast<const uint16_t*>(hidden), static_cast<const uint16_t*>(wk),
        static_cast<const uint16_t*>(wp), static_cast<uint16_t*>(keys), weights);
  };
  if (rows >= 8 && rows % 2 == 0)
    launch(std::integral_constant<int, 2>{});
  else
    launch(std::integral_constant<int, 1>{});
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_k_layernorm(const void* k_raw, int64_t k_stride, const void* w,
                     const void* b, void* k_out, int64_t rows, int dim,
                     float eps, cudaStream_t stream) {
  k_layernorm_kernel<<<unsigned(rows), 128, 0, stream>>>(
      static_cast<const uint16_t*>(k_raw), k_stride,
      static_cast<const uint16_t*>(w), static_cast<const uint16_t*>(b),
      static_cast<uint16_t*>(k_out), dim, eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_glm_quarter_norm(const uint16_t* qkv, uint16_t* q, uint16_t* kv, int rows,
                          const uint16_t* qw, const uint16_t* kvw, float eps, cudaStream_t stream, bool exl) {
  if (exl && rows <= 8)
    glm_quarter_norm_kernel<<<rows, 256, 0, stream>>>(qkv, q, kv, qw, kvw, eps);
  else if (exl)
    fused_qkv_rmsnorm_kernel<true, true><<<rows, 256, 0, stream>>>(qkv, 0, q, kv, 2048, 512, qw, kvw, eps);
  else
    fused_qkv_rmsnorm_kernel<true><<<rows, 256, 0, stream>>>(qkv, 2624, q, kv, 2048, 512, qw, kvw, eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_fused_qkv_rmsnorm(const void* qkv, void* q_c, void* kv_c, int q_dim,
                           int kv_dim, int64_t rows, const void* q_w,
                           const void* kv_w, float eps, cudaStream_t stream,
                           int64_t row_stride) {
  if (row_stride <= 0) row_stride = q_dim + kv_dim;
  if (row_stride < q_dim + kv_dim)
    throw std::invalid_argument("dsa_fused_qkv_rmsnorm: row stride below q_dim + kv_dim");
  fused_qkv_rmsnorm_kernel<false><<<unsigned(rows), 256, 0, stream>>>(
      static_cast<const uint16_t*>(qkv), row_stride, static_cast<uint16_t*>(q_c),
      static_cast<uint16_t*>(kv_c), q_dim, kv_dim,
      static_cast<const uint16_t*>(q_w), static_cast<const uint16_t*>(kv_w),
      eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

// ---- interleaved RoPE ---------------------------------------------------

namespace {
// One thread per (row, head, pair): the three-rounding rotation of the
// header's contract, contraction-proof so the host table walk matches
// bit for bit.
__global__ void rope_interleave_kernel(
    const uint16_t* __restrict__ x, int64_t x_row_stride, int64_t x_head_stride,
    int heads, int half, const int64_t* __restrict__ pos,
    const uint16_t* __restrict__ table, int64_t table_positions,
    uint16_t* __restrict__ out, int64_t out_row_stride, int64_t out_head_stride,
    int64_t total) {
  dgpp_pdl_wait();
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int i = int(idx % half);
  const int64_t rh = idx / half;
  const int h = int(rh % heads);
  const int64_t r = rh / heads;
  const uint16_t* src = x + r * x_row_stride + int64_t(h) * x_head_stride + 2 * i;
  uint16_t* dst = out + r * out_row_stride + int64_t(h) * out_head_stride + 2 * i;
  const uint16_t x0b = src[0], x1b = src[1];
  int64_t p = pos[r];
  if (p < 0) {  // padding row: carried through unrotated
    dst[0] = x0b;
    dst[1] = x1b;
    return;
  }
  if (p >= table_positions) p = table_positions - 1;
  const float c = bf16_bits_to_float(table[(p * 2) * half + i]);
  const float s = bf16_bits_to_float(table[(p * 2 + 1) * half + i]);
  const float x0 = bf16_bits_to_float(x0b), x1 = bf16_bits_to_float(x1b);
  const float t1 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x0, c)));
  const float t2 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x1, s)));
  const float u1 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x1, c)));
  const float u2 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x0, s)));
  dst[0] = float_to_bf16_bits(__fsub_rn(t1, t2));
  dst[1] = float_to_bf16_bits(__fadd_rn(u1, u2));
}

// The same rotation over up to kRopeMaxSegments independent (x, out)
// segments in ONE launch (2026-10-13): a thread finds its segment by its
// global index against the segments' cumulative totals and then runs the
// kernel above's per-element arithmetic verbatim, so every element's bits
// are the single-segment launch's. The projection chain issues one of
// these after the GEMVs that feed the rotations instead of one launch
// per rotation (two to four a layer).
struct RopeSegDev {
  const uint16_t* x;
  uint16_t* out;
  int64_t x_row_stride, x_head_stride, out_row_stride, out_head_stride;
  int heads;
  int64_t total;  // rows * heads * half
};
struct RopeSegsDev {
  RopeSegDev seg[kRopeMaxSegments];
  int count;
};
__device__ __forceinline__ void rope_pair(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
                                          int64_t p, int i, int half, const uint16_t* __restrict__ table,
                                          int64_t table_positions) {
  const uint16_t x0b = src[0], x1b = src[1];
  if (p < 0) {  // padding row: carried through unrotated
    dst[0] = x0b;
    dst[1] = x1b;
    return;
  }
  if (p >= table_positions) p = table_positions - 1;
  const float c = bf16_bits_to_float(table[(p * 2) * half + i]);
  const float s = bf16_bits_to_float(table[(p * 2 + 1) * half + i]);
  const float x0 = bf16_bits_to_float(x0b), x1 = bf16_bits_to_float(x1b);
  const float t1 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x0, c)));
  const float t2 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x1, s)));
  const float u1 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x1, c)));
  const float u2 = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(x0, s)));
  dst[0] = float_to_bf16_bits(__fsub_rn(t1, t2));
  dst[1] = float_to_bf16_bits(__fadd_rn(u1, u2));
}
__global__ void rope_interleave_multi_kernel(RopeSegsDev segs, int half, const int64_t* __restrict__ pos,
                                             const uint16_t* __restrict__ table, int64_t table_positions,
                                             int64_t total) {
  dgpp_pdl_wait();
  int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int s = 0;
  while (s + 1 < segs.count && idx >= segs.seg[s].total) {
    idx -= segs.seg[s].total;
    ++s;
  }
  const RopeSegDev& g = segs.seg[s];
  const int i = int(idx % half);
  const int64_t rh = idx / half;
  const int h = int(rh % g.heads);
  const int64_t r = rh / g.heads;
  rope_pair(g.x + r * g.x_row_stride + int64_t(h) * g.x_head_stride + 2 * i,
            g.out + r * g.out_row_stride + int64_t(h) * g.out_head_stride + 2 * i, pos[r], i, half, table,
            table_positions);
}
}  // namespace

void dsa_rope_interleave_multi(const DsaRopeSegment* segs, int count, int rope_dim, const int64_t* pos,
                               const void* table, int64_t table_positions, int64_t rows, cudaStream_t stream) {
  if (rows <= 0 || count <= 0) return;
  if (count > kRopeMaxSegments || !segs || !pos || !table || rope_dim <= 0 || rope_dim % 2 != 0 ||
      table_positions <= 0)
    throw std::invalid_argument("dsa_rope_interleave_multi: bad arguments");
  const int half = rope_dim / 2;
  RopeSegsDev d{};
  d.count = 0;
  int64_t total = 0;
  for (int s = 0; s < count; ++s) {
    if (!segs[s].x || !segs[s].out || segs[s].heads <= 0)
      throw std::invalid_argument("dsa_rope_interleave_multi: bad segment");
    RopeSegDev& g = d.seg[d.count++];
    g.x = static_cast<const uint16_t*>(segs[s].x);
    g.out = static_cast<uint16_t*>(segs[s].out);
    g.x_row_stride = segs[s].x_row_stride;
    g.x_head_stride = segs[s].x_head_stride;
    g.out_row_stride = segs[s].out_row_stride;
    g.out_head_stride = segs[s].out_head_stride;
    g.heads = segs[s].heads;
    g.total = rows * int64_t(segs[s].heads) * half;
    total += g.total;
  }
  const unsigned blocks = unsigned((total + 255) / 256);
  rope_interleave_multi_kernel<<<blocks, 256, 0, stream>>>(d, half, pos, static_cast<const uint16_t*>(table),
                                                           table_positions, total);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_rope_table_host(double theta, int rope_dim, int64_t positions,
                         uint16_t* out) {
  if (rope_dim <= 0 || rope_dim % 2 != 0 || positions <= 0 || out == nullptr)
    throw std::invalid_argument("dsa_rope_table_host: bad arguments");
  const int half = rope_dim / 2;
  // inv_freq = 1 / theta^(2i / rope_dim): the power in double, rounded to
  // fp32 (transformers' fp32 powf differs by at most an fp32 ulp; the
  // double form is what every host and the python reference reproduce
  // exactly — the reproducibility matters more than the last ulp of a
  // number the fp32 position product then rounds again).
  std::vector<float> inv(static_cast<size_t>(half), 0.0f);
  const float base = static_cast<float>(theta);
  for (int i = 0; i < half; ++i) {
    const float e = static_cast<float>(2 * i) / static_cast<float>(rope_dim);
    inv[size_t(i)] =
        static_cast<float>(1.0 / std::pow(static_cast<double>(base), static_cast<double>(e)));
  }
  for (int64_t p = 0; p < positions; ++p)
    for (int i = 0; i < half; ++i) {
      // The fp32 position product (the reference's), then the trig in
      // double rounded to fp32 and to bf16 — the same on every host and
      // in the python reference (np.float32(np.cos(np.float64(ang)))).
      const float ang = static_cast<float>(p) * inv[size_t(i)];
      out[(p * 2) * half + i] = float_to_bf16_bits(
          static_cast<float>(std::cos(static_cast<double>(ang))));
      out[(p * 2 + 1) * half + i] = float_to_bf16_bits(
          static_cast<float>(std::sin(static_cast<double>(ang))));
    }
}

void dsa_rope_interleave(const void* x, int64_t x_row_stride,
                         int64_t x_head_stride, int heads, int rope_dim,
                         const int64_t* pos, const void* table,
                         int64_t table_positions, void* out,
                         int64_t out_row_stride, int64_t out_head_stride,
                         int64_t rows, cudaStream_t stream) {
  if (rows <= 0 || heads <= 0) return;
  if (!x || !pos || !table || !out || rope_dim <= 0 || rope_dim % 2 != 0 ||
      table_positions <= 0)
    throw std::invalid_argument("dsa_rope_interleave: bad arguments");
  const int half = rope_dim / 2;
  const int64_t total = rows * int64_t(heads) * half;
  const unsigned blocks = unsigned((total + 255) / 256);
  rope_interleave_kernel<<<blocks, 256, 0, stream>>>(
      static_cast<const uint16_t*>(x), x_row_stride, x_head_stride, heads, half,
      pos, static_cast<const uint16_t*>(table), table_positions,
      static_cast<uint16_t*>(out), out_row_stride, out_head_stride, total);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_kpool_compress_write(const void* k, int64_t k_stride,
                              const void* gate, int64_t gate_stride,
                              const float* ape, const int32_t* block_table,
                              int pools_per_block, int64_t first_pool,
                              int n_pools, void* index_k, float* index_scale,
                              int kpool, int dim, cudaStream_t stream) {
  if (n_pools <= 0) return;
  kpool_compress_write_kernel<<<unsigned(n_pools), 128,
                                dim * sizeof(float), stream>>>(
      static_cast<const uint16_t*>(k), k_stride,
      static_cast<const uint16_t*>(gate), gate_stride, ape, block_table,
      pools_per_block, first_pool, n_pools, static_cast<uint8_t*>(index_k),
      index_scale, kpool, dim);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_kpool_tail_seed(const void* k, int64_t k_stride, const void* gate,
                         int64_t gate_stride, const int32_t* req_ids,
                         const int64_t* pos, int64_t tokens, void* tail,
                         int kpool, int dim, cudaStream_t stream) {
  if (tokens <= 0) return;
  kpool_tail_seed_kernel<<<unsigned(tokens), 128, 0, stream>>>(
      static_cast<const uint16_t*>(k), k_stride,
      static_cast<const uint16_t*>(gate), gate_stride, req_ids, pos, tokens,
      static_cast<uint16_t*>(tail), kpool, dim);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_kpool_decode_update(const void* k, int64_t k_stride,
                             const void* gate, int64_t gate_stride,
                             const float* ape, const int32_t* req_ids,
                             const int64_t* pos, const int32_t* req_spans,
                             int num_requests,
                             const int32_t* block_tables,
                             int blocks_per_request, void* tail,
                             void* index_k, float* index_scale,
                             int pools_per_block, int kpool, int dim,
                             cudaStream_t stream, void* tail_snapshots) {
  if (num_requests <= 0) return;
  kpool_decode_update_kernel<<<unsigned(num_requests), 128,
                               dim * sizeof(float), stream>>>(
      static_cast<const uint16_t*>(k), k_stride,
      static_cast<const uint16_t*>(gate), gate_stride, ape, req_ids, pos,
      req_spans, block_tables, blocks_per_request,
      static_cast<uint16_t*>(tail), static_cast<uint8_t*>(index_k),
      index_scale, pools_per_block, kpool, dim,
      static_cast<uint16_t*>(tail_snapshots));
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_latent_append(const void* latent_rows, const int32_t* req_ids,
                       const int64_t* pos, int64_t tokens,
                       const int32_t* block_tables, int blocks_per_request,
                       int block_tokens, void* latent_cache, int kv_lora,
                       cudaStream_t stream, LatentFormat format,
                       float* latent_scale, const void* rope_rows, int rope_dim) {
  if (tokens <= 0) return;
  if (latent_format_has_row_scale(format) && latent_scale == nullptr)
    throw std::invalid_argument("dsa_latent_append: a quantized cache needs its scales");
  if (rope_dim < 0 || rope_dim % 8 != 0 || (rope_dim > 0 && rope_rows == nullptr) ||
      (rope_dim > 0 && kv_lora % 8 != 0))
    throw std::invalid_argument("dsa_latent_append: a rope tail needs its rows and widths in 8s");
  const size_t row_bytes = latent_cache_row_bytes(format, kv_lora, rope_dim);
  const uint16_t* rr = static_cast<const uint16_t*>(rope_rows);
  switch (format) {
    case LatentFormat::kBf16:
      if (kv_lora % 8 != 0) DGPP_CUDA_OK(cudaErrorInvalidValue);
      latent_append_kernel<<<unsigned(tokens), kLatentAppendThreads, 0, stream>>>(
          static_cast<const uint16_t*>(latent_rows), req_ids, pos, block_tables,
          blocks_per_request, block_tokens,
          static_cast<uint8_t*>(latent_cache), kv_lora, row_bytes, rr, rope_dim);
      break;
    case LatentFormat::kFp8:
      if (kv_lora % 8 != 0 || kv_lora > 8 * kLatentAppendThreads)
        DGPP_CUDA_OK(cudaErrorInvalidValue);
      latent_append_fp8_kernel<<<unsigned(tokens), kLatentAppendThreads, 0, stream>>>(
          static_cast<const uint16_t*>(latent_rows), req_ids, pos, block_tables,
          blocks_per_request, block_tokens, static_cast<uint8_t*>(latent_cache),
          latent_scale, kv_lora, row_bytes, rr, rope_dim);
      break;
    case LatentFormat::kFp4:
      if (kv_lora % kLatentFp4Block != 0 ||
          kv_lora > kLatentFp4Block * kLatentAppendThreads)
        DGPP_CUDA_OK(cudaErrorInvalidValue);
      latent_append_fp4_kernel<<<unsigned(tokens), kLatentAppendThreads, 0, stream>>>(
          static_cast<const uint16_t*>(latent_rows), req_ids, pos, block_tables,
          blocks_per_request, block_tokens, static_cast<uint8_t*>(latent_cache),
          latent_scale, kv_lora, row_bytes, rr, rope_dim);
      break;
    case LatentFormat::kFp8Block:
      if (kv_lora % kLatentFp8BlockGroup != 0 || kv_lora > 8 * kLatentAppendThreads)
        DGPP_CUDA_OK(cudaErrorInvalidValue);
      latent_append_fp8block_kernel<<<unsigned(tokens), kLatentAppendThreads, 0, stream>>>(
          static_cast<const uint16_t*>(latent_rows), req_ids, pos, block_tables,
          blocks_per_request, block_tokens, static_cast<uint8_t*>(latent_cache),
          kv_lora, row_bytes, rr, rope_dim);
      break;
    case LatentFormat::kFp4Block:
      if (kv_lora % kLatentFp4Block != 0 ||
          kv_lora > kLatentFp4Block * kLatentAppendThreads)
        DGPP_CUDA_OK(cudaErrorInvalidValue);
      latent_append_fp4block_kernel<<<unsigned(tokens), kLatentAppendThreads, 0, stream>>>(
          static_cast<const uint16_t*>(latent_rows), req_ids, pos, block_tables,
          blocks_per_request, block_tokens, static_cast<uint8_t*>(latent_cache),
          kv_lora, row_bytes, rr, rope_dim);
      break;
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_decode_tail_fp8block(void* q, int64_t q_row_stride, int64_t q_head_stride, int q_heads, int q_rope_dim,
                              const int64_t* pos, const float* inv_freq, int64_t* slots, int ring_slots, int window,
                              int32_t* wlist, int32_t* wcounts, int64_t* entry_out, int ratio, const void* kv_rows,
                              const int32_t* req_ids, const int32_t* ring_table, void* ring, int kv_lora, int rows,
                              cudaStream_t stream) {
  if (rows <= 0) return;
  if (q_rope_dim <= 0 || q_rope_dim % 2 != 0) throw std::invalid_argument("dsa_decode_tail_fp8block: rope_dim must be even");
  const int q_half = q_rope_dim / 2;
  if (!q || !pos || !inv_freq || !slots || !wlist || !wcounts || !kv_rows || !req_ids || !ring_table || !ring)
    throw std::invalid_argument("dsa_decode_tail_fp8block: null buffer");
  if (entry_out != nullptr && ratio <= 0) throw std::invalid_argument("dsa_decode_tail_fp8block: a ratio for the entry positions");
  if (kv_lora % 32 != 0 || kv_lora > 1024) throw std::invalid_argument("dsa_decode_tail_fp8block: kv_lora a multiple of 32 up to 1024");
  const size_t cache_row_bytes = latent_row_bytes(LatentFormat::kFp8Block, kv_lora);
  decode_tail_fp8block_kernel<<<unsigned(rows), 256, 0, stream>>>(
      static_cast<uint16_t*>(q), q_row_stride, q_head_stride, q_heads, q_half, pos, inv_freq, slots, ring_slots, window,
      wlist, wcounts, entry_out, ratio, static_cast<const uint16_t*>(kv_rows), req_ids, ring_table,
      static_cast<uint8_t*>(ring), kv_lora, cache_row_bytes);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_gather_index_pools(const int32_t* block_table, int pools_per_block,
                            const void* index_k, const float* index_scale,
                            int64_t n_pools, void* out_k, float* out_scale,
                            int dim, cudaStream_t stream) {
  if (n_pools <= 0) return;
  gather_index_pools_kernel<<<unsigned(n_pools), 128, 0, stream>>>(
      block_table, pools_per_block, static_cast<const uint8_t*>(index_k),
      index_scale, n_pools, static_cast<uint8_t*>(out_k), out_scale, dim);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
constexpr int kSelectMaxRows = 8;      // rows per launch: the kernel's shared-memory bound
constexpr int kSelectLayoutRows = 96;  // rows the workspace is laid out for: the decode batch's cap (the engine's kDecodeRowsMax; 96 since 2026-10-23 for sixteen DSpark slots, 64 for twelve earlier that day, 32 from 2026-09-14 for six)
constexpr int kSelectDefaultGrid = 48;  // a block an SM: the scoring's shared memory leaves room for one
size_t select_align256(size_t b) { return (b + 255) / 256 * 256; }
size_t select_keys_bytes(int rows, int64_t pools, int heads) {
  return select_align256(size_t(rows) * size_t(pools) * (heads == 8 ? sizeof(uint32_t) : sizeof(uint64_t)));
}
size_t select_hist_bytes(int rows) {
  return select_align256(size_t(rows) * kSelectHistBins * 4);
}
// A row's selection bitmap: one bit a pool, in 32-bit words.
int64_t select_bitmap_words(int64_t pools) { return (pools + 31) / 32; }
size_t select_bitmap_bytes(int rows, int64_t pools) {
  return select_align256(size_t(rows) * size_t(select_bitmap_words(pools)) * 4);
}
}  // namespace

size_t dsa_select_workspace_bytes(int max_rows, int64_t max_pools, int heads) {
  if (max_rows <= 0 || max_rows > kSelectLayoutRows || max_pools <= 0)
    throw std::invalid_argument("dsa_select_workspace_bytes: rows in [1, 96], pools > 0");
  // Laid out for kSelectLayoutRows rows regardless of max_rows:
  // the histograms follow the keys at a FIXED offset the launcher derives
  // the same way, whatever row count a call brings. (They used to follow
  // the call's own rows of keys, so a one-row call — the sampled
  // fallback's eager verify or re-draft — put its histogram inside row 1's
  // keys, which every two-row replay writes: a garbage histogram, a
  // partial best[] fill, stale shared-memory pool ids expanded into token
  // ids, and the listed attention reading an unmapped page.)
  (void)max_rows;
  return select_keys_bytes(kSelectLayoutRows, max_pools, heads) + select_hist_bytes(kSelectLayoutRows) +
         select_bitmap_bytes(kSelectLayoutRows, max_pools);
}

void dsa_select_decode(const void* q_fp8, const float* w_folded,
                       const int32_t* req_ids, const int64_t* pos, int rows,
                       const int32_t* block_tables, int blocks_per_request,
                       const void* index_k, const float* index_scale,
                       int pools_per_block, int heads, int dim, int select_k,
                       int kpool, int max_selected, int32_t* topk_out,
                       int32_t* out_counts, void* select_ws,
                       int64_t ws_max_pools, int32_t* counter_ws,
                       int grid_blocks, cudaStream_t stream, bool relu, bool four_active_heads) {
  if (rows <= 0) return;
  if (four_active_heads && heads != 8) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (heads != 32 && heads != 64 && !(heads == 8 && relu && dim == 128 && kpool == 1 &&
                                      pools_per_block > 0 && pools_per_block % 16 == 0))
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  // The radix path has no tile; the expansion bounds select_k.
  if (select_k <= 0 || select_k > kSelectMaxK) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (rows > kSelectLayoutRows) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (select_ws == nullptr || ws_max_pools <= 0) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (reinterpret_cast<uintptr_t>(select_ws) % 256 != 0) DGPP_CUDA_OK(cudaErrorInvalidValue);
  dsa_prepare_kernel_smem();
  uint64_t* keys_ws = static_cast<uint64_t*>(select_ws);
  // The histograms at the workspace's fixed offset (dsa_select_workspace_bytes).
  int32_t* hist_ws = reinterpret_cast<int32_t*>(
      static_cast<char*>(select_ws) + select_keys_bytes(kSelectLayoutRows, ws_max_pools, heads));
  // The rows' selection bitmaps behind the histograms, at the same fixed layout.
  uint32_t* bitmap_ws = reinterpret_cast<uint32_t*>(
      reinterpret_cast<char*>(hist_ws) + select_hist_bytes(kSelectLayoutRows));
  const int64_t bitmap_stride = select_bitmap_words(ws_max_pools);
  if (heads == 8) {
    const int stripes = std::max(1, 96 / rows);
    static_assert(3 * kCompactQueries <= kSelectLayoutRows);
    const bool filter = rows <= kCompactQueries && ws_max_pools >= kCompactMin;
    const int words = filter ? kCompactQueries * kSelectHistBins + rows : rows * kSelectHistBins;
    select_counter_reset_kernel<<<(words + 255) / 256, 256, 0, stream>>>(counter_ws, hist_ws, words);
    const auto score = [&]<bool Paired, bool Wide>() {
      score_eight_kernel<Paired, Wide><<<dim3(stripes, rows), 256, 0, stream>>>(
          static_cast<const uint8_t*>(q_fp8), w_folded, req_ids, pos, rows, block_tables, blocks_per_request,
          static_cast<const uint8_t*>(index_k), index_scale, pools_per_block, select_k,
          static_cast<uint32_t*>(select_ws), ws_max_pools, hist_ws);
    };
    // A scalar verification can cover five to eight consecutive queries.
    // Share the index read across the entire group in that case.
    if (four_active_heads && rows >= 32) score.template operator()<true, false>();
    else if (rows > 4 && rows <= 8) score.template operator()<false, true>();
    else score.template operator()<false, false>();
    if (filter)
      compact_eight_kernel<<<dim3(96, rows), 256, 0, stream>>>(
          pos, select_k, static_cast<uint32_t*>(select_ws), ws_max_pools, hist_ws, bitmap_ws, bitmap_stride);
    const size_t smem = select_tail_bytes(false, select_k);
    // Refinement scans the score keys with one block per query. Small
    // batches need more warps per block to keep those reads in flight.
    const int threads = rows <= 8 ? 1024 : rows <= 32 ? 512 : 256;
    // Keep the compact-key branch out of the bulk prefill scan. The
    // launch shape and workspace are fixed even under graph capture.
    const auto refine = [&]<bool Compact>() {
      select_decode_kernel<true, false, true, Compact><<<dim3(1, rows), threads, smem, stream>>>(
          static_cast<const uint8_t*>(q_fp8), w_folded, req_ids, pos, rows,
          block_tables, blocks_per_request, static_cast<const uint8_t*>(index_k), index_scale,
          pools_per_block, heads, select_k, kpool, max_selected, topk_out, out_counts,
          keys_ws, ws_max_pools, hist_ws, bitmap_ws, bitmap_stride, counter_ws);
    };
    if (filter) refine.template operator()<true>();
    else refine.template operator()<false>();
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  // Row groups of at most kSelectMaxRows (2026-09-13, the decode batch's
  // cap lifted to 16). A row's keys are its own whatever rows share its
  // launch (the rows of one request share the index's bytes, not their
  // scores), so a group is the same result at any grouping; the groups run
  // in stream order through the same counters (each launch's last block
  // resets them). Up to eight rows, every single-stream shape, is one
  // launch.
  const int max_rows = kSelectMaxRows;
  for (int g = 0; g < rows; g += max_rows) {
    const int grows = std::min(max_rows, rows - g);
    // The q of the rows a block scores together and its key tiles, whatever
    // the rows of the launch; every row's weights; the histograms' and
    // phase 2's bytes.
    const bool wide = heads == 64;
    const size_t smem = size_t(select_share_rows(wide)) * (wide ? select_mma_q_bytes(heads) : kE4QBytes) +
                        (wide ? kMmaSelKeyBytes : kE4KeyBytes) + size_t(grows) * heads * 4 +
                        select_tail_bytes(wide, select_k);
    if (smem > size_t(g_select_smem_cap)) DGPP_CUDA_OK(cudaErrorInvalidValue);
    // The grid is (stripes, rows): a row's stripes are the grid's x.
    const int want_blocks = std::max(grid_blocks > 0 ? grid_blocks : kSelectDefaultGrid, grows);
    const int blocks = std::max(1, want_blocks / grows);
    const int grid_y = grows;
    int32_t* ghist = hist_ws + int64_t(g) * kSelectHistBins;
    select_counter_reset_kernel<<<4, 256, 0, stream>>>(counter_ws, ghist,
                                                       grows * kSelectHistBins);
    const auto launch = [&](auto tag, auto wide_tag) {
      select_decode_kernel<decltype(tag)::value, decltype(wide_tag)::value><<<dim3(blocks, grid_y), 256, smem, stream>>>(
          static_cast<const uint8_t*>(q_fp8) + int64_t(g) * heads * 128,
          w_folded + int64_t(g) * heads, req_ids + g, pos + g, grows,
          block_tables, blocks_per_request,
          static_cast<const uint8_t*>(index_k), index_scale, pools_per_block,
          heads, select_k, kpool, max_selected, topk_out + int64_t(g) * max_selected,
          out_counts + g, keys_ws + int64_t(g) * ws_max_pools, ws_max_pools, ghist,
          bitmap_ws + int64_t(g) * bitmap_stride, bitmap_stride, counter_ws);
    };
    if (wide) {
      if (relu) launch(std::true_type{}, std::true_type{});
      else launch(std::false_type{}, std::true_type{});
    } else if (relu) {
      launch(std::true_type{}, std::false_type{});
    } else {
      launch(std::false_type{}, std::false_type{});
    }
    DGPP_CUDA_OK(cudaGetLastError());
  }
}

void dsa_select_debug_phases(uint64_t out[8]) {
  DGPP_CUDA_OK(cudaMemcpyFromSymbol(out, g_select_phase, sizeof(unsigned long long) * 8));
}

unsigned long long dsa_attn_anomalies(long long out[6], bool clear,
                                      cudaStream_t stream) {
  // Stream-ordered: a legacy-stream symbol copy synchronizes
  // with every blocking stream of the device — in a loopback world that
  // is the peer rank's stream, mid-replay and waiting on this rank.
  unsigned long long count = 0;
  DGPP_CUDA_OK(cudaMemcpyFromSymbolAsync(&count, g_attn_anomaly_count, sizeof(count), 0,
                                         cudaMemcpyDeviceToHost, stream));
  long long first[6] = {0, 0, 0, 0, 0, 0};
  DGPP_CUDA_OK(cudaMemcpyFromSymbolAsync(first, g_attn_anomaly, sizeof(first), 0,
                                         cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  if (out != nullptr) for (int i = 0; i < 6; ++i) out[i] = first[i];
  if (clear && count != 0) {
    static const unsigned long long zero = 0;
    DGPP_CUDA_OK(cudaMemcpyToSymbolAsync(g_attn_anomaly_count, &zero, sizeof(zero), 0,
                                         cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  }
  return count;
}

unsigned long long dsa_select_anomalies(long long out[6], bool clear,
                                        cudaStream_t stream) {
  unsigned long long count = 0;
  DGPP_CUDA_OK(cudaMemcpyFromSymbolAsync(&count, g_select_anomaly_count, sizeof(count), 0,
                                         cudaMemcpyDeviceToHost, stream));
  long long first[6] = {0, 0, 0, 0, 0, 0};
  DGPP_CUDA_OK(cudaMemcpyFromSymbolAsync(first, g_select_anomaly, sizeof(first), 0,
                                         cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  if (out != nullptr) for (int i = 0; i < 6; ++i) out[i] = first[i];
  if (clear && count != 0) {
    static const unsigned long long zero = 0;
    DGPP_CUDA_OK(cudaMemcpyToSymbolAsync(g_select_anomaly_count, &zero, sizeof(zero), 0,
                                         cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  }
  return count;
}

void dsa_prefill_score_keys(const uint8_t* q, const uint8_t* k,
                            const float* w_folded, const float* k_scale,
                            const int64_t* pos, int rows, int64_t pools,
                            int64_t stride, int select_k, int kpool,
                            uint64_t* keys, cudaStream_t stream, bool relu) {
  if (rows <= 0 || pools <= 0) return;
  if (stride < pools) throw std::invalid_argument("DSA score key stride");
  const unsigned blocks = unsigned(((pools + 127) / 128) * rows);
  if (relu)
    prefill_fused_score_keys_kernel<true><<<blocks, 128, 0, stream>>>(
        q, k, w_folded, k_scale, pos, rows, pools, stride, select_k, kpool, keys);
  else
    prefill_fused_score_keys_kernel<false><<<blocks, 128, 0, stream>>>(
        q, k, w_folded, k_scale, pos, rows, pools, stride, select_k, kpool, keys);
  DGPP_CUDA_OK(cudaGetLastError());
}

size_t dsa_select_prefill_workspace_bytes(int rows, int64_t dot_stride, int select_k) {
  // Partitioned calls have rows < 96 and a power-of-two partition count
  // bringing rows * parts to at most 190. Reserve 192 leaves, independent
  // of context. A leaf retains only select_k keys.
  return (size_t(rows) * size_t(dot_stride) + size_t(192) * size_t(select_k)) * sizeof(uint64_t);
}

void dsa_select_prefill_keys(const uint64_t* keys, int64_t stride,
                             const int64_t* pos, int rows, int64_t pools,
                             int select_k, int kpool, int max_selected,
                             int32_t* topk_out, int32_t* out_counts,
                             uint64_t* partials, cudaStream_t stream) {
  if (rows <= 0) return;
  if (select_k <= 0 || select_k > kSelectMaxK || stride < pools)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  int parts = 1;
  while (parts * rows < 96 && 2 * parts <= pools / (2 * select_k)) parts *= 2;
  const size_t bytes = (size_t(select_k) * 3 + kSelectHistBins +
                        kSelectStopCandidates + 1) * sizeof(uint32_t);
  prefill_select_keys_kernel<<<dim3(unsigned(rows), unsigned(parts)), 256, bytes, stream>>>(
      keys, stride, pos, pools, select_k, kpool, max_selected,
      topk_out, out_counts, parts, partials);
  const size_t merge_bytes = (size_t(5) * select_k + 1) * sizeof(uint32_t);
  for (int step = 1; step < parts; step *= 2)
    prefill_merge_keys_kernel<<<dim3(unsigned(rows), unsigned(parts / (2 * step))),
                               256, merge_bytes, stream>>>(
        partials, pos, parts, step, select_k, kpool, max_selected, topk_out, out_counts);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_select_prefill(const float* dot, int64_t dot_stride,
                        const float* w_folded, const float* k_scale,
                        const int64_t* pos, int rows, int64_t n_pools,
                        int heads, int select_k, int kpool, int max_selected,
                        int32_t* topk_out, int32_t* out_counts,
                        cudaStream_t stream, bool relu, void* workspace) {
  if (rows <= 0) return;
  if (heads != 32) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (select_k <= 0 || select_k > kSelectMaxK) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (workspace && n_pools > kSelectTile) {
    auto* keys = static_cast<uint64_t*>(workspace);
    auto* partials = keys + int64_t(rows) * dot_stride;
    const dim3 grid(unsigned((n_pools + 255) / 256), unsigned(rows));
    if (relu)
      prefill_score_keys_kernel<true><<<grid, 256, 0, stream>>>(
          dot, dot_stride, w_folded, k_scale, pos, n_pools, select_k, kpool, keys);
    else
      prefill_score_keys_kernel<false><<<grid, 256, 0, stream>>>(
          dot, dot_stride, w_folded, k_scale, pos, n_pools, select_k, kpool, keys);
    dsa_select_prefill_keys(keys, dot_stride, pos, rows, n_pools, select_k,
                            kpool, max_selected, topk_out, out_counts, partials, stream);
    return;
  }
  // The tile: 2 * select_k keys or more (kSelectTile up to 1024, twice
  // that for the full model's 2048).
  const bool wide = select_k > kSelectTile / 2;
  const int tile = wide ? 2 * kSelectTile : kSelectTile;
  const size_t smem = size_t(select_k) * 8 + size_t(tile) * 8 + (select_k + 1) * 4;
  if (wide) {
    dsa_prepare_kernel_smem();
    if (smem > size_t(g_select_smem_cap)) DGPP_CUDA_OK(cudaErrorInvalidValue);
  }
  const auto launch = [&](auto relu_tag, auto tile_tag) {
    select_prefill_kernel<decltype(relu_tag)::value, decltype(tile_tag)::value>
        <<<unsigned(rows), 256, smem, stream>>>(
            dot, dot_stride, w_folded, k_scale, pos, rows, n_pools, heads, select_k,
            kpool, max_selected, topk_out, out_counts);
  };
  if (relu) {
    if (wide) launch(std::true_type{}, std::integral_constant<int, 2 * kSelectTile>{});
    else launch(std::true_type{}, std::integral_constant<int, kSelectTile>{});
  } else {
    if (wide) launch(std::false_type{}, std::integral_constant<int, 2 * kSelectTile>{});
    else launch(std::false_type{}, std::integral_constant<int, kSelectTile>{});
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_absorb_q(const void* q, const void* kv_b, void* q_tilde,
                  int64_t rows, int local_heads, int nope, int v, int kv_lora,
                  cudaStream_t stream, int rope, bool tensor_cores, int replay_tile_rows) {
  if (rows <= 0) return;
  // kv_lora % 8: uint4 weight streaming (8 bf16 per load); 512 % kv_lora:
  // static q smem + column mapping; the rope tail in 8s (uint4 q rows).
  if (nope > 256 || kv_lora % 8 != 0 || 512 % kv_lora != 0 || rope < 0 ||
      rope % 8 != 0)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (projection_mma(tensor_cores, rows, replay_tile_rows) && nope % 16 == 0 && kv_lora % 8 == 0 &&
      reinterpret_cast<uintptr_t>(q) % 16 == 0 &&
      (int64_t(local_heads) * (nope + rope)) % 8 == 0) {
    dim3 grid{unsigned((kv_lora + proj::BN - 1) / proj::BN), unsigned(local_heads),
              unsigned((rows + proj::BM - 1) / proj::BM)};
    absorb_q_mma_kernel<<<grid, proj::kThreads, 0, stream>>>(
        static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(kv_b),
        static_cast<uint16_t*>(q_tilde), int(rows), local_heads, nope, v, kv_lora,
        rope);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  if (rows == 1) {
    dim3 grid{unsigned(rows), unsigned(local_heads)};
    absorb_q_kernel<<<grid, kAbsorbThreads, 0, stream>>>(
        static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(kv_b),
        static_cast<uint16_t*>(q_tilde), local_heads, nope, v, kv_lora, rope);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  // The row-batched form: tiles of up to four rows per block, the exact
  // tile for two or three rows (a partial last tile only wastes FMAs).
  const auto launch = [&](auto tile) {
    constexpr int kTile = decltype(tile)::value;
    dim3 grid{unsigned((rows + kTile - 1) / kTile), unsigned(local_heads)};
    absorb_q_rows_kernel<kTile><<<grid, kAbsorbThreads, 0, stream>>>(
        static_cast<const uint16_t*>(q), static_cast<const uint16_t*>(kv_b),
        static_cast<uint16_t*>(q_tilde), int(rows), local_heads, nope, v, kv_lora, rope);
  };
  switch (rows) {
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    default: launch(std::integral_constant<int, 4>{}); break;
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_attn_partial(const void* q_tilde, const void* latent_cache,
                      const int32_t* req_ids, const int32_t* topk,
                      int topk_stride, const int32_t* counts, int rows,
                      int n_split, int local_heads, int kv_lora,
                      int block_tokens, const int32_t* block_tables,
                      int blocks_per_request, float scale, float* m_ws,
                      float* l_ws, float* c_ws, cudaStream_t stream,
                      LatentFormat format, const float* latent_scale, int rope) {
  if (rows <= 0) return;
  if (latent_format_has_row_scale(format) && latent_scale == nullptr)
    throw std::invalid_argument("dsa_attn_partial: a quantized cache needs its scales");
  if (rope < 0 || rope % 8 != 0 || rope > kAttnMaxRopeSlice * 128)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  // hpb in {1,2,4,8,16}: local_heads must divide across head-group blocks,
  // and blockDim(128)/hpb gives the per-head dim groups (the butterfly
  // reduce handles any power-of-two group count up to blockDim). kv_lora
  // must give every group a nonempty 8-multiple slice: kv_lora >= groups
  // and kv_lora % groups must keep the vec path's 8-wide windows aligned.
  // Heads per block: 16 unless a thread's dim window would exceed the
  // register window (kv_lora / (128 / hpb) <= kAttnMaxDslice).
  int hpb = local_heads < 16 ? local_heads : 16;
  while (hpb > 1 && kv_lora / (128 / hpb) > kAttnMaxDslice) hpb /= 2;
  if (local_heads % hpb != 0 || 128 % hpb != 0)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (kv_lora % 8 != 0) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (kv_lora < 128 / hpb) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (kv_lora / (128 / hpb) > kAttnMaxDslice) DGPP_CUDA_OK(cudaErrorInvalidValue);
  // Padded strides (see the kernel's bank-conflict note): must mirror the
  // kernel's gstride/row_stride arithmetic exactly.
  const int groups = 128 / hpb;
  const int dslice = kv_lora / groups;
  const int gstride = dslice + 8;
  const int row_stride = groups * gstride + 8 + (rope > 0 ? rope + 8 : 0);
  // A thread's rope slice (ceil(rope / groups)) must fit its registers.
  if (rope > 0 && (rope + groups - 1) / groups > kAttnMaxRopeSlice)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  const size_t smem = (kAttnTile * row_stride * 2 +
                        hpb * (kAttnTile + 1) * 4 + hpb * 4 + 15) &
                      ~size_t(15);
  dsa_prepare_kernel_smem();
  if (smem > size_t(g_attn_smem_cap)) DGPP_CUDA_OK(cudaErrorInvalidValue);
  dim3 grid{unsigned(rows), unsigned(n_split),
            unsigned(local_heads / hpb)};
  const auto launch = [&](auto tag) {
    constexpr LatentFormat F = decltype(tag)::value;
    attn_partial_kernel<F><<<grid, 128, smem, stream>>>(
        static_cast<const uint16_t*>(q_tilde),
        static_cast<const uint8_t*>(latent_cache), latent_scale, req_ids, topk,
        topk_stride, counts, n_split, local_heads, kv_lora, rope, block_tokens,
        block_tables, blocks_per_request, scale, m_ws, l_ws, c_ws);
  };
  switch (format) {
    case LatentFormat::kBf16:
      launch(std::integral_constant<LatentFormat, LatentFormat::kBf16>{});
      break;
    case LatentFormat::kFp8:
      launch(std::integral_constant<LatentFormat, LatentFormat::kFp8>{});
      break;
    case LatentFormat::kFp4:
      launch(std::integral_constant<LatentFormat, LatentFormat::kFp4>{});
      break;
    case LatentFormat::kFp8Block:
      launch(std::integral_constant<LatentFormat, LatentFormat::kFp8Block>{});
      break;
    case LatentFormat::kFp4Block:
      launch(std::integral_constant<LatentFormat, LatentFormat::kFp4Block>{});
      break;
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
// The staged copy a listed launch gathers from (dsa_attn_listed_staged), or none.
struct AttnStage {
  const uint8_t* rows = nullptr;     // bf16 [slots][kv_lora + rope]
  const int32_t* slot_of = nullptr;  // [tokens]: a listed token's row in the copy
  const int32_t* state = nullptr;    // [kStageDistinct], [kStageOk]
  int tokens = 0;                    // the tokens slot_of covers
  bool compensate_probs = false;
};

template <int KV, int SD, bool kListed, LatentFormat F, int kGroup, bool kStaged>
void launch_attn_flash_variant(dim3 grid, const void* q_tilde,
                               const void* latent_cache, const float* latent_scale,
                               const int32_t* req_ids, const int64_t* pos,
                               const int32_t* topk, int topk_stride,
                               const int32_t* counts, int rows, int n_split,
                               int local_heads, int block_tokens,
                               const int32_t* block_tables, int blocks_per_request,
                               int blocks_total, float scale, float* m_ws, float* l_ws, float* c_ws,
                               int32_t* tickets, float* mg_ws, float* lg_ws, float* cg_ws,
                               cudaStream_t stream, int pair_splits, const AttnStage& stage) {
  constexpr size_t kSmem = dense::Geo<KV, SD, kListed ? 16 : dense::kTile>::smem_bytes;
  constexpr bool kPipe = kPipelineListed<KV, SD, F, kStaged>;
  if constexpr (kPipe) {
    grid = dim3(rows * (local_heads / 16), n_split);
    pair_splits = 0;
  }
  constexpr int threads = kPipe ? 128 : dense::kThreads;
  const auto launch = [&](auto compensate) {
    attn_flash_kernel<KV, SD, kListed, F, kGroup, kStaged, decltype(compensate)::value>
        <<<grid, threads, kSmem, stream>>>(
            static_cast<const uint16_t*>(q_tilde), static_cast<const uint8_t*>(latent_cache), latent_scale,
            req_ids, pos, topk, topk_stride, counts, rows, n_split, local_heads, block_tokens, block_tables,
            blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, pair_splits,
            stage.rows, stage.slot_of, stage.state, stage.tokens);
  };
  if constexpr (kPipe && F == LatentFormat::kFp4Block)
    if (stage.compensate_probs) return launch(std::true_type{});
  launch(std::false_type{});
}

template <int KV, int SD, bool kListed, int kGroup, bool kStaged>
void launch_attn_flash_format(LatentFormat format, dim3 grid, const void* q_tilde,
                              const void* latent_cache, const float* latent_scale,
                              const int32_t* req_ids, const int64_t* pos,
                              const int32_t* topk, int topk_stride,
                              const int32_t* counts, int rows, int n_split,
                              int local_heads, int block_tokens,
                              const int32_t* block_tables, int blocks_per_request,
                              int blocks_total, float scale, float* m_ws, float* l_ws, float* c_ws,
                              int32_t* tickets, float* mg_ws, float* lg_ws, float* cg_ws,
                              cudaStream_t stream, int pair_splits, const AttnStage& stage) {
  switch (format) {
    case LatentFormat::kBf16:
      // A bf16 cache is its own decoded copy: no staged instantiation.
      if constexpr (kStaged)
        DGPP_CUDA_OK(cudaErrorInvalidValue);
      else
        launch_attn_flash_variant<KV, SD, kListed, LatentFormat::kBf16, kGroup, false>(
            grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk, topk_stride,
            counts, rows, n_split, local_heads, block_tokens, block_tables,
            blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits,
            stage);
      break;
    case LatentFormat::kFp8:
      launch_attn_flash_variant<KV, SD, kListed, LatentFormat::kFp8, kGroup, kStaged>(
          grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk, topk_stride,
          counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits,
          stage);
      break;
    case LatentFormat::kFp4:
      launch_attn_flash_variant<KV, SD, kListed, LatentFormat::kFp4, kGroup, kStaged>(
          grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk, topk_stride,
          counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits,
          stage);
      break;
    case LatentFormat::kFp8Block:
      launch_attn_flash_variant<KV, SD, kListed, LatentFormat::kFp8Block, kGroup, kStaged>(
          grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk, topk_stride,
          counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits,
          stage);
      break;
    case LatentFormat::kFp4Block:
      launch_attn_flash_variant<KV, SD, kListed, LatentFormat::kFp4Block, kGroup, kStaged>(
          grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk, topk_stride,
          counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits,
          stage);
      break;
  }
}

template <bool kListed>
bool launch_attn_flash(const void* q_tilde, const void* latent_cache,
                       const int32_t* req_ids, const int64_t* pos,
                       const int32_t* topk, int topk_stride, const int32_t* counts,
                       int rows, int n_split, int local_heads, int kv_lora,
                       int block_tokens, const int32_t* block_tables,
                       int blocks_per_request, float scale, float* m_ws,
                       float* l_ws, float* c_ws, cudaStream_t stream,
                       LatentFormat format, const float* latent_scale, int rope,
                       int blocks_total, int group, int32_t* tickets, float* mg_ws, float* lg_ws,
                       float* cg_ws, const AttnStage* stage = nullptr) {
  if (rows <= 0) return true;
  if (blocks_total < 0) blocks_total = blocks_per_request;
  if (stage != nullptr && (!kListed || group != 1 || format == LatentFormat::kBf16))
    throw std::invalid_argument("dsa attention: the staged form is the listed kernel's, a partial per split, over a quantized cache");
  // The split groups (listed form only): 1, or kAttnSplitGroup dividing
  // n_split with the tickets and the group partials' buffers.
  if (group != 1 && (!kListed || group != kAttnSplitGroup || n_split % kAttnSplitGroup != 0 || tickets == nullptr ||
                     mg_ws == nullptr || lg_ws == nullptr || cg_ws == nullptr))
    throw std::invalid_argument(
        "dsa attention: the split group must be 1, or kAttnSplitGroup dividing n_split with tickets and group buffers (listed form)");
  // The compiled geometries: 512 and 256 without a tail, 512 + 64 with one.
  if (rope == 0 && kv_lora != 512 && kv_lora != 256) return false;  // caller falls back
  if (rope != 0 && !(kv_lora == 512 && rope == 64)) return false;
  if (kListed && (local_heads < 16 || local_heads % 16 != 0)) return false;
  if (local_heads <= 0 || n_split <= 0 || block_tokens <= 0)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (latent_format_has_row_scale(format) && latent_scale == nullptr)
    throw std::invalid_argument("dsa attention: a quantized cache needs its scales");
  if constexpr (kListed) {
    // The TP2 and TP4 Flash window and compressed list fit one 16-key tile per
    // split. Keep the regular kernel for longer lists (including the
    // draft window), single rows and non-grouped or staged attention.
    // A single request often verifies just two or three rows. Even those
    // launches have enough splits to benefit from compact partials.
    if (group == kAttnSplitGroup && (local_heads == 16 || local_heads == 32) && kv_lora == 512 &&
        rope == 0 && rows >= 2 &&
        rows <= 128 && n_split <= 32 && topk_stride > 0 && topk_stride <= 16 * n_split &&
        (reinterpret_cast<uintptr_t>(c_ws) & 15u) == 0 &&
        (format == LatentFormat::kFp8Block || format == LatentFormat::kFp4Block)) {
      auto launch = [&]<LatentFormat F>() {
        auto issue = local_heads == 32 ? launch_listed_grouped<F, 2> : launch_listed_grouped<F, 1>;
        issue(q_tilde, latent_cache, req_ids, topk, topk_stride, counts, rows, n_split, block_tokens,
              block_tables, blocks_per_request, blocks_total, scale, c_ws, mg_ws, lg_ws, cg_ws, stream);
      };
      if (format == LatentFormat::kFp8Block)
        launch.template operator()<LatentFormat::kFp8Block>();
      else
        launch.template operator()<LatentFormat::kFp4Block>();
      return true;
    }
  }
  dsa_prepare_kernel_smem();
  const int total_m = rows * local_heads;
  // The splits pair (see the kernel's layout note) when the slabs are an odd
  // count: the same blocks otherwise, so those launches stay as they were.
  const int slabs = total_m / 16;
  const int pair_splits = kListed && group == 1 && n_split % 2 == 0 && slabs % 2 == 1 ? 1 : 0;
  dim3 grid{unsigned((total_m + dense::kM - 1) / dense::kM), unsigned(n_split)};
  if (pair_splits) grid = dim3{unsigned(slabs), unsigned(n_split / 2)};
  const AttnStage none;
  const AttnStage& st = stage != nullptr ? *stage : none;
  const auto dispatch = [&](auto group_tag, auto staged_tag) {
    constexpr int kG = decltype(group_tag)::value;
    constexpr bool kSt = decltype(staged_tag)::value;
    if (rope == 64) {
      launch_attn_flash_format<512, 576, kListed, kG, kSt>(
          format, grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk,
          topk_stride, counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits, st);
    } else if (kv_lora == 512) {
      launch_attn_flash_format<512, 512, kListed, kG, kSt>(
          format, grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk,
          topk_stride, counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits, st);
    } else {
      launch_attn_flash_format<256, 256, kListed, kG, kSt>(
          format, grid, q_tilde, latent_cache, latent_scale, req_ids, pos, topk,
          topk_stride, counts, rows, n_split, local_heads, block_tokens, block_tables,
          blocks_per_request, blocks_total, scale, m_ws, l_ws, c_ws, tickets, mg_ws, lg_ws, cg_ws, stream, pair_splits, st);
    }
  };
  if constexpr (kListed) {
    if (stage != nullptr)
      dispatch(std::integral_constant<int, 1>{}, std::true_type{});
    else if (group == kAttnSplitGroup)
      dispatch(std::integral_constant<int, kAttnSplitGroup>{}, std::false_type{});
    else
      dispatch(std::integral_constant<int, 1>{}, std::false_type{});
  } else {
    dispatch(std::integral_constant<int, 1>{}, std::false_type{});
  }
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}
}  // namespace

bool dsa_attn_dense(const void* q_tilde, const void* latent_cache,
                    const int32_t* req_ids, const int64_t* pos, int rows,
                    int n_split, int local_heads, int kv_lora, int block_tokens,
                    const int32_t* block_tables, int blocks_per_request,
                    float scale, float* m_ws, float* l_ws, float* c_ws,
                    cudaStream_t stream, LatentFormat format,
                    const float* latent_scale, int rope) {
  return launch_attn_flash<false>(q_tilde, latent_cache, req_ids, pos, nullptr, 0,
                                  nullptr, rows, n_split, local_heads, kv_lora,
                                  block_tokens, block_tables, blocks_per_request,
                                  scale, m_ws, l_ws, c_ws, stream, format,
                                  latent_scale, rope, -1, 1, nullptr, nullptr, nullptr, nullptr);
}

bool dsa_attn_listed(const void* q_tilde, const void* latent_cache,
                     const int32_t* req_ids, const int32_t* topk, int topk_stride,
                     const int32_t* counts, int rows, int n_split, int local_heads,
                     int kv_lora, int block_tokens, const int32_t* block_tables,
                     int blocks_per_request, float scale, float* m_ws, float* l_ws,
                     float* c_ws, cudaStream_t stream, LatentFormat format,
                     const float* latent_scale, int rope, int blocks_total, int group, int32_t* tickets,
                     float* mg_ws, float* lg_ws, float* cg_ws) {
  return launch_attn_flash<true>(q_tilde, latent_cache, req_ids, nullptr, topk,
                                 topk_stride, counts, rows, n_split, local_heads,
                                 kv_lora, block_tokens, block_tables,
                                 blocks_per_request, scale, m_ws, l_ws, c_ws, stream,
                                 format, latent_scale, rope, blocks_total, group, tickets, mg_ws, lg_ws, cg_ws);
}

namespace {
// The staged copy's workspace: [bitmap: a bit a token][slot_of: i32 a
// token][slot_token: i32 a slot][state: 4 i32][rows: slots x score_width
// bf16], each region 256-byte aligned.
struct StageLayout {
  size_t off_slot_of = 0, off_slot_token = 0, off_state = 0, off_rows = 0, total = 0;
  int words = 0;
};
StageLayout stage_layout(int64_t tokens, int slots, int score_width) {
  if (tokens <= 0 || tokens > (int64_t{1} << 30) || slots <= 0 || score_width <= 0)
    throw std::invalid_argument("dsa staged attention: tokens in (0, 2^30], slots and score width positive");
  const auto align = [](size_t b) { return (b + 255) / 256 * 256; };
  StageLayout L;
  L.words = static_cast<int>((tokens + 31) / 32);
  L.off_slot_of = align(size_t(L.words) * 4);
  L.off_slot_token = L.off_slot_of + align(size_t(tokens) * 4);
  L.off_state = L.off_slot_token + align(size_t(slots) * 4);
  L.off_rows = L.off_state + 256;
  L.total = L.off_rows + align(size_t(slots) * size_t(score_width) * 2);
  return L;
}
template <int KV, int SD>
void launch_stage_rows(LatentFormat format, unsigned grid, const void* latent_cache, const float* latent_scale,
                       const int32_t* bt, int block_tokens, int blocks_per_request, int blocks_total,
                       const int32_t* slot_token, const int32_t* state, uint8_t* rows, cudaStream_t stream) {
  const auto go = [&](auto tag) {
    constexpr LatentFormat F = decltype(tag)::value;
    attn_stage_rows_kernel<KV, SD, F><<<grid, kStageRowThreads, 0, stream>>>(
        static_cast<const uint8_t*>(latent_cache), latent_scale, bt, block_tokens, blocks_per_request, blocks_total,
        slot_token, state, rows);
  };
  switch (format) {
    case LatentFormat::kBf16: DGPP_CUDA_OK(cudaErrorInvalidValue); break;
    case LatentFormat::kFp8: go(std::integral_constant<LatentFormat, LatentFormat::kFp8>{}); break;
    case LatentFormat::kFp4: go(std::integral_constant<LatentFormat, LatentFormat::kFp4>{}); break;
    case LatentFormat::kFp8Block: go(std::integral_constant<LatentFormat, LatentFormat::kFp8Block>{}); break;
    case LatentFormat::kFp4Block: go(std::integral_constant<LatentFormat, LatentFormat::kFp4Block>{}); break;
  }
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace

size_t dsa_attn_stage_bytes(int64_t tokens, int slots, int score_width) {
  return stage_layout(tokens, slots, score_width).total;
}

namespace {
AttnStage stage_attention(const void* latent_cache, int32_t req, const int32_t* topk, int topk_stride,
                          const int32_t* counts, int kv_lora, int block_tokens, const int32_t* block_tables,
                          int blocks_per_request, cudaStream_t stream, LatentFormat format,
                          const float* latent_scale, int rope, int blocks_total, void* stage_ws,
                          int64_t stage_tokens, int stage_slots, DsaStageChunk chunk, bool compensate_probs) {
  const StageLayout L = stage_layout(stage_tokens, stage_slots, kv_lora + rope);
  auto* base = static_cast<uint8_t*>(stage_ws);
  auto* bitmap = reinterpret_cast<uint32_t*>(base);
  auto* slot_of = reinterpret_cast<int32_t*>(base + L.off_slot_of);
  auto* slot_token = reinterpret_cast<int32_t*>(base + L.off_slot_token);
  auto* state = reinterpret_cast<int32_t*>(base + L.off_state);
  uint8_t* stage_rows = base + L.off_rows;
  // A token past the request's table row has no cache row: it is not
  // staged, and the attention's resolve zero-fills and records it as the
  // unstaged gather does.
  const int tokens = static_cast<int>(std::min<int64_t>(stage_tokens, int64_t(blocks_per_request) * block_tokens));
  if (chunk.offset == 0) {
    const int words = (tokens + 31) / 32;
    attn_stage_mark_kernel<<<unsigned(chunk.rows), 256, 0, stream>>>(topk, topk_stride, counts, bitmap, tokens);
    DGPP_CUDA_OK(cudaGetLastError());
    attn_stage_scan_kernel<<<1, kStageScanThreads, 0, stream>>>(bitmap, words, slot_of, slot_token, state, stage_slots);
    DGPP_CUDA_OK(cudaGetLastError());
    const int32_t* bt = block_tables + int64_t(req) * blocks_per_request;
    // The rows' grid: two blocks an SM's worth, each walking its rounds of
    // the distinct rows (their count is the device's to know).
    const unsigned row_grid =
        unsigned(std::min<int64_t>(96, (int64_t(stage_slots) + kStageRowsPerRound - 1) / kStageRowsPerRound));
    if (rope == 64)
      launch_stage_rows<512, 576>(format, row_grid, latent_cache, latent_scale, bt, block_tokens, blocks_per_request,
                                  blocks_total, slot_token, state, stage_rows, stream);
    else if (kv_lora == 512)
      launch_stage_rows<512, 512>(format, row_grid, latent_cache, latent_scale, bt, block_tokens, blocks_per_request,
                                  blocks_total, slot_token, state, stage_rows, stream);
    else
      launch_stage_rows<256, 256>(format, row_grid, latent_cache, latent_scale, bt, block_tokens, blocks_per_request,
                                  blocks_total, slot_token, state, stage_rows, stream);
  }
  return {stage_rows, slot_of, state, tokens, compensate_probs};
}

template <bool Main, class Output>
__global__ __launch_bounds__(128, 2) void attn_prefill_kernel(
    const uint16_t* q, DsaPrefillSource main, DsaPrefillSource window, AttnStage m, AttnStage w,
    int rows, int heads, float scale, const float* sink, const int64_t* positions,
    const float* inv_freq, Output* out, uint8_t* scales) {
  dgpp_pdl_wait();
  constexpr int D = 512;
  const int first = blockIdx.x * 16, row = first / heads, head = first % heads;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r = lane / 4, pair = (lane % 4) * 2;

  // Each invocation keeps the unnormalized partial in the same MMA
  // registers that the split path would have published to global memory.
  const auto walk = [&]<LatentFormat F, bool Compensate>(DsaPrefillSource src, AttnStage stage,
                                                         PrefillFragment& result) {
    attn_flash_walk<D, D, true, F, 1, true, Compensate, true>(
        q, src.cache, nullptr, src.requests, nullptr, src.list, src.stride, src.counts, rows, 1, heads,
        src.block_tokens, src.table, src.blocks, src.blocks, scale, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, 0, stage.rows, stage.slot_of, stage.state, stage.tokens, &result);
    __syncthreads();
  };
  PrefillFragment a{}, b;
  if constexpr (Main) walk.template operator()<LatentFormat::kFp4Block, true>(main, m, a);
  walk.template operator()<LatentFormat::kFp8Block, false>(window, w, b);

  // Reuse the two 16-key slabs for the merged heads. An XOR of the
  // four row groups spreads the warp's float2 stores across banks.
  extern __shared__ __align__(16) uint8_t dsmem[];
  float* merged = reinterpret_cast<float*>(dsmem);
#pragma unroll
  for (int hi = 0; hi < 2; ++hi) {
    const int h = r + hi * 8;
    const float ma = Main ? a.maximum[hi] : -INFINITY, mb = b.maximum[hi];
    const float peak = fmaxf(ma, mb);
    const float wa = ma == -INFINITY ? 0.f : expf(ma - peak);
    const float wb = mb == -INFINITY ? 0.f : expf(mb - peak);
    // Keep the same two rounding points and source order as the finish
    // for split partials, regardless of which multiply NVCC contracts.
    float den = __fmaf_rn(wb, b.sum[hi], __fmul_rn(wa, a.sum[hi]));
    if (peak != -INFINITY) den += expf(sink[head + h] - peak);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      float values[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int e = hi * 2 + k;
        const float num = __fmaf_rn(wb, b.values[j][e], __fmul_rn(wa, a.values[j][e]));
        values[k] = peak == -INFINITY ? 0.f : num / den;
      }
      const int col = warp * 128 + j * 8 + pair;
      *reinterpret_cast<float2*>(merged + h * D + (col ^ ((h & 3) * 8))) = make_float2(values[0], values[1]);
    }
  }
  __syncthreads();

  // Consecutive groups of eight lanes now own a full 32-value scale
  // block. Round before and after inverse RoPE as in the scalar path.
  const int64_t p = positions[row];
#pragma unroll 4
  for (int i = 0; i < 16; ++i) {
    const int h = warp * 4 + i / 4, col = (i % 4) * 128 + lane * 4;
    const int64_t offset = int64_t(first + h) * D + col;
    const float* v = merged + h * D + (col ^ ((h & 3) * 8));
    uint16_t bits[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) bits[e] = float_to_bf16_bits(v[e]);
    if (p >= 0) csa2_inverse_head(bits, col, p, inv_freq);
    if constexpr (sizeof(Output) == 2) {
      *reinterpret_cast<ushort4*>(out + offset) = p < 0 ? make_ushort4(0, 0, 0, 0)
                                                        : make_ushort4(bits[0], bits[1], bits[2], bits[3]);
    } else if (p < 0) {
      reinterpret_cast<uint32_t*>(out)[offset / 4] = 0;
      if (col % 32 == 0) scales[offset / 32] = latent_fp8_block_scale_byte(0.f);
    } else {
      csa2_store_fp8(bits, col, out, scales, offset);
    }
  }
}

template <class Output>
void launch_attn_prefill(const uint16_t* queries, const DsaPrefillSource* main, const DsaPrefillSource& window,
                          int rows, int heads, float scale, DsaStageChunk chunk, const float* sink,
                          const int64_t* positions, const float* inv_freq, Output* out, uint8_t* scales,
                          cudaStream_t stream) {
  if (rows <= 0) return;
  if (heads <= 0 || heads % 16 != 0 || chunk.offset < 0 || chunk.rows < rows || chunk.offset > chunk.rows - rows)
    throw std::invalid_argument("dsa prefill: invalid query geometry");
  const auto stage = [&](const DsaPrefillSource& x, LatentFormat format) {
    return stage_attention(x.cache, x.request, x.list, x.stride, x.counts, 512, x.block_tokens, x.table,
                           x.blocks, stream, format, nullptr, 0, x.blocks, x.workspace, x.tokens, x.slots,
                           chunk, format == LatentFormat::kFp4Block);
  };
  const AttnStage w = stage(window, LatentFormat::kFp8Block);
  const AttnStage m = main ? stage(*main, LatentFormat::kFp4Block) : AttnStage{};
  const auto run = [&]<bool Main>() {
    constexpr int shared = 2 * 16 * 512 * sizeof(uint16_t) + 4 * dense::Geo<512, 512, 16>::XF * sizeof(float);
    attn_prefill_kernel<Main, Output><<<rows * (heads / 16), 128, shared, stream>>>(
        queries, main ? *main : DsaPrefillSource{}, window, m, w, rows, heads, scale, sink, positions, inv_freq,
        out, scales);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (main) run.template operator()<true>();
  else run.template operator()<false>();
}

}  // namespace

void dsa_attn_prefill_fp8(const uint16_t* queries, const DsaPrefillSource* main, const DsaPrefillSource& window,
                          int rows, int heads, float scale, DsaStageChunk chunk, const float* sink,
                          const int64_t* positions, const float* inv_freq, uint8_t* out, uint8_t* scales,
                          cudaStream_t stream) {
  launch_attn_prefill(queries, main, window, rows, heads, scale, chunk, sink, positions, inv_freq, out, scales, stream);
}

void dsa_attn_prefill_bf16(const uint16_t* queries, const DsaPrefillSource* main, const DsaPrefillSource& window,
                           int rows, int heads, float scale, DsaStageChunk chunk, const float* sink,
                           const int64_t* positions, const float* inv_freq, uint16_t* out, cudaStream_t stream) {
  launch_attn_prefill(queries, main, window, rows, heads, scale, chunk, sink, positions, inv_freq, out, nullptr, stream);
}

bool dsa_attn_listed_staged(const void* q_tilde, const void* latent_cache, int32_t req,
                            const int32_t* req_ids, const int32_t* topk, int topk_stride,
                            const int32_t* counts, int rows, int n_split, int local_heads,
                            int kv_lora, int block_tokens, const int32_t* block_tables,
                            int blocks_per_request, float scale, float* m_ws, float* l_ws,
                            float* c_ws, cudaStream_t stream, LatentFormat format,
                            const float* latent_scale, int rope, int blocks_total, void* stage_ws,
                            int64_t stage_tokens, int stage_slots, DsaStageChunk chunk, bool compensate_probs) {
  if (rows <= 0) return true;
  if (chunk.rows == 0) chunk.rows = rows;
  if (chunk.offset < 0 || chunk.rows < rows || chunk.offset > chunk.rows - rows)
    throw std::invalid_argument("dsa attention: tile outside the staged chunk");
  // The listed kernel's geometries over a quantized cache (a bf16 cache is
  // its own decoded copy); anything else is the caller's unstaged launch.
  if (stage_ws == nullptr || format == LatentFormat::kBf16) return false;
  if (rope == 0 && kv_lora != 512 && kv_lora != 256) return false;
  if (rope != 0 && !(kv_lora == 512 && rope == 64)) return false;
  if (local_heads < 16 || local_heads % 16 != 0) return false;
  if (req < 0 || block_tokens <= 0 || blocks_per_request <= 0 || topk_stride <= 0)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (reinterpret_cast<uintptr_t>(stage_ws) % 256 != 0) DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (latent_format_has_row_scale(format) && latent_scale == nullptr)
    throw std::invalid_argument("dsa attention: a quantized cache needs its scales");
  if (blocks_total < 0) blocks_total = blocks_per_request;
  const AttnStage stage = stage_attention(latent_cache, req, topk, topk_stride, counts, kv_lora, block_tokens,
                                          block_tables, blocks_per_request, stream, format, latent_scale, rope,
                                          blocks_total, stage_ws, stage_tokens, stage_slots, chunk, compensate_probs);
  return launch_attn_flash<true>(q_tilde, latent_cache, req_ids, nullptr, topk, topk_stride, counts, rows, n_split,
                                 local_heads, kv_lora, block_tokens, block_tables, blocks_per_request, scale, m_ws,
                                 l_ws, c_ws, stream, format, latent_scale, rope, blocks_total, 1, nullptr, nullptr,
                                 nullptr, nullptr, &stage);
}

void dsa_attn_stage_stats(unsigned long long out[4], bool clear, cudaStream_t stream) {
  DGPP_CUDA_OK(cudaMemcpyFromSymbolAsync(out, g_attn_stage_stats, sizeof(unsigned long long) * 4, 0,
                                         cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  if (clear) {
    static const unsigned long long zero[4] = {0, 0, 0, 0};
    DGPP_CUDA_OK(cudaMemcpyToSymbolAsync(g_attn_stage_stats, zero, sizeof(zero), 0, cudaMemcpyHostToDevice, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  }
}

void dsa_attn_combine(const float* m_ws, const float* l_ws, const float* c_ws,
                      int rows, int n_split, int local_heads, int kv_lora,
                      float* c_out, cudaStream_t stream) {
  if (rows <= 0) return;
  // One block per (row, head): 64+ blocks instead of `rows`.
  dim3 grid{unsigned(rows), unsigned(local_heads)};
  attn_combine_kernel<<<grid, 128, 0, stream>>>(
      m_ws, l_ws, c_ws, n_split, local_heads, kv_lora, c_out);
  DGPP_CUDA_OK(cudaGetLastError());
}

void dsa_vout_gemm(const void* c, const void* kv_b, void* out,
                   int64_t rows, int local_heads, int nope, int v,
                   int kv_lora, cudaStream_t stream, bool tensor_cores, int replay_tile_rows) {
  if (rows <= 0) return;
  // kv_lora % 8: uint4 weight streaming; <= 512: static c smem.
  if (kv_lora > 512 || kv_lora % 8 != 0)
    DGPP_CUDA_OK(cudaErrorInvalidValue);
  if (projection_mma(tensor_cores, rows, replay_tile_rows) && kv_lora % 16 == 0 &&
      reinterpret_cast<uintptr_t>(c) % 16 == 0) {
    dim3 grid{unsigned((v + proj::BN - 1) / proj::BN), unsigned(local_heads),
              unsigned((rows + proj::BM - 1) / proj::BM)};
    vout_mma_kernel<<<grid, proj::kThreads, 0, stream>>>(
        static_cast<const float*>(c), static_cast<const uint16_t*>(kv_b),
        static_cast<uint16_t*>(out), int(rows), local_heads, nope, v, kv_lora);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  if (rows == 1) {
    dim3 grid{unsigned(rows), unsigned(local_heads),
              unsigned((v + kVoutRowsPerBlock - 1) / kVoutRowsPerBlock)};
    vout_gemm_kernel<<<grid, kVoutThreads, 0, stream>>>(
        static_cast<const float*>(c), static_cast<const uint16_t*>(kv_b),
        static_cast<uint16_t*>(out), local_heads, nope, v, kv_lora);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  // The row-batched form (float4-staged c rows: c is the combine's fp32
  // output, 16-byte aligned; kv_lora % 8 == 0 keeps the vectors whole).
  if (reinterpret_cast<uintptr_t>(c) % 16 != 0) DGPP_CUDA_OK(cudaErrorInvalidValue);
  dim3 grid{unsigned((v + kVoutRowsPerBlock - 1) / kVoutRowsPerBlock), unsigned(local_heads),
            unsigned((rows + kVoutTileRows - 1) / kVoutTileRows)};
  vout_rows_kernel<<<grid, kVoutThreads, 0, stream>>>(
      static_cast<const float*>(c), static_cast<const uint16_t*>(kv_b),
      static_cast<uint16_t*>(out), int(rows), local_heads, nope, v, kv_lora);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
