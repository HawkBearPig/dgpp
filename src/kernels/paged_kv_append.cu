#include "kernels/paged_kv_append.hpp"

#include <cmath>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

__global__ void kv_append_kernel(const uint16_t* __restrict__ k, int64_t k_row_stride,
                                 const uint16_t* __restrict__ v, int64_t v_row_stride,
                                 const int32_t* __restrict__ req_ids,
                                 const int64_t* __restrict__ pos,
                                 const int32_t* __restrict__ block_tables,
                                 int blocks_per_request, int block_tokens, int kv_heads, int dim,
                                 uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                 float* __restrict__ k_scale, float* __restrict__ v_scale) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const int64_t p = pos[r];
  if (p < 0) return;
  const int32_t blk = block_tables[static_cast<int64_t>(req_ids[r]) * blocks_per_request +
                                   p / block_tokens];
  const int64_t phys = static_cast<int64_t>(blk) * block_tokens + p % block_tokens;
  if (k_scale == nullptr) {
    // bf16: the historical copy, element-strided over the row (bitwise unchanged).
    const int width = kv_heads * dim;
    for (int e = threadIdx.x; e < width; e += blockDim.x) {
      k_cache[phys * width + e] = k[r * k_row_stride + e];
      v_cache[phys * width + e] = v[r * v_row_stride + e];
    }
    return;
  }
  // fp8: cooperative over the block. Stage this token's K/V rows in smem ONCE
  // (a single global read — the previous per-head form read every row twice:
  // an absmax pass then an encode pass), reduce the per-head absmax with one
  // warp per head, then encode every element. k == nullptr: the K half was
  // already written by the fused norm+RoPE+quantize kernel
  // (norm_rope_append_fp8); only V is written here.
  const int width = kv_heads * dim;
  extern __shared__ uint16_t kvstage[];  // [width] k bf16, then [width] v bf16
  uint16_t* kb = kvstage;
  uint16_t* vb = kvstage + width;
  for (int e = threadIdx.x; e < width; e += blockDim.x) {
    kb[e] = k ? k[r * k_row_stride + e] : uint16_t(0);
    vb[e] = v[r * v_row_stride + e];
  }
  __syncthreads();
  float* kinv = reinterpret_cast<float*>(kvstage + 2 * width);
  float* vinv = kinv + kv_heads;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int h = warp; h < kv_heads; h += blockDim.x / 32) {
    float ka = 0.f, va = 0.f;
    for (int e = lane; e < dim; e += 32) {
      if (k) ka = fmaxf(ka, fabsf(bf16_bits_to_float(kb[h * dim + e])));
      va = fmaxf(va, fabsf(bf16_bits_to_float(vb[h * dim + e])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ka = fmaxf(ka, __shfl_xor_sync(~0u, ka, off));
      va = fmaxf(va, __shfl_xor_sync(~0u, va, off));
    }
    if (lane == 0) {
      const auto sk = latent_fp8_row_scale(ka);
      const auto sv = latent_fp8_row_scale(va);
      kinv[h] = sk.inv;
      vinv[h] = sv.inv;
      if (k) k_scale[phys * kv_heads + h] = sk.scale;
      v_scale[phys * kv_heads + h] = sv.scale;
    }
  }
  __syncthreads();
  uint8_t* kdst = reinterpret_cast<uint8_t*>(k_cache);
  uint8_t* vdst = reinterpret_cast<uint8_t*>(v_cache);
  for (int e = threadIdx.x; e < width; e += blockDim.x) {
    const int h = e / dim;
    if (k) kdst[phys * width + e] = latent_fp8_encode(bf16_bits_to_float(kb[e]), kinv[h]);
    vdst[phys * width + e] = latent_fp8_encode(bf16_bits_to_float(vb[e]), vinv[h]);
  }
}

// The fp8 storage form: a pair of bf16 values to two e4m3 codes of value /
// scale (fp32 division, round-to-nearest-even, saturating), low code first.
__device__ __forceinline__ uint16_t e4m3x2_scaled(uint16_t lo, uint16_t hi, float scale) {
  const float a = __fdiv_rn(bf16_bits_to_float(lo), scale);
  const float b = __fdiv_rn(bf16_bits_to_float(hi), scale);
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
}

__global__ void kv_append_fp8_kernel(const uint16_t* __restrict__ k, int64_t k_row_stride,
                                     const uint16_t* __restrict__ v, int64_t v_row_stride,
                                     const int32_t* __restrict__ req_ids,
                                     const int64_t* __restrict__ pos,
                                     const int32_t* __restrict__ block_tables,
                                     int blocks_per_request, int block_tokens, int width,
                                     const float* __restrict__ kv_scales,
                                     uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache) {
  dgpp_pdl_wait();
  const int64_t r = blockIdx.x;
  const int64_t p = pos[r];
  if (p < 0) return;
  const int32_t blk = block_tables[static_cast<int64_t>(req_ids[r]) * blocks_per_request +
                                   p / block_tokens];
  const int64_t phys = static_cast<int64_t>(blk) * block_tokens + p % block_tokens;
  const float ks = kv_scales[0], vs = kv_scales[1];
  for (int e = 2 * threadIdx.x; e < width; e += 2 * blockDim.x) {
    const uint16_t kc = e4m3x2_scaled(k[r * k_row_stride + e], k[r * k_row_stride + e + 1], ks);
    const uint16_t vc = e4m3x2_scaled(v[r * v_row_stride + e], v[r * v_row_stride + e + 1], vs);
    *reinterpret_cast<uint16_t*>(k_cache + phys * width + e) = kc;
    *reinterpret_cast<uint16_t*>(v_cache + phys * width + e) = vc;
  }
}

}  // namespace

void paged_kv_append(const uint16_t* k, int64_t k_row_stride, const uint16_t* v, int64_t v_row_stride,
                     const int32_t* req_ids, const int64_t* pos, int rows,
                     const int32_t* block_tables, int blocks_per_request, int block_tokens,
                     int kv_heads, int dim, uint16_t* k_cache, uint16_t* v_cache,
                     float* k_scale, float* v_scale, cudaStream_t stream) {
  if (rows <= 0) return;
  // k may be null when the fused norm+RoPE+quantize kernel already wrote K.
  if (!v || !req_ids || !pos || !block_tables || !v_cache)
    throw std::invalid_argument("paged_kv_append: null pointer");
  if (k == nullptr && k_scale == nullptr)
    throw std::invalid_argument("paged_kv_append: null k with a bf16 cache");
  if ((k != nullptr && k_cache == nullptr) || (k_scale == nullptr) != (v_scale == nullptr))
    throw std::invalid_argument("paged_kv_append: incomplete cache planes");
  if (kv_heads <= 0 || dim <= 0)
    throw std::invalid_argument("paged_kv_append: heads and dim must be positive");
  const size_t smem =
      k_scale != nullptr ? 2 * static_cast<size_t>(kv_heads) *
                              (dim * sizeof(uint16_t) + sizeof(float)) : 0;
  kv_append_kernel<<<static_cast<unsigned>(rows), 256, smem, stream>>>(
      k, k_row_stride, v, v_row_stride, req_ids, pos, block_tables, blocks_per_request,
      block_tokens, kv_heads, dim, k_cache, v_cache, k_scale, v_scale);
  DGPP_CUDA_OK(cudaGetLastError());
}

void paged_kv_append_fp8(const uint16_t* k, int64_t k_row_stride, const uint16_t* v, int64_t v_row_stride,
                         const int32_t* req_ids, const int64_t* pos, int rows, const int32_t* block_tables,
                         int blocks_per_request, int block_tokens, int kv_heads, int dim, const float* kv_scales,
                         uint8_t* k_cache, uint8_t* v_cache, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!k || !v || !req_ids || !pos || !block_tables || !kv_scales || !k_cache || !v_cache)
    throw std::invalid_argument("paged_kv_append_fp8: null pointer");
  if (((kv_heads * dim) & 1) != 0 || (k_row_stride & 1) != 0 || (v_row_stride & 1) != 0)
    throw std::invalid_argument("paged_kv_append_fp8: the row width and strides must be even");
  kv_append_fp8_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
      k, k_row_stride, v, v_row_stride, req_ids, pos, block_tables, blocks_per_request, block_tokens,
      kv_heads * dim, kv_scales, k_cache, v_cache);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
