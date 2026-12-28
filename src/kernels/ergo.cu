// Amazon Ergo's row kernels — see ergo.hpp.
#include "kernels/ergo.hpp"

#include <cmath>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/exl3_codec.cuh"
#include "kernels/latent_format.hpp"
#include "kernels/pdl.cuh"
#include "models/moe.hpp"

namespace dgpp {
namespace {

constexpr int kRowThreads = 256;  // a block per row: eight warps
constexpr int kRowWarps = kRowThreads / 32;

// Keep the reduction order fixed. First the shuffle tree inside a
// warp, then its partial sums in ascending warp order.
__device__ __forceinline__ void block_partials(float v, float* slot) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  if (threadIdx.x % 32 == 0) slot[threadIdx.x / 32] = v;
  __syncthreads();
}

__device__ __forceinline__ float sum_partials(const float* slot) {
  float s = slot[0];
#pragma unroll
  for (int w = 1; w < kRowWarps; ++w) s = __fadd_rn(s, slot[w]);
  return s;
}

// Broadcast the result through the extra word of shared scratch.
__device__ __forceinline__ float block_sum(float v, float* slot) {
  block_partials(v, slot);
  if (threadIdx.x == 0) slot[kRowWarps] = sum_partials(slot);
  __syncthreads();
  const float total = slot[kRowWarps];
  __syncthreads();  // the scratch is free for the next sum
  return total;
}

// A thread's share of a row's sum of squares: its elements in ascending order.
template <class Load>
__device__ __forceinline__ float thread_squares(int hidden, Load&& load) {
  float s = 0.0f;
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += kRowThreads) {
    const float v = load(c);
    s = __fadd_rn(s, __fmul_rn(v, v));
  }
  return s;
}

__global__ __launch_bounds__(kRowThreads) void ergo_norm_bf16_kernel(const float* __restrict__ h,
                                                                     const float* __restrict__ weight,
                                                                     uint16_t* __restrict__ x, int hidden, float eps) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const float* row = h + static_cast<size_t>(blockIdx.x) * hidden;
  const float ss = block_sum(thread_squares(hidden, [&](int c) { return row[c]; }), slot);
  const float r = rsqrtf(__fadd_rn(ss / static_cast<float>(hidden), eps));
  uint16_t* out = x + static_cast<size_t>(blockIdx.x) * hidden;
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += kRowThreads)
    out[c] = float_to_bf16_bits(__fmul_rn(__fmul_rn(row[c], r), weight[c]));
}

__global__ __launch_bounds__(kRowThreads) void ergo_branch_merge_kernel(const uint16_t* __restrict__ branch,
                                                                        size_t branch_stride,
                                                                        const float* __restrict__ weight,
                                                                        const float* __restrict__ gate_branch,
                                                                        const float* __restrict__ gate_residual,
                                                                        float* __restrict__ h, int hidden, float eps) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const uint16_t* b = branch + static_cast<size_t>(blockIdx.x) * branch_stride;
  const float ss = block_sum(thread_squares(hidden, [&](int c) { return bf16_bits_to_float(b[c]); }), slot);
  const float r = rsqrtf(__fadd_rn(ss / static_cast<float>(hidden), eps));
  float* row = h + static_cast<size_t>(blockIdx.x) * hidden;
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += kRowThreads) {
    const float n = __fmul_rn(__fmul_rn(bf16_bits_to_float(b[c]), r), weight[c]);
    row[c] = __fadd_rn(__fmul_rn(gate_branch[c], n), __fmul_rn(gate_residual[c], row[c]));
  }
}

__global__ void ergo_rope_table_kernel(const int64_t* __restrict__ pos, const float* __restrict__ inv_freq,
                                       float* __restrict__ out, int rows) {
  dgpp_pdl_wait();
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int row = i / (kErgoHeadDim / 2), pair = i % (kErgoHeadDim / 2);
  if (row >= rows) return;
  const int64_t p = pos[row];
  if (p < 0) return;
  const double angle = static_cast<double>(p) * static_cast<double>(inv_freq[pair]);
  float* o = out + static_cast<size_t>(row) * kErgoHeadDim + 2 * pair;
  o[0] = static_cast<float>(cos(angle));
  o[1] = static_cast<float>(sin(angle));
}

// One warp per (row, head): lane l holds elements 4 l .. 4 l + 3 of the
// head, which are the rotary pairs 2 l and 2 l + 1.
__global__ void ergo_qkv_finish_kernel(const float* __restrict__ qkv, int64_t qkv_stride,
                                       const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                       const float* __restrict__ rope, float eps,
                                       const int32_t* __restrict__ req_ids, const int64_t* __restrict__ pos, int rows,
                                       int local_heads, int kv_heads, const int32_t* __restrict__ block_tables,
                                       int blocks_per_request, int block_tokens, uint16_t* __restrict__ q_out,
                                       int64_t q_stride, uint16_t* __restrict__ k_cache,
                                       uint16_t* __restrict__ v_cache, float* __restrict__ k_scale,
                                       float* __restrict__ v_scale) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32;
  const int heads = local_heads + 2 * kv_heads;
  const int64_t gw = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  const int row = static_cast<int>(gw / heads), head = static_cast<int>(gw % heads);
  if (row >= rows) return;
  const int64_t p = pos[row];
  if (p < 0) return;
  const float4 raw = *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(row) * qkv_stride +
                                                      static_cast<size_t>(head) * kErgoHeadDim + 4 * lane);
  // The Linear's rounding.
  float v[4] = {bf16_bits_to_float(float_to_bf16_bits(raw.x)), bf16_bits_to_float(float_to_bf16_bits(raw.y)),
                bf16_bits_to_float(float_to_bf16_bits(raw.z)), bf16_bits_to_float(float_to_bf16_bits(raw.w))};
  const bool is_q = head < local_heads, is_k = !is_q && head < local_heads + kv_heads;
  if (is_q || is_k) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = __fadd_rn(ss, __fmul_rn(v[i], v[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, o));
    const float r = rsqrtf(__fadd_rn(ss / static_cast<float>(kErgoHeadDim), eps));
    const float4 w = *reinterpret_cast<const float4*>((is_q ? q_norm : k_norm) + 4 * lane);
    const float wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(v[i], r), wv[i])));
    if (rope != nullptr) {
      // q' = q cos + rotate_half(q) sin on pairs (2i, 2i + 1):
      // rotate_half gives (-q[2i + 1], q[2i]).
      const float4 cs = *reinterpret_cast<const float4*>(rope + static_cast<size_t>(row) * kErgoHeadDim + 4 * lane);
      const float a0 = __fadd_rn(__fmul_rn(v[0], cs.x), __fmul_rn(-v[1], cs.y));
      const float a1 = __fadd_rn(__fmul_rn(v[1], cs.x), __fmul_rn(v[0], cs.y));
      const float a2 = __fadd_rn(__fmul_rn(v[2], cs.z), __fmul_rn(-v[3], cs.w));
      const float a3 = __fadd_rn(__fmul_rn(v[3], cs.z), __fmul_rn(v[2], cs.w));
      v[0] = a0;
      v[1] = a1;
      v[2] = a2;
      v[3] = a3;
    }
  }
  uint2 bits;
  bits.x = static_cast<uint32_t>(float_to_bf16_bits(v[0])) | (static_cast<uint32_t>(float_to_bf16_bits(v[1])) << 16);
  bits.y = static_cast<uint32_t>(float_to_bf16_bits(v[2])) | (static_cast<uint32_t>(float_to_bf16_bits(v[3])) << 16);
  if (is_q) {
    *reinterpret_cast<uint2*>(q_out + static_cast<size_t>(row) * q_stride + static_cast<size_t>(head) * kErgoHeadDim +
                              4 * lane) = bits;
    return;
  }
  const int32_t block = block_tables[static_cast<size_t>(req_ids[row]) * blocks_per_request + p / block_tokens];
  const size_t slot = static_cast<size_t>(block) * block_tokens + static_cast<size_t>(p % block_tokens);
  const int kv = is_k ? head - local_heads : head - local_heads - kv_heads;
  uint16_t* cache = is_k ? k_cache : v_cache;
  const size_t at = slot * static_cast<size_t>(kv_heads) * kErgoHeadDim + static_cast<size_t>(kv) * kErgoHeadDim +
                    4 * lane;
  if (k_scale == nullptr) {
    *reinterpret_cast<uint2*>(cache + at) = bits;
    return;
  }
  // The fp8 row: the codes of the row's bf16 values under its own scale.
  const float x[4] = {bf16_bits_to_float(static_cast<uint16_t>(bits.x)), bf16_bits_to_float(static_cast<uint16_t>(bits.x >> 16)),
                      bf16_bits_to_float(static_cast<uint16_t>(bits.y)), bf16_bits_to_float(static_cast<uint16_t>(bits.y >> 16))};
  float absmax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) absmax = fmaxf(absmax, __shfl_xor_sync(0xFFFFFFFFu, absmax, o));
  const LatentFp8Scale sc = latent_fp8_row_scale(absmax);
  const uint32_t codes = static_cast<uint32_t>(latent_fp8_encode(x[0], sc.inv)) |
                         (static_cast<uint32_t>(latent_fp8_encode(x[1], sc.inv)) << 8) |
                         (static_cast<uint32_t>(latent_fp8_encode(x[2], sc.inv)) << 16) |
                         (static_cast<uint32_t>(latent_fp8_encode(x[3], sc.inv)) << 24);
  *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(cache) + at) = codes;
  if (lane == 0) (is_k ? k_scale : v_scale)[slot * static_cast<size_t>(kv_heads) + kv] = sc.scale;
}

__global__ void ergo_relu2_bf16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // The reference's ReLU: a NaN stays a NaN.
  const float x = bf16_bits_to_float(in[i]);
  const float u = x < 0.0f ? 0.0f : x;
  out[i] = float_to_bf16_bits(u * u);
}

__global__ void ergo_relu2_rows_bf16_kernel(uint16_t* __restrict__ buf, size_t stride, int width) {
  dgpp_pdl_wait();
  uint16_t* row = buf + static_cast<size_t>(blockIdx.x) * stride;
  for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
    const float x = bf16_bits_to_float(row[c]);
    const float u = x < 0.0f ? 0.0f : x;
    row[c] = float_to_bf16_bits(u * u);
  }
}

// The combine in two launches, so a row's work spreads over the device
// instead of one block: a block per route row for its sum of squares (the
// fixed order of block_sum), then a block per 256 elements of a token row
// for the element chain.
constexpr int kCombineMaxRoutes = 16;
__device__ __forceinline__ size_t combine_row_of(size_t t, int j, int top_k, const int32_t* slot_row, int shared_row0) {
  return slot_row == nullptr ? t * static_cast<size_t>(top_k + 1) + j
         : j < top_k         ? static_cast<size_t>(slot_row[t * top_k + j])
                             : static_cast<size_t>(shared_row0) + t;
}

__global__ void ergo_prepare_single_routes_kernel(const int64_t* position, int32_t* order,
                                                  uint16_t* routes, int top_k, int hidden) {
  dgpp_pdl_wait();
  const int slot = blockIdx.x;
  const bool live = *position >= 0;
  if (threadIdx.x == 0) order[slot] = live ? (slot == 0 ? top_k : slot - 1) : -1;
  if (!live) {
    auto* row = routes + static_cast<size_t>(slot) * hidden;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) row[h] = 0;
  }
}

__global__ void ergo_zero_bf16_kernel(uint16_t* __restrict__ dst, int64_t elems) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elems) dst[i] = 0;
}

__global__ void ergo_prepare_single_routes_ep_kernel(const int32_t* __restrict__ ids,
                                                     const int64_t* __restrict__ position,
                                                     int32_t* __restrict__ order, int top_k,
                                                     int expert_begin, int expert_end, int include_shared) {
  dgpp_pdl_wait();
  const int slot = static_cast<int>(threadIdx.x);
  if (slot > top_k) return;
  const bool live = position == nullptr || *position >= 0;
  if (!live) {
    order[slot] = -1;
    return;
  }
  if (slot == 0) {
    order[0] = include_shared ? top_k : -1;
    return;
  }
  const int j = slot - 1;
  const int32_t e = ids[j];
  order[slot] = (e >= expert_begin && e < expert_end) ? j : -1;
}

__global__ __launch_bounds__(kRowThreads) void ergo_ep_slot_norms_kernel(
    const uint16_t* __restrict__ routes, const int32_t* __restrict__ ids, float* __restrict__ rnorm,
    int hidden, int top_k, int expert_begin, int expert_end, float eps, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const size_t b = blockIdx.x;
  const size_t t = b / static_cast<unsigned>(top_k);
  if (positions && positions[t] < 0) return;
  const int32_t e = ids[b];
  if (e < expert_begin || e >= expert_end) return;
  const int j = static_cast<int>(b - t * static_cast<size_t>(top_k));
  const uint16_t* yj = routes + (t * static_cast<size_t>(top_k + 1) + static_cast<size_t>(j)) *
                                    static_cast<size_t>(hidden);
  const float ss = block_sum(thread_squares(hidden, [&](int c) { return bf16_bits_to_float(yj[c]); }), slot);
  if (threadIdx.x == 0) rnorm[b] = rsqrtf(__fadd_rn(ss / static_cast<float>(hidden), eps));
}

__global__ __launch_bounds__(kRowThreads) void ergo_ep_grouped_norms_kernel(
    const uint16_t* __restrict__ routes, float* __restrict__ rnorm, int hidden, float eps) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const uint16_t* yj = routes + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(hidden);
  const float ss = block_sum(thread_squares(hidden, [&](int c) { return bf16_bits_to_float(yj[c]); }), slot);
  if (threadIdx.x == 0) rnorm[blockIdx.x] = rsqrtf(__fadd_rn(ss / static_cast<float>(hidden), eps));
}

__global__ __launch_bounds__(kRowThreads) void ergo_ep_combine_routed_kernel(
    const uint16_t* __restrict__ routes, const float* __restrict__ rnorm, const int32_t* __restrict__ ids,
    const float* __restrict__ weights, const float* __restrict__ expert_scale, uint16_t* __restrict__ out_routed,
    uint16_t* __restrict__ out_shared, int hidden, int top_k, int expert_begin, int expert_end, int blocks_per_row,
    const int32_t* __restrict__ slot_row, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const size_t t = blockIdx.x / static_cast<unsigned>(blocks_per_row);
  const int c = static_cast<int>(blockIdx.x % static_cast<unsigned>(blocks_per_row)) * kRowThreads +
                static_cast<int>(threadIdx.x);
  if (c >= hidden) return;
  const size_t out_idx = t * static_cast<size_t>(hidden) + static_cast<size_t>(c);
  if (positions && positions[t] < 0) {
    out_routed[out_idx] = 0;
    if (out_shared != nullptr) out_shared[out_idx] = 0;
    return;
  }
  const int32_t* id = ids + t * static_cast<size_t>(top_k);
  const float* wt = weights + t * static_cast<size_t>(top_k);
  float acc = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const int32_t e = id[j];
    if (e < expert_begin || e >= expert_end) continue;
    const size_t route_row = slot_row != nullptr
                                 ? static_cast<size_t>(slot_row[t * static_cast<size_t>(top_k) + static_cast<size_t>(j)])
                                 : t * static_cast<size_t>(top_k + 1) + static_cast<size_t>(j);
    const size_t rnorm_idx = slot_row != nullptr ? route_row
                                                 : t * static_cast<size_t>(top_k) + static_cast<size_t>(j);
    const float yv = bf16_bits_to_float(routes[route_row * static_cast<size_t>(hidden) + static_cast<size_t>(c)]);
    const float scale = expert_scale[static_cast<size_t>(e) * static_cast<size_t>(hidden) + static_cast<size_t>(c)];
    const float z = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(yv, rnorm[rnorm_idx]), scale)));
    const float w = bf16_bits_to_float(float_to_bf16_bits(wt[j]));
    acc = __fadd_rn(acc, __fmul_rn(z, w));
  }
  out_routed[out_idx] = float_to_bf16_bits(acc);
  if (out_shared != nullptr) {
    const size_t shared_row = t * static_cast<size_t>(top_k + 1) + static_cast<size_t>(top_k);
    out_shared[out_idx] = routes[shared_row * static_cast<size_t>(hidden) + static_cast<size_t>(c)];
  }
}

__global__ __launch_bounds__(kRowThreads) void ergo_ep_shared_norms_kernel(
    const uint16_t* __restrict__ shared, float* __restrict__ rnorm, int hidden, float eps,
    const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const size_t t = blockIdx.x;
  if (positions && positions[t] < 0) return;
  const uint16_t* ys = shared + t * static_cast<size_t>(hidden);
  const float ss = block_sum(thread_squares(hidden, [&](int c) { return bf16_bits_to_float(ys[c]); }), slot);
  if (threadIdx.x == 0) rnorm[t] = rsqrtf(__fadd_rn(ss / static_cast<float>(hidden), eps));
}

__global__ __launch_bounds__(kRowThreads) void ergo_ep_finish_kernel(
    const uint16_t* __restrict__ routed, const uint16_t* __restrict__ shared, const float* __restrict__ rnorm,
    const float* __restrict__ shared_scale, uint16_t* __restrict__ out, int hidden, int blocks_per_row,
    const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const size_t t = blockIdx.x / static_cast<unsigned>(blocks_per_row);
  const int c = static_cast<int>(blockIdx.x % static_cast<unsigned>(blocks_per_row)) * kRowThreads +
                static_cast<int>(threadIdx.x);
  if (c >= hidden) return;
  const size_t idx = t * static_cast<size_t>(hidden) + static_cast<size_t>(c);
  if (positions && positions[t] < 0) {
    out[idx] = 0;
    return;
  }
  const float rv = bf16_bits_to_float(routed[idx]);
  const float ys = bf16_bits_to_float(shared[idx]);
  const float zs = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(ys, rnorm[t]), shared_scale[c])));
  out[idx] = float_to_bf16_bits(__fadd_rn(rv, zs));
}

__global__ __launch_bounds__(kRowThreads) void ergo_route_out_rows_kernel(const int32_t* __restrict__ slot_row,
                                                                          int32_t* __restrict__ out_rows, int tokens,
                                                                          int top_k, const int32_t* shared_rows) {
  dgpp_pdl_wait();
  const int i = static_cast<int>(blockIdx.x) * kRowThreads + static_cast<int>(threadIdx.x);
  if (i >= tokens * (top_k + 1)) return;
  const int t = i / (top_k + 1), j = i - t * (top_k + 1);
  if (j < top_k) out_rows[slot_row[t * top_k + j]] = i;
  else out_rows[tokens * top_k + t] = shared_rows ? shared_rows[t] * (top_k + 1) + top_k : i;
}

__global__ __launch_bounds__(kRowThreads) void ergo_route_norms_kernel(const uint16_t* __restrict__ y,
                                                                       float* __restrict__ rnorm, int hidden,
                                                                       int top_k, float eps,
                                                                       const int32_t* __restrict__ slot_row,
                                                                       int shared_row0,
                                                                       const int32_t* __restrict__ tokens, const int64_t* positions) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const size_t listed = blockIdx.x / static_cast<unsigned>(top_k + 1);
  const size_t t = tokens != nullptr ? static_cast<size_t>(tokens[listed]) : listed;
  if (positions && positions[t] < 0) return;
  const int j = static_cast<int>(blockIdx.x % static_cast<unsigned>(top_k + 1));
  const uint16_t* yj = y + combine_row_of(t, j, top_k, slot_row, shared_row0) * static_cast<size_t>(hidden);
  const float ss = block_sum(thread_squares(hidden, [&](int c) { return bf16_bits_to_float(yj[c]); }), slot);
  if (threadIdx.x == 0) rnorm[blockIdx.x] = rsqrtf(__fadd_rn(ss / static_cast<float>(hidden), eps));
}

__global__ __launch_bounds__(kRowThreads) void ergo_moe_combine_kernel(const uint16_t* __restrict__ y,
                                                                       const float* __restrict__ rnorm,
                                                                       const int32_t* __restrict__ ids,
                                                                       const float* __restrict__ weights,
                                                                       const float* __restrict__ expert_scale,
                                                                       const float* __restrict__ shared_scale,
                                                                       uint16_t* __restrict__ out, int hidden,
                                                                       int top_k, int blocks_per_row,
                                                                       const int32_t* __restrict__ slot_row,
                                                                       int shared_row0,
                                                                       const int32_t* __restrict__ tokens, const int64_t* positions) {
  dgpp_pdl_wait();
  const size_t listed = blockIdx.x / static_cast<unsigned>(blocks_per_row);
  const size_t t = tokens != nullptr ? static_cast<size_t>(tokens[listed]) : listed;
  const int c = static_cast<int>(blockIdx.x % static_cast<unsigned>(blocks_per_row)) * kRowThreads +
                static_cast<int>(threadIdx.x);
  if (c >= hidden) return;
  if (positions && positions[t] < 0) {
    out[t * hidden + c] = 0;
    return;
  }
  const float* r = rnorm + listed * static_cast<size_t>(top_k + 1);
  const int32_t* id = ids + t * top_k;
  const float* wt = weights + t * top_k;
  float acc = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const float yv = bf16_bits_to_float(y[combine_row_of(t, j, top_k, slot_row, shared_row0) * hidden + c]);
    const float scale = expert_scale[static_cast<size_t>(id[j]) * hidden + c];
    const float z = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(yv, r[j]), scale)));
    const float w = bf16_bits_to_float(float_to_bf16_bits(wt[j]));
    acc = __fadd_rn(acc, __fmul_rn(z, w));
  }
  const float routed = bf16_bits_to_float(float_to_bf16_bits(acc));
  const float ys = bf16_bits_to_float(y[combine_row_of(t, top_k, top_k, slot_row, shared_row0) * hidden + c]);
  const float zs = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(ys, r[top_k]), shared_scale[c])));
  out[t * static_cast<size_t>(hidden) + c] = float_to_bf16_bits(__fadd_rn(routed, zs));
}

__global__ void ergo_embed_gather_kernel(const float* __restrict__ embed, const int64_t* __restrict__ tokens,
                                         int vocab_begin, float* __restrict__ h, int hidden) {
  dgpp_pdl_wait();
  const size_t row = blockIdx.x;
  const float* src = embed + static_cast<size_t>(tokens[row] - vocab_begin) * hidden;
  float* dst = h + row * static_cast<size_t>(hidden);
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) dst[c] = src[c];
}

__global__ void ergo_embed_gather_bf16_kernel(const float* __restrict__ embed, const int64_t* __restrict__ tokens,
                                              int vocab_begin, int vocab_count, uint16_t* __restrict__ out,
                                              int hidden) {
  dgpp_pdl_wait();
  const size_t row = blockIdx.x;
  const int64_t local = tokens[row] - vocab_begin;
  const bool mine = local >= 0 && local < vocab_count;
  const float* src = embed + static_cast<size_t>(mine ? local : 0) * hidden;
  uint16_t* dst = out + row * static_cast<size_t>(hidden);
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x))
    dst[c] = mine ? float_to_bf16_bits(src[c]) : uint16_t{0};
}

__global__ void ergo_round_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t elems) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elems) out[i] = float_to_bf16_bits(x[i]);
}

__global__ void ergo_place_cols_bf16_kernel(const float* __restrict__ x, int cols, int col0, uint16_t* __restrict__ out,
                                            int width) {
  dgpp_pdl_wait();
  const size_t row = blockIdx.x;
  const float* src = x + row * static_cast<size_t>(cols);
  uint16_t* dst = out + row * static_cast<size_t>(width);
  for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
    const int local = c - col0;
    dst[c] = local >= 0 && local < cols ? float_to_bf16_bits(src[local]) : uint16_t{0};
  }
}

__global__ void ergo_widen_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ out, int64_t elems) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elems) out[i] = bf16_bits_to_float(x[i]);
}

__global__ void ergo_embed_gather_terms_kernel(const float* __restrict__ embed, const int64_t* __restrict__ tokens,
                                               int vocab_begin, int vocab_count, uint16_t* __restrict__ terms,
                                               int hidden) {
  dgpp_pdl_wait();
  const size_t row = blockIdx.x;
  const int64_t local = tokens[row] - vocab_begin;
  const bool mine = local >= 0 && local < vocab_count;
  const float* src = embed + static_cast<size_t>(mine ? local : 0) * hidden;
  uint16_t* dst = terms + row * static_cast<size_t>(3) * hidden;
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x)) {
    uint16_t a = 0, b = 0, d = 0;
    if (mine) {
      const float x = src[c];
      a = float_to_bf16_bits(x);
      const float r1 = __fsub_rn(x, bf16_bits_to_float(a));
      b = float_to_bf16_bits(r1);
      d = float_to_bf16_bits(__fsub_rn(r1, bf16_bits_to_float(b)));
    }
    dst[c] = a;
    dst[hidden + c] = b;
    dst[2 * hidden + c] = d;
  }
}

__global__ void ergo_embed_merge_kernel(const uint16_t* __restrict__ terms, float* __restrict__ h, int hidden) {
  dgpp_pdl_wait();
  const size_t row = blockIdx.x;
  const uint16_t* src = terms + row * static_cast<size_t>(3) * hidden;
  float* dst = h + row * static_cast<size_t>(hidden);
  for (int c = static_cast<int>(threadIdx.x); c < hidden; c += static_cast<int>(blockDim.x))
    dst[c] = __fadd_rn(__fadd_rn(bf16_bits_to_float(src[c]), bf16_bits_to_float(src[hidden + c])),
                       bf16_bits_to_float(src[2 * hidden + c]));
}

// Block (x, y) = window row x of layer y: the K row, then the V row.
__global__ void ergo_window_snapshot_kernel(const uint16_t* __restrict__ k_planes,
                                            const uint16_t* __restrict__ v_planes, size_t plane_elems, int width,
                                            int req, int ring_tokens, int64_t pos, int rows,
                                            uint8_t* __restrict__ blob) {
  dgpp_pdl_wait();
  const int i = static_cast<int>(blockIdx.x), layer = static_cast<int>(blockIdx.y);
  if (i == 0 && layer == 0 && threadIdx.x == 0) *reinterpret_cast<int64_t*>(blob) = pos;
  const int64_t p = pos - rows + i;
  const size_t slot = static_cast<size_t>(req) * ring_tokens + static_cast<size_t>(p < 0 ? 0 : p % ring_tokens);
  const size_t at = static_cast<size_t>(layer) * plane_elems + slot * width;
  uint16_t* dst = reinterpret_cast<uint16_t*>(blob + kErgoWindowBlobHead) +
                  (static_cast<size_t>(layer) * 2 * rows + i) * width;
  uint16_t* dst_v = dst + static_cast<size_t>(rows) * width;
  for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
    dst[c] = p < 0 ? uint16_t{0} : k_planes[at + c];
    dst_v[c] = p < 0 ? uint16_t{0} : v_planes[at + c];
  }
}

__global__ void ergo_window_restore_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ k_planes,
                                           uint16_t* __restrict__ v_planes, size_t plane_elems, int width, int req,
                                           int ring_tokens, int rows) {
  dgpp_pdl_wait();
  const int i = static_cast<int>(blockIdx.x), layer = static_cast<int>(blockIdx.y);
  const int64_t pos = *reinterpret_cast<const int64_t*>(blob);
  const int64_t p = pos - rows + i;
  if (p < 0) return;
  const size_t slot = static_cast<size_t>(req) * ring_tokens + static_cast<size_t>(p % ring_tokens);
  const size_t at = static_cast<size_t>(layer) * plane_elems + slot * width;
  const uint16_t* src = reinterpret_cast<const uint16_t*>(blob + kErgoWindowBlobHead) +
                        (static_cast<size_t>(layer) * 2 * rows + i) * width;
  const uint16_t* src_v = src + static_cast<size_t>(rows) * width;
  for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
    k_planes[at + c] = src[c];
    v_planes[at + c] = src_v[c];
  }
}

// ---- the activation exchange ----------------------------------------------------
__device__ __forceinline__ size_t gather_unit(const int32_t* units, int unit_stride, int tokens, int rank, size_t t) {
  return units ? static_cast<size_t>(units[static_cast<size_t>(rank) * unit_stride + t])
               : static_cast<size_t>(rank) * tokens + t;
}

// The production row gives each thread 32 elements. Keep them live
// across the reduction to avoid a second read. The accumulator order is
// thread_squares' and the two norms use the same block_sum as before.
constexpr int kWideHidden = 8192;
constexpr int kValues = kWideHidden / kRowThreads;

__device__ __forceinline__ float row_scale(const float (&v)[kValues], float* slot, float eps) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kValues; ++i) sum = __fadd_rn(sum, __fmul_rn(v[i], v[i]));
  return rsqrtf(__fadd_rn(block_sum(sum, slot) / static_cast<float>(kWideHidden), eps));
}

__device__ __forceinline__ void norm_store(const float (&v)[kValues], const float* weight, uint16_t* out,
                                            float* slot, float eps) {
  const float scale = row_scale(v, slot, eps);
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const int c = i * kRowThreads + threadIdx.x;
    out[c] = float_to_bf16_bits(__fmul_rn(__fmul_rn(v[i], scale), weight[c]));
  }
}

__global__ __launch_bounds__(kRowThreads) void ergo_norm_wide_kernel(
    const float* __restrict__ h, const float* __restrict__ weight, uint16_t* __restrict__ out, float eps) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const size_t base = static_cast<size_t>(blockIdx.x) * kWideHidden;
  float v[kValues];
#pragma unroll
  for (int i = 0; i < kValues; ++i) v[i] = h[base + i * kRowThreads + threadIdx.x];
  norm_store(v, weight, out + base, slot, eps);
}

template <bool Gather, bool Normalize>
__global__ __launch_bounds__(kRowThreads) void ergo_merge_wide_kernel(
    const uint16_t* __restrict__ branch, size_t stride, const int32_t* __restrict__ units, int unit_stride,
    const float* __restrict__ weight, const float* __restrict__ gate_branch, const float* __restrict__ gate_residual,
    float* __restrict__ h, float eps, const float* __restrict__ next_weight, uint16_t* __restrict__ next) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps + 1];
  const size_t t = blockIdx.x;
  float v[kValues];
  if constexpr (Gather) {
    constexpr int piece = kWideHidden / 4;
#pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
      const uint16_t* run = branch + gather_unit(units, unit_stride, gridDim.x, rank, t) * piece;
#pragma unroll
      for (int i = 0; i < piece / kRowThreads; ++i)
        v[rank * (piece / kRowThreads) + i] = bf16_bits_to_float(run[i * kRowThreads + threadIdx.x]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < kValues; ++i)
      v[i] = bf16_bits_to_float(branch[t * stride + i * kRowThreads + threadIdx.x]);
  }
  // The gates and the residual term are independent of the branch RMS.
  // Let their loads overlap the reduction. Keep each product's rounding.
  float* row = h + t * kWideHidden;
  float w[kValues], g[kValues], skip[kValues];
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const int c = i * kRowThreads + threadIdx.x;
    w[i] = weight[c];
    g[i] = gate_branch[c];
    skip[i] = __fmul_rn(gate_residual[c], row[c]);
  }
  const float scale = row_scale(v, slot, eps);
#pragma unroll
  for (int i = 0; i < kValues; ++i) {
    const int c = i * kRowThreads + threadIdx.x;
    const float n = __fmul_rn(__fmul_rn(v[i], scale), w[i]);
    v[i] = __fadd_rn(__fmul_rn(g[i], n), skip[i]);
    row[c] = v[i];
  }
  if constexpr (Normalize) norm_store(v, next_weight, next + t * kWideHidden, slot, eps);
}

// One block rotates 1024 columns. The shared prefix needs eight blocks
// per row. The routed suffix needs only four, saving 32 blocks per token.
__global__ void ergo_rotate_down_tp4_kernel(
    const uint16_t* __restrict__ wire, const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views, int shared_view_base, int tokens, uint16_t* __restrict__ xh) {
  dgpp_pdl_wait();
  static_assert(kRowWarps * kExl3Block == 1024);
  const int b = blockIdx.x;
  const bool shared = b < 8 * tokens;
  const int p = shared ? b / 8 : tokens + (b - 8 * tokens) / 4;
  const int slot = order[p];
  if (slot < 0) return;
  const int t = slot / 9, j = slot % 9;
  const int vb = shared ? shared_view_base : 3 * ids[t * 8 + j];
  const int col = (b % (shared ? 8 : 4)) * 1024 + (threadIdx.x / 32) * kExl3Block;
  const int rank = shared ? col / 2048 : col / 1024;
  // Eight routed pieces of 1024, then the shared piece of 2048 at j=8.
  const uint16_t* unit = wire + (rank * tokens + t) * kErgoActWidth;
  const uint16_t* src = unit + j * 1024 + (shared ? col % 2048 : col % 1024);
  exl3::rotate_in_warp(src, views[vb + 2].exl3_suh + col, xh + p * 8192 + col, threadIdx.x % 32);
}

__global__ __launch_bounds__(kRowThreads) void ergo_act_pack_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, const int32_t* __restrict__ order,
    int top_k, int routed_piece, int shared_piece, int routed_stride, int shared_off,
    int unit_elems, uint16_t* __restrict__ wire, const int32_t* __restrict__ units, int unit_stride,
    int tokens, int rank) {
  dgpp_pdl_wait();
  const int p = static_cast<int>(blockIdx.x);
  const int slot = order ? order[p] : p;
  if (slot < 0) return;
  const int t = slot / (top_k + 1), j = slot - t * (top_k + 1);
  const int n = j < top_k ? routed_piece : shared_piece;
  const uint16_t* src = act + static_cast<size_t>(p) * act_stride;
  uint16_t* dst =
      wire + gather_unit(units, unit_stride, tokens, rank, t) * unit_elems +
      (j < top_k ? static_cast<size_t>(j) * routed_stride : static_cast<size_t>(shared_off));
  for (int c = static_cast<int>(threadIdx.x) * 4; c < n; c += kRowThreads * 4)
    *reinterpret_cast<uint2*>(dst + c) = *reinterpret_cast<const uint2*>(src + c);
}

__global__ __launch_bounds__(kRowThreads) void ergo_act_out_rows_kernel(const int32_t* __restrict__ slot_of_row,
                                                                        int32_t* __restrict__ act_rows, int tokens,
                                                                        int top_k, int routed_per_unit,
                                                                        int shared_per_unit, int shared_offset,
                                                                        const int32_t* __restrict__ units,
                                                                        int unit_stride, int rank) {
  dgpp_pdl_wait();
  const int i = static_cast<int>(blockIdx.x) * kRowThreads + static_cast<int>(threadIdx.x);
  if (i >= tokens * (top_k + 1)) return;
  const int slot = slot_of_row[i];
  const int t = slot / (top_k + 1), j = slot - t * (top_k + 1);
  if (slot < 0 || t >= tokens) {  // a row no segment holds
    act_rows[i] = 0;
    return;
  }
  const int unit = static_cast<int>(gather_unit(units, unit_stride, tokens, rank, static_cast<size_t>(t)));
  act_rows[i] = j < top_k ? unit * routed_per_unit + j : unit * shared_per_unit + shared_offset;
}

__global__ __launch_bounds__(kRowThreads) void ergo_relu2_units_kernel(uint16_t* __restrict__ wire, int unit_elems,
                                                                       const int32_t* __restrict__ units,
                                                                       int unit_stride, int tokens, int rank) {
  dgpp_pdl_wait();
  uint16_t* row = wire + gather_unit(units, unit_stride, tokens, rank, blockIdx.x) * unit_elems;
  for (int c = static_cast<int>(threadIdx.x); c < unit_elems; c += kRowThreads) {
    const float x = bf16_bits_to_float(row[c]);
    const float u = x < 0.0f ? 0.0f : x;
    row[c] = float_to_bf16_bits(u * u);
  }
}

__global__ __launch_bounds__(kRowThreads) void ergo_route_squares_kernel(const uint16_t* __restrict__ y, int cols,
                                                                         int top_k, uint16_t* __restrict__ squares,
                                                                         int unit_elems,
                                                                         const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  __shared__ float slot[kRowWarps];
  const size_t t = blockIdx.x / static_cast<unsigned>(top_k + 1);
  if (positions && positions[t] < 0) return;
  const int j = static_cast<int>(blockIdx.x % static_cast<unsigned>(top_k + 1));
  const uint16_t* yj = y + static_cast<size_t>(blockIdx.x) * cols;
  // Only four lanes need the result, one per byte. They can each
  // finish the sum without broadcasting it across the block.
  block_partials(thread_squares(cols, [&](int c) { return bf16_bits_to_float(yj[c]); }), slot);
  if (threadIdx.x < 4) {
    const uint32_t bits = __float_as_uint(sum_partials(slot));
    squares[t * unit_elems + j * 4 + threadIdx.x] =
        float_to_bf16_bits(static_cast<float>((bits >> (8 * threadIdx.x)) & 0xFFu));
  }
}

// A route row's whole sum of squares: the ranks' sums added in rank order.
__device__ __forceinline__ float gathered_squares(const uint16_t* __restrict__ squares, int unit_elems, int world,
                                                  int rows, size_t t, int j) {
  float ss = 0.0f;
  for (int r = 0; r < world; ++r) {
    const uint16_t* e = squares + (static_cast<size_t>(r) * rows + t) * unit_elems + j * 4;
    uint32_t bits = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) bits |= static_cast<uint32_t>(bf16_bits_to_float(e[b])) << (8 * b);
    ss = __fadd_rn(ss, __uint_as_float(bits));
  }
  return ss;
}

// With eight routes on four equal shards the compiler can issue
// independent loads for all routes before the ordered FP32 sum.
template <int Threads, bool TP4>
__global__ __launch_bounds__(Threads) void ergo_moe_combine_cols_kernel(
    const uint16_t* __restrict__ y, const uint16_t* __restrict__ squares, int square_elems,
    int ranks, const int32_t* __restrict__ ids, const float* __restrict__ weights,
    const float* __restrict__ expert_scale, const float* __restrict__ shared_scale,
    uint16_t* __restrict__ out, const int32_t* __restrict__ units, int unit_stride, int rank,
    int rows, int width, int col0, int local_cols, int unit_elems, int routes, float eps,
    int blocks_per_row, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const int top_k = TP4 ? 8 : routes, world = TP4 ? 4 : ranks;
  const int hidden = TP4 ? 8192 : width, cols = TP4 ? 2048 : local_cols;
  __shared__ float r[kCombineMaxRoutes + 1];
  const size_t t = blockIdx.x / static_cast<unsigned>(blocks_per_row);
  const int c = static_cast<int>(blockIdx.x % static_cast<unsigned>(blocks_per_row)) * Threads +
                static_cast<int>(threadIdx.x);
  const bool live = !(positions && positions[t] < 0);
  if (live && static_cast<int>(threadIdx.x) <= top_k)
    r[threadIdx.x] = rsqrtf(__fadd_rn(
        gathered_squares(squares, square_elems, world, rows, t, static_cast<int>(threadIdx.x)) / static_cast<float>(hidden),
        eps));
  __syncthreads();
  if (c >= cols) return;
  uint16_t* o = out + gather_unit(units, unit_stride, rows, rank, t) * unit_elems + c;
  if (!live) {
    *o = 0;
    return;
  }
  const int32_t* id = ids + t * top_k;
  const float* wt = weights + t * top_k;
  const uint16_t* yt = y + t * static_cast<size_t>(top_k + 1) * cols;
  float acc = 0.0f;
  for (int j = 0; j < top_k; ++j) {
    const float yv = bf16_bits_to_float(yt[static_cast<size_t>(j) * cols + c]);
    const float scale = expert_scale[static_cast<size_t>(id[j]) * hidden + col0 + c];
    const float z = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(yv, r[j]), scale)));
    const float w = bf16_bits_to_float(float_to_bf16_bits(wt[j]));
    acc = __fadd_rn(acc, __fmul_rn(z, w));
  }
  const float routed = bf16_bits_to_float(float_to_bf16_bits(acc));
  const float ys = bf16_bits_to_float(yt[static_cast<size_t>(top_k) * cols + c]);
  const float zs = bf16_bits_to_float(float_to_bf16_bits(__fmul_rn(__fmul_rn(ys, r[top_k]), shared_scale[col0 + c])));
  *o = float_to_bf16_bits(__fadd_rn(routed, zs));
}

// Assign 128 values per warp. A packet contains an occupancy bit per
// element and a 16-bit payload offset per warp. Preserve every nonzero
// bit pattern, including signed zero, subnormals and NaNs.
constexpr int kActWindows = kErgoActWidth / 128;
constexpr int kPacketWindows = kErgoPacketRows * kActWindows;
constexpr int kPayloadStart = kPacketWindows * 9;
constexpr int kPayloadCapacity = kErgoPacketElems - kPayloadStart;
static_assert(kActWindows % kRowWarps == 0 && kPayloadCapacity > 0 && kPayloadCapacity < 65536);

// Vote for a packet width before packing. Multiples of 128 through
// 32768 are exactly representable in BF16. Use twice the maximum on
// overflow, since 32768 + 128 can round down to 32768. Each rank owns
// a separate pair of words, so the BF16 fold only adds zeros to it.
__global__ void ergo_packet_size_kernel(const uint16_t* wire, const int32_t* units, uint32_t* votes,
                                        int stride, int rows, int rank) {
  dgpp_pdl_wait();
  const int first = blockIdx.x * kErgoPacketRows;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  static_assert(kRowWarps == kErgoPacketRows);
  const int t = first + warp;
  int count = 0;
  if (t < rows) {
    const uint16_t* src = wire + gather_unit(units, stride, rows, rank, t) * kErgoActWidth;
    for (int i = lane * 8; i < kErgoActWidth; i += 32 * 8) {
      const uint4 v = *reinterpret_cast<const uint4*>(src + i);
      const uint32_t pair[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        count += (pair[j] & 0xffffu) != 0;
        count += (pair[j] >> 16) != 0;
      }
    }
  }
  __shared__ int counts[kRowWarps];
  count = __reduce_add_sync(0xffffffffu, count);
  if (!lane) counts[warp] = count;
  __syncthreads();
  if (!threadIdx.x) {
    int need = kPayloadStart;
#pragma unroll
    for (int w = 0; w < kRowWarps; ++w) need += counts[w];
    const int bound = need > kErgoPacketElems ? 2 * kErgoPacketElems : (need + 127) / 128 * 128;
    atomicMax(votes + rank, static_cast<uint32_t>(float_to_bf16_bits(static_cast<float>(bound))));
  }
}

__global__ void ergo_sparse_pack_kernel(const uint16_t* wire, const int32_t* units, uint16_t* packets,
                                        const int32_t* packet_units, uint32_t* counters, int stride,
                                        int rows, int groups, int rank, int packet_elems) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32;
  const int w = blockIdx.x * kRowWarps + threadIdx.x / 32;
  const int t = w / kActWindows, g = t / kErgoPacketRows;
  const int j = w % kPacketWindows;
  const uint16_t* src = wire + gather_unit(units, stride, rows, rank, t) * kErgoActWidth + w % kActWindows * 128;
  uint16_t* pkt = packets + gather_unit(packet_units, stride, groups, rank, g) * packet_elems;
  uint16_t v[4];
  uint32_t mask[4];
  int count = 0, index[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = src[i * 32 + lane];
    mask[i] = __ballot_sync(0xffffffffu, v[i] != 0);
    index[i] = count + __popc(mask[i] & ((1u << lane) - 1));
    count += __popc(mask[i]);
  }
  unsigned base = lane == 0 ? atomicAdd(counters + 4 + g, static_cast<unsigned>(count)) : 0;
  base = __shfl_sync(0xffffffffu, base, 0);
  if (base + count > static_cast<unsigned>(packet_elems - kPayloadStart)) {
    // The low BF16 word is 1.0, suitable for the ranks' BF16 sum.
    if (lane == 0) atomicExch(counters, 0x00003f80u);
    return;
  }
  if (lane == 0) {
    reinterpret_cast<uint4*>(pkt)[j] = make_uint4(mask[0], mask[1], mask[2], mask[3]);
    pkt[8 * kPacketWindows + j] = static_cast<uint16_t>(base);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (v[i]) pkt[kPayloadStart + base + index[i]] = v[i];
}

__global__ void ergo_sparse_unpack_kernel(const uint16_t* packets, const int32_t* packet_units, uint16_t* wire,
                                          const int32_t* units, int stride, int rows, int groups, int rank,
                                          int packet_elems) {
  dgpp_pdl_wait();
  const int owner = blockIdx.y < static_cast<unsigned>(rank) ? blockIdx.y : blockIdx.y + 1;
  const int lane = threadIdx.x % 32;
  const int w = blockIdx.x * kRowWarps + threadIdx.x / 32;
  const int t = w / kActWindows, g = t / kErgoPacketRows;
  const int j = w % kPacketWindows;
  const uint16_t* pkt = packets + gather_unit(packet_units, stride, groups, owner, g) * packet_elems;
  uint16_t* dst = wire + gather_unit(units, stride, rows, owner, t) * kErgoActWidth + w % kActWindows * 128;
  const uint4 m = reinterpret_cast<const uint4*>(pkt)[j];
  const uint32_t mask[4] = {m.x, m.y, m.z, m.w};
  int base = kPayloadStart + pkt[8 * kPacketWindows + j];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int index = base + __popc(mask[i] & ((1u << lane) - 1));
    dst[i * 32 + lane] = mask[i] & (1u << lane) ? pkt[index] : 0;
    base += __popc(mask[i]);
  }
}

__global__ __launch_bounds__(kRowThreads) void ergo_place_cols_kernel(
    const uint16_t* __restrict__ wire, int unit_elems, int piece, int heavy_until, int hidden,
    const int32_t* __restrict__ units, int unit_stride, int rows, uint16_t* __restrict__ y,
    int blocks_per_row) {
  dgpp_pdl_wait();
  const size_t t = blockIdx.x / static_cast<unsigned>(blocks_per_row);
  const int c = static_cast<int>(blockIdx.x % static_cast<unsigned>(blocks_per_row)) * kRowThreads * 4 +
                static_cast<int>(threadIdx.x) * 4;
  if (c >= hidden) return;
  // The rank whose columns hold c: the ranks below heavy_until one 128-block wider than the others.
  const int wide = piece + 128;
  int r, off;
  if (c < heavy_until * wide) {
    r = c / wide;
    off = c - r * wide;
  } else {
    const int past = c - heavy_until * wide;
    r = heavy_until + past / piece;
    off = past - (r - heavy_until) * piece;
  }
  const uint16_t* src = wire + gather_unit(units, unit_stride, rows, r, t) * unit_elems + off;
  *reinterpret_cast<uint2*>(y + t * static_cast<size_t>(hidden) + c) =
      *reinterpret_cast<const uint2*>(src);
}

__global__ __launch_bounds__(kRowThreads) void ergo_gather_stage_kernel(const uint16_t* __restrict__ src,
                                                                        uint16_t* dst, size_t run_elems, int world,
                                                                        int rank) {
  dgpp_pdl_wait();
  const size_t i = (static_cast<size_t>(blockIdx.x) * kRowThreads + threadIdx.x) * 4;
  if (i >= run_elems * static_cast<size_t>(world)) return;
  uint2 v = make_uint2(0u, 0u);
  if (i / run_elems == static_cast<size_t>(rank)) v = *reinterpret_cast<const uint2*>(src + i);
  *reinterpret_cast<uint2*>(dst + i) = v;
}

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(what);
}

}  // namespace

void ergo_norm_bf16(const float* h, const float* weight, uint16_t* x, int rows, int hidden, float eps,
                    cudaStream_t stream) {
  if (rows <= 0) return;
  require(h && weight && x && hidden > 0, "ergo_norm_bf16: arguments outside the contract");
  if (hidden == kWideHidden)
    ergo_norm_wide_kernel<<<rows, kRowThreads, 0, stream>>>(h, weight, x, eps);
  else
    ergo_norm_bf16_kernel<<<rows, kRowThreads, 0, stream>>>(h, weight, x, hidden, eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_branch_merge(const uint16_t* branch, size_t branch_stride, const float* weight, const float* gate_branch,
                       const float* gate_residual, float* h, int rows, int hidden, float eps, cudaStream_t stream,
                       const float* next_weight, uint16_t* next) {
  if (rows <= 0) return;
  require(branch && weight && gate_branch && gate_residual && h && hidden > 0 &&
              branch_stride >= static_cast<size_t>(hidden) && (next_weight == nullptr) == (next == nullptr),
          "ergo_branch_merge: arguments outside the contract");
  if (hidden == kWideHidden && rows >= kErgoFusedNormMinRows && next) {
    ergo_merge_wide_kernel<false, true><<<rows, kRowThreads, 0, stream>>>(
        branch, branch_stride, nullptr, 0, weight, gate_branch, gate_residual, h, eps, next_weight, next);
  } else {
    if (hidden == kWideHidden)
      ergo_merge_wide_kernel<false, false><<<rows, kRowThreads, 0, stream>>>(
          branch, branch_stride, nullptr, 0, weight, gate_branch, gate_residual, h, eps, nullptr, nullptr);
    else
      ergo_branch_merge_kernel<<<rows, kRowThreads, 0, stream>>>(
          branch, branch_stride, weight, gate_branch, gate_residual, h, hidden, eps);
    if (next) ergo_norm_bf16(h, next_weight, next, rows, hidden, eps, stream);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_branch_merge_cols4(const uint16_t* wire, const int32_t* units, int unit_stride, const float* weight,
                             const float* gate_branch, const float* gate_residual, float* h, int rows, float eps,
                             cudaStream_t stream) {
  if (rows <= 0) return;
  require(wire && weight && gate_branch && gate_residual && h && (!units || unit_stride >= rows),
          "ergo_branch_merge_cols4: arguments outside the contract");
  ergo_merge_wide_kernel<true, false><<<rows, kRowThreads, 0, stream>>>(
      wire, 0, units, unit_stride, weight, gate_branch, gate_residual, h, eps, nullptr, nullptr);
  DGPP_CUDA_OK(cudaGetLastError());
}

// inv_freq[i] = 1 / theta^(2 i / 128) as the reference builds it: fp32
// exponents, an fp32 power, an fp32 reciprocal. The angles the table takes
// are float64 products of these fp32 values.
void ergo_rope_inv_freq(double theta, float* inv_freq) {
  const float base = static_cast<float>(theta);
  for (int i = 0; i < kErgoHeadDim / 2; ++i) {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(kErgoHeadDim);
    const float power = static_cast<float>(std::pow(static_cast<double>(base), static_cast<double>(exponent)));
    inv_freq[i] = 1.0f / power;
  }
}

void ergo_rope_table(const int64_t* pos, const float* inv_freq, float* out, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  require(pos && inv_freq && out, "ergo_rope_table: arguments outside the contract");
  const int n = rows * (kErgoHeadDim / 2);
  ergo_rope_table_kernel<<<(n + 255) / 256, 256, 0, stream>>>(pos, inv_freq, out, rows);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_qkv_finish(const ErgoQkvFinish& a, cudaStream_t stream) {
  if (a.rows <= 0) return;
  const int heads = a.local_heads + 2 * a.kv_heads;
  require(a.qkv && a.q_norm && a.k_norm && a.req_ids && a.pos && a.block_tables && a.q_out && a.k_cache &&
              a.v_cache && a.local_heads > 0 && a.kv_heads > 0 && a.block_tokens > 0 && a.blocks_per_request > 0 &&
              a.qkv_stride >= static_cast<int64_t>(heads) * kErgoHeadDim && a.qkv_stride % 4 == 0 &&
              a.q_stride >= static_cast<int64_t>(a.local_heads) * kErgoHeadDim && a.q_stride % 4 == 0 &&
              (reinterpret_cast<uintptr_t>(a.qkv) & 15u) == 0 && (a.k_scale == nullptr) == (a.v_scale == nullptr),
          "ergo_qkv_finish: arguments outside the contract");
  const int64_t warps = static_cast<int64_t>(a.rows) * heads;
  ergo_qkv_finish_kernel<<<static_cast<unsigned>((warps + 7) / 8), 256, 0, stream>>>(
      a.qkv, a.qkv_stride, a.q_norm, a.k_norm, a.rope, a.eps, a.req_ids, a.pos, a.rows, a.local_heads, a.kv_heads,
      a.block_tables, a.blocks_per_request, a.block_tokens, a.q_out, a.q_stride, a.k_cache, a.v_cache, a.k_scale,
      a.v_scale);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_relu2_bf16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  require(in && out, "ergo_relu2_bf16: null pointer");
  ergo_relu2_bf16_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(in, out, n);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_relu2_rows_bf16(uint16_t* buf, size_t stride, int rows, int width, cudaStream_t stream) {
  if (rows <= 0 || width <= 0) return;
  require(buf && stride >= static_cast<size_t>(width), "ergo_relu2_rows_bf16: arguments outside the contract");
  ergo_relu2_rows_bf16_kernel<<<rows, 256, 0, stream>>>(buf, stride, width);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_prepare_single_routes(const int64_t* position, int32_t* order, uint16_t* routes,
                                int top_k, int hidden, cudaStream_t stream) {
  ergo_prepare_single_routes_kernel<<<top_k + 1, kRowThreads, 0, stream>>>(position, order, routes, top_k, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_zero_bf16(uint16_t* dst, int64_t elems, cudaStream_t stream) {
  if (elems <= 0) return;
  require(dst != nullptr, "ergo_zero_bf16: null pointer");
  ergo_zero_bf16_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(dst, elems);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_prepare_single_routes_ep(const int32_t* ids, const int64_t* position, int32_t* order,
                                   int top_k, int expert_begin, int expert_end, cudaStream_t stream,
                                   bool include_shared) {
  require(ids && order && top_k > 0 && top_k <= kCombineMaxRoutes,
          "ergo_prepare_single_routes_ep: arguments outside the contract");
  ergo_prepare_single_routes_ep_kernel<<<1, 32, 0, stream>>>(ids, position, order, top_k, expert_begin, expert_end,
                                                             include_shared ? 1 : 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_moe_ep_combine_routed(const uint16_t* routes, const int32_t* ids, const float* weights,
                                const float* expert_scale, uint16_t* out_routed, uint16_t* out_shared,
                                float* rnorm, int rows, int hidden, int top_k, int expert_begin,
                                int expert_end, float eps, cudaStream_t stream,
                                const int32_t* slot_row, int local_row0, int local_rows,
                                const int64_t* positions) {
  if (rows <= 0) return;
  require(routes && ids && weights && expert_scale && out_routed && rnorm && hidden > 0 && top_k > 0 &&
              top_k <= kCombineMaxRoutes && !(slot_row != nullptr && out_shared != nullptr),
          "ergo_moe_ep_combine_routed: arguments outside the contract");
  if (slot_row != nullptr) {
    if (local_rows <= 0) {
      DGPP_CUDA_OK(cudaMemsetAsync(out_routed, 0, static_cast<size_t>(rows) * static_cast<size_t>(hidden) * sizeof(uint16_t),
                                   stream));
      return;
    }
    ergo_ep_grouped_norms_kernel<<<static_cast<unsigned>(local_rows), kRowThreads, 0, stream>>>(
        routes + static_cast<size_t>(local_row0) * static_cast<size_t>(hidden), rnorm + local_row0, hidden, eps);
    DGPP_CUDA_OK(cudaGetLastError());
  } else {
    ergo_ep_slot_norms_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(top_k), kRowThreads, 0, stream>>>(
        routes, ids, rnorm, hidden, top_k, expert_begin, expert_end, eps, positions);
    DGPP_CUDA_OK(cudaGetLastError());
  }
  const int blocks_per_row = (hidden + kRowThreads - 1) / kRowThreads;
  ergo_ep_combine_routed_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(blocks_per_row), kRowThreads, 0,
                                  stream>>>(routes, rnorm, ids, weights, expert_scale, out_routed, out_shared, hidden,
                                            top_k, expert_begin, expert_end, blocks_per_row, slot_row, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_moe_ep_finish(const uint16_t* routed, const uint16_t* shared, const float* shared_scale,
                        uint16_t* out, float* rnorm, int rows, int hidden, float eps, cudaStream_t stream,
                        const int64_t* positions) {
  if (rows <= 0) return;
  require(routed && shared && shared_scale && out && rnorm && hidden > 0,
          "ergo_moe_ep_finish: arguments outside the contract");
  ergo_ep_shared_norms_kernel<<<static_cast<unsigned>(rows), kRowThreads, 0, stream>>>(shared, rnorm, hidden, eps,
                                                                                        positions);
  DGPP_CUDA_OK(cudaGetLastError());
  const int blocks_per_row = (hidden + kRowThreads - 1) / kRowThreads;
  ergo_ep_finish_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(blocks_per_row), kRowThreads, 0,
                          stream>>>(routed, shared, rnorm, shared_scale, out, hidden, blocks_per_row, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_route_out_rows(const int32_t* slot_row, int32_t* out_rows, int tokens, int top_k, cudaStream_t stream, const int32_t* shared_rows) {
  if (tokens <= 0) return;
  require(slot_row && out_rows && top_k > 0, "ergo_route_out_rows: arguments outside the contract");
  const unsigned n = static_cast<unsigned>(tokens) * static_cast<unsigned>(top_k + 1);
  ergo_route_out_rows_kernel<<<(n + kRowThreads - 1) / kRowThreads, kRowThreads, 0, stream>>>(slot_row, out_rows,
                                                                                            tokens, top_k, shared_rows);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_gather_stage(const uint16_t* src, uint16_t* dst, size_t run_elems, int world, int rank,
                       cudaStream_t stream) {
  if (run_elems == 0) return;
  require(src && dst && run_elems % 4 == 0 && world > 0 && rank >= 0 && rank < world,
          "ergo_gather_stage: arguments outside the contract");
  const size_t words = run_elems * static_cast<size_t>(world) / 4;
  ergo_gather_stage_kernel<<<static_cast<unsigned>((words + kRowThreads - 1) / kRowThreads), kRowThreads, 0,
                             stream>>>(src, dst, run_elems, world, rank);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_rotate_down_tp4(const uint16_t* wire, const int32_t* ids, const int32_t* order,
                          const MoeExpertView* views, int shared_view_base, int tokens,
                          uint16_t* xh, cudaStream_t stream) {
  if (tokens <= 0) return;
  require(wire && ids && order && views && xh, "ergo_rotate_down_tp4: null pointer");
  ergo_rotate_down_tp4_kernel<<<tokens * (8 + 8 * 4), kRowThreads, 0, stream>>>(
      wire, ids, order, views, shared_view_base, tokens, xh);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_act_pack(const uint16_t* act, size_t act_stride, const int32_t* order, int slots,
                   int top_k, int routed_piece, int shared_piece, int routed_stride, int shared_off,
                   int unit_elems, uint16_t* wire, const int32_t* units, int unit_stride,
                   int tokens, int rank, cudaStream_t stream) {
  if (slots <= 0) return;
  require(act && wire && top_k > 0 && routed_piece > 0 && shared_piece > 0 &&
              routed_piece % 4 == 0 && shared_piece % 4 == 0 && routed_stride >= routed_piece &&
              routed_stride % 4 == 0 && shared_off >= (top_k - 1) * routed_stride + routed_piece &&
              shared_off % 4 == 0 && unit_elems >= shared_off + shared_piece &&
              unit_elems % 4 == 0 && (act_stride * 2) % 8 == 0 && rank >= 0 &&
              (units ? unit_stride > 0 : tokens > 0),
          "ergo_act_pack: arguments outside the contract");
  ergo_act_pack_kernel<<<static_cast<unsigned>(slots), kRowThreads, 0, stream>>>(
      act, act_stride, order, top_k, routed_piece, shared_piece, routed_stride, shared_off,
      unit_elems, wire, units, unit_stride, tokens, rank);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_act_out_rows(const int32_t* slot_of_row, int32_t* act_rows, int tokens, int top_k, int routed_per_unit,
                       int shared_per_unit, int shared_offset, const int32_t* units, int unit_stride, int rank,
                       cudaStream_t stream) {
  if (tokens <= 0) return;
  require(slot_of_row && act_rows && top_k > 0 && routed_per_unit > 0 && shared_per_unit > 0 && shared_offset >= 0 &&
              rank >= 0 && (!units || unit_stride > 0),
          "ergo_act_out_rows: arguments outside the contract");
  const int n = tokens * (top_k + 1);
  ergo_act_out_rows_kernel<<<(n + kRowThreads - 1) / kRowThreads, kRowThreads, 0, stream>>>(
      slot_of_row, act_rows, tokens, top_k, routed_per_unit, shared_per_unit, shared_offset, units, unit_stride, rank);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_relu2_units(uint16_t* wire, int unit_elems, const int32_t* units, int unit_stride, int tokens, int rank,
                      cudaStream_t stream) {
  if (tokens <= 0) return;
  require(wire && unit_elems > 0 && rank >= 0 && (!units || unit_stride > 0),
          "ergo_relu2_units: arguments outside the contract");
  ergo_relu2_units_kernel<<<static_cast<unsigned>(tokens), kRowThreads, 0, stream>>>(wire, unit_elems, units,
                                                                                     unit_stride, tokens, rank);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_route_squares(const uint16_t* y, int rows, int cols, int top_k, uint16_t* squares, int rank,
                        cudaStream_t stream, const int64_t* positions) {
  if (rows <= 0) return;
  require(y && squares && cols > 0 && top_k > 0 && top_k <= kCombineMaxRoutes && rank >= 0,
          "ergo_route_squares: arguments outside the contract");
  const int unit = ergo_square_unit_elems(top_k);
  ergo_route_squares_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(top_k + 1), kRowThreads, 0,
                              stream>>>(y, cols, top_k, squares + static_cast<size_t>(rank) * rows * unit, unit,
                                        positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_moe_combine_cols(const uint16_t* y, const uint16_t* squares, int world,
                           const int32_t* ids, const float* weights, const float* expert_scale,
                           const float* shared_scale, uint16_t* out, const int32_t* units,
                           int unit_stride, int rank, int rows, int hidden, int col0, int cols,
                           int unit_elems, int top_k, float eps, cudaStream_t stream,
                           const int64_t* positions) {
  if (rows <= 0) return;
  require(y && squares && ids && weights && expert_scale && shared_scale && out && world > 0 &&
              hidden > 0 && cols > 0 && col0 >= 0 && col0 + cols <= hidden && unit_elems >= cols &&
              top_k > 0 && top_k <= kCombineMaxRoutes && top_k < kRowThreads && rank >= 0 &&
              rank < world && (!units || unit_stride > 0),
          "ergo_moe_combine_cols: arguments outside the contract");
  const auto launch = [&]<int Threads, bool TP4>() {
    const int blocks = (cols + Threads - 1) / Threads;
    ergo_moe_combine_cols_kernel<Threads, TP4><<<static_cast<unsigned>(rows) * blocks, Threads, 0, stream>>>(
        y, squares, ergo_square_unit_elems(top_k), world, ids, weights, expert_scale, shared_scale,
        out, units, unit_stride, rank, rows, hidden, col0, cols, unit_elems, top_k, eps, blocks, positions);
  };
  // Double the blocks per row for small grids. Large prefills already
  // fill the device and benefit from sharing each normalizer more widely.
  if (world == 4 && hidden == 8192 && cols == 2048 && top_k == 8 && rows < 512)
    launch.template operator()<128, true>();
  else
    launch.template operator()<kRowThreads, false>();
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_packet_size(const uint16_t* wire, const int32_t* units, uint16_t* votes, int stride, int rows,
                      int rank, cudaStream_t stream) {
  if (rows <= 0) return;
  require(wire && votes && reinterpret_cast<uintptr_t>(wire) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(votes) % 4 == 0 && stride >= rows && rank >= 0 && rank < 4,
          "ergo_packet_size: invalid geometry");
  const int groups = (rows + kErgoPacketRows - 1) / kErgoPacketRows;
  DGPP_CUDA_OK(cudaMemsetAsync(votes, 0, 8 * sizeof(uint16_t), stream));
  ergo_packet_size_kernel<<<groups, kRowThreads, 0, stream>>>(wire, units, reinterpret_cast<uint32_t*>(votes),
                                                            stride, rows, rank);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_sparse_pack(const uint16_t* wire, const int32_t* units, uint16_t* packets, const int32_t* packet_units,
                      int packet_count, uint16_t* scratch, int stride, int rows, int rank, cudaStream_t stream,
                      int packet_elems) {
  if (rows <= 0) return;
  const int groups = (rows + kErgoPacketRows - 1) / kErgoPacketRows;
  require(packet_elems >= kPayloadStart && packet_elems <= kErgoPacketElems && packet_elems % 128 == 0 &&
              wire && packets && scratch && rank >= 0 && rank < 4 && stride >= rows && packet_count >= 4 * groups,
          "ergo_sparse_pack: invalid geometry");
  DGPP_CUDA_OK(cudaMemsetAsync(scratch, 0, (groups + 4) * sizeof(uint32_t), stream));
  DGPP_CUDA_OK(cudaMemsetAsync(packets, 0, static_cast<size_t>(packet_count) * packet_elems * 2, stream));
  ergo_sparse_pack_kernel<<<rows * (kActWindows / kRowWarps), kRowThreads, 0, stream>>>(
      wire, units, packets, packet_units, reinterpret_cast<uint32_t*>(scratch), stride, rows, groups, rank, packet_elems);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_sparse_unpack(const uint16_t* packets, const int32_t* packet_units, uint16_t* wire, const int32_t* units,
                        int stride, int rows, int rank, cudaStream_t stream, int packet_elems) {
  if (rows <= 0) return;
  require(packet_elems >= kPayloadStart && packet_elems <= kErgoPacketElems && packet_elems % 128 == 0 &&
              wire && packets && rank >= 0 && rank < 4 && stride >= rows, "ergo_sparse_unpack: invalid geometry");
  const int groups = (rows + kErgoPacketRows - 1) / kErgoPacketRows;
  const dim3 grid(rows * (kActWindows / kRowWarps), 3);
  ergo_sparse_unpack_kernel<<<grid, kRowThreads, 0, stream>>>(packets, packet_units, wire, units, stride, rows,
                                                               groups, rank, packet_elems);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_place_cols(const uint16_t* wire, int unit_elems, int piece, int heavy_until, int hidden,
                     const int32_t* units, int unit_stride, int rows, uint16_t* y,
                     cudaStream_t stream) {
  if (rows <= 0) return;
  require(wire && y && piece > 0 && piece % 4 == 0 && heavy_until >= 0 && hidden > 0 &&
              hidden % 4 == 0 && unit_elems >= piece + (heavy_until > 0 ? 128 : 0) &&
              unit_elems % 4 == 0 && (hidden - heavy_until * (piece + 128)) % piece == 0 &&
              hidden >= heavy_until * (piece + 128) && (!units || unit_stride > 0),
          "ergo_place_cols: arguments outside the contract");
  const int blocks_per_row = (hidden + kRowThreads * 4 - 1) / (kRowThreads * 4);
  ergo_place_cols_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(blocks_per_row),
                           kRowThreads, 0, stream>>>(wire, unit_elems, piece, heavy_until, hidden,
                                                     units, unit_stride, rows, y, blocks_per_row);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_moe_combine(const uint16_t* y, const int32_t* ids, const float* weights, const float* expert_scale,
                      const float* shared_scale, uint16_t* out, float* rnorm, int rows, int hidden, int top_k,
                      float eps, cudaStream_t stream, const int32_t* slot_row, int shared_row0,
                      const int32_t* tokens, const int64_t* positions) {
  if (rows <= 0) return;
  require(y && ids && weights && expert_scale && shared_scale && out && rnorm && hidden > 0 && top_k > 0 &&
              top_k <= kCombineMaxRoutes,
          "ergo_moe_combine: arguments outside the contract");
  ergo_route_norms_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(top_k + 1), kRowThreads, 0, stream>>>(
      y, rnorm, hidden, top_k, eps, slot_row, shared_row0, tokens, positions);
  DGPP_CUDA_OK(cudaGetLastError());
  const int blocks_per_row = (hidden + kRowThreads - 1) / kRowThreads;
  ergo_moe_combine_kernel<<<static_cast<unsigned>(rows) * static_cast<unsigned>(blocks_per_row), kRowThreads, 0,
                            stream>>>(y, rnorm, ids, weights, expert_scale, shared_scale, out, hidden, top_k,
                                      blocks_per_row, slot_row, shared_row0, tokens, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_embed_gather(const float* embed, const int64_t* tokens, int vocab_begin, float* h, int rows, int hidden,
                       cudaStream_t stream) {
  if (rows <= 0) return;
  require(embed && tokens && h && hidden > 0, "ergo_embed_gather: arguments outside the contract");
  ergo_embed_gather_kernel<<<rows, 256, 0, stream>>>(embed, tokens, vocab_begin, h, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_embed_gather_terms(const float* embed, const int64_t* tokens, int vocab_begin, int vocab_count,
                             uint16_t* terms, int rows, int hidden, cudaStream_t stream) {
  if (rows <= 0) return;
  require(embed && tokens && terms && hidden > 0 && vocab_count > 0,
          "ergo_embed_gather_terms: arguments outside the contract");
  ergo_embed_gather_terms_kernel<<<rows, 256, 0, stream>>>(embed, tokens, vocab_begin, vocab_count, terms, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_embed_gather_bf16(const float* embed, const int64_t* tokens, int vocab_begin, int vocab_count, uint16_t* out,
                            int rows, int hidden, cudaStream_t stream) {
  if (rows <= 0) return;
  require(embed && tokens && out && hidden > 0 && vocab_count > 0, "ergo_embed_gather_bf16: arguments outside the contract");
  ergo_embed_gather_bf16_kernel<<<rows, 256, 0, stream>>>(embed, tokens, vocab_begin, vocab_count, out, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_round_bf16(const float* x, uint16_t* out, int64_t elems, cudaStream_t stream) {
  if (elems <= 0) return;
  require(x && out, "ergo_round_bf16: arguments outside the contract");
  ergo_round_bf16_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(x, out, elems);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_place_cols_bf16(const float* x, int rows, int cols, int col0, uint16_t* out, int width, cudaStream_t stream) {
  if (rows <= 0) return;
  require(x && out && cols > 0 && col0 >= 0 && col0 + cols <= width, "ergo_place_cols_bf16: arguments outside the contract");
  ergo_place_cols_bf16_kernel<<<rows, 256, 0, stream>>>(x, cols, col0, out, width);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_widen_f32(const uint16_t* x, float* out, int64_t elems, cudaStream_t stream) {
  if (elems <= 0) return;
  require(x && out, "ergo_widen_f32: arguments outside the contract");
  ergo_widen_f32_kernel<<<static_cast<unsigned>((elems + 255) / 256), 256, 0, stream>>>(x, out, elems);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_embed_merge(const uint16_t* terms, float* h, int rows, int hidden, cudaStream_t stream) {
  if (rows <= 0) return;
  require(terms && h && hidden > 0, "ergo_embed_merge: arguments outside the contract");
  ergo_embed_merge_kernel<<<rows, 256, 0, stream>>>(terms, h, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_window_snapshot(const uint16_t* k_planes, const uint16_t* v_planes, size_t plane_elems, int layers,
                          int width, int req, int ring_tokens, int64_t pos, int rows, uint8_t* blob,
                          cudaStream_t stream) {
  require(k_planes && v_planes && blob && layers > 0 && width > 0 && req >= 0 && ring_tokens > rows && rows > 0 &&
              pos >= 0 && (reinterpret_cast<uintptr_t>(blob) & 7u) == 0,
          "ergo_window_snapshot: arguments outside the contract");
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(layers));
  ergo_window_snapshot_kernel<<<grid, 128, 0, stream>>>(k_planes, v_planes, plane_elems, width, req, ring_tokens, pos,
                                                        rows, blob);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ergo_window_restore(const uint8_t* blob, uint16_t* k_planes, uint16_t* v_planes, size_t plane_elems, int layers,
                         int width, int req, int ring_tokens, int rows, cudaStream_t stream) {
  require(k_planes && v_planes && blob && layers > 0 && width > 0 && req >= 0 && ring_tokens > rows && rows > 0 &&
              (reinterpret_cast<uintptr_t>(blob) & 7u) == 0,
          "ergo_window_restore: arguments outside the contract");
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(layers));
  ergo_window_restore_kernel<<<grid, 128, 0, stream>>>(blob, k_planes, v_planes, plane_elems, width, req, ring_tokens,
                                                       rows);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
