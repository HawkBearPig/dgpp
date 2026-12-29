#include "kernels/moe_launch.hpp"
#include "kernels/glm_expert_prefetch.hpp"
#include "kernels/moe_nvfp4.hpp"
#include "kernels/moe_route_tables.hpp"
#include "kernels/moe_activation.cuh"
#include "kernels/moe_pairs.cuh"
#include "kernels/pdl.cuh"
#include "kernels/topk_select.cuh"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/fp4_gemv.cuh"
#include "kernels/fp8_gemv.cuh"
#include "kernels/packq_gemv.cuh"
#include "kernels/packq_a8_gemv.cuh"

namespace dgpp {
namespace {

constexpr int kRouterSelectThreads = 32;
constexpr int kElemThreads = 256;

// The router dots (2026-09-02, reassociated). One WARP per (expert, token):
// each lane accumulates a strided quarter-kilobyte of the 4096-long dot in
// fp32 from 16-byte loads, then a shuffle tree sums the 32 partials. This
// is a plain bandwidth kernel (2.4 MB of gate rows at line rate ~10 us
// cold, ~3 us from L2) where the previous one reproduced the reference's
// SEQUENTIAL fp32 chain on a single thread to stay bit-identical to it —
// 4096 dependent FMAs, ~20 us whatever the memory did. The reassociation
// moves a logit by fp32 rounding (~1e-7 relative); the router test's
// oracle certifies any changed pick as a near-tie, and the transcript
// judge (scripts/fabric_xcript.py) does the same for a fabric run.
constexpr int kRouterDotWarps = 8;
constexpr int kRouterDotThreads = 32 * kRouterDotWarps;

// kMode selects the router's scoring rule (MoeRouterMode): kRouterSigmoid
// (GLM: sigmoid scores + the bias on the selection key), kRouterSoftmax
// (Qwen3.8-Flash-Next, 2026-09-09: the dots leave the bf16-rounded LOGIT
// in both rows — the reference's bf16 Linear output; no bias — the select
// turns the row into fp32 softmax probabilities, picks the top_k on the
// logits (ties to the lower id, the same rule) and normalizes the picked
// probabilities to weights ROUNDED TO BF16, the reference's cast to the
// hidden dtype before the multiply), and kRouterSqrtSoftplus
// (DeepSeek-V4.1-Flash, 2026-09-13, docs/deepseek_v41_flash_plan.md D3:
// scores sqrt(softplus(dot)) in fp32 with torch's threshold — x itself
// above 20 — otherwise the sigmoid mode's rule op for op). Each mode's
// code is its own constexpr branch; the others are untouched.
constexpr int kRouterSigmoid = 0;
constexpr int kRouterSoftmax = 1;
constexpr int kRouterSqrtSoftplus = 2;
__device__ __forceinline__ float sqrt_softplus_acc(float x) {
  const float sp = x > 20.f ? x : log1pf(expf(x));
  return sqrtf(sp);
}
template <int kMode>
__device__ __forceinline__ void router_dot(const uint16_t* __restrict__ hidden,
                                           const uint16_t* __restrict__ gate,
                                           const float* __restrict__ bias,
                                           float* __restrict__ scores,
                                           float* __restrict__ biased,
                                           int token, int e, int hidden_dim,
                                           int n_experts, int vector_loads,
                                           int lane);
template <int kMode>
__device__ __forceinline__ void router_select_warp(
    const float* __restrict__ scores, const float* __restrict__ biased,
    int32_t* __restrict__ ids, float* __restrict__ weights, int token,
    int n_experts, int top_k, float routed_scaling_factor, int norm_topk,
    float* s_scores, float* s_biased, int lane, bool staged = false);

// With `sel_ids` set the select is FUSED: the token's dots
// blocks take a ticket (`counters[token]`, zeroed once, reset by the last —
// replay-safe) and the last one runs router_select_warp on warp 0, so the
// separate select launch (5 us + a graph gap per MoE layer) disappears.
// The fence/ticket order is the mHC finish's: a block fences its scores
// before its ticket; the last block fences again before reading them.
template <int kMode>
__global__ void moe_router_dots_kernel(const uint16_t* __restrict__ hidden,
                                       const uint16_t* __restrict__ gate,
                                       const float* __restrict__ bias,
                                       float* __restrict__ scores,
                                       float* __restrict__ biased, int tokens,
                                       int hidden_dim, int n_experts,
                                       int vector_loads,
                                       int32_t* __restrict__ sel_ids,
                                       float* __restrict__ sel_weights,
                                       int top_k, float routed_scaling_factor,
                                       int norm_topk,
                                       int* __restrict__ counters) {
  dgpp_pdl_wait();
  extern __shared__ float sel_smem[];  // [2][n_experts] when fused
  __shared__ int s_last;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int e = blockIdx.x * kRouterDotWarps + warp;
  const int token = blockIdx.y;
  if (token >= tokens) return;
  if (e < n_experts)
    router_dot<kMode>(hidden, gate, bias, scores, biased, token, e,
                         hidden_dim, n_experts, vector_loads, lane);
  if (sel_ids == nullptr) return;
  __syncthreads();  // every warp's score is written
  if (threadIdx.x == 0) {
    __threadfence();
    const int ticket = atomicAdd(counters + token, 1);
    s_last = (ticket == static_cast<int>(gridDim.x) - 1) ? 1 : 0;
    if (s_last) counters[token] = 0;  // reset for the next launch
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // Every warp of the last block stages the token's scores (2026-09-09:
  // warp 0's own strided __ldcg loop was 16 dependent L2 round trips per
  // lane at E = 512 — the router's 21.7 us was half select); the values
  // are the same bytes, so the select is unchanged.
  {
    const size_t row = static_cast<size_t>(token) * n_experts;
    float* s_scores = sel_smem;
    float* s_biased = sel_smem + n_experts;
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
      s_scores[e] = __ldcg(scores + row + e);
      s_biased[e] = __ldcg(biased + row + e);
    }
  }
  __syncthreads();
  if (warp != 0) return;
  router_select_warp<kMode>(scores, biased, sel_ids, sel_weights, token,
                               n_experts, top_k, routed_scaling_factor,
                               norm_topk, sel_smem, sel_smem + n_experts, lane,
                               /*staged=*/true);
}

template <int kMode>
__device__ __forceinline__ void store_router_score(float dot, int token, int e, int n_experts,
                                                  const float* bias, float* scores, float* biased) {
  const size_t at = static_cast<size_t>(token) * n_experts + e;
  if constexpr (kMode == kRouterSoftmax) {
    const float l = bf16_bits_to_float(float_to_bf16_bits(dot));
    scores[at] = l;
    biased[at] = l;
  } else {
    const float s = kMode == kRouterSqrtSoftplus ? sqrt_softplus_acc(dot)
                                                 : 1.0f / (1.0f + expf(-dot));
    scores[at] = s;
    biased[at] = s + bias[e];
  }
}

// One warp's dot for (token, expert e): sigmoid(dot) and the biased copy
// (the softmax mode: the bf16-rounded logit in both rows).
template <int kMode>
__device__ __forceinline__ void router_dot(const uint16_t* __restrict__ hidden,
                                           const uint16_t* __restrict__ gate,
                                           const float* __restrict__ bias,
                                           float* __restrict__ scores,
                                           float* __restrict__ biased,
                                           int token, int e, int hidden_dim,
                                           int n_experts, int vector_loads,
                                           int lane) {
  const uint16_t* x = hidden + static_cast<size_t>(token) * hidden_dim;
  const uint16_t* w = gate + static_cast<size_t>(e) * hidden_dim;

  float dot = 0.f;
  if (vector_loads) {
    // 16-byte vectors: the launcher verified 16B alignment of both bases
    // and hidden_dim % 8 == 0 (row strides stay aligned).
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    const int vecs = hidden_dim / 8;
#pragma unroll 4
    for (int v = lane; v < vecs; v += 32) {
      const uint4 xq = xv[v];
      const uint4 wq = wv[v];
      const uint32_t xw[4] = {xq.x, xq.y, xq.z, xq.w};
      const uint32_t ww[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dot = __fmaf_rn(bf16_bits_to_float(static_cast<uint16_t>(xw[i] & 0xFFFFu)),
                        bf16_bits_to_float(static_cast<uint16_t>(ww[i] & 0xFFFFu)),
                        dot);
        dot = __fmaf_rn(bf16_bits_to_float(static_cast<uint16_t>(xw[i] >> 16)),
                        bf16_bits_to_float(static_cast<uint16_t>(ww[i] >> 16)),
                        dot);
      }
    }
  } else {
    for (int k = lane; k < hidden_dim; k += 32)
      dot = __fmaf_rn(bf16_bits_to_float(x[k]), bf16_bits_to_float(w[k]), dot);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
  if (lane != 0) return;
  store_router_score<kMode>(dot, token, e, n_experts, bias, scores, biased);
}

// One warp per token: top-k over the biased scores (strict > keeps the
// LOWER expert id on ties), ids sorted ascending (the accumulation order),
// weights normalized with per-element division — the reference's
// elementwise ops, op for op. The selection scribbles -INFINITY into a
// shared-memory COPY so the exported biased row (near-tie certification
// reads every expert's true score) survives intact.
//
// The argmax is exact arithmetic (compares, no rounding), so spreading it
// over the warp is bit-identical to the serial scan it replaces: each lane
// scans its strided experts with the same "strict >, from -inf" rule, and
// the shuffle reduction keeps the greater value, the LOWER id on equal
// values — the serial scan's outcome by definition. The serial version
// ran 8 x 288 dependent smem loads on one thread: 16 us per layer.
__device__ __forceinline__ void warp_argmax_lowest_id(float& v, int& id) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
    if (ov > v || (ov == v && oid < id)) {
      v = ov;
      id = oid;
    }
  }
}

// The select, as one warp's work: the token's scores/biased rows land in
// shared memory (the selection scribbles -INFINITY into the copy so the
// exported biased row survives), then top_k rounds of argmax.
template <int kMode>
__device__ __forceinline__ void router_select_warp(
    const float* __restrict__ scores, const float* __restrict__ biased,
    int32_t* __restrict__ ids, float* __restrict__ weights, int token,
    int n_experts, int top_k, float routed_scaling_factor, int norm_topk,
    float* s_scores, float* s_biased, int lane, bool staged) {
  if (!staged) {
    const size_t row = static_cast<size_t>(token) * n_experts;
    for (int e = lane; e < n_experts; e += 32) {
      s_scores[e] = __ldcg(scores + row + e);
      s_biased[e] = __ldcg(biased + row + e);
    }
  }
  __syncwarp();
  if constexpr (kMode == kRouterSoftmax) {
    // The fp32 softmax over the logits, the reference's op order: the row
    // max, the sum of exp(l - max) (each lane its strided share in order,
    // then the xor tree), then p = exp(l - max) / sum per expert. The
    // selection key stays the logit (s_biased; exp is monotone, so the
    // order is the probabilities' with no ties collapsed by rounding); the
    // picked WEIGHT is the probability.
    float m = -INFINITY;
    for (int e = lane; e < n_experts; e += 32) m = fmaxf(m, s_scores[e]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float sum = 0.f;
    for (int e = lane; e < n_experts; e += 32)
      sum = __fadd_rn(sum, expf(s_scores[e] - m));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    for (int e = lane; e < n_experts; e += 32)
      s_scores[e] = __fdiv_rn(expf(s_scores[e] - m), sum);
    __syncwarp();
  }

  int sel[16];
  float wsel[16];
  for (int r = 0; r < top_k; ++r) {
    // Lane-local scan, the serial rule verbatim; a lane with no candidate
    // holds (-inf, INT_MAX) and loses every comparison.
    int best = INT_MAX;
    float bv = -INFINITY;
    for (int e = lane; e < n_experts; e += 32) {
      if (s_biased[e] > bv) {
        bv = s_biased[e];
        best = e;
      }
    }
    warp_argmax_lowest_id(bv, best);
    sel[r] = best;
    wsel[r] = s_scores[best];
    __syncwarp();
    if (lane == 0) s_biased[best] = -INFINITY;
    __syncwarp();
  }
  if (lane != 0) return;
  // Ascending expert order (insertion sort; top_k <= 16).
  for (int i = 1; i < top_k; ++i) {
    const int id = sel[i];
    const float w = wsel[i];
    int j = i - 1;
    while (j >= 0 && sel[j] > id) {
      sel[j + 1] = sel[j];
      wsel[j + 1] = wsel[j];
      --j;
    }
    sel[j + 1] = id;
    wsel[j + 1] = w;
  }
  // Normalize with per-element division (the reference's elementwise op,
  // not reciprocal-multiply), then scale.
  float denom = 0.f;
  for (int i = 0; i < top_k; ++i) denom = __fadd_rn(denom, wsel[i]);
  denom = __fadd_rn(denom, 1e-20f);
  for (int i = 0; i < top_k; ++i) {
    float w = norm_topk ? __fdiv_rn(wsel[i], denom) * routed_scaling_factor
                        : wsel[i] * routed_scaling_factor;
    // The softmax mode's weights are bf16 values (the reference's cast),
    // carried exactly in the fp32 slot the chain multiplies by.
    if constexpr (kMode == kRouterSoftmax) w = bf16_bits_to_float(float_to_bf16_bits(w));
    ids[static_cast<size_t>(token) * top_k + i] = sel[i];
    weights[static_cast<size_t>(token) * top_k + i] = w;
  }
}

// Ergo chooses 8 of 256 biased sigmoid scores, Hy4.1 chooses 16 of
// 512. Each lane holds K keys. Keep the exported scores intact, break
// ties by lowest ID and normalize in ascending expert order.
template <int Experts>
__global__ void router_select_fixed_kernel(const float* __restrict__ scores, const float* __restrict__ biased,
                                           int32_t* __restrict__ ids, float* __restrict__ weights, float scale) {
  dgpp_pdl_wait();
  constexpr int K = Experts / 32;
  static_assert(Experts == 256 || Experts == 512);
  constexpr unsigned mask = 0xffffffffu;
  const int row = blockIdx.x, lane = threadIdx.x;
  uint32_t key[K];
#pragma unroll
  for (int i = 0; i < K; ++i) {
    const float v = biased[row * Experts + i * 32 + lane];
    // Preserve the scalar comparison for signed zero. Reserve zero for
    // removed entries and order non-candidates last.
    key[i] = v > -INFINITY ? sortable_f32_dev(v == 0.f ? 0.f : v) : 1u;
  }
  int id = 0;
#pragma unroll 1
  for (int r = 0; r < K; ++r) {
    uint32_t best = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) best = max(best, key[i]);
    best = __reduce_max_sync(mask, best);
    int candidate = Experts;
#pragma unroll
    for (int i = K - 1; i >= 0; --i)
      if (key[i] == best) candidate = i * 32 + lane;
    const int winner = __reduce_min_sync(mask, candidate);
    if (lane == r) id = winner;
#pragma unroll
    for (int i = 0; i < K; ++i)
      if (winner == i * 32 + lane) key[i] = 0;
  }
  // Each of the first K lanes holds one distinct winner. Counting
  // smaller IDs puts the scores in the original accumulation order.
  int rank = 0;
#pragma unroll
  for (int i = 0; i < K; ++i) rank += __shfl_sync(mask, id, i) < id;
  __shared__ float values[K];
  if (lane < K) {
    ids[row * K + rank] = id;
    values[rank] = scores[row * Experts + id];
  }
  __syncwarp();
  if (lane < K) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < K; ++i) sum = __fadd_rn(sum, values[i]);
    weights[row * K + lane] = __fdiv_rn(values[lane], __fadd_rn(sum, 1e-20f)) * scale;
  }
}

template <int kMode>
__global__ void moe_router_select_kernel(const float* __restrict__ scores,
                                         const float* __restrict__ biased,
                                         int32_t* __restrict__ ids,
                                         float* __restrict__ weights,
                                         int tokens, int n_experts, int top_k,
                                         float routed_scaling_factor,
                                         int norm_topk) {
  dgpp_pdl_wait();
  static_assert(kRouterSelectThreads == 32, "one warp per token");
  extern __shared__ float sel_smem[];  // [2][n_experts]: scores | biased
  const int token = blockIdx.x;
  if (token >= tokens) return;
  router_select_warp<kMode>(scores, biased, ids, weights, token, n_experts,
                               top_k, routed_scaling_factor, norm_topk,
                               sel_smem, sel_smem + n_experts, threadIdx.x);
}

// Group-limited noaux_tc. One warp owns a contiguous group. Use the
// corrected scores only for selection. The final weights still come from
// the original sigmoid row. Ties use the lower group or expert index.
__global__ void select_router_groups(const float* scores, const float* biased,
                                     int32_t* ids, float* weights, int experts, int top_k,
                                     int keep, float scale, int normalize) {
  dgpp_pdl_wait();
  extern __shared__ float row[];
  __shared__ float group_scores[32];
  const int lane = threadIdx.x % 32, group = threadIdx.x / 32;
  const int groups = blockDim.x / 32, width = experts / groups;
  const int base = group * width, offset = blockIdx.x * experts;
  float best = -INFINITY, second = -INFINITY;
  for (int i = lane; i < width; i += 32) {
    const float v = biased[offset + base + i];
    row[base + i] = scores[offset + base + i];
    row[experts + base + i] = v;
    second = fmaxf(second, fminf(best, v));
    best = fmaxf(best, v);
  }
  for (int d = 16; d; d >>= 1) {
    const float a = __shfl_xor_sync(0xffffffffu, best, d);
    const float b = __shfl_xor_sync(0xffffffffu, second, d);
    second = fmaxf(fmaxf(second, b), fminf(best, a));
    best = fmaxf(best, a);
  }
  const float key = best + second;
  if (!lane) group_scores[group] = key;
  __syncthreads();
  const float other = lane < groups ? group_scores[lane] : -INFINITY;
  const int rank = __popc(__ballot_sync(0xffffffffu, other > key || (other == key && lane < group)));
  if (rank >= keep)
    for (int i = lane; i < width; i += 32) row[experts + base + i] = -INFINITY;
  __syncthreads();
  if (group == 0)
    router_select_warp<kRouterSigmoid>(scores, biased, ids, weights, blockIdx.x, experts, top_k,
                                       scale, normalize, row, row + experts, lane, true);
}

__global__ void moe_swiglu_clamp_kernel(const uint16_t* __restrict__ gate,
                                        const uint16_t* __restrict__ up,
                                        uint16_t* __restrict__ out,
                                        int64_t n, float limit) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= n) return;
  out[i] = swiglu_clamp(bf16_bits_to_float(gate[i]), bf16_bits_to_float(up[i]), limit);
}

__global__ void moe_gather_rows_kernel(const uint16_t* __restrict__ src,
                                       const int32_t* __restrict__ rows,
                                       uint16_t* __restrict__ dst, int64_t n,
                                       int hidden) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= n) return;
  const int64_t r = i / hidden;
  dst[i] = src[static_cast<int64_t>(rows[r]) * hidden + (i - r * hidden)];
}

// The fp32 accumulation chain (2026-09-02, expert slicing). Each expert's
// down projection arrives UNROUNDED (fp32 partial dots over this rank's
// slice of the intermediate dim); the chain is one fma per expert in
// ascending expert order, the shared expert last with weight 1, and the
// sum rounds to bf16 exactly once — when it leaves for the wire. The
// per-expert bf16 roundings the reference's index_add happened to perform
// are gone on purpose: fewer roundings, and a slice of an expert cannot
// reproduce the whole expert's rounding anyway. fmaf(w, y, acc) is the one
// op both paths (host segments, decode slots) issue, in the same order, so
// the decode path's pin against the host path stays bitwise.
__global__ void moe_accum_kernel(float* __restrict__ acc,
                                 const float* __restrict__ y,
                                 const int32_t* __restrict__ rows,
                                 const float* __restrict__ row_w, int64_t n,
                                 int hidden) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= n) return;
  const int64_t r = i / hidden;
  float* dst = acc + static_cast<int64_t>(rows[r]) * hidden + (i - r * hidden);
  *dst = __fmaf_rn(row_w[r], y[i], *dst);
}

__global__ void moe_round_bf16_kernel(uint16_t* __restrict__ out,
                                      const float* __restrict__ acc,
                                      int64_t n) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= n) return;
  out[i] = float_to_bf16_bits(acc[i]);
}

// ---- decode-slot path (the sync-free MoE, 2026-09-01) --------------------
//
// One block per (8-row group, slot); the block resolves its slot's expert
// from the DEVICE route, stages the slot's activation row in smem, and each
// warp runs the fp8_gemv core on one weight row. The host-orchestrated path
// computes each expert's contribution through launch_scale_gemm_*, which
// dispatches m<=4 to the same core — glm_moe_test's bitwise gate pins the
// two (any change to one side's arithmetic breaks it; that gate is the
// twin-keeping mechanism). Every expert is local (each rank holds a slice
// of all of them), so there is no foreign-expert case.

// The slot's matrix for `which` (0 gate, 1 up, 2 down): routed slots read
// the ROUTE (device data — the whole point); the shared slot (j == top_k)
// uses the launch-arg matrices.
struct SlotMatrix {
  const uint8_t* payload;
  const float* scales;
  int n;
  int k;
  int rs;  // log2 scale block rows (7 = 128)
  int cs;  // log2 scale block cols
};

__device__ __forceinline__ SlotMatrix resolve_slot_matrix(
    int slot, int top_k, const int32_t* __restrict__ ids,
    const MoeExpertView* __restrict__ views, int which, int n_routed,
    int k_routed, int n_shared, int k_shared,
    const uint8_t* __restrict__ sh_payload,
    const float* __restrict__ sh_scales, int sh_rs, int sh_cs) {
  const int t = slot / (top_k + 1);
  const int j = slot - t * (top_k + 1);
  if (j < top_k) {
    const int e = ids[static_cast<size_t>(t) * top_k + j];
    const MoeExpertView& v = views[static_cast<size_t>(e) * 3 + which];
    return SlotMatrix{v.payload, v.scales, n_routed, k_routed, v.scale_shift_rows,
                      v.scale_shift_cols};
  }
  // The fp8 shared expert's own grid (7 = the checkpoint's 128; 5 = the
  // DeepSeek-V4.1 release's 32 x 32 blocks, 2026-09-13).
  return SlotMatrix{sh_payload, sh_scales, n_shared, k_shared, sh_rs, sh_cs};
}

// Slot EXECUTION order for a multi-token batch: slots sorted by expert
// id (the shared expert last, ties by slot — stable), so an expert two
// rows share is read from DRAM once and the second time from L2 (each fp8
// expert is ~6 MB per rank, the L2 24 MB) instead of DRAM — the only
// expert traffic a speculative verify row can share with its neighbour.
// Results are written by LOGICAL slot, so the accumulation (and every bit)
// is unchanged; only the dispatch order moves. One block, one thread per
// slot: 18-72 keys. (TRIED 2026-09-03 and reverted: ranking in the
// consuming kernels' prologue instead — two barriers and a key loop per
// block cost the 9216-block down launch +10 us, six times this kernel.)
//
// SHARED SLOTS EARLY (2026-10-01, `shared_early`): the shared expert's
// slots are compute over L2-resident weights (the walk's prefetch window
// holds them), the routed slots a DRAM stream. Sorted last, the shared
// slots ran as the launch's tail with the DRAM idle — 12 us per row of a
// verify pass behind the stream, and by then the stream had pushed the
// prefetched lines out. Interleaved with the first routed slots (r0 s0 r1
// s1 ... then the rest of the routed order) they run beside the stream
// while their lines are still resident: about half the blocks in flight
// stay DRAM-bound, which holds the stream within a few percent of its
// rate (moe_dup_bench). The order alone moves; every bit stays.
//
// RUNS (2026-10-23, the EXL3 expert-run slot form): with `runs` given,
// runs[p] = the length of the equal-key run that starts at position p of
// the order (0 inside a run). The EXL3 slot kernels' run leader computes
// its rows as one tile and reads the expert once. With shared_early, move
// the whole shared run to the front. Interleaving would break up both it
// and the first routed runs.
template <bool Pairs = false, bool Priority = false>
__global__ void moe_slot_order_kernel(const int32_t* __restrict__ ids,
                                      int32_t* __restrict__ order, int32_t* __restrict__ runs,
                                      int slots, int top_k, int n_experts, int shared_early,
                                      const int64_t* __restrict__ positions, int expert_begin, int expert_end,
                                      int include_shared, const GlmExpertHints* hints) {
  dgpp_pdl_wait();
  extern __shared__ int32_t keys[];  // [slots] by slot, then (runs) [slots] by position, [slots] group counts
  int32_t* sorted = keys + slots;
  int32_t* groups = sorted + slots;
  const int s = threadIdx.x;
  if (s < slots) {
    const int t = s / (top_k + 1);
    const int j = s - t * (top_k + 1);
    // Keep the routed prefix (including its holes) ahead of shared slots.
    // A distinct padding key also keeps a hole out of an EXL3 expert run.
    const bool pad = positions && positions[t] < 0;
    if (j == top_k) {
      keys[s] = n_experts + 1 + static_cast<int>(pad || !include_shared);
    } else {
      const int32_t e = pad ? -1 : ids[static_cast<size_t>(t) * top_k + j];
      const bool skip = pad || e < expert_begin || e >= expert_end;
      keys[s] = skip ? n_experts : e;
      // A negative key moves a whole predicted run ahead of ordinary
      // experts. Padding keys and logical slots retain their old meanings.
      if constexpr (Priority) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if (!skip && e == hints->ids[i]) keys[s] = i - 4;
      }
    }
  }
  __syncthreads();
  if (s < slots) {
    int pos = 0;
    for (int o = 0; o < slots; ++o)
      pos += (keys[o] < keys[s]) || (keys[o] == keys[s] && o < s);
    if (shared_early) {
      // pos: the routed slots' ranks 0 .. routed-1, then the shared ones.
      const int tokens = slots / (top_k + 1);
      const int routed = tokens * top_k;
      if (runs)
        pos = pos < routed ? pos + tokens : pos - routed;
      else
        pos = pos < routed ? pos + (pos < tokens ? pos : tokens) : 2 * (pos - routed) + 1;
    }
    const bool pad = keys[s] == n_experts || keys[s] == n_experts + 2;
    order[pos] = pad ? -1 : s;
    if (runs) sorted[pos] = keys[s];
  }
  if (!runs) return;
  __syncthreads();
  int L = 0;
  if (s < slots) {
    if (order[s] >= 0 && (s == 0 || sorted[s - 1] != sorted[s])) {
      L = 1;
      while (s + L < slots && sorted[s + L] == sorted[s]) ++L;
    }
    if constexpr (Pairs) {
      groups[s] = (L + 1) / 2;
    } else {
      runs[s] = L;
      groups[s] = L > kMoeRunTileRows ? (L + kMoeRunGroupRows - 1) / kMoeRunGroupRows : 0;
    }
  }
  __syncthreads();
  // The long runs' 64-row groups as a launch list after the run lengths
  // (moe_launch.hpp): position | rows << 16, -1 past the last entry.
  if (s < slots) {
    int base = 0;
    for (int o = 0; o < s; ++o) base += groups[o];
    if constexpr (Pairs) {
      // Compact pairs in expert order. The high half stores the second
      // slot plus one, or zero for an odd run's last slot. The first
      // entry holds the count, even on an all-padding replay.
      for (int g = 0; g < groups[s]; ++g) {
        const int first = s + 2 * g;
        const int second = 2 * g + 1 < L ? order[first + 1] + 1 : 0;
        runs[1 + base + g] = order[first] | (second << 16);
      }
      if (s == slots - 1) runs[0] = base + groups[s];
      return;
    }
    int32_t* list = runs + slots;
    for (int g = 0; g < groups[s]; ++g) {
      const int r0 = g * kMoeRunGroupRows;
      list[base + g] = (s + r0) | (min(kMoeRunGroupRows, L - r0) << 16);
    }
    if (s == slots - 1)
      for (int i = base + groups[s]; i < moe_run_groups_max(slots); ++i) list[i] = -1;
  }
}

__device__ __forceinline__ int logical_slot(const int32_t* __restrict__ order) {
  return order ? order[blockIdx.y] : static_cast<int>(blockIdx.y);
}

// The down projection per slot: out[slot, :] = fp32 dot(down_row, act[slot]).
// Unrounded — the accumulation chain below owns the single rounding.
// (TRIED 2026-09-03 and reverted: the accumulation fused behind the last
// block per column chunk. The ticket's __syncthreads + fence per block and
// the last block's 18 dependent L2 loads on the kernel's tail cost +22 us
// per layer against the 1.7 us launch they replaced.)
// Rows per warp of the down projection: the sliced down's k
// is 512 bytes per row — one chunk per lane — so a warp per row had one
// load in flight; four rows per warp keep four (moe_slot_bench: the chain
// at two rows measured before/after).
// (TRIED 2026-09-09 and reverted: sixteen rows per warp for the Qwen
// TP=4 down's 160-byte rows — ten lanes' chunks per row, twenty-two idle.
// Four times the bytes in flight per warp changed nothing: T=1 25.3 vs
// 24.7 ms per step, MTP 30 vs 30 ms per pass on the fabric. The kernel at
// that k is instruction-bound on the per-row reduction, not on bytes; the
// lever is a lane remap — three rows per warp load — which changes the
// reduction order and so needs its own oracle gate.)
constexpr int kDownRowsPerWarp = 4;
// The narrow form (k <= 256 bytes, routed-only tables — Qwen at TP=4: k =
// 160, three rows per warp load): kDownNarrowGroups loads in flight per
// lane, 8 warps x 3 x 4 = 96 rows per block. fp8_gemv::block_rows_narrow
// keeps every row bitwise block_rows' (qwen_moe_test's decode gate).
constexpr int kDownNarrowGroups = 4;
constexpr int kDownNarrowMaxK = 256;

// Specialize the routed-only widths where one warp's chunk count and
// the payload stride are both known. Shared slots can change width
// within a launch and always use Width == 0.
template <int Width>
__global__ void moe_slot_down_narrow_kernel(
    const uint16_t* __restrict__ act, size_t act_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views, int n_routed, int k_routed,
    float* __restrict__ out, int out_stride, int slots, int top_k) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int k = Width ? Width : k_routed;
  const int c = (k + fp8_gemv::kChunkBytes - 1) / fp8_gemv::kChunkBytes;
  const int rows_per_block = fp8_gemv::kWarps * kDownNarrowGroups * (32 / c);
  const int n0 = blockIdx.x * rows_per_block;
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const SlotMatrix m =
      resolve_slot_matrix(slot, top_k, ids, views, /*which=*/2, n_routed, k_routed,
                          /*n_shared=*/0, /*k_shared=*/0, nullptr, nullptr, 7, 7);
  if (n0 >= m.n) return;
  fp8_gemv::stage_activations<1>(act + static_cast<size_t>(slot) * act_stride,
                                 act_stride, k, sx);
  __syncthreads();
  fp8_gemv::block_rows_narrow<kDownNarrowGroups>(
      m.payload, m.scales, sx, n0, m.n, k,
      out + static_cast<size_t>(slot) * out_stride, m.rs, m.cs);
}

template <int Width>
__global__ void moe_slot_down_kernel(
    const uint16_t* __restrict__ act, size_t act_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views,
    int n_routed, int k_routed, int n_shared, int k_shared,
    const uint8_t* __restrict__ sh_payload, const float* __restrict__ sh_scales,
    float* __restrict__ out, int out_stride, int slots, int top_k, int sh_rs, int sh_cs) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int n0 = blockIdx.x * (fp8_gemv::kWarps * kDownRowsPerWarp);
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const SlotMatrix m =
      resolve_slot_matrix(slot, top_k, ids, views, /*which=*/2, n_routed,
                          k_routed, n_shared, k_shared, sh_payload, sh_scales, sh_rs, sh_cs);
  if (n0 >= m.n) return;  // entirely outside (shared's shorter n)
  const int k = Width ? Width : m.k;
  // The down projection consumes THIS SLOT's activation row.
  fp8_gemv::stage_activations<1>(act + static_cast<size_t>(slot) * act_stride,
                                 act_stride, k, sx);
  __syncthreads();
  fp8_gemv::block_rows_multi<1, kDownRowsPerWarp>(
      m.payload, m.scales, sx, n0, m.n, k,
      out + static_cast<size_t>(slot) * out_stride,
      static_cast<size_t>(out_stride), m.rs, m.cs);
}

// The gate GEMV, the up GEMV and the swiglu in one launch: a warp computes
// its row's gate and up dots from the same staged activation and applies
// moe_swiglu_clamp_kernel's math to the bf16-rounded dots in registers.
// Bit-identical to the three-launch chain (the dots are block_rows' dots,
// rounded to bf16 exactly where the intermediate buffers rounded them);
// what disappears is two launches and the gate/up round trip through
// memory.
// kPair: routed-only tables (Qwen) issue both rows' chunk
// batches before consuming either (fp8_gemv::row_dots_pair); GLM's tables
// keep the two row_dots calls in their own instantiation — one kernel
// carrying both paths sat at 96 registers and GLM's slot kernel lost
// occupancy (T=1 29.9 → 30.5–30.9, MTP 40.4 → 41.4 ms per step).
// kB: the chunks a lane issues before it consumes any (fp8_gemv::row_dots).
// The launch gives rows of at most four chunks a lane the four-deep batch.
template <bool kPair, int kB, int Width>
__global__ void moe_slot_gate_up_swiglu_kernel(
    const uint16_t* __restrict__ x, size_t x_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views,
    int n_routed, int k_routed, int n_shared, int k_shared,
    const uint8_t* __restrict__ sh_gate_payload,
    const float* __restrict__ sh_gate_scales,
    const uint8_t* __restrict__ sh_up_payload,
    const float* __restrict__ sh_up_scales, uint16_t* __restrict__ act,
    int act_stride, int slots, int top_k, float limit, int sh_rs, int sh_cs) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int n0 = blockIdx.x * fp8_gemv::kWarps;
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const SlotMatrix gate = resolve_slot_matrix(
      slot, top_k, ids, views, /*which=*/0, n_routed, k_routed, n_shared,
      k_shared, sh_gate_payload, sh_gate_scales, sh_rs, sh_cs);
  const SlotMatrix up = resolve_slot_matrix(
      slot, top_k, ids, views, /*which=*/1, n_routed, k_routed, n_shared,
      k_shared, sh_up_payload, sh_up_scales, sh_rs, sh_cs);
  if (n0 >= gate.n) return;
  const int k = Width ? Width : gate.k;
  const size_t token = static_cast<size_t>(slot / (top_k + 1));
  fp8_gemv::stage_activations<1>(x + token * x_stride, x_stride, k, sx);
  __syncthreads();

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row = n0 + warp;
  if (row >= gate.n) return;
  // gate and up share one geometry (the layer checks the triple).
  const int scale_cols = (k + (1 << gate.cs) - 1) >> gate.cs;
  const size_t scale_row = static_cast<size_t>(row >> gate.rs) * scale_cols;
  float g_acc[1], u_acc[1];
  if constexpr (kPair) {
    // Both rows' batches in flight together, bitwise the two row_dots.
    fp8_gemv::row_dots_pair<1, kB>(gate.payload + static_cast<size_t>(row) * k,
                                   gate.scales + scale_row,
                                   up.payload + static_cast<size_t>(row) * k,
                                   up.scales + scale_row, sx, k, lane, g_acc, u_acc,
                                   gate.cs);
  } else {
    fp8_gemv::row_dots<1, kB>(gate.payload + static_cast<size_t>(row) * k,
                              gate.scales + scale_row, sx, k, lane, g_acc, gate.cs);
    fp8_gemv::row_dots<1, kB>(up.payload + static_cast<size_t>(row) * k,
                              up.scales + scale_row, sx, k, lane, u_acc, up.cs);
  }
  if (lane != 0) return;
  act[static_cast<size_t>(slot) * act_stride + row] = slot_swiglu(g_acc[0], u_acc[0], limit);
}

// The ordered decode accumulation — moe_accum_kernel's chain, op for op:
// start at 0 (the host path's memset), fma each expert ascending (the
// router's id order), the shared expert last with weight 1 (fmaf(1, y, a)
// is exactly a + y), round to bf16 once.
__global__ void moe_slot_accum_kernel(
    uint16_t* __restrict__ out, const float* __restrict__ contrib,
    const float* __restrict__ weights, int64_t n, int hidden, int top_k, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= n) return;
  const int64_t t = i / hidden;
  if (positions && positions[t] < 0) {
    out[i] = 0;
    return;
  }
  const int c = static_cast<int>(i - t * hidden);
  const int K = top_k;
  const int64_t base = t * (K + 1);  // routed slots + shared, per token

  float a = 0.f;
  for (int j = 0; j < K; ++j)
    a = __fmaf_rn(weights[static_cast<size_t>(t) * K + j],
                  contrib[static_cast<size_t>(base + j) * hidden + c], a);
  a = __fmaf_rn(1.0f, contrib[static_cast<size_t>(base + K) * hidden + c], a);
  out[t * hidden + c] = float_to_bf16_bits(a);
}

// The routed chain alone, left unrounded in fp32 (the Qwen decode: its
// BF16 shared expert continues the chain — models/shared_expert_moe.cpp).
__global__ void moe_slot_accum_routed_f32_kernel(
    float* __restrict__ out, const float* __restrict__ contrib,
    const float* __restrict__ weights, int64_t n, int hidden, int top_k, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= n) return;
  const int64_t t = i / hidden;
  if (positions && positions[t] < 0) {
    out[i] = 0;
    return;
  }
  const int c = static_cast<int>(i - t * hidden);
  const int K = top_k;
  const int64_t base = t * (K + 1);  // the slot layout keeps its shared slot
  float a = 0.f;
  for (int j = 0; j < K; ++j)
    a = __fmaf_rn(weights[static_cast<size_t>(t) * K + j],
                  contrib[static_cast<size_t>(base + j) * hidden + c], a);
  out[t * hidden + c] = a;
}

void check_router_args(const uint16_t* hidden, const uint16_t* gate,
                       const float* bias, int32_t* ids, float* weights,
                       const float* scores, const float* biased,
                       bool bias_required) {
  if (!hidden || !gate || (bias_required && !bias) || !ids || !weights ||
      !scores || !biased)
    throw std::invalid_argument("moe_router: null pointer");
  if (scores == biased)
    throw std::invalid_argument("moe_router: scores and biased must not alias");
}

bool aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

}  // namespace

namespace {

// The prefill router's dots: the warp-per-(token, expert) form
// above re-streams every gate row per token and every hidden row per
// expert from L2 (~4.9 GB per 2048-token layer, 1.7 ms). This form tiles
// 16 tokens x a few experts per block and stages both operands' K-chunks in
// shared memory, so each row is read from L2 far less; every (token,
// expert) dot is still one warp's lanes with the same per-lane element
// order (lane l takes 16-byte vectors v = l, l + 32, ... ascending; chunks
// are 32-vector aligned) and the same shuffle tree, so scores and biased
// are bitwise the warp form's (glm_moe_test pins it). Vector path only (the
// launcher keeps the warp form for unaligned geometry and for decode's
// fused select).
//
// A chunk of both operands arrives by cp.async with the next chunk in
// flight (2026-11-29): staged by a load and a store a vector, a thread made
// eight memory round trips a chunk, forty a row of 2304, and with the gate
// cold after the experts' stream that was most of the launch. A dot's FMAs
// are one chain, so each element is taken across the tile's experts before
// the next: independent FMAs between two of a chain. And a decode batch
// takes four experts a tile where a prefill takes sixteen: a batch of 16 to
// 64 rows is one to four token tiles, so sixteen-expert tiles put the whole
// router on 8 to 32 blocks, and four-expert tiles on 32 to 128, with the
// rows' hidden vectors read from L2 once a block either way (0.3 MB at 64
// rows). On 128 experts x 2304 with the gate cold, dots and select
// together: 31.7 us before, 21.4 with sixteen-expert tiles, 14.4 with four
// at 16 rows and 16.3 at 32.
constexpr int kRouterTileTokens = 16;
constexpr int kRouterTileExpertsWide = 16;    // a prompt's rows
constexpr int kRouterTileExpertsNarrow = 4;   // a decode batch's rows
constexpr int kRouterTileNarrowTokens = 64;   // the narrow tile through this many rows
constexpr int kRouterChunkVecs = 64;  // 512 elements per staged chunk
constexpr int kRouterTileThreads = 256;
template <int kTileExperts>
constexpr size_t kRouterTileSlot =
    static_cast<size_t>(kRouterTileTokens + kTileExperts) * kRouterChunkVecs * 16;

template <int kMode, int kTileExperts>
__global__ __launch_bounds__(kRouterTileThreads) void moe_router_dots_tiled_kernel(
    const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ gate,
    const float* __restrict__ bias, float* __restrict__ scores,
    float* __restrict__ biased, int tokens, int hidden_dim, int n_experts) {
  dgpp_pdl_wait();
  // Two chunks of both operands: the one being multiplied and the next.
  extern __shared__ __align__(16) uint4 tile_smem[];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int e0 = blockIdx.x * kTileExperts;
  const int t0 = blockIdx.y * kRouterTileTokens;
  const int vecs = hidden_dim / 8;
  const int chunks = (vecs + kRouterChunkVecs - 1) / kRouterChunkVecs;
  auto slotH = [&](int c) {
    return tile_smem + static_cast<size_t>(c & 1) * (kRouterTileTokens + kTileExperts) * kRouterChunkVecs;
  };
  auto slotG = [&](int c) { return slotH(c) + kRouterTileTokens * kRouterChunkVecs; };
  // Chunk c's vectors of the tile's rows and experts, every copy in flight
  // at once. Rows and experts past the end are not copied and never read.
  auto issue = [&](int c) {
    const int v0 = c * kRouterChunkVecs;
    const int nv = min(kRouterChunkVecs, vecs - v0);
    for (int idx = threadIdx.x; idx < (kRouterTileTokens + kTileExperts) * kRouterChunkVecs;
         idx += kRouterTileThreads) {
      const int row = idx / kRouterChunkVecs, vv = idx % kRouterChunkVecs;
      if (vv >= nv) continue;
      const uint4* src = nullptr;
      if (row < kRouterTileTokens) {
        const int t = t0 + row;
        if (t < tokens)
          src = reinterpret_cast<const uint4*>(hidden + static_cast<size_t>(t) * hidden_dim) + v0 + vv;
      } else {
        const int e = e0 + row - kRouterTileTokens;
        if (e < n_experts)
          src = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(e) * hidden_dim) + v0 + vv;
      }
      if (src == nullptr) continue;
      const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(slotH(c) + idx));
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
    }
  };
  // Warp w owns tokens 2w, 2w+1 of the tile against all of its experts.
  float dot[2][kTileExperts];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < kTileExperts; ++j) dot[i][j] = 0.f;
  const bool live[2] = {t0 + warp * 2 < tokens, t0 + warp * 2 + 1 < tokens};

  issue(0);
  asm volatile("cp.async.commit_group;\n" ::);
  for (int c = 0; c < chunks; ++c) {
    const int nv = min(kRouterChunkVecs, vecs - c * kRouterChunkVecs);
    if (c + 1 < chunks) issue(c + 1);
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 1;\n" ::);
    __syncthreads();  // chunk c landed for every thread
    const uint4* sH = slotH(c);
    const uint4* sG = slotG(c);
    // Lane l walks vectors l, l + 32 of the chunk — its share of the row, in
    // ascending order, the warp form's exact sequence for every dot.
    for (int vv = lane; vv < nv; vv += 32) {
      uint4 wq[kTileExperts];
#pragma unroll
      for (int j = 0; j < kTileExperts; ++j) wq[j] = sG[j * kRouterChunkVecs + vv];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (!live[i]) continue;  // a row past the batch: nothing staged, nothing written
        const uint4 xq = sH[(warp * 2 + i) * kRouterChunkVecs + vv];
        const uint32_t xw[4] = {xq.x, xq.y, xq.z, xq.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float xlo = bf16_bits_to_float(static_cast<uint16_t>(xw[q] & 0xFFFFu));
          const float xhi = bf16_bits_to_float(static_cast<uint16_t>(xw[q] >> 16));
#pragma unroll
          for (int j = 0; j < kTileExperts; ++j) {
            const uint32_t ww = q == 0 ? wq[j].x : q == 1 ? wq[j].y : q == 2 ? wq[j].z : wq[j].w;
            dot[i][j] = __fmaf_rn(xlo, bf16_bits_to_float(static_cast<uint16_t>(ww & 0xFFFFu)), dot[i][j]);
          }
#pragma unroll
          for (int j = 0; j < kTileExperts; ++j) {
            const uint32_t ww = q == 0 ? wq[j].x : q == 1 ? wq[j].y : q == 2 ? wq[j].z : wq[j].w;
            dot[i][j] = __fmaf_rn(xhi, bf16_bits_to_float(static_cast<uint16_t>(ww >> 16)), dot[i][j]);
          }
        }
      }
    }
    __syncthreads();  // everyone is past chunk c: its slot takes the chunk after next
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int t = t0 + warp * 2 + i;
#pragma unroll
    for (int j = 0; j < kTileExperts; ++j) {
      float d = dot[i][j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
      const int e = e0 + j;
      if (lane == 0 && t < tokens && e < n_experts)
        store_router_score<kMode>(d, t, e, n_experts, bias, scores, biased);
    }
  }
}

template <int kMode, int kTileExperts>
void launch_router_dots_tiled(const uint16_t* hidden, const uint16_t* gate, const float* bias, float* scores,
                              float* biased, int tokens, int hidden_dim, int n_experts, cudaStream_t stream) {
  static bool opted_in = false;  // the dynamic smem opt-in, once per instantiation
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(moe_router_dots_tiled_kernel<kMode, kTileExperts>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(2 * kRouterTileSlot<kTileExperts>)));
    opted_in = true;
  }
  const dim3 grid(static_cast<unsigned>((n_experts + kTileExperts - 1) / kTileExperts),
                  static_cast<unsigned>((tokens + kRouterTileTokens - 1) / kRouterTileTokens));
  moe_router_dots_tiled_kernel<kMode, kTileExperts><<<grid, kRouterTileThreads, 2 * kRouterTileSlot<kTileExperts>, stream>>>(
      hidden, gate, bias, scores, biased, tokens, hidden_dim, n_experts);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

namespace {

// Flash's native prefill, 16 input rows by 32 experts. A warp handles
// every sixteenth 32-column slice. Each instruction forms a fresh partial
// dot. Accumulating the pairs with round-to-nearest FP32 adds avoids a
// long chain of tensor-core accumulator roundings. The last 16 terms
// meet once in FP64. Every batch width uses the same reduction tree.
__global__ void flash_prefill_router_dots_kernel(const uint16_t* __restrict__ hidden,
                                                  const uint16_t* __restrict__ gate,
                                                  const float* __restrict__ bias,
                                                  float* __restrict__ scores,
                                                  float* __restrict__ biased, int tokens) {
  dgpp_pdl_wait();
  constexpr int H = 5120, E = 384, kWarps = 16;
  const int row0 = blockIdx.y * 16, expert0 = blockIdx.x * 32;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int q = lane / 4, t = lane % 4;
  const auto* x = reinterpret_cast<const uint4*>(hidden);
  const auto* w = reinterpret_cast<const uint4*>(gate);
  float sum[4][4]{};
#pragma unroll 2
  for (int k = warp; k < H / 32; k += kWarps) {
    const int col = k * 4 + t;
    // Pad a short last tile by reusing its last row. Only live rows store.
    const uint4 a = x[min(tokens - 1, row0 + q) * (H / 8) + col];
    const uint4 b = x[min(tokens - 1, row0 + q + 8) * (H / 8) + col];
    uint4 weights[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) weights[j] = w[(expert0 + j * 8 + q) * (H / 8) + col];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 g = weights[j];
      float dot[2][4];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
            : "=f"(dot[half][0]), "=f"(dot[half][1]), "=f"(dot[half][2]), "=f"(dot[half][3])
            : "r"(half ? a.z : a.x), "r"(half ? b.z : b.x), "r"(half ? a.w : a.y), "r"(half ? b.w : b.y),
              "r"(half ? g.z : g.x), "r"(half ? g.w : g.y), "f"(0.f));
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[j][i] += dot[0][i] + dot[1][i];
    }
  }
  __shared__ float4 partial[kWarps][4 * 32];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    partial[warp][j * 32 + lane] = make_float4(sum[j][0], sum[j][1], sum[j][2], sum[j][3]);
  __syncthreads();
  if (warp >= 4) return;
  double total[4]{};
#pragma unroll
  for (int j = 0; j < kWarps; ++j) {
    const float4 v = partial[j][warp * 32 + lane];
    total[0] += v.x;
    total[1] += v.y;
    total[2] += v.z;
    total[3] += v.w;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = row0 + q + 8 * (i / 2), e = expert0 + warp * 8 + 2 * t + i % 2;
    if (row < tokens) {
      const float score = sqrt_softplus_acc(static_cast<float>(total[i]));
      scores[row * E + e] = score;
      biased[row * E + e] = score + bias[e];
    }
  }
}

// Adjacent warps apply the same gate rows to different token groups
// while the weights are hot. Each lane still visits eight consecutive
// BF16 values in order and uses the scalar router's shuffle tree.
template <int kMode, int Rows, int Experts, int Warps, int Band = 0, int FixedH = 0, int FixedE = 0>
__global__ __launch_bounds__(32 * Warps) void grouped_router_dots_kernel(
    const uint16_t* __restrict__ hidden, const uint16_t* __restrict__ gate, const float* __restrict__ bias,
    float* __restrict__ scores, float* __restrict__ biased, int tokens, int hidden_dim, int n_experts) {
  dgpp_pdl_wait();
  const int H = Band ? FixedH : (kMode == kRouterSqrtSoftplus ? 5120 : hidden_dim);
  const int E = Band ? FixedE : (kMode == kRouterSqrtSoftplus ? 384 : n_experts);
  const int lane = threadIdx.x % 32;
  const int warp = blockIdx.x * Warps + threadIdx.x / 32;
  static_assert(Band % Rows == 0);
  static_assert(!Band || (FixedH > 0 && FixedE > 0 && FixedE % Experts == 0));
  const int groups = Band ? Band / Rows : (tokens + Rows - 1) / Rows;
  const int e0 = warp / groups * Experts;
  int r0 = (warp % groups) * Rows;
  if constexpr (Band) {
    r0 += blockIdx.y * Band;
    if (r0 >= tokens) return;
  }
  if (e0 >= E) return;
  float dot[Rows][Experts]{};
  // Issue all twelve vectors together for a four-row Hy4.1 warp.
  // Ergo has 32 vectors per lane. Unroll the single-expert case
  // only, to keep the multi-expert tile's register usage down.
#pragma unroll (FixedH == 8192 ? (Experts == 1 ? 4 : 1) : (Band == 4 ? 12 : (Experts == 2 ? 2 : 1)))
  for (int col = lane; col < H / 8; col += 32) {
    uint4 a[Rows], b[Experts];
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      a[r] = reinterpret_cast<const uint4*>(hidden)[min(r0 + r, tokens - 1) * (H / 8) + col];
#pragma unroll
    for (int e = 0; e < Experts; ++e)
      b[e] = reinterpret_cast<const uint4*>(gate)[(e0 + e) * (H / 8) + col];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float w[Experts];
#pragma unroll
      for (int e = 0; e < Experts; ++e)
        w[e] = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(&b[e])[j]);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float x = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(&a[r])[j]);
#pragma unroll
        for (int e = 0; e < Experts; ++e) dot[r][e] = __fmaf_rn(x, w[e], dot[r][e]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int e = 0; e < Experts; ++e) {
      float d = dot[r][e];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
      if (lane == 0 && r0 + r < tokens)
        store_router_score<kMode>(d, r0 + r, e0 + e, E, bias, scores, biased);
    }
  }
}

template <int kMode>
void launch_router_mode(const uint16_t* hidden, const uint16_t* gate,
                        const float* bias, int32_t* ids, float* weights,
                        float* scores, float* biased, const MoeConfig& cfg,
                        int tokens, cudaStream_t stream, int* counters,
                        bool allow_tiled) {
  const int vector_loads =
      (cfg.hidden % 8 == 0 && aligned16(hidden) && aligned16(gate)) ? 1 : 0;
  // On short verification batches the grouped grid shares gate rows
  // without the staging cost of the prefill tile. The scalar fused
  // selector still wins for very few tokens. Both multi-row grids
  // leave the fused selector's counters at rest.
  const int h = cfg.hidden, e = cfg.n_experts;
  bool grouped = false;
  if constexpr (kMode == kRouterSqrtSoftplus)
    grouped = h == 5120 && e == 384 && tokens > 16;
  else if constexpr (kMode == kRouterSigmoid)
    grouped = tokens >= 4 && ((h == 4096 && e == 288) || ((h == 6144 || h == 8192) && e == 256));
  else
    grouped = (h == 2560 && e == 512 && tokens >= 3) || (h == 2048 && e == 256 && tokens >= 8);
  grouped = grouped && tokens <= kRouterTileNarrowTokens;
  if (allow_tiled && vector_loads && (grouped || tokens >= kRouterTileTokens)) {
    if (grouped) {
      const auto launch = [&]<int Rows, int Experts>() {
        constexpr int warps = 4;
        const int count = ((tokens + Rows - 1) / Rows) * (e / Experts);
        grouped_router_dots_kernel<kMode, Rows, Experts, warps>
            <<<(count + warps - 1) / warps, 32 * warps, 0, stream>>>(
                hidden, gate, bias, scores, biased, tokens, h, e);
        DGPP_CUDA_OK(cudaGetLastError());
      };
      if constexpr (kMode == kRouterSqrtSoftplus) {
        if (tokens <= 32) launch.template operator()<4, 2>();
        else if (tokens <= 48) launch.template operator()<4, 4>();
        else launch.template operator()<8, 4>();
      } else {
        if (tokens <= 8 && kMode == kRouterSigmoid) launch.template operator()<2, 1>();
        else if (tokens <= 16) launch.template operator()<2, 2>();
        else if (tokens <= 24 && e < 512) launch.template operator()<4, 2>();
        else launch.template operator()<4, 4>();
      }
    } else if (tokens <= kRouterTileNarrowTokens)
      launch_router_dots_tiled<kMode, kRouterTileExpertsNarrow>(hidden, gate, bias, scores, biased, tokens, cfg.hidden,
                                                                cfg.n_experts, stream);
    else
      launch_router_dots_tiled<kMode, kRouterTileExpertsWide>(hidden, gate, bias, scores, biased, tokens, cfg.hidden,
                                                              cfg.n_experts, stream);
    const size_t sel_smem = 2 * static_cast<size_t>(cfg.n_experts) * sizeof(float);
    moe_router_select_kernel<kMode><<<tokens, kRouterSelectThreads, sel_smem, stream>>>(
        scores, biased, ids, weights, tokens, cfg.n_experts, cfg.top_k,
        cfg.routed_scaling_factor, cfg.norm_topk_prob ? 1 : 0);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  const dim3 dots_grid(
      static_cast<unsigned>((cfg.n_experts + kRouterDotWarps - 1) /
                            kRouterDotWarps),
      static_cast<unsigned>(tokens));
  const size_t sel_smem = 2 * static_cast<size_t>(cfg.n_experts) * sizeof(float);
  if (counters != nullptr) {
    // Fused: the last dots block per token selects.
    moe_router_dots_kernel<kMode><<<dots_grid, kRouterDotThreads, sel_smem, stream>>>(
        hidden, gate, bias, scores, biased, tokens, cfg.hidden, cfg.n_experts,
        vector_loads, ids, weights, cfg.top_k, cfg.routed_scaling_factor,
        cfg.norm_topk_prob ? 1 : 0, counters);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  moe_router_dots_kernel<kMode><<<dots_grid, kRouterDotThreads, 0, stream>>>(
      hidden, gate, bias, scores, biased, tokens, cfg.hidden, cfg.n_experts,
      vector_loads, nullptr, nullptr, 0, 0.f, 0, nullptr);
  DGPP_CUDA_OK(cudaGetLastError());
  moe_router_select_kernel<kMode><<<tokens, kRouterSelectThreads, sel_smem, stream>>>(
      scores, biased, ids, weights, tokens, cfg.n_experts, cfg.top_k,
      cfg.routed_scaling_factor, cfg.norm_topk_prob ? 1 : 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

void launch_moe_router(const uint16_t* hidden, const uint16_t* gate,
                       const float* bias, int32_t* ids, float* weights,
                       float* scores, float* biased, const MoeConfig& cfg,
                       int tokens, cudaStream_t stream, int* counters,
                       bool allow_tiled, bool native_prefill) {
  MoeConfig::validate_config(cfg);
  if (tokens <= 0) return;
  const bool softmax = cfg.router_mode == MoeRouterMode::SoftmaxTopk;
  check_router_args(hidden, gate, bias, ids, weights, scores, biased,
                    /*bias_required=*/!softmax);
  if (cfg.n_experts > 65535 || tokens > 65535)
    throw std::invalid_argument("moe_router: grid dimension overflow");
  if (cfg.route_groups > cfg.topk_groups) {
    const int e = cfg.n_experts, h = cfg.hidden;
    const bool vector = h % 8 == 0 && aligned16(hidden) && aligned16(gate);
    if (allow_tiled && vector && h == 4096 && e == 512 && tokens >= 8) {
      // Ling's grouped sigmoid router. Keep the scalar warp's dot and
      // reduction order. Sweep the gate in bands of eight activations.
      const auto launch = [&]<int Rows, int Experts>() {
        constexpr int band = 8, warps = 4, blocks = (band / Rows) * (512 / Experts) / warps;
        const dim3 grid(blocks, (tokens + band - 1) / band);
        grouped_router_dots_kernel<kRouterSigmoid, Rows, Experts, warps, band, 4096, 512>
            <<<grid, 32 * warps, 0, stream>>>(hidden, gate, bias, scores, biased, tokens, h, e);
        DGPP_CUDA_OK(cudaGetLastError());
      };
      if (tokens <= 16) launch.template operator()<2, 1>();
      else if (tokens <= 64) launch.template operator()<4, 4>();
      else launch.template operator()<8, 4>();
    } else if (allow_tiled && vector && tokens >= kRouterTileTokens) {
      launch_router_dots_tiled<kRouterSigmoid, kRouterTileExpertsWide>(
          hidden, gate, bias, scores, biased, tokens, h, e, stream);
    } else {
      const dim3 grid((e + kRouterDotWarps - 1) / kRouterDotWarps, tokens);
      moe_router_dots_kernel<kRouterSigmoid><<<grid, kRouterDotThreads, 0, stream>>>(
          hidden, gate, bias, scores, biased, tokens, h, e, vector, nullptr, nullptr, 0, 0.f, 0, nullptr);
      DGPP_CUDA_OK(cudaGetLastError());
    }
    select_router_groups<<<tokens, cfg.route_groups * 32, 2 * e * sizeof(float), stream>>>(
        scores, biased, ids, weights, e, cfg.top_k, cfg.topk_groups, cfg.routed_scaling_factor, cfg.norm_topk_prob);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  // Sweep all experts over one band of rows while those activations
  // are hot. A single expert per warp keeps small batches parallel.
  // Larger tiles reuse both operands. The two-launch path leaves the
  // fused selector's counters at zero.
  const bool ergo = cfg.hidden == 8192 && cfg.n_experts == 256 && cfg.top_k == 8;
  const bool hy = cfg.hidden == 3072 && cfg.n_experts == 512 && cfg.top_k == 16 && !counters;
  if ((ergo || hy) && allow_tiled && cfg.router_mode == MoeRouterMode::SigmoidBias && cfg.norm_topk_prob &&
      aligned16(hidden) && aligned16(gate)) {
    const auto launch = [&]<int H, int E, int Rows, int Experts, int Band>() {
      constexpr int warps = 4, blocks = (Band / Rows) * (E / Experts) / warps;
      const dim3 grid(blocks, (tokens + Band - 1) / Band);
      grouped_router_dots_kernel<kRouterSigmoid, Rows, Experts, warps, Band, H, E>
          <<<grid, 32 * warps, 0, stream>>>(hidden, gate, bias, scores, biased, tokens, H, E);
      DGPP_CUDA_OK(cudaGetLastError());
      router_select_fixed_kernel<E><<<tokens, 32, 0, stream>>>(scores, biased, ids, weights, cfg.routed_scaling_factor);
      DGPP_CUDA_OK(cudaGetLastError());
    };
    if (ergo) {
      if (tokens <= 8) return launch.template operator()<8192, 256, 1, 1, 1>();
      if (tokens <= 20) return launch.template operator()<8192, 256, 4, 1, 4>();
      if (tokens <= 32) return launch.template operator()<8192, 256, 4, 2, 8>();
      if (tokens <= 64) return launch.template operator()<8192, 256, 4, 4, 8>();
      return launch.template operator()<8192, 256, 8, 4, 8>();
    }
    if (tokens >= 2 && tokens <= 4) return launch.template operator()<3072, 512, 4, 1, 4>();
    if (tokens <= 16) return launch.template operator()<3072, 512, 2, 1, 16>();
    return launch.template operator()<3072, 512, 4, 4, 8>();
  }
  if (native_prefill && allow_tiled && !counters && cfg.router_mode == MoeRouterMode::SqrtSoftplusBias &&
      cfg.hidden == 5120 && cfg.n_experts == 384 && cfg.top_k == 6 && aligned16(hidden) && aligned16(gate)) {
    flash_prefill_router_dots_kernel<<<dim3(12, (tokens + 15) / 16), 512, 0, stream>>>(
        hidden, gate, bias, scores, biased, tokens);
    DGPP_CUDA_OK(cudaGetLastError());
    const size_t sel_smem = 2 * static_cast<size_t>(cfg.n_experts) * sizeof(float);
    moe_router_select_kernel<kRouterSqrtSoftplus><<<tokens, kRouterSelectThreads, sel_smem, stream>>>(
        scores, biased, ids, weights, tokens, cfg.n_experts, cfg.top_k,
        cfg.routed_scaling_factor, cfg.norm_topk_prob ? 1 : 0);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  if (softmax)
    launch_router_mode<kRouterSoftmax>(hidden, gate, bias, ids, weights, scores, biased,
                                       cfg, tokens, stream, counters, allow_tiled);
  else if (cfg.router_mode == MoeRouterMode::SqrtSoftplusBias)
    launch_router_mode<kRouterSqrtSoftplus>(hidden, gate, bias, ids, weights, scores, biased,
                                            cfg, tokens, stream, counters, allow_tiled);
  else
    launch_router_mode<kRouterSigmoid>(hidden, gate, bias, ids, weights, scores, biased,
                                       cfg, tokens, stream, counters, allow_tiled);
}

namespace {
__global__ void image_routes(const uint8_t* mask, const float* bias, const float* scores, float* biased,
                             int32_t* ids, float* weights, int experts, int top_k, float scale, int norm) {
  dgpp_pdl_wait();
  const int t = blockIdx.x;
  if (!mask[t]) return;
  extern __shared__ float data[];
  for (int e = threadIdx.x; e < experts; e += 32) {
    const int i = t * experts + e;
    data[e] = scores[i];
    data[experts + e] = biased[i] = scores[i] + bias[e];
  }
  router_select_warp<kRouterSqrtSoftplus>(scores, biased, ids, weights, t, experts, top_k, scale, norm,
                                          data, data + experts, threadIdx.x, true);
}
}  // namespace

void launch_moe_image_routes(const uint8_t* mask, const float* bias, const float* scores, float* biased,
                             int32_t* ids, float* weights, const MoeConfig& cfg, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!mask || !bias || !scores || !biased || !ids || !weights || cfg.router_mode == MoeRouterMode::SoftmaxTopk)
    throw std::invalid_argument("invalid image router inputs");
  image_routes<<<rows, 32, 2 * cfg.n_experts * sizeof(float), stream>>>(
      mask, bias, scores, biased, ids, weights, cfg.n_experts, cfg.top_k, cfg.routed_scaling_factor, cfg.norm_topk_prob);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
// Hash routing (DeepSeek-V4-Flash's first layers, 2026-10-01; the reference
// `Gate` with `hash`): a token's experts are tid2eid[token] (top_k ids,
// ascending) instead of the top-k of its scores; the weights are the
// scores at those ids normalized and scaled exactly as the select does
// (the sum in ascending-id order, + 1e-20, a division per element).
__global__ void moe_hash_routes_kernel(const int64_t* __restrict__ tokens,
                                       const int32_t* __restrict__ tid2eid,
                                       const float* __restrict__ scores,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ weights, int n_tokens,
                                       int vocab, int n_experts, int top_k,
                                       float routed_scaling_factor, int norm_topk) {
  dgpp_pdl_wait();
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_tokens) return;
  int64_t tok = tokens[t];
  if (tok < 0 || tok >= vocab) tok = 0;  // a padding row: any table row (its output is never read)
  const int32_t* row = tid2eid + tok * top_k;
  float wsel[16];
  float denom = 0.f;
  for (int i = 0; i < top_k; ++i) {
    wsel[i] = scores[static_cast<size_t>(t) * n_experts + row[i]];
    denom = __fadd_rn(denom, wsel[i]);
  }
  denom = __fadd_rn(denom, 1e-20f);
  for (int i = 0; i < top_k; ++i) {
    ids[static_cast<size_t>(t) * top_k + i] = row[i];
    weights[static_cast<size_t>(t) * top_k + i] =
        norm_topk ? __fdiv_rn(wsel[i], denom) * routed_scaling_factor
                  : wsel[i] * routed_scaling_factor;
  }
}
}  // namespace

void launch_moe_hash_routes(const int64_t* tokens, const int32_t* tid2eid,
                            const float* scores, int32_t* ids, float* weights,
                            const MoeConfig& cfg, int vocab, int n_tokens,
                            cudaStream_t stream) {
  if (n_tokens <= 0) return;
  if (!tokens || !tid2eid || !scores || !ids || !weights || vocab <= 0)
    throw std::invalid_argument("moe_hash_routes: null pointer");
  if (cfg.router_mode == MoeRouterMode::SoftmaxTopk)
    throw std::invalid_argument("moe_hash_routes: the softmax router leaves logits, not scores");
  moe_hash_routes_kernel<<<static_cast<unsigned>((n_tokens + 63) / 64), 64, 0, stream>>>(
      tokens, tid2eid, scores, ids, weights, n_tokens, vocab, cfg.n_experts, cfg.top_k,
      cfg.routed_scaling_factor, cfg.norm_topk_prob ? 1 : 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_swiglu_clamp(const uint16_t* gate, const uint16_t* up,
                             uint16_t* out, int64_t n, float limit,
                             cudaStream_t stream) {
  if (n <= 0) return;
  if (!gate || !up || !out)
    throw std::invalid_argument("moe_swiglu: null pointer");
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_swiglu_clamp_kernel<<<static_cast<int>(blocks), kElemThreads, 0,
                            stream>>>(gate, up, out, n, limit);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_gather_rows(const uint16_t* src, const int32_t* rows,
                            uint16_t* dst, int n_rows, int hidden,
                            cudaStream_t stream) {
  if (n_rows <= 0) return;
  if (!src || !rows || !dst)
    throw std::invalid_argument("moe_gather: null pointer");
  const int64_t n = static_cast<int64_t>(n_rows) * hidden;
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_gather_rows_kernel<<<static_cast<int>(blocks), kElemThreads, 0,
                           stream>>>(src, rows, dst, n, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {


// The prefill's grouped GEMV: see moe_launch.hpp. Every
// thread reaches every __syncthreads — the per-warp row bound is checked
// around block_rows instead of inside it (block_rows' own early return
// would strand a warp before the next group's barrier).
template <typename OutT>
__global__ void moe_grouped_gemv_kernel(const uint16_t* __restrict__ act,
                                        size_t act_stride,
                                        const MoeSegment* __restrict__ segs,
                                        const MoeExpertView* __restrict__ views,
                                        int which, OutT* __restrict__ out,
                                        size_t out_stride, int n, int k,
                                        int rows_per_block) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const MoeSegment seg = segs[blockIdx.y];
  // A launch may split its segments across blocks along z, rows_per_block
  // rows each (the weight slab re-read from L2 by every block) — the
  // shared expert's segment is every token, and one block walking 64
  // groups serially was that launch's latency floor. Routed launches keep
  // z = 1: their segments are short and uneven, and a z extent sized to
  // the longest one launches blocks that only exit (measured: +40 % on the
  // down launch at 256 tokens).
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int n0 = blockIdx.x * fp8_gemv::kWarps;
  const bool warp_live = n0 + static_cast<int>(threadIdx.x / 32) < n;
  for (int g = z0; g < z1; g += gemv::kMaxRows) {
    const int rows = min(gemv::kMaxRows, z1 - g);
    const uint16_t* x = act + static_cast<size_t>(seg.row0 + g) * act_stride;
    OutT* o = out + static_cast<size_t>(seg.row0 + g) * out_stride;
    if (g > z0) __syncthreads();  // the previous group is done reading sx
    switch (rows) {
      case 4:
        fp8_gemv::stage_activations<4>(x, act_stride, k, sx);
        __syncthreads();
        if (warp_live)
          fp8_gemv::block_rows<4, OutT>(v.payload, v.scales, sx, n0, n, k, o,
                                        out_stride, v.scale_shift_rows, v.scale_shift_cols);
        break;
      case 3:
        fp8_gemv::stage_activations<3>(x, act_stride, k, sx);
        __syncthreads();
        if (warp_live)
          fp8_gemv::block_rows<3, OutT>(v.payload, v.scales, sx, n0, n, k, o,
                                        out_stride, v.scale_shift_rows, v.scale_shift_cols);
        break;
      case 2:
        fp8_gemv::stage_activations<2>(x, act_stride, k, sx);
        __syncthreads();
        if (warp_live)
          fp8_gemv::block_rows<2, OutT>(v.payload, v.scales, sx, n0, n, k, o,
                                        out_stride, v.scale_shift_rows, v.scale_shift_cols);
        break;
      default:
        fp8_gemv::stage_activations<1>(x, act_stride, k, sx);
        __syncthreads();
        if (warp_live)
          fp8_gemv::block_rows<1, OutT>(v.payload, v.scales, sx, n0, n, k, o,
                                        out_stride, v.scale_shift_rows, v.scale_shift_cols);
        break;
    }
  }
}

template <typename OutT>
void launch_moe_grouped_gemv(const uint16_t* act, size_t act_stride,
                             const MoeSegment* segs, int n_segs, int max_rows,
                             int rows_per_block, const MoeExpertView* views,
                             int which, OutT* out, size_t out_stride, int n,
                             int k, cudaStream_t stream) {
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped gemv: null pointer");
  if (k <= 0 || (k % fp8_gemv::kChunkBytes) != 0)
    throw std::invalid_argument("moe grouped gemv: k must be a positive multiple of 16");
  if (!gemv::smem_fits(gemv::kMaxRows, k))
    throw std::invalid_argument("moe grouped gemv: k exceeds the smem budget");
  if (max_rows <= 0)
    throw std::invalid_argument("moe grouped gemv: max_rows must be positive");
  // No split: one z block per segment walking every row (the segments'
  // lengths need not be known on the host — device segmentation).
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) /
                                                     rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  const dim3 grid((n + fp8_gemv::kWarps - 1) / fp8_gemv::kWarps,
                  static_cast<unsigned>(n_segs), z_ext);
  moe_grouped_gemv_kernel<OutT>
      <<<grid, fp8_gemv::kThreads, gemv::smem_bytes(gemv::kMaxRows, k), stream>>>(
          act, act_stride, segs, views, which, out, out_stride, n, k,
          rows_per_block);
  DGPP_CUDA_OK(cudaGetLastError());
}

// ---- the prefill's grouped tensor-core GEMM -----------------
// One block per (64-column n-tile, segment): the block walks its segment in
// 128-row m-tiles (eight warps, sixteen rows each), and for every 64-deep
// k-stage stages the activation tile (bf16, 16-byte loads) and the weight
// tile (fp8 decoded, scaled and rounded to bf16 exactly as the dequant
// bridge does — the tile kernel's values, bit for bit) in shared memory,
// then runs mma.sync m16n8k16 bf16 with fp32 accumulation in ascending k16
// order — the same instruction sequence per output element as
// scale_gemm_kernel, so the outputs are bitwise that kernel's whatever the
// segment or tile geometry (glm_moe_test pins it). Against the grouped
// GEMV it replaces on the prefill path: that core re-reads and re-decodes
// the expert's weights once per four rows, so a 57-row segment paid for
// the weights fifteen times; here a segment up to 128 rows pays once.
namespace mma_tile {
constexpr int BM = 128;              // eight warps x m16
constexpr int BN = 64;               // eight n8 fragments per warp
constexpr int BK = 64;               // one scale column per stage (BK | 128)
constexpr int BK_PAD = BK + 8;       // u16 pad: 144-byte rows, conflict-free
constexpr int kThreads = 256;
static_assert(128 % BN == 0 && 128 % BK == 0, "one scale per stage");
static_assert(BK_PAD * 2 % 16 == 0, "16-byte aligned smem rows");
}  // namespace mma_tile

// `act_rows` (nullable): the activation row for segment row i is
// act_rows[i] (the gather folded into the tile load — the same values the
// gathered buffer would hold). `segs == nullptr` is the DENSE form: one
// segment `dense_seg` against `dense_view`, no tables in memory (the scale
// GEMM's large-m route).
template <typename OutT>
__global__ __launch_bounds__(mma_tile::kThreads) void moe_grouped_mma_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int rows_per_block, MoeSegment dense_seg, MoeExpertView dense_view) {
  dgpp_pdl_wait();
  using namespace mma_tile;
  __shared__ __align__(16) uint16_t sA[BM][BK_PAD];
  __shared__ __align__(16) uint16_t sB[BN][BK_PAD];
  const MoeSegment seg = segs != nullptr ? segs[blockIdx.y] : dense_seg;
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v =
      segs != nullptr ? views[seg.expert * 3 + which] : dense_view;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const int scale_cols = (k + 127) / 128;
  const int scale_row = n0 / 128;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int r = lane / 4;
  const int cc = (lane % 4) * 2;
  // The weight tile's load geometry: thread t decodes 16 consecutive k of
  // n-row t/4 (64 rows x 4 quads = 256 threads, one 16-byte load each).
  const int b_row = static_cast<int>(threadIdx.x) / 4;
  const int b_kq = (static_cast<int>(threadIdx.x) % 4) * 16;

  for (int m0 = z0; m0 < z1; m0 += BM) {
    const int m_rows = min(BM, z1 - m0);
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int k0 = 0; k0 < k; k0 += BK) {
      const float s = v.scales[static_cast<size_t>(scale_row) * scale_cols + (k0 / 128)];
      // Weight tile: decode + scale + one BF16 round, zero outside [n, k).
      {
  dgpp_pdl_wait();
        const int gn = n0 + b_row, gk = k0 + b_kq;
        uint32_t packed[8];
        if (gn < n && gk + 16 <= k) {
          const uint4 raw = *reinterpret_cast<const uint4*>(
              v.payload + static_cast<size_t>(gn) * k + gk);
          const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const uint32_t w2 = (words[i / 2] >> ((i % 2) * 16)) & 0xffffu;
            const uint16_t lo = float_to_bf16_bits(
                fp8_e4m3_bits_to_float(static_cast<uint8_t>(w2 & 0xffu)) * s);
            const uint16_t hi = float_to_bf16_bits(
                fp8_e4m3_bits_to_float(static_cast<uint8_t>(w2 >> 8)) * s);
            packed[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            uint16_t e[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int gkk = gk + 2 * i + h;
              e[h] = (gn < n && gkk < k)
                         ? float_to_bf16_bits(
                               fp8_e4m3_bits_to_float(
                                   v.payload[static_cast<size_t>(gn) * k + gkk]) * s)
                         : static_cast<uint16_t>(0);
            }
            packed[i] = static_cast<uint32_t>(e[0]) | (static_cast<uint32_t>(e[1]) << 16);
          }
        }
        uint4* dst = reinterpret_cast<uint4*>(&sB[b_row][b_kq]);
        dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
      }
      // Activation tile: rows of this m-tile, zero-filled past the segment
      // and past k (16-byte loads when the rows are 16-byte aligned).
      for (int i = static_cast<int>(threadIdx.x); i < BM * (BK / 8); i += kThreads) {
        const int mm = i / (BK / 8), kq = (i % (BK / 8)) * 8;
        const int gk = k0 + kq;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (mm < m_rows) {
          const int srow = seg.row0 + m0 + mm;
          const uint16_t* row =
              act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) *
                        act_stride;
          if (act_vec != 0 && gk + 8 <= k) {
            val = *reinterpret_cast<const uint4*>(row + gk);
          } else {
            uint16_t e[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) e[h] = gk + h < k ? row[gk + h] : 0;
            val = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                             e[4] | (e[5] << 16), e[6] | (e[7] << 16));
          }
        }
        *reinterpret_cast<uint4*>(&sA[mm][kq]) = val;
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
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
      __syncthreads();  // tile reads done before the next stage overwrites
    }

    // Epilogue: per warp a [16 x 64] slice; the thread holds rows r, r+8
    // and columns cc, cc+1 of each n8 fragment.
    const int row_lo = warp * 16 + r;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int gn = n0 + j * 8 + cc;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gn + col_off < n)
          fp8_gemv::store_dot(
              out + static_cast<size_t>(seg.row0 + m0 + mm) * out_stride + gn + col_off,
              val);
      };
      st(0, 0, acc[j][0]);
      st(0, 1, acc[j][1]);
      st(8, 0, acc[j][2]);
      st(8, 1, acc[j][3]);
    }
  }
}

bool g_fp8_ldm_enabled = true;  // moe_set_fp8_ldm(): the bench's A/B against the reference
constexpr int kFp8LdmBK = 32;   // fp8_ldm::BK (defined below; static_assert'ed there)
template <typename OutT>
void launch_moe_grouped_mma_fp8_ldm(const uint16_t* act, size_t act_stride,
                                    const int32_t* act_rows, const MoeSegment* segs,
                                    int n_segs, int max_rows, const MoeExpertView* views,
                                    int which, OutT* out, size_t out_stride, int n, int k,
                                    cudaStream_t stream);

template <typename OutT>
void launch_moe_grouped_mma(const uint16_t* act, size_t act_stride,
                            const int32_t* act_rows,
                            const MoeSegment* segs, int n_segs, int max_rows,
                            int rows_per_block, const MoeExpertView* views,
                            int which, OutT* out, size_t out_stride, int n,
                            int k, cudaStream_t stream) {
  using namespace mma_tile;
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped mma: null pointer");
  if (k <= 0 || (k % 16) != 0)
    throw std::invalid_argument("moe grouped mma: k must be a positive multiple of 16");
  if (max_rows <= 0)
    throw std::invalid_argument("moe grouped mma: max_rows must be positive");
  if (rows_per_block > 0 && (rows_per_block % BM) != 0)
    throw std::invalid_argument("moe grouped mma: rows_per_block must be a multiple of 128");
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) /
                                                     rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  // The ldmatrix fp8 kernel (2026-09-08 evening) for every k that is a
  // multiple of 32 (the production 4096 and 512; its stages and 16-byte
  // code copies need it), bitwise the reference tile kernel, which keeps
  // the other widths (and stays the dense form and the pin).
  if ((k % kFp8LdmBK) == 0 && g_fp8_ldm_enabled) {
    launch_moe_grouped_mma_fp8_ldm<OutT>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                         views, which, out, out_stride, n, k, stream);
    return;
  }
  // 16-byte activation loads need 16-byte rows: the base and the stride.
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  const dim3 grid((n + BN - 1) / BN, static_cast<unsigned>(n_segs), z_ext);
  moe_grouped_mma_kernel<OutT><<<grid, kThreads, 0, stream>>>(
      act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n,
      k, rows_per_block, MoeSegment{}, MoeExpertView{});
  DGPP_CUDA_OK(cudaGetLastError());
}

inline size_t out_stride_of(int n) { return static_cast<size_t>(n); }

// The dense form: out[m, n] = act[m, k] x W[n, k]^T on the same kernel, one
// m-tile per z block (bitwise the tile kernel, like the grouped form).
template <typename OutT>
void launch_dense_mma(const uint16_t* act, size_t act_stride,
                      const uint8_t* payload, const float* scales, OutT* out,
                      int m, int n, int k, cudaStream_t stream,
                      size_t out_stride = 0) {
  using namespace mma_tile;
  if (m <= 0 || n <= 0) return;
  if (!act || !payload || !scales || !out)
    throw std::invalid_argument("dense mma: null pointer");
  if (k <= 0 || (k % 16) != 0)
    throw std::invalid_argument("dense mma: k must be a positive multiple of 16");
  if (out_stride == 0) out_stride = out_stride_of(n);
  if (out_stride < static_cast<size_t>(n))
    throw std::invalid_argument("dense mma: output row stride narrower than n");
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  const dim3 grid((n + BN - 1) / BN, 1u, static_cast<unsigned>((m + BM - 1) / BM));
  moe_grouped_mma_kernel<OutT><<<grid, kThreads, 0, stream>>>(
      act, act_stride, act_vec, nullptr, nullptr, nullptr, 0, out, out_stride,
      n, k, BM, MoeSegment{0, m, 0}, MoeExpertView{payload, scales});
  DGPP_CUDA_OK(cudaGetLastError());
}

constexpr int kAccumMaxTopK = 16;
constexpr int kSegmentMaxExperts = 1024;

// Device segmentation in three launches (2026-09-05; the single-block form
// before it had one thread per expert walking every id: 0.84 ms per layer
// at 2048 tokens). (1) counts: one block per expert, a strided count and a
// block reduction, into segs[e].rows; (2) scan: one block, the exclusive
// prefix into segs[e].row0, the shared segment and its identity rows;
// (3) place: one block per expert walks the ids in blockDim-sized chunks
// with a block exclusive scan over the match flags, so its expert's
// (token, slot) pairs land in (token, slot) order — exactly the host
// path's stable placement, exactly the single-block kernel's output.
constexpr int kSegmentThreads = 256;

__device__ __forceinline__ int block_exclusive_scan_int(int v, int* s_warp,
                                                        int* total) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += y;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = lane < (kSegmentThreads / 32) ? s_warp[lane] : 0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, w, off);
      if (lane >= off) w += y;
    }
    if (lane < (kSegmentThreads / 32)) s_warp[lane] = w;  // inclusive per warp
  }
  __syncthreads();
  const int warp_base = warp == 0 ? 0 : s_warp[warp - 1];
  *total = s_warp[kSegmentThreads / 32 - 1];
  const int excl = x - v + warp_base;
  __syncthreads();  // s_warp reusable by the next call
  return excl;
}

// `positions` (nullable, one per token): a token with a negative position is
// padding. It is in no expert's row list.
__device__ __forceinline__ bool segment_live(const int64_t* __restrict__ positions, int i, int K) {
  return positions == nullptr || positions[i / K] >= 0;
}

__global__ void moe_segment_count_kernel(const int32_t* __restrict__ ids, int tk, int K,
                                         const int64_t* __restrict__ positions,
                                         MoeSegment* __restrict__ segs) {
  dgpp_pdl_wait();
  __shared__ int s_warp[kSegmentThreads / 32];
  const int e = blockIdx.x;
  int c = 0;
  for (int i = threadIdx.x; i < tk; i += kSegmentThreads) c += ids[i] == e && segment_live(positions, i, K);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xffffffffu, c, off);
  if (threadIdx.x % 32 == 0) s_warp[threadIdx.x / 32] = c;
  __syncthreads();
  if (threadIdx.x == 0) {
    int total = 0;
    for (int w = 0; w < kSegmentThreads / 32; ++w) total += s_warp[w];
    segs[e] = MoeSegment{0, total, e};
  }
}

__global__ void moe_segment_scan_kernel(int tokens, int K, int E,
                                        const int64_t* __restrict__ positions,
                                        int32_t* __restrict__ rows,
                                        int32_t* __restrict__ slot_row,
                                        MoeSegment* __restrict__ segs, bool compact_shared) {
  dgpp_pdl_wait();
  __shared__ int s_listed;
  const int tk = tokens * K;
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int e = 0; e < E; ++e) {
      segs[e].row0 = acc;
      acc += segs[e].rows;
    }
    segs[E] = MoeSegment{tk, compact_shared && positions ? acc / K : tokens, E};
    s_listed = acc;
  }
  if (!positions || !compact_shared)
    for (int t = threadIdx.x; t < tokens; t += blockDim.x) rows[tk + t] = t;
  if (!positions) return;

  // Keep a distinct scratch row behind the live expert lists for every
  // skipped slot. Shared rows optionally use the same stable partition.
  __syncthreads();
  __shared__ int warp_counts[kSegmentThreads / 32];
  int prior_padding = 0;
  for (int base = 0; base < tokens; base += kSegmentThreads) {
    const int t = base + threadIdx.x;
    const bool pad = t < tokens && positions[t] < 0;
    int count;
    const int before = prior_padding + block_exclusive_scan_int(pad, warp_counts, &count);
    prior_padding += count;
    if (t >= tokens) continue;
    if (compact_shared) {
      const int shared_row = pad ? s_listed / K + before : t - before;
      rows[tk + shared_row] = t;
    }
    if (pad) {
      for (int j = 0; j < K; ++j) {
        const int row = s_listed + before * K + j;
        slot_row[t * K + j] = row;
        rows[row] = t;
      }
    }
  }
}

__global__ void moe_segment_place_kernel(const int32_t* __restrict__ ids, int tk,
                                         int K, const int64_t* __restrict__ positions,
                                         int32_t* __restrict__ rows,
                                         int32_t* __restrict__ slot_row,
                                         const MoeSegment* __restrict__ segs) {
  dgpp_pdl_wait();
  __shared__ int s_warp[kSegmentThreads / 32];
  const int e = blockIdx.x;
  const MoeSegment seg = segs[e];
  if (seg.rows == 0) return;
  int running = seg.row0;
  for (int base = 0; base < tk; base += kSegmentThreads) {
    const int i = base + threadIdx.x;
    const int flag = (i < tk && ids[i] == e && segment_live(positions, i, K)) ? 1 : 0;
    int total = 0;
    const int excl = block_exclusive_scan_int(flag, s_warp, &total);
    if (flag) {
      const int pos = running + excl;
      rows[pos] = i / K;
      slot_row[i] = pos;
    }
    running += total;
  }
}

// The down rows' element: fp32, or bf16 (the W4A4 prefill chain's
// DGPP_MOE_W4A4 down output, halving its write and this read; 2026-09-23).
__device__ __forceinline__ float down_value(float v) { return v; }
__device__ __forceinline__ float down_value(uint16_t v) { return bf16_bits_to_float(v); }

template <typename OutT, typename DownT = float>
__global__ void moe_accum_ordered_kernel(OutT* __restrict__ out,
                                         const DownT* __restrict__ down,
                                         size_t down_stride,
                                         const int32_t* __restrict__ slot_row,
                                         const int32_t* __restrict__ slot_ids,
                                         const float* __restrict__ slot_w,
                                         int shared_row0, int tokens, int K,
                                         int hidden, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
  if (i >= static_cast<int64_t>(tokens) * hidden) return;
  const int t = static_cast<int>(i / hidden);
  if (positions && positions[t] < 0) {
    out[i] = 0;
    return;
  }
  const int h = static_cast<int>(i - static_cast<int64_t>(t) * hidden);
  // Ascending expert id: the chain's order (an insertion sort of K <= 16).
  int order[kAccumMaxTopK];
  for (int j = 0; j < K; ++j) order[j] = j;
  for (int j = 1; j < K; ++j) {
    const int cur = order[j];
    const int key = slot_ids[t * K + cur];
    int p = j - 1;
    while (p >= 0 && slot_ids[t * K + order[p]] > key) {
      order[p + 1] = order[p];
      --p;
    }
    order[p + 1] = cur;
  }
  float acc = 0.f;
  for (int j = 0; j < K; ++j) {
    const int s = t * K + order[j];
    acc = __fmaf_rn(slot_w[s],
                    down_value(down[static_cast<size_t>(slot_row[s]) * down_stride + h]), acc);
  }
  // shared_row0 < 0: no shared expert in this chain (the Qwen MoE adds its
  // BF16 shared branch after the routed sum, with its own weight).
  if (shared_row0 >= 0)
    acc = __fmaf_rn(1.0f,
                    down_value(down[static_cast<size_t>(shared_row0 + t) * down_stride + h]), acc);
  if constexpr (std::is_same<OutT, float>::value)
    out[i] = acc;
  else
    out[i] = float_to_bf16_bits(acc);
}

}  // namespace

void launch_moe_grouped_mma_bf16(const uint16_t* act, size_t act_stride,
                                 const MoeSegment* segs, int n_segs, int max_rows,
                                 int rows_per_block, const MoeExpertView* views,
                                 int which, uint16_t* out, size_t out_stride, int n,
                                 int k, cudaStream_t stream, const int32_t* act_rows) {
  launch_moe_grouped_mma<uint16_t>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                   rows_per_block, views, which, out, out_stride,
                                   n, k, stream);
}

void launch_moe_grouped_mma_f32(const uint16_t* act, size_t act_stride,
                                const MoeSegment* segs, int n_segs, int max_rows,
                                int rows_per_block, const MoeExpertView* views,
                                int which, float* out, size_t out_stride, int n,
                                int k, cudaStream_t stream, const int32_t* act_rows) {
  launch_moe_grouped_mma<float>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                rows_per_block, views, which, out, out_stride, n,
                                k, stream);
}

void launch_dense_mma_bf16(const uint16_t* act, size_t act_stride,
                           const uint8_t* payload, const float* scales,
                           uint16_t* out, int m, int n, int k, cudaStream_t stream,
                           size_t out_stride) {
  launch_dense_mma<uint16_t>(act, act_stride, payload, scales, out, m, n, k, stream,
                             out_stride);
}

void launch_dense_mma_f32(const uint16_t* act, size_t act_stride,
                          const uint8_t* payload, const float* scales, float* out,
                          int m, int n, int k, cudaStream_t stream,
                          size_t out_stride) {
  launch_dense_mma<float>(act, act_stride, payload, scales, out, m, n, k, stream,
                          out_stride);
}

void launch_moe_grouped_gemv_bf16(const uint16_t* act, size_t act_stride,
                                  const MoeSegment* segs, int n_segs,
                                  int max_rows, int rows_per_block,
                                  const MoeExpertView* views, int which,
                                  uint16_t* out, size_t out_stride, int n, int k,
                                  cudaStream_t stream) {
  launch_moe_grouped_gemv<uint16_t>(act, act_stride, segs, n_segs, max_rows,
                                    rows_per_block, views, which, out, out_stride,
                                    n, k, stream);
}

void launch_moe_grouped_gemv_f32(const uint16_t* act, size_t act_stride,
                                 const MoeSegment* segs, int n_segs, int max_rows,
                                 int rows_per_block, const MoeExpertView* views,
                                 int which, float* out, size_t out_stride, int n,
                                 int k, cudaStream_t stream) {
  launch_moe_grouped_gemv<float>(act, act_stride, segs, n_segs, max_rows,
                                 rows_per_block, views, which, out, out_stride, n,
                                 k, stream);
}

namespace {
__global__ void compact_segments_kernel(const MoeSegment* input, MoeSegment* output, int experts,
                                        int capacity) {
  dgpp_pdl_wait();
  __shared__ int counts[32];
  const int e = threadIdx.x, lane = e % 32, warp = e / 32;
  const bool live = e < experts && input[e].rows > 0;
  const unsigned mask = __ballot_sync(~0u, live);
  if (lane == 0) counts[warp] = __popc(mask);
  __syncthreads();
  int before = 0, total = 0;
  for (int w = 0; w < blockDim.x / 32; ++w) {
    if (w < warp) before += counts[w];
    total += counts[w];
  }
  const int at = before + __popc(mask & ((1u << lane) - 1));
  if (live && at < capacity) output[at] = input[e];
  if (e >= total && e < capacity) output[e] = MoeSegment{};
}

// The compact tile list (moe_launch.hpp): one block scans the
// segments' tile counts and writes every segment's tiles at its offset.
template <class Tile>
__global__ void moe_tile_list_kernel(const MoeSegment* __restrict__ segs, int n_segs,
                                     int tile_rows, Tile* __restrict__ tiles,
                                     int32_t* __restrict__ count, int capacity) {
  dgpp_pdl_wait();
  __shared__ int s_warp[kSegmentThreads / 32];
  int running = 0;
  for (int base = 0; base < n_segs; base += kSegmentThreads) {
    const int e = base + threadIdx.x;
    const int rows = e < n_segs ? segs[e].rows : 0;
    const int mine = (rows + tile_rows - 1) / tile_rows;
    int total = 0;
    const int excl = block_exclusive_scan_int(mine, s_warp, &total);
    for (int j = 0; j < mine; ++j) {
      const int offset = j * tile_rows;
      if constexpr (std::is_same_v<Tile, MoeSegment>) {
        tiles[running + excl + j] = {segs[e].row0 + offset, min(rows - offset, tile_rows), segs[e].expert};
      } else {
        tiles[running + excl + j] = {e, offset};
      }
    }
    running += total;
  }
  if constexpr (std::is_same_v<Tile, MoeSegment>) {
    for (int i = running + threadIdx.x; i < capacity; i += kSegmentThreads) tiles[i] = {};
  } else if (threadIdx.x == 0) {
    *count = running;
  }
}
}  // namespace

void launch_moe_tile_list(const MoeSegment* segs, int n_segs, int tile_rows,
                          MoeTile* tiles, int32_t* count, cudaStream_t stream) {
  if (!segs || !tiles || !count) throw std::invalid_argument("moe tile list: null pointer");
  if (n_segs < 1 || n_segs > 65535 || tile_rows < 1)
    throw std::invalid_argument("moe tile list: n_segs or tile_rows out of range");
  moe_tile_list_kernel<<<1, kSegmentThreads, 0, stream>>>(segs, n_segs, tile_rows, tiles, count, 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

void tile_moe_segments(const MoeSegment* input, int n_segs, int tile_rows, MoeSegment* output,
                       int capacity, cudaStream_t stream) {
  if (!input || !output || n_segs < 1 || n_segs > 65535 || tile_rows < 1 || capacity < 1)
    throw std::invalid_argument("moe tiled segments: invalid table or dimensions");
  moe_tile_list_kernel<<<1, kSegmentThreads, 0, stream>>>(input, n_segs, tile_rows, output, nullptr, capacity);
  DGPP_CUDA_OK(cudaGetLastError());
}

void compact_moe_segments(const MoeSegment* input, MoeSegment* output, int experts,
                          int capacity, cudaStream_t stream) {
  if (!input || !output || input == output || experts < 1 || experts > 1024 || capacity < 1 ||
      capacity > experts)
    throw std::invalid_argument("MoE segment compaction geometry");
  compact_segments_kernel<<<1, (experts + 31) / 32 * 32, 0, stream>>>(input, output, experts,
                                                                      capacity);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_segment(const int32_t* ids, int tokens, int top_k,
                        int n_experts, int32_t* rows, int32_t* slot_row,
                        MoeSegment* segs, cudaStream_t stream, const int64_t* positions, bool compact_shared) {
  if (tokens <= 0) return;
  if (!ids || !rows || !slot_row || !segs)
    throw std::invalid_argument("moe segment: null pointer");
  if (top_k < 1 || top_k > kAccumMaxTopK || n_experts < 1 ||
      n_experts > kSegmentMaxExperts)
    throw std::invalid_argument("moe segment: top_k or n_experts out of range");
  const int tk = tokens * top_k;
  moe_segment_count_kernel<<<n_experts, kSegmentThreads, 0, stream>>>(ids, tk, top_k, positions, segs);
  DGPP_CUDA_OK(cudaGetLastError());
  moe_segment_scan_kernel<<<1, 256, 0, stream>>>(tokens, top_k, n_experts, positions, rows, slot_row, segs, compact_shared);
  DGPP_CUDA_OK(cudaGetLastError());
  moe_segment_place_kernel<<<n_experts, kSegmentThreads, 0, stream>>>(
      ids, tk, top_k, positions, rows, slot_row, segs);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {

// Rank the slots once per tile and share their addresses and weights
// across the columns. Equal expert IDs retain their input order. A
// separate shared branch (Qwen) is added later by the caller.
template <int K, class OutT, class DownT, bool AddShared = false>
__global__ void accum_ordered_vec_kernel(OutT* __restrict__ out, const DownT* __restrict__ down,
                                          size_t stride, const int32_t* __restrict__ slot_row,
                                          const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                          int shared_row0, int hidden, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  constexpr int width = 16 / sizeof(DownT);
  struct alignas(16) Input { DownT value[width]; };
  struct alignas(sizeof(OutT) * width < 16 ? 8 : 16) Output { OutT value[width]; };
  const int token = blockIdx.y;
  const int h = (blockIdx.x * blockDim.x + threadIdx.x) * width;
  auto* dst = reinterpret_cast<Output*>(out + static_cast<size_t>(token) * hidden);
  if (positions && positions[token] < 0) {
    if constexpr (!AddShared) {
      if (h < hidden) dst[h / width] = Output{};
    }
    return;
  }
  __shared__ int row[K];
  __shared__ float w[K];
  if (threadIdx.x < K) {
    const int j = threadIdx.x, slot = token * K + j, key = ids[slot];
    int rank = 0;
#pragma unroll
    for (int b = 0; b < K; ++b) {
      const int other = ids[token * K + b];
      rank += other < key || (other == key && b < j);
    }
    row[rank] = slot_row[slot];
    w[rank] = weights[slot];
  }
  __syncthreads();
  if (h >= hidden) return;
  Output base;
  if constexpr (AddShared) base = dst[h / width];
  Input values[K + 1];
#pragma unroll
  for (int j = 0; j < K; ++j)
    values[j] = *reinterpret_cast<const Input*>(down + static_cast<size_t>(row[j]) * stride + h);
  if (shared_row0 >= 0)
    values[K] = *reinterpret_cast<const Input*>(down + static_cast<size_t>(shared_row0 + token) * stride + h);
  Output result;
#pragma unroll
  for (int i = 0; i < width; ++i) {
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < K; ++j) acc = __fmaf_rn(w[j], down_value(values[j].value[i]), acc);
    if (shared_row0 >= 0) acc = __fmaf_rn(1.f, down_value(values[K].value[i]), acc);
    if constexpr (AddShared) {
      // Ling rounds its routed branch independently before the BF16 add.
      const float routed = bf16_bits_to_float(float_to_bf16_bits(acc));
      result.value[i] = float_to_bf16_bits(bf16_bits_to_float(base.value[i]) + routed);
    } else if constexpr (std::is_same_v<OutT, float>) {
      result.value[i] = acc;
    } else {
      result.value[i] = float_to_bf16_bits(acc);
    }
  }
  dst[h / width] = result;
}

template <class OutT, class DownT = float>
void launch_accum_ordered_t(OutT* out, const DownT* down, size_t down_stride,
                            const int32_t* slot_row, const int32_t* slot_ids,
                            const float* slot_w, int shared_row0, int tokens,
                            int top_k, int hidden, cudaStream_t stream, const int64_t* positions = nullptr) {
  if (tokens <= 0) return;
  if (!out || !down || !slot_row || !slot_ids || !slot_w)
    throw std::invalid_argument("moe accum ordered: null pointer");
  if (top_k < 1 || top_k > kAccumMaxTopK)
    throw std::invalid_argument("moe accum ordered: top_k outside [1, 16]");
  constexpr int width = 16 / sizeof(DownT);
  if (tokens <= 65535 && down_stride % width == 0 && aligned16(out) && aligned16(down)) {
    const auto launch = [&]<int K>() {
      constexpr int threads = 128, tile = threads * width;
      accum_ordered_vec_kernel<K><<<dim3((hidden + tile - 1) / tile, tokens), threads, 0, stream>>>(
          out, down, down_stride, slot_row, slot_ids, slot_w, shared_row0, hidden, positions);
      DGPP_CUDA_OK(cudaGetLastError());
    };
    if constexpr (std::is_same_v<OutT, uint16_t> && std::is_same_v<DownT, uint16_t>)
      if (top_k == 6 && shared_row0 >= 0 && hidden == 5120) return launch.template operator()<6>();
    if constexpr (std::is_same_v<OutT, uint16_t> && std::is_same_v<DownT, float>)
      if (top_k == 16 && hidden == 1536 && shared_row0 < 0) return launch.template operator()<16>();
    if (top_k == 8 && (hidden == 2048 || hidden == 4096 || hidden == 6144))
      return launch.template operator()<8>();
    if (top_k == 10 && hidden == 2560) return launch.template operator()<10>();
  }
  const int64_t n = static_cast<int64_t>(tokens) * hidden;
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_accum_ordered_kernel<OutT, DownT><<<static_cast<int>(blocks), kElemThreads, 0, stream>>>(
      out, down, down_stride, slot_row, slot_ids, slot_w, shared_row0, tokens,
      top_k, hidden, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

void launch_moe_accum_ordered(uint16_t* out, const float* down,
                              size_t down_stride, const int32_t* slot_row,
                              const int32_t* slot_ids, const float* slot_w,
                              int shared_row0, int tokens, int top_k,
                              int hidden, cudaStream_t stream, const int64_t* positions) {
  launch_accum_ordered_t<uint16_t>(out, down, down_stride, slot_row, slot_ids,
                                   slot_w, shared_row0, tokens, top_k, hidden,
                                   stream, positions);
}

void launch_moe_accum_ordered_f32(float* out, const float* down,
                                  size_t down_stride, const int32_t* slot_row,
                                  const int32_t* slot_ids, const float* slot_w,
                                  int shared_row0, int tokens, int top_k,
                                  int hidden, cudaStream_t stream, const int64_t* positions) {
  launch_accum_ordered_t<float>(out, down, down_stride, slot_row, slot_ids,
                                slot_w, shared_row0, tokens, top_k, hidden,
                                stream, positions);
}

void launch_moe_add_routed8(uint16_t* shared, const void* down, bool bf16_down,
                            const int32_t* slot_row, const int32_t* ids, const float* weights,
                            int tokens, int hidden, cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (tokens > 65535 || hidden <= 0 || hidden % 8 || !shared || !down || !ids || !weights ||
      !slot_row || !aligned16(shared) || !aligned16(down))
    throw std::invalid_argument("moe add routed8: invalid arguments");
  const auto launch = [&]<class T>() {
    constexpr int threads = 128, tile = threads * (16 / sizeof(T));
    accum_ordered_vec_kernel<8, uint16_t, T, true>
        <<<dim3((hidden + tile - 1) / tile, tokens), threads, 0, stream>>>(
            shared, static_cast<const T*>(down), hidden, slot_row, ids, weights, -1, hidden, positions);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (bf16_down) launch.template operator()<uint16_t>();
  else launch.template operator()<float>();
}

void launch_moe_accum_ordered_bf16down(uint16_t* out, const uint16_t* down, size_t down_stride,
                                      const int32_t* slot_row, const int32_t* slot_ids,
                                      const float* slot_w, int tokens, int top_k, int hidden,
                                      cudaStream_t stream, int shared_row0, const int64_t* positions) {
  launch_accum_ordered_t<uint16_t, uint16_t>(out, down, down_stride, slot_row, slot_ids, slot_w, shared_row0,
                                             tokens, top_k, hidden, stream, positions);
}

void launch_moe_accum_ordered_f32_bf16down(float* out, const uint16_t* down, size_t down_stride,
                                           const int32_t* slot_row, const int32_t* slot_ids,
                                           const float* slot_w, int tokens, int top_k, int hidden,
                                           cudaStream_t stream, int shared_row0, const int64_t* positions) {
  launch_accum_ordered_t<float, uint16_t>(out, down, down_stride, slot_row, slot_ids, slot_w, shared_row0, tokens,
                                          top_k, hidden, stream, positions);
}

void launch_moe_accum(float* acc, const float* y, const int32_t* rows,
                      const float* row_weights, int n_rows, int hidden,
                      cudaStream_t stream) {
  if (n_rows <= 0) return;
  if (!acc || !y || !rows || !row_weights)
    throw std::invalid_argument("moe_accum: null pointer");
  const int64_t n = static_cast<int64_t>(n_rows) * hidden;
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_accum_kernel<<<static_cast<int>(blocks), kElemThreads, 0, stream>>>(
      acc, y, rows, row_weights, n, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_round_bf16(uint16_t* out, const float* acc, int64_t n,
                           cudaStream_t stream) {
  if (n <= 0) return;
  if (!out || !acc) throw std::invalid_argument("moe_round: null pointer");
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_round_bf16_kernel<<<static_cast<int>(blocks), kElemThreads, 0, stream>>>(
      out, acc, n);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {

void check_slot_args(const void* x, const int32_t* ids,
                     const MoeExpertView* views, const void* out,
                     int n_routed, int k_routed, int n_shared, int k_shared,
                     const char* who) {
  if (!x || !ids || !views || !out)
    throw std::invalid_argument(std::string(who) + ": null pointer");
  // n_shared == 0 (2026-09-09, the Qwen decode): no shared slot — the
  // kernels' shared-slot blocks find n == 0 and return; the routed slots
  // are untouched. The shared payload checks below are skipped then.
  if (n_routed <= 0 || k_routed <= 0 || n_shared < 0 || k_shared < 0 ||
      (n_shared > 0) != (k_shared > 0))
    throw std::invalid_argument(std::string(who) + ": degenerate dims");
  // The GEMV core's contract (fp8_gemv.cuh): k a multiple of 16 so every
  // 16-byte chunk lies inside one scale block. The routed payloads live in
  // the device table and ride the loader's 256-byte alignment contract;
  // the shared payloads are checked by the callers below.
  if (k_routed % fp8_gemv::kChunkBytes != 0 || !gemv::smem_fits(1, k_routed))
    throw std::invalid_argument(
        std::string(who) + ": k must be a multiple of 16 (16B-aligned "
                           "payloads)");
}

}  // namespace

void launch_moe_pair_order(const int32_t* ids, int32_t* order, int32_t* pairs, int tokens,
                           int routed, int experts, const int64_t* positions, cudaStream_t stream,
                           bool shared_first) {
  if ((routed != 3 && routed != 6 && routed != 8 && routed != 10) || tokens <= 0 || tokens > 1024 / (routed + 1) ||
      !ids || !order || !pairs)
    throw std::invalid_argument("moe_pair_order: invalid shape or missing buffer");
  const int slots = tokens * (routed + 1);
  moe_slot_order_kernel<true><<<1, slots, 3 * slots * sizeof(int32_t), stream>>>(
      ids, order, pairs, slots, routed, experts, shared_first, positions, 0, experts, shared_first, nullptr);
  DGPP_CUDA_OK(cudaGetLastError());
}

void glm_priority_order(const int32_t* ids, int32_t* order, int32_t* runs, int rows,
                        const int64_t* positions, const GlmExpertHints* hints, cudaStream_t stream) {
  const int slots = rows * 9;
  moe_slot_order_kernel<false, true><<<1, slots, 3 * slots * sizeof(int32_t), stream>>>(
      ids, order, runs, slots, 8, 256, 0, positions, 0, 256, 0, hints);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_slot_order(const int32_t* ids, int32_t* order, int slots,
                           int top_k, int n_experts, cudaStream_t stream, bool shared_early,
                           int32_t* runs, const int64_t* positions, int expert_begin, int expert_end,
                           bool include_shared) {
  if (slots <= 0) return;
  if (!ids || !order) throw std::invalid_argument("moe_slot_order: null");
  if (slots > 1024)
    throw std::invalid_argument("moe_slot_order: more slots than one block");
  if (expert_end < 0) expert_end = n_experts;
  moe_slot_order_kernel<><<<1, static_cast<unsigned>(slots),
                          static_cast<size_t>(slots) * sizeof(int32_t) * (runs ? 3 : 1),
                          stream>>>(ids, order, runs, slots, top_k, n_experts, shared_early ? 1 : 0, positions,
                                    expert_begin, expert_end, include_shared ? 1 : 0, nullptr);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_slot_down(const uint16_t* act, size_t act_stride,
                          const int32_t* ids, const int32_t* order,
                          const MoeExpertView* views,
                          int n_routed, int k_routed, int n_shared,
                          int k_shared, const uint8_t* sh_payload,
                          const float* sh_scales, float* out, int out_stride,
                          int slots, int top_k, cudaStream_t stream, int sh_rs, int sh_cs) {
  if (slots <= 0) return;
  check_slot_args(act, ids, views, out, n_routed, k_routed, n_shared, k_shared,
                  "moe_slot_down");
  if (n_shared > 0 &&
      (!sh_payload || !sh_scales || !fp8_gemv::shape_ok(sh_payload, 1, k_shared)))
    throw std::invalid_argument(
        "moe_slot_down: shared payload must be 16B-aligned with k % 16 == 0");
  if (out_stride < n_routed || out_stride < n_shared)
    throw std::invalid_argument("moe_slot_down: out_stride below n");
  const int max_n = n_routed > n_shared ? n_routed : n_shared;
  const int max_k = k_routed > k_shared ? k_routed : k_shared;
  if (n_shared == 0 && k_routed <= kDownNarrowMaxK) {
    const int c = (k_routed + fp8_gemv::kChunkBytes - 1) / fp8_gemv::kChunkBytes;
    const int rows_per_block = fp8_gemv::kWarps * kDownNarrowGroups * (32 / c);
    const dim3 grid((n_routed + rows_per_block - 1) / rows_per_block,
                    static_cast<unsigned>(slots));
    const auto launch = [&]<int Width>() {
      moe_slot_down_narrow_kernel<Width><<<grid, fp8_gemv::kThreads, fp8_gemv::smem_bytes(1, k_routed), stream>>>(
          act, act_stride, ids, order, views, n_routed, k_routed, out, out_stride, slots, top_k);
    };
    if (k_routed == 160) launch.template operator()<160>();
    else if (k_routed == 256) launch.template operator()<256>();
    else launch.template operator()<0>();
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  const int rows_per_block = fp8_gemv::kWarps * kDownRowsPerWarp;
  const dim3 grid((max_n + rows_per_block - 1) / rows_per_block,
                  static_cast<unsigned>(slots));
  const auto launch = [&]<int Width>() {
    moe_slot_down_kernel<Width><<<grid, fp8_gemv::kThreads, fp8_gemv::smem_bytes(1, max_k), stream>>>(
        act, act_stride, ids, order, views, n_routed, k_routed, n_shared, k_shared, sh_payload, sh_scales,
        out, out_stride, slots, top_k, sh_rs, sh_cs);
  };
  if (!n_shared && k_routed == 320) launch.template operator()<320>();
  else if (!n_shared && k_routed == 512) launch.template operator()<512>();
  else launch.template operator()<0>();
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_slot_gate_up_swiglu(
    const uint16_t* x, size_t x_stride, const int32_t* ids,
    const int32_t* order, const MoeExpertView* views, int n_routed,
    int k_routed, int n_shared, int k_shared, const uint8_t* sh_gate_payload,
    const float* sh_gate_scales, const uint8_t* sh_up_payload,
    const float* sh_up_scales, uint16_t* act, int act_stride, int slots,
    int top_k, float limit, cudaStream_t stream, int sh_rs, int sh_cs) {
  if (slots <= 0) return;
  check_slot_args(x, ids, views, act, n_routed, k_routed, n_shared, k_shared,
                  "moe_slot_gate_up");
  if (n_shared > 0 &&
      (!sh_gate_payload || !sh_gate_scales || !sh_up_payload || !sh_up_scales ||
       !fp8_gemv::shape_ok(sh_gate_payload, 1, k_shared) ||
       !fp8_gemv::shape_ok(sh_up_payload, 1, k_shared)))
    throw std::invalid_argument(
        "moe_slot_gate_up: shared payloads must be 16B-aligned with "
        "k % 16 == 0");
  if (act_stride < n_routed || act_stride < n_shared)
    throw std::invalid_argument("moe_slot_gate_up: act_stride below n");
  const int max_n = n_routed > n_shared ? n_routed : n_shared;
  const int max_k = k_routed > k_shared ? k_routed : k_shared;
  const dim3 grid((max_n + fp8_gemv::kWarps - 1) / fp8_gemv::kWarps,
                  static_cast<unsigned>(slots));
  // A lane holds one 16-byte chunk of every 512 bytes of a row and issues a
  // batch of chunks before it consumes any. Rows of at most four chunks a
  // lane (k of at most 2,048 bytes) take the four-deep batch: the same loads
  // in the same round, without the registers of the slots only a longer row
  // fills. Bitwise the full batch.
  const bool short_rows = max_k <= fp8_gemv::kShortBatch * fp8_gemv::kWarpSpan;
  // For Qwen's fixed widths a single four- or five-chunk round covers
  // each projection. Separate rounds keep register pressure down. With
  // dynamic widths keep the paired loads on longer, multi-token rows.
  // DGPP_MOE_PAIR=0|1 forces either form.
  static const int pair_knob = [] {
    const char* v = std::getenv("DGPP_MOE_PAIR");
    return v == nullptr ? -1 : (std::string(v) == "0" ? 0 : 1);
  }();
  const bool pair = n_shared == 0 && (pair_knob == 1 || (pair_knob < 0 && !short_rows && slots > top_k + 1));
  const size_t smem = fp8_gemv::smem_bytes(1, max_k);
  const auto launch = [&]<bool Pair, int Batch, int Width = 0>() {
    moe_slot_gate_up_swiglu_kernel<Pair, Batch, Width><<<grid, fp8_gemv::kThreads, smem, stream>>>(
        x, x_stride, ids, order, views, n_routed, k_routed, n_shared, k_shared, sh_gate_payload,
        sh_gate_scales, sh_up_payload, sh_up_scales, act, act_stride, slots, top_k, limit, sh_rs, sh_cs);
  };
  if (!n_shared && pair_knob != 1 && k_routed == 2048) launch.template operator()<false, 4, 2048>();
  else if (!n_shared && pair_knob != 1 && k_routed == 2560) launch.template operator()<false, 5, 2560>();
  else if (pair && short_rows) launch.template operator()<true, fp8_gemv::kShortBatch>();
  else if (pair) launch.template operator()<true, fp8_gemv::kBatch>();
  else if (short_rows) launch.template operator()<false, fp8_gemv::kShortBatch>();
  else launch.template operator()<false, fp8_gemv::kBatch>();
  DGPP_CUDA_OK(cudaGetLastError());
}

// ---- the fp8 shared expert's own launches (2026-11-12) -------------------
//
// The shared expert's weights are the same for every row of a pass, and in
// the slot launches it was one slot per ROW inside the routed kernels: its
// blocks took the resident places of blocks that keep the memory streaming,
// its fp8 branch set the routed kernels' register count (the fp4 down kernel
// 88 against 56 without it), and a pass of several rows decoded its weights
// once per row. Here it is a RUN: R <= fp8_gemv::kMaxRows rows of the pass
// staged together and every weight row decoded once for them through the
// fp8 core's multi-row form, in two launches of their own (gate + up +
// SwiGLU, then down) that the layer runs on a side stream from the layer's
// input, beside the router and the routed launches.
// A block is eight warps and the grid is at most `blocks` wide, which the
// layer sets to ONE block an SM. Two an SM leave no room for a routed block
// once a run stages three or four rows (about 100 registers a thread here
// against the lean routed fp4 gate/up's 55: 2 x 256 x 100 + 256 x 55 is
// over an SM's 65,536), and the routed launch then waited for the run to
// finish: 26 to 29 us a layer at three and four rows on the DeepSeek-V4.1
// trace. One block an SM measured 0.4 to 1 percent of a decode step shorter
// than two. A unit is the launch's weight rows split evenly over the grid,
// so every block has one unit a run and walks its units statically (block
// b: units b, b + grid, ...): no counter, nothing queued in front of the
// routed kernels' blocks.
// The kernels issue no prefetch requests. cp.async.bulk.prefetch.L2 lines
// do not stay in L2 (a kernel 10 us behind the requests finds most of them
// gone again), and a launch that asked for all of its weights at its start
// ran slower with them cold (41 against 34 us) and with them staged.
// BITWISE the slot form: a row's chain is the same sequence of FMAs whatever
// rows share the staging (fp8_gemv.cuh), the SwiGLU is the slot kernel's op
// for op, and the down's rows are block_rows'.
namespace {
namespace shared_run {
constexpr int kThreads = 256;         // eight warps a block
constexpr int kWarps = kThreads / 32;
constexpr int kDownRowsPerWarp = 4;   // the slot down kernel's (short rows: four in flight a warp)
// The weight rows a unit: the launch's rows split evenly over the grid.
inline int unit_rows(int n, int blocks) { return std::max(1, (n + blocks - 1) / blocks); }
}  // namespace shared_run

// The run's rows staged as [R][k]; a run of fewer rows repeats its last.
template <int R>
__device__ __forceinline__ void shared_run_stage(const uint16_t* __restrict__ rows, size_t row_step, int k, int cnt,
                                                 uint16_t* __restrict__ sx) {
#pragma unroll 1
  for (int r = 0; r < R; ++r)
    fp8_gemv::stage_activations<1>(rows + static_cast<size_t>(r < cnt ? r : cnt - 1) * row_step, row_step, k,
                                   sx + static_cast<size_t>(r) * k);
}

template <int R>
__global__ __launch_bounds__(shared_run::kThreads) void moe_shared_run_gate_up_swiglu_kernel(
    const uint16_t* __restrict__ x, size_t x_stride, const uint8_t* __restrict__ gate_p,
    const float* __restrict__ gate_s, const uint8_t* __restrict__ up_p, const float* __restrict__ up_s,
    uint16_t* __restrict__ act, size_t act_step, int tokens, int n, int k, float limit, int rs, int cs,
    int unit_rows) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int tiles = (n + unit_rows - 1) / unit_rows;
  const int total = tiles * ((tokens + R - 1) / R);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int scale_cols = (k + (1 << cs) - 1) >> cs;
  int staged = -1;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    const int run = u / tiles;
    const int n0 = (u - run * tiles) * unit_rows;
    const int n_end = min(n, n0 + unit_rows);
    const int t0 = run * R;
    const int cnt = min(R, tokens - t0);
    if (run != staged) {
      if (staged >= 0) __syncthreads();  // the previous run's readers of sx are done
      shared_run_stage<R>(x + static_cast<size_t>(t0) * x_stride, x_stride, k, cnt, sx);
      __syncthreads();
      staged = run;
    }
    // A weight row a warp a step.
#pragma unroll 1
    for (int row = n0 + warp; row < n_end; row += shared_run::kWarps) {
      const size_t scale_row = static_cast<size_t>(row >> rs) * scale_cols;
      float g_acc[R], u_acc[R];
      fp8_gemv::row_dots<R>(gate_p + static_cast<size_t>(row) * k, gate_s + scale_row, sx, k, lane, g_acc, cs);
      fp8_gemv::row_dots<R>(up_p + static_cast<size_t>(row) * k, up_s + scale_row, sx, k, lane, u_acc, cs);
      if (lane != 0) continue;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r >= cnt) break;
        act[static_cast<size_t>(t0 + r) * act_step + row] = slot_swiglu(g_acc[r], u_acc[r], limit);
      }
    }
  }
}

template <int R>
__global__ __launch_bounds__(shared_run::kThreads) void moe_shared_run_down_kernel(
    const uint16_t* __restrict__ act, size_t act_step, const uint8_t* __restrict__ w,
    const float* __restrict__ scales, float* __restrict__ out, size_t out_step, int tokens, int n, int k, int rs,
    int cs, int unit_rows) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int tiles = (n + unit_rows - 1) / unit_rows;
  const int total = tiles * ((tokens + R - 1) / R);
  constexpr int kStepRows = shared_run::kWarps * shared_run::kDownRowsPerWarp;
  int staged = -1;
  for (int u = blockIdx.x; u < total; u += gridDim.x) {
    const int run = u / tiles;
    const int n0 = (u - run * tiles) * unit_rows;
    const int n_end = min(n, n0 + unit_rows);
    const int t0 = run * R;
    const int cnt = min(R, tokens - t0);
    if (run != staged) {
      if (staged >= 0) __syncthreads();
      shared_run_stage<R>(act + static_cast<size_t>(t0) * act_step, act_step, k, cnt, sx);
      __syncthreads();
      staged = run;
    }
    // (block_rows_multi's row bound is the unit's end: the rows past it are
    // another block's.)
#pragma unroll 1
    for (int sub = n0; sub < n_end; sub += kStepRows)
      fp8_gemv::block_rows_multi<R, shared_run::kDownRowsPerWarp>(
          w, scales, sx, sub, n_end, k, out + static_cast<size_t>(t0) * out_step, out_step, rs, cs, cnt);
  }
}

template <class F>
void dispatch_shared_run(int run_rows, F&& f) {
  switch (run_rows) {
    case 1: f(std::integral_constant<int, 1>{}); return;
    case 2: f(std::integral_constant<int, 2>{}); return;
    case 3: f(std::integral_constant<int, 3>{}); return;
    case 4: f(std::integral_constant<int, 4>{}); return;
    default: throw std::invalid_argument("moe_shared_run: a run is 1..4 rows");
  }
}

}  // namespace

void launch_moe_shared_run_gate_up_swiglu(const uint16_t* x, size_t x_stride, const uint8_t* gate_payload,
                                          const float* gate_scales, const uint8_t* up_payload,
                                          const float* up_scales, uint16_t* act, size_t act_step, int tokens, int n,
                                          int k, float limit, int run_rows, int blocks, cudaStream_t stream, int rs,
                                          int cs) {
  if (tokens <= 0 || n <= 0) return;
  if (!x || !gate_payload || !gate_scales || !up_payload || !up_scales || !act)
    throw std::invalid_argument("moe_shared_run_gate_up: null pointer");
  if (!fp8_gemv::shape_ok(gate_payload, 1, k) || !fp8_gemv::shape_ok(up_payload, 1, k) || cs < 4)
    throw std::invalid_argument("moe_shared_run_gate_up: payloads must be 16B-aligned with k % 16 == 0");
  if (act_step < static_cast<size_t>(n) || blocks < 1)
    throw std::invalid_argument("moe_shared_run_gate_up: act_step below n or no block");
  const size_t smem = fp8_gemv::smem_bytes(run_rows, k);
  if (smem > gemv::kMaxSmemBytes) throw std::invalid_argument("moe_shared_run_gate_up: the run does not fit shared memory");
  dispatch_shared_run(run_rows, [&](auto rc) {
    constexpr int R = decltype(rc)::value;
    const int unit = shared_run::unit_rows(n, blocks);
    const int total = ((n + unit - 1) / unit) * ((tokens + R - 1) / R);
    moe_shared_run_gate_up_swiglu_kernel<R><<<static_cast<unsigned>(std::min(total, blocks)), shared_run::kThreads, smem,
                                              stream>>>(x, x_stride, gate_payload, gate_scales, up_payload, up_scales, act,
                                                        act_step, tokens, n, k, limit, rs, cs, unit);
    DGPP_CUDA_OK(cudaGetLastError());
  });
}

void launch_moe_shared_run_down(const uint16_t* act, size_t act_step, const uint8_t* payload, const float* scales,
                                float* out, size_t out_step, int tokens, int n, int k, int run_rows, int blocks,
                                cudaStream_t stream, int rs, int cs) {
  if (tokens <= 0 || n <= 0) return;
  if (!act || !payload || !scales || !out) throw std::invalid_argument("moe_shared_run_down: null pointer");
  if (!fp8_gemv::shape_ok(payload, 1, k) || cs < 4)
    throw std::invalid_argument("moe_shared_run_down: payload must be 16B-aligned with k % 16 == 0");
  if (out_step < static_cast<size_t>(n) || act_step < static_cast<size_t>(k) || blocks < 1)
    throw std::invalid_argument("moe_shared_run_down: a step below its row or no block");
  const size_t smem = fp8_gemv::smem_bytes(run_rows, k);
  if (smem > gemv::kMaxSmemBytes) throw std::invalid_argument("moe_shared_run_down: the run does not fit shared memory");
  dispatch_shared_run(run_rows, [&](auto rc) {
    constexpr int R = decltype(rc)::value;
    const int unit = shared_run::unit_rows(n, blocks);
    const int total = ((n + unit - 1) / unit) * ((tokens + R - 1) / R);
    moe_shared_run_down_kernel<R><<<static_cast<unsigned>(std::min(total, blocks)), shared_run::kThreads, smem, stream>>>(
        act, act_step, payload, scales, out, out_step, tokens, n, k, rs, cs, unit);
    DGPP_CUDA_OK(cudaGetLastError());
  });
}

void launch_moe_slot_accum_routed_f32(float* out, const float* contrib,
                                      const float* weights, int tokens,
                                      int hidden, int top_k,
                                      cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (!out || !contrib || !weights)
    throw std::invalid_argument("moe_slot_accum_routed_f32: null pointer");
  const int64_t n = static_cast<int64_t>(tokens) * hidden;
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_slot_accum_routed_f32_kernel<<<static_cast<int>(blocks), kElemThreads, 0,
                                     stream>>>(out, contrib, weights, n, hidden,
                                               top_k, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_slot_accum(uint16_t* out, const float* contrib,
                           const float* weights, int tokens, int hidden,
                           int top_k, cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (!out || !contrib || !weights)
    throw std::invalid_argument("moe_slot_accum: null pointer");
  const int64_t n = static_cast<int64_t>(tokens) * hidden;
  const int64_t blocks = (n + kElemThreads - 1) / kElemThreads;
  moe_slot_accum_kernel<<<static_cast<int>(blocks), kElemThreads, 0, stream>>>(
      out, contrib, weights, n, hidden, top_k, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

// ---- NVFP4 routed experts (2026-09-08, docs/nvfp4_plan.md §3.2, §3.3) ----
//
// The decode slot kernels and the host grouped kernel over expert-view
// tables whose routed entries are NVFP4. A block's slot decides its format
// uniformly: a routed slot runs the fp4 core (fp4_gemv.cuh, templated on
// the routed K) on the view's packed payload, per-row e4m3 scales and
// global scale; the shared slot (j == top_k) either runs the fp8 core on
// the launch-arg matrices (the composed GLM-5.3 checkpoint's FP8 shared
// expert) — inside the same launch, with the same rows per block (the fp4
// geometry's: Geom<K>::rows_per_block); the fp8 rows go through row_dots /
// block_rows_multi with that rows-per-warp, whose per-row arithmetic is the
// fp8 kernels' whatever the row schedule (fp8_gemv.cuh), so the shared
// expert stays bitwise the FP8 path's — or, with kSharedFp4 (GLM-4.7,
// docs/glm47_plan.md D3), reads the NVFP4 shared triple as view-table
// entry `shared_view_base` (= n_experts * 3) through the same fp4 core,
// at the shared width n_shared and the routed K.
namespace {

// The decode slot kernels' weight loads as streaming (evict-first) lines:
// the gate/up kernel's `kStream` (the launcher's `streaming`). The expert
// bytes are read once per slot, and marking them evict-first keeps the L2
// for what the ffn-side prefetch window staged (the fp8 shared expert:
// plain loads pushed its down rows out before the down kernel ran, and the
// shared slot's own gate/up reads out from under it). Measured 2026-11-10
// on the DeepSeek-V4.1 world-4 shape against a pure stream of the same
// bytes: with the shared expert staged the phase gains 8 us at one row and
// 6 at two; with it cold the one-row phase is even and the two-row phase
// loses 7; from three rows on it loses either way (five rows: 530 -> 551
// us staged, 549 -> 577 cold), because an expert two rows share is served
// to its second slot from L2 only while its lines are not the first
// evicted. So the layer asks for it at one row with the shared expert in
// the slots (MoeLayer's decode). The loads' values are the same either
// way: bitwise. The mixed pair and the down kernel keep plain loads.
constexpr bool kFp4SlotStreaming = false;

template <int K, bool kSharedFp4, int kGroup = fp4_gemv::kGroup, bool kStream = false, bool WarpPacked = false>
__global__ void moe_slot_gate_up_swiglu_fp4_kernel(
    const uint16_t* __restrict__ x, size_t x_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views, int n_routed,
    int n_shared, int k_shared, const uint8_t* __restrict__ sh_gate_payload,
    const float* __restrict__ sh_gate_scales,
    const uint8_t* __restrict__ sh_up_payload,
    const float* __restrict__ sh_up_scales, uint16_t* __restrict__ act,
    int act_stride, int slots, int top_k, float limit, int shared_view_base, int sh_rs,
    int sh_cs) {
  dgpp_pdl_wait();
  using G = fp4_gemv::Geom<K>;
  extern __shared__ __align__(16) uint16_t sx[];
  const int n0 = blockIdx.x * G::rows_per_block;
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const int t = slot / (top_k + 1);
  const int j = slot - t * (top_k + 1);
  const bool shared = j == top_k;
  const int n = shared ? n_shared : n_routed;
  const int k = (shared && !kSharedFp4) ? k_shared : K;
  if (n0 >= n) return;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  uint16_t* act_row = act + static_cast<size_t>(slot) * act_stride;
  if (shared && !kSharedFp4) {
    fp8_gemv::stage_activations<1>(x + static_cast<size_t>(t) * x_stride, x_stride,
                                   k, sx);
    __syncthreads();
    // The fp8 kernel's per-row math (moe_slot_gate_up_swiglu_kernel), one
    // row at a time over this warp's rows.
    const int scale_cols = (k + (1 << sh_cs) - 1) >> sh_cs;
#pragma unroll 1
    for (int i = 0; i < G::rows_per_warp; ++i) {
      const int row = n0 + warp * G::rows_per_warp + i;
      if (row >= n) break;
      const size_t scale_row = static_cast<size_t>(row >> sh_rs) * scale_cols;
      float g_acc[1], u_acc[1];
      fp8_gemv::row_dots<1>(sh_gate_payload + static_cast<size_t>(row) * k,
                            sh_gate_scales + scale_row, sx, k, lane, g_acc, sh_cs);
      fp8_gemv::row_dots<1>(sh_up_payload + static_cast<size_t>(row) * k,
                            sh_up_scales + scale_row, sx, k, lane, u_acc, sh_cs);
      if (lane != 0) continue;
      act_row[row] = slot_swiglu(g_acc[0], u_acc[0], limit);
    }
    return;
  }
  const int base = (kSharedFp4 && shared) ? shared_view_base
                                          : ids[static_cast<size_t>(t) * top_k + j] * 3;
  const MoeExpertView vg = views[static_cast<size_t>(base) + 0];
  const MoeExpertView vu = views[static_cast<size_t>(base) + 1];
  // The first pass's weight loads in flight before the activations are
  // staged (fp4_gemv.cuh: PassLoads).
  fp4_gemv::PassLoads<G::pass_chunks(0)> L0, L1;
  fp4_gemv::issue_pass_pair<K, 0, G::pass_chunks(0), kGroup, kStream, WarpPacked>(
      vg.payload, vg.fp4_scales, vu.payload, vu.fp4_scales, n0, n, L0, L1);
  fp8_gemv::stage_activations<1>(x + static_cast<size_t>(t) * x_stride, x_stride, k, sx);
  __syncthreads();
  float acc_g[fp4_gemv::kSteps][1], acc_u[fp4_gemv::kSteps][1];
  fp4_gemv::warp_row_dots_pair_issued<K, 1, kGroup, kStream, WarpPacked>(
      L0, L1, vg.payload, vg.fp4_scales, vu.payload, vu.fp4_scales, sx, n0, n, acc_g, acc_u);
  // MXFP4 (kGroup 32) has no global: the dots stand undivided.
  const float gg = kGroup == fp4_gemv::kGroup ? *vg.fp4_global : 1.f;
  const float gu = kGroup == fp4_gemv::kGroup ? *vu.fp4_global : 1.f;
#pragma unroll
  for (int st = 0; st < fp4_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = fp4_gemv::owned_row<K>(n0, st, mine);
    if (!mine || row >= n) continue;
    float g = acc_g[st][0], u = acc_u[st][0];
    if constexpr (kGroup == fp4_gemv::kGroup) {
      g = __fdiv_rn(g, gg);
      u = __fdiv_rn(u, gu);
    }
    act_row[row] = slot_swiglu(g, u, limit);
  }
}

// The per-projection form's gate/up pair (2026-10-22, docs/flint_plan.md
// D2 — Flint's layer 12: gate fp8 / up NVFP4 / down fp8; its layer 37 is a
// uniform fp4 pair over an fp8 down and takes the fp4 kernel above then
// launch_moe_slot_down): routed-only tables where one of the pair is fp8
// and the other NVFP4, `kGateFp4` naming which. A block runs the fp4
// geometry (Geom<K>::rows_per_block rows, the fp4 projection's first pass
// issued before the activations are staged, as the fp4 kernel's); each
// warp's rows take the fp8 core one row at a time (fp8_gemv::row_dots<1>,
// the fp8 slot kernel's per-row arithmetic — bitwise that kernel's dot)
// into a per-row stash, then the fp4 core over the same rows
// (warp_row_dots_issued, bitwise the fp4 kernel's), and the SwiGLU on
// each owned row from the pair with the uniform kernels' rounding points.
// The shared slot (j == top_k; n_shared 0: none), an fp8 expert on the
// launch-arg matrices, runs the fp8 core on both projections as the fp4
// kernel's shared branch does.
template <int K, bool kGateFp4>
__global__ void moe_slot_gate_up_swiglu_mixed_kernel(
    const uint16_t* __restrict__ x, size_t x_stride, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ order, const MoeExpertView* __restrict__ views, int n_routed, int n_shared,
    int k_shared, const uint8_t* __restrict__ sh_gate_payload, const float* __restrict__ sh_gate_scales,
    const uint8_t* __restrict__ sh_up_payload, const float* __restrict__ sh_up_scales, uint16_t* __restrict__ act,
    int act_stride, int slots, int top_k, float limit, int sh_rs, int sh_cs) {
  dgpp_pdl_wait();
  using G = fp4_gemv::Geom<K>;
  constexpr int kGroup = fp4_gemv::kGroup;
  extern __shared__ __align__(16) uint16_t sx[];
  __shared__ float s_dot8[G::rows_per_block];
  const int n0 = blockIdx.x * G::rows_per_block;
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const int t = slot / (top_k + 1);
  const int j = slot - t * (top_k + 1);
  const bool shared = j == top_k;
  const int n = shared ? n_shared : n_routed;
  if (n0 >= n) return;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  uint16_t* act_row = act + static_cast<size_t>(slot) * act_stride;
  if (shared) {
    const int k = k_shared;
    fp8_gemv::stage_activations<1>(x + static_cast<size_t>(t) * x_stride, x_stride, k, sx);
    __syncthreads();
    const int scale_cols = (k + (1 << sh_cs) - 1) >> sh_cs;
#pragma unroll 1
    for (int i = 0; i < G::rows_per_warp; ++i) {
      const int row = n0 + warp * G::rows_per_warp + i;
      if (row >= n) break;
      const size_t scale_row = static_cast<size_t>(row >> sh_rs) * scale_cols;
      float g_acc[1], u_acc[1];
      fp8_gemv::row_dots<1>(sh_gate_payload + static_cast<size_t>(row) * k, sh_gate_scales + scale_row, sx, k, lane,
                            g_acc, sh_cs);
      fp8_gemv::row_dots<1>(sh_up_payload + static_cast<size_t>(row) * k, sh_up_scales + scale_row, sx, k, lane,
                            u_acc, sh_cs);
      if (lane != 0) continue;
      act_row[row] = slot_swiglu(g_acc[0], u_acc[0], limit);
    }
    return;
  }
  const int base = ids[static_cast<size_t>(t) * top_k + j] * 3;
  const MoeExpertView v4 = views[static_cast<size_t>(base) + (kGateFp4 ? 0 : 1)];
  const MoeExpertView v8 = views[static_cast<size_t>(base) + (kGateFp4 ? 1 : 0)];
  fp4_gemv::PassLoads<G::pass_chunks(0)> L0;
  fp4_gemv::issue_pass<K, 0, G::pass_chunks(0), kGroup, kFp4SlotStreaming>(v4.payload, v4.fp4_scales, n0, n, L0);
  fp8_gemv::stage_activations<1>(x + static_cast<size_t>(t) * x_stride, x_stride, K, sx);
  __syncthreads();
  // The fp8 projection's rows, one per pass; lane 0 stashes the dot.
  {
    const int scale_cols = (K + (1 << v8.scale_shift_cols) - 1) >> v8.scale_shift_cols;
#pragma unroll 1
    for (int i = 0; i < G::rows_per_warp; ++i) {
      const int row = n0 + warp * G::rows_per_warp + i;
      if (row >= n) break;
      const size_t scale_row = static_cast<size_t>(row >> v8.scale_shift_rows) * scale_cols;
      float d[1];
      fp8_gemv::row_dots<1>(v8.payload + static_cast<size_t>(row) * K, v8.scales + scale_row, sx, K, lane, d,
                            v8.scale_shift_cols);
      if (lane == 0) s_dot8[row - n0] = d[0];
    }
  }
  __syncwarp();  // the stash is the warp's own rows
  float acc[fp4_gemv::kSteps][1];
  fp4_gemv::warp_row_dots_issued<K, 1, kGroup, kFp4SlotStreaming>(L0, v4.payload, v4.fp4_scales, sx, n0, n, acc);
  const float g4 = *v4.fp4_global;
#pragma unroll
  for (int st = 0; st < fp4_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = fp4_gemv::owned_row<K>(n0, st, mine);
    if (!mine || row >= n) continue;
    const float d4 = __fdiv_rn(acc[st][0], g4);
    const float d8 = s_dot8[row - n0];
    act_row[row] = slot_swiglu(kGateFp4 ? d4 : d8, kGateFp4 ? d8 : d4, limit);
  }
}

// The down kernel's look-ahead (see the kernel): on, and the prefetch piece.
#ifndef DGPP_FP4_SLOT_DOWN_LOOKAHEAD
#define DGPP_FP4_SLOT_DOWN_LOOKAHEAD 1
#endif
constexpr int kSlotDownDepth = DGPP_FP4_SLOT_DOWN_LOOKAHEAD;  // units ahead; 0: none
constexpr int kSlotDownQueue = kSlotDownDepth > 0 ? kSlotDownDepth : 1;  // units held past the current one
constexpr size_t kSlotDownPiece = 512;

template <int K, bool kSharedFp4, int kGroup = fp4_gemv::kGroup, bool WarpPacked = false>
__global__ void moe_slot_down_fp4_kernel(
    const uint16_t* __restrict__ act, size_t act_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views, int n_routed,
    int n_shared, int k_shared, const uint8_t* __restrict__ sh_payload,
    const float* __restrict__ sh_scales, float* __restrict__ out,
    int out_stride, int slots, int top_k, int shared_view_base, int sh_rs, int sh_cs,
    int tiles, int* __restrict__ tile_counter, int live_slots) {
  dgpp_pdl_wait();
  using G = fp4_gemv::Geom<K>;
  extern __shared__ __align__(16) uint16_t sx[];
  // The work units — (slot, row tile) pairs — are taken from a counter,
  // each block looping until none are left (2026-10-19). A static grid
  // quantized the walk: at the DeepSeek-V4.1 down projection (K = 576,
  // 5,120 rows per slot, 21 slots at three rows) 840 tiles over the
  // resident blocks ran as whole rounds for a fractional round of work,
  // the kernel at 73 % of the read ceiling. A tile's rows run the same
  // chain whoever takes it: bitwise the static grid. The counter pair
  // (units taken, blocks done) is zero at rest: the last block out
  // resets both for the next launch, so no other kernel zeroes it.
  // THE LOOK-AHEAD (2026-11-10): a block takes its next unit before it
  // computes the one it holds and prefetches that unit's rows into L2,
  // one bulk prefetch a 512-byte piece a thread. Without it every byte of
  // a unit was requested at the unit's start and nothing was in flight
  // while the block computed, synchronized its warps and took the next
  // unit: at the DeepSeek-V4.1 down projection the memory idled a third
  // of the kernel (128 to 140 GB/s on the bytes at one to five rows,
  // against a pure stream's 208 to 227). The unit's own loads then find
  // the lines in L2 or in flight. The units, the chain and the counter's
  // protocol are unchanged (every block still takes exactly one unit past
  // the end): bitwise.
  __shared__ int s_unit;
  // (live_slots: the order's first positions that hold work — every slot,
  // or the routed ones of a launch without the shared expert)
  const int total = tiles * live_slots;
  // The units this block holds: q[0] the one it computes next, q[1..] the
  // ones ahead of it, already prefetched.
  int q[kSlotDownQueue + 1];
#pragma unroll
  for (int i = 0; i <= kSlotDownQueue; ++i) q[i] = total;
  __syncthreads();
  if (threadIdx.x == 0) s_unit = atomicAdd(tile_counter, 1);
  __syncthreads();
  q[0] = s_unit;
  bool first = true;
  for (;;) {
    const int cur = q[0];
    if (cur >= total) {
      // The counter only grows, so every unit this block still holds is
      // past the end too; the last block done resets the pair.
      if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(tile_counter + 1, 1) == static_cast<int>(gridDim.x) - 1) {
          tile_counter[0] = 0;
          tile_counter[1] = 0;
          __threadfence();
        }
      }
      return;
    }
    const int slot_ix = cur / tiles;
    const int n0 = (cur - slot_ix * tiles) * G::rows_per_block;
    const int slot = order ? order[slot_ix] : slot_ix;
    const int t = slot / (top_k + 1);
    const int j = slot - t * (top_k + 1);
    const bool shared = j == top_k;
    const int n = shared ? n_shared : n_routed;
    const int k = (shared && !kSharedFp4) ? k_shared : K;
    const bool fp8_unit = shared && !kSharedFp4;
    const bool live = slot >= 0 && n0 < n;
    // 1. This unit's own loads first (fp4_gemv.cuh: PassLoads): they are
    //    ahead of the look-ahead's prefetches in the memory's queue.
    fp4_gemv::PassLoads<G::pass_chunks(0)> L0;
    MoeExpertView v;
    if (live && !fp8_unit) {
      const int base = (kSharedFp4 && shared) ? shared_view_base
                                              : ids[static_cast<size_t>(t) * top_k + j] * 3;
      v = views[static_cast<size_t>(base) + 2];
      fp4_gemv::issue_pass<K, 0, G::pass_chunks(0), kGroup, kFp4SlotStreaming, WarpPacked>(v.payload, v.fp4_scales, n0, n, L0);
    }
    // 2. The look-ahead: the block's first turn takes kSlotDownDepth units,
    //    every later turn one, and prefetches them.
    if constexpr (kSlotDownDepth > 0) {
      const int take = first ? kSlotDownDepth : 1;
      __syncthreads();  // the previous unit's readers of sx and s_unit are done
      if (threadIdx.x == 0) s_unit = atomicAdd(tile_counter, take);
      __syncthreads();
      const int taken = s_unit;
#pragma unroll
      for (int i = 0; i < kSlotDownDepth; ++i) {
        if (i >= take) break;
        const int next = taken + i;
        q[first ? i + 1 : kSlotDownDepth] = next;
        if (next >= total) continue;
        const int p_ix = next / tiles;
        const int p_n0 = (next - p_ix * tiles) * G::rows_per_block;
        const int p_slot = order ? order[p_ix] : p_ix;
        if (p_slot < 0) continue;
        const int p_t = p_slot / (top_k + 1);
        const int p_j = p_slot - p_t * (top_k + 1);
        const bool p_shared = p_j == top_k;
        const int p_n = p_shared ? n_shared : n_routed;
        const int p_rows = min(G::rows_per_block, p_n - p_n0);
        const bool p_fp8 = p_shared && !kSharedFp4;
        // The payload's pieces, then the scales' (the unit's loads read both).
        const size_t pay_row = p_fp8 ? static_cast<size_t>(k_shared) : static_cast<size_t>(G::row_bytes);
        const size_t pay_bytes = p_rows > 0 ? static_cast<size_t>(p_rows) * pay_row : 0;
        const size_t sc_row = static_cast<size_t>(K / kGroup);  // the fp4 scales: one byte a group (the fp8 grid is a line or two: left to the loads)
        const size_t sc_bytes = (p_rows > 0 && !p_fp8) ? static_cast<size_t>(p_rows) * sc_row : 0;
        const size_t pay_pieces = (pay_bytes + kSlotDownPiece - 1) / kSlotDownPiece;
        const size_t piece = threadIdx.x;
        if (piece < pay_pieces + (sc_bytes + kSlotDownPiece - 1) / kSlotDownPiece) {
          const uint8_t* pbase;
          size_t bytes;
          if (p_fp8) {
            pbase = sh_payload + static_cast<size_t>(p_n0) * pay_row;
            bytes = pay_bytes;
          } else {
            const int vb = (kSharedFp4 && p_shared) ? shared_view_base : ids[static_cast<size_t>(p_t) * top_k + p_j] * 3;
            const MoeExpertView pv = views[static_cast<size_t>(vb) + 2];
            const bool pay = piece < pay_pieces;
            pbase = pay ? pv.payload + static_cast<size_t>(p_n0) * pay_row : pv.fp4_scales + static_cast<size_t>(p_n0) * sc_row;
            bytes = pay ? pay_bytes : sc_bytes;
          }
          const size_t off = (piece < pay_pieces ? piece : piece - pay_pieces) * kSlotDownPiece;
          // A 16-byte-aligned span inside the piece (the instruction's unit).
          const uintptr_t lo = (reinterpret_cast<uintptr_t>(pbase) + off + 15) & ~static_cast<uintptr_t>(15);
          const uintptr_t end = reinterpret_cast<uintptr_t>(pbase) + (off + kSlotDownPiece < bytes ? off + kSlotDownPiece : bytes);
          if (end >= lo + 16) {
            const unsigned sz = static_cast<unsigned>((end - lo) & ~static_cast<uintptr_t>(15));
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(lo), "r"(sz) : "memory");
          }
        }
      }
    } else {
      __syncthreads();
      if (threadIdx.x == 0) s_unit = atomicAdd(tile_counter, 1);
      __syncthreads();
      q[1] = s_unit;  // (depth 0 keeps one slot: the next unit, not prefetched)
    }
    first = false;
    // 3. The unit itself.
    if (live) {
      float* out_row = out + static_cast<size_t>(slot) * out_stride;
      if (fp8_unit) {
        fp8_gemv::stage_activations<1>(act + static_cast<size_t>(slot) * act_stride,
                                       act_stride, k, sx);
        __syncthreads();
        fp8_gemv::block_rows_multi<1, G::rows_per_warp>(
            sh_payload, sh_scales, sx, n0, n, k, out_row, static_cast<size_t>(out_stride), sh_rs, sh_cs);
      } else {
        const float g = kGroup == fp4_gemv::kGroup ? *v.fp4_global : 1.f;
        fp8_gemv::stage_activations<1>(act + static_cast<size_t>(slot) * act_stride, act_stride, k, sx);
        __syncthreads();
        float acc[fp4_gemv::kSteps][1];
        fp4_gemv::warp_row_dots_issued<K, 1, kGroup, kFp4SlotStreaming, WarpPacked>(L0, v.payload, v.fp4_scales, sx, n0, n, acc);
#pragma unroll
        for (int st = 0; st < fp4_gemv::kSteps; ++st) {
          bool mine = false;
          const int row = fp4_gemv::owned_row<K>(n0, st, mine);
          if (mine && row < n) {
            if constexpr (kGroup == fp4_gemv::kGroup)
              fp4_gemv::store_dot(out_row + row, __fdiv_rn(acc[st][0], g));
            else
              fp4_gemv::store_dot(out_row + row, acc[st][0]);
          }
        }
      }
    }
    // The queue moves up one.
#pragma unroll
    for (int i = 0; i < kSlotDownQueue; ++i) q[i] = q[i + 1];
    q[kSlotDownQueue] = total;
  }
}

// The host path's grouped kernel over NVFP4 segments: rows staged four at a
// time (the multi-group loop), every weight row through the fp4 core. Every
// thread reaches every barrier: the core has no warp-uniform early return.
template <int K, typename OutT, int kGroup = fp4_gemv::kGroup>
__global__ void moe_grouped_gemv_fp4_kernel(const uint16_t* __restrict__ act,
                                            size_t act_stride,
                                            const MoeSegment* __restrict__ segs,
                                            const MoeExpertView* __restrict__ views,
                                            int which, OutT* __restrict__ out,
                                            size_t out_stride, int n,
                                            int rows_per_block) {
  dgpp_pdl_wait();
  using G = fp4_gemv::Geom<K>;
  extern __shared__ __align__(16) uint16_t sx[];
  const MoeSegment seg = segs[blockIdx.y];
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const float g = kGroup == fp4_gemv::kGroup ? *v.fp4_global : 1.f;
  const int n0 = blockIdx.x * G::rows_per_block;
  for (int gi = z0; gi < z1; gi += gemv::kMaxRows) {
    const int rows = min(gemv::kMaxRows, z1 - gi);
    const uint16_t* xr = act + static_cast<size_t>(seg.row0 + gi) * act_stride;
    OutT* o = out + static_cast<size_t>(seg.row0 + gi) * out_stride;
    if (gi > z0) __syncthreads();
    switch (rows) {
      case 4:
        fp4_gemv::stage_activations<4>(xr, act_stride, K, sx);
        __syncthreads();
        fp4_gemv::block_rows<K, 4, OutT, kGroup>(v.payload, v.fp4_scales, g, sx, n0, n, o, out_stride);
        break;
      case 3:
        fp4_gemv::stage_activations<3>(xr, act_stride, K, sx);
        __syncthreads();
        fp4_gemv::block_rows<K, 3, OutT, kGroup>(v.payload, v.fp4_scales, g, sx, n0, n, o, out_stride);
        break;
      case 2:
        fp4_gemv::stage_activations<2>(xr, act_stride, K, sx);
        __syncthreads();
        fp4_gemv::block_rows<K, 2, OutT, kGroup>(v.payload, v.fp4_scales, g, sx, n0, n, o, out_stride);
        break;
      default:
        fp4_gemv::stage_activations<1>(xr, act_stride, K, sx);
        __syncthreads();
        fp4_gemv::block_rows<K, 1, OutT, kGroup>(v.payload, v.fp4_scales, g, sx, n0, n, o, out_stride);
        break;
    }
  }
}

void check_fp4_slot_args(const void* x, const int32_t* ids,
                         const MoeExpertView* views, const void* out,
                         int n_routed, int k_routed, int n_shared, int k_shared,
                         int shared_view_base, const char* who, int fp4_group = fp4_gemv::kGroup) {
  if (fp4_group != fp4_gemv::kGroup && fp4_group != fp4_gemv::kMxGroup)
    throw std::invalid_argument(std::string(who) + ": the fp4 scale group must be 16 or 32");
  if (!x || !ids || !views || !out)
    throw std::invalid_argument(std::string(who) + ": null pointer");
  // n_shared == 0 (2026-09-10, the Qwen NVFP4 decode): no shared slot —
  // the kernels' shared-slot blocks find n == 0 and return; the shared
  // checks below are skipped then (as the fp8 launchers skip theirs).
  if (n_routed <= 0 || k_routed <= 0 || n_shared < 0 || k_shared < 0 ||
      (n_shared > 0) != (k_shared > 0))
    throw std::invalid_argument(std::string(who) + ": degenerate dims");
  // The fp4 core's contract on the routed k (the table's payloads ride the
  // loader's 256-byte grants, so only the K set is checked here).
  if (!fp4_gemv::k_supported(k_routed) || !fp4_gemv::k_compiled_for(k_routed, fp4_group) ||
      !gemv::smem_fits(1, k_routed))
    throw std::invalid_argument(
        std::string(who) + ": routed k must be a multiple of 32 in the fp4 core's compiled set");
  if (n_shared == 0) return;
  if (shared_view_base >= 0) {
    // The NVFP4 shared expert rides the routed K (the kernel's template).
    if (k_shared != k_routed)
      throw std::invalid_argument(std::string(who) +
                                  ": the NVFP4 shared expert's k must equal the routed k");
    return;
  }
  // The shared expert's fp8 rows share the launch: the fp8 core's contract.
  if (k_shared % fp8_gemv::kChunkBytes != 0 || !gemv::smem_fits(1, k_shared))
    throw std::invalid_argument(std::string(who) + ": shared k must be a multiple of 16");
}

template <typename OutT>
void launch_moe_grouped_gemv_fp4(const uint16_t* act, size_t act_stride,
                                 const MoeSegment* segs, int n_segs, int max_rows,
                                 int rows_per_block, const MoeExpertView* views,
                                 int which, OutT* out, size_t out_stride, int n,
                                 int k, cudaStream_t stream, int fp4_group) {
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped gemv fp4: null pointer");
  if (fp4_group != fp4_gemv::kGroup && fp4_group != fp4_gemv::kMxGroup)
    throw std::invalid_argument("moe grouped gemv fp4: the fp4 scale group must be 16 or 32");
  if (!fp4_gemv::k_supported(k) || !fp4_gemv::k_compiled_for(k, fp4_group))
    throw std::invalid_argument(
        "moe grouped gemv fp4: k must be a multiple of 32 in the fp4 core's compiled set");
  if (!gemv::smem_fits(gemv::kMaxRows, k))
    throw std::invalid_argument("moe grouped gemv fp4: k exceeds the smem budget");
  if (max_rows <= 0)
    throw std::invalid_argument("moe grouped gemv fp4: max_rows must be positive");
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) / rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  const auto go = [&](auto kc, auto gc) {
    constexpr int K = decltype(kc)::value;
    constexpr int G = decltype(gc)::value;
    constexpr int rpb = fp4_gemv::Geom<K>::rows_per_block;
    const dim3 grid((n + rpb - 1) / rpb, static_cast<unsigned>(n_segs), z_ext);
    moe_grouped_gemv_fp4_kernel<K, OutT, G>
        <<<grid, fp8_gemv::kThreads, gemv::smem_bytes(gemv::kMaxRows, K), stream>>>(
            act, act_stride, segs, views, which, out, out_stride, n, rows_per_block);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (fp4_group == fp4_gemv::kMxGroup)
    fp4_gemv::dispatch_k_mx(k, [&](auto kc) { go(kc, std::integral_constant<int, fp4_gemv::kMxGroup>{}); });
  else
    fp4_gemv::dispatch_k(k, [&](auto kc) { go(kc, std::integral_constant<int, fp4_gemv::kGroup>{}); });
}

// ---- packed-int routed experts (2026-09-12, docs/glm53_plan.md D2) --------
//
// The decode slot kernels and the host grouped kernel over expert-view
// tables whose entries are packed-int (payload = the I32 words, packed_scales
// = bf16 per 64, bits = the code width). A block's slot decides its format
// uniformly: a routed slot runs the packed core (packq_gemv.cuh) at the
// routed width RBits and the routed K; the shared slot (j == top_k) reads
// the shared triple as view-table entry `shared_view_base` (= n_experts * 3,
// the loader's (E+1)-entry table) through the same core at the SHARED width
// (always 8 — the checkpoint's int8 shared expert; the draft's requant
// follows it) and the routed K (the shared expert's inter equals the
// routed experts'). The two widths have their own row geometries, so each
// block derives its row base from its own; the launcher's grid covers the
// finer one. Every row's arithmetic is the packed core's, bitwise across
// the grouped (host) and slot (decode) launchers.
namespace {

constexpr int kPackqSharedBits = 8;

// The int4 G128 projections reuse each weight chunk across the two
// rows. Issue gate and up separately to limit the number of live
// chunks. Their dot order is the single-slot core's in both cases.
template <bool Gate, int Slots, int K, int N>
__global__ void int4_pairs_kernel(const uint16_t* __restrict__ input, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ pairs, const MoeExpertView* __restrict__ views,
                                  std::conditional_t<Gate, uint16_t, float>* __restrict__ output, float limit) {
  dgpp_pdl_wait();
  constexpr int fmt = packq_gemv::kScaleF16G128;
  constexpr int steps = packq_gemv::kSteps;
  const int p = blockIdx.y;
  if (p >= pairs[0]) return;
  const auto tile = moe_pair::tile_at<Slots>(pairs[p + 1], ids, views);
  const int n0 = blockIdx.x * packq_gemv::Geom<4, K, fmt>::rows_per_block;
  extern __shared__ __align__(16) uint16_t sx[];
  auto run = [&]<int Rows>() {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      const int i = Gate ? tile.slots[r] / Slots : tile.slots[r];
      gemv::stage_swizzled<K>(input + i * K, sx + r * K);
    }
    __syncthreads();
    float acc[steps][Rows];
    [[maybe_unused]] float up[steps][Rows];
    auto dot = [&](const MoeExpertView& v, float (&a)[steps][Rows]) {
      packq_gemv::warp_row_dots<4, K, Rows, fmt, true>(v.payload, v.packed_scales, sx, n0, N, a);
    };
    dot(tile.expert[Gate ? 0 : 2], acc);
    if constexpr (Gate) dot(tile.expert[1], up);
#pragma unroll
    for (int st = 0; st < steps; ++st) {
      bool mine = false;
      const int row = packq_gemv::owned_row<4, K, fmt>(n0, st, mine);
      if (!mine || row >= N) continue;
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        auto& out = output[tile.slots[r] * N + row];
        if constexpr (Gate) out = slot_swiglu(acc[st][r], up[st][r], limit);
        else out = acc[st][r];
      }
    }
  };
  if (tile.slots[1] >= 0) run.template operator()<2>();
  else run.template operator()<1>();
}

template <int Slots, int H, int I>
void launch_int4_pairs(const uint16_t* hidden, const int32_t* ids, const int32_t* pairs,
                       const MoeExpertView* views, uint16_t* act, float* out, int*, int tokens,
                       float limit, cudaStream_t stream) {
  auto project = [&]<bool Gate>(const uint16_t* input, auto* output) {
    constexpr int K = Gate ? H : I, N = Gate ? I : H;
    constexpr int rows = packq_gemv::Geom<4, K, packq_gemv::kScaleF16G128>::rows_per_block;
    static_assert(gemv::smem_bytes(2, K) <= gemv::kMaxSmemBytes);
    const dim3 grid((N + rows - 1) / rows, tokens * (Slots - 1));
    int4_pairs_kernel<Gate, Slots, K, N><<<grid, gemv::kThreads, gemv::smem_bytes(2, K), stream>>>(
        input, ids, pairs, views, output, limit);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  project.template operator()<true>(hidden, act);
  project.template operator()<false>(act, out);
}

// A warp's rows of gate and up dots from the staged activation row, then
// the swiglu op for op on the bf16-rounded dots (the fp8 kernel's math).
template <int Bits, int K, int SF, int Rows = 1>
__device__ __forceinline__ void packq_slot_gate_up_rows(const MoeExpertView& vg,
                                                        const MoeExpertView& vu,
                                                        const uint16_t* __restrict__ sx,
                                                        int n0, int n,
                                                        uint16_t* __restrict__ act_row,
                                                        float limit, size_t stride = 0) {
  float acc_g[packq_gemv::kSteps][Rows], acc_u[packq_gemv::kSteps][Rows];
  packq_gemv::warp_row_dots_pair<Bits, K, Rows, SF>(
      vg.payload, vg.packed_scales, vu.payload, vu.packed_scales, sx, n0, n, acc_g, acc_u);
#pragma unroll
  for (int st = 0; st < packq_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = packq_gemv::owned_row<Bits, K, SF>(n0, st, mine);
    if (!mine || row >= n) continue;
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      act_row[r * stride + row] = slot_swiglu(acc_g[st][r], acc_u[st][r], limit);
  }
}

// `x_routed` (2026-10-09, the NF4I8 checkpoint): the rows the routed
// slots stage — the token rows rotated by H32 once per step
// (kernels/hadamard32.cu), the basis the routed experts were quantized
// in; the shared slot (block-uniform) stages the plain row from `x`. The
// two share x_stride.
template <int RBits, int K, int SF>
__global__ void moe_slot_gate_up_swiglu_packq_kernel(
    const uint16_t* __restrict__ x, size_t x_stride, const uint16_t* __restrict__ x_routed,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views, int n_routed, int n_shared,
    uint16_t* __restrict__ act, int act_stride, int slots, int top_k,
    float limit, int shared_view_base) {
  dgpp_pdl_wait();
  using GR = packq_gemv::Geom<RBits, K, SF>;
  using GS = packq_gemv::Geom<kPackqSharedBits, K, packq_gemv::kScaleBf16G64>;
  extern __shared__ __align__(16) uint16_t sx[];
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const int t = slot / (top_k + 1);
  const int j = slot - t * (top_k + 1);
  const bool shared = j == top_k;
  const int n = shared ? n_shared : n_routed;
  const int n0 = blockIdx.x * (shared ? GS::rows_per_block : GR::rows_per_block);
  if (n0 >= n) return;
  packq_gemv::stage_activations<1>((shared ? x : x_routed) + static_cast<size_t>(t) * x_stride,
                                   x_stride, K, sx);
  __syncthreads();
  uint16_t* act_row = act + static_cast<size_t>(slot) * act_stride;
  if (shared) {
    packq_slot_gate_up_rows<kPackqSharedBits, K, packq_gemv::kScaleBf16G64>(
        views[shared_view_base + 0], views[shared_view_base + 1], sx, n0, n, act_row, limit);
    return;
  }
  const int base = ids[static_cast<size_t>(t) * top_k + j] * 3;
  packq_slot_gate_up_rows<RBits, K, SF>(views[base + 0], views[base + 1], sx, n0, n, act_row,
                                        limit);
}

// The routed slots' activation rows arrive rotated (the layer rotates
// them in place after the SwiGLU, the shared slots' rows skipped).
template <int RBits, int K, int SF>
__global__ void moe_slot_down_packq_kernel(
    const uint16_t* __restrict__ act, size_t act_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
    const MoeExpertView* __restrict__ views, int n_routed, int n_shared,
    float* __restrict__ out, int out_stride, int slots, int top_k,
    int shared_view_base) {
  dgpp_pdl_wait();
  using GR = packq_gemv::Geom<RBits, K, SF>;
  using GS = packq_gemv::Geom<kPackqSharedBits, K, packq_gemv::kScaleBf16G64>;
  extern __shared__ __align__(16) uint16_t sx[];
  if (static_cast<int>(blockIdx.y) >= slots) return;
  const int slot = logical_slot(order);
  if (slot < 0) return;
  const int t = slot / (top_k + 1);
  const int j = slot - t * (top_k + 1);
  const bool shared = j == top_k;
  const int n = shared ? n_shared : n_routed;
  const int n0 = blockIdx.x * (shared ? GS::rows_per_block : GR::rows_per_block);
  if (n0 >= n) return;
  packq_gemv::stage_activations<1>(act + static_cast<size_t>(slot) * act_stride, act_stride,
                                   K, sx);
  __syncthreads();
  float* out_row = out + static_cast<size_t>(slot) * out_stride;
  if (shared) {
    const MoeExpertView v = views[shared_view_base + 2];
    packq_gemv::block_rows<kPackqSharedBits, K, 1, packq_gemv::kScaleBf16G64>(
        v.payload, v.packed_scales, sx, n0, n, out_row, static_cast<size_t>(out_stride));
    return;
  }
  const MoeExpertView v = views[ids[static_cast<size_t>(t) * top_k + j] * 3 + 2];
  packq_gemv::block_rows<RBits, K, 1, SF>(v.payload, v.packed_scales, sx, n0, n, out_row,
                                          static_cast<size_t>(out_stride));
}

// The host path's grouped kernel over packed segments: rows staged four
// at a time, every weight row through the packed core at one width per
// launch (the routed segments' or the shared segment's). The NF4I8
// checkpoint's H32 rotation is the layer's, applied to the gathered
// routed rows once before the launch.
template <int Bits, int K, int SF, typename OutT>
__global__ void moe_grouped_gemv_packq_kernel(const uint16_t* __restrict__ act,
                                              size_t act_stride,
                                              const MoeSegment* __restrict__ segs,
                                              const MoeExpertView* __restrict__ views,
                                              int which, OutT* __restrict__ out,
                                              size_t out_stride, int n,
                                              int rows_per_block) {
  dgpp_pdl_wait();
  using G = packq_gemv::Geom<Bits, K, SF>;
  extern __shared__ __align__(16) uint16_t sx[];
  const MoeSegment seg = segs[blockIdx.y];
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int n0 = blockIdx.x * G::rows_per_block;
  auto stage = [&]<int kRows>(const uint16_t* xr) {
    packq_gemv::stage_activations<kRows>(xr, act_stride, K, sx);
    __syncthreads();
  };
  for (int gi = z0; gi < z1; gi += gemv::kMaxRows) {
    const int rows = min(gemv::kMaxRows, z1 - gi);
    const uint16_t* xr = act + static_cast<size_t>(seg.row0 + gi) * act_stride;
    OutT* o = out + static_cast<size_t>(seg.row0 + gi) * out_stride;
    if (gi > z0) __syncthreads();
    switch (rows) {
      case 4:
        stage.template operator()<4>(xr);
        packq_gemv::block_rows<Bits, K, 4, SF>(v.payload, v.packed_scales, sx, n0, n, o, out_stride);
        break;
      case 3:
        stage.template operator()<3>(xr);
        packq_gemv::block_rows<Bits, K, 3, SF>(v.payload, v.packed_scales, sx, n0, n, o, out_stride);
        break;
      case 2:
        stage.template operator()<2>(xr);
        packq_gemv::block_rows<Bits, K, 2, SF>(v.payload, v.packed_scales, sx, n0, n, o, out_stride);
        break;
      default:
        stage.template operator()<1>(xr);
        packq_gemv::block_rows<Bits, K, 1, SF>(v.payload, v.packed_scales, sx, n0, n, o, out_stride);
        break;
    }
  }
}

// ---- the Mixed346 routed experts (2026-10-09, kMoeInputHadamard32Int8) ----
//
// The slot kernels and the host grouped kernel over expert-view tables
// that MIX forms expert by expert (HawkBearPig/GLM-5.3-Mixed346-GPTQ-H32-
// A8-g128): a converted triple (packed_scale_fmt kPackedScaleBf16G128
// Mixed346, bits 3 / 4 / 6 — gate and up at one width, the recipe's
// contract the layer checks) multiplies the token rows' INT8 codes and
// fp32 scales through the Mixed346 core (packq_a8_gemv.cuh); an "existing"
// expert's baseline triple (format 0, int4 g64) and the shared triple (int8
// g64, view-table entries [shared_view_base, +3)) multiply the plain bf16
// rows through the packed core as before. A block's slot (segment) decides
// its path uniformly from its view, derives its row base from its own
// geometry, and the launcher's grid covers the finest one. Every row's
// arithmetic is its core's, bitwise across the grouped and slot launchers
// and the single-matrix launchers.

template <int K>
struct M346Rows {
  // The mixed launches' row-block unit (2026-10-10): the 4-bit form's rows
  // per block (95 % of the checkpoint's experts, and the int4 form's at
  // every width); a form with more rows a block leaves its surplus blocks
  // at once, one with fewer strides over the grid (the int8 shared slot).
  static constexpr int unit = packq_a8::Geom<4, K>::rows_per_block;
};

// A pair reads a single weight tile. Stable order makes the two input
// and output row distances positive even across holes and intervening
// tokens. Gate and up index by token, down by the original slot.
template <int K, bool Gate, bool Paired>
__global__ __launch_bounds__(gemv::kThreads, (Gate || Paired) ? 3 : 1) void moe_slot_m346_kernel(
    const uint16_t* __restrict__ x, size_t x_stride, const int8_t* __restrict__ codes, size_t code_stride,
    const float* __restrict__ scales, size_t scale_stride, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ order, const MoeExpertView* __restrict__ views, int n_routed, int n_shared,
    std::conditional_t<Gate, uint16_t, float>* __restrict__ out, int out_stride, int top_k, float limit,
    int shared_view_base) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr int S = Mixed346Pairs::routed + 1;
  const int width = Paired ? S : top_k + 1;
  moe_pair::Tile tile;
  if constexpr (Paired) {
    const int p = blockIdx.y;
    if (p >= order[0]) return;
    tile = moe_pair::tile_at<S, true>(order[p + 1], ids, views, shared_view_base);
    x_stride = code_stride = K;
    scale_stride = K / packq_a8::kGroup;
    out_stride = n_routed = n_shared = Gate ? Mixed346Pairs::inter : Mixed346Pairs::hidden;
  } else {
    const int slot = logical_slot(order);
    if (slot < 0) return;
    const bool shared = slot % width == top_k;
    if (shared && !n_shared) return;
    const int base = shared ? shared_view_base : 3 * ids[slot - slot / width];
    tile = {{slot, -1}, views + base};
  }
  const int first = tile.slots[0];
  const bool shared = first % width == width - 1;
  const int n = shared ? n_shared : n_routed;
  const auto& v = tile.expert[Gate ? 0 : 2];
  auto* dst = out + static_cast<size_t>(first) * out_stride;
  auto run = [&]<int Rows>() {
    const int i = Gate ? first / width : first;
    const int delta = Rows == 2 ? (Gate ? tile.slots[1] / width : tile.slots[1]) - i : 1;
    const size_t stride = static_cast<size_t>(out_stride) * (Rows == 2 ? tile.slots[1] - first : 1);
    auto project = [&]<int Bits, bool A8>() {
      constexpr int fmt = packq_gemv::kScaleBf16G64;
      using G = std::conditional_t<A8, packq_a8::Geom<Bits, K>, packq_gemv::Geom<Bits, K, fmt>>;
      const int start = blockIdx.x * G::rows_per_block;
      if (start >= n) return;
      auto* sx = reinterpret_cast<uint16_t*>(smem);
      if constexpr (A8)
        packq_a8::stage_activations<Rows, Bits == 6>(
            reinterpret_cast<const uint8_t*>(codes + i * code_stride), delta * code_stride,
            scales + i * scale_stride, delta * scale_stride, K, smem);
      else
        packq_gemv::stage_activations<Rows>(x + i * x_stride, delta * x_stride, K, sx);
      __syncthreads();
      for (int n0 = start; n0 < n; n0 += gridDim.x * G::rows_per_block) {
        if constexpr (A8) {
          const auto st = packq_a8::staged_of(smem, Rows, K);
          if constexpr (Gate) {
            const auto& up = tile.expert[1];
            float g[Rows], u[Rows];
            packq_a8::warp_row_dots_pair<Bits, K, Rows>(v.payload, v.packed_scales, up.payload, up.packed_scales,
                                                         st, n0, n, g, u);
            bool mine = false;
            const int row = packq_a8::owned_row<Bits, K>(n0, mine);
            if (mine && row < n) {
#pragma unroll
              for (int r = 0; r < Rows; ++r) dst[r * stride + row] = slot_swiglu(g[r], u[r], limit);
            }
          } else {
            packq_a8::block_rows<Bits, K, Rows>(v.payload, v.packed_scales, st, n0, n, dst, stride);
          }
        } else if constexpr (Gate) {
          packq_slot_gate_up_rows<Bits, K, fmt, Rows>(v, tile.expert[1], sx, n0, n, dst, limit, stride);
        } else {
          packq_gemv::block_rows<Bits, K, Rows, fmt>(v.payload, v.packed_scales, sx, n0, n, dst, stride);
        }
      }
    };
    if (shared) project.template operator()<kPackqSharedBits, false>();
    else if (v.packed_scale_fmt != kPackedScaleBf16G128Mixed346) project.template operator()<4, false>();
    else if (v.bits == 4) project.template operator()<4, true>();
    else if (v.bits == 3) project.template operator()<3, true>();
    else project.template operator()<6, true>();
  };
  if constexpr (Paired) {
    if (tile.slots[1] >= 0) return run.template operator()<2>();
  }
  run.template operator()<1>();
}

// The host path's grouped kernel over the ROUTED segments of a Mixed346
// layer: a segment's expert view picks its core — the Mixed346 core at the
// view's width over the rows' int8 codes (act_codes / act_scales, the
// layer's quantized copy of the gathered rows), or the packed int4 core
// over the plain bf16 rows for an existing expert. Rows are staged four
// at a time; the shared segment is not this kernel's (the layer launches
// the packed int8 grouped kernel for it as before).
template <int Bits, int K, int kRows, typename OutT>
__device__ __forceinline__ void a8_grouped_rows(const MoeExpertView& v, const int8_t* __restrict__ aq,
                                                size_t aq_stride, const float* __restrict__ as, size_t as_stride,
                                                int row_first, OutT* __restrict__ o, size_t out_stride, int n,
                                                uint8_t* __restrict__ smem) {
  // The grid is sized by the finest form's rows per block; a block past this
  // form's rows leaves before staging anything (block-uniform).
  constexpr int rpb = packq_a8::Geom<Bits, K>::rows_per_block;
  if (static_cast<int>(blockIdx.x) * rpb >= n) return;
  packq_a8::stage_activations<kRows, Bits == 6>(
      reinterpret_cast<const uint8_t*>(aq + static_cast<size_t>(row_first) * aq_stride), aq_stride,
      as + static_cast<size_t>(row_first) * as_stride, as_stride, K, smem);
  __syncthreads();
  const packq_a8::Staged st = packq_a8::staged_of(smem, kRows, K);
  for (int n0 = blockIdx.x * rpb; n0 < n; n0 += gridDim.x * rpb)
    packq_a8::block_rows<Bits, K, kRows>(v.payload, v.packed_scales, st, n0, n, o, out_stride);
}
template <int K, int kRows, typename OutT>
__device__ __forceinline__ void int4_grouped_rows(const MoeExpertView& v, const uint16_t* __restrict__ a,
                                                  size_t a_stride, int row_first, OutT* __restrict__ o,
                                                  size_t out_stride, int n, uint8_t* __restrict__ smem) {
  constexpr int rpb = packq_gemv::Geom<4, K, packq_gemv::kScaleBf16G64>::rows_per_block;
  if (static_cast<int>(blockIdx.x) * rpb >= n) return;
  uint16_t* sx = reinterpret_cast<uint16_t*>(smem);
  packq_gemv::stage_activations<kRows>(a + static_cast<size_t>(row_first) * a_stride, a_stride, K, sx);
  __syncthreads();
  for (int n0 = blockIdx.x * rpb; n0 < n; n0 += gridDim.x * rpb)
    packq_gemv::block_rows<4, K, kRows, packq_gemv::kScaleBf16G64>(v.payload, v.packed_scales, sx, n0, n, o, out_stride);
}

// Three blocks an SM at the down widths (one piece a lane at 512 to 2048:
// the register budget of 80 holds every width's chain), two at 6144 (the
// four-row 3-bit chain holds a 48-byte piece per staged row).
template <int K, typename OutT>
__global__ __launch_bounds__(gemv::kThreads, K <= 2048 ? 3 : 2) void moe_grouped_gemv_m346_kernel(const uint16_t* __restrict__ a, size_t a_stride,
                                             const int8_t* __restrict__ aq, size_t aq_stride,
                                             const float* __restrict__ as, size_t as_stride,
                                             const MoeSegment* __restrict__ segs,
                                             const MoeExpertView* __restrict__ views, int which,
                                             OutT* __restrict__ out, size_t out_stride, int n, int rows_per_block) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint8_t smem[];
  const MoeSegment seg = segs[blockIdx.y];
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const bool a8 = v.packed_scale_fmt == kPackedScaleBf16G128Mixed346;
  for (int gi = z0; gi < z1; gi += gemv::kMaxRows) {
    const int rows = min(gemv::kMaxRows, z1 - gi);
    const int r0 = seg.row0 + gi;
    OutT* o = out + static_cast<size_t>(r0) * out_stride;
    if (gi > z0) __syncthreads();
#define DGPP_M346_ROWS(R)                                                                                   \
  if (!a8) int4_grouped_rows<K, R, OutT>(v, a, a_stride, r0, o, out_stride, n, smem);                       \
  else if (v.bits == 3) a8_grouped_rows<3, K, R, OutT>(v, aq, aq_stride, as, as_stride, r0, o, out_stride, n, smem); \
  else if (v.bits == 4) a8_grouped_rows<4, K, R, OutT>(v, aq, aq_stride, as, as_stride, r0, o, out_stride, n, smem); \
  else a8_grouped_rows<6, K, R, OutT>(v, aq, aq_stride, as, as_stride, r0, o, out_stride, n, smem)
    switch (rows) {
      case 4: DGPP_M346_ROWS(4); break;
      case 3: DGPP_M346_ROWS(3); break;
      case 2: DGPP_M346_ROWS(2); break;
      default: DGPP_M346_ROWS(1); break;
    }
#undef DGPP_M346_ROWS
  }
}

// The Mixed346 kernels' dynamic shared memory: the plain paths' bf16 rows
// or the core's staged codes and swap tiles, whichever is larger, for every
// row count up to `rows` (the grouped kernel stages 1..4 rows per block
// from one launch; the one-row form's two-slot swap tile is the larger
// region at the 6144 width).
size_t m346_smem_bytes(int rows, int k) {
  size_t bytes = gemv::smem_bytes(rows, k);
  for (int r = 1; r <= rows; ++r) {
    const size_t a8 = packq_a8::smem_bytes(r, k);
    if (a8 > bytes) bytes = a8;
  }
  return bytes;
}

void check_m346_args(const void* x, const void* xq, const void* xs, const int32_t* ids, const MoeExpertView* views,
                     const void* out, int n_routed, int k, int n_shared, int shared_view_base, const char* who) {
  if (!x || !xq || !xs || !ids || !views || !out) throw std::invalid_argument(std::string(who) + ": null pointer");
  if (n_routed <= 0 || k <= 0 || n_shared < 0) throw std::invalid_argument(std::string(who) + ": degenerate dims");
  if (!packq_a8::k_compiled(k) || !packq_a8::k_supported(k) || !packq_gemv::k_supported_bits(4, k) ||
      !packq_gemv::k_supported_bits(kPackqSharedBits, k) || !packq_gemv::k_compiled(k) || !gemv::smem_fits(1, k) ||
      m346_smem_bytes(1, k) > gemv::kMaxSmemBytes)
    throw std::invalid_argument(std::string(who) + ": k must be a multiple of 128 in the Mixed346 core's compiled set");
  if (reinterpret_cast<uintptr_t>(xq) % 16 != 0)
    throw std::invalid_argument(std::string(who) + ": the activation codes must be 16-byte aligned");
  if (n_shared > 0 && shared_view_base < 0)
    throw std::invalid_argument(std::string(who) + ": a packed table carries its shared expert in the view table");
}

template <bool Gate>
void launch_m346_slots(const uint16_t* x, size_t x_stride, const int8_t* codes, size_t code_stride,
                       const float* scales, size_t scale_stride, const int32_t* ids, const int32_t* order,
                       const MoeExpertView* views, int n, int k, int n_shared,
                       std::conditional_t<Gate, uint16_t, float>* out, int out_stride, int slots,
                       int top_k, float limit, cudaStream_t stream, int shared_view_base, bool paired) {
  constexpr auto who = Gate ? "launch_moe_slot_gate_up_swiglu_m346" : "launch_moe_slot_down_m346";
  check_m346_args(x, codes, scales, ids, views, out, n, k, n_shared, shared_view_base, who);
  if (slots <= 0) return;
  if (code_stride % 16 != 0 || code_stride < static_cast<size_t>(k) ||
      scale_stride < static_cast<size_t>(k / packq_a8::kGroup))
    throw std::invalid_argument(std::string(who) + ": code / scale row strides");

  auto launch = [&]<int K, bool Paired>() {
    const int rows = std::max(n, n_shared);
    const dim3 grid((rows + M346Rows<K>::unit - 1) / M346Rows<K>::unit, slots);
    const auto bytes = m346_smem_bytes(Paired ? 2 : 1, K);
    moe_slot_m346_kernel<K, Gate, Paired><<<grid, gemv::kThreads, bytes, stream>>>(
        x, x_stride, codes, code_stride, scales, scale_stride, ids, order, views, n, n_shared, out, out_stride,
        top_k, limit, shared_view_base);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (paired) {
    constexpr int K = Gate ? Mixed346Pairs::hidden : Mixed346Pairs::inter;
    constexpr int N = Gate ? Mixed346Pairs::inter : Mixed346Pairs::hidden;
    if (!order || k != K || n != N || n_shared != N || top_k != Mixed346Pairs::routed ||
        x_stride != K || code_stride != K || scale_stride != K / packq_a8::kGroup || out_stride != N ||
        m346_smem_bytes(2, K) > gemv::kMaxSmemBytes)
      throw std::invalid_argument(std::string(who) + ": invalid pair geometry or missing descriptors");
    return launch.template operator()<K, true>();
  }
  packq_a8::dispatch_k(k, [&](auto kc) {
    constexpr int K = decltype(kc)::value;
    if constexpr (packq_a8::k_supported(K) && packq_gemv::k_supported<4>(K) &&
                  packq_gemv::k_supported<kPackqSharedBits>(K))
      launch.template operator()<K, false>();
    else
      throw std::invalid_argument(std::string(who) + ": k outside the cores' contract");
  });
}

}  // namespace (the packed section)
}  // namespace (the slot kernels)

MoePairKernel select_moe_int4_pairs(int tokens, int routed, int hidden, int inter, int bits, int scale_fmt) {
  if (bits == 4 && scale_fmt == kPackedScaleF16G128 && tokens >= 4 && routed == 10 &&
      hidden == 2560 && inter == 640)
    return &launch_int4_pairs<11, 2560, 640>;
  return nullptr;
}

void launch_moe_slot_gate_up_swiglu_m346(const uint16_t* x, size_t x_stride, const int8_t* x_codes,
                                         size_t x_code_stride, const float* x_scales, size_t x_scale_stride,
                                         const int32_t* ids, const int32_t* order, const MoeExpertView* views,
                                         int n_routed, int k_routed, int n_shared, uint16_t* act, int act_stride,
                                         int slots, int top_k, float limit, cudaStream_t stream,
                                         int shared_view_base, bool paired) {
  launch_m346_slots<true>(x, x_stride, x_codes, x_code_stride, x_scales, x_scale_stride, ids, order, views,
                          n_routed, k_routed, n_shared, act, act_stride, slots, top_k, limit, stream,
                          shared_view_base, paired);
}

void launch_moe_slot_down_m346(const uint16_t* act, size_t act_stride, const int8_t* act_codes,
                               size_t act_code_stride, const float* act_scales, size_t act_scale_stride,
                               const int32_t* ids, const int32_t* order, const MoeExpertView* views, int n_routed,
                               int k_routed, int n_shared, float* out, int out_stride, int slots, int top_k,
                               cudaStream_t stream, int shared_view_base, bool paired) {
  launch_m346_slots<false>(act, act_stride, act_codes, act_code_stride, act_scales, act_scale_stride, ids, order,
                           views, n_routed, k_routed, n_shared, out, out_stride, slots, top_k, 0.f, stream,
                           shared_view_base, paired);
}

template <typename OutT>
void launch_moe_grouped_gemv_m346(const uint16_t* act, size_t act_stride, const int8_t* act_codes,
                                  size_t act_code_stride, const float* act_scales, size_t act_scale_stride,
                                  const MoeSegment* segs, int n_segs, int max_rows, int rows_per_block,
                                  const MoeExpertView* views, int which, OutT* out, size_t out_stride, int n, int k,
                                  cudaStream_t stream) {
  if (n_segs <= 0 || max_rows <= 0 || n <= 0) return;
  if (!act || !act_codes || !act_scales || !segs || !views || !out)
    throw std::invalid_argument("launch_moe_grouped_gemv_m346: null pointer");
  if (which < 0 || which > 2) throw std::invalid_argument("launch_moe_grouped_gemv_m346: projection index");
  if (!packq_a8::k_compiled(k) || !packq_a8::k_supported(k) || !packq_gemv::k_supported_bits(4, k) ||
      !packq_gemv::k_compiled(k) || !gemv::smem_fits(gemv::kMaxRows, k) ||
      m346_smem_bytes(gemv::kMaxRows, k) > gemv::kMaxSmemBytes)
    throw std::invalid_argument("launch_moe_grouped_gemv_m346: k must be a multiple of 128 in the compiled set");
  if (reinterpret_cast<uintptr_t>(act_codes) % 16 != 0 || act_code_stride % 16 != 0 ||
      act_code_stride < static_cast<size_t>(k) || act_scale_stride < static_cast<size_t>(k / packq_a8::kGroup))
    throw std::invalid_argument("launch_moe_grouped_gemv_m346: code / scale row strides");
  if (n_segs > 65535) throw std::invalid_argument("launch_moe_grouped_gemv_m346: too many segments");
  const int rpb = rows_per_block > 0 ? rows_per_block : max_rows;
  packq_a8::dispatch_k(k, [&](auto kc) {
    constexpr int K = decltype(kc)::value;
    if constexpr (packq_a8::k_supported(K) && packq_gemv::k_supported<4>(K)) {
      const dim3 grid((n + M346Rows<K>::unit - 1) / M346Rows<K>::unit, n_segs, (max_rows + rpb - 1) / rpb);
      moe_grouped_gemv_m346_kernel<K, OutT><<<grid, gemv::kThreads, m346_smem_bytes(gemv::kMaxRows, K), stream>>>(
          act, act_stride, act_codes, act_code_stride, act_scales, act_scale_stride, segs, views, which, out,
          out_stride, n, rpb);
      DGPP_CUDA_OK(cudaGetLastError());
    } else {
      throw std::invalid_argument("launch_moe_grouped_gemv_m346: k outside the cores' contract");
    }
  });
}

void launch_moe_grouped_gemv_m346_bf16(const uint16_t* act, size_t act_stride, const int8_t* act_codes,
                                       size_t act_code_stride, const float* act_scales, size_t act_scale_stride,
                                       const MoeSegment* segs, int n_segs, int max_rows, int rows_per_block,
                                       const MoeExpertView* views, int which, uint16_t* out, size_t out_stride,
                                       int n, int k, cudaStream_t stream) {
  launch_moe_grouped_gemv_m346<uint16_t>(act, act_stride, act_codes, act_code_stride, act_scales, act_scale_stride,
                                         segs, n_segs, max_rows, rows_per_block, views, which, out, out_stride, n, k,
                                         stream);
}
void launch_moe_grouped_gemv_m346_f32(const uint16_t* act, size_t act_stride, const int8_t* act_codes,
                                      size_t act_code_stride, const float* act_scales, size_t act_scale_stride,
                                      const MoeSegment* segs, int n_segs, int max_rows, int rows_per_block,
                                      const MoeExpertView* views, int which, float* out, size_t out_stride, int n,
                                      int k, cudaStream_t stream) {
  launch_moe_grouped_gemv_m346<float>(act, act_stride, act_codes, act_code_stride, act_scales, act_scale_stride,
                                      segs, n_segs, max_rows, rows_per_block, views, which, out, out_stride, n, k,
                                      stream);
}

namespace {
namespace {

void check_packq_slot_args(const void* x, const int32_t* ids, const MoeExpertView* views,
                           const void* out, int n_routed, int k_routed, int routed_bits,
                           int n_shared, int shared_bits, int shared_view_base,
                           int routed_scale_fmt, const char* who) {
  if (!x || !ids || !views || !out)
    throw std::invalid_argument(std::string(who) + ": null pointer");
  if (n_routed <= 0 || k_routed <= 0 || n_shared < 0)
    throw std::invalid_argument(std::string(who) + ": degenerate dims");
  if (routed_bits != 4 && routed_bits != 8)
    throw std::invalid_argument(std::string(who) + ": the routed code width must be 4 or 8");
  if (!packq_gemv::scale_fmt_known(routed_scale_fmt))
    throw std::invalid_argument(std::string(who) + ": unknown routed packed scale format");
  if (!packq_gemv::k_supported_bits(routed_bits, k_routed, routed_scale_fmt) ||
      !packq_gemv::sf_compiled(routed_scale_fmt, k_routed) || !gemv::smem_fits(1, k_routed))
    throw std::invalid_argument(
        std::string(who) +
        ": routed k must be a multiple of the scale group in the packed core's compiled set");
  if (n_shared == 0) return;
  // The shared expert rides the routed K through the view table at the
  // shared width (the fp8 launch-argument form is not a packed table's).
  if (shared_view_base < 0)
    throw std::invalid_argument(std::string(who) + ": a packed table carries its shared expert in the view table");
  if (shared_bits != kPackqSharedBits)
    throw std::invalid_argument(std::string(who) + ": the packed shared expert is int8");
  if (!packq_gemv::k_supported_bits(kPackqSharedBits, k_routed))
    throw std::invalid_argument(std::string(who) + ": the shared expert's k exceeds the int8 core's budget");
}

template <typename OutT>
void launch_moe_grouped_gemv_packq(const uint16_t* act, size_t act_stride,
                                   const MoeSegment* segs, int n_segs, int max_rows,
                                   int rows_per_block, const MoeExpertView* views,
                                   int which, OutT* out, size_t out_stride, int n,
                                   int k, int bits, int scale_fmt, cudaStream_t stream) {
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped gemv packq: null pointer");
  if (!packq_gemv::scale_fmt_known(scale_fmt))
    throw std::invalid_argument("moe grouped gemv packq: unknown packed scale format");
  if (!packq_gemv::k_supported_bits(bits, k, scale_fmt) || !packq_gemv::sf_compiled(scale_fmt, k))
    throw std::invalid_argument(
        "moe grouped gemv packq: k must be a multiple of the scale group in the packed core's compiled set");
  if (!gemv::smem_fits(gemv::kMaxRows, k))
    throw std::invalid_argument("moe grouped gemv packq: k exceeds the smem budget");
  if (max_rows <= 0)
    throw std::invalid_argument("moe grouped gemv packq: max_rows must be positive");
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) / rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  packq_gemv::dispatch_sf(scale_fmt, [&](auto sfc) {
    constexpr int SF = decltype(sfc)::value;
    packq_gemv::dispatch_bits(bits, [&](auto bc) {
      constexpr int Bits = decltype(bc)::value;
      packq_gemv::dispatch_k(k, [&](auto kc) {
        constexpr int K = decltype(kc)::value;
        if constexpr (packq_gemv::k_supported<Bits, SF>(K) && packq_gemv::sf_compiled(SF, K)) {
          constexpr int rpb = packq_gemv::Geom<Bits, K, SF>::rows_per_block;
          const dim3 grid((n + rpb - 1) / rpb, static_cast<unsigned>(n_segs), z_ext);
          moe_grouped_gemv_packq_kernel<Bits, K, SF, OutT>
              <<<grid, fp8_gemv::kThreads, gemv::smem_bytes(gemv::kMaxRows, K), stream>>>(
                  act, act_stride, segs, views, which, out, out_stride, n, rows_per_block);
          DGPP_CUDA_OK(cudaGetLastError());
        } else {
          throw std::invalid_argument(
              "moe grouped gemv packq: K is outside the scale format's compiled set or the width's chunk budget");
        }
      });
    });
  });
}

}  // namespace

// ---- the fp4 grouped tensor-core kernel (docs/nvfp4_plan.md §3.4) --------
// The fp8 tile kernel's structure — mma_tile's 128 x 64 x 64 stages, the
// same activation tile and the same ascending-k16 bf16 mma.sync chain —
// with the weight tile decoded from the NVFP4 triple: thread t holds 16
// consecutive k of n-row t/4, one 8-byte load of codes and one scale byte
// (the row's group-16 scale for those k), decoded as e2m1(code) x scale,
// which is EXACT in bf16 (§3.1: <= 6 significant bits), so unlike the fp8
// tile no rounding happens before the MMA; the tensor's global scale
// divides the finished dot once in the epilogue, as the fp4 GEMV core
// does. The dense form (segs == nullptr) is the same kernel over one
// matrix; the grouped form is bitwise the dense form per segment
// (glm_moe_test pins it) — the two differ from the fp4 GEMV core only by
// the fp32 summation order.
__device__ __forceinline__ float e4m3_x16384(uint8_t s) {
  const __half_raw h =
      __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3);
  return __half2float(__half(h)) * 16384.f;
}

// The first fp4 tile kernel, kept as the TILE REFERENCE the
// dense launcher runs and glm_moe_test pins the pipelined grouped kernel
// against bitwise: mma_tile's shape, one synchronous stage at a time.
// kSkip (the bench's decomposition, never dispatched): 1 skips the weight
// loads, 2 the activation loads, 3 both — the stage's load latency vs its
// decode + barrier + MMA floor.
template <typename OutT, int BM_T = mma_tile::BM, int BN_T = mma_tile::BN,
          int BK_T = mma_tile::BK, int kMinBlocks = 3, int kSkip = 0>
__global__ __launch_bounds__(mma_tile::kThreads, kMinBlocks) void moe_grouped_mma_fp4_ref_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int rows_per_block, MoeSegment dense_seg, MoeExpertView dense_view) {
  dgpp_pdl_wait();
  using namespace mma_tile;
  constexpr int BM = BM_T;
  constexpr int BN = BN_T;               // 64 (the reference) or 128
  constexpr int BK = BK_T;               // 64 (the reference) or 32
  constexpr int BK_PAD = BK + 8;
  static_assert(BK % 16 == 0 && BK <= 64, "a stage is one or more scale groups");
  // Warps: BM = 128 -> 8 (m16) x 1 over BN; BM = 64 -> 4 (m16) x 2 (BN/2 each).
  constexpr int kWm = BM / 16, kWn = 8 / kWm, kFrag = BN / (8 * kWn);
  __shared__ __align__(16) uint16_t sA[BM][BK_PAD];
  __shared__ __align__(16) uint16_t sB[BN][BK_PAD];
  const MoeSegment seg = segs != nullptr ? segs[blockIdx.y] : dense_seg;
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v =
      segs != nullptr ? views[seg.expert * 3 + which] : dense_view;
  const float g = *v.fp4_global;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const size_t payload_stride = static_cast<size_t>(k) / 2;   // bytes per row
  const size_t scale_stride = static_cast<size_t>(k) / kFp4Group;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int wm = warp % kWm, wn = warp / kWm;
  const int r = lane / 4;
  const int cc = (lane % 4) * 2;
  // The weight tile's load geometry: thread t decodes 16 consecutive k of
  // n-row t/4 (64 rows x 4 groups = 256 threads; 8 code bytes + 1 scale).
  constexpr int kGroupsPerRow = BK / 16;   // 16-code groups per row per stage
  constexpr int kGroupsPerThread = (BN * kGroupsPerRow + kThreads - 1) / kThreads;  // 1 or 2
  static_assert((BN * kGroupsPerRow) % kThreads == 0 || BN * kGroupsPerRow < kThreads,
                "groups spread evenly over the threads");

  for (int m0 = z0; m0 < z1; m0 += BM) {
    const int m_rows = min(BM, z1 - m0);
    float acc[kFrag][4];
#pragma unroll
    for (int j = 0; j < kFrag; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int k0 = 0; k0 < k; k0 += BK) {
      // Weight tile: 16 codes x the group's scale, exact bf16; zero outside
      // [n, k) (k is a multiple of 16, so a group is in or out whole).
#pragma unroll
      for (int gi = 0; gi < kGroupsPerThread; ++gi) {
  dgpp_pdl_wait();
        const int g = static_cast<int>(threadIdx.x) + gi * kThreads;
        const int b_row = g / kGroupsPerRow, b_kq = (g % kGroupsPerRow) * 16;
        if (b_row >= BN) break;
        const int gn = n0 + b_row, gk = k0 + b_kq;
        uint32_t packed[8];
        if (gn < n && gk < k) {
          const uint2 raw = (kSkip & 1) ? make_uint2(0x12345678u ^ gk, 0x9abcdef0u ^ gn)
                                        : *reinterpret_cast<const uint2*>(
                                              v.payload + static_cast<size_t>(gn) * payload_stride + gk / 2);
          const float s = e4m3_x16384(
              (kSkip & 1) ? static_cast<uint8_t>(0x38)
                          : v.fp4_scales[static_cast<size_t>(gn) * scale_stride + gk / kFp4Group]);
          const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
          for (int q = 0; q < 2; ++q) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t byte = (words[q] >> (8 * j)) & 0xFFu;
              const uint16_t lo =
                  float_to_bf16_bits(fp4_gemv::e2m1_scaled(byte & 0xFu) * s);
              const uint16_t hi =
                  float_to_bf16_bits(fp4_gemv::e2m1_scaled(byte >> 4) * s);
              packed[q * 4 + j] =
                  static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) packed[i] = 0u;
        }
        uint4* dst = reinterpret_cast<uint4*>(&sB[b_row][b_kq]);
        dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
      }
      // Activation tile: rows of this m-tile, zero-filled past the segment
      // and past k (16-byte loads when the rows are 16-byte aligned).
      for (int i = static_cast<int>(threadIdx.x); i < BM * (BK / 8); i += kThreads) {
        const int mm = i / (BK / 8), kq = (i % (BK / 8)) * 8;
        const int gk = k0 + kq;
        uint4 val = make_uint4(0, 0, 0, 0);
        if ((kSkip & 2) && mm < m_rows) {
          val = make_uint4(0x3f803f80u ^ gk, 0x3f803f80u, 0x3f803f80u ^ mm, 0x3f803f80u);
        } else if (mm < m_rows) {
          const int srow = seg.row0 + m0 + mm;
          const uint16_t* row =
              act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) *
                        act_stride;
          if (act_vec != 0 && gk + 8 <= k) {
            val = *reinterpret_cast<const uint4*>(row + gk);
          } else {
            uint16_t e[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) e[h] = gk + h < k ? row[gk + h] : 0;
            val = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                             e[4] | (e[5] << 16), e[6] | (e[7] << 16));
          }
        }
        *reinterpret_cast<uint4*>(&sA[mm][kq]) = val;
      }
      __syncthreads();

      // A warp whose 16 rows are all past the segment's end has nothing to
      // accumulate (its rows are never stored): skip the MMAs, keep the
      // loads and barriers. Warp-uniform; the ragged tail of a segment no
      // longer costs a full tile of tensor work (2026-09-08: at ~57 rows
      // per expert the 128-row tile was 55 % zero rows).
      const bool warp_live = (kSkip & 4) == 0 && wm * 16 < m_rows;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        if (!warp_live) break;
        const int ar = wm * 16 + r;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[ar][kk + cc]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[ar + 8][kk + cc]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[ar][kk + cc + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[ar + 8][kk + cc + 8]);
#pragma unroll
        for (int j = 0; j < kFrag; ++j) {
          const int bn = wn * (kFrag * 8) + j * 8 + r;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + cc]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[bn][kk + cc + 8]);
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
      __syncthreads();  // tile reads done before the next stage overwrites
    }

    // Epilogue: per warp a [16 x 64] slice; the thread holds rows r, r+8
    // and columns cc, cc+1 of each n8 fragment. The global scale divides
    // the finished dot once (the only inexact step of the formula).
    const int row_lo = wm * 16 + r;
#pragma unroll
    for (int j = 0; j < kFrag; ++j) {
      const int gn = n0 + wn * (kFrag * 8) + j * 8 + cc;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gn + col_off < n)
          fp8_gemv::store_dot(
              out + static_cast<size_t>(seg.row0 + m0 + mm) * out_stride + gn + col_off,
              __fdiv_rn(val, g));
      };
      st(0, 0, acc[j][0]);
      st(0, 1, acc[j][1]);
      st(8, 0, acc[j][2]);
      st(8, 1, acc[j][3]);
    }
  }
}

// ---- the pipelined fp4 tile kernel (phase 5, 2026-09-08) -----------------
// nsys on the 2,048-token prefill put the tile kernels at a third of the
// read floor: with 64-wide n-tiles the activation tile was re-read once
// per n-tile (8x for gate/up, 64x for the down), the stages ran load ->
// sync -> mma -> sync with nothing in flight, and a 128-row m-tile was more
// than half padding at ~57 rows per expert. This kernel: 64 x 128 tiles
// over 32-deep stages (eight warps as 4 m16 x 2 n64), the activation tile
// fetched by 16-byte cp.async into a two-stage shared-memory ring while the
// previous stage multiplies, the next stage's weight codes (8 bytes + one
// scale byte per thread) loaded into registers ahead of the MMA and decoded
// after it. Every output element is still the same ascending-k16 mma.sync
// chain over the same exact bf16 weights, so the outputs are bitwise the
// reference kernel's (the gate). One __syncthreads per stage.
namespace fp4_tile {
constexpr int BM = 64;
constexpr int BN = 128;
constexpr int BK = 32;               // two scale groups per row per stage
constexpr int BK_PAD = BK + 8;       // u16 pad: 80-byte rows, conflict-free
constexpr int kThreads = 256;
constexpr int kStages = 2;
static_assert(BM * (BK / 8) == kThreads, "one 16-byte activation chunk per thread");
static_assert(BN * (BK / 16) == kThreads, "one 16-code group per thread");
static_assert(BK_PAD * 2 % 16 == 0, "16-byte aligned smem rows");

__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, int src_bytes) {
  const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :
               : "r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::);
}

// Decode 16 codes (two words) at scale s (times 2^14) into eight packed
// bf16 pairs, exact.
__device__ __forceinline__ void decode16(uint32_t w0, uint32_t w1, float s,
                                         uint32_t (&packed)[8]) {
  const uint32_t words[2] = {w0, w1};
#pragma unroll
  for (int q = 0; q < 2; ++q) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t byte = (words[q] >> (8 * j)) & 0xFFu;
      const uint16_t lo = float_to_bf16_bits(fp4_gemv::e2m1_scaled(byte & 0xFu) * s);
      const uint16_t hi = float_to_bf16_bits(fp4_gemv::e2m1_scaled(byte >> 4) * s);
      packed[q * 4 + j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
  }
}
}  // namespace fp4_tile

template <typename OutT>
__global__ __launch_bounds__(fp4_tile::kThreads) void moe_grouped_mma_fp4_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int rows_per_block) {
  dgpp_pdl_wait();
  using namespace fp4_tile;
  __shared__ __align__(16) uint16_t sA[kStages][BM][BK_PAD];
  __shared__ __align__(16) uint16_t sB[kStages][BN][BK_PAD];
  const MoeSegment seg = segs[blockIdx.y];
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const float g = *v.fp4_global;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const size_t payload_stride = static_cast<size_t>(k) / 2;
  const size_t scale_stride = static_cast<size_t>(k) / kFp4Group;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int wm = warp % 4, wn = warp / 4;  // m16 block, n64 half
  const int r = lane / 4, cc = (lane % 4) * 2;
  // Weight tile geometry: thread t holds 16 codes of n-row t/2, half t%2.
  const int b_row = tid / 2, b_kq = (tid % 2) * 16;
  const int gn = n0 + b_row;
  const bool b_row_ok = gn < n;
  const uint8_t* b_src = v.payload + static_cast<size_t>(b_row_ok ? gn : 0) * payload_stride;
  const uint8_t* b_scale = v.fp4_scales + static_cast<size_t>(b_row_ok ? gn : 0) * scale_stride;
  // Activation tile geometry: thread t copies 8 elements of m-row t/4.
  const int a_row = tid / 4, a_kq = (tid % 4) * 8;
  const int stages = (k + BK - 1) / BK;

  for (int m0 = z0; m0 < z1; m0 += BM) {
    const int m_rows = min(BM, z1 - m0);
    const uint16_t* a_src = act;  // the row this thread copies (or the base, zero-filled)
    const bool a_row_ok = a_row < m_rows;
    if (a_row_ok) {
      const int srow = seg.row0 + m0 + a_row;
      a_src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride;
    }
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    // Stage s's activation chunk: cp.async when the rows are 16-byte
    // aligned, a plain copy otherwise (the fallback keeps every input legal).
    auto issue_a = [&](int s, int buf) {
      const int gk = s * BK + a_kq;
      const bool in = a_row_ok && gk < k;  // k % 8 == 0: a chunk is in or out whole
      uint16_t* dst = &sA[buf][a_row][a_kq];
      if (act_vec != 0) {
        cp_async_16(dst, in ? a_src + gk : act, in ? 16 : 0);
      } else {
        uint16_t e[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) e[h] = in ? a_src[gk + h] : static_cast<uint16_t>(0);
        *reinterpret_cast<uint4*>(dst) =
            make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16), e[4] | (e[5] << 16),
                       e[6] | (e[7] << 16));
      }
    };
    auto load_b = [&](int s, uint32_t& w0, uint32_t& w1, uint8_t& sc) {
      const int gk = s * BK + b_kq;
      if (b_row_ok && gk < k) {
        const uint2 raw = *reinterpret_cast<const uint2*>(b_src + gk / 2);
        w0 = raw.x;
        w1 = raw.y;
        sc = b_scale[gk / kFp4Group];
      } else {
        w0 = w1 = 0u;
        sc = 0;  // e4m3 zero: the codes decode to 0 either way
      }
    };
    auto store_b = [&](int buf, uint32_t w0, uint32_t w1, uint8_t sc) {
      uint32_t packed[8];
      decode16(w0, w1, e4m3_x16384(sc), packed);
      uint4* dst = reinterpret_cast<uint4*>(&sB[buf][b_row][b_kq]);
      dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    };

    // Prologue: stage 0 in flight, decoded, visible.
    uint32_t bw0, bw1;
    uint8_t bsc;
    issue_a(0, 0);
    cp_async_commit();
    load_b(0, bw0, bw1, bsc);
    cp_async_wait_all();
    store_b(0, bw0, bw1, bsc);
    __syncthreads();

    for (int s = 0; s < stages; ++s) {
      const int buf = s % kStages;
      const bool more = s + 1 < stages;
      if (more) {
        issue_a(s + 1, (s + 1) % kStages);
        cp_async_commit();
        load_b(s + 1, bw0, bw1, bsc);
      }
      const bool warp_live = wm * 16 < m_rows;  // all-padding rows: no MMA
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        if (!warp_live) break;
        const int ar = wm * 16 + r;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[buf][ar][kk + cc]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[buf][ar + 8][kk + cc]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[buf][ar][kk + cc + 8]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[buf][ar + 8][kk + cc + 8]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int bn = wn * 64 + j * 8 + r;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[buf][bn][kk + cc]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[buf][bn][kk + cc + 8]);
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
      if (more) {
        cp_async_wait_all();
        store_b((s + 1) % kStages, bw0, bw1, bsc);
      }
      __syncthreads();  // stage s+1 visible; everyone past stage s's reads
    }

    // Epilogue: the warp's [16 x 64] slice; ÷g once per finished dot.
    const int row_lo = wm * 16 + r;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int gcol = n0 + wn * 64 + j * 8 + cc;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gcol + col_off < n)
          fp8_gemv::store_dot(
              out + static_cast<size_t>(seg.row0 + m0 + mm) * out_stride + gcol + col_off,
              __fdiv_rn(val, g));
      };
      st(0, 0, acc[j][0]);
      st(0, 1, acc[j][1]);
      st(8, 0, acc[j][2]);
      st(8, 1, acc[j][3]);
    }
  }
}

void check_fp4_mma_shape(int k, const char* who, int fp4_group = kFp4Group);

// ---- the three-stage fp4 tile kernel (phase 5, 2026-09-08) ----------------
// The reference's shape (128 x 64 x 64, eight warps x m16, the padding
// warps skipping their MMAs) with the operand loads two stages ahead of
// the multiply: a three-slot ring in shared memory holds, per stage, the
// activation tile (cp.async, 16 bytes per copy) and the raw fp4 codes and
// scales of the weight tile (cp.async, 8 and 4 bytes); the codes are
// decoded out of the ring into a double-buffered bf16 tile just before
// their stage multiplies. The decomposition that motivated it: the
// synchronous kernel's launch was 58 % MMA + decode + barriers and the
// rest un-overlapped loads. Same decode, same ascending-k16 mma chain: the
// outputs are bitwise the reference's. Dynamic shared memory (~73 KB, one
// block per SM), opted in by the launcher.
namespace fp4_pipe3 {
constexpr int BM = 128, BN = 64, BK = 64, BK_PAD = BK + 8;
constexpr int kThreads = 256, kStages = 3;
constexpr int kGroupsPerRow = BK / 16;               // 4 scale groups per row per stage
constexpr int kGroups = BN * kGroupsPerRow;          // 256: one per thread
constexpr size_t kABytes = size_t(BM) * BK_PAD * 2;  // 18,432
constexpr size_t kCodeBytes = size_t(BN) * BK / 2;   // 2,048
constexpr size_t kScaleBytes = size_t(BN) * kGroupsPerRow;  // 256
constexpr size_t kRawBytes = kCodeBytes + kScaleBytes;
constexpr size_t kBBytes = size_t(BN) * BK_PAD * 2;  // 9,216 (decoded)
constexpr size_t kSmem = kStages * (kABytes + kRawBytes) + 2 * kBBytes;
static_assert(kGroups == kThreads, "one 16-code group per thread per stage");
static_assert(BM * (BK / 8) == 4 * kThreads, "four activation chunks per thread");

__device__ __forceinline__ void cp_async(void* smem, const void* gmem, int bytes, int src_bytes) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  if (bytes == 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gmem), "r"(src_bytes));
  else if (bytes == 8)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(gmem), "r"(src_bytes));
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
}  // namespace fp4_pipe3

template <typename OutT>
__global__ __launch_bounds__(fp4_pipe3::kThreads, 1) void moe_grouped_mma_fp4_pipe3_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int rows_per_block) {
  dgpp_pdl_wait();
  using namespace fp4_pipe3;
  extern __shared__ __align__(16) uint8_t smem[];
  uint16_t* sA = reinterpret_cast<uint16_t*>(smem);                       // [kStages][BM][BK_PAD]
  uint8_t* sRaw = smem + kStages * kABytes;                                // [kStages][codes | scales]
  uint16_t* sB = reinterpret_cast<uint16_t*>(sRaw + kStages * kRawBytes);  // [2][BN][BK_PAD]
  const MoeSegment seg = segs[blockIdx.y];
  const int z0 = static_cast<int>(blockIdx.z) * rows_per_block;
  if (z0 >= seg.rows) return;
  const int z1 = min(seg.rows, z0 + rows_per_block);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const float g = *v.fp4_global;
  const int n0 = static_cast<int>(blockIdx.x) * BN;
  const size_t payload_stride = static_cast<size_t>(k) / 2;
  const size_t scale_stride = static_cast<size_t>(k) / kFp4Group;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int r = lane / 4, cc = (lane % 4) * 2;
  // Weight tile: thread t -> n-row t/4, group t%4 (16 codes = 8 bytes, 1 scale byte;
  // the scales of a row's four groups are one 4-byte copy by the t%4 == 0 thread).
  const int b_row = tid / kGroupsPerRow, b_g = tid % kGroupsPerRow;
  const int gn = n0 + b_row;
  const bool b_ok = gn < n;
  const uint8_t* b_codes = v.payload + static_cast<size_t>(b_ok ? gn : 0) * payload_stride;
  const uint8_t* b_scales = v.fp4_scales + static_cast<size_t>(b_ok ? gn : 0) * scale_stride;
  const int stages = (k + BK - 1) / BK;

  for (int m0 = z0; m0 < z1; m0 += BM) {
    const int m_rows = min(BM, z1 - m0);
    const bool warp_live = warp * 16 < m_rows;
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    // Stage s into ring slot `slot`: the activation chunks (16 bytes each,
    // four per thread: rows tid/8 + 32i, 8-element chunk tid%8) and the
    // weight tile's raw codes and scales. Absent rows and k past the end
    // arrive as zeros (src-size 0). A misaligned activation base takes a
    // plain copy (the rows would not be 16-byte aligned for cp.async).
    auto issue = [&](int s, int slot) {
      const int k0 = s * BK;
      uint16_t* a = sA + static_cast<size_t>(slot) * BM * BK_PAD;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int mm = tid / 8 + 32 * i, kq = (tid % 8) * 8;
        const int gk = k0 + kq;
        const bool in = mm < m_rows && gk < k;
        uint16_t* dst = a + static_cast<size_t>(mm) * BK_PAD + kq;
        const uint16_t* src = act;
        if (in) {
          const int srow = seg.row0 + m0 + mm;
          src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride + gk;
        }
        if (act_vec != 0) {
          cp_async(dst, src, 16, in ? 16 : 0);
        } else {
          uint16_t e[8];
#pragma unroll
          for (int h = 0; h < 8; ++h) e[h] = in ? src[h] : static_cast<uint16_t>(0);
          *reinterpret_cast<uint4*>(dst) = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                                                      e[4] | (e[5] << 16), e[6] | (e[7] << 16));
        }
      }
      uint8_t* raw = sRaw + static_cast<size_t>(slot) * kRawBytes;
      const int gk = k0 + b_g * 16;
      const bool in = b_ok && gk < k;  // k % 16 == 0: a group is in or out whole
      cp_async(raw + static_cast<size_t>(b_row) * (BK / 2) + b_g * 8,
               in ? b_codes + gk / 2 : v.payload, 8, in ? 8 : 0);
      if (b_g == 0) {
        // The row's four scale bytes: whole when all four groups are in, else
        // byte by byte is not possible with cp.async — the tail stage of a k
        // that is not a multiple of 64 copies the in-range prefix (4 bytes
        // when k0 + 64 <= k, else the copy is 4 bytes with src-size limited).
        const int in_groups = b_ok ? max(0, min(kGroupsPerRow, (k - k0) / 16)) : 0;
        cp_async(raw + kCodeBytes + static_cast<size_t>(b_row) * kGroupsPerRow,
                 in_groups > 0 ? b_scales + k0 / 16 : v.fp4_scales, 4, in_groups);
      }
    };
    // Decode ring slot `slot`'s raw tile into the bf16 tile `buf`.
    auto decode = [&](int slot, int buf) {
      const uint8_t* raw = sRaw + static_cast<size_t>(slot) * kRawBytes;
      const uint2 codes = *reinterpret_cast<const uint2*>(
          raw + static_cast<size_t>(b_row) * (BK / 2) + b_g * 8);
      const uint8_t sc = raw[kCodeBytes + static_cast<size_t>(b_row) * kGroupsPerRow + b_g];
      const float sx = e4m3_x16384(sc);
      const uint32_t words[2] = {codes.x, codes.y};
      uint32_t packed[8];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t byte = (words[q] >> (8 * j)) & 0xFFu;
          const uint16_t lo = float_to_bf16_bits(fp4_gemv::e2m1_scaled(byte & 0xFu) * sx);
          const uint16_t hi = float_to_bf16_bits(fp4_gemv::e2m1_scaled(byte >> 4) * sx);
          packed[q * 4 + j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        }
      }
      uint4* dst = reinterpret_cast<uint4*>(sB + static_cast<size_t>(buf) * BN * BK_PAD +
                                            static_cast<size_t>(b_row) * BK_PAD + b_g * 16);
      dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    };

    // Prologue: stages 0 .. kStages-2 in flight.
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (s < stages) issue(s, s);
      commit();
    }
    for (int s = 0; s < stages; ++s) {
      const int slot = s % kStages, buf = s % 2;
      // Stage s has landed (kStages-2 younger groups may still be in flight).
      wait<kStages - 2>();
      __syncthreads();
      // Everyone is past stage s-1's multiply: its slot takes stage s+kStages-1.
      if (s + kStages - 1 < stages) issue(s + kStages - 1, (s + kStages - 1) % kStages);
      commit();
      decode(slot, buf);
      __syncthreads();
      const uint16_t* a = sA + static_cast<size_t>(slot) * BM * BK_PAD;
      const uint16_t* b = sB + static_cast<size_t>(buf) * BN * BK_PAD;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        if (!warp_live) break;
        const int ar = warp * 16 + r;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(ar) * BK_PAD + kk + cc);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(ar + 8) * BK_PAD + kk + cc);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(ar) * BK_PAD + kk + cc + 8);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(a + static_cast<size_t>(ar + 8) * BK_PAD + kk + cc + 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int bn = j * 8 + r;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(b + static_cast<size_t>(bn) * BK_PAD + kk + cc);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(b + static_cast<size_t>(bn) * BK_PAD + kk + cc + 8);
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
    }
    wait<0>();
    __syncthreads();  // the ring is free for the next m-tile's prologue

    const int row_lo = warp * 16 + r;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int gcol = n0 + j * 8 + cc;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gcol + col_off < n)
          fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + m0 + mm) * out_stride + gcol + col_off,
                              __fdiv_rn(val, g));
      };
      st(0, 0, acc[j][0]);
      st(0, 1, acc[j][1]);
      st(8, 0, acc[j][2]);
      st(8, 1, acc[j][3]);
    }
  }
}

// ---- the ldmatrix fp4 tile kernel (phase 5, 2026-09-08 evening) ----------
// Hardware counters on the tile kernels above: the reference (3 blocks/SM)
// stalls on loads and barriers at 34 % issue, the 64 x 128 x 32 pipelined
// form on the MIO queue (20 LDS.32 per eight mma), the three-stage ring on
// nothing but its lone block's eight warps. This kernel keeps every
// operand's path short and two blocks resident:
//   * 64 x 128 x 64 tiles, eight warps as 2 (m32) x 4 (n32): a warp's k16
//     step is two ldmatrix.x4 for A and eight mma — no LDS.32 fan-out;
//   * a three-slot cp.async ring of the activation tile (16-byte copies)
//     and the weight tile's RAW fp4 codes and scales (16- and 4-byte
//     copies) — 46.5 KB, two blocks per SM; no decoded bf16 tile exists:
//     the B fragments are decoded at fragment time straight from the raw
//     codes (one LDS.64 of a row's 16-code group, the two bytes this lane
//     needs, cvt e2m1x2 -> f16x2, x scale in f16 — exact, <= 6 significant
//     bits — then to bf16x2, also exact), one barrier per stage.
// Every output element is still the same ascending-k16 mma.sync chain over
// the same exact bf16 weights, so the outputs are bitwise the reference's.
namespace fp4_ldm {
constexpr int BM = 64, BN = 128, BK = 64;
constexpr int kThreads = 256, kStages = 3;
constexpr int kPrefetchLines = 1;  // weight-row lines (128 B = 4 stages) prefetched into L2 ahead of the ring
constexpr int A_PAD = BK + 8;                          // 144-byte rows: ldmatrix conflict-free
constexpr int kRawStride = 48;                         // bytes per raw code row (32 used; 16-aligned, conflict-free LDS.64)
constexpr int kGroupsPerRow = BK / 16;                 // 4 scale bytes per row per stage
constexpr size_t kCodeBytes = size_t(BN) * kRawStride; // 6,144
constexpr size_t kScaleBytes = size_t(BN) * kGroupsPerRow;  // 512
static_assert(BM * (BK / 8) == 2 * kThreads, "two activation chunks per thread");
static_assert(BN * 2 == kThreads, "one 16-byte code copy per thread (two per row)");
static_assert(A_PAD * 2 % 16 == 0 && kRawStride % 16 == 0, "16-byte aligned rows");

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
// Two e2m1 codes (one byte) times the group's scale (f16, exact) as a
// bf16x2 word: the products carry <= 6 significant bits, so f16, f32 and
// bf16 all hold them exactly.
__device__ __forceinline__ uint32_t decode_pair_bf16(uint32_t byte, __half2 s2) {
  const __half2 h(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
  const __half2 p = __hmul2(h, s2);
  const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(p), __high2float(p));
  return *reinterpret_cast<const uint32_t*>(&b);
}
// The MXFP4 pair (2026-09-14): the e8m0 scale 2^(byte - 127) can leave
// f16's range, so the product is formed in fp32 — the e2m1 value (exact in
// f16, converted) times the scale as an fp32 power of two (byte 0 = 2^-127,
// a denormal; 255 = NaN, propagated) — exact with <= 2 significant bits,
// and exact again as bf16. No global scale.
__device__ __forceinline__ float e8m0_to_float(uint32_t byte) {
  if (byte == 255u) return __int_as_float(0x7FC00000);
  return byte == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(byte << 23);
}
__device__ __forceinline__ uint32_t decode_pair_bf16_mx(uint32_t byte, float s) {
  const __half2 h(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
  const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(h) * s, __high2float(h) * s);
  return *reinterpret_cast<const uint32_t*>(&b);
}
// (TRIED 2026-10-02 and reverted: the MXFP4 pair from a 256-entry table in
// shared memory with the scale's exponent added — a load, an and and an
// add for ~30 instructions, bitwise the decode above over every code and
// scale byte. Cold prefill on four nodes 1,327 -> 1,355 ms at 2K and
// 5,394 -> 5,476 at 8K: the kernel is not bound by the decode. Per weight
// byte from DRAM it moves two activation bytes from L2 — a 64-row tile
// re-read by each of an expert's 128-column blocks.)
}  // namespace fp4_ldm

// kGroup: 16 = NVFP4 (e4m3 scales per 16 codes, the global divides the
// finished dot), 32 = MXFP4 (e8m0 per 32, no global; DeepSeek-V4.1-Flash's
// routed experts, 2026-09-14). A stage's 64 k spans 4 or 2 scale bytes per
// row; the ring keeps 4 bytes per row either way.
template <typename OutT, int kGroup, int TileRows, int WarpK = 0, bool Ling = false>
__global__ __launch_bounds__(fp4_ldm::kThreads, 2) void moe_grouped_mma_fp4_ldm_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows, const MoeSegment* __restrict__ segs,
    const MoeExpertView* __restrict__ views, int which, OutT* __restrict__ out, size_t out_stride,
    int n, int k, int m_tiles, float limit = 0.f) {
  dgpp_pdl_wait();
  using namespace fp4_ldm;
  static_assert(TileRows == 16 || TileRows == 64);
  // Ling uses compact 64-row segments. For the two projections sharing
  // an input tile, each warp owns matching sets of eight gate and up
  // columns. Keep the two original k16 chains and the two global scales.
  static_assert(!Ling || (TileRows == 64 && kGroup == kFp4Group && !WarpK));
  constexpr bool paired = Ling && std::is_same_v<OutT, uint16_t>;
  if constexpr (Ling) {
    k = paired ? 4096 : 320;
    act_stride = k;
    n = paired ? 320 : 4096;
    out_stride = n;
    act_vec = 1;
    which = paired ? 0 : 2;
    m_tiles = 1;
  }
  constexpr size_t tile_a_bytes = size_t(TileRows) * A_PAD * 2;
  constexpr size_t tile_slot_bytes = tile_a_bytes + kCodeBytes + kScaleBytes;
  static_assert(kGroup == 16 || kGroup == 32, "the fp4 scale group");
  constexpr int kGroupsPerStage = BK / kGroup;  // scale bytes per row per stage: 4 or 2
  using fp4_pipe3::cp_async;
  using fp4_pipe3::commit;
  using fp4_pipe3::wait;
  extern __shared__ __align__(16) uint8_t smem[];
  const MoeSegment seg = segs[blockIdx.y];
  // One m-tile per block, the m-tile the FASTEST grid index: a long
  // segment's m-tiles are launched together and re-read its weight slice
  // through L2 (with z as the m-tile they ran a whole grid apart and the
  // slice came from DRAM each time: 8K tokens, 2026-09-08); its n-tiles
  // are m_tiles blocks apart and still co-resident for the activations.
  const int m_tile = static_cast<int>(blockIdx.x) % m_tiles;
  const int n_tile = static_cast<int>(blockIdx.x) / m_tiles;
  const int z0 = m_tile * TileRows;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int z1 = min(seg.rows, z0 + TileRows);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const float g = kGroup == kFp4Group ? *v.fp4_global : 1.f;
  const int n0 = n_tile * (paired ? BN / 2 : BN);
  const MoeExpertView up = paired ? views[seg.expert * 3 + 1] : v;
  const size_t payload_stride = static_cast<size_t>(k) / 2;
  const size_t scale_stride = static_cast<size_t>(k) / kGroup;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  // Warps 1 (m) x 8 (n16): a warp owns two n8 tiles over all tile rows, so
  // every B fragment is decoded once per block and feeds four MMAs.
  const int wn = warp;
  const int r = lane / 4, cc = (lane % 4) * 2;
  const uint32_t byte_sel = static_cast<uint32_t>(lane % 4);  // __byte_perm selector: this lane's byte
  // Weight tile copies: thread t -> n-row t/2, 16-byte half t%2 of the
  // row's 32 code bytes; threads < BN copy their row's four scale bytes.
  const int b_row = tid / 2, b_half = tid % 2;
  // For the fused tile, rows 0..63 hold gate and 64..127 hold up.
  const int gn = n0 + (paired ? b_row % 64 : b_row);
  const bool b_ok = gn < n;
  const uint8_t* b_codes = (paired && b_row >= 64 ? up.payload : v.payload) +
                           static_cast<size_t>(b_ok ? gn : 0) * payload_stride;
  const int s_row = tid;  // < BN
  const int sn = n0 + (paired ? tid % 64 : tid);
  const bool s_ok = tid < BN && sn < n;
  const uint8_t* s_scales = (paired && tid >= 64 ? up.fp4_scales : v.fp4_scales) +
                            static_cast<size_t>(s_ok ? sn : 0) * scale_stride;
  const int stages = (k + BK - 1) / BK;
  // cp.async needs its width's alignment at every row: 16-byte code copies
  // need k % 32 == 0 (else two 8-byte ones — k % 16 == 0 keeps those
  // aligned), 4-byte scale copies need k % 64 == 0 (else the row's bytes
  // are gathered by plain loads). The production shapes (k = 4096, 512)
  // take the wide copies; glm_moe_test's k = 208 / 320 the fallbacks.
  const bool codes16 = (payload_stride % 16) == 0;
  const bool scales4 = kGroup == kFp4Group && (scale_stride % 4) == 0;  // MX: two bytes, plain loads

  auto slotA = [&](int slot) {
    return reinterpret_cast<uint16_t*>(smem + static_cast<size_t>(slot) * tile_slot_bytes);
  };
  auto slotCodes = [&](int slot) {
    return smem + static_cast<size_t>(slot) * tile_slot_bytes + tile_a_bytes;
  };
  auto slotScales = [&](int slot) {
    return smem + static_cast<size_t>(slot) * tile_slot_bytes + tile_a_bytes + kCodeBytes;
  };

  for (int m0 = z0; m0 < z1; m0 += TileRows) {
    const int m_rows = min(TileRows, z1 - m0);
    // m16 slabs past the segment's end are never stored: their MMAs are
    // skipped (block-uniform), the loads and barriers kept.
    const int live_slabs = (m_rows + 15) / 16;
    float acc[TileRows / 16][2][4];
#pragma unroll
    for (int i = 0; i < TileRows / 16; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    // Stage s into ring slot `slot`: up to two 16-byte activation chunks per
    // thread (rows tid/8 and tid/8 + 32, 8-element chunk tid%8), one 16-byte
    // code copy, and the row's scale bytes. Absent rows and k past the end
    // arrive as zeros (src-size 0). A misaligned activation base takes a
    // plain copy.
    auto issue = [&](int s, int slot) {
      const int k0 = s * BK;
      uint16_t* a = slotA(slot);
#pragma unroll
      for (int i = 0; i < (TileRows + 31) / 32; ++i) {
        const int mm = tid / 8 + 32 * i, kq = (tid % 8) * 8;
        if constexpr (TileRows < 32) {
          if (mm >= TileRows) continue;
        }
        const int gk = k0 + kq;
        const bool in = mm < m_rows && gk < k;
        uint16_t* dst = a + static_cast<size_t>(mm) * A_PAD + kq;
        const uint16_t* src = act;
        if (in) {
          const int srow = seg.row0 + m0 + mm;
          src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride + gk;
        }
        if (act_vec != 0) {
          // The row's 128-byte line for this stage, tagged evict_last as it
          // enters L2 (the segment's other n-tile blocks re-read it while
          // the weight stream passes through); then the copy.
          if (in && (tid % 8) == 0)
            asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(src));
          cp_async(dst, src, 16, in ? 16 : 0);
        } else {
          uint16_t e[8];
#pragma unroll
          for (int h = 0; h < 8; ++h) e[h] = in ? src[h] : static_cast<uint16_t>(0);
          *reinterpret_cast<uint4*>(dst) = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                                                      e[4] | (e[5] << 16), e[6] | (e[7] << 16));
        }
      }
      {
        // 16 bytes = 32 codes = two 16-code groups; k % 16 == 0 so a group is
        // in or out whole: src-size 16, 8 or 0.
        const int gk = k0 + b_half * 32;
        const int in_codes = b_ok ? max(0, min(32, k - gk)) : 0;
        uint8_t* cdst = slotCodes(slot) + static_cast<size_t>(b_row) * kRawStride + b_half * 16;
        if constexpr (WarpK) {
          // Each stage spans two adjacent chunks. Every supported lane
          // group is even, so its two scale words also stay together.
          static_assert(fp4_gemv::Geom<WarpK>::lanes_per_row % 2 == 0);
          const auto chunk = fp4_gemv::warp_chunk<WarpK>(gn, gk / 32);
          cp_async(cdst, b_ok ? v.payload + 16 * chunk : v.payload, 16, b_ok ? 16 : 0);
        } else if (codes16) {
          cp_async(cdst, in_codes > 0 ? b_codes + gk / 2 : v.payload, 16, in_codes / 2);
        } else {
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int in_q = max(0, min(16, in_codes - 16 * q));
            cp_async(cdst + 8 * q, in_q > 0 ? b_codes + gk / 2 + 8 * q : v.payload, 8, in_q / 2);
          }
        }
        // A stage reads 32 bytes of each weight row, rows 2 KB apart: the
        // DRAM sees quarter-line requests. Pull the row's NEXT 128-byte line
        // (the codes of stages s+4 .. s+7) into L2 as a whole line, two
        // stages ahead of the ring's own copies.
        // The packed gate/up still has 256 contiguous bytes per
        // row in each strip. Follow its next line across strip boundaries.
        if (b_half == 0 && b_ok && (s % 4) == 0) {
#pragma unroll
          for (int l = (s == 0 ? 1 : kPrefetchLines); l <= kPrefetchLines; ++l) {
            const int nk = k0 + 4 * BK * l;
            if (nk < k) {
              const uint8_t* line = b_codes + nk / 2;
              if constexpr (WarpK)
                line = v.payload + 16 * fp4_gemv::warp_chunk<WarpK>(gn, nk / 32);
              asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
            }
          }
        }
      }
      if (tid < BN) {
        const int in_groups = s_ok ? max(0, min(kGroupsPerStage, (k - k0) / kGroup)) : 0;
        uint8_t* sdst = slotScales(slot) + static_cast<size_t>(s_row) * kGroupsPerRow;
        if constexpr (WarpK) {
          const auto chunk = fp4_gemv::warp_chunk<WarpK>(n0 + s_row, k0 / 32);
          cp_async(sdst, s_ok ? v.fp4_scales + 2 * chunk : v.fp4_scales, 4, s_ok ? 4 : 0);
        } else if (scales4) {
          cp_async(sdst, in_groups > 0 ? s_scales + k0 / kGroup : v.fp4_scales, 4, in_groups);
        } else {
          uint32_t w = 0;
#pragma unroll
          for (int gi = 0; gi < kGroupsPerStage; ++gi)
            if (gi < in_groups) w |= static_cast<uint32_t>(s_scales[k0 / kGroup + gi]) << (8 * gi);
          *reinterpret_cast<uint32_t*>(sdst) = w;
        }
        // The scales' next 128-byte line likewise (32 stages at 4 bytes per stage, 64 at 2).
        if (!WarpK && s_ok && (s % (128 / kGroupsPerStage)) == 0) {
          const int nk = k0 + (128 / kGroupsPerStage) * BK;
          if (nk < k) {
            const uint8_t* line = s_scales + nk / kGroup;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
          }
        }
      }
    };

    // Prologue: stages 0 .. kStages-2 in flight.
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
      if (s < stages) issue(s, s);
      commit();
    }
    for (int s = 0; s < stages; ++s) {
      const int slot = s % kStages;
      wait<kStages - 2>();  // stage s landed for this thread
      __syncthreads();      // ... for every thread; and everyone is past stage s-1's multiply
      if (s + kStages - 1 < stages) issue(s + kStages - 1, (s + kStages - 1) % kStages);
      commit();
      const uint16_t* a = slotA(slot);
      const uint8_t* codes = slotCodes(slot);
      const uint8_t* scales = slotScales(slot);
      // This warp's two n8 rows' scale bytes for the stage's four groups.
      uint32_t sc4[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int bn = paired ? j * 64 + wn * 8 + r : wn * 16 + j * 8 + r;
        sc4[j] = *reinterpret_cast<const uint32_t*>(scales + static_cast<size_t>(bn) * kGroupsPerRow);
      }
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        // B fragments of the warp's two n8 tiles at this k16, decoded from
        // the raw codes: row n's 8 group bytes hold its k16 codes; this
        // lane's are bytes lane%4 (k = cc, cc+1) and lane%4 + 4 (k = cc+8,
        // cc+9) of them.
        uint32_t bfrag[2][2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int bn = paired ? j * 64 + wn * 8 + r : wn * 16 + j * 8 + r;
          const uint2 w = *reinterpret_cast<const uint2*>(
              codes + static_cast<size_t>(bn) * kRawStride + (kk / 16) * 8);
          const uint8_t sc = static_cast<uint8_t>((sc4[j] >> (8 * (kk / kGroup))) & 0xFFu);
          const uint32_t byte0 = __byte_perm(w.x, 0u, byte_sel);
          const uint32_t byte1 = __byte_perm(w.y, 0u, byte_sel);
          if constexpr (kGroup == kFp4Group) {
            const __half2 s2 = __half2half2(__half(__nv_cvt_fp8_to_halfraw(
                static_cast<__nv_fp8_storage_t>(sc), __NV_E4M3)));
            bfrag[j][0] = decode_pair_bf16(byte0, s2);
            bfrag[j][1] = decode_pair_bf16(byte1, s2);
          } else {
            const float s = e8m0_to_float(sc);
            bfrag[j][0] = decode_pair_bf16_mx(byte0, s);
            bfrag[j][1] = decode_pair_bf16_mx(byte1, s);
          }
        }
#pragma unroll
        for (int i = 0; i < TileRows / 16; ++i) {
          if (i >= live_slabs) break;
          uint32_t af[4];
          const int arow = i * 16 + (lane % 16);
          ldmatrix_x4(af, a + static_cast<size_t>(arow) * A_PAD + kk + (lane / 16) * 8);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bfrag[j][0]),
                  "r"(bfrag[j][1]));
          }
        }
      }
    }
    wait<0>();
    __syncthreads();  // the ring is free for the next m-tile's prologue

    if constexpr (Ling) {
#pragma unroll
      for (int i = 0; i < TileRows / 16; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = 16 * i + r + 8 * h;
          if (row >= m_rows) continue;
          auto* dst = out + size_t(seg.row0 + m0 + row) * out_stride + n0 + cc;
          if constexpr (paired) {
            // slot_swiglu reproduces the two BF16 stores and the
            // rounding after SiLU before multiplying by up.
            auto pair = [&](int a) {
              return slot_swiglu(__fdiv_rn(acc[i][0][a], g), __fdiv_rn(acc[i][1][a], *up.fp4_global), limit);
            };
            *reinterpret_cast<ushort2*>(dst + wn * 8) = make_ushort2(pair(2 * h), pair(2 * h + 1));
          } else {
#pragma unroll
            for (int j = 0; j < 2; ++j)
              *reinterpret_cast<float2*>(dst + wn * 16 + j * 8) =
                  make_float2(__fdiv_rn(acc[i][j][2 * h], g), __fdiv_rn(acc[i][j][2 * h + 1], g));
          }
        }
      }
    } else {
      // Epilogue: the warp's [TileRows x 16] slice; ÷g once per finished dot.
#pragma unroll
      for (int i = 0; i < TileRows / 16; ++i) {
        const int row_lo = i * 16 + r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int gcol = n0 + wn * 16 + j * 8 + cc;
          auto st = [&](int row_off, int col_off, float val) {
            const int mm = row_lo + row_off;
            if (mm < m_rows && gcol + col_off < n)
              fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + m0 + mm) * out_stride + gcol + col_off,
                                  kGroup == kFp4Group ? __fdiv_rn(val, g) : val);
          };
          st(0, 0, acc[i][j][0]);
          st(0, 1, acc[i][j][1]);
          st(8, 0, acc[i][j][2]);
          st(8, 1, acc[i][j][3]);
        }
      }
    }
  }
}

template <typename OutT, int TileRows = 64, int WarpK = 0>
void launch_moe_grouped_mma_fp4_ldm(const uint16_t* act, size_t act_stride, const int32_t* act_rows,
                                    const MoeSegment* segs, int n_segs, int max_rows,
                                    int rows_per_block, const MoeExpertView* views, int which,
                                    OutT* out, size_t out_stride, int n, int k, cudaStream_t stream,
                                    int fp4_group = kFp4Group) {
  using namespace fp4_ldm;
  static_assert(TileRows == 16 || TileRows == 64);
  constexpr size_t tile_a_bytes = size_t(TileRows) * A_PAD * 2;
  constexpr size_t tile_slot_bytes = tile_a_bytes + kCodeBytes + kScaleBytes;
  constexpr size_t tile_smem = kStages * tile_slot_bytes;
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped mma fp4 ldm: null pointer");
  if (fp4_group != kFp4Group && fp4_group != kMxfp4Group)
    throw std::invalid_argument("moe grouped mma fp4 ldm: the fp4 scale group must be 16 or 32");
  check_fp4_mma_shape(k, "moe grouped mma fp4 ldm", fp4_group);
  // rows_per_block is accepted for the family's signature; this kernel
  // always runs one m-tile per block (see the kernel).
  (void)rows_per_block;
  if (max_rows <= 0) throw std::invalid_argument("moe grouped mma fp4 ldm: max_rows");
  const int m_tiles = (max_rows + TileRows - 1) / TileRows;
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  static bool opted_in[2] = {false, false};  // the dynamic smem opt-in, once per OutT and group
  const int gi = fp4_group == kFp4Group ? 0 : 1;
  if (!opted_in[gi]) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        gi == 0 ? moe_grouped_mma_fp4_ldm_kernel<OutT, kFp4Group, TileRows, WarpK>
                : moe_grouped_mma_fp4_ldm_kernel<OutT, kMxfp4Group, TileRows>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(tile_smem)));
    opted_in[gi] = true;
  }
  const unsigned n_tiles = static_cast<unsigned>((n + BN - 1) / BN);
  if (static_cast<size_t>(n_tiles) * m_tiles > 0x7fffffffu)
    throw std::invalid_argument("moe grouped mma fp4 ldm: grid too large");
  const dim3 grid(n_tiles * static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_segs), 1u);
  if (gi == 0)
    moe_grouped_mma_fp4_ldm_kernel<OutT, kFp4Group, TileRows, WarpK>
        <<<grid, kThreads, tile_smem, stream>>>(act, act_stride, act_vec, act_rows, segs, views,
                                                which, out, out_stride, n, k, m_tiles);
  else
    moe_grouped_mma_fp4_ldm_kernel<OutT, kMxfp4Group, TileRows>
        <<<grid, kThreads, tile_smem, stream>>>(act, act_stride, act_vec, act_rows, segs, views,
                                                which, out, out_stride, n, k, m_tiles);
  DGPP_CUDA_OK(cudaGetLastError());
}

// ---- the register form of the fp4 tile kernel (2026-11-28) ----------------
// A decode pass multiplies a few rows against whole expert matrices, so a
// launch is as fast as its weight bytes arrive. The tile kernel above copies
// every weight byte into shared memory and reads it back four times, once
// for each of the four lanes that share a weight row, and it requests a
// quarter of a 128-byte line of every row a stage. The GB10 serves one
// memory request per warp instruction and line, and reaches the DRAM line
// rate only when requests cover lines: measured on eight experts of
// [2304 x 2304] and [2304 x 1152], the tile kernel streams 171 GB/s where a
// GEMV's register loads stream 230, the same with 48, 96 or 144 resident
// blocks and with one to four lines requested ahead.
//
// Here a lane loads its row's codes straight into registers, and an
// instruction asks for whole lines (2026-11-29). The four lanes of a weight
// row hold 64 code bytes between them, half a line, so the two lane groups
// of a row pair (q, q ^ 1) load one row's line together: the even group the
// lower half of the even row's line and the upper half of the odd row's,
// the odd group the reverse. An instruction then covers a whole line of
// each of four rows, where a group loading only its own row asked for half
// a line of each of eight and every line was requested twice. Bare readers
// of thirty cold experts in this block geometry: 207 GB/s with half lines,
// 222 with whole lines of four rows, 228 with two lines of two rows, and
// neither more windows in flight nor the barriers move any of them.
//
// A code window is one line (256 k, sixteen k16 steps) and the activations
// keep 128-k windows, two a line, so the ring and the shared memory are the
// half-line form's. In a line's first half a lane takes each step's eight
// bytes from the lane of its own group that holds them, in the second half
// from its partner group: the same two warp shuffles a step. The tile's
// scale bytes are contiguous (the rows follow each other), so they are
// copied whole when the block starts. Every output element is the tile
// kernel's ascending k16 chain over the same exact BF16 weights and its one
// division by the expert's factor, so the outputs are bitwise the tile
// kernel's. Measured on the pair of launches (gate / up and down of thirty
// experts at eight rows): 660 us with half lines, 618 with whole lines
// (203 -> 217 GB/s), at one row 182 -> 178 us, at 24 rows 1,315 -> 1,228.
// A row whose bytes do not start on a line (the down matrix's odd rows at
// 576 bytes a row) is read correctly and gains nothing.
namespace fp4_reg {
constexpr int BN = 128, kWin = 128;       // an activation window: 128 k
constexpr int kLine = 256;                // a code window: 256 k, 128 code bytes a row, one line
constexpr int kThreads = 256;
constexpr int kAPad = kWin + 8;           // 272-byte activation rows: 16-byte aligned, conflict-free ldmatrix
constexpr int kMaxScaleTile = 32768;      // the tile's scale bytes in shared memory (k <= 4096)
constexpr size_t a_win_bytes(int tile_rows) { return static_cast<size_t>(tile_rows) * kAPad * 2; }
}  // namespace fp4_reg

template <typename OutT, int TileRows, int WarpK = 0>
__global__ __launch_bounds__(fp4_reg::kThreads, 2) void moe_grouped_mma_fp4_reg_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views, int which, OutT* __restrict__ out,
    size_t out_stride, int n, int k, int n_tiles, int scale_tile_bytes, int m_tiles) {
  dgpp_pdl_wait();
  using namespace fp4_reg;
  using fp4_ldm::decode_pair_bf16;
  using fp4_ldm::ldmatrix_x4;
  using fp4_pipe3::commit;
  using fp4_pipe3::cp_async;
  using fp4_pipe3::wait;
  static_assert(TileRows == 16 || TileRows == 32 || TileRows == 64);
  constexpr size_t kAWin = a_win_bytes(TileRows);
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int q = lane / 4, t = lane % 4;  // the lane's weight row inside an n8 tile, its chunk of a half line
  const int odd = q & 1;
  const uint32_t byte_sel = static_cast<uint32_t>(t);
  const size_t payload_stride = static_cast<size_t>(k) / 2;
  const size_t scale_stride = static_cast<size_t>(k) / kFp4Group;
  const int windows = (k + kWin - 1) / kWin;  // the last may be part of a window (k a multiple of 32)
  const int lines = (k + kLine - 1) / kLine;
  uint8_t* sScales = smem + 2 * kAWin;
  auto slotA = [&](int slot) { return reinterpret_cast<uint16_t*>(smem + static_cast<size_t>(slot) * kAWin); };

  constexpr bool packed_down = WarpK == 320 || WarpK == 640;
  int tile = static_cast<int>(blockIdx.x);
  int m0 = 0;
  if constexpr (packed_down && TileRows == 64) {
    // Keep adjacent M tiles of the same weight slice together in L2.
    m0 = (tile % m_tiles) * TileRows;
    tile /= m_tiles;
  }
  MoeSegment seg = segs[tile / n_tiles];
  if (m0 >= seg.rows) return;
  seg.row0 += m0;
  seg.rows -= m0;
  const int n0 = (tile % n_tiles) * BN;
  const MoeExpertView v = views[seg.expert * 3 + which];
  const float g = *v.fp4_global;
  const int tile_n = min(BN, n - n0);
  const uint8_t* tile_scales = v.fp4_scales + static_cast<size_t>(n0) * scale_stride;
  const int m_rows = min(TileRows, seg.rows);
  const int live_slabs = (m_rows + 15) / 16;
  // The lane's two loads a line in each of the warp's n8 tiles: chunk c_even
  // of the pair's even row and chunk c_odd of its odd row. The lane's own
  // row's chunk is in the line's lower half, its partner's in the upper.
  const int c_even = odd * 4 + t, c_odd = (odd ^ 1) * 4 + t;
  const uint8_t* p_even[2];
  const uint8_t* p_odd[2];
  bool ok_even[2], ok_odd[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int be = warp * 16 + j * 8 + (q & ~1), bo = be + 1;
    ok_even[j] = be < tile_n;
    ok_odd[j] = bo < tile_n;
    p_even[j] = v.payload + static_cast<size_t>(n0 + (ok_even[j] ? be : 0)) * payload_stride + c_even * 16;
    p_odd[j] = v.payload + static_cast<size_t>(n0 + (ok_odd[j] ? bo : 0)) * payload_stride + c_odd * 16;
  }
  float acc[TileRows / 16][2][4];
#pragma unroll
  for (int i = 0; i < TileRows / 16; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  // The tile's scale bytes in address order, a warp's lanes side by side:
  // 16-byte copies from a 16-byte aligned tile, 4-byte ones otherwise.
  {
    const int valid = tile_n * static_cast<int>(scale_stride);
    if ((reinterpret_cast<uintptr_t>(tile_scales) % 16) == 0) {
      for (int off = tid * 16; off < scale_tile_bytes; off += kThreads * 16) {
        const int in = max(0, min(16, valid - off));
        cp_async(sScales + off, in > 0 ? tile_scales + off : v.fp4_scales, 16, in);
      }
    } else {
      for (int off = tid * 4; off < scale_tile_bytes; off += kThreads * 4) {
        const int in = max(0, min(4, valid - off));
        cp_async(sScales + off, in > 0 ? tile_scales + off : v.fp4_scales, 4, in);
      }
    }
  }
  // A window's activations: 256 bytes a row, a 16-byte chunk a copy. Absent
  // rows of a live slab arrive as zeros, and a slab past the segment's rows
  // is not copied: nothing reads it.
  auto issue_act = [&](int win, int slot) {
#pragma unroll
    for (int i = 0; i < TileRows / 16; ++i) {
      if (i >= live_slabs) break;
      const int mm = tid / 16 + 16 * i, kq = (tid % 16) * 8;
      const int gk = win * kWin + kq;
      const bool in = mm < m_rows && gk < k;
      const uint16_t* src = act;
      if (in) {
        const int srow = seg.row0 + mm;
        src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride + gk;
      }
      cp_async(slotA(slot) + static_cast<size_t>(mm) * kAPad + kq, src, 16, in ? 16 : 0);
    }
  };
  // A line of codes: own[j] is the lane's chunk of its own row (the line's
  // lower half), other[j] its chunk of the partner row (the upper half). A
  // chunk past the row's end is not loaded.
  auto load_chunk = [&](const uint8_t* plain, int line, int j, int parity, int c) {
    if constexpr (WarpK) {
      const int row = n0 + warp * 16 + j * 8 + (q & ~1) + parity;
      const auto idx = fp4_gemv::warp_chunk<WarpK>(row, line * (kLine / 32) + c);
      return reinterpret_cast<const uint4*>(v.payload)[idx];
    }
    return *reinterpret_cast<const uint4*>(plain + static_cast<size_t>(line) * (kLine / 2));
  };
  auto load_line = [&](int line, uint4 (&own)[2], uint4 (&other)[2]) {
    if constexpr (packed_down) {
      // One warp reads 16 rows x 2 chunks (K=320) or 8 rows x 4
      // chunks (K=640) per instruction. Every N tile is complete.
      using G = fp4_gemv::Geom<WarpK>;
      static_assert(G::lanes_per_row == 2 || G::lanes_per_row == 4);
      auto strip = [&](int half, int j) {
        const int row = n0 + warp * 16 + (G::lanes_per_row == 4 ? j * 8 : 0);
        const int c = line * 8 + half * 4 + (G::lanes_per_row == 2 ? j * 2 : 0);
        if (c >= G::row_chunks) return make_uint4(0, 0, 0, 0);
        return reinterpret_cast<const uint4*>(v.payload)[fp4_gemv::warp_chunk<WarpK>(row, c) + lane];
      };
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        own[j] = strip(0, j);
        other[j] = strip(1, j);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint4 we = make_uint4(0u, 0u, 0u, 0u), wo = make_uint4(0u, 0u, 0u, 0u);
        if (ok_even[j] && line * kLine + c_even * 32 < k)
          we = load_chunk(p_even[j], line, j, 0, c_even);
        if (ok_odd[j] && line * kLine + c_odd * 32 < k)
          wo = load_chunk(p_odd[j], line, j, 1, c_odd);
        own[j] = odd ? wo : we;
        other[j] = odd ? we : wo;
      }
    }
  };

  // The codes of the line being multiplied and of the next, in flight while
  // this one is multiplied. (More lines in flight change nothing.)
  uint4 own[2], other[2], own_next[2], other_next[2];
  issue_act(0, 0);
  commit();
  load_line(0, own, other);
  for (int win = 0; win < windows; ++win) {
    const int half = win & 1;  // the window is the lower or the upper half of its line
    if (win + 1 < windows) issue_act(win + 1, (win + 1) & 1);
    commit();
    if (half == 0 && win / 2 + 1 < lines) load_line(win / 2 + 1, own_next, other_next);
    wait<1>();        // this window's activations (and the scale tile) landed for this thread
    __syncthreads();  // ... and for every thread
    const uint16_t* a = slotA(win & 1);
    // The lanes that hold this half of the lane's row: its own group, or its
    // partner group for the upper half.
    const int group = half ? ((lane & ~3) ^ 4) : (lane & ~3);
    uint4 src[2];
    src[0] = half ? other[0] : own[0];
    src[1] = half ? other[1] : own[1];
#pragma unroll
    for (int sp = 0; sp < kWin / 16; ++sp) {
      const int ks = win * (kWin / 16) + sp;     // the k16 step: its scale byte in a row
      if (ks * 16 >= k) break;                   // past the row's end in a last partial window
      uint32_t bfrag[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        // Pick the lane that loaded this MMA row and k16 step. At
        // width 320 the two n8 tiles share a strip, one per half warp.
        const int owner = WarpK == 320 ? 16 * j + q * 2 + ((sp / 2) & 1)
                          : WarpK == 640 ? q * 4 + sp / 2 : group | (sp / 2);
        const uint4 word = src[WarpK == 320 ? sp / 4 : j];
        const uint32_t lo = __shfl_sync(0xffffffffu, (sp & 1) ? word.z : word.x, owner);
        const uint32_t hi = __shfl_sync(0xffffffffu, (sp & 1) ? word.w : word.y, owner);
        const int bn = warp * 16 + j * 8 + q;
        // The scale tile is copied verbatim. Its first row starts a warp group.
        size_t idx = static_cast<size_t>(bn) * scale_stride + ks;
        if constexpr (WarpK) idx = 2 * fp4_gemv::warp_chunk<WarpK>(bn, ks / 2) + ks % 2;
        const uint8_t sc = sScales[idx];
        const __half2 s2 = __half2half2(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sc), __NV_E4M3)));
        bfrag[j][0] = decode_pair_bf16(__byte_perm(lo, 0u, byte_sel), s2);
        bfrag[j][1] = decode_pair_bf16(__byte_perm(hi, 0u, byte_sel), s2);
      }
#pragma unroll
      for (int i = 0; i < TileRows / 16; ++i) {
        if (i >= live_slabs) break;
        uint32_t af[4];
        ldmatrix_x4(af, a + static_cast<size_t>(i * 16 + (lane % 16)) * kAPad + sp * 16 + (lane / 16) * 8);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
              : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bfrag[j][0]), "r"(bfrag[j][1]));
        }
      }
    }
    __syncthreads();  // everyone is past this window's activations: its slot takes the window after next
    if (half) {
      own[0] = own_next[0];
      own[1] = own_next[1];
      other[0] = other_next[0];
      other[1] = other_next[1];
    }
  }
  wait<0>();

  // Epilogue: the warp's [TileRows x 16] slice; / g once per finished dot.
#pragma unroll
  for (int i = 0; i < TileRows / 16; ++i) {
    const int row_lo = i * 16 + q;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int gcol = n0 + warp * 16 + j * 8 + t * 2;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gcol + col_off < n)
          fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + mm) * out_stride + gcol + col_off, __fdiv_rn(val, g));
      };
      st(0, 0, acc[i][j][0]);
      st(0, 1, acc[i][j][1]);
      st(8, 0, acc[i][j][2]);
      st(8, 1, acc[i][j][3]);
    }
  }
}

// The shapes the register form takes: NVFP4 scales, segments of at most 64
// rows in one launch (a decode pass), k in whole 16-byte code chunks (32 k:
// a lane loads its chunk of a window whole or not at all, so a row's last
// window may be a quarter, a half or three quarters of one — the four-rank
// slice of Inkling 2's expert width, 288, ends on a quarter), a scale tile
// that fits beside the activation ring, 16-byte aligned activation rows. The
// k16 steps past a row's end are not run, so the chain is the tile kernel's
// at every such k.
bool moe_fp4_reg_shape(const uint16_t* act, size_t act_stride, int max_rows, int rows_per_block, int k, int fp4_group) {
  return fp4_group == kFp4Group && rows_per_block == 0 && max_rows > 0 && max_rows <= 64 && k >= 64 &&
         (k % 32) == 0 && fp4_reg::BN * (k / kFp4Group) <= fp4_reg::kMaxScaleTile &&
         reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0;
}

template <typename OutT, int TileRows, int WarpK = 0>
void launch_moe_grouped_mma_fp4_reg(const uint16_t* act, size_t act_stride, const int32_t* act_rows,
                                    const MoeSegment* segs, int n_segs, const MoeExpertView* views, int which, OutT* out,
                                    size_t out_stride, int n, int k, cudaStream_t stream, int m_tiles = 1) {
  using namespace fp4_reg;
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out) throw std::invalid_argument("moe grouped mma fp4 reg: null pointer");
  const int scale_tile = (BN * (k / kFp4Group) + 15) / 16 * 16;
  const size_t tile_smem = 2 * a_win_bytes(TileRows) + static_cast<size_t>(scale_tile);
  static bool opted_in = false;  // the dynamic smem opt-in, once per instantiation
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(moe_grouped_mma_fp4_reg_kernel<OutT, TileRows, WarpK>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(2 * a_win_bytes(TileRows) + kMaxScaleTile)));
    opted_in = true;
  }
  const int n_tiles = (n + BN - 1) / BN;
  if (static_cast<size_t>(n_tiles) * static_cast<size_t>(n_segs) * m_tiles > 0x7fffffffu)
    throw std::invalid_argument("moe grouped mma fp4 reg: grid too large");
  const unsigned blocks = static_cast<unsigned>(n_tiles * n_segs * m_tiles);
  moe_grouped_mma_fp4_reg_kernel<OutT, TileRows, WarpK><<<blocks, kThreads, tile_smem, stream>>>(
      act, act_stride, act_rows, segs, views, which, out, out_stride, n, k, n_tiles, scale_tile, m_tiles);
  DGPP_CUDA_OK(cudaGetLastError());
}

// ---- the ldmatrix fp8 tile kernel (2026-09-08 evening) ---------------------
// The fp4 kernel above for FP8 block-scaled weights (the FP8 checkpoint's
// routed experts, both checkpoints' shared experts): the same 64 x 128
// tiles, 1 x 8 warps, cp.async ring, L2 line prefetch, evict_last
// activations and m-tile-fastest grid, with 32-deep stages (fp8 codes are
// twice the bytes; four 11 KB slots keep two blocks per SM), the stage's
// one block scale (128 x 128 blocks: n0 % 128 == 0, k0 / 128) copied into
// the slot with the tile, and the B fragments decoded at fragment time:
// e4m3x2 -> f16x2 (exact) -> f32 (exact) x scale (RN) -> bf16 (RN) — the
// reference tile kernel's float_to_bf16_bits(fp8_to_float(code) * s) op
// for op, so the outputs are bitwise the reference's.
namespace fp8_ldm {
constexpr int BM = 64, BN = 128, BK = 32;
constexpr int kThreads = 256, kStages = 4;
constexpr int A_PAD = BK + 8;                             // 80-byte rows: ldmatrix conflict-free
constexpr int kRawStride = 48;                            // bytes per code row (32 used; conflict-free u16 loads)
constexpr size_t kABytes = size_t(BM) * A_PAD * 2;        // 5,120
constexpr size_t kCodeBytes = size_t(BN) * kRawStride;    // 6,144
// One f32 scale PER ROW of the n-tile (2026-09-09, the Qwen slices'
// re-blocked grid, plan D2): a 128-row tile spans one 128-row scale block
// (GLM: every row's scale the same value — bitwise the one-scalar form),
// two 64-row blocks (TP=2) or four 32-row blocks (TP=4); the k axis keeps
// one scale column per 32-deep stage (cs >= 5).
constexpr size_t kScaleBytes = size_t(BN) * 4;            // 512
constexpr size_t kSlotBytes = kABytes + kCodeBytes + kScaleBytes;  // 11,776
constexpr size_t kSmem = kStages * kSlotBytes;            // 47,104: two blocks per SM
static_assert(BM * (BK / 8) == kThreads, "one activation chunk per thread");
static_assert(BN * (BK / 16) == kThreads, "one 16-byte code copy per thread (two per row)");
static_assert(A_PAD * 2 % 16 == 0 && kRawStride % 16 == 0 && kSlotBytes % 16 == 0, "16-byte aligned");
static_assert(BK == kFp8LdmBK, "the launcher's width test matches the kernel's stage");

// Two e4m3 codes (one u16, k and k+1 of a row) times the block scale as a
// bf16x2 word, the reference's roundings exactly.
__device__ __forceinline__ uint32_t decode_pair_bf16(uint32_t two, float s) {
  const __half2 h(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(two), __NV_E4M3));
  const __nv_bfloat162 b = __floats2bfloat162_rn(__low2float(h) * s, __high2float(h) * s);
  return *reinterpret_cast<const uint32_t*>(&b);
}
}  // namespace fp8_ldm

template <typename OutT>
__global__ __launch_bounds__(fp8_ldm::kThreads, 2) void moe_grouped_mma_fp8_ldm_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int m_tiles) {
  dgpp_pdl_wait();
  using namespace fp8_ldm;
  using fp4_pipe3::cp_async;
  using fp4_pipe3::commit;
  using fp4_pipe3::wait;
  using fp4_ldm::ldmatrix_x4;
  extern __shared__ __align__(16) uint8_t smem[];
  const MoeSegment seg = segs[blockIdx.y];
  const int m_tile = static_cast<int>(blockIdx.x) % m_tiles;
  const int n_tile = static_cast<int>(blockIdx.x) / m_tiles;
  const int z0 = m_tile * BM;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int m_rows = min(BM, seg.rows - z0);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int n0 = n_tile * BN;
  const int rs = v.scale_shift_rows, cs = v.scale_shift_cols;
  const int scale_cols = (k + (1 << cs) - 1) >> cs;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int wn = warp;  // 1 (m64) x 8 (n16)
  const int r = lane / 4, cc = (lane % 4) * 2;
  // Copies: activation chunk (row tid/4, 8 elements (tid%4)*8); codes row
  // tid/2, 16-byte half tid%2; the row's scale by the half-0 thread.
  const int a_row = tid / 4, a_kq = (tid % 4) * 8;
  const int b_row = tid / 2, b_half = tid % 2;
  const int gn = n0 + b_row;
  const bool b_ok = gn < n;
  const uint8_t* b_codes = v.payload + static_cast<size_t>(b_ok ? gn : 0) * k;
  const float* b_scales = v.scales + (static_cast<size_t>(b_ok ? gn : 0) >> rs) * scale_cols;
  const bool a_ok = a_row < m_rows;
  const uint16_t* a_src = act;
  if (a_ok) {
    const int srow = seg.row0 + z0 + a_row;
    a_src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride;
  }
  const int stages = k / BK;  // k % 32 == 0 (the launcher's contract)
  const int live_slabs = (m_rows + 15) / 16;

  auto slotA = [&](int slot) { return reinterpret_cast<uint16_t*>(smem + static_cast<size_t>(slot) * kSlotBytes); };
  auto slotCodes = [&](int slot) { return smem + static_cast<size_t>(slot) * kSlotBytes + kABytes; };
  auto slotScale = [&](int slot) {
    return reinterpret_cast<float*>(smem + static_cast<size_t>(slot) * kSlotBytes + kABytes + kCodeBytes);
  };
  auto issue = [&](int s, int slot) {
    const int k0 = s * BK;
    {
      uint16_t* dst = slotA(slot) + static_cast<size_t>(a_row) * A_PAD + a_kq;
      const uint16_t* src = a_ok ? a_src + k0 + a_kq : act;
      if (act_vec != 0) {
        if (a_ok && (tid % 4) == 0)
          asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(src));
        cp_async(dst, src, 16, a_ok ? 16 : 0);
      } else {
        uint16_t e[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) e[h] = a_ok ? src[h] : static_cast<uint16_t>(0);
        *reinterpret_cast<uint4*>(dst) = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                                                    e[4] | (e[5] << 16), e[6] | (e[7] << 16));
      }
    }
    {
      // 16 codes = 16 bytes per half; k % 32 == 0 so a stage is in whole.
      cp_async(slotCodes(slot) + static_cast<size_t>(b_row) * kRawStride + b_half * 16,
               b_ok ? b_codes + k0 + b_half * 16 : v.payload, 16, b_ok ? 16 : 0);
      // The row's next 128-byte line of codes (stages s+4 .. s+7) into L2.
      if (b_half == 0 && b_ok && (s % 4) == 0) {
        const int nk = k0 + 4 * BK;
        if (nk < k) asm volatile("prefetch.global.L2 [%0];" ::"l"(b_codes + nk));
      }
    }
    if (b_half == 0) cp_async(slotScale(slot) + b_row, b_scales + (k0 >> cs), 4, 4);
  };

  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < stages) issue(s, s);
    commit();
  }
  for (int s = 0; s < stages; ++s) {
    const int slot = s % kStages;
    wait<kStages - 2>();
    __syncthreads();
    if (s + kStages - 1 < stages) issue(s + kStages - 1, (s + kStages - 1) % kStages);
    commit();
    const uint16_t* a = slotA(slot);
    const uint8_t* codes = slotCodes(slot);
    const float* sc = slotScale(slot);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t bfrag[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int brow = wn * 16 + j * 8 + r;
        const uint8_t* row = codes + static_cast<size_t>(brow) * kRawStride + kk;
        const float s_row = sc[brow];
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(row + cc);      // k = cc, cc+1
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(row + cc + 8);  // k = cc+8, cc+9
        bfrag[j][0] = decode_pair_bf16(lo, s_row);
        bfrag[j][1] = decode_pair_bf16(hi, s_row);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= live_slabs) break;
        uint32_t af[4];
        ldmatrix_x4(af, a + static_cast<size_t>(i * 16 + (lane % 16)) * A_PAD + kk + (lane / 16) * 8);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
              : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bfrag[j][0]), "r"(bfrag[j][1]));
        }
      }
    }
  }
  wait<0>();

  // Epilogue: the warp's [64 x 16] slice, the accumulator stored as is (the
  // block scale was applied in the decode, as the reference does).
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row_lo = i * 16 + r;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int gcol = n0 + wn * 16 + j * 8 + cc;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gcol + col_off < n)
          fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + z0 + mm) * out_stride + gcol + col_off, val);
      };
      st(0, 0, acc[i][j][0]);
      st(0, 1, acc[i][j][1]);
      st(8, 0, acc[i][j][2]);
      st(8, 1, acc[i][j][3]);
    }
  }
}

// DGPP_MOE_FP8_SMALLK=on runs the small-k form below for k <= 256 (the
// prefill's down projection at k = 160); off by default until measured.
bool moe_fp8_smallk_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("DGPP_MOE_FP8_SMALLK");
    return v != nullptr && std::string(v) == "on";
  }();
  return on;
}

// The small-k form: the down projection's k is 160 bytes at
// TP=4 — five 32-deep stages, so in the one-tile kernel a block's
// prologue, epilogue and per-stage barriers are most of its life (the
// prefill profile: 669 us per down launch against 370 for a gate/up
// launch of the same FLOPs). Here one block stages its 64 x k activation
// tile ONCE, resident, and walks kNT n-tiles through a codes-only ring as
// one flat sequence of (n-tile, stage) copies, storing each n-tile's
// accumulators when its last stage lands — the same stages, fragments and
// MMA sequence per output element as the one-tile kernel, so bitwise.
// A tile 21.5 KB + a four-slot codes ring 26.6 KB: under the 48 KB default,
// two blocks per SM.
namespace fp8_ldm_smallk {
constexpr int kNT = 4;
constexpr int kMaxK = 256;
constexpr int kStages = 4;
constexpr size_t kSlotBytes = fp8_ldm::kCodeBytes + fp8_ldm::kScaleBytes;  // 6,656
// The resident activation tile's pitch is k + 8 elements (a 336-byte row at
// k = 160: not a multiple of 128, so ldmatrix stays conflict-free) and its
// bytes are the launch's: 21.5 KB at k = 160 plus the 26.6 KB ring = 48.1
// KB, two blocks per SM; at the k = 256 ceiling 33.8 KB and one block.
__host__ __device__ constexpr int a_pitch(int k) { return k + 8; }
__host__ __device__ constexpr size_t a_bytes(int k) {
  return static_cast<size_t>(fp8_ldm::BM) * static_cast<size_t>(a_pitch(k)) * 2;
}
__host__ __device__ constexpr size_t smem_bytes(int k) { return a_bytes(k) + kStages * kSlotBytes; }
static_assert(kSlotBytes % 16 == 0, "16-byte aligned");
}  // namespace fp8_ldm_smallk

template <typename OutT>
__global__ __launch_bounds__(fp8_ldm::kThreads, 2) void moe_grouped_mma_fp8_ldm_smallk_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int m_tiles, int n_groups) {
  dgpp_pdl_wait();
  using namespace fp8_ldm;
  using fp8_ldm_smallk::kNT;
  using fp4_pipe3::cp_async;
  using fp4_pipe3::commit;
  using fp4_pipe3::wait;
  using fp4_ldm::ldmatrix_x4;
  constexpr int kRing = fp8_ldm_smallk::kStages;
  const int kPitch = fp8_ldm_smallk::a_pitch(k);
  const size_t a_bytes = fp8_ldm_smallk::a_bytes(k);
  extern __shared__ __align__(16) uint8_t smem[];
  const MoeSegment seg = segs[blockIdx.y];
  const int m_tile = static_cast<int>(blockIdx.x) % m_tiles;
  const int n_group = static_cast<int>(blockIdx.x) / m_tiles;
  const int z0 = m_tile * BM;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int m_rows = min(BM, seg.rows - z0);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int rs = v.scale_shift_rows, cs = v.scale_shift_cols;
  const int scale_cols = (k + (1 << cs) - 1) >> cs;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int wn = warp;  // 1 (m64) x 8 (n16)
  const int r = lane / 4, cc = (lane % 4) * 2;
  const int b_row = tid / 2, b_half = tid % 2;
  const int stages = k / BK;
  const int n_tiles_total = (n + BN - 1) / BN;
  const int nt0 = n_group * kNT;
  const int live_nt = min(kNT, n_tiles_total - nt0);
  const int live_slabs = (m_rows + 15) / 16;

  uint16_t* a_tile = reinterpret_cast<uint16_t*>(smem);
  auto slotCodes = [&](int slot) {
    return smem + a_bytes + static_cast<size_t>(slot) * fp8_ldm_smallk::kSlotBytes;
  };
  auto slotScale = [&](int slot) {
    return reinterpret_cast<float*>(smem + a_bytes +
                                    static_cast<size_t>(slot) * fp8_ldm_smallk::kSlotBytes + kCodeBytes);
  };

  // The activation tile, resident: 64 rows x k, 16-byte chunks, one per
  // thread per pass (256 chunks = 64 rows x 4 chunks of 8 elements).
  {
    const int chunks_per_row = k / 8;
    const int total = BM * chunks_per_row;
    for (int c = tid; c < total; c += kThreads) {
      const int row = c / chunks_per_row, kq = (c % chunks_per_row) * 8;
      const bool ok = row < m_rows;
      uint16_t* dst = a_tile + static_cast<size_t>(row) * kPitch + kq;
      const uint16_t* src = act;
      if (ok) {
        const int srow = seg.row0 + z0 + row;
        src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride + kq;
      }
      if (act_vec != 0) {
        cp_async(dst, src, 16, ok ? 16 : 0);
      } else {
        uint16_t e[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) e[h] = ok ? src[h] : static_cast<uint16_t>(0);
        *reinterpret_cast<uint4*>(dst) = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                                                    e[4] | (e[5] << 16), e[6] | (e[7] << 16));
      }
    }
    commit();
  }

  // One n-tile's codes for one stage into a ring slot.
  auto issue = [&](int flat, int slot) {
    const int nt = flat / stages, s = flat % stages;
    const int k0 = s * BK;
    const int gn = (nt0 + nt) * BN + b_row;
    const bool b_ok = gn < n;
    const uint8_t* b_codes = v.payload + static_cast<size_t>(b_ok ? gn : 0) * k;
    const float* b_scales = v.scales + (static_cast<size_t>(b_ok ? gn : 0) >> rs) * scale_cols;
    cp_async(slotCodes(slot) + static_cast<size_t>(b_row) * kRawStride + b_half * 16,
             b_ok ? b_codes + k0 + b_half * 16 : v.payload, 16, b_ok ? 16 : 0);
    if (b_half == 0) cp_async(slotScale(slot) + b_row, b_scales + (k0 >> cs), 4, 4);
  };

  const int flat_total = live_nt * stages;
  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
  for (int f = 0; f < kRing - 1; ++f) {
    if (f < flat_total) issue(f, f);
    commit();
  }
  for (int f = 0; f < flat_total; ++f) {
    const int slot = f % kRing;
    wait<kRing - 2>();  // this flat stage's copies (and the A tile, committed first) have landed
    __syncthreads();
    if (f + kRing - 1 < flat_total) issue(f + kRing - 1, (f + kRing - 1) % kRing);
    commit();
    const int nt = f / stages, s = f % stages;
    const int k0 = s * BK;
    const uint8_t* codes = slotCodes(slot);
    const float* sc = slotScale(slot);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t bfrag[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int brow = wn * 16 + j * 8 + r;
        const uint8_t* row = codes + static_cast<size_t>(brow) * kRawStride + kk;
        const float s_row = sc[brow];
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(row + cc);
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(row + cc + 8);
        bfrag[j][0] = decode_pair_bf16(lo, s_row);
        bfrag[j][1] = decode_pair_bf16(hi, s_row);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= live_slabs) break;
        uint32_t af[4];
        ldmatrix_x4(af, a_tile + static_cast<size_t>(i * 16 + (lane % 16)) * kPitch + k0 + kk + (lane / 16) * 8);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
              : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bfrag[j][0]), "r"(bfrag[j][1]));
        }
      }
    }
    if (s == stages - 1) {
      // This n-tile is complete: its epilogue, then a fresh accumulator.
      const int n0 = (nt0 + nt) * BN;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row_lo = i * 16 + r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int gcol = n0 + wn * 16 + j * 8 + cc;
          auto st = [&](int row_off, int col_off, float val) {
            const int mm = row_lo + row_off;
            if (mm < m_rows && gcol + col_off < n)
              fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + z0 + mm) * out_stride + gcol + col_off, val);
          };
          st(0, 0, acc[i][j][0]);
          st(0, 1, acc[i][j][1]);
          st(8, 0, acc[i][j][2]);
          st(8, 1, acc[i][j][3]);
          acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
        }
      }
    }
  }
  wait<0>();
}

// DGPP_MOE_FP8_SWEEP=on runs the m-sweep form below wherever an expert
// holds more than one m-tile; off by default. Its domain is
// the large prefill chunk — 4x the rows per expert cost 1.9x on the
// one-tile kernel, 1.64x on the sweep — but that chunk measured only 3.6 %
// on an 8 K prefill and is not taken, and at the production 2,048-token
// chunk the sweep is a small loss: ragged routing hands it launches where
// one hot expert has two tiles and every other has one, and one block per
// SM hides less latency there than the one-tile kernel's two (GLM's
// 512-token prefill read 569 vs 544 ms with it on).
bool moe_fp8_sweep_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("DGPP_MOE_FP8_SWEEP");
    return v != nullptr && std::string(v) == "on";
  }();
  return on;
}

// The m-sweep form (2026-09-10): one block per (segment, n-tile, group of
// kMT m-tiles) that copies each k-stage's weight tile ONCE and runs every
// live m-tile of its group under it — where the one-tile kernel above runs
// one block per m-tile and so re-reads the expert's weights once per 64
// rows. At a 2,048-token prefill an expert holds ~40–60 rows (one tile) and
// the two forms are the same traffic; at 4,096 and 8,192 the one-tile form
// re-reads its weights two to four times over (the tile bench: 4x the rows
// cost 1.9x the time at the same weights). Each output element's k chain —
// the stages, the fragments, the MMA sequence — is the one-tile kernel's,
// so the outputs are bitwise. Three 27 KB stages (four A tiles, the codes,
// the scales) and kMT accumulator sets: one block per SM.
namespace fp8_ldm_sweep {
constexpr int kMT = 4;
constexpr int kStages = 3;
constexpr size_t kSlotBytes = size_t(kMT) * fp8_ldm::kABytes + fp8_ldm::kCodeBytes + fp8_ldm::kScaleBytes;
constexpr size_t kSmem = kStages * kSlotBytes;  // 81,408
static_assert(kSlotBytes % 16 == 0, "16-byte aligned slots");
}  // namespace fp8_ldm_sweep

template <typename OutT>
__global__ __launch_bounds__(fp8_ldm::kThreads, 1) void moe_grouped_mma_fp8_ldm_sweep_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, int act_vec,
    const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views,
    int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int m_groups) {
  dgpp_pdl_wait();
  using namespace fp8_ldm;
  using fp8_ldm_sweep::kMT;
  using fp4_pipe3::cp_async;
  using fp4_pipe3::commit;
  using fp4_pipe3::wait;
  using fp4_ldm::ldmatrix_x4;
  constexpr int kSweepStages = fp8_ldm_sweep::kStages;
  constexpr size_t kSweepSlot = fp8_ldm_sweep::kSlotBytes;
  extern __shared__ __align__(16) uint8_t smem[];
  const MoeSegment seg = segs[blockIdx.y];
  const int m_group = static_cast<int>(blockIdx.x) % m_groups;
  const int n_tile = static_cast<int>(blockIdx.x) / m_groups;
  const int z0 = m_group * kMT * BM;
  if (z0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int live_tiles = min(kMT, (seg.rows - z0 + BM - 1) / BM);
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int n0 = n_tile * BN;
  const int rs = v.scale_shift_rows, cs = v.scale_shift_cols;
  const int scale_cols = (k + (1 << cs) - 1) >> cs;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int wn = warp;  // 1 (m64) x 8 (n16)
  const int r = lane / 4, cc = (lane % 4) * 2;
  const int a_row = tid / 4, a_kq = (tid % 4) * 8;
  const int b_row = tid / 2, b_half = tid % 2;
  const int gn = n0 + b_row;
  const bool b_ok = gn < n;
  const uint8_t* b_codes = v.payload + static_cast<size_t>(b_ok ? gn : 0) * k;
  const float* b_scales = v.scales + (static_cast<size_t>(b_ok ? gn : 0) >> rs) * scale_cols;
  // Per m-tile: this thread's activation row (or none) and the tile's rows.
  int m_rows[kMT];
  const uint16_t* a_src[kMT];
  bool a_ok[kMT];
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    const int zt = z0 + mt * BM;
    m_rows[mt] = mt < live_tiles ? min(BM, seg.rows - zt) : 0;
    a_ok[mt] = a_row < m_rows[mt];
    a_src[mt] = act;
    if (a_ok[mt]) {
      const int srow = seg.row0 + zt + a_row;
      a_src[mt] = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride;
    }
  }
  const int stages = k / BK;  // k % 32 == 0 (the launcher's contract)

  auto slotA = [&](int slot, int mt) {
    return reinterpret_cast<uint16_t*>(smem + static_cast<size_t>(slot) * kSweepSlot +
                                       static_cast<size_t>(mt) * kABytes);
  };
  auto slotCodes = [&](int slot) {
    return smem + static_cast<size_t>(slot) * kSweepSlot + static_cast<size_t>(kMT) * kABytes;
  };
  auto slotScale = [&](int slot) {
    return reinterpret_cast<float*>(smem + static_cast<size_t>(slot) * kSweepSlot +
                                    static_cast<size_t>(kMT) * kABytes + kCodeBytes);
  };
  auto issue = [&](int s, int slot) {
    const int k0 = s * BK;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      if (mt >= live_tiles) break;
      uint16_t* dst = slotA(slot, mt) + static_cast<size_t>(a_row) * A_PAD + a_kq;
      const uint16_t* src = a_ok[mt] ? a_src[mt] + k0 + a_kq : act;
      if (act_vec != 0) {
        if (a_ok[mt] && (tid % 4) == 0)
          asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(src));
        cp_async(dst, src, 16, a_ok[mt] ? 16 : 0);
      } else {
        uint16_t e[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) e[h] = a_ok[mt] ? src[h] : static_cast<uint16_t>(0);
        *reinterpret_cast<uint4*>(dst) = make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16),
                                                    e[4] | (e[5] << 16), e[6] | (e[7] << 16));
      }
    }
    {
      cp_async(slotCodes(slot) + static_cast<size_t>(b_row) * kRawStride + b_half * 16,
               b_ok ? b_codes + k0 + b_half * 16 : v.payload, 16, b_ok ? 16 : 0);
      if (b_half == 0 && b_ok && (s % 4) == 0) {
        const int nk = k0 + 4 * BK;
        if (nk < k) asm volatile("prefetch.global.L2 [%0];" ::"l"(b_codes + nk));
      }
    }
    if (b_half == 0) cp_async(slotScale(slot) + b_row, b_scales + (k0 >> cs), 4, 4);
  };

  float acc[kMT][4][2][4];
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        acc[mt][i][j][0] = acc[mt][i][j][1] = acc[mt][i][j][2] = acc[mt][i][j][3] = 0.f;

#pragma unroll
  for (int s = 0; s < kSweepStages - 1; ++s) {
    if (s < stages) issue(s, s);
    commit();
  }
  for (int s = 0; s < stages; ++s) {
    const int slot = s % kSweepStages;
    wait<kSweepStages - 2>();
    __syncthreads();
    if (s + kSweepStages - 1 < stages) issue(s + kSweepStages - 1, (s + kSweepStages - 1) % kSweepStages);
    commit();
    const uint8_t* codes = slotCodes(slot);
    const float* sc = slotScale(slot);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t bfrag[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int brow = wn * 16 + j * 8 + r;
        const uint8_t* row = codes + static_cast<size_t>(brow) * kRawStride + kk;
        const float s_row = sc[brow];
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(row + cc);
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(row + cc + 8);
        bfrag[j][0] = decode_pair_bf16(lo, s_row);
        bfrag[j][1] = decode_pair_bf16(hi, s_row);
      }
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        if (mt >= live_tiles) break;
        const uint16_t* a = slotA(slot, mt);
        const int live_slabs = (m_rows[mt] + 15) / 16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i >= live_slabs) break;
          uint32_t af[4];
          ldmatrix_x4(af, a + static_cast<size_t>(i * 16 + (lane % 16)) * A_PAD + kk + (lane / 16) * 8);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(acc[mt][i][j][0]), "+f"(acc[mt][i][j][1]), "+f"(acc[mt][i][j][2]), "+f"(acc[mt][i][j][3])
                : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bfrag[j][0]), "r"(bfrag[j][1]));
          }
        }
      }
    }
  }
  wait<0>();

#pragma unroll
  for (int mt = 0; mt < kMT; ++mt) {
    if (mt >= live_tiles) break;
    const int zt = z0 + mt * BM;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row_lo = i * 16 + r;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int gcol = n0 + wn * 16 + j * 8 + cc;
        auto st = [&](int row_off, int col_off, float val) {
          const int mm = row_lo + row_off;
          if (mm < m_rows[mt] && gcol + col_off < n)
            fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + zt + mm) * out_stride + gcol + col_off, val);
        };
        st(0, 0, acc[mt][i][j][0]);
        st(0, 1, acc[mt][i][j][1]);
        st(8, 0, acc[mt][i][j][2]);
        st(8, 1, acc[mt][i][j][3]);
      }
    }
  }
}

// ---- the register form of the fp8 tile kernel (2026-11-29) -----------------
// The fp4 register form's idea for FP8 codes on a 1 x 32 scale grid (a scale
// a weight row and 32 codes: MXFP8). The tile kernel above copies every code
// byte into shared memory in 32-byte pieces, a quarter of a line a request,
// and reads it back once for each lane that shares the row: 197 GB/s of its
// bytes on Inkling 2's MXFP8 experts at eight rows.
//
// Here a lane loads its row's codes straight into registers and an
// instruction asks for whole lines, as in the fp4 form: the four lanes of a
// weight row hold 64 code bytes between them (four k16 steps, a 16-byte
// chunk a step), so the two lane groups of a row pair (q, q ^ 1) load one
// row's 128-byte line together, the even group the lower half of the even
// row's line and the upper half of the odd row's, the odd group the reverse.
// A code window is one line (128 k) and the activations keep 64-k windows,
// two a line. A step's sixteen codes reach the four lanes that multiply
// them in one shuffle a window: the lane that holds a step arranges its
// chunk as four words, word u the two code pairs lane u multiplies, and in
// round r every lane offers word (t + r) % 4 while lane t reads the lane
// holding step (t - r) % 4 of its row's half, in its own group for a line's
// lower half and in its partner group for the upper. After four rounds each
// lane holds its pairs of the window's four steps. The tile's scales are
// copied whole when the block starts, and only the activations ride a ring.
// Every output element is the tile kernel's ascending k16 chain over the same
// decoded weights, so the outputs are bitwise the tile kernel's.
namespace fp8_reg {
constexpr int BN = 128, kWin = 64;        // an activation window: 64 k, four k16 steps
constexpr int kLine = 128;                // a code window: 128 k, 128 code bytes a row, one line
constexpr int kThreads = 256;
constexpr int kAPad = kWin + 8;           // 144-byte activation rows: 16-byte aligned, conflict-free ldmatrix
constexpr int kScaleShift = 5;            // the grid this form takes: a scale a row and 32 codes
// The scales arrive as the checkpoint's exponent bytes (the view's
// fp8_exponents: [n, k / 32], the scale 2^(byte - 127)), a quarter of the
// F32 scales' bytes from memory and in shared memory.
constexpr size_t a_win_bytes(int tile_rows) { return static_cast<size_t>(tile_rows) * kAPad * 2; }
constexpr size_t scale_tile_bytes(int k) {
  return (static_cast<size_t>(BN) * static_cast<size_t>(k >> kScaleShift) + 15) / 16 * 16;
}
constexpr size_t kMaxSmem = 96 * 1024;
}  // namespace fp8_reg

template <typename OutT, int TileRows>
__global__ __launch_bounds__(fp8_reg::kThreads) void moe_grouped_mma_fp8_reg_kernel(
    const uint16_t* __restrict__ act, size_t act_stride, const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views, int which, OutT* __restrict__ out,
    size_t out_stride, int n, int k, int n_tiles) {
  dgpp_pdl_wait();
  using namespace fp8_reg;
  using fp8_ldm::decode_pair_bf16;
  using fp4_ldm::ldmatrix_x4;
  using fp4_pipe3::commit;
  using fp4_pipe3::cp_async;
  using fp4_pipe3::wait;
  static_assert(TileRows == 16 || TileRows == 64);
  constexpr size_t kAWin = a_win_bytes(TileRows);
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int q = lane / 4, t = lane % 4;  // the lane's weight row inside an n8 tile, its k16 step of a half line
  const int odd = q & 1;
  const int scale_cols = k >> kScaleShift;
  const int windows = (k + kWin - 1) / kWin;  // the last may be half a window (k a multiple of 32)
  const int lines = (k + kLine - 1) / kLine;
  uint8_t* sScales = smem + 2 * kAWin;
  auto slotA = [&](int slot) { return reinterpret_cast<uint16_t*>(smem + static_cast<size_t>(slot) * kAWin); };

  const MoeSegment seg = segs[static_cast<int>(blockIdx.x) / n_tiles];
  if (seg.rows <= 0) return;  // a segment without rows (no barrier yet)
  const int n0 = (static_cast<int>(blockIdx.x) % n_tiles) * BN;
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int tile_n = min(BN, n - n0);
  const uint8_t* tile_scales = v.fp8_exponents + static_cast<size_t>(n0) * scale_cols;
  const int m_rows = min(TileRows, seg.rows);
  const int live_slabs = (m_rows + 15) / 16;
  // The lane's two loads a line in each of the warp's n8 tiles: chunk c_even
  // of the pair's even row and chunk c_odd of its odd row. The lane's own
  // row's chunk is in the line's lower half, its partner's in the upper.
  const int c_even = odd * 4 + t, c_odd = (odd ^ 1) * 4 + t;
  const uint8_t* p_even[2];
  const uint8_t* p_odd[2];
  bool ok_even[2], ok_odd[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int be = warp * 16 + j * 8 + (q & ~1), bo = be + 1;
    ok_even[j] = be < tile_n;
    ok_odd[j] = bo < tile_n;
    p_even[j] = v.payload + static_cast<size_t>(n0 + (ok_even[j] ? be : 0)) * k + c_even * 16;
    p_odd[j] = v.payload + static_cast<size_t>(n0 + (ok_odd[j] ? bo : 0)) * k + c_odd * 16;
  }
  float acc[TileRows / 16][2][4];
#pragma unroll
  for (int i = 0; i < TileRows / 16; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  // The tile's scale exponents in address order (rows past the tile are
  // never read): 16-byte copies from a 16-byte aligned tile, 4-byte ones
  // from a 4-byte aligned one, a byte a thread otherwise.
  {
    const int total = static_cast<int>(scale_tile_bytes(k)), valid = tile_n * scale_cols;
    const uintptr_t at = reinterpret_cast<uintptr_t>(tile_scales);
    if ((at % 16) == 0) {
      for (int off = tid * 16; off < total; off += kThreads * 16) {
        const int in = max(0, min(16, valid - off));
        cp_async(sScales + off, in > 0 ? tile_scales + off : v.fp8_exponents, 16, in);
      }
    } else if ((at % 4) == 0) {
      for (int off = tid * 4; off < total; off += kThreads * 4) {
        const int in = max(0, min(4, valid - off));
        cp_async(sScales + off, in > 0 ? tile_scales + off : v.fp8_exponents, 4, in);
      }
    } else {
      for (int off = tid; off < valid; off += kThreads) sScales[off] = tile_scales[off];
    }
  }
  // A window's activations: 128 bytes a row, a 16-byte chunk a copy. Absent
  // rows arrive as zeros; slabs past the segment's rows are never read.
  auto issue_act = [&](int win, int slot) {
    for (int idx = tid; idx < live_slabs * 16 * (kWin / 8); idx += kThreads) {
      const int mm = idx / (kWin / 8), kq = (idx % (kWin / 8)) * 8;
      const int gk = win * kWin + kq;
      const bool in = mm < m_rows && gk < k;
      const uint16_t* src = act;
      if (in) {
        const int srow = seg.row0 + mm;
        src = act + static_cast<size_t>(act_rows != nullptr ? act_rows[srow] : srow) * act_stride + gk;
      }
      cp_async(slotA(slot) + static_cast<size_t>(mm) * kAPad + kq, src, 16, in ? 16 : 0);
    }
  };
  // A line of codes: own[j] is the lane's chunk of its own row (the line's
  // lower half), other[j] its chunk of the partner row (the upper half). A
  // chunk past the row's end is not loaded.
  auto load_line = [&](int line, uint4 (&own)[2], uint4 (&other)[2]) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      uint4 we = make_uint4(0u, 0u, 0u, 0u), wo = make_uint4(0u, 0u, 0u, 0u);
      if (ok_even[j] && line * kLine + c_even * 16 < k)
        we = *reinterpret_cast<const uint4*>(p_even[j] + static_cast<size_t>(line) * kLine);
      if (ok_odd[j] && line * kLine + c_odd * 16 < k)
        wo = *reinterpret_cast<const uint4*>(p_odd[j] + static_cast<size_t>(line) * kLine);
      own[j] = odd ? wo : we;
      other[j] = odd ? we : wo;
    }
  };

  uint4 own[2], other[2], own_next[2], other_next[2];
  issue_act(0, 0);
  commit();
  load_line(0, own, other);
  for (int win = 0; win < windows; ++win) {
    const int half = win & 1;  // the window is the lower or the upper half of its line
    if (win + 1 < windows) issue_act(win + 1, (win + 1) & 1);
    commit();
    if (half == 0 && win / 2 + 1 < lines) load_line(win / 2 + 1, own_next, other_next);
    // The lanes that hold this half of the lane's row: its own group, or its
    // partner group for the upper half.
    const int group = half ? ((lane & ~3) ^ 4) : (lane & ~3);
    uint4 wcur[2];
    wcur[0] = half ? other[0] : own[0];
    wcur[1] = half ? other[1] : own[1];
    // The window's code pairs to the lanes that multiply them: this lane's
    // chunk as four words, word u = [pair u, pair u + 4] of its sixteen codes
    // (the k16 fragment's two pairs of lane u), offered in rotation.
    uint32_t pairs[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t tr0 = (wcur[j].x & 0xFFFFu) | (wcur[j].z << 16);
      const uint32_t tr1 = (wcur[j].x >> 16) | (wcur[j].z & 0xFFFF0000u);
      const uint32_t tr2 = (wcur[j].y & 0xFFFFu) | (wcur[j].w << 16);
      const uint32_t tr3 = (wcur[j].y >> 16) | (wcur[j].w & 0xFFFF0000u);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int u = (t + r) & 3;
        const uint32_t offer = u == 0 ? tr0 : u == 1 ? tr1 : u == 2 ? tr2 : tr3;
        const int step = (t - r) & 3;  // the step the lane read from holds
        const uint32_t got = __shfl_sync(0xffffffffu, offer, group | step);
        // pairs[j][step], the step a function of the lane: four selects.
        pairs[j][0] = step == 0 ? got : (r == 0 ? 0u : pairs[j][0]);
        pairs[j][1] = step == 1 ? got : (r == 0 ? 0u : pairs[j][1]);
        pairs[j][2] = step == 2 ? got : (r == 0 ? 0u : pairs[j][2]);
        pairs[j][3] = step == 3 ? got : (r == 0 ? 0u : pairs[j][3]);
      }
    }
    wait<1>();        // this window's activations (and the scale tile) landed for this thread
    __syncthreads();  // ... and for every thread
    const uint16_t* a = slotA(win & 1);
#pragma unroll
    for (int sp = 0; sp < kWin / 16; ++sp) {
      if (win * kWin + sp * 16 >= k) break;  // past the row's end in a last half window
      uint32_t bfrag[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int bn = warp * 16 + j * 8 + q;
        const float sc = fp4_ldm::e8m0_to_float(
            sScales[static_cast<size_t>(bn) * scale_cols + win * (kWin >> kScaleShift) + (sp >> 1)]);
        bfrag[j][0] = decode_pair_bf16(pairs[j][sp] & 0xFFFFu, sc);
        bfrag[j][1] = decode_pair_bf16(pairs[j][sp] >> 16, sc);
      }
#pragma unroll
      for (int i = 0; i < TileRows / 16; ++i) {
        if (i >= live_slabs) break;
        uint32_t af[4];
        ldmatrix_x4(af, a + static_cast<size_t>(i * 16 + (lane % 16)) * kAPad + sp * 16 + (lane / 16) * 8);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
              : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bfrag[j][0]), "r"(bfrag[j][1]));
        }
      }
    }
    __syncthreads();  // everyone is past this window's activations: its slot takes the window after next
    if (half) {
      own[0] = own_next[0];
      own[1] = own_next[1];
      other[0] = other_next[0];
      other[1] = other_next[1];
    }
  }
  wait<0>();

  // Epilogue: the warp's [TileRows x 16] slice, the accumulator stored as is
  // (the block scale was applied in the decode, as the tile kernel does).
#pragma unroll
  for (int i = 0; i < TileRows / 16; ++i) {
    const int row_lo = i * 16 + q;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int gcol = n0 + warp * 16 + j * 8 + t * 2;
      auto st = [&](int row_off, int col_off, float val) {
        const int mm = row_lo + row_off;
        if (mm < m_rows && gcol + col_off < n)
          fp8_gemv::store_dot(out + static_cast<size_t>(seg.row0 + mm) * out_stride + gcol + col_off, val);
      };
      st(0, 0, acc[i][j][0]);
      st(0, 1, acc[i][j][1]);
      st(8, 0, acc[i][j][2]);
      st(8, 1, acc[i][j][3]);
    }
  }
}

template <typename OutT, int TileRows>
void launch_moe_grouped_mma_fp8_reg(const uint16_t* act, size_t act_stride, const int32_t* act_rows,
                                    const MoeSegment* segs, int n_segs, const MoeExpertView* views, int which, OutT* out,
                                    size_t out_stride, int n, int k, cudaStream_t stream) {
  using namespace fp8_reg;
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out) throw std::invalid_argument("moe grouped mma fp8 reg: null pointer");
  const size_t tile_smem = 2 * a_win_bytes(TileRows) + scale_tile_bytes(k);
  static size_t opted = 0;  // the dynamic smem opt-in, raised once per instantiation and size
  if (tile_smem > opted) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(moe_grouped_mma_fp8_reg_kernel<OutT, TileRows>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(tile_smem)));
    opted = tile_smem;
  }
  const int n_tiles = (n + BN - 1) / BN;
  if (static_cast<size_t>(n_tiles) * static_cast<size_t>(n_segs) > 0x7fffffffu)
    throw std::invalid_argument("moe grouped mma fp8 reg: grid too large");
  moe_grouped_mma_fp8_reg_kernel<OutT, TileRows><<<static_cast<unsigned>(n_tiles * n_segs), kThreads, tile_smem, stream>>>(
      act, act_stride, act_rows, segs, views, which, out, out_stride, n, k, n_tiles);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <typename OutT>
void launch_moe_grouped_mma_fp8_ldm(const uint16_t* act, size_t act_stride,
                                    const int32_t* act_rows, const MoeSegment* segs,
                                    int n_segs, int max_rows, const MoeExpertView* views,
                                    int which, OutT* out, size_t out_stride, int n, int k,
                                    cudaStream_t stream) {
  using namespace fp8_ldm;
  const int m_tiles = (max_rows + BM - 1) / BM;
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  static bool opted_in = false;  // the dynamic smem opt-in, once per OutT
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(moe_grouped_mma_fp8_ldm_kernel<OutT>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(kSmem)));
    opted_in = true;
  }
  const unsigned n_tiles = static_cast<unsigned>((n + BN - 1) / BN);
  if (k <= fp8_ldm_smallk::kMaxK && moe_fp8_smallk_enabled()) {
    // The small-k form: the activation tile resident, kNT n-tiles through
    // a codes-only ring (bitwise the one-tile kernel).
    using fp8_ldm_smallk::kNT;
    const size_t smallk_smem = fp8_ldm_smallk::smem_bytes(k);
    static size_t smallk_opted = 0;
    if (smallk_smem > smallk_opted) {
      DGPP_CUDA_OK(cudaFuncSetAttribute(moe_grouped_mma_fp8_ldm_smallk_kernel<OutT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(fp8_ldm_smallk::smem_bytes(fp8_ldm_smallk::kMaxK))));
      smallk_opted = fp8_ldm_smallk::smem_bytes(fp8_ldm_smallk::kMaxK);
    }
    const int n_groups = (static_cast<int>(n_tiles) + kNT - 1) / kNT;
    const dim3 grid(static_cast<unsigned>(n_groups) * static_cast<unsigned>(m_tiles),
                    static_cast<unsigned>(n_segs), 1u);
    moe_grouped_mma_fp8_ldm_smallk_kernel<OutT><<<grid, kThreads, smallk_smem, stream>>>(
        act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n, k,
        m_tiles, n_groups);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  if (m_tiles > 1 && moe_fp8_sweep_enabled()) {
    // More than one m-tile somewhere: the sweep form reads each weight tile
    // once per kMT m-tiles instead of once per m-tile (bitwise the one-tile
    // kernel; the tile bench and glm/qwen_moe_test hold both to the
    // reference).
    using fp8_ldm_sweep::kMT;
    static bool sweep_opted = false;
    if (!sweep_opted) {
      DGPP_CUDA_OK(cudaFuncSetAttribute(moe_grouped_mma_fp8_ldm_sweep_kernel<OutT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(fp8_ldm_sweep::kSmem)));
      sweep_opted = true;
    }
    const int m_groups = (max_rows + kMT * BM - 1) / (kMT * BM);
    const dim3 grid(n_tiles * static_cast<unsigned>(m_groups), static_cast<unsigned>(n_segs), 1u);
    moe_grouped_mma_fp8_ldm_sweep_kernel<OutT><<<grid, kThreads, fp8_ldm_sweep::kSmem, stream>>>(
        act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n, k,
        m_groups);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  const dim3 grid(n_tiles * static_cast<unsigned>(m_tiles), static_cast<unsigned>(n_segs), 1u);
  moe_grouped_mma_fp8_ldm_kernel<OutT><<<grid, kThreads, kSmem, stream>>>(
      act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n, k, m_tiles);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <typename OutT>
void launch_moe_grouped_mma_fp4_pipe3(const uint16_t* act, size_t act_stride,
                                      const int32_t* act_rows, const MoeSegment* segs,
                                      int n_segs, int max_rows, int rows_per_block,
                                      const MoeExpertView* views, int which, OutT* out,
                                      size_t out_stride, int n, int k, cudaStream_t stream) {
  using namespace fp4_pipe3;
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped mma fp4 pipe3: null pointer");
  check_fp4_mma_shape(k, "moe grouped mma fp4 pipe3");
  if (rows_per_block > 0 && (rows_per_block % BM) != 0)
    throw std::invalid_argument("moe grouped mma fp4 pipe3: rows_per_block % 128");
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) / rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  static bool opted_in = false;  // the dynamic smem opt-in, once per OutT
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(moe_grouped_mma_fp4_pipe3_kernel<OutT>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(kSmem)));
    opted_in = true;
  }
  const dim3 grid((n + BN - 1) / BN, static_cast<unsigned>(n_segs), z_ext);
  moe_grouped_mma_fp4_pipe3_kernel<OutT><<<grid, kThreads, kSmem, stream>>>(
      act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n, k,
      rows_per_block);
  DGPP_CUDA_OK(cudaGetLastError());
}

void check_fp4_mma_shape(int k, const char* who, int fp4_group) {
  if (k <= 0 || (k % fp4_group) != 0)
    throw std::invalid_argument(std::string(who) + ": k must be a positive multiple of " +
                                std::to_string(fp4_group));
}

// The production fp4 grouped launcher: the ldmatrix kernel on every shape
// (2026-09-08 evening, moe_tile_bench at 512 / 2,048 / 8,192 tokens: gate
// 1.90 / 2.37 / 5.0 ms against the reference tile's 2.76 / 3.70 / 9.9,
// down 2.03 / 3.21 / 7.89 against the two-stage kernel's 2.61 / 3.84 /
// 9.58). Bitwise the reference on both shapes (the bench's checks and
// glm_moe_test's segment pin).
template <typename OutT, int WarpK = 0>
void launch_moe_grouped_mma_fp4(const uint16_t* act, size_t act_stride, const int32_t* act_rows,
                                const MoeSegment* segs, int n_segs, int max_rows,
                                int rows_per_block, const MoeExpertView* views, int which,
                                OutT* out, size_t out_stride, int n, int k, cudaStream_t stream,
                                int fp4_group, int tile_rows = 64) {
  // Short segments fit in one register tile. Packed down reuses
  // the contiguous warp loads for long segments by splitting M.
  constexpr bool packed_down = WarpK == 320 || WarpK == 640;
  if (packed_down || moe_fp4_reg_shape(act, act_stride, max_rows, rows_per_block, k, fp4_group)) {
    auto reg = [&]<int Rows>() {
      const int m_tiles = packed_down && Rows == 64 ? (max_rows + 63) / 64 : 1;
      launch_moe_grouped_mma_fp4_reg<OutT, Rows, WarpK>(act, act_stride, act_rows, segs, n_segs, views, which,
                                                       out, out_stride, n, k, stream, m_tiles);
    };
    if (max_rows <= 16) return reg.template operator()<16>();
    if (max_rows <= 32) return reg.template operator()<32>();
    return reg.template operator()<64>();
  }
  // MiniMax can use a smaller activation ring for short expert segments.
  // Each dot retains the same ascending-k16 MMA chain and final division.
  const auto launch = [&]<int Rows>() {
    launch_moe_grouped_mma_fp4_ldm<OutT, Rows, WarpK>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                               rows_per_block, views, which, out, out_stride, n, k,
                                               stream, fp4_group);
  };
  if constexpr (packed_down)
    return;
  else if constexpr (WarpK)
    launch.template operator()<64>();
  else if (tile_rows == 16)
    launch.template operator()<16>();
  else if (tile_rows == 64)
    launch.template operator()<64>();
  else
    throw std::invalid_argument("moe grouped mma fp4: tile_rows must be 16 or 64");
}

// The retired 64 x 128 x 32 two-stage cp.async kernel (bench variant 14).
template <typename OutT>
void launch_moe_grouped_mma_fp4_tile2(const uint16_t* act, size_t act_stride,
                                      const int32_t* act_rows,
                                      const MoeSegment* segs, int n_segs, int max_rows,
                                      int rows_per_block, const MoeExpertView* views,
                                      int which, OutT* out, size_t out_stride, int n,
                                      int k, cudaStream_t stream) {
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped mma fp4: null pointer");
  check_fp4_mma_shape(k, "moe grouped mma fp4");
  if (max_rows <= 0)
    throw std::invalid_argument("moe grouped mma fp4: max_rows must be positive");
  if (rows_per_block > 0 && (rows_per_block % fp4_tile::BM) != 0)
    throw std::invalid_argument(
        "moe grouped mma fp4: rows_per_block must be a multiple of 64");
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) /
                                                     rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  const dim3 grid((n + fp4_tile::BN - 1) / fp4_tile::BN, static_cast<unsigned>(n_segs),
                  z_ext);
  moe_grouped_mma_fp4_kernel<OutT><<<grid, fp4_tile::kThreads, 0, stream>>>(
      act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n,
      k, rows_per_block);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <typename OutT>
void launch_dense_mma_fp4(const uint16_t* act, size_t act_stride,
                          const Fp4Matrix& w, OutT* out, int m, int n, int k,
                          cudaStream_t stream) {
  using namespace mma_tile;
  if (m <= 0 || n <= 0) return;
  if (!act || !w.payload || !w.scales || !w.global_scale || !out)
    throw std::invalid_argument("dense mma fp4: null pointer");
  check_fp4_mma_shape(k, "dense mma fp4");
  if (w.rows < n || w.cols != k)
    throw std::invalid_argument("dense mma fp4: matrix geometry does not match n, k");
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  const dim3 grid((n + BN - 1) / BN, 1u, static_cast<unsigned>((m + BM - 1) / BM));
  moe_grouped_mma_fp4_ref_kernel<OutT, 128, 64, 64, 3><<<grid, kThreads, 0, stream>>>(
      act, act_stride, act_vec, nullptr, nullptr, nullptr, 0, out,
      static_cast<size_t>(n), n, k, BM, MoeSegment{0, m, 0}, MoeExpertView::of(w));
  DGPP_CUDA_OK(cudaGetLastError());
}

// The reference kernel's grouped form (the bench's and the gate's second
// implementation): the synchronous 128 x 64 x 64 tile over the same segments.
template <typename OutT>
void launch_moe_grouped_mma_fp4_ref(const uint16_t* act, size_t act_stride,
                                    const int32_t* act_rows, const MoeSegment* segs,
                                    int n_segs, int max_rows, int rows_per_block,
                                    const MoeExpertView* views, int which, OutT* out,
                                    size_t out_stride, int n, int k,
                                    cudaStream_t stream, int variant = 0) {
  using namespace mma_tile;
  if (n_segs <= 0 || n <= 0) return;
  if (!act || !segs || !views || !out)
    throw std::invalid_argument("moe grouped mma fp4 ref: null pointer");
  check_fp4_mma_shape(k, "moe grouped mma fp4 ref");
  if (variant != 13 && rows_per_block > 0 &&
      (rows_per_block % ((variant == 1 || variant == 14) ? 64 : BM)) != 0)
    throw std::invalid_argument("moe grouped mma fp4 ref: rows_per_block % tile rows");
  const unsigned z_ext = rows_per_block > 0
                             ? static_cast<unsigned>((max_rows + rows_per_block - 1) /
                                                     rows_per_block)
                             : 1u;
  if (rows_per_block <= 0) rows_per_block = INT_MAX;
  const int act_vec =
      (reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0) ? 1 : 0;
  const int bn = (variant >= 5 && variant <= 7) ? 128 : BN;
  const dim3 grid((n + bn - 1) / bn, static_cast<unsigned>(n_segs), z_ext);
#define DGPP_FP4_REF_LAUNCH(...)                                                        \
  moe_grouped_mma_fp4_ref_kernel<OutT, __VA_ARGS__><<<grid, kThreads, 0, stream>>>(   \
      act, act_stride, act_vec, act_rows, segs, views, which, out, out_stride, n, k, \
      rows_per_block, MoeSegment{}, MoeExpertView{})
  switch (variant) {
    case 1: DGPP_FP4_REF_LAUNCH(64, 64, 64, 3); break;    // 64-row tiles
    case 2: DGPP_FP4_REF_LAUNCH(128, 64, 32, 4); break;   // 32-deep, 4 blocks/SM
    case 3: DGPP_FP4_REF_LAUNCH(128, 64, 32, 2); break;   // 32-deep, 2 blocks/SM
    case 4: DGPP_FP4_REF_LAUNCH(128, 64, 64, 4); break;   // 64-deep, 4 blocks/SM
    case 5: DGPP_FP4_REF_LAUNCH(128, 128, 32, 3); break;  // 128-wide n-tile, 32-deep
    case 6: DGPP_FP4_REF_LAUNCH(128, 128, 64, 2); break;  // 128-wide n-tile, 64-deep
    case 7: DGPP_FP4_REF_LAUNCH(128, 128, 32, 2); break;  // 128-wide, 32-deep, regs free
    case 8: DGPP_FP4_REF_LAUNCH(128, 64, 64, 3, 1); break;  // decomposition: no weight loads
    case 9: DGPP_FP4_REF_LAUNCH(128, 64, 64, 3, 2); break;  // no activation loads
    case 10: DGPP_FP4_REF_LAUNCH(128, 64, 64, 3, 3); break; // neither: decode + barriers + MMA
    case 11: DGPP_FP4_REF_LAUNCH(128, 64, 64, 3, 4); break; // loads + decode + barriers, no MMA
    case 12:  // the three-stage cp.async kernel (bitwise the reference)
      launch_moe_grouped_mma_fp4_pipe3<OutT>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                             rows_per_block == INT_MAX ? 0 : rows_per_block, views,
                                             which, out, out_stride, n, k, stream);
      break;
    case 13:  // the ldmatrix kernel (bitwise the reference; the production launcher)
      launch_moe_grouped_mma_fp4_ldm<OutT>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                           rows_per_block == INT_MAX ? 0 : rows_per_block, views,
                                           which, out, out_stride, n, k, stream, kFp4Group);
      break;
    case 14:  // the retired two-stage 64 x 128 x 32 kernel (bitwise the reference)
      launch_moe_grouped_mma_fp4_tile2<OutT>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                             rows_per_block == INT_MAX ? 0 : rows_per_block, views,
                                             which, out, out_stride, n, k, stream);
      break;
    default: DGPP_FP4_REF_LAUNCH(128, 64, 64, 3);         // the reference
  }
#undef DGPP_FP4_REF_LAUNCH
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

namespace {
// One CTA owns a complete group of rows. Read all the original values
// into registers before any thread overwrites a neighbour's input.
template <int K>
__device__ void pack_warp_rows(const MoeExpertView& v, int n) {
  using G = fp4_gemv::Geom<K>;
  constexpr int rows = G::rows_per_step, chunks = rows * G::row_chunks;
  static_assert(chunks == 160);
  if (blockIdx.x * rows >= n) return;
  const int i = threadIdx.x;
  const size_t start = size_t(blockIdx.x) * chunks;
  auto* codes = reinterpret_cast<uint4*>(const_cast<uint8_t*>(v.payload)) + start;
  auto* scales = reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(v.fp4_scales)) + start;
  const uint4 code = codes[i];
  const uint16_t scale = scales[i];
  const size_t dst = fp4_gemv::warp_chunk<K>(i / G::row_chunks, i % G::row_chunks);
  __syncthreads();
  codes[dst] = code;
  scales[dst] = scale;
}

template <int H, int I>
__global__ void nvfp4_warp_pack_kernel(const MoeExpertView* views) {
  dgpp_pdl_wait();
  static_assert(I % fp4_gemv::Geom<H>::rows_per_step == 0 && H % fp4_gemv::Geom<I>::rows_per_step == 0);
  const auto& v = views[blockIdx.y];
  if (blockIdx.y % 3 == 2)
    pack_warp_rows<I>(v, H);
  else
    pack_warp_rows<H>(v, I);
}

template <int H, int I, int Routes>
void warp_slots(const uint16_t* x, const int32_t* ids, const int32_t* order, const MoeExpertView* views,
                uint16_t* act, float* out, int* counter, int tokens, float limit, cudaStream_t stream) {
  constexpr int threads = fp8_gemv::kThreads;
  constexpr int gate_rows = fp4_gemv::Geom<H>::rows_per_block;
  constexpr int down_rows = fp4_gemv::Geom<I>::rows_per_block;
  constexpr int tiles = (H + down_rows - 1) / down_rows;
  const int live = Routes * tokens, slots = (Routes + 1) * tokens;
  static const int blocks = [] {
    int dev, sms, active;
    DGPP_CUDA_OK(cudaGetDevice(&dev));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    DGPP_CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, moe_slot_down_fp4_kernel<I, false, kFp4Group, true>, threads, fp8_gemv::smem_bytes(1, I)));
    if (active < 1) throw std::runtime_error("NVFP4 warp slots: the down kernel fits no block");
    return sms * active;
  }();
  const dim3 grid((I + gate_rows - 1) / gate_rows, live);
  moe_slot_gate_up_swiglu_fp4_kernel<H, false, kFp4Group, false, true>
      <<<grid, threads, fp8_gemv::smem_bytes(1, H), stream>>>(
          x, H, ids, order, views, I, 0, 0, nullptr, nullptr, nullptr, nullptr,
          act, I, slots, Routes, limit, -1, 7, 7);
  DGPP_CUDA_OK(cudaGetLastError());
  moe_slot_down_fp4_kernel<I, false, kFp4Group, true>
      <<<blocks, threads, fp8_gemv::smem_bytes(1, I), stream>>>(
          act, I, ids, order, views, H, 0, 0, nullptr, nullptr, out, H, slots, Routes, -1, 7, 7, tiles, counter, live);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace

void launch_nvfp4_warp_pack(const MoeExpertView* views, int experts, int hidden, int inter, cudaStream_t stream) {
  if (!views || experts <= 0 || experts > 65535 / 3 || !nvfp4_warp_supported(hidden, inter, 10))
    throw std::invalid_argument("invalid NVFP4 warp table");
  const dim3 grid(inter / fp4_gemv::Geom<2560>::rows_per_step, experts * 3);
  if (inter == 320)
    nvfp4_warp_pack_kernel<2560, 320><<<grid, 160, 0, stream>>>(views);
  else
    nvfp4_warp_pack_kernel<2560, 640><<<grid, 160, 0, stream>>>(views);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_nvfp4_warp_slots(const uint16_t* hidden, const int32_t* ids, const int32_t* order,
                              const MoeExpertView* views, uint16_t* act, float* out, int* counter,
                              int tokens, int inter, float limit, cudaStream_t stream) {
  if (inter == 320)
    warp_slots<2560, 320, 10>(hidden, ids, order, views, act, out, counter, tokens, limit, stream);
  else if (inter == 640)
    warp_slots<2560, 640, 10>(hidden, ids, order, views, act, out, counter, tokens, limit, stream);
  else
    throw std::invalid_argument("invalid NVFP4 warp slot shape");
}

template <typename Out>
void launch_nvfp4_warp_mma(const uint16_t* act, size_t act_stride, const int32_t* act_rows,
                           const MoeSegment* segs, int n_segs, int max_rows, int rows_per_block,
                           const MoeExpertView* views, int which, Out* out, size_t out_stride,
                           int n, int k, cudaStream_t stream) {
  auto launch = [&]<int K>() {
    launch_moe_grouped_mma_fp4<Out, K>(act, act_stride, act_rows, segs, n_segs, max_rows, rows_per_block,
                                       views, which, out, out_stride, n, K, stream, kFp4Group);
  };
  if constexpr (std::is_same_v<Out, uint16_t>) {
    if (k == 2560 && (n == 320 || n == 640) && (which == 0 || which == 1))
      return launch.template operator()<2560>();
  } else {
    if (!moe_fp4_reg_shape(act, act_stride, std::min(64, max_rows), rows_per_block, k, kFp4Group))
      throw std::invalid_argument("invalid NVFP4 warp down activation or segment geometry");
    if (n == 2560 && which == 2 && k == 320) return launch.template operator()<320>();
    if (n == 2560 && which == 2 && k == 640) return launch.template operator()<640>();
  }
  throw std::invalid_argument("invalid NVFP4 warp prefill shape");
}

template void launch_nvfp4_warp_mma(const uint16_t*, size_t, const int32_t*, const MoeSegment*, int, int, int,
                                    const MoeExpertView*, int, uint16_t*, size_t, int, int, cudaStream_t);
template void launch_nvfp4_warp_mma(const uint16_t*, size_t, const int32_t*, const MoeSegment*, int, int, int,
                                    const MoeExpertView*, int, float*, size_t, int, int, cudaStream_t);

void launch_moe_grouped_gemv_fp4_bf16(const uint16_t* act, size_t act_stride,
                                      const MoeSegment* segs, int n_segs,
                                      int max_rows, int rows_per_block,
                                      const MoeExpertView* views, int which,
                                      uint16_t* out, size_t out_stride, int n,
                                      int k, cudaStream_t stream, int fp4_group) {
  launch_moe_grouped_gemv_fp4<uint16_t>(act, act_stride, segs, n_segs, max_rows,
                                        rows_per_block, views, which, out,
                                        out_stride, n, k, stream, fp4_group);
}

void moe_set_fp8_ldm(bool on) { g_fp8_ldm_enabled = on; }

bool moe_grouped_mma_fp8_reg_accepts(const uint16_t* act, size_t act_stride, int max_rows, int k) {
  return max_rows > 0 && max_rows <= 64 && k >= 64 && (k % 32) == 0 &&
         2 * fp8_reg::a_win_bytes(max_rows <= 16 ? 16 : 64) + fp8_reg::scale_tile_bytes(k) <= fp8_reg::kMaxSmem &&
         reinterpret_cast<uintptr_t>(act) % 16 == 0 && (act_stride % 8) == 0;
}

void launch_moe_grouped_mma_fp8_reg_f32(const uint16_t* act, size_t act_stride, const MoeSegment* segs, int n_segs,
                                        int max_rows, const MoeExpertView* views, int which, float* out,
                                        size_t out_stride, int n, int k, cudaStream_t stream, const int32_t* act_rows) {
  if (!moe_grouped_mma_fp8_reg_accepts(act, act_stride, max_rows, k))
    throw std::invalid_argument("moe grouped mma fp8 reg: a shape the form does not take");
  if (max_rows <= 16)
    launch_moe_grouped_mma_fp8_reg<float, 16>(act, act_stride, act_rows, segs, n_segs, views, which, out, out_stride, n, k,
                                              stream);
  else
    launch_moe_grouped_mma_fp8_reg<float, 64>(act, act_stride, act_rows, segs, n_segs, views, which, out, out_stride, n, k,
                                              stream);
}

void launch_ling_nvfp4_prefill(const uint16_t* hidden, const int32_t* rows, const MoeSegment* tiles,
                                int count, const MoeExpertView* views, uint16_t* act, float* down,
                                float limit, cudaStream_t stream) {
  using namespace fp4_ldm;
  if (count <= 0) return;
  if (count > 65535 || !hidden || !rows || !tiles || !views || !act || !down)
    throw std::invalid_argument("Ling NVFP4: invalid tiled prefill buffers or grid");
  constexpr size_t smem = kStages * (64 * A_PAD * 2 + kCodeBytes + kScaleBytes);
  static_assert(smem <= 48 * 1024);
  // Five 64-column pairs cover the 320 channels exactly. Down consumes
  // their rounded products in expert order and leaves FP32 partials.
  moe_grouped_mma_fp4_ldm_kernel<uint16_t, kFp4Group, 64, 0, true>
      <<<dim3(320 / (BN / 2), count), kThreads, smem, stream>>>(
          hidden, 4096, 1, rows, tiles, views, 0, act, 320, 320, 4096, 1, limit);
  DGPP_CUDA_OK(cudaGetLastError());
  moe_grouped_mma_fp4_ldm_kernel<float, kFp4Group, 64, 0, true>
      <<<dim3(4096 / BN, count), kThreads, smem, stream>>>(
          act, 320, 1, nullptr, tiles, views, 2, down, 4096, 4096, 320, 1);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_moe_grouped_mma_fp4_bf16(const uint16_t* act, size_t act_stride, const MoeSegment* segs,
                                     int n_segs, int max_rows, int rows_per_block,
                                     const MoeExpertView* views, int which, uint16_t* out,
                                     size_t out_stride, int n, int k, cudaStream_t stream,
                                     const int32_t* act_rows, int fp4_group, int tile_rows) {
  launch_moe_grouped_mma_fp4<uint16_t>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                       rows_per_block, views, which, out, out_stride, n, k, stream,
                                       fp4_group, tile_rows);
}

void launch_moe_grouped_mma_fp4_f32(const uint16_t* act, size_t act_stride, const MoeSegment* segs,
                                    int n_segs, int max_rows, int rows_per_block,
                                    const MoeExpertView* views, int which, float* out,
                                    size_t out_stride, int n, int k, cudaStream_t stream,
                                    const int32_t* act_rows, int fp4_group, int tile_rows) {
  launch_moe_grouped_mma_fp4<float>(act, act_stride, act_rows, segs, n_segs, max_rows,
                                    rows_per_block, views, which, out, out_stride, n, k, stream,
                                    fp4_group, tile_rows);
}

void launch_moe_grouped_mma_fp4_ref_bf16(const uint16_t* act, size_t act_stride,
                                         const MoeSegment* segs, int n_segs,
                                         int max_rows, int rows_per_block,
                                         const MoeExpertView* views, int which,
                                         uint16_t* out, size_t out_stride, int n,
                                         int k, cudaStream_t stream,
                                         const int32_t* act_rows, int variant) {
  launch_moe_grouped_mma_fp4_ref<uint16_t>(act, act_stride, act_rows, segs, n_segs,
                                           max_rows, rows_per_block, views, which, out,
                                           out_stride, n, k, stream, variant);
}

void launch_moe_grouped_mma_fp4_ref_f32(const uint16_t* act, size_t act_stride,
                                        const MoeSegment* segs, int n_segs,
                                        int max_rows, int rows_per_block,
                                        const MoeExpertView* views, int which,
                                        float* out, size_t out_stride, int n, int k,
                                        cudaStream_t stream, const int32_t* act_rows,
                                        int variant) {
  launch_moe_grouped_mma_fp4_ref<float>(act, act_stride, act_rows, segs, n_segs,
                                        max_rows, rows_per_block, views, which, out,
                                        out_stride, n, k, stream, variant);
}

void launch_dense_mma_fp4_bf16(const uint16_t* act, size_t act_stride,
                               const Fp4Matrix& w, uint16_t* out, int m, int n,
                               int k, cudaStream_t stream) {
  launch_dense_mma_fp4<uint16_t>(act, act_stride, w, out, m, n, k, stream);
}

void launch_dense_mma_fp4_f32(const uint16_t* act, size_t act_stride,
                              const Fp4Matrix& w, float* out, int m, int n,
                              int k, cudaStream_t stream) {
  launch_dense_mma_fp4<float>(act, act_stride, w, out, m, n, k, stream);
}

void launch_dense_mma_fp4_prod_bf16(const uint16_t* act, size_t act_stride,
                                    const MoeSegment* seg, const MoeExpertView* views,
                                    int which, uint16_t* out, int m, int n, int k,
                                    cudaStream_t stream, int fp4_group) {
  if (m <= 0 || n <= 0) return;
  if (!act || !seg || !views || !out)
    throw std::invalid_argument("dense mma fp4 prod: null pointer");
  if (try_dense_fp4_decode_bf16(act, act_stride, seg, views, which, out, m, n, k, stream,
                                fp4_group))
    return;
  launch_moe_grouped_mma_fp4<uint16_t>(act, act_stride, nullptr, seg, /*n_segs=*/1,
                                       /*max_rows=*/m, /*rows_per_block=*/0, views, which,
                                       out, static_cast<size_t>(n), n, k, stream, fp4_group);
}

void launch_moe_grouped_gemv_fp4_f32(const uint16_t* act, size_t act_stride,
                                     const MoeSegment* segs, int n_segs,
                                     int max_rows, int rows_per_block,
                                     const MoeExpertView* views, int which,
                                     float* out, size_t out_stride, int n,
                                     int k, cudaStream_t stream, int fp4_group) {
  launch_moe_grouped_gemv_fp4<float>(act, act_stride, segs, n_segs, max_rows,
                                     rows_per_block, views, which, out,
                                     out_stride, n, k, stream, fp4_group);
}

void launch_moe_slot_gate_up_swiglu_fp4(
    const uint16_t* x, size_t x_stride, const int32_t* ids,
    const int32_t* order, const MoeExpertView* views, int n_routed,
    int k_routed, int n_shared, int k_shared, const uint8_t* sh_gate_payload,
    const float* sh_gate_scales, const uint8_t* sh_up_payload,
    const float* sh_up_scales, uint16_t* act, int act_stride, int slots,
    int top_k, float limit, cudaStream_t stream, int shared_view_base, int fp4_group,
    int sh_rs, int sh_cs, bool streaming, int live_slots) {
  if (slots <= 0) return;
  check_fp4_slot_args(x, ids, views, act, n_routed, k_routed, n_shared, k_shared,
                      shared_view_base, "moe_slot_gate_up_fp4", fp4_group);
  if (live_slots < 0) live_slots = slots;
  if (live_slots > slots) throw std::invalid_argument("moe_slot_gate_up_fp4: live_slots above slots");
  // No shared expert in the launch: the instantiation without the fp8
  // shared branch (its registers are the routed path's alone).
  const bool shared_fp4 = shared_view_base >= 0 || n_shared == 0;
  if (n_shared > 0 && !shared_fp4 &&
      (!sh_gate_payload || !sh_gate_scales || !sh_up_payload || !sh_up_scales ||
       !fp8_gemv::shape_ok(sh_gate_payload, 1, k_shared) ||
       !fp8_gemv::shape_ok(sh_up_payload, 1, k_shared)))
    throw std::invalid_argument(
        "moe_slot_gate_up_fp4: shared payloads must be 16B-aligned with k % 16 == 0");
  if (act_stride < n_routed || act_stride < n_shared)
    throw std::invalid_argument("moe_slot_gate_up_fp4: act_stride below n");
  const int max_n = n_routed > n_shared ? n_routed : n_shared;
  const int max_k = k_routed > k_shared ? k_routed : k_shared;
  const auto go = [&](auto kc, auto gc) {
    constexpr int K = decltype(kc)::value;
    constexpr int G = decltype(gc)::value;
    constexpr int rpb = fp4_gemv::Geom<K>::rows_per_block;
    // (the order's first live_slots positions hold the launch's work)
    const dim3 grid((max_n + rpb - 1) / rpb, static_cast<unsigned>(live_slots));
    const size_t smem = fp8_gemv::smem_bytes(1, max_k);
    // The four forms of one kernel: the shared expert's format by the loads' cache policy.
    if (shared_fp4 && streaming)
      moe_slot_gate_up_swiglu_fp4_kernel<K, true, G, true><<<grid, fp8_gemv::kThreads, smem, stream>>>(
          x, x_stride, ids, order, views, n_routed, n_shared, k_shared, sh_gate_payload, sh_gate_scales, sh_up_payload,
          sh_up_scales, act, act_stride, slots, top_k, limit, shared_view_base, sh_rs, sh_cs);
    else if (shared_fp4)
      moe_slot_gate_up_swiglu_fp4_kernel<K, true, G, false><<<grid, fp8_gemv::kThreads, smem, stream>>>(
          x, x_stride, ids, order, views, n_routed, n_shared, k_shared, sh_gate_payload, sh_gate_scales, sh_up_payload,
          sh_up_scales, act, act_stride, slots, top_k, limit, shared_view_base, sh_rs, sh_cs);
    else if (streaming)
      moe_slot_gate_up_swiglu_fp4_kernel<K, false, G, true><<<grid, fp8_gemv::kThreads, smem, stream>>>(
          x, x_stride, ids, order, views, n_routed, n_shared, k_shared, sh_gate_payload, sh_gate_scales, sh_up_payload,
          sh_up_scales, act, act_stride, slots, top_k, limit, -1, sh_rs, sh_cs);
    else
      moe_slot_gate_up_swiglu_fp4_kernel<K, false, G, false><<<grid, fp8_gemv::kThreads, smem, stream>>>(
          x, x_stride, ids, order, views, n_routed, n_shared, k_shared, sh_gate_payload, sh_gate_scales, sh_up_payload,
          sh_up_scales, act, act_stride, slots, top_k, limit, -1, sh_rs, sh_cs);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (fp4_group == fp4_gemv::kMxGroup)
    fp4_gemv::dispatch_k_mx(k_routed, [&](auto kc) { go(kc, std::integral_constant<int, fp4_gemv::kMxGroup>{}); });
  else
    fp4_gemv::dispatch_k(k_routed, [&](auto kc) { go(kc, std::integral_constant<int, fp4_gemv::kGroup>{}); });
}

void launch_moe_slot_gate_up_swiglu_mixed(const uint16_t* x, size_t x_stride, const int32_t* ids,
                                          const int32_t* order, const MoeExpertView* views, int n_routed,
                                          int k_routed, int n_shared, int k_shared, const uint8_t* sh_gate_payload,
                                          const float* sh_gate_scales, const uint8_t* sh_up_payload,
                                          const float* sh_up_scales, uint16_t* act, int act_stride, int slots,
                                          int top_k, float limit, bool gate_fp4, int fp4_group, cudaStream_t stream,
                                          int sh_rs, int sh_cs) {
  if (slots <= 0) return;
  // The NVFP4 + fp8 mix only (the Flint export); an MXFP4 mix has no
  // checkpoint and no instantiation.
  if (fp4_group != fp4_gemv::kGroup)
    throw std::invalid_argument("moe_slot_gate_up_mixed: the per-projection form mixes fp8 with NVFP4 (group 16)");
  check_fp4_slot_args(x, ids, views, act, n_routed, k_routed, n_shared, k_shared, /*shared_view_base=*/-1,
                      "moe_slot_gate_up_mixed", fp4_group);
  if (k_routed % fp8_gemv::kChunkBytes != 0)
    throw std::invalid_argument("moe_slot_gate_up_mixed: k must be a multiple of 16 (the fp8 core)");
  if (n_shared > 0 &&
      (!sh_gate_payload || !sh_gate_scales || !sh_up_payload || !sh_up_scales ||
       !fp8_gemv::shape_ok(sh_gate_payload, 1, k_shared) || !fp8_gemv::shape_ok(sh_up_payload, 1, k_shared)))
    throw std::invalid_argument("moe_slot_gate_up_mixed: shared payloads must be 16B-aligned with k % 16 == 0");
  if (act_stride < n_routed || act_stride < n_shared)
    throw std::invalid_argument("moe_slot_gate_up_mixed: act_stride below n");
  const int max_n = n_routed > n_shared ? n_routed : n_shared;
  const int max_k = k_routed > k_shared ? k_routed : k_shared;
  fp4_gemv::dispatch_k(k_routed, [&](auto kc) {
    constexpr int K = decltype(kc)::value;
    constexpr int rpb = fp4_gemv::Geom<K>::rows_per_block;
    const dim3 grid((max_n + rpb - 1) / rpb, static_cast<unsigned>(slots));
    if (gate_fp4)
      moe_slot_gate_up_swiglu_mixed_kernel<K, true>
          <<<grid, fp8_gemv::kThreads, fp8_gemv::smem_bytes(1, max_k), stream>>>(
              x, x_stride, ids, order, views, n_routed, n_shared, k_shared, sh_gate_payload, sh_gate_scales,
              sh_up_payload, sh_up_scales, act, act_stride, slots, top_k, limit, sh_rs, sh_cs);
    else
      moe_slot_gate_up_swiglu_mixed_kernel<K, false>
          <<<grid, fp8_gemv::kThreads, fp8_gemv::smem_bytes(1, max_k), stream>>>(
              x, x_stride, ids, order, views, n_routed, n_shared, k_shared, sh_gate_payload, sh_gate_scales,
              sh_up_payload, sh_up_scales, act, act_stride, slots, top_k, limit, sh_rs, sh_cs);
    DGPP_CUDA_OK(cudaGetLastError());
  });
}

void launch_moe_slot_down_fp4(const uint16_t* act, size_t act_stride,
                              const int32_t* ids, const int32_t* order,
                              const MoeExpertView* views, int n_routed,
                              int k_routed, int n_shared, int k_shared,
                              const uint8_t* sh_payload, const float* sh_scales,
                              float* out, int out_stride, int slots, int top_k,
                              cudaStream_t stream, int shared_view_base, int fp4_group,
                              int sh_rs, int sh_cs, int* tile_counter, int live_slots) {
  if (slots <= 0) return;
  if (tile_counter == nullptr) throw std::invalid_argument("moe_slot_down_fp4: the stealing counter pair is required");
  check_fp4_slot_args(act, ids, views, out, n_routed, k_routed, n_shared, k_shared,
                      shared_view_base, "moe_slot_down_fp4", fp4_group);
  if (live_slots < 0) live_slots = slots;
  if (live_slots > slots) throw std::invalid_argument("moe_slot_down_fp4: live_slots above slots");
  // No shared expert in the launch: the instantiation without the fp8
  // shared branch (the gate/up launcher's note).
  const bool shared_fp4 = shared_view_base >= 0 || n_shared == 0;
  if (n_shared > 0 && !shared_fp4 && (!sh_payload || !sh_scales || !fp8_gemv::shape_ok(sh_payload, 1, k_shared)))
    throw std::invalid_argument(
        "moe_slot_down_fp4: shared payload must be 16B-aligned with k % 16 == 0");
  if (out_stride < n_routed || out_stride < n_shared)
    throw std::invalid_argument("moe_slot_down_fp4: out_stride below n");
  const int max_n = n_routed > n_shared ? n_routed : n_shared;
  const int max_k = k_routed > k_shared ? k_routed : k_shared;
  // The grid: every resident block once (the device's occupancy of this
  // instantiation at this smem), each stealing (slot, tile) units until
  // none are left.
  static int sms = 0;
  if (sms == 0) {
    int dev = 0;
    DGPP_CUDA_OK(cudaGetDevice(&dev));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  const size_t smem = fp8_gemv::smem_bytes(1, max_k);
  const auto go = [&](auto kc, auto gc) {
    constexpr int K = decltype(kc)::value;
    constexpr int G = decltype(gc)::value;
    constexpr int rpb = fp4_gemv::Geom<K>::rows_per_block;
    const int tiles = (max_n + rpb - 1) / rpb;
    if (tiles <= 0) return;
    const int total = tiles * live_slots;
    static int occ_k[2] = {-1, -1}, occ_blocks[2] = {0, 0};
    const int which = shared_fp4 ? 1 : 0;
    if (occ_k[which] != max_k) {
      int per_sm = 0;
      DGPP_CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, shared_fp4 ? moe_slot_down_fp4_kernel<K, true, G> : moe_slot_down_fp4_kernel<K, false, G>,
          fp8_gemv::kThreads, smem));
      if (per_sm < 1) throw std::runtime_error("moe_slot_down_fp4: the kernel fits no block");
      occ_blocks[which] = per_sm * sms;
      occ_k[which] = max_k;
    }
    const dim3 grid(static_cast<unsigned>(std::min(total, occ_blocks[which])));
    if (shared_fp4)
      moe_slot_down_fp4_kernel<K, true, G><<<grid, fp8_gemv::kThreads, smem, stream>>>(
          act, act_stride, ids, order, views, n_routed, n_shared, k_shared,
          sh_payload, sh_scales, out, out_stride, slots, top_k, shared_view_base, sh_rs, sh_cs, tiles, tile_counter, live_slots);
    else
      moe_slot_down_fp4_kernel<K, false, G><<<grid, fp8_gemv::kThreads, smem, stream>>>(
          act, act_stride, ids, order, views, n_routed, n_shared, k_shared,
          sh_payload, sh_scales, out, out_stride, slots, top_k, -1, sh_rs, sh_cs, tiles, tile_counter, live_slots);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (fp4_group == fp4_gemv::kMxGroup)
    fp4_gemv::dispatch_k_mx(k_routed, [&](auto kc) { go(kc, std::integral_constant<int, fp4_gemv::kMxGroup>{}); });
  else
    fp4_gemv::dispatch_k(k_routed, [&](auto kc) { go(kc, std::integral_constant<int, fp4_gemv::kGroup>{}); });
}

void launch_moe_grouped_gemv_packq_bf16(const uint16_t* act, size_t act_stride,
                                        const MoeSegment* segs, int n_segs,
                                        int max_rows, int rows_per_block,
                                        const MoeExpertView* views, int which,
                                        uint16_t* out, size_t out_stride, int n,
                                        int k, int bits, cudaStream_t stream,
                                        int scale_fmt) {
  launch_moe_grouped_gemv_packq<uint16_t>(act, act_stride, segs, n_segs, max_rows,
                                          rows_per_block, views, which, out, out_stride,
                                          n, k, bits, scale_fmt, stream);
}

void launch_moe_grouped_gemv_packq_f32(const uint16_t* act, size_t act_stride,
                                       const MoeSegment* segs, int n_segs,
                                       int max_rows, int rows_per_block,
                                       const MoeExpertView* views, int which,
                                       float* out, size_t out_stride, int n,
                                       int k, int bits, cudaStream_t stream,
                                       int scale_fmt) {
  launch_moe_grouped_gemv_packq<float>(act, act_stride, segs, n_segs, max_rows,
                                       rows_per_block, views, which, out, out_stride,
                                       n, k, bits, scale_fmt, stream);
}

void launch_moe_slot_gate_up_swiglu_packq(
    const uint16_t* x, size_t x_stride, const int32_t* ids, const int32_t* order,
    const MoeExpertView* views, int n_routed, int k_routed, int routed_bits,
    int n_shared, int shared_bits, uint16_t* act, int act_stride, int slots,
    int top_k, float limit, cudaStream_t stream, int shared_view_base,
    int routed_scale_fmt, const uint16_t* x_routed) {
  if (slots <= 0) return;
  check_packq_slot_args(x, ids, views, act, n_routed, k_routed, routed_bits, n_shared,
                        shared_bits, shared_view_base, routed_scale_fmt,
                        "moe_slot_gate_up_packq");
  if (act_stride < n_routed || act_stride < n_shared)
    throw std::invalid_argument("moe_slot_gate_up_packq: act_stride below n");
  if (!x_routed) x_routed = x;
  packq_gemv::dispatch_sf(routed_scale_fmt, [&](auto sfc) {
    constexpr int SF = decltype(sfc)::value;
    packq_gemv::dispatch_bits(routed_bits, [&](auto bc) {
      constexpr int RBits = decltype(bc)::value;
      packq_gemv::dispatch_k(k_routed, [&](auto kc) {
        constexpr int K = decltype(kc)::value;
        if constexpr (packq_gemv::k_supported<RBits, SF>(K) && packq_gemv::sf_compiled(SF, K) &&
                      packq_gemv::k_supported<kPackqSharedBits>(K)) {
          constexpr int rpb_r = packq_gemv::Geom<RBits, K, SF>::rows_per_block;
          constexpr int rpb_s = packq_gemv::Geom<kPackqSharedBits, K>::rows_per_block;
          const unsigned bx = static_cast<unsigned>(
              std::max((n_routed + rpb_r - 1) / rpb_r, (n_shared + rpb_s - 1) / rpb_s));
          const dim3 grid(bx, static_cast<unsigned>(slots));
          moe_slot_gate_up_swiglu_packq_kernel<RBits, K, SF>
              <<<grid, fp8_gemv::kThreads, fp8_gemv::smem_bytes(1, K), stream>>>(
                  x, x_stride, x_routed, ids, order, views, n_routed, n_shared, act, act_stride,
                  slots, top_k, limit, shared_view_base);
          DGPP_CUDA_OK(cudaGetLastError());
        } else {
          throw std::invalid_argument(
              "moe_slot_gate_up_packq: K is outside the scale format's compiled set or a width's chunk budget");
        }
      });
    });
  });
}

void launch_moe_slot_down_packq(const uint16_t* act, size_t act_stride,
                                const int32_t* ids, const int32_t* order,
                                const MoeExpertView* views, int n_routed, int k_routed,
                                int routed_bits, int n_shared, int shared_bits,
                                float* out, int out_stride, int slots, int top_k,
                                cudaStream_t stream, int shared_view_base,
                                int routed_scale_fmt) {
  if (slots <= 0) return;
  check_packq_slot_args(act, ids, views, out, n_routed, k_routed, routed_bits, n_shared,
                        shared_bits, shared_view_base, routed_scale_fmt,
                        "moe_slot_down_packq");
  if (out_stride < n_routed || out_stride < n_shared)
    throw std::invalid_argument("moe_slot_down_packq: out_stride below n");
  packq_gemv::dispatch_sf(routed_scale_fmt, [&](auto sfc) {
    constexpr int SF = decltype(sfc)::value;
    packq_gemv::dispatch_bits(routed_bits, [&](auto bc) {
      constexpr int RBits = decltype(bc)::value;
      packq_gemv::dispatch_k(k_routed, [&](auto kc) {
        constexpr int K = decltype(kc)::value;
        if constexpr (packq_gemv::k_supported<RBits, SF>(K) && packq_gemv::sf_compiled(SF, K) &&
                      packq_gemv::k_supported<kPackqSharedBits>(K)) {
          constexpr int rpb_r = packq_gemv::Geom<RBits, K, SF>::rows_per_block;
          constexpr int rpb_s = packq_gemv::Geom<kPackqSharedBits, K>::rows_per_block;
          const unsigned bx = static_cast<unsigned>(
              std::max((n_routed + rpb_r - 1) / rpb_r, (n_shared + rpb_s - 1) / rpb_s));
          const dim3 grid(bx, static_cast<unsigned>(slots));
          moe_slot_down_packq_kernel<RBits, K, SF>
              <<<grid, fp8_gemv::kThreads, fp8_gemv::smem_bytes(1, K), stream>>>(
                  act, act_stride, ids, order, views, n_routed, n_shared, out, out_stride,
                  slots, top_k, shared_view_base);
          DGPP_CUDA_OK(cudaGetLastError());
        } else {
          throw std::invalid_argument(
              "moe_slot_down_packq: K is outside the scale format's compiled set or a width's chunk budget");
        }
      });
    });
  });
}

}  // namespace dgpp
