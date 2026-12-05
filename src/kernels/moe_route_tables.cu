#include "kernels/moe_route_tables.hpp"

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {
constexpr int kThreads = 256;
constexpr int kAccumMaxTopK = 16;

__global__ void __launch_bounds__(kThreads) slot_rows_kernel(const int32_t* __restrict__ slot_row, int slots,
                                                             int32_t* __restrict__ row_slot) {
  dgpp_pdl_wait();
  const int s = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  if (s < slots) row_slot[slot_row[s]] = s;
}

// The route tables of a decode pass in one block: launch_moe_segment's
// three launches, slot_rows_kernel and the compaction of the segments that
// hold rows. At most kRouteMaxTokens tokens and kRouteMaxExperts experts,
// and a token's ids are distinct (a top-k).
//
// An expert's routed tokens are a 64-bit mask in shared memory. Its row
// count is the mask's popcount, a slot's place in its expert's list is the
// popcount below its token, and the experts' offsets and their ranks among
// the experts that hold rows come from one scan. Integer work throughout,
// so every table is the separate launches' table: the routed rows in
// (expert, token) order, a padding token's slots behind them in token
// order, the shared segment's identity rows last.
constexpr int kRouteMaxExperts = kThreads;
constexpr int kRouteMaxTokens = 64;

__global__ void __launch_bounds__(kThreads) route_tables_kernel(const int32_t* __restrict__ ids, int tokens, int K, int E,
                                                                const int64_t* __restrict__ positions,
                                                                int32_t* __restrict__ rows, int32_t* __restrict__ slot_row,
                                                                int32_t* __restrict__ row_slot, MoeSegment* __restrict__ segs,
                                                                MoeSegment* __restrict__ compact, int capacity) {
  dgpp_pdl_wait();
  __shared__ uint32_t s_mask[kRouteMaxExperts][2];
  __shared__ int s_row0[kRouteMaxExperts];
  __shared__ uint32_t s_pad[2];
  __shared__ int s_warp[kThreads / 32];
  const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
  const int tk = tokens * K;
  s_mask[tid][0] = s_mask[tid][1] = 0u;
  if (tid < 2) s_pad[tid] = 0u;
  __syncthreads();
  for (int i = tid; i < tk; i += kThreads) {
    const int t = i / K;
    const bool live = positions == nullptr || positions[t] >= 0;
    if (live) {
      const int e = ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicOr(&s_mask[e][t >> 5], 1u << (t & 31));
    } else if (i == t * K) {
      atomicOr(&s_pad[t >> 5], 1u << (t & 31));
    }
  }
  __syncthreads();
  // Thread e is expert e. One scan carries the row counts in its low half
  // and the count of experts that hold rows in its high half.
  const bool mine = tid < E;
  const int cnt = mine ? __popc(s_mask[tid][0]) + __popc(s_mask[tid][1]) : 0;
  const int v = cnt | (cnt > 0 ? 1 << 16 : 0);
  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += y;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) {
    const int sw = s_warp[w];
    if (w < warp) base += sw;
    total += sw;
  }
  const int excl = x - v + base;
  const int row0 = excl & 0xFFFF, at = excl >> 16;
  const int listed = total & 0xFFFF, n_live = total >> 16;
  if (mine) {
    s_row0[tid] = row0;
    segs[tid] = MoeSegment{row0, cnt, tid};
    if (compact != nullptr && cnt > 0 && at < capacity) compact[at] = MoeSegment{row0, cnt, tid};
  }
  if (tid == 0) segs[E] = MoeSegment{tk, tokens, E};
  if (compact != nullptr && tid >= n_live && tid < capacity) compact[tid] = MoeSegment{};
  __syncthreads();
  for (int i = tid; i < tk; i += kThreads) {
    const int t = i / K;
    const bool live = positions == nullptr || positions[t] >= 0;
    const uint32_t lo = t < 32 ? (1u << t) - 1u : 0xFFFFFFFFu;
    const uint32_t hi = t < 32 ? 0u : (1u << (t - 32)) - 1u;
    int pos;
    if (live) {
      const int e = ids[i];
      if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) continue;  // no expert's list holds it
      pos = s_row0[e] + __popc(s_mask[e][0] & lo) + __popc(s_mask[e][1] & hi);
    } else {
      pos = listed + (__popc(s_pad[0] & lo) + __popc(s_pad[1] & hi)) * K + (i - t * K);
    }
    rows[pos] = t;
    slot_row[i] = pos;
    if (row_slot) row_slot[pos] = i;
  }
  for (int t = tid; t < tokens; t += kThreads) rows[tk + t] = t;
}

}  // namespace

void moe_invert_slot_rows(const int32_t* slot_row, int slots, int32_t* row_slot, cudaStream_t stream) {
  if (slots <= 0) return;
  if (!slot_row || !row_slot) throw std::invalid_argument("moe_invert_slot_rows: null buffer");
  slot_rows_kernel<<<(slots + kThreads - 1) / kThreads, kThreads, 0, stream>>>(slot_row, slots, row_slot);
  DGPP_CUDA_OK(cudaGetLastError());
}

bool moe_route_tables_single_block(int tokens, int top_k, int n_experts) {
  return tokens > 0 && tokens <= kRouteMaxTokens && top_k >= 1 && top_k <= kAccumMaxTopK && n_experts >= 1 &&
         n_experts <= kRouteMaxExperts;
}

void build_moe_route_tables(const int32_t* ids, int tokens, int top_k, int n_experts, const int64_t* positions,
                            int32_t* rows, int32_t* slot_row, int32_t* row_slot, MoeSegment* segs, MoeSegment* compact,
                            int capacity, cudaStream_t stream) {
  if (tokens <= 0) return;
  if (!ids || !rows || !slot_row || !segs) throw std::invalid_argument("build_moe_route_tables: null buffer");
  if (compact != nullptr && (capacity <= 0 || capacity > n_experts))
    throw std::invalid_argument("build_moe_route_tables: compact capacity");
  if (!moe_route_tables_single_block(tokens, top_k, n_experts)) {
    launch_moe_segment(ids, tokens, top_k, n_experts, rows, slot_row, segs, stream, positions);
    if (row_slot) moe_invert_slot_rows(slot_row, tokens * top_k, row_slot, stream);
    if (compact) compact_moe_segments(segs, compact, n_experts, capacity, stream);
    return;
  }
  route_tables_kernel<<<1, kThreads, 0, stream>>>(ids, tokens, top_k, n_experts, positions, rows, slot_row, row_slot,
                                                  segs, compact, capacity);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
