#pragma once
// The slot layout the EXL3 MoE decode forms share (kernels/exl3_gemv.hpp):
// slot t * (top_k + 1) + j is row t's routed expert j, j == top_k the shared
// expert; the expert-view table holds three entries per expert and the
// shared expert's triple at shared_view_base; a launch serves the
// equal-expert runs of the expert-sorted order (kernels/glm_moe_launch.hpp).
#include <cstdint>

#include "kernels/glm_moe_launch.hpp"

namespace dgpp {
namespace exl3 {

// The view-table base of a slot: its expert's triple, or the shared triple.
__device__ __forceinline__ int view_base_of(const int32_t* __restrict__ ids, int slot, int top_k,
                                            int shared_view_base, bool& shared) {
  const int t = slot / (top_k + 1), j = slot - t * (top_k + 1);
  shared = j == top_k;
  return shared ? shared_view_base : ids[static_cast<size_t>(t) * top_k + j] * 3;
}

// The run a block of the slot forms takes: position p's equal-expert run
// of L rows (runs[p] from launch_moe_slot_order; 0 inside a run, whose
// blocks return; null runs = every position a run of one, the per-slot
// form). A launch serves one run class — kMT 1 the runs of up to 16 rows,
// kMT 4 the longer ones (up to 64, the decode batch's bound) — and a block
// of the other class returns.
// The block's run: the 16-row tile (kMT 1) at position blockIdx.y, which
// computes when it leads a run of up to kMoeRunTileRows rows (every
// position when `runs` is null); the 64-row tile (kMT 4) from the order
// kernel's group list after the run lengths (glm_moe_launch.hpp): entry
// blockIdx.y = position | rows << 16, -1 past the last group.
template <int kMT>
__device__ __forceinline__ bool run_block_rows(const int32_t* __restrict__ runs, int slots, int* p, int* L) {
  if constexpr (kMT == 1) {
    *p = static_cast<int>(blockIdx.y);
    if (*p >= slots) return false;
    *L = runs ? runs[*p] : 1;
    return *L > 0 && *L <= kMoeRunTileRows;
  } else {
    const int e = runs[slots + static_cast<int>(blockIdx.y)];
    if (e < 0) return false;
    *p = e & 0xFFFF;
    *L = e >> 16;
    return true;
  }
}

}  // namespace exl3
}  // namespace dgpp
