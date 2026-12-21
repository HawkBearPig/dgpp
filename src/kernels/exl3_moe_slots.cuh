#pragma once
// The slot layout the EXL3 MoE decode forms share (kernels/exl3_gemv.hpp):
// slot t * (top_k + 1) + j is row t's routed expert j, j == top_k the shared
// expert; the expert-view table holds three entries per expert and the
// shared expert's triple at shared_view_base; a launch serves the
// equal-expert runs of the expert-sorted order (kernels/moe_launch.hpp).
#include <cstdint>

#include "kernels/exl3_core.cuh"
#include "kernels/moe_launch.hpp"

namespace dgpp {
namespace exl3 {

// Both slot and grouped launches assign a whole block to one expert.
// Dispatch once per block for mixed widths (kBits == 0), outside the
// window loop. The fixed-width forms keep compile-time strides.
template <int kBits, int kMT, int kCap = 8, size_t kBudget = kSmemBudget>
struct ExpertCore : Core<kBits == 0 ? 4 : kBits, kMT, kCap, kBudget> {
  template <int Bits>
  using Form = Core<Bits, kMT, kCap, kBudget>;

  // Ring depths vary with width. The widest form need not use the
  // most shared memory.
  static constexpr size_t kSmemBytes = [] {
    if constexpr (kBits != 0) {
      return Form<kBits>::kSmemBytes;
    } else {
      constexpr size_t a = Form<2>::kSmemBytes, b = Form<3>::kSmemBytes;
      constexpr size_t c = Form<4>::kSmemBytes, d = Form<5>::kSmemBytes;
      constexpr size_t ab = a > b ? a : b, cd = c > d ? c : d;
      return ab > cd ? ab : cd;
    }
  }();

  template <int Bits>
  __device__ static __forceinline__ void product(uint8_t* smem, const uint16_t* xh, size_t stride, int rows,
                                                 const MoeExpertView& v, int n0, int k, float (&c)[kMT][2][4]) {
    const size_t ntb = static_cast<size_t>(k / kExl3Tile) * Form<Bits>::kTileBytes;
    Form<Bits>::run(smem, xh, stride, rows, v.payload + static_cast<size_t>(n0 / kExl3Tile) * ntb, ntb, 0,
                    k / kWindowK, c);
  }

  __device__ static __forceinline__ void run_expert(uint8_t* smem, const uint16_t* xh, size_t stride, int rows,
                                                    const MoeExpertView& v, int n0, int k, float (&c)[kMT][2][4]) {
    if constexpr (kBits != 0) {
      product<kBits>(smem, xh, stride, rows, v, n0, k, c);
    } else {
      switch (v.exl3_bits) {
        case 2: return product<2>(smem, xh, stride, rows, v, n0, k, c);
        case 3: return product<3>(smem, xh, stride, rows, v, n0, k, c);
        case 4: return product<4>(smem, xh, stride, rows, v, n0, k, c);
        case 5: return product<5>(smem, xh, stride, rows, v, n0, k, c);
        default: asm volatile("trap;");
      }
    }
  }
};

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
// The block's run: the 16-row tile (kMT 1) at position blockIdx.y (with
// position first moved to the front without changing the run buffers), which
// computes when it leads a run of up to kMoeRunTileRows rows (every
// position when `runs` is null); the 64-row tile (kMT 4) from the order
// kernel's group list after the run lengths (moe_launch.hpp): entry
// blockIdx.y = position | rows << 16, -1 past the last group.
template <int kMT>
__device__ __forceinline__ bool run_block_rows(const int32_t* __restrict__ runs, int slots, int* p, int* L,
                                              int first = 0) {
  if constexpr (kMT == 1) {
    const int y = static_cast<int>(blockIdx.y);
    *p = y == 0 ? first : (y <= first ? y - 1 : y);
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
