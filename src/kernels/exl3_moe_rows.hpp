#pragma once
// The EXL3 MoE decode form for two-matrix experts with one output row per
// route (docs/ergo_plan.md §4): an expert is an up projection, a squared
// ReLU and a down projection, and the layer needs every route's own output
// row (a normalization per expert follows, before the weighted sum), so
// the down projection writes the slots' rows instead of accumulating them.
//
// The conventions are the gate / up / down forms' (kernels/exl3_gemv.hpp):
// the slot layout t * (top_k + 1) + j with j == top_k the shared expert,
// the expert-sorted `order` and its equal-expert `runs` (an expert several
// rows share is streamed and trellis-decoded once), the rotated fp16 inputs
// produced ahead by launch_exl3_moe_rotate_slots (which == 1 for the up
// matrix, which == 2 for the down matrix), and a view table of three
// entries per expert with the shared expert's triple at shared_view_base:
// entry + 1 is the up matrix, entry + 2 the down matrix, entry + 0 is not
// read. Each matrix carries its own width and geometry in its view; a
// launch takes the routed experts' width and the shared expert's. Zero
// for routed_bits selects each routed view's own width (2, 3 or 4).
//
// Per row the chain is the EXL3 core's (kernels/exl3_core.cuh) whatever
// rows share the launch:
//   up    u = bf16(rot_out(xh . w_up));  act = bf16(max(u, 0)^2)
//   down  out = bf16(rot_out(xh_act . w_down))
// By default act rows follow the order's positions. The down projection
// writes its output at logical slots.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/exl3_moe_policy.hpp"
#include "kernels/moe_launch.hpp"

namespace dgpp {

// Whether the (routed, shared) width pair is compiled: routed 2 to 6,
// shared 5 or 6.
bool exl3_moe_rows_widths_ok(int routed_bits, int shared_bits);

// Pipeline depth for the common 1..16-row expert runs. The core also
// clamps each bit width to the shared memory budget. Larger runs keep
// their own geometry. The stage count never changes arithmetic order.

// act [slots, act_stride] bf16 by position. n_max: the widest up width
// among the views; a run's blocks past its own width return. k: the up
// matrices' input width (the hidden size). n_shared: the shared expert's up
// width in this launch (0: the shared slots hold nothing).
// With pack_tp4, act points to this rank's contiguous run of activation
// units. Write eight 1024-wide routed pieces then one 2048-wide shared
// piece per token in logical slot order. Requires a non-null order.
void launch_exl3_moe_slot_up_relu2(const uint16_t* xh_u, size_t xh_stride, const int32_t* ids, const int32_t* order,
                                   const int32_t* runs, const MoeExpertView* views, int n_max, int k, int routed_bits,
                                   int shared_bits, uint16_t* act, int act_stride, int slots, int top_k,
                                   int shared_view_base, int n_shared, cudaStream_t stream,
                                   int stage_cap = Exl3MoePolicy::kDefaultStageCap, bool pack_tp4 = false);

// out [slots, out_stride] bf16 at the logical slots. n: the down matrices'
// output width (the hidden size); each matrix's input width is its view's.
void launch_exl3_moe_slot_down_rows(const uint16_t* xh_d, size_t xh_stride, const int32_t* ids, const int32_t* order,
                                    const int32_t* runs, const MoeExpertView* views, int n, int routed_bits,
                                    int shared_bits, uint16_t* out, int out_stride, int slots, int top_k,
                                    int shared_view_base, int n_shared, cudaStream_t stream,
                                   int stage_cap = Exl3MoePolicy::kDefaultStageCap);

}  // namespace dgpp
