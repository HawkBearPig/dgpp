#pragma once

#include "kernels/moe_launch.hpp"

namespace dgpp {

// Flash TP4 decode, six routed slots followed by one shared slot per
// token. The shared expert runs separately. Use the usual slot-order
// and run scratch (at least 7 * tokens entries each). pairs[0] counts
// the tiles. Each subsequent word holds the first slot in its low half
// and the second slot plus one in its high half (zero for a singleton).
void launch_mxfp4_pair_order(const int32_t* ids, int32_t* order, int32_t* pairs, int tokens,
                              int experts, const int64_t* positions, cudaStream_t stream);

// Contiguous [token, 5120] inputs, [slot, 576] SwiGLU and [slot, 5120]
// down outputs. The two-int tile counter is zero on entry and return.
void launch_mxfp4_pairs(const uint16_t* hidden, const int32_t* ids, const int32_t* pairs,
                         const MoeExpertView* views, uint16_t* act, float* out, int* tile_counter,
                         int tokens, float limit, cudaStream_t stream);

}  // namespace dgpp
