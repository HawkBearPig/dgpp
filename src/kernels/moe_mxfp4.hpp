#pragma once

#include "kernels/moe_launch.hpp"

namespace dgpp {

// Flash TP4 target and draft. Group sixteen output rows and two adjacent 32-code
// blocks per row. Both the codes and the scales take this order. The
// resident image on disk stays row-major. One block owns each strip of
// rows, so the in-place conversion needs no second copy of the weights.
inline constexpr int kFlashExpertRows = 96;
inline constexpr int kFlashExpertRoutes = 6;
inline constexpr int kFlashExpertCount = 384;
inline constexpr int kFlashDraftRoutes = 3;
inline constexpr int kFlashDraftCount = 128;
inline constexpr size_t kFlashExpertPlanBytes =
    (1 + 12 * kFlashExpertRows * kFlashExpertRoutes) * sizeof(int);
void launch_mxfp4_retile(const MoeExpertView* views, int experts, bool restore, cudaStream_t stream);

// Each of the three tiled projections has one E8M0 byte per 32 values.
// The optional decode cache packs four common exponents in a byte.
inline constexpr size_t kFlashScaleBytesPerMatrix = 5120 * 576 / 32 / 4;
inline constexpr size_t kFlashScaleBytesPerLayer = kFlashExpertCount * 3 * kFlashScaleBytesPerMatrix;
void launch_mxfp4_pack_scales(const MoeExpertView* views, int experts, uint8_t* packed, cudaStream_t stream);

// Each token has six target or three draft routes, followed by the shared
// expert. Scatter by original slot. A negative position skips the token.
void launch_mxfp4_tiled(const uint16_t* hidden, const int32_t* ids, const int64_t* positions,
                        const MoeExpertView* views, uint16_t* act, float* out, void* plan, int tokens,
                        int routes, float limit, cudaStream_t stream, const uint8_t* packed = nullptr);

// Flash TP4's FP8 shared expert with 32 x 32 scales. act and out
// point at the shared slot of the first token, after its routed slots.
void launch_flash_shared(const uint16_t* hidden, const uint8_t* gate, const float* gate_scales,
                         const uint8_t* up, const float* up_scales, const uint8_t* down, const float* down_scales,
                         uint16_t* act, float* out, int tokens, int routes, float limit, cudaStream_t stream);

// Flash TP4 decode, six routed slots for the target or three for DSpark,
// followed by one shared slot per token. The shared expert runs separately. Use
// (routed + 1) * tokens entries each for the order and run scratch.
// pairs[0] counts the tiles. Each subsequent word holds the first slot in its low half
// and the second slot plus one in its high half (zero for a singleton).
void launch_mxfp4_pair_order(const int32_t* ids, int32_t* order, int32_t* pairs, int tokens,
                              int routed, int experts, const int64_t* positions, cudaStream_t stream);

// Contiguous [token, 5120] inputs, [slot, 576] SwiGLU and [slot, 5120]
// down outputs. The two-int tile counter is zero on entry and return.
void launch_mxfp4_pairs(const uint16_t* hidden, const int32_t* ids, const int32_t* pairs,
                         const MoeExpertView* views, uint16_t* act, float* out, int* tile_counter,
                         int tokens, int routed, float limit, cudaStream_t stream);

}  // namespace dgpp
