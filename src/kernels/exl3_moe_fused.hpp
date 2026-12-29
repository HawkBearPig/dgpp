#pragma once

#include "kernels/moe_launch.hpp"

namespace dgpp {

// GLM TP4 routed-only fractional EXL3. Hidden width 6144, inter stride
// 512, top eight. The device segmenter assigned a distinct destination
// to every route. No masked tokens or shared slots in this launch.
void launch_exl3_rotate_routes(const uint16_t* hidden, const int32_t* ids, const int32_t* slot_row,
                               const MoeExpertView* views, int tokens, uint16_t* gate, uint16_t* up,
                               cudaStream_t stream);

// Rotated gate and up inputs in expert order. Write the rotated fp16
// input of the down projection, preserving the intermediate BF16 values.
void launch_exl3_fused_grouped(const uint16_t* gate, const uint16_t* up, const MoeSegment* segments, int count,
                               int max_rows, const MoeExpertView* views, int bits, float limit, uint16_t* down,
                               cudaStream_t stream);

}  // namespace dgpp
