#pragma once

#include "kernels/moe_launch.hpp"

namespace dgpp {

// GLM TP4 routed-only fractional EXL3. Hidden width 6144, inter stride
// 512, top eight. The device segmenter assigned a distinct destination
// to every route. No masked tokens or shared slots in this launch.
void launch_exl3_rotate_routes(const uint16_t* hidden, const int32_t* ids, const int32_t* slot_row,
                               const MoeExpertView* views, int tokens, uint16_t* gate, uint16_t* up,
                               cudaStream_t stream);

// Flash TP2. The six routed slots use the inverse map, with 5120
// columns per token. Rotate the shared input separately.
void launch_exl3_flash_rotate_routes(const uint16_t* hidden, const int32_t* ids, const int32_t* slot_row,
                                     const MoeExpertView* views, int tokens, uint16_t* gate, uint16_t* up,
                                     cudaStream_t stream);

// Both segment classes use a stride of 1152. Consume the BF16 gate
// and up projections in expert order and write rotated FP16 rows.
void launch_exl3_flash_swiglu_rotate(const uint16_t* gate, const uint16_t* up, const MoeSegment* segments,
                                     int count, int max_rows, const MoeExpertView* views, float limit,
                                     uint16_t* down, cudaStream_t stream);

// Rotated gate and up inputs in expert order. Write the rotated fp16
// input of the down projection, preserving the intermediate BF16 values.
void launch_exl3_fused_grouped(const uint16_t* gate, const uint16_t* up, const MoeSegment* segments, int count,
                               int max_rows, const MoeExpertView* views, int bits, float limit, uint16_t* down,
                               cudaStream_t stream);

}  // namespace dgpp
