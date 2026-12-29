#pragma once

#include "kernels/moe_launch.hpp"

namespace dgpp {

// NVFP4 with BF16 activations. Both the codes and scales for a warp's
// 32 lanes are consecutive, in the lane order of fp4_gemv::Geom<K>.
// Only these shapes have all three readers (slot, pair and grouped).
inline bool nvfp4_warp_supported(int hidden, int inter, int top_k) {
  return hidden == 2560 && (inter == 320 || inter == 640) && top_k == 10;
}

// In-place, once per resident table, before graph capture. The caller
// owns the matrices. Their global scales and view pointers do not move.
void launch_nvfp4_warp_pack(const MoeExpertView* views, int experts, int hidden, int inter, cudaStream_t stream);
void launch_nvfp4_warp_slots(const uint16_t* hidden, const int32_t* ids, const int32_t* order,
                              const MoeExpertView* views, uint16_t* act, float* out, int* counter,
                              int tokens, int inter, float limit, cudaStream_t stream);
MoePairKernel select_nvfp4_warp_pairs(int hidden, int inter, int top_k);

// Ling TP4 W4A16. Each nonempty tile describes at most 64 rows of one
// expert. BF16 hidden and activation rows have strides 4096 and 320.
// The FP32 down rows keep stride 4096 for the ordered accumulation.
void launch_ling_nvfp4_prefill(const uint16_t* hidden, const int32_t* rows, const MoeSegment* tiles,
                                int count, const MoeExpertView* views, uint16_t* act, float* down,
                                float limit, cudaStream_t stream);

// Gate/up gather token rows and write BF16. Down reads expert-major
// activations and writes FP32 results before the ordered route sum.
template <typename Out>
void launch_nvfp4_warp_mma(const uint16_t* act, size_t act_stride, const int32_t* act_rows,
                           const MoeSegment* segs, int n_segs, int max_rows, int rows_per_block,
                           const MoeExpertView* views, int which, Out* out, size_t out_stride,
                           int n, int k, cudaStream_t stream);

}  // namespace dgpp
