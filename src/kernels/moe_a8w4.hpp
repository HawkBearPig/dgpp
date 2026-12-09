#pragma once
// The grouped MoE GEMM on the DeepSeek release's own operand types: E4M3
// activations with one E8M0 scale per 32 along the row (act_quant) against
// MXFP4 weights (E2M1 codes, one E8M0 scale per 32), multiplied on
// sm_121a's block-scaled tensor cores (mma kind::mxf8f6f4, m16n8k32) with
// FP32 accumulation. See moe_a8w4.cu.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/moe_launch.hpp"

namespace dgpp {

// The shapes the kernel takes: whole 64-wide stages along k.
inline bool moe_grouped_a8w4_supported(int k) { return k > 0 && k % 64 == 0; }

// out[seg.row0 + m, :n] = act(row) . W(expert, which)^T for every segment,
// act(row) the quantized row act_rows[seg.row0 + m] (or seg.row0 + m when
// act_rows is null): codes [rows, code_stride] E4M3 bytes (16-byte aligned
// rows), scales [rows, scale_stride] E8M0 bytes, the layout of
// launch_act_quant_fp8_block. The views are MXFP4 (payload [n, k/2] with
// the low nibble the even element, fp4_scales [n, k/32] E8M0). Segment,
// view and out conventions as launch_moe_grouped_mma_fp4_{bf16,f32};
// k % 64 == 0. Every output is the sum of its k32 blocks' products in
// ascending k, each block one tensor-core instruction.
//
// The grid. Without `tiles` it is n-tiles x ceil(max_rows / 64) by n_segs:
// every segment is sized by the longest one and the blocks past a segment's
// rows exit. A DeepSeek-V4.1 layer routes nearly every token of a pass to
// one expert, so at 16,384 tokens that grid is 0.5 M blocks for gate or up
// and 3.8 M for down, of which under 2 % have rows: 2.5 and 8.5 ms a launch
// in blocks that only exit (2026-11-27, a serving profile). With `tiles`
// (launch_moe_tile_list over the same segments at kMoeA8w4TileRows rows a
// tile, `tile_cap` its capacity, *tile_count its entries) the grid is the
// real tiles alone and max_rows is not read; a tile's n-tiles run together,
// so its activation rows enter L2 once. The outputs are the same either way.
inline constexpr int kMoeA8w4TileRows = 64;
void launch_moe_grouped_a8w4_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                  size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream,
                                  const MoeTile* tiles = nullptr, const int32_t* tile_count = nullptr,
                                  int tile_cap = 0);
void launch_moe_grouped_a8w4_f32(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                 size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, float* out, size_t out_stride,
                                 int n, int k, cudaStream_t stream, const MoeTile* tiles = nullptr,
                                 const int32_t* tile_count = nullptr, int tile_cap = 0);

// The same product against FP8 weights, the release's fp8_gemm (its shared
// expert): the views are E4M3 payloads [n, k] (16-byte aligned rows) with
// F32 scales that are powers of two on a 32 x 32 grid (scale_shift_rows and
// scale_shift_cols 5, as the DeepSeek-V4.1 loader stores them), read as
// their E8M0 exponents. A segment's tiles run rows outermost. Segment, view
// and out conventions as above; k % 64 == 0.
void launch_moe_grouped_a8w8_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                  size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream,
                                  const MoeTile* tiles = nullptr, const int32_t* tile_count = nullptr,
                                  int tile_cap = 0);
void launch_moe_grouped_a8w8_f32(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                 size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, float* out, size_t out_stride,
                                 int n, int k, cudaStream_t stream,
                                 const MoeTile* tiles = nullptr, const int32_t* tile_count = nullptr,
                                 int tile_cap = 0);

// Geometry-sweep entry point (a8w8, uint16_t output, FP8 weights, m_group=1).
// Geometry is passed at runtime and dispatched to the matching compile-time
// kernel instantiation. Supported (BM,BN,BK,kStages,kPrefetch):
// (64,128,64,3,4) default, (128,128,32,3,4), (32,128,128,3,4),
// (64,128,64,4,4), (64,128,64,3,8), (128,128,32,4,4),
// (32,128,128,4,4), (256,128,16,3,4). BM*BK == kThreads*16 (4096),
// BN*2 == kThreads (256 -> BN=128).
void launch_moe_grouped_a8w8_bf16_geo(int BM, int BN, int BK, int kStages, int kPrefetchStages,
                                      const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                      size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs,
                                      int n_segs, int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                      size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                      const int32_t* tile_count, int tile_cap);

// The dense form of the FP8-weight product, the release's fp8_gemm on a
// projection: out[m, n] = act[m, k] . W[n, k]^T, W an E4M3 payload [n, k]
// (16-byte aligned rows) with F32 power-of-two scales on the 32 x 32 grid,
// the activation rows' codes and scale bytes as above (row r at r * stride),
// out rows of out_stride BF16 elements. k % 64 == 0. m_group: the m-tiles
// that share one pass over the weights (their rows stay in L2 for it).
inline constexpr int kDenseA8w8Group = 8;
void launch_dense_a8w8_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                            const uint8_t* w, const float* w_scales, uint16_t* out, size_t out_stride, int m, int n,
                            int k, cudaStream_t stream, int m_group = kDenseA8w8Group);

}  // namespace dgpp
