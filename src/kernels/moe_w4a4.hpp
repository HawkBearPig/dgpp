#pragma once
// W4A4 NVFP4 grouped MoE GEMM on sm_121a's block-scaled tensor cores
// (mma kind::mxf4nvf4, OMMA.SF.16864). See moe_w4a4.cu.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <cuda.h>
#include <cuda_runtime.h>

#include "kernels/moe_launch.hpp"

namespace dgpp {

// The activation scale buffer's row stride in bytes: k/16 rounded up to 8.
size_t nvfp4_act_scale_stride(int k);

// bf16 rows [rows, k] (stride x_stride elements) -> NVFP4: codes [rows, k/2]
// (e2m1 pairs, low nibble first), scales [rows, nvfp4_act_scale_stride(k)]
// (e4m3, one per 16), gs[rows] (fp32 per-row global). x ~= e2m1 * s * gs.
// A static global (the checkpoint's input_scale; over-range values clip) is
// *static_gs_dev when that pointer is given, else static_gs; a global <= 0
// means a dynamic amax / (6 * 448) per row.
void launch_quantize_rows_nvfp4(const uint16_t* x, size_t x_stride, int rows, int k, uint8_t* codes,
                                uint8_t* scales, float* gs, cudaStream_t stream, float static_gs = 0.f,
                                const float* static_gs_dev = nullptr);
// The MoE activation fused in (moe_swiglu_clamp's math and roundings): gate/up rows
// [rows, stride] -> NVFP4 codes of silu(gate) * up, bitwise the swiglu -> quantize chain.
// qwen_rounding (2026-10-16): the Qwen3.5 dense MLP's SwiGLU instead — silu as
// g / (1 + exp(-g)), one bf16 rounding of the product, no clamps (bitwise the
// model's qwen35_swiglu_bf16 kernel followed by the row quantizer).
// When the graph includes padding, last_segment points to the final
// routed segment. Its end bounds the contiguous live gate/up rows.
void launch_swiglu_quantize_rows_nvfp4(const uint16_t* gate, const uint16_t* up, size_t stride,
                                       int rows, int k, float limit, uint8_t* codes,
                                       uint8_t* scales, float* gs, cudaStream_t stream,
                                       float static_gs, const float* static_gs_dev = nullptr,
                                       bool qwen_rounding = false,
                                       const MoeSegment* last_segment = nullptr);

// out[seg.row0 + m, :n] = act(row) . W(expert, which)^T for every segment,
// act(row) the quantized row act_rows[seg.row0 + m] (or seg.row0 + m when
// act_rows is null). Same segment/view/out conventions as
// launch_moe_grouped_mma_fp4_{bf16,f32}; k % 64 == 0.
void launch_moe_grouped_w4a4_bf16(const uint8_t* codes, const uint8_t* scales, const float* gs,
                                  const int32_t* act_rows, const MoeSegment* segs, int n_segs, int max_rows,
                                  const MoeExpertView* views, int which, uint16_t* out, size_t out_stride, int n,
                                  int k, cudaStream_t stream);
void launch_moe_grouped_w4a4_f32(const uint8_t* codes, const uint8_t* scales, const float* gs,
                                 const int32_t* act_rows, const MoeSegment* segs, int n_segs, int max_rows,
                                 const MoeExpertView* views, int which, float* out, size_t out_stride, int n, int k,
                                 cudaStream_t stream);

// Pack contiguous [expert, gate/up/down] planes on the device in place.
// The two projections have shapes [inter,latent] and [latent,inter].
// Both planes use pack_dense_nvfp4_plane's 64 x 128 tile order.
void pack_tiled_w4a4_experts(uint8_t* codes, uint8_t* scales, int experts, int inter, int latent,
                            cudaStream_t stream);

// A device-built list of occupied expert tiles. The tiled launches consume
// the packed planes above. Gate/up share a launch and a gathered
// input, writing [rows, 2 * inter]. Down consumes expert-major rows and
// writes FP32 partials for the ordered route sum.
struct MoeW4a4Tiles {
  const MoeSegment* segments;
  const MoeTile* tiles;
  const int32_t* count;
  int capacity;
  int height;
};
void launch_moe_tiled_w4a4_gate_up(const uint8_t* codes, const uint8_t* scales, const float* gs,
                                   const int32_t* gather, MoeW4a4Tiles tiles,
                                   const MoeExpertView* views, uint16_t* out, int n, int k,
                                   cudaStream_t stream);
void launch_moe_tiled_w4a4_down(const uint8_t* codes, const uint8_t* scales, const float* gs,
                                MoeW4a4Tiles tiles, const MoeExpertView* views, float* out, int n,
                                int k, cudaStream_t stream);

// Native dense weights, tiled as [n/64, k/128, 64, bytes]. Both decode
// and prefill read this same allocation. A whole step is contiguous even
// for scales (eight bytes per row in a row-major checkpoint).
template <int Bytes>
inline void pack_dense_nvfp4_plane(uint8_t* dst, const uint8_t* src, size_t stride, int n, int k) {
  static_assert(Bytes == 64 || Bytes == 8);
  if (n <= 0 || n % 64 || k <= 0 || k % 128 || stride < size_t(k / 128) * Bytes)
    throw std::invalid_argument("dense nvfp4 pack: unsupported dimensions");
  for (int r = 0; r < n; r += 64)
    for (int s = 0; s < k / 128; ++s)
      for (int j = 0; j < 64; ++j, dst += Bytes)
        std::memcpy(dst, src + (r + j) * stride + s * Bytes, Bytes);
}
CUtensorMap nvfp4_packed_weight_map(const uint8_t* codes, int64_t rows, int64_t k);

// Small dense products with packed weight views (m <= 64, n % 64 == k % 128 == 0). With an up
// buffer, read views[1] as well and write both products in one launch.
void launch_dense_w4a4_decode(const uint8_t* codes, const uint8_t* scales, const float* gs,
                              const MoeExpertView* views, uint16_t* out, uint16_t* up,
                              int m, int n, int k, cudaStream_t stream);

// The dense W4A4 form staged by TMA (2026-10-16): 128 x 256 x 128 (fp4 k) a
// stage — the codes by two SWIZZLE_64B boxes (64-byte rows), the per-row
// 8-byte scale words by one 8-byte cp.async a thread — three stages, eight
// 64 x 64 warp tiles, m-tiles fastest so the CTAs in flight share a weight
// tile from L2. Bitwise the grouped kernel over one segment (the same k64
// chain per output): 218-228 against 168-173 TFLOP/s at the Qwen3.8-27B
// MLP shapes (3.2 bytes a kFLOP on the GB10's ~800 GB/s L2-to-SM feed).
// A map covers a code matrix [rows, k/2 bytes] (k % 128 == 0, 16-byte
// aligned); box rows 128 for the activation codes, 256 for the weight codes.
bool dense_w4a4_tma_supported(int k);
CUtensorMap nvfp4_code_tma_map(const uint8_t* codes, int64_t rows, int64_t k, int box_rows);
// out[m, :n] = act(row) . W^T over the maps; a_scales [rows, a_scale_stride]
// e4m3 (the quantizer's), a_gs [rows] the per-row globals, w_scales [n, k/16]
// e4m3, w_global the matrix's F32 global (device). For packed_weights use
// nvfp4_packed_weight_map and tiled scales instead of row-major weights.
void launch_dense_w4a4_tma_bf16(const CUtensorMap& amap, const CUtensorMap& wmap, const uint8_t* a_scales,
                                size_t a_scale_stride, const float* a_gs, const uint8_t* w_scales,
                                const float* w_global, uint16_t* out, size_t out_stride, int m, int n, int k,
                                cudaStream_t stream, bool packed_weights = false);

}  // namespace dgpp
