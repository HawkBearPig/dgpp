#include "kernels/exl3_moe_fused.hpp"

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/exl3_moe_slots.cuh"
#include "kernels/moe_activation.cuh"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

using namespace exl3;

constexpr int kHidden = 6144;
constexpr int kInter = 512;
constexpr int kTopK = 8;
constexpr int kBlocks = kInter / kExl3Block;
constexpr int kRotateWarps = 12;

// Walk tokens in order and scatter through the segmenter's inverse
// map. This grid has exactly one warp per live route and 128 columns.
// The two scales differ even though the unrotated token is the same.
template <int Hidden, int TopK, int Warps>
__global__ void rotate_routes_kernel(const uint16_t* __restrict__ hidden, const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ slot_row, const MoeExpertView* __restrict__ views,
                                     uint16_t* __restrict__ gate, uint16_t* __restrict__ up) {
  dgpp_pdl_wait();
  constexpr int kSlices = Hidden / (Warps * kExl3Block);
  static_assert(kSlices * Warps * kExl3Block == Hidden);
  const int slot = blockIdx.x / kSlices;
  const int lane = threadIdx.x % 32;
  const int col = ((blockIdx.x % kSlices) * Warps + threadIdx.x / 32) * kExl3Block;
  const auto* expert = views + ids[slot] * 3;
  const size_t dst = static_cast<size_t>(slot_row[slot]) * Hidden + col;
  const auto load = [&](const uint16_t* x) { return *reinterpret_cast<const uint2*>(x + col + lane * 4); };
  const uint2 x = load(hidden + (slot / TopK) * Hidden);
  const uint2 g = load(expert[0].exl3_suh);
  const uint2 u = load(expert[1].exl3_suh);
  rotate_in_regs(x, g, gate + dst, lane);
  rotate_in_regs(x, u, up + dst, lane);
}

// TP2 Flash has nine 128-column rotations per intermediate row. Feed
// the clamped BF16 product to the rotation without a round trip to DRAM.
constexpr int kFlashCols = 1152;
constexpr int kFlashWarps = kFlashCols / kExl3Block;
__global__ void flash_swiglu_rotate_kernel(const uint16_t* __restrict__ gate, const uint16_t* __restrict__ up,
                                            const MoeSegment* __restrict__ segments,
                                            const MoeExpertView* __restrict__ views, float limit,
                                            uint16_t* __restrict__ down) {
  dgpp_pdl_wait();
  const MoeSegment seg = segments[blockIdx.y];
  if (static_cast<int>(blockIdx.x) >= seg.rows) return;
  const auto& w = views[3 * seg.expert + 2];
  const int lane = threadIdx.x % 32;
  const int col = (threadIdx.x / 32) * kExl3Block;
  if (col >= w.exl3_cols) return;
  const size_t base = (static_cast<size_t>(seg.row0) + blockIdx.x) * kFlashCols + col;
  const auto pair = [limit](uint32_t g, uint32_t u) {
    const auto activate = [limit](uint16_t x, uint16_t y) {
      return swiglu_clamp(bf16_bits_to_float(x), bf16_bits_to_float(y), limit);
    };
    return uint32_t(activate(g, u)) | (uint32_t(activate(g >> 16, u >> 16)) << 16);
  };
  const auto read = [lane](const uint16_t* x) { return *reinterpret_cast<const uint2*>(x + lane * 4); };
  const uint2 g = read(gate + base), u = read(up + base);
  const uint2 act = make_uint2(pair(g.x, u.x), pair(g.y, u.y));
  rotate_in_regs(act, read(w.exl3_suh + col), down + base, lane);
}

// Two 16-row tiles with three windows in flight. Both FP32 result
// tiles reuse the pipeline after the last K window. At 3.5 bits the
// block uses 47,616 bytes, allowing two blocks per SM on GB10.
template <int Bits>
using FusedCore = ExpertCore<Bits, 2, 3>;

template <int Bits>
__global__ __launch_bounds__(kThreads) void fused_grouped_kernel(
    const uint16_t* __restrict__ xg, const uint16_t* __restrict__ xu, const MoeSegment* __restrict__ segments,
    const MoeExpertView* __restrict__ views, float limit, uint16_t* __restrict__ down) {
  dgpp_pdl_wait();
  using C = FusedCore<Bits>;
  static_assert(2 * C::kCBytes <= C::kSmemBytes && C::kSmemBytes <= 48 * 1024);
  const MoeSegment seg = segments[blockIdx.y];
  const int first = blockIdx.x / kBlocks * C::kRows;
  if (first >= seg.rows) return;
  const int rows = min(seg.rows - first, C::kRows);
  const size_t start = seg.row0 + first;
  const auto* expert = views + seg.expert * 3;
  const int col = blockIdx.x % kBlocks * kExl3Block;
  if (col >= expert[0].exl3_rows) return;

  extern __shared__ __align__(16) uint8_t scratch[];
  float gate[2][2][4], up[2][2][4];
  C::run_expert(scratch, xg + start * kHidden, kHidden, rows, expert[0], col, kHidden, gate);
  C::run_expert(scratch, xu + start * kHidden, kHidden, rows, expert[1], col, kHidden, up);
  auto* g = reinterpret_cast<float*>(scratch);
  auto* u = g + C::kRows * kExl3Block;
  C::fragments_to_smem(g, gate);
  C::fragments_to_smem(u, up);
  __syncthreads();

  // One warp owns a complete 128-column rotation. slot_swiglu rounds
  // gate, up, SiLU and the product to BF16 before the down transform.
  const int lane = threadIdx.x % 32;
  for (int row = threadIdx.x / 32; row < rows; row += kWarps) {
    const int off = row * kExl3Block + 4 * lane;
    float4 x = *reinterpret_cast<const float4*>(g + off);
    float4 y = *reinterpret_cast<const float4*>(u + off);
    rotate_out_warp(x.x, x.y, x.z, x.w, expert[0].exl3_svh + col, lane);
    rotate_out_warp(y.x, y.y, y.z, y.w, expert[1].exl3_svh + col, lane);
    const auto pair = [&](float a, float b, float c, float d) {
      return uint32_t(slot_swiglu(a, b, limit)) | (uint32_t(slot_swiglu(c, d, limit)) << 16);
    };
    const uint2 act = make_uint2(pair(x.x, y.x, x.y, y.y), pair(x.z, y.z, x.w, y.w));
    const auto* scale = expert[2].exl3_suh + col + 4 * lane;
    rotate_in_regs(act, *reinterpret_cast<const uint2*>(scale), down + (start + row) * kInter + col, lane);
  }
}

}  // namespace

void launch_exl3_rotate_routes(const uint16_t* hidden, const int32_t* ids, const int32_t* slot_row,
                               const MoeExpertView* views, int tokens, uint16_t* gate, uint16_t* up,
                               cudaStream_t stream) {
  if (tokens <= 0) return;
  constexpr int slices = kHidden / (kRotateWarps * kExl3Block);
  rotate_routes_kernel<kHidden, kTopK, kRotateWarps><<<tokens * kTopK * slices, 32 * kRotateWarps, 0, stream>>>(
      hidden, ids, slot_row, views, gate, up);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_exl3_flash_rotate_routes(const uint16_t* hidden, const int32_t* ids, const int32_t* slot_row,
                                     const MoeExpertView* views, int tokens, uint16_t* gate, uint16_t* up,
                                     cudaStream_t stream) {
  if (tokens <= 0) return;
  constexpr int hidden_size = 5120, routes = 6, warps = 10;
  constexpr int slices = hidden_size / (warps * kExl3Block);
  rotate_routes_kernel<hidden_size, routes, warps><<<tokens * routes * slices, 32 * warps, 0, stream>>>(
      hidden, ids, slot_row, views, gate, up);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_exl3_flash_swiglu_rotate(const uint16_t* gate, const uint16_t* up, const MoeSegment* segments,
                                     int count, int max_rows, const MoeExpertView* views, float limit,
                                     uint16_t* down, cudaStream_t stream) {
  if (count <= 0 || max_rows <= 0) return;
  flash_swiglu_rotate_kernel<<<dim3(max_rows, count), 32 * kFlashWarps, 0, stream>>>(
      gate, up, segments, views, limit, down);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_exl3_fused_grouped(const uint16_t* gate, const uint16_t* up, const MoeSegment* segments, int count,
                               int max_rows, const MoeExpertView* views, int bits, float limit, uint16_t* down,
                               cudaStream_t stream) {
  if (count <= 0 || max_rows <= 0) return;
  auto launch = [&]<int Bits>() {
    using C = FusedCore<Bits>;
    const dim3 grid(kBlocks * ((max_rows + C::kRows - 1) / C::kRows), count);
    fused_grouped_kernel<Bits><<<grid, exl3::kThreads, C::kSmemBytes, stream>>>(gate, up, segments, views, limit, down);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  switch (bits) {
    case 15: return launch.template operator()<15>();
    case 25: return launch.template operator()<25>();
    case 35: return launch.template operator()<35>();
    default: throw std::invalid_argument("EXL3 fused gate/up requires a fractional width");
  }
}

}  // namespace dgpp
