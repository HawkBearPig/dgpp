// The EXL3 MoE decode form for two-matrix experts with one output row per
// route — see exl3_moe_rows.hpp.
#include "kernels/exl3_moe_rows.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/exl3_codec.cuh"
#include "kernels/exl3_core.cuh"
#include "kernels/exl3_moe_slots.cuh"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

using exl3::Core;
using exl3::kThreads;
using exl3::kWarps;
using exl3::kWindowK;
using exl3::run_block_rows;
using exl3::view_base_of;

// Each token selects a given expert at most once, so a run cannot
// exceed the token count. Through two tiles, let the block 16 positions
// after a long run's leader compute its tail in the same launch. Both
// tiles then see the prefetched shared weights before the routed stream
// evicts them. Larger batches keep the separate long-run launch.
constexpr int kPairedRows = 2 * kMoeRunTileRows;

template <int kMT>
__device__ __forceinline__ bool projection_run(const int32_t* runs, int slots, int top_k, int& p, int& rows) {
  if constexpr (kMT == 1) {
    if (runs && slots > kMoeRunTileRows * (top_k + 1) && slots <= kPairedRows * (top_k + 1)) {
      p = static_cast<int>(blockIdx.y);
      rows = runs[p];
      if (rows == 0 && p >= kMoeRunTileRows) rows = runs[p - kMoeRunTileRows] - kMoeRunTileRows;
      rows = min(rows, kMoeRunTileRows);
      return rows > 0;
    }
  }
  return run_block_rows<kMT>(runs, slots, &p, &rows);
}

// One 128-output block of one matrix of the run's expert: the core, then
// the block's [kRows][128] pre-rotation tile in the stages. The shared
// expert's matrix runs the shared width's core.
template <int kRBits, int kSBits, int kMT, int kCap>
__device__ __forceinline__ void run_matrix(uint8_t* smem, const uint16_t* __restrict__ a, size_t a_stride, int L,
                                           const MoeExpertView& v, bool shared, int n0, int k, float* sC) {
  using CR = exl3::ExpertCore<kRBits, kMT, kCap>;
  using CS = Core<kSBits, kMT, kCap>;
  const int nwin = k / kWindowK;
  float c[kMT][2][4];
  if (shared) {
    const size_t ntb = static_cast<size_t>(k / kExl3Tile) * CS::kTileBytes;
    CS::run(smem, a, a_stride, L, v.payload + static_cast<size_t>(n0 / kExl3Tile) * ntb, ntb, 0, nwin, c);
    CS::fragments_to_smem(sC, c);
  } else {
    CR::run_expert(smem, a, a_stride, L, v, n0, k, c);
    CR::fragments_to_smem(sC, c);
  }
}

// The up projection and the squared ReLU per expert run: block (x, y) =
// output block x of POSITION y of the expert-sorted order; the run
// leader's block takes its run's L rotated rows as one A tile. The 128
// outputs per row through the core, rotated and scaled, rounded to bf16
// (the projection's rounding), then max(u, 0)^2 rounded to bf16 — written
// by position or directly to the gathered activation buffer.
template <int kRBits, int kSBits, int kMT, int kCap, bool kPackTP4>
__global__ __launch_bounds__(kThreads) void exl3_moe_slot_up_relu2_kernel(
    const uint16_t* __restrict__ xh, size_t xh_stride, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ order, const int32_t* __restrict__ runs, const MoeExpertView* __restrict__ views,
    int k, uint16_t* __restrict__ act, int act_stride, int slots, int top_k, int shared_view_base, int n_shared) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint8_t smem[];
  int p, L;
  if (!projection_run<kMT>(runs, slots, top_k, p, L)) return;
  const int slot = order ? order[p] : p;
  if (slot < 0) return;
  bool shared = false;
  const int vb = view_base_of(ids, slot, top_k, shared_view_base, shared);
  if (shared && n_shared == 0) return;
  const MoeExpertView vu = views[vb + 1];
  const int n0 = static_cast<int>(blockIdx.x) * kExl3Block;
  if (n0 >= vu.exl3_rows) return;
  float* sC = reinterpret_cast<float*>(smem);
  run_matrix<kRBits, kSBits, kMT, kCap>(smem, xh + static_cast<size_t>(p) * xh_stride, xh_stride, L, vu, shared, n0, k, sC);
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int r = warp; r < L; r += kWarps) {
    const float4 v4 = *reinterpret_cast<const float4*>(sC + r * kExl3Block + 4 * lane);
    float v[4] = {v4.x, v4.y, v4.z, v4.w};
    exl3::rotate_out_warp(v[0], v[1], v[2], v[3], vu.exl3_svh + n0, lane);
    size_t offset;
    if constexpr (kPackTP4) {
      // The shared row takes two pieces, so add one piece for each
      // preceding token to the logical slot number.
      const int dst = order[p + r];
      offset = (dst + dst / 9) * 1024;
    } else {
      offset = static_cast<size_t>(p + r) * act_stride;
    }
    uint16_t* o = act + offset + n0 + 4 * lane;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float ub = bf16_bits_to_float(float_to_bf16_bits(v[i]));
      const float u = ub < 0.0f ? 0.0f : ub;  // the reference's ReLU: a NaN stays a NaN
      o[i] = float_to_bf16_bits(u * u);
    }
  }
}

// The down projection per expert run: the run's rotated activation rows
// (by position) against the run's expert's down matrix over that matrix's
// own k, rotated and scaled, rounded to bf16 and stored at the rows'
// LOGICAL slots.
template <int kRBits, int kSBits, int kMT, int kCap>
__global__ __launch_bounds__(kThreads) void exl3_moe_slot_down_rows_kernel(
    const uint16_t* __restrict__ xh_d, size_t xh_stride, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ order, const int32_t* __restrict__ runs, const MoeExpertView* __restrict__ views,
    uint16_t* __restrict__ out, int out_stride, int slots, int top_k, int shared_view_base, int n_shared) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint8_t smem[];
  int p, L;
  if (!projection_run<kMT>(runs, slots, top_k, p, L)) return;
  const int slot = order ? order[p] : p;
  if (slot < 0) return;
  bool shared = false;
  const int vb = view_base_of(ids, slot, top_k, shared_view_base, shared);
  if (shared && n_shared == 0) return;
  const MoeExpertView vd = views[vb + 2];
  const int n0 = static_cast<int>(blockIdx.x) * kExl3Block;
  if (n0 >= vd.exl3_rows) return;
  float* sC = reinterpret_cast<float*>(smem);
  run_matrix<kRBits, kSBits, kMT, kCap>(smem, xh_d + static_cast<size_t>(p) * xh_stride, xh_stride, L, vd, shared, n0,
                                  vd.exl3_cols, sC);
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (int r = warp; r < L; r += kWarps) {
    const float4 v4 = *reinterpret_cast<const float4*>(sC + r * kExl3Block + 4 * lane);
    float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
    exl3::rotate_out_warp(v0, v1, v2, v3, vd.exl3_svh + n0, lane);
    const int dst = order ? order[p + r] : p + r;
    uint16_t* o = out + static_cast<size_t>(dst) * out_stride + n0 + 4 * lane;
    o[0] = float_to_bf16_bits(v0);
    o[1] = float_to_bf16_bits(v1);
    o[2] = float_to_bf16_bits(v2);
    o[3] = float_to_bf16_bits(v3);
  }
}

template <int kR, int kS, int kMT, int kCap = 8>
constexpr size_t smem_bytes() {
  constexpr size_t routed = exl3::ExpertCore<kR, kMT, kCap>::kSmemBytes;
  constexpr size_t shared = Core<kS, kMT, kCap>::kSmemBytes;
  return routed > shared ? routed : shared;
}

template <int kR, int kS, int kMT, int kCap, bool kPackTP4>
void launch_up_mt(const uint16_t* xh, size_t xh_stride, const int32_t* ids, const int32_t* order, const int32_t* runs,
                  const MoeExpertView* views, int n_max, int k, uint16_t* act, int act_stride, int slots, int top_k,
                  int shared_view_base, int n_shared, cudaStream_t stream) {
  constexpr size_t kSmem = smem_bytes<kR, kS, kMT, kCap>();
  static bool opted_in = false;
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_moe_slot_up_relu2_kernel<kR, kS, kMT, kCap, kPackTP4>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    opted_in = true;
  }
  const dim3 grid(n_max / kExl3Block, kMT == 1 ? slots : moe_run_groups_max(slots));
  exl3_moe_slot_up_relu2_kernel<kR, kS, kMT, kCap, kPackTP4><<<grid, kThreads, kSmem, stream>>>(
      xh, xh_stride, ids, order, runs, views, k, act, act_stride, slots, top_k, shared_view_base, n_shared);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <int kR, int kS, int kMT, int kCap = 8>
void launch_down_mt(const uint16_t* xh_d, size_t xh_stride, const int32_t* ids, const int32_t* order,
                    const int32_t* runs, const MoeExpertView* views, int n, uint16_t* out, int out_stride, int slots,
                    int top_k, int shared_view_base, int n_shared, cudaStream_t stream) {
  constexpr size_t kSmem = smem_bytes<kR, kS, kMT, kCap>();
  static bool opted_in = false;
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_moe_slot_down_rows_kernel<kR, kS, kMT, kCap>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    opted_in = true;
  }
  const dim3 grid(n / kExl3Block, kMT == 1 ? slots : moe_run_groups_max(slots));
  exl3_moe_slot_down_rows_kernel<kR, kS, kMT, kCap><<<grid, kThreads, kSmem, stream>>>(
      xh_d, xh_stride, ids, order, runs, views, out, out_stride, slots, top_k, shared_view_base, n_shared);
  DGPP_CUDA_OK(cudaGetLastError());
}

// Resolve the ring depth on the host at capture. The graph has only
// the selected specialization, with no per-window policy branch.
template <class F>
void dispatch_stages(int cap, F&& f) {
  switch (cap) {
    case 8: return f(std::integral_constant<int, 8>{});
    case 4: return f(std::integral_constant<int, 4>{});
    case 3: return f(std::integral_constant<int, 3>{});
    default: throw std::invalid_argument("exl3 moe rows: stage cap must be 3, 4 or 8");
  }
}

// The compiled width pairs: routed 2 to 6 or mixed 2/3/4, shared 5 or 6.
template <class F>
void dispatch_widths(int rb, int sb, F&& f) {
  const auto with_shared = [&](auto r) {
    if (sb == 5) return f(r, std::integral_constant<int, 5>{});
    if (sb == 6) return f(r, std::integral_constant<int, 6>{});
    throw std::invalid_argument("exl3 moe rows: the shared width " + std::to_string(sb) + " is not compiled");
  };
  switch (rb) {
    case 0: return with_shared(std::integral_constant<int, 0>{});
    case 2: return with_shared(std::integral_constant<int, 2>{});
    case 3: return with_shared(std::integral_constant<int, 3>{});
    case 4: return with_shared(std::integral_constant<int, 4>{});
    case 5: return with_shared(std::integral_constant<int, 5>{});
    case 6: return with_shared(std::integral_constant<int, 6>{});
    default: throw std::invalid_argument("exl3 moe rows: the routed width " + std::to_string(rb) + " is not compiled");
  }
}

}  // namespace

bool exl3_moe_rows_widths_ok(int routed_bits, int shared_bits) {
  return (routed_bits == 0 || (routed_bits >= 2 && routed_bits <= 6)) && (shared_bits == 5 || shared_bits == 6);
}

void launch_exl3_moe_slot_up_relu2(const uint16_t* xh_u, size_t xh_stride, const int32_t* ids, const int32_t* order,
                                   const int32_t* runs, const MoeExpertView* views, int n_max, int k, int routed_bits,
                                   int shared_bits, uint16_t* act, int act_stride, int slots, int top_k,
                                   int shared_view_base, int n_shared, cudaStream_t stream, int stage_cap, bool pack_tp4) {
  if (slots <= 0) return;
  if (pack_tp4 && (!order || top_k != 8 || n_max != 2048 || n_shared != 2048 || slots % 9 != 0))
    throw std::invalid_argument("exl3_moe_slot_up_relu2: invalid TP4 activation layout");
  if (!xh_u || !ids || !views || !act || n_max <= 0 || n_max % kExl3Block != 0 || k <= 0 || k % kExl3Block != 0 ||
      (xh_stride * 2) % 16 != 0 || act_stride < n_max || shared_view_base < 0 || (runs && !order) || slots > 1024)
    throw std::invalid_argument("exl3_moe_slot_up_relu2: arguments outside the contract");
  dispatch_widths(routed_bits, shared_bits, [&](auto r, auto s) {
    constexpr int kR = decltype(r)::value, kS = decltype(s)::value;
    const auto launch = [&](auto packed) {
      constexpr bool kPack = decltype(packed)::value;
      dispatch_stages(stage_cap, [&](auto cap) {
        launch_up_mt<kR, kS, 1, decltype(cap)::value, kPack>(
            xh_u, xh_stride, ids, order, runs, views, n_max, k, act, act_stride, slots, top_k, shared_view_base,
            n_shared, stream);
      });
      if (runs && slots / (top_k + 1) > kPairedRows)
        launch_up_mt<kR, kS, 4, 8, kPack>(xh_u, xh_stride, ids, order, runs, views, n_max, k, act, act_stride,
                                          slots, top_k, shared_view_base, n_shared, stream);
    };
    if (pack_tp4)
      launch(std::true_type{});
    else
      launch(std::false_type{});
  });
}

void launch_exl3_moe_slot_down_rows(const uint16_t* xh_d, size_t xh_stride, const int32_t* ids, const int32_t* order,
                                    const int32_t* runs, const MoeExpertView* views, int n, int routed_bits,
                                    int shared_bits, uint16_t* out, int out_stride, int slots, int top_k,
                                    int shared_view_base, int n_shared, cudaStream_t stream, int stage_cap) {
  if (slots <= 0) return;
  if (!xh_d || !ids || !views || !out || n <= 0 || n % kExl3Block != 0 || (xh_stride * 2) % 16 != 0 ||
      out_stride < n || shared_view_base < 0 || (runs && !order) || slots > 1024)
    throw std::invalid_argument("exl3_moe_slot_down_rows: arguments outside the contract");
  dispatch_widths(routed_bits, shared_bits, [&](auto r, auto s) {
    constexpr int kR = decltype(r)::value, kS = decltype(s)::value;
    dispatch_stages(stage_cap, [&](auto cap) {
      launch_down_mt<kR, kS, 1, decltype(cap)::value>(xh_d, xh_stride, ids, order, runs, views, n, out, out_stride,
                                                    slots, top_k, shared_view_base, n_shared, stream);
    });
    if (runs && slots / (top_k + 1) > kPairedRows)
      launch_down_mt<kR, kS, 4>(xh_d, xh_stride, ids, order, runs, views, n, out, out_stride, slots, top_k,
                                shared_view_base, n_shared, stream);
  });
}

}  // namespace dgpp
