// The EXL3 streaming decode GEMM and the MoE kernels on its core — see
// exl3_gemv.hpp.
#include "kernels/exl3_gemv.hpp"

#include <algorithm>
#include <cstdlib>
#include <mutex>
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
using exl3::cp_async_16;
using exl3::cp_async_commit;
using exl3::cp_async_wait;
using exl3::kAChunksPerRow;
using exl3::kAStride;
using exl3::kSmemBudget;
using exl3::kThreads;
using exl3::kTilesPerWindow;
using exl3::kWarps;
using exl3::kWindowK;
using exl3::run_block_rows;
using exl3::store_out;
using exl3::view_base_of;

constexpr int kMaxSplit = 16;

__device__ __forceinline__ float sigmoid_acc(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- the dense form -------------------------------------------------------

// The A operand: xh[m, k] fp16 = rotate_in(act rows) — one warp per (row,
// 128-k block); the GEMV stages it by cp.async. act rows 8-byte aligned.
__global__ void exl3_rotate_rows_kernel(const uint16_t* __restrict__ act, size_t act_stride,
                                        const uint16_t* __restrict__ suh, uint16_t* __restrict__ xh, int m, int k) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32;
  const int gw = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / 32) + static_cast<int>(threadIdx.x) / 32;
  const int blocks = k / kWindowK;
  if (gw >= m * blocks) return;
  const int row = gw / blocks, base = (gw - row * blocks) * kWindowK;
  exl3::rotate_in_warp(act + static_cast<size_t>(row) * act_stride + base, suh + base,
                       xh + static_cast<size_t>(row) * k + base, lane);
}

// kBits: the trellis width; kMT: 16-row A tiles (1, 2, 4, 8 -> m <= 16, 32, 64, 128).
// grid.x = n / 128 output blocks, grid.y = the splits. xh: the rotated
// fp16 rows (stride k). part: null for the unsplit form (the rotation in
// the epilogue), else the
// pre-rotation fp32 partials [grid.y][m][n]; the LAST split block of an
// output block to arrive (counters[blockIdx.x], zero between launches:
// each split block counts itself in, the last one — the count grid.y - 1
// — resets it) sums the splits in split order, rotates, scales and
// stores — the reduce launch folded into the GEMV (2026-10-23: the
// three-kernel chain cost 1.3 ms of launches a decode pass). The
// workspace owner zeroes the counters once at allocation (the hpp).
template <int kBits, int kMT, typename OutT, int kCap = 4>
__device__ __forceinline__ void gemv_block(const uint16_t* __restrict__ xh, const uint8_t* __restrict__ tiles,
                                            const uint16_t* __restrict__ svh, OutT* __restrict__ out,
                                            size_t out_stride, int m, int n, int k, float* __restrict__ part,
                                            unsigned* __restrict__ counters) {
  using C = Core<kBits, kMT, kCap>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int n0 = static_cast<int>(blockIdx.x) * kExl3Block;
  const size_t n_tile_bytes = static_cast<size_t>(k / kExl3Tile) * C::kTileBytes;
  const int nwin = k / kWindowK;
  const int wper = (nwin + static_cast<int>(gridDim.y) - 1) / static_cast<int>(gridDim.y);
  const int win0 = static_cast<int>(blockIdx.y) * wper;
  const int win1 = nwin < win0 + wper ? nwin : win0 + wper;
  float c[kMT][2][4];
  C::run(smem, xh, static_cast<size_t>(k), m, tiles + static_cast<size_t>(n0 / kExl3Tile) * n_tile_bytes,
         n_tile_bytes, win0, win1, c);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  if (part != nullptr) {
    {
      const int g = lane / 4, t = lane % 4;
      float* prow = part + static_cast<size_t>(blockIdx.y) * m * n;
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = n0 + warp * kExl3Tile + j * 8 + 2 * t;
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          if (r0 < m) {
            prow[static_cast<size_t>(r0) * n + col] = c[mt][j][0];
            prow[static_cast<size_t>(r0) * n + col + 1] = c[mt][j][1];
          }
          if (r1 < m) {
            prow[static_cast<size_t>(r1) * n + col] = c[mt][j][2];
            prow[static_cast<size_t>(r1) * n + col + 1] = c[mt][j][3];
          }
        }
    }
    // This block's partial is visible device-wide before its count lands.
    // The count's broadcast word lives in the stages (free after run; a
    // static __shared__ would push the 99 KB forms past the opt-in limit).
    unsigned* s_prev = reinterpret_cast<unsigned*>(smem);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) *s_prev = atomicAdd(counters + blockIdx.x, 1u);
    __syncthreads();
    if (*s_prev != gridDim.y - 1) return;
    if (threadIdx.x == 0) counters[blockIdx.x] = 0u;  // every split block has counted: zero for the next launch
    __threadfence();
    // The last split block: the splits' partials (L2, not this SM's L1)
    // summed in split order from zero — the reduce the separate launch did,
    // the same sums in the same order.
    const int splits = static_cast<int>(gridDim.y);
    for (int r = warp; r < m; r += kWarps) {
      // Every split's partial in flight at once (a loop bounded at run
      // time serialized the L2 round trips: 2.5 us a launch), then the
      // sums in split order from zero — the reduce kernel's arithmetic.
      float4 p[kMaxSplit];
#pragma unroll
      for (int s = 0; s < kMaxSplit; ++s)
        if (s < splits)
          p[s] = __ldcg(reinterpret_cast<const float4*>(part + (static_cast<size_t>(s) * m + r) * n + n0 + 4 * lane));
      float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
      for (int s = 0; s < kMaxSplit; ++s) {
        if (s < splits) {
          v0 += p[s].x;
          v1 += p[s].y;
          v2 += p[s].z;
          v3 += p[s].w;
        }
      }
      exl3::rotate_out_warp(v0, v1, v2, v3, svh + n0, lane);
      OutT* o = out + static_cast<size_t>(r) * out_stride + n0 + 4 * lane;
      store_out(o, v0);
      store_out(o + 1, v1);
      store_out(o + 2, v2);
      store_out(o + 3, v3);
    }
    return;
  }
  float* sC = reinterpret_cast<float*>(smem);
  C::fragments_to_smem(sC, c);
  __syncthreads();
  C::rotate_store(sC, m, svh + n0, out + n0, out_stride);
}

template <int kBits, int kMT, typename OutT, int kCap>
__global__ __launch_bounds__(kThreads) void exl3_gemv_kernel(const uint16_t* __restrict__ xh,
                                                             const uint8_t* __restrict__ tiles,
                                                             const uint16_t* __restrict__ svh, OutT* __restrict__ out,
                                                             size_t out_stride, int m, int n, int k,
                                                             float* __restrict__ part,
                                                             unsigned* __restrict__ counters) {
  dgpp_pdl_wait();
  gemv_block<kBits, kMT, OutT, kCap>(xh, tiles, svh, out, out_stride, m, n, k, part, counters);
}

// A block-diagonal wo_a with four independent sets of EXL3 rotations.
// Pass the four views in the launch parameters so a graph needs no
// separate device table or pointer upload. The K split is unchanged.
// Three stages hold a full TP2 split and allow two blocks per GB10 SM.
template <int MT>
constexpr int kFourGroupStages = MT == 1 ? 3 : 2;
struct Exl3FourGroups {
  Exl3Matrix w[4];
};

__global__ void exl3_rotate_groups_kernel(const uint16_t* __restrict__ act, size_t stride, const __grid_constant__ Exl3FourGroups q,
                                   uint16_t* __restrict__ xh, int rows) {
  dgpp_pdl_wait();
  constexpr int K = 4096;
  constexpr int kBlocksPerRow = K / (8 * kWindowK);
  const int g = blockIdx.y, r = blockIdx.x / kBlocksPerRow;
  const int base = (blockIdx.x % kBlocksPerRow * 8 + threadIdx.x / 32) * kWindowK;
  exl3::rotate_in_warp(act + r * stride + g * K + base, q.w[g].suh + base,
                       xh + (g * rows + r) * K + base, threadIdx.x % 32);
}

template <int MT>
__global__ __launch_bounds__(kThreads) void exl3_group_gemv_kernel(
    const uint16_t* __restrict__ xh, const __grid_constant__ Exl3FourGroups q, uint16_t* __restrict__ out,
    size_t stride, int rows, float* __restrict__ part, unsigned* __restrict__ counters) {
  dgpp_pdl_wait();
  constexpr int K = 4096, N = 1024;
  const int g = blockIdx.z;
  gemv_block<6, MT, uint16_t, kFourGroupStages<MT>>(
      xh + g * rows * K, q.w[g].tiles, q.w[g].svh, out + g * N, stride, rows, N, K,
      part + g * gridDim.y * rows * N, counters + g * (N / kExl3Block));
}

// A common input with independent learned rotations. Keep each branch's
// normal split boundaries and sum order for exact prefill/decode parity.
struct Exl3Pair {
  Exl3Matrix w[2];
  uint16_t* out[2];
  PositionGuard second;
};

__global__ void rotate_pair(const uint16_t* act, const __grid_constant__ Exl3Pair p, uint16_t* xh, int rows, int k) {
  dgpp_pdl_wait();
  const int g = blockIdx.y, i = 128 * (blockIdx.x * 8 + threadIdx.x / 32);
  if (g && p.second.below_cutoff()) return;
  exl3::rotate_in_warp(act + i, p.w[g].suh + i % k, xh + g * rows * k + i, threadIdx.x % 32);
}

__global__ __launch_bounds__(kThreads) void gemv_pair(
    const uint16_t* xh, const __grid_constant__ Exl3Pair p, int rows, int n, int k,
    float* part, unsigned* counters) {
  dgpp_pdl_wait();
  const int g = blockIdx.z;
  if (g && p.second.below_cutoff()) {
    // Skip every split together. No counters are incremented. The
    // following RoPE and quantization kernels still receive defined data.
    if (blockIdx.y == 0)
      for (int i = threadIdx.x; i < rows * kExl3Block; i += blockDim.x)
        p.out[1][(i / kExl3Block) * n + blockIdx.x * kExl3Block + i % kExl3Block] = 0;
    return;
  }
  gemv_block<6, 1>(xh + g * rows * k, p.w[g].tiles, p.w[g].svh, p.out[g], n, rows, n, k,
                   part + g * gridDim.y * rows * n, counters + g * (n / kExl3Block));
}

int split_target_blocks() {
  static const int target = [] {
    int dev = 0, sms = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return 2 * sms;
  }();
  return target;
}

// The workspace layout: the arrival counters first — a FIXED kCountersBytes
// region, one counter per 128-output block of the launch, whatever the
// site (sites of different widths share a workspace, so the counters may
// not move with the partials' size: a site's partials would land on
// another's counters) — then the rotated rows xh [kExl3GemvSplitRows, k]
// fp16, then the split partials
// [splits][kExl3GemvSplitRows][n] fp32 (none unsplit). The counters are
// zero between launches: the owner zeroes them at allocation, the last
// split block of a launch resets its own. A split launch has at most
// kMaxCounters output blocks (a wider matrix never splits: natural_splits).
constexpr int kMaxCounters = 256;
constexpr size_t kCountersBytes = static_cast<size_t>(kMaxCounters) * 4;
size_t xh_bytes(int k) { return static_cast<size_t>(kExl3GemvSplitRows) * static_cast<size_t>(k) * 2; }
size_t parts_bytes(int n, int splits) {
  return splits > 1 ? static_cast<size_t>(splits) * kExl3GemvSplitRows * static_cast<size_t>(n) * 4 : 0;
}

template <int kBits, int kMT, typename OutT, int kCap = 4>
void launch_form(const uint16_t* xh, const Exl3Matrix& w, OutT* out, int rows, int n, int k, size_t out_stride,
                 int splits, float* part, unsigned* counters, cudaStream_t stream) {
  using C = Core<kBits, kMT, kCap>;
  static bool opted_in = false;  // the attribute set before this instantiation's first launch
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_gemv_kernel<kBits, kMT, OutT, kCap>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(C::kSmemBytes)));
    opted_in = true;
  }
  const dim3 grid(n / kExl3Block, splits);
  exl3_gemv_kernel<kBits, kMT, OutT, kCap><<<grid, kThreads, C::kSmemBytes, stream>>>(
      xh, w.tiles, w.svh, out, out_stride, rows, n, k, splits > 1 ? part : nullptr, counters);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <int MT>
void launch_four_groups(const uint16_t* act, size_t stride, const Exl3Matrix* w, uint16_t* out, size_t out_stride,
                        int rows, int splits, void* ws, cudaStream_t stream) {
  using C = Core<6, MT, kFourGroupStages<MT>>;
  static std::once_flag once;
  std::call_once(once, [] {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_group_gemv_kernel<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(C::kSmemBytes)));
  });
  const Exl3FourGroups q = {{w[0], w[1], w[2], w[3]}};
  auto* xh = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ws) + kCountersBytes);
  auto* part = reinterpret_cast<float*>(xh + 4 * rows * 4096);
  exl3_rotate_groups_kernel<<<dim3(rows * (4096 / (8 * kWindowK)), 4), 256, 0, stream>>>(act, stride, q, xh, rows);
  DGPP_CUDA_OK(cudaGetLastError());
  exl3_group_gemv_kernel<MT><<<dim3(8, splits, 4), kThreads, C::kSmemBytes, stream>>>(
      xh, q, out, out_stride, rows, part, static_cast<unsigned*>(ws));
  DGPP_CUDA_OK(cudaGetLastError());
}

// A full prefill tile keeps split-K partials in registers.
// There are enough rows to fill the GPU without splitting K across blocks.
template <int Bits, int MT, typename OutT>
__global__ __launch_bounds__(kThreads) void exl3_dense_prefill_kernel(
    const uint16_t* __restrict__ xh, const uint8_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh, OutT* __restrict__ out,
    size_t out_stride, int k, int wper) {
  dgpp_pdl_wait();
  using C = Core<Bits, MT, 4>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int first = blockIdx.x * C::kRows, n0 = blockIdx.y * kExl3Block;
  const size_t tile_bytes = static_cast<size_t>(k / kExl3Tile) * C::kTileBytes;
  float c[MT][2][4];
  C::template run<true>(smem, xh + static_cast<size_t>(first) * k, k, C::kRows,
                        tiles + static_cast<size_t>(n0 / kExl3Tile) * tile_bytes, tile_bytes, 0, k / kWindowK, c, wper);
  float* sC = reinterpret_cast<float*>(smem);
  C::fragments_to_smem(sC, c);
  __syncthreads();
  C::rotate_store(sC, C::kRows, svh + n0, out + static_cast<size_t>(first) * out_stride + n0, out_stride);
}

template <int Bits, int MT, typename OutT>
void launch_prefill_tiles(const uint16_t* xh, const Exl3Matrix& w, OutT* out, int rows, int n, int k,
                          size_t out_stride, int splits, cudaStream_t stream) {
  using C = Core<Bits, MT, 4>;
  static std::once_flag once;
  std::call_once(once, [] {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_dense_prefill_kernel<Bits, MT, OutT>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(C::kSmemBytes)));
  });
  const dim3 grid(rows / C::kRows, n / kExl3Block);
  const int wper = (k / kWindowK + splits - 1) / splits;
  exl3_dense_prefill_kernel<Bits, MT, OutT><<<grid, kThreads, C::kSmemBytes, stream>>>(
      xh, w.tiles, w.svh, out, out_stride, k, wper);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <int kBits, typename OutT>
void launch_bits(const uint16_t* act, size_t act_stride, const Exl3Matrix& w, OutT* out, int m, int n, int k,
                 size_t out_stride, int splits, void* ws, cudaStream_t stream) {
  unsigned* counters = static_cast<unsigned*>(ws);
  uint16_t* xh = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ws) + kCountersBytes);
  float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(ws) + kCountersBytes + xh_bytes(k));
  if (splits > 1 && n / kExl3Block > kMaxCounters)
    throw std::logic_error("exl3_gemm: a split launch wider than the counter region");  // natural_splits forbids it
  // The 128-row A tile holds two stages of a 6-bit stream in the smem
  // budget, not of an 8-bit one (the indexer's wk): 8-bit launches keep
  // 64-row groups.
  constexpr int kGroup = kBits <= 6 ? kExl3GemvSplitRows : 64;
  for (int row0 = 0; row0 < m; row0 += kGroup) {
    const int rows = std::min(kGroup, m - row0);
    const uint16_t* a = act + static_cast<size_t>(row0) * act_stride;
    OutT* o = out + static_cast<size_t>(row0) * out_stride;
    const int rwarps = rows * (k / kWindowK);
    exl3_rotate_rows_kernel<<<(rwarps + 7) / 8, 256, 0, stream>>>(a, act_stride, w.suh, xh, rows, k);
    DGPP_CUDA_OK(cudaGetLastError());
    // A shorter staging ring raises occupancy for Flash and Ergo TP4
    // attention. Keep the split boundaries and fold order unchanged.
    if constexpr (kBits == 5 || kBits == 6) {
      constexpr bool bf16 = std::is_same_v<OutT, uint16_t>;
      const bool flash = bf16 && kBits == 5 && ((k == 5120 && (n == 512 || n == 1280)) ||
                                                (k == 1280 && n == 16384) || (k == 4096 && n == 5120));
      const bool ergo = bf16 ? (k == 2048 && n == 8192) : (k == 8192 && n == 2560);
      if (rows <= 32 && (flash || ergo)) {
        if (rows <= 16)
          launch_form<kBits, 1, OutT, 3>(xh, w, o, rows, n, k, out_stride, splits, part, counters, stream);
        else
          launch_form<kBits, 2, OutT, 2>(xh, w, o, rows, n, k, out_stride, splits, part, counters, stream);
        continue;
      }
    }
    if (rows <= 16)
      launch_form<kBits, 1, OutT>(xh, w, o, rows, n, k, out_stride, splits, part, counters, stream);
    else if (rows <= 32)
      launch_form<kBits, 2, OutT>(xh, w, o, rows, n, k, out_stride, splits, part, counters, stream);
    else if (rows <= 64)
      launch_form<kBits, 4, OutT>(xh, w, o, rows, n, k, out_stride, splits, part, counters, stream);
    else if constexpr (kBits <= 6)
      launch_form<kBits, 8, OutT>(xh, w, o, rows, n, k, out_stride, splits, part, counters, stream);
  }
}

template <typename OutT>
void launch(const uint16_t* act, size_t act_stride, const Exl3Matrix& w, OutT* out, int m, int n, int k,
            size_t out_stride, cudaStream_t stream, void* ws, size_t ws_bytes) {
  if (!exl3_gemm_shape_ok(w, act, act_stride, m, n, k))
    throw std::invalid_argument("exl3_gemm: shape or alignment outside the contract (n == rows, k == cols, "
                                "multiples of 128; 16-byte aligned act / tiles; bits 2, 3, 4, 5, 6 or 8)");
  if (out_stride == 0) out_stride = static_cast<size_t>(n);
  if (out_stride < static_cast<size_t>(n)) throw std::invalid_argument("exl3_gemm: out stride");
  if (ws == nullptr || ws_bytes < exl3_gemm_ws_bytes(n, k, 1) || (reinterpret_cast<uintptr_t>(ws) & 15u) != 0)
    throw std::invalid_argument("exl3_gemm: a 16-byte aligned workspace of exl3_gemm_ws_bytes(n, k, splits) is required");
  const int splits = exl3_gemm_splits(n, k, ws, ws_bytes);
  // Reuse the space for split partials to rotate more rows at once. Leave
  // the counters and a final (possibly incomplete) group to the ordinary
  // GEMV. Keep small grids on split-K for occupancy.
  if (std::is_same_v<OutT, uint16_t> || (k == 8192 && n == 2560)) {
    if (m >= 512 && (w.bits == 5 || w.bits == 6) && n / kExl3Block <= 65535 && k <= 65536) {
      constexpr int tile = 128;
      const size_t available = (ws_bytes - kCountersBytes) / (2 * static_cast<size_t>(k));
      // Ergo TP4's workspace fits 640 QKV rows. Split the 1024-row
      // attention chunk evenly so neither half falls back to split-K.
      constexpr int batch_limit = std::is_same_v<OutT, float> ? 512 : 2048;
      const int batch = static_cast<int>(std::min<size_t>(available, batch_limit)) / tile * tile;
      auto* xh = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ws) + kCountersBytes);
      while (std::min(m, batch) >= 512) {
        const int rows = std::min(m, batch) / tile * tile;
        if (static_cast<int64_t>(rows / tile) * (n / kExl3Block) < 64) break;
        const int warps = rows * (k / kWindowK);
        exl3_rotate_rows_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(act, act_stride, w.suh, xh, rows, k);
        DGPP_CUDA_OK(cudaGetLastError());
        if (w.bits == 5)
          launch_prefill_tiles<5, 8>(xh, w, out, rows, n, k, out_stride, splits, stream);
        else
          launch_prefill_tiles<6, 8>(xh, w, out, rows, n, k, out_stride, splits, stream);
        m -= rows;
        if (m == 0) return;
        act += static_cast<size_t>(rows) * act_stride;
        out += static_cast<size_t>(rows) * out_stride;
      }
    }
  }
  switch (w.bits) {
    case 2: launch_bits<2, OutT>(act, act_stride, w, out, m, n, k, out_stride, splits, ws, stream); break;
    case 3: launch_bits<3, OutT>(act, act_stride, w, out, m, n, k, out_stride, splits, ws, stream); break;
    case 4: launch_bits<4, OutT>(act, act_stride, w, out, m, n, k, out_stride, splits, ws, stream); break;
    case 5: launch_bits<5, OutT>(act, act_stride, w, out, m, n, k, out_stride, splits, ws, stream); break;
    case 6: launch_bits<6, OutT>(act, act_stride, w, out, m, n, k, out_stride, splits, ws, stream); break;
    case 8: launch_bits<8, OutT>(act, act_stride, w, out, m, n, k, out_stride, splits, ws, stream); break;
    default: throw std::invalid_argument("exl3_gemm: bit width not compiled");
  }
}

// ---- the MoE forms ----------------------------------------------------------

// The slots' rotated inputs: for which == 0 the token rows against the
// slot's expert's gate (xh0) and up (xh1) suh; for which == 2 the slot's own
// activation row against its down suh (xh0). One warp per (position,
// 128-k block) over k_max blocks. The rows are laid out by POSITION p of
// the expert-sorted order (order[p] = the logical slot; null = identity),
// so an equal-expert run's rows are contiguous for the run forms below —
// the activation rows (which == 2) are read by position too, as the
// gate-up run form wrote them. A slot whose matrix is narrower (the shared
// expert's inter, an odd expert's slice) stops at its own width.
// The 128-block at column `base` of slot (t, j)'s row in a gathered buffer
// (kernels/moe_launch.hpp): the piece of the rank whose columns hold it.
__device__ __forceinline__ const uint16_t* gathered_block(const MoeGatheredRows& g, int t, int j, int top_k,
                                                          int base) {
  const bool routed = j < top_k;
  const int piece = routed ? g.routed_piece : g.shared_piece;
  const int heavy_from = routed ? g.routed_heavy_from : g.shared_heavy_from;
  int r = base / piece, off = base - r * piece;
  if (r >= heavy_from) {  // past the smaller pieces: the ranks that hold one block more
    const int past = base - heavy_from * piece;
    r = heavy_from + past / (piece + kWindowK);
    off = past - (r - heavy_from) * (piece + kWindowK);
  }
  const int unit = g.units ? g.units[static_cast<size_t>(r) * g.unit_stride + t] : r * g.tokens + t;
  const int stride = g.routed_stride ? g.routed_stride : g.routed_piece;
  const size_t at = routed ? static_cast<size_t>(j) * stride
                           : static_cast<size_t>(g.shared_off ? g.shared_off : top_k * stride);
  return g.base + static_cast<size_t>(unit) * g.unit_elems + at + off;
}

__global__ void exl3_moe_rotate_slots_kernel(const uint16_t* __restrict__ x, size_t x_stride,
                                             const int32_t* __restrict__ ids, const int32_t* __restrict__ order,
                                             const MoeExpertView* __restrict__ views, int slots, int top_k,
                                             int k_max, int shared_view_base, int n_shared, int which,
                                             uint16_t* __restrict__ xh0, uint16_t* __restrict__ xh1,
                                             size_t xh_stride, MoeGatheredRows g) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32;
  const int gw = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / 32) + static_cast<int>(threadIdx.x) / 32;
  const int blocks = k_max / kWindowK;
  if (gw >= slots * blocks) return;
  const int p = gw / blocks, base = (gw - p * blocks) * kWindowK;
  const int slot = order ? order[p] : p;
  if (slot < 0) return;
  bool shared = false;
  const int vb = view_base_of(ids, slot, top_k, shared_view_base, shared);
  if (shared && n_shared == 0) return;
  const int t = slot / (top_k + 1);
  const int xrow = which == 2 ? p : t;
  const MoeExpertView v0 = views[vb + which];
  if (base >= v0.exl3_cols) return;
  const uint16_t* src = g.base ? gathered_block(g, t, slot - t * (top_k + 1), top_k, base)
                               : x + static_cast<size_t>(xrow) * x_stride + base;
  exl3::rotate_in_warp(src, v0.exl3_suh + base, xh0 + static_cast<size_t>(p) * xh_stride + base, lane);
  if (which == 0 && xh1) {
    const MoeExpertView v1 = views[vb + 1];
    exl3::rotate_in_warp(src, v1.exl3_suh + base, xh1 + static_cast<size_t>(p) * xh_stride + base, lane);
  }
}

// Gate + up + SwiGLU per expert run: block (x, y) = output block x of
// POSITION y of the expert-sorted order; the run leader's block takes its
// run's L rows [y, y + L) — contiguous in xh by position — as one A tile
// of up to kMT x 16 rows, so an expert L rows share is streamed and
// decoded once (2026-10-23: eight identical streams cost the per-slot
// kernels 4.9x one stream's time, the duplicates re-read past what L2
// served; the plan's §7). The gate's and the up's 128 outputs per row
// through the core, rotated and scaled, rounded to bf16 as the other
// formats' slot kernels round their dots, then the SwiGLU op for op (the
// fp8 / fp4 kernels' form) — per row the chain of the one-row form, so
// the act rows are bitwise the per-slot kernel's; written by position.
// kRBits: the routed experts' width; kSBits: the shared expert's.
template <int kRBits, int kSBits, int kMT, int kCap = 8>
__global__ __launch_bounds__(kThreads) void exl3_moe_slot_gate_up_kernel(
    const uint16_t* __restrict__ xh_g, const uint16_t* __restrict__ xh_u, size_t xh_stride,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ order, const int32_t* __restrict__ runs,
    const MoeExpertView* __restrict__ views, int k, uint16_t* __restrict__ act, int act_stride, int slots,
    int top_k, float limit, int shared_view_base, int n_shared, int first) {
  dgpp_pdl_wait();
  using CR = exl3::ExpertCore<kRBits, kMT, kCap>;
  using CS = Core<kSBits, kMT, kCap>;
  static_assert(CR::kRows == CS::kRows, "one A tile height");
  extern __shared__ __align__(16) uint8_t smem[];
  int p, L;
  if (!run_block_rows<kMT>(runs, slots, &p, &L, kSBits == 5 ? first : 0)) return;
  const int slot = order ? order[p] : p;
  if (slot < 0) return;
  bool shared = false;
  const int vb = view_base_of(ids, slot, top_k, shared_view_base, shared);
  if (shared && n_shared == 0) return;
  const MoeExpertView vg = views[vb + 0];
  const MoeExpertView vu = views[vb + 1];
  const int n = vg.exl3_rows;
  const int n0 = static_cast<int>(blockIdx.x) * kExl3Block;
  if (n0 >= n) return;
  const int nwin = k / kWindowK;
  const uint16_t* ag = xh_g + static_cast<size_t>(p) * xh_stride;
  const uint16_t* au = xh_u + static_cast<size_t>(p) * xh_stride;
  float cg[kMT][2][4], cu[kMT][2][4];
  if (shared) {
    const size_t ntb = static_cast<size_t>(k / kExl3Tile) * CS::kTileBytes;
    CS::run(smem, ag, xh_stride, L, vg.payload + static_cast<size_t>(n0 / kExl3Tile) * ntb, ntb, 0, nwin, cg);
    CS::run(smem, au, xh_stride, L, vu.payload + static_cast<size_t>(n0 / kExl3Tile) * ntb, ntb, 0, nwin, cu);
  } else {
    CR::run_expert(smem, ag, xh_stride, L, vg, n0, k, cg);
    CR::run_expert(smem, au, xh_stride, L, vu, n0, k, cu);
  }
  // The two [kRows][128] tiles in the stages (free after run): the gate's
  // then the up's.
  float* sG = reinterpret_cast<float*>(smem);
  float* sU = sG + CR::kRows * kExl3Block;
  CR::fragments_to_smem(sG, cg);
  CR::fragments_to_smem(sU, cu);
  __syncthreads();
  {
    // One warp per (row, matrix): the rotation and scale of its 128 outputs.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = warp; i < 2 * L; i += kWarps) {
      const int r = i >> 1;
      float* s = ((i & 1) ? sU : sG) + r * kExl3Block;
      const uint16_t* svh = ((i & 1) ? vu.exl3_svh : vg.exl3_svh) + n0;
      const float4 v4 = *reinterpret_cast<const float4*>(s + 4 * lane);
      float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
      exl3::rotate_out_warp(v0, v1, v2, v3, svh, lane);
      *reinterpret_cast<float4*>(s + 4 * lane) = make_float4(v0, v1, v2, v3);
    }
  }
  __syncthreads();
  for (int i = static_cast<int>(threadIdx.x); i < L * kExl3Block; i += kThreads) {
    const int r = i / kExl3Block, c = i - r * kExl3Block;
    float gv = bf16_bits_to_float(float_to_bf16_bits(sG[r * kExl3Block + c]));
    float uv = bf16_bits_to_float(float_to_bf16_bits(sU[r * kExl3Block + c]));
    if (gv > limit) gv = limit;
    uv = fminf(fmaxf(uv, -limit), limit);
    const uint16_t tt = float_to_bf16_bits(gv * sigmoid_acc(gv));
    act[static_cast<size_t>(p + r) * act_stride + n0 + c] = float_to_bf16_bits(bf16_bits_to_float(tt) * uv);
  }
}

// The 5-bit-shared pack's TP2 down projection has nine K windows and
// 40 output blocks per expert. Keep two blocks resident on a GB10 SM
// instead of filling the SM with a single nearly full-length ring.
template <int kR, int kS, int kMT, int kCap = 8>
struct SlotDown {
  static constexpr size_t kBudget = kS == 5 && kMT == 1 ? 49 * 1024 : kSmemBudget;
  using CR = exl3::ExpertCore<kR, kMT, kCap, kBudget>;
  using CS = Core<kS, kMT, kCap, kBudget>;
};

// The down projection per expert run: block (x, y) = output block x of
// position y (the run form above; the leader's block takes its run's L
// rotated SwiGLU rows by position); the rows against the run's expert's
// w2 over the matrix's own k (the routed slice or the shared expert's),
// rotated and scaled, stored unrounded (the accumulation chain owns the
// rounding) at the LOGICAL slots' rows — out's layout is the
// accumulation's, whatever the dispatch order.
template <int kRBits, int kSBits, int kMT, int kCap = 8>
__global__ __launch_bounds__(kThreads) void exl3_moe_slot_down_kernel(
    const uint16_t* __restrict__ xh_d, size_t xh_stride, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ order, const int32_t* __restrict__ runs, const MoeExpertView* __restrict__ views,
    float* __restrict__ out, int out_stride, int slots, int top_k, int shared_view_base, int n_shared, int first) {
  dgpp_pdl_wait();
  using CR = typename SlotDown<kRBits, kSBits, kMT, kCap>::CR;
  using CS = typename SlotDown<kRBits, kSBits, kMT, kCap>::CS;
  extern __shared__ __align__(16) uint8_t smem[];
  int p, L;
  if (!run_block_rows<kMT>(runs, slots, &p, &L, kSBits == 5 ? first : 0)) return;
  const int slot = order ? order[p] : p;
  if (slot < 0) return;
  bool shared = false;
  const int vb = view_base_of(ids, slot, top_k, shared_view_base, shared);
  if (shared && n_shared == 0) return;
  const MoeExpertView v = views[vb + 2];
  const int n0 = static_cast<int>(blockIdx.x) * kExl3Block;
  if (n0 >= v.exl3_rows) return;
  const int k = v.exl3_cols;
  const int nwin = k / kWindowK;
  const uint16_t* a = xh_d + static_cast<size_t>(p) * xh_stride;
  float c[kMT][2][4];
  float* sC = reinterpret_cast<float*>(smem);
  if (shared) {
    const size_t ntb = static_cast<size_t>(k / kExl3Tile) * CS::kTileBytes;
    CS::run(smem, a, xh_stride, L, v.payload + static_cast<size_t>(n0 / kExl3Tile) * ntb, ntb, 0, nwin, c);
    CS::fragments_to_smem(sC, c);
  } else {
    CR::run_expert(smem, a, xh_stride, L, v, n0, k, c);
    CR::fragments_to_smem(sC, c);
  }
  __syncthreads();
  {
    // One warp per row: rotated, scaled, stored at the row's logical slot.
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int r = warp; r < L; r += kWarps) {
      const float4 v4 = *reinterpret_cast<const float4*>(sC + r * kExl3Block + 4 * lane);
      float v0 = v4.x, v1 = v4.y, v2 = v4.z, v3 = v4.w;
      exl3::rotate_out_warp(v0, v1, v2, v3, v.exl3_svh + n0, lane);
      const int dst = order ? order[p + r] : p + r;
      float* o = out + static_cast<size_t>(dst) * out_stride + n0 + 4 * lane;
      o[0] = v0;
      o[1] = v1;
      o[2] = v2;
      o[3] = v3;
    }
  }
}

// The grouped segments' rotated inputs: segment y's rows against the
// segment's expert's suh for matrix `which` (and, for which == 0, the up
// matrix's into xh1). The rows are in segment order in `act`, or, with
// `src_rows`, row r of that order is row src_rows[r] of `act`: the rotation
// then reads the token rows where they stand and no pass gathers them
// first. One warp per (row, 128-k block) of the segment; grid.x covers
// max_rows x blocks.
__global__ void exl3_moe_rotate_segments_kernel(const uint16_t* __restrict__ act, size_t act_stride,
                                                const MoeSegment* __restrict__ segs,
                                                const MoeExpertView* __restrict__ views, int which, int k,
                                                uint16_t* __restrict__ xh0, uint16_t* __restrict__ xh1,
                                                size_t xh_stride, const int32_t* __restrict__ src_rows,
                                                MoeGatheredRows g, int top_k) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32;
  const MoeSegment seg = segs[blockIdx.y];
  if (seg.rows <= 0) return;
  const int gw = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / 32) + static_cast<int>(threadIdx.x) / 32;
  const int blocks = k / kWindowK;
  if (gw >= seg.rows * blocks) return;
  const int i = gw / blocks, base = (gw - i * blocks) * kWindowK;
  const size_t row = static_cast<size_t>(seg.row0) + i;
  const MoeExpertView v0 = views[seg.expert * 3 + which];
  if (base >= v0.exl3_cols) return;  // the launch's k is the widest matrix's; this expert's may be narrower
  const size_t src_row = src_rows ? static_cast<size_t>(src_rows[row]) : row;
  const int g_t = static_cast<int>(src_row) / (top_k + 1);
  const uint16_t* src = g.base ? gathered_block(g, g_t, static_cast<int>(src_row) - g_t * (top_k + 1), top_k, base)
                               : act + src_row * act_stride + base;
  exl3::rotate_in_warp(src, v0.exl3_suh + base, xh0 + row * xh_stride + base, lane);
  if (which == 0 && xh1) {
    const MoeExpertView v1 = views[seg.expert * 3 + 1];
    exl3::rotate_in_warp(src, v1.exl3_suh + base, xh1 + row * xh_stride + base, lane);
  }
}

// The grouped product's core: four A tiles (64 rows a block), or eight (128
// rows) for the chunks whose segments hold that many. The wide form's
// stage holds twice the rows, so it takes a budget of its own.
constexpr size_t kGroupedWideBudget = 110 * 1024;
template <int kBits, int kMT, int kCap>
using GroupedCore = exl3::ExpertCore<kBits, kMT, kCap, (kMT > 4 ? kGroupedWideBudget : kSmemBudget)>;

// The grouped kernel: block (x, y) = output block (x % n_blocks) of 64-row
// group (x / n_blocks) of segment y — the segment's rows against its
// expert's matrix `which`, the core at up to four A tiles, the rows
// rotated and scaled into out rows [seg.row0 + 64 g, ...). Mixed launches
// select the width from the segment's expert.
template <int kBits, typename OutT, int kMT, int kCap>
__global__ __launch_bounds__(kThreads) void exl3_moe_grouped_kernel(const uint16_t* __restrict__ xh, size_t xh_stride,
                                                                    const MoeSegment* __restrict__ segs,
                                                                    const MoeExpertView* __restrict__ views, int which,
                                                                    int n_blocks, OutT* __restrict__ out,
                                                                    size_t out_stride, int k) {
  dgpp_pdl_wait();
  using C = GroupedCore<kBits, kMT, kCap>;
  extern __shared__ __align__(16) uint8_t smem[];
  const MoeSegment seg = segs[blockIdx.y];
  const int mg = static_cast<int>(blockIdx.x) / n_blocks, nb = static_cast<int>(blockIdx.x) - mg * n_blocks;
  const int row0 = mg * C::kRows;
  if (seg.rows <= 0 || row0 >= seg.rows) return;
  const int rows = seg.rows - row0 < C::kRows ? seg.rows - row0 : C::kRows;
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int n0 = nb * kExl3Block;
  if (n0 >= v.exl3_rows) return;
  // The segment's own K: the launch's k is the widest matrix's, and the
  // down projection's inter slice varies by expert (exl3_expert_block_split).
  const int kk = static_cast<int>(v.exl3_cols) < k ? static_cast<int>(v.exl3_cols) : k;
  const size_t grow = static_cast<size_t>(seg.row0) + row0;
  float c[kMT][2][4];
  C::run_expert(smem, xh + grow * xh_stride, xh_stride, rows, v, n0, kk, c);
  float* sC = reinterpret_cast<float*>(smem);
  C::fragments_to_smem(sC, c);
  __syncthreads();
  C::rotate_store(sC, rows, v.exl3_svh + n0, out + grow * out_stride + n0, out_stride);
}

// The same block with its rows stored through a map: row r of the segment
// table's numbering at row out_rows[r] of out. A kernel of its own, so a
// launch without a map runs the kernel above unchanged. The map is read
// only when the rows are stored, so it holds no register across the
// product. On the same shapes in one process this kernel takes about 1 %
// longer than the one above (4,988 against 4,900 us on the up projection
// of a 1,024-token Ergo chunk, alternating layers).
template <int kBits, typename OutT, int kMT, int kCap>
__global__ __launch_bounds__(kThreads) void exl3_moe_grouped_mapped_kernel(
    const uint16_t* __restrict__ xh, size_t xh_stride, const MoeSegment* __restrict__ segs,
    const MoeExpertView* __restrict__ views, int which, int n_blocks, OutT* __restrict__ out, size_t out_stride, int k,
    const int32_t* out_rows, int relu2) {
  dgpp_pdl_wait();
  using C = GroupedCore<kBits, kMT, kCap>;
  extern __shared__ __align__(16) uint8_t smem[];
  const int32_t* volatile late_rows = out_rows;
  const MoeSegment seg = segs[blockIdx.y];
  const int mg = static_cast<int>(blockIdx.x) / n_blocks, nb = static_cast<int>(blockIdx.x) - mg * n_blocks;
  const int row0 = mg * C::kRows;
  if (seg.rows <= 0 || row0 >= seg.rows) return;
  const int rows = seg.rows - row0 < C::kRows ? seg.rows - row0 : C::kRows;
  const MoeExpertView v = views[seg.expert * 3 + which];
  const int n0 = nb * kExl3Block;
  if (n0 >= v.exl3_rows) return;
  const int kk = static_cast<int>(v.exl3_cols) < k ? static_cast<int>(v.exl3_cols) : k;
  const size_t grow = static_cast<size_t>(seg.row0) + row0;
  float c[kMT][2][4];
  C::run_expert(smem, xh + grow * xh_stride, xh_stride, rows, v, n0, kk, c);
  float* sC = reinterpret_cast<float*>(smem);
  C::fragments_to_smem(sC, c);
  __syncthreads();
  const int32_t* const map = late_rows;
  C::rotate_store_rows(sC, rows, v.exl3_svh + n0, out + n0, out_stride, map + grow, relu2 != 0);
}

// The 5-bit shared expert has the widest tiles in the mixed pack and
// its weights are prefetched ahead of the router. Issue its run first
// while they are hot. Only permute the grid, keeping the same positions
// for the rotated rows, run leaders, padding and logical outputs.
template <int kS, int kMT>
int first_slot(int slots, int top_k, int n_shared) {
  if constexpr (kS == 5 && kMT == 1)
    if (n_shared && top_k > 0 && slots > top_k) return slots - slots / (top_k + 1);
  return 0;
}

// The slot forms' two run classes: the 16-row tile (kMT 1)
// serves every run of up to 16 rows — every block when `runs` is null —
// and the 64-row tile (kMT 4) the longer runs' groups of up to 64 rows,
// which exist only when the batch has more than 16 token rows (a routed
// expert appears at most once per row; the shared expert's run is every
// row). The 64-row launch's grid is the group list's bound (a run that
// spans more than 64 rows is several groups), so its blocks all compute.
template <int kR, int kS, int kMT, int kCap = 8>
void launch_slot_gate_up_mt(const uint16_t* xh_g, const uint16_t* xh_u, size_t xh_stride, const int32_t* ids,
                            const int32_t* order, const int32_t* runs, const MoeExpertView* views, int n_max, int k,
                            uint16_t* act, int act_stride, int slots, int top_k, float limit, int shared_view_base,
                            int n_shared, cudaStream_t stream) {
  using CR = exl3::ExpertCore<kR, kMT, kCap>;
  using CS = Core<kS, kMT, kCap>;
  constexpr size_t kSmem = CR::kSmemBytes > CS::kSmemBytes ? CR::kSmemBytes : CS::kSmemBytes;
  static_assert(kSmem >= 2 * CR::kCBytes && kSmem >= 2 * CS::kCBytes, "the gate and up tiles fit the stages");
  static bool opted_in = false;
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_moe_slot_gate_up_kernel<kR, kS, kMT, kCap>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    opted_in = true;
  }
  const dim3 grid(n_max / kExl3Block, kMT == 1 ? slots : moe_run_groups_max(slots));
  exl3_moe_slot_gate_up_kernel<kR, kS, kMT, kCap><<<grid, kThreads, kSmem, stream>>>(
      xh_g, xh_u, xh_stride, ids, order, runs, views, k, act, act_stride, slots, top_k, limit, shared_view_base,
      n_shared, first_slot<kS, kMT>(slots, top_k, n_shared));
  DGPP_CUDA_OK(cudaGetLastError());
}
template <int kR, int kS>
void launch_slot_gate_up(const uint16_t* xh_g, const uint16_t* xh_u, size_t xh_stride, const int32_t* ids,
                         const int32_t* order, const int32_t* runs, const MoeExpertView* views, int n_max, int k,
                         uint16_t* act, int act_stride, int slots, int top_k, float limit, int shared_view_base,
                         int n_shared, cudaStream_t stream) {
  launch_slot_gate_up_mt<kR, kS, 1>(xh_g, xh_u, xh_stride, ids, order, runs, views, n_max, k, act, act_stride, slots,
                                    top_k, limit, shared_view_base, n_shared, stream);
  if (runs && slots / (top_k + 1) > kMoeRunTileRows)
    launch_slot_gate_up_mt<kR, kS, 4>(xh_g, xh_u, xh_stride, ids, order, runs, views, n_max, k, act, act_stride,
                                      slots, top_k, limit, shared_view_base, n_shared, stream);
}
template <int kR, int kS, int kMT, int kCap = 8>
void launch_slot_down_mt(const uint16_t* xh_d, size_t xh_stride, const int32_t* ids, const int32_t* order,
                         const int32_t* runs, const MoeExpertView* views, int n, float* out, int out_stride,
                         int slots, int top_k, int shared_view_base, int n_shared, cudaStream_t stream) {
  using CR = typename SlotDown<kR, kS, kMT, kCap>::CR;
  using CS = typename SlotDown<kR, kS, kMT, kCap>::CS;
  constexpr size_t kSmem = CR::kSmemBytes > CS::kSmemBytes ? CR::kSmemBytes : CS::kSmemBytes;
  static bool opted_in = false;
  if (!opted_in) {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_moe_slot_down_kernel<kR, kS, kMT, kCap>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    opted_in = true;
  }
  const dim3 grid(n / kExl3Block, kMT == 1 ? slots : moe_run_groups_max(slots));
  exl3_moe_slot_down_kernel<kR, kS, kMT, kCap><<<grid, kThreads, kSmem, stream>>>(
      xh_d, xh_stride, ids, order, runs, views, out, out_stride, slots, top_k, shared_view_base, n_shared,
      first_slot<kS, kMT>(slots, top_k, n_shared));
  DGPP_CUDA_OK(cudaGetLastError());
}
template <int kR, int kS>
void launch_slot_down(const uint16_t* xh_d, size_t xh_stride, const int32_t* ids, const int32_t* order,
                      const int32_t* runs, const MoeExpertView* views, int n, float* out, int out_stride, int slots,
                      int top_k, int shared_view_base, int n_shared, cudaStream_t stream) {
  launch_slot_down_mt<kR, kS, 1>(xh_d, xh_stride, ids, order, runs, views, n, out, out_stride, slots, top_k,
                                 shared_view_base, n_shared, stream);
  if (runs && slots / (top_k + 1) > kMoeRunTileRows)
    launch_slot_down_mt<kR, kS, 4>(xh_d, xh_stride, ids, order, runs, views, n, out, out_stride, slots, top_k,
                                   shared_view_base, n_shared, stream);
}
// Avifenesh has a mixed 2..5-bit backbone and 3-bit drafts, both
// with a 5-bit shared expert. The 1017 pack uses a fixed pair per layer.
template <class F>
void dispatch_pair(int rb, int sb, F&& f) {
  if (rb == 15 && sb == 15) return f(std::integral_constant<int, 15>{}, std::integral_constant<int, 15>{});
  if (rb == 25 && sb == 25) return f(std::integral_constant<int, 25>{}, std::integral_constant<int, 25>{});
  if (rb == 35 && sb == 35) return f(std::integral_constant<int, 35>{}, std::integral_constant<int, 35>{});
  if (rb == 3 && sb == 5) return f(std::integral_constant<int, 3>{}, std::integral_constant<int, 5>{});
  if (sb == 5 && (rb == 0 || (rb >= 2 && rb <= 5)))
    return f(std::integral_constant<int, 0>{}, std::integral_constant<int, 5>{});
  if (rb == 3 && sb == 6) return f(std::integral_constant<int, 3>{}, std::integral_constant<int, 6>{});
  if (rb == 4 && sb == 6) return f(std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{});
  if (rb == 6 && sb == 6) return f(std::integral_constant<int, 6>{}, std::integral_constant<int, 6>{});
  if (rb == 3 && sb == 3) return f(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
  if (rb == 4 && sb == 4) return f(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
  if (rb == 8 && sb == 8) return f(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
  if (rb == 4 && sb == 8) return f(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
  throw std::invalid_argument("exl3 moe: the (routed, shared) width pair " + std::to_string(rb) + "/" +
                              std::to_string(sb) + " is not compiled");
}
template <int kBits, typename OutT, int kMT, int kCap = 8>
void opt_in_grouped() {
  using C = GroupedCore<kBits, kMT, kCap>;
  static std::once_flag once;
  std::call_once(once, [] {
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_moe_grouped_kernel<kBits, OutT, kMT, kCap>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(C::kSmemBytes)));
    DGPP_CUDA_OK(cudaFuncSetAttribute(exl3_moe_grouped_mapped_kernel<kBits, OutT, kMT, kCap>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(C::kSmemBytes)));
  });
}
template <int kBits, typename OutT, int kMT, int kCap = 8>
void launch_grouped(const uint16_t* xh, size_t xh_stride, const MoeSegment* segs, int n_segs, int max_rows,
                    const MoeExpertView* views, int which, OutT* out, size_t out_stride, int n, int k,
                    cudaStream_t stream, const int32_t* out_rows, bool relu2) {
  using C = GroupedCore<kBits, kMT, kCap>;
  opt_in_grouped<kBits, OutT, kMT, kCap>();
  static_assert(C::kRows == kExl3MoeGroupRows || C::kRows == kExl3MoeWideGroupRows, "the grouped product's rows a block");
  const int n_blocks = n / kExl3Block;
  const int groups = (max_rows + C::kRows - 1) / C::kRows;
  const dim3 grid(static_cast<unsigned>(n_blocks * groups), static_cast<unsigned>(n_segs));
  if (out_rows != nullptr) {
    exl3_moe_grouped_mapped_kernel<kBits, OutT, kMT, kCap><<<grid, kThreads, C::kSmemBytes, stream>>>(
        xh, xh_stride, segs, views, which, n_blocks, out, out_stride, k, out_rows, relu2 ? 1 : 0);
  } else {
    exl3_moe_grouped_kernel<kBits, OutT, kMT, kCap><<<grid, kThreads, C::kSmemBytes, stream>>>(
        xh, xh_stride, segs, views, which, n_blocks, out, out_stride, k);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}
template <typename OutT>
void launch_grouped_bits(int bits, const uint16_t* xh, size_t xh_stride, const MoeSegment* segs, int n_segs,
                         int max_rows, const MoeExpertView* views, int which, OutT* out, size_t out_stride, int n,
                         int k, cudaStream_t stream, const int32_t* out_rows = nullptr,
                         int block_rows = kExl3MoeGroupRows, bool relu2 = false) {
  if (n_segs <= 0 || max_rows <= 0) return;
  if (!xh || !segs || !views || !out || n <= 0 || k <= 0 || n % kExl3Block != 0 || k % kExl3Block != 0 ||
      (xh_stride * 2) % 16 != 0 || out_stride < static_cast<size_t>(n) ||
      (block_rows != kExl3MoeGroupRows && block_rows != kExl3MoeWideGroupRows) || (relu2 && out_rows == nullptr))
    throw std::invalid_argument("exl3_moe_grouped: shape outside the contract");
  // GLM-5.4 TP4: two stages leave room for a second 64-row block on
  // GB10. The repeated layers have 3.5-bit gate/up and 3-bit down.
  // Keep other shapes, mapped stores and wide groups on their usual core.
  if (!out_rows && block_rows == kExl3MoeGroupRows) {
    const auto short_pipe = [&]<int Bits>() {
      launch_grouped<Bits, OutT, 4, 2>(xh, xh_stride, segs, n_segs, max_rows, views, which,
                                       out, out_stride, n, k, stream, nullptr, false);
    };
    const bool down = which == 2 && n == 6144 && k == 512 && std::is_same_v<OutT, float>;
    const bool gate_up = which < 2 && n == 512 && k == 6144 && std::is_same_v<OutT, uint16_t>;
    if (gate_up || down) {
      switch (bits) {
        case 15: return short_pipe.template operator()<15>();
        case 25: return short_pipe.template operator()<25>();
        case 35: return short_pipe.template operator()<35>();
        case 3: if (down) return short_pipe.template operator()<3>();
      }
    }
  }
  if (block_rows == kExl3MoeWideGroupRows && bits <= 6) {
    switch (bits) {
      case 0: launch_grouped<0, OutT, 8>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
      case 2: launch_grouped<2, OutT, 8>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
      case 3: launch_grouped<3, OutT, 8>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
      case 4: launch_grouped<4, OutT, 8>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
      case 5: launch_grouped<5, OutT, 8>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
      case 6: launch_grouped<6, OutT, 8>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
      default: throw std::invalid_argument("exl3_moe_grouped: bit width not compiled");
    }
    return;
  }
  switch (bits) {
    case 0: launch_grouped<0, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 15: launch_grouped<15, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 25: launch_grouped<25, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 35: launch_grouped<35, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 2: launch_grouped<2, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 3: launch_grouped<3, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 4: launch_grouped<4, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 5: launch_grouped<5, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 6: launch_grouped<6, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    case 8: launch_grouped<8, OutT, 4>(xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, out_rows, relu2); break;
    default: throw std::invalid_argument("exl3_moe_grouped: bit width not compiled");
  }
}

}  // namespace

bool exl3_gemm_shape_ok(const Exl3Matrix& w, const void* act, size_t act_stride, int m, int n, int k) {
  if (m < 1 || n <= 0 || k <= 0 || w.rows != n || w.cols != k) return false;
  if (n % kExl3Block != 0 || k % kExl3Block != 0) return false;
  if (w.bits != 2 && w.bits != 3 && w.bits != 4 && w.bits != 5 && w.bits != 6 && w.bits != 8) return false;
  if (w.tiles == nullptr || w.suh == nullptr || w.svh == nullptr || act == nullptr) return false;
  if ((reinterpret_cast<uintptr_t>(w.tiles) & 15u) != 0 || (reinterpret_cast<uintptr_t>(act) & 15u) != 0) return false;
  if ((act_stride * 2) % 16 != 0) return false;
  if ((reinterpret_cast<uintptr_t>(w.suh) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w.svh) & 7u) != 0) return false;
  return true;
}

size_t exl3_gemm_ws_bytes(int n, int k, int splits) { return kCountersBytes + xh_bytes(k) + parts_bytes(n, splits); }

namespace {
int natural_splits(int n, int k) {
  const int blocks = n / kExl3Block;
  const int fill = split_target_blocks();
  if (blocks >= fill) return 1;
  const int windows = k / kWindowK;
  const int s = std::min({(fill + blocks - 1) / blocks, windows, kMaxSplit});
  return s < 2 ? 1 : s;
}
}  // namespace

int exl3_gemm_splits(int n, int k, const void* ws, size_t ws_bytes) {
  if (ws == nullptr) return 1;
  const int s = natural_splits(n, k);
  if (s < 2 || exl3_gemm_ws_bytes(n, k, s) > ws_bytes) return 1;
  return s;
}

size_t exl3_gemm_ws_bytes_for(int n, int k) { return exl3_gemm_ws_bytes(n, k, natural_splits(n, k)); }

bool launch_exl3_pair_bf16(const uint16_t* act, const Exl3Matrix& a, const Exl3Matrix& b,
                           uint16_t* y, uint16_t* z, int rows, cudaStream_t stream, void* ws, size_t bytes,
                           PositionGuard second) {
  const int n = a.rows, k = a.cols;
  if (second.positions && second.rows != rows) return false;
  if (!y || !z || !ws || (reinterpret_cast<uintptr_t>(ws) & 15u) || rows < 1 || rows > 16 ||
      a.bits != 6 || b.bits != 6 || k % 1024 || n > 4096 ||
      !exl3_gemm_shape_ok(a, act, k, rows, n, k) || !exl3_gemm_shape_ok(b, act, k, rows, n, k)) return false;
  const int splits = exl3_gemm_splits(n, k, ws, bytes);
  if (splits < 2) return false;
  using C = Core<6, 1, 4>;
  static std::once_flag once;
  std::call_once(once, [] {
    DGPP_CUDA_OK(cudaFuncSetAttribute(gemv_pair, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(C::kSmemBytes)));
  });
  const Exl3Pair p = {{a, b}, {y, z}, second};
  auto* xh = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(ws) + kCountersBytes);
  auto* part = reinterpret_cast<float*>(xh + 2 * rows * k);
  rotate_pair<<<dim3(rows * (k / 1024), 2), 256, 0, stream>>>(act, p, xh, rows, k);
  DGPP_CUDA_OK(cudaGetLastError());
  gemv_pair<<<dim3(n / 128, splits, 2), kThreads, C::kSmemBytes, stream>>>(
      xh, p, rows, n, k, part, static_cast<unsigned*>(ws));
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}

bool launch_exl3_four_groups_bf16(const uint16_t* act, size_t act_stride, const Exl3Matrix* w, uint16_t* out,
                                  int rows, size_t out_stride, cudaStream_t stream, void* ws, size_t ws_bytes) {
  constexpr int n = 1024, k = 4096;
  if (!w || !out || rows < 1 || rows > 32 || act_stride < 4 * k || out_stride < 4 * n ||
      !ws || (reinterpret_cast<uintptr_t>(ws) & 15u)) return false;
  for (int g = 0; g < 4; ++g)
    if (w[g].bits != 6 || !exl3_gemm_shape_ok(w[g], act, act_stride, rows, n, k)) return false;
  const int splits = exl3_gemm_splits(n, k, ws, ws_bytes);
  // With four groups of <= 32 rows the normal 128-row scratch covers
  // every group's rotated rows and partials without moving the counters.
  if (splits < 2) return false;
  if (rows <= 16)
    launch_four_groups<1>(act, act_stride, w, out, out_stride, rows, splits, ws, stream);
  else
    launch_four_groups<2>(act, act_stride, w, out, out_stride, rows, splits, ws, stream);
  return true;
}

void launch_exl3_gemm_bf16(const uint16_t* act, size_t act_stride, const Exl3Matrix& w, uint16_t* out, int m, int n,
                           int k, size_t out_stride, cudaStream_t stream, void* ws, size_t ws_bytes) {
  launch<uint16_t>(act, act_stride, w, out, m, n, k, out_stride, stream, ws, ws_bytes);
}
void launch_exl3_gemm_f32(const uint16_t* act, size_t act_stride, const Exl3Matrix& w, float* out, int m, int n, int k,
                          size_t out_stride, cudaStream_t stream, void* ws, size_t ws_bytes) {
  launch<float>(act, act_stride, w, out, m, n, k, out_stride, stream, ws, ws_bytes);
}

// A gathered row set's contract: the activation rows only (which == 2),
// whole 128-blocks a piece, 8-byte aligned pieces.
static bool gathered_rows_ok(const MoeGatheredRows& g, int which) {
  if (!g.base) return true;
  return which == 2 && g.routed_piece > 0 && g.shared_piece > 0 &&
         g.routed_piece % kExl3Block == 0 && g.shared_piece % kExl3Block == 0 && g.unit_elems > 0 &&
         g.unit_elems % 4 == 0 && g.routed_heavy_from > 0 && g.shared_heavy_from > 0 &&
         g.routed_stride >= 0 && g.routed_stride % 4 == 0 && g.shared_off >= 0 &&
         g.shared_off % 4 == 0 && (g.units ? g.unit_stride > 0 : g.tokens > 0);
}

void launch_exl3_moe_rotate_slots(const uint16_t* x, size_t x_stride, const int32_t* ids, const int32_t* order,
                                  const MoeExpertView* views, int slots, int top_k, int k_max, int shared_view_base,
                                  int n_shared, int which, uint16_t* xh0, uint16_t* xh1, size_t xh_stride,
                                  cudaStream_t stream, const MoeGatheredRows& gathered) {
  if (slots <= 0) return;
  if ((!x && !gathered.base) || !ids || !views || !xh0 || (which == 0 && !xh1 && n_shared) || which < 0 || which > 2 || k_max <= 0 ||
      k_max % kExl3Block != 0 || (x_stride * 2) % 8 != 0 || (xh_stride * 2) % 8 != 0 || shared_view_base < 0 ||
      !gathered_rows_ok(gathered, which))
    throw std::invalid_argument("exl3_moe_rotate_slots: arguments outside the contract");
  const int warps = slots * (k_max / kWindowK);
  exl3_moe_rotate_slots_kernel<<<(warps + 7) / 8, 256, 0, stream>>>(
      x, x_stride, ids, order, views, slots, top_k, k_max, shared_view_base, n_shared, which, xh0, xh1, xh_stride,
      gathered);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_exl3_moe_slot_gate_up_swiglu(const uint16_t* xh_g, const uint16_t* xh_u, size_t xh_stride,
                                         const int32_t* ids, const int32_t* order, const int32_t* runs,
                                         const MoeExpertView* views, int n_max, int k, int routed_bits,
                                         int shared_bits, uint16_t* act, int act_stride, int slots, int top_k,
                                         float limit, int shared_view_base, int n_shared, cudaStream_t stream) {
  if (slots <= 0) return;
  if (!xh_g || !xh_u || !ids || !views || !act || n_max <= 0 || n_max % kExl3Block != 0 || k <= 0 ||
      k % kExl3Block != 0 || (xh_stride * 2) % 16 != 0 || act_stride < n_max || shared_view_base < 0 ||
      (runs && !order) || slots > 1024)
    throw std::invalid_argument("exl3_moe_slot_gate_up_swiglu: arguments outside the contract");
  // GLM TP4 has only four output blocks per routed expert. At one or
  // two tokens four stages allow two blocks per SM. Keep the deeper
  // pipeline for the wider verification grids.
  if (routed_bits == 4 && shared_bits == 4 && !n_shared && top_k == 8 && slots <= 18 &&
      k == 6144 && n_max == 512) {
    return launch_slot_gate_up_mt<4, 4, 1, 4>(xh_g, xh_u, xh_stride, ids, order, runs, views, n_max, k, act,
                                              act_stride, slots, top_k, limit, shared_view_base, n_shared, stream);
  }
  dispatch_pair(routed_bits, shared_bits, [&](auto r, auto s) {
    constexpr int bits = decltype(r)::value;
    if constexpr (exl3_fractional(bits)) {
      if (!n_shared && top_k == 8 && slots <= 18 && k == 6144 && n_max == 512)
        return launch_slot_gate_up_mt<bits, bits, 1, 4>(xh_g, xh_u, xh_stride, ids, order, runs, views,
            n_max, k, act, act_stride, slots, top_k, limit, shared_view_base, n_shared, stream);
    }
    launch_slot_gate_up<decltype(r)::value, decltype(s)::value>(xh_g, xh_u, xh_stride, ids, order, runs, views, n_max,
                                                               k, act, act_stride, slots, top_k, limit,
                                                               shared_view_base, n_shared, stream);
  });
}

void launch_exl3_moe_slot_down(const uint16_t* xh_d, size_t xh_stride, const int32_t* ids, const int32_t* order,
                               const int32_t* runs, const MoeExpertView* views, int n, int routed_bits,
                               int shared_bits, float* out, int out_stride, int slots, int top_k,
                               int shared_view_base, int n_shared, cudaStream_t stream) {
  if (slots <= 0) return;
  if (!xh_d || !ids || !views || !out || n <= 0 || n % kExl3Block != 0 || (xh_stride * 2) % 16 != 0 ||
      out_stride < n || shared_view_base < 0 || (runs && !order) || slots > 1024)
    throw std::invalid_argument("exl3_moe_slot_down: arguments outside the contract");
  // GLM TP4 down consumes just four K windows. Two stages use 25,088
  // bytes per block and preserve the exact MMA and output rotation order.
  // With at most eight tokens, no expert needs the 64-row run class.
  if (routed_bits == 4 && shared_bits == 4 && !n_shared && top_k == 8 && slots <= 72 &&
      n == 6144 && xh_stride == 512) {
    return launch_slot_down_mt<4, 4, 1, 2>(xh_d, xh_stride, ids, order, runs, views, n, out, out_stride, slots,
                                          top_k, shared_view_base, n_shared, stream);
  }
  dispatch_pair(routed_bits, shared_bits, [&](auto r, auto s) {
    constexpr int bits = decltype(r)::value;
    if constexpr (exl3_fractional(bits) || (bits == 3 && decltype(s)::value == 3)) {
      // Xylolabs verifies up to 16 rows. Each token routes to a given
      // expert at most once, so every run still fits the single MMA tile.
      if (!n_shared && top_k == 8 && slots <= (top_k + 1) * kMoeRunTileRows &&
          n == 6144 && xh_stride == 512)
        return launch_slot_down_mt<bits, bits, 1, 2>(xh_d, xh_stride, ids, order, runs, views, n,
            out, out_stride, slots, top_k, shared_view_base, n_shared, stream);
    }
    launch_slot_down<decltype(r)::value, decltype(s)::value>(xh_d, xh_stride, ids, order, runs, views, n, out,
                                                            out_stride, slots, top_k, shared_view_base, n_shared,
                                                            stream);
  });
}

void launch_exl3_moe_rotate_segments(const uint16_t* act, size_t act_stride, const MoeSegment* segs, int n_segs,
                                     int max_rows, const MoeExpertView* views, int which, int k, uint16_t* xh0,
                                     uint16_t* xh1, size_t xh_stride, cudaStream_t stream,
                                     const int32_t* src_rows, const MoeGatheredRows& gathered, int top_k) {
  if (n_segs <= 0 || max_rows <= 0) return;
  // Rows read through a map are not rotated in place: a row may be the
  // source of several segments' rows.
  if ((!act && !gathered.base) || !segs || !views || !xh0 || which < 0 || which > 2 || k <= 0 ||
      k % kExl3Block != 0 || (act_stride * 2) % 8 != 0 || (xh_stride * 2) % 8 != 0 ||
      (src_rows && act && (act == xh0 || act == xh1)) || !gathered_rows_ok(gathered, which) ||
      (gathered.base && (!src_rows || top_k <= 0)))
    throw std::invalid_argument("exl3_moe_rotate_segments: arguments outside the contract");
  const int warps = max_rows * (k / kWindowK);
  const dim3 grid(static_cast<unsigned>((warps + 7) / 8), static_cast<unsigned>(n_segs));
  exl3_moe_rotate_segments_kernel<<<grid, 256, 0, stream>>>(act, act_stride, segs, views, which, k, xh0, xh1,
                                                            xh_stride, src_rows, gathered, top_k);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_exl3_moe_grouped_bf16(const uint16_t* xh, size_t xh_stride, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, int bits, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream, const int32_t* out_rows,
                                  int block_rows, bool relu2) {
  launch_grouped_bits<uint16_t>(bits, xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream,
                                out_rows, block_rows, relu2);
}
void exl3_preload_flash_wide_kernels() {
  // Loading new functions in a live prefill can synchronize both
  // streams. The mixed routed experts use tag 0, the shared expert 5.
  opt_in_grouped<0, uint16_t, 8>();
  opt_in_grouped<0, float, 8>();
  opt_in_grouped<5, uint16_t, 8>();
  opt_in_grouped<5, float, 8>();
}

void exl3_preload_grouped_bf16_kernels() {
  opt_in_grouped<0, uint16_t, 4>();
  opt_in_grouped<0, uint16_t, 8>();
  opt_in_grouped<2, uint16_t, 4>();
  opt_in_grouped<3, uint16_t, 4>();
  opt_in_grouped<4, uint16_t, 4>();
  opt_in_grouped<5, uint16_t, 4>();
  opt_in_grouped<6, uint16_t, 4>();
  opt_in_grouped<8, uint16_t, 4>();
  opt_in_grouped<2, uint16_t, 8>();
  opt_in_grouped<3, uint16_t, 8>();
  opt_in_grouped<4, uint16_t, 8>();
  opt_in_grouped<5, uint16_t, 8>();
  opt_in_grouped<6, uint16_t, 8>();
  // GroupedCore<8, 8, 8>::kSmemBytes exceeds GB10's 101,376 B dynamic shared-memory
  // limit (cudaErrorInvalidValue); launch_grouped_bits falls back to kMT=4 for 8-bit.
}
void launch_exl3_moe_grouped_f32(const uint16_t* xh, size_t xh_stride, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, int bits, float* out,
                                 size_t out_stride, int n, int k, cudaStream_t stream, int block_rows) {
  launch_grouped_bits<float>(bits, xh, xh_stride, segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream,
                             nullptr, block_rows);
}

}  // namespace dgpp
