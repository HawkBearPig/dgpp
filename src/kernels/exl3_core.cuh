#pragma once
// The EXL3 streaming block core (docs/deepseek_v41_flash_exl3_plan.md §3.2):
// one 128-output block of one EXL3 matrix against up to kMT x 16 rotated
// activation rows, the weight tiles and the rows staged window by window
// through a cp.async ring. The dense GEMM and the MoE forms of
// kernels/exl3_gemv.cu and kernels/exl3_moe_rows.cu are written on it.
#include <cstddef>
#include <cstdint>

#include "common/dtypes.hpp"
#include "kernels/exl3_codec.cuh"

namespace dgpp {
namespace exl3 {

constexpr int kWarps = 8;                               // a block: eight 16-wide n tiles = one 128-output block
constexpr int kThreads = kWarps * 32;
constexpr int kWindowK = kExl3Block;                    // 128 k per window: one rotation block
constexpr int kTilesPerWindow = kWindowK / kExl3Tile;   // 8
constexpr int kAStride = kWindowK + 8;                  // staged fp16 row: 272 B (16-byte aligned, ldmatrix conflict-free)
constexpr int kAChunksPerRow = kWindowK * 2 / 16;       // 16-byte cp.async chunks per staged row: 16
constexpr size_t kSmemBudget = 99 * 1024;               // the opt-in ceiling the other decode forms use

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src, bool pred) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
  const int src_size = pred ? 16 : 0;  // 0: the 16 bytes zero-filled, nothing read
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gmem_src), "r"(src_size));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

__device__ __forceinline__ void store_out(uint16_t* p, float v) { *p = float_to_bf16_bits(v); }
__device__ __forceinline__ void store_out(float* p, float v) { *p = v; }
// The squared ReLU of the stored value: what a pass over the stored bf16
// rows computes (the value rounded, then squared and rounded), in the store.
__device__ __forceinline__ float relu2_of_stored(float v) {
  const float x = bf16_bits_to_float(float_to_bf16_bits(v));
  const float u = x < 0.0f ? 0.0f : x;
  return u * u;
}

// The block core: one 128-output block of one EXL3 matrix against up to
// kRows rotated activation rows (xh, fp16, stride xh_stride), over the
// windows [win0, win1) of the k range. A stage holds one window: the A
// rows (fp16, kRows x kAStride; rows past `rows` zero-filled) then the
// eight warps' B tiles; kStages - 1 windows are in flight while one is
// consumed, both operands by cp.async (no compute on the staging path).
// The accumulators come back as mma C fragments; the epilogues below turn
// them into pre-rotation partials or rotated, scaled outputs.
template <int kBits, int kMT, int kStageCap = 8, size_t kBudget = kSmemBudget>
struct Core {
  static constexpr int kRows = kMT * 16;
  static constexpr int kTileBytes = exl3_tile_bytes(kBits);
  static constexpr int kWindowBytes = kTilesPerWindow * kTileBytes;  // one warp's B per window
  static constexpr int kBChunks = kWindowBytes / 16;                 // per warp per window
  static constexpr size_t kABytes = static_cast<size_t>(kRows) * kAStride * 2;
  static constexpr size_t kStageBytes = kABytes + static_cast<size_t>(kWarps) * kWindowBytes;
  static constexpr int kStagesRaw = static_cast<int>(kBudget / kStageBytes);
  // As many stages as the budget holds, up to kStageCap: the slot forms
  // take eight (one-row forms: 3-bit 8, 4-bit 8, 6-bit 6 — at one decode
  // row the slot kernels fill 35 of 48 SMs and ran at 72 % of the DRAM rate
  // with three windows in flight per block, 2026-10-23 trace, 95 % with
  // the deep ring), the dense GEMV four (its split grids fill the SMs and
  // its launches ran 16 % longer under the deep ring's smem). Bitwise: the
  // chain is the same at every depth.
  static constexpr int kStages = kStagesRaw > kStageCap ? kStageCap : kStagesRaw;
  static constexpr size_t kSmemBytes = static_cast<size_t>(kStages) * kStageBytes;
  // The epilogues' C tile [kRows][128] fp32 reuses the stages.
  static constexpr size_t kCBytes = static_cast<size_t>(kRows) * kExl3Block * 4;
  static_assert(kStages >= 2, "two stages at least");
  static_assert(kCBytes <= kSmemBytes, "the C tile fits");
  static_assert(kWindowBytes % 16 == 0 && kABytes % 16 == 0, "16-byte stages");

  // tiles_block: the block's first n tile's stream (n-tile-major); its
  // eight warps' streams follow at n_tile_bytes each. The A rows are the
  // rotated fp16 rows xh (a rotate kernel's: rotating them in the stage
  // was measured 2026-10-23 and cost 30-60 % of every kernel's time — the
  // rotating warp also computes, so its rotation sits on the block's
  // critical path at every window; the plan's §7 record).
  template <bool kFold = false>
  __device__ static void run(uint8_t* smem, const uint16_t* __restrict__ xh, size_t xh_stride, int rows,
                             const uint8_t* __restrict__ tiles_block, size_t n_tile_bytes, int win0, int win1,
                             float (&c)[kMT][2][4], int wper = 0) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint8_t* wtiles = tiles_block + static_cast<size_t>(warp) * n_tile_bytes;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) c[mt][j][i] = 0.f;
    // The A tiles the block's rows fill. A block of a routed expert's group
    // holds 25 rows on average of the 64 the four tiles take, and a tile
    // without rows is neither staged nor multiplied: its accumulators stay
    // zero, as the product of its zero rows was.
    // The one-tile core keeps its constant bounds: decode's slot kernels
    // ran 0.8 % slower with them read at run time.
    const int mt_used = kMT == 1 ? 1 : (rows + 15) >> 4;
    auto stage_a = [&](int s) { return reinterpret_cast<uint16_t*>(smem + static_cast<size_t>(s) * kStageBytes); };
    auto stage_b = [&](int s, int w) {
      return smem + static_cast<size_t>(s) * kStageBytes + kABytes + static_cast<size_t>(w) * kWindowBytes;
    };
    auto issue = [&](int win) {
      if (win < win1) {
        const int s = win % kStages;
        const int base = win * kWindowK;
        uint16_t* sa = stage_a(s);
        for (int i = static_cast<int>(threadIdx.x); i < mt_used * 16 * kAChunksPerRow; i += kThreads) {
          const int r = i / kAChunksPerRow, ch = i - r * kAChunksPerRow;
          const bool live = r < rows;
          const uint16_t* src = live ? xh + static_cast<size_t>(r) * xh_stride + base + ch * 8 : xh;
          cp_async_16(sa + static_cast<size_t>(r) * kAStride + ch * 8, src, live);
        }
        uint8_t* sb = stage_b(s, warp);
        const uint8_t* src = wtiles + static_cast<size_t>(win) * kWindowBytes;
        for (int ch = lane; ch < kBChunks; ch += 32) cp_async_16(sb + ch * 16, src + ch * 16, true);
      }
      cp_async_commit();
    };
#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) issue(win0 + s);
    float sum[kMT][2][4]{};
    int left = wper;
    for (int win = win0; win < win1; ++win) {
      issue(win + kStages - 1);
      cp_async_wait<kStages - 1>();
      __syncthreads();  // this window's A (every thread's chunks) and B visible
      const int s = win % kStages;
      const uint16_t* sa = stage_a(s);
      const uint8_t* wb = stage_b(s, warp);
#pragma unroll
      for (int kt = 0; kt < kTilesPerWindow; ++kt) {
        uint32_t b[4];
        exl3::lane_fragments<kBits>(reinterpret_cast<const uint32_t*>(wb + kt * kTileBytes), lane, b);
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
          if (mt >= mt_used) continue;
          uint32_t a[4];
          exl3::ldmatrix_a(a, sa + static_cast<size_t>(mt * 16) * kAStride + kt * kExl3Tile, kAStride * 2, lane);
          exl3::mma_f16(c[mt][0], a[0], a[1], a[2], a[3], b[0], b[1]);
          exl3::mma_f16(c[mt][1], a[0], a[1], a[2], a[3], b[2], b[3]);
        }
      }
      // A wide prefill grid has enough output tiles to fill the GPU.
      // Every block owns all K windows for its rows, including the
      // separate FP32 accumulator and ordered sum of each decode split.
      if constexpr (kFold) {
        if (--left == 0 || win + 1 == win1) {
#pragma unroll
          for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                sum[mt][j][i] += c[mt][j][i];
                c[mt][j][i] = 0.f;
              }
          left = wper;
        }
      }
      __syncthreads();  // the stage is free for the window issued next iteration
    }
    if constexpr (kFold) {
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) c[mt][j][i] = sum[mt][j][i];
    }
    // (win0 == win1: nothing in flight; the empty groups cost nothing.)
  }

  // The fragments as the block's [kRows][128] pre-rotation tile in shared
  // memory (the stages, free after run). Caller syncs after.
  __device__ static void fragments_to_smem(float* sC, const float (&c)[kMT][2][4]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, t = lane % 4;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = warp * kExl3Tile + j * 8 + 2 * t;
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        sC[r0 * kExl3Block + col] = c[mt][j][0];
        sC[r0 * kExl3Block + col + 1] = c[mt][j][1];
        sC[r1 * kExl3Block + col] = c[mt][j][2];
        sC[r1 * kExl3Block + col + 1] = c[mt][j][3];
      }
  }
  // The rotated, scaled output rows [0, rows) of the smem tile: one warp
  // per row, four outputs per lane at out + r * out_stride + 4 lane.
  template <typename OutT>
  __device__ static void rotate_store(const float* sC, int rows, const uint16_t* __restrict__ svh_block,
                                      OutT* __restrict__ out, size_t out_stride) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int r = warp; r < rows && r < kRows; r += kWarps) {
      const float4 v = *reinterpret_cast<const float4*>(sC + r * kExl3Block + 4 * lane);
      float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
      exl3::rotate_out_warp(v0, v1, v2, v3, svh_block, lane);
      OutT* o = out + static_cast<size_t>(r) * out_stride + 4 * lane;
      store_out(o, v0);
      store_out(o + 1, v1);
      store_out(o + 2, v2);
      store_out(o + 3, v3);
    }
  }
  // The same rows, row r of the tile at row rows_to[r] of out. relu2: the
  // stored values' squared ReLU in their place.
  template <typename OutT>
  __device__ static void rotate_store_rows(const float* sC, int rows, const uint16_t* __restrict__ svh_block,
                                           OutT* __restrict__ out, size_t out_stride,
                                           const int32_t* __restrict__ rows_to, bool relu2 = false) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int r = warp; r < rows && r < kRows; r += kWarps) {
      const float4 v = *reinterpret_cast<const float4*>(sC + r * kExl3Block + 4 * lane);
      float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
      exl3::rotate_out_warp(v0, v1, v2, v3, svh_block, lane);
      if (relu2) {
        v0 = relu2_of_stored(v0);
        v1 = relu2_of_stored(v1);
        v2 = relu2_of_stored(v2);
        v3 = relu2_of_stored(v3);
      }
      OutT* o = out + static_cast<size_t>(rows_to[r]) * out_stride + 4 * lane;
      store_out(o, v0);
      store_out(o + 1, v1);
      store_out(o + 2, v2);
      store_out(o + 3, v3);
    }
  }
};

}  // namespace exl3
}  // namespace dgpp
