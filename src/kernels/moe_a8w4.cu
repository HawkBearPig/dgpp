// The grouped MoE GEMM with E4M3 activations and MXFP4 weights on GB10's
// block-scaled tensor cores.
//
// Why (2026-11-27): the DeepSeek-V4.1 release multiplies its routed experts
// as fp4_gemm(act_quant(x), w): FP8 activations with a power-of-two scale
// per 32 against E2M1 weights with a power-of-two scale per 32, accumulated
// in FP32. moe_grouped_mma_fp4_ldm_kernel reaches the same sums by decoding
// both operands to BF16 (HMMA m16n8k16) and runs near 27 TFLOP/s on a rank
// whatever the rows per expert. sm_121a multiplies these operand types as
// they are: mma.sync kind::mxf8f6f4.block_scale, m16n8k32, one E8M0 scale
// per A row and per B column of the k32 block. An instruction covers twice
// the k of the BF16 one, the activations move as one byte each and the
// weights need no decode, only their nibbles spread into bytes.
//
// Fragment layouts (m16n8k32, the layout mxfp8_gemm.cu and moe_w4a4.cu use):
// lane = 4q + t.
//   A (row-major 16 x 32 bytes): a0 = row q bytes [4t, 4t + 4), a1 = row
//      q + 8, a2 = row q bytes [16 + 4t, ...), a3 = row q + 8 likewise.
//   B (col-major 32 x 8): b0 = column q bytes [4t, 4t + 4), b1 = + 16 bytes.
//      An E2M1 code sits in bits 2..5 of its byte (0b00ABCD00).
//   sfa: the E8M0 scale of row q + 8 * (lane & 1); sfb: of column q.
//   C: c0, c1 = row q cols 2t, 2t + 1; c2, c3 = row q + 8.
//
// The FP8-weight form (W8, 2026-11-27): the same tile against E4M3 weight
// bytes [n, k] with power-of-two scales on a 32 x 32 grid, the release's
// fp8_gemm (its shared expert and dense projections). A weight row's stage
// is 64 code bytes, the footprint of the 32 packed bytes in their cells, so
// the ring is unchanged. The grid's scales are stored as F32 powers of two
// and the instruction takes an E8M0 byte, which is the F32's exponent field.
#include "kernels/moe_a8w4.hpp"
#include "kernels/pdl.cuh"

#include <stdexcept>

#include <cuda_bf16.h>

#include "common/cuda_check.hpp"

namespace dgpp {
namespace {

namespace a8w4 {
// Fixed per-row shared-memory strides and the FP8 scale-grid block (not tile
// geometry):
constexpr int kARow = 80;   // 64 code bytes + 16 pad: conflict-free fragment reads
constexpr int kBRow = 80;   // weight row stage: four groups of 16 codes, each 8 packed bytes
                            // at the start of a 16-byte cell (unpacking load source format)
constexpr int kW8ScaleBlock = 32;  // the FP8 weights' scale grid along the rows
// Default tile geometry (matches the measured 2026-11-27 release). The serving
// path (no tile list) is geometry-agnostic and is what the bench sweeps.
constexpr int kDefaultBM = 64, kDefaultBN = 128, kDefaultBK = 64;
constexpr int kDefaultStages = 3, kDefaultPrefetch = 8, kDefaultThreads = 256;
}  // namespace a8w4

__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src, int src_bytes) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

// Four matrices of 8 rows x 16 four-bit codes, each row a 16-byte cell whose
// first 8 bytes hold the codes packed (the low nibble the even element):
// lane 4q + t receives, per matrix, codes [4t, 4t + 4) of its row q, one a
// byte, in the byte's low four bits (measured on the GB10, 2026-11-27).
// Lane l supplies row (l & 7) of matrix l >> 3. The instruction then reads
// an E2M1 code from bits 2..5 of its byte: the caller shifts by two.
__device__ __forceinline__ void ldmatrix_fp4_x4(uint32_t (&r)[4], const void* smem_ptr) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void mma_a8w4(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
      "m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)), "r"(sfb),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
}

__device__ __forceinline__ void mma_a8w8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                         uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
      "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)), "r"(sfb),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
}

// The E8M0 byte of a power-of-two F32 scale: its exponent field (2^-127,
// the byte 0, is the F32 subnormal whose field is 0 as well).
__device__ __forceinline__ uint32_t e8m0_of_pow2(float s) { return (__float_as_uint(s) >> 23) & 0xFFu; }

__device__ __forceinline__ void store_out(uint16_t* p, float v) {
  const __nv_bfloat16 b = __float2bfloat16_rn(v);
  *p = *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ void store_out(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_pair(uint16_t* p, float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  *reinterpret_cast<__nv_bfloat162*>(p) = v;
}
__device__ __forceinline__ void store_pair(float* p, float a, float b) {
  *reinterpret_cast<float2*>(p) = make_float2(a, b);
}

// One 64 x 128 output tile per block. Eight warps as 2 (m32) x 4 (n32): a
// warp's k32 step is two ldmatrix.x4 for A, two unpacking ldmatrix.x4 for B
// and eight instructions. A three-slot cp.async ring carries the stage's
// activation bytes and the weights' packed codes; the scale bytes follow by
// plain loads.
//
// The grid, two forms (moe_a8w4.hpp). With a tile list (`tiles` set) it is
// one-dimensional: block b is n-tile b % n_tiles of tile b / n_tiles, so a
// tile's n-tiles run together (its activation rows enter L2 once and a long
// segment's 1.5 MB of weights stay there across its tiles), and the blocks
// past *tile_count exit. Without one the m-tiles of a segment (grid row y)
// go in groups of m_group: block x is, within group x / (n_tiles * m_group),
// n-tile r / m_group and the group's m-tile r % m_group, r the remainder.
// A group's rows enter L2 once and each weight slice is read once a group:
// m_group 1 is the rows outermost (a long segment whose weights stay in
// L2), m_group the segment's m-tiles the weights outermost.
//
// The dense form (segs null): one segment of dense_rows rows from row 0
// against the matrix dense_w with its scales dense_ws.
template <int BM, int BN, int BK, int kStages, int kPrefetchStages, int kThreads,
          typename OutT, bool W8>
__global__ __launch_bounds__(kThreads, 2) void moe_grouped_a8w4_kernel(
    const uint8_t* __restrict__ a_codes, size_t a_code_stride, const uint8_t* __restrict__ a_scales,
    size_t a_scale_stride, const int32_t* __restrict__ act_rows, const MoeSegment* __restrict__ segs,
    const MoeExpertView* __restrict__ views, int which, OutT* __restrict__ out, size_t out_stride, int n, int k,
    int m_group, int pairs, const MoeTile* __restrict__ tiles, const int32_t* __restrict__ tile_count, int n_tiles,
    const uint8_t* __restrict__ dense_w, const float* __restrict__ dense_ws, int dense_rows) {
  dgpp_pdl_wait();
  using namespace a8w4;
  extern __shared__ __align__(16) uint8_t smem[];
  constexpr size_t kACodes = size_t(BM) * kARow;   // 5,120 at BM=64
  constexpr size_t kBCodes = size_t(BN) * kBRow;   // 10,240 at BN=128
  constexpr size_t kAScales = size_t(BM) * 2;      // one byte per k32 block, two blocks a stage
  constexpr size_t kBScales = size_t(BN) * 2;
  constexpr size_t kSlot = kACodes + kBCodes + kAScales + kBScales;
  static_assert(kSlot % 16 == 0, "16-byte aligned slots");
  static_assert(BM * (BK / 16) == kThreads, "one 16-byte activation copy per thread");
  static_assert(BN * 2 == kThreads, "two 8-byte weight copies per thread");
  MoeSegment seg;
  int m0 = 0, n_tile = 0;
  if (tiles != nullptr) {
    const int tile = static_cast<int>(blockIdx.x) / n_tiles;
    if (tile >= *tile_count) return;  // past the list (no barrier yet)
    const MoeTile tl = tiles[tile];
    seg = segs[tl.seg];
    m0 = tl.m0;
    n_tile = static_cast<int>(blockIdx.x) % n_tiles;
  } else {
    const int span = n_tiles * m_group;
    const int group = static_cast<int>(blockIdx.x) / span, r = static_cast<int>(blockIdx.x) % span;
    n_tile = r / m_group;
    m0 = (group * m_group + r % m_group) * BM;
    if (segs != nullptr) {
      seg = segs[blockIdx.y];
    } else {
      seg.row0 = 0;
      seg.rows = dense_rows;
      seg.expert = 0;
    }
  }
  if (m0 >= seg.rows) return;  // beyond this segment's rows (no barrier yet)
  const int m_rows = min(BM, seg.rows - m0);
  MoeExpertView v;
  if (segs != nullptr) {
    v = views[seg.expert * 3 + which];
  } else {
    v.payload = dense_w;
    v.scales = dense_ws;
  }
  const int n0 = n_tile * BN;
  const size_t w_code_stride = W8 ? static_cast<size_t>(k) : static_cast<size_t>(k) / 2;
  const size_t w_scale_stride = static_cast<size_t>(k) / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int q = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const int stages = k / BK;

  // The copies of a stage, fixed per thread. A codes: row tid / 4, 16-byte
  // chunk tid % 4. B codes: weight row tid / 2, the two 16-code groups of
  // half tid % 2 (8 packed bytes each, into their cells). A scales: threads
  // below BM, their row's two bytes. B scales: threads below BN likewise.
  const int a_row = tid >> 2, a_chunk = tid & 3;
  const bool a_ok = a_row < m_rows;
  int a_src_row = 0;
  if (a_ok) {
    const int srow = seg.row0 + m0 + a_row;
    a_src_row = act_rows != nullptr ? act_rows[srow] : srow;
  }
  const uint8_t* a_src = a_codes + static_cast<size_t>(a_src_row) * a_code_stride + a_chunk * 16;
  const bool as_ok = tid < BM && tid < m_rows;
  int as_src_row = 0;
  if (as_ok) {
    const int srow = seg.row0 + m0 + tid;
    as_src_row = act_rows != nullptr ? act_rows[srow] : srow;
  }
  const uint8_t* as_src = a_scales + static_cast<size_t>(as_src_row) * a_scale_stride;
  const int b_row = tid >> 1, b_half = tid & 1;
  const bool b_ok = n0 + b_row < n;
  const uint8_t* b_line = v.payload + static_cast<size_t>(b_ok ? n0 + b_row : 0) * w_code_stride;
  const bool bs_ok = tid < BN && n0 + tid < n;
  // The weight row's scales: its own E8M0 bytes (MXFP4), or its 32-row
  // block's F32 powers of two (FP8).
  const uint8_t* bs_src = nullptr;
  const float* bs_src_f = nullptr;
  if constexpr (W8)
    bs_src_f = v.scales + static_cast<size_t>((bs_ok ? n0 + tid : 0) / kW8ScaleBlock) * w_scale_stride;
  else
    bs_src = v.fp4_scales + static_cast<size_t>(bs_ok ? n0 + tid : 0) * w_scale_stride;
  (void)bs_src;
  (void)bs_src_f;

  auto slot_ptr = [&](int slot) { return smem + static_cast<size_t>(slot) * kSlot; };

  // Absent rows arrive as zeros (src-size 0): zero codes and scale bytes.
  auto issue = [&](int s, int slot) {
    uint8_t* base = slot_ptr(slot);
    {
      const uint8_t* src = a_src + static_cast<size_t>(s) * BK;
      // The row's 128-byte line (two stages), tagged evict_last as it
      // enters L2: the segment's other n-tile blocks re-read it while the
      // weight stream passes through.
      if (a_ok && a_chunk == 0 && (s & 1) == 0) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(src));
      cp_async16(base + a_row * kARow + a_chunk * 16, a_ok ? src : a_codes, a_ok ? 16 : 0);
    }
    if constexpr (W8) {
      // 64 code bytes of the weight row: this thread's half, two 16-byte copies.
      const uint8_t* src = b_line + static_cast<size_t>(s) * BK + b_half * 32;
      uint8_t* dst = base + kACodes + b_row * kBRow + b_half * 32;
      cp_async16(dst, b_ok ? src : v.payload, b_ok ? 16 : 0);
      cp_async16(dst + 16, b_ok ? src + 16 : v.payload, b_ok ? 16 : 0);
      // A stage reads 64 bytes of each weight row, rows k bytes apart: the
      // 128-byte line four stages on into L2 whole, ahead of the ring.
      if (b_half == 0 && b_ok && (s & 1) == 0) {
        const int ns = s + kPrefetchStages;
        if (ns < stages) {
          const uint8_t* line = b_line + static_cast<size_t>(ns) * BK;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
        }
      }
    } else {
      const uint8_t* src = b_line + static_cast<size_t>(s) * (BK / 2) + b_half * 16;
      uint8_t* dst = base + kACodes + b_row * kBRow + b_half * 32;
      cp_async8(dst, b_ok ? src : v.payload, b_ok ? 8 : 0);
      cp_async8(dst + 16, b_ok ? src + 8 : v.payload, b_ok ? 8 : 0);
      // A stage reads 32 bytes of each weight row, rows k / 2 bytes apart:
      // pull the row's next 128-byte line into L2 whole, ahead of the ring.
      if (b_half == 0 && b_ok && (s % kPrefetchStages) == 0) {
        const int ns = s + kPrefetchStages;
        if (ns < stages) {
          const uint8_t* line = b_line + static_cast<size_t>(ns) * (BK / 2);
          asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
        }
      }
    }
    if (tid < BM) {
      uint32_t w = 0;
      if (as_ok) w = static_cast<uint32_t>(as_src[2 * s]) | (static_cast<uint32_t>(as_src[2 * s + 1]) << 8);
      *reinterpret_cast<uint16_t*>(base + kACodes + kBCodes + tid * 2) = static_cast<uint16_t>(w);
    }
    if (tid < BN) {
      uint32_t w = 0;
      if (bs_ok) {
        if constexpr (W8)
          w = e8m0_of_pow2(bs_src_f[2 * s]) | (e8m0_of_pow2(bs_src_f[2 * s + 1]) << 8);
        else
          w = static_cast<uint32_t>(bs_src[2 * s]) | (static_cast<uint32_t>(bs_src[2 * s + 1]) << 8);
      }
      *reinterpret_cast<uint16_t*>(base + kACodes + kBCodes + kAScales + tid * 2) = static_cast<uint16_t>(w);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  // Prologue: stages 0 .. kStages - 2 in flight.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < stages) issue(s, s);
    cp_commit();
  }
  // ldmatrix.x4 lane addressing: lane l feeds row (l & 7) of matrix l >> 3.
  const int lm = lane >> 3, lr = lane & 7;
  for (int s = 0; s < stages; ++s) {
    cp_wait<kStages - 2>();  // stage s landed for this thread
    __syncthreads();         // ... for every thread, and everyone is past stage s - 1's multiply
    if (s + kStages - 1 < stages) issue(s + kStages - 1, (s + kStages - 1) % kStages);
    cp_commit();
    const uint8_t* base = slot_ptr(s % kStages);
    const uint8_t* ab = base;
    const uint8_t* bb = base + kACodes;
    const uint16_t* asw = reinterpret_cast<const uint16_t*>(base + kACodes + kBCodes);
    const uint16_t* bsw = reinterpret_cast<const uint16_t*>(base + kACodes + kBCodes + kAScales);
    uint32_t sa2[2], sb2[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) sa2[i] = asw[wm * 32 + i * 16 + q + ((lane & 1) << 3)];
#pragma unroll
    for (int j = 0; j < 4; ++j) sb2[j] = bsw[wn * 32 + j * 8 + q];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {  // two k32 blocks a stage
      uint32_t af[2][4], sfa[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        // matrices: rows + 0 / + 8 (lm & 1) x bytes + 0 / + 16 (lm >> 1) -> a0, a1, a2, a3.
        const int row = wm * 32 + i * 16 + (lm & 1) * 8 + lr;
        ldmatrix_x4(af[i], ab + row * kARow + kh * 32 + (lm >> 1) * 16);
        sfa[i] = (sa2[i] >> (8 * kh)) & 0xFFu;
      }
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        // matrices: n8 tiles 2 jp / 2 jp + 1 (lm >> 1) x the block's two
        // 16-code groups (lm & 1) -> b0, b1 of each tile.
        // E4M3 weight bytes load as they lie: a matrix is a weight row's 16
        // bytes of the block's first or second half (the same offsets).
        uint32_t bf[4];
        const int col = wn * 32 + (jp * 2 + (lm >> 1)) * 8 + lr;
        if constexpr (W8)
          ldmatrix_x4(bf, bb + col * kBRow + (kh * 2 + (lm & 1)) * 16);
        else
          ldmatrix_fp4_x4(bf, bb + col * kBRow + (kh * 2 + (lm & 1)) * 16);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int j = jp * 2 + h;
          const uint32_t sfb = (sb2[j] >> (8 * kh)) & 0xFFu;
          if constexpr (W8) {
#pragma unroll
            for (int i = 0; i < 2; ++i) mma_a8w8(acc[i][j], af[i], bf[2 * h], bf[2 * h + 1], sfa[i], sfb);
          } else {
            const uint32_t b0 = bf[2 * h] << 2, b1 = bf[2 * h + 1] << 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) mma_a8w4(acc[i][j], af[i], b0, b1, sfa[i], sfb);
          }
        }
      }
    }
  }
  cp_wait<0>();

  // Epilogue: the warp's 32 x 32 slice.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int mm = wm * 32 + i * 16 + q + h * 8;
      if (mm >= m_rows) continue;
      OutT* orow = out + static_cast<size_t>(seg.row0 + m0 + mm) * out_stride;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = n0 + wn * 32 + j * 8 + 2 * t;
        if (pairs != 0 && col + 1 < n) {
          store_pair(orow + col, acc[i][j][2 * h], acc[i][j][2 * h + 1]);
        } else {
          if (col < n) store_out(orow + col, acc[i][j][2 * h]);
          if (col + 1 < n) store_out(orow + col + 1, acc[i][j][2 * h + 1]);
        }
      }
    }
  }
}

// m_group: the segment grid's raster (0: the weights outermost). dense_w set:
// the dense form, max_rows its rows, with segs and views null.
template <int BM, int BN, int BK, int kStages, int kPrefetchStages, int kThreads,
          typename OutT, bool W8>
void launch_a8w4(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                 const int32_t* act_rows, const MoeSegment* segs, int n_segs, int max_rows,
                 const MoeExpertView* views, int which, OutT* out, size_t out_stride, int n, int k,
                 cudaStream_t stream, const MoeTile* tiles, const int32_t* tile_count, int tile_cap,
                 int m_group = 0, const uint8_t* dense_w = nullptr, const float* dense_ws = nullptr) {
  if (n_segs <= 0 || n <= 0) return;
  const bool dense = dense_w != nullptr;
  if (!codes || !scales || !out || (dense ? dense_ws == nullptr || segs != nullptr : !segs || !views))
    throw std::invalid_argument("moe a8w4: null pointer");
  if (dense && reinterpret_cast<uintptr_t>(dense_w) % 16 != 0)
    throw std::invalid_argument("moe a8w4: the dense weight rows must be 16-byte aligned");
  if (!moe_grouped_a8w4_supported(k)) throw std::invalid_argument("moe a8w4: k must be a multiple of 64");
  if (reinterpret_cast<uintptr_t>(codes) % 16 != 0 || code_stride % 16 != 0 || code_stride < static_cast<size_t>(k))
    throw std::invalid_argument("moe a8w4: activation code rows must be 16-byte aligned and hold k bytes");
  if (scale_stride < static_cast<size_t>(k) / 32) throw std::invalid_argument("moe a8w4: activation scale rows");
  if (tiles != nullptr ? (tile_count == nullptr || tile_cap <= 0) : max_rows <= 0)
    throw std::invalid_argument("moe a8w4: a tile list with its count and capacity, or max_rows");
  // The dynamic shared memory opt-in at this instantiation's first launch.
  static const bool opted = [] {
    constexpr size_t kSlot = size_t(BM) * a8w4::kARow + size_t(BN) * a8w4::kBRow +
                             size_t(BM) * 2 + size_t(BN) * 2;
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        moe_grouped_a8w4_kernel<BM, BN, BK, kStages, kPrefetchStages, kThreads, OutT, W8>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kStages * kSlot)));
    return true;
  }();
  (void)opted;
  const int m_tiles = tiles != nullptr ? 1 : (max_rows + BM - 1) / BM;
  const unsigned n_tiles = static_cast<unsigned>((n + BN - 1) / BN);
  // The segment grid in whole groups of m-tiles (the blocks past a segment's rows exit).
  const int group = (m_group <= 0 || m_group > m_tiles) ? m_tiles : m_group;
  const int m_slots = (m_tiles + group - 1) / group * group;
  const size_t grid_x = static_cast<size_t>(n_tiles) * static_cast<size_t>(tiles != nullptr ? tile_cap : m_slots);
  if (grid_x > 0x7fffffffu) throw std::invalid_argument("moe a8w4: grid too large");
  // Column pairs as one store when the rows allow it.
  const int pairs = (out_stride % 2 == 0 && reinterpret_cast<uintptr_t>(out) % (2 * sizeof(OutT)) == 0) ? 1 : 0;
  constexpr size_t kSlot = size_t(BM) * a8w4::kARow + size_t(BN) * a8w4::kBRow +
                           size_t(BM) * 2 + size_t(BN) * 2;
  const dim3 grid(static_cast<unsigned>(grid_x), tiles != nullptr ? 1u : static_cast<unsigned>(n_segs), 1u);
  moe_grouped_a8w4_kernel<BM, BN, BK, kStages, kPrefetchStages, kThreads, OutT, W8>
      <<<grid, kThreads, kStages * kSlot, stream>>>(
          codes, code_stride, scales, scale_stride, act_rows, segs, views, which, out, out_stride, n, k, group, pairs,
          tiles, tile_count, static_cast<int>(n_tiles), dense_w, dense_ws, dense ? max_rows : 0);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace

void launch_moe_grouped_a8w4_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                  size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                  const int32_t* tile_count, int tile_cap) {
  launch_a8w4<a8w4::kDefaultBM, a8w4::kDefaultBN, a8w4::kDefaultBK, a8w4::kDefaultStages, a8w4::kDefaultPrefetch,
              a8w4::kDefaultThreads, uint16_t, false>(
      codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which, out, out_stride, n, k,
      stream, tiles, tile_count, tile_cap, /*m_group=*/0, nullptr, nullptr);
}

void launch_moe_grouped_a8w4_f32(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                 size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, float* out, size_t out_stride,
                                 int n, int k, cudaStream_t stream, const MoeTile* tiles, const int32_t* tile_count,
                                 int tile_cap) {
  launch_a8w4<a8w4::kDefaultBM, a8w4::kDefaultBN, a8w4::kDefaultBK, a8w4::kDefaultStages, a8w4::kDefaultPrefetch,
              a8w4::kDefaultThreads, float, false>(
      codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which, out, out_stride, n, k,
      stream, tiles, tile_count, tile_cap, /*m_group=*/0, nullptr, nullptr);
}

void launch_moe_grouped_a8w8_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                  size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                  const int32_t* tile_count, int tile_cap) {
  launch_a8w4<a8w4::kDefaultBM, a8w4::kDefaultBN, a8w4::kDefaultBK, a8w4::kDefaultStages, a8w4::kDefaultPrefetch,
              a8w4::kDefaultThreads, uint16_t, true>(
      codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which, out, out_stride, n, k,
      stream, tiles, tile_count, tile_cap, /*m_group=*/1, nullptr, nullptr);
}

void launch_moe_grouped_a8w8_f32(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                 size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, float* out, size_t out_stride,
                                 int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                 const int32_t* tile_count, int tile_cap) {
  launch_a8w4<a8w4::kDefaultBM, a8w4::kDefaultBN, a8w4::kDefaultBK, a8w4::kDefaultStages, a8w4::kDefaultPrefetch,
              a8w4::kDefaultThreads, float, true>(
      codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which, out, out_stride, n, k,
      stream, tiles, tile_count, tile_cap, /*m_group=*/1, nullptr, nullptr);
}

void launch_dense_a8w8_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                            const uint8_t* w, const float* w_scales, uint16_t* out, size_t out_stride, int m, int n,
                            int k, cudaStream_t stream, int m_group) {
  if (m <= 0) return;
  launch_a8w4<a8w4::kDefaultBM, a8w4::kDefaultBN, a8w4::kDefaultBK, a8w4::kDefaultStages, a8w4::kDefaultPrefetch,
              a8w4::kDefaultThreads, uint16_t, true>(
      codes, code_stride, scales, scale_stride, nullptr, nullptr, 1, m, nullptr, 0, out, out_stride, n, k, stream,
      nullptr, nullptr, 0, m_group, w, w_scales);
}

// Geometry-sweep entry point (a8w8, uint16_t output, FP8 weights, m_group=1).
// Geometry is passed at runtime; the switch dispatches to the matching
// compile-time kernel instantiation. Supported (BM,BN,BK,kStages,kPrefetch):
// (64,128,64,3,4) default, (128,128,32,3,4), (32,128,128,3,4),
// (64,128,64,4,4), (64,128,64,3,8), (128,128,32,4,4),
// (32,128,128,4,4), (256,128,16,3,4). BM*BK must equal kThreads*16 (4096)
// and BN*2 == kThreads (256 -> BN=128).
// Helper: forwards all runtime args to a compile-time tile instantiation.
template <int BM, int BN, int BK, int kStages, int kPrefetchStages>
void launch_geo_impl(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                     size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs,
                     int n_segs, int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                     size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                     const int32_t* tile_count, int tile_cap) {
  launch_a8w4<BM, BN, BK, kStages, kPrefetchStages, 256, uint16_t, true>(
      codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which,
      out, out_stride, n, k, stream, nullptr, nullptr, 0, /*m_group=*/1, nullptr, nullptr);
}

void launch_moe_grouped_a8w8_bf16_geo(int BM, int BN, int BK, int kStages, int kPrefetchStages,
                                      const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                      size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs,
                                      int n_segs, int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                      size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                      const int32_t* tile_count, int tile_cap) {
  if (BM == 64 && BN == 128 && BK == 64 && kStages == 3 && kPrefetchStages == 4)
    launch_geo_impl<64, 128, 64, 3, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                       views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 64 && BN == 128 && BK == 64 && kStages == 4 && kPrefetchStages == 4)
    launch_geo_impl<64, 128, 64, 4, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                       views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 64 && BN == 128 && BK == 64 && kStages == 5 && kPrefetchStages == 4)
    launch_geo_impl<64, 128, 64, 5, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                       views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 64 && BN == 128 && BK == 64 && kStages == 3 && kPrefetchStages == 8)
    launch_geo_impl<64, 128, 64, 3, 8>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                       views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 64 && BN == 128 && BK == 64 && kStages == 4 && kPrefetchStages == 8)
    launch_geo_impl<64, 128, 64, 4, 8>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                       views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 64 && BN == 128 && BK == 64 && kStages == 5 && kPrefetchStages == 8)
    launch_geo_impl<64, 128, 64, 5, 8>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                       views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 128 && BN == 128 && BK == 32 && kStages == 3 && kPrefetchStages == 4)
    launch_geo_impl<128, 128, 32, 3, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                        views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 32 && BN == 128 && BK == 128 && kStages == 3 && kPrefetchStages == 4)
    launch_geo_impl<32, 128, 128, 3, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                        views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 128 && BN == 128 && BK == 32 && kStages == 4 && kPrefetchStages == 4)
    launch_geo_impl<128, 128, 32, 4, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                        views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 32 && BN == 128 && BK == 128 && kStages == 4 && kPrefetchStages == 4)
    launch_geo_impl<32, 128, 128, 4, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                        views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else if (BM == 256 && BN == 128 && BK == 16 && kStages == 3 && kPrefetchStages == 4)
    launch_geo_impl<256, 128, 16, 3, 4>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows,
                                        views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  else
    throw std::invalid_argument("moe a8w8 geo: unsupported tile geometry");
}
}  // namespace dgpp
