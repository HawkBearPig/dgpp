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
// both use the same fragment layout. The scales are F32 powers of two
// and the instruction takes an E8M0 byte, which is the F32's exponent field.
#include "kernels/moe_a8w4.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/moe_latent.cuh"
#include "kernels/pdl.cuh"
#include "kernels/mxfp8_scale.cuh"

#include <stdexcept>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/cuda_check.hpp"

namespace dgpp {
namespace {

namespace a8w4 {
constexpr int BN = 128, BK = 64;  // a stage: 64 activation bytes and 32 packed weight bytes a row
constexpr int kThreads = 256;
constexpr int kARow = 80;  // 64 code bytes + 16 pad: conflict-free fragment reads
// A weight row's stage: four groups of 16 codes, each group's 8 packed bytes
// at the start of a 16-byte cell (the unpacking load's source format), + 16 pad.
constexpr int kBRow = 80;
constexpr size_t kBCodes = size_t(BN) * kBRow;  // 10,240
// The regular ring has one 16-bit scale pair per row. For the two
// routed Flash projections, move scales with the codes via cp.async.
// A copy requires a full word in shared memory. Four stages hide more
// latency on the long K loop. The short loop benefits from two CTAs/SM.
template <int K, bool W8, int BM, bool SwiGLU = false, bool Deep = false>
struct Ring {
  static constexpr bool async_scales = W8 || K != 0;
  // A dense 128-row tile reuses each weight fragment across four M
  // fragments per warp. Three stages leave room for the double A tile.
  // In the fused gate/up projection three stages leave room for two
  // resident thread blocks. Their async copies also cover the A reads.
  static_assert(!Deep || (BM == kMoeA8w4LatentRows && K >= 6 * BK));
  static constexpr int stages = Deep ? 6 : (BM == 128 || SwiGLU ? 3 : (W8 || K == 5120 ? 4 : 3));
  static constexpr size_t a_codes = size_t(BM) * kARow;
  using Scale = std::conditional_t<async_scales, uint32_t, uint16_t>;
  static constexpr size_t a_scales = size_t(BM) * sizeof(Scale);
  // In the FP8 form all 32 columns of a warp share a pair of scales.
  static constexpr size_t b_scales = W8 ? (BN / 32) * 2 * sizeof(float) : size_t(BN) * sizeof(Scale);
  static constexpr size_t slot = a_codes + kBCodes + a_scales + b_scales;
  static constexpr size_t bytes = stages * slot;
  static_assert(slot % 16 == 0);
};
// With up to 32 tokens and ten routes each, six stages (80,640 bytes)
// cover more weight latency. Larger grids benefit from a second resident
// block per SM. Check the host's tile bound so the choice is graph-safe.
constexpr int kDeepLatentTiles = 32 * 10;
constexpr int kPrefetchStages = 4;  // a weight row's next 128-byte line: four stages of packed codes
constexpr int kW8ScaleBlock = 32;   // the FP8 weights' scale grid along the rows
static_assert(BN * 2 == kThreads, "two 8-byte weight copies per thread");
static_assert(kMoeA8w4TileRows == 64);
}  // namespace a8w4

// Copy the aligned word containing an E8M0 pair. A final pair in
// the low half can end at the allocation boundary, so only read its
// two bytes. An invalid row receives zeros just like its code row.
__device__ __forceinline__ void cp_scale_pair(void* dst, const uint8_t* pair, bool valid, bool tail) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const uintptr_t word = reinterpret_cast<uintptr_t>(pair) & ~uintptr_t{3};
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
               ::"r"(d), "l"(word), "r"(valid ? (tail ? 2 : 4) : 0));
}

template <bool Cache>
__device__ __forceinline__ void cp_async16(void* dst, const void* src, int src_bytes) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  if constexpr (Cache)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(src_bytes));
  else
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

struct FlashCombine {
  const uint16_t* down;
  const int32_t* slot_row;
};

// A block covers 64 x 128 outputs or 128 x 128 on large dense grids.
// Its eight warps form a 2 x 4 array. Each warp multiplies two or four
// m16 fragments by the same four n8 fragments. A cp.async ring carries
// both operands, with scale pairs on the specialized tiles.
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
template <typename OutT, bool W8, int K, int BM, bool Tiled, bool SwiGLU = false, bool Relu2 = false,
          bool Deep = false, bool Combine = false>
__global__
__launch_bounds__(a8w4::kThreads, (W8 || K == 5120 ? 1 : 2)) void moe_grouped_a8w4_kernel(
    const uint8_t* __restrict__ a_codes, size_t a_code_stride, const uint8_t* __restrict__ a_scales,
    size_t a_scale_stride, const int32_t* __restrict__ act_rows,
    const MoeSegment* __restrict__ segs, const MoeExpertView* __restrict__ views, int which,
    OutT* __restrict__ out, size_t out_stride, int n, int k, int m_group, int pairs,
    const MoeTile* __restrict__ tiles, const int32_t* __restrict__ tile_count, int n_tiles,
    const uint8_t* __restrict__ dense_w, const float* __restrict__ dense_ws, int dense_rows,
    uint8_t* __restrict__ act, uint8_t* __restrict__ act_scales, const float* __restrict__ weights,
    float limit, FlashCombine combine = {}) {
  dgpp_pdl_wait();
  using namespace a8w4;
  using Layout = Ring<K, W8, BM, SwiGLU, Deep>;
  using Scale = typename Layout::Scale;
  static_assert(BM == kMoeA8w4TileRows || (W8 && BM == 128) || (Tiled && BM == 32));
  // For SwiGLU the 128 columns are 64 gate and 64 up. Each warp
  // keeps both 32-column halves of one scale block in registers.
  static_assert(!SwiGLU || (Tiled && !W8 && K == 5120 && BM == 64));
  constexpr int cols = SwiGLU ? 64 : BN;
  constexpr int WM = BM / (SwiGLU ? 4 : 2), kFragments = WM / 16;
  constexpr int fragments = SwiGLU ? 8 : 4;
  constexpr size_t kACodes = Layout::a_codes;
  constexpr int kStages = Layout::stages;
  constexpr int kUnroll = Layout::async_scales ? kStages : 1;
  constexpr size_t kAScales = Layout::a_scales;
  extern __shared__ __align__(16) uint8_t smem[];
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
    v = views[seg.expert * 3 + (SwiGLU ? threadIdx.x / 128 : which)];
  } else {
    v.payload = dense_w;
    v.scales = dense_ws;
  }
  const int n0 = n_tile * cols;
  const size_t w_code_stride = W8 ? static_cast<size_t>(k) : static_cast<size_t>(k) / 2;
  const size_t w_scale_stride = static_cast<size_t>(k) / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int q = lane >> 2, t = lane & 3;
  const int wm = warp / (cols / 32), wn = warp % (cols / 32);
  const int stages = k / BK;

  // One 16-byte A chunk per thread for 64 rows, two adjacent chunks
  // for 128. B codes: weight row tid / 2, the two 16-code groups of
  // half tid % 2 (8 packed bytes each, into their cells). A scales: threads
  // below BM, their row's two bytes. B scales: threads below BN likewise.
  // A 32-row expert tile only needs the first 128 threads to stage A.
  constexpr int kRowThreads = BM == 32 ? 4 : kThreads / BM;
  const int a_row = tid / kRowThreads, a_chunk = (tid % kRowThreads) * (4 / kRowThreads);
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
  const bool b_ok = SwiGLU || n0 + b_row < n;
  const uint8_t* b_line = v.payload + static_cast<size_t>(b_ok ? n0 + b_row % cols : 0) * w_code_stride;
  const bool bs_ok = tid < BN && n0 + tid < n;
  const uint8_t* bs_src = nullptr;
  if constexpr (!W8)
    bs_src = v.fp4_scales + static_cast<size_t>(bs_ok ? n0 + tid : 0) * w_scale_stride;

  auto slot_ptr = [&](int slot) { return smem + static_cast<size_t>(slot) * Layout::slot; };

  // Absent rows arrive as zeros (src-size 0): zero codes and scale bytes.
  auto issue = [&](int s, int slot) {
    uint8_t* base = slot_ptr(slot);
    if (a_row < BM) {
      const uint8_t* src = a_src + static_cast<size_t>(s) * BK;
      // The row's 128-byte line (two stages), tagged evict_last as it
      // enters L2: the segment's other n-tile blocks re-read it while the
      // weight stream passes through.
      if (!W8 && !SwiGLU && a_ok && a_chunk == 0 && (s & 1) == 0)
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(src));
      uint8_t* dst = base + a_row * kARow + a_chunk * 16;
      // The fused gate and up read scattered token rows. Bypass L1
      // for those codes so their two weight streams can use it.
      cp_async16<W8 || (Tiled && !SwiGLU)>(dst, a_ok ? src : a_codes, a_ok ? 16 : 0);
      if constexpr (BM == 128) cp_async16<true>(dst + 16, a_ok ? src + 16 : a_codes, a_ok ? 16 : 0);
    }
    if constexpr (W8) {
      // 64 code bytes of the weight row: this thread's half, two 16-byte copies.
      const uint8_t* src = b_line + static_cast<size_t>(s) * BK + b_half * 32;
      uint8_t* dst = base + kACodes + b_row * kBRow + b_half * 32;
      cp_async16<true>(dst, b_ok ? src : v.payload, b_ok ? 16 : 0);
      cp_async16<true>(dst + 16, b_ok ? src + 16 : v.payload, b_ok ? 16 : 0);
      // Cache these contiguous copies in L1 as well as L2. Explicit
      // prefetches compete with the copies on the FP8 path.
    } else if constexpr (Tiled) {
      // A 16-row strip consists of consecutive 512-byte stages. Each
      // warp reads one such stage. The shared layout is unchanged.
      static_assert(K > 0 && K % BK == 0);
      const int strip = n0 + (b_row % cols) / 16 * 16;
      const int off = strip * (K / 2) + (s * 16 + b_row % 16) * 32 + b_half * 16;
      const uint8_t* src = v.payload + (b_ok ? off : 0);
      uint8_t* dst = base + kACodes + b_row * kBRow + b_half * 32;
      cp_async8(dst, src, b_ok ? 8 : 0);
      cp_async8(dst + 16, src + 8, b_ok ? 8 : 0);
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
    if constexpr (W8) {
      if (tid < BM) {
        uint8_t* dst = base + kACodes + kBCodes + tid * 4;
        // The aligned word containing the final pair must stay inside
        // the allocation even when k / 32 is two modulo four.
        if ((reinterpret_cast<uintptr_t>(as_src) & 3) == 0) {
          cp_scale_pair(dst, as_src + 2 * s, as_ok, s + 1 == stages && !(s & 1));
        } else {
          const unsigned value = as_ok ? as_src[2 * s] | (unsigned(as_src[2 * s + 1]) << 8) : 0;
          *reinterpret_cast<uint32_t*>(dst) = value << (16 * (s & 1));
        }
      }
      // Copy each scale pair once per 32-column block. A word per
      // thread also handles pairs on a four-byte boundary.
      if (tid < 2 * (BN / kW8ScaleBlock)) {
        const int row = n0 + (tid / 2) * kW8ScaleBlock;
        const bool valid = row < n;
        const float* src = v.scales + (valid ? (row / kW8ScaleBlock) * w_scale_stride : 0) + 2 * s + tid % 2;
        const unsigned dst = __cvta_generic_to_shared(base + kACodes + kBCodes + kAScales + tid * sizeof(float));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 4 : 0));
      }
    } else if constexpr (Layout::async_scales) {
      // Activation scales start on a word boundary. Weight rows have
      // 160 or 18 scale bytes. At K=576 odd rows begin in the high half.
      const bool tail = K == 576 && s == K / BK - 1;
      if (tid < BM) cp_scale_pair(base + kACodes + kBCodes + tid * 4, as_src + 2 * s, as_ok, tail);
      if constexpr (Tiled) {
        // The same rotation puts the two scale bytes for each row
        // beside the next row's. Copy and consume the entire word.
        // On the long fused loop let the next two warps fetch weight
        // scales while the first two fetch activation scales.
        const int pair = tid - (SwiGLU ? BM : 0);
        if (static_cast<unsigned>(pair) < BN / 2) {
          const int strip = n0 + (pair % (cols / 2)) / 8 * 16;
          const bool ok = strip < n;
          const int off = strip * (K / 32) + 32 * s + 4 * (pair % 8);
          cp_scale_pair(base + kACodes + kBCodes + kAScales + pair * 4,
                        (SwiGLU ? views[seg.expert * 3 + pair / 32].fp4_scales : v.fp4_scales) +
                            (ok ? off : 0),
                        ok, false);
        }
      } else if (tid < BN) {
        uint8_t* dst = base + kACodes + kBCodes + kAScales + tid * 4;
        if ((reinterpret_cast<uintptr_t>(v.fp4_scales) & 3) == 0) {
          cp_scale_pair(dst, bs_src + 2 * s, bs_ok, tail && !(tid & 1));
        } else {
          // The view API also accepts byte-aligned scale tables.
          const unsigned value = bs_ok ? bs_src[2 * s] | (unsigned(bs_src[2 * s + 1]) << 8) : 0;
          const int high = (s ^ (K == 576 ? tid : 0)) & 1;
          *reinterpret_cast<uint32_t*>(dst) = value << (16 * high);
        }
      }
    } else {
      if (tid < BM) {
        uint32_t w = 0;
        if (as_ok) w = static_cast<uint32_t>(as_src[2 * s]) | (static_cast<uint32_t>(as_src[2 * s + 1]) << 8);
        *reinterpret_cast<uint16_t*>(base + kACodes + kBCodes + tid * 2) = static_cast<uint16_t>(w);
      }
      if (tid < BN) {
        uint32_t w = 0;
        if (bs_ok) w = static_cast<uint32_t>(bs_src[2 * s]) | (static_cast<uint32_t>(bs_src[2 * s + 1]) << 8);
        *reinterpret_cast<uint16_t*>(base + kACodes + kBCodes + kAScales + tid * 2) = static_cast<uint16_t>(w);
      }
    }
  };

  // Segments are in expert order and stable within an expert. Sorting
  // the six row numbers therefore gives the same order as ranking IDs,
  // even for ties. Share each permutation across all 128 columns.
  __shared__ int ordered[BM][6];
  if constexpr (Combine) {
    static_assert(W8 && K == 576 && BM == 64 && !SwiGLU && !Relu2 && std::is_same_v<OutT, uint16_t>);
    if (tid < m_rows) {
      int idx[6];
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        int key = combine.slot_row[(m0 + tid) * 6 + i];
#pragma unroll
        for (int j = 0; j < i; ++j) {
          const int prev = idx[j];
          idx[j] = min(key, prev);
          key = max(key, prev);
        }
        idx[i] = key;
      }
#pragma unroll
      for (int i = 0; i < 6; ++i) ordered[tid][i] = idx[i];
    }
  }
  float acc[kFragments][fragments][4];
#pragma unroll
  for (int i = 0; i < kFragments; ++i)
#pragma unroll
    for (int j = 0; j < fragments; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

  // Prologue: stages 0 .. kStages - 2 in flight.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < stages) issue(s, s);
    cp_commit();
  }
  // ldmatrix.x4 lane addressing: lane l feeds row (l & 7) of matrix l >> 3.
  const int lm = lane >> 3, lr = lane & 7;
#pragma unroll kUnroll
  for (int s = 0; s < stages; ++s) {
    cp_wait<kStages - 2>();  // stage s landed for this thread
    __syncthreads();         // ... for every thread, and everyone is past stage s - 1's multiply
    if (s + kStages - 1 < stages) issue(s + kStages - 1, (s + kStages - 1) % kStages);
    cp_commit();
    const uint8_t* base = slot_ptr(s % kStages);
    const uint8_t* ab = base;
    const uint8_t* bb = base + kACodes;
    const Scale* asw = reinterpret_cast<const Scale*>(base + kACodes + kBCodes);
    const uint8_t* bs = base + kACodes + kBCodes + kAScales;
    const int a_shift = Layout::async_scales ? 16 * (s & 1) : 0;
    uint32_t sa2[kFragments], sb2[fragments];
#pragma unroll
    for (int i = 0; i < kFragments; ++i) sa2[i] = asw[wm * WM + i * 16 + q + ((lane & 1) << 3)] >> a_shift;
    if constexpr (W8) {
      const auto* pair = reinterpret_cast<const float*>(bs) + wn * 2;
      const uint32_t exponent = e8m0_of_pow2(pair[0]) | (e8m0_of_pow2(pair[1]) << 8);
#pragma unroll
      for (int j = 0; j < fragments; ++j) sb2[j] = exponent;
    } else if constexpr (Tiled) {
#pragma unroll
      for (int j = 0; j < fragments; ++j)
        sb2[j] = reinterpret_cast<const uint16_t*>(bs)[wn * 32 + (j % 4) * 8 + (j / 4) * 64 + q];
    } else {
      const auto* bsw = reinterpret_cast<const Scale*>(bs);
      const int b_shift = Layout::async_scales ? 16 * ((s ^ (K == 576 ? q : 0)) & 1) : 0;
#pragma unroll
      for (int j = 0; j < fragments; ++j) sb2[j] = bsw[wn * 32 + (j % 4) * 8 + (j / 4) * 64 + q] >> b_shift;
    }
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {  // two k32 blocks a stage
      uint32_t af[kFragments][4], sfa[kFragments];
#pragma unroll
      for (int i = 0; i < kFragments; ++i) {
        // matrices: rows + 0 / + 8 (lm & 1) x bytes + 0 / + 16 (lm >> 1) -> a0, a1, a2, a3.
        const int row = wm * WM + i * 16 + (lm & 1) * 8 + lr;
        ldmatrix_x4(af[i], ab + row * kARow + kh * 32 + (lm >> 1) * 16);
        sfa[i] = (sa2[i] >> (8 * kh)) & 0xFFu;
      }
#pragma unroll
      for (int jp = 0; jp < fragments / 2; ++jp) {
        // matrices: n8 tiles 2 jp / 2 jp + 1 (lm >> 1) x the block's two
        // 16-code groups (lm & 1) -> b0, b1 of each tile.
        // E4M3 weight bytes load as they lie: a matrix is a weight row's 16
        // bytes of the block's first or second half (the same offsets).
        uint32_t bf[4];
        const int col = wn * 32 + ((jp % 2) * 2 + (lm >> 1)) * 8 + (jp / 2) * 64 + lr;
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
            for (int i = 0; i < kFragments; ++i) mma_a8w8(acc[i][j], af[i], bf[2 * h], bf[2 * h + 1], sfa[i], sfb);
          } else {
            const uint32_t b0 = bf[2 * h] << 2, b1 = bf[2 * h + 1] << 2;
#pragma unroll
            for (int i = 0; i < kFragments; ++i) mma_a8w4(acc[i][j], af[i], b0, b1, sfa[i], sfb);
          }
        }
      }
    }
  }
  cp_wait<0>();

  constexpr bool kFlashDown = Tiled && !W8 && K == 576 && BM == 64 && !SwiGLU && !Relu2 &&
                              std::is_same_v<OutT, uint16_t>;
  if constexpr (Combine || kFlashDown) {
    // The Flash down projection has 5120 columns, so every tile is full
    // width. Exchange rounded pairs through the retired operand ring to
    // write eight adjacent columns per thread on both expert paths.
    __syncthreads();
    constexpr int pitch = BN + 8;
    static_assert(BM * pitch * sizeof(uint16_t) <= Layout::bytes);
    auto* shared = reinterpret_cast<uint16_t*>(smem);
#pragma unroll
    for (int i = 0; i < kFragments; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = wm * WM + i * 16 + q + h * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          store_pair(shared + m * pitch + wn * 32 + j * 8 + 2 * t, acc[i][j][2 * h], acc[i][j][2 * h + 1]);
      }
    }
    __syncthreads();
    struct alignas(16) Vec { uint16_t data[8]; };
#pragma unroll
    for (int i = 0; i < BM / 16; ++i) {
      const int m = tid / 16 + i * 16, col = (tid % 16) * 8;
      if (m >= m_rows) continue;
      Vec result = *reinterpret_cast<const Vec*>(shared + m * pitch + col);
      if constexpr (Combine) {
        Vec routed[6];
#pragma unroll
        for (int j = 0; j < 6; ++j)
          routed[j] = *reinterpret_cast<const Vec*>(combine.down + size_t(ordered[m][j]) * 5120 + n0 + col);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float sum = 0.f;
#pragma unroll
          for (int j = 0; j < 6; ++j) sum = __fadd_rn(sum, bf16_bits_to_float(routed[j].data[e]));
          result.data[e] = float_to_bf16_bits(__fadd_rn(sum, bf16_bits_to_float(result.data[e])));
        }
        *reinterpret_cast<Vec*>(out + size_t(m0 + m) * 5120 + n0 + col) = result;
      } else {
        auto* dst = out + size_t(seg.row0 + m0 + m) * out_stride + n0 + col;
        if ((reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
          *reinterpret_cast<Vec*>(dst) = result;
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) dst[e] = result.data[e];
        }
      }
    }
  } else if constexpr (SwiGLU || Relu2) {
    // Four lanes own 32 values. Keep both BF16 rounding points from
    // the unfused projection and activation before the group maximum.
    static_assert(!Relu2 || (Tiled && !W8 && (BM == kMoeA8w4LatentRows || BM == 64) && !SwiGLU));
    const int col = n0 + wn * 32;
#pragma unroll
    for (int h = 0; h < 2 * kFragments; ++h) {
      const int mm = wm * WM + q + h * 8;
      if (mm >= m_rows) continue;
      const int row = seg.row0 + m0 + mm;
      float values[8], amax = 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int idx = (h % 2) * 2 + e % 2;
        const float v = bf16_bits_to_float(float_to_bf16_bits(acc[h / 2][e / 2][idx]));
        float result;
        if constexpr (Relu2) {
          const float y = 16.f * tanhf(fmaxf(v, 0.f) / 16.f);
          result = y * y;
        } else {
          const float g = fminf(limit, v);
          const float u = bf16_bits_to_float(float_to_bf16_bits(acc[h / 2][4 + e / 2][idx]));
          const float silu = __fmul_rn(g, 1.f / (1.f + expf(-g)));
          result = __fmul_rn(weights[row], __fmul_rn(silu, fminf(fmaxf(u, -limit), limit)));
        }
        values[e] = bf16_bits_to_float(float_to_bf16_bits(result));
        amax = fmaxf(amax, fabsf(values[e]));
      }
      const unsigned mask = 0xfu << (4 * q);
      amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 4));
      amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 4));
      if constexpr (Relu2) {
        const int exponent = mxfp8_exponent(amax);
        if (!t) act_scales[row * (n / 32) + col / 32] = uint8_t(exponent + 127);
        const float inv = __uint_as_float(unsigned(127 - exponent) << 23);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 pair = make_float2(values[2 * j] * inv, values[2 * j + 1] * inv);
          *reinterpret_cast<uint16_t*>(act + row * n + col + j * 8 + t * 2) =
              __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        }
      } else {
        const uint8_t sb = latent_fp8_block_scale_byte(amax);
        if (t == 0) act_scales[row * 20 + col / 32] = sb;
        const float inverse = e8m0_byte_to_float(254 - sb);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          *reinterpret_cast<uint16_t*>(act + row * 576 + col + j * 8 + t * 2) =
              encode_e4m3_pair(values + 2 * j, inverse);
        }
      }
    }
  } else {
    // Epilogue: the warp's WM x 32 slice.
#pragma unroll
    for (int i = 0; i < kFragments; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int mm = wm * WM + i * 16 + q + h * 8;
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
}

// m_group: the segment grid's raster (0: the weights outermost). dense_w set:
// the dense form, max_rows its rows, with segs and views null.
template <typename OutT, bool W8, int K = 0, int BM = kMoeA8w4TileRows, bool Tiled = false,
          bool Deep = false>
void launch_a8w4(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                 const int32_t* act_rows, const MoeSegment* segs, int n_segs, int max_rows,
                 const MoeExpertView* views, int which, OutT* out, size_t out_stride, int n, int k,
                 cudaStream_t stream, const MoeTile* tiles, const int32_t* tile_count, int tile_cap,
                 int m_group = 0, const uint8_t* dense_w = nullptr, const float* dense_ws = nullptr) {
  using namespace a8w4;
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
    DGPP_CUDA_OK(cudaFuncSetAttribute(
        moe_grouped_a8w4_kernel<OutT, W8, K, BM, Tiled, false, false, Deep>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(Ring<K, W8, BM, false, Deep>::bytes)));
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
  const dim3 grid(static_cast<unsigned>(grid_x), tiles != nullptr ? 1u : static_cast<unsigned>(n_segs), 1u);
  moe_grouped_a8w4_kernel<OutT, W8, K, BM, Tiled, false, false, Deep>
      <<<grid, kThreads, Ring<K, W8, BM, false, Deep>::bytes, stream>>>(
          codes, code_stride, scales, scale_stride, act_rows, segs, views, which, out, out_stride,
          n, k, group, pairs, tiles, tile_count, static_cast<int>(n_tiles), dense_w, dense_ws,
          dense ? max_rows : 0, nullptr, nullptr, nullptr, 0.f);
  DGPP_CUDA_OK(cudaGetLastError());
}
template <class OutT>
void launch_tiled(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                  const int32_t* act_rows, const MoeSegment* segs, int n_segs, int max_rows,
                  const MoeExpertView* views, int which, OutT* out, size_t out_stride, int n, int k,
                  cudaStream_t stream, const MoeTile* tiles, const int32_t* tile_count, int tile_cap,
                  int latent_rows = kMoeA8w4LatentRows) {
  if ((reinterpret_cast<uintptr_t>(scales) & 3) != 0 || scale_stride % 4)
    throw std::invalid_argument("moe a8w4: tiled activation scales must be word aligned");
  auto launch = [&]<int K, int Rows = kMoeA8w4TileRows, bool Deep = false>() {
    launch_a8w4<OutT, false, K, Rows, true, Deep>(codes, code_stride, scales, scale_stride, act_rows,
        segs, n_segs, max_rows, views, which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  };
  if (k == 5120 && n == 576) return launch.template operator()<5120>();
  if (k == 576 && n == 5120) return launch.template operator()<576>();
  if constexpr (std::is_same_v<OutT, uint16_t>) {
    dispatch_latent_expert(k, n, [&]<int Latent, int>() {
      launch.template operator()<Latent, kMoeA8w4LatentRows>();
    });
  } else {
    if (latent_rows != kMoeA8w4LatentRows && latent_rows != kMoeA8w4TileRows)
      throw std::invalid_argument("invalid latent expert tile height");
    dispatch_latent_expert(n, k, [&]<int, int Inner>() {
      if (latent_rows == kMoeA8w4TileRows) return launch.template operator()<Inner, kMoeA8w4TileRows>();
      if (tiles && tile_cap <= a8w4::kDeepLatentTiles)
        return launch.template operator()<Inner, kMoeA8w4LatentRows, true>();
      launch.template operator()<Inner, kMoeA8w4LatentRows>();
    });
  }
}

}  // namespace

void launch_moe_grouped_a8w4_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                  size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                  const int32_t* tile_count, int tile_cap, bool tiled_weights) {
  if (tiled_weights)
    return launch_tiled(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which,
                        out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
  auto launch = [&]<int K>() {
    launch_a8w4<uint16_t, false, K>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs,
                                   max_rows, views, which, out, out_stride, n, k, stream, tiles,
                                   tile_count, tile_cap);
  };
  if (tiles && (reinterpret_cast<uintptr_t>(scales) & 3) == 0 && scale_stride % 4 == 0) {
    if (k == 5120 && n == 576) return launch.template operator()<5120>();
    if (k == 576 && n == 5120) return launch.template operator()<576>();
  }
  launch.template operator()<0>();
}

void launch_moe_grouped_a8w4_f32(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                 size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, float* out, size_t out_stride,
                                 int n, int k, cudaStream_t stream, const MoeTile* tiles, const int32_t* tile_count,
                                 int tile_cap, bool tiled_weights, int latent_rows) {
  if (tiled_weights)
    return launch_tiled(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which,
                        out, out_stride, n, k, stream, tiles, tile_count, tile_cap, latent_rows);
  launch_a8w4<float, false>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which,
                            out, out_stride, n, k, stream, tiles, tile_count, tile_cap);
}

void launch_moe_grouped_a8w8_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                  size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                  int max_rows, const MoeExpertView* views, int which, uint16_t* out,
                                  size_t out_stride, int n, int k, cudaStream_t stream, const MoeTile* tiles,
                                  const int32_t* tile_count, int tile_cap) {
  launch_a8w4<uint16_t, true>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views,
                              which, out, out_stride, n, k, stream, tiles, tile_count, tile_cap, /*m_group=*/1);
}

void launch_moe_grouped_a8w8_f32(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                                 size_t scale_stride, const int32_t* act_rows, const MoeSegment* segs, int n_segs,
                                 int max_rows, const MoeExpertView* views, int which, float* out, size_t out_stride,
                                 int n, int k, cudaStream_t stream, const MoeTile* tiles, const int32_t* tile_count,
                                 int tile_cap) {
  launch_a8w4<float, true>(codes, code_stride, scales, scale_stride, act_rows, segs, n_segs, max_rows, views, which,
                           out, out_stride, n, k, stream, tiles, tile_count, tile_cap, /*m_group=*/1);
}

void launch_dense_a8w8_bf16(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                            const uint8_t* w, const float* w_scales, uint16_t* out, size_t out_stride, int m, int n,
                            int k, cudaStream_t stream, int m_group) {
  if (m <= 0) return;
  // Use the larger tile once there are at least two waves of complete
  // blocks on GB10. Small grids and short K favor the 64-row version.
  if (k >= 1024 && static_cast<int64_t>(m / 128) * (n / 128) >= 96)
    return launch_a8w4<uint16_t, true, 0, 128>(codes, code_stride, scales, scale_stride, nullptr,
                                               nullptr, 1, m, nullptr, 0, out, out_stride, n, k,
                                               stream, nullptr, nullptr, 0, m_group, w, w_scales);
  launch_a8w4<uint16_t, true>(codes, code_stride, scales, scale_stride, nullptr, nullptr, 1, m,
                              nullptr, 0, out, out_stride, n, k, stream, nullptr, nullptr, 0,
                              m_group, w, w_scales);
}

void launch_flash_moe_finish(const uint8_t* codes, const uint8_t* scales, const uint8_t* w, const float* w_scales,
                             const uint16_t* down, const int32_t* slot_row, uint16_t* out, int rows,
                             cudaStream_t stream) {
  if (rows <= 0) return;
  if (!codes || !scales || !w || !w_scales || !down || !slot_row || !out ||
      (reinterpret_cast<uintptr_t>(codes) | reinterpret_cast<uintptr_t>(w) |
       reinterpret_cast<uintptr_t>(down) | reinterpret_cast<uintptr_t>(out)) % 16)
    throw std::invalid_argument("invalid Flash shared expert projection");
  constexpr int bytes = a8w4::Ring<576, true, 64>::bytes;
  constexpr auto kernel = moe_grouped_a8w4_kernel<uint16_t, true, 576, 64, false, false, false, false, true>;
  static const bool opted = [] {
    DGPP_CUDA_OK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    return true;
  }();
  (void)opted;
  constexpr int tiles = 5120 / a8w4::BN;
  kernel<<<((rows + 63) / 64) * tiles, a8w4::kThreads, bytes, stream>>>(
      codes, 576, scales, 20, nullptr, nullptr, nullptr, 0, out, 5120, 5120, 576, 1, 1, nullptr, nullptr,
      tiles, w, w_scales, rows, nullptr, nullptr, nullptr, 0.f, FlashCombine{down, slot_row});
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_nemochonk_moe_relu2(const uint8_t* codes, const uint8_t* scales, const int32_t* rows,
                                const MoeSegment* segs, const MoeExpertView* views, const MoeTile* tiles,
                                const int32_t* tile_count, int tile_cap, uint8_t* act, uint8_t* act_scales,
                                cudaStream_t stream, int latent, int inner, int latent_rows) {
  if (!codes || !scales || !segs || !views || !tiles || !tile_count || tile_cap <= 0 || !act || !act_scales)
    throw std::invalid_argument("invalid NemoChonk ReLU2 projection");
  if (latent_rows != kMoeA8w4LatentRows && latent_rows != kMoeA8w4TileRows)
    throw std::invalid_argument("invalid latent expert tile height");
  const auto launch = [&]<int K, bool Deep, int Rows = kMoeA8w4LatentRows>() {
    constexpr int bytes = a8w4::Ring<K, false, Rows, false, Deep>::bytes;
    const int columns = inner / a8w4::BN;
    static const bool opted = [] {
      DGPP_CUDA_OK(cudaFuncSetAttribute(
          moe_grouped_a8w4_kernel<uint16_t, false, K, Rows, true, false, true, Deep>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      return true;
    }();
    (void)opted;
    moe_grouped_a8w4_kernel<uint16_t, false, K, Rows, true, false, true, Deep>
        <<<tile_cap * columns, a8w4::kThreads, bytes, stream>>>(
            codes, K, scales, K / 32, rows, segs, views, 0, nullptr, 0, inner, K, 0,
            0, tiles, tile_count, columns, nullptr, nullptr, 0, act, act_scales, nullptr, 0.f);
  };
  dispatch_latent_expert(latent, inner, [&]<int Latent, int Inner>() {
    static_assert(Inner % a8w4::BN == 0);
    if (latent_rows == kMoeA8w4TileRows) launch.template operator()<Latent, false, kMoeA8w4TileRows>();
    else if (tile_cap <= a8w4::kDeepLatentTiles) launch.template operator()<Latent, true>();
    else launch.template operator()<Latent, false>();
  });
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_flash_moe_swiglu(const uint8_t* codes, size_t code_stride, const uint8_t* scales,
                             size_t scale_stride, const int32_t* rows, const MoeSegment* segs,
                             const MoeExpertView* views, const MoeTile* tiles,
                             const int32_t* tile_count, int tile_cap, uint8_t* act,
                             uint8_t* act_scales, const float* weights, float limit,
                             cudaStream_t stream) {
  if (!codes || !scales || !segs || !views || !tiles || !tile_count || tile_cap <= 0 || !act ||
      !act_scales || !weights || !(limit > 0.f) || code_stride < 5120 || scale_stride < 160)
    throw std::invalid_argument("invalid Flash SwiGLU projection");
  constexpr int bytes = a8w4::Ring<5120, false, 64, true>::bytes;
  static const bool opted = [] {
    DGPP_CUDA_OK(
        cudaFuncSetAttribute(moe_grouped_a8w4_kernel<uint16_t, false, 5120, 64, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    return true;
  }();
  (void)opted;
  moe_grouped_a8w4_kernel<uint16_t, false, 5120, 64, true, true>
      <<<tile_cap * 9, a8w4::kThreads, bytes, stream>>>(
          codes, code_stride, scales, scale_stride, rows, segs, views, 0, nullptr, 0, 576, 5120, 0,
          0, tiles, tile_count, 9, nullptr, nullptr, 0, act, act_scales, weights, limit);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
