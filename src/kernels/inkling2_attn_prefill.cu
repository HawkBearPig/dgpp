#include <cmath>
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/inkling2_attn.hpp"
#include "kernels/pdl.cuh"

// The query-tiled prefill attention of the Inkling 2 family: the sink
// family's tensor-core form (kernels/sink_attn_prefill.cu) with this
// family's three additions.
//
// A block owns a tile of consecutive query rows x one key/value head's query
// heads, stages each 32-token K/V tile once for all of them, and runs the
// scores and the value products on the tensor cores:
//
//   S = Q K^T   mma.m16n8k16 bf16 x bf16 -> fp32, x scale, + the row's
//               relative bias at the key's distance
//   softmax     online per query vector over the tiles, the row's sink as an
//               extra column that carries no value, the probabilities
//               rounded to bf16 for the value product
//   O += P V    mma bf16 x bf16 -> fp32
//   out = bf16(O / L * sigmoid(gate))
//
// Three query heads share a key/value head here, so a warp's 16-row mma tile
// holds five rows' three heads and leaves its last row idle: a block is 40
// query rows, 120 live vectors. The relative bias is a table per (row, head)
// over the distances [0, extent): a key inside the extent adds its entry
// after the scale. The sink is the row's own value per head. The output
// gate rides the epilogue, so a prefill row needs no combine pass.
//
// The summation order is the tensor core's, not the split-KV decode
// kernel's fixed fp32 chain: the terms are the same exact products and a
// prefill row is the decode row at accumulation tolerance, not bit for bit.
// A block whose rows span several requests loops over the runs of one
// request with the other rows inert.
//
// Memory (2026-11-28). The kernel is as fast as its operands arrive, and the
// first form asked for them badly: a 64-bit divide per staged vector for the
// key's page, values scattered into a transposed tile sixteen bits at a
// time, the tile's readers waiting on its loads, and above all the bias read
// entry by entry from the table, two bytes a lane from sixteen different
// lines an instruction. On a windowed layer every key is inside the extent,
// and those reads were half the launch (4.68 ms for 4,096 rows at a
// 1,024-token window, 2.41 without them). Now:
//
//   * a tile's keys and values arrive by cp.async into a three-stage ring,
//     the next tile in flight while this one is multiplied, one barrier a
//     tile (a stage is rewritten two tiles later: every thread is past it);
//   * values stay row-major and reach the value product transposed by
//     ldmatrix, keys reach the scores by ldmatrix as well;
//   * the bias a tile needs, 32 distances a query vector, is copied from
//     each vector's table row into the stage: whole 16-byte pieces of one or
//     two lines a vector;
//   * a lane's query fragments are the same for every tile and live in
//     registers, so the ring is all the shared memory the block holds;
//   * a tile's page is one 32-bit divide a thread.
//
// Every score, probability and sum is the first form's value: the same mma
// chain per accumulator, the same scale, bias, mask and softmax operations in
// the same order (the bench that carried the change compared 400 irregular
// walks bit for bit: several requests a launch, rows without a position,
// short contexts, windows and extents of several sizes, shuffled pages).
// Measured on the GB10, 4,096 rows at position 24,576: a 1,024-token window
// 4.68 -> 2.35 ms, the whole context 65.2 -> 40.2 ms.
namespace dgpp {
namespace ink2_prefill {

constexpr int D = kInk2HeadDim;          // 128: the query/key and value width
constexpr int kTile = kInk2AttnTile;     // 32 keys per staged tile
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kQueryVecs = kWarps * 16;  // 128 mma rows per block
constexpr int kKStride = D + 8;          // 136 bf16 = 272 B a staged row: 16-byte aligned, conflict-free ldmatrix
constexpr int kVStride = D + 8;
constexpr int kKStepsS = D / 16;         // 8 k-steps over the key width
constexpr int kNTilesS = kTile / 8;      // 4 n-tiles of 8 keys
constexpr int kNTilesO = D / 8;          // 16 n-tiles of 8 value dims
constexpr int kKStepsO = kTile / 16;     // 2 k-steps over the tile's keys
constexpr int kStages = 3;               // the ring: this tile, the next in flight, the last one's readers
constexpr int kBiasWin = 40;             // bias entries staged a vector a tile: 32 and the 8-entry alignment's slack
constexpr int kBiasChunks = kBiasWin / 8;
constexpr size_t kStageU16 = static_cast<size_t>(kTile) * kKStride + static_cast<size_t>(kTile) * kVStride +
                             static_cast<size_t>(kQueryVecs) * kBiasWin;
constexpr size_t kSmemBytes = kStages * kStageU16 * 2;

__device__ __forceinline__ void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  return static_cast<uint32_t>(float_to_bf16_bits(lo)) | (static_cast<uint32_t>(float_to_bf16_bits(hi)) << 16);
}

__device__ __forceinline__ float round_bf16(float v) { return bf16_bits_to_float(float_to_bf16_bits(v)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// 16 bytes from global memory into shared memory, the bytes past src_bytes as zeros.
__device__ __forceinline__ void cp16z(void* smem, const void* gmem, int src_bytes) {
  const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// Four 8 x 8 bf16 blocks, a lane's address one row of one block: as stored, or transposed.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem) {
  const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

// bias_vec: the bias table's rows start on 16-byte pieces (a 16-byte aligned
// table, an extent in whole eights), so a vector's entries are copied a
// piece at a time; otherwise entry by entry.
__global__ void __launch_bounds__(kThreads) attn_prefill_kernel(Ink2AttnPrefillArgs a, int bias_vec) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t* ring = smem;  // kStages x { keys [kTile][kKStride], values [kTile][kVStride], bias [kQueryVecs][kBiasWin] }
  const int hpk = a.local_heads / a.kv_heads;
  const int rows_per_warp = 16 / hpk;        // whole rows in a warp's m-tile
  const int live = rows_per_warp * hpk;      // the m-tile's live rows
  const int rows_per_block = kWarps * rows_per_warp;
  const int r0 = static_cast<int>(blockIdx.x) * rows_per_block;
  const int kvh = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, t = lane % 4;
  const int width = a.kv_heads * D;

  // The block's rows: (request, position). Rows past the batch are padding.
  __shared__ int32_t s_req[kQueryVecs];
  __shared__ int32_t s_pos[kQueryVecs];
  for (int i = tid; i < rows_per_block; i += kThreads) {
    const int r = r0 + i;
    s_req[i] = r < a.rows ? a.req_ids[r] : -1;
    s_pos[i] = r < a.rows ? static_cast<int32_t>(a.pos[r]) : -1;
  }
  __syncthreads();

  // This lane's two query vectors (mma rows g and g + 8 of the warp's
  // m-tile): mma row lv of warp w is row w * rows_per_warp + lv / hpk, head
  // lv % hpk of this key/value head. The idle rows are zero.
  const int lv0 = g, lv1 = g + 8;
  const bool live0 = lv0 < live, live1 = lv1 < live;
  const int ri0 = warp * rows_per_warp + (live0 ? lv0 / hpk : 0);
  const int ri1 = warp * rows_per_warp + (live1 ? lv1 / hpk : 0);
  const int h0 = kvh * hpk + lv0 % hpk, h1 = kvh * hpk + lv1 % hpk;
  const int qv0 = warp * 16 + lv0, qv1 = warp * 16 + lv1;
  const int p0 = live0 ? s_pos[ri0] : -1, p1 = live1 ? s_pos[ri1] : -1;
  const int lo0 = a.window > 0 ? max(p0 - a.window + 1, 0) : 0;
  const int lo1 = a.window > 0 ? max(p1 - a.window + 1, 0) : 0;
  const int64_t gr0 = r0 + ri0, gr1 = r0 + ri1;
  // The sink: a column of logit sink that carries no value.
  float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
  if (p0 >= 0) {
    m0 = bf16_bits_to_float(a.sink[gr0 * a.sink_stride + h0]);
    l0 = 1.f;
  }
  if (p1 >= 0) {
    m1 = bf16_bits_to_float(a.sink[gr1 * a.sink_stride + h1]);
    l1 = 1.f;
  }
  float o[kNTilesO][4];
#pragma unroll
  for (int j = 0; j < kNTilesO; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  // The lane's query fragments, the same for every tile.
  uint32_t qf[kKStepsS][4];
  {
    const bool has0 = live0 && gr0 < a.rows && p0 >= 0, has1 = live1 && gr1 < a.rows && p1 >= 0;
    const uint32_t* q0w =
        reinterpret_cast<const uint32_t*>(a.q + (has0 ? gr0 * a.q_stride + static_cast<int64_t>(h0) * D : 0));
    const uint32_t* q1w =
        reinterpret_cast<const uint32_t*>(a.q + (has1 ? gr1 * a.q_stride + static_cast<int64_t>(h1) * D : 0));
#pragma unroll
    for (int ks = 0; ks < kKStepsS; ++ks) {
      qf[ks][0] = has0 ? q0w[ks * 8 + t] : 0u;
      qf[ks][1] = has1 ? q1w[ks * 8 + t] : 0u;
      qf[ks][2] = has0 ? q0w[ks * 8 + t + 4] : 0u;
      qf[ks][3] = has1 ? q1w[ks * 8 + t + 4] : 0u;
    }
  }

  // The runs of one request among the block's rows (consecutive rows at
  // consecutive positions): each run's union range, tile by tile.
  int run0 = 0;
  while (run0 < rows_per_block) {
    const int32_t req = s_req[run0];
    if (req < 0 || s_pos[run0] < 0) {
      ++run0;
      continue;
    }
    int run1 = run0 + 1;
    while (run1 < rows_per_block && s_req[run1] == req && s_pos[run1] == s_pos[run1 - 1] + 1) ++run1;
    const int first = s_pos[run0], last = s_pos[run1 - 1];
    const int t_lo = a.window > 0 ? max(first - a.window + 1, 0) : 0;
    const int tiles = (last - t_lo) / kTile + 1;
    const int32_t* bt = a.block_tables + static_cast<int64_t>(req) * a.blocks_per_request;
    const bool in0 = live0 && ri0 >= run0 && ri0 < run1, in1 = live1 && ri1 >= run0 && ri1 < run1;

    // Tile i of the run into its stage: the keys and values of its tokens
    // (absent ones as zeros: their scores are masked, but the products must
    // be finite) and each of the run's query vectors' bias entries for the
    // tile's distances. A vector at position p reads distances p - key for
    // the tile's keys: the 40 entries from the eight below p - tb - 31 hold
    // them all, and only pieces inside the extent are copied or read.
    const auto issue = [&](int i) {
      const int tb = t_lo + i * kTile;
      const int n = min(kTile, last + 1 - tb);
      uint16_t* kt = ring + static_cast<size_t>(i % kStages) * kStageU16;
      uint16_t* vt = kt + kTile * kKStride;
      uint16_t* sb = vt + kTile * kVStride;
      // The tile's pages: its first, and the next when it crosses (a page
      // is at least a tile).
      const unsigned page = static_cast<unsigned>(tb) / static_cast<unsigned>(a.block_tokens);
      const int room = a.block_tokens - (tb - static_cast<int>(page) * a.block_tokens);
      const int64_t base_lo = static_cast<int64_t>(bt[page]) * a.block_tokens + (a.block_tokens - room);
      const int64_t base_hi = n > room ? static_cast<int64_t>(bt[page + 1]) * a.block_tokens - room : 0;
      for (int idx = tid; idx < kTile * (D / 8); idx += kThreads) {
        const int tt = idx / (D / 8), c8 = idx - tt * (D / 8);
        const bool in = tt < n;
        const int64_t phys = tt < room ? base_lo + tt : base_hi + tt;
        const int64_t off = in ? phys * width + kvh * D + c8 * 8 : 0;
        cp16z(kt + tt * kKStride + c8 * 8, a.k_cache + off, in ? 16 : 0);
        cp16z(vt + tt * kVStride + c8 * 8, a.v_cache + off, in ? 16 : 0);
      }
      if (first - (tb + n - 1) < a.extent) {  // some row is within the extent of some key
        for (int idx = tid; idx < kQueryVecs * kBiasChunks; idx += kThreads) {
          const int qv = idx / kBiasChunks, ch = idx - qv * kBiasChunks;
          const int w = qv / 16, lv = qv - w * 16;
          if (lv >= live) continue;
          const int ri = w * rows_per_warp + lv / hpk;
          if (ri < run0 || ri >= run1) continue;
          const int d = (max(s_pos[ri] - tb - (kTile - 1), 0) & ~7) + ch * 8;
          if (d >= a.extent) continue;
          const int h = kvh * hpk + lv % hpk;
          const uint16_t* src = a.bias + (static_cast<int64_t>(r0 + ri) * a.local_heads + h) * a.extent + d;
          if (bias_vec) {
            cp16z(sb + qv * kBiasWin + ch * 8, src, 16);
          } else {
            // In place before the tile's barrier.
            for (int e = 0; e < 8 && d + e < a.extent; ++e) sb[qv * kBiasWin + ch * 8 + e] = src[e];
          }
        }
      }
    };

    __syncthreads();  // the previous run's readers are done with the ring
    issue(0);
    commit();
    for (int i = 0; i < tiles; ++i) {
      // The next tile takes the stage tile i - 2 used: every thread passed
      // the barrier after it.
      if (i + 1 < tiles) issue(i + 1);
      commit();
      wait<1>();        // this tile landed for this thread
      __syncthreads();  // ... and for every thread
      const int tb = t_lo + i * kTile;
      const int n = min(kTile, last + 1 - tb);
      const uint16_t* kt = ring + static_cast<size_t>(i % kStages) * kStageU16;
      const uint16_t* vt = kt + kTile * kKStride;
      const uint16_t* sb = vt + kTile * kVStride;

      // S = Q K^T for the warp's 16 query vectors x the tile's 32 keys:
      // eight keys at 32 dims a load, the B fragments of two k-steps.
      float s[kNTilesS][4];
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < kKStepsS; ks += 2) {
#pragma unroll
        for (int j = 0; j < kNTilesS; ++j) {
          uint32_t b[4];
          ldmatrix_x4(b, kt + (j * 8 + (lane % 8)) * kKStride + ks * 16 + (lane / 8) * 8);
          const uint32_t b01[2] = {b[0], b[1]}, b23[2] = {b[2], b[3]};
          mma_bf16_16816(s[j], qf[ks], b01);
          mma_bf16_16816(s[j], qf[ks + 1], b23);
        }
      }
      // Scale, the relative bias, the mask (causal, window, the run,
      // padding), the row statistics. A vector's entry for distance d sits
      // at d less its window's first distance.
      const uint16_t* sb0 = sb + qv0 * kBiasWin - (max(p0 - tb - (kTile - 1), 0) & ~7);
      const uint16_t* sb1 = sb + qv1 * kBiasWin - (max(p1 - tb - (kTile - 1), 0) & ~7);
      float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int key = tb + j * 8 + 2 * t + c;
          const bool ok0 = in0 && key < tb + n && key >= lo0 && key <= p0;
          const bool ok1 = in1 && key < tb + n && key >= lo1 && key <= p1;
          float v0 = -INFINITY, v1 = -INFINITY;
          if (ok0) {
            v0 = s[j][c] * a.scale;
            if (p0 - key < a.extent) v0 += bf16_bits_to_float(sb0[p0 - key]);
          }
          if (ok1) {
            v1 = s[j][2 + c] * a.scale;
            if (p1 - key < a.extent) v1 += bf16_bits_to_float(sb1[p1 - key]);
          }
          s[j][c] = v0;
          s[j][2 + c] = v1;
          tmax0 = fmaxf(tmax0, v0);
          tmax1 = fmaxf(tmax1, v1);
        }
      }
#pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(~0u, tmax0, off));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(~0u, tmax1, off));
      }
      const float mn0 = fmaxf(m0, tmax0), mn1 = fmaxf(m1, tmax1);
      // The rescale: 1 when nothing has arrived yet (an inert row).
      const float rs0 = mn0 > -INFINITY ? expf(m0 - mn0) : 1.f;
      const float rs1 = mn1 > -INFINITY ? expf(m1 - mn1) : 1.f;
      float e0 = 0.f, e1 = 0.f;
      uint32_t pf[kKStepsO][4];
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) {
        float p[4];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          p[c] = s[j][c] > -INFINITY ? expf(s[j][c] - mn0) : 0.f;
          p[2 + c] = s[j][2 + c] > -INFINITY ? expf(s[j][2 + c] - mn1) : 0.f;
          e0 += p[c];
          e1 += p[2 + c];
        }
        // The A fragment of PV from the C fragment of S: n-tile j is k-step
        // j / 2, half j % 2 (rows g: a0 / a2, rows g + 8: a1 / a3).
        pf[j / 2][(j % 2) * 2 + 0] = pack_bf16x2(round_bf16(p[0]), round_bf16(p[1]));
        pf[j / 2][(j % 2) * 2 + 1] = pack_bf16x2(round_bf16(p[2]), round_bf16(p[3]));
      }
#pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        e0 += __shfl_xor_sync(~0u, e0, off);
        e1 += __shfl_xor_sync(~0u, e1, off);
      }
      l0 = l0 * rs0 + e0;
      l1 = l1 * rs1 + e1;
      m0 = mn0;
      m1 = mn1;
#pragma unroll
      for (int j = 0; j < kNTilesO; ++j) {
        o[j][0] *= rs0;
        o[j][1] *= rs0;
        o[j][2] *= rs1;
        o[j][3] *= rs1;
      }
      // O += P V over the tile's 32 keys (two k-steps), 16 n-tiles of dims:
      // the tile's keys at eight dims a load, transposed.
#pragma unroll
      for (int j = 0; j < kNTilesO; ++j) {
        uint32_t b[4];
        ldmatrix_x4_trans(b, vt + ((lane / 8) * 8 + (lane % 8)) * kVStride + j * 8);
#pragma unroll
        for (int ks = 0; ks < kKStepsO; ++ks) {
          const uint32_t af[4] = {pf[ks][0], pf[ks][1], pf[ks][2], pf[ks][3]};
          const uint32_t bf[2] = {b[2 * ks], b[2 * ks + 1]};
          mma_bf16_16816(o[j], af, bf);
        }
      }
    }
    wait<0>();
    run0 = run1;
  }
  // out[(row, head)][dims] through the head's gate: rows g and g + 8 of the
  // m-tile, dims 8 j + 2 t and + 1.
  if (live0 && gr0 < a.rows) {
    uint16_t* dst = a.out + (gr0 * a.local_heads + h0) * D;
    const uint16_t* gate = a.gate + gr0 * a.gate_stride + static_cast<int64_t>(h0) * D;
#pragma unroll
    for (int j = 0; j < kNTilesO; ++j) {
      const float ga = sigmoid(bf16_bits_to_float(gate[j * 8 + 2 * t]));
      const float gb = sigmoid(bf16_bits_to_float(gate[j * 8 + 2 * t + 1]));
      *reinterpret_cast<uint32_t*>(dst + j * 8 + 2 * t) =
          pack_bf16x2(l0 > 0.f ? (o[j][0] / l0) * ga : 0.f, l0 > 0.f ? (o[j][1] / l0) * gb : 0.f);
    }
  }
  if (live1 && gr1 < a.rows) {
    uint16_t* dst = a.out + (gr1 * a.local_heads + h1) * D;
    const uint16_t* gate = a.gate + gr1 * a.gate_stride + static_cast<int64_t>(h1) * D;
#pragma unroll
    for (int j = 0; j < kNTilesO; ++j) {
      const float ga = sigmoid(bf16_bits_to_float(gate[j * 8 + 2 * t]));
      const float gb = sigmoid(bf16_bits_to_float(gate[j * 8 + 2 * t + 1]));
      *reinterpret_cast<uint32_t*>(dst + j * 8 + 2 * t) =
          pack_bf16x2(l1 > 0.f ? (o[j][2] / l1) * ga : 0.f, l1 > 0.f ? (o[j][3] / l1) * gb : 0.f);
    }
  }
}

}  // namespace ink2_prefill

int ink2_attn_prefill_rows_per_block(int local_heads, int kv_heads) {
  const int hpk = local_heads / kv_heads;
  return ink2_prefill::kWarps * (16 / hpk);
}

void ink2_attn_prefill(const Ink2AttnPrefillArgs& a, cudaStream_t stream) {
  using namespace ink2_prefill;
  if (a.rows <= 0) return;
  if (!a.q || !a.bias || !a.sink || !a.gate || !a.k_cache || !a.v_cache || !a.req_ids || !a.pos || !a.block_tables || !a.out)
    throw std::invalid_argument("ink2_attn_prefill: null pointer");
  if (a.local_heads <= 0 || a.kv_heads <= 0 || a.local_heads % a.kv_heads != 0)
    throw std::invalid_argument("ink2_attn_prefill: heads");
  const int hpk = a.local_heads / a.kv_heads;
  if (hpk > 16) throw std::invalid_argument("ink2_attn_prefill: at most 16 query heads per key/value head");
  if (a.block_tokens <= 0 || a.block_tokens % kTile != 0)
    throw std::invalid_argument("ink2_attn_prefill: block_tokens must be a multiple of the 32-token tile");
  if (a.window < 0 || a.extent <= 0) throw std::invalid_argument("ink2_attn_prefill: window / extent");
  if ((a.q_stride * 2) % 16 != 0) throw std::invalid_argument("ink2_attn_prefill: q rows must be 16-byte aligned");
  if (reinterpret_cast<uintptr_t>(a.k_cache) % 16 != 0 || reinterpret_cast<uintptr_t>(a.v_cache) % 16 != 0)
    throw std::invalid_argument("ink2_attn_prefill: the key and value planes must be 16-byte aligned");
  // The kernel's own attribute, set at its first launch.
  static const bool attr_ok = [] {
    return cudaFuncSetAttribute(attn_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kSmemBytes)) == cudaSuccess;
  }();
  if (!attr_ok) throw std::runtime_error("ink2_attn_prefill: the shared-memory opt-in was refused");
  const int rpb = kWarps * (16 / hpk);
  const dim3 grid(static_cast<unsigned>((a.rows + rpb - 1) / rpb), static_cast<unsigned>(a.kv_heads));
  // A vector's bias entries by 16-byte pieces when its table row starts on one.
  const int bias_vec = (a.extent % 8 == 0 && reinterpret_cast<uintptr_t>(a.bias) % 16 == 0) ? 1 : 0;
  attn_prefill_kernel<<<grid, kThreads, kSmemBytes, stream>>>(a, bias_vec);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
