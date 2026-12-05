#include <cmath>
#include "kernels/pdl.cuh"
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/sink_attn.hpp"
#include "kernels/sink_attn_tc.cuh"

// The query-tiled prefill attention (2026-09-22, docs/mimo_v26_flash_plan.md
// §7.2; a template over the qk width since 2026-10-22, docs/flint_plan.md
// D3). The split-KV kernel runs one block per (query row, kv head) over
// the row's whole visible range: every K/V tile is staged — and under the
// fp8 cache dequantized — once per QUERY ROW, and the scores and the PV
// products run on scalar fp32 FMAs: an O(T²) re-read plus O(T²) scalar
// work that the 32K prefill shows. Here a block owns a TILE of kQueryRows
// consecutive rows x the kv head's hpk query heads (128 query vectors: 8
// rows x 16 heads on a MiMo global layer, 16 x 8 on its sliding-window
// layers and on Flint's), stages each 32-token K/V tile once for all of
// them, and runs the arithmetic on the tensor cores. The query vectors
// per block set the kernel's arithmetic intensity on the K/V bytes
// (every vector does 512 FLOP per 512-byte key/value pair: the intensity
// in FLOP per byte IS the vector count): at 64 the tiles streamed from
// DRAM capped Flint's 32K prefill near 15 TF (2026-10-22, the campaign's
// first leg: 0.43 ms per token at 32K, the 14 full-attention layers'
// tiles past the L2); 128 doubles the bound at the same per-warp code
// (eight warps, each still its own 16-vector m-tile).
//
//
//   S = Q K^T   mma.m16n8k16 bf16 x bf16 -> fp32 (the bf16 queries and
//               cached keys, exact products, fp32 accumulation), x scale
//   softmax     online per query row over the tiles: fp32 max, expf, the
//               probabilities rounded to bf16 for the PV product (the
//               decode kernel's rounding), the denominator unrounded
//   O += P V    mma bf16 x bf16 -> fp32
//   out = bf16(O / L)
//
// The summation ORDER differs from the split-KV kernel's fixed fp32 FMA
// chain (the tensor core's), so a prefill row is no longer bitwise the
// decode kernel's row; the terms are the same exact products, the
// tolerance is the fp32 accumulation's, and the kernel test pins it at a
// bf16 ulp. The per-row masks carry the causal bound and the window; the
// sink enters each head's initial (m, l) as in the decode kernel; a
// block whose rows span several requests (the group prefill's span
// boundaries) loops over the runs of one request, the other rows inert
// (every key masked: their statistics and accumulators do not move).
//
// Warp w of the eight owns query vectors [16 w, 16 w + 16) (mma rows): on
// a MiMo global layer one row's 16 heads, on an 8-heads-per-kv layer two
// rows' eight heads each. Fragments: the C layout puts rows g = lane / 4 and
// g + 8 in each lane, columns 2 (lane % 4) + {0, 1} of each n-tile — so
// the row statistics reduce over the four lanes of a row, and the S
// fragments re-pack directly as the A operand of PV (the FA2 register
// trick). K and V rows are staged row-major (strides kKStride and
// kVStride): ldmatrix serves the B fragments of S from K's rows and,
// transposed, the B fragments of PV from V's.
//
// Four more warps stage (TileStage, kernels/sink_attn_tc.cuh): while the
// eight take their vectors through tile i, these decode tile i + 1 into
// the other of two shared buffers from pieces they read one tile earlier,
// and ask the memory for a tile further on. One barrier a tile, and a
// tile's cache and memory latency hide under the tiles before it.
namespace dgpp {
namespace sink_prefill {

using namespace sink_tc;

constexpr int kWarps = 8;                // the compute warps: 16 query vectors each
constexpr int kStageWarps = 4;
constexpr int kThreads = (kWarps + kStageWarps) * 32;
constexpr int kStageThreads = kStageWarps * 32;
constexpr int kQueryVecs = kWarps * 16;  // 128 query vectors per block
static_assert(kQueryVecs == kSinkAttnPrefillQueryVecs, "the header's constant is this kernel's");

// kDirect (an fp8 cache only): the tiles hold the codes' own values, a
// key's K scale multiplies its score column and its V scale its
// probability before the rounding (sink_attn.hpp).
template <int DK, bool kFp8, bool kDirect = false>
__global__ void __launch_bounds__(kThreads) attn_prefill_kernel(SinkAttnPrefillArgs a) {
  dgpp_pdl_wait();
  constexpr int kQStride = PGeo<DK>::kQStride;
  constexpr int kKStride = PGeo<DK>::kKStride;
  constexpr int kKStepsS = PGeo<DK>::kKStepsS;
  constexpr int kTileElems = kTile * (kKStride + kVStride);
  extern __shared__ __align__(16) uint16_t smem[];
  uint16_t* qt = smem;                              // [kQueryVecs][kQStride]
  // Two staged tiles: K [kTile][kKStride], V [kTile][kVStride], row-major.
  uint16_t* const kt0 = qt + kQueryVecs * kQStride;
  uint16_t* const vt0 = kt0 + kTile * kKStride;
  float* const sc0 = reinterpret_cast<float*>(kt0 + 2 * kTileElems);  // [2][2][kTile] the tiles' K and V scales (kDirect)
  const int hpk = a.local_heads / a.kv_heads;
  const int rows_per_block = kQueryVecs / hpk;
  const int r0 = static_cast<int>(blockIdx.x) * rows_per_block;
  const int kvh = static_cast<int>(blockIdx.y);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, t = lane % 4;
  const bool stager = warp >= kWarps;

  // The block's rows: (request, position) — rows past the batch are padding.
  __shared__ int32_t s_req[kQueryVecs];
  __shared__ int64_t s_pos[kQueryVecs];
  for (int i = threadIdx.x; i < rows_per_block; i += kThreads) {
    const int r = r0 + i;
    s_req[i] = r < a.rows ? a.req_ids[r] : -1;
    s_pos[i] = r < a.rows ? a.pos[r] : -1;
  }
  // The query vectors: qv = row_in_tile * hpk + head, the finished bf16
  // rows of `q` (stride q_stride, heads contiguous).
  for (int i = threadIdx.x; i < kQueryVecs * (DK / 8); i += kThreads) {
    const int qv = i / (DK / 8), c8 = i - qv * (DK / 8);
    const int ri = qv / hpk, h = kvh * hpk + qv - ri * hpk;
    const int r = r0 + ri;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r < a.rows && a.pos[r] >= 0)
      v = *reinterpret_cast<const uint4*>(a.q + static_cast<int64_t>(r) * a.q_stride + static_cast<int64_t>(h) * DK + c8 * 8);
    *reinterpret_cast<uint4*>(qt + qv * kQStride + c8 * 8) = v;
  }
  __syncthreads();

  // A staging thread's share of the tiles.
  TileStage<DK, kFp8, kDirect, kStageThreads> st;
  st.kc = reinterpret_cast<const uint8_t*>(a.k_cache) + static_cast<int64_t>(kvh) * st.kKBytes;
  st.vc = reinterpret_cast<const uint8_t*>(a.v_cache) + static_cast<int64_t>(kvh) * st.kVBytes;
  st.k_scale = a.k_scale != nullptr ? a.k_scale + kvh : nullptr;
  st.v_scale = a.v_scale != nullptr ? a.v_scale + kvh : nullptr;
  st.kwidth = static_cast<int64_t>(a.kv_heads) * st.kKBytes;
  st.vwidth = static_cast<int64_t>(a.kv_heads) * st.kVBytes;
  st.kv_heads = a.kv_heads;
  st.block_tokens = a.block_tokens;
  st.sidx = static_cast<int>(threadIdx.x) - kWarps * 32;
  auto store = [&](int buf) {
    st.store(kt0 + buf * kTileElems, vt0 + buf * kTileElems, sc0 + (buf * 2 + 0) * kTile, sc0 + (buf * 2 + 1) * kTile);
  };

  // This lane's two query vectors (mma rows g and g + 8 of the warp's m-tile).
  const int qv0 = (stager ? 0 : warp) * 16 + g, qv1 = qv0 + 8;
  const int ri0 = qv0 / hpk, ri1 = qv1 / hpk;
  const int h0 = kvh * hpk + qv0 - ri0 * hpk, h1 = kvh * hpk + qv1 - ri1 * hpk;
  const int64_t p0 = s_pos[ri0], p1 = s_pos[ri1];
  const int64_t lo0 = a.window > 0 ? (p0 - a.window + 1 > 0 ? p0 - a.window + 1 : 0) : 0;
  const int64_t lo1 = a.window > 0 ? (p1 - a.window + 1 > 0 ? p1 - a.window + 1 : 0) : 0;
  float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
  if (a.sink != nullptr) {
    if (p0 >= 0) { m0 = a.sink[h0]; l0 = 1.f; }
    if (p1 >= 0) { m1 = a.sink[h1]; l1 = 1.f; }
  }
  float o[kNTilesO][4];
#pragma unroll
  for (int j = 0; j < kNTilesO; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;

  // The runs of one request among the block's rows (a run is consecutive
  // rows, consecutive positions): each run's union range, tile by tile.
  int run0 = 0;
  while (run0 < rows_per_block) {
    const int32_t req = s_req[run0];
    if (req < 0 || s_pos[run0] < 0) { ++run0; continue; }
    int run1 = run0 + 1;
    while (run1 < rows_per_block && s_req[run1] == req && s_pos[run1] == s_pos[run1 - 1] + 1) ++run1;
    const int64_t first = s_pos[run0], last = s_pos[run1 - 1];
    const int64_t t_lo = a.window > 0 ? (first - a.window + 1 > 0 ? first - a.window + 1 : 0) : 0;
    const bool in0 = ri0 >= run0 && ri0 < run1, in1 = ri1 >= run0 && ri1 < run1;
    if (stager) {
      // The run's first tile, and the second one's pieces on their way.
      st.bt = a.block_tables + static_cast<int64_t>(req) * a.blocks_per_request;
      st.begin(t_lo, last + 1);
#pragma unroll
      for (int i = 1; i < kStageAhead; ++i) st.ask(t_lo + i * kTile, i);
      st.read(t_lo);
      store(0);
      if (t_lo + kTile <= last) st.read(t_lo + kTile);
    }
    __syncthreads();  // the run's first tile is staged (and the run before is done with the buffers)
    int buf = 0;
    for (int64_t t0 = t_lo; t0 <= last; t0 += kTile, buf ^= 1) {
      if (stager) {
        // Tile i + 1 into the other buffer while the eight compute tile i.
        if (t0 + kTile <= last) store(buf ^ 1);
        if (t0 + 2 * kTile <= last) st.read(t0 + 2 * kTile);
        __syncthreads();
        continue;
      }
      const int n = last + 1 - t0 < kTile ? static_cast<int>(last + 1 - t0) : kTile;
      const uint16_t* kt = kt0 + buf * kTileElems;
      const uint16_t* vt = vt0 + buf * kTileElems;
      const float* ksc = sc0 + (buf * 2 + 0) * kTile;
      const float* vsc = sc0 + (buf * 2 + 1) * kTile;

      // S = Q K^T for the warp's 16 query vectors x the tile's 32 keys.
      float s[kNTilesS][4];
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      const uint32_t* q0w = reinterpret_cast<const uint32_t*>(qt + qv0 * kQStride);
      const uint32_t* q1w = reinterpret_cast<const uint32_t*>(qt + qv1 * kQStride);
#pragma unroll
      for (int ks = 0; ks < kKStepsS; ++ks) {
        uint32_t af[4];
        af[0] = q0w[ks * 8 + t];
        af[1] = q1w[ks * 8 + t];
        af[2] = q0w[ks * 8 + t + 4];
        af[3] = q1w[ks * 8 + t + 4];
#pragma unroll
        for (int j = 0; j < kNTilesS; ++j) {
          uint32_t bf[2];
          ldmatrix_b(bf, kt + (j * 8) * kKStride + ks * 16, kKStride, 8, lane);
          mma_bf16_16816(s[j], af, bf);
        }
      }
      // Scale, mask (causal, window, the run, padding), the row statistics.
      float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int64_t key = t0 + j * 8 + 2 * t + c;
          const bool ok0 = in0 && key < n + t0 && key >= lo0 && key <= p0;
          const bool ok1 = in1 && key < n + t0 && key >= lo1 && key <= p1;
          // The direct form: the key's K scale on its column.
          const float col = kDirect ? a.scale * ksc[j * 8 + 2 * t + c] : a.scale;
          s[j][c] = ok0 ? s[j][c] * col : -INFINITY;
          s[j][2 + c] = ok1 ? s[j][2 + c] * col : -INFINITY;
          tmax0 = fmaxf(tmax0, s[j][c]);
          tmax1 = fmaxf(tmax1, s[j][2 + c]);
        }
      }
#pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(~0u, tmax0, off));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(~0u, tmax1, off));
      }
      const float mn0 = fmaxf(m0, tmax0), mn1 = fmaxf(m1, tmax1);
      // The rescale: 0 when m was -inf and the tile brought a key, 1 when
      // nothing has arrived yet (an inert row; expf(-inf - -inf) is NaN).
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
        // The A fragment of PV from the C fragment of S: n-tile j is
        // k-step j / 2, half j % 2 (rows g: a0 / a2; rows g + 8: a1 / a3).
        if constexpr (kDirect) {
          // The key's V scale on its probability, before the rounding.
          const float v0 = vsc[j * 8 + 2 * t], v1 = vsc[j * 8 + 2 * t + 1];
          pf[j / 2][(j % 2) * 2 + 0] = pack_bf16x2(round_bf16(p[0] * v0), round_bf16(p[1] * v1));
          pf[j / 2][(j % 2) * 2 + 1] = pack_bf16x2(round_bf16(p[2] * v0), round_bf16(p[3] * v1));
        } else {
        pf[j / 2][(j % 2) * 2 + 0] = pack_bf16x2(round_bf16(p[0]), round_bf16(p[1]));
        pf[j / 2][(j % 2) * 2 + 1] = pack_bf16x2(round_bf16(p[2]), round_bf16(p[3]));
        }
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
      // O += P V over the tile's 32 keys (two k-steps), 16 n-tiles of dims.
#pragma unroll
      for (int ks = 0; ks < kKStepsO; ++ks) {
        // pf[ks]: {a0 = P[g][16ks + 2t..], a1 = P[g+8][16ks + 2t..], a2 = P[g][16ks + 8 + 2t..], a3 = P[g+8][...]}
        const uint32_t af[4] = {pf[ks][0], pf[ks][1], pf[ks][2], pf[ks][3]};
#pragma unroll
        for (int j = 0; j < kNTilesO; ++j) {
          uint32_t bf[2];
          ldmatrix_b_trans(bf, vt + (ks * 16) * kVStride + j * 8, kVStride, 8 * kVStride, lane);
          mma_bf16_16816(o[j], af, bf);
        }
      }
      __syncthreads();
    }
    run0 = run1;
  }
  if (stager) return;
  // out[(row, head)][dims]: rows g and g + 8 of the m-tile; dims 8 j + 2 t, + 1.
  const int r0g = r0 + ri0, r1g = r0 + ri1;
  if (r0g < a.rows) {
    uint16_t* dst = a.out + (static_cast<int64_t>(r0g) * a.local_heads + h0) * DV;
#pragma unroll
    for (int j = 0; j < kNTilesO; ++j)
      *reinterpret_cast<uint32_t*>(dst + j * 8 + 2 * t) =
          pack_bf16x2(l0 > 0.f ? o[j][0] / l0 : 0.f, l0 > 0.f ? o[j][1] / l0 : 0.f);
  }
  if (r1g < a.rows) {
    uint16_t* dst = a.out + (static_cast<int64_t>(r1g) * a.local_heads + h1) * DV;
#pragma unroll
    for (int j = 0; j < kNTilesO; ++j)
      *reinterpret_cast<uint32_t*>(dst + j * 8 + 2 * t) =
          pack_bf16x2(l1 > 0.f ? o[j][2] / l1 : 0.f, l1 > 0.f ? o[j][3] / l1 : 0.f);
  }
}

template <int DK>
size_t smem_bytes() {
  return static_cast<size_t>(kQueryVecs) * PGeo<DK>::kQStride * 2 +
         2 * static_cast<size_t>(kTile) * (PGeo<DK>::kKStride + kVStride) * 2;
}

template <int DK>
void launch(const SinkAttnPrefillArgs& a, cudaStream_t stream) {
  if (a.rows <= 0) return;
  if (!a.q || !a.k_cache || !a.v_cache || !a.req_ids || !a.pos || !a.block_tables || !a.out)
    throw std::invalid_argument("sink_attn_prefill: null pointer");
  if ((a.k_scale == nullptr) != (a.v_scale == nullptr))
    throw std::invalid_argument("sink_attn_prefill: the fp8 cache's K and V scale planes come together");
  if (a.local_heads <= 0 || a.kv_heads <= 0 || a.local_heads % a.kv_heads != 0)
    throw std::invalid_argument("sink_attn_prefill: heads");
  const int hpk = a.local_heads / a.kv_heads;
  if (kQueryVecs % hpk != 0 || hpk > kQueryVecs)
    throw std::invalid_argument("sink_attn_prefill: the query heads per kv head must divide 128");
  if (a.block_tokens <= 0 || a.block_tokens % kTile != 0)
    throw std::invalid_argument("sink_attn_prefill: block_tokens must be a multiple of the 32-token tile");
  if (a.window < 0) throw std::invalid_argument("sink_attn_prefill: window");
  if ((a.q_stride * 2) % 16 != 0) throw std::invalid_argument("sink_attn_prefill: q rows must be 16-byte aligned");
  if (a.fp8_direct && a.k_scale == nullptr)
    throw std::invalid_argument("sink_attn_prefill: the direct form reads an fp8 cache");
  const size_t smem = smem_bytes<DK>();
  const size_t smem_direct = smem + 4 * kTile * sizeof(float);  // the two tiles' K and V scales
  static const bool attr_ok = [smem, smem_direct] {
    return cudaFuncSetAttribute(attn_prefill_kernel<DK, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(smem)) == cudaSuccess &&
           cudaFuncSetAttribute(attn_prefill_kernel<DK, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(smem)) == cudaSuccess &&
           cudaFuncSetAttribute(attn_prefill_kernel<DK, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(smem_direct)) == cudaSuccess;
  }();
  if (!attr_ok) throw std::runtime_error("sink_attn_prefill: the shared-memory opt-in was refused");
  const int rpb = kQueryVecs / hpk;
  const dim3 grid(static_cast<unsigned>((a.rows + rpb - 1) / rpb), static_cast<unsigned>(a.kv_heads));
  if (a.fp8_direct)
    attn_prefill_kernel<DK, true, true><<<grid, kThreads, smem_direct, stream>>>(a);
  else if (a.k_scale != nullptr)
    attn_prefill_kernel<DK, true><<<grid, kThreads, smem, stream>>>(a);
  else
    attn_prefill_kernel<DK, false><<<grid, kThreads, smem, stream>>>(a);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace sink_prefill

size_t sink_attn_prefill_smem_bytes(int qk_dim) {
  if (qk_dim == 192) return sink_prefill::smem_bytes<192>();
  if (qk_dim == 128) return sink_prefill::smem_bytes<128>();
  throw std::invalid_argument("sink_attn_prefill: qk width " + std::to_string(qk_dim) + " is not compiled (192 or 128)");
}

int sink_attn_prefill_rows_per_block(int local_heads, int kv_heads) {
  const int hpk = local_heads / kv_heads;
  return sink_prefill::kQueryVecs / hpk;
}

void sink_attn_prefill(int qk_dim, const SinkAttnPrefillArgs& a, cudaStream_t stream) {
  if (qk_dim == 192)
    sink_prefill::launch<192>(a, stream);
  else if (qk_dim == 128)
    sink_prefill::launch<128>(a, stream);
  else
    throw std::invalid_argument("sink_attn_prefill: qk width " + std::to_string(qk_dim) + " is not compiled (192 or 128)");
}

}  // namespace dgpp
