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

// The decode pass's attention on the tensor cores. A pass verifies several
// rows of one request, and they read the same keys: each sees the tokens
// before it. The split-KV kernel (sink_attn_partial) gives every row its
// own blocks, so a request's keys cross the memory bus once a row, and its
// scores and PV products are scalar fp32 FMAs: its time is linear in the
// rows and in the context.
//
// Here a block owns a RUN of rows, one split of their tiles and one kv
// head. A run is neighbours of one request at consecutive positions that
// share the split-KV geometry (the first visible token and the tiles a
// split), up to kQueryVecs query vectors. The block stages each 32-token
// K/V tile once for every row of the run and takes them through it with
// the prefill kernel's arithmetic (kernels/sink_attn_prefill.cu): S = Q K^T
// and O += P V as mma.sync bf16 x bf16 -> fp32, the scores' fragments
// re-packed as the probabilities'. The run's first row's block does the
// work and the other rows' blocks leave at once. The keys cross the memory
// bus once a run.
//
// Half the block's warps compute and half stage: while the compute warps
// take the run through tile i, the staging warps decode tile i + 1 into the
// other of two shared buffers from pieces they read one tile earlier, and
// ask the memory for a tile further on (TileStage, kernels/sink_attn_tc.cuh).
// One barrier a tile.
//
// The partials are sink_attn_partial's, into the same workspaces, and
// sink_attn_combine merges them: (m, l, c) of each (row, split, head) with
// the online softmax's roundings (fp32 max and expf, the probabilities
// rounded to bf16 for PV, the denominator unrounded). A row's tiles sit in
// the splits the split-KV kernel gives it and are taken in its order, and a
// row masks the keys past its own position, so a row's partials do not
// depend on the rows it shares a block with (union_runs gives that up for
// rows whose geometries differ: a draft's). They differ from the split-KV
// kernel's in one thing, which is not precision: a score and a PV product
// are summed in the tensor core's order, over the same exact products.
// The direct fp8 form keeps the split-KV kernel's operands: a key's K scale
// on its score, its V scale on the bf16-rounded probability. That product
// has 24 significant bits, so it enters PV as three bf16 pieces whose sum
// is the product exactly (split_bf16x3).
namespace dgpp {
namespace sink_rows {

using namespace sink_tc;

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
// Half the block's warps take the run's query vectors through a tile, one
// 16-vector m-tile each, while the other half stage the next tile.
constexpr int kComputeWarps = 4;
constexpr int kQueryVecs = kComputeWarps * 16;
static_assert(kQueryVecs == kSinkAttnRowsQueryVecs, "the header's constant is this kernel's");
constexpr int kStageThreads = kThreads - kComputeWarps * 32;

// kDirect (an fp8 cache only): the tiles hold the codes' own values, and a
// probability enters PV as the three bf16 pieces of its scaled product.
template <int DK, bool kFp8, bool kDirect>
__global__ void __launch_bounds__(kThreads) attn_rows_kernel(SinkAttnRowsArgs a) {
  dgpp_pdl_wait();
  constexpr int kPieces = kDirect ? 3 : 1;
  constexpr int kKStride = PGeo<DK>::kKStride;
  constexpr int kKStepsS = PGeo<DK>::kKStepsS;
  constexpr int kTileElems = kTile * (kKStride + kVStride);
  extern __shared__ __align__(16) uint16_t smem[];
  // Two staged tiles: K [kTile][kKStride], V [kTile][kVStride], row-major.
  uint16_t* const kt0 = smem;
  uint16_t* const vt0 = smem + kTile * kKStride;
  float* const sc0 = reinterpret_cast<float*>(smem + 2 * kTileElems);  // [2][2][kTile] the tiles' K and V scales (kDirect)
  const int hpk = a.local_heads / a.kv_heads;
  const int cap = kQueryVecs / hpk;  // the rows a block takes
  const int r = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int kvh = static_cast<int>(blockIdx.z);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, t = lane % 4;

  // The neutral partial of a row's split: no key, nothing accumulated.
  auto neutral = [&](int row) {
    const int64_t bm = (static_cast<int64_t>(row) * a.n_split + s) * a.local_heads + kvh * hpk;
    for (int i = threadIdx.x; i < hpk * DV; i += kThreads) a.c_ws[bm * DV + i] = 0.0f;
    if (threadIdx.x < hpk) {
      a.m_ws[bm + threadIdx.x] = -INFINITY;
      a.l_ws[bm + threadIdx.x] = 0.0f;
    }
  };

  const int64_t first = a.pos[r];
  if (first < 0) {  // a padding row
    neutral(r);
    return;
  }
  // The row's split-KV geometry: its first visible token and its tiles a
  // split. A neighbour shares it when its first visible token is the same
  // and its tile count rounds up to the same tiles a split.
  auto first_visible = [&](int64_t p) { return a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0; };
  const int64_t t_lo = first_visible(first);
  const int64_t own_chunk = ((first - t_lo + kTile) / kTile + a.n_split - 1) / a.n_split;
  const int64_t tiles_hi = own_chunk * a.n_split, tiles_lo = tiles_hi - a.n_split;  // (tiles_lo, tiles_hi]
  auto shares = [&](int i) {
    const int64_t p = a.pos[i];
    if (p < 0) return false;
    if (a.union_runs) return true;
    if (first_visible(p) != t_lo) return false;
    const int64_t tiles_i = (p - t_lo + kTile) / kTile;
    return tiles_i > tiles_lo && tiles_i <= tiles_hi;
  };
  // The run this row belongs to: neighbours of its request at consecutive
  // positions with its geometry (union_runs: with any), cut every `cap`
  // rows. Only a run's first row works.
  const int32_t req = a.req_ids[r];
  auto joins = [&](int i) {  // row i and row i + 1 are neighbours of the run
    return a.req_ids[i] == req && a.req_ids[i + 1] == req && a.pos[i] + 1 == a.pos[i + 1] && shares(i) && shares(i + 1);
  };
  int run0 = r;
  while (run0 > 0 && joins(run0 - 1)) --run0;
  if (((r - run0) & (cap - 1)) != 0) return;  // cap is a power of two: the heads a kv head divide 64
  int n_run = 1;
  while (n_run < cap && r + n_run < a.rows && joins(r + n_run - 1)) ++n_run;
  const int64_t last = first + n_run - 1;

  // This split's tiles, from the first row's first visible token to the
  // last row's position: every row's own (union_runs: the run's, cut into
  // the splits as one range).
  const int64_t tiles = (last - t_lo + kTile) / kTile;
  const int64_t chunk = a.union_runs ? (tiles + a.n_split - 1) / a.n_split : own_chunk;
  const int64_t tile0 = static_cast<int64_t>(s) * chunk;
  const int64_t tile1 = tile0 + chunk < tiles ? tile0 + chunk : tiles;
  if (tile0 >= tile1) {
    for (int i = 0; i < n_run; ++i) neutral(r + i);
    return;
  }
  const int64_t t_begin = t_lo + tile0 * kTile;
  const int64_t t_end = t_lo + tile1 * kTile < last + 1 ? t_lo + tile1 * kTile : last + 1;
  const int32_t* bt = a.block_tables + static_cast<int64_t>(req) * a.blocks_per_request;

  if (warp >= kComputeWarps) {
    // ---- the staging warps: tile i + 1 while the others compute tile i ----
    TileStage<DK, kFp8, kDirect, kStageThreads> st;
    st.kc = reinterpret_cast<const uint8_t*>(a.k_cache) + static_cast<int64_t>(kvh) * st.kKBytes;
    st.vc = reinterpret_cast<const uint8_t*>(a.v_cache) + static_cast<int64_t>(kvh) * st.kVBytes;
    st.k_scale = a.k_scale != nullptr ? a.k_scale + kvh : nullptr;
    st.v_scale = a.v_scale != nullptr ? a.v_scale + kvh : nullptr;
    st.bt = bt;
    st.kwidth = static_cast<int64_t>(a.kv_heads) * st.kKBytes;
    st.vwidth = static_cast<int64_t>(a.kv_heads) * st.kVBytes;
    st.kv_heads = a.kv_heads;
    st.block_tokens = a.block_tokens;
    st.sidx = static_cast<int>(threadIdx.x) - kComputeWarps * 32;
    st.begin(t_begin, t_end);
    auto store = [&](int buf) {
      st.store(kt0 + buf * kTileElems, vt0 + buf * kTileElems, sc0 + (buf * 2 + 0) * kTile, sc0 + (buf * 2 + 1) * kTile);
    };
#pragma unroll
    for (int i = 1; i < kStageAhead; ++i) st.ask(t_begin + i * kTile, i);
    st.read(t_begin);
    store(0);
    if (t_begin + kTile < t_end) st.read(t_begin + kTile);
    __syncthreads();
    int buf = 0;
    for (int64_t t0 = t_begin; t0 < t_end; t0 += kTile, buf ^= 1) {
      if (t0 + kTile < t_end) store(buf ^ 1);
      if (t0 + 2 * kTile < t_end) st.read(t0 + 2 * kTile);
      __syncthreads();
    }
    return;
  }

  // ---- the compute warps ---------------------------------------------------------
  // This lane's two query vectors (mma rows g and g + 8 of the warp's
  // m-tile): qv = row_in_run * hpk + head.
  const int qv0 = warp * 16 + g, qv1 = qv0 + 8;
  const int ri0 = qv0 / hpk, ri1 = qv1 / hpk;
  const bool in0 = ri0 < n_run, in1 = ri1 < n_run;
  const bool warp_live = warp * 16 < n_run * hpk;
  const int h0 = kvh * hpk + qv0 - ri0 * hpk, h1 = kvh * hpk + qv1 - ri1 * hpk;
  const int64_t p0 = first + ri0, p1 = first + ri1;
  const int64_t lo0 = a.window > 0 ? (p0 - a.window + 1 > 0 ? p0 - a.window + 1 : 0) : 0;
  const int64_t lo1 = a.window > 0 ? (p1 - a.window + 1 > 0 ? p1 - a.window + 1 : 0) : 0;
  // The A fragments of S: the two query rows' words, held for every tile.
  uint32_t qf[kKStepsS][4];
  {
    const uint32_t* q0w = reinterpret_cast<const uint32_t*>(a.q + static_cast<int64_t>(r + (in0 ? ri0 : 0)) * a.q_stride +
                                                            static_cast<int64_t>(h0) * DK);
    const uint32_t* q1w = reinterpret_cast<const uint32_t*>(a.q + static_cast<int64_t>(r + (in1 ? ri1 : 0)) * a.q_stride +
                                                            static_cast<int64_t>(h1) * DK);
#pragma unroll
    for (int ks = 0; ks < kKStepsS; ++ks) {
      qf[ks][0] = in0 ? q0w[ks * 8 + t] : 0u;
      qf[ks][1] = in1 ? q1w[ks * 8 + t] : 0u;
      qf[ks][2] = in0 ? q0w[ks * 8 + t + 4] : 0u;
      qf[ks][3] = in1 ? q1w[ks * 8 + t + 4] : 0u;
    }
  }
  // The sink: one more softmax column with logit sink[h] and no value,
  // carried by split 0 from before its first tile.
  float m0 = -INFINITY, l0 = 0.f, m1 = -INFINITY, l1 = 0.f;
  if (s == 0 && a.sink != nullptr) {
    if (in0) { m0 = a.sink[h0]; l0 = 1.f; }
    if (in1) { m1 = a.sink[h1]; l1 = 1.f; }
  }
  float o[kNTilesO][4];
#pragma unroll
  for (int j = 0; j < kNTilesO; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;

  __syncthreads();  // the first tile is staged
  int buf = 0;
  for (int64_t t0 = t_begin; t0 < t_end; t0 += kTile, buf ^= 1) {
    if (warp_live) {
      const uint16_t* kt = kt0 + buf * kTileElems;
      const uint16_t* vt = vt0 + buf * kTileElems;
      const float* ksc = sc0 + (buf * 2 + 0) * kTile;
      const float* vsc = sc0 + (buf * 2 + 1) * kTile;
      // S = Q K^T for the warp's 16 query vectors x the tile's 32 keys.
      float sc[kNTilesS][4];
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < kKStepsS; ++ks) {
#pragma unroll
        for (int j = 0; j < kNTilesS; ++j) {
          uint32_t bf[2];
          ldmatrix_b(bf, kt + (j * 8) * kKStride + ks * 16, kKStride, 8, lane);
          mma_bf16_16816(sc[j], qf[ks], bf);
        }
      }
      // Scale, mask (a row's own range), the rows' statistics.
      float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int64_t key = t0 + j * 8 + 2 * t + c;
          const bool ok0 = in0 && key < t_end && key >= lo0 && key <= p0;
          const bool ok1 = in1 && key < t_end && key >= lo1 && key <= p1;
          float s0 = sc[j][c] * a.scale, s1 = sc[j][2 + c] * a.scale;
          if constexpr (kDirect) {
            // The key's K scale on its score.
            const float kcol = ksc[j * 8 + 2 * t + c];
            s0 *= kcol;
            s1 *= kcol;
          }
          sc[j][c] = ok0 ? s0 : -INFINITY;
          sc[j][2 + c] = ok1 ? s1 : -INFINITY;
          tmax0 = fmaxf(tmax0, sc[j][c]);
          tmax1 = fmaxf(tmax1, sc[j][2 + c]);
        }
      }
#pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(~0u, tmax0, off));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(~0u, tmax1, off));
      }
      const float mn0 = fmaxf(m0, tmax0), mn1 = fmaxf(m1, tmax1);
      // The rescale: 0 when m was -inf and the tile brought a key, 1 when
      // nothing has arrived yet (expf(-inf - -inf) is NaN).
      const float rs0 = mn0 > -INFINITY ? expf(m0 - mn0) : 1.f;
      const float rs1 = mn1 > -INFINITY ? expf(m1 - mn1) : 1.f;
      float e0 = 0.f, e1 = 0.f;
      uint32_t pf[kPieces][kKStepsO][4];
#pragma unroll
      for (int j = 0; j < kNTilesS; ++j) {
        float p[4];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          p[c] = sc[j][c] > -INFINITY ? expf(sc[j][c] - mn0) : 0.f;
          p[2 + c] = sc[j][2 + c] > -INFINITY ? expf(sc[j][2 + c] - mn1) : 0.f;
          e0 += p[c];
          e1 += p[2 + c];
        }
        // The A fragment of PV from the C fragment of S: n-tile j is k-step
        // j / 2, half j % 2 (rows g: a0 / a2; rows g + 8: a1 / a3).
        const int ks = j / 2, half = (j % 2) * 2;
        if constexpr (kDirect) {
          // The key's V scale on the bf16-rounded probability: the per-row
          // kernel's fp32 product, as three bf16 pieces.
          const float v0 = vsc[j * 8 + 2 * t], v1 = vsc[j * 8 + 2 * t + 1];
          uint16_t x[4][3];
          split_bf16x3(round_bf16(p[0]) * v0, x[0]);
          split_bf16x3(round_bf16(p[1]) * v1, x[1]);
          split_bf16x3(round_bf16(p[2]) * v0, x[2]);
          split_bf16x3(round_bf16(p[3]) * v1, x[3]);
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            pf[i][ks][half + 0] = static_cast<uint32_t>(x[0][i]) | (static_cast<uint32_t>(x[1][i]) << 16);
            pf[i][ks][half + 1] = static_cast<uint32_t>(x[2][i]) | (static_cast<uint32_t>(x[3][i]) << 16);
          }
        } else {
          pf[0][ks][half + 0] = pack_bf16x2(p[0], p[1]);
          pf[0][ks][half + 1] = pack_bf16x2(p[2], p[3]);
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
      // A rescale of 1 leaves the accumulators as they are: skip the warp's
      // multiplies when no row's maximum moved.
      if (__any_sync(~0u, rs0 != 1.f || rs1 != 1.f)) {
#pragma unroll
        for (int j = 0; j < kNTilesO; ++j) {
          o[j][0] *= rs0;
          o[j][1] *= rs0;
          o[j][2] *= rs1;
          o[j][3] *= rs1;
        }
      }
      // O += P V over the tile's 32 keys (two k-steps), 16 n-tiles of dims,
      // four n-tiles' fragments at a time so that neighbouring mmas feed
      // different accumulators.
#pragma unroll
      for (int ks = 0; ks < kKStepsO; ++ks) {
#pragma unroll
        for (int j4 = 0; j4 < kNTilesO; j4 += 4) {
          uint32_t bf[4][2];
#pragma unroll
          for (int j = 0; j < 4; ++j) ldmatrix_b_trans(bf[j], vt + (ks * 16) * kVStride + (j4 + j) * 8, kVStride, 8 * kVStride, lane);
#pragma unroll
          for (int i = 0; i < kPieces; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_bf16_16816(o[j4 + j], pf[i][ks], bf[j]);
          }
        }
      }
    }
    __syncthreads();
  }
  if (!warp_live) return;
  // The partials of (row, split, head): rows g and g + 8 of the m-tile, dims
  // 8 j + 2 t and the next. The four lanes of a row hold one (m, l).
  if (in0) {
    const int64_t bm = (static_cast<int64_t>(r + ri0) * a.n_split + s) * a.local_heads + h0;
    if (t == 0) {
      a.m_ws[bm] = m0;
      a.l_ws[bm] = l0;
    }
    float* dst = a.c_ws + bm * DV;
#pragma unroll
    for (int j = 0; j < kNTilesO; ++j) *reinterpret_cast<float2*>(dst + j * 8 + 2 * t) = make_float2(o[j][0], o[j][1]);
  }
  if (in1) {
    const int64_t bm = (static_cast<int64_t>(r + ri1) * a.n_split + s) * a.local_heads + h1;
    if (t == 0) {
      a.m_ws[bm] = m1;
      a.l_ws[bm] = l1;
    }
    float* dst = a.c_ws + bm * DV;
#pragma unroll
    for (int j = 0; j < kNTilesO; ++j) *reinterpret_cast<float2*>(dst + j * 8 + 2 * t) = make_float2(o[j][2], o[j][3]);
  }
}

template <int DK>
size_t smem_bytes(bool direct) {
  return 2 * static_cast<size_t>(kTile) * (PGeo<DK>::kKStride + kVStride) * 2 + (direct ? 4 * kTile * sizeof(float) : 0);
}

template <int DK>
void launch(const SinkAttnRowsArgs& a, cudaStream_t stream) {
  if (a.rows <= 0) return;
  if (!a.q || !a.k_cache || !a.v_cache || !a.req_ids || !a.pos || !a.block_tables || !a.m_ws || !a.l_ws || !a.c_ws)
    throw std::invalid_argument("sink_attn_partial_rows: null pointer");
  if ((a.k_scale == nullptr) != (a.v_scale == nullptr))
    throw std::invalid_argument("sink_attn_partial_rows: the fp8 cache's K and V scale planes come together");
  if (a.local_heads <= 0 || a.kv_heads <= 0 || a.local_heads % a.kv_heads != 0)
    throw std::invalid_argument("sink_attn_partial_rows: heads");
  const int hpk = a.local_heads / a.kv_heads;
  if (kQueryVecs % hpk != 0)
    throw std::invalid_argument("sink_attn_partial_rows: the query heads per kv head must divide 64");
  if (a.n_split <= 0) throw std::invalid_argument("sink_attn_partial_rows: n_split");
  if (a.block_tokens <= 0 || a.block_tokens % kTile != 0)
    throw std::invalid_argument("sink_attn_partial_rows: block_tokens must be a multiple of the 32-token tile");
  if (a.window < 0) throw std::invalid_argument("sink_attn_partial_rows: window");
  if (a.q_stride % 2 != 0 || (static_cast<int64_t>(hpk) * DK) % 2 != 0)
    throw std::invalid_argument("sink_attn_partial_rows: q rows must be 4-byte aligned");
  if (a.fp8_direct && a.k_scale == nullptr)
    throw std::invalid_argument("sink_attn_partial_rows: the direct form reads an fp8 cache");
  const dim3 grid(static_cast<unsigned>(a.rows), static_cast<unsigned>(a.n_split), static_cast<unsigned>(a.kv_heads));
  if (a.fp8_direct)
    attn_rows_kernel<DK, true, true><<<grid, kThreads, smem_bytes<DK>(true), stream>>>(a);
  else if (a.k_scale != nullptr)
    attn_rows_kernel<DK, true, false><<<grid, kThreads, smem_bytes<DK>(false), stream>>>(a);
  else
    attn_rows_kernel<DK, false, false><<<grid, kThreads, smem_bytes<DK>(false), stream>>>(a);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace sink_rows

int sink_attn_rows_per_block(int local_heads, int kv_heads) {
  return sink_rows::kQueryVecs / (local_heads / kv_heads);
}

int sink_attn_rows_splits(int kv_heads, int max_splits) {
  static const int sms = [] {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    return prop.multiProcessorCount;
  }();
  const int fit = sms / (kv_heads > 0 ? kv_heads : 1);
  return fit < 1 ? 1 : fit < max_splits ? fit : max_splits;
}

void sink_attn_partial_rows(int qk_dim, const SinkAttnRowsArgs& a, cudaStream_t stream) {
  if (qk_dim == 192)
    sink_rows::launch<192>(a, stream);
  else if (qk_dim == 128)
    sink_rows::launch<128>(a, stream);
  else
    throw std::invalid_argument("sink_attn_partial_rows: qk width " + std::to_string(qk_dim) +
                                " is not compiled (192 or 128)");
}

}  // namespace dgpp
