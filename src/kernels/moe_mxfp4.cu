#include "kernels/moe_mxfp4.hpp"

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/fp4_gemv.cuh"
#include "kernels/fp8_gemv.cuh"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

constexpr int kHidden = 5120;
constexpr int kInter = 576;
constexpr int kGroup = fp4_gemv::kMxGroup;

// Share only the weight loads and expansion. Each dot follows the
// ordinary slot kernel's lane tree, clipping and bf16 round points.
template <int Rows, int Slots, bool kStream>
__device__ __forceinline__ void gate_tile(const uint16_t* hidden, const int32_t* slots,
                                           const MoeExpertView* expert, uint16_t* act,
                                           float limit, uint16_t* sx) {
  using G = fp4_gemv::Geom<kHidden>;
  const int n0 = blockIdx.x * G::rows_per_block;
  const auto& gate = expert[0];
  const auto& up = expert[1];
  // Five K chunks per lane. Issue three before staging the activations
  // and two after consuming the first pass. This keeps the full lane
  // chain while spreading the two projections' loads over the block.
  static_assert(G::chunks == 5 && G::lanes_per_row == 32 && fp4_gemv::kSteps == 1);
  fp4_gemv::PassLoads<3> lg, lu;
  fp4_gemv::issue_pass_pair<kHidden, 0, 3, kGroup, kStream>(
      gate.payload, gate.fp4_scales, up.payload, up.fp4_scales, n0, kInter, lg, lu);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const auto* x = hidden + (slots[r] / Slots) * kHidden;
    auto* dst = sx + r * kHidden;
    if ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) {
#pragma unroll
      for (int i = threadIdx.x; i < kHidden / 8; i += gemv::kThreads)
        reinterpret_cast<uint4*>(dst)[fp4_gemv::swizzled_vector(i)] = reinterpret_cast<const uint4*>(x)[i];
    } else {
      for (int i = threadIdx.x; i < kHidden; i += gemv::kThreads)
        dst[fp4_gemv::swizzled_vector(i / 8) * 8 + i % 8] = x[i];
    }
  }
  __syncthreads();
  float g[fp4_gemv::kSteps][Rows]{}, u[fp4_gemv::kSteps][Rows]{};
  fp4_gemv::consume_pass_pair<kHidden, Rows, 0, 3, kGroup, true>(lg, lu, sx, n0, kInter, g, u);
  fp4_gemv::PassLoads<2> tg, tu;
  fp4_gemv::issue_pass_pair<kHidden, 3, 2, kGroup, kStream>(
      gate.payload, gate.fp4_scales, up.payload, up.fp4_scales, n0, kInter, tg, tu);
  fp4_gemv::consume_pass_pair<kHidden, Rows, 3, 2, kGroup, true>(tg, tu, sx, n0, kInter, g, u);
  fp4_gemv::group_reduce<Rows, G::lanes_per_row>(g[0]);
  fp4_gemv::group_reduce<Rows, G::lanes_per_row>(u[0]);
#pragma unroll
  for (int st = 0; st < fp4_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = fp4_gemv::owned_row<kHidden>(n0, st, mine);
    if (!mine || row >= kInter) continue;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      float v = bf16_bits_to_float(float_to_bf16_bits(g[st][r]));
      float w = bf16_bits_to_float(float_to_bf16_bits(u[st][r]));
      if (v > limit) v = limit;
      w = fminf(fmaxf(w, -limit), limit);
      const uint16_t silu = float_to_bf16_bits(v * (1.f / (1.f + expf(-v))));
      act[slots[r] * kInter + row] = float_to_bf16_bits(bf16_bits_to_float(silu) * w);
    }
  }
}

// Each block reads one pair descriptor. The slots may belong to
// nonadjacent tokens after sorting. Only the first expert ID is needed.
struct Tile {
  int slots[2];
  const MoeExpertView* expert;
};

template <int Slots>
__device__ inline Tile tile_at(int item, const int32_t* ids, const MoeExpertView* views) {
  const int first = item & 0xffff;
  const int second = (item >> 16) - 1;
  const int id = ids[first - first / Slots];  // ids omits each shared slot
  return {{first, second}, views + 3 * id};
}

template <int Slots, bool kStream>
__global__ void gate_pairs_kernel(const uint16_t* __restrict__ hidden, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ pairs, const MoeExpertView* __restrict__ views,
                                  uint16_t* __restrict__ act, float limit) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int p = blockIdx.y;
  if (p >= pairs[0]) return;
  const Tile t = tile_at<Slots>(pairs[1 + p], ids, views);
  if (t.slots[1] >= 0)
    gate_tile<2, Slots, kStream>(hidden, t.slots, t.expert, act, limit, sx);
  else
    gate_tile<1, Slots, kStream>(hidden, t.slots, t.expert, act, limit, sx);
}

using DownGeom = fp4_gemv::Geom<kInter>;
using DownLoads = fp4_gemv::PassLoads<DownGeom::pass_chunks(0)>;
constexpr int kDownTiles = kHidden / DownGeom::rows_per_block;
static_assert(kHidden % DownGeom::rows_per_block == 0);

template <int Rows>
__device__ __forceinline__ void down_tile(const uint16_t* act, const int32_t* slots,
                                           const MoeExpertView& v, float* out, uint16_t* sx,
                                           int n0, const DownLoads& loads) {
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    fp8_gemv::stage_activations<1>(act + slots[r] * kInter, kInter, kInter, sx + r * kInter);
  __syncthreads();
  float dots[fp4_gemv::kSteps][Rows];
  fp4_gemv::warp_row_dots_issued<kInter, Rows, kGroup>(loads, v.payload, v.fp4_scales, sx, n0, kHidden, dots);
#pragma unroll
  for (int st = 0; st < fp4_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = fp4_gemv::owned_row<kInter>(n0, st, mine);
    if (!mine || row >= kHidden) continue;
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      fp4_gemv::store_dot(out + slots[r] * kHidden + row, dots[st][r]);
  }
}

// The down projection needs the ordinary persistent kernel's one-tile
// lookahead. At these fixed dimensions both arrays start on 16-byte
// boundaries, with no partial payload tile or straddling piece.
__device__ inline void prefetch_down(const MoeExpertView& v, int n0) {
  constexpr int payload = DownGeom::rows_per_block * (kInter / 2);
  constexpr int scales = DownGeom::rows_per_block * (kInter / kGroup);
  constexpr int piece = 512;
  static_assert(payload % piece == 0 && scales % 16 == 0);
  static_assert(payload + scales <= fp8_gemv::kThreads * piece);
  const int off = threadIdx.x * piece;
  if (off >= payload + scales) return;
  const auto* p = off < payload ? v.payload + n0 * (kInter / 2) + off
                                : v.fp4_scales + n0 * (kInter / kGroup) + (off - payload);
  const unsigned size = min(piece, payload + scales - off);
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(size) : "memory");
}

template <int Slots, bool kStream>
__global__ void down_pairs_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ pairs, const MoeExpertView* __restrict__ views,
                                  float* __restrict__ out, int* __restrict__ counter) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  __shared__ int unit;
  const int total = pairs[0] * kDownTiles;
  auto take = [&] {
    __syncthreads();  // previous readers of unit and sx are done
    if (threadIdx.x == 0) unit = atomicAdd(counter, 1);
    __syncthreads();
    return unit;
  };
  int cur = take();
  while (cur < total) {
    const int n0 = (cur % kDownTiles) * DownGeom::rows_per_block;
    const Tile t = tile_at<Slots>(pairs[1 + cur / kDownTiles], ids, views);
    const auto& v = t.expert[2];
    DownLoads loads;
    fp4_gemv::issue_pass<kInter, 0, DownGeom::pass_chunks(0), kGroup, kStream>(
        v.payload, v.fp4_scales, n0, kHidden, loads);
    const int next = take();
    if (next < total) {
      const Tile ahead = tile_at<Slots>(pairs[1 + next / kDownTiles], ids, views);
      prefetch_down(ahead.expert[2], (next % kDownTiles) * DownGeom::rows_per_block);
    }
    if (t.slots[1] >= 0)
      down_tile<2>(act, t.slots, v, out, sx, n0, loads);
    else
      down_tile<1>(act, t.slots, v, out, sx, n0, loads);
    cur = next;
  }
  // Each block takes exactly one unit past the end, including on an
  // all-padding replay. The last block resets both counters for reuse.
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(counter + 1, 1) == static_cast<int>(gridDim.x) - 1) {
      counter[0] = 0;
      counter[1] = 0;
      __threadfence();
    }
  }
}

template <int Slots, bool kStream>
void launch_pairs(const uint16_t* hidden, const int32_t* ids, const int32_t* pairs,
                  const MoeExpertView* views, uint16_t* act, float* out, int* tile_counter,
                  int tokens, float limit, cudaStream_t stream) {
  constexpr int threads = fp8_gemv::kThreads;
  constexpr int rows = fp4_gemv::Geom<kHidden>::rows_per_block;
  constexpr int bytes = 2 * kInter * sizeof(uint16_t);
  static const int blocks = [] {
    int sms, device, per_sm;
    DGPP_CUDA_OK(cudaGetDevice(&device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    DGPP_CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, down_pairs_kernel<Slots, kStream>, threads, bytes));
    if (per_sm < 1) throw std::runtime_error("mxfp4_pairs: the down kernel fits no block");
    return sms * per_sm;
  }();
  // A graph can replay with any routes, including all singletons.
  const dim3 grid((kInter + rows - 1) / rows, tokens * (Slots - 1));
  gate_pairs_kernel<Slots, kStream><<<grid, threads, 2 * kHidden * sizeof(uint16_t), stream>>>(
      hidden, ids, pairs, views, act, limit);
  DGPP_CUDA_OK(cudaGetLastError());
  down_pairs_kernel<Slots, kStream><<<blocks, threads, bytes, stream>>>(act, ids, pairs, views, out, tile_counter);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

void launch_mxfp4_pairs(const uint16_t* hidden, const int32_t* ids, const int32_t* pairs,
                         const MoeExpertView* views, uint16_t* act, float* out, int* tile_counter,
                         int tokens, int routed, float limit, cudaStream_t stream) {
  // Streaming loads preserve the cache for activations and the concurrent
  // shared expert on short target batches. On wide batches neighboring
  // pairs reuse more weights and benefit from the ordinary cache policy.
  if (routed == 3)
    launch_pairs<4, false>(hidden, ids, pairs, views, act, out, tile_counter, tokens, limit, stream);
  else if (routed == 6 && tokens <= 32)
    launch_pairs<7, true>(hidden, ids, pairs, views, act, out, tile_counter, tokens, limit, stream);
  else if (routed == 6)
    launch_pairs<7, false>(hidden, ids, pairs, views, act, out, tile_counter, tokens, limit, stream);
  else
    throw std::invalid_argument("mxfp4_pairs: expected three or six routed experts");
}

}  // namespace dgpp
