#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_nvfp4.hpp"

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/fp4_gemv.cuh"
#include "kernels/fp8_gemv.cuh"
#include "kernels/moe_activation.cuh"
#include "kernels/moe_pairs.cuh"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

template <int H, int I, int Group, bool WarpPacked = false>
struct PairShape {
  static constexpr int hidden = H;
  static constexpr int inter = I;
  static constexpr int group = Group;
  static constexpr bool warp_packed = WarpPacked;
  using Down = fp4_gemv::Geom<I>;
  using DownLoads = fp4_gemv::PassLoads<Down::pass_chunks(0)>;
  static constexpr int down_tiles = H / Down::rows_per_block;
  static_assert(H % Down::rows_per_block == 0);

  __device__ static __forceinline__ float rescale(float value, const MoeExpertView& view) {
    if constexpr (Group == fp4_gemv::kGroup) return __fdiv_rn(value, *view.fp4_global);
    return value;
  }
};

// Share only the weight loads and expansion. Each dot follows the
// ordinary slot kernel's lane tree, clipping and bf16 round points.
template <int Rows, int Slots, bool kStream, class Shape>
__device__ __forceinline__ void gate_tile(const uint16_t* hidden, const int32_t* slots,
                                           const MoeExpertView* expert, uint16_t* act,
                                           float limit, uint16_t* sx) {
  constexpr int kHidden = Shape::hidden, kInter = Shape::inter, kGroup = Shape::group;
  using G = fp4_gemv::Geom<kHidden>;
  const int n0 = blockIdx.x * G::rows_per_block;
  const auto& gate = expert[0];
  const auto& up = expert[1];
  // Issue three chunks per lane before staging activations. The remaining
  // one or two chunks keep the slot kernel's per-lane accumulation order.
  static_assert(G::chunks > 3 && G::chunks <= 5 && fp4_gemv::kSteps == 1);
  constexpr int tail = G::chunks - 3;
  fp4_gemv::PassLoads<3> lg, lu;
  fp4_gemv::issue_pass_pair<kHidden, 0, 3, kGroup, kStream, Shape::warp_packed>(
      gate.payload, gate.fp4_scales, up.payload, up.fp4_scales, n0, kInter, lg, lu);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    gemv::stage_swizzled<kHidden>(hidden + (slots[r] / Slots) * kHidden, sx + r * kHidden);
  }
  __syncthreads();
  float g[fp4_gemv::kSteps][Rows]{}, u[fp4_gemv::kSteps][Rows]{};
  fp4_gemv::consume_pass_pair<kHidden, Rows, 0, 3, kGroup, true>(lg, lu, sx, n0, kInter, g, u);
  fp4_gemv::PassLoads<tail> tg, tu;
  fp4_gemv::issue_pass_pair<kHidden, 3, tail, kGroup, kStream, Shape::warp_packed>(
      gate.payload, gate.fp4_scales, up.payload, up.fp4_scales, n0, kInter, tg, tu);
  fp4_gemv::consume_pass_pair<kHidden, Rows, 3, tail, kGroup, true>(tg, tu, sx, n0, kInter, g, u);
  fp4_gemv::group_reduce<Rows, G::lanes_per_row>(g[0]);
  fp4_gemv::group_reduce<Rows, G::lanes_per_row>(u[0]);
#pragma unroll
  for (int st = 0; st < fp4_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = fp4_gemv::owned_row<kHidden>(n0, st, mine);
    if (!mine || row >= kInter) continue;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      act[slots[r] * kInter + row] =
          slot_swiglu(Shape::rescale(g[st][r], gate), Shape::rescale(u[st][r], up), limit);
    }
  }
}

template <int Slots, bool kStream, class Shape>
__global__ void gate_pairs_kernel(const uint16_t* __restrict__ hidden, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ pairs, const MoeExpertView* __restrict__ views,
                                  uint16_t* __restrict__ act, float limit) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int p = blockIdx.y;
  if (p >= pairs[0]) return;
  const moe_pair::Tile t = moe_pair::tile_at<Slots>(pairs[1 + p], ids, views);
  if (t.slots[1] >= 0)
    gate_tile<2, Slots, kStream, Shape>(hidden, t.slots, t.expert, act, limit, sx);
  else
    gate_tile<1, Slots, kStream, Shape>(hidden, t.slots, t.expert, act, limit, sx);
}

template <int Rows, class Shape>
__device__ __forceinline__ void down_tile(const uint16_t* act, const int32_t* slots,
                                           const MoeExpertView& v, float* out, uint16_t* sx,
                                           int n0, const typename Shape::DownLoads& loads) {
  constexpr int kHidden = Shape::hidden, kInter = Shape::inter, kGroup = Shape::group;
#pragma unroll
  for (int r = 0; r < Rows; ++r)
    fp8_gemv::stage_activations<1>(act + slots[r] * kInter, kInter, kInter, sx + r * kInter);
  __syncthreads();
  float dots[fp4_gemv::kSteps][Rows];
  fp4_gemv::warp_row_dots_issued<kInter, Rows, kGroup, false, Shape::warp_packed>(loads, v.payload, v.fp4_scales, sx, n0, kHidden, dots);
#pragma unroll
  for (int st = 0; st < fp4_gemv::kSteps; ++st) {
    bool mine = false;
    const int row = fp4_gemv::owned_row<kInter>(n0, st, mine);
    if (!mine || row >= kHidden) continue;
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      fp4_gemv::store_dot(out + slots[r] * kHidden + row, Shape::rescale(dots[st][r], v));
  }
}

// The down projection needs the ordinary persistent kernel's one-tile
// lookahead. At these fixed dimensions both arrays start on 16-byte
// boundaries, with no partial payload tile or straddling piece.
template <class Shape>
__device__ inline void prefetch_down(const MoeExpertView& v, int n0) {
  using DownGeom = typename Shape::Down;
  constexpr int kInter = Shape::inter, kGroup = Shape::group;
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

template <int Slots, bool kStream, class Shape>
__global__ void down_pairs_kernel(const uint16_t* __restrict__ act, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ pairs, const MoeExpertView* __restrict__ views,
                                  float* __restrict__ out, int* __restrict__ counter) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  using DownGeom = typename Shape::Down;
  constexpr int kHidden = Shape::hidden, kInter = Shape::inter, kGroup = Shape::group;
  constexpr int kDownTiles = Shape::down_tiles;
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
    const moe_pair::Tile t = moe_pair::tile_at<Slots>(pairs[1 + cur / kDownTiles], ids, views);
    const auto& v = t.expert[2];
    typename Shape::DownLoads loads;
    fp4_gemv::issue_pass<kInter, 0, DownGeom::pass_chunks(0), kGroup, kStream, Shape::warp_packed>(
        v.payload, v.fp4_scales, n0, kHidden, loads);
    const int next = take();
    if (next < total) {
      const moe_pair::Tile ahead = moe_pair::tile_at<Slots>(pairs[1 + next / kDownTiles], ids, views);
      prefetch_down<Shape>(ahead.expert[2], (next % kDownTiles) * DownGeom::rows_per_block);
    }
    if (t.slots[1] >= 0)
      down_tile<2, Shape>(act, t.slots, v, out, sx, n0, loads);
    else
      down_tile<1, Shape>(act, t.slots, v, out, sx, n0, loads);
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

template <int Slots, bool kStream, class Shape>
void launch_pairs(const uint16_t* hidden, const int32_t* ids, const int32_t* pairs,
                  const MoeExpertView* views, uint16_t* act, float* out, int* tile_counter,
                  int tokens, float limit, cudaStream_t stream) {
  constexpr int kHidden = Shape::hidden, kInter = Shape::inter;
  constexpr int threads = fp8_gemv::kThreads;
  constexpr int rows = fp4_gemv::Geom<kHidden>::rows_per_block;
  constexpr int bytes = 2 * kInter * sizeof(uint16_t);
  static const int blocks = [] {
    int sms, device, per_sm;
    DGPP_CUDA_OK(cudaGetDevice(&device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    DGPP_CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, down_pairs_kernel<Slots, kStream, Shape>, threads, bytes));
    if (per_sm < 1) throw std::runtime_error("moe_fp4_pairs: the down kernel fits no block");
    return sms * per_sm;
  }();
  // A graph can replay with any routes, including all singletons.
  const dim3 grid((kInter + rows - 1) / rows, tokens * (Slots - 1));
  gate_pairs_kernel<Slots, kStream, Shape><<<grid, threads, 2 * kHidden * sizeof(uint16_t), stream>>>(
      hidden, ids, pairs, views, act, limit);
  DGPP_CUDA_OK(cudaGetLastError());
  down_pairs_kernel<Slots, kStream, Shape><<<blocks, threads, bytes, stream>>>(act, ids, pairs, views, out, tile_counter);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

MoePairKernel select_nvfp4_warp_pairs(int hidden, int inter, int top_k) {
  if (hidden != 2560 || top_k != 10) return nullptr;
  // At width 320 a verify often visits the same expert more than
  // twice. Keep its lines cached for the next pair or singleton.
  if (inter == 320) return &launch_pairs<11, false, PairShape<2560, 320, kFp4Group, true>>;
  if (inter == 640) return &launch_pairs<11, true, PairShape<2560, 640, kFp4Group, true>>;
  return nullptr;
}

MoePairKernel select_moe_fp4_pairs(int tokens, int routed, int hidden, int inter, int group) {
  if (group == kMxfp4Group && hidden == 5120 && inter == 576) {
    // The shorter target batches leave cache space for the shared
    // expert. Longer runs of the same expert benefit from ordinary loads.
    using Flash = PairShape<5120, 576, kMxfp4Group>;
    if (routed == 3) return &launch_pairs<4, false, Flash>;
    if (routed == 6 && tokens <= 32) return &launch_pairs<7, true, Flash>;
    if (routed == 6) return &launch_pairs<7, false, Flash>;
  }
  if (group == kFp4Group && hidden == 4096 && routed == 8) {
    if (inter == 320) return &launch_pairs<9, false, PairShape<4096, 320, kFp4Group>>;
    if (inter == 512) return &launch_pairs<9, true, PairShape<4096, 512, kFp4Group>>;
    if (inter == 1024) {
      using Wide = PairShape<4096, 1024, kFp4Group>;
      if (tokens <= 4) return &launch_pairs<9, true, Wide>;
      return &launch_pairs<9, false, Wide>;
    }
  }
  if (group == kFp4Group && hidden == 2560 && routed == 10 && inter == 640)
    return &launch_pairs<11, true, PairShape<2560, 640, kFp4Group>>;
  return nullptr;
}

}  // namespace dgpp
