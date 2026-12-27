#include "kernels/glm_expert_prefetch.hpp"

#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "models/moe.hpp"

namespace dgpp {
namespace {
// Rank by total first-visit router mass across live verification rows.
// One warp, two candidates per lane. Break ties by expert ID.
__global__ void rank_experts(const int32_t* ids, const float* weights, const int64_t* pos,
                             int rows, int count, GlmExpertHints* dst) {
  dgpp_pdl_wait();
  __shared__ int expert[64];
  __shared__ float mass[64];
  const int lane = threadIdx.x;
  for (int j = lane; j < 64; j += 32) {
    const bool live = j < rows * 8 && pos[j / 8] >= 0;
    expert[j] = live ? ids[j] : -1;
    mass[j] = live ? weights[j] : 0.f;
  }
  __syncwarp();
  uint64_t key[2] = {};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int e = expert[lane + i * 32];
    if (e >= 0 && e < 256) {
      float sum = 0.f;
      for (int j = 0; j < rows * 8; ++j)
        if (expert[j] == e) sum += mass[j];
      key[i] = (uint64_t(__float_as_uint(sum)) << 32) | (256 - e);
    }
  }
  for (int i = 0; i < 4; ++i) {
    uint64_t best = key[0] > key[1] ? key[0] : key[1];
    if (i < count) {
#pragma unroll
      for (int offset = 16; offset; offset >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffff, best, offset);
        if (other > best) best = other;
      }
    }
    if (lane == 0) dst->ids[i] = i < count && best ? 256 - int(best & 511) : -1;
    if (key[0] == best) key[0] = 0;
    if (key[1] == best) key[1] = 0;
  }
}

// One 1.5 MiB TP4 matrix per projection. Interleave gate and up reads
// on the low-priority stream. No writes to activations or model state.
constexpr int kBytes = 6144 * 512 / 2;
__device__ uint32_t prefetch_sink;

template <int count>
__global__ void read_experts(const GlmExpertHints* hints, const MoeExpertView* table) {
  dgpp_pdl_wait();
  const int plane = blockIdx.x % (2 * count);
  const int id = hints->ids[plane / 2];
  if (id < 0 || id >= 256) return;
  const auto& v = table[3 * id + plane % 2];
  if (v.exl3_bits != 4 || v.exl3_cols != 6144 || v.exl3_rows != 512) return;
  const uint4* base = reinterpret_cast<const uint4*>(v.payload);
  constexpr int stride = 256 * (16 / (2 * count));
  uint32_t fold = 0;
#pragma unroll 2
  for (int i = blockIdx.x / (2 * count) * 256 + threadIdx.x;
       i < kBytes / int(sizeof(uint4)); i += stride) {
    const uint4 value = __ldcg(base + i);
    fold ^= value.x ^ value.y ^ value.z ^ value.w;
  }
  // An observable sink keeps ptxas from deleting these otherwise dead loads.
  if (fold == 0x9e3779b9u) atomicAdd(&prefetch_sink, 1u);
}
}  // namespace

void glm_rank_experts(const int32_t* ids, const float* weights, const int64_t* positions,
                      int rows, int count, GlmExpertHints* dst, cudaStream_t stream) {
  if (rows < 1 || rows > 8 || (count != 2 && count != 4) || !ids || !weights || !positions || !dst)
    throw std::invalid_argument("invalid GLM expert ranking shape");
  rank_experts<<<1, 32, 0, stream>>>(ids, weights, positions, rows, count, dst);
  DGPP_CUDA_OK(cudaGetLastError());
}

bool GlmExpertPrefetch::issue(WeightPrefetcher& prefetch, cudaStream_t main) const {
  if (!table || !hints || (count != 2 && count != 4)) return false;
  return prefetch.try_light_window(main, 2 * count * kBytes, [&](cudaStream_t side) {
    if (count == 2)
      read_experts<2><<<16, 256, 0, side>>>(hints, table);
    else
      read_experts<4><<<16, 256, 0, side>>>(hints, table);
    DGPP_CUDA_OK(cudaGetLastError());
  });
}
}  // namespace dgpp
