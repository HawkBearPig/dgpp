// Bandwidth control for glm_loop_expert_check. The synthetic tile table
// holds gate, up and down consecutively, each 1.5 MiB per expert.
#include <cuda_runtime.h>

#include <cstdint>

#include "common/cuda_check.hpp"

namespace {
constexpr int kThreads = 256;
constexpr int kLoads = 16;
constexpr int kChunk = kThreads * kLoads;
constexpr int kMatrix = 6144 * 512 / 2 / sizeof(uint4);
constexpr int kBlocks = 2 * kMatrix / kChunk;
static_assert(kBlocks * kChunk == 2 * kMatrix);

__global__ void read_gate_up(const uint4* tiles, const int32_t* experts, uint32_t* sink) {
  const int expert = experts[blockIdx.y];
  const auto* base = tiles + expert * (3 * kMatrix) + (blockIdx.x) * kChunk;
  uint32_t sum = 0;
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    const uint4 v = base[i * kThreads + threadIdx.x];
    sum ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  sum = __reduce_xor_sync(0xffffffff, sum);
  if ((threadIdx.x & 31) == 0) sink[((blockIdx.y * gridDim.x + blockIdx.x) * kThreads + threadIdx.x) / 32] = sum;
}
}  // namespace

void glm_loop_read_gate_up(const uint8_t* tiles, const int32_t* experts, int count, uint32_t* sink, int pair_bits) {
  static_assert(kBlocks % 8 == 0);
  read_gate_up<<<dim3(kBlocks / 8 * pair_bits, count), kThreads>>>(reinterpret_cast<const uint4*>(tiles), experts, sink);
  DGPP_CUDA_OK(cudaGetLastError());
}
