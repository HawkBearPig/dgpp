// Private graph replacement for the 2–4 row Hy4.1 sigmoid router.
#pragma once

#include "common/dtypes.hpp"
#include "replay_graph.cuh"

namespace hy41_router_study {
constexpr int kHidden = 3072, kExperts = 512, kWarps = 4;
constexpr int kStride = kHidden / 8, kSteps = kStride / 32;
static_assert(kSteps == 12);

// Keep the explicit loads on their respective sides of the programmatic
// wait. In particular the normalized input is still being written by HC.
__device__ __forceinline__ uint4 vector_at(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ float component(uint4 v, int j) {
  const unsigned pair = j < 4 ? (j < 2 ? v.x : v.y) : (j < 6 ? v.z : v.w);
  return dgpp::bf16_bits_to_float(uint16_t(pair >> (16 * (j & 1))));
}

// Mirror grouped_router_dots_kernel<kRouterSigmoid,4,1,4,4> in moe.cu.
// Each warp reads one complete expert row. Both controls retain precisely
// the same 12 vectors per lane and differ only in placement of the wait.
template <bool Early>
__device__ __forceinline__ void dots(
    const uint16_t* hidden, const uint16_t* gate, const float* bias,
    float* scores, float* biased, int tokens) {
  const int lane = threadIdx.x % 32;
  const int expert = blockIdx.x * kWarps + threadIdx.x / 32;
  const auto* row = reinterpret_cast<const uint4*>(gate) + expert * kStride;
  if constexpr (!Early) dgpp_pdl_wait();
  uint4 weight[kSteps];
#pragma unroll
  for (int i = 0; i < kSteps; ++i)
    weight[i] = vector_at(row + lane + 32 * i);
  if constexpr (Early) dgpp_pdl_wait();

  float dot[4]{};
#pragma unroll
  for (int i = 0; i < kSteps; ++i) {
    uint4 input[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int offset = min(r, tokens - 1) * kStride + lane + 32 * i;
      input[r] = vector_at(reinterpret_cast<const uint4*>(hidden) + offset);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float w = component(weight[i], j);
#pragma unroll
      for (int r = 0; r < 4; ++r)
        dot[r] = __fmaf_rn(component(input[r], j), w, dot[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    float d = dot[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      d += __shfl_xor_sync(0xffffffffu, d, off);
    if (!lane && r < tokens) {
      const float score = 1.0f / (1.0f + expf(-d));
      scores[r * kExperts + expert] = score;
      biased[r * kExperts + expert] = score + bias[expert];
    }
  }
}

template <bool Early>
__global__ __launch_bounds__(32 * kWarps) void register_router(
    const uint16_t* hidden, const uint16_t* gate, const float* bias,
    float* scores, float* biased, int tokens, int, int) {
  dgpp_pdl_preamble();
  dots<Early>(hidden, gate, bias, scores, biased, tokens);
}

// One compiled kernel and allocation for all three controls. In Hold,
// park before reading weights. All paths still wait before reading HC.
__global__ __launch_bounds__(32 * kWarps) void controlled_router(
    const uint16_t* hidden, const uint16_t* gate, const float* bias,
    float* scores, float* biased, int tokens, int, int, int hold) {
  dgpp_pdl_preamble();
  if (hold) dgpp_pdl_wait();
  dots<true>(hidden, gate, bias, scores, biased, tokens);
}

// The caller identifies the original kernel and its HC predecessor.
// Preserve the captured parameter array, launch geometry and output layout.
inline void replace(cudaKernelNodeParams& h, int rows, bool early) {
  CHECK_REPLAY(rows >= 2 && rows <= 4 && h.func && h.kernelParams && !h.extra &&
               !h.sharedMemBytes && h.gridDim.x == kExperts / kWarps &&
               h.gridDim.y == 1 && h.gridDim.z == 1 && h.blockDim.x == 32 * kWarps &&
               h.blockDim.y == 1 && h.blockDim.z == 1);
  for (int i = 0; i < 8; ++i) CHECK_REPLAY(h.kernelParams[i]);
  CHECK_REPLAY(argument<int>(h, 5) == rows && argument<int>(h, 6) == kHidden &&
               argument<int>(h, 7) == kExperts);
  for (int i = 0; i < 5; ++i) {
    const auto* ptr = argument<const void*>(h, i);
    const size_t alignment = i < 2 ? alignof(uint4) : alignof(float);
    CHECK_REPLAY(ptr && !(reinterpret_cast<uintptr_t>(ptr) % alignment));
    for (int j = 0; j < i; ++j) CHECK_REPLAY(ptr != argument<const void*>(h, j));
  }
  h.func = early ? reinterpret_cast<void*>(register_router<true>)
                 : reinterpret_cast<void*>(register_router<false>);
}
}  // namespace hy41_router_study
