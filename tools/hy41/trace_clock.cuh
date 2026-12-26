// GPU pulse train used by both the plain and speculative phase traces.
#pragma once

#include <time.h>

#include "replay_graph.cuh"

namespace {
using Tick = unsigned long long;
constexpr int kPulses = 8;
constexpr int kBlocks = 2048, kThreads = 128;
constexpr size_t kBytes = kBlocks * kThreads * 16 * sizeof(uint4);

__device__ __forceinline__ Tick now() {
  Tick value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}
__global__ void stamp(Tick* result) { *result = now(); }

__global__ void pause_reads(int delay) {
  Tick t = now();
  while (now() - t < delay) __nanosleep(200);
}
__device__ unsigned guard[kBlocks * kThreads];
__global__ void read_pulse(const uint4* p) {
  unsigned x = blockIdx.x * kThreads + threadIdx.x;
  unsigned fold = 0;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    auto v = __ldcg(p + x + j * kBlocks * kThreads);
    fold ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  guard[x] = fold;
}
Tick wall() {
  timespec ts;
  CHECK_REPLAY(clock_gettime(CLOCK_REALTIME, &ts) == 0);
  return Tick(ts.tv_sec) * 1000000000ull + ts.tv_nsec;
}
struct TraceClock {
  uint4* data = nullptr;

  TraceClock() {
    CUDA_CHECK(cudaMalloc(&data, kBytes));
    CUDA_CHECK(cudaMemset(data, 0xc1, kBytes));
  }
  TraceClock(const TraceClock&) = delete;
  TraceClock& operator=(const TraceClock&) = delete;
  ~TraceClock() { CUDA_CHECK(cudaFree(data)); }

  // A known pattern of busy and idle periods aligns PM sampling to the
  // device clock at both ends. Keep the pulses outside the timed graph.
  void train(cudaStream_t s, Tick* pulses) {
    for (int i = 0; i < kPulses; i++) {
      pause_reads<<<1, 1, 0, s>>>(300000 + i * 40000);
      stamp<<<1, 1, 0, s>>>(pulses + 2 * i);
      read_pulse<<<kBlocks, kThreads, 0, s>>>(data);
      stamp<<<1, 1, 0, s>>>(pulses + 2 * i + 1);
    }
    pause_reads<<<1, 1, 0, s>>>(400000);
  }
  template <class Trace>
  void calibrate(cudaStream_t s, int rank, int rows, Trace* trace) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    Tick low = 0, high = ~Tick{};
    for (int i = 0; i < 12; i++) {
      Tick start = wall();
      stamp<<<1, 1, 0, s>>>(&trace->start);
      CUDA_CHECK(cudaStreamSynchronize(s));
      Tick end = wall();
      low = std::max(low, start - trace->start);
      high = std::min(high, end - trace->start);
    }
    fprintf(stderr, "CALIBRATE %d %d %d %llu %llu\n", rank, rows, trace->call, low, high);
    train(s, trace->pulses);
  }
};
}  // namespace
