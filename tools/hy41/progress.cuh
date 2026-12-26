// Isolated TP4 diagnostic. Keep a single warp on an independent stream
// during each launch. Compare instruction progress to device time and
// SM cycles without subtracting cycle counters from different SMs.
#pragma once

#include "trace_clock.cuh"

namespace progress {
constexpr int kMarks = 32768;
const int kSteps = 4 * scalar_burst_steps();
constexpr int kLines = 1 << 20, kWords = 32;

struct Mark {
  Tick time, cycles;
  unsigned arithmetic, read;
};
struct Series {
  int count;
  unsigned first_sm, last_sm, value;
  Mark marks[kMarks];
};
__device__ unsigned stop[4 * kMaxBurstSteps];

__device__ __forceinline__ unsigned sm() {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

__global__ void observe(Series* series, int step, const unsigned* probe) {
  unsigned value = step + 1;
  series->first_sm = sm();
  int count = 0;
  const Tick start = now();
  do {
    const Tick time = now(), cycles = clock64();
    // Serial arithmetic makes time spent unable to issue instructions
    // visible even when clock64 continues to advance.
#pragma unroll 1
    for (int i = 0; i < 32; ++i) {
#pragma unroll
      for (int j = 0; j < 64; ++j)
        asm volatile("mad.lo.u32 %0, %0, 1664525, 1013904223;" : "+r"(value));
    }
    // A different 128-byte line each time. The odd multiplier permutes
    // the probe region. A dependent check forces the load to finish
    // before the second timestamp. Inspect both intervals separately.
    const Tick before = now();
    const unsigned line = ((step * kMarks + count) * 65537u) & (kLines - 1);
    if (__ldcg(probe + line * kWords) != 0xa5a5a5a5u) __trap();
    const Tick after = now();
    series->marks[count++] = {time, cycles, unsigned(before - time), unsigned(after - before)};
  } while (!atomicAdd(&stop[step], 0u) && now() - start < 200000000 && count < kMarks);
  series->last_sm = sm();
  series->count = count;
  series->value = value;
}

inline Series* data;
inline unsigned* probe;
inline cudaStream_t stream;
inline cudaEvent_t start;

inline void init() {
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
  CUDA_CHECK(cudaMalloc(&data, kSteps * sizeof(Series)));
  CUDA_CHECK(cudaMalloc(&probe, kLines * kWords * sizeof(unsigned)));
  CUDA_CHECK(cudaMemset(probe, 0xa5, kLines * kWords * sizeof(unsigned)));
  unsigned zeros[4 * kMaxBurstSteps]{};
  CUDA_CHECK(cudaMemcpyToSymbol(stop, zeros, sizeof(zeros)));
  cudaFuncAttributes attr;
  CUDA_CHECK(cudaFuncGetAttributes(&attr, observe));
}

inline void launch(cudaStream_t s, int step) {
  CHECK_REPLAY(step >= 0 && step < kSteps);
  // First graph launch can include one-time CUDA initialization.
  if (!step) return;
  CUDA_CHECK(cudaEventRecord(start, s));
  CUDA_CHECK(cudaStreamWaitEvent(stream, start));
  observe<<<1, 1, 0, stream>>>(data + step, step, probe);
  CUDA_CHECK(cudaGetLastError());
}

inline void dump(int rank, int step) {
  if (!step) return;
  auto h = std::make_unique<Series>();
  CUDA_CHECK(cudaMemcpy(h.get(), data + step, sizeof(Series), cudaMemcpyDeviceToHost));
  CHECK_REPLAY(h->count > 0 && h->count <= kMarks);
  std::string line;
  for (int i = 0; i < h->count; ++i) {
    const auto& m = h->marks[i];
    line += " " + std::to_string(m.time) + " " + std::to_string(m.cycles) +
            " " + std::to_string(m.arithmetic) + " " + std::to_string(m.read);
  }
  fprintf(stderr, "PROGRESS %d %d %u %u %d%s\n", rank, step, h->first_sm,
          h->last_sm, h->count, line.c_str());
}

inline void finish() {
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaFree(data));
  CUDA_CHECK(cudaFree(probe));
}
}  // namespace progress
