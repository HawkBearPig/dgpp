// Measure the response of a complete speculative step to independent reads.
// Every deployment rank runs the same rotation. No serving graph is cloned.
#pragma once

#include "trace_clock.cuh"

namespace progress {
constexpr int kArms = 7, kCalls = kMaxBurstSteps * (1 + 2 * kArms);
const int kSteps = scalar_burst_steps();
constexpr int kBlocks = 32, kThreads = 128, kVectors = 4 * kThreads;
constexpr int kChunks = 1 << 17;  // 1 GiB, well beyond cache.
constexpr unsigned kPattern = 0xa5a5a5a5u;
struct Record {
  Tick start, finish;
  unsigned batches, errors;
};
__device__ unsigned started[kCalls], stop[kCalls];

inline int arm(int step) {
  const int burst = step / kSteps - 1;
  if (burst < 0) return 0;
  const int offset = burst < kArms ? burst : 2 * kArms - 1 - burst;
  return (step % kSteps + offset) % kArms;
}

#ifdef DGPP_HY41_WINDOWS
extern "C" cudaError_t hy41_windows_address(void**);
__device__ unsigned* state;
inline int blocks(int a) { return a ? 8 : 0; }
constexpr const char* kTag = "WINDOWS";
#else
constexpr const char* kTag = "FILL";
inline int blocks(int a) { return a == 0 ? 0 : a <= 2 ? 2 : a <= 4 ? 8 : kBlocks; }
#endif

__global__ void reader(Record* log, int step, const uint4* data, int mode) {
  const Tick launch = now();
  while (!__syncthreads_or(!threadIdx.x && (atomicAdd(&started[step], 0u) ||
                                            now() - launch > 200000000)))
    __nanosleep(100);
  const Tick first = now();
  unsigned errors = 0, n = 0;
  for (;;) {
    // Identical grid, registers and synchronization in the resident control.
#ifdef DGPP_HY41_WINDOWS
    // One decision per 8 KiB issue, even if the exchange ends mid-batch.
    unsigned active = !threadIdx.x ? atomicAdd(state, 0u) & 65535u : 0;
    const bool select = (mode == 2 && active) || (mode == 3 && (active & 0xffu)) ||
                        (mode == 4 && (active & 0xff00u)) || (mode == 5 && !active) || mode == 6;
    bool read = __syncthreads_or(!threadIdx.x && select);
#else
    bool read = !(mode & 1);
#endif
    if (read) {
      const unsigned chunk = (blockIdx.x + n * gridDim.x) & (kChunks - 1);
      const auto* p = data + chunk * kVectors + threadIdx.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 x = __ldcg(p + j * kThreads);
        errors |= (x.x ^ kPattern) | (x.y ^ kPattern) | (x.z ^ kPattern) | (x.w ^ kPattern);
      }
      ++n;
    } else {
      __nanosleep(512);
    }
    if (__syncthreads_or(!threadIdx.x && (atomicAdd(&stop[step], 0u) ||
                                          now() - launch > 200000000)))
      break;
  }
  const int bad = __syncthreads_or(errors != 0);
  if (!threadIdx.x) log[blockIdx.x] = {first, now(), n, unsigned(bad)};
}

inline Record* records;
inline uint4* data;
inline cudaStream_t stream;
inline cudaEvent_t start;

inline void init() {
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
  CUDA_CHECK(cudaMalloc(&records, kCalls * kBlocks * sizeof(Record)));
  constexpr size_t bytes = size_t(kChunks) * kVectors * sizeof(uint4);
  CUDA_CHECK(cudaMalloc(&data, bytes));
  CUDA_CHECK(cudaMemset(data, 0xa5, bytes));
  unsigned zeros[kCalls]{};
  CUDA_CHECK(cudaMemcpyToSymbol(started, zeros, sizeof(zeros)));
  CUDA_CHECK(cudaMemcpyToSymbol(stop, zeros, sizeof(zeros)));
#ifdef DGPP_HY41_WINDOWS
  void* ptr = nullptr;
  CUDA_CHECK(hy41_windows_address(&ptr));
  CUDA_CHECK(cudaMemcpyToSymbol(state, &ptr, sizeof(ptr)));
#endif
  cudaFuncAttributes attr;
  CUDA_CHECK(cudaFuncGetAttributes(&attr, reader));
}

inline void launch(cudaStream_t s, int step) {
  CHECK_REPLAY(step >= 0 && step < kSteps * (1 + 2 * kArms));
  int a = arm(step);
  if (!a) return;
  CUDA_CHECK(cudaEventRecord(start, s));
  CUDA_CHECK(cudaStreamWaitEvent(stream, start));
  reader<<<blocks(a), kThreads, 0, stream>>>(records + step * kBlocks, step, data, a);
  CUDA_CHECK(cudaGetLastError());
}

inline void dump(int rank, int step) {
  const int a = arm(step), count = blocks(a);
  Record h[kBlocks];
  if (count)
    CUDA_CHECK(cudaMemcpy(h, records + step * kBlocks, count * sizeof(Record),
                          cudaMemcpyDeviceToHost));
  std::string line;
  for (int i = 0; i < count; ++i) {
    CHECK_REPLAY(!h[i].errors);
    line += " " + std::to_string(h[i].start) + " " + std::to_string(h[i].finish) +
            " " + std::to_string(h[i].batches);
  }
  fprintf(stderr, "%s %d %d %d %d%s\n", kTag, rank, step, a, count, line.c_str());
}

inline void finish() {
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaFree(records));
  CUDA_CHECK(cudaFree(data));
}
}  // namespace progress
