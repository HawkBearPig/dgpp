// Delayed predecessor for residual_pair_check.cpp.
#include <cuda_runtime.h>
#include <initializer_list>
#include "kernels/pdl.cuh"

namespace {
__device__ __forceinline__ unsigned long long read_ns() {
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  return v;
}

__global__ void hold(unsigned ns, const uint4* source, uint4* target, int count) {
  dgpp_pdl_wait();
  dgpp_pdl_release();
  const auto end = read_ns() + ns;
  while (read_ns() < end) {}
  for (int i = threadIdx.x; i < count; i += blockDim.x) target[i] = source[i];
}
}  // namespace

void* hy41_hold_kernel() { return reinterpret_cast<void*>(hold); }
void hy41_hold(unsigned ns, cudaStream_t stream, const void* src, void* dst, int bytes) {
  hold<<<1, 32, 0, stream>>>(ns, static_cast<const uint4*>(src), static_cast<uint4*>(dst),
                            bytes / sizeof(uint4));
}

namespace {
// Same 4096 dependent FMAs with two different instruction footprints.
// Reserve more than half the shared memory to spread CTAs over the GPU.
template<bool Wide>
__global__ void instruction_stream(float x, float* sink) {
  dgpp_pdl_wait();
#pragma unroll 1
  for (int block = 0; block < (Wide ? 1 : 512); ++block) {
#pragma unroll
    for (int i = 0; i < (Wide ? 4096 : 8); ++i)
      x = __fmaf_rn(x, x, 0.125f);
  }
  if (!threadIdx.x) sink[blockIdx.x] = x;
}

__global__ void data_stream(const uint4* p, int n, unsigned* sink) {
  dgpp_pdl_wait();
  unsigned x = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    const uint4 a = __ldcg(p + i);
    x ^= a.x ^ a.w;
  }
  if (x == 0x9e3779b9) atomicXor(sink, x);
}
}  // namespace

cudaError_t hy41_pressure_init(int sms, int shared) {
  for (auto kernel : {instruction_stream<false>, instruction_stream<true>}) {
    auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (status != cudaSuccess) return status;
    int active = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 32, shared);
    if (status != cudaSuccess) return status;
    if (active != 1 || !sms) return cudaErrorInvalidConfiguration;
  }
  return cudaSuccess;
}

void hy41_pressure_read(const void* data, int bytes, void* sink, cudaStream_t stream) {
  data_stream<<<128, 256, 0, stream>>>(static_cast<const uint4*>(data), bytes / sizeof(uint4),
                                      static_cast<unsigned*>(sink));
}

void hy41_pressure_code(int sms, int shared, bool wide, void* sink, cudaStream_t stream) {
  if (wide)
    instruction_stream<true><<<sms, 32, shared, stream>>>(0.1f, static_cast<float*>(sink));
  else
    instruction_stream<false><<<sms, 32, shared, stream>>>(0.1f, static_cast<float*>(sink));
}
