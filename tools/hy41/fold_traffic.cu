// Check which requests appear in the same L2 counters used for the live
// graph. Each input covers one 384 KiB mixer. The second pass follows
// immediately on the same stream and touches every byte of that mixer.
#include "common/cuda_check.hpp"

namespace {
constexpr int Lines = 8*4*3072/32;
constexpr int Tiles = 4096;
constexpr int Vectors = Lines*8;
constexpr size_t Bytes = size_t(Tiles)*Vectors*sizeof(uint4);
__device__ unsigned checks[Vectors/32];

__global__ void prefetch(const uint4* src) {
  const int line = blockIdx.x*blockDim.x + threadIdx.x;
  asm volatile("prefetch.global.L2 [%0];" : : "l"(src + line*8));
}

__global__ void demand(const uint4* src) {
  const int i = blockIdx.x*blockDim.x + threadIdx.x;
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src+i));
  // ptxas can eliminate an unused load even when the source PTX is
  // volatile inline assembly. Check all 128 bits and publish one word
  // per warp into a small fixed array.
  unsigned value = __reduce_add_sync(0xffffffff, v.x+v.y+v.z+v.w);
  if (!(i%32)) checks[i/32] = value;
}

// 0 idle, 1 demand, 2 prefetch, 3 demand then demand, 4 prefetch
// then demand. Launch whole kernels so every line has the same consumer.
void sweep(uint4* src, int mode) {
  for (int tile = 0; tile < Tiles && mode; ++tile) {
    auto* ptr = src + tile*Vectors;
    if (mode == 2 || mode == 4) prefetch<<<3, 1024>>>(ptr);
    else demand<<<Vectors/256, 256>>>(ptr);
    if (mode >= 3) demand<<<Vectors/256, 256>>>(ptr);
  }
  DGPP_CUDA_OK(cudaDeviceSynchronize());
}
}  // namespace

int main() {
  uint4* src = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&src, Bytes));
  DGPP_CUDA_OK(cudaMemset(src, 0x5a, Bytes));
  sweep(src, 4);
  unsigned check[Vectors/32];
  DGPP_CUDA_OK(cudaMemcpyFromSymbol(check, checks, sizeof(check)));
  for (auto value : check) if (value != 128u*0x5a5a5a5au) return 1;
  std::printf("READY %zu\n", Bytes);
  std::fflush(stdout);
  int mode;
  while (std::scanf("%d", &mode) == 1) {
    if (mode < 0 || mode > 4) return 1;
    sweep(src, mode);
    std::printf("COMPLETE %d\n", mode);
    std::fflush(stdout);
  }
  DGPP_CUDA_OK(cudaFree(src));
}
