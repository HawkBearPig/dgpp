#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "models/hy41/dfly_session.hpp"

namespace dgpp::hy41 {
namespace {
__global__ void hidden_kernel(const uint4* hidden, uint4* pages, const int32_t* req_ids,
                              const int64_t* positions, const int32_t* tables, int blocks,
                              int width) {
  dgpp_pdl_wait();
  const int row = blockIdx.x;
  const int pos = int(positions[row]);
  if (pos < 0) return;
  const int block = tables[req_ids[row] * blocks + pos / kBlock];
  const size_t offset = size_t(block * kBlock + pos % kBlock) * width;
  for (int i = threadIdx.x; i < width; i += blockDim.x) pages[offset + i] = hidden[row * width + i];
}
}  // namespace

void save_hidden(const B* hidden, B* pages, const int32_t* req_ids, const int64_t* positions,
                 const int32_t* tables, int blocks, int rows, int width, cudaStream_t stream) {
  hidden_kernel<<<rows, 128, 0, stream>>>(reinterpret_cast<const uint4*>(hidden),
                                          reinterpret_cast<uint4*>(pages), req_ids, positions,
                                          tables, blocks, width / 8);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp::hy41
