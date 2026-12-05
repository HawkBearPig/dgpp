#include "kernels/padding.hpp"
#include <stdexcept>
#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
__global__ void zero_padding_rows_bf16_kernel(const int64_t* __restrict__ pos,
                                             uint16_t* __restrict__ out,
                                             int hidden) {
  dgpp_pdl_wait();
  const int t = blockIdx.x;
  if (pos[t] >= 0) return;
  uint16_t* row = out + static_cast<size_t>(t) * hidden;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) row[h] = 0;
}

void zero_padding_rows_bf16(uint16_t* out, const int64_t* pos, int tokens,
                           int hidden, cudaStream_t stream) {
  if (tokens <= 0 || hidden <= 0) return;
  if (out == nullptr || pos == nullptr)
    throw std::invalid_argument("zero_padding_rows_bf16: null buffer");
  zero_padding_rows_bf16_kernel<<<unsigned(tokens), 256, 0, stream>>>(
      pos, out, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
