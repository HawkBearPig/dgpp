#include "kernels/padding.hpp"
#include <stdexcept>
#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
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

__global__ void add_live_rows_bf16_kernel(uint16_t* routed, const uint16_t* shared, const int64_t* positions,
                                          int width) {
  dgpp_pdl_wait();
  const int h = blockIdx.x * blockDim.x + threadIdx.x;
  if (h >= width) return;
  const size_t i = static_cast<size_t>(blockIdx.y) * width + h;
  routed[i] = positions[blockIdx.y] < 0 ? 0 : float_to_bf16_bits(bf16_bits_to_float(routed[i]) +
                                                                bf16_bits_to_float(shared[i]));
}

void add_live_rows_bf16(uint16_t* routed, const uint16_t* shared, const int64_t* positions,
                        int tokens, int width, cudaStream_t stream) {
  if (tokens <= 0 || width <= 0) return;
  if (!routed || !shared || !positions) throw std::invalid_argument("add_live_rows_bf16: null buffer");
  add_live_rows_bf16_kernel<<<dim3((width + 255) / 256, tokens), 256, 0, stream>>>(routed, shared, positions, width);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
