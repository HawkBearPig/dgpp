#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "models/hy41/image_positions.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {
namespace {
__device__ int4& cell(PositionPages pages, int slot, int pos) {
  const int block = pages.table[slot * pages.blocks + pos / kBlock];
  return reinterpret_cast<int4*>(pages.axes)[block * kBlock + pos % kBlock];
}

// Read the predecessor of the span once per thread, never a row being
// produced by this launch. Graph replays can remap the request slots.
__global__ void text_kernel(PositionPages pages, const int32_t* spans, int start, int length) {
  dgpp_pdl_wait();
  if (spans) {
    start = spans[2 * blockIdx.x];
    length = spans[2 * blockIdx.x + 1];
  }
  if (int(threadIdx.x) >= length) return;
  const int pos = int(pages.positions[start]);
  if (pos < 0) return;
  const int slot = pages.requests[start];
  const int base = pos ? cell(pages, slot, pos - 1).w : 0;
  for (int i = threadIdx.x; i < length; i += blockDim.x) {
    if (pages.positions[start + i] < 0) continue;
    const int t = base + i;
    cell(pages, slot, pos + i) = make_int4(t, t, t, t + 1);
  }
}

__global__ void grid_kernel(PositionPages pages, int start, int length, int first, int height,
                            int width) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= length) return;
  const int pos = int(pages.positions[start]);
  const int slot = pages.requests[start];
  // A cut inside the image resumes at its original temporal coordinate.
  const auto previous = pos ? cell(pages, slot, pos - 1) : make_int4(0, 0, 0, 0);
  const int t = first ? previous.x : previous.w;
  const int index = first + i;
  const int next = index + 1 == height * width ? t + max(height, width) : t;
  cell(pages, slot, pos + i) = make_int4(t, t + index / width, t + index % width, next);
}
}  // namespace

void text_positions(PositionPages pages, const int32_t* spans, int count, cudaStream_t stream) {
  text_kernel<<<count, 128, 0, stream>>>(pages, spans, 0, 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

void fragment_positions(PositionPages pages, int start, int length, int first_cell, int height,
                        int width, cudaStream_t stream) {
  if (!length) return;
  if (height)
    grid_kernel<<<(length + 127) / 128, 128, 0, stream>>>(pages, start, length, first_cell, height,
                                                          width);
  else
    text_kernel<<<1, 128, 0, stream>>>(pages, nullptr, start, length);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp::hy41
