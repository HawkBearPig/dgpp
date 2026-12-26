#include <type_traits>

#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "kernels/sink_attn_tc.cuh"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {
namespace {

// A block streams contiguous 64-column slices of the activation and
// projection, retaining a 128-row by 64-column output tile. Four warps
// split the tile 2 by 2. Match MMA GEMV's K permutation
// exactly. Lane t in each quad consumes columns 16t..16t+15 in groups
// of four. Alternating the 8-value subtiles of odd shared rows avoids
// a bank conflict between adjacent quads.
template <typename T>
__global__ __launch_bounds__(128) void dense_tile_kernel(const B* x, const B* w, T* out, int m,
                                                         int n, int k, int out_stride) {
  dgpp_pdl_wait();
  constexpr int M = 128, N = 64, K = 64, stride = K;
  __shared__ __align__(16) B stage[2][M + N][stride];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int m0 = blockIdx.y * M, n0 = blockIdx.x * N;
  auto fetch = [&](int offset, int buf) {
    const int pos = offset + t % 8 * 8;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      const int r = i * 16 + t / 8;
      const auto dst = unsigned(__cvta_generic_to_shared(&stage[buf][r][((t % 8) ^ (r % 2)) * 8]));
      const B* src = (i < 8 ? x + (m0 + r) * k : w + (n0 + r - M) * k) + pos;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :
                   : "r"(dst), "l"(src), "r"((i < 8 ? m0 + r < m : n0 + r - M < n) ? 16 : 0)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
  };
  fetch(0, 0);
  float acc[4][4][4] = {};
  for (int base = 0; base < k; base += K) {
    const int buf = (base / K) & 1;
    asm volatile("cp.async.wait_group 0;" : : : "memory");
    __syncthreads();
    if (base + K < k) fetch(base + K, buf ^ 1);
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      uint4 a[4][2], b[4];
      const int r = lane / 4, col = (lane % 4 * 2 + (u ^ (r & 1))) * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int v = 0; v < 2; ++v)
          a[i][v] =
              *reinterpret_cast<const uint4*>(stage[buf][warp / 2 * 64 + i * 16 + v * 8 + r] + col);
        b[i] = *reinterpret_cast<const uint4*>(stage[buf][M + warp % 2 * 32 + i * 8 + r] + col);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t a0[4] = {a[i][0].x, a[i][1].x, a[i][0].y, a[i][1].y};
          const uint32_t a1[4] = {a[i][0].z, a[i][1].z, a[i][0].w, a[i][1].w};
          const uint32_t b0[2] = {b[j].x, b[j].y}, b1[2] = {b[j].z, b[j].w};
          sink_tc::mma_bf16_16816(acc[i][j], a0, b0);
          sink_tc::mma_bf16_16816(acc[i][j], a1, b1);
        }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const int row = m0 + warp / 2 * 64 + i * 16 + part * 8 + lane / 4;
      if (row < m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int col = n0 + warp % 2 * 32 + j * 8 + lane % 4 * 2;
          if (col < n) {
            T* y = out + int64_t(row) * out_stride + col;
            if constexpr (std::is_same_v<T, B>) {
              *reinterpret_cast<uint32_t*>(y) =
                  sink_tc::pack_bf16x2(acc[i][j][part * 2], acc[i][j][part * 2 + 1]);
            } else {
              *reinterpret_cast<float2*>(y) =
                  make_float2(acc[i][j][part * 2], acc[i][j][part * 2 + 1]);
            }
          }
        }
      }
    }
}

}  // namespace

bool prefill_linear(const B* x, const B* w, void* y, int m, int n, int k, int stride, GemmOut type,
                    cudaStream_t stream) {
  if (m <= 64 || n <= 0 || k <= 0 || k % 64 || n % 2 || stride % 2 || stride < n ||
      reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(w) % 16 ||
      reinterpret_cast<uintptr_t>(y) % (type == GemmOut::F32 ? 8 : 4))
    return false;
  const dim3 grid((n + 63) / 64, (m + 127) / 128);
  if (type == GemmOut::F32)
    dense_tile_kernel<<<grid, 128, 0, stream>>>(x, w, static_cast<float*>(y), m, n, k, stride);
  else
    dense_tile_kernel<<<grid, 128, 0, stream>>>(x, w, static_cast<B*>(y), m, n, k, stride);
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}

}  // namespace dgpp::hy41
