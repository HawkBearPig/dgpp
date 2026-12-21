#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "common/cuda_check.hpp"
#include "kernels/glimmer.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {
// E2M1 * E4M3 is exact in half. Apply the source multiplier in FP32
// before the single BF16 rounding, just as in the weight-only reference.
__device__ __forceinline__ uint32_t pair(uint8_t byte, __half2 scale, float multiplier) {
  const __half2 x(__nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1));
  const __half2 v = __hmul2(x, scale);
  const auto bf = __floats2bfloat162_rn(__low2float(v) * multiplier, __high2float(v) * multiplier);
  return *reinterpret_cast<const uint32_t*>(&bf);
}

__device__ __forceinline__ __half2 block_scale(uint8_t byte) {
  return __half2half2(__half(__nv_cvt_fp8_to_halfraw(byte, __NV_E4M3)));
}

// One thread expands eight adjacent weights. A 64 x 128 panel is
// contiguous on input. The destination is row major for cuBLASLt.
__global__ void expand(GlimmerW4A16 w, uint16_t* out) {
  dgpp_pdl_wait();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int panel = blockIdx.y;
  const int row = panel * 64 + (idx / 16) % 64;
  const int col = idx / 1024 * 128 + (idx % 16) * 8;
  const int i = panel * 8 * w.k + idx;
  const uint32_t codes = reinterpret_cast<const uint32_t*>(w.codes)[i];
  const auto s = block_scale(w.scales[i / 2]);
  const float g = w.multipliers[panel];
  *reinterpret_cast<uint4*>(out + row * w.k + col) =
      make_uint4(pair(codes, s, g), pair(codes >> 8, s, g), pair(codes >> 16, s, g),
                 pair(codes >> 24, s, g));
}

// One CTA reads a 64-row panel once for up to 64 input rows.
// Each warp holds eight output columns in registers. The K16 MMA chain
// is independent of the number of tokens sharing this call.
template <int M, int Stages>
struct Pipeline {
  struct alignas(16) Stage {
    uint16_t act[M][136];
    uint8_t codes[64][80];
    uint8_t scales[64][8];
  } sm[Stages];

  __device__ static void issue(Stage& dst, const uint16_t* x, GlimmerW4A16 w, int rows,
                               int step, int panel) {
    const int t = threadIdx.x;
    const int offset = (panel * (w.k / 128) + step) * 64;
    const int row = t / 4, lane = t % 4;
    const auto cp = [](void* dest, const void* src) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dest))), "l"(src));
    };
    cp(dst.codes[row] + lane * 16, w.codes + (offset + row) * 64 + lane * 16);
    if (t < 32) cp(dst.scales[t * 2], w.scales + offset * 8 + t * 16);
#pragma unroll
    for (int r = t / 16; r < M; r += 16) {
      const int col = (t % 16) * 8;
      cp(dst.act[r] + col, x + (r < rows ? r * w.k : 0) + step * 128 + col);
    }
  }
};

template <int M, int Stages>
__global__ __launch_bounds__(256, 2) void decode(GlimmerW4A16 w, const uint16_t* x, uint16_t* out,
                                                int rows) {
  dgpp_pdl_wait();
  __shared__ Pipeline<M, Stages> pipe;
  const int t = threadIdx.x;
  const int lane = t & 31, warp = t / 32;
  const int panel = blockIdx.y;
  const int first = blockIdx.x * M;
  x += first * w.k;
  out += first * w.n;
  rows -= first;
  const int steps = w.k / 128;
  const float multiplier = w.multipliers[panel];
  float acc[M / 16][4] = {};
#pragma unroll
  for (int s = 0; s < Stages - 1; ++s) {
    if (s < steps) pipe.issue(pipe.sm[s], x, w, rows, s, panel);
    asm volatile("cp.async.commit_group;");
  }
  for (int s = 0; s < steps; ++s) {
    asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2));
    __syncthreads();
    if (s + Stages - 1 < steps)
      pipe.issue(pipe.sm[(s + Stages - 1) % Stages], x, w, rows, s + Stages - 1, panel);
    asm volatile("cp.async.commit_group;");
    const auto& src = pipe.sm[s % Stages];
    const int b = warp * 8 + lane / 4;
    const uint2 scales = *reinterpret_cast<const uint2*>(src.scales[b]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const auto bs = block_scale((i < 4 ? scales.x : scales.y) >> (8 * (i % 4)));
      const uint2 codes = *reinterpret_cast<const uint2*>(src.codes[b] + i * 8);
      const uint32_t lo = pair(__byte_perm(codes.x, 0, lane % 4), bs, multiplier);
      const uint32_t hi = pair(__byte_perm(codes.y, 0, lane % 4), bs, multiplier);
#pragma unroll
      for (int m = 0; m < M / 16; ++m) {
        uint32_t a[4];
        const auto* ptr = src.act[16 * m + lane % 16] + 16 * i + 8 * (lane / 16);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                     : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(ptr))));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[m][0]), "+f"(acc[m][1]), "+f"(acc[m][2]), "+f"(acc[m][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi));
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M / 16; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = 16 * m + 8 * h + lane / 4;
      const int col = panel * 64 + warp * 8 + 2 * (lane % 4);
      if (row < rows)
        *reinterpret_cast<__nv_bfloat162*>(out + row * w.n + col) =
            __floats2bfloat162_rn(acc[m][2 * h], acc[m][2 * h + 1]);
    }
  }
}
}  // namespace

void glimmer_w4a16_linear(GlimmerW4A16 w, const uint16_t* x, uint16_t* out, int rows,
                          cudaStream_t stream) {
  // Schedule adjacent row tiles against the same weight panel for L2 reuse.
  const dim3 grid((rows + 63) / 64, w.n / 64);
  if (rows <= 16)
    decode<16, 4><<<grid, 256, 0, stream>>>(w, x, out, rows);
  else if (rows <= 32)
    decode<32, 3><<<grid, 256, 0, stream>>>(w, x, out, rows);
  else
    decode<64, 2><<<grid, 256, 0, stream>>>(w, x, out, rows);
  DGPP_CUDA_OK(cudaGetLastError());
}

void glimmer_w4a16_expand(GlimmerW4A16 w, uint16_t* out, cudaStream_t stream) {
  expand<<<dim3(w.k / 32, w.n / 64), 256, 0, stream>>>(w, out);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp
