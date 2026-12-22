#include <stdexcept>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "common/cuda_check.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/pdl.cuh"
#include "kernels/mxfp8_scale.cuh"

namespace dgpp {
namespace {
constexpr int kThreads = 128, kStages = 3;

// A block writes one 128 x 4 tile of scales. Each warp contributes
// one of the four 32-row groups. Weight scales repeat down 32 rows.
__global__ void pack_lt_scales(const uint8_t* scales, size_t stride, const float* weight_scales,
                               int m, int n, int a_tiles, uint32_t* a, uint32_t* w) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x % 32, group = threadIdx.x / 32;
  const int tile = blockIdx.y, col = blockIdx.x * 4;
  const size_t dst = size_t(blockIdx.x) * 128 + lane * 4 + group;
  const size_t tile_stride = size_t(gridDim.x) * 128;
  if (tile < a_tiles) {
    const int row = tile * 128 + group * 32 + lane;
    a[tile * tile_stride + dst] =
        row < m ? *reinterpret_cast<const uint32_t*>(scales + row * stride + col) : 0u;
  } else {
    const int row = (tile - a_tiles) * 4 + group;
    const float4 v = row < n / 32
                         ? *reinterpret_cast<const float4*>(weight_scales + size_t(row) * gridDim.x * 4 + col)
                         : float4{};
    const auto exp = [](float x) { return (__float_as_uint(x) >> 23) & 255u; };
    w[(tile - a_tiles) * tile_stride + dst] = exp(v.x) | (exp(v.y) << 8) | (exp(v.z) << 16) | (exp(v.w) << 24);
  }
}

template <int BM, int BN>
struct Tile {
  static constexpr int warps = BM == 16 ? (BN < 16 ? 1 : BN / 16) : 4;
  static constexpr int threads = warps * 32;
  static constexpr int bk = BM == 16 && BN == 8 ? 512 : BM == 16 && BN == 16 ? 256 : 64;
  static constexpr int stride = bk + 16;
};

enum class Activation { None, SwiGLU, SoftCappedRelu2 };

template <Activation Act>
__global__ void mxfp8_quantize_kernel(const uint16_t* x, size_t stride, int k, uint8_t* codes,
                                      uint8_t* scales, const uint16_t* up = nullptr,
                                      float alpha = 0.f, float limit = 0.f) {
  dgpp_pdl_wait();
  // Eight lanes cooperate on each group; each lane loads four adjacent BF16s.
  const int row = blockIdx.y;
  const int column = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (column >= k) return;  // k % 32 guarantees complete participating groups.
  const uint2 bits =
      *reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * stride + column);
  float values[4] = {__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xffff0000u),
                     __uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xffff0000u)};
  if constexpr (Act == Activation::SoftCappedRelu2) {
    // Preserve the BF16 value that the standalone activation stores
    // before calculating the maximum of each 32-value group.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float y = 16.f * tanhf(fmaxf(values[i], 0.f) / 16.f);
      values[i] = __bfloat162float(__float2bfloat16_rn(y * y));
    }
  } else if constexpr (Act == Activation::SwiGLU) {
    // Pinned SGLang fused producer: gate * sigmoid(alpha * gate), followed
    // by (up + 1), BF16 rounding, then MXFP8. Keep Triton's exp2/div.full
    // evaluation, rather than substituting g / (1 + expf(-alpha * g)).
    const uint2 ub = *reinterpret_cast<const uint2*>(up + static_cast<size_t>(row) * stride + column);
    const float ups[4] = {__uint_as_float(ub.x << 16), __uint_as_float(ub.x & 0xffff0000u),
                          __uint_as_float(ub.y << 16), __uint_as_float(ub.y & 0xffff0000u)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g = fminf(values[i], limit), u = fminf(fmaxf(ups[i], -limit), limit);
      const float exponent = __fmul_rn(__fmul_rn(g, -alpha), __uint_as_float(0x3fb8aa3bu));
      float e, sigmoid;
      asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(exponent));
      const float denominator = __fadd_rn(1.f, e);
      asm("div.full.f32 %0, %1, %2;" : "=f"(sigmoid) : "f"(1.f), "f"(denominator));
      values[i] = __bfloat162float(__float2bfloat16_rn(
          __fmul_rn(__fmul_rn(g, sigmoid), __fadd_rn(u, 1.f))));
    }
  }
  const size_t offset = static_cast<size_t>(row) * k + column;
  store_mxfp8_group4(values, codes + offset, scales + offset / 32);
}

__device__ __forceinline__ void copy16(void* dst, const void* src, bool valid) {
  const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src),
               "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void commit() {
  asm volatile("cp.async.commit_group;");
}
template <int Count>
__device__ __forceinline__ void wait_pending() {
  asm volatile("cp.async.wait_group %0;" ::"n"(Count));
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                    uint32_t as, uint32_t bs) {
  // PTX/CUTLASS SM120 scale layout: A scale row = lane/4 + 8*(lane%2),
  // B scale row = lane/4; the byte/thread selectors are both zero.
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
      "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
      "{%10}, {%11,%12}, {%13}, {%14,%15};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(as),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)), "r"(bs),
        "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
}

template <typename Out, int BM, int BN>
__global__ __launch_bounds__((Tile<BM, BN>::threads)) void mxfp8_gemm_kernel(
    const uint8_t* a, const uint8_t* a_scales, const uint8_t* w, const uint8_t* w_scales, Out* out,
    int m, int n, int k, size_t out_stride) {
  dgpp_pdl_wait();
  constexpr int threads = Tile<BM, BN>::threads;
  constexpr int BK = Tile<BM, BN>::bk, stride = Tile<BM, BN>::stride;
  constexpr int warp_m = BM == 16 ? 1 : 2, warp_n = Tile<BM, BN>::warps / warp_m;
  constexpr int MT = BM / warp_m / 16, NT = BN / warp_n / 8;
  constexpr int slot_bytes = (BM + BN) * stride;
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int m_tiles = (m + BM - 1) / BM;
  const int m0 = (blockIdx.x % m_tiles) * BM, n0 = (blockIdx.x / m_tiles) * BN;
  const int row_base = (warp / warp_n) * (BM / warp_m);
  const int col_base = (warp % warp_n) * (BN / warp_n);
  const int group = lane / 4, part = lane % 4;
  const int steps = (k + BK - 1) / BK, scale_stride = k / 32;
  auto issue = [&](int step, int slot) {
#pragma unroll
    for (int chunk = tid; chunk < (BM + BN) * (BK / 16); chunk += threads) {
      const int row = chunk / (BK / 16), column = (chunk % (BK / 16)) * 16;
      const bool is_a = row < BM;
      const int global_row = is_a ? m0 + row : n0 + row - BM;
      const bool valid = global_row < (is_a ? m : n) && step * BK + column < k;
      const uint8_t* src = (is_a ? a : w) + static_cast<size_t>(valid ? global_row : 0) * k;
      copy16(smem + slot * slot_bytes + row * stride + column,
               valid ? src + step * BK + column : src, valid);
    }
  };
  float accum[MT][NT][4] = {};
#pragma unroll
  for (int stage = 0; stage < kStages - 1; ++stage) {
    if (stage < steps) issue(stage, stage);
    commit();
  }
  for (int step = 0; step < steps; ++step) {
    wait_pending<kStages - 2>();
    __syncthreads();
    if (step + kStages - 1 < steps) issue(step + kStages - 1, (step + kStages - 1) % kStages);
    commit();
    const uint8_t* sa = smem + (step % kStages) * slot_bytes;
    const uint8_t* sw = sa + BM * stride;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 32) {
      if constexpr (BK > 64)
        if (step * BK + kk >= k) break;
      uint32_t af[MT][4], bf[NT][2], as[MT], bs[NT];
      const int scale_column = (step * BK + kk) / 32;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int row = row_base + i * 16 + group;
        const uint8_t* p = sa + row * stride + kk + part * 4;
        af[i][0] = *reinterpret_cast<const uint32_t*>(p);
        af[i][1] = *reinterpret_cast<const uint32_t*>(p + 8 * stride);
        af[i][2] = *reinterpret_cast<const uint32_t*>(p + 16);
        af[i][3] = *reinterpret_cast<const uint32_t*>(p + 8 * stride + 16);
        const int scale_row = m0 + row + (lane & 1) * 8;
        as[i] = scale_row < m
                    ? a_scales[static_cast<size_t>(scale_row) * scale_stride + scale_column]
                    : 127;
      }
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const int row = col_base + j * 8 + group;
        const uint8_t* p = sw + row * stride + kk + part * 4;
        bf[j][0] = *reinterpret_cast<const uint32_t*>(p);
        bf[j][1] = *reinterpret_cast<const uint32_t*>(p + 16);
        const int scale_row = n0 + row;
        bs[j] = scale_row < n
                    ? w_scales[static_cast<size_t>(scale_row) * scale_stride + scale_column]
                    : 127;
      }
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) mma(accum[i][j], af[i], bf[j][0], bf[j][1], as[i], bs[j]);
    }
    // No warp may reuse a ring slot until every warp has consumed it.
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int value = 0; value < 4; ++value) {
        const int row = m0 + row_base + i * 16 + group + (value / 2) * 8;
        const int column = n0 + col_base + j * 8 + part * 2 + value % 2;
        if (row < m && column < n) {
          if constexpr (std::is_same_v<Out, float>)
            out[static_cast<size_t>(row) * out_stride + column] = accum[i][j][value];
          else
            out[static_cast<size_t>(row) * out_stride + column] =
                __bfloat16_as_ushort(__float2bfloat16_rn(accum[i][j][value]));
        }
      }
}

template <typename Out, int BM, int BN>
void launch(const uint8_t* a, const uint8_t* as, const uint8_t* w, const uint8_t* ws, Out* out,
            int m, int n, int k, cudaStream_t stream, size_t stride) {
  constexpr int smem = kStages * (BM + BN) * Tile<BM, BN>::stride;
  const unsigned blocks = static_cast<unsigned>(((m + BM - 1) / BM) * ((n + BN - 1) / BN));
  mxfp8_gemm_kernel<Out, BM, BN>
      <<<blocks, Tile<BM, BN>::threads, smem, stream>>>(a, as, w, ws, out, m, n, k, stride);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <typename Out>
void dispatch(const uint8_t* a, const uint8_t* as, const uint8_t* w, const uint8_t* ws, Out* out,
              int m, int n, int k, cudaStream_t stream, size_t stride, int output_tile) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0 || k % 64)
    throw std::invalid_argument("MXFP8 GEMM: k must be a positive multiple of 64");
  if (stride == 0) stride = static_cast<size_t>(n);
  if (stride < static_cast<size_t>(n))
    throw std::invalid_argument("MXFP8 GEMM: output stride is too small");
  if (output_tile != 0 && output_tile != 8 && output_tile != 16 && output_tile != 32 &&
      output_tile != 64 && output_tile != 128)
    throw std::invalid_argument("MXFP8 GEMM: output tile must be 0, 8, 16, 32, 64 or 128");
  // Rotating-weight measurements at MiniMax's projection shapes: narrow
  // column tiles spread short batches across more SMs, while longer K
  // stages amortize their pipeline waits. Short-K shared-down and the
  // 2048-output query projection favor the sixteen-column variant.
  if (output_tile == 0 && m <= 16) output_tile = k < 1024 || n == 2048 ? 16 : 8;
  if (output_tile == 8)
    launch<Out, 16, 8>(a, as, w, ws, out, m, n, k, stream, stride);
  else if (output_tile == 16)
    launch<Out, 16, 16>(a, as, w, ws, out, m, n, k, stream, stride);
  else if (output_tile == 32)
    launch<Out, 16, 32>(a, as, w, ws, out, m, n, k, stream, stride);
  else if (output_tile == 128)
    launch<Out, 64, 128>(a, as, w, ws, out, m, n, k, stream, stride);
  else if (m <= 16 || output_tile == 64)
    launch<Out, 16, 64>(a, as, w, ws, out, m, n, k, stream, stride);
  else
    launch<Out, 64, 64>(a, as, w, ws, out, m, n, k, stream, stride);
}
}  // namespace

template <Activation Act>
static void quantize_rows(const uint16_t* x, size_t stride, int rows, int k, uint8_t* codes,
                          uint8_t* scales, cudaStream_t stream) {
  if (rows <= 0) return;
  if (k <= 0 || k % 32 || stride < static_cast<size_t>(k) || stride % 4)
    throw std::invalid_argument("MXFP8 quantize: requires 32-wide groups and aligned input rows");
  const dim3 grid(static_cast<unsigned>((k + 4 * kThreads - 1) / (4 * kThreads)),
                  static_cast<unsigned>(rows));
  mxfp8_quantize_kernel<Act><<<grid, kThreads, 0, stream>>>(x, stride, k, codes, scales);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_mxfp8_quantize_rows(const uint16_t* x, size_t stride, int rows, int k, uint8_t* codes,
                                uint8_t* scales, cudaStream_t stream) {
  quantize_rows<Activation::None>(x, stride, rows, k, codes, scales, stream);
}

void launch_nemochonk_relu2_mxfp8_rows(const uint16_t* x, int rows, int k, uint8_t* codes,
                                       uint8_t* scales, cudaStream_t stream) {
  quantize_rows<Activation::SoftCappedRelu2>(x, k, rows, k, codes, scales, stream);
}

void launch_minimax_swiglu_mxfp8_rows(const uint16_t* gate, const uint16_t* up, size_t stride,
                                      int rows, int k, float alpha, float limit, uint8_t* codes,
                                      uint8_t* scales, cudaStream_t stream) {
  if (rows <= 0) return;
  if (k <= 0 || k % 32 || stride < static_cast<size_t>(k) || stride % 4)
    throw std::invalid_argument("MiniMax SwiGLU MXFP8: requires 32-wide groups and aligned input rows");
  const dim3 grid(static_cast<unsigned>((k + 4 * kThreads - 1) / (4 * kThreads)),
                  static_cast<unsigned>(rows));
  mxfp8_quantize_kernel<Activation::SwiGLU><<<grid, kThreads, 0, stream>>>(
      gate, stride, k, codes, scales, up, alpha, limit);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_mxfp8_lt_scales(const uint8_t* scales, size_t stride, const float* weight_scales,
                            int m, int n, int k, uint8_t* a, uint8_t* w, cudaStream_t stream) {
  const int tiles = (m + 127) / 128;
  pack_lt_scales<<<dim3(k / 128, tiles + (n + 127) / 128), 128, 0, stream>>>(
      scales, stride, weight_scales, m, n, tiles, reinterpret_cast<uint32_t*>(a), reinterpret_cast<uint32_t*>(w));
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_mxfp8_gemm_bf16(const uint8_t* a, const uint8_t* as, const uint8_t* w,
                            const uint8_t* ws, uint16_t* out, int m, int n, int k,
                            cudaStream_t stream, size_t stride, int output_tile) {
  dispatch(a, as, w, ws, out, m, n, k, stream, stride, output_tile);
}
void launch_mxfp8_gemm_f32(const uint8_t* a, const uint8_t* as, const uint8_t* w, const uint8_t* ws,
                           float* out, int m, int n, int k, cudaStream_t stream, size_t stride,
                           int output_tile) {
  dispatch(a, as, w, ws, out, m, n, k, stream, stride, output_tile);
}
}  // namespace dgpp
