#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "common/cuda_check.hpp"
#include "kernels/glm_projection.hpp"
#include "kernels/pdl.cuh"
#include "kernels/exl3_codec.cuh"

namespace dgpp {
namespace {
using B = __nv_bfloat16;

// These are torch.randint(2, (128,), generator=manual_seed(54)), bit 0 first.
__device__ __forceinline__ float sign(int i) {
  constexpr unsigned mask[] = {0x2e02373b, 0x1ddbace6, 0x2e0c9db9, 0x13af4e02};
  return (mask[i / 32] >> (i % 32)) & 1 ? -1.f : 1.f;
}

// A warp owns 128 contiguous columns. Each lane has four neighbours in
// registers and exchanges partial sums with five other lanes.
__device__ __forceinline__ float4 walsh(float4 x) {
  const int lane = threadIdx.x % 32;
  const float a = x.x + x.y, b = x.x - x.y, c = x.z + x.w, d = x.z - x.w;
  x = make_float4(a + c, b + d, a - c, b - d);
#pragma unroll
  for (int step = 1; step < 32; step *= 2) {
    float s = (lane & step) ? -1.f : 1.f;
    x.x = __shfl_xor_sync(0xffffffff, x.x, step) + s * x.x;
    x.y = __shfl_xor_sync(0xffffffff, x.y, step) + s * x.y;
    x.z = __shfl_xor_sync(0xffffffff, x.z, step) + s * x.z;
    x.w = __shfl_xor_sync(0xffffffff, x.w, step) + s * x.w;
  }
  return x;
}

__global__ void rotate(const B* x, float4* y) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x, i = blockIdx.x * 128 + 4 * lane;
  float4 v;
#pragma unroll
  for (int j = 0; j < 4; j++)
    reinterpret_cast<float*>(&v)[j] = __bfloat162float(x[i + j]) * sign(4 * lane + j);
  y[i / 4] = walsh(v);
}

// One sector-aligned run per 64 lanes. Read 16 low bits per lane
// and a separate plane for the optional high nibbles or bytes.
template <int Bits>
__device__ __forceinline__ char4 read_four(const uint8_t* codes, int idx) {
  if constexpr (Bits == 8) return reinterpret_cast<const char4*>(codes)[idx];
  const auto* p = codes + (idx / 64) * (32 * Bits);
  int lane = idx % 64;
  unsigned v = reinterpret_cast<const uint16_t*>(p)[lane];
  if constexpr (Bits == 6) v |= unsigned(p[128 + lane]) << 16;
  if constexpr (Bits == 5) v |= unsigned((p[128 + lane / 2] >> (4 * (lane % 2))) & 15) << 16;
  constexpr unsigned mask = (1 << Bits) - 1;
  constexpr int zero = mask / 2;
  return make_char4(int(v & mask) - zero, int((v >> Bits) & mask) - zero,
                    int((v >> (2 * Bits)) & mask) - zero, int((v >> (3 * Bits)) & mask) - zero);
}

template <int Bits>
__device__ void store_four(uint8_t* dst, int idx, unsigned word) {
  auto* p = dst + (idx / 64) * (32 * Bits);
  int lane = idx % 64;
  reinterpret_cast<uint16_t*>(p)[lane] = word;
  if constexpr (Bits == 6) p[128 + lane] = word >> 16;
  if constexpr (Bits == 5) {
    unsigned high = word >> 16;
    unsigned other = __shfl_xor_sync(0xffffffff, high, 1);
    if (lane % 2 == 0) p[128 + lane / 2] = high | (other << 4);
  }
}

// The source rotation is orthogonal. Minimize squared reconstruction
// error directly in its coordinates, including the rounded FP16 scale.
template <int Bits>
__global__ void fit_output(const char4* input, half* scales, uint8_t* output) {
  dgpp_pdl_wait();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x, group = idx / 32;
  const char4 v = input[idx];
  if constexpr (Bits == 6) {
    store_four<6>(output, idx,
                  unsigned(v.x + 31) | (unsigned(v.y + 31) << 6) | (unsigned(v.z + 31) << 12) |
                      (unsigned(v.w + 31) << 18));
    return;
  }
  constexpr int limit = (1 << (Bits - 1)) - 1;
  const float a[] = {float(v.x), float(v.y), float(v.z), float(v.w)};
  float peak = 0;
  for (float x : a) peak = fmaxf(peak, fabsf(x));
  for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
  const float scale = __half2float(scales[group]);
  float best = INFINITY, chosen = 0;
  unsigned packed = 0;
  for (int trial = 0; trial <= 16; ++trial) {
    float s = __half2float(__float2half(scale * peak * ((1.f - trial * 0.025f) / limit)));
    float err = 0;
    unsigned word = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x = a[j] * scale;
      const int q = s > 0 ? max(-limit, min(limit, __float2int_rn(x / s))) : 0;
      word |= unsigned(q + limit) << (Bits * j);
      err = fmaf(x - q * s, x - q * s, err);
    }
    for (int d = 16; d; d /= 2) err += __shfl_xor_sync(0xffffffff, err, d);
    if (err < best) {
      best = err;
      chosen = s;
      packed = word;
    }
  }
  store_four<Bits>(output, idx, packed);
  if (idx % 32 == 0) scales[group] = __float2half(chosen);
}

template <int M, int Compact = 8>
__device__ __forceinline__ void dot_rows(const uint8_t* codes, const half* scales, const float4* x,
                                         int r, int groups, B (&result)[M]) {
  const int lane = threadIdx.x % 32;
  float sums[M] = {};
#pragma unroll 4
  for (int j = 0; j < groups; j++) {
    const int g = r * groups + j;
    const char4 v = read_four<Compact>(codes, g * 32 + lane);
    const float s = __half2float(scales[g]);
#pragma unroll
    for (int m = 0; m < M; m++) {
      const float4 z = x[(m * groups + j) * 32 + lane];
      const float dot = fmaf(v.x, z.x, fmaf(v.y, z.y, fmaf(v.z, z.z, v.w * z.w)));
      sums[m] = fmaf(dot, s, sums[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; m++) {
    for (int i = 16; i; i /= 2) sums[m] += __shfl_down_sync(0xffffffff, sums[m], i);
    result[m] = __float2bfloat16(sums[m] * 0.08838834764831845f);
  }
}

template <int M, int Compact>
__global__ void project(const uint8_t* __restrict__ codes, const half* __restrict__ scales,
                        const float4* __restrict__ x, B* y, int n, int groups) {
  dgpp_pdl_wait();
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  B values[M];
  dot_rows<M, Compact>(codes, scales, x, r, groups, values);
#pragma unroll
  for (int m = 0; m < M; ++m)
    if (threadIdx.x % 32 == 0) y[m * n + r] = values[m];
}

// Two pairs of warps per block, each pair reading one gate and one up
// row. Keep exactly the two BF16 roundings of the standalone projections.
template <int M>
__global__ void gate_up(GlmProjection gate, GlmProjection up, const float4* x, B* y) {
  dgpp_pdl_wait();
  __shared__ float u[2][M];
  const int warp = threadIdx.x / 32, pair = warp / 2;
  const int r = blockIdx.x * 2 + pair;
  const auto& w = (warp & 1) ? up : gate;
  B v[M];
  dot_rows<M>(w.codes, reinterpret_cast<const half*>(w.scales), x, r, w.cols / 128, v);
  if (threadIdx.x % 64 == 32)
    for (int m = 0; m < M; ++m) u[pair][m] = __bfloat162float(v[m]);
  __syncthreads();
  if (threadIdx.x % 64 == 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float g = __bfloat162float(v[m]);
      y[m * gate.rows + r] = __float2bfloat16((1.f / (1.f + expf(-g))) * g * u[pair][m]);
    }
  }
}

template <int Compact>
__global__ void expand(const uint8_t* codes, const half* scales, B* dst) {
  dgpp_pdl_wait();
  const int g = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  const char4 v = read_four<Compact>(codes, g * 32 + lane);
  float4 a = walsh(make_float4(v.x, v.y, v.z, v.w));
  float scale = __half2float(scales[g]) * 0.08838834764831845f;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    dst[g * 128 + lane * 4 + j] =
        __float2bfloat16(reinterpret_cast<float*>(&a)[j] * scale * sign(lane * 4 + j));
}
}  // namespace

void glm_project(const GlmProjection& w, const void* x, void* out, int rows, void* scratch,
                 cudaStream_t stream, const GlmProjection* up) {
  if (rows < 1 || rows > kGlmProjectionRows || !w.codes || !w.scales || w.rows <= 0 || w.rows % 4 || w.cols <= 0 ||
      w.cols % 128 || !x || !out || !scratch ||
      (up && (!up->codes || !up->scales || up->rows != w.rows || up->cols != w.cols)))
    throw std::invalid_argument("GLM projection shape or buffers");
  auto* rotated = static_cast<float4*>(scratch);
  rotate<<<rows * w.cols / 128, 32, 0, stream>>>(static_cast<const B*>(x), rotated);
  const auto launch = [&]<int M>() {
    if (up) {
      gate_up<M><<<w.rows / 2, 128, 0, stream>>>(w, *up, rotated, static_cast<B*>(out));
      return;
    }
    auto dispatch = [&]<int Compact>() {
      project<M, Compact>
          <<<w.rows / 4, 128, 0, stream>>>(w.codes, reinterpret_cast<const half*>(w.scales),
                                           rotated, static_cast<B*>(out), w.rows, w.cols / 128);
    };
    switch (w.storage) {
      case 4:
        dispatch.template operator()<4>();
        break;
      case 5:
        dispatch.template operator()<5>();
        break;
      case 6:
        dispatch.template operator()<6>();
        break;
      default:
        dispatch.template operator()<8>();
    }
  };
  switch (rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    case 7:
      launch.template operator()<7>();
      break;
    case 8:
      launch.template operator()<8>();
      break;
    case 9:
      launch.template operator()<9>();
      break;
    case 10:
      launch.template operator()<10>();
      break;
    case 11:
      launch.template operator()<11>();
      break;
    case 12:
      launch.template operator()<12>();
      break;
    case 13:
      launch.template operator()<13>();
      break;
    case 14:
      launch.template operator()<14>();
      break;
    case 15:
      launch.template operator()<15>();
      break;
    case 16:
      launch.template operator()<16>();
      break;
  }
  DGPP_CUDA_OK(cudaGetLastError());
}
void glm_pack_output(const GlmProjection& w, int bits, uint16_t* scratch, cudaStream_t stream) {
  if (w.bits != 6 || w.storage != 8 || !scratch || !w.codes || !w.scales || w.cols % 128 ||
      w.rows % 4)
    throw std::invalid_argument("expected aligned GLM O6 projection");
  auto pack = [&]<int Bits>() {
    fit_output<Bits><<<w.rows*(w.cols / 128) / 4, 128, 0, stream>>>(
        reinterpret_cast<const char4*>(w.codes),
        reinterpret_cast<half*>(const_cast<uint16_t*>(w.scales)),
        reinterpret_cast<uint8_t*>(scratch));
  };
  switch (bits) {
    case 4:
      pack.template operator()<4>();
      break;
    case 5:
      pack.template operator()<5>();
      break;
    case 6:
      pack.template operator()<6>();
      break;
    default:
      throw std::invalid_argument("unsupported GLM output width");
  }
  DGPP_CUDA_OK(cudaGetLastError());
  DGPP_CUDA_OK(cudaMemcpyAsync(const_cast<uint8_t*>(w.codes), scratch, w.code_bytes() * bits / 8,
                               cudaMemcpyDeviceToDevice, stream));
}

void glm_expand(const GlmProjection& w, uint16_t* dst, cudaStream_t stream) {
  auto launch = [&]<int Compact>() {
    expand<Compact><<<w.rows*(w.cols / 128) / 4, 128, 0, stream>>>(
        w.codes, reinterpret_cast<const half*>(w.scales), reinterpret_cast<B*>(dst));
  };
  switch (w.storage) {
    case 4:
      launch.template operator()<4>();
      break;
    case 5:
      launch.template operator()<5>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    default:
      launch.template operator()<8>();
  }

  DGPP_CUDA_OK(cudaGetLastError());
}

// Optional draft screening reads individual vocabulary rows. Materialize
// that lookup table once. The target path always consumes the trellis.
__global__ void expand_exl_head(Exl3Matrix w, int first, int count, uint16_t* dst) {
  dgpp_pdl_wait();
  extern __shared__ float a[][129];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int n0 = blockIdx.y * 128, k0 = blockIdx.x * 128;
  for (int kt = 0; kt < 8; ++kt) {
    const int tile = (n0 / 16 + warp) * (w.cols / 16) + k0 / 16 + kt;
    uint32_t frag[4];
    exl3::lane_fragments<8>(reinterpret_cast<const uint32_t*>(w.tiles + size_t(tile) * 256), lane, frag);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int n = warp * 16 + lane / 4 + (j / 2) * 8;
      const int k = kt * 16 + (lane % 4) * 2 + (j % 2) * 8;
      a[n][k] = __half2float(__ushort_as_half(frag[j] & 65535));
      a[n][k+1] = __half2float(__ushort_as_half(frag[j] >> 16));
    }
  }
  __syncthreads();
  const int i = lane * 4;
  for (int n = warp; n < 128; n += 8) {
    const float4 v = walsh(make_float4(a[n][i], a[n][i+1], a[n][i+2], a[n][i+3]));
    a[n][i] = v.x;
    a[n][i+1] = v.y;
    a[n][i+2] = v.z;
    a[n][i+3] = v.w;
  }
  __syncthreads();
  for (int k = warp; k < 128; k += 8) {
    const float4 v = walsh(make_float4(a[i][k], a[i+1][k], a[i+2][k], a[i+3][k]));
    a[i][k] = v.x;
    a[i+1][k] = v.y;
    a[i+2][k] = v.z;
    a[i+3][k] = v.w;
  }
  __syncthreads();
  for (int n = warp; n < 128; n += 8) {
    const int row = n0 + n - first;
    if (row < 0 || row >= count) continue;
    const float scale = __half2float(__ushort_as_half(w.svh[n0+n])) / 128.f;
    for (int k = lane; k < 128; k += 32)
      dst[size_t(row) * w.cols + k0 + k] = float_to_bf16_bits(
          a[n][k] * scale * __half2float(__ushort_as_half(w.suh[k0+k])));
  }
}

void glm_exl_draft_rows(const Exl3Matrix& w, int first, int count, uint16_t* dst, cudaStream_t stream) {
  if (w.bits != 8 || !w.tiles || !w.suh || !w.svh || !dst || first < 0 || count <= 0 ||
      first + count > w.rows || w.rows % 128 || w.cols % 128)
    throw std::invalid_argument("invalid GLM EXL3 draft head");
  constexpr int bytes = 128 * 129 * sizeof(float);
  DGPP_CUDA_OK(cudaFuncSetAttribute(expand_exl_head, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  expand_exl_head<<<dim3(w.cols / 128, w.rows / 128), 256, bytes, stream>>>(w, first, count, dst);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp
