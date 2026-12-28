#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/fp8_gemv.cuh"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_latent.cuh"
#include "kernels/moe_activation.cuh"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

constexpr int kHidden = 5120;
constexpr int kInter = 576;
constexpr int kMaxRoutes = kFlashExpertRows * kFlashExpertRoutes;

// Index in the original 16-row strip for a given pair of MXFP4 blocks
// in the tiled strip. Each pair occupies two uint4s and one scale pair.
template <int K>
__device__ constexpr int source_pair(int pair) {
  return pair / 16 + (pair % 16) * (K / 64);
}

template <int K, bool Restore, int Projection = -1>
__global__ void retile_kernel(const MoeExpertView* views) {
  dgpp_pdl_wait();
  constexpr int pairs = 16 * (K / 64);
  const int which = Projection >= 0 ? Projection : K == kInter ? 2 : int(blockIdx.z);
  const auto& view = views[blockIdx.y * 3 + which];
  auto* codes =
      reinterpret_cast<uint4*>(const_cast<uint8_t*>(view.payload)) + blockIdx.x * pairs * 2;
  auto* scales =
      reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(view.fp4_scales)) + blockIdx.x * pairs;
  __shared__ uint4 payload[2 * pairs];
  __shared__ uint16_t exponents[pairs];
  for (int i = threadIdx.x; i < 2 * pairs; i += blockDim.x) payload[i] = codes[i];
  for (int i = threadIdx.x; i < pairs; i += blockDim.x) exponents[i] = scales[i];
  __syncthreads();
  for (int i = threadIdx.x; i < 2 * pairs; i += blockDim.x) {
    const int j = 2 * source_pair<K>(i / 2) + i % 2;
    codes[Restore ? j : i] = payload[Restore ? i : j];
  }
  for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
    const int j = source_pair<K>(i);
    scales[Restore ? j : i] = exponents[Restore ? i : j];
  }
}

// Three consecutive exponents cover almost every routed block of Flash.
// The fourth code always fetches the original E8M0 byte. Neither the
// prefill reader nor the resident image needs the compact representation.
__global__ void pack_scales_kernel(const MoeExpertView* views, uint8_t* packed) {
  dgpp_pdl_wait();
  const int matrix = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto* scales = views[matrix].fp4_scales;
  unsigned byte = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned code = static_cast<unsigned>(scales[i * 4 + j] - 119);
    byte |= min(code, 3u) << (j * 2);
  }
  packed[matrix * kFlashScaleBytesPerMatrix + i] = static_cast<uint8_t>(byte);
}

__device__ __forceinline__ unsigned read_scale(const uint8_t* raw, const uint8_t* packed, int i) {
  if (!packed) return raw[i];
  const unsigned code = (packed[i / 4] >> ((i % 4) * 2)) & 3;
  return code == 3 ? raw[i] : 119 + code;
}

struct Group {
  int expert, rows, index, interleave;
  int slots[8];
};
struct Plan {
  int count;
  Group groups[kMaxRoutes];
};
static_assert(sizeof(Plan) <= kFlashExpertPlanBytes);

__device__ __forceinline__ int warp_scan(int n) {
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    const int prev = __shfl_up_sync(0xffffffff, n, offset);
    if (threadIdx.x % 32 >= offset) n += prev;
  }
  return n;
}

// Each group is one n8 operand. The relative order of the slots of an
// expert does not enter a dot or a reduction. Each column writes to its
// own original slot, and the layer still accumulates in router order.
template <int Routes, int Experts>
__global__ void plan_kernel(const int32_t* ids, const int64_t* positions, Plan* plan, int routes) {
  dgpp_pdl_wait();
  static_assert(Experts <= kFlashExpertRows * Routes && Experts % 32 == 0);
  __shared__ int counts[Experts], starts[Experts], sums[kMaxRoutes / 32];
  const int i = threadIdx.x, token = i / Routes;
  if (i < Experts) counts[i] = 0;
  const int expert = i < routes && (!positions || positions[token] >= 0) ? ids[i] : -1;
  __syncthreads();
  const bool live = static_cast<unsigned>(expert) < Experts;
  const int pos = live ? atomicAdd(counts + expert, 1) : 0;
  __syncthreads();

  const int lane = i % 32, warp = i / 32;
  const int groups = i < Experts ? (counts[i] + 7) / 8 : 0;
  const int sum = warp_scan(groups);
  if (lane == 31) sums[warp] = sum;
  __syncthreads();
  const int prefix = warp_scan(lane < Experts / 32 ? sums[lane] : 0);
  const int total = __shfl_sync(0xffffffff, prefix, 31);
  const int prior = __shfl_sync(0xffffffff, prefix, (warp + 31) % 32);
  if (i == 0) plan->count = total;
  if (i < Experts) starts[i] = sum - groups + (warp ? prior : 0);
  __syncthreads();
  if (!live) return;

  const int index = pos / 8;
  Group& g = plan->groups[starts[expert] + index];
  if (pos % 8 == 0) {
    const int n = (counts[expert] + 7) / 8;
    g.expert = expert;
    g.rows = min(8, counts[expert] - pos);
    g.index = index;
    // Schedule up to four groups on consecutive blocks for L2 reuse.
    g.interleave = (index | 3) < n ? 2 : ((index | 1) < n ? 1 : 0);
  }
  g.slots[pos % 8] = i + token;
}

// Look up all four E2M1 magnitudes in a halfword with one pair of
// permutations. Interleave their BF16 bytes in pairs, restore the four
// signs and apply the original shared power-of-two multiplier.
__device__ __forceinline__ uint2 expand_four(uint32_t data, unsigned scale) {
  const unsigned sel = data & 0x7777;
  const unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, sel);
  const unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, sel);
  const unsigned v = __byte_perm(lo, hi, 0x5140) | ((data & 8) << 12) | ((data & 0x80) << 24);
  const unsigned w = __byte_perm(lo, hi, 0x7362) | ((data & 0x800) << 4) | ((data & 0x8000) << 16);
  const unsigned ss = scale ? scale * 0x00800080u : 0x00400040u;
  uint2 result;
  asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result.x) : "r"(v), "r"(ss));
  asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(result.y) : "r"(w), "r"(ss));
  return result;
}

__device__ __forceinline__ void dot16(float (&c)[4], uint32_t w0, uint32_t w1, uint32_t x0,
                                      uint32_t x1, unsigned s0, unsigned s1) {
  const uint2 a = expand_four(w0, s0), b = expand_four(w1, s1);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x0), "r"(x1));
}

__device__ __forceinline__ uint32_t word(const uint4& x, int i) {
  return i == 0 ? x.x : i == 1 ? x.y : i == 2 ? x.z : x.w;
}

// Four warps split the long gate/up dot. On down each warp owns
// two independent 16-row projections. All input columns of a group
// reuse the same weight fragment. Form fresh 16-term dot products
// and sum them in four independent FP32 chains to limit rounding.
template <bool Down, int Routes, bool Interleave, class Output>
__global__ void tiled_kernel(const uint16_t* __restrict__ input,
                             const MoeExpertView* __restrict__ views, Output* __restrict__ out,
                             const Plan* __restrict__ plan, float limit, const uint8_t* __restrict__ packed) {
  dgpp_pdl_wait();
  constexpr int K = Down ? kInter : kHidden;
  constexpr int blocks = K / 32;
  constexpr int tiles = Down ? kHidden / 32 : kInter / 16;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, q = lane / 4, t = lane % 4;
  const int task = Down ? blockIdx.x * 4 + warp : blockIdx.x;
  const int group = task / tiles;
  if (group >= plan->count) return;

  const Group& base = plan->groups[group];
  const int bits = Interleave ? base.interleave : 0, mask = (1 << bits) - 1;
  const int sub = base.index & mask;
  const int phase = task % tiles + tiles * sub;
  const Group& g = plan->groups[group - sub + (phase & mask)];
  const int tile = phase >> bits;
  const int slot = g.slots[min(q, g.rows - 1)];
  const int token = Down ? slot : slot / (Routes + 1);
  const auto* expert = views + g.expert * 3 + (Down ? 2 : 0);
  const auto* a = reinterpret_cast<const uint4*>(expert[0].payload);
  const auto* b = Down ? a + 16 * blocks : reinterpret_cast<const uint4*>(expert[1].payload);
  const auto* sa = expert[0].fp4_scales;
  const auto* sb = Down ? sa + 16 * blocks : expert[1].fp4_scales;
  const auto* ca = packed ? packed + (g.expert * 3 + (Down ? 2 : 0)) * kFlashScaleBytesPerMatrix : nullptr;
  const auto* cb = ca ? ca + (Down ? 16 * blocks / 4 : kFlashScaleBytesPerMatrix) : nullptr;
  const int row = tile * (Down ? 32 : 16);
  float left[4][4]{}, right[4][4]{};
#pragma unroll 1
  for (int z = Down ? 0 : warp; z < (blocks + 3) / 4; z += Down ? 1 : 4) {
    const int k = z * 4 + t;
    const bool ok = k < blocks;
    const int i = row * blocks + (k / 2) * 32 + q * 2 + (k & 1);
    const uint4 a0 = ok ? __ldcs(a + i) : uint4{};
    const uint4 a1 = ok ? __ldcs(a + i + 16) : uint4{};
    const uint4 b0 = ok ? __ldcs(b + i) : uint4{};
    const uint4 b1 = ok ? __ldcs(b + i + 16) : uint4{};
    const unsigned sa0 = ok ? read_scale(sa, ca, i) : 127, sa1 = ok ? read_scale(sa, ca, i + 16) : 127;
    const unsigned sb0 = ok ? read_scale(sb, cb, i) : 127, sb1 = ok ? read_scale(sb, cb, i + 16) : 127;
    const auto* x = reinterpret_cast<const uint32_t*>(input + token * K + (ok ? k : 0) * 32);
#pragma unroll
    for (int h = 0; h < 4; h++) {
      const auto* p = x + h * 4;
      const unsigned u = word(a0, h), v = word(a1, h), w = word(b0, h), y = word(b1, h);
      float l0[4]{}, r0[4]{}, l1[4]{}, r1[4]{};
      dot16(l0, u, v, p[0], p[1], sa0, sa1);
      dot16(r0, w, y, p[0], p[1], sb0, sb1);
      dot16(l1, u >> 16, v >> 16, p[2], p[3], sa0, sa1);
      dot16(r1, w >> 16, y >> 16, p[2], p[3], sb0, sb1);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        left[h][j] += l0[j] + l1[j];
        right[h][j] += r0[j] + r1[j];
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    left[0][i] = (left[0][i] + left[2][i]) + (left[1][i] + left[3][i]);
    right[0][i] = (right[0][i] + right[2][i]) + (right[1][i] + right[3][i]);
  }
  if constexpr (!Down) {
    __shared__ float4 partial[2][128];
    const int j = threadIdx.x;
    partial[0][j] = make_float4(left[0][0], left[0][1], left[0][2], left[0][3]);
    partial[1][j] = make_float4(right[0][0], right[0][1], right[0][2], right[0][3]);
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      double u = left[0][i], v = right[0][i];
#pragma unroll
      for (int h = 1; h < 4; h++) {
        u += reinterpret_cast<const float*>(&partial[0][j + h * 32])[i];
        v += reinterpret_cast<const float*>(&partial[1][j + h * 32])[i];
      }
      left[0][i] = u;
      right[0][i] = v;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int j = 2 * t + i % 2;
    if (j >= g.rows) continue;
    const int pos = g.slots[j] * (Down ? kHidden : kInter) + row + q + 8 * (i / 2);
    if constexpr (Down) {
      out[pos] = left[0][i];
      out[pos + 16] = right[0][i];
    } else {
      const float gate = fminf(limit, bf16_bits_to_float(float_to_bf16_bits(left[0][i])));
      const float up =
          fminf(fmaxf(bf16_bits_to_float(float_to_bf16_bits(right[0][i])), -limit), limit);
      out[pos] = swiglu_product(gate, up);
    }
  }
}

// Six token rows by four weight rows per warp. Loading both operands
// into registers leaves shared memory available to the routed experts
// on the other stream. Preserve the original 16 consecutive FMAs per
// lane and warp reduction, including the short final group of down rows.
template <bool Down, int Routes, int R>
__global__ __launch_bounds__(128, 3) void flash_shared_kernel(
    const uint16_t* __restrict__ input, const uint8_t* __restrict__ w, const float* __restrict__ scales,
    const uint8_t* __restrict__ up, const float* __restrict__ up_scales, uint16_t* __restrict__ act,
    float* __restrict__ out, int tokens, float limit) {
  dgpp_pdl_wait();
  constexpr int N = 4, slots = Routes + 1;
  constexpr int K = Down ? kInter : kHidden, width = Down ? kHidden : kInter;
  constexpr int cols = Down ? N : N / 2, tiles = width / cols, stride = Down ? kInter * slots : kHidden;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int total = tiles * ((tokens + R - 1) / R);
  for (int task = blockIdx.x * 4 + warp; task < total; task += gridDim.x * 4) {
    const int first = (task / tiles) * R, col = (task % tiles) * cols;
    float acc[N][R]{};
#pragma unroll 1
    for (int k = lane * 16; k < K; k += 512) {
      uint4 codes[N];
      float s[N];
#pragma unroll
      for (int j = 0; j < N; ++j) {
        const int n = col + j % cols;
        const auto* weights = j < cols ? w : up;
        const auto* scale = j < cols ? scales : up_scales;
        codes[j] = *reinterpret_cast<const uint4*>(weights + n * K + k);
        s[j] = scale[(n / 32) * (K / 32) + k / 32];
      }
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        uint4 x[R];
#pragma unroll
        for (int r = 0; r < R; ++r)
          x[r] = *reinterpret_cast<const uint4*>(input + min(first + r, tokens - 1) * stride + k + b * 8);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          float d[N][2];
#pragma unroll
          for (int j = 0; j < N; ++j) {
            const auto pair = fp8_gemv::e4m3x2_to_float2(reinterpret_cast<const uint16_t*>(&codes[j])[b * 4 + h]);
            const uint32_t bits = fp8_gemv::dequant_bf16x2(pair, s[j]);
            d[j][0] = bf16_bits_to_float(static_cast<uint16_t>(bits));
            d[j][1] = bf16_bits_to_float(static_cast<uint16_t>(bits >> 16));
          }
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const float a = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(&x[r])[h * 2]);
            const float b1 = bf16_bits_to_float(reinterpret_cast<const uint16_t*>(&x[r])[h * 2 + 1]);
#pragma unroll
            for (int j = 0; j < N; ++j)
              acc[j][r] = __fmaf_rn(d[j][1], b1, __fmaf_rn(d[j][0], a, acc[j][r]));
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < N; ++j) gemv::warp_reduce<R>(acc[j]);
    if (lane != 0) continue;
#pragma unroll
    for (int j = 0; j < cols; ++j) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (first + r >= tokens) break;
        const int dst = (first + r) * width * slots + col + j;
        if constexpr (Down) {
          out[dst] = acc[j][r];
        } else {
          const float g = fminf(limit, bf16_bits_to_float(float_to_bf16_bits(acc[j][r])));
          const float u = fminf(limit, fmaxf(-limit, bf16_bits_to_float(float_to_bf16_bits(acc[j + cols][r]))));
          act[dst] = swiglu_product(g, u);
        }
      }
    }
  }
}

}  // namespace

void launch_flash_shared(const uint16_t* hidden, const uint8_t* gate, const float* gate_scales,
                         const uint8_t* up, const float* up_scales, const uint8_t* down, const float* down_scales,
                         uint16_t* act, float* out, int tokens, int routes, float limit, cudaStream_t stream) {
  if (tokens <= 0 || tokens > kFlashExpertRows) throw std::invalid_argument("Flash shared: invalid rows");
  // Fewer live accumulators let a short verify or draft use another
  // block per SM while the routed expert stream is active.
  auto launch = [&]<int Routes, int Rows>() {
    constexpr int blocks = Rows == 4 ? 48 : 32;
    flash_shared_kernel<false, Routes, Rows><<<blocks, 128, 0, stream>>>(
        hidden, gate, gate_scales, up, up_scales, act, nullptr, tokens, limit);
    flash_shared_kernel<true, Routes, Rows><<<blocks, 128, 0, stream>>>(
        act, down, down_scales, nullptr, nullptr, nullptr, out, tokens, limit);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  auto by_rows = [&]<int Routes>() {
    if (tokens <= 8) launch.template operator()<Routes, 4>();
    else launch.template operator()<Routes, 6>();
  };
  if (routes == kFlashExpertRoutes) by_rows.template operator()<kFlashExpertRoutes>();
  else if (routes == kFlashDraftRoutes) by_rows.template operator()<kFlashDraftRoutes>();
  else throw std::invalid_argument("Flash shared: invalid route count");
}

void launch_mxfp4_retile(const MoeExpertView* views, int experts, bool restore,
                         cudaStream_t stream) {
  if (!views || experts <= 0 || experts > kFlashExpertCount)
    throw std::invalid_argument("MXFP4: invalid expert table");
  auto convert = [&]<bool Restore>() {
    retile_kernel<kHidden, Restore><<<dim3(kInter / 16, experts, 2), 256, 0, stream>>>(views);
    DGPP_CUDA_OK(cudaGetLastError());
    retile_kernel<kInter, Restore><<<dim3(kHidden / 16, experts), 256, 0, stream>>>(views);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  if (restore)
    convert.template operator()<true>();
  else
    convert.template operator()<false>();
}

void launch_mxfp4_retile_latent(const MoeExpertView* views, int experts, cudaStream_t stream,
                                int latent, int inner) {
  if (!views || experts <= 0 || experts > 512)
    throw std::invalid_argument("MXFP4: invalid latent expert table");
  dispatch_latent_expert(latent, inner, [&]<int Latent, int Inner>() {
    retile_kernel<Latent, false, 0><<<dim3(Inner / 16, experts), 256, 0, stream>>>(views);
    DGPP_CUDA_OK(cudaGetLastError());
    retile_kernel<Inner, false, 1><<<dim3(Latent / 16, experts), 256, 0, stream>>>(views);
    DGPP_CUDA_OK(cudaGetLastError());
  });
}

void launch_mxfp4_pack_scales(const MoeExpertView* views, int experts, uint8_t* packed, cudaStream_t stream) {
  static_assert(kFlashScaleBytesPerMatrix == kHidden * kInter / 128 && kFlashScaleBytesPerMatrix % 256 == 0);
  if (!views || !packed || experts <= 0 || experts > kFlashExpertCount)
    throw std::invalid_argument("MXFP4: invalid scale cache");
  pack_scales_kernel<<<dim3(kFlashScaleBytesPerMatrix / 256, 3 * experts), 256, 0, stream>>>(views, packed);
  DGPP_CUDA_OK(cudaGetLastError());
}

void launch_mxfp4_tiled(const uint16_t* hidden, const int32_t* ids, const int64_t* positions,
                        const MoeExpertView* views, uint16_t* act, float* out, void* scratch,
                        int tokens, int routes, float limit, cudaStream_t stream, const uint8_t* packed) {
  if (tokens <= 0 || tokens > kFlashExpertRows || !scratch)
    throw std::invalid_argument("MXFP4: invalid tiled decode");
  auto* plan = static_cast<Plan*>(scratch);
  const auto launch = [&]<int Routes, int Experts>() {
    const int count = tokens * Routes;
    plan_kernel<Routes, Experts>
        <<<1, kFlashExpertRows * Routes, 0, stream>>>(ids, positions, plan, count);
    DGPP_CUDA_OK(cudaGetLastError());
    const auto project = [&]<bool Interleave>() {
      tiled_kernel<false, Routes, Interleave>
          <<<count * (kInter / 16), 128, 0, stream>>>(hidden, views, act, plan, limit, packed);
      DGPP_CUDA_OK(cudaGetLastError());
      tiled_kernel<true, Routes, Interleave>
          <<<count * (kHidden / 128), 128, 0, stream>>>(act, views, out, plan, limit, packed);
      DGPP_CUDA_OK(cudaGetLastError());
    };
    // A top-k router selects each expert at most once per token. Up to
    // eight tokens fit in one group and need no interleaving arithmetic.
    if (tokens <= 8) project.template operator()<false>();
    else project.template operator()<true>();
  };
  if (routes == kFlashExpertRoutes)
    launch.template operator()<kFlashExpertRoutes, kFlashExpertCount>();
  else if (routes == kFlashDraftRoutes)
    launch.template operator()<kFlashDraftRoutes, kFlashDraftCount>();
  else
    throw std::invalid_argument("MXFP4: unsupported route count");
}
}  // namespace dgpp
