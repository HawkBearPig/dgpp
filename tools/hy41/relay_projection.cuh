// Private to the interval diagnostic's tile build, inside dgpp::hy41.
#include "relay_compact.cuh"

namespace {

// Three warps decode independent 1024-column superblocks concurrently.
// Only the warp holding the current FP32 accumulator can perform the
// next 64 MMA instructions. Each lane passes all four accumulator words
// to the same lane of the next warp, with no rounding or partial sums.
template <bool Input, bool Compact>
__device__ __forceinline__ void relay_tile(const PackedGroup& g, int rows) {
  dgpp_pdl_preamble();
  constexpr int K = 3072;
  const int lane = threadIdx.x % 32, r = lane / 4, t = lane % 4;
  const int warp = threadIdx.x / 32, group = warp / 3, part = warp % 3;
  const int block = blockIdx.x;
  int matrix, n0;
  if constexpr (Input) {
    // Every three CTAs cover 16 latent, gate and up channels. The first
    // owns two latent tiles. Each other CTA keeps a gate/up pair together.
    const int which = block % 3;
    matrix = which ? group + 1 : 0;
    n0 = (block / 3) * 16 + (which ? which - 1 : group) * 8;
  } else {
    // Exactly 32 Q tiles and 18 KV tiles. No padded columns.
    matrix = block >= 32;
    n0 = (block - matrix * 32) * 8;
  }
  const auto& p = g.p[matrix];
  const auto& w = p.w;
  const int n = n0 + r;
  const uint32_t eb = w.rows[2 * n], tag = w.rows[2 * n + 1], ee = w.rows[2 * n + 2];
  const uint32_t base7 = (tag >> 23) << 7;
  const auto* packed = reinterpret_cast<const uint4*>(w.packed) + (n * 3 + part) * 96;
  auto column = [&](int i) { return (i / 2) * 8 + 2 * t + i % 2; };
  uint4 a[8], b[8], code[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int u = column(i);
    a[i] = packed[u];
    b[i] = packed[32 + u];
    code[i] = packed[64 + u];
  }
  uint4 weight[4][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      // Escape indices and native BF16 row strides use the entire K.
      const int col = part * 1024 + s * 256 + 8 * column(i);
      const uint4 m = s < 2 ? a[i] : b[i];
      const uint32_t lo = s & 1 ? m.z : m.x, hi = s & 1 ? m.w : m.y;
      const auto exp = bf12_gemv::word_of(code[i], s);
      if (tag & kBf12RawRow) {
        weight[s][i] = *reinterpret_cast<const uint4*>(w.raw + (tag & ~kBf12RawRow) * K + col);
      } else if constexpr (Compact) {
        weight[s][i] = relay_compact_pairs(lo, hi, exp, base7, col, w.esc, eb, ee);
      } else {
        weight[s][i] = expand_pairs(lo, hi, exp, base7, col, w.esc, eb, ee);
      }
    }
  }
  // HC still owns the activation until this wait. Issue the same first
  // four activation loads in every warp before waiting on a sibling.
  dgpp_pdl_wait();
  auto activation = [&](int s, int i) {
    const int offset = r * K + part * 1024 + s * 256 + 8 * column(i);
    return interval_activation(p.act, offset, r < rows);
  };
  uint4 first[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) first[i] = activation(0, i);

  __shared__ float4 carry[Input ? 2 : 1][32];
  __shared__ uint32_t up[32];
  uint32_t bits = 0;
#pragma unroll 1
  for (int turn = 0; turn < 3; ++turn) {
    if (part == turn) {
      const float4 prior = turn ? carry[group][lane] : make_float4(0, 0, 0, 0);
      float sum[4] = {prior.x, prior.y, prior.z, prior.w};
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int s = step / 2, base = 4 * (step % 2);
        uint4 x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          x[i] = step ? activation(s, base + i) : first[i];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          interval_mma(sum, x[i], weight[s][base + i]);
      }
      if (turn < 2) {
        carry[group][lane] = make_float4(sum[0], sum[1], sum[2], sum[3]);
      } else {
        bits = sink_tc::pack_bf16x2(sum[0], sum[1]);
        if constexpr (Input)
          if (matrix == 2) up[lane] = bits;
      }
    }
    // Only the receiving lane reuses its carry slot. The last barrier
    // also publishes the rounded up values to the matching gate warp.
    if (turn < 2 || Input) __syncthreads();
  }
  if (part != 2 || r >= rows) return;
  if constexpr (!Input) {
    *reinterpret_cast<uint32_t*>(static_cast<B*>(p.out) + r * w.n + n0 + 2 * t) = bits;
  } else if (matrix != 2) {
    auto* dest = static_cast<B*>(g.p[0].out) + r * 384 + n0 + 2 * t;
    if (!matrix) {
      *reinterpret_cast<uint32_t*>(dest) = bits;
    } else {
      const uint32_t partner = up[lane];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float a = bf16_bits_to_float(B(bits >> (16 * i)));
        const float b = bf16_bits_to_float(B(partner >> (16 * i)));
        dest[rows * 384 + i] = swiglu_clamp(a, b, INFINITY);
      }
    }
  }
}

// Separate entry points keep the original compiler register policy as
// a control. The Low grid can spend more registers per thread. The
// larger Input grid needs room for two blocks on each SM.
template <bool Input>
__global__ __launch_bounds__(Input ? 192 : 96) void relay_standard_kernel(
    const __grid_constant__ PackedGroup g, int rows, const int64_t*, int) {
  relay_tile<Input, false>(g, rows);
}

template <bool Input, bool Compact>
__global__ __launch_bounds__(Input ? 192 : 96, Compact ? (Input ? 2 : 4) : 1)
void relay_projection_kernel(const __grid_constant__ PackedGroup g, int rows, const int64_t*, int) {
  relay_tile<Input, Compact>(g, rows);
}
}  // namespace

extern "C" bool hy41_relay_projection(cudaKernelNodeParams* h, int rows, bool input, int variant) {
  if (!h || !h->kernelParams) return false;
  for (int j = 0; j < 4; ++j)
    if (!h->kernelParams[j]) return false;
  if (!hy41_interval_product(h, rows, input ? PairedInput : Low, 0)) return false;
  const auto& g = *static_cast<const PackedGroup*>(h->kernelParams[0]);
  for (int j = 0; j < (input ? 1 : 2); ++j)
    if (reinterpret_cast<uintptr_t>(g.p[j].out) & 3) return false;
  if (variant == 1)
    h->func = input ? reinterpret_cast<void*>(relay_standard_kernel<true>)
                    : reinterpret_cast<void*>(relay_standard_kernel<false>);
  else if (variant == 3)
    h->func = input ? reinterpret_cast<void*>(relay_projection_kernel<true, true>)
                    : reinterpret_cast<void*>(relay_projection_kernel<false, true>);
  else if (variant == 2)
    h->func = input ? reinterpret_cast<void*>(relay_projection_kernel<true, false>)
                    : reinterpret_cast<void*>(relay_projection_kernel<false, false>);
  else return false;
  h->gridDim.x = input ? 72 : 50;
  h->blockDim.x = input ? 192 : 96;
  return true;
}
