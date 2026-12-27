#include <algorithm>
#include <cfloat>
#include <stdexcept>
#include <string>

#include <cuda/atomic>
#include <cuda_fp8.h>

#include "common/cuda_check.hpp"
#include "kernels/bf12_gemv.cuh"
#include "kernels/moe_route_tables.hpp"
#include "kernels/moe_w4a4.hpp"
#include "kernels/pdl.cuh"
#include "models/hy41/engram.hpp"
#include "models/hy41/kernels.hpp"
#include "models/hy41/overlap.hpp"
#ifdef DGPP_HY41_CRITICAL
#include "critical_types.cuh"
#endif

namespace dgpp::hy41 {
namespace {
constexpr int kThreads = 256;
constexpr unsigned kAll = 0xffffffffu;

__device__ float f(B x) {
  return bf16_bits_to_float(x);
}
__device__ B b(float x) {
  return float_to_bf16_bits(x);
}
__device__ float rounded(float x) {
  return f(b(x));
}
__device__ float sigmoid(float x) {
  return 1.f / (1.f + expf(-x));
}

__device__ float warp_sum(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(kAll, x, i);
  return x;
}

// Broadcast to every thread before the next invocation reuses sums.
__device__ float sum(float x) {
  __shared__ float sums[kThreads / 32];
  const int tid = threadIdx.x;
  x = warp_sum(x);
  if (tid % 32 == 0) sums[tid / 32] = x;
  __syncthreads();
  x = warp_sum(tid % 32 < kThreads / 32 ? sums[tid % 32] : 0.f);
  __syncthreads();
  return x;
}

__device__ int physical(TokenPages p, int row, int pos) {
  const int block = p.tables[size_t(p.requests[row]) * p.blocks + pos / kBlock];
  return block * kBlock + pos % kBlock;
}

__global__ void embed_kernel(TokenPages p, const int64_t* tokens, const B* table, B* residual,
                             int hidden) {
  dgpp_pdl_wait();
  const int row = blockIdx.x;
  const int pos = p.positions[row];
  const int token = pos < 0 ? 0 : int(tokens[row]);
  if (!threadIdx.x && pos >= 0) p.ids[physical(p, row, pos)] = token;
  for (int i = threadIdx.x; i < hidden / 8; i += blockDim.x) {
    const auto val = reinterpret_cast<const uint4*>(table + size_t(token) * hidden)[i];
#pragma unroll
    for (int s = 0; s < 4; ++s)
      reinterpret_cast<uint4*>(residual + size_t(4 * row + s) * hidden)[i] = val;
  }
}

__global__ void hc_dot(Hyper hc, const B* residual, float* mixes, int hidden, float eps,
                       float hc_eps, float magnitude) {
  dgpp_pdl_wait();
  const int j = blockIdx.x, row = blockIdx.y;
  const B* in = residual + size_t(row) * hidden * 4;
  const float* w = hc.fn + size_t(j) * hidden * 4;
  float dot = 0.f, sq = 0.f;
  for (int i = threadIdx.x; i < 4 * hidden; i += kThreads) {
    const float value = f(in[i]);
    dot = fmaf(value, w[i], dot);
    sq = fmaf(value, value, sq);
  }
  const float product = sum(dot);
  const float scale = rsqrtf(sum(sq) / (4 * hidden) + eps);
  if (!threadIdx.x)
    mixes[row * gridDim.x + j] =
        (j < 4 ? 1.f : magnitude) * sigmoid(product * scale * hc.scale[j / 4] + hc.base[j]) +
        hc_eps;
}

// All eight coefficient vectors read the same input and norm. Larger
// batches have enough blocks to assign an entire token to each one.
__global__ void hc_dot_all(Hyper hc, const B* residual, float* mixes, int hidden, float eps,
                           float hc_eps, float magnitude) {
  dgpp_pdl_wait();
  const int row = blockIdx.x;
  const B* in = residual + size_t(row) * hidden * 4;
  float dot[8]{}, sq = 0.f;
  for (int i = threadIdx.x; i < 4 * hidden; i += kThreads) {
    const float value = f(in[i]);
    sq = fmaf(value, value, sq);
#pragma unroll
    for (int j = 0; j < 8; ++j) dot[j] = fmaf(value, hc.fn[size_t(j) * hidden * 4 + i], dot[j]);
  }
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  __shared__ float partial[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float local = warp_sum(dot[j]);
    if (!lane) partial[j][warp] = local;
  }
  const float scale = rsqrtf(sum(sq) / (4 * hidden) + eps);
  const float product = warp_sum(lane < 8 ? partial[warp][lane] : 0.f);
  if (!lane)
    mixes[row * 8 + warp] = (warp < 4 ? 1.f : magnitude) *
                                sigmoid(product * scale * hc.scale[warp / 4] + hc.base[warp]) +
                            hc_eps;
}

template <bool Full>
__global__ void hc_collapse(const B* residual, const B* norm, const float* mixes, float* post,
                            B* output, int hidden, float eps) {
  dgpp_pdl_wait();
  if constexpr (Full) hidden = 3072;
  float values[Full ? 12 : 1]{};
  const int row = blockIdx.x;
  const float* gates = mixes + row * (post ? 8 : 4);
  if (post && threadIdx.x < 4) post[4 * row + threadIdx.x] = gates[4 + threadIdx.x];
  const B* in = residual + size_t(row) * hidden * 4;
  B* out = output + size_t(row) * hidden;
  float sq = 0.f;
  for (int j = 0; j < hidden / kThreads + (hidden % kThreads != 0); ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i >= hidden) break;
    float value = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) value = fmaf(gates[s], f(in[s * hidden + i]), value);
    value = rounded(value);
    if constexpr (Full)
      values[j] = value;
    else
      out[i] = b(value);
    sq += value * value;
  }
  const float inv = rsqrtf(sum(sq) / hidden + eps);
  for (int j = 0; j < hidden / kThreads + (hidden % kThreads != 0); ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i >= hidden) break;
    const float value = Full ? values[j] : f(out[i]);
    out[i] = b(rounded(value * inv) * f(norm[i]));
  }
}

// The norm, gates and the two sublayer outputs are independent of
// the four residual streams. This lets the compiler issue their loads
// together, before the first in-place update of a residual channel.
template <bool Full>
__global__ void hc_expand(const B* __restrict__ x, const B* __restrict__ shared,
                          const B* __restrict__ norm, const float* __restrict__ post,
                          B* __restrict__ residual, int hidden, float eps) {
  dgpp_pdl_wait();
  if constexpr (Full) hidden = 3072;
  float values[Full ? 12 : 1]{};
  const int row = blockIdx.x;
  const size_t off = size_t(row) * hidden;
  auto input = [&](int i) {
    const float a = f(x[off + i]);
    return shared ? rounded(a + f(shared[off + i])) : a;
  };
  float sq = 0.f;
  for (int j = 0; j < hidden / kThreads + (hidden % kThreads != 0); ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i >= hidden) break;
    const float value = input(i);
    if constexpr (Full) values[j] = value;
    sq += value * value;
  }
  const float inv = rsqrtf(sum(sq) / hidden + eps);
  for (int j = 0; j < hidden / kThreads + (hidden % kThreads != 0); ++j) {
    const int i = threadIdx.x + j * kThreads;
    if (i >= hidden) break;
    const float value = rounded(rounded((Full ? values[j] : input(i)) * inv) * f(norm[i]));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      B& r = residual[4 * off + s * hidden + i];
      r = b(fmaf(value, post[row * 4 + s], f(r)));
    }
  }
}

// The decode block has four groups of kThreads. Only the first group
// reduces the 12 pieces of a channel norm so the FMA order and both
// shuffle trees match sum() in the separate kernels.
__device__ __forceinline__ float hc_decode_inv(const float* values, float* partial, float eps) {
  constexpr int H = 3072;
  const int tid = threadIdx.x, lane = tid % 32;
  __syncthreads();
  if (tid < kThreads) {
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < H / kThreads; ++j) {
      const float a = values[tid + j * kThreads];
      sq = fmaf(a, a, sq);
    }
    sq = warp_sum(sq);
    if (!lane) partial[tid / 32] = sq;
  }
  __syncthreads();
  return rsqrtf(warp_sum(lane < 8 ? partial[lane] : 0.f) / H + eps);
}

// Each thread expands and collapses the same three channels. Between
// those two operations the four groups each read the complete updated
// row from shared memory to compute two of the eight mixer dot products.
// The only global residual traffic is the in-place update.
__global__ __launch_bounds__(4 * kThreads) void hc_decode_expand_collapse(
    Hyper hc, const B* x, const B* shared, const B* __restrict__ norm,
    const B* __restrict__ next_norm, B* residual, B* output, float* mixes, float* post, float eps,
    float hc_eps, float magnitude, bool gathered) {
  dgpp_pdl_preamble();
  // One set of eight FP32 mixer rows serves the entire batch. Distribute
  // the 128-byte lines across blocks while the preceding transfer runs.
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 8 * 4 * 3072 / 32;
       i += gridDim.x * blockDim.x)
    asm volatile("prefetch.global.L2 [%0];" : : "l"(hc.fn + 32 * i));
  dgpp_pdl_wait();
  // Once all blocks reach this point the next projection can read
  // immutable weights. Its PDL wait still guards every activation
  // read until all the normalized rows have been written.
  dgpp_pdl_release();
  constexpr int H = 3072, Threads = 4 * kThreads, Pieces = H / Threads;
  const int row = blockIdx.x, t = threadIdx.x, group = t / kThreads;
  const int tid = t % kThreads, lane = tid % 32, warp = tid / 32;
  const int off = row * H;
  __shared__ float channel[H], partial[9][8], gates[4];
  __shared__ B updated[4 * H];
  float input[Pieces], values[4][Pieces];
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    const int col = t + Threads * j;
    // The TP4 gather holds complete BF16 channels in [owner, row, 768].
    constexpr int width = H / 4;
    const int src =
        gathered ? ((col / width) * int(gridDim.x) + row) * width + col % width : off + col;
    const float a = f(x[src]);
    channel[col] = input[j] = shared ? rounded(a + f(shared[off + col])) : a;
#pragma unroll
    for (int s = 0; s < 4; ++s) values[s][j] = f(residual[4 * off + s * H + col]);
  }
  const float inv = hc_decode_inv(channel, partial[8], eps);
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    const int col = t + Threads * j;
    const float delta = rounded(rounded(input[j] * inv) * f(norm[col]));
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int i = s * H + col;
      const B v = b(fmaf(delta, post[4 * row + s], values[s][j]));
      residual[4 * off + i] = updated[i] = v;
      values[s][j] = f(v);
    }
  }
  __syncthreads();  // All old post gates consumed, partial[8] can be reused.

  float a = 0.f, bdot = 0.f, sq = 0.f;
  const float* coeff = hc.fn + group * 4 * H;
#pragma unroll 6
  for (int j = 0; j < 4 * H / kThreads; ++j) {
    const int i = tid + j * kThreads;
    const float v = f(updated[i]);
    a = fmaf(v, coeff[i], a);
    bdot = fmaf(v, coeff[16 * H + i], bdot);
    sq = fmaf(v, v, sq);
  }
  a = warp_sum(a);
  bdot = warp_sum(bdot);
  if (!lane) {
    partial[group][warp] = a;
    partial[group + 4][warp] = bdot;
  }
  if (!group) {
    sq = warp_sum(sq);
    if (!lane) partial[8][warp] = sq;
  }
  __syncthreads();
  if (!group) {
    const float scale = rsqrtf(warp_sum(lane < 8 ? partial[8][lane] : 0.f) / (4 * H) + eps);
    const float product = warp_sum(lane < 8 ? partial[warp][lane] : 0.f);
    if (!lane) {
      const float gate = (warp < 4 ? 1.f : magnitude) *
                             sigmoid(product * scale * hc.scale[warp / 4] + hc.base[warp]) +
                         hc_eps;
      mixes[8 * row + warp] = gate;
      if (warp < 4)
        gates[warp] = gate;
      else
        post[4 * row + warp - 4] = gate;
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    float v = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) v = fmaf(gates[s], values[s][j], v);
    channel[t + Threads * j] = input[j] = rounded(v);
  }
  const float next_inv = hc_decode_inv(channel, partial[8], eps);
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    const int col = t + Threads * j;
    output[off + col] = b(rounded(input[j] * next_inv) * f(next_norm[col]));
  }
}

// Keep the four updated streams in registers through the next input norm.
// The old post gates have all been consumed at the first dot reduction
// barrier, so the new gates can use the same array.
__global__ void hc_expand_collapse(Hyper hc, const B* __restrict__ x, const B* __restrict__ shared,
                                   const B* __restrict__ norm, const B* __restrict__ next_norm,
                                   B* __restrict__ residual, B* __restrict__ output,
                                   float* __restrict__ mixes, float* __restrict__ post, float eps,
                                   float hc_eps, float magnitude) {
  dgpp_pdl_wait();
  constexpr int H = 3072, Pieces = H / kThreads;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const size_t off = size_t(row) * H;
  float update[Pieces], sq = 0.f;
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    const size_t i = off + j * kThreads + tid;
    const float a = f(x[i]);
    update[j] = shared ? rounded(a + f(shared[i])) : a;
    sq = fmaf(update[j], update[j], sq);
  }
  const float inv = rsqrtf(sum(sq) / H + eps);
#pragma unroll
  for (int j = 0; j < Pieces; ++j)
    update[j] = rounded(rounded(update[j] * inv) * f(norm[j * kThreads + tid]));

  // Walk the 48 values in exactly the same order as hc_dot_all.
  float values[4][Pieces], dot[8]{};
  sq = 0.f;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float gate = post[row * 4 + s];
#pragma unroll
    for (int k = 0; k < Pieces; ++k) {
      const int i = s * H + k * kThreads + tid;
      B& z = residual[4 * off + i];
      z = b(fmaf(update[k], gate, f(z)));
      const float value = f(z);
      values[s][k] = value;
      sq = fmaf(value, value, sq);
#pragma unroll
      for (int j = 0; j < 8; ++j) dot[j] = fmaf(value, hc.fn[j * 4 * H + i], dot[j]);
    }
  }

  // The ninth reduction is the common RMS denominator. Each warp
  // combines one mix across the eight input warps.
  __shared__ float partial[9][8], gates[4];
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const float local = warp_sum(j == 8 ? sq : dot[j]);
    if (!lane) partial[j][warp] = local;
  }
  __syncthreads();
  const float scale = rsqrtf(warp_sum(lane < 8 ? partial[8][lane] : 0.f) / (4 * H) + eps);
  const float product = warp_sum(lane < 8 ? partial[warp][lane] : 0.f);
  if (!lane) {
    const float gate = (warp < 4 ? 1.f : magnitude) *
                           sigmoid(product * scale * hc.scale[warp / 4] + hc.base[warp]) +
                       hc_eps;
    mixes[8 * row + warp] = gate;
    if (warp < 4)
      gates[warp] = gate;
    else
      post[4 * row + warp - 4] = gate;
  }
  __syncthreads();

  float out[Pieces];
  sq = 0.f;
#pragma unroll
  for (int k = 0; k < Pieces; ++k) {
    float v = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) v = fmaf(gates[s], values[s][k], v);
    out[k] = rounded(v);
    sq = fmaf(out[k], out[k], sq);
  }
  const float next_inv = rsqrtf(sum(sq) / H + eps);
#pragma unroll
  for (int k = 0; k < Pieces; ++k) {
    const int col = k * kThreads + tid;
    output[off + col] = b(rounded(out[k] * next_inv) * f(next_norm[col]));
  }
}

// Exactly eight adjacent original BF16 elements of a superblock, a
// paired tail step, or a full/partial tail. Both expert widths and
// Engram's K=96 are multiples of 32, so no row needs a padding byte.
__device__ __forceinline__ uint4 unpack8(Bf12Matrix m, int row, int col) {
  const uint32_t tag = m.rows[2 * row + 1];
  if (tag & kBf12RawRow)
    return *reinterpret_cast<const uint4*>(m.raw + size_t(tag ^ kBf12RawRow) * m.k + col);
  const int sb = col / 1024, step = (col & 1023) / 256, lane = (col & 255) / 8;
  const auto* p = m.packed + size_t(row) * (m.k * 3 / 2) + sb * kBf12SuperBytes;
  const int tail = m.k % 1024;
  int sm, ex;
  if (sb < m.k / 1024) {
    sm = (step / 2) * 512 + lane * 16 + (step % 2) * 8;
    ex = 1024 + lane * 16 + step * 4;
  } else if (tail >= 512 && step < 2) {
    sm = lane * 16 + step * 8;
    ex = 512 + lane * 8 + step * 4;
  } else {
    sm = step * 384 + lane * 8;
    ex = step * 384 + min(256, tail - step * 256) + lane * 4;
  }
  const uint2 bits = *reinterpret_cast<const uint2*>(p + sm);
  const uint32_t codes = *reinterpret_cast<const uint32_t*>(p + ex);
  return bf12_gemv::expand_step(bits.x, bits.y, codes, tag >> 16, col, m.esc, m.rows[2 * row],
                                m.rows[2 * row + 2]);
}

struct Hash {
  int first, count, pad;
  int64_t multiplier[3];
  int mod[16];
  size_t base[16];
  const B* norm[16];
  const int32_t* lookup;
  const B* table;
  Bf12Matrix packed;
};

__device__ __forceinline__ size_t hash_row(const Hash& h, TokenPages p, int row, int head,
                                           int pos) {
  int64_t id = 0;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const int token = pos >= d ? p.ids[physical(p, row, pos - d)] : h.pad;
    const int v = h.lookup[token >= kLookupSize ? h.pad : token];
    if (d < 2 || head >= 8) id ^= int64_t(v) * h.multiplier[d];
  }
  int idx = id % h.mod[head];
  if (idx < 0) idx += h.mod[head];
  return h.base[head] + idx;
}

__global__ void mapped_indices(Hash h, TokenPages p, int n, int32_t* count, int32_t* indices) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) *count = 16 * n;
  if (i >= 16 * n) return;
  const int row = i / 16, pos = p.positions[row];
  indices[i] = pos < 0 ? -1 : int32_t(hash_row(h, p, row, i % 16, pos));
}

// One warp owns a 96-wide head. The checkpoint stores the original BF16
// values. Apply the training graph's per-vector E4M3 round trip on read.
template <bool Staged>
__global__ void lookup_kernel(Hash h, TokenPages p, B* out) {
  dgpp_pdl_wait();
  const int row = blockIdx.x;
  const int lane = threadIdx.x & 31, head = threadIdx.x / 32;
  const int pos = p.positions[row];
  out += size_t(row) * kEngramWidth + head * 96;
  if (pos < 0 || head < h.first || head >= h.first + h.count) {
    for (int i = lane; i < 96; i += 32) out[i] = 0;
    return;
  }
  const size_t item = Staged ? size_t(row) * 16 + head : hash_row(h, p, row, head, pos);
  __shared__ __align__(16) B decoded[16][96];
  const B* values;
  if (h.packed.packed) {
    if (lane < 12)
      reinterpret_cast<uint4*>(decoded[head])[lane] = unpack8(h.packed, item, lane * 8);
    __syncwarp();
    values = decoded[head];
  } else {
    values = h.table + 96 * item;
  }
  float x[3];
  float amax = 1e-12f;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    x[j] = f(values[lane + 32 * j]);
    amax = fmaxf(amax, fabsf(x[j]));
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(kAll, amax, d));
  const float scale = rounded(amax / 448.f);
  float sq = 0.f;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const float q = static_cast<float>(__nv_fp8_e4m3(rounded(x[j] / scale)));
    x[j] = rounded(x[j] + rounded(rounded(q * scale) - x[j]));
    sq += x[j] * x[j];
  }
  const float inv = rsqrtf(warp_sum(sq) / 96 + FLT_EPSILON);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = lane + j * 32;
    out[i] = b(rounded(x[j] * inv) * f(h.norm[head][i]));
  }
}

struct Injection {
  int pad, image, video;
  const B *value_bias, *gamma, *bias[4], *nk[4], *nq[4], *branch[4];
};

__global__ void inject_kernel(Injection e, TokenPages p, const float* projected, B* residual,
                              int hidden) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, branch = blockIdx.y, pos = p.positions[row];
  if (pos < 0) return;
  const int token = p.ids[physical(p, row, pos)];
  if (token == e.pad || token == e.image || token == e.video) return;
  auto* x = residual + size_t(4 * row + branch) * hidden;
  const auto* v = projected + size_t(row) * hidden;
  const auto* k = v + size_t(branch + 1) * gridDim.x * hidden;
  float vv = 0.f, kk = 0.f, qq = 0.f;
  for (int i = threadIdx.x; i < hidden; i += kThreads) {
    const float value = rounded(v[i] + f(e.value_bias[i]));
    const float key = rounded(k[i] + f(e.bias[branch][i]));
    const float query = f(x[i]);
    vv += value * value;
    kk += key * key;
    qq += query * query;
  }
  const float vi = rsqrtf(sum(vv) / hidden + FLT_EPSILON);
  const float ki = rsqrtf(sum(kk) / hidden + FLT_EPSILON);
  const float qi = rsqrtf(sum(qq) / hidden + FLT_EPSILON);
  float product = 0.f;
  for (int i = threadIdx.x; i < hidden; i += kThreads) {
    const float key = rounded(k[i] + f(e.bias[branch][i]));
    const float kn = rounded(rounded(key * ki) * f(e.nk[branch][i]));
    const float qn = rounded(rounded(f(x[i]) * qi) * f(e.nq[branch][i]));
    product += rounded(kn * qn);
  }
  const float dot = rounded(rounded(sum(product)) * rsqrtf(float(hidden)));
  const float root = rounded(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
  const float gate = rounded(sigmoid(dot == 0.f ? 0.f : copysignf(root, dot)));
  for (int i = threadIdx.x; i < hidden; i += kThreads) {
    const float value = rounded(v[i] + f(e.value_bias[i]));
    const float signal = rounded(rounded(value * vi) * f(e.gamma[i]));
    const float delta = rounded(rounded(signal * gate) + rounded(signal * f(e.branch[branch][i])));
    x[i] = b(f(x[i]) + delta);
  }
}

constexpr int kGateBytes = 2 * 384 * 1536 * 3 / 2;
constexpr int kReaderBlocks = 16;

bool can_prefetch_pair(const DecodeOverlap& overlap) {
  const auto& s = l2_prefetch_settings();
  const size_t cap = s.boundary_window_bytes ? s.boundary_window_bytes : s.window_bytes;
  return overlap.reads.enabled() && s.form == L2PrefetchForm::Load &&
         s.ffn_rate.value_or(overlap.reads.boundary_rate()) == PrefetchRate::Light &&
         cap >= 2 * kGateBytes;
}

// The first gate/up CTAs consume the first two tiles, in ascending
// expert order. Fetch their immutable BF12 rows while the gathered
// latent is in flight. Eight blocks per expert, two vectors per thread.
__device__ __forceinline__ void read_pair(const uint8_t* packed, const MoeTile* tiles,
                                          const int32_t* tile_count, int max_tiles, int experts) {
  // An active row selects 16 distinct experts. Repeated experts share
  // one tile across rows. Padding contributes none and leaves stale IDs
  // beyond the live prefix.
  const int live = *tile_count;
  if (live < 16 || live > max_tiles) return;
  const auto tile = tiles[blockIdx.x % 2];
  if (tile.m0 || unsigned(tile.seg) >= unsigned(experts)) return;
  constexpr int vectors = kGateBytes / sizeof(uint4);
  constexpr int stride = (kReaderBlocks / 2) * kThreads;
  static_assert(vectors % (2 * stride) == 0);
  const auto* p = reinterpret_cast<const uint4*>(packed) + size_t(tile.seg) * vectors;
  const int first = (blockIdx.x / 2) * kThreads + threadIdx.x;
  unsigned fold = 0;
#pragma unroll 1
  for (int i = first; i < vectors; i += 2 * stride) {
    const auto a = __ldcg(p + i);
    const auto b = __ldcg(p + i + stride);
    fold ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
  }
  // Keep every vector load observable without any global writes.
  __shared__ volatile unsigned sink[kThreads];
  sink[threadIdx.x] = fold;
}

__global__ void prefetch_routed_pair(const uint8_t* packed, const MoeTile* tiles,
                                     const int32_t* tile_count, int max_tiles, int experts) {
  dgpp_pdl_wait();
  read_pair(packed, tiles, tile_count, max_tiles, experts);
}

// Each stage holds one 32-element K slice of the two operands. The
// eight-element pad keeps the 16-byte activation loads bank-disjoint.
__device__ void copy16(B* dst, const B* src, bool valid) {
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src),
               "r"(valid ? 16 : 0));
}

// One warp computes eight output columns. Adjacent lanes keep the
// contiguous eight-element vectors until the warp transposes them into
// natural K-order MMA fragments. A short batch fits in a single staged
// activation, including both halves of the gate and up projection.
template <int M, bool Gate, int Warps>
__device__ __forceinline__ void short_product(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* tile_count, const int32_t* gather, B* activation, float* partial, float limit,
    int x, int y) {
  if (y >= *tile_count) return;
  // In up to four warps, transpose two adjacent 32-column steps
  // together in registers. Keep the shared exchange for the larger
  // prefill block to limit its register footprint.
  constexpr bool Paired = Warps <= 4;
  constexpr int K = Gate ? 1536 : 384, N = Gate ? 384 : 1536;
  constexpr int Half = Gate ? Warps / 2 : Warps;
  const auto tile = tiles[y];
  const auto seg = segments[tile.seg];
  const int start = seg.row0 + tile.m0, count = min(M, seg.rows - tile.m0);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, r = lane / 4, t = lane % 4;
  constexpr int Slice = Gate && M == 32 ? 512 : K, Groups = M == 32 ? 2 : 1;
  __shared__ __align__(16) B acts[M][Slice + 8];
  __shared__ __align__(16) B trans[Warps][8][40];
  __shared__ float gate[Half][32][Groups][4];
  const int col0 = (x * Half + warp % Half) * 8;
  const int wr = seg.expert * N * (Gate ? 2 : 1) + (Gate && warp >= Half ? N : 0) + col0 + r;
  const uint32_t tag = w.rows[2 * wr + 1], eb = w.rows[2 * wr], ee = w.rows[2 * wr + 2];
  const auto* packed = w.packed + size_t(wr) * (K * 3 / 2);
  const B* raw = (tag & kBf12RawRow) ? w.raw + size_t(tag & ~kBf12RawRow) * K : nullptr;
  for (int i = tid; i < count * (Slice / 8); i += Warps * 32) {
    const int row = i / (Slice / 8), col = (i % (Slice / 8)) * 8;
    const int src = Gate ? gather[start + row] : start + row;
    copy16(acts[row] + col, input + size_t(src) * K + col, true);
    if constexpr (M * Slice / 8 > Warps * 32 * 16)
      if (i / (Warps * 32) == 15) asm volatile("cp.async.commit_group;");
  }
  asm volatile("cp.async.commit_group;");
  float sums[Groups][4]{};
  auto* scratch = trans[warp];
  // Each packed gate/up vector holds eight weights per K step.
  // In the register path each lane needs two neighboring vectors
  // before the butterfly. The shared path takes one per lane.
  auto vector_index = [&](int j) { return Paired ? 8 * (j / 2) + 2 * t + j % 2 : 4 * j + t; };
  // Fetch the first 1024 gate/up columns or the entire down row
  // before waiting on the input.
  uint4 sm0[8], sm1[8], codes[8];
  uint2 ds[12];
  uint32_t de[12];
  if constexpr (Gate) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int t0 = vector_index(j);
      sm0[j] = *reinterpret_cast<const uint4*>(packed + t0 * 16);
      sm1[j] = *reinterpret_cast<const uint4*>(packed + 512 + t0 * 16);
      codes[j] = *reinterpret_cast<const uint4*>(packed + 1024 + t0 * 16);
    }
  } else if constexpr (Paired) {
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int col = 64 * j + 16 * t;
      const auto* p = packed + col / 256 * 384;
      const auto v = *reinterpret_cast<const uint4*>(p + col % 256);
      const auto x = *reinterpret_cast<const uint2*>(p + (col < 256 ? 256 : 128) + col % 256 / 2);
      ds[2 * j] = make_uint2(v.x, v.y);
      ds[2 * j + 1] = make_uint2(v.z, v.w);
      de[2 * j] = x.x;
      de[2 * j + 1] = x.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      const int col = 32 * j + t * 8, l = col % 256 / 8;
      const uint8_t* p = packed + (col / 256) * 384;
      ds[j] = *reinterpret_cast<const uint2*>(p + 8 * l);
      de[j] = *reinterpret_cast<const uint32_t*>(p + (col < 256 ? 256 : 128) + 4 * l);
    }
  }
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  // On the two-warp gate tile, the first sign plane and the
  // first two exponent words are dead after column 511. Refill
  // them while the second plane feeds the next 512 columns.
  constexpr bool early_tail = Gate && M == 8 && Warps == 2;
  constexpr int steps = early_tail ? 4 : 1;
#pragma unroll steps
  for (int base = 0; base < K; base += 128) {
    if constexpr (Gate) {
      // A 32-row gate tile holds two 256-column windows. Refill
      // the consumed half as the other half feeds both MMA groups.
      if constexpr (M == 32) {
        constexpr int width = Slice / 2;
        if (base && base % width == 0) {
          if (base >= Slice) asm volatile("cp.async.wait_group 0;");
          __syncthreads();
          if (base + width < K) {
            for (int i = tid; i < count * (width / 8); i += Warps * 32) {
              const int row = i / (width / 8), col = (i % (width / 8)) * 8;
              copy16(acts[row] + (base + width) % Slice + col,
                     input + size_t(gather[start + row]) * K + base + width + col, true);
            }
            asm volatile("cp.async.commit_group;");
          }
        }
      }
      // A final pair of 256-wide planes follows the superblock.
      if (base == (early_tail ? 512 : 1024)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int t0 = vector_index(j);
          sm0[j] = *reinterpret_cast<const uint4*>(packed + 1536 + t0 * 16);
          auto pair = *reinterpret_cast<const uint2*>(packed + 2048 + t0 * 8);
          codes[j].x = pair.x;
          codes[j].y = pair.y;
        }
      }
    }
    uint2 sm[4];
    uint32_t ex[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int col = base + 32 * i + 8 * t;
      if constexpr (Gate) {
        const int step = col % 1024 / 256;
        auto use = [&](int index) {
          const auto sign = step < 2 ? sm0[index] : sm1[index];
          sm[i] = (step & 1) ? make_uint2(sign.z, sign.w) : make_uint2(sign.x, sign.y);
          ex[i] = bf12_gemv::word_of(codes[index], step);
        };
        if ((base & 128) == 0)
          use(i);
        else
          use(i + 4);
      } else {
        sm[i] = base == 0 ? ds[i] : base == 128 ? ds[i + 4] : ds[i + 8];
        ex[i] = base == 0 ? de[i] : base == 128 ? de[i + 4] : de[i + 8];
      }
    }
    constexpr int batch = Paired ? 2 : 1;
#pragma unroll
    for (int begin = 0; begin < 4; begin += batch) {
      uint32_t v[8];
      if constexpr (!Paired) __syncwarp();
#pragma unroll
      for (int j = 0; j < batch; ++j) {
        const int i = begin + j;
        const int col = base + (Paired ? 64 * (i / 2) + 16 * t + 8 * (i % 2) : 32 * i + 8 * t);
        const uint4 word =
            (tag & kBf12RawRow)
                ? *reinterpret_cast<const uint4*>(raw + col)
                : bf12_gemv::expand_step(sm[i].x, sm[i].y, ex[i], tag >> 16, col, w.esc, eb, ee);
        if constexpr (!Paired)
          *reinterpret_cast<uint4*>(scratch[r] + 8 * t) = word;
        else {
          v[4 * j] = word.x;
          v[4 * j + 1] = word.y;
          v[4 * j + 2] = word.z;
          v[4 * j + 3] = word.w;
        }
      }
      if constexpr (!Paired)
        __syncwarp();
      else {
        // Swap a bit of the two-bit lane index with the matching
        // bit of the local word index in each butterfly stage.
#pragma unroll
        for (int bit = 1; bit <= 2; bit *= 2) {
#pragma unroll
          for (int j = 0; j < 8; ++j)
            if (!(j & bit)) {
              uint32_t recv = __shfl_xor_sync(kAll, (t & bit) ? v[j] : v[j + bit], bit);
              if (t & bit)
                v[j] = recv;
              else
                v[j + bit] = recv;
            }
        }
      }
#pragma unroll
      for (int sub = 0; sub < batch; ++sub) {
        const int off = base + 32 * (begin + sub);
        uint32_t wf[4];
        if constexpr (!Paired) {
          const unsigned wb =
              static_cast<unsigned>(__cvta_generic_to_shared(scratch[lane % 8] + (lane / 8) * 8));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                       : "=r"(wf[0]), "=r"(wf[1]), "=r"(wf[2]), "=r"(wf[3])
                       : "r"(wb));
        } else {
          // Each lane now has words 0,4,...,28 relative to its
          // lane within the quartet. Interleave the two half loads.
          wf[0] = v[sub * 2];
          wf[1] = v[sub * 2 + 4];
          wf[2] = v[sub * 2 + 1];
          wf[3] = v[sub * 2 + 5];
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int group = 0; group < Groups; ++group) {
            if (group > 0 && count <= 16) break;
            auto& acc = sums[group];
            const int local = group * 16 + lane % 16;
            const unsigned ap = static_cast<unsigned>(__cvta_generic_to_shared(
                acts[(local < count ? local : 0)] + off % Slice + 16 * j + (lane / 16) * 8));
            uint32_t af[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                         : "r"(ap));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(wf[2 * j]),
                  "r"(wf[2 * j + 1]));
          }
        }
      }
    }
  }
  // Match the other product's BF16 projection, clipping, SiLU,
  // and rounding order. Only up warps store the activation.
  if constexpr (Gate) {
    if (warp < Half) {
#pragma unroll
      for (int group = 0; group < Groups; ++group)
        for (int i = 0; i < 4; ++i)
          gate[warp][lane][group][i] = fminf(rounded(sums[group][i]), limit);
    }
    __syncthreads();
    if (warp < Half) return;
  }
#pragma unroll
  for (int group = 0; group < Groups; ++group) {
    auto& acc = sums[group];
    for (int i = 0; i < 4; ++i) {
      const int row = group * 16 + r + 8 * (i / 2);
      if (row >= count) continue;
      const size_t dst = size_t(start + row) * N + col0 + t * 2 + i % 2;
      if constexpr (Gate) {
        const float g = gate[warp - Half][lane][group][i],
                    u = fminf(fmaxf(rounded(acc[i]), -limit), limit);
        activation[dst] = b(rounded(g * sigmoid(g)) * u);
      } else
        partial[dst] = acc[i];
    }
  }
}

template <int M, bool Gate, int Warps>
__global__ void __launch_bounds__(Warps * 32, 2)
    short_expert(const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
                 const int32_t* tile_count, const int32_t* gather, B* activation, float* partial,
                 float limit) {
  dgpp_pdl_wait();
  short_product<M, Gate, Warps>(input, w, segments, tiles, tile_count, gather, activation, partial,
                                limit, blockIdx.x, blockIdx.y);
}

// The first four experts can feed down while the last gate blocks
// drain. Grid order is only a scheduling hint. If a down block runs
// too soon, the second launch handles it after every gate is complete.
// No resident block can stall progress waiting for an unscheduled one.
using Ready = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;

template <class State>
__device__ __forceinline__ void publish_tile(State* state, int y) {
  // Only the up warps stored. Each publishing thread collects the CTA
  // writes and acquires the previous publisher before releasing its own.
  __syncthreads();
  if (!threadIdx.x) Ready(state->ready[y]).fetch_add(1, cuda::memory_order_acq_rel);
}

template <class State>
__device__ __forceinline__ bool claim_down(State* state, int y, int x, bool enabled = true) {
  __shared__ int hit;
  if (!threadIdx.x) {
    hit = Ready(state->ready[y]).load(cuda::memory_order_acquire) == 24 && enabled;
    state->consumed[y][x] = hit;
  }
  // Broadcast one decision to every warp, including the activation
  // loads. The CTA acquires all 24 gate blocks before using their data.
  __syncthreads();
  return hit;
}

template <int M>
__global__ void __launch_bounds__(128, 2) early_short_expert(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, const int32_t* gather, B* activation, float* partial, float limit,
    Bf12Matrix down, ExpertHandoff* state) {
  dgpp_pdl_wait();
  const int n = *count, v = blockIdx.y;
  if (v < n) {
    short_product<M, true, 4>(input, w, segments, tiles, count, gather, activation, nullptr, limit,
                              blockIdx.x, v);
    if (v < 4) publish_tile(state, v);
    return;
  }
  const int y = (v - n) / 2, x = blockIdx.x + 24 * ((v - n) % 2);
  if (y < 4 && y < n && claim_down(state, y, x))
    short_product<M, false, 4>(activation, down, segments, tiles, count, nullptr, nullptr, partial,
                               limit, x, y);
}

template <int M>
__global__ void __launch_bounds__(128, 2) finish_short_expert(
    const B* activation, Bf12Matrix down, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, float* partial, float limit, const ExpertHandoff* state) {
  dgpp_pdl_wait();
  const int y = blockIdx.y, x = blockIdx.x;
  if (y >= *count || (y < 4 && state->consumed[y][x])) return;
  short_product<M, false, 4>(activation, down, segments, tiles, count, nullptr, nullptr, partial,
                             limit, x, y);
}

template <int M, bool Gate, bool Packed, int Stages, bool Wide = false>
__global__ void __launch_bounds__(M == 16 ? 128 : 256, 2)
    expert_product(const B* x, const B* weights, const MoeSegment* segments, const MoeTile* tiles,
                   const int32_t* tile_count, const int32_t* gather, B* activation, float* partial,
                   int n, int k, float limit, Bf12Matrix packed) {
  dgpp_pdl_wait();
  static_assert(!Wide || (Packed && M >= 64));
  if (int(blockIdx.y) >= *tile_count) return;
  constexpr int N = M == 16 ? 64 : 128;
  constexpr int Out = Gate ? N / 2 : N;
  constexpr int Stride = 40;
  __shared__ __align__(16) B stage[Stages][M + N][Stride];
  const auto tile = tiles[blockIdx.y];
  const auto seg = segments[tile.seg];
  const int start = seg.row0 + tile.m0;
  const int count = min(M, seg.rows - tile.m0);
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int first_col = blockIdx.x * Out;
  const int row = tid / 4;
  const bool active = row < count;
  const int ar = active ? (Gate ? gather[start + row] : start + row) : 0;
  // Eight warps issue 64 activation rows per round. Only the
  // 128-row prefill tile needs a second, independently masked gather.
  const int next_row =
      M > 64 && row + 64 < count ? (Gate ? gather[start + row + 64] : start + row + 64) : 0;
  // Gate and up share the input fragment. A warp owns eight matching
  // columns of both matrices. Down owns sixteen adjacent columns.
  const int wr = tid / 2;
  const int wc = first_col + (Gate ? wr % Out : wr);
  const int weight_row = wc + (Gate && wr >= Out ? n : 0);
  const int index = seg.expert * (Gate ? 2 : 1) * n + (wc < n ? weight_row : 0);
  const auto* input = x + size_t(ar) * k;
  // Full TP4 output tiles have no partially valid columns. Cache
  // each pair's row metadata and fetch both contiguous fragments
  // of the 384-wide down projection with a single pair of loads.
  uint32_t tag, eb, ee;
  const uint8_t* bytes;
  if constexpr (Wide) {
    tag = packed.rows[2 * index + 1];
    eb = packed.rows[2 * index];
    ee = packed.rows[2 * index + 2];
    bytes = packed.packed + size_t(index) * (Gate ? 2304 : 576);
  }
  auto issue = [&](int s) {
    auto* buf = stage[s % Stages];
    if (row < M) {
      const int col = (tid % 4) * 8;
      copy16(buf[row] + col, input + 32 * s + col, active);
    }
    if constexpr (M > 64) {
      const int col = (tid % 4) * 8;
      copy16(buf[row + 64] + col, x + size_t(next_row) * k + 32 * s + col, row + 64 < count);
    }
    const int col = (tid % 2) * 16;
    if constexpr (Wide) {
      const int c = 32 * s + col, l = (c & 255) / 8;
      auto dst = reinterpret_cast<uint4*>(buf[M + wr] + col);
      if (tag & kBf12RawRow) {
        auto src = reinterpret_cast<const uint4*>(packed.raw + size_t(tag ^ kBf12RawRow) * k + c);
        dst[0] = src[0];
        dst[1] = src[1];
      } else {
        uint2 sm[2];
        uint32_t ex[2];
        if constexpr (Gate) {
          const int st = c / 256 % 4;
          const uint8_t* p = bytes + (c / 1024) * 1536;
          const int sign = st / 2 * 512 + l * 16 + (st % 2) * 8;
          const int code = (c < 1024 ? 1024 + l * 16 : 512 + l * 8) + st * 4;
          sm[0] = *reinterpret_cast<const uint2*>(p + sign);
          sm[1] = *reinterpret_cast<const uint2*>(p + sign + 16);
          ex[0] = *reinterpret_cast<const uint32_t*>(p + code);
          ex[1] = *reinterpret_cast<const uint32_t*>(p + code + (c < 1024 ? 16 : 8));
        } else {
          const uint8_t* p = bytes + c / 256 * 384;
          const auto a = *reinterpret_cast<const uint4*>(p + 8 * l);
          const auto b = *reinterpret_cast<const uint2*>(p + (c < 256 ? 256 : 128) + 4 * l);
          sm[0] = {a.x, a.y};
          sm[1] = {a.z, a.w};
          ex[0] = b.x;
          ex[1] = b.y;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j)
          dst[j] = bf12_gemv::expand_step(sm[j].x, sm[j].y, ex[j], tag >> 16, c + 8 * j, packed.esc,
                                          eb, ee);
      }
    } else if constexpr (Packed) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int offset = col + 8 * j;
        *reinterpret_cast<uint4*>(buf[M + wr] + offset) =
            wc < n ? unpack8(packed, index, 32 * s + offset) : make_uint4(0, 0, 0, 0);
      }
    } else {
      const auto* matrix = weights + size_t(index) * k;
      copy16(buf[M + wr] + col, matrix + 32 * s + col, wc < n);
      copy16(buf[M + wr] + col + 8, matrix + 32 * s + col + 8, wc < n);
    }
  };
  float acc[M / 16][2][4] = {};
  const int r = lane / 4, c = (lane % 4) * 2;
  const int steps = k / 32;
#pragma unroll
  for (int s = 0; s < Stages - 1; ++s) {
    if (s < steps) issue(s);
    asm volatile("cp.async.commit_group;");
  }
  for (int s = 0; s < steps; ++s) {
    if constexpr (Stages == 2)
      asm volatile("cp.async.wait_group 0;");
    else if constexpr (Stages == 4)
      asm volatile("cp.async.wait_group 2;");
    else
      asm volatile("cp.async.wait_group 1;");
    __syncthreads();
    if (s + Stages - 1 < steps) issue(s + Stages - 1);
    asm volatile("cp.async.commit_group;");
    auto* buf = stage[s % Stages];
#pragma unroll
    for (int kk = 0; kk < 32; kk += 16) {
      uint32_t bf[2][2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int ri = Gate ? j * Out + warp * 8 + r : warp * 16 + j * 8 + r;
        const auto* wrp = buf[M + ri] + kk + c;
        bf[j][0] = *reinterpret_cast<const uint32_t*>(wrp);
        bf[j][1] = *reinterpret_cast<const uint32_t*>(wrp + 8);
      }
#pragma unroll
      for (int i = 0; i < M / 16; ++i) {
        if (i * 16 >= count) break;
        const auto* ap = buf[i * 16 + lane % 16] + kk + (lane / 16) * 8;
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ap));
        uint32_t af[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                     : "r"(addr));
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          auto& a = acc[i][j];
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
              : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[j][0]), "r"(bf[j][1]));
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;");
#pragma unroll
  for (int i = 0; i < M / 16; ++i) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int local = i * 16 + r + (u / 2) * 8;
      if (local >= count) continue;
      const size_t dst = size_t(start + local) * n;
      if constexpr (Gate) {
        const int col = first_col + warp * 8 + c + u % 2;
        if (col < n) {
          const float g = fminf(rounded(acc[i][0][u]), limit);
          const float up = fminf(fmaxf(rounded(acc[i][1][u]), -limit), limit);
          activation[dst + col] = b(rounded(g * sigmoid(g)) * up);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = first_col + warp * 16 + j * 8 + c + u % 2;
          if (col < n) partial[dst + col] = acc[i][j][u];
        }
      }
    }
  }
}
// A token selects sixteen distinct experts. A bit for each token in
// the group preserves the within-expert ordering. Column 512 records
// padding so those slots still get distinct rows behind the live ones.
__global__ void route_masks(const int32_t* ids, const int64_t* positions, int rows,
                            uint32_t* masks) {
  dgpp_pdl_wait();
  __shared__ uint32_t bits[513];
  const int tid = threadIdx.x;
  const int slot = blockIdx.x * 512 + tid, token = slot / 16;
  bits[tid] = 0;
  if (tid == 0) bits[512] = 0;
  __syncthreads();
  if (token < rows) {
    if (!positions || positions[token] >= 0) {
      const unsigned e = ids[slot];
      if (e < 512) atomicOr(&bits[e], 1u << (tid / 16));
    } else if (tid % 16 == 0)
      atomicOr(&bits[512], 1u << (tid / 16));
  }
  __syncthreads();
  masks[blockIdx.x * 513 + tid] = bits[tid];
  if (tid == 0) masks[blockIdx.x * 513 + 512] = bits[512];
}

template <int Threads, class Value>
__device__ __forceinline__ Value exclusive(Value value, Value& total) {
  constexpr int warps = Threads / 32;
  __shared__ Value sums[warps];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  Value prefix = value;
#pragma unroll
  for (int off = 1; off < 32; off *= 2) {
    const auto prev = __shfl_up_sync(kAll, prefix, off);
    if (lane >= off) prefix += prev;
  }
  if (lane == 31) sums[warp] = prefix;
  __syncthreads();
  total = 0;
#pragma unroll
  for (int i = 0; i < warps; ++i) {
    if (i < warp) prefix += sums[i];
    total += sums[i];
  }
  return prefix - value;
}

__global__ void route_counts(const uint32_t* masks, int groups, uint32_t* starts,
                             MoeSegment* segments) {
  dgpp_pdl_wait();
  const int e = blockIdx.x, group = threadIdx.x, index = group * 513 + e;
  const int count = group < groups ? __popc(masks[index]) : 0;
  int rows;
  const int before = exclusive<256>(count, rows);
  if (group < groups) starts[index] = before;
  if (!group && e < 512) segments[e].rows = rows;
}

__global__ void route_offsets(int rows, int height, Routes routes, MoeTile* small,
                              int32_t* total_count) {
  dgpp_pdl_wait();
  const int e = threadIdx.x, count = routes.segments[e].rows;
  const int brief = small && count <= 64 ? count : 0;
  const int wide = count - brief, nt = (wide + height - 1) / height,
            short_tiles = (brief + 31) / 32;
  unsigned long long total;
  // Scan the expert row offset and both tile indices together.
  const auto prefix =
      exclusive<512>((static_cast<unsigned long long>(short_tiles) << 48) |
                         (static_cast<unsigned long long>(nt) << 32) | unsigned(count),
                     total);
  const int base = int(prefix >> 32) & 65535, first = int(prefix >> 48);
  routes.segments[e] = {int(uint32_t(prefix)), count, e};
  for (int j = 0; j < nt; ++j) routes.tiles[base + j] = {e, j * height};
  for (int j = 0; j < short_tiles; ++j) small[first + j] = {e, j * 32};
  if (e == 0) {
    routes.segments[512] = {rows * 16, rows, 512};
    *routes.tile_count = int(total >> 32) & 65535;
    if (small) {
      small[-1].m0 = int(total >> 48);
      *total_count = *routes.tile_count + int(total >> 48);
    }
  }
}

__global__ void route_scatter(const int32_t* ids, const int64_t* positions, int rows,
                              const uint32_t* masks, const uint32_t* starts, Routes routes) {
  dgpp_pdl_wait();
  const int slot = blockIdx.x * 512 + threadIdx.x, token = slot / 16;
  if (token >= rows) return;
  if (slot % 16 == 0) routes.gather[rows * 16 + token] = token;
  const bool active = !positions || positions[token] >= 0;
  const unsigned e = active ? ids[slot] : 512;
  if (active && e >= 512) return;
  const int index = blockIdx.x * 513 + e;
  const uint32_t lower = (1u << (token % 32)) - 1;
  const int local = starts[index] + __popc(masks[index] & lower);
  const int row =
      active ? routes.segments[e].row0 + local
             : routes.segments[511].row0 + routes.segments[511].rows + local * 16 + slot % 16;
  routes.slot_row[slot] = row;
  routes.gather[row] = token;
}

void make_masks(const int32_t* ids, const int64_t* positions, int rows, int height, Routes routes,
                float* partial, cudaStream_t stream, MoeTile* small, int32_t* total_count) {
  // Scratch for both planes dies before the first partial is written.
  const int groups = (rows + 31) / 32;
  auto* masks = reinterpret_cast<uint32_t*>(partial);
  auto* starts = masks + groups * 513;
  route_masks<<<groups, 512, 0, stream>>>(ids, positions, rows, masks);
  DGPP_CUDA_OK(cudaGetLastError());
  route_counts<<<513, 256, 0, stream>>>(masks, groups, starts, routes.segments);
  DGPP_CUDA_OK(cudaGetLastError());
  route_offsets<<<1, 512, 0, stream>>>(rows, height, routes, small, total_count);
  DGPP_CUDA_OK(cudaGetLastError());
  route_scatter<<<groups, 512, 0, stream>>>(ids, positions, rows, masks, starts, routes);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace

#ifdef DGPP_HY41_CRITICAL
#include "critical_expert.cuh"
#endif

void embed(TokenPages pages, const int64_t* tokens, const B* embedding, B* streams, int rows,
           int hidden, cudaStream_t stream) {
  embed_kernel<<<rows, kThreads, 0, stream>>>(pages, tokens, embedding, streams, hidden);
  DGPP_CUDA_OK(cudaGetLastError());
}

void collapse(Hyper hc, const B* residual, const B* norm, B* output, float* mixes, float* post,
              int rows, int hidden, float eps, float hc_eps, float magnitude, cudaStream_t stream) {
  if (post && rows >= 96)
    hc_dot_all<<<rows, kThreads, 0, stream>>>(hc, residual, mixes, hidden, eps, hc_eps, magnitude);
  else
    hc_dot<<<dim3(post ? 8 : 4, rows), kThreads, 0, stream>>>(hc, residual, mixes, hidden, eps,
                                                              hc_eps, magnitude);
  DGPP_CUDA_OK(cudaGetLastError());
  if (hidden == 3072)
    hc_collapse<true>
        <<<rows, kThreads, 0, stream>>>(residual, norm, mixes, post, output, hidden, eps);
  else
    hc_collapse<false>
        <<<rows, kThreads, 0, stream>>>(residual, norm, mixes, post, output, hidden, eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

void expand(const B* x, const B* shared, const B* norm, const float* post, B* residual, int rows,
            int hidden, float eps, cudaStream_t stream) {
  if (hidden == 3072)
    hc_expand<true><<<rows, kThreads, 0, stream>>>(x, shared, norm, post, residual, hidden, eps);
  else
    hc_expand<false><<<rows, kThreads, 0, stream>>>(x, shared, norm, post, residual, hidden, eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

bool expand_collapse(Hyper next, const B* x, const B* shared, const B* norm, const B* next_norm,
                     B* residual, B* output, float* mixes, float* post, int rows, int hidden,
                     float eps, float hc_eps, float magnitude, cudaStream_t stream, bool gathered) {
  if (hidden != 3072 || rows < 1 || !post) return false;
  if (gathered && (rows > kDecodeHyperRows || shared)) return false;
  if (rows <= kDecodeHyperRows)
    hc_decode_expand_collapse<<<rows, 4 * kThreads, 0, stream>>>(next, x, shared, norm, next_norm,
                                                                 residual, output, mixes, post, eps,
                                                                 hc_eps, magnitude, gathered);
  else if (rows >= 64)
    hc_expand_collapse<<<rows, kThreads, 0, stream>>>(next, x, shared, norm, next_norm, residual,
                                                      output, mixes, post, eps, hc_eps, magnitude);
  else
    return false;
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}

void lookup(const Hy41TextConfig& cfg, const Weights& w, int layer, int rank, int world,
            TokenPages pages, B* rows, int n, cudaStream_t stream, EngramStage* stage) {
  // np.random.default_rng(10007 * (layer + 1)).integers(
  //     0, np.iinfo(np.int64).max // 120818 // 2, 3, dtype=np.int64) * 2 + 1
  static constexpr int64_t multiplier[4][3] = {{62749575316035, 30426722171175, 18574837598557},
                                               {14916611332703, 34290019069965, 64992498366675},
                                               {55942601167937, 16505523750331, 42928537650479},
                                               {22330137526737, 12836963598171, 17229190754683}};
  if (layer % 10 != 1 || layer < 1 || layer > 31)
    throw std::invalid_argument("Hy4.1: unsupported Engram layer");
  Hash h{};
  h.pad = cfg.engram_pad_id;
  h.first = rank * 16 / world;
  h.count = 16 / world;
  std::copy_n(multiplier[layer / 10], 3, h.multiplier);
  h.lookup = reinterpret_cast<const int32_t*>(w["engram_layer.lookup_table"]);
  h.packed = w.companion("engram_layer.multi_head_embedding.embedding.weight");
  if (stage) {
    if (world != 1 || !stage->table || h.packed.packed)
      throw std::invalid_argument("Hy4.1: invalid mapped Engram table");
    h.table = stage->rows;
  } else if (!h.packed.packed) {
    h.table = w["engram_layer.multi_head_embedding.embedding.weight"];
  }
  size_t offset = 0;
  for (int i = h.first; i < h.first + h.count; ++i) {
    h.mod[i] = cfg.engram_vocab.at(layer)[i];
    h.norm[i] = w["engram_layer.lookup_per_head_norms." + std::to_string(i) + ".weight"];
    h.base[i] = offset;
    offset += h.mod[i];
  }
  if (stage) {
    if (offset > INT32_MAX) throw std::invalid_argument("Hy4.1: Engram row index exceeds int32");
    mapped_indices<<<(n + 7) / 8, 128, 0, stream>>>(h, pages, n, stage->count, stage->indices);
    DGPP_CUDA_OK(cudaGetLastError());
    DGPP_CUDA_OK(cudaLaunchHostFunc(stream, EngramStage::gather, stage));
    lookup_kernel<true><<<n, 512, 0, stream>>>(h, pages, rows);
  } else {
    lookup_kernel<false><<<n, 512, 0, stream>>>(h, pages, rows);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}

void inject(const Hy41TextConfig& cfg, const Weights& w, TokenPages pages, const float* projections,
            B* residual, int n, cudaStream_t stream) {
  Injection e{};
  e.pad = cfg.engram_pad_id;
  e.image = cfg.image_token_id;
  e.video = cfg.video_token_id;
  e.value_bias = w["engram_layer.value_proj.bias"];
  e.gamma = w["engram_layer.unified_pre_gamma"];
  for (int i = 0; i < 4; ++i) {
    const auto j = std::to_string(i);
    e.bias[i] = w["engram_layer.key_projs." + j + ".bias"];
    e.nk[i] = w["engram_layer.norm_key." + j + ".weight"];
    e.nq[i] = w["engram_layer.norm_query." + j + ".weight"];
    e.branch[i] = w["engram_layer.unified_per_hc_scales." + j];
  }
  inject_kernel<<<dim3(n, 4), kThreads, 0, stream>>>(e, pages, projections, residual,
                                                     cfg.hidden_size);
  DGPP_CUDA_OK(cudaGetLastError());
}

int tile_capacity(int rows, int experts, int top_k) {
  // The eight-row product runs below eight assignments per expert.
  // Reserve for all smaller batches sharing the same allocation.
  const int total = rows * top_k;
  const int small = moe_tile_list_capacity(experts, std::min(total, experts * 8), 8);
  const int large = moe_tile_list_capacity(experts, total, 16);
  return std::min(total, std::max(small, large));
}

namespace {
bool use_route_masks(int rows, int experts, int k) {
  return experts == 512 && k == 16 && rows >= 9 && rows <= 8192;
}
void group_routes(const int32_t* ids, const int64_t* positions, int rows, int k, int experts,
                  int height, Routes routes, float* partial, cudaStream_t stream, bool masks,
                  MoeTile* small = nullptr, int32_t* total = nullptr) {
  if (masks && (rows > height || rows > 64))
    make_masks(ids, positions, rows, height, routes, partial, stream, small, total);
  else
    build_moe_route_tiles(ids, rows, k, experts, positions, routes.gather, routes.slot_row,
                          routes.segments, height, routes.tiles, routes.tile_count, stream);
}
}  // namespace

void routed_nvfp4(const MoeConfig& cfg, int latent, const int64_t* positions, const int32_t* ids,
                  const float* weights, const MoeExpertView* views, const float* input_scales,
                  const B* x, B* output, Routes routes, B* activation, float* partial, int rows,
                  cudaStream_t stream, const DecodeOverlap* pending_router) {
  const int E = cfg.n_experts, K = cfg.top_k, I = cfg.inter;
  if (latent <= 0 || latent % 128 || I <= 0 || I % 128 || I > latent || E < 1 || E > 512 || K < 1 ||
      K > 16 || rows < 1 || rows > 65535 || !views || !input_scales)
    throw std::invalid_argument("Hy4.1: invalid NVFP4 expert geometry or views");
  const int slots = rows * K, height = slots < E * 16 ? 16 : 128;
  const int cap = std::min(slots, moe_tile_list_capacity(E, slots, height));
  const MoeW4a4Tiles list{routes.segments, routes.tiles, routes.tile_count, cap, height};
  group_routes(ids, positions, rows, K, E, height, routes, partial,
               pending_router ? pending_router->router : stream, use_route_masks(rows, E, K));

  // Reuse the BF16 activation area for each quantized input in turn.
  // The two BF16 projections fit in the FP32 down scratch (I <= latent).
  const size_t elements = std::max(size_t(rows) * latent, size_t(slots) * I);
  if (elements / 2 + elements / 16 + sizeof(float) * slots > sizeof(B) * slots * I)
    throw std::invalid_argument("Hy4.1: NVFP4 activation workspace too small");
  auto* codes = reinterpret_cast<uint8_t*>(activation);
  auto* scales = codes + elements / 2;
  auto* globals = reinterpret_cast<float*>(scales + elements / 16);
  auto* pair = reinterpret_cast<B*>(partial);
  launch_quantize_rows_nvfp4(x, latent, rows, latent, codes, scales, globals, stream, 0.f,
                             input_scales);
  if (pending_router) pending_router->join(stream);
  launch_moe_tiled_w4a4_gate_up(codes, scales, globals, routes.gather, list, views, pair, I, latent,
                                stream);
  launch_swiglu_quantize_rows_nvfp4(pair, pair + I, 2 * I, slots, I, cfg.swiglu_limit, codes,
                                    scales, globals, stream, 0.f, input_scales + 1, false,
                                    routes.segments + E - 1);
  launch_moe_tiled_w4a4_down(codes, scales, globals, list, views, partial, latent, I, stream);
  launch_moe_accum_ordered(output, partial, latent, routes.slot_row, ids, weights, -1, rows, K,
                           latent, stream, positions);
}

void routed(const MoeConfig& cfg, int latent, const int64_t* positions, const int32_t* ids,
            const float* weights, const B* gate_up, const B* down, const B* x, B* output,
            Routes routes, B* activation, float* partial, int rows, cudaStream_t stream,
            Bf12Matrix packed_gate, Bf12Matrix packed_down, int tile_rows,
            const DecodeOverlap* pending_router) {
  const int E = cfg.n_experts, K = cfg.top_k, I = cfg.inter;
  if (latent % 32 || I % 32 || E > 512 || rows < 1 || rows > 65535 || K < 1 || K > 16)
    throw std::invalid_argument("Hy4.1: invalid routed expert geometry");
  const bool packed = packed_gate.packed && (!gate_up || rows <= 32);
  if (packed ? (packed_gate.n != 2 * I * E || packed_gate.k != latent || !packed_down.packed ||
                packed_down.n != E * latent || packed_down.k != I)
             : (!gate_up || !down))
    throw std::invalid_argument("Hy4.1: incomplete routed expert weights");
  const bool tp4 = packed && I == 384 && latent == 1536;
  // The single-block tile builder wins when all rows fit one tile.
  // Above that point, count 32 tokens at a time using bit masks.
  const bool masks = !tile_rows && use_route_masks(rows, E, K);
  const bool mixed = masks && tp4 && rows >= 1280;
  Routes small = routes;
  int32_t* total_count = routes.tile_count;
  if (mixed) {
    // Put complete experts with <=64 rows on their own M32 grid. Splitting
    // tails of larger experts would fetch those weights again after eviction.
    // The M16 reservation has rows + E entries. From 1280 rows on,
    // ceil(rows/8) + E wide tiles, one count pair and 2*E short tiles fit.
    const int big = moe_tile_list_capacity(E, rows * K, 128);
    routes.tile_count = &routes.tiles[big].seg;
    small.tile_count = &routes.tiles[big].m0;
    small.tiles = routes.tiles + big + 1;
  }
  auto group = [&](int height) {
    const auto routing = pending_router ? pending_router->router : stream;
    group_routes(ids, positions, rows, K, E, height, routes, partial, routing, masks,
                 mixed ? small.tiles : nullptr, total_count);
    if (pending_router) pending_router->join(stream);
  };
  auto launch = [&]<int M, bool Packed, int Stages = 3, bool Wide = false>() {
    constexpr int threads = M == 16 ? 128 : 256;
    constexpr int width = M == 16 ? 64 : 128;
    group(M);
    const int cap = std::min(rows * K, moe_tile_list_capacity(E, rows * K, M));
    const dim3 gate_grid((I + width / 2 - 1) / (width / 2), cap);
    const dim3 down_grid((latent + width - 1) / width, cap);
    expert_product<M, true, Packed, Stages, Wide><<<gate_grid, threads, 0, stream>>>(
        x, gate_up, routes.segments, routes.tiles, routes.tile_count, routes.gather, activation,
        nullptr, I, latent, cfg.swiglu_limit, packed_gate);
    DGPP_CUDA_OK(cudaGetLastError());
    expert_product<M, false, Packed, Stages, Wide><<<down_grid, threads, 0, stream>>>(
        activation, down, routes.segments, routes.tiles, routes.tile_count, nullptr, nullptr,
        partial, latent, I, cfg.swiglu_limit, packed_down);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  auto short_launch = [&]<int M, int W>() {
    if (!mixed) group(M == 32 ? 32 : 8);
    // Only the captured TP4 input gather supplies pending_router. The
    // first join in group() lets gate/up start as soon as its inputs
    // are ready, independently of this reader on the router stream.
    const bool prefetch = M <= 4 && K == 16 && pending_router && can_prefetch_pair(*pending_router);
    if (prefetch) {
      prefetch_routed_pair<<<kReaderBlocks, kThreads, 0, pending_router->router>>>(
          packed_gate.packed, small.tiles, small.tile_count, std::min(E, rows * K), E);
      DGPP_CUDA_OK(cudaGetLastError());
    }
    const int cap =
        mixed ? 2 * E : std::min(rows * K, moe_tile_list_capacity(E, rows * K, M == 32 ? 32 : 8));
    if constexpr (M <= 4 && W == 4) {
      if (routes.handoff && K == 16) {
        early_short_expert<M><<<dim3(24, cap + 8), 128, 0, stream>>>(
            x, packed_gate, routes.segments, small.tiles, small.tile_count, routes.gather,
            activation, partial, cfg.swiglu_limit, packed_down, routes.handoff);
        DGPP_CUDA_OK(cudaGetLastError());
        if (prefetch) pending_router->join(stream);
        finish_short_expert<M><<<dim3(48, cap), 128, 0, stream>>>(
            activation, packed_down, routes.segments, small.tiles, small.tile_count, partial,
            cfg.swiglu_limit, routes.handoff);
        DGPP_CUDA_OK(cudaGetLastError());
        return;
      }
    }
    short_expert<M, true, W><<<dim3(I / (W * 4), cap), W * 32, 0, stream>>>(
        x, packed_gate, routes.segments, small.tiles, small.tile_count, routes.gather, activation,
        nullptr, cfg.swiglu_limit);
    DGPP_CUDA_OK(cudaGetLastError());
    // Join at down so the next layer cannot reuse the mutable tiles or
    // count while any reader is still selecting its expert.
    if (prefetch) pending_router->join(stream);
    // Down stages only 384 channels. Four warps share that input
    // even on the eight-row tile, where gate/up needs a smaller block.
    constexpr int D = M == 8 ? 4 : W;
    short_expert<M, false, D><<<dim3(latent / (D * 8), cap), D * 32, 0, stream>>>(
        activation, packed_down, routes.segments, small.tiles, small.tile_count, nullptr, nullptr,
        partial, cfg.swiglu_limit);
    DGPP_CUDA_OK(cudaGetLastError());
  };
  // Four-rank packed products stage up to eight rows for
  // decode. For top-16 verification, repeated experts can fill a
  // second tile before there is one assignment per expert overall.
  // Larger tiles avoid rereading those rows. Large prefills favor 128.
  const int assignments = rows * K;
  if (!tile_rows) {
    if (tp4) {
      const bool repeated = E == 512 && K == 16 && rows >= 16;
      tile_rows = !repeated && assignments < E ? 8 : assignments < E * 40 ? 32 : 128;
    } else
      tile_rows = assignments < E * 16 ? 16 : 64;
  }
  if (mixed) {
    launch.template operator()<128, true, 2, true>();
    short_launch.template operator()<32, 8>();
  } else if (tile_rows == 8 && tp4 && assignments < E * 8) {
    if (rows == 1)
      short_launch.template operator()<1, 4>();
    else if (rows <= 4)
      short_launch.template operator()<4, 4>();
    else
      short_launch.template operator()<8, 2>();
  } else if (tile_rows == 32 && tp4) {
    if (assignments < E * 24)
      short_launch.template operator()<32, 4>();
    else
      short_launch.template operator()<32, 8>();
  } else if (tile_rows == 16) {
    if (packed)
      launch.template operator()<16, true>();
    else
      launch.template operator()<16, false>();
  } else if (tile_rows == 64) {
    if (tp4)
      launch.template operator()<64, true, 3, true>();
    else if (packed)
      launch.template operator()<64, true>();
    else
      launch.template operator()<64, false>();
  } else if (tile_rows == 128 && packed) {
    if (tp4)
      launch.template operator()<128, true, 2, true>();
    else
      launch.template operator()<128, true, 2>();
  } else
    throw std::invalid_argument("Hy4.1: unsupported expert tile height");
  launch_moe_accum_ordered(output, partial, latent, routes.slot_row, ids, weights, -1, rows, K,
                           latent, stream, positions);
}
}  // namespace dgpp::hy41
