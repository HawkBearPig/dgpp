#include "kernels/inkling2.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/bf12_gemv.cuh"
#include "kernels/bf16_gemv.cuh"
#include "kernels/gemv_common.cuh"
#include "kernels/glm_moe_launch.hpp"
#include "kernels/pdl.cuh"

namespace dgpp {
namespace {

constexpr int kThreads = 256;

// ---- unfused FP32 steps shared by the device and host quantizers -----------------
// The released quantizers run without FMA fusion. These keep every product,
// quotient and difference a separate rounded step on both sides.
DGPP_HD inline float q_mul(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fmul_rn(a, b);
#else
  volatile float r = a * b;
  return r;
#endif
}
DGPP_HD inline float q_div(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fdiv_rn(a, b);
#else
  volatile float r = a / b;
  return r;
#endif
}
DGPP_HD inline float q_add(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fadd_rn(a, b);
#else
  volatile float r = a + b;
  return r;
#endif
}
DGPP_HD inline float q_sub(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fsub_rn(a, b);
#else
  volatile float r = a - b;
  return r;
#endif
}
DGPP_HD inline float q_min(float a, float b) { return a < b ? a : b; }
DGPP_HD inline float q_max(float a, float b) { return a > b ? a : b; }
DGPP_HD inline float q_abs(float a) { return a < 0.0f ? -a : (a == 0.0f ? 0.0f : a); }

DGPP_HD inline float round_bf16(float v) { return bf16_bits_to_float(float_to_bf16_bits(v)); }

// E2M1 round to nearest even with saturation, as a value.
DGPP_HD inline float e2m1_value(float x) {
  const float a = q_abs(x);
  const float v = a <= 0.25f ? 0.0f
                  : a < 0.75f ? 0.5f
                  : a <= 1.25f ? 1.0f
                  : a < 1.75f ? 1.5f
                  : a <= 2.5f ? 2.0f
                  : a < 3.5f ? 3.0f
                  : a <= 5.0f ? 4.0f
                  : 6.0f;
  return x < 0.0f ? -v : v;
}

struct Fp4RowScales {
  float encoder, decoder, outer;
};
DGPP_HD inline Fp4RowScales fp4_row_scales(float amax) {
  Fp4RowScales s;
  s.encoder = q_min(q_div(1536.0f, amax), FLT_MAX);
  s.decoder = q_div(1.0f, s.encoder);
  s.outer = q_mul(amax, 1.0f / 1536.0f);
  return s;
}

// One 16-value block: both candidates, the pairwise error sums, the choice.
// `values` are the chosen E2M1 values, `scale_bits` the chosen E4M3 block
// scale, `inner` their exact products (any of the three may be null).
DGPP_HD inline void fp4_block_full(const float* x, const Fp4RowScales& row, float* inner, float* values,
                                   uint8_t* scale_bits) {
  float block_max = 0.0f;
  for (int i = 0; i < 16; ++i) block_max = q_max(block_max, q_abs(x[i]));
  float cand[2][16], val[2][16];
  float err[2];
  uint8_t bits[2];
  const float factor[2] = {1.0f / 6.0f, 0.25f};
  for (int c = 0; c < 2; ++c) {
    const float raw = q_min(q_mul(block_max, q_mul(row.encoder, factor[c])), 448.0f);
    bits[c] = float_to_fp8_e4m3_bits(raw);
    const float scale = fp8_e4m3_bits_to_float(bits[c]);
    const float inverse = q_min(q_div(1.0f, q_mul(scale, row.decoder)), FLT_MAX);
    float e[16];
    for (int i = 0; i < 16; ++i) {
      const float value = e2m1_value(q_mul(x[i], inverse));
      const float in = q_mul(value, scale);  // exact: 2 by 4 significant bits
      val[c][i] = value;
      cand[c][i] = in;
      e[i] = q_abs(q_sub(q_mul(in, row.outer), x[i]));
    }
    for (int width = 8; width >= 1; width >>= 1)
      for (int j = 0; j < width; ++j) e[j] = q_add(e[2 * j], e[2 * j + 1]);
    err[c] = e[0];
  }
  const int pick = err[1] < err[0] ? 1 : 0;
  for (int i = 0; i < 16; ++i) {
    if (inner != nullptr) inner[i] = cand[pick][i];
    if (values != nullptr) values[i] = val[pick][i];
  }
  if (scale_bits != nullptr) *scale_bits = bits[pick];
}

DGPP_HD inline void fp4_block(const float* x, const Fp4RowScales& row, float* inner) {
  fp4_block_full(x, row, inner, nullptr, nullptr);
}

// An E2M1 value's 4-bit code: the sign in bit 3 over the magnitude's index.
DGPP_HD inline uint32_t e2m1_code(float value) {
  const float a = q_abs(value);
  const uint32_t m = a == 0.0f ? 0u : a == 0.5f ? 1u : a == 1.0f ? 2u : a == 1.5f ? 3u : a == 2.0f ? 4u : a == 3.0f ? 5u
                                                                                           : a == 4.0f ? 6u : 7u;
  return value < 0.0f ? (m | 8u) : m;
}

// Sixteen E2M1 values as eight bytes, the even element in the low nibble.
DGPP_HD inline void fp4_pack(const float* values, uint8_t* bytes) {
  for (int i = 0; i < 8; ++i)
    bytes[i] = static_cast<uint8_t>(e2m1_code(values[2 * i]) | (e2m1_code(values[2 * i + 1]) << 4));
}

// ---- the device kernels' forms of the block helpers ---------------------------------
// The same operations in the same order as the helpers above, written so a
// thread keeps a block in registers and its lanes do not diverge. A nest of
// conditionals compiles to branches the lanes of a warp take differently,
// and an array indexed by a value known only at run time lives in the
// thread's local memory. The quantizer kernels' tests hold these to the
// host statements bit for bit.

// e2m1_value as seven selects. The thresholds are taken from the top, so
// the last select that fires is the first bucket of e2m1_value's chain that
// holds. A NaN fails every test in both and leaves 6.
__device__ __forceinline__ float e2m1_value_sel(float x) {
  const float a = q_abs(x);
  float v = a <= 5.0f ? 4.0f : 6.0f;
  v = a < 3.5f ? 3.0f : v;
  v = a <= 2.5f ? 2.0f : v;
  v = a < 1.75f ? 1.5f : v;
  v = a <= 1.25f ? 1.0f : v;
  v = a < 0.75f ? 0.5f : v;
  v = a <= 0.25f ? 0.0f : v;
  return x < 0.0f ? -v : v;
}

// e2m1_code as seven selects. A value is one of the eight magnitudes.
__device__ __forceinline__ uint32_t e2m1_code_sel(float value) {
  const float a = q_abs(value);
  uint32_t m = 7u;
  m = a == 4.0f ? 6u : m;
  m = a == 3.0f ? 5u : m;
  m = a == 2.0f ? 4u : m;
  m = a == 1.5f ? 3u : m;
  m = a == 1.0f ? 2u : m;
  m = a == 0.5f ? 1u : m;
  m = a == 0.0f ? 0u : m;
  return value < 0.0f ? (m | 8u) : m;
}

// One candidate of a 16-value block: its E4M3 scale byte, the E2M1 values at
// that scale and the pairwise sum of the reconstruction errors.
__device__ __forceinline__ void fp4_candidate(const float* x, const Fp4RowScales& row, float block_max, float factor,
                                              float* values, float* scale_out, uint8_t* bits_out, float* err) {
  const float raw = q_min(q_mul(block_max, q_mul(row.encoder, factor)), 448.0f);
  const uint8_t bits = float_to_fp8_e4m3_bits(raw);
  const float scale = fp8_e4m3_bits_to_float(bits);
  const float inverse = q_min(q_div(1.0f, q_mul(scale, row.decoder)), FLT_MAX);
  float e[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    values[i] = e2m1_value_sel(q_mul(x[i], inverse));
    e[i] = q_abs(q_sub(q_mul(q_mul(values[i], scale), row.outer), x[i]));
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) e[j] = q_add(e[2 * j], e[2 * j + 1]);
#pragma unroll
  for (int j = 0; j < 4; ++j) e[j] = q_add(e[2 * j], e[2 * j + 1]);
#pragma unroll
  for (int j = 0; j < 2; ++j) e[j] = q_add(e[2 * j], e[2 * j + 1]);
  *err = q_add(e[0], e[1]);
  *scale_out = scale;
  *bits_out = bits;
}

// fp4_block: the chosen candidate's exact products value x scale.
__device__ __forceinline__ void fp4_block_reg(const float* x, const Fp4RowScales& row, float* inner) {
  float block_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) block_max = q_max(block_max, q_abs(x[i]));
  float v0[16], v1[16], s0, s1, err0, err1;
  uint8_t b0, b1;
  fp4_candidate(x, row, block_max, 1.0f / 6.0f, v0, &s0, &b0, &err0);
  fp4_candidate(x, row, block_max, 0.25f, v1, &s1, &b1, &err1);
  const bool pick1 = err1 < err0;
#pragma unroll
  for (int i = 0; i < 16; ++i) inner[i] = pick1 ? q_mul(v1[i], s1) : q_mul(v0[i], s0);
}

// fp4_block_full's values through fp4_pack, and its scale byte: sixteen
// codes in eight bytes, the even element in the low nibble.
__device__ __forceinline__ void fp4_block_codes_reg(const float* x, const Fp4RowScales& row, uint64_t* bytes,
                                                    uint8_t* scale_bits) {
  float block_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) block_max = q_max(block_max, q_abs(x[i]));
  float v0[16], v1[16], s0, s1, err0, err1;
  uint8_t b0, b1;
  fp4_candidate(x, row, block_max, 1.0f / 6.0f, v0, &s0, &b0, &err0);
  fp4_candidate(x, row, block_max, 0.25f, v1, &s1, &b1, &err1);
  const bool pick1 = err1 < err0;
  uint64_t packed = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) packed |= static_cast<uint64_t>(e2m1_code_sel(pick1 ? v1[i] : v0[i])) << (4 * i);
  *bytes = packed;
  *scale_bits = pick1 ? b1 : b0;
}

// One 32-value MXFP8 block, dequantized.
DGPP_HD inline void mx8_block(const float* x, float* out) {
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) amax = q_max(amax, q_abs(x[i]));
  const float min_scale = 5.877471754111438e-39f;  // 2^-127
  const float raw = q_mul(amax, 1.0f / 448.0f);
  uint32_t bits;
#ifdef __CUDA_ARCH__
  bits = __float_as_uint(raw);
#else
  std::memcpy(&bits, &raw, 4);
#endif
  int exponent = static_cast<int>(((bits + 0x007FFFFFu) & 0x7F800000u) >> 23);
  exponent = raw <= min_scale ? 0 : (exponent < 254 ? exponent : 254);
  float scale = min_scale;
  if (exponent > 0) {
    const uint32_t sb = static_cast<uint32_t>(exponent) << 23;
#ifdef __CUDA_ARCH__
    scale = __uint_as_float(sb);
#else
    std::memcpy(&scale, &sb, 4);
#endif
  }
  const float inverse = q_div(1.0f, scale);  // a power of two: exact
  for (int i = 0; i < 32; ++i) {
    const float v = q_min(q_max(q_mul(x[i], inverse), -448.0f), 448.0f);
    out[i] = q_mul(fp8_e4m3_bits_to_float(float_to_fp8_e4m3_bits(v)), scale);  // exact
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, off));
  return v;
}

// mx8_block's maximum over the warp's 32 lanes, lane i holding q_abs of the
// block's value i. The serial chain is m = 0, then m = m > a_i ? m : a_i.
// Without a NaN that is the maximum, whatever the order. A NaN takes the
// running maximum's place and the next value takes the NaN's, so with NaNs
// the chain's result is the maximum of the values behind the last NaN, and
// the NaN itself when it is the last value.
__device__ __forceinline__ float mx8_warp_amax(float a) {
  const uint32_t nan_mask = __ballot_sync(~0u, a != a);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  float m = a;
  if (nan_mask != 0u) {
    const int last = 31 - __clz(nan_mask);
    m = (lane > last || (lane == last && last == 31)) ? a : -1.0f;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = __shfl_xor_sync(~0u, m, off);
    m = (m != m) ? m : ((o != o) ? o : (o > m ? o : m));
  }
  return m;
}

// mx8_block's power-of-two scale for a block maximum, and its inverse.
__device__ __forceinline__ float mx8_scale(float amax, float* inverse) {
  const float min_scale = 5.877471754111438e-39f;  // 2^-127
  const float raw = q_mul(amax, 1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw);
  int exponent = static_cast<int>(((bits + 0x007FFFFFu) & 0x7F800000u) >> 23);
  exponent = raw <= min_scale ? 0 : (exponent < 254 ? exponent : 254);
  float scale = min_scale;
  if (exponent > 0) scale = __uint_as_float(static_cast<uint32_t>(exponent) << 23);
  *inverse = q_div(1.0f, scale);  // a power of two: exact
  return scale;
}

// The block's sum of every thread's `v`: the warp trees, then the warps in
// order. `slots` holds one float per warp. Returns the sum to every thread.
__device__ __forceinline__ float block_sum(float v, float* slots) {
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) slots[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.0f;
  const int warps = (blockDim.x + 31) >> 5;
  for (int w = 0; w < warps; ++w) total += slots[w];
  __syncthreads();
  return total;
}

// ---- loads issued together -------------------------------------------------------
// A thread that meets a load in every step of a loop waits for memory once a
// step. The decode forms below ask for everything a block reads before they
// use any of it: rows by asynchronous copies into shared memory (16-byte
// aligned sources, a byte count that is a multiple of 16), a thread's own few
// elements into registers.
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit_wait() {
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
// A thread's 16-byte chunks of `bytes`: chunk tid, then every kThreads-th. A
// warp instruction copies 512 consecutive bytes, four whole lines.
__device__ __forceinline__ void stage16(void* dst, const void* src, int bytes, int tid) {
  for (int c = tid * 16; c < bytes; c += kThreads * 16)
    cp16(static_cast<uint8_t*>(dst) + c, static_cast<const uint8_t*>(src) + c);
}
// Elements of a row a thread owns: hidden <= kPer * kThreads for the forms
// that hold a thread's elements in registers.
constexpr int kPer = 9;

// ---- the mix -----------------------------------------------------------------------
struct MixDev {
  const uint16_t* stack[kInk2MaxSources];
  const uint16_t* last;
  const uint16_t* addend;
  const float* queries;
  const uint16_t* norm_w[kInk2MaxQueries];
  uint16_t* out_bf16[kInk2MaxQueries];
  float* out_f32[kInk2MaxQueries];
  float norm_eps;
  int n_stack;
  int hidden;
};

__device__ __forceinline__ float mix_source(const MixDev& a, int n, int64_t at) {
  if (n < a.n_stack) return bf16_bits_to_float(a.stack[n][at]);
  float x = bf16_bits_to_float(a.last[at]);
  if (a.addend != nullptr) x += bf16_bits_to_float(a.addend[at]);
  return x;
}

// One block per (row, query). Every source's sum of squares and its dot with
// the query are reduced behind ONE barrier: a thread folds its elements of a
// source in ascending order, the warp's tree sums its threads, and the warps
// are added in order, each value by itself. That is block_sum's order for
// each value, so the coefficients are bit for bit those of a barrier pair per
// value (2026-11-28: sixteen pairs for eight sources were most of the
// kernel's 13 us at one row).
__global__ void __launch_bounds__(kThreads) mix_kernel(MixDev a) {
  dgpp_pdl_wait();
  extern __shared__ float mixed[];  // [hidden]
  __shared__ float slots[8];
  __shared__ float parts[kThreads / 32][2 * (kInk2MaxSources + 1)];
  __shared__ float coef[kInk2MaxSources + 1];
  __shared__ float logit[kInk2MaxSources + 1];
  const int row = static_cast<int>(blockIdx.x), q = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int H = a.hidden, sources = a.n_stack + 1;
  const int64_t off = static_cast<int64_t>(row) * H;
  const float* query = a.queries + static_cast<int64_t>(q) * H;
  for (int n = 0; n < sources; ++n) {
    float ss = 0.0f, dot = 0.0f;
    for (int d = tid; d < H; d += kThreads) {
      const float x = mix_source(a, n, off + d);
      ss = fmaf(x, x, ss);
      dot = fmaf(query[d], x, dot);
    }
    ss = warp_sum(ss);
    dot = warp_sum(dot);
    if ((tid & 31) == 0) {
      parts[tid >> 5][2 * n] = ss;
      parts[tid >> 5][2 * n + 1] = dot;
    }
  }
  __syncthreads();
  if (tid == 0) {
    for (int n = 0; n < sources; ++n) {
      float ss_all = 0.0f, dot_all = 0.0f;
      for (int w = 0; w < kThreads / 32; ++w) {
        ss_all += parts[w][2 * n];
        dot_all += parts[w][2 * n + 1];
      }
      const float rstd = 1.0f / sqrtf(ss_all / static_cast<float>(H) + kInk2MixEps);
      coef[n] = rstd;
      logit[n] = dot_all * rstd;
    }
    float top = logit[0];
    for (int n = 1; n < sources; ++n) top = fmaxf(top, logit[n]);
    float p[kInk2MaxSources + 1];
    float total = 0.0f;
    for (int n = 0; n < sources; ++n) {
      p[n] = expf(logit[n] - top);
      total += p[n];
    }
    const float inv = 1.0f / total;
    for (int n = 0; n < sources; ++n) coef[n] = (p[n] * inv) * coef[n];
  }
  __syncthreads();
  float ss = 0.0f;
  for (int d = tid; d < H; d += kThreads) {
    float acc = 0.0f;
    for (int n = 0; n < sources; ++n) acc = fmaf(coef[n], mix_source(a, n, off + d), acc);
    mixed[d] = acc;
    ss = fmaf(acc, acc, ss);
  }
  if (a.norm_w[q] == nullptr) {
    float* out = a.out_f32[q];
    for (int d = tid; d < H; d += kThreads) out[off + d] = mixed[d];
    return;
  }
  const float rstd = 1.0f / sqrtf(block_sum(ss, slots) / static_cast<float>(H) + a.norm_eps);
  const uint16_t* w = a.norm_w[q];
  uint16_t* out = a.out_bf16[q];
  for (int d = tid; d < H; d += kThreads)
    out[off + d] = float_to_bf16_bits((mixed[d] * rstd) * bf16_bits_to_float(w[d]));
}

// The staged mix: mix_kernel's work for a decode pass's few rows, whose
// sources no cache holds when a visit reaches them. Every source row, the
// query and the norm weights arrive in shared memory by one group of
// asynchronous copies, so a block waits for memory once where mix_kernel's
// threads meet a load at each of their elements of every source, twice.
//
// Every value is mix_kernel's: a thread folds its elements of a source in
// ascending order, the warp's tree sums its threads, the warps are added in
// order, and the softmax's maximum and total run over the sources in order.
// Lane n of the first warp carries source n through the coefficients, where
// mix_kernel's first thread walked the sources one after the other.
//
// Two mixes may share a launch: rows [0, qa) of the grid's y are mix a's
// queries, the rest mix b's. Their operands are apart, so the launch waits
// for memory once where two launches wait twice.
//
// Shared memory: [sources and addend: kInk2MaxSources + 2 BF16 rows][query:
// F32][norm weights: BF16][mixed: F32].
constexpr size_t mix_staged_smem(int hidden) {
  return static_cast<size_t>(hidden) * 2 * (kInk2MaxSources + 2 + 2 + 1 + 2);
}
#define DGPP_INK2_MIX(field) (second ? b.field : a.field)
#define DGPP_INK2_MIXQ(field)                                                             \
  (second ? (q == 0 ? b.field[0] : q == 1 ? b.field[1] : q == 2 ? b.field[2] : b.field[3]) \
          : (q == 0 ? a.field[0] : q == 1 ? a.field[1] : q == 2 ? a.field[2] : a.field[3]))
__global__ void __launch_bounds__(kThreads) mix_staged_kernel(MixDev a, MixDev b, int qa) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint8_t sm[];
  __shared__ float slots[8];
  __shared__ float parts[kThreads / 32][2 * (kInk2MaxSources + 1)];
  __shared__ float coef[kInk2MaxSources + 1];
  const int row = static_cast<int>(blockIdx.x);
  const bool second = static_cast<int>(blockIdx.y) >= qa;
  const int q = static_cast<int>(blockIdx.y) - (second ? qa : 0);
  const int tid = static_cast<int>(threadIdx.x);
  const int H = a.hidden, n_stack = DGPP_INK2_MIX(n_stack), sources = n_stack + 1;
  const int64_t off = static_cast<int64_t>(row) * H;
  const int rb = H * 2;  // a BF16 row's bytes
  uint16_t* ssrc = reinterpret_cast<uint16_t*>(sm);
  uint16_t* sadd = ssrc + static_cast<size_t>(kInk2MaxSources + 1) * H;
  float* squery = reinterpret_cast<float*>(sm + static_cast<size_t>(kInk2MaxSources + 2) * rb);
  uint16_t* snorm = reinterpret_cast<uint16_t*>(sm + static_cast<size_t>(kInk2MaxSources + 4) * rb);
  float* mixed = reinterpret_cast<float*>(sm + static_cast<size_t>(kInk2MaxSources + 5) * rb);
  const uint16_t* addend = DGPP_INK2_MIX(addend);
  const bool add = addend != nullptr;
  const uint16_t* nw = DGPP_INK2_MIXQ(norm_w);
  const float norm_eps = DGPP_INK2_MIX(norm_eps);
#pragma unroll
  for (int n = 0; n < kInk2MaxSources; ++n)
    if (n < n_stack) stage16(ssrc + static_cast<size_t>(n) * H, DGPP_INK2_MIX(stack[n]) + off, rb, tid);
  stage16(ssrc + static_cast<size_t>(n_stack) * H, DGPP_INK2_MIX(last) + off, rb, tid);
  if (add) stage16(sadd, addend + off, rb, tid);
  stage16(squery, DGPP_INK2_MIX(queries) + static_cast<int64_t>(q) * H, 2 * rb, tid);
  if (nw != nullptr) stage16(snorm, nw, rb, tid);
  cp_commit_wait();
  __syncthreads();
  for (int n = 0; n < sources; ++n) {
    const uint16_t* xs = ssrc + static_cast<size_t>(n) * H;
    const bool with_add = add && n == n_stack;
    float ss = 0.0f, dot = 0.0f;
    for (int d = tid; d < H; d += kThreads) {
      float x = bf16_bits_to_float(xs[d]);
      if (with_add) x += bf16_bits_to_float(sadd[d]);
      ss = fmaf(x, x, ss);
      dot = fmaf(squery[d], x, dot);
    }
    ss = warp_sum(ss);
    dot = warp_sum(dot);
    if ((tid & 31) == 0) {
      parts[tid >> 5][2 * n] = ss;
      parts[tid >> 5][2 * n + 1] = dot;
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int n = tid < sources ? tid : 0;
    float ss_all = 0.0f, dot_all = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) {
      ss_all += parts[w][2 * n];
      dot_all += parts[w][2 * n + 1];
    }
    const float rstd = 1.0f / sqrtf(ss_all / static_cast<float>(H) + kInk2MixEps);
    const float lg = dot_all * rstd;
    float top = __shfl_sync(~0u, lg, 0);
    for (int m = 1; m < sources; ++m) top = fmaxf(top, __shfl_sync(~0u, lg, m));
    const float pn = expf(lg - top);
    float total = 0.0f;
    for (int m = 0; m < sources; ++m) total += __shfl_sync(~0u, pn, m);
    const float inv = 1.0f / total;
    if (tid < sources) coef[tid] = (pn * inv) * rstd;
  }
  __syncthreads();
  float cf[kInk2MaxSources + 1];
#pragma unroll
  for (int n = 0; n <= kInk2MaxSources; ++n) cf[n] = n < sources ? coef[n] : 0.0f;
  if (nw == nullptr) {
    float* out = DGPP_INK2_MIXQ(out_f32);
    for (int d = tid; d < H; d += kThreads) {
      float acc = 0.0f;
#pragma unroll
      for (int n = 0; n <= kInk2MaxSources; ++n) {
        if (n >= sources) break;
        float x = bf16_bits_to_float(ssrc[static_cast<size_t>(n) * H + d]);
        if (add && n == n_stack) x += bf16_bits_to_float(sadd[d]);
        acc = fmaf(cf[n], x, acc);
      }
      out[off + d] = acc;
    }
    return;
  }
  float ss = 0.0f;
  for (int d = tid; d < H; d += kThreads) {
    float acc = 0.0f;
#pragma unroll
    for (int n = 0; n <= kInk2MaxSources; ++n) {
      if (n >= sources) break;
      float x = bf16_bits_to_float(ssrc[static_cast<size_t>(n) * H + d]);
      if (add && n == n_stack) x += bf16_bits_to_float(sadd[d]);
      acc = fmaf(cf[n], x, acc);
    }
    mixed[d] = acc;
    ss = fmaf(acc, acc, ss);
  }
  const float rstd = 1.0f / sqrtf(block_sum(ss, slots) / static_cast<float>(H) + norm_eps);
  uint16_t* out = DGPP_INK2_MIXQ(out_bf16);
  for (int d = tid; d < H; d += kThreads)
    out[off + d] = float_to_bf16_bits((mixed[d] * rstd) * bf16_bits_to_float(snorm[d]));
}
#undef DGPP_INK2_MIX
#undef DGPP_INK2_MIXQ

// ---- the controllers ------------------------------------------------------------
// One block per (row, stream): the controllers of a visit's attention streams
// share a launch a stage (2026-11-28; three launches of each stage were the
// stage's cost at a few rows). A block's work is the one-stream launch's.
struct BlendDev {
  const float* dest[kInk2MaxQueries];
  const float* message[kInk2MaxQueries];
  const uint16_t* norm_w[kInk2MaxQueries];
  uint16_t* out[kInk2MaxQueries];
  int rows;
  int hidden;
};
#define DGPP_INK2_STREAM(field, s) \
  ((s) == 0 ? a.field[0] : (s) == 1 ? a.field[1] : (s) == 2 ? a.field[2] : a.field[3])

// The pair norm and the blend with a load in every loop step: the reference
// of the two kernels behind them, and their form past kPer elements a thread.
__global__ void __launch_bounds__(kThreads) pair_norm_ref_kernel(BlendDev a, uint16_t* __restrict__ pair) {
  dgpp_pdl_wait();
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), stream = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), hidden = a.hidden;
  const float* dest = DGPP_INK2_STREAM(dest, stream);
  const float* message = DGPP_INK2_STREAM(message, stream);
  const int64_t off = static_cast<int64_t>(row) * hidden;
  float sd = 0.0f, sm = 0.0f;
  for (int d = tid; d < hidden; d += kThreads) {
    sd = fmaf(dest[off + d], dest[off + d], sd);
    sm = fmaf(message[off + d], message[off + d], sm);
  }
  const float rd = 1.0f / sqrtf(block_sum(sd, slots) / static_cast<float>(hidden) + kInk2MixEps);
  const float rm = 1.0f / sqrtf(block_sum(sm, slots) / static_cast<float>(hidden) + kInk2MixEps);
  uint16_t* out = pair + (static_cast<int64_t>(stream) * a.rows + row) * 2 * hidden;
  for (int d = tid; d < hidden; d += kThreads) {
    out[d] = float_to_bf16_bits(dest[off + d] * rd);
    out[hidden + d] = float_to_bf16_bits(message[off + d] * rm);
  }
}

__global__ void __launch_bounds__(kThreads) blend_norm_ref_kernel(BlendDev a, const float* __restrict__ gain_forget,
                                                                  float norm_eps) {
  dgpp_pdl_wait();
  extern __shared__ float blended[];  // [hidden]
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), stream = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), hidden = a.hidden;
  const float* dest = DGPP_INK2_STREAM(dest, stream);
  const float* message = DGPP_INK2_STREAM(message, stream);
  const uint16_t* norm_w = DGPP_INK2_STREAM(norm_w, stream);
  uint16_t* out = DGPP_INK2_STREAM(out, stream);
  const int64_t off = static_cast<int64_t>(row) * hidden;
  const float* gf = gain_forget + (static_cast<int64_t>(stream) * a.rows + row) * 2 * hidden;
  float ss = 0.0f;
  for (int d = tid; d < hidden; d += kThreads) {
    const float keep = 1.0f - tanhf(gf[hidden + d]);
    const float v = keep * dest[off + d] + tanhf(gf[d]) * message[off + d];
    blended[d] = v;
    ss = fmaf(v, v, ss);
  }
  const float rstd = 1.0f / sqrtf(block_sum(ss, slots) / static_cast<float>(hidden) + norm_eps);
  for (int d = tid; d < hidden; d += kThreads)
    out[off + d] = float_to_bf16_bits((blended[d] * rstd) * bf16_bits_to_float(norm_w[d]));
}

// The pair norm with a thread's elements of dest and message loaded together
// and both sums behind one barrier. Each sum is block_sum's: a thread's fold
// in ascending order, the warp's tree, the warps in order.
__global__ void __launch_bounds__(kThreads) pair_norm_kernel(BlendDev a, uint16_t* __restrict__ pair) {
  dgpp_pdl_wait();
  __shared__ float slots[kThreads / 32][2];
  const int row = static_cast<int>(blockIdx.x), stream = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), hidden = a.hidden;
  const float* dest = DGPP_INK2_STREAM(dest, stream);
  const float* message = DGPP_INK2_STREAM(message, stream);
  const int64_t off = static_cast<int64_t>(row) * hidden;
  float xd[kPer], xm[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int d = tid + j * kThreads;
    xd[j] = d < hidden ? dest[off + d] : 0.0f;
    xm[j] = d < hidden ? message[off + d] : 0.0f;
  }
  float sd = 0.0f, sm = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    if (tid + j * kThreads >= hidden) break;
    sd = fmaf(xd[j], xd[j], sd);
    sm = fmaf(xm[j], xm[j], sm);
  }
  sd = warp_sum(sd);
  sm = warp_sum(sm);
  if ((tid & 31) == 0) {
    slots[tid >> 5][0] = sd;
    slots[tid >> 5][1] = sm;
  }
  __syncthreads();
  float td = 0.0f, tm = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) {
    td += slots[w][0];
    tm += slots[w][1];
  }
  const float rd = 1.0f / sqrtf(td / static_cast<float>(hidden) + kInk2MixEps);
  const float rm = 1.0f / sqrtf(tm / static_cast<float>(hidden) + kInk2MixEps);
  uint16_t* out = pair + (static_cast<int64_t>(stream) * a.rows + row) * 2 * hidden;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int d = tid + j * kThreads;
    if (d >= hidden) break;
    out[d] = float_to_bf16_bits(xd[j] * rd);
    out[hidden + d] = float_to_bf16_bits(xm[j] * rm);
  }
}

// The blend and its norm with the gains, the two states and the norm weights
// of a thread's elements loaded together before the first use. The blend's
// expression is blend_norm_ref_kernel's as written, so the compiler contracts
// both the same way.
__global__ void __launch_bounds__(kThreads) blend_norm_kernel(BlendDev a, const float* __restrict__ gain_forget,
                                                              float norm_eps) {
  dgpp_pdl_wait();
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), stream = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), hidden = a.hidden;
  const float* dest = DGPP_INK2_STREAM(dest, stream);
  const float* message = DGPP_INK2_STREAM(message, stream);
  const uint16_t* norm_w = DGPP_INK2_STREAM(norm_w, stream);
  uint16_t* out = DGPP_INK2_STREAM(out, stream);
  const int64_t off = static_cast<int64_t>(row) * hidden;
  const float* gf = gain_forget + (static_cast<int64_t>(stream) * a.rows + row) * 2 * hidden;
  float g[kPer], f[kPer], xd[kPer], xm[kPer];
  uint16_t nw[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int d = tid + j * kThreads;
    const bool in = d < hidden;
    g[j] = in ? gf[d] : 0.0f;
    f[j] = in ? gf[hidden + d] : 0.0f;
    xd[j] = in ? dest[off + d] : 0.0f;
    xm[j] = in ? message[off + d] : 0.0f;
    nw[j] = in ? norm_w[d] : uint16_t{0};
  }
  float v[kPer];
  float ss = 0.0f;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    if (tid + j * kThreads >= hidden) break;
    const float keep = 1.0f - tanhf(f[j]);
    v[j] = keep * xd[j] + tanhf(g[j]) * xm[j];
    ss = fmaf(v[j], v[j], ss);
  }
  const float rstd = 1.0f / sqrtf(block_sum(ss, slots) / static_cast<float>(hidden) + norm_eps);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int d = tid + j * kThreads;
    if (d >= hidden) break;
    out[off + d] = float_to_bf16_bits((v[j] * rstd) * bf16_bits_to_float(nw[j]));
  }
}

// ---- the controllers' two weight products on a decode pass ----------------------
// Cache lines a launch asks for while it waits on its own operands: the
// weight rows the launch behind it reads. Whole 128-byte lines, a line a
// thread a step, the grid's threads side by side.
struct RequestDev {
  const uint8_t* p[kInk2MaxQueries];
  int lines[kInk2MaxQueries];
  int n;
};
__device__ __forceinline__ void request_lines(const RequestDev& rq, int thread, int threads) {
#pragma unroll
  for (int i = 0; i < kInk2MaxQueries; ++i) {
    if (i >= rq.n) break;
    const uint8_t* p = rq.p[i];
    const int lines = rq.lines[i];
    for (int l = thread; l < lines; l += threads)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p + static_cast<size_t>(l) * 128));
  }
}

// The rank projection: h[rows][n] = bf16(pair[rows][k] @ down^T), n the gate
// rank and k two hidden widths. One block per (eight weight rows, stream,
// kRows activation rows), a warp a weight row. A row's chain is the packed
// GEMV's on a packed row (bf12_gemv::consume_step and consume_tail) and
// bf16_gemv::row_dots on a BF16 row, so every output is the GEMV launch's
// bit for bit.
//
// The block's activation rows arrive by one group of asynchronous copies and
// a packed row's lines are asked for before the barrier, so the chain's
// loads find them in the cache or on their way. The chain stays a loop over
// super-blocks: unrolled into one straight run of a row's eighteen steps the
// same chain measured 31 to 41 us where the loop measures 12 to 16.
//
// A block takes two activation rows. A warp's chain is as long as its rows,
// and every block of a weight row reads that row again, so more rows a block
// compute longer and fewer read more.
struct DownDev {
  const uint8_t* packed[kInk2MaxQueries];    // null: the stream's matrix is BF16 rows at raw
  const uint32_t* rows_tab[kInk2MaxQueries];
  const uint32_t* esc[kInk2MaxQueries];
  const uint16_t* raw[kInk2MaxQueries];      // the packed matrix's BF16 rows, or the whole BF16 matrix
  const uint16_t* pair;
  uint16_t* out;
  int n, k, rows;
};

template <int kRows>
__global__ void __launch_bounds__(kThreads) ctrl_down_kernel(DownDev a, size_t row_bytes, RequestDev rq) {
  dgpp_pdl_wait();
  extern __shared__ __align__(16) uint16_t sx[];
  const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
  const int stream = static_cast<int>(blockIdx.y);
  const int row = static_cast<int>(blockIdx.x) * gemv::kWarps + warp;
  const int n = a.n, k = a.k;
  const uint8_t* packed = DGPP_INK2_STREAM(packed, stream);
  const uint32_t* rows_tab = DGPP_INK2_STREAM(rows_tab, stream);
  const uint32_t* esc = DGPP_INK2_STREAM(esc, stream);
  const uint16_t* raw = DGPP_INK2_STREAM(raw, stream);
  // The block's activation rows: chunk blockIdx.z of the stream's. Past the
  // stream's last row a chain runs on what the buffer holds and stores
  // nothing.
  const int r0 = static_cast<int>(blockIdx.z) * kRows;
  const int live_rows = a.rows - r0 < kRows ? a.rows - r0 : kRows;
  const uint16_t* act = a.pair + (static_cast<size_t>(stream) * a.rows + r0) * k;
  stage16(sx, act, live_rows * k * 2, tid);
  const bool live = row < n;
  const bool is_packed = packed != nullptr;
  const bf12_gemv::Tail tl = bf12_gemv::tail_of(k);
  const int nsb = tl.nsb;
  uint32_t eb = 0u, base23 = 0u, ee = 0u;
  const uint8_t* wr = packed + static_cast<size_t>(live ? row : 0) * row_bytes;
  if (is_packed) {
    eb = rows_tab[2 * (live ? row : 0)];
    base23 = rows_tab[2 * (live ? row : 0) + 1];
    ee = rows_tab[2 * (live ? row : 0) + 2];
    for (size_t i = static_cast<size_t>(lane) * 128; i < row_bytes; i += 32 * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(wr + i));
  } else {
    const uint8_t* rr = reinterpret_cast<const uint8_t*>(raw + static_cast<size_t>(live ? row : 0) * k);
    for (size_t i = static_cast<size_t>(lane) * 128; i < static_cast<size_t>(k) * 2; i += 32 * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(rr + i));
  }
  if (rq.n > 0)
    request_lines(rq, static_cast<int>(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * kThreads + tid,
                  static_cast<int>(gridDim.x * gridDim.y * gridDim.z) * kThreads);
  cp_commit_wait();
  __syncthreads();
  if (!live) return;
  float acc[kRows];
  if (!is_packed) {
    bf16_gemv::row_dots<kRows>(raw + static_cast<size_t>(row) * k, sx, k, lane, acc);
  } else if ((base23 & kBf12RawRow) != 0u) {
    bf16_gemv::row_dots<kRows>(raw + static_cast<size_t>(base23 & ~kBf12RawRow) * k, sx, k, lane, acc);
  } else {
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[r] = 0.f;
#pragma unroll 1
    for (int s = 0; s < nsb; ++s) {
      const uint8_t* p = wr + static_cast<size_t>(s) * kBf12SuperBytes + lane * 16;
      const uint4 va = *reinterpret_cast<const uint4*>(p);
      const uint4 vb = *reinterpret_cast<const uint4*>(p + 512);
      const uint4 ve = *reinterpret_cast<const uint4*>(p + 1024);
      const int cb = s * kBf12Super + lane * 8;
      bf12_gemv::consume_step<kRows>(va.x, va.y, ve.x, base23, sx, k, cb, cb, esc, eb, ee, acc);
      bf12_gemv::consume_step<kRows>(va.z, va.w, ve.y, base23, sx, k, cb + 256, cb + 256, esc, eb, ee, acc);
      bf12_gemv::consume_step<kRows>(vb.x, vb.y, ve.z, base23, sx, k, cb + 512, cb + 512, esc, eb, ee, acc);
      bf12_gemv::consume_step<kRows>(vb.z, vb.w, ve.w, base23, sx, k, cb + 768, cb + 768, esc, eb, ee, acc);
    }
    if (tl.cols != 0) {
      bf12_gemv::TailLoads tv;
      bf12_gemv::load_tail(wr + static_cast<size_t>(nsb) * kBf12SuperBytes, tl, lane, tv);
      const int c0 = nsb * kBf12Super + lane * 8;
      bf12_gemv::consume_tail<kRows>(tv, tl, lane, base23, sx, k, c0, c0, esc, eb, ee, acc);
    }
    gemv::warp_reduce<kRows>(acc);
  }
  if (lane != 0) return;
  uint16_t* out = a.out + (static_cast<size_t>(stream) * a.rows + r0) * n;
#pragma unroll
  for (int r = 0; r < kRows; ++r)
    if (r < live_rows) out[static_cast<size_t>(r) * n + row] = float_to_bf16_bits(acc[r]);
}

// The gains: out[rows][n] = h[rows][64] @ gain_forget^T, n two hidden widths.
// A weight row is 64 BF16 values, one 128-byte line. The BF16 GEMV gives it a
// warp, whose lanes 0 to 7 take a 16-byte chunk each and whose other lanes
// take nothing, and a block of staged activations for every eight rows. Here
// a thread takes a weight row: it runs the eight lanes' chains one after the
// other and adds them as the warp's reduction does (a lane's sum plus the two
// zeros of the empty half and quarter, then the pairs at distance 4, 2 and
// 1), so every output is the GEMV launch's bit for bit.
//
// The block's 256 weight rows arrive by asynchronous copies, a warp
// instruction four whole lines: a thread's eight loads of its own row would
// ask for each line eight times. The activations are staged as floats (a
// BF16 value's float is exact) and a row's weights are converted once.
constexpr int kGainRank = 64;
struct GainsDev {
  const uint16_t* w[kInk2MaxQueries];
  const uint16_t* h;  // [streams][rows][kGainRank]
  float* out;         // [streams][rows][n]
  int n, rows;
};

__global__ void __launch_bounds__(kThreads) ctrl_gains_kernel(GainsDev a) {
  dgpp_pdl_wait();
  __shared__ __align__(16) float sh[gemv::kWideRows * kGainRank];
  __shared__ __align__(16) uint16_t sw[kThreads * kGainRank];
  const int tid = static_cast<int>(threadIdx.x);
  const int stream = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * kThreads;
  const int row = row0 + tid;
  const int n = a.n, rows = a.rows;
  const uint16_t* w = DGPP_INK2_STREAM(w, stream);
  const bool live = row < n;
  stage16(sw, w + static_cast<size_t>(row0) * kGainRank, (n - row0 < kThreads ? n - row0 : kThreads) * kGainRank * 2, tid);
  if (tid < rows * (kGainRank / 8)) {
    const uint4 v = reinterpret_cast<const uint4*>(a.h + static_cast<size_t>(stream) * rows * kGainRank)[tid];
    float* o = sh + tid * 8;
    o[0] = bf16_bits_to_float(static_cast<uint16_t>(v.x & 0xFFFFu));
    o[1] = bf16_bits_to_float(static_cast<uint16_t>(v.x >> 16));
    o[2] = bf16_bits_to_float(static_cast<uint16_t>(v.y & 0xFFFFu));
    o[3] = bf16_bits_to_float(static_cast<uint16_t>(v.y >> 16));
    o[4] = bf16_bits_to_float(static_cast<uint16_t>(v.z & 0xFFFFu));
    o[5] = bf16_bits_to_float(static_cast<uint16_t>(v.z >> 16));
    o[6] = bf16_bits_to_float(static_cast<uint16_t>(v.w & 0xFFFFu));
    o[7] = bf16_bits_to_float(static_cast<uint16_t>(v.w >> 16));
  }
  cp_commit_wait();
  __syncthreads();
  uint4 wv[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) wv[c] = reinterpret_cast<const uint4*>(sw + static_cast<size_t>(tid) * kGainRank)[c];
  float wf[kGainRank];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    wf[c * 8 + 0] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].x & 0xFFFFu));
    wf[c * 8 + 1] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].x >> 16));
    wf[c * 8 + 2] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].y & 0xFFFFu));
    wf[c * 8 + 3] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].y >> 16));
    wf[c * 8 + 4] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].z & 0xFFFFu));
    wf[c * 8 + 5] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].z >> 16));
    wf[c * 8 + 6] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].w & 0xFFFFu));
    wf[c * 8 + 7] = bf16_bits_to_float(static_cast<uint16_t>(wv[c].w >> 16));
  }
  if (!live) return;
  float* out = a.out + static_cast<size_t>(stream) * rows * n;
#pragma unroll 1
  for (int r = 0; r < rows; ++r) {
    const float* x = sh + r * kGainRank;
    float c[8];
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      float acc = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) acc = __fmaf_rn(wf[l * 8 + e], x[l * 8 + e], acc);
      acc = __fadd_rn(acc, 0.0f);
      acc = __fadd_rn(acc, 0.0f);
      c[l] = acc;
    }
    const float b0 = __fadd_rn(c[0], c[4]), b1 = __fadd_rn(c[1], c[5]), b2 = __fadd_rn(c[2], c[6]), b3 = __fadd_rn(c[3], c[7]);
    const float d0 = __fadd_rn(b0, b2), d1 = __fadd_rn(b1, b3);
    out[static_cast<size_t>(r) * n + row] = __fadd_rn(d0, d1);
  }
}
#undef DGPP_INK2_STREAM

// ---- the convolution ----------------------------------------------------------------
struct ConvDev {
  const uint16_t* x;
  int64_t x_stride, x_offset;
  const float* taps;
  const uint16_t* dyn;
  int64_t dyn_stride, dyn_offset;
  int dyn_heads;
  float scale;
  uint16_t* ring;
  int64_t ring_request_stride, ring_slot_stride, ring_offset;
  const int32_t* req_ids;
  const int64_t* pos;
  int rows, channels;
  bool store_inline;
  uint16_t* out;
  int64_t out_stride, out_offset;
  const uint16_t* addend;
  const uint16_t* residual;
};

// The stream's input at `lag` positions before row `row` (lag >= 1).
__device__ __forceinline__ float conv_lag(const ConvDev& a, int row, int c, int lag, int32_t req, int64_t p) {
  const int64_t q = p - lag;
  if (q < 0) return 0.0f;
  const int rr = row - lag;
  if (rr >= 0 && a.req_ids[rr] == req && a.pos[rr] == q)
    return bf16_bits_to_float(a.x[static_cast<int64_t>(rr) * a.x_stride + a.x_offset + c]);
  return bf16_bits_to_float(a.ring[static_cast<int64_t>(req) * a.ring_request_stride +
                                   (q % kInk2RingSlots) * a.ring_slot_stride + a.ring_offset + c]);
}

// One element per thread, grid-strided.
__global__ void __launch_bounds__(kThreads) conv_kernel(ConvDev a) {
  dgpp_pdl_wait();
  const int64_t total = static_cast<int64_t>(a.rows) * a.channels;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  const int per_head = a.dyn != nullptr ? a.channels / a.dyn_heads : 1;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < total; i += stride) {
    const int row = static_cast<int>(i / a.channels);
    const int c = static_cast<int>(i - static_cast<int64_t>(row) * a.channels);
    uint16_t* out = a.out + static_cast<int64_t>(row) * a.out_stride + a.out_offset + c;
    const int64_t p = a.pos[row];
    if (p < 0) {
      *out = 0;
      continue;
    }
    const int32_t req = a.req_ids[row];
    const uint16_t x_bits = a.x[static_cast<int64_t>(row) * a.x_stride + a.x_offset + c];
    const float x0 = bf16_bits_to_float(x_bits);
    float tap[kInk2ConvTaps];
#pragma unroll
    for (int lag = 0; lag < kInk2ConvTaps; ++lag) tap[lag] = a.taps[static_cast<int64_t>(c) * kInk2ConvTaps + lag];
    if (a.dyn != nullptr) {
      const uint16_t* dyn = a.dyn + static_cast<int64_t>(row) * a.dyn_stride + a.dyn_offset +
                            static_cast<int64_t>(c / per_head) * kInk2ConvTaps;
#pragma unroll
      for (int lag = 0; lag < kInk2ConvTaps; ++lag) tap[lag] += bf16_bits_to_float(dyn[lag]);
    }
    // The oldest tap first, the row itself last.
    float acc = 0.0f;
#pragma unroll
    for (int lag = kInk2ConvTaps - 1; lag >= 1; --lag) acc = fmaf(tap[lag], conv_lag(a, row, c, lag, req, p), acc);
    acc = fmaf(tap[0], x0, acc);
    const float y = round_bf16((acc + x0) * a.scale);
    if (a.addend != nullptr) {
      const int64_t at = static_cast<int64_t>(row) * a.channels + c;
      float base = bf16_bits_to_float(a.addend[at]);
      if (a.residual != nullptr) base = bf16_bits_to_float(a.residual[at]) + base;
      *out = float_to_bf16_bits(base + y);
    } else {
      *out = float_to_bf16_bits(y);
    }
    if (a.store_inline)
      a.ring[static_cast<int64_t>(req) * a.ring_request_stride + (p % kInk2RingSlots) * a.ring_slot_stride +
             a.ring_offset + c] = x_bits;
  }
}

__global__ void __launch_bounds__(kThreads) ring_store_kernel(const uint16_t* __restrict__ x, int64_t x_stride,
                                                              int64_t x_offset, uint16_t* __restrict__ ring,
                                                              int64_t ring_request_stride, int64_t ring_slot_stride,
                                                              int64_t ring_offset,
                                                              const int32_t* __restrict__ req_ids,
                                                              const int64_t* __restrict__ pos, int rows,
                                                              int channels) {
  dgpp_pdl_wait();
  const int64_t total = static_cast<int64_t>(rows) * channels;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < total; i += stride) {
    const int row = static_cast<int>(i / channels);
    const int c = static_cast<int>(i - static_cast<int64_t>(row) * channels);
    const int64_t p = pos[row];
    if (p < 0) continue;
    const int32_t req = req_ids[row];
    // A later row of the same run takes this slot: it is the slot's writer.
    const int later = row + kInk2RingSlots;
    if (later < rows && req_ids[later] == req && pos[later] == p + kInk2RingSlots) continue;
    ring[static_cast<int64_t>(req) * ring_request_stride + (p % kInk2RingSlots) * ring_slot_stride + ring_offset +
         c] = x[static_cast<int64_t>(row) * x_stride + x_offset + c];
  }
}

// The ring store of a long run. ring_store_kernel decides for every (row,
// channel) element whether its row stores, four loads and a 64-bit division
// an element, and only the last kInk2RingSlots rows of a run store: a
// 4,096-row chunk of 2,304 channels takes 194 us cold to find its 16 rows.
// Here a block takes kRingStoreRows rows, decides once a row and copies only
// a row that stores (14 us for that chunk). The rule is ring_store_kernel's
// row by row, so the same rows write the same slots and the ring is the same
// bytes.
constexpr int kRingStoreRows = 4;
__global__ void __launch_bounds__(kThreads) ring_store_rows_kernel(const uint16_t* __restrict__ x, int64_t x_stride,
                                                                   int64_t x_offset, uint16_t* __restrict__ ring,
                                                                   int64_t ring_request_stride,
                                                                   int64_t ring_slot_stride, int64_t ring_offset,
                                                                   const int32_t* __restrict__ req_ids,
                                                                   const int64_t* __restrict__ pos, int rows,
                                                                   int channels) {
  dgpp_pdl_wait();
  const int row0 = static_cast<int>(blockIdx.x) * kRingStoreRows;
#pragma unroll
  for (int j = 0; j < kRingStoreRows; ++j) {
    const int row = row0 + j;
    if (row >= rows) break;
    const int64_t p = pos[row];
    if (p < 0) continue;
    const int32_t req = req_ids[row];
    // A later row of the same run takes this slot: it is the slot's writer.
    const int later = row + kInk2RingSlots;
    if (later < rows && req_ids[later] == req && pos[later] == p + kInk2RingSlots) continue;
    const uint16_t* src = x + static_cast<int64_t>(row) * x_stride + x_offset;
    uint16_t* dst =
        ring + static_cast<int64_t>(req) * ring_request_stride + (p % kInk2RingSlots) * ring_slot_stride + ring_offset;
    // A thread's elements of the row, eight loads issued before the first store.
    for (int c0 = threadIdx.x; c0 < channels; c0 += 8 * kThreads) {
      uint16_t v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = c0 + i * kThreads;
        v[i] = c < channels ? src[c] : static_cast<uint16_t>(0);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = c0 + i * kThreads;
        if (c < channels) dst[c] = v[i];
      }
    }
  }
}

// The snapshot's rows after its 16-byte header, newest position first.
__global__ void __launch_bounds__(kThreads) ring_snapshot_kernel(const uint16_t* __restrict__ ring,
                                                                 int64_t slot_stride, int64_t position,
                                                                 uint8_t* __restrict__ snapshot) {
  dgpp_pdl_wait();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int64_t* header = reinterpret_cast<int64_t*>(snapshot);
    header[0] = position;
    header[1] = 0;
  }
  uint16_t* rows = reinterpret_cast<uint16_t*>(snapshot + 16);
  const int64_t total = 3 * slot_stride;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < total; i += stride) {
    const int64_t lag = i / slot_stride, c = i - lag * slot_stride;
    const int64_t q = position - 1 - lag;
    rows[i] = q >= 0 ? ring[(q % kInk2RingSlots) * slot_stride + c] : static_cast<uint16_t>(0);
  }
}

__global__ void __launch_bounds__(kThreads) ring_restore_kernel(const uint8_t* __restrict__ snapshot,
                                                                int64_t slot_stride, uint16_t* __restrict__ ring) {
  dgpp_pdl_wait();
  const int64_t position = reinterpret_cast<const int64_t*>(snapshot)[0];
  const uint16_t* rows = reinterpret_cast<const uint16_t*>(snapshot + 16);
  const int64_t total = 3 * slot_stride;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < total; i += stride) {
    const int64_t lag = i / slot_stride, c = i - lag * slot_stride;
    const int64_t q = position - 1 - lag;
    if (q >= 0) ring[(q % kInk2RingSlots) * slot_stride + c] = rows[i];
  }
}

// ---- the experts -------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) slot_rows_kernel(const int32_t* __restrict__ slot_row, int slots,
                                                             int32_t* __restrict__ row_slot) {
  dgpp_pdl_wait();
  const int s = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  if (s < slots) row_slot[slot_row[s]] = s;
}

// The route tables of a decode pass in one block: launch_moe_segment's
// three launches, slot_rows_kernel and the compaction of the segments that
// hold rows. At most kRouteMaxTokens tokens and kRouteMaxExperts experts,
// and a token's ids are distinct (a top-k).
//
// An expert's routed tokens are a 64-bit mask in shared memory. Its row
// count is the mask's popcount, a slot's place in its expert's list is the
// popcount below its token, and the experts' offsets and their ranks among
// the experts that hold rows come from one scan. Integer work throughout,
// so every table is the separate launches' table: the routed rows in
// (expert, token) order, a padding token's slots behind them in token
// order, the shared segment's identity rows last.
constexpr int kRouteMaxExperts = kThreads;
constexpr int kRouteMaxTokens = 64;

__global__ void __launch_bounds__(kThreads) route_tables_kernel(const int32_t* __restrict__ ids, int tokens, int K, int E,
                                                                const int64_t* __restrict__ positions,
                                                                int32_t* __restrict__ rows, int32_t* __restrict__ slot_row,
                                                                int32_t* __restrict__ row_slot, MoeSegment* __restrict__ segs,
                                                                MoeSegment* __restrict__ compact, int capacity) {
  dgpp_pdl_wait();
  __shared__ uint32_t s_mask[kRouteMaxExperts][2];
  __shared__ int s_row0[kRouteMaxExperts];
  __shared__ uint32_t s_pad[2];
  __shared__ int s_warp[kThreads / 32];
  const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
  const int tk = tokens * K;
  s_mask[tid][0] = s_mask[tid][1] = 0u;
  if (tid < 2) s_pad[tid] = 0u;
  __syncthreads();
  for (int i = tid; i < tk; i += kThreads) {
    const int t = i / K;
    const bool live = positions == nullptr || positions[t] >= 0;
    if (live) {
      const int e = ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicOr(&s_mask[e][t >> 5], 1u << (t & 31));
    } else if (i == t * K) {
      atomicOr(&s_pad[t >> 5], 1u << (t & 31));
    }
  }
  __syncthreads();
  // Thread e is expert e. One scan carries the row counts in its low half
  // and the count of experts that hold rows in its high half.
  const bool mine = tid < E;
  const int cnt = mine ? __popc(s_mask[tid][0]) + __popc(s_mask[tid][1]) : 0;
  const int v = cnt | (cnt > 0 ? 1 << 16 : 0);
  int x = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, off);
    if (lane >= off) x += y;
  }
  if (lane == 31) s_warp[warp] = x;
  __syncthreads();
  int base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) {
    const int sw = s_warp[w];
    if (w < warp) base += sw;
    total += sw;
  }
  const int excl = x - v + base;
  const int row0 = excl & 0xFFFF, at = excl >> 16;
  const int listed = total & 0xFFFF, n_live = total >> 16;
  if (mine) {
    s_row0[tid] = row0;
    segs[tid] = MoeSegment{row0, cnt, tid};
    if (compact != nullptr && cnt > 0 && at < capacity) compact[at] = MoeSegment{row0, cnt, tid};
  }
  if (tid == 0) segs[E] = MoeSegment{tk, tokens, E};
  if (compact != nullptr && tid >= n_live && tid < capacity) compact[tid] = MoeSegment{};
  __syncthreads();
  for (int i = tid; i < tk; i += kThreads) {
    const int t = i / K;
    const bool live = positions == nullptr || positions[t] >= 0;
    const uint32_t lo = t < 32 ? (1u << t) - 1u : 0xFFFFFFFFu;
    const uint32_t hi = t < 32 ? 0u : (1u << (t - 32)) - 1u;
    int pos;
    if (live) {
      const int e = ids[i];
      if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) continue;  // no expert's list holds it
      pos = s_row0[e] + __popc(s_mask[e][0] & lo) + __popc(s_mask[e][1] & hi);
    } else {
      pos = listed + (__popc(s_pad[0] & lo) + __popc(s_pad[1] & hi)) * K + (i - t * K);
    }
    rows[pos] = t;
    slot_row[i] = pos;
    row_slot[pos] = i;
  }
  for (int t = tid; t < tokens; t += kThreads) rows[tk + t] = t;
}

__device__ __forceinline__ float softcap(float x, float cap) { return cap > 0.0f ? cap * tanhf(x / cap) : x; }

__global__ void __launch_bounds__(kThreads) swiglu_kernel(const float* __restrict__ gate_up, int64_t gate_up_stride,
                                                          int rows, int inter, const float* __restrict__ row_scale,
                                                          const int32_t* __restrict__ row_token,
                                                          const float* __restrict__ slot_w,
                                                          const int32_t* __restrict__ row_slot, float gate_cap,
                                                          float up_cap, uint16_t* __restrict__ act,
                                                          int64_t act_stride) {
  dgpp_pdl_wait();
  const int64_t total = static_cast<int64_t>(rows) * inter;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; idx < total; idx += stride) {
    const int row = static_cast<int>(idx / inter);
    const int i = static_cast<int>(idx - static_cast<int64_t>(row) * inter);
    const float s = row_scale != nullptr ? row_scale[row_token != nullptr ? row_token[row] : row] : 1.0f;
    const float* gu = gate_up + static_cast<int64_t>(row) * gate_up_stride + 2 * i;
    const float g = round_bf16(gu[0] * s);
    const float u = round_bf16(gu[1] * s);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float w = slot_w[row_slot[row]];
    act[static_cast<int64_t>(row) * act_stride + i] =
        float_to_bf16_bits(((softcap(g, gate_cap) * sig) * softcap(u, up_cap)) * w);
  }
}

// One block per row. A thread quantizes the 16-value blocks it owns.
__global__ void __launch_bounds__(kThreads) quantize_nvfp4_kernel(const uint16_t* __restrict__ x, int64_t x_stride,
                                                                  int k, uint16_t* __restrict__ inner,
                                                                  int64_t inner_stride, float* __restrict__ outer,
                                                                  const int32_t* __restrict__ scale_index) {
  dgpp_pdl_wait();
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const uint16_t* src = x + static_cast<int64_t>(row) * x_stride;
  const int groups = k / 16;
  float amax = 0.0f;
  for (int g = tid; g < groups; g += kThreads)
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_bits_to_float(src[g * 16 + i])));
  amax = warp_max(amax);
  if ((tid & 31) == 0) slots[tid >> 5] = amax;
  __syncthreads();
  amax = 0.0f;
  for (int w = 0; w < kThreads / 32; ++w) amax = fmaxf(amax, slots[w]);
  const Fp4RowScales scales = fp4_row_scales(amax);
  if (tid == 0) outer[scale_index != nullptr ? scale_index[row] : row] = scales.outer;
  uint16_t* dst = inner + static_cast<int64_t>(row) * inner_stride;
  for (int g = tid; g < groups; g += kThreads) {
    float v[16], in[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = bf16_bits_to_float(src[g * 16 + i]);
    fp4_block(v, scales, in);
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[g * 16 + i] = float_to_bf16_bits(in[i]);
  }
}

// Sixteen BF16 values of two 16-byte vectors, and back.
__device__ __forceinline__ void unpack16(const uint4 a, const uint4 b, float* v) {
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[2 * i] = bf16_bits_to_float(static_cast<uint16_t>(w[i] & 0xFFFFu));
    v[2 * i + 1] = bf16_bits_to_float(static_cast<uint16_t>(w[i] >> 16));
  }
}
__device__ __forceinline__ void pack16(const float* in, uint4* a, uint4* b) {
  uint32_t w[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    w[i] = static_cast<uint32_t>(float_to_bf16_bits(in[2 * i])) |
           (static_cast<uint32_t>(float_to_bf16_bits(in[2 * i + 1])) << 16);
  *a = make_uint4(w[0], w[1], w[2], w[3]);
  *b = make_uint4(w[4], w[5], w[6], w[7]);
}

// quantize_nvfp4_kernel for rows of at most kThreads blocks whose blocks are
// 16-byte aligned (quantize_vec_shape). One block per row. A thread owns one
// 16-value block: it loads the block's 32 bytes in two instructions, keeps
// the values in registers across the row maximum's barrier and quantizes
// them with fp4_block_reg. The row maximum is the same fmaxf over the same
// values, and a maximum does not depend on its order.
__global__ void __launch_bounds__(kThreads) quantize_nvfp4_vec_kernel(const uint16_t* __restrict__ x, int64_t x_stride,
                                                                      int k, uint16_t* __restrict__ inner,
                                                                      int64_t inner_stride, float* __restrict__ outer,
                                                                      const int32_t* __restrict__ scale_index) {
  dgpp_pdl_wait();
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const uint16_t* src = x + static_cast<int64_t>(row) * x_stride;
  const int groups = k / 16;
  const bool mine = tid < groups;
  float v[16];
  float amax = 0.0f;
  if (mine) {
    const uint4 a = *reinterpret_cast<const uint4*>(src + tid * 16);
    const uint4 b = *reinterpret_cast<const uint4*>(src + tid * 16 + 8);
    unpack16(a, b, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = warp_max(amax);
  if ((tid & 31) == 0) slots[tid >> 5] = amax;
  __syncthreads();
  amax = 0.0f;
#pragma unroll
  for (int w = 0; w < kThreads / 32; ++w) amax = fmaxf(amax, slots[w]);
  const Fp4RowScales scales = fp4_row_scales(amax);
  if (tid == 0) outer[scale_index != nullptr ? scale_index[row] : row] = scales.outer;
  if (!mine) return;
  float in[16];
  fp4_block_reg(v, scales, in);
  uint4 a, b;
  pack16(in, &a, &b);
  uint16_t* dst = inner + static_cast<int64_t>(row) * inner_stride + tid * 16;
  *reinterpret_cast<uint4*>(dst) = a;
  *reinterpret_cast<uint4*>(dst + 8) = b;
}

bool quantize_vec_shape(const uint16_t* x, int64_t x_stride, int k, const uint16_t* inner, int64_t inner_stride) {
  return k / 16 <= kThreads && reinterpret_cast<uintptr_t>(x) % 16 == 0 && x_stride % 8 == 0 &&
         reinterpret_cast<uintptr_t>(inner) % 16 == 0 && inner_stride % 8 == 0;
}

// The same quantizer writing the format's own bytes: the E2M1 codes, the
// E4M3 block scales and the row's outer scale, for the tensor cores'
// block-scaled form. One block per row.
__global__ void __launch_bounds__(kThreads) quantize_nvfp4_codes_kernel(const uint16_t* __restrict__ x, int64_t x_stride,
                                                                        int k, uint8_t* __restrict__ codes,
                                                                        uint8_t* __restrict__ scales,
                                                                        int64_t scale_stride, float* __restrict__ gs) {
  dgpp_pdl_wait();
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const uint16_t* src = x + static_cast<int64_t>(row) * x_stride;
  const int groups = k / 16;
  float amax = 0.0f;
  for (int g = tid; g < groups; g += kThreads)
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(bf16_bits_to_float(src[g * 16 + i])));
  amax = warp_max(amax);
  if ((tid & 31) == 0) slots[tid >> 5] = amax;
  __syncthreads();
  amax = 0.0f;
  for (int w = 0; w < kThreads / 32; ++w) amax = fmaxf(amax, slots[w]);
  const Fp4RowScales row_scales = fp4_row_scales(amax);
  if (tid == 0) gs[row] = row_scales.outer;
  uint8_t* cdst = codes + static_cast<int64_t>(row) * (k / 2);
  uint8_t* sdst = scales + static_cast<int64_t>(row) * scale_stride;
  for (int g = tid; g < groups; g += kThreads) {
    float v[16];
    uint64_t bytes;
    uint8_t sb;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = bf16_bits_to_float(src[g * 16 + i]);
    fp4_block_codes_reg(v, row_scales, &bytes, &sb);
    *reinterpret_cast<uint64_t*>(cdst + g * 8) = bytes;
    sdst[g] = sb;
  }
}

__device__ __forceinline__ float swiglu_value(float g, float u, float w, float gate_cap, float up_cap) {
  const float sig = 1.0f / (1.0f + expf(-g));
  return round_bf16(((softcap(g, gate_cap) * sig) * softcap(u, up_cap)) * w);
}

// The activation from BF16 gate / up rows (already at their row scale).
__global__ void __launch_bounds__(kThreads) swiglu_bf16_kernel(const uint16_t* __restrict__ gate_up,
                                                               int64_t gate_up_stride, int rows, int inter,
                                                               const float* __restrict__ slot_w,
                                                               const int32_t* __restrict__ row_slot, float gate_cap,
                                                               float up_cap, uint16_t* __restrict__ act,
                                                               int64_t act_stride) {
  dgpp_pdl_wait();
  const int64_t total = static_cast<int64_t>(rows) * inter;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; idx < total; idx += stride) {
    const int row = static_cast<int>(idx / inter);
    const int i = static_cast<int>(idx - static_cast<int64_t>(row) * inter);
    const uint32_t gu = *reinterpret_cast<const uint32_t*>(gate_up + static_cast<int64_t>(row) * gate_up_stride + 2 * i);
    const float g = bf16_bits_to_float(static_cast<uint16_t>(gu & 0xFFFFu));
    const float u = bf16_bits_to_float(static_cast<uint16_t>(gu >> 16));
    act[static_cast<int64_t>(row) * act_stride + i] =
        float_to_bf16_bits(swiglu_value(g, u, slot_w[row_slot[row]], gate_cap, up_cap));
  }
}

// The activation and its NVFP4 quantization in one pass over a routed row:
// the activation values (rounded to BF16, as the quantizer reads them) stay
// in shared memory between the row maximum and the blocks. One block per row.
__global__ void __launch_bounds__(kThreads) swiglu_quantize_nvfp4_kernel(const uint16_t* __restrict__ gate_up,
                                                                         int64_t gate_up_stride, int inter,
                                                                         const float* __restrict__ slot_w,
                                                                         const int32_t* __restrict__ row_slot,
                                                                         float gate_cap, float up_cap,
                                                                         uint8_t* __restrict__ codes,
                                                                         uint8_t* __restrict__ scales,
                                                                         int64_t scale_stride, float* __restrict__ gs) {
  dgpp_pdl_wait();
  extern __shared__ float s_act[];
  __shared__ float slots[8];
  const int row = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
  const uint16_t* src = gate_up + static_cast<int64_t>(row) * gate_up_stride;
  const float w = slot_w[row_slot[row]];
  float amax = 0.0f;
  for (int i = tid; i < inter; i += kThreads) {
    const uint32_t gu = *reinterpret_cast<const uint32_t*>(src + 2 * i);
    const float v = swiglu_value(bf16_bits_to_float(static_cast<uint16_t>(gu & 0xFFFFu)),
                                 bf16_bits_to_float(static_cast<uint16_t>(gu >> 16)), w, gate_cap, up_cap);
    s_act[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  amax = warp_max(amax);
  if ((tid & 31) == 0) slots[tid >> 5] = amax;
  __syncthreads();
  amax = 0.0f;
  for (int j = 0; j < kThreads / 32; ++j) amax = fmaxf(amax, slots[j]);
  const Fp4RowScales row_scales = fp4_row_scales(amax);
  if (tid == 0) gs[row] = row_scales.outer;
  const int groups = inter / 16;
  uint8_t* cdst = codes + static_cast<int64_t>(row) * (inter / 2);
  uint8_t* sdst = scales + static_cast<int64_t>(row) * scale_stride;
  for (int g = tid; g < groups; g += kThreads) {
    float v[16], values[16];
    uint8_t bytes[8], sb;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = s_act[g * 16 + i];
    fp4_block_full(v, row_scales, nullptr, values, &sb);
    fp4_pack(values, bytes);
    *reinterpret_cast<uint64_t*>(cdst + g * 8) = *reinterpret_cast<const uint64_t*>(bytes);
    sdst[g] = sb;
  }
}

// out[t] = bf16(sum over the token's slots, in ascending expert id, of
// bf16(down[row] * slot_scale[slot])): every expert's output is rounded at
// its row scale before the sum, as the released recipe stores it.
constexpr int kAccumMaxTopK = 16;
__global__ void __launch_bounds__(kThreads) accum_rounded_kernel(uint16_t* __restrict__ out,
                                                                 const float* __restrict__ down, int64_t down_stride,
                                                                 const int32_t* __restrict__ slot_row,
                                                                 const int32_t* __restrict__ slot_ids,
                                                                 const float* __restrict__ slot_scale, int tokens,
                                                                 int K, int hidden,
                                                                 const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(tokens) * hidden) return;
  const int t = static_cast<int>(i / hidden);
  const int h = static_cast<int>(i - static_cast<int64_t>(t) * hidden);
  // A padding row is in no expert's row list (launch_moe_segment): no
  // launch computed its gathered row.
  if (positions != nullptr && positions[t] < 0) {
    out[i] = 0;
    return;
  }
  int order[kAccumMaxTopK];
  for (int j = 0; j < K; ++j) order[j] = j;
  for (int j = 1; j < K; ++j) {
    const int cur = order[j];
    const int key = slot_ids[t * K + cur];
    int p = j - 1;
    while (p >= 0 && slot_ids[t * K + order[p]] > key) {
      order[p + 1] = order[p];
      --p;
    }
    order[p + 1] = cur;
  }
  float acc = 0.f;
  for (int j = 0; j < K; ++j) {
    const int s = t * K + order[j];
    acc = __fadd_rn(acc, round_bf16(__fmul_rn(down[static_cast<int64_t>(slot_row[s]) * down_stride + h], slot_scale[s])));
  }
  out[i] = float_to_bf16_bits(acc);
}

// accum_rounded_kernel at a top_k of K known to the compiler. A thread loads
// its token's ids, gathered rows and scales and then its K expert values
// before any arithmetic, and sorts the K (id, rounded value) pairs in
// registers. A token's ids are distinct (a top-k), so ascending id is one
// order and the sum behind it is accum_rounded_kernel's chain.
template <int K>
__global__ void __launch_bounds__(kThreads) accum_rounded_k_kernel(uint16_t* __restrict__ out,
                                                                   const float* __restrict__ down, int64_t down_stride,
                                                                   const int32_t* __restrict__ slot_row,
                                                                   const int32_t* __restrict__ slot_ids,
                                                                   const float* __restrict__ slot_scale, int tokens,
                                                                   int hidden, const int64_t* __restrict__ positions) {
  dgpp_pdl_wait();
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(tokens) * hidden) return;
  const int t = static_cast<int>(i / hidden);
  const int h = static_cast<int>(i - static_cast<int64_t>(t) * hidden);
  if (positions != nullptr && positions[t] < 0) {
    out[i] = 0;
    return;
  }
  int id[K], sr[K];
  float sc[K], pv[K];
#pragma unroll
  for (int j = 0; j < K; ++j) {
    id[j] = slot_ids[t * K + j];
    sr[j] = slot_row[t * K + j];
    sc[j] = slot_scale[t * K + j];
  }
#pragma unroll
  for (int j = 0; j < K; ++j) pv[j] = down[static_cast<int64_t>(sr[j]) * down_stride + h];
#pragma unroll
  for (int j = 0; j < K; ++j) pv[j] = round_bf16(__fmul_rn(pv[j], sc[j]));
  // K rounds of neighbour exchanges sort K pairs.
#pragma unroll
  for (int round = 0; round < K; ++round) {
#pragma unroll
    for (int j = round & 1; j + 1 < K; j += 2) {
      const bool sw = id[j] > id[j + 1];
      const int ia = sw ? id[j + 1] : id[j], ib = sw ? id[j] : id[j + 1];
      const float pa = sw ? pv[j + 1] : pv[j], pb = sw ? pv[j] : pv[j + 1];
      id[j] = ia;
      id[j + 1] = ib;
      pv[j] = pa;
      pv[j + 1] = pb;
    }
  }
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < K; ++j) acc = __fadd_rn(acc, pv[j]);
  out[i] = float_to_bf16_bits(acc);
}

// A 32-value MXFP8 block per warp, a lane per value, grid-strided over (row,
// block): mx8_block with the block's 64 bytes arriving in one warp
// instruction and its 32 E4M3 roundings side by side. Every lane reads its
// value before it writes it, so out may alias x.
//
// With kSwiglu the values are the activations of swiglu_kernel at a row
// scale of 1, computed in place of the read: swiglu_kernel then this kernel
// without the activation buffer between them. `act` (nullable) still
// receives the activation.
template <bool kSwiglu>
__global__ void __launch_bounds__(kThreads) requantize_mxfp8_kernel(const uint16_t* __restrict__ x, int64_t x_stride,
                                                                    int rows, int k, uint16_t* __restrict__ out,
                                                                    int64_t out_stride,
                                                                    const float* __restrict__ gate_up,
                                                                    int64_t gate_up_stride,
                                                                    const float* __restrict__ slot_w,
                                                                    const int32_t* __restrict__ row_slot,
                                                                    float gate_cap, float up_cap,
                                                                    uint16_t* __restrict__ act, int64_t act_stride) {
  dgpp_pdl_wait();
  const int groups = k / 32;
  const int64_t total = static_cast<int64_t>(rows) * groups;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * (kThreads / 32);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * (kThreads / 32) + threadIdx.x / 32; idx < total; idx += stride) {
    const int row = static_cast<int>(idx / groups);
    const int g = static_cast<int>(idx - static_cast<int64_t>(row) * groups);
    float v;
    if constexpr (kSwiglu) {
      const float2 gu = reinterpret_cast<const float2*>(gate_up + static_cast<int64_t>(row) * gate_up_stride)[g * 32 + lane];
      const float gate = round_bf16(gu.x), up = round_bf16(gu.y);
      const float sig = 1.0f / (1.0f + expf(-gate));
      const uint16_t bits =
          float_to_bf16_bits(((softcap(gate, gate_cap) * sig) * softcap(up, up_cap)) * slot_w[row_slot[row]]);
      if (act != nullptr) act[static_cast<int64_t>(row) * act_stride + g * 32 + lane] = bits;
      v = bf16_bits_to_float(bits);
    } else {
      v = bf16_bits_to_float(x[static_cast<int64_t>(row) * x_stride + g * 32 + lane]);
    }
    float inverse;
    const float scale = mx8_scale(mx8_warp_amax(q_abs(v)), &inverse);
    const float c = q_min(q_max(q_mul(v, inverse), -448.0f), 448.0f);
    out[static_cast<int64_t>(row) * out_stride + g * 32 + lane] =
        float_to_bf16_bits(q_mul(fp8_e4m3_bits_to_float(float_to_fp8_e4m3_bits(c)), scale));
  }
}

__global__ void __launch_bounds__(kThreads) logits_softcap_kernel(float* __restrict__ logits, int64_t count,
                                                                  float cap) {
  dgpp_pdl_wait();
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; i < count; i += stride) {
    const float v = logits[i];
    if (isfinite(v)) logits[i] = cap * tanhf(v / cap);
  }
}

// (1 + w) * last - w * earlier with one rounding: exactly `last` at w = 0 and
// exactly `earlier` at w = -1.
DGPP_HD inline float guided_value(float w, float last, float earlier) {
#ifdef __CUDA_ARCH__
  return fmaf(1.0f + w, last, -q_mul(w, earlier));
#else
  return std::fmaf(1.0f + w, last, -q_mul(w, earlier));
#endif
}

// One block per row, at its request's strength.
__global__ void __launch_bounds__(kThreads) logits_guide_kernel(float* __restrict__ logits,
                                                                const float* __restrict__ reference, int64_t vocab,
                                                                const int32_t* __restrict__ row_request,
                                                                const float* __restrict__ request_strength,
                                                                int requests) {
  dgpp_pdl_wait();
  float* z = logits + static_cast<int64_t>(blockIdx.x) * vocab;
  const float* r = reference + static_cast<int64_t>(blockIdx.x) * vocab;
  const int request = row_request ? row_request[blockIdx.x] : 0;
  const float w = request >= 0 && request < requests ? request_strength[request] : 0.0f;
  if (w == 0.0f) return;
  for (int64_t i = threadIdx.x; i < vocab; i += kThreads) {
    const float v = z[i], e = r[i];
    if (isfinite(v) && isfinite(e)) z[i] = guided_value(w, v, e);
  }
}

int flat_blocks(int64_t total) {
  int64_t blocks = (total + kThreads - 1) / kThreads;
  if (blocks > 65535) blocks = 65535;
  return static_cast<int>(blocks < 1 ? 1 : blocks);
}
// The grid of a kernel that gives every item a warp.
int warp_blocks(int64_t warps) { return flat_blocks(warps * 32); }

}  // namespace

namespace {
MixDev mix_dev(const Ink2MixArgs& args) {
  if (args.n_stack < 0 || args.n_stack > kInk2MaxSources) throw std::invalid_argument("ink2_mix: source count");
  if (args.n_queries < 1 || args.n_queries > kInk2MaxQueries) throw std::invalid_argument("ink2_mix: query count");
  if (args.hidden <= 0 || !args.last || !args.queries) throw std::invalid_argument("ink2_mix: null buffer");
  MixDev d{};
  for (int n = 0; n < args.n_stack; ++n) {
    if (!args.stack[n]) throw std::invalid_argument("ink2_mix: null source");
    d.stack[n] = args.stack[n];
  }
  const bool normed = args.norm_w[0] != nullptr;
  for (int q = 0; q < args.n_queries; ++q) {
    if ((args.norm_w[q] != nullptr) != normed) throw std::invalid_argument("ink2_mix: norm weights are all or none");
    if (normed ? args.out_bf16[q] == nullptr : args.out_f32[q] == nullptr)
      throw std::invalid_argument("ink2_mix: null output");
    d.norm_w[q] = args.norm_w[q];
    d.out_bf16[q] = args.out_bf16[q];
    d.out_f32[q] = args.out_f32[q];
  }
  d.last = args.last;
  d.addend = args.addend;
  d.queries = args.queries;
  d.norm_eps = args.norm_eps;
  d.n_stack = args.n_stack;
  d.hidden = args.hidden;
  return d;
}

void launch_mix_unstaged(const MixDev& d, int rows, int n_queries, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(n_queries));
  mix_kernel<<<grid, kThreads, static_cast<size_t>(d.hidden) * 4, stream>>>(d);
  DGPP_CUDA_OK(cudaGetLastError());
}

// The operands the staged form takes: a decode pass's rows, a width of whole
// 16-byte chunks inside the shared memory the kernel is opted in for, and
// 16-byte aligned operands.
bool mix_staged_operands(const Ink2MixArgs& args) {
  if (!args.decode || args.hidden % 8 != 0 || args.hidden > kPer * kThreads) return false;
  bool ok = gemv::aligned16(args.last) && gemv::aligned16(args.queries) &&
            (args.addend == nullptr || gemv::aligned16(args.addend));
  for (int n = 0; n < args.n_stack; ++n) ok = ok && gemv::aligned16(args.stack[n]);
  for (int q = 0; q < args.n_queries; ++q) ok = ok && (args.norm_w[q] == nullptr || gemv::aligned16(args.norm_w[q]));
  return ok;
}

// A staged block's shared memory leaves no room for a second one on its SM,
// so the device's SMs are the blocks of one wave.
int mix_wave_blocks() {
  static const int sms = [] {
    int dev = 0, n = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n;
  }();
  return sms;
}

// The rows a mix on its own takes staged: every count up to kInk2StagedRows,
// and from there to kInk2StagedWideRows while the launch's blocks are one
// wave. Cold at five sources and the model's width, us a launch staged
// against unstaged: one query 12.3 against 18.4 at 24 rows and 14.3 against
// 18.4 at 32, four queries 10.2 against 12.2 at 9 rows (36 blocks), 14.3
// against 13.6 at 16 (64 blocks) and 20.7 against 14.3 at 32.
bool mix_staged_shape(const Ink2MixArgs& args) {
  if (!mix_staged_operands(args)) return false;
  return args.rows <= kInk2StagedRows ||
         (args.rows <= kInk2StagedWideRows && args.rows * args.n_queries <= mix_wave_blocks());
}

// The rows two mixes take staged in one launch: every count up to
// kInk2StagedRows, and from there to kInk2StagedWideRows while they hold
// kInk2StagedPairQueries queries between them. The launch runs in waves there
// and is still the faster one: a query and four in one launch against the
// query staged and the four unstaged, cold, 16.4 us against 25.9 at 16 rows,
// 23.0 against 26.6 at 24 and 28.4 against 28.6 at 32.
bool mix_staged_pair_shape(const Ink2MixArgs& first, const Ink2MixArgs& second) {
  if (first.rows != second.rows || first.hidden != second.hidden || !mix_staged_operands(first) ||
      !mix_staged_operands(second))
    return false;
  return first.rows <= kInk2StagedRows ||
         (first.rows <= kInk2StagedWideRows && first.n_queries + second.n_queries <= kInk2StagedPairQueries);
}

// The staged kernel's shared memory is past the default dynamic bound: the
// opt-in, once a process. False when the device refuses it.
bool mix_staged_opt_in() {
  static const bool ok = [] {
    const int bytes = static_cast<int>(mix_staged_smem(kPer * kThreads));
    if (cudaFuncSetAttribute(mix_staged_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  }();
  return ok;
}
}  // namespace

void ink2_mix(const Ink2MixArgs& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  const MixDev d = mix_dev(args);
  if (!mix_staged_shape(args) || !mix_staged_opt_in()) return launch_mix_unstaged(d, args.rows, args.n_queries, stream);
  const dim3 grid(static_cast<unsigned>(args.rows), static_cast<unsigned>(args.n_queries));
  mix_staged_kernel<<<grid, kThreads, mix_staged_smem(args.hidden), stream>>>(d, d, args.n_queries);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_mix_ref(const Ink2MixArgs& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  launch_mix_unstaged(mix_dev(args), args.rows, args.n_queries, stream);
}

void ink2_mix_pair(const Ink2MixArgs& first, const Ink2MixArgs& second, cudaStream_t stream) {
  if (first.rows <= 0 || !mix_staged_pair_shape(first, second) || !mix_staged_opt_in()) {
    ink2_mix(first, stream);
    ink2_mix(second, stream);
    return;
  }
  const MixDev a = mix_dev(first), b = mix_dev(second);
  const dim3 grid(static_cast<unsigned>(first.rows), static_cast<unsigned>(first.n_queries + second.n_queries));
  mix_staged_kernel<<<grid, kThreads, mix_staged_smem(first.hidden), stream>>>(a, b, first.n_queries);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
BlendDev blend_dev(const Ink2BlendGroup& g, bool with_out, const char* who) {
  if (g.streams < 1 || g.streams > kInk2MaxQueries || g.hidden <= 0)
    throw std::invalid_argument(std::string(who) + ": stream count or width");
  BlendDev d{};
  for (int s = 0; s < g.streams; ++s) {
    if (!g.dest[s] || !g.message[s] || (with_out && (!g.norm_w[s] || !g.out[s])))
      throw std::invalid_argument(std::string(who) + ": null buffer");
    d.dest[s] = g.dest[s];
    d.message[s] = g.message[s];
    d.norm_w[s] = g.norm_w[s];
    d.out[s] = g.out[s];
  }
  d.rows = g.rows;
  d.hidden = g.hidden;
  return d;
}
}  // namespace

void ink2_pair_norm_group_ref(const Ink2BlendGroup& g, uint16_t* pair, cudaStream_t stream) {
  if (g.rows <= 0) return;
  if (!pair) throw std::invalid_argument("ink2_pair_norm: null buffer");
  const BlendDev d = blend_dev(g, false, "ink2_pair_norm");
  const dim3 grid(static_cast<unsigned>(g.rows), static_cast<unsigned>(g.streams));
  pair_norm_ref_kernel<<<grid, kThreads, 0, stream>>>(d, pair);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_blend_norm_group_ref(const Ink2BlendGroup& g, const float* gain_forget, float norm_eps, cudaStream_t stream) {
  if (g.rows <= 0) return;
  if (!gain_forget) throw std::invalid_argument("ink2_blend_norm: null buffer");
  const BlendDev d = blend_dev(g, true, "ink2_blend_norm");
  const dim3 grid(static_cast<unsigned>(g.rows), static_cast<unsigned>(g.streams));
  blend_norm_ref_kernel<<<grid, kThreads, static_cast<size_t>(g.hidden) * 4, stream>>>(d, gain_forget, norm_eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_pair_norm_group(const Ink2BlendGroup& g, uint16_t* pair, cudaStream_t stream) {
  if (g.hidden > kPer * kThreads) return ink2_pair_norm_group_ref(g, pair, stream);
  if (g.rows <= 0) return;
  if (!pair) throw std::invalid_argument("ink2_pair_norm: null buffer");
  const BlendDev d = blend_dev(g, false, "ink2_pair_norm");
  const dim3 grid(static_cast<unsigned>(g.rows), static_cast<unsigned>(g.streams));
  pair_norm_kernel<<<grid, kThreads, 0, stream>>>(d, pair);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_blend_norm_group(const Ink2BlendGroup& g, const float* gain_forget, float norm_eps, cudaStream_t stream) {
  if (g.hidden > kPer * kThreads) return ink2_blend_norm_group_ref(g, gain_forget, norm_eps, stream);
  if (g.rows <= 0) return;
  if (!gain_forget) throw std::invalid_argument("ink2_blend_norm: null buffer");
  const BlendDev d = blend_dev(g, true, "ink2_blend_norm");
  const dim3 grid(static_cast<unsigned>(g.rows), static_cast<unsigned>(g.streams));
  blend_norm_kernel<<<grid, kThreads, 0, stream>>>(d, gain_forget, norm_eps);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
template <int kRows>
void launch_ctrl_down(const DownDev& d, int streams, const RequestDev& rq, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((d.n + gemv::kWarps - 1) / gemv::kWarps), static_cast<unsigned>(streams),
                  static_cast<unsigned>((d.rows + kRows - 1) / kRows));
  ctrl_down_kernel<kRows><<<grid, kThreads, static_cast<size_t>(kRows) * d.k * 2, stream>>>(d, bf12_row_bytes(d.k), rq);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace

bool ink2_ctrl_down(const Ink2CtrlGroup& c, bool request_gains, cudaStream_t stream) {
  const int k = 2 * c.hidden;
  // The BF16 GEMV's own contract (bf16_gemv_accepts at one row), so the call
  // this launch stands in for is the GEMV chain's.
  if (c.rows < 1 || c.rows > kBf12MaxRows || c.streams < 1 || c.streams > kInk2MaxQueries || c.rank < 1 ||
      c.hidden < 1 || (k % 8) != 0 || !gemv::smem_fits(2, k) || !bf12_shape_ok(c.rank, k) || !c.pair || !c.h ||
      !gemv::aligned16(c.pair))
    return false;
  DownDev d{};
  for (int s = 0; s < c.streams; ++s) {
    if (!c.down[s] || !gemv::aligned16(c.down[s])) return false;
    const Bf12Matrix& m = c.down_packed[s];
    const bool has_packed = m.packed != nullptr && m.n == c.rank && m.k == k;
    if (!c.down_bf16 && !has_packed) return false;
    const bool packed = has_packed && !c.down_bf16;
    d.packed[s] = packed ? m.packed : nullptr;
    d.rows_tab[s] = packed ? m.rows : nullptr;
    d.esc[s] = packed ? m.esc : nullptr;
    d.raw[s] = packed ? m.raw : c.down[s];
  }
  d.pair = c.pair;
  d.out = c.h;
  d.n = c.rank;
  d.k = k;
  d.rows = c.rows;
  RequestDev rq{};
  if (request_gains) {
    for (int s = 0; s < c.streams; ++s) {
      if (!c.gain_forget[s]) return false;
      rq.p[s] = reinterpret_cast<const uint8_t*>(c.gain_forget[s]);
      rq.lines[s] = static_cast<int>((static_cast<size_t>(k) * c.rank * 2 + 127) / 128);
    }
    rq.n = c.streams;
  }
  if (c.rows > 1) launch_ctrl_down<2>(d, c.streams, rq, stream);
  else launch_ctrl_down<1>(d, c.streams, rq, stream);
  return true;
}

bool ink2_ctrl_gains(const Ink2CtrlGroup& c, cudaStream_t stream) {
  if (c.rank != kGainRank || c.rows < 1 || c.rows > gemv::kWideRows || c.streams < 1 || c.streams > kInk2MaxQueries ||
      c.hidden < 1 || !c.h || !c.gain_forget_out || !gemv::aligned16(c.h))
    return false;
  GainsDev d{};
  for (int s = 0; s < c.streams; ++s) {
    if (!c.gain_forget[s] || !gemv::aligned16(c.gain_forget[s])) return false;
    d.w[s] = c.gain_forget[s];
  }
  d.h = c.h;
  d.out = c.gain_forget_out;
  d.n = 2 * c.hidden;
  d.rows = c.rows;
  const dim3 grid(static_cast<unsigned>((d.n + kThreads - 1) / kThreads), static_cast<unsigned>(c.streams));
  ctrl_gains_kernel<<<grid, kThreads, 0, stream>>>(d);
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}

// ---- the rank projections of a wide decode pass --------------------------------------
// Past eight rows a stream's rank projection is the BF16 tensor-core launch
// (mma_gemv.cu, two warps a block, eight weight rows a warp): its blocks walk
// the k range a 256-column window at a time and each window waits for its own
// loads, so a [64 x 4608] product is eighteen waits long, once a stream.
// rank_wide_kernel is the same chain for every stream of a group in one
// launch: a lane multiplies the same eight-column vectors of its weight row
// against the same activation words in the same order, into the same m16n8k16
// instructions. A ring of kD windows holds the block's activation rows and
// each warp's weight rows, and a window is requested kLead windows before it
// is multiplied, so the walk does not wait for memory after its first window.
namespace {
namespace rank_wide {
constexpr int kW = 2;                    // warps a block, eight weight rows a warp
constexpr int kBlockThreads = kW * 32;
constexpr int kWinK = 256;               // columns a window
constexpr int kStride = kWinK + 8;       // a staged activation row, elements: rows shift 16 bytes
constexpr int kWarpStage = 8 * kWinK * 2;  // bytes a window of a warp's eight rows
constexpr int kMaxSmem = 99 * 1024;

// kTiles: 1 (up to 16 rows), 2 (up to 32). The ring is as deep as the
// block's shared memory holds, six windows at one tile and four at two.
template <int kTiles> struct Geo {
  static constexpr int kRows = kTiles * 16;
  static constexpr int kABuf = kRows * kStride * 2;  // bytes a window of activation rows
  static constexpr int kStage = kABuf + kW * kWarpStage;
  static constexpr int kDRaw = kMaxSmem / kStage;
  static constexpr int kD = kDRaw > 8 ? 8 : kDRaw;
  // The slot a thread refills holds the window multiplied two windows ago,
  // which every thread left before the last barrier.
  static constexpr int kLead = kD - 2;
  static constexpr int kSmem = kD * kStage;
  static_assert(kD >= 3, "the ring holds a window in flight");
};

// A 16-byte asynchronous copy into shared memory, or 16 zero bytes with
// nothing read when `in` is false.
__device__ __forceinline__ void copy16(void* dst, const void* src, bool in) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  const int bytes = in ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int kPending>
__device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory"); }
__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct Dev {
  const uint16_t* act[kInk2MaxQueries];
  const uint16_t* weight[kInk2MaxQueries];
  uint16_t* out[kInk2MaxQueries];
  int n;
  int k;
};

template <int kTiles>
__global__ void __launch_bounds__(kBlockThreads, 1) rank_wide_kernel(Dev g, size_t act_stride, int m) {
  dgpp_pdl_wait();
  using G = Geo<kTiles>;
  const int n = g.n, k = g.k;
  const int blocks_per = (n + kW * 8 - 1) / (kW * 8);
  const int s = static_cast<int>(blockIdx.x) / blocks_per, bx = static_cast<int>(blockIdx.x) % blocks_per;
  const uint16_t* __restrict__ act = g.act[s];
  const uint8_t* __restrict__ w8 = reinterpret_cast<const uint8_t*>(g.weight[s]);
  uint16_t* __restrict__ out = g.out[s];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int r = lane / 4, t = lane % 4;
  const int n0 = (bx * kW + warp) * 8;  // this warp's first weight row
  constexpr int kUnits = kWinK / 8;     // 16-byte units a staged row
  extern __shared__ __align__(16) uint16_t smem[];
  const auto sA = [&](int win) { return smem + static_cast<size_t>(win % G::kD) * (G::kABuf / 2); };
  const auto ring = [&](int win) {
    return reinterpret_cast<uint8_t*>(smem) + static_cast<size_t>(G::kD) * G::kABuf +
           (static_cast<size_t>(warp) * G::kD + static_cast<size_t>(win % G::kD)) * kWarpStage;
  };
  const int rows_live = m < G::kRows ? m : G::kRows;
  const int nwin = k / kWinK;
  const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
  // Rows past m never change: zeroed once in every slot.
  for (int i = rows_live * kUnits + static_cast<int>(threadIdx.x); i < G::kRows * kUnits; i += kBlockThreads) {
    const int srow = i / kUnits, u = i - srow * kUnits;
#pragma unroll
    for (int d = 0; d < G::kD; ++d) *reinterpret_cast<uint4*>(sA(d) + static_cast<size_t>(srow) * kStride + u * 8) = zero;
  }
  // Window `win` as one group of copies: the block's activation rows and the
  // warp's eight weight rows, a row's 512 bytes an instruction, four whole
  // lines. An odd row's 16-byte units are swapped in pairs, so the four lanes
  // of a row and of the row beside it read different banks.
  const auto issue = [&](int win) {
    if (win < nwin) {
      const int base = win * kWinK;
      uint16_t* a = sA(win);
      for (int i = threadIdx.x; i < rows_live * kUnits; i += kBlockThreads) {
        const int srow = i / kUnits, u = i - srow * kUnits;
        copy16(a + static_cast<size_t>(srow) * kStride + u * 8, act + static_cast<size_t>(srow) * act_stride + base + u * 8,
               true);
      }
      uint8_t* dst = ring(win);
#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const bool in = n0 + rb < n;
        const uint8_t* src = w8 + (in ? (static_cast<size_t>(n0 + rb) * k + base) * 2 + lane * 16 : 0);
        copy16(dst + static_cast<size_t>(rb) * (kWinK * 2) + static_cast<size_t>(lane ^ (rb & 1)) * 16, src, in);
      }
    }
    commit();
  };
  float c[kTiles][4];
#pragma unroll
  for (int tt = 0; tt < kTiles; ++tt)
#pragma unroll
    for (int i = 0; i < 4; ++i) c[tt][i] = 0.f;
#pragma unroll
  for (int d = 0; d < G::kLead; ++d) issue(d);
  for (int win = 0; win < nwin; ++win) {
    issue(win + G::kLead);
    wait<G::kLead>();
    __syncthreads();  // this window's copies are every thread's, and the slot refilled above is read by none
    const uint16_t* sAc = sA(win);
    const uint8_t* wb = ring(win) + static_cast<size_t>(r) * (kWinK * 2);
#pragma unroll
    for (int g64 = 0; g64 < 4; ++g64) {
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        // The lane's 16-byte unit of the window: columns 64 g64 + 16 t + 8 v and the seven after.
        const int u = 8 * g64 + 2 * t + v;
        const uint4 wv = *reinterpret_cast<const uint4*>(wb + static_cast<size_t>(u ^ (r & 1)) * 16);
#pragma unroll
        for (int tt = 0; tt < kTiles; ++tt) {
          const uint16_t* row0 = sAc + static_cast<size_t>(tt * 16 + r) * kStride;
          const uint16_t* row8 = row0 + static_cast<size_t>(8) * kStride;
          const uint4 a0 = *reinterpret_cast<const uint4*>(row0 + u * 8);
          const uint4 a8 = *reinterpret_cast<const uint4*>(row8 + u * 8);
          mma(c[tt], a0.x, a8.x, a0.y, a8.y, wv.x, wv.y);
          mma(c[tt], a0.z, a8.z, a0.w, a8.w, wv.z, wv.w);
        }
      }
    }
  }
  // The C fragment: rows r and r + 8 of a tile at weight rows n0 + 2 t and the next.
  const int col0 = n0 + 2 * t;
#pragma unroll
  for (int tt = 0; tt < kTiles; ++tt) {
    const int mrow = tt * 16 + r;
    if (mrow < m) {
      if (col0 < n) out[static_cast<size_t>(mrow) * n + col0] = float_to_bf16_bits(c[tt][0]);
      if (col0 + 1 < n) out[static_cast<size_t>(mrow) * n + col0 + 1] = float_to_bf16_bits(c[tt][1]);
    }
    if (mrow + 8 < m) {
      if (col0 < n) out[static_cast<size_t>(mrow + 8) * n + col0] = float_to_bf16_bits(c[tt][2]);
      if (col0 + 1 < n) out[static_cast<size_t>(mrow + 8) * n + col0 + 1] = float_to_bf16_bits(c[tt][3]);
    }
  }
}

// The ring is past the default dynamic bound: the opt-in, once a process and
// a tile form. False when the device refuses it.
template <int kTiles>
bool launch(const Dev& d, int streams, size_t act_stride, int rows, cudaStream_t stream) {
  static const bool ok = [] {
    if (cudaFuncSetAttribute(rank_wide_kernel<kTiles>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem) == cudaSuccess)
      return true;
    (void)cudaGetLastError();
    return false;
  }();
  if (!ok) return false;
  const int blocks_per = (d.n + kW * 8 - 1) / (kW * 8);
  rank_wide_kernel<kTiles><<<static_cast<unsigned>(blocks_per * streams), kBlockThreads, Geo<kTiles>::kSmem, stream>>>(
      d, act_stride, rows);
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}
}  // namespace rank_wide
}  // namespace

bool ink2_rank_wide(const Ink2RankGroup& g, size_t act_stride, int rows, cudaStream_t stream) {
  if (rows < 1 || rows > 32 || g.streams < 1 || g.streams > kInk2MaxQueries || g.n < 1 || g.k < rank_wide::kWinK ||
      (g.k % rank_wide::kWinK) != 0 || ((act_stride * 2) % 16) != 0 || act_stride < static_cast<size_t>(g.k))
    return false;
  rank_wide::Dev d{};
  for (int s = 0; s < g.streams; ++s) {
    if (!g.act[s] || !g.weight[s] || !g.out[s] || !gemv::aligned16(g.act[s]) || !gemv::aligned16(g.weight[s])) return false;
    d.act[s] = g.act[s];
    d.weight[s] = g.weight[s];
    d.out[s] = g.out[s];
  }
  d.n = g.n;
  d.k = g.k;
  return rows <= 16 ? rank_wide::launch<1>(d, g.streams, act_stride, rows, stream)
                    : rank_wide::launch<2>(d, g.streams, act_stride, rows, stream);
}

void ink2_pair_norm(const float* dest, const float* message, uint16_t* pair, int rows, int hidden,
                    cudaStream_t stream) {
  Ink2BlendGroup g;
  g.dest[0] = dest;
  g.message[0] = message;
  g.streams = 1;
  g.rows = rows;
  g.hidden = hidden;
  ink2_pair_norm_group(g, pair, stream);
}

void ink2_blend_norm(const float* dest, const float* message, const float* gain_forget, const uint16_t* norm_w,
                     uint16_t* out, int rows, int hidden, float norm_eps, cudaStream_t stream) {
  Ink2BlendGroup g;
  g.dest[0] = dest;
  g.message[0] = message;
  g.norm_w[0] = norm_w;
  g.out[0] = out;
  g.streams = 1;
  g.rows = rows;
  g.hidden = hidden;
  ink2_blend_norm_group(g, gain_forget, norm_eps, stream);
}

void ink2_conv(const Ink2ConvArgs& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  if (!args.x || !args.taps || !args.ring || !args.req_ids || !args.pos || !args.out)
    throw std::invalid_argument("ink2_conv: null buffer");
  if (args.channels <= 0 || args.x_stride < args.channels || args.out_stride < args.channels)
    throw std::invalid_argument("ink2_conv: channel geometry");
  if (args.dyn != nullptr && (args.dyn_heads <= 0 || args.channels % args.dyn_heads != 0))
    throw std::invalid_argument("ink2_conv: dynamic taps need a head count that divides the channels");
  if (args.residual != nullptr && args.addend == nullptr)
    throw std::invalid_argument("ink2_conv: a residual needs an addend");
  if (!(args.scale > 0.0f)) throw std::invalid_argument("ink2_conv: scale");
  ConvDev d{args.x, args.x_stride, args.x_offset, args.taps, args.dyn, args.dyn_stride, args.dyn_offset,
            args.dyn_heads, args.scale, args.ring, args.ring_request_stride, args.ring_slot_stride,
            args.ring_offset, args.req_ids, args.pos, args.rows, args.channels, args.store_inline, args.out,
            args.out_stride, args.out_offset, args.addend, args.residual};
  conv_kernel<<<flat_blocks(static_cast<int64_t>(args.rows) * args.channels), kThreads, 0, stream>>>(d);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_ring_store(const uint16_t* x, int64_t x_stride, int64_t x_offset, uint16_t* ring,
                     int64_t ring_request_stride, int64_t ring_slot_stride, int64_t ring_offset,
                     const int32_t* req_ids, const int64_t* pos, int rows, int channels, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!x || !ring || !req_ids || !pos || channels <= 0) throw std::invalid_argument("ink2_ring_store: null buffer");
  // Past kInk2RingStoreRowsFrom rows the launch that decides once a row. Up
  // to there the element launch is as fast or faster (64 rows of 2,304
  // channels: 8.1 us against 10.2, cold).
  if (rows > kInk2RingStoreRowsFrom) {
    ring_store_rows_kernel<<<static_cast<unsigned>((rows + kRingStoreRows - 1) / kRingStoreRows), kThreads, 0, stream>>>(
        x, x_stride, x_offset, ring, ring_request_stride, ring_slot_stride, ring_offset, req_ids, pos, rows, channels);
    DGPP_CUDA_OK(cudaGetLastError());
    return;
  }
  ink2_ring_store_ref(x, x_stride, x_offset, ring, ring_request_stride, ring_slot_stride, ring_offset, req_ids, pos, rows,
                      channels, stream);
}

void ink2_ring_store_ref(const uint16_t* x, int64_t x_stride, int64_t x_offset, uint16_t* ring,
                         int64_t ring_request_stride, int64_t ring_slot_stride, int64_t ring_offset,
                         const int32_t* req_ids, const int64_t* pos, int rows, int channels, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!x || !ring || !req_ids || !pos || channels <= 0) throw std::invalid_argument("ink2_ring_store: null buffer");
  ring_store_kernel<<<flat_blocks(static_cast<int64_t>(rows) * channels), kThreads, 0, stream>>>(
      x, x_stride, x_offset, ring, ring_request_stride, ring_slot_stride, ring_offset, req_ids, pos, rows, channels);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_ring_snapshot(const uint16_t* ring_request, int64_t slot_stride, int64_t position, uint8_t* snapshot,
                        cudaStream_t stream) {
  if (!ring_request || !snapshot || slot_stride <= 0 || position < 0)
    throw std::invalid_argument("ink2_ring_snapshot: arguments");
  ring_snapshot_kernel<<<flat_blocks(3 * slot_stride), kThreads, 0, stream>>>(ring_request, slot_stride, position,
                                                                           snapshot);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_ring_restore(const uint8_t* snapshot, int64_t slot_stride, uint16_t* ring_request, cudaStream_t stream) {
  if (!ring_request || !snapshot || slot_stride <= 0) throw std::invalid_argument("ink2_ring_restore: arguments");
  ring_restore_kernel<<<flat_blocks(3 * slot_stride), kThreads, 0, stream>>>(snapshot, slot_stride, ring_request);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_slot_rows(const int32_t* slot_row, int slots, int32_t* row_slot, cudaStream_t stream) {
  if (slots <= 0) return;
  if (!slot_row || !row_slot) throw std::invalid_argument("ink2_slot_rows: null buffer");
  slot_rows_kernel<<<(slots + kThreads - 1) / kThreads, kThreads, 0, stream>>>(slot_row, slots, row_slot);
  DGPP_CUDA_OK(cudaGetLastError());
}

bool ink2_route_tables_shape(int tokens, int top_k, int n_experts) {
  return tokens > 0 && tokens <= kRouteMaxTokens && top_k >= 1 && top_k <= kAccumMaxTopK && n_experts >= 1 &&
         n_experts <= kRouteMaxExperts;
}

void ink2_route_tables(const int32_t* ids, int tokens, int top_k, int n_experts, const int64_t* positions,
                       int32_t* rows, int32_t* slot_row, int32_t* row_slot, MoeSegment* segs, MoeSegment* compact,
                       int capacity, cudaStream_t stream) {
  if (tokens <= 0) return;
  if (!ink2_route_tables_shape(tokens, top_k, n_experts))
    throw std::invalid_argument("ink2_route_tables: tokens, top_k or n_experts outside the one-block form");
  if (!ids || !rows || !slot_row || !row_slot || !segs) throw std::invalid_argument("ink2_route_tables: null buffer");
  if (compact != nullptr && (capacity <= 0 || capacity > n_experts))
    throw std::invalid_argument("ink2_route_tables: compact capacity");
  route_tables_kernel<<<1, kThreads, 0, stream>>>(ids, tokens, top_k, n_experts, positions, rows, slot_row, row_slot,
                                                  segs, compact, capacity);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_swiglu(const float* gate_up, int64_t gate_up_stride, int rows, int inter, const float* row_scale,
                 const int32_t* row_token, const float* slot_w, const int32_t* row_slot, float gate_cap,
                 float up_cap, uint16_t* act, int64_t act_stride, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!gate_up || !slot_w || !row_slot || !act) throw std::invalid_argument("ink2_swiglu: null buffer");
  if (inter <= 0 || gate_up_stride < 2 * static_cast<int64_t>(inter) || act_stride < inter)
    throw std::invalid_argument("ink2_swiglu: geometry");
  if (gate_cap < 0.0f || up_cap < 0.0f) throw std::invalid_argument("ink2_swiglu: softcaps");
  swiglu_kernel<<<flat_blocks(static_cast<int64_t>(rows) * inter), kThreads, 0, stream>>>(
      gate_up, gate_up_stride, rows, inter, row_scale, row_token, slot_w, row_slot, gate_cap, up_cap, act,
      act_stride);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_quantize_nvfp4(const uint16_t* x, int64_t x_stride, int rows, int k, uint16_t* inner,
                         int64_t inner_stride, float* outer, const int32_t* scale_index, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!x || !inner || !outer) throw std::invalid_argument("ink2_quantize_nvfp4: null buffer");
  if (k <= 0 || k % 16 != 0 || x_stride < k || inner_stride < k)
    throw std::invalid_argument("ink2_quantize_nvfp4: k must be a positive multiple of 16 within the strides");
  if (quantize_vec_shape(x, x_stride, k, inner, inner_stride))
    quantize_nvfp4_vec_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(x, x_stride, k, inner,
                                                                                  inner_stride, outer, scale_index);
  else
    quantize_nvfp4_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(x, x_stride, k, inner, inner_stride,
                                                                              outer, scale_index);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_requantize_mxfp8(const uint16_t* x, int64_t x_stride, int rows, int k, uint16_t* out, int64_t out_stride,
                           cudaStream_t stream) {
  if (rows <= 0) return;
  if (!x || !out) throw std::invalid_argument("ink2_requantize_mxfp8: null buffer");
  if (k <= 0 || k % 32 != 0 || x_stride < k || out_stride < k)
    throw std::invalid_argument("ink2_requantize_mxfp8: k must be a positive multiple of 32 within the strides");
  requantize_mxfp8_kernel<false><<<warp_blocks(static_cast<int64_t>(rows) * (k / 32)), kThreads, 0, stream>>>(
      x, x_stride, rows, k, out, out_stride, nullptr, 0, nullptr, nullptr, 0.0f, 0.0f, nullptr, 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_swiglu_requantize_mxfp8(const float* gate_up, int64_t gate_up_stride, int rows, int inter,
                                  const float* slot_w, const int32_t* row_slot, float gate_cap, float up_cap,
                                  uint16_t* act, int64_t act_stride, uint16_t* out, int64_t out_stride,
                                  cudaStream_t stream) {
  if (rows <= 0) return;
  if (!gate_up || !slot_w || !row_slot || !out) throw std::invalid_argument("ink2_swiglu_requantize_mxfp8: null buffer");
  if (inter <= 0 || inter % 32 != 0 || gate_up_stride < 2 * static_cast<int64_t>(inter) || out_stride < inter ||
      (act != nullptr && act_stride < inter))
    throw std::invalid_argument("ink2_swiglu_requantize_mxfp8: the expert width must be a multiple of 32 within the strides");
  if (reinterpret_cast<uintptr_t>(gate_up) % 8 != 0 || gate_up_stride % 2 != 0)
    throw std::invalid_argument("ink2_swiglu_requantize_mxfp8: gate / up pairs must be 8-byte aligned");
  if (gate_cap < 0.0f || up_cap < 0.0f) throw std::invalid_argument("ink2_swiglu_requantize_mxfp8: softcaps");
  requantize_mxfp8_kernel<true><<<warp_blocks(static_cast<int64_t>(rows) * (inter / 32)), kThreads, 0, stream>>>(
      nullptr, 0, rows, inter, out, out_stride, gate_up, gate_up_stride, slot_w, row_slot, gate_cap, up_cap, act,
      act_stride);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_logits_softcap(float* logits, int64_t count, float cap, cudaStream_t stream) {
  if (count <= 0) return;
  if (!logits) throw std::invalid_argument("ink2_logits_softcap: null buffer");
  if (!(cap > 0.0f)) throw std::invalid_argument("ink2_logits_softcap: cap must be positive");
  logits_softcap_kernel<<<flat_blocks(count), kThreads, 0, stream>>>(logits, count, cap);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_logits_guide(float* logits, const float* reference, int rows, int64_t vocab, const int32_t* row_request,
                       const float* request_strength, int requests, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!logits || !reference || !request_strength || vocab <= 0 || requests <= 0)
    throw std::invalid_argument("ink2_logits_guide: null buffer");
  logits_guide_kernel<<<rows, kThreads, 0, stream>>>(logits, reference, vocab, row_request, request_strength, requests);
  DGPP_CUDA_OK(cudaGetLastError());
}

float ink2_guided_value_host(float strength, float last, float earlier) { return guided_value(strength, last, earlier); }

void ink2_quantize_nvfp4_host(const uint16_t* x, int k, uint16_t* inner, float* outer) {
  if (k <= 0 || k % 16 != 0) throw std::invalid_argument("ink2_quantize_nvfp4_host: k");
  float amax = 0.0f;
  for (int i = 0; i < k; ++i) amax = q_max(amax, q_abs(bf16_bits_to_float(x[i])));
  const Fp4RowScales scales = fp4_row_scales(amax);
  *outer = scales.outer;
  for (int g = 0; g < k / 16; ++g) {
    float v[16], in[16];
    for (int i = 0; i < 16; ++i) v[i] = bf16_bits_to_float(x[g * 16 + i]);
    fp4_block(v, scales, in);
    for (int i = 0; i < 16; ++i) inner[g * 16 + i] = float_to_bf16_bits(in[i]);
  }
}

void ink2_requantize_mxfp8_host(const uint16_t* x, int k, uint16_t* out) {
  if (k <= 0 || k % 32 != 0) throw std::invalid_argument("ink2_requantize_mxfp8_host: k");
  for (int g = 0; g < k / 32; ++g) {
    float v[32], o[32];
    for (int i = 0; i < 32; ++i) v[i] = bf16_bits_to_float(x[g * 32 + i]);
    mx8_block(v, o);
    for (int i = 0; i < 32; ++i) out[g * 32 + i] = float_to_bf16_bits(o[i]);
  }
}

void ink2_quantize_nvfp4_codes(const uint16_t* x, int64_t x_stride, int rows, int k, uint8_t* codes, uint8_t* scales,
                               int64_t scale_stride, float* gs, cudaStream_t stream) {
  if (rows <= 0) return;
  if (!x || !codes || !scales || !gs) throw std::invalid_argument("ink2_quantize_nvfp4_codes: null buffer");
  if (k <= 0 || k % 16 != 0 || scale_stride < k / 16)
    throw std::invalid_argument("ink2_quantize_nvfp4_codes: k must be a multiple of 16 with a scale per block");
  quantize_nvfp4_codes_kernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(x, x_stride, k, codes, scales,
                                                                                    scale_stride, gs);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_swiglu_bf16(const uint16_t* gate_up, int64_t gate_up_stride, int rows, int inter, const float* slot_w,
                      const int32_t* row_slot, float gate_cap, float up_cap, uint16_t* act, int64_t act_stride,
                      cudaStream_t stream) {
  if (rows <= 0) return;
  if (!gate_up || !slot_w || !row_slot || !act) throw std::invalid_argument("ink2_swiglu_bf16: null buffer");
  if (inter <= 0 || (gate_up_stride * 2) % 4 != 0) throw std::invalid_argument("ink2_swiglu_bf16: geometry");
  swiglu_bf16_kernel<<<flat_blocks(static_cast<int64_t>(rows) * inter), kThreads, 0, stream>>>(
      gate_up, gate_up_stride, rows, inter, slot_w, row_slot, gate_cap, up_cap, act, act_stride);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_swiglu_quantize_nvfp4(const uint16_t* gate_up, int64_t gate_up_stride, int rows, int inter,
                                const float* slot_w, const int32_t* row_slot, float gate_cap, float up_cap,
                                uint8_t* codes, uint8_t* scales, int64_t scale_stride, float* gs,
                                cudaStream_t stream) {
  if (rows <= 0) return;
  if (!gate_up || !slot_w || !row_slot || !codes || !scales || !gs)
    throw std::invalid_argument("ink2_swiglu_quantize_nvfp4: null buffer");
  if (inter <= 0 || inter % 16 != 0 || inter > 8192 || scale_stride < inter / 16)
    throw std::invalid_argument("ink2_swiglu_quantize_nvfp4: the expert width must be a multiple of 16 up to 8192");
  swiglu_quantize_nvfp4_kernel<<<static_cast<unsigned>(rows), kThreads, static_cast<size_t>(inter) * 4, stream>>>(
      gate_up, gate_up_stride, inter, slot_w, row_slot, gate_cap, up_cap, codes, scales, scale_stride, gs);
  DGPP_CUDA_OK(cudaGetLastError());
}

void ink2_moe_accum_rounded(uint16_t* out, const float* down, int64_t down_stride, const int32_t* slot_row,
                            const int32_t* slot_ids, const float* slot_scale, int tokens, int top_k, int hidden,
                            cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (!out || !down || !slot_row || !slot_ids || !slot_scale)
    throw std::invalid_argument("ink2_moe_accum_rounded: null buffer");
  if (top_k <= 0 || top_k > kAccumMaxTopK) throw std::invalid_argument("ink2_moe_accum_rounded: top_k out of range");
  const int64_t total = static_cast<int64_t>(tokens) * hidden;
  const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
  if (top_k == 8)
    accum_rounded_k_kernel<8><<<blocks, kThreads, 0, stream>>>(out, down, down_stride, slot_row, slot_ids, slot_scale,
                                                               tokens, hidden, positions);
  else
    accum_rounded_kernel<<<blocks, kThreads, 0, stream>>>(out, down, down_stride, slot_row, slot_ids, slot_scale,
                                                          tokens, top_k, hidden, positions);
  DGPP_CUDA_OK(cudaGetLastError());
}

}  // namespace dgpp
