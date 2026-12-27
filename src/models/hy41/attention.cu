#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

#include <cuda_fp8.h>

#include "common/cuda_check.hpp"
#include "kernels/bf12_gemv.cuh"
#include "kernels/dsa.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_activation.cuh"
#include "kernels/pdl.cuh"
#include "kernels/sink_attn_tc.cuh"
#include "kernels/topk_select.cuh"
#include "models/hy41/attention.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/projections.hpp"

namespace dgpp::hy41 {
namespace {

constexpr int kGroup = 4, kGroups = kBlock / kGroup;
constexpr int kIndex = 128, kIndexHeads = 16;
constexpr int kRope = 64, kNope = 192, kHead = kRope + kNope;
// Retain only a tile of attention partials or index scores at a time.
constexpr int kAttentionTile = 16, kScoreTile = 64, kSparseSplits = 32, kWindowSplits = 16;

struct Batch {
  int req;
  const int32_t* req_ids;
  const int64_t* pos;
  const int32_t* tables;
  int blocks;
  B* cache;  // Writable target pages or private draft latents.
  const B* history;
  int page_stride;  // BF16 elements
  int width;        // latent + rope in the projection
  bool fp8;
  const int32_t* mrope;
  int depth;

  __device__ const int32_t* table(int r) const {
    return tables + int64_t(req_ids ? req_ids[r] : req) * blocks;
  }
  // The first 30 frequency pairs cycle T/H/W. The two remaining
  // frequencies belong to the temporal axis (mrope_section 12,10,10).
  __device__ int rotary_position(int physical, int p, int pair) const {
    const int axis = pair < 30 ? pair % 3 : 0;
    return mrope ? mrope[(physical * kBlock + p % kBlock) * 4 + axis] : p;
  }
  template <bool Draft>
  __device__ int position(int row) const {
    if constexpr (Draft) return int(pos[row / depth]);
    return int(pos[row]);
  }
  template <bool Draft>
  __device__ int rope(int row, int physical, int p, int pair) const {
    if constexpr (!Draft) {
      return rotary_position(physical, p, pair);
    } else {
      // Draft rows are all text. Continue from the actual last committed
      // token, even when an image changed the logical-to-rotary offset.
      int next = p;
      if (mrope && p > 0) {
        const int prev = p - 1;
        const int page = table(row / depth)[prev / kBlock];
        next = mrope[(page * kBlock + prev % kBlock) * 4 + 3];
      }
      return next + row % depth;
    }
  }
  __device__ int pitch() const { return fp8 ? (width + kRope) / 2 : width; }
  __device__ B* page(int physical) const { return cache + int64_t(physical) * page_stride; }
  // Each page begins with the latent rows, then four arrays of 16 index keys.
  // The fourth token's slot stores a completed group, packed at the front
  // for the scans. Forks after tokens 0, 1 or 2 can finish their own group.
  __device__ B* index(int physical, int p) const {
    return page(physical) + kBlock * (pitch() + (fp8 ? 2 : 0)) +
           (((p + 1) % kGroup) * kGroups + p % kBlock / kGroup) * kIndex;
  }
};

struct Frequencies {
  float inv[kRope / 2];
  explicit Frequencies(float theta) {
    for (int i = 0; i < kRope / 2; ++i) inv[i] = 1.f / std::pow(theta, 2.f * i / kRope);
  }
};

// Interleaved adjacent pairs in the last 64 channels. Preserve the two
// FP32 products and FP32 sum before rounding once to BF16.
__device__ inline void rotate_pair(const B* in, B* out, float angle) {
  float s, c;
  sincosf(angle, &s, &c);
  const float x = bf16_bits_to_float(in[0]), y = bf16_bits_to_float(in[1]);
  out[0] = float_to_bf16_bits(__fmul_rn(x, c) - __fmul_rn(y, s));
  out[1] = float_to_bf16_bits(__fmul_rn(y, c) + __fmul_rn(x, s));
}

__device__ inline float norm_inverse(float square, int width, float eps) {
  __shared__ float sums[16];
  const int lane = threadIdx.x & 31;
  square = warp_sum(square);
  if (lane == 0) sums[threadIdx.x >> 5] = square;
  __syncthreads();
  const float part = lane < blockDim.x / 32 ? sums[lane] : 0.f;
  return rsqrtf(warp_sum(part) / width + eps);
}

// A block owns one activation row. All inputs have been read by the
// barrier before the draft or query overwrites its local BF16 projection.
__device__ __forceinline__ float row_amax(float x) {
  __shared__ float maxima[4];
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int shift = 16; shift; shift /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, shift));
  if (!lane) maxima[threadIdx.x / 32] = x;
  __syncthreads();
  return fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
}

// Replicated low-rank queries and cached keys share the same weighted norm.
// The upstream RMSNorm rounds the normalized vector to BF16 before applying
// its learned BF16 weights.
#ifdef DGPP_HY41_INTERVAL
template <bool Draft, bool Release = false>
#else
template <bool Draft>
#endif
__global__ void norm_append_kernel(Batch batch, B* qa, int qrank, const B* qa_w, const B* kv,
                                   const B* kv_w, const B* tk, const B* tk_w,
                                   const __grid_constant__ Frequencies freq, float eps) {
  dgpp_pdl_wait();
#ifdef DGPP_HY41_INTERVAL
  if constexpr (Release) dgpp_pdl_release();
#endif
  const int r = blockIdx.x, which = blockIdx.y, t = threadIdx.x;
  const int p = batch.position<Draft>(r);
  if (p < 0 && which != 0) return;
  const int width = which == 0 ? qrank : which == 1 ? batch.width - kRope : kIndex;
  const B* input = which == 0   ? qa + r * qrank
                   : which == 1 ? kv + r * batch.width
                                : tk + r * kIndex;
  const B* gamma = which == 0 ? qa_w : which == 1 ? kv_w : tk_w;
  float square = 0;
  // Config restricts the low-rank norms to at most 1,024 channels.
  // Keep eight strided reads live across the original reduction tree.
  float activity[8], scale[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = 128 * j + t;
    if (i < width) {
      activity[j] = bf16_bits_to_float(input[i]);
      scale[j] = bf16_bits_to_float(gamma[i]);
      square = fmaf(activity[j], activity[j], square);
    }
  }
  const float inv = norm_inverse(square, width, eps);
  B* dest = qa + r * qrank;
  const int physical = !Draft && which ? batch.table(r)[p / kBlock] : 0;
  if (which) {
    if constexpr (Draft) {
      dest = batch.cache + r * batch.width;
    } else {
      dest = which == 1 ? batch.page(physical) + (p % kBlock) * batch.pitch()
                        : batch.index(physical, p);
    }
  }
  if (which == 1 && batch.fp8) {
    // The rotary suffix stays BF16. The scale plane follows a whole
    // page of packed rows, keeping the 16-byte copy addresses aligned.
    float peak = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (128 * j + t < width) {
        activity[j] = sink_tc::round_bf16(sink_tc::round_bf16(activity[j] * inv) * scale[j]);
        peak = fmaxf(peak, fabsf(activity[j]));
      }
    }
    peak = row_amax(peak);
    const float factor = peak > 0.f ? 448.f / peak : 1.f;
    if (t < 32)
      rotate_pair(input + width + 2 * t, dest + width / 2 + 2 * t,
                  batch.rope<Draft>(r, physical, p, t) * freq.inv[t]);
    if constexpr (Draft) __syncwarp();
    if (t == 0) {
      float* scalar =
          Draft ? reinterpret_cast<float*>(dest + batch.pitch())
                : reinterpret_cast<float*>(batch.page(physical) + kBlock * batch.pitch()) +
                      p % kBlock;
      *scalar = peak > 0.f ? peak / 448.f : 1.f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = 128 * j + t;
      if (i < width) reinterpret_cast<uint8_t*>(dest)[i] = __nv_fp8_e4m3(activity[j] * factor).__x;
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = 128 * j + t;
    if (i < width) {
      const float norm = sink_tc::round_bf16(activity[j] * inv);
      dest[i] = float_to_bf16_bits(norm * scale[j]);
    }
  }
  if (which == 1 && t < 32)
    rotate_pair(input + width + 2 * t, dest + width + 2 * t,
                batch.rope<Draft>(r, physical, p, t) * freq.inv[t]);
}

template <bool Draft>
__global__ void rotate_queries_kernel(B* queries, int heads, B* index_q, Batch batch,
                                      const __grid_constant__ Frequencies freq, int prior) {
  dgpp_pdl_wait();
  const int row = blockIdx.y, h = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const int p = batch.position<Draft>(row);
  if (p < 0) return;
  B* pair;
  if (h < heads) {
    pair = queries + (row * heads + h) * kHead + kNope + 2 * lane;
  } else {
    if (!index_q || p / kGroup <= prior || h >= heads + kIndexHeads) return;
    pair = index_q + (row * kIndexHeads + h - heads) * kIndex + kIndex - kRope + 2 * lane;
  }
  const int page = !Draft && batch.mrope ? batch.table(row)[p / kBlock] : 0;
  rotate_pair(pair, pair, batch.rope<Draft>(row, page, p, lane) * freq.inv[lane]);
}

struct Compressor {
  const float* val;
  const float* gate;
  const float* bias;
  const float* norm;
};

// One block per completed group. A quad owns one output channel, loading
// its two weight vectors once and reusing them for all four token keys.
__global__ void pool_kernel(Batch batch, Compressor w, const __grid_constant__ Frequencies freq,
                            float eps) {
  dgpp_pdl_wait();
  const int r = blockIdx.x, p = int(batch.pos[r]);
  if (p < 0 || p % kGroup != kGroup - 1) return;
  const int page = batch.table(r)[p / kBlock];
  const int t = threadIdx.x, channel = t / 4, sub = t % 4;
  __shared__ float tokens[kGroup][kIndex];
  __shared__ B normalized[kIndex];
  tokens[t / kIndex][t % kIndex] =
      bf16_bits_to_float(batch.index(page, p - 3 + t / kIndex)[t % kIndex]);
  __syncthreads();
  float value[kGroup] = {}, gate[kGroup] = {};
#pragma unroll
  for (int d = sub; d < kIndex; d += 4) {
    const float v = w.val[channel * kIndex + d], g = w.gate[channel * kIndex + d];
#pragma unroll
    for (int i = 0; i < kGroup; ++i) {
      value[i] = fmaf(v, tokens[i][d], value[i]);
      gate[i] = fmaf(g, tokens[i][d], gate[i]);
    }
  }
  float peak = -INFINITY;
#pragma unroll
  for (int i = 0; i < kGroup; ++i) {
#pragma unroll
    for (int step = 2; step; step >>= 1) {
      value[i] += __shfl_xor_sync(~0u, value[i], step);
      gate[i] += __shfl_xor_sync(~0u, gate[i], step);
    }
    gate[i] += w.bias[i * kIndex + channel];
    peak = fmaxf(peak, gate[i]);
  }
  float sum = 0, weighted = 0;
#pragma unroll
  for (int i = 0; i < kGroup; ++i) {
    const float weight = expf(gate[i] - peak);
    sum += weight;
    weighted = fmaf(weight, value[i], weighted);
  }
  const float pooled = weighted / sum;
  const float inv = norm_inverse(sub ? 0.f : pooled * pooled, kIndex, eps);
  if (!sub) normalized[channel] = float_to_bf16_bits(pooled * inv * w.norm[channel]);
  __syncthreads();
  B* key = batch.index(page, p);
  if (t < kIndex - kRope) key[t] = normalized[t];
  if (t < 32)
    rotate_pair(normalized + kIndex - kRope + 2 * t, key + kIndex - kRope + 2 * t,
                batch.rotary_position(page, p - 3, t) * freq.inv[t]);
}

__device__ inline uint32_t read_pair(const B* src) {
  return *reinterpret_cast<const uint32_t*>(src);
}

// One warp scores a page of sixteen complete groups against all sixteen
// heads. The score is signed because only the dot products take ReLU.
// Ordered gathering handles ties, so the score needs only 32 bits.
// No score is needed when all prior groups fit.
__global__ void index_scores_kernel(Batch batch, const B* queries, const B* weights, int offset,
                                    int prior, uint32_t* keys, int stride) {
  dgpp_pdl_wait();
  const int r = offset + blockIdx.y;
  const int n = int(batch.pos[r]) / kGroup;
  const int lane = threadIdx.x % 32, row = lane / 4, col = lane % 4 * 2;
  const int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (n <= prior || first * kGroups >= n) return;
  const int32_t* table = batch.table(r);
  uint32_t q[2][8][2];
  float factor[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const B* head = queries + (r * kIndexHeads + h * 8 + row) * kIndex;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q[h][j][0] = read_pair(head + j * 16 + col);
      q[h][j][1] = read_pair(head + j * 16 + col + 8);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
      factor[h][k] = bf16_bits_to_float(weights[r * kIndexHeads + h * 8 + col + k]) *
                     (0.25f * 0.08838834764831845f);
  }
  for (int page = first; page * kGroups < n; page += gridDim.x * blockDim.x / 32) {
    const B* base = batch.index(table[page], 3);
    float dot[2][4] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const B* x = base + row * kIndex + j * 16 + col;
      // Do not read incomplete groups or stale page suffixes.
      const bool low = page * kGroups + row < n;
      const bool high = page * kGroups + row + 8 < n;
      const uint32_t key[4] = {low ? read_pair(x) : 0u, high ? read_pair(x + 8 * kIndex) : 0u,
                               low ? read_pair(x + 8) : 0u,
                               high ? read_pair(x + 8 * kIndex + 8) : 0u};
      sink_tc::mma_bf16_16816(dot[0], key, q[0][j]);
      sink_tc::mma_bf16_16816(dot[1], key, q[1][j]);
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float score = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int k = 0; k < 2; ++k)
          score = fmaf(fmaxf(0.f, dot[h][2 * half + k]), factor[h][k], score);
      score += __shfl_xor_sync(~0u, score, 2);
      score += __shfl_xor_sync(~0u, score, 1);
      const int group = page * kGroups + row + 8 * half;
      if (!col && group < n) keys[blockIdx.y * stride + group] = ~sortable_f32_dev(score);
    }
  }
}

// Return the inclusive sum of one unsigned value per thread. In the
// ordered gather each 16-bit half is scanned independently. A tile
// has 8,192 elements, so its low half cannot carry into the high one.
__device__ inline uint32_t scan512(uint32_t value) {
  __shared__ uint32_t warps[16];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    const uint32_t part = __shfl_up_sync(~0u, value, delta);
    if (lane >= delta) value += part;
  }
  if (lane == 31) warps[warp] = value;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < 16; ++w)
    if (w < warp) value += warps[w];
  return value;
}

// First determine the exact kth score, then gather by ascending logical
// ID. Tied groups consume the remaining quota from the left. No candidate
// truncation or secondary sort of the 511 selected IDs is required.
__global__ void ordered_groups_kernel(const uint32_t* keys, int stride, const int64_t* pos,
                                      int prior, int32_t* groups) {
  dgpp_pdl_wait();
  constexpr int tile = 256 * 32;
  const int t = threadIdx.x, row = blockIdx.x, lane = t % 32;
  const int n = int(pos[row]) / kGroup;
  groups += row * prior;
  if (n <= prior) {
    for (int i = t; i < prior; i += 512) groups[i] = i < n ? i : -1;
    return;
  }
  keys += int64_t(row) * stride;
  __shared__ uint32_t local[tile], bins[512], prefix[257];
  __shared__ uint32_t cutoff, earlier, equal, loaded;
  __shared__ uint2 votes[256];
  if (n <= tile)
    for (int i = t; i < n; i += 512) local[i] = keys[i];
  if (!t) loaded = 0;
  __syncthreads();
  int candidates = n;
  uint32_t top = 0, mask = 0, need = prior;
  for (int shift = 24; shift >= 0; shift -= 8) {
    bins[t] = 0;
    __syncthreads();
    for (int i = t; i < candidates; i += 512) {
      const uint32_t v = candidates <= tile ? local[i] : keys[i];
      if ((v & mask) == top) {
        const int digit = (v >> shift) & 255;
        const uint32_t peers = __match_any_sync(__activemask(), digit);
        if (lane == __ffs(peers) - 1) atomicAdd(bins + digit, __popc(peers));
      }
    }
    __syncthreads();
    const uint32_t count = bins[t];
    const uint32_t end = scan512(count);
    if (end >= need && end - count < need) {
      cutoff = t;
      earlier = end - count;
      equal = count;
    }
    __syncthreads();
    top |= cutoff << shift;
    mask |= 255u << shift;
    need -= earlier;
    if (need == equal) {
      top |= ~mask;
      break;
    }
    if (shift && candidates > tile && equal <= tile) {
      // Only this bin can affect the threshold's lower digits. After
      // compaction its internal order is immaterial. The final gather
      // still uses the original order of the scores.
      for (int i = t; i < n; i += 512) {
        const uint32_t value = keys[i];
        if ((value & mask) == top) {
          const uint32_t active = __activemask();
          const int first = __ffs(active) - 1;
          const uint32_t write = lane == first ? atomicAdd(&loaded, __popc(active)) : 0;
          const uint32_t index =
              __shfl_sync(active, write, first) + __popc(active & ((1u << lane) - 1));
          local[index] = value;
        }
      }
      candidates = int(equal);
      __syncthreads();
    }
  }
  // Prefixes are paired counts of strictly better and boundary scores.
  uint32_t base = 0;
  for (int first = 0; first < n; first += tile) {
    const int limit = min(n - first, tile);
    for (int i = t; i < ((limit + 31) & ~31); i += 512) {
      const uint32_t v = i < limit ? (n <= tile ? local[i] : keys[first + i]) : 0;
      const uint32_t less = __ballot_sync(~0u, i < limit && v < top);
      const uint32_t tied = __ballot_sync(~0u, i < limit && v == top);
      if (!lane) {
        bins[i / 32] = __popc(less) | (__popc(tied) << 16);
        votes[i / 32] = make_uint2(less, tied);
      }
    }
    __syncthreads();
    const uint32_t count = t * 32 < limit ? bins[t] : 0;
    const uint32_t end = scan512(count) + base;
    if (t < 256) prefix[t] = end - count;
    if (t == 255) prefix[256] = end;
    __syncthreads();
    for (int i = t; i < ((limit + 31) & ~31); i += 512) {
      const auto vote = votes[i / 32];
      const uint32_t less = vote.x, tied = vote.y;
      const uint32_t before = (1u << lane) - 1;
      const uint32_t start = prefix[i / 32];
      const uint32_t ne = (start >> 16) + __popc(tied & before);
      if ((less | (ne < need ? tied : 0u)) & (1u << lane)) {
        const uint32_t index = (start & 65535) + __popc(less & before) + min(need, ne);
        groups[index] = first + i;
      }
    }
    const uint32_t total = prefix[256];
    base = (total & 65535) | (min(need, total >> 16) << 16);
    __syncthreads();
  }
}

// Verification can accept any prefix of a proposed block. Keep the prior
// groups of each target query so rollback only changes the anchor pointer.
__global__ void save_groups_kernel(Batch batch, const int32_t* ids, int prior, int32_t* paged) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, p = int(batch.pos[row]);
  if (p < 0) return;
  const int physical = batch.table(row)[p / kBlock] * kBlock + p % kBlock;
  for (int i = threadIdx.x; i < prior; i += blockDim.x)
    paged[int64_t(physical) * prior + i] = ids[int64_t(row) * prior + i];
}

struct Selection {
  const int32_t* ids;
  int prior, window, depth;

  struct Query {
    int request_row, end, history, total;
  };
  template <bool Draft>
  __device__ Query query(const int64_t* pos, int row) const {
    if constexpr (Draft) {
      const int request = row / depth;
      const int anchor = int(pos[request]);
      const int n = count(anchor - 1);
      const int local = anchor < 0 ? 0 : row % depth + 1;
      return {request, anchor - 1, n, n + local};
    } else {
      const int p = int(pos[row]), n = count(p);
      return {row, p, n, n};
    }
  }
  __device__ int count(int p) const {
    if (p < 0) return 0;
    if (window) return min(window, p + 1);
    return min(prior, p / kGroup) * kGroup + p % kGroup + 1;
  }
  __device__ int token(int row, int p, int i, int n) const {
    if (window) return p - n + 1 + i;
    if (p / kGroup <= prior) return i;
    const int group = i / kGroup < prior ? ids[int64_t(row) * prior + i / kGroup] : p / kGroup;
    return group * kGroup + i % kGroup;
  }
};

__device__ inline uint32_t transpose8(uint32_t v) {
  uint32_t out;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(out) : "r"(v));
  return out;
}

// The shared prefill products stage a 128-row tile. For 1..16 rows,
// each warp streams eight columns of one head and holds the entire query
// tile in registers. Keep exactly the prefill k16 order in both products.
__global__ void absorb_narrow_kernel(const B* q, const B* kv_b, B* out, int rows, int heads,
                                     int L) {
  dgpp_pdl_wait();
  const int t = threadIdx.x, h = blockIdx.y;
  const int col = ((blockIdx.x * blockDim.x + t) / 32) * 8;
  const int r = t % 32 / 4, c = t % 4 * 2;
  const int width = L + kRope;
  const B* key = kv_b + h * (kNope + kHead) * L;
  float sums[4] = {};
#pragma unroll
  for (int k = 0; k < kNope; k += 16) {
    const B* a = q + (r * heads + h) * kHead + k + c;
    const B* b = key + (k + r) * L + col + c;
    const uint32_t x[4] = {
        r < rows ? read_pair(a) : 0u, r + 8 < rows ? read_pair(a + 8 * heads * kHead) : 0u,
        r < rows ? read_pair(a + 8) : 0u, r + 8 < rows ? read_pair(a + 8 * heads * kHead + 8) : 0u};
    const uint32_t w[2] = {transpose8(read_pair(b)), transpose8(read_pair(b + 8 * L))};
    sink_tc::mma_bf16_16816(sums, x, w);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = r + 8 * i;
    if (row < rows) {
      B* dst = out + (row * heads + h) * width + col + c;
      *reinterpret_cast<uint32_t*>(dst) = sink_tc::pack_bf16x2(sums[2 * i], sums[2 * i + 1]);
      if (col < kRope)
        *reinterpret_cast<uint32_t*>(dst + L) =
            read_pair(q + (row * heads + h) * kHead + kNope + col + c);
    }
  }
}

__device__ inline void split_pair(float2 x, uint32_t& hi, uint32_t& mid, uint32_t& lo) {
  hi = sink_tc::pack_bf16x2(x.x, x.y);
  x.x -= bf16_bits_to_float(B(hi));
  x.y -= bf16_bits_to_float(B(hi >> 16));
  mid = sink_tc::pack_bf16x2(x.x, x.y);
  x.x -= bf16_bits_to_float(B(mid));
  x.y -= bf16_bits_to_float(B(mid >> 16));
  lo = sink_tc::pack_bf16x2(x.x, x.y);
}

__device__ inline B gated(B value, B gate) {
  const float sigmoid = 1.f / (1.f + expf(-bf16_bits_to_float(gate)));
  return float_to_bf16_bits(bf16_bits_to_float(value) * sink_tc::round_bf16(sigmoid));
}

__global__ void vout_narrow_kernel(const B* center, const B* kv_b, const B* gate, B* out, int rows,
                                   int heads, int L) {
  dgpp_pdl_wait();
  const int t = threadIdx.x, h = blockIdx.y;
  const int col = ((blockIdx.x * blockDim.x + t) / 32) * 8;
  const int r = t % 32 / 4, c = t % 4 * 2;
  const B* v = kv_b + (h * (kNope + kHead) + kNope + col + r) * L + c;
  float sums[4] = {};
  const int stride = rows * heads * L;
#pragma unroll 8
  for (int k = 0; k < L; k += 16) {
    const uint32_t weight[2] = {read_pair(v + k), read_pair(v + k + 8)};
    uint32_t hi[4], mid[4], lo[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = r + (i % 2) * 8;
      const int index = (row * heads + h) * L + k + c + (i / 2) * 8;
      lo[i] = row < rows ? read_pair(center + index) : 0u;
      mid[i] = row < rows ? read_pair(center + index + stride) : 0u;
      hi[i] = row < rows ? read_pair(center + index + 2 * stride) : 0u;
    }
    sink_tc::mma_bf16_16816(sums, lo, weight);
    sink_tc::mma_bf16_16816(sums, mid, weight);
    sink_tc::mma_bf16_16816(sums, hi, weight);
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = r + 8 * i;
    if (row < rows) {
      const int index = (row * heads + h) * kHead + col + c;
      out[index] = gated(float_to_bf16_bits(sums[2 * i]), gate[index]);
      out[index + 1] = gated(float_to_bf16_bits(sums[2 * i + 1]), gate[index + 1]);
    }
  }
}

template <bool Transpose>
__device__ inline void load_tile(uint32_t (&a)[4], const B* src) {
  const unsigned addr = __cvta_generic_to_shared(src);
  if constexpr (Transpose)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr)
                 : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr)
                 : "memory");
}

// A block owns 16 value columns. Copy 128 contiguous BF16 elements
// per row from each of the three center planes and the selected rows
// of KV-B. While one tile feeds the MMAs, fetch the next one. The
// eight-row limit leaves the upper half of each A fragment unused.
constexpr int kValueTile = 128, kValueColumns = 16;
constexpr int value_smem(int rows) {
  return 2 * (kValueColumns + 3 * rows) * (kValueTile + 8) * sizeof(B);
}

#ifdef DGPP_HY41_INTERVAL
template <bool Release = false>
#endif
__global__ __launch_bounds__(64) void vout_stage_kernel(const B* __restrict__ center,
                                                        const B* __restrict__ kv_b,
                                                        const B* __restrict__ gate,
                                                        B* __restrict__ out, int rows, int heads) {
  dgpp_pdl_wait();
#ifdef DGPP_HY41_INTERVAL
  if constexpr (Release) dgpp_pdl_release();
#endif
  constexpr int L = 512, N = kValueColumns, Tile = kValueTile, stride = Tile + 8;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int h = blockIdx.y, block = blockIdx.x * N;
  extern __shared__ __align__(16) B tiles[];
  const int stage_width = (N + 3 * rows) * stride;
  const B* values = kv_b + (h * (kNope + kHead) + kNope + block) * L;
  const B* a = center + h * L;
  auto stage = [&](int round) {
    if (round < L / Tile) {
      B* dst = tiles + (round % 2) * stage_width;
#pragma unroll
      for (int i = threadIdx.x; i < N * (Tile / 8); i += 64) {
        const int row = i / (Tile / 8), col = i % (Tile / 8) * 8;
        const auto* src = values + row * L + round * Tile + col;
        unsigned shared = __cvta_generic_to_shared(dst + row * stride + col);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared), "l"(src)
                     : "memory");
      }
      for (int i = threadIdx.x; i < rows * 3 * (Tile / 8); i += 64) {
        const int row = i / (Tile / 8), col = i % (Tile / 8) * 8;
        const auto* src = a + row * heads * L + round * Tile + col;
        unsigned shared = __cvta_generic_to_shared(dst + (N + row) * stride + col);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(shared), "l"(src)
                     : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  stage(0);
  float sums[4] = {};
  // The unused rows read a live row to keep the warp load in bounds.
  const int ai = min(lane % 8, rows - 1);
  const int col = lane / 8 * 8;
#pragma unroll 1
  for (int step = 0; step < L / Tile; ++step) {
    stage(step + 1);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    const B* s = tiles + (step % 2) * stage_width;
#pragma unroll
    for (int k = 0; k < Tile; k += 32) {
      // Each ldmatrix supplies two consecutive K=16 fragments. Keep
      // the lo, mid, hi order of vout_narrow_kernel for each fragment.
      uint32_t v[4], u[3][4];
      load_tile<false>(v, s + (warp * 8 + lane % 8) * stride + k + col);
#pragma unroll
      for (int j = 0; j < 3; ++j)
        load_tile<false>(u[j], s + (N + j * rows + ai) * stride + k + col);
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const uint32_t w[] = {v[i], v[i + 1]};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          const uint32_t x[] = {u[j][i], 0, u[j][i + 1], 0};
          sink_tc::mma_bf16_16816(sums, x, w);
        }
      }
    }
    __syncthreads();
  }
  const int row = lane / 4;
  if (row < rows) {
    const int index = (row * heads + h) * kHead + block + warp * 8 + lane % 4 * 2;
    out[index] = gated(float_to_bf16_bits(sums[0]), gate[index]);
    out[index + 1] = gated(float_to_bf16_bits(sums[1]), gate[index + 1]);
  }
}

#include "models/hy41/attention_fp8.cuh"

// A CTA processes eight local heads and a fixed split of up to 64 keys.
// Each of four warps holds a quarter of the latent channels. QK uses the
// latent tile once, then PV reads its transpose from shared memory. Only
// QK crosses warps. The learned sink participates once in the final merge.
template <int L, bool Draft>
__global__ __launch_bounds__(128) void mla_kernel(Batch batch, Selection selection, int offset,
                                                  const B* query, int heads, float2* stats,
                                                  float* partial) {
  dgpp_pdl_wait();
  constexpr int width = L + kRope, stride = width + 8, q_steps = width / 64, v_steps = L / 64;
  const int row = offset + blockIdx.y, split = blockIdx.x, h0 = blockIdx.z * 8;
  const auto context = selection.query<Draft>(batch.pos, row);
  const int p = context.end, count = context.total;
  const int span = ((count + 16 * gridDim.x - 1) / (16 * gridDim.x)) * 16;
  const int first = split * span, live = min(count - first, span);
  if (live <= 0) return;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int r = lane / 4, c = lane % 4 * 2;
  // Draft history can fill 2,048 positions before the causal local
  // block is appended, lifting the rounded 32-way split from 64 to 80.
  __shared__ int addresses[Draft ? 80 : 64];
  __shared__ __align__(16) B tiles[2][16][stride];
  __shared__ float4 dots[4][32];
  if (t < span) {
    int physical = 0;
    if (t < live) {
      const int slot = first + t;
      if (Draft && slot >= context.history) {
        // Encode scratch rows as negative indices. They never have a
        // target page, even when an anchor crosses a page boundary.
        physical = -1 - (context.request_row * selection.depth + slot - context.history);
      } else {
        const int32_t* table = batch.table(context.request_row);
        const int id_row =
            Draft && p / kGroup > selection.prior ? table[p / kBlock] * kBlock + p % kBlock : row;
        const int token = selection.token(id_row, p, slot, context.history);
        physical = table[token / kBlock] * kBlock + token % kBlock;
      }
    }
    addresses[t] = physical;
  }
  __syncthreads();

  auto stage = [&](int start) {
#pragma unroll
    for (int j = 0; j < width / 64; ++j) {
      const int slot = (j * 128 + t) / (width / 8), col = (j * 128 + t) % (width / 8) * 8;
      const int physical = addresses[start + slot];
      const B* src = Draft && physical < 0
                         ? batch.cache + (-1 - physical) * width + col
                         : batch.history + int64_t(physical / kBlock) * batch.page_stride +
                               (physical % kBlock) * width + col;
      const unsigned dest = __cvta_generic_to_shared(tiles[(start / 16) & 1][slot] + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :
                   : "r"(dest), "l"(src), "r"(start + slot < live ? 16 : 0)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
  };
  stage(0);

  uint32_t q[q_steps][2];
#pragma unroll
  for (int j = 0; j < q_steps; ++j) {
    const int i = (row * heads + h0 + r) * width + (warp * q_steps + j) * 16 + c;
    q[j][0] = h0 + r < heads ? read_pair(query + i) : 0;
    q[j][1] = h0 + r < heads ? read_pair(query + i + 8) : 0;
  }
  float acc[v_steps][4] = {};
  float peak[2] = {-INFINITY, -INFINITY}, total[2] = {};
  for (int start = 0; start < live; start += 16) {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
    __syncthreads();
    if (start + 16 < live) stage(start + 16);
    const auto* tile = tiles[(start / 16) & 1];
    float s[4] = {};
#pragma unroll
    for (int j = 0; j < q_steps; ++j) {
      uint32_t key[4];
      load_tile<false>(key, tile[lane % 16] + (warp * q_steps + j) * 16 + lane / 16 * 8);
      sink_tc::mma_bf16_16816(s, key, q[j]);
    }
    dots[warp][lane] = make_float4(s[0], s[1], s[2], s[3]);
    __syncthreads();
    const float4 a = dots[0][lane], b = dots[1][lane], d = dots[2][lane], e = dots[3][lane];
    s[0] = (a.x + b.x + d.x + e.x) * (1.f / 16.f);
    s[1] = (a.y + b.y + d.y + e.y) * (1.f / 16.f);
    s[2] = (a.z + b.z + d.z + e.z) * (1.f / 16.f);
    s[3] = (a.w + b.w + d.w + e.w) * (1.f / 16.f);

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (start + r >= live) s[h] = -INFINITY;
      if (start + r + 8 >= live) s[h + 2] = -INFINITY;
      float mx = fmaxf(peak[h], fmaxf(s[h], s[h + 2]));
#pragma unroll
      for (int step = 16; step >= 4; step >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, step));
      const float gain = expf(peak[h] - mx);
      peak[h] = mx;
      s[h] = expf(s[h] - mx);
      s[h + 2] = expf(s[h + 2] - mx);
      float sum = s[h] + s[h + 2];
#pragma unroll
      for (int step = 16; step >= 4; step >>= 1) sum += __shfl_xor_sync(~0u, sum, step);
      total[h] = fmaf(total[h], gain, sum);
#pragma unroll
      for (int j = 0; j < v_steps; ++j) {
        acc[j][h] *= gain;
        acc[j][h + 2] *= gain;
      }
    }
    const uint32_t prob[2] = {transpose8(sink_tc::pack_bf16x2(s[0], s[1])),
                              transpose8(sink_tc::pack_bf16x2(s[2], s[3]))};
#pragma unroll
    for (int j = 0; j < v_steps; ++j) {
      uint32_t v[4];
      load_tile<true>(
          v, tile[lane % 8 + lane / 16 * 8] + (warp * v_steps + j) * 16 + (lane / 8 % 2) * 8);
      sink_tc::mma_bf16_16816(acc[j], v, prob);
    }
  }

  // Reuse one tile for a coalesced, head-major store. No split reads
  // another split's state and the split mapping depends only on position.
  __syncthreads();
  constexpr int pitch = L + 4;
  static_assert(8 * pitch * sizeof(float) <= 16 * stride * sizeof(B));
  auto* reordered = reinterpret_cast<float*>(tiles[0]);
  const int base = (blockIdx.y * gridDim.x + split) * heads + h0;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (warp == 0 && !r && h0 + c + h < heads) stats[base + c + h] = make_float2(peak[h], total[h]);
#pragma unroll
    for (int j = 0; j < v_steps; ++j) {
      const int i = (c + h) * pitch + (warp * v_steps + j) * 16 + r;
      reordered[i] = acc[j][h];
      reordered[i + 8] = acc[j][h + 2];
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8 * L; i += 128 * 4) {
    const int j = i + t * 4, h = j / L;
    if (h0 + h < heads)
      *reinterpret_cast<float4*>(partial + base * L + j) =
          *reinterpret_cast<const float4*>(reordered + h * pitch + j % L);
  }
}

template <int L, bool Draft, int Tile = 16>
__global__ void merge_kernel(const int64_t* pos, Selection selection, int offset, int heads,
                             const void* sinks, const float2* stats, const float* partial,
                             int splits, float* out, int rows) {
  dgpp_pdl_wait();
  const int row = blockIdx.y + offset, h = blockIdx.x;
  const int count = selection.query<Draft>(pos, row).total;
  const float sink = Draft ? bf16_bits_to_float(static_cast<const B*>(sinks)[h])
                           : static_cast<const float*>(sinks)[h];
  const int span = ((count + Tile * splits - 1) / (Tile * splits)) * Tile;
  const int n = Tile == 32 && count <= Tile * splits ? (count + Tile - 1) / Tile
                : count                              ? (count + span - 1) / span
                                                     : 0;
  const int lane = threadIdx.x & 31;
  const int base = blockIdx.y * splits * heads + h;
  float4 result = {};
  float inv;
  // The first 64 keys have at most two FP8 partials. Load both before
  // normalization and omit the empty warp lanes. Round each product
  // before the denominator sum just as warp_sum does.
  if (Tile == 32 && count > 0 && count <= 64) {
    const float2 x = stats[base];
    const float2 y = count > 32 ? stats[base + heads] : make_float2(-INFINITY, 0);
    const float4 a = reinterpret_cast<const float4*>(partial + base * L)[threadIdx.x];
    const float4 b =
        count > 32 ? reinterpret_cast<const float4*>(partial + (base + heads) * L)[threadIdx.x]
                   : make_float4(0, 0, 0, 0);
    const float peak = fmaxf(sink, fmaxf(x.x, y.x)), u = expf(x.x - peak), v = expf(y.x - peak);
    inv = 1.f / ((__fmul_rn(x.y, u) + __fmul_rn(y.y, v)) + expf(sink - peak));
    result.x = fmaf(v, b.x, __fmul_rn(u, a.x));
    result.y = fmaf(v, b.y, __fmul_rn(u, a.y));
    result.z = fmaf(v, b.z, __fmul_rn(u, a.z));
    result.w = fmaf(v, b.w, __fmul_rn(u, a.w));
  } else {
    const float2 stat = lane < n ? stats[base + lane * heads] : make_float2(-INFINITY, 0);
    float peak = fmaxf(stat.x, sink);
#pragma unroll
    for (int step = 16; step; step >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, step));
    const float gain = expf(stat.x - peak);
    inv = 1.f / (warp_sum(stat.y * gain) + expf(sink - peak));
    for (int i = 0; i < n; ++i) {
      const float a = __shfl_sync(~0u, gain, i);
      const auto v = reinterpret_cast<const float4*>(partial + (base + i * heads) * L)[threadIdx.x];
      result.x = fmaf(a, v.x, result.x);
      result.y = fmaf(a, v.y, result.y);
      result.z = fmaf(a, v.z, result.z);
      result.w = fmaf(a, v.w, result.w);
    }
  }
  const int index = (row * heads + h) * L + threadIdx.x * 4;
  if (rows <= 16) {
    uint2 hi, mid, lo;
    split_pair(make_float2(result.x * inv, result.y * inv), hi.x, mid.x, lo.x);
    split_pair(make_float2(result.z * inv, result.w * inv), hi.y, mid.y, lo.y);
    B* dst = reinterpret_cast<B*>(out) + index;
    const int plane = rows * heads * L;
    *reinterpret_cast<uint2*>(dst) = lo;
    *reinterpret_cast<uint2*>(dst + plane) = mid;
    *reinterpret_cast<uint2*>(dst + 2 * plane) = hi;
  } else {
    *reinterpret_cast<float4*>(out + index) =
        make_float4(result.x * inv, result.y * inv, result.z * inv, result.w * inv);
  }
}

__global__ void gate_kernel(B* values, const B* gate, int size) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) values[i] = gated(values[i], gate[i]);
}

struct Workspace {
  size_t bytes = 0;
  B *qa, *kv, *q, *gate, *index_q, *token_keys, *weights, *absorbed;
  float *centers, *partial;
  float2* stats;
  int32_t* groups;
  uint32_t* keys;
  int key_stride;

  Workspace(const Hy41TextConfig& cfg, int heads, int rows, int blocks, bool sparse, uint8_t* ptr,
            bool draft = false) {
    auto take = [&]<class T>(T*& field, size_t n) {
      field = ptr ? reinterpret_cast<T*>(ptr + bytes) : nullptr;
      bytes += (n * sizeof(T) + 255) & ~size_t(255);
    };
    const size_t tile = std::min(rows, kScoreTile);
    const size_t latent = cfg.kv_lora_rank;
    take(q, size_t(rows) * heads * kHead);
    take(gate, size_t(rows) * heads * kHead);
    take(groups, sparse ? size_t(rows) * (cfg.index_topk / kGroup - 1) : 0);
    // A draft overwrites its own KV projection with the normalized
    // values, which must remain live through the final MLA split.
    if (draft) take(kv, size_t(rows) * (latent + kRope));
    const size_t mark = bytes;
    take(qa, size_t(rows) * cfg.q_lora_rank);
    if (!draft) take(kv, size_t(rows) * (latent + kRope));
    if (sparse) {
      take(index_q, size_t(rows) * kIndexHeads * kIndex);
      take(token_keys, size_t(rows) * kIndex);
      take(weights, size_t(rows) * kIndexHeads);
      key_stride = blocks * kGroups;
      take(keys, tile * key_stride);
    } else {
      index_q = weights = token_keys = nullptr;
      keys = nullptr;
      key_stride = 0;
    }
    const size_t index_bytes = bytes;
    // Reuse the dead projections and selection work buffers.
    // Narrow center rows have three BF16 planes. A larger configured
    // capacity must still fit those planes at the dispatch boundary.
    bytes = mark;
    take(absorbed, size_t(rows) * heads * (latent + kRope));
    take(centers, std::max(rows * 2, std::min(rows, 16) * 3) * size_t(heads) * latent / 2);
    const size_t halves =
        std::min(rows, kAttentionTile) * heads * (sparse || draft ? kSparseSplits : kWindowSplits);
    take(stats, halves);
    take(partial, halves * latent);
    bytes = std::max(bytes, index_bytes);
  }
};

// A 16-head sliding row needs at most 32 probability tiles. Keep
// each tile in the BF16 MMA operand layout. Both the gain on the
// previous tile and the final split normalization remain FP32.
struct WindowRecord {
  float2 stats[kWindowSplits][16];
  struct Tile {
    uint2 prob[2][32];
    float gain[2][8];
  } tiled[32];
};

// Both groups of eight heads share the same latent tile. Keep the
// same four-way decomposition of QK as the single-pass path.
__global__ __launch_bounds__(128) void window_qk_kernel(Batch batch, Selection selection,
                                                        int offset, const B* query,
                                                        WindowRecord* weight) {
  dgpp_pdl_wait();
  constexpr int width = 512 + kRope, stride = width + 8, q_steps = width / 64, heads = 16,
                Groups = 2;
  const int row = offset + blockIdx.y, split = blockIdx.x;
  const auto context = selection.query<false>(batch.pos, row);
  const int count = context.total;
  const int span = ((count + 16 * kWindowSplits - 1) / (16 * kWindowSplits)) * 16;
  const int first = split * span, live = min(count - first, span);
  if (live <= 0) return;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32, r = lane / 4, c = lane % 4 * 2;
  __shared__ int addresses[32];
  __shared__ __align__(16) B tiles[2][16][stride];
  __shared__ float4 dots[Groups][4][32];
  if (t < 32) {
    const int token = context.end - count + 1 + first + t;
    addresses[t] = t < live ? batch.table(row)[token / kBlock] * kBlock + token % kBlock : 0;
  }
  __syncthreads();
  auto stage = [&](int start) {
#pragma unroll
    for (int j = 0; j < q_steps; ++j) {
      const int slot = (j * 128 + t) / (width / 8), col = (j * 128 + t) % (width / 8) * 8;
      const int physical = addresses[start + slot];
      const B* src = batch.history + int64_t(physical / kBlock) * batch.page_stride +
                     (physical % kBlock) * width + col;
      const unsigned dest = __cvta_generic_to_shared(tiles[start / 16][slot] + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dest), "l"(src),
                   "r"(start + slot < live ? 16 : 0)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  stage(0);
  uint32_t q[Groups][q_steps][2];

  float peak[2] = {-INFINITY, -INFINITY}, total[2] = {};
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
#pragma unroll
    for (int j = 0; j < q_steps; ++j) {
      const int head = g * 8 + r;
      const int i = (row * heads + head) * width + (warp * q_steps + j) * 16 + c;
      q[g][j][0] = read_pair(query + i);
      q[g][j][1] = read_pair(query + i + 8);
    }
  }
  for (int start = 0; start < live; start += 16) {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
    __syncthreads();
    if (start + 16 < live) stage(start + 16);
    const auto* tile = tiles[(start / 16) & 1];
    float scores[Groups][4] = {};
#pragma unroll
    for (int j = 0; j < q_steps; ++j) {
      uint32_t key[4];
      load_tile<false>(key, tile[lane % 16] + (warp * q_steps + j) * 16 + lane / 16 * 8);
#pragma unroll
      for (int g = 0; g < Groups; ++g) sink_tc::mma_bf16_16816(scores[g], key, q[g][j]);
    }
#pragma unroll
    for (int g = 0; g < Groups; ++g)
      dots[g][warp][lane] = make_float4(scores[g][0], scores[g][1], scores[g][2], scores[g][3]);
    __syncthreads();
    auto& wt = weight[blockIdx.y].tiled[(first + start) / 16];
    // One warp updates the softmax state for each group of heads.
    if (warp < Groups) {
      const int g = warp;
      float s[4];
      const float4 a = dots[g][0][lane], b = dots[g][1][lane], d = dots[g][2][lane],
                   e = dots[g][3][lane];
      s[0] = (a.x + b.x + d.x + e.x) * (1.f / 16.f);
      s[1] = (a.y + b.y + d.y + e.y) * (1.f / 16.f);
      s[2] = (a.z + b.z + d.z + e.z) * (1.f / 16.f);
      s[3] = (a.w + b.w + d.w + e.w) * (1.f / 16.f);

#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (start + r >= live) s[h] = -INFINITY;
        if (start + r + 8 >= live) s[h + 2] = -INFINITY;
        float mx = fmaxf(peak[h], fmaxf(s[h], s[h + 2]));
#pragma unroll
        for (int step = 16; step >= 4; step >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, step));
        const float gain = expf(peak[h] - mx);
        peak[h] = mx;
        s[h] = expf(s[h] - mx);
        s[h + 2] = expf(s[h + 2] - mx);
        float sum = s[h] + s[h + 2];
#pragma unroll
        for (int step = 16; step >= 4; step >>= 1) sum += __shfl_xor_sync(~0u, sum, step);
        total[h] = fmaf(total[h], gain, sum);
        if (!r) wt.gain[g][c + h] = gain;
      }
      wt.prob[g][lane] = make_uint2(transpose8(sink_tc::pack_bf16x2(s[0], s[1])),
                                    transpose8(sink_tc::pack_bf16x2(s[2], s[3])));
    }
  }
  if (warp < Groups && !r) {
    const int g = warp;
#pragma unroll
    for (int h = 0; h < 2; h++)
      weight[blockIdx.y].stats[split][g * 8 + c + h] = make_float2(peak[h], total[h]);
  }
}
// Each CTA owns 128 channels of a complete sliding row. The two
// groups reuse every value load. Fold the normalized split centers
// into registers in ascending split order to avoid a full grid of
// 512-channel partial vectors.
__global__ __launch_bounds__(128) void window_pv_kernel(Batch batch, Selection sel, int offset,
                                                        const float* sinks,
                                                        const WindowRecord* weight, float* out) {
  dgpp_pdl_wait();
  constexpr int Groups = 2, heads = 16, splits = kWindowSplits;
  constexpr int width = 512 + kRope, cols = 128, pitch = cols + 8, steps = cols / 64;
  int t = threadIdx.x, lane = t % 32, warp = t / 32, r = lane / 4, c = lane % 4 * 2;
  int row = offset + blockIdx.y, ch = blockIdx.x * cols;
  auto context = sel.query<false>(batch.pos, row);
  const int count = context.total;
  if (!count) {
    for (int h = 0; h < heads; h++) out[(row * heads + h) * 512 + ch + t] = 0.f;
    return;
  }
  const int nt = (count + 15) / 16, tiles_per = (nt + splits - 1) / splits,
            nparts = (nt + tiles_per - 1) / tiles_per;
  const auto& part = weight[blockIdx.y];
  // The partial sum and denominator reductions mirror merge_kernel.
  __shared__ __align__(16) B tiles[2][16][pitch];
  __shared__ float factors[splits + 1][heads];
  const auto* table = batch.table(row);
  auto stage = [&](int j) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      int slot = i * 8 + t / 16, col = t % 16 * 8, logical = j * 16 + slot;
      const int token = context.end - count + 1 + min(logical, count - 1);
      const int page = table[token / kBlock];
      const B* src =
          batch.history + int64_t(page) * batch.page_stride + (token % kBlock) * width + ch + col;
      unsigned dest = __cvta_generic_to_shared(tiles[j % 2][slot] + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dest), "l"(src),
                   "r"(logical < count ? 16 : 0)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  stage(0);
#pragma unroll
  for (int h = warp; h < heads; h += 4) {
    float2 s = lane < nparts ? part.stats[lane][h] : make_float2(-INFINITY, 0);
    float sink = sinks[h];
    float top = fmaxf(s.x, sink);
#pragma unroll
    for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
    float gain = expf(s.x - top);
    float inv = 1.f / (warp_sum(s.y * gain) + expf(sink - top));
    if (lane < nparts) factors[lane][h] = gain;
    if (!lane) factors[splits][h] = inv;
  }
  float acc[Groups][steps][4] = {}, merged[Groups][steps][4] = {};
  // Each split has one or two tiles, depending on visible count.
  int segment = 0, next = tiles_per;
  for (int j = 0; j < nt; ++j) {
    const auto& w = part.tiled[j];
    uint2 prob[Groups];
    float gain[Groups][2];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      prob[g] = w.prob[g][lane];
      gain[g][0] = w.gain[g][c];
      gain[g][1] = w.gain[g][c + 1];
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (j + 1 < nt) stage(j + 1);
    const auto* tile = tiles[j % 2];
#pragma unroll
    for (int k = 0; k < steps; k++) {
      uint32_t v[4];
      load_tile<true>(
          v, tile[lane % 8 + lane / 16 * 8] + (warp * steps + k) * 16 + (lane / 8 % 2) * 8);
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        const uint32_t p[2] = {prob[g].x, prob[g].y};
#pragma unroll
        for (int h = 0; h < 4; ++h) acc[g][k][h] *= gain[g][h % 2];
        sink_tc::mma_bf16_16816(acc[g][k], v, p);
      }
    }
    if (j + 1 == next || j + 1 == nt) {
#pragma unroll
      for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int k = 0; k < steps; k++)
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const float a = factors[segment][g * 8 + c + h % 2];
            merged[g][k][h] = fmaf(a, acc[g][k][h], merged[g][k][h]);
            acc[g][k][h] = 0.f;
          }
      segment++;
      next += tiles_per;
    }
  }
  // Reorder to coalesced head-major writes in the two dead tiles.
  __syncthreads();
  float* reordered = reinterpret_cast<float*>(tiles);
  static_assert(2 * 16 * pitch * sizeof(B) >= heads * (cols + 4) * sizeof(float));
#pragma unroll
  for (int g = 0; g < Groups; ++g)
#pragma unroll
    for (int k = 0; k < steps; k++)
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        int head = g * 8 + c + h % 2;
        reordered[head * (cols + 4) + (warp * steps + k) * 16 + r + h / 2 * 8] =
            merged[g][k][h] * factors[splits][head];
      }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < heads * cols; i += 128 * 4) {
    int h = (i + t * 4) / cols, k = t % 32 * 4;
    *reinterpret_cast<float4*>(out + (row * heads + h) * 512 + ch + k) =
        *reinterpret_cast<float4*>(reordered + h * (cols + 4) + k);
  }
}

template <int L, bool Draft>
void attend(Batch b, Selection selection, int heads, int rows, const void* sink, const Workspace& w,
            cudaStream_t stream) {
  const int splits = selection.window ? (b.fp8 ? kFp8WindowSplits : kWindowSplits) : kSparseSplits;
  if (b.fp8) {
    // Hide narrow query conversion under the first packed tile transfer.
    // Wider grids read one pre-encoded copy for all splits.
    const bool fuse = L == 512 && rows <= kAttentionTile;
    if (!fuse) {
      encode_queries<L><<<rows * heads, 128, 0, stream>>>(w.absorbed);
      DGPP_CUDA_OK(cudaGetLastError());
    }
    if constexpr (!Draft && L == 512) {
      if (selection.window && heads % 16 == 0 && rows > kAttentionTile) {
        // The existing partial workspace holds at least this many records
        // per group of 16 heads. No additional persistent scratch is needed.
        constexpr int limit = 128;
        static_assert(sizeof(Fp8Window) * limit <=
                      kAttentionTile * 16 * kWindowSplits * 512 * sizeof(float));
        for (int offset = 0; offset < rows; offset += limit) {
          const int tile = std::min(rows - offset, limit);
          fp8_mla_kernel<L, Draft, Fp8Pass::WindowScores>
              <<<dim3(splits, tile, heads / 8), 128, 0, stream>>>(b, selection, offset, w.absorbed,
                                                                  heads, w.stats, w.partial);
          DGPP_CUDA_OK(cudaGetLastError());
          fp8_window_values_kernel<<<dim3(4, tile, heads / 16), 128, 0, stream>>>(
              b, selection, offset, static_cast<const float*>(sink),
              reinterpret_cast<const Fp8Window*>(w.partial), w.centers);
          DGPP_CUDA_OK(cudaGetLastError());
        }
        return;
      }
    }
    for (int offset = 0; offset < rows; offset += kAttentionTile) {
      const int tile = std::min(rows - offset, kAttentionTile);
      const dim3 grid(splits, tile, (heads + 7) / 8);
      if (fuse) {
        fp8_mla_kernel<L, Draft, Fp8Pass::Inline>
            <<<grid, 128, 0, stream>>>(b, selection, offset, w.absorbed, heads, w.stats, w.partial);
      } else {
        fp8_mla_kernel<L, Draft>
            <<<grid, 128, 0, stream>>>(b, selection, offset, w.absorbed, heads, w.stats, w.partial);
      }
      DGPP_CUDA_OK(cudaGetLastError());
      merge_kernel<L, Draft, 32><<<dim3(heads, tile), L / 4, 0, stream>>>(
          b.pos, selection, offset, heads, sink, w.stats, w.partial, splits, w.centers, rows);
      DGPP_CUDA_OK(cudaGetLastError());
    }
    return;
  }
  if constexpr (!Draft && L == 512) {
    if (rows >= 17 && heads == 16 && selection.window && selection.window <= 512) {
      // The 16-row partial buffer already holds 8 MiB for this geometry.
      constexpr int tile_limit = 128;
      static_assert(sizeof(WindowRecord) * tile_limit <=
                    kAttentionTile * 16 * kWindowSplits * 512 * sizeof(float));
      auto* weight = reinterpret_cast<WindowRecord*>(w.partial);
      for (int offset = 0; offset < rows; offset += tile_limit) {
        int tile = std::min(rows - offset, tile_limit);
        window_qk_kernel<<<dim3(splits, tile), 128, 0, stream>>>(b, selection, offset, w.absorbed,
                                                                 weight);
        DGPP_CUDA_OK(cudaGetLastError());
        window_pv_kernel<<<dim3(4, tile), 128, 0, stream>>>(
            b, selection, offset, static_cast<const float*>(sink), weight, w.centers);
        DGPP_CUDA_OK(cudaGetLastError());
      }
      return;
    }
  }
  for (int offset = 0; offset < rows; offset += kAttentionTile) {
    const int tile = std::min(rows - offset, kAttentionTile);
    mla_kernel<L, Draft><<<dim3(splits, tile, (heads + 7) / 8), 128, 0, stream>>>(
        b, selection, offset, w.absorbed, heads, w.stats, w.partial);
    DGPP_CUDA_OK(cudaGetLastError());
    merge_kernel<L, Draft><<<dim3(heads, tile), L / 4, 0, stream>>>(
        b.pos, selection, offset, heads, sink, w.stats, w.partial, splits, w.centers, rows);
    DGPP_CUDA_OK(cudaGetLastError());
  }
}

}  // namespace

size_t cache_bytes(const Hy41TextConfig& cfg, int layer) {
  const size_t latent =
      cfg.fp8_kv ? cfg.kv_lora_rank + sizeof(float) : sizeof(B) * cfg.kv_lora_rank;
  return latent + sizeof(B) * (kRope + (cfg.is_swa_layer(layer) ? 0 : kIndex));
}

size_t attention_bytes(const Hy41TextConfig& cfg, int world, int rows, int64_t tokens) {
  const int blocks = int((tokens + kBlock - 1) / kBlock);
  return std::max(
      Workspace(cfg, cfg.num_attention_heads / world, rows, blocks, true, nullptr).bytes,
      Workspace(cfg, cfg.swa_num_attention_heads / world, rows, blocks, false, nullptr).bytes);
}

size_t dfly_attention_bytes(const Hy41TextConfig& cfg, int world, int rows) {
  return Workspace(cfg, cfg.num_attention_heads / world, rows, 0, false, nullptr, true).bytes;
}

namespace {
// Two BF16 values at a time. Replicate each sign-mantissa byte into
// both halves of a BF16 value and insert the two exponent codes using
// one integer addition. Only code 15 needs the row's escape table.
__device__ __forceinline__ uint4 expand_pairs(uint32_t lo, uint32_t hi, uint32_t exp,
                                              uint32_t base7, int col,
                                              const uint32_t* __restrict__ esc, uint32_t eb,
                                              uint32_t ee) {
  const uint32_t escapes = exp & (exp >> 1) & (exp >> 2) & (exp >> 3) & 0x11111111u;
  uint32_t b[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned x = __byte_perm(i < 2 ? lo : hi, 0, i % 2 ? 0x3322 : 0x1100) & 0x807f807fu;
    const unsigned e = exp >> (8 * i);
    const unsigned pair = ((e & 15u) | ((e & 0xf0u) << 12)) << 7;
    b[i] = x | (pair + (base7 | (base7 << 16)));
  }
  if (escapes) {
    for (unsigned i = eb; i < ee; ++i) {
      unsigned item = esc[i];
      int j = int(item >> 16) - col;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (j == 2 * r) b[r] = (b[r] & 0xffff0000u) | (item & 0xffffu);
        if (j == 2 * r + 1) b[r] = (b[r] & 0xffffu) | (item << 16);
      }
    }
  }
  return make_uint4(b[0], b[1], b[2], b[3]);
}

// The indexed layer has five independent products before its norm.
// Their K lengths and activation strides agree.
constexpr int kProducts = 5;
struct PackedGroup {
  MmaBf12Problem p[kProducts];
  int first[kProducts];
  int count;
};

#ifdef DGPP_HY41_STAGED_OUTPUT
#include "models/hy41/output_clock.cuh"
#endif
enum class PackedOp { Separate, LatentAndSwiGLU, Add, TimedAdd };

// Keep one packed 1,024-channel super-block per weight row in registers.
// Load small activation tiles directly into registers. For larger
// tiles share two asynchronous 256-channel buffers across the block.
// Each warp owns eight columns and all live rows. The unused rows in
// the second half of each A fragment are zero, with no shared loads.
#ifdef DGPP_HY41_INTERVAL
template <bool Direct, PackedOp Op = PackedOp::Separate, bool Ahead = false, int Columns = 32>
#else
template <bool Direct, PackedOp Op = PackedOp::Separate>
#endif
__global__ void packed_narrow_kernel(const __grid_constant__ PackedGroup g, int rows,
                                     const int64_t* pos, int threshold) {
  dgpp_pdl_preamble();
#ifndef DGPP_HY41_INTERVAL
  constexpr bool Ahead = false;
  constexpr int Columns = 32;
#endif
#ifdef DGPP_HY41_STAGED_OUTPUT
  OutputClock clock{};
  if constexpr (Op == PackedOp::TimedAdd) clock.start = OutputClock::now();
#endif
  constexpr bool paired = Op != PackedOp::Separate;
  constexpr bool input = Op == PackedOp::LatentAndSwiGLU;
  static_assert(!paired || Direct);
  const int lane = threadIdx.x & 31, r = lane / 4, t = lane % 4;
  int j = threadIdx.x / 32;
  if constexpr (!paired) {
    if constexpr (!Ahead) dgpp_pdl_wait();
    j = 0;
#pragma unroll
    for (int i = 1; i < kProducts; ++i)
      if (i < g.count && int(blockIdx.x) >= g.first[i]) j = i;
    // The second Q product is consumed only when selection is active.
    if constexpr (!Ahead)
      if (pos && j == 1 && !__any_sync(~0u, lane < rows && pos[lane] >= threshold)) return;
  }
  const auto& p = g.p[j];
  const auto& w = p.w;
  const int k = paired ? (input ? 3072 : 1536) : w.k;
  const int n0 =
      paired ? int(blockIdx.x) * 8 : (int(blockIdx.x) - g.first[j]) * Columns + threadIdx.x / 32 * 8;
  // The 16-column head-weight projection fills only half a CTA.
  const int n = paired ? n0 + r : min(n0 + r, w.n - 1);
  const uint32_t eb = w.rows[2 * n], ew = w.rows[2 * n + 1], ee = w.rows[2 * n + 2];
  const bool raw = ew & kBf12RawRow;
  const uint32_t base7 = (ew >> 23) << 7;
  const auto* pk = reinterpret_cast<const uint4*>(w.packed) + n * (k * 3 / 32);
  float sum[4] = {};
  extern __shared__ __align__(16) uint16_t sA[];
  auto stage = [&](int start) {
    if (start < w.k) {
      for (int i = threadIdx.x; i < rows * 32; i += blockDim.x) {
        auto* dst = sA + ((start / 256 % 2) * rows + i / 32) * 264 + (i % 32) * 8;
        const auto* src = p.act + (i / 32) * w.k + start + (i % 32) * 8;
        const unsigned addr = __cvta_generic_to_shared(dst);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(addr), "l"(src) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (!Direct && !Ahead) stage(0);
#pragma unroll 1
  for (int sb = 0; sb < k; sb += 1024) {
    // The 1536-wide output maps end with two steps and a half-width
    // exponent plane. A full super-block has four steps.
    const bool tail = paired && !input && sb == 1024;
    uint4 a[8], b[8], e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int u = (i / 2) * 8 + t * 2 + (i % 2);
      a[i] = pk[u];
      if (tail) {
        const uint2 pair = reinterpret_cast<const uint2*>(pk + 32)[u];
        e[i] = make_uint4(pair.x, pair.y, 0, 0);
      } else {
        b[i] = pk[32 + u];
        e[i] = pk[64 + u];
      }
    }
    // Only the immutable packed rows and descriptors may precede the
    // wait. The activations can still be in flight on the preceding edge.
    if constexpr (paired || Ahead)
      if (!sb) {
#ifdef DGPP_HY41_STAGED_OUTPUT
        if constexpr (Op == PackedOp::TimedAdd) clock.before = OutputClock::now();
#endif
        dgpp_pdl_wait();
        if constexpr (!Direct) stage(0);
#ifdef DGPP_HY41_STAGED_OUTPUT
        if constexpr (Op == PackedOp::TimedAdd) clock.after = OutputClock::now();
#endif
      }
    if (!tail) pk += 96;
#pragma unroll 1
    for (int s = 0; s < (tail ? 2 : 4); ++s) {
      // For a few rows the activation fits comfortably in L1. Issue
      // all eight fragment reads before using the first one. This
      // avoids waiting for twelve shared-memory refills at K=3072.
      uint4 live[8];
      if constexpr (Direct) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = sb + s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
          live[i] = r < rows ? *reinterpret_cast<const uint4*>(p.act + r * k + col)
                             : make_uint4(0, 0, 0, 0);
        }
      } else {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        stage(sb + (s + 1) * 256);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = sb + s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
        uint4 x;
        if constexpr (Direct)
          x = live[i];
        else
          x = r < rows ? *reinterpret_cast<const uint4*>(sA + (s % 2 * rows + r) * 264 + col % 256)
                       : make_uint4(0, 0, 0, 0);
        const uint4 sm = s < 2 ? a[i] : b[i];
        const uint32_t l = (s & 1) ? sm.z : sm.x, h = (s & 1) ? sm.w : sm.y;
        const uint32_t exp = bf12_gemv::word_of(e[i], s);
        const uint4 v = raw ? *reinterpret_cast<const uint4*>(w.raw + (ew & ~kBf12RawRow) * k + col)
                            : expand_pairs(l, h, exp, base7, col, w.esc, eb, ee);
        const uint32_t x0[] = {x.x, 0, x.y, 0}, x1[] = {x.z, 0, x.w, 0};
        const uint32_t v0[] = {v.x, v.y}, v1[] = {v.z, v.w};
        sink_tc::mma_bf16_16816(sum, x0, v0);
        sink_tc::mma_bf16_16816(sum, x1, v1);
      }
    }
  }
  const uint32_t bits = sink_tc::pack_bf16x2(sum[0], sum[1]);
  if constexpr (!paired) {
    if (n0 < w.n && r < rows)
      *reinterpret_cast<uint32_t*>(static_cast<B*>(p.out) + r * w.n + n0 + t * 2) = bits;
  } else {
    // One warp per matrix, all computing the same eight channels. Send
    // the rounded up or down product to its partner through shared memory.
    __shared__ uint32_t partner[32];
    if (j == (input ? 2 : 1)) partner[lane] = bits;
    __syncthreads();
    if (r >= rows) return;
    constexpr int width = input ? 384 : 768;
    B* dest = static_cast<B*>(g.p[0].out) + r * width + n0 + t * 2;
    if (input && j == 0) *reinterpret_cast<uint32_t*>(dest) = bits;
    if (j == (input ? 1 : 0)) {
      if constexpr (input) dest += rows * width;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float a = bf16_bits_to_float(B(bits >> (16 * i)));
        const float b = bf16_bits_to_float(B(partner[lane] >> (16 * i)));
        dest[i] = input ? swiglu_clamp(a, b, INFINITY) : float_to_bf16_bits(a + b);
      }
    }
#ifdef DGPP_HY41_STAGED_OUTPUT
    if constexpr (Op == PackedOp::TimedAdd) clock.save(pos);
#endif
  }
}

#ifdef DGPP_HY41_STAGED_OUTPUT
// Same grid, parameters and paired dot products as PackedOp::Add. During
// the latent reduction, load *both* packed super-blocks and reconstruct
// all the BF16 fragments. Each thread owns a column of this 48 KiB tile.
// No read of either activation is safe until the programmatic wait.
template <bool Timed>
__global__ void staged_output_kernel(const __grid_constant__ PackedGroup g, int rows,
                                     const int64_t* pos, int) {
  dgpp_pdl_preamble();
  OutputClock clock{};
  if constexpr (Timed) clock.start = OutputClock::now();
  constexpr int k = 1536, width = 768;
  const int lane = threadIdx.x & 31, r = lane / 4, t = lane % 4, j = threadIdx.x / 32;
  const auto& p = g.p[j];
  const auto& w = p.w;
  const int n0 = int(blockIdx.x) * 8, n = n0 + r;
  const uint32_t eb = w.rows[2 * n], ew = w.rows[2 * n + 1], ee = w.rows[2 * n + 2];
  const bool raw = ew & kBf12RawRow;
  const uint32_t base7 = (ew >> 23) << 7;
  const auto* pk = reinterpret_cast<const uint4*>(w.packed) + n * (k * 3 / 32);
  uint4 a[8], b[8], c[8], e[8];
  uint2 f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int u = (i / 2) * 8 + t * 2 + (i % 2);
    a[i] = pk[u];
    b[i] = pk[32 + u];
    e[i] = pk[64 + u];
    c[i] = pk[96 + u];
    f[i] = reinterpret_cast<const uint2*>(pk + 128)[u];
  }
  __shared__ uint4 decoded[6][8][64];
#pragma unroll 1
  for (int s = 0; s < 6; ++s) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
      const uint4 sm = s < 2 ? a[i] : s < 4 ? b[i] : c[i];
      const uint32_t l = (s & 1) ? sm.z : sm.x, h = (s & 1) ? sm.w : sm.y;
      const uint32_t exp =
          s < 4 ? bf12_gemv::word_of(e[i], s) : (s == 4 ? f[i].x : f[i].y);
      decoded[s][i][threadIdx.x] =
          raw ? *reinterpret_cast<const uint4*>(w.raw + (ew & ~kBf12RawRow) * k + col)
              : expand_pairs(l, h, exp, base7, col, w.esc, eb, ee);
    }
  }
  if constexpr (Timed) clock.before = OutputClock::now();
  dgpp_pdl_wait();
  if constexpr (Timed) clock.after = OutputClock::now();
  float sum[4] = {};
#pragma unroll 1
  for (int s = 0; s < 6; ++s) {
    uint4 live[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
      uint4 x = {};
      if (r < rows) {
        // Keep mutable loads after the wait even with a constant descriptor.
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "l"(p.act + r * k + col)
                     : "memory");
      }
      live[i] = x;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 x = live[i], v = decoded[s][i][threadIdx.x];
      const uint32_t x0[] = {x.x, 0, x.y, 0}, x1[] = {x.z, 0, x.w, 0};
      const uint32_t v0[] = {v.x, v.y}, v1[] = {v.z, v.w};
      sink_tc::mma_bf16_16816(sum, x0, v0);
      sink_tc::mma_bf16_16816(sum, x1, v1);
    }
  }
  const uint32_t bits = sink_tc::pack_bf16x2(sum[0], sum[1]);
  // Reuse each producer's own retired fragment for the rounded partner.
  if (j == 1) decoded[0][0][threadIdx.x].x = bits;
  __syncthreads();
  if (r >= rows || j != 0) return;
  const uint32_t partner = decoded[0][0][32 + lane].x;
  B* dest = static_cast<B*>(g.p[0].out) + r * width + n0 + t * 2;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float left = bf16_bits_to_float(B(bits >> (16 * i)));
    const float right = bf16_bits_to_float(B(partner >> (16 * i)));
    dest[i] = float_to_bf16_bits(left + right);
  }
  if constexpr (Timed) clock.save(pos);
}
#endif

// A warp per projection, in the same lane and channel order as Add.
// Expand the first 1,024 channels in registers while the latent sum
// travels. Only the 512-channel tail uses shared memory. A full 48 KiB
// tile delays the last blocks until the reduction has already finished.
template <bool Timed>
__global__ void hybrid_packed_narrow_kernel(const __grid_constant__ PackedGroup g, int rows,
                                            const int64_t* pos, int) {
  dgpp_pdl_preamble();
#ifdef DGPP_HY41_STAGED_OUTPUT
  OutputClock clock{};
  if constexpr (Timed) clock.start = OutputClock::now();
#else
  static_assert(!Timed);
#endif
  constexpr int k = 1536, width = 768;
  const int lane = threadIdx.x & 31, r = lane / 4, t = lane % 4, j = threadIdx.x / 32;
  const auto& p = g.p[j];
  const auto& w = p.w;
  const int n0 = int(blockIdx.x) * 8, n = n0 + r;
  const uint32_t eb = w.rows[2 * n], ew = w.rows[2 * n + 1], ee = w.rows[2 * n + 2];
  const uint32_t base7 = (ew >> 23) << 7;
  const auto* pk = reinterpret_cast<const uint4*>(w.packed) + n * (k * 3 / 32);
  auto decode = [&](uint4 sm, uint32_t exp, int s, int i) {
    const int col = s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
    if (ew & kBf12RawRow)
      return *reinterpret_cast<const uint4*>(w.raw + (ew & ~kBf12RawRow) * k + col);
    const uint32_t l = (s & 1) ? sm.z : sm.x, h = (s & 1) ? sm.w : sm.y;
    uint4 v = expand_pairs(l, h, exp, base7, col, w.esc, 0, 0);
    // Unroll the fragments, never the sparse escape scan. Select the
    // relevant half of one word even when multiple columns are escaped.
    if (exp & (exp >> 1) & (exp >> 2) & (exp >> 3) & 0x11111111u) {
#pragma unroll 1
      for (uint32_t u = eb; u < ee; ++u) {
        const uint32_t item = w.esc[u], d = (item >> 16) - uint32_t(col);
        const uint32_t shift = (d & 1u) * 16, mask = ~(0xffffu << shift);
        const uint32_t bits = (item & 0xffffu) << shift;
        if (d / 2 == 0) v.x = (v.x & mask) | bits;
        if (d / 2 == 1) v.y = (v.y & mask) | bits;
        if (d / 2 == 2) v.z = (v.z & mask) | bits;
        if (d / 2 == 3) v.w = (v.w & mask) | bits;
      }
    }
    return v;
  };
  uint4 a[8], b[8], c[8], e[8];
  uint2 f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int u = (i / 2) * 8 + t * 2 + (i % 2);
    c[i] = pk[96 + u];
    f[i] = reinterpret_cast<const uint2*>(pk + 128)[u];
    a[i] = pk[u];
    b[i] = pk[32 + u];
    e[i] = pk[64 + u];
  }
  __shared__ uint4 tail[2][8][64];
#pragma unroll 1
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      tail[s][i][threadIdx.x] = decode(c[i], s ? f[i].y : f[i].x, s + 4, i);
  }
  uint4 head[4][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    // Retire a, b, e together for this column before expanding the next.
#pragma unroll
    for (int s = 0; s < 4; ++s)
      head[s][i] = decode(s < 2 ? a[i] : b[i], bf12_gemv::word_of(e[i], s), s, i);
  }
#ifdef DGPP_HY41_STAGED_OUTPUT
  if constexpr (Timed) clock.before = OutputClock::now();
#endif
  // Before this point the only global reads are immutable weight data.
  // Keep both mutable activation loads below the wait even when the
  // compiler can deduce the address from the launch parameters.
  dgpp_pdl_wait();
#ifdef DGPP_HY41_STAGED_OUTPUT
  if constexpr (Timed) clock.after = OutputClock::now();
#endif
  float sum[4] = {};
#pragma unroll
  for (int s = 0; s < 6; ++s) {
    uint4 live[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int col = s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
      uint4 x = {};
      if (r < rows) {
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                     : "l"(p.act + r * k + col)
                     : "memory");
      }
      live[i] = x;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 x = live[i], v = s < 4 ? head[s][i] : tail[s - 4][i][threadIdx.x];
      const uint32_t x0[] = {x.x, 0, x.y, 0}, x1[] = {x.z, 0, x.w, 0};
      const uint32_t v0[] = {v.x, v.y}, v1[] = {v.z, v.w};
      sink_tc::mma_bf16_16816(sum, x0, v0);
      sink_tc::mma_bf16_16816(sum, x1, v1);
    }
  }
  // Round the two products separately before adding. Each producer
  // reuses its own last-use storage, then shares it with the other warp.
  const uint32_t bits = sink_tc::pack_bf16x2(sum[0], sum[1]);
  if (j == 1) tail[0][0][threadIdx.x].x = bits;
  __syncthreads();
  if (r >= rows || j != 0) return;
  const uint32_t partner = tail[0][0][32 + lane].x;
  B* dest = static_cast<B*>(g.p[0].out) + r * width + n0 + t * 2;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float left = bf16_bits_to_float(B(bits >> (16 * i)));
    const float right = bf16_bits_to_float(B(partner >> (16 * i)));
    dest[i] = float_to_bf16_bits(left + right);
  }
#ifdef DGPP_HY41_STAGED_OUTPUT
  if constexpr (Timed) clock.save(pos);
#endif
}

void launch_packed(const PackedGroup& g, int blocks, int rows, const int64_t* pos, int threshold,
                   cudaStream_t stream) {
  if (rows <= 4 && g.p[0].w.k <= 3072)
    packed_narrow_kernel<true><<<blocks, 128, 0, stream>>>(g, rows, pos, threshold);
  else
    packed_narrow_kernel<false>
        <<<blocks, 128, 2 * 264 * rows * sizeof(B), stream>>>(g, rows, pos, threshold);
  DGPP_CUDA_OK(cudaGetLastError());
}

template <bool Draft>
void run_attention(const Hy41TextConfig& cfg, int world, int layer, const Weights& weights,
                   int rows, int req, const int32_t* req_ids, const int64_t* pos,
                   const int32_t* tables, int total_blocks, const uint8_t* history, uint8_t* cache,
                   uint8_t* workspace, const B* x, B* y, CublasLtGemm& gemm, void* gemm_ws,
                   size_t gemm_ws_bytes, cudaStream_t stream, int32_t* group_ids,
                   const int32_t* mrope, int32_t* paged_groups, int depth,
                   const int32_t* draft_groups, const AttentionGather* gather) {
  if (rows == 0) return;
  const bool sparse = !Draft && !cfg.is_swa_layer(layer);
  const int heads =
      (sparse || Draft ? cfg.num_attention_heads : cfg.swa_num_attention_heads) / world;
  const int latent = cfg.kv_lora_rank, hidden = cfg.hidden_size, qa = cfg.q_lora_rank;
  const int prior = cfg.index_topk / kGroup - 1;
  if (qa > 1024) throw std::invalid_argument("Hy4.1: q_lora_rank exceeds 1024");
  if (latent != 128 && latent != 512)
    throw std::invalid_argument("Hy4.1: kv_lora_rank must be 128 or 512");
  Workspace w(cfg, heads, rows, total_blocks, sparse, workspace, Draft);
  const Batch b{req,
                req_ids,
                pos,
                tables,
                total_blocks,
                Draft ? w.kv : reinterpret_cast<B*>(cache),
                reinterpret_cast<const B*>(history),
                int(kBlock * cache_bytes(cfg, layer) / sizeof(B)),
                latent + kRope,
                cfg.fp8_kv,
                mrope,
                depth};
  if (group_ids) w.groups = group_ids;
  const Frequencies freq(sparse || Draft ? cfg.rope_theta : cfg.swa_rope_theta);
  struct Product {
    const char* name;
    B* destination;
    int width;
  };
  // Packed decode streams all independent projections at a dependency
  // boundary together. Missing companions and wide rows take the ordinary
  // per-matrix path, with the same BF16 tensor-core reduction.
  const bool narrow = rows <= 8 && !weights.packed.empty();
  // At TP4 the sliding gate and output projections each expand to
  // 24 MiB. Consume them in halves that fit alongside activations in L2.
  const size_t projection_ws = rows >= 65 && !sparse && !Draft && heads == 16 && hidden == 3072
                                   ? std::min<size_t>(gemm_ws_bytes, 12u << 20)
                                   : gemm_ws_bytes;
  auto project = [&](const B* act, int k, std::initializer_list<Product> products,
                     bool score_query = false) {
    const bool packed8 = narrow && k % 1024 == 0;
    if ((products.size() > 1 || packed8) && products.size() <= kProducts &&
        !weights.packed.empty()) {
      PackedGroup g{};
      int blocks = 0;
      bool complete = packed8;
      for (const auto& p : products) {
        const auto m = weights.companion(p.name);
        if (m.n != p.width || m.k != k || !mma_gemv_bf12_multi_accepts(m, act, k, rows)) break;
        complete &= (m.n % 8 == 0);
        g.first[g.count] = blocks;
        g.p[g.count++] = {act, m, p.destination};
        blocks += (m.n + 31) / 32;
      }
      if (size_t(g.count) == products.size()) {
        if (complete) {
          launch_packed(g, blocks, rows, score_query ? b.pos : nullptr, (prior + 1) * kGroup,
                        stream);
          return;
        }
        if (g.count <= kMmaBf12MaxProblems) {
          launch_mma_gemv_bf12_multi(g.p, g.count, false, k, rows, k, stream);
          return;
        }
      }
    }
    for (const auto& p : products)
      linear(weights, p.name, act, p.destination, rows, p.width, k, GemmOut::BF16, gemm, gemm_ws,
             projection_ws, stream);
  };
  const Product low_q{"self_attn.q_a_proj.weight", w.qa, qa};
  const Product low_kv{"self_attn.kv_a_proj_with_mqa.weight", w.kv, latent + kRope};
  const Product gate{"self_attn.linear_gate.weight", w.gate, heads * kHead};
  const Product high_q{"self_attn.q_b_proj.weight", w.q, heads * kHead};
  const bool together = sparse && narrow && hidden % 1024 == 0;
  const bool split = gather && world == 4 && hidden == 3072 && qa == 1024 && latent == 512 &&
                     gather->begin(weights, x, rows, gate.width, w.qa, w.kv, w.token_keys,
                                   w.weights, w.gate, stream,
                                   size_t(heads) * (kNope + kHead) * latent * sizeof(B));
  if (!split) {
    if (together) {
      project(
          x, hidden,
          {low_q,
           low_kv,
           {"self_attn.compressed_indexer.token_key_projection.weight", w.token_keys, kIndex},
           {"self_attn.compressed_indexer.head_weight_projection.weight", w.weights, kIndexHeads},
           gate});
    } else if (sparse) {
      project(
          x, hidden,
          {low_q,
           low_kv,
           {"self_attn.compressed_indexer.token_key_projection.weight", w.token_keys, kIndex},
           {"self_attn.compressed_indexer.head_weight_projection.weight", w.weights, kIndexHeads}});
    } else {
      project(x, hidden, {low_q, low_kv, gate});
    }
  }
  norm_append_kernel<Draft><<<dim3(rows, sparse ? 3 : 2), 128, 0, stream>>>(
      b, w.qa, qa, weights["self_attn.q_a_layernorm.weight"], w.kv,
      weights["self_attn.kv_a_layernorm.weight"], w.token_keys,
      sparse ? weights["self_attn.compressed_indexer.token_key_norm.weight"] : nullptr, freq,
      cfg.rms_norm_eps);
  DGPP_CUDA_OK(cudaGetLastError());

  // Start streaming O during Q-B on the narrow verification path.
  // Only the read moves. The product still consumes the gated values.
  auto read_output = [&] {
    const auto out = weights.companion("self_attn.o_proj.weight");
    if (!out.packed) return;
    auto& reads = *gather->reads;
    reads.open_window(stream, std::min<size_t>(reads.default_window_bytes(), 8u << 20),
                      reads.layer_rate());
    reads.add_isolated(out.packed, bf12_packed_bytes(out.n, out.k));
  };
  const bool early_output = split && gather->key_value && gather->reads && gather->reads->enabled();
  if (early_output) read_output();
  if (sparse) {
    project(
        w.qa, qa,
        {high_q,
         {"self_attn.compressed_indexer.query_projection.weight", w.index_q, kIndexHeads * kIndex}},
        true);
    const Compressor comp{weights.f("self_attn.compressed_indexer.key_value_projection.weight"),
                          weights.f("self_attn.compressed_indexer.key_gate_projection.weight"),
                          weights.f("self_attn.compressed_indexer.intra_group_ape"),
                          weights.f("self_attn.compressed_indexer.key_norm.weight")};
    pool_kernel<<<rows, 512, 0, stream>>>(b, comp, freq, cfg.rms_norm_eps);
    DGPP_CUDA_OK(cudaGetLastError());
  } else {
    project(w.qa, qa, {high_q});
  }
  const int rotations = heads + (sparse ? kIndexHeads : 0);
  rotate_queries_kernel<Draft>
      <<<dim3((rotations + 3) / 4, rows), 128, 0, stream>>>(w.q, heads, w.index_q, b, freq, prior);
  DGPP_CUDA_OK(cudaGetLastError());

  if (sparse && prior > 0) {
    for (int offset = 0; offset < rows; offset += kScoreTile) {
      const int tile = std::min(rows - offset, kScoreTile);
      const int stripes = std::min((total_blocks + 3) / 4, std::max(4, 128 / tile));
      index_scores_kernel<<<dim3(stripes, tile), 128, 0, stream>>>(b, w.index_q, w.weights, offset,
                                                                   prior, w.keys, w.key_stride);
      DGPP_CUDA_OK(cudaGetLastError());
      ordered_groups_kernel<<<tile, 512, 0, stream>>>(w.keys, w.key_stride, b.pos + offset, prior,
                                                      w.groups + offset * prior);
      DGPP_CUDA_OK(cudaGetLastError());
    }
    if (paged_groups) {
      save_groups_kernel<<<rows, 128, 0, stream>>>(b, w.groups, prior, paged_groups);
      DGPP_CUDA_OK(cudaGetLastError());
    }
  }

  if (sparse && !together && !split) project(x, hidden, {gate});
  // The output weights are independent of the attention result. Bring
  // their first tiles into L2 during absorption and MLA. Wide indexed
  // batches use that bandwidth for latent pages. Sliding attention has
  // a second opening when it switches to the tiled PV kernel at row 17.
  const bool read_ahead = Draft ? rows <= 4 : rows <= 8 || (!sparse && rows >= 17);
  if (split && read_ahead && !early_output && gather->reads && gather->reads->enabled())
    read_output();
  const B* kv_b = weights["self_attn.kv_b_proj.weight"];
  if (rows <= 16) {
    absorb_narrow_kernel<<<dim3(latent / 32, heads), 128, 0, stream>>>(w.q, kv_b, w.absorbed, rows,
                                                                       heads, latent);
    DGPP_CUDA_OK(cudaGetLastError());
  } else {
    dsa_absorb_q(w.q, kv_b, w.absorbed, rows, heads, kNope, kHead, latent, stream, kRope);
  }
  const Selection sel{Draft ? draft_groups : w.groups, prior,
                      sparse || Draft ? 0 : cfg.sliding_window, depth};
  const void* sink = weights.addresses.at("self_attn.learnable_sink_param");
  if (latent == 512)
    attend<512, Draft>(b, sel, heads, rows, sink, w, stream);
  else
    attend<128, Draft>(b, sel, heads, rows, sink, w, stream);
  if (split) gather->join(stream);
  if (rows <= 8 && latent == 512) {
    vout_stage_kernel<<<dim3(kHead / kValueColumns, heads), 64, value_smem(rows), stream>>>(
        reinterpret_cast<B*>(w.centers), kv_b, w.gate, w.q, rows, heads);
    DGPP_CUDA_OK(cudaGetLastError());
  } else if (rows <= 16) {
    vout_narrow_kernel<<<dim3(kHead / 32, heads), 128, 0, stream>>>(
        reinterpret_cast<B*>(w.centers), kv_b, w.gate, w.q, rows, heads, latent);
    DGPP_CUDA_OK(cudaGetLastError());
  } else {
    dsa_vout_gemm(w.centers, kv_b, w.q, rows, heads, kNope, kHead, latent, stream);
    const int n = rows * heads * kHead;
    gate_kernel<<<(n + 255) / 256, 256, 0, stream>>>(w.q, w.gate, n);
    DGPP_CUDA_OK(cudaGetLastError());
  }
  if (split && gather->key_value) gather->key_value->join(stream);
  project(w.q, heads * kHead, {{"self_attn.o_proj.weight", y, hidden}});
}

}  // namespace

#ifdef DGPP_HY41_INTERVAL
#include "interval_math.cuh"
#ifdef DGPP_HY41_TILES
#include "relay_projection.cuh"
#endif
#endif

#ifdef DGPP_HY41_STAGED_OUTPUT
// The graph experiment substitutes just the function on the captured
// node. Return the exact owner addresses to identify its two readers.
extern "C" bool hy41_stage_output(cudaKernelNodeParams* h, int rows, const void** weights) {
  if (h->func != reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::Add>) ||
      !h->kernelParams || h->extra || h->gridDim.x != 96 || h->blockDim.x != 64 ||
      h->gridDim.y != 1 || h->gridDim.z != 1 || h->blockDim.y != 1 || h->blockDim.z != 1 ||
      h->sharedMemBytes || rows < 1 || rows > 4 || *static_cast<int*>(h->kernelParams[1]) != rows)
    return false;
  const auto& g = *static_cast<const PackedGroup*>(h->kernelParams[0]);
  if (g.count != 2 || !g.p[0].out) return false;
  for (int i = 0; i < 2; ++i) {
    const auto& p = g.p[i];
    if (p.w.n != 768 || p.w.k != 1536 || !p.w.packed || !p.w.rows || !p.act) return false;
    weights[i] = p.w.packed;
  }
  h->func = reinterpret_cast<void*>(staged_output_kernel<false>);
  return true;
}

extern "C" void hy41_time_output(cudaKernelNodeParams* h, bool staged) {
  h->func = staged ? reinterpret_cast<void*>(staged_output_kernel<true>)
                   : reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::TimedAdd>);
}

extern "C" void hy41_hybrid_output(cudaKernelNodeParams* h, bool timed) {
  h->func = timed ? reinterpret_cast<void*>(hybrid_packed_narrow_kernel<true>)
                  : reinterpret_cast<void*>(hybrid_packed_narrow_kernel<false>);
}
#endif

void paired_products(const MmaBf12Problem* products, int count, int rows, cudaStream_t stream,
                     bool predecode) {
  if (!products || (count != 2 && count != 3) || rows < 1 || rows > 8 || !products[0].out)
    throw std::invalid_argument("Hy4.1: invalid packed projection group");
  PackedGroup g{};
  g.count = count;
  for (int i = 0; i < count; ++i) {
    const auto& p = products[i];
    if (!p.act || p.w.n != (count == 3 ? 384 : 768) || p.w.k != (count == 3 ? 3072 : 1536) ||
        !mma_gemv_bf12_multi_accepts(p.w, p.act, p.w.k, rows))
      throw std::invalid_argument("Hy4.1: invalid owner projection");
    g.p[i] = p;
  }
#ifdef DGPP_HY41_STAGED_OUTPUT
  // The controlled replay always starts from the original Add node
  // and selects its alternatives on cloned graphs.
  predecode = false;
#endif
  if (count == 3)
    packed_narrow_kernel<true, PackedOp::LatentAndSwiGLU>
        <<<384 / 8, 96, 0, stream>>>(g, rows, nullptr, 0);
  else if (predecode && rows <= 4)
    hybrid_packed_narrow_kernel<false><<<768 / 8, 64, 0, stream>>>(g, rows, nullptr, 0);
  else
    packed_narrow_kernel<true, PackedOp::Add><<<768 / 8, 64, 0, stream>>>(g, rows, nullptr, 0);
  DGPP_CUDA_OK(cudaGetLastError());
}

bool narrow_products(const MmaBf12Problem* products, int count, int rows, cudaStream_t stream) {
  if (rows < 1 || rows > 8 || count < 1 || count > kProducts) return false;
  PackedGroup g{};
  int blocks = 0;
  for (int i = 0; i < count; ++i) {
    const auto& p = products[i];
    if (p.w.k % 1024 || p.w.n % 8 || !mma_gemv_bf12_multi_accepts(p.w, p.act, p.w.k, rows))
      return false;
    g.first[i] = blocks;
    g.p[g.count++] = p;
    blocks += (p.w.n + 31) / 32;
  }
  launch_packed(g, blocks, rows, nullptr, 0, stream);
  return true;
}

void attention(const Hy41TextConfig& cfg, int world, int layer, const Weights& weights, int rows,
               int req, const int32_t* req_ids, const int64_t* pos, const int32_t* tables,
               int total_blocks, uint8_t* cache, uint8_t* workspace, const B* x, B* y,
               CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes, cudaStream_t stream,
               int32_t* group_ids, const int32_t* mrope, int32_t* paged_groups,
               const AttentionGather* gather) {
  run_attention<false>(cfg, world, layer, weights, rows, req, req_ids, pos, tables, total_blocks,
                       cache, cache, workspace, x, y, gemm, gemm_ws, gemm_ws_bytes, stream,
                       group_ids, mrope, paged_groups, 0, nullptr, gather);
}

void dfly_attention(const Hy41TextConfig& cfg, int world, const Weights& weights, int batch,
                    int depth, const int32_t* req_ids, const int64_t* anchors,
                    const int32_t* tables, int total_blocks, const uint8_t* cache,
                    const int32_t* groups, const int32_t* mrope, uint8_t* workspace, const B* x,
                    B* y, CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes,
                    cudaStream_t stream, const AttentionGather* gather) {
  if (batch < 0 || depth < 1 || depth > 7)
    throw std::invalid_argument("Hy4.1: invalid draft batch or depth");
  // Layer zero has the same indexed page geometry as all tapped layers.
  run_attention<true>(cfg, world, 0, weights, batch * depth, 0, req_ids, anchors, tables,
                      total_blocks, cache, nullptr, workspace, x, y, gemm, gemm_ws, gemm_ws_bytes,
                      stream, nullptr, mrope, nullptr, depth, groups, gather);
}

}  // namespace dgpp::hy41
