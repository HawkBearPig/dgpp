#include <algorithm>
#include <limits>
#include <math_constants.h>
#include <optional>
#include <stdexcept>
#include <string>

#include "common/bf16_residency.hpp"
#include "common/cuda_check.hpp"
#include "kernels/add_rmsnorm.hpp"
#include "kernels/bf12_gemv.cuh"
#include "kernels/dflash2.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_activation.cuh"
#include "kernels/moe_launch.hpp"
#include "kernels/pdl.cuh"
#include "kernels/pick.hpp"
#include "kernels/sink_attn_tc.cuh"
#include "models/hy41/attention.hpp"
#include "models/hy41/dfly.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/projections.hpp"
#include "models/hy41/verify.hpp"

namespace dgpp::hy41 {
namespace {
constexpr int threads = 256;
constexpr int scan_blocks(int vocab) {
  return std::min(32, (vocab + 2047) / 2048);
}
struct Candidate {
  float score;
  int id;
};

// The tail excludes the winning entry, in units of its exponential.
// Keeping it separately avoids cancellation on very confident drafts.
struct Summary {
  Candidate best;
  float second, tail, base, other;
};

struct Scratch {
  uint8_t* base;
  size_t used = 0, bytes = 0;
  template <class T>
  T* take(size_t count) {
    T* ptr = base ? reinterpret_cast<T*>(base + used) : nullptr;
    used = (used + count * sizeof(T) + 255) & ~size_t(255);
    bytes = std::max(bytes, used);
    return ptr;
  }

  B *x, *pair, *gate, *up, *act, *residual, *partial, *delta, *low, *table;
  uint8_t* attention;
  float *logits, *scores;
  int32_t* winners;
  Candidate* candidates;
  Summary* summaries;

  Scratch(const Hy41TextConfig& c, int world, int batch, uint8_t* data = nullptr) : base(data) {
    if (batch < 1 || batch > 65535 || c.dfly_depth < 1 || c.dfly_depth > 7 || world < 1 ||
        world > kPickMaxWorld || c.vocab_size % world || c.dfly_intermediate_size % world ||
        c.dfly_mask_token_id < 0 || c.dfly_mask_token_id >= c.vocab_size)
      throw std::invalid_argument("Hy4.1: invalid DFly geometry");
    const size_t rows = size_t(batch) * c.dfly_depth, hidden = rows * c.hidden_size;
    const size_t inter =
        std::max(rows * (c.dfly_intermediate_size / world), size_t(batch) * c.dfly_correction_size);
    x = take<B>(hidden);
    pair = take<B>(2 * size_t(batch) * c.hidden_size);
    gate = take<B>(std::max(inter, hidden));
    up = take<B>(inter);
    act = take<B>(inter);
    // Keep only normalized hidden rows and the shared MLP workspace
    // live across the transition from decoder layers to the head.
    const size_t trunk = used;
    residual = take<B>(hidden);
    partial = take<B>(hidden);
    attention = take<uint8_t>(dfly_attention_bytes(c, world, int(rows)));
    used = trunk;
    logits = take<float>(rows * (c.vocab_size / world));
    delta = take<B>(size_t(batch) * (c.vocab_size / world));
    low = take<B>(size_t(batch) * c.dfly_rank);
    winners = take<int32_t>(batch);
    scores = take<float>(batch);
    const size_t blocks = scan_blocks(c.vocab_size / world);
    const size_t scan = used;
    candidates = take<Candidate>(batch * blocks);
    if (c.nvfp4_experts && VerifyPolicy::enabled(world, batch, c.dfly_depth)) {
      const size_t end = used;
      used = scan;
      summaries = take<Summary>(blocks);
      used = std::max(end, used);
    } else {
      summaries = nullptr;
    }
    table = take<B>(dflash2_topk_table_elems(batch, 1, world));
  }
};

__device__ float f(B x) {
  return bf16_bits_to_float(x);
}
__device__ B b(float v) {
  return float_to_bf16_bits(v);
}

__device__ float warp_sum(float v) {
#pragma unroll
  for (int j = 16; j; j >>= 1) v += __shfl_xor_sync(0xffffffff, v, j);
  return v;
}

__device__ float sum(float v) {
  __shared__ float part[threads / 32];
  const int lane = threadIdx.x % 32;
  v = warp_sum(v);
  if (!lane) part[threadIdx.x / 32] = v;
  __syncthreads();
  return warp_sum(lane < threads / 32 ? part[lane] : 0.f);
}

// The compact gather concatenates rank-major quarters. A one-request
// batch is already in projection order. Other batches need a transpose
// of complete quarters, with eight BF16 elements copied together.
__global__ void order_columns(const uint4* parts, uint4* full, int batch, int width) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * threads + threadIdx.x;
  if (i >= batch * width) return;
  const int row = i / width, col = i % width, quarter = width / 4;
  full[i] = parts[((col / quarter) * batch + row) * quarter + col % quarter];
}

// Fusion reads [anchor embedding, accepted target hidden]. Each correction
// instead reads [draft hidden at this slot, previous winner embedding].
// Address the last committed token through the current block table so a
// rollback never pairs the new bonus token with rejected hidden rows.
template <bool Fusion, bool AllSlots = false>
__global__ void prepare_pair(const int32_t* reqs, const int64_t* anchors, const int64_t* bonus,
                             const int32_t* winners, const int32_t* tables, int blocks,
                             const B* hidden, const B* embed, const B* hnorm, const B* enorm,
                             B* pair, int width, int depth, int step, float eps, B* slots = nullptr) {
  dgpp_pdl_wait();
  const int i = blockIdx.x;
  const bool token = blockIdx.y == (Fusion || AllSlots ? 0 : 1);
  const int slot = AllSlots ? int(blockIdx.y) - 1 : step;
  B* dst;
  if constexpr (AllSlots)
    dst = token ? pair + i * width : slots + (slot * int(gridDim.x) + i) * width;
  else
    dst = pair + (2 * i + blockIdx.y) * width;
  if (anchors[i] <= 0) {
    for (int c = threadIdx.x; c < width; c += threads) dst[c] = 0;
    return;
  }
  const B* src;
  if (token) {
    const int id = step ? winners[i] : int(bonus[i]);
    src = embed + size_t(id) * width;
  } else if constexpr (Fusion) {
    const int pos = int(anchors[i] - 1);
    const int block = tables[reqs[i] * blocks + pos / kBlock];
    src = hidden + size_t(block * kBlock + pos % kBlock) * width;
  } else {
    src = hidden + (i * depth + slot) * width;
  }
  const B* scale = token ? enorm : hnorm;
  float sq = 0;
  for (int c = threadIdx.x; c < width; c += threads) sq += f(src[c]) * f(src[c]);
  const float inv = rsqrtf(sum(sq) / width + eps);
  for (int c = threadIdx.x; c < width; c += threads)
    dst[c] = b(f(b(f(src[c]) * inv)) * f(scale[c]));
}

constexpr int kHidden = 3072, kQuarter = kHidden / 4;

// Each warp computes eight gate or up channels with the fragment order of
// packed_narrow_kernel. Step zero shares the first three BF12 superblocks
// across all three slots. At the exact boundary between hidden and token,
// keep both future slots' FP32 accumulators. Each resumes with the winning
// embedding in the same MMA chain, without adding separately rounded dots.
template <bool First>
__global__ void correction_swiglu(const __grid_constant__ DFlyCorrection tile, int batch, int step,
                                  B* activation) {
  dgpp_pdl_wait();
  const int which = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, t = lane % 4;
  const auto& w = which ? tile.up : tile.gate;
  const int n0 = int(blockIdx.x) * 8, n = n0 + r, dst = n0 + t * 2;
  const uint32_t eb = w.rows[2 * n], ew = w.rows[2 * n + 1], ee = w.rows[2 * n + 2];
  constexpr int k = 2 * kHidden;
  const auto* packed = reinterpret_cast<const uint4*>(w.packed) + n * (k * 3 / 32);
  const B* raw = (ew & kBf12RawRow) ? w.raw + size_t(ew & ~kBf12RawRow) * k : nullptr;
  auto carry = [&](int row) {
    return reinterpret_cast<float2*>(tile.carry + (2 * row + which) * kQuarter + dst);
  };
  float acc[4] = {};
  if constexpr (!First) {
    if (r < batch) {
      const float2 x = *carry((step - 1) * batch + r);
      acc[0] = x.x;
      acc[1] = x.y;
    }
  }
#pragma unroll 1
  for (int sb = First ? 0 : kHidden; sb < k; sb += kBf12Super) {
    if constexpr (First) {
      if (sb == kHidden && r >= batch && r < 3 * batch)
        *carry(r - batch) = make_float2(acc[0], acc[1]);
    }
    const bool token = sb >= kHidden;
    const bool live = r < (token ? batch : 3 * batch);
    const auto* input = token ? tile.token_rows : tile.hidden_rows;
    const int start = r * kHidden + sb - (token ? kHidden : 0);
    const auto* pk = packed + (sb / kBf12Super) * (kBf12SuperBytes / sizeof(uint4));
    uint4 a[8], b[8], e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int u = (i / 2) * 8 + t * 2 + i % 2;
      a[i] = pk[u];
      b[i] = pk[32 + u];
      e[i] = pk[64 + u];
    }
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      uint4 x[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int j = s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
        x[i] = live ? *reinterpret_cast<const uint4*>(input + start + j) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // Descriptors, raw rows and escape columns use the full 6144-wide row.
        const int col = sb + s * 256 + (i / 2) * 64 + t * 16 + (i % 2) * 8;
        const uint4 sm = s < 2 ? a[i] : b[i];
        const uint32_t lo = (s & 1) ? sm.z : sm.x, hi = (s & 1) ? sm.w : sm.y;
        const uint32_t exp = bf12_gemv::word_of(e[i], s);
        const uint4 v = raw ? *reinterpret_cast<const uint4*>(raw + col)
                            : bf12_gemv::expand_step(lo, hi, exp, ew >> 16, col, w.esc, eb, ee);
        const uint32_t x0[] = {x[i].x, 0, x[i].y, 0}, x1[] = {x[i].z, 0, x[i].w, 0};
        const uint32_t v0[] = {v.x, v.y}, v1[] = {v.z, v.w};
        sink_tc::mma_bf16_16816(acc, x0, v0);
        sink_tc::mma_bf16_16816(acc, x1, v1);
      }
    }
  }
  __shared__ uint32_t up[32];
  const uint32_t bits = sink_tc::pack_bf16x2(acc[0], acc[1]);
  if (which) up[lane] = bits;
  __syncthreads();
  if (which || r >= batch) return;
#pragma unroll
  for (int i = 0; i < 2; ++i)
    activation[r * kQuarter + dst + i] =
        swiglu_clamp(f(B(bits >> (16 * i))), f(B(up[lane] >> (16 * i))), CUDART_INF_F);
}

__global__ void fuse(const int64_t* anchors, const int64_t* bonuses, const B* embed, const B* gate,
                     const B* gate1, const B* gate2, const B* fused, B* residual, int mask,
                     int width, int depth) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, i = row / depth, step = row % depth;
  const int token = step || anchors[i] <= 0 ? mask : int(bonuses[i]);
  const B* w = step == 0 ? gate : step == 1 ? gate1 : gate2;
  for (int c = threadIdx.x; c < width; c += threads) {
    const B x = embed[size_t(token) * width + c];
    residual[row * width + c] = step < 3 ? b(f(x) + f(b(f(fused[i * width + c]) * f(w[c])))) : x;
  }
}

// The learned logit correction scale is applied before both the output
// projection and confidence head. Publish the BF16-rounded logit.
// The graph verifier applies sigmoid once when pricing each position.
__global__ void scale_confidence(const int32_t* req_ids, const int64_t* anchors, const B* x, B* low,
                                 const B* scales, const B* weight, const B* bias, int depth,
                                 int width, int rank, int step, float* confidence) {
  dgpp_pdl_wait();
  const int i = blockIdx.x, row = i * depth + step;
  float value = 0;
  for (int c = threadIdx.x; c < width; c += threads)
    value = fmaf(f(x[row * width + c]), f(weight[c]), value);
  for (int c = threadIdx.x; c < rank; c += threads) {
    B& y = low[i * rank + c];
    y = b(f(y) * f(scales[step]));
    value = fmaf(f(y), f(weight[width + c]), value);
  }
  const float logit = f(b(sum(value) + f(*bias)));
  if (!threadIdx.x) confidence[req_ids[i] * depth + step] = anchors[i] > 0 ? logit : 0.f;
}

__device__ Candidate better(Candidate a, Candidate other) {
  return other.score > a.score || (other.score == a.score && other.id < a.id) ? other : a;
}

__device__ Candidate warp_best(Candidate x) {
#pragma unroll
  for (int j = 16; j; j >>= 1)
    x = better(x, {__shfl_xor_sync(0xffffffff, x.score, j), __shfl_xor_sync(0xffffffff, x.id, j)});
  return x;
}

__device__ Summary empty_summary() {
  return {{-CUDART_INF_F, 0x7fffffff}, -CUDART_INF_F, 0.f, -CUDART_INF_F, -CUDART_INF_F};
}

__device__ Summary combine(Summary a, Summary b) {
  if (better(a.best, b.best).id == b.best.id) {
    const auto tmp = a;
    a = b;
    b = tmp;
  }
  if (b.best.id == 0x7fffffff) return a;
  a.second = fmaxf(a.second, b.best.score);
  a.tail += (1.f + b.tail) * __expf(b.best.score - a.best.score);
  a.other = fmaxf(a.other, fmaxf(b.base, b.other));
  return a;
}

__device__ Summary warp_summary(Summary x) {
#pragma unroll
  for (int j = 16; j; j >>= 1) {
    const auto peer = [=](auto v) { return __shfl_xor_sync(0xffffffff, v, j); };
    x = combine(x, {{peer(x.best.score), peer(x.best.id)}, peer(x.second), peer(x.tail),
                    peer(x.base), peer(x.other)});
  }
  return x;
}

// Same canonical winner and BF16 rounding as corrected_best. The
// additional statistics are gathered in the same vocabulary read.
__global__ void scalar_scan(const float* logits, const B* delta, int vocab, Summary* blocks) {
  dgpp_pdl_wait();
  __shared__ Summary local[threads / 32];
  const int lane = threadIdx.x % 32;
  Summary x = empty_summary();
  for (int j = blockIdx.x * threads + threadIdx.x; j < vocab; j += gridDim.x * threads) {
    const float base = f(b(logits[j]));
    const float score = f(b(base + f(delta[j])));
    x = combine(x, {{score, j}, -CUDART_INF_F, 0.f, base, -CUDART_INF_F});
  }
  x = warp_summary(x);
  if (!lane) local[threadIdx.x / 32] = x;
  __syncthreads();
  if (threadIdx.x < 32) {
    x = warp_summary(lane < threads / 32 ? local[lane] : empty_summary());
    if (!lane) blocks[blockIdx.x] = x;
  }
}

// Disjoint rank slots in the existing BF16 fold. Four scores are
// already BF16. Round the tail once per shard. The token occupies
// three exact base-64 digits as in dflash2_topk_stage.
constexpr int kSummaryWords = 8;
__global__ void scalar_stage(const Summary* blocks, int count, int rank, int vocab, B* table) {
  dgpp_pdl_wait();
  const int lane = threadIdx.x;
  const Summary x = warp_summary(lane < count ? blocks[lane] : empty_summary());
  const int id = x.best.id + rank * vocab;
  const float words[] = {x.best.score, x.second, x.tail, x.base, x.other,
                         float(id & 63), float((id >> 6) & 63), float(id >> 12)};
  table[lane] = lane / kSummaryWords == rank ? b(words[lane % kSummaryWords]) : 0;
}

__global__ void scalar_publish(const B* table, const int64_t* anchors, const int32_t* req_ids,
                               int step, int32_t* winners, int32_t* dst, float* gaps,
                               DraftEvidence* evidence) {
  dgpp_pdl_wait();
  if (threadIdx.x) return;
  Summary x = empty_summary();
  float second = -CUDART_INF_F;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const B* row = table + r * kSummaryWords;
    const int id = int(f(row[5])) + (int(f(row[6])) << 6) + (int(f(row[7])) << 12);
    const float score = f(row[0]);
    second = fmaxf(second, fminf(x.best.score, score));
    x = combine(x, {{score, id}, f(row[1]), f(row[2]), f(row[3]), f(row[4])});
  }
  const int slot = req_ids[0] * VerifyPolicy::kDepth + step;
  winners[0] = x.best.id;
  dst[step] = anchors[0] > 0 ? x.best.id : -1;
  gaps[slot] = anchors[0] > 0 ? x.best.score - second : -1.f;
  evidence[slot] = {x.best.score - x.second, -__logf(fmaxf(x.tail, 1.e-16f)), x.base - x.other};
}

// A shortlist before correction can drop the true winner. Stream each
// rank's entire vocabulary exactly once and fold one candidate per rank.
// The shared target head produces FP32. DFly rounds it to BF16 before
// the BF16 correction, per dfly_enable_lm_head_fp32=false.
__global__ void corrected_best(const float* logits, const B* delta, int depth, int step, int vocab,
                               Candidate* candidates, int32_t* ids, float* scores) {
  dgpp_pdl_wait();
  __shared__ Candidate local[threads / 32];
  const int i = blockIdx.y, lane = threadIdx.x % 32;
  const auto* base = logits + size_t(i * depth + step) * vocab;
  const auto* adjustment = delta + size_t(i) * vocab;
  const Candidate none{-CUDART_INF_F, 0x7fffffff};
  Candidate x = none;
  for (int j = blockIdx.x * threads + threadIdx.x; j < vocab; j += gridDim.x * threads) {
    const float score = f(b(f(b(base[j])) + f(adjustment[j])));
    x = better(x, {score, j});
  }
  x = warp_best(x);
  if (!lane) local[threadIdx.x / 32] = x;
  __syncthreads();
  if (threadIdx.x < 32) {
    x = warp_best(lane < threads / 32 ? local[lane] : none);
    if (!lane && gridDim.x > 1) {
      candidates[i * gridDim.x + blockIdx.x] = x;
    } else if (!lane) {
      ids[i] = x.id;
      scores[i] = x.score;
    }
  }
}

__global__ void finish_best(const Candidate* candidates, int count, int32_t* ids, float* scores) {
  dgpp_pdl_wait();
  const int i = blockIdx.x, lane = threadIdx.x;
  const auto best =
      warp_best(lane < count ? candidates[i * count + lane] : Candidate{-CUDART_INF_F, 0x7fffffff});
  if (!lane) {
    ids[i] = best.id;
    scores[i] = best.score;
  }
}

// Each rank already contributed a corrected score in the disjoint
// winner table. Read the six 6-bit digits before this scratch is reused.
__device__ float shard_gap(const B* table) {
  float best = -CUDART_INF_F, second = -CUDART_INF_F;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    uint32_t bits = 0;
#pragma unroll
    for (int d = 0; d < 6; ++d)
      bits |= uint32_t(f(table[r * kDflash2TopkDigits + d])) << (6 * d);
    const float score = __uint_as_float(bits);
    second = fmaxf(second, fminf(best, score));
    best = fmaxf(best, score);
  }
  return best - second;
}

__global__ void publish(const int64_t* anchors, const int32_t* ids, int32_t* dst, int batch,
                        int step, int depth, const B* table, const int32_t* req_ids, float* gaps) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= batch) return;
  dst[i * depth + step] = anchors[i] > 0 ? ids[i] : -1;
  // Clear stale scalar observations on eager re-draft and batch replay.
  if (gaps) gaps[req_ids[i] * depth + step] = table && anchors[i] > 0 ? shard_gap(table) : -1.f;
}
}  // namespace

bool DFlyCorrection::run(const B* hidden, const int64_t* anchors, const int64_t* bonus,
                         const int32_t* winners, int batch, int step, B* activation,
                         cudaStream_t stream) const {
  // All hidden rows must fit in the first eight activation lanes.
  if (batch < 1 || batch > 8 / 3 || step < 0 || step >= 3) return false;
  for (const auto& w : {gate, up})
    if (w.k != 2 * kHidden || w.n != kQuarter ||
        !mma_gemv_bf12_multi_accepts(w, hidden_rows, w.k, batch))
      return false;
  prepare_pair<false, true><<<dim3(batch, step ? 1 : 4), threads, 0, stream>>>(
      nullptr, anchors, bonus, winners, nullptr, 0, hidden, embed, hnorm, enorm, token_rows,
      kHidden, 3, step, eps, hidden_rows);
  if (!step)
    correction_swiglu<true><<<kQuarter / 8, 64, 0, stream>>>(*this, batch, step, activation);
  else
    correction_swiglu<false><<<kQuarter / 8, 64, 0, stream>>>(*this, batch, step, activation);
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}

size_t DFly::workspace_bytes(const Hy41TextConfig& c, int world, int max_batch) {
  if (!c.dfly_depth) return 0;
  const size_t bytes = Scratch(c, world, max_batch).bytes;
  return bytes + (bf16_side_grants() ? size_t(c.vocab_size / world) * c.dfly_rank * sizeof(B) : 0);
}

void DFly::run(int batch, const int32_t* req_ids, const int64_t* anchors, const int64_t* bonus_ids,
               int32_t* proposals, float* confidence, BoundaryReducer* boundary, bool capture,
               CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes, cudaStream_t stream,
               DecodeOverlap* overlap, float* shard_gaps, DraftEvidence* evidence) {
  if (batch < 1 || batch > max_batch_ || !req_ids || !anchors || !bonus_ids || !proposals ||
      !confidence || (world_ > 1 && !boundary))
    throw std::invalid_argument("Hy4.1: missing DFly inputs or collective");
  const auto& c = cfg_;
  const auto& g = globals_;
  const int depth = c.dfly_depth, rows = batch * depth, h = c.hidden_size,
            vocab = c.vocab_size / world_;
  const int inter = c.dfly_intermediate_size / world_, correction = c.dfly_correction_size;
  const auto& ctx = context_;
  Scratch s(c, world_, max_batch_, scratch_.get());
  auto stage = [&](int count, int width, B* fallback) {
    if (world_ == 1) return fallback;
    B* staged = boundary->stage(count, width);
    if (!staged && capture)
      throw std::runtime_error("Hy4.1: DFly graph fold exceeds staging capacity");
    return staged ? staged : fallback;
  };
  auto fold = [&](B* ptr, int count, int width) {
    if (world_ == 1) return;
    if (!capture && !boundary->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    boundary->reduce(ptr, count, width);
  };
  // Each dot keeps its original input width, reduction order and
  // rounding. Only the final BF16 activations cross the fabric.
  const bool split =
      capture && world_ == 4 && correction == h && h % 32 == 0 && boundary->can_gather_quarters();
  const auto product = [&](const Weights& w, const std::string& name, const B* in, B* out, int m,
                           int n, int k) {
    if (split && m <= 8) {
      const MmaBf12Problem p{in, w.companion(name), out};
      if (p.w.n == n && p.w.k == k && narrow_products(&p, 1, m, stream)) return;
    }
    linear(w, name, in, out, m, n, k, GemmOut::BF16, gemm, gemm_ws, gemm_ws_bytes, stream);
  };
  const auto gate_up = [&](const Weights& w, const std::string& prefix, const B* in, int count,
                           int mid, int in_dim) {
    const auto gate = prefix + "gate_proj.weight", up = prefix + "up_proj.weight";
    if (split && count <= 8) {
      const MmaBf12Problem p[] = {{in, w.companion(gate), s.gate}, {in, w.companion(up), s.up}};
      if (p[0].w.n == mid && p[1].w.n == mid && p[0].w.k == in_dim && p[1].w.k == in_dim &&
          narrow_products(p, 2, count, stream))
        return;
    }
    linear_pair(w, gate, up, in, s.gate, s.up, count, mid, in_dim, gemm, gemm_ws, gemm_ws_bytes,
                stream);
  };
  const auto mlp = [&](const Weights& w, const std::string& prefix, const B* in, B* out, int count,
                       int in_dim, int mid, int out_dim) {
    gate_up(w, prefix, in, count, mid, in_dim);
    launch_moe_swiglu_clamp(s.gate, s.up, s.act, int64_t(count) * mid,
                            std::numeric_limits<float>::infinity(), stream);
    product(w, prefix + "down_proj.weight", s.act, out, count, out_dim, mid);
  };
  const int local = batch * (h / 4);
  const auto gather_columns = [&](B* parts, B* full) -> const B* {
    if (!boundary->token_partition(parts, 4, local, true))
      throw std::runtime_error("Hy4.1: DFly column gather exceeds latency slot");
    if (batch == 1) return parts;
    order_columns<<<(batch * h / 8 + threads - 1) / threads, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(parts), reinterpret_cast<uint4*>(full), batch, h / 8);
    return full;
  };

  const auto* embed = g["model.embed_tokens.weight"];
  prepare_pair<true><<<dim3(batch, 2), threads, 0, stream>>>(
      req_ids, anchors, bonus_ids, nullptr, ctx.tables, ctx.total_blocks, ctx.hidden, embed,
      g["model.dfly_layers.mtp_fusion.hnorm.weight"],
      g["model.dfly_layers.mtp_fusion.enorm.weight"], s.pair, h, depth, 0, c.rms_norm_eps);
  const std::string fusion = "model.dfly_layers.mtp_fusion.eh_proj.weight";
  const B* fused = s.x;
  if (split) {
    product(columns_, fusion, s.pair, s.gate + rank_ * local, batch, h / 4, 2 * h);
    fused = gather_columns(s.gate, s.x);
  } else {
    product(g, fusion, s.pair, s.x, batch, h, 2 * h);
  }
  fuse<<<rows, threads, 0, stream>>>(
      anchors, bonus_ids, embed, g["model.dfly_layers.mtp_fusion.gate"],
      g["model.dfly_layers.mtp_fusion.gate1"], g["model.dfly_layers.mtp_fusion.gate2"], fused,
      s.residual, c.dfly_mask_token_id, h, depth);
  add_rmsnorm_bf16(s.residual, nullptr, layers_.front()["input_layernorm.weight"], s.x, rows, h,
                   c.rms_norm_eps, stream);
  // Verification has already joined both side streams. The fusion
  // result in s.gate has been consumed, so its full hidden row is free
  // for the shorter Q/KV exchange until the attention fold completes.
  std::optional<AttentionGather> gather;
  if (split && overlap && rows <= 32)
    gather.emplace(AttentionGather{*boundary, s.gate, rank_, overlap->router, overlap->ready,
                                   overlap->done, &overlap->reads});
  auto prefetch = [&](const Weights& w, const char* name) {
    if (!gather || !overlap->reads.enabled()) return;
    const auto m = w.companion(name);
    if (!m.packed) return;
    auto& reads = overlap->reads;
    const size_t cap = l2_prefetch_settings().boundary_window_bytes;
    reads.open_window(stream, std::min<size_t>(cap ? cap : reads.default_window_bytes(), 4u << 20),
                      reads.boundary_rate());
    reads.add_isolated(m.packed, bf12_packed_bytes(m.n, m.k));
  };
  for (size_t i = 0; i < layers_.size(); ++i) {
    const auto& layer = layers_[i];
    B* attention = stage(rows, h, s.partial);
    dfly_attention(c, world_, layer, batch, depth, req_ids, anchors, ctx.tables, ctx.total_blocks,
                   ctx.caches[i], ctx.groups[i], ctx.mrope, s.attention, s.x, attention, gemm,
                   gemm_ws, gemm_ws_bytes, stream, gather ? &*gather : nullptr);
    prefetch(layer, "mlp.gate_proj.weight");
    fold(attention, rows, h);
    add_rmsnorm_bf16(attention, nullptr, layer["self_attn.post_proj_norm.weight"], s.gate, rows, h,
                     c.rms_norm_eps, stream);
    add_rmsnorm_bf16(s.residual, s.gate, layer["post_attention_layernorm.weight"], s.x, rows, h,
                     c.rms_norm_eps, stream);
    B* down = stage(rows, h, s.partial);
    mlp(layer, "mlp.", s.x, down, rows, h, inter, h);
    if (i + 1 < layers_.size())
      prefetch(layers_[i + 1], "self_attn.linear_gate.weight");
    else
      prefetch(g, "lm_head.weight");
    fold(down, rows, h);
    const B* next_norm = i + 1 == layers_.size() ? g["model.dfly_layers.final_norm.weight"]
                                                 : layers_[i + 1]["input_layernorm.weight"];
    add_rmsnorm_bf16(s.residual, down, next_norm, s.x, rows, h, c.rms_norm_eps, stream);
  }

  // One projection for every slot. Corrections are sequential and depend
  // on the previous global winner. Only the last projection shards vocabulary.
  linear(g, "lm_head.weight", s.x, s.logits, rows, vocab, h, GemmOut::F32, gemm, gemm_ws,
         gemm_ws_bytes, stream);
  const std::string lc = "model.dfly_layers.logit_correction.";
  const int digits = int(dflash2_topk_table_elems(batch, 1, world_));
  // The pair buffer is free once fusion finishes. Its two BF16 hidden
  // widths fit two FP32 gate/up quarters exactly. The gather can reuse
  // s.gate immediately after slot zero consumes all normalized hiddens.
  static_assert(2 * kHidden * sizeof(B) == 2 * 2 * kQuarter * sizeof(float));
  const DFlyCorrection continuation{
      columns_.companion(lc + "gate_proj.weight"), columns_.companion(lc + "up_proj.weight"),
      embed, g[lc + "hidden_norm.weight"], g[lc + "embed_norm.weight"], c.rms_norm_eps,
      s.gate, s.up, reinterpret_cast<float*>(s.pair)};
  B* expanded_down = nullptr;
  for (int step = 0; step < depth; ++step) {
    const bool continued = split && depth == 3 && h == kHidden &&
                           continuation.run(s.x, anchors, bonus_ids, s.winners, batch, step,
                                            s.act + rank_ * local, stream);
    if (!continued)
      prepare_pair<false><<<dim3(batch, 2), threads, 0, stream>>>(
          req_ids, anchors, bonus_ids, s.winners, nullptr, 0, s.x, embed, continuation.hnorm,
          continuation.enorm, s.pair, h, depth, step, c.rms_norm_eps);
    if (split) {
      if (!continued) {
        gate_up(columns_, lc, s.pair, batch, h / 4, 2 * h);
        launch_moe_swiglu_clamp(s.gate, s.up, s.act + rank_ * local, local,
                                std::numeric_limits<float>::infinity(), stream);
      }
      // The 128 output rows occupy just four packed CTAs. During the first
      // gather, expand once into the unused tail of the retired attention
      // workspace. The three corrections share it until this pass ends.
      if (!step && continued && overlap && c.dfly_rank == 128) {
        const auto w = g.companion(lc + "down_proj.weight");
        if (w.n == c.dfly_rank && w.k == correction && bf12_gemv_accepts(w, batch) &&
            size_t(w.n) * w.k * sizeof(B) <= s.bytes - s.used) {
          expanded_down = reinterpret_cast<B*>(s.base + s.used);
          overlap->fork(stream);
          launch_bf12_expand(w, 0, w.n, expanded_down, overlap->router);
        }
      }
      const B* activation = gather_columns(s.act, s.gate);
      if (expanded_down) {
        if (!step) overlap->join(stream);
        // Omitting split-K workspace preserves the packed MMA chain exactly.
        launch_mma_gemv_bf16_bf16(activation, correction, expanded_down, s.low, batch,
                                  c.dfly_rank, correction, c.dfly_rank, stream);
      } else {
        product(g, lc + "down_proj.weight", activation, s.low, batch, c.dfly_rank, correction);
      }
    } else {
      mlp(g, lc, s.pair, s.low, batch, 2 * h, correction, c.dfly_rank);
    }
    scale_confidence<<<batch, threads, 0, stream>>>(
        req_ids, anchors, s.x, s.low, g[lc + "slot_scale"],
        g["model.dfly_layers.confidence_head.proj.weight"],
        g["model.dfly_layers.confidence_head.proj.bias"], depth, h, c.dfly_rank, step, confidence);
    if (const B* cached = columns_.raw(lc + "out_proj.weight"))
      launch_mma_gemv_bf16_bf16(s.low, c.dfly_rank, cached, s.delta, batch, vocab, c.dfly_rank,
                                vocab, stream);
    else
      product(g, lc + "out_proj.weight", s.low, s.delta, batch, vocab, c.dfly_rank);
    const int blocks = scan_blocks(vocab);
    const bool scalar = capture && world_ == 4 && batch == 1 && depth == 3;
    if (scalar && evidence && shard_gaps && s.summaries) {
      constexpr int width = 4 * kSummaryWords;
      B* table = stage(1, width, s.table);
      scalar_scan<<<blocks, threads, 0, stream>>>(s.logits + step * vocab, s.delta, vocab, s.summaries);
      scalar_stage<<<1, 32, 0, stream>>>(s.summaries, blocks, rank_, vocab, table);
      fold(table, 1, width);
      scalar_publish<<<1, 32, 0, stream>>>(table, anchors, req_ids, step, s.winners, proposals,
                                           shard_gaps, evidence);
      continue;
    }
    corrected_best<<<dim3(blocks, batch), threads, 0, stream>>>(
        s.logits, s.delta, depth, step, vocab, s.candidates, s.winners, s.scores);
    if (blocks > 1)
      finish_best<<<batch, 32, 0, stream>>>(s.candidates, blocks, s.winners, s.scores);
    B* table = nullptr;
    if (world_ > 1) {
      table = stage(1, digits, s.table);
      dflash2_topk_stage(s.winners, s.scores, batch, 1, rank_ * vocab, rank_, world_, table,
                         stream);
      fold(table, 1, digits);
      dflash2_topk_merge(table, batch, 1, world_, s.winners, s.scores, stream);
    }
    publish<<<(batch + 31) / 32, 32, 0, stream>>>(
        anchors, s.winners, proposals, batch, step, depth, scalar ? table : nullptr, req_ids,
        shard_gaps);
  }
  if (gather) overlap->reads.join(stream);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp::hy41
