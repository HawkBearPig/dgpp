#include <cfloat>
#include <limits>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/kernels.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/pdl.cuh"
#include "models/hy41/attention.hpp"
#include "models/hy41/kernels.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/projections.hpp"

namespace dgpp::hy41 {
namespace {
constexpr int kRanks = 4;
constexpr int kLatent = 1536, kHidden = 3072;
constexpr int kInput = kLatent / kRanks, kOutput = kHidden / kRanks;

// The sliding KV-B matrix is [16, 192 + 256, 512]. Absorption
// consumes the first 192 rows of every head before the value product
// needs the rest. Traverse the same 7 MiB in that order.
__global__ void prefetch_kv_b(const uint4* weights, size_t vectors) {
  dgpp_pdl_wait();
  constexpr unsigned heads = 16, key = 192 * 512 / 8, value = 256 * 512 / 8;
  constexpr unsigned stride = 16 * 256;
  static_assert(heads * (key + value) % (2 * stride) == 0);
  auto offset = [](unsigned i) {
    if (i < heads * key) return (i / key) * (key + value) + i % key;
    i -= heads * key;
    return (i / value) * (key + value) + key + i % value;
  };
  unsigned fold = 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += 2 * stride) {
    const auto a = __ldcg(weights + offset(i));
    const auto b = __ldcg(weights + offset(i + stride));
    fold ^= a.x ^ a.w ^ b.x ^ b.w;
  }
  __shared__ volatile unsigned sink[256];
  sink[threadIdx.x] = fold;
}

// Three warps in the input product consume latent, gate and up in
// parallel. Each packed quarter contains 27 stripes of 64 KiB. The
// 4 MiB window holds 27 + 27 + 10 stripes. Read ten triples followed
// by seventeen pairs, keeping two requests per thread in flight.
__global__ __launch_bounds__(256) void prefetch_ffn_input(const uint4* latent,
                                                         const uint4* gate,
                                                         const uint4* up) {
  dgpp_pdl_wait();
  constexpr unsigned stride = 16 * 256;
  static_assert(kInput * kHidden * 3 / 2 == 27 * stride * sizeof(uint4));
  const unsigned lane = threadIdx.x + blockIdx.x * blockDim.x;
  auto address = [&](unsigned i) {
    const unsigned matrix = i < 30 ? i % 3 : (i - 30) % 2;
    const unsigned stripe = i < 30 ? i / 3 : 10 + (i - 30) / 2;
    return (matrix == 0 ? latent : matrix == 1 ? gate : up) + stripe * stride + lane;
  };
  unsigned fold = 0;
#pragma unroll 1
  for (unsigned i = 0; i < 64; i += 2) {
    const auto a = __ldcg(address(i)), b = __ldcg(address(i + 1));
    fold ^= a.x ^ a.w ^ b.x ^ b.w;
  }
  __shared__ volatile unsigned sink[256];
  sink[threadIdx.x] = fold;
}

Bf12Matrix quarter(Bf12Matrix w, int rank) {
  // Escape ranges and raw-row indices remain relative to the original tables.
  w.n /= kRanks;
  w.packed += bf12_packed_bytes(rank * w.n, w.k);
  w.rows += 2 * rank * w.n;
  return w;
}

// Owner layout is [rows, 256] query, [rows, 144] latent plus RoPE,
// then [rows, 32] token key on indexed layers only.
template <bool Indexed>
__global__ void unpack_low(const uint4* message, uint4* q, uint4* kv, uint4* keys, int rows) {
  dgpp_pdl_wait();
  constexpr int width = Indexed ? 54 : 50;
  const int i = threadIdx.x;
  if (i >= width) return;
  const int rank = blockIdx.x, row = blockIdx.y;
  const auto* src = message + rank * rows * width;
  if (i < 32)
    q[row * 128 + rank * 32 + i] = src[row * 32 + i];
  else if (i < 50)
    kv[row * 72 + rank * 18 + i - 32] = src[rows * 32 + row * 18 + i - 32];
  else if constexpr (Indexed)
    keys[row * 16 + rank * 4 + i - 50] = src[rows * 50 + row * 4 + i - 50];
}

// Each sender contributes [groups, rows, width]. Restore full-width,
// token-major matrices without changing the order of channels.
template <int Width, int Groups>
__global__ void unpack_kernel(const uint4* message, uint4* first, uint4* second, int rows,
                              unsigned* ready = nullptr) {
  dgpp_pdl_wait();
  constexpr int vectors = Width / 8;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y, group = blockIdx.z;
  if constexpr (Groups == 2)
    if (ready && !row && !group && idx < 4) ready[idx] = 0;
  if (idx >= kRanks * vectors) return;
  const int rank = idx / vectors;
  auto* dst = group ? second : first;
  dst[row * kRanks * vectors + idx] =
      message[((rank * Groups + group) * rows + row) * vectors + idx % vectors];
}
}  // namespace

bool AttentionGather::begin(const Weights& layer, const B* x, int rows, int gate_width, B* q, B* kv,
                            B* keys, B* scores, B* gate, cudaStream_t stream,
                            size_t kv_b_bytes) const {
  if (rows < 1 || rows > 32 || !bus.can_gather_quarters()) return false;
  const auto low_q = layer.companion("self_attn.q_a_proj.weight");
  const auto low_kv = layer.companion("self_attn.kv_a_proj_with_mqa.weight");
  const auto gate_map = layer.companion("self_attn.linear_gate.weight");
  auto accepts = [&](Bf12Matrix m, int n) {
    return m.n == n && n % 8 == 0 && m.k == kHidden &&
           mma_gemv_bf12_multi_accepts(m, x, kHidden, rows);
  };
  if (!accepts(low_q, 1024) || !accepts(low_kv, 576) || !accepts(gate_map, gate_width))
    return false;

  const int width = rows * (keys ? 432 : 400);
  auto* mine = message + rank * width;
  MmaBf12Problem inputs[4] = {{x, quarter(low_q, rank), mine},
                              {x, quarter(low_kv, rank), mine + rows * 256}};
  if (keys) {
    const auto key = layer.companion("self_attn.compressed_indexer.token_key_projection.weight");
    const auto head = layer.companion("self_attn.compressed_indexer.head_weight_projection.weight");
    if (!accepts(key, 128) || !accepts(head, 16)) return false;
    inputs[2] = {x, quarter(key, rank), mine + rows * 400};
    inputs[3] = {x, head, scores};
  }

  if (!narrow_products(inputs, keys ? 4 : 2, rows, stream))
    launch_mma_gemv_bf12_multi(inputs, keys ? 4 : 2, false, kHidden, rows, kHidden, stream);
  // Starting the gate after the small projections lets the main stream
  // begin transferring them before the gate consumes the available SMs.
  DGPP_CUDA_OK(cudaEventRecord(ready, stream));
  DGPP_CUDA_OK(cudaStreamWaitEvent(side, ready));
  const MmaBf12Problem gate_product{x, gate_map, gate};
  if (!narrow_products(&gate_product, 1, rows, side))
    launch_mma_gemv_bf12_multi(&gate_product, 1, false, kHidden, rows, kHidden, side);
  // The high query needs the normalized gather. Its packed weights
  // can be fetched independently of both the gate and the gather.
  if (query) {
    const auto high = layer.companion("self_attn.q_b_proj.weight");
    if (high.packed && high.k == 1024 && (high.n == 2048 || high.n == 4096)) {
      const size_t bytes = bf12_packed_bytes(high.n, high.k);
      query->fork(stream, high.packed, bytes);
    }
  }
  if (!bus.token_partition(message, kRanks, width, true))
    throw std::logic_error("Hy4.1: attention gather exceeds graph latency slot");

  // The two halves of each head's KV-B matrix feed absorption and
  // value projection. Read both during unpack, normalization and Q-B.
  if (key_value && kv_b_bytes) {
    const auto* data = layer["self_attn.kv_b_proj.weight"];
    if (gate_width == 4096 && kv_b_bytes == (7u << 20)) {
      key_value->fork_read(stream, [&] {
        prefetch_kv_b<<<16, 256, 0, stream>>>(reinterpret_cast<const uint4*>(data),
                                              kv_b_bytes / sizeof(uint4));
        DGPP_CUDA_OK(cudaGetLastError());
      });
    } else {
      key_value->fork(stream, data, kv_b_bytes);
    }
  }

  auto unpack = [&]<bool Indexed>() {
    unpack_low<Indexed><<<dim3(kRanks, rows), 64, 0, stream>>>(
        reinterpret_cast<const uint4*>(message), reinterpret_cast<uint4*>(q),
        reinterpret_cast<uint4*>(kv), reinterpret_cast<uint4*>(keys), rows);
  };
  if (keys)
    unpack.template operator()<true>();
  else
    unpack.template operator()<false>();
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}

void AttentionGather::join(cudaStream_t stream) const {
  DGPP_CUDA_OK(cudaEventRecord(done, side));
  DGPP_CUDA_OK(cudaStreamWaitEvent(stream, done));
}

Projections::Projections(const Weights& layer, int rank, int rows, cudaStream_t stream)
    : latent_down(layer.companion("mlp.routed_expert_down_proj.weight")),
      gate(layer.companion("mlp.shared_experts.gate_proj.weight")),
      up(layer.companion("mlp.shared_experts.up_proj.weight")),
      latent_up(layer.companion("mlp.routed_expert_up_proj.weight")),
      down(layer.companion("mlp.shared_experts.down_proj.weight")),
      rank(rank),
      rows(rows),
      stream(stream) {}

bool Projections::supported(const B* input) const {
  auto ok = [&](Bf12Matrix w, int n, int k) {
    return w.n == n && w.k == k && mma_gemv_bf12_multi_accepts(w, input, k, rows);
  };
  return ok(latent_down, kLatent, kHidden) && ok(gate, kLatent, kHidden) &&
         ok(up, kLatent, kHidden) && ok(latent_up, kHidden, kLatent) && ok(down, kHidden, kLatent);
}

bool Projections::prefetch_input(WeightPrefetcher& reads) const {
  if (rows < 3 || rows > 4 || rank < 0 || rank >= kRanks) return false;
  for (const auto& w : {latent_down, gate, up})
    if (w.n != kLatent || w.k != kHidden || !w.packed || (uintptr_t(w.packed) & 15)) return false;
  auto slice = [&](const Bf12Matrix& w) {
    const size_t bytes = bf12_packed_bytes(kInput, kHidden);
    return reinterpret_cast<const uint4*>(w.packed + rank * bytes);
  };
  return reads.try_light_window(stream, 4u << 20, [&](cudaStream_t side) {
    prefetch_ffn_input<<<16, 256, 0, side>>>(slice(latent_down), slice(gate), slice(up));
    DGPP_CUDA_OK(cudaGetLastError());
  });
}

void Projections::input(const B* x, B* g, B* u, B* message) const {
  auto* local = message + rank * rows * kOutput;
  const MmaBf12Problem p[] = {{x, quarter(latent_down, rank), local},
                              {x, quarter(gate, rank), g},
                              {x, quarter(up, rank), u}};
  if (rows <= 8) return paired_products(p, 3, rows, stream);
  launch_mma_gemv_bf12_multi(p, 3, false, kHidden, rows, kHidden, stream);
  launch_moe_swiglu_clamp(g, u, local + rows * kInput, rows * kInput,
                          std::numeric_limits<float>::infinity(), stream);
}

void Projections::unpack_input(const B* message, B* latent, B* shared, unsigned* ready) const {
  unpack_kernel<kInput, 2><<<dim3(2, rows, 2), 96, 0, stream>>>(
      reinterpret_cast<const uint4*>(message), reinterpret_cast<uint4*>(latent),
      reinterpret_cast<uint4*>(shared), rows, ready);
  DGPP_CUDA_OK(cudaGetLastError());
}

void Projections::output(const B* latent, const B* shared, B* tmp, B* message,
                         bool predecode) const {
  auto* local = message + rank * rows * kOutput;
  const MmaBf12Problem p[] = {{latent, quarter(latent_up, rank), local},
                              {shared, quarter(down, rank), tmp}};
  if (rows <= 8) return paired_products(p, 2, rows, stream, predecode);
  launch_mma_gemv_bf12_multi(p, 2, false, kLatent, rows, kLatent, stream);
  add_inplace_bf16(local, tmp, rows * kOutput, stream);
}

void Projections::unpack_output(const B* message, B* y) const {
  unpack_kernel<kOutput, 1><<<dim3(4, rows), 96, 0, stream>>>(
      reinterpret_cast<const uint4*>(message), reinterpret_cast<uint4*>(y), nullptr, rows);
  DGPP_CUDA_OK(cudaGetLastError());
}

void Projections::gather(BoundaryReducer& bus, B* message, bool preload) const {
  const bool ok = preload ? bus.gather_with_preload(message, kRanks, rows * kOutput)
                          : bus.token_partition(message, kRanks, rows * kOutput, true);
  if (!ok) throw std::logic_error("Hy4.1: projection gather exceeds graph latency slot");
}

namespace {
// Match inject_kernel's BF16 boundaries and 256-thread reduction tree.
// One owner computes each full gate. The message holds 760 biased
// values, one gate and seven padding elements, so 32 rows fit in the
// 48 KiB sender slot. All owners recompute the same last 32 values.
constexpr int kValues = kOutput - 8;
constexpr int kTail = kHidden - kRanks * kValues;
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

struct Engram {
  int pad, image, video;
  const B *value_bias, *gamma, *bias, *nk, *nq, *branch[4];
};

__global__ void engram_gate(Engram e, const float* projected, const B* residual, B* local,
                            int rank) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, t = threadIdx.x;
  const auto* x = residual + (4 * row + rank) * kHidden;
  const auto* key = projected + row * kHidden;
  auto* msg = local + row * kOutput;
  const auto* v = projected + gridDim.x * kHidden + row * kValues;
  for (int i = t; i < kOutput; i += kThreads)
    msg[i] = i < kValues ? b(v[i] + f(e.value_bias[rank * kValues + i])) : 0;
  float kk = 0, qq = 0;
  float k[12], q[12];
#pragma unroll
  for (int j = 0; j < 12; j++) {
    const int i = j * kThreads + t;
    k[j] = rounded(key[i] + f(e.bias[i]));
    q[j] = f(x[i]);
    kk += k[j] * k[j];
    qq += q[j] * q[j];
  }
  const float ki = rsqrtf(sum(kk) / kHidden + FLT_EPSILON);
  const float qi = rsqrtf(sum(qq) / kHidden + FLT_EPSILON);
  float product = 0.f;
#pragma unroll
  for (int j = 0; j < 12; j++) {
    const int i = j * kThreads + t;
    const float kn = rounded(rounded(k[j] * ki) * f(e.nk[i]));
    const float qn = rounded(rounded(q[j] * qi) * f(e.nq[i]));
    product += rounded(kn * qn);
  }
  const float dot = rounded(rounded(sum(product)) * rsqrtf(float(kHidden)));
  if (!t) {
    const float root = rounded(sqrtf(fmaxf(fabsf(dot), 1e-6f)));
    msg[kValues] = b(sigmoid(dot == 0.f ? 0.f : copysignf(root, dot)));
  }
}

__global__ void engram_apply(Engram e, TokenPages pages, const B* msg, const float* projected,
                             B* residual) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, branch = blockIdx.y, t = threadIdx.x;
  const int pos = pages.positions[row];
  if (pos < 0) return;
  const int token = pages.ids[physical(pages, row, pos)];
  if (token == e.pad || token == e.image || token == e.video) return;

  const int rows = gridDim.x;
  const float gate = f(msg[(branch * rows + row) * kOutput + kValues]);
  const float* tail = projected + rows * (kHidden + kValues) + row * kTail;
  float vv = 0.f;
  float vals[12];
#pragma unroll
  for (int j = 0; j < 12; j++) {
    const int i = t + j * kThreads;
    const float val = i < 4 * kValues ? f(msg[(i / kValues * rows + row) * kOutput + i % kValues])
                                      : rounded(tail[i - 4 * kValues] + f(e.value_bias[i]));
    vals[j] = val;
    vv += val * val;
  }
  const float vi = rsqrtf(sum(vv) / kHidden + FLT_EPSILON);
  auto* x = residual + (row * 4 + branch) * kHidden;
#pragma unroll
  for (int j = 0; j < 12; j++) {
    const int i = t + j * kThreads;
    const float signal = rounded(rounded(vals[j] * vi) * f(e.gamma[i]));
    const float delta = rounded(rounded(signal * gate) + rounded(signal * f(e.branch[branch][i])));
    x[i] = b(f(x[i]) + delta);
  }
}
}  // namespace

bool split_engram(const Hy41TextConfig& cfg, const Weights& w, TokenPages pages, const B* input,
                  float* products, B* residual, B* message, BoundaryReducer& bus, int rows,
                  int rank, cudaStream_t stream) {
  if (rows < 1 || rows > 32 || cfg.hidden_size != kHidden || !bus.can_gather_quarters())
    return false;
  const auto j = std::to_string(rank);
  const auto value = w.companion("engram_layer.value_proj.weight");
  const auto key = w.companion("engram_layer.key_projs." + j + ".weight");
  auto accepts = [&](Bf12Matrix m) {
    return m.n == kHidden && m.k == kEngramWidth &&
           mma_gemv_bf12_multi_accepts(m, input, kEngramWidth, rows);
  };
  if (!accepts(key) || !accepts(value)) return false;
  auto slice = [&](int first, int n) {
    auto a = value;
    a.n = n;
    a.packed += bf12_packed_bytes(first, kEngramWidth);
    a.rows += first * 2;
    return a;
  };
  Engram e{};
  e.pad = cfg.engram_pad_id;
  e.image = cfg.image_token_id;
  e.video = cfg.video_token_id;
  e.value_bias = w["engram_layer.value_proj.bias"];
  e.gamma = w["engram_layer.unified_pre_gamma"];
  e.bias = w["engram_layer.key_projs." + j + ".bias"];
  e.nk = w["engram_layer.norm_key." + j + ".weight"];
  e.nq = w["engram_layer.norm_query." + j + ".weight"];
  for (int i = 0; i < kRanks; i++)
    e.branch[i] = w["engram_layer.unified_per_hc_scales." + std::to_string(i)];
  const MmaBf12Problem a[] = {
      {input, key, products},
      {input, slice(rank * kValues, kValues), products + kHidden * rows},
      {input, slice(kRanks * kValues, kTail), products + (kHidden + kValues) * rows}};
  launch_mma_gemv_bf12_multi(a, 3, true, kEngramWidth, rows, kEngramWidth, stream);
  engram_gate<<<rows, kThreads, 0, stream>>>(e, products, residual, message + rank * rows * kOutput,
                                             rank);
  DGPP_CUDA_OK(cudaGetLastError());
  if (!bus.token_partition(message, kRanks, rows * kOutput, true))
    throw std::logic_error("Hy4.1: Engram gather exceeds graph latency slot");
  engram_apply<<<dim3(rows, kRanks), kThreads, 0, stream>>>(e, pages, message, products, residual);
  DGPP_CUDA_OK(cudaGetLastError());
  return true;
}
}  // namespace dgpp::hy41
