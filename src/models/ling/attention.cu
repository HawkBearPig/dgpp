#include <algorithm>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/dsa.hpp"
#include "kernels/moe_activation.cuh"
#include "kernels/pdl.cuh"
#include "kernels/position_guard.hpp"
#include "kernels/topk_select.cuh"
#include "models/ling/attention.hpp"
#include "models/ling/loader.hpp"

namespace dgpp::ling {
namespace {
constexpr int pools_per_block = kv_block / pool_size;
constexpr int ring = pool_size * head_dim;

__device__ int physical(const IndexBatch& b, int req, int pool) {
  return b.table[req * b.blocks + pool / pools_per_block] * pools_per_block +
         pool % pools_per_block;
}

__device__ int slot(const IndexBatch& b, int req, int pos) {
  return physical(b, req, pos / pool_size) * pool_size + pos % pool_size;
}

// [8,12,12] temporal / height / width. The first 24 frequencies
// alternate H,W. Spatial positions near the start may be negative.
__device__ void read_pair(const B* table, int4 coord, int j, B& c, B& s) {
  const int p = j >= 24 ? coord.x : (j % 2 == 0 ? coord.y : coord.z);
  const auto* pair = table + abs(p) * rope_dim + j;
  c = pair[0];
  s = pair[rope_dim / 2] ^ (p < 0 ? 0x8000u : 0u);
}

__global__ void coordinates(IndexBatch b, const int4* offsets, const B* rope, B* row_rope,
                            int64_t* row_ids, int* skip_index, int topk) {
  dgpp_pdl_wait();
  // A graph may replay on a different side of the first exclusion.
  // Check the whole batch, including mixed lengths, once per pass.
  if (skip_index && !blockIdx.x && !blockIdx.y && threadIdx.x < 32) {
    const bool dense = PositionGuard{b.positions, b.rows, topk + pool_size - 1}.below_cutoff();
    if (!threadIdx.x) *skip_index = dense;
  }
  const int span = blockIdx.y;
  const int begin = b.spans[2 * span], end = begin + b.spans[2 * span + 1];
  const int row = begin + blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= end) return;
  const int pos = int(b.positions[row]), j = threadIdx.x % 32;
  if (j == 0) row_ids[row] = pos < 0 ? -1 : row;
  if (pos < 0) return;
  const int req = b.requests[row], first = int(b.positions[begin]);
  const int prior = first > 0 ? b.coordinates[slot(b, req, first - 1)].x + 1 : 0;
  const int4 correction = offsets ? offsets[row] : int4{};
  const int t = prior + pos - first - correction.x;
  const int4 here{t, t + correction.y, t + correction.z, 0};
  if (j == 0) b.coordinates[slot(b, req, pos)] = here;
  B* out = row_rope + row * rope_dim + j;
  read_pair(rope, here, j, out[0], out[rope_dim / 2]);
}

__device__ float rounded(float x) {
  return bf16_bits_to_float(float_to_bf16_bits(x));
}

__device__ float mean(float x, float* shared) {
  x = warp_sum(x);
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = x;
  __syncthreads();
  const float value = (shared[0] + shared[1] + shared[2] + shared[3]) / head_dim;
  __syncthreads();
  return value;
}

__global__ void compress(IndexBatch b, const B* raw, const B* gate, const B* ape, const B* norm,
                         const B* bias, const B* rope, B* cache, const B* tail,
                         int64_t state_stride) {
  dgpp_pdl_wait();
  const int row = blockIdx.x, d = threadIdx.x;
  const int64_t pos = b.positions[row];
  if (pos < 0 || pos % pool_size != pool_size - 1) return;
  const int req = b.requests[row];
  const B* history = tail + req * state_stride;
  float x[pool_size], logits[pool_size], largest = -INFINITY;
#pragma unroll
  for (int i = 0; i < pool_size; ++i) {
    const int r = row + i + 1 - pool_size;
    const bool same = r >= 0 && b.requests[r] == req && b.positions[r] == pos + i + 1 - pool_size;
    const int j = i * head_dim + d;
    x[i] = bf16_bits_to_float(same ? raw[r * head_dim + d] : history[j]);
    logits[i] = bf16_bits_to_float(same ? gate[r * head_dim + d] : history[ring + j]) +
                bf16_bits_to_float(ape[j]);
    largest = fmaxf(largest, logits[i]);
  }
  float sum = 0.f, denom = 0.f;
#pragma unroll
  for (int i = 0; i < pool_size; ++i) {
    const float w = expf(logits[i] - largest);
    sum += x[i] * w;
    denom += w;
  }
  __shared__ float partial[4];
  const float pooled = rounded(sum / denom);
  const float centered = pooled - mean(pooled, partial);
  const float inv = rsqrtf(mean(centered * centered, partial) + eps);
  float key = rounded(centered * inv * bf16_bits_to_float(norm[d]) + bf16_bits_to_float(bias[d]));
  const int pool = physical(b, req, int(pos / pool_size));
  if (d < rope_dim) {
    B c, s;
    read_pair(rope, b.coordinates[pool * pool_size], d / 2, c, s);
    const float other = __shfl_xor_sync(0xffffffffu, key, 1);
    const float a = rounded(key * bf16_bits_to_float(c));
    const float z = rounded(other * bf16_bits_to_float(s));
    key = (d & 1) ? a + z : a - z;
  }
  cache[size_t(pool) * head_dim + d] = float_to_bf16_bits(key);
}

// Each span owns its tail. Readers only need the last four updates.
// Verification also saves the intermediate rows needed for rollback.
__global__ void store_tail(IndexBatch b, const B* raw, const B* gate, B* tail, B* snapshots,
                           int64_t stride) {
  dgpp_pdl_wait();
  const int begin = b.spans[blockIdx.x * 2], end = begin + b.spans[blockIdx.x * 2 + 1];
  const int d = threadIdx.x;
  const int first = begin < b.snapshot_rows ? begin : max(begin, end - pool_size);
  for (int t = first; t < end; ++t) {
    const auto pos = b.positions[t];
    if (pos < 0) continue;
    B* dst = tail + b.requests[t] * stride;
    const int at = int(pos % pool_size) * head_dim + d;
    dst[at] = raw[t * head_dim + d];
    dst[at + ring] = gate[t * head_dim + d];
    if (t < b.snapshot_rows && t + 1 < end) {
#pragma unroll
      for (int j = d; j < 2 * ring; j += head_dim) snapshots[t * stride + j] = dst[j];
    }
  }
}

// A warp scores eight pools against all 32 index heads. Each pair of
// 16x8 products shares the same BF16 keys, without quantizing the index.
__global__ void score(IndexBatch b, const B* query, const B* weights, const B* cache, int limit,
                      int stride, uint64_t* keys) {
  dgpp_pdl_wait();
  const int row = blockIdx.y;
  const int pools = int((b.positions[row] + 1) / pool_size);
  if (pools <= limit) return;
  const int lane = threadIdx.x & 31, group = lane / 4, col = 2 * (lane % 4);
  const auto* q = reinterpret_cast<const uint32_t*>(query + row * index_heads * head_dim);
  const auto* w = weights + row * index_heads;
  const int req = b.requests[row];
  for (int base = (blockIdx.x * 4 + threadIdx.x / 32) * 8; base < pools; base += gridDim.x * 32) {
    const int slot = physical(b, req, min(base + group, pools - 1));
    const auto* k = reinterpret_cast<const uint32_t*>(cache + size_t(slot) * head_dim);
    float dot[2][4] = {};
#pragma unroll
    for (int j = col / 2; j < head_dim / 2; j += 8) {
      const uint32_t b0 = k[j], b1 = k[j + 4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t* a = q + (group + h * 16) * (head_dim / 2) + j;
        constexpr int step = 8 * (head_dim / 2);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(dot[h][0]), "+f"(dot[h][1]), "+f"(dot[h][2]), "+f"(dot[h][3])
            : "r"(a[0]), "r"(a[step]), "r"(a[4]), "r"(a[step + 4]), "r"(b0), "r"(b1));
      }
    }
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      float total = 0;
#pragma unroll
      for (int h = 0; h < 4; ++h)
        total += fmaxf(dot[h / 2][(h % 2) * 2 + pair], 0.f) * bf16_bits_to_float(w[h * 8 + group]);
#pragma unroll
      for (int d = 16; d >= 4; d >>= 1) total += __shfl_xor_sync(0xffffffffu, total, d);
      const int id = base + col + pair;
      if (!group && id < pools)
        keys[size_t(row) * stride + id] =
            (uint64_t(~sortable_f32_dev(total)) << kIdxBits) | uint64_t(id);
    }
  }
}

__global__ void apply_gate(B* x, const B* gate) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * head_dim + threadIdx.x;
  const float g = rounded(1.f / (1.f + expf(-bf16_bits_to_float(gate[blockIdx.x]))));
  x[i] = float_to_bf16_bits(g * bf16_bits_to_float(x[i]));
}

__global__ void paired_swiglu_kernel(const B* pair, B* act, int inner, float limit) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= inner) return;
  const int at = blockIdx.y * 2 * inner + i;
  act[blockIdx.y * inner + i] =
      swiglu_clamp(bf16_bits_to_float(pair[at]), bf16_bits_to_float(pair[at + inner]), limit);
}

template <bool Decode>
__global__ void add_routed_kernel(B* shared, const float* values, int hidden,
                                  const float* weights, const int64_t* positions) {
  dgpp_pdl_wait();
  const int row = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = row * hidden + col;
  float sum = 0.f;
  if constexpr (Decode) {
    // The ninth slot is reserved for a shared expert. Ling evaluates
    // that branch separately. Preserve the router's eight FMAs in order.
    if (positions[row] >= 0) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        sum = __fmaf_rn(weights[row * 8 + j], values[(row * 9 + j) * hidden + col], sum);
    }
  } else {
    sum = values[i];
  }
  shared[i] = float_to_bf16_bits(bf16_bits_to_float(shared[i]) + rounded(sum));
}
}  // namespace

void place_positions(const IndexBatch& b, const int4* image_offsets, const B* rope, B* row_rope,
                     int64_t* row_ids, cudaStream_t stream, int* skip_index, int topk) {
  coordinates<<<dim3((b.rows + 3) / 4, b.num_spans), 128, 0, stream>>>(b, image_offsets, rope,
                                                                       row_rope, row_ids,
                                                                       skip_index, topk);
  DGPP_CUDA_OK(cudaGetLastError());
}

void update_index(const IndexBatch& b, const B* raw, const B* gate, const B* ape, const B* norm,
                  const B* bias, const B* rope, B* cache, B* tail, B* snapshots,
                  int64_t state_stride, cudaStream_t stream) {
  compress<<<b.rows, head_dim, 0, stream>>>(b, raw, gate, ape, norm, bias, rope, cache, tail,
                                            state_stride);
  DGPP_CUDA_OK(cudaGetLastError());
  store_tail<<<b.num_spans, head_dim, 0, stream>>>(b, raw, gate, tail, snapshots, state_stride);
  DGPP_CUDA_OK(cudaGetLastError());
}

void select_index(const IndexBatch& b, const B* query, const B* weights, const B* cache, int topk,
                  int max_pools, uint64_t* workspace, int* selected, int* counts,
                  cudaStream_t stream) {
  const int k = topk / pool_size;
  if (max_pools > k) {
    const int blocks = std::min((max_pools + 31) / 32, std::max(8, 512 / b.rows));
    score<<<dim3(blocks, b.rows), 128, 0, stream>>>(b, query, weights, cache, k, max_pools,
                                                    workspace);
    DGPP_CUDA_OK(cudaGetLastError());
  }
  dsa_select_prefill_keys(workspace, max_pools, b.positions, b.rows, max_pools, k, pool_size,
                          topk + pool_size - 1, selected, counts,
                          workspace + size_t(b.rows) * max_pools, stream);
}

void gate_heads(B* values, const B* gate, int heads, cudaStream_t stream) {
  apply_gate<<<heads, head_dim, 0, stream>>>(values, gate);
  DGPP_CUDA_OK(cudaGetLastError());
}
void paired_swiglu(const B* pair, B* act, int rows, int inner, float limit, cudaStream_t stream) {
  paired_swiglu_kernel<<<dim3((inner + 255) / 256, rows), 256, 0, stream>>>(pair, act, inner, limit);
  DGPP_CUDA_OK(cudaGetLastError());
}

void add_routed(B* shared, const float* values, int rows, int hidden, cudaStream_t stream,
                const float* weights, const int64_t* positions) {
  const dim3 grid(hidden / 256, rows);
  if (weights)
    add_routed_kernel<true><<<grid, 256, 0, stream>>>(shared, values, hidden, weights, positions);
  else
    add_routed_kernel<false><<<grid, 256, 0, stream>>>(shared, values, hidden, nullptr, nullptr);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp::ling
