#include "kernels/nemochonk.hpp"

#include <cuda_bf16.h>
#include <math_constants.h>
#include <cuda_fp8.h>

#include "common/cuda_check.hpp"
#include "kernels/mxfp8_scale.cuh"
#include "kernels/pdl.cuh"
#include "kernels/qsa.hpp"
#include "kernels/qsa_fp8_decode.cuh"

namespace dgpp::nemo {
namespace {
__device__ __forceinline__ float f(B x) { return __uint_as_float(unsigned(x) << 16); }
__device__ __forceinline__ B bf(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

template <bool Max = false>
__device__ __forceinline__ float reduce_warp(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) {
    const float y = __shfl_xor_sync(0xffffffff, x, i);
    x = Max ? fmaxf(x, y) : x + y;
  }
  return x;
}

template <bool Max = false>
__device__ __forceinline__ float reduce_block(float x) {
  __shared__ float buf[32];
  const int lane = threadIdx.x % 32;
  x = reduce_warp<Max>(x);
  if (!lane) buf[threadIdx.x / 32] = x;
  __syncthreads();
  x = lane < int(blockDim.x / 32) ? buf[lane] : (Max ? -CUDART_INF_F : 0.f);
  __syncthreads();
  return reduce_warp<Max>(x);
}

template <int Width, bool Wide, bool Center>
__global__ void norm_kernel(const B* x, const B* read, const B* weight, const B* bias, B* out,
                            const B* read2 = nullptr, const B* weight2 = nullptr, B* out2 = nullptr,
                            const int64_t* pos = nullptr, int32_t* skip = nullptr, int index_stride = 128) {
  dgpp_pdl_wait();
  if constexpr (Center && Width == hidden) {
    if (pos) {
      const bool short_context = !__syncthreads_or(threadIdx.x < gridDim.x && pos[threadIdx.x] >= topk);
      if (blockIdx.x == 0 && threadIdx.x == 0) *skip = short_context;
      if (short_context) return;
    }
  }
  if constexpr (Wide) {
    if (blockIdx.y) {
      read = read2;
      weight = weight2;
      out = out2;
    }
  }
  constexpr int threads = Width == 128 ? 128 : 256;
  constexpr int n = Width / threads;
  x += blockIdx.x * (Width == 128 ? index_stride : Width);
  out += blockIdx.x * Width;
  float mix[3];
  if constexpr (Wide) {
#pragma unroll
    for (int s = 0; s < 3; ++s) mix[s] = f(bf(sigmoid(f(read[s]))));
  }
  float v[n], sum = 0.f;
#pragma unroll
  for (int j = 0; j < n; ++j) {
    const int d = threadIdx.x + j * threads;
    if constexpr (Wide) {
      float mixed = 0;
#pragma unroll
      for (int s = 0; s < 3; ++s)
        mixed = fmaf(mix[s], f(x[s * gridDim.x * Width + d]), mixed);
      v[j] = f(bf(mixed));
    } else {
      v[j] = f(x[d]);
    }
    if constexpr (Center) sum += v[j];
  }
  const float mean = Center ? reduce_block(sum) / Width : 0.f;
  float squares = 0.f;
#pragma unroll
  for (int j = 0; j < n; ++j) {
    v[j] -= mean;
    squares = fmaf(v[j], v[j], squares);
  }
  const float scale = rsqrtf(reduce_block(squares) / Width + (Center ? 1.e-6f : 1.e-5f));
#pragma unroll
  for (int j = 0; j < n; ++j) {
    const int d = threadIdx.x + j * threads;
    out[d] = bf(v[j] * scale * f(weight[d]) + (Center ? f(bias[d]) : 0.f));
  }
}

// Keep the updated BF16 residual in registers through the next read.
// One block owns all three streams of a token, including both readers
// at a mixer. At prefill sizes each lane handles two adjacent columns.
// The scale tile covers 128 rows and 128 columns. Each group of four
// scale bytes covers a row of a tile, interleaved at row offsets of 32.
template <int Pack>
__device__ __forceinline__ void store_mx(const float* values, MxRows dst, int row, int col, int width) {
  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < Pack; ++i) peak = fmaxf(peak, fabsf(values[i]));
  constexpr int group = 32 / Pack;
#pragma unroll
  for (int i = group / 2; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i, group));
  const int e = peak == 0.f ? 0 : mxfp8_exponent(peak);
  const float inv = __uint_as_float(unsigned(127 - e) << 23);
  auto* codes = dst.codes + row * width + col;
  if constexpr (Pack == 2) *reinterpret_cast<uint16_t*>(codes) = encode_e4m3_pair(values, inv);
  else *reinterpret_cast<uint32_t*>(codes) = encode_e4m3_four(values, inv);
  if (col % 32 == 0) {
    const int tile = (row / 128) * (width / 128) + col / 128;
    dst.scales[tile * 512 + (row % 32) * 16 + (row % 128) / 32 * 4 + col % 128 / 32] = e + 127;
  }
}

template <bool Relu>
__global__ void encode_mx_kernel(const B* x, int width, MxRows dst) {
  dgpp_pdl_wait();
  const int row = blockIdx.y, col = blockIdx.x * 512 + threadIdx.x * 4;
  if (col >= width) return;  // widths are multiples of a full warp
  const auto data = *reinterpret_cast<const uint2*>(x + row * width + col);
  const B* a = reinterpret_cast<const B*>(&data);
  float values[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = f(a[i]);
    if constexpr (Relu) {
      const float z = 16.f * tanhf(fmaxf(values[i], 0.f) / 16.f);
      values[i] = f(bf(z * z));
    }
  }
  store_mx<4>(values, dst, row, col, width);
}

template <int Readers, int Pack, int hidden, bool Encode = false>
__global__ void transition_kernel(B* __restrict__ x, const B* __restrict__ update, const B* __restrict__ extra,
                                   const B* write, const B* retention, WideRead a, WideRead b,
                                   int rows, int first, MxRows mx = {}) {
  dgpp_pdl_wait();
  constexpr int threads = 256, count = hidden / threads;
  float keep[3], add[3], mix[Readers][3];
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    keep[s] = fmaf(-0.1f, sigmoid(-f(retention[s])), 1.f);
    add[s] = 2.f * sigmoid(f(write[s]));
    mix[0][s] = f(bf(sigmoid(f(a.read[s]))));
    if constexpr (Readers == 2) mix[1][s] = f(bf(sigmoid(f(b.read[s]))));
  }
  struct alignas(Pack * sizeof(B)) Vec {
    B value[Pack];
  };
  float v[Readers][count][Pack], norm[Readers][Pack]{};
  const int row = first + blockIdx.x;
  const int base = row * hidden + Pack * threadIdx.x;
#pragma unroll
  for (int j = 0; j < count; ++j) {
    const int i = base + j * threads;
    const auto u = *reinterpret_cast<const Vec*>(update + i);
    const auto e = extra ? *reinterpret_cast<const Vec*>(extra + i) : Vec{};
    float sum[Readers][Pack]{};
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      auto* addr = reinterpret_cast<Vec*>(x + s * rows * hidden + i);
      Vec elem = *addr;
#pragma unroll
      for (int t = 0; t < Pack; ++t) {
        const float delta = f(u.value[t]) + f(e.value[t]);
        elem.value[t] = bf(fmaf(delta, add[s], f(elem.value[t]) * keep[s]));
#pragma unroll
        for (int r = 0; r < Readers; ++r)
          sum[r][t] = fmaf(mix[r][s], f(elem.value[t]), sum[r][t]);
      }
      *addr = elem;
    }
#pragma unroll
    for (int r = 0; r < Readers; ++r)
#pragma unroll
      for (int t = 0; t < Pack; ++t) {
        const float q = f(bf(sum[r][t]));
        v[r][j][t] = q;
        norm[r][t] = fmaf(q, q, norm[r][t]);
      }
  }
#pragma unroll
  for (int r = 0; r < Readers; ++r) {
    const auto dst = r ? b : a;
    float squares;
    if constexpr (Pack == 1) {
      squares = reduce_block(norm[r][0]);
    } else {
      // Reproduce the 256-thread RMS tree. The two elements in a lane
      // meet only at its last XOR (distance 1 in the scalar layout).
      __shared__ float warp_sums[8];
#pragma unroll
      for (int i = 8; i; i >>= 1)
#pragma unroll
        for (int t = 0; t < Pack; ++t)
          norm[r][t] += __shfl_xor_sync(0xffffffff, norm[r][t], i);
      if (threadIdx.x % 16 == 0) warp_sums[threadIdx.x / 16] = norm[r][0] + norm[r][1];
      __syncthreads();
      const int lane = threadIdx.x % 32;
      const float partial = lane < 8 ? warp_sums[lane] : 0.f;
      __syncthreads();
      squares = reduce_warp(partial);
    }
    const float scale = rsqrtf(squares / hidden + 1.e-5f);
#pragma unroll
    for (int j = 0; j < count; ++j) {
      const int d = Pack * threadIdx.x + j * threads;
      const auto weight = *reinterpret_cast<const Vec*>(dst.weight + d);
      Vec out;
#pragma unroll
      for (int t = 0; t < Pack; ++t) out.value[t] = bf(v[r][j][t] * scale * f(weight.value[t]) + 0.f);
      *reinterpret_cast<Vec*>(dst.out + row * hidden + d) = out;
      if constexpr (Encode) {
        if (r == 0) {
          const float values[] = {f(out.value[0]), f(out.value[1])};
          store_mx<2>(values, mx, row, d, hidden);
        }
      }
    }
  }
}

// The last TP3 slice ends exactly at the last column. Skip the
// duplicated leading columns of that slice when reading the wire.
template <int hidden, int World>
__device__ __forceinline__ int column_index(int d) {
  constexpr int width = World == 3 ? third_up : hidden / World;
  const int owner = d / width;
  return (owner * gridDim.y + blockIdx.y) * width + d - min(owner * width, hidden - width);
}

template <bool RankMajor, int hidden, int World = ranks>
__global__ void write_kernel(B* residual, const B* update, const B* extra, const B* write, const B* retention) {
  dgpp_pdl_wait();
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int i = blockIdx.y * hidden + d;
  const int j = RankMajor ? column_index<hidden, World>(d) : i;
  const float u = f(update[i]) + (extra ? f(extra[j]) : 0.f);
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    B& x = residual[(s * gridDim.y + blockIdx.y) * hidden + d];
    const float keep = fmaf(-0.1f, sigmoid(-f(retention[s])), 1.f);
    x = bf(fmaf(u, 2.f * sigmoid(f(write[s])), f(x) * keep));
  }
}

__global__ void relu_kernel(B* x, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float y = 16.f * tanhf(fmaxf(f(x[i]), 0.f) / 16.f);
  x[i] = bf(y * y);
}

// Bias affects membership only. Route weights use the original logits.
template <bool RankMajor, bool ScoreBias, int World = ranks>
__global__ void route_kernel(const float* logits, const float* bias, int32_t* ids, float* weights,
                             uint8_t* codes, uint8_t* scales) {
  dgpp_pdl_wait();
  __shared__ int winners[16];
  __shared__ float scores[routes];
  const int tid = threadIdx.x, lane = tid & 31;
  constexpr int latent = ScoreBias ? nano_latent : flash.latent;
  constexpr int gate = World == 3 ? third_gate : experts / World, down = latent / World;
  const int row = blockIdx.x, rows = gridDim.x;
  const int stride = rows * (gate * 2 + down);
  if constexpr (RankMajor) {
    if (blockIdx.y) {
      // A second block handles the BF16 portion while the first runs top-k.
      static_assert(latent / 4 <= experts && down % 32 == 0);
      const int d = tid * 4;
      if (d >= latent) return;
      const B* x = reinterpret_cast<const B*>(logits) + (d / down) * stride + rows * gate * 2 + row * down;
      const auto bits = *reinterpret_cast<const uint2*>(x + d % down);
      const float values[] = {f(B(bits.x)), f(B(bits.x >> 16)), f(B(bits.y)), f(B(bits.y >> 16))};
      const int offset = row * latent + d;
      store_mxfp8_group4(values, codes + offset, scales + offset / 32);
      return;
    }
  }
  const int owner = tid / gate;
  const int local = tid - min(owner * gate, experts - gate);
  const int i = RankMajor ? owner * (stride / 2) + row * gate + local : row * experts + tid;
  const float logit = logits[i];
  float key = (ScoreBias ? sigmoid(logit) : logit) + bias[tid];
  for (int r = 0; r < routes; ++r) {
    const float best = reduce_block<true>(key);
    const unsigned tied = __ballot_sync(0xffffffff, key == best);
    if (!lane) winners[tid / 32] = tied ? tid + __ffs(tied) - 1 : experts;
    __syncthreads();
    int winner = lane < 16 ? winners[lane] : experts;
    winner = __reduce_min_sync(0xffffffff, winner);
    if (tid == winner) {
      ids[blockIdx.x * routes + r] = tid;
      scores[r] = sigmoid(logit);
      key = -CUDART_INF_F;
    }
    __syncthreads();
  }
  if (tid < routes) {
    float total = 0;
    for (int r = 0; r < routes; ++r) total += scores[r];
    weights[blockIdx.x * routes + tid] = scores[tid] / total * 3.16f;
  }
}

template <bool Count>
__global__ void combine_kernel(const float* x, const float* weights, const int32_t* order,
                               const int64_t* pos, B* out, RouteCounts* counts, const int32_t* tiles) {
  dgpp_pdl_wait();
  const int col = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  const int latent = gridDim.x * 256;
  if constexpr (Count) {
    // One writer. Each MoE joins its consumer before the next layer.
    if (!col && !t) {
      ++counts->calls;
      counts->experts += *tiles;
    }
  }
  float sum = 0;
  if (pos[t] >= 0) {
#pragma unroll
    for (int r = 0; r < routes; ++r) {
      const int slot = t * routes + r;
      sum = fmaf(x[order[slot] * latent + col], weights[slot], sum);
    }
  }
  out[t * latent + col] = bf(sum);
}

// Each span owns its convolution history. K and V store the three
// Householder vectors consecutively within each head.
constexpr int tile_tokens = 8;
// Both Flash placements use the same slot stride in layers and the
// same lower bound on log decay. Nano has neither Flash head count.
template <int Heads>
constexpr bool flash_gdp = Heads == flash.heads || Heads == Config::flash_config(3).heads;
template <int Heads>
__device__ __forceinline__ auto& gdp_state(void* base, int slot) {
  constexpr int layers_per_slot = flash_gdp<Heads> ? flash.recurrent_layers : Config::nano_config(1).recurrent_layers;
  return static_cast<GdpStateOf<Heads>*>(base)[slot * layers_per_slot];
}

template <bool Tiled, int heads, bool Raw = false>
__global__ void conv_kernel(Batch b, Gdp g) {
  dgpp_pdl_wait();
  const int first = b.spans[2 * blockIdx.y], count = b.spans[2 * blockIdx.y + 1];
  if (!count || b.pos[first] < 0) return;
  const int begin = Tiled ? int(blockIdx.z) * tile_tokens : 0;
  if (begin >= count) return;
  const int channel = blockIdx.x * 128 + threadIdx.x;
  constexpr int q = heads * 128, k = heads * 384, v = heads * 192;
  const int dim = g.packed_projection ? heads * 768 : (channel < q ? q : channel < q + k ? k : v);
  const int offset = channel < q ? channel : channel < q + k ? channel - q : channel - q - k;
  const B* filter = (channel < q ? g.cq : channel < q + k ? g.ck : g.cv) + offset * 4;
  B* x = (channel < q ? g.q : channel < q + k ? g.k : g.v) + offset;
  auto& h = gdp_state<heads>(g.state, b.ids[first]).history;
  const int start = first + begin;
  B a = begin ? x[(start - 3) * dim] : h[0][channel];
  B c = begin ? x[(start - 2) * dim] : h[1][channel];
  B d = begin ? x[(start - 1) * dim] : h[2][channel];
  const int end = Tiled ? min(first + count, start + tile_tokens) : first + count;
  for (int t = start; t < end; ++t) {
    if (b.pos[t] < 0) break;
    B value = x[t * dim];
    const float z = f(a) * f(filter[0]) + f(c) * f(filter[1]) + f(d) * f(filter[2]) + f(value) * f(filter[3]);
    a = c;
    c = d;
    d = value;
    const B y = bf(z * sigmoid(z));
    if (channel < q + k) {
      if constexpr (Raw) {
        // The WY preparation kernel normalizes Q and K.
        reinterpret_cast<B*>(g.qk)[t * (q + k) + channel] = y;
      } else {
        const float inv = rsqrtf(reduce_block(f(y) * f(y)) + 1.e-6f);
        g.qk[t * (q + k) + channel] = f(y) * inv;
      }
    } else {
      g.filtered_v[t * v + offset] = y;
    }
    if (t < b.save) {
      auto& history = gdp_state<heads>(g.saved, t).history;
      history[0][channel] = a;
      history[1][channel] = c;
      history[2][channel] = d;
    }
  }
  if (end != first + count) return;
  // In a tiled span, the first tile still reads the incoming history.
  // Defer committing the last three raw rows until every tile is done.
  if constexpr (Tiled) return;
  h[0][channel] = a;
  h[1][channel] = c;
  h[2][channel] = d;
}

template <int heads>
__global__ void commit_history_kernel(Batch b, Gdp g) {
  dgpp_pdl_wait();
  const int first = b.spans[2 * blockIdx.y], count = b.spans[2 * blockIdx.y + 1];
  if (!count || b.pos[first] < 0) return;
  const int channel = blockIdx.x * 128 + threadIdx.x;
  constexpr int q = heads * 128, k = heads * 384, v = heads * 192;
  const int dim = g.packed_projection ? heads * 768 : (channel < q ? q : channel < q + k ? k : v);
  const int offset = channel < q ? channel : channel < q + k ? channel - q : channel - q - k;
  const B* x = (channel < q ? g.q : channel < q + k ? g.k : g.v) + offset;
  auto& h = gdp_state<heads>(g.state, b.ids[first]).history;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = count + j;
    if constexpr (heads == flash.heads) {
      if (g.checkpoint_rows)
        gdp_state<heads>(g.saved, 0).history[j][channel] = x[(first + g.checkpoint_rows + j - 3) * dim];
    }
    h[j][channel] = i < 3 ? h[i][channel] : x[(first + i - 3) * dim];
  }
}

// All 64 value lanes share the decay and the three update strengths.
template <int heads>
__global__ void coefficient_kernel(Gdp g, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * 128 + threadIdx.x;
  if (i >= count) return;
  const int h = i % heads;
  const B* row = g.beta_decay ? g.beta_decay + (i / heads) * 3 * heads
                              : g.gate + (i / heads) * 68 * heads + heads * 64;
  const float z = f(g.beta_decay ? g.beta_decay[3 * count + i] : row[3 * heads + h]) + f(g.bias[h]);
  const float log_decay = -expf(f(g.a_log[h])) * (z > 20.f ? z : log1pf(expf(z)));
  const float decay = expf(flash_gdp<heads> ? fmaxf(-20.f, log_decay) : log_decay);
  g.coefficients[i] = make_float4(decay, sigmoid(f(row[h * 3])), sigmoid(f(row[h * 3 + 1])),
                                  sigmoid(f(row[h * 3 + 2])));
}

struct RecurInput {
  float4 q, k[3], coeff;
  // Keep adjacent BF16 values packed through the two-token lookahead.
  uint32_t val[3];
};

template <int heads, int Columns>
__device__ __forceinline__ RecurInput load_input(const Gdp& g, int t, int h, int v, int lane) {
  const int th = t * heads + h;
  const auto* x = reinterpret_cast<const float4*>(g.qk + t * heads * 512) + lane;
  RecurInput a;
  a.q = __ldg(x + h * 32);
  a.coeff = __ldg(g.coefficients + th);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    a.k[i] = __ldg(x + (heads + h * 3 + i) * 32);
    const auto* src = g.filtered_v + (th * 3 + i) * 64 + v;
    if constexpr (Columns == 2) a.val[i] = __ldg(reinterpret_cast<const uint32_t*>(src));
    else a.val[i] = __ldg(src);
  }
  return a;
}

// Adjacent state columns share all four dot-product inputs. Keep each
// column's warp reduction and the order of its three corrections intact.
template <bool Pipeline, int heads, int Columns = 1, bool Checkpoint = false>
__global__ void recur_kernel(Batch b, Gdp g, B* out) {
  dgpp_pdl_wait();
  const int first = b.spans[2 * blockIdx.y], count = b.spans[2 * blockIdx.y + 1];
  if (!count || b.pos[first] < 0) return;
  constexpr int blocks = 64 / (8 * Columns);
  const int h = blockIdx.x / blocks, v = ((blockIdx.x % blocks) * 8 + threadIdx.x / 32) * Columns;
  const int lane = threadIdx.x % 32;
  auto& state = gdp_state<heads>(g.state, b.ids[first]).matrix[h];
  float4 column[Columns];
#pragma unroll
  for (int j = 0; j < Columns; ++j) column[j] = reinterpret_cast<float4*>(state[v + j])[lane];
  RecurInput next, next2;
  if constexpr (Pipeline) {
    next = load_input<heads, Columns>(g, first, h, v, lane);
    next2 = count > 1 && b.pos[first + 1] >= 0 ? load_input<heads, Columns>(g, first + 1, h, v, lane) : next;
  }
  for (int t = first; t < first + count; ++t) {
    if (b.pos[t] < 0) break;
    const int th = t * heads + h;
    const auto cur = Pipeline ? next : load_input<heads, Columns>(g, t, h, v, lane);
    // Read two tokens ahead while the three dependent updates run.
    if constexpr (Pipeline) {
      next = next2;
      if (t + 2 < first + count && b.pos[t + 2] >= 0) next2 = load_input<heads, Columns>(g, t + 2, h, v, lane);
    }
    const auto coeff = cur.coeff;
    const float decay = coeff.x;
    const float beta[] = {coeff.y, coeff.z, coeff.w};
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      auto& s = column[j];
      s.x *= decay;
      s.y *= decay;
      s.z *= decay;
      s.w *= decay;
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float4 k = cur.k[i];
#pragma unroll
      for (int j = 0; j < Columns; ++j) {
        auto& s = column[j];
        const float dot = reduce_warp(s.x * k.x + s.y * k.y + s.z * k.z + s.w * k.w);
        const float delta = (f(B(cur.val[i] >> (16 * j))) - dot) * beta[i];
        s.x += delta * k.x;
        s.y += delta * k.y;
        s.z += delta * k.z;
        s.w += delta * k.w;
      }
    }
    const float4 u = cur.q;
#pragma unroll
    for (int j = 0; j < Columns; ++j) {
      const auto s = column[j];
      const float value = reduce_warp(s.x * u.x + s.y * u.y + s.z * u.z + s.w * u.w);
      if (!lane) out[th * 64 + v + j] = bf(value * 0.08838834764831845f);
      if constexpr (Checkpoint) {
        if (t + 1 == g.checkpoint_rows)
          reinterpret_cast<float4*>(gdp_state<heads>(g.saved, 0).matrix[h][v + j])[lane] = s;
      } else if constexpr (!Pipeline) {
        if (t < b.save) reinterpret_cast<float4*>(gdp_state<heads>(g.saved, t).matrix[h][v + j])[lane] = s;
      }
    }
  }
#pragma unroll
  for (int j = 0; j < Columns; ++j) reinterpret_cast<float4*>(state[v + j])[lane] = column[j];
}

template <int heads>
__global__ void gate_kernel(Gdp g, B* out) {
  dgpp_pdl_wait();
  const int d = threadIdx.x, i = blockIdx.x * 64 + d;
  const int extra = g.packed_projection ? 704 : (g.beta_decay ? 0 : 4);
  const int offset = (blockIdx.x / heads) * extra * heads;
  const float z = f(g.gate[i + offset]);
  const float x = f(out[i]) * (z * sigmoid(z));
  const float inv = rsqrtf(reduce_block(x * x) / 64.f + 1.e-5f);
  out[i] = bf(x * inv * f(g.norm[i % (heads * 64)]));
}
}  // namespace

template <int heads>
void gdp_impl(const Batch& b, const Gdp& g, B* out, cudaStream_t s) {
  dim3 grid(heads * 704 / 128, b.count);
  if (b.rows >= 64 && !b.save) {
    const dim3 tiles(grid.x, grid.y, (b.rows + tile_tokens - 1) / tile_tokens);
    conv_kernel<true, heads><<<tiles, 128, 0, s>>>(b, g);
    commit_history_kernel<heads><<<grid, 128, 0, s>>>(b, g);
  } else {
    conv_kernel<false, heads><<<grid, 128, 0, s>>>(b, g);
  }
  coefficient_kernel<heads><<<(b.rows * heads + 127) / 128, 128, 0, s>>>(g, b.rows * heads);
  if (b.rows >= 64 && !b.save) {
    // Prefills with at least 12 heads have enough blocks to halve the number of
    // warps. Smaller partitions need the parallelism across columns.
    constexpr int columns = heads >= Config::nano_config(2).heads ? 2 : 1;
    const dim3 grid_recur(heads * 8 / columns, b.count);
    if (heads == flash.heads && g.checkpoint_rows)
      recur_kernel<true, heads, columns, true><<<grid_recur, 256, 0, s>>>(b, g, out);
    else
      recur_kernel<true, heads, columns><<<grid_recur, 256, 0, s>>>(b, g, out);
  } else {
    recur_kernel<false, heads><<<dim3(heads * 8, b.count), 256, 0, s>>>(b, g, out);
  }
  gate_kernel<heads><<<b.rows * heads, 64, 0, s>>>(g, out);
  DGPP_CUDA_OK(cudaGetLastError());
}
void gdp(const Batch& b, const Gdp& g, B* out, cudaStream_t s, int local_heads) {
  if (g.checkpoint_rows && (local_heads != flash.heads || b.save || b.count != 1 || b.rows < 64 ||
                            g.checkpoint_rows < 3 || g.checkpoint_rows >= b.rows || !g.saved))
    throw std::invalid_argument("NemoChonk: invalid GDP prefill checkpoint");
  switch (local_heads) {
    case flash.heads: return gdp_impl<flash.heads>(b, g, out, s);
    case 14: return gdp_impl<14>(b, g, out, s);
    case 24: return gdp_impl<24>(b, g, out, s);
    case 12: return gdp_impl<12>(b, g, out, s);
    case 6: return gdp_impl<6>(b, g, out, s);
    default: throw std::invalid_argument("NemoChonk: unsupported GDP head count");
  }
}

template <int hidden>
void transition(B* residual, const B* update, const B* extra, const B* write, const B* retention,
                     int rows, cudaStream_t s, WideRead a, WideRead b, int first, int count) {
  if (rows >= 512) {
    if (b.out) transition_kernel<2, 2, hidden><<<count, 128, 0, s>>>(residual, update, extra, write, retention, a, b, rows, first);
    else transition_kernel<1, 2, hidden><<<count, 128, 0, s>>>(residual, update, extra, write, retention, a, b, rows, first);
  } else {
    if (b.out) transition_kernel<2, 1, hidden><<<count, 256, 0, s>>>(residual, update, extra, write, retention, a, b, rows, first);
    else transition_kernel<1, 1, hidden><<<count, 256, 0, s>>>(residual, update, extra, write, retention, a, b, rows, first);
  }
  DGPP_CUDA_OK(cudaGetLastError());
}
void encode_mx(const B* x, int rows, int width, MxRows dst, cudaStream_t s, bool relu2) {
  if (rows % 128 || width % 128) throw std::invalid_argument("NemoChonk: incomplete MXFP8 scale tile");
  const dim3 grid((width + 511) / 512, rows);
  if (relu2) encode_mx_kernel<true><<<grid, 128, 0, s>>>(x, width, dst);
  else encode_mx_kernel<false><<<grid, 128, 0, s>>>(x, width, dst);
  DGPP_CUDA_OK(cudaGetLastError());
}

void wy_conv(Batch b, Gdp g, cudaStream_t s) {
  constexpr int groups = heads * 704 / 128;
  conv_kernel<true, heads, true><<<dim3(groups, 1, (b.rows + 7) / 8), 128, 0, s>>>(b, g);
  commit_history_kernel<heads><<<groups, 128, 0, s>>>(b, g);
  DGPP_CUDA_OK(cudaGetLastError());
}

void wy_gate(Batch b, Gdp g, B* out, cudaStream_t s) {
  gate_kernel<heads><<<b.rows * heads, 64, 0, s>>>(g, out);
  DGPP_CUDA_OK(cudaGetLastError());
}

void wide_transition(B* residual, const B* update, const B* extra, const B* write, const B* retention,
                     int rows, cudaStream_t s, WideRead a, WideRead b, int width, int first, int count, MxRows mx) {
  if (count < 0) count = rows - first;
  if (!count) return;
  if (mx.codes) {
    if (width != hidden || rows % 128) throw std::invalid_argument("NemoChonk: invalid MXFP8 transition");
    if (b.out) transition_kernel<2, 2, hidden, true><<<count, 128, 0, s>>>(
        residual, update, extra, write, retention, a, b, rows, first, mx);
    else transition_kernel<1, 2, hidden, true><<<count, 128, 0, s>>>(
        residual, update, extra, write, retention, a, b, rows, first, mx);
    DGPP_CUDA_OK(cudaGetLastError());
  } else if (width == nano_hidden) transition<nano_hidden>(residual, update, extra, write, retention, rows, s, a, b, first, count);
  else transition<hidden>(residual, update, extra, write, retention, rows, s, a, b, first, count);
}
void wide_read(const B* x, const B* r, const B* w, B* out, int rows, cudaStream_t s,
               const B* read2, const B* weight2, B* out2, int width) {
  const dim3 grid(rows, out2 ? 2 : 1);
  if (width == nano_hidden)
    norm_kernel<nano_hidden, true, false><<<grid, 256, 0, s>>>(x, r, w, nullptr, out, read2, weight2, out2);
  else norm_kernel<hidden, true, false><<<grid, 256, 0, s>>>(x, r, w, nullptr, out, read2, weight2, out2);
}
void wide_write(B* x, const B* u, const B* extra, const B* w, const B* keep, int rows, cudaStream_t s,
                bool rank_major, int width, int world) {
  const dim3 grid(width / 256, rows);
  if (width == nano_hidden) {
    if (rank_major) write_kernel<true, nano_hidden><<<grid, 256, 0, s>>>(x, u, extra, w, keep);
    else write_kernel<false, nano_hidden><<<grid, 256, 0, s>>>(x, u, extra, w, keep);
  } else if (rank_major && world == 3) write_kernel<true, hidden, 3><<<grid, 256, 0, s>>>(x, u, extra, w, keep);
  else if (rank_major) write_kernel<true, hidden><<<grid, 256, 0, s>>>(x, u, extra, w, keep);
  else write_kernel<false, hidden><<<grid, 256, 0, s>>>(x, u, extra, w, keep);
}
void normalize(const B* x, const B* w, const B* bias, B* out, int rows, int width, cudaStream_t s,
               int index_stride) {
  if (width == latent && !bias) norm_kernel<latent, false, false><<<rows, 256, 0, s>>>(x, nullptr, w, nullptr, out);
  else if (width == hidden && !bias) norm_kernel<hidden, false, false><<<rows, 256, 0, s>>>(x, nullptr, w, nullptr, out);
  else if (width == hidden && bias) norm_kernel<hidden, false, true><<<rows, 256, 0, s>>>(x, nullptr, w, bias, out);
  else if (width == nano_latent && !bias) norm_kernel<nano_latent, false, false><<<rows, 256, 0, s>>>(x, nullptr, w, nullptr, out);
  else if (width == nano_hidden && !bias) norm_kernel<nano_hidden, false, false><<<rows, 256, 0, s>>>(x, nullptr, w, nullptr, out);
  else if (width == nano_hidden && bias) norm_kernel<nano_hidden, false, true><<<rows, 256, 0, s>>>(x, nullptr, w, bias, out);
  else if (width == 128 && bias)
    norm_kernel<128, false, true><<<rows, 128, 0, s>>>(x, nullptr, w, bias, out, nullptr, nullptr, nullptr,
                                                      nullptr, nullptr, index_stride);
  else throw std::invalid_argument("unsupported NemoChonk norm");
}
void normalize_index(const B* x, const B* w, const B* bias, B* out, int rows,
                     const int64_t* pos, int32_t* skip, cudaStream_t s) {
  if (rows < 1 || rows > 32) throw std::invalid_argument("index decode rows outside [1, 32]");
  norm_kernel<hidden, false, true><<<rows, 256, 0, s>>>(x, nullptr, w, bias, out, nullptr, nullptr, nullptr, pos, skip);
  DGPP_CUDA_OK(cudaGetLastError());
}
void activate(B* x, int count, cudaStream_t s) {
  relu_kernel<<<(count + 255) / 256, 256, 0, s>>>(x, count);
}
void route(const float* logits, const float* bias, int32_t* ids, float* weights, int rows, cudaStream_t s,
           bool score_bias) {
  if (score_bias) route_kernel<false, true><<<rows, experts, 0, s>>>(logits, bias, ids, weights, nullptr, nullptr);
  else route_kernel<false, false><<<rows, experts, 0, s>>>(logits, bias, ids, weights, nullptr, nullptr);
}
void route_columns(const B* wire, const float* bias, int32_t* ids, float* weights, uint8_t* codes,
                   uint8_t* scales, int rows, cudaStream_t s, bool nano, int world) {
  const auto* logits = reinterpret_cast<const float*>(wire);
  if (nano) route_kernel<true, true><<<dim3(rows, 2), experts, 0, s>>>(logits, bias, ids, weights, codes, scales);
  else if (world == 3) route_kernel<true, false, 3><<<dim3(rows, 2), experts, 0, s>>>(logits, bias, ids, weights, codes, scales);
  else route_kernel<true, false><<<dim3(rows, 2), experts, 0, s>>>(logits, bias, ids, weights, codes, scales);
}
void combine(const float* x, const float* weights, const int32_t* order, const int64_t* pos,
             B* out, int rows, cudaStream_t s, RouteCounts* counts, const int32_t* tiles, int width) {
  const dim3 grid(width / 256, rows);
  if (counts && tiles) combine_kernel<true><<<grid, 256, 0, s>>>(x, weights, order, pos, out, counts, tiles);
  else combine_kernel<false><<<grid, 256, 0, s>>>(x, weights, order, pos, out, nullptr, nullptr);
}

namespace {
// The reference uses one upward-rounded power-of-two scale per 128
// values, separately for the index, K and V.
__global__ void cache_kernel(Batch b, SparseCache c, Index x, bool select) {
  dgpp_pdl_wait();
  const int t = blockIdx.y, part = blockIdx.x, d = threadIdx.x;
  const int pos = int(b.pos[t]);
  if (pos < 0) return;
  const int phys = c.table[b.ids[t] * c.blocks + pos / block] * block + pos % block;
  const bool query = part >= 5;
  if (query && (!select || pos < topk)) return;
  // Append every valid K/V and index key, but only form the last valid
  // query in each padded draft group. Other walks have stride one.
  if (query && x.query_stride > 1 && (t + 1) % x.query_stride && b.pos[t + 1] >= 0) return;
  const int row = query && x.query_stride > 1 ? t / x.query_stride : t;
  const int head = part - 5;
  // The selector scores eight heads per row. Pad the four unused
  // Nano heads with zeros before the shared FP8 tensor-core scoring.
  if (head >= x.index_heads) {
    x.q8[(row * 8 + head) * 128 + d] = 0;
    if (!d) x.folded[row * 8 + head] = 0;
    return;
  }
  const int scale_index = phys * 2 + part % 2;
  const B* src = part < 2 ? x.k + x.kv_stride * t + part * 128 :
                 part < 4 ? x.v + x.kv_stride * t + (part - 2) * 128 :
                 part == 4 ? x.idx_k + t * 128 : x.idx_q + (row * x.index_heads + head) * 128;
  uint8_t* dst = part < 2 ? c.k + size_t(scale_index) * 128 :
                 part < 4 ? c.v + size_t(scale_index) * 128 :
                 part == 4 ? c.index + size_t(phys) * 128 : x.q8 + (row * 8 + head) * 128;
  const float value = f(src[d]);
  const float maximum = fmaxf(part >= 4 ? 1.e-10f : 0.f, reduce_block<true>(fabsf(value)));
  const float scale = __uint_as_float((__float_as_uint(maximum / 448.f) + 0x7fffffu) & 0x7f800000u);
  dst[d] = __nv_cvt_float_to_fp8(scale ? value / scale : 0.f, __NV_SATFINITE, __NV_E4M3);
  if (d == 0) {
    if (part < 2) c.ks[scale_index] = scale;
    else if (part < 4) c.vs[scale_index] = scale;
    else if (part == 4) c.scales[phys] = scale;
    else x.folded[row * 8 + head] = f(x.weights[row * x.index_heads + head]) * scale *
                                       (x.index_heads == 4 ? 0.04419417382415922f : 1.f / 32.f);
  }
}
__global__ void causal_kernel(const int64_t* pos, int32_t* selected, int32_t* counts) {
  dgpp_pdl_wait();
  const int t = blockIdx.x, n = int(pos[t]) + 1;
  if (!threadIdx.x) counts[t] = n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) selected[t * topk + i] = i;
}
__global__ void pack_selected_kernel(const int32_t* selected, uint16_t* packed) {
  dgpp_pdl_wait();
  for (int j = threadIdx.x; j < topk; j += blockDim.x) {
    const int i = blockIdx.x * topk + j;
    packed[i] = static_cast<uint16_t>(selected[i]);
  }
}
__global__ void finish_selected_kernel(const uint16_t* packed, int32_t* selected, int32_t* counts) {
  dgpp_pdl_wait();
  if (!threadIdx.x) counts[blockIdx.x] = topk;
  if (!packed) return;
  for (int j = threadIdx.x; j < topk; j += blockDim.x) {
    const int i = blockIdx.x * topk + j;
    selected[i] = packed[i];
  }
}
__global__ void cast_kernel(const float* x, B* out, int count) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = bf(x[i]);
}

// One block per visible token. Materialize one contiguous BF16 page
// in logical token order, using the very same conversion as the warp.
__global__ void stage_prefill_kernel(SparseCache p, const int32_t* requests, int rows,
                                      B* k, B* v, int32_t* page) {
  dgpp_pdl_wait();
  const int t = blockIdx.x;
  const int phys = p.table[requests[0] * p.blocks + t / block] * block + t % block;
  const bool value = threadIdx.x >= 64;
  const int d = threadIdx.x % 64 * 4;
  const uint32_t packed = *reinterpret_cast<const uint32_t*>((value ? p.v : p.k) + phys * 256 + d);
  const float scale = (value ? p.vs : p.ks)[phys * 2 + d / 128];
  uint2 out;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t lo = qsa_decode_fp8_bf16(uint8_t(packed >> (16 * i)), scale);
    const uint32_t hi = qsa_decode_fp8_bf16(uint8_t(packed >> (16 * i + 8)), scale);
    (i ? out.y : out.x) = lo | (hi << 16);
  }
  *reinterpret_cast<uint2*>((value ? v : k) + t * 256 + d) = out;
  // One page in one temporary request. The first zero maps the page,
  // and the remaining zeros name that request for every query.
  if (!threadIdx.x) {
    if (!t) page[0] = 0;
    if (t < rows) page[t + 1] = 0;
  }
}
}  // namespace

void staged_prefill(const SparseCache& p, const int32_t* requests, int visible,
                    const B* q, const int32_t* selected, const int32_t* counts,
                    int rows, int local_heads, float* scratch, float* output, cudaStream_t stream,
                    int query_stride) {
  auto* k = reinterpret_cast<B*>(scratch);
  auto* v = k + visible * 256;
  auto* page = reinterpret_cast<int32_t*>(v + visible * 256);
  stage_prefill_kernel<<<visible, 128, 0, stream>>>(p, requests, rows, k, v, page);
  DGPP_CUDA_OK(cudaGetLastError());
  qsa_attn_prefill_warp(q, query_stride ? query_stride : local_heads * 256, k, v, page + 1, selected, topk, counts, rows,
                        local_heads, 1, visible, page, 1, 1.f / 16.f, output, stream);
}

void append(const Batch& b, SparseCache c, Index x, bool select, cudaStream_t s) {
  cache_kernel<<<dim3(select ? 13 : 5, b.rows), 128, 0, s>>>(b, c, x, select);
  DGPP_CUDA_OK(cudaGetLastError());
}
void causal_list(const Batch& b, int32_t* selected, int32_t* counts, cudaStream_t s) {
  causal_kernel<<<b.rows, 256, 0, s>>>(b.pos, selected, counts);
}
void pack_selected(const int32_t* selected, uint16_t* packed, int rows, cudaStream_t s) {
  pack_selected_kernel<<<rows, 256, 0, s>>>(selected, packed);
  DGPP_CUDA_OK(cudaGetLastError());
}
void finish_selected(const uint16_t* packed, int32_t* selected, int32_t* counts, int rows, cudaStream_t s) {
  finish_selected_kernel<<<rows, 256, 0, s>>>(packed, selected, counts);
  DGPP_CUDA_OK(cudaGetLastError());
}
void cast_rows(const float* x, B* out, int count, cudaStream_t s) {
  cast_kernel<<<(count + 255) / 256, 256, 0, s>>>(x, out, count);
}

template <int hidden, int World = ranks>
__global__ void add_columns_kernel(const B* wire, const B* shared, B* out) {
  dgpp_pdl_wait();
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int i = blockIdx.y * hidden + d;
  out[i] = bf(f(wire[column_index<hidden, World>(d)]) + f(shared[i]));
}
void add_columns(const B* wire, const B* shared, B* out, int rows, cudaStream_t stream, int width, int world) {
  if (width == nano_hidden)
    add_columns_kernel<nano_hidden><<<dim3(width / 256, rows), 256, 0, stream>>>(wire, shared, out);
  else if (world == 3)
    add_columns_kernel<hidden, 3><<<dim3(width / 256, rows), 256, 0, stream>>>(wire, shared, out);
  else add_columns_kernel<hidden><<<dim3(width / 256, rows), 256, 0, stream>>>(wire, shared, out);
  DGPP_CUDA_OK(cudaGetLastError());
}

namespace {
// TP1 needs both halves of the input on every row. Emit MXFP8
// directly so that the decode graph contains only kernel nodes.
__global__ void quantize_draft_kernel(const B* embedding, const B* previous, uint8_t* codes, uint8_t* scales) {
  dgpp_pdl_wait();
  const int offset = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const int row = blockIdx.y;
  const auto* src = offset < nano_hidden ? embedding : previous;
  const auto bits = *reinterpret_cast<const uint2*>(src + row * nano_hidden + offset % nano_hidden);
  const float values[] = {f(B(bits.x)), f(B(bits.x >> 16)), f(B(bits.y)), f(B(bits.y >> 16))};
  const int dst = row * 2 * nano_hidden + offset;
  store_mxfp8_group4(values, codes + dst, scales + dst / 32);
}

// The initial proposal follows the accepted prefix of the verify pass.
// spec_draft_rows stages -1 beyond it. For an inactive request the picker
// addresses the first row and ignores its prediction.
__device__ __forceinline__ int draft_row(const int64_t* pos, int base, int stride) {
  int last = base + stride - 1;
  while (last > base && pos[last] < 0) --last;
  return last;
}
__global__ void gather_draft_inputs_kernel(Batch b, const uint4* residual, const uint4* normalized,
                                           int32_t* ids, int64_t* last, uint4* x, uint4* y, int stride, int width) {
  dgpp_pdl_wait();
  const int q = blockIdx.x, row = draft_row(b.pos, q * stride, stride);
  if (!threadIdx.x) {
    last[q] = b.pos[row];
    ids[q] = b.ids[row];
  }
  for (int i = threadIdx.x; i < width; i += blockDim.x) x[q * width + i] = residual[row * width + i];
  for (int i = threadIdx.x; i < width; i += blockDim.x) y[q * width + i] = normalized[row * width + i];
}
__global__ void scatter_draft_outputs_kernel(const int64_t* pos, const uint4* x, const float4* logits,
                                              uint4* states, float4* out, int stride, int cols, int width) {
  dgpp_pdl_wait();
  const int q = blockIdx.y, row = draft_row(pos, q * stride, stride);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < cols) states[row * cols + i] = x[q * cols + i];
  if (i < width) out[row * width + i] = logits[q * width + i];
}
}  // namespace

void quantize_draft_inputs(const B* embedding, const B* previous, uint8_t* codes, uint8_t* scales,
                           int rows, cudaStream_t s) {
  static_assert(nano_hidden % (4 * 128) == 0);
  quantize_draft_kernel<<<dim3(2 * nano_hidden / (4 * 128), rows), 128, 0, s>>>(embedding, previous, codes, scales);
  DGPP_CUDA_OK(cudaGetLastError());
}

void gather_draft_inputs(const Batch& b, const B* residual, const B* normalized, int32_t* ids, int64_t* last,
                         B* x, B* y, int requests, cudaStream_t s, int width) {
  gather_draft_inputs_kernel<<<requests, 256, 0, s>>>(
      b, reinterpret_cast<const uint4*>(residual), reinterpret_cast<const uint4*>(normalized), ids, last,
      reinterpret_cast<uint4*>(x), reinterpret_cast<uint4*>(y), b.rows / requests, width / 8);
  DGPP_CUDA_OK(cudaGetLastError());
}

void scatter_draft_outputs(const int64_t* pos, const B* x, const float* logits, B* states, float* out,
                           int requests, int stride, cudaStream_t s, int hidden_size, int vocab_count) {
  const int width = vocab_count / 4;
  scatter_draft_outputs_kernel<<<dim3((width + 255) / 256, requests), 256, 0, s>>>(
      pos, reinterpret_cast<const uint4*>(x), reinterpret_cast<const float4*>(logits),
      reinterpret_cast<uint4*>(states), reinterpret_cast<float4*>(out), stride, hidden_size / 8, width);
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp::nemo
