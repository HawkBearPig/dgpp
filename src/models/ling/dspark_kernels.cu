#include <cuda_bf16.h>

#include "common/cuda_check.hpp"
#include "kernels/pdl.cuh"
#include "models/ling/dspark_kernels.hpp"

namespace dgpp::ling::dspark {
namespace {
using B = __nv_bfloat16;
__device__ float wsum(float x) {
  for (int j = 16; j; j >>= 1) x += __shfl_xor_sync(0xffffffff, x, j);
  return x;
}

__device__ int physical(Pages p, int req, int pos) {
  return p.table[req * p.blocks + pos / Page] * Page + pos % Page;
}

// Each draft layer owns a latent plane with one extra physical page. The
// five temporary query rows per slot land there, never in a shared prefix.
// The attention list contains physical token indices for the identity map.
template <bool Query>
__global__ void store(Pages p, const int* reqs, const int64_t* pos, int request, int off,
                      const B* kv, const B* norm, B* cache, B* q, int* lists, int* counts) {
  dgpp_pdl_wait();
  const int t = threadIdx.x, j = t % 32, warp = t / 32;
  const int r = blockIdx.x + off;
  const int at = pos[r];
  if (at < 0) {
    if constexpr (Query) {
      if (!t) counts[r] = 0;
    }
    return;
  }
  const int req = Query ? request : reqs[r];
  const int index = Query ? p.blocks * Page + r : physical(p, req, at);
  int4 coord;
  if constexpr (Query) {
    const int start = pos[off];
    const int first = max(0, start - Window);
    int n = Block;
    while (n > 0 && pos[off + n - 1] < 0) --n;
    int* chosen = lists + r * List;
    for (int i = t; i < start - first; i += 256) chosen[i] = physical(p, req, first + i);
    if (t < n) chosen[start - first + t] = p.blocks * Page + off + t;
    if (t == 0) counts[r] = start - first + n;
    const int x = start > 0 ? p.coordinates[physical(p, req, start - 1)].x + 1 : 0;
    const int delta = x + int(blockIdx.x);
    coord = make_int4(delta, delta, delta, 0);
  } else {
    coord = p.coordinates[index];
  }
  B* dst = cache + size_t(index) * (L + Rot);
  kv += r * (L + Rot);
  float a = kv[t], b = kv[t + 256];
  __shared__ float part[8];
  const float sq = wsum(a * a + b * b);
  if (!j) part[warp] = sq;
  __syncthreads();
  const float inv = rsqrtf(wsum(j < 8 ? part[j] : 0.f) / L + 1.e-6f);
  dst[t] = a * inv * float(norm[t]);
  dst[t + 256] = b * inv * float(norm[t + 256]);
  const int u = j >= 24 ? coord.x : (j % 2 == 0 ? coord.y : coord.z);
  const B* pair = reinterpret_cast<const B*>(p.rope) + abs(u) * Rot + j;
  const float c = pair[0], s = u < 0 ? -float(pair[Rot / 2]) : float(pair[Rot / 2]);
  for (int h = warp; h < (Query ? A + 1 : 1); h += 8) {
    B* out = h ? q + (r * A + h - 1) * (128 + Rot) + 128 : dst + L;
    const B* src = h ? out : kv + L;
    const float x = src[2 * j], y = src[2 * j + 1];
    out[2 * j] = x * c - y * s;
    out[2 * j + 1] = x * s + y * c;
  }
}

__global__ void add(B* dst, const B* src) {
  dgpp_pdl_wait();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  dst[i] = float(dst[i]) + float(src[i]);
}
__global__ void choose(const float* logits, const float* bias, int* ids, float* weights) {
  dgpp_pdl_wait();
  __shared__ float raw[128], adjusted[128], group[8];
  int t = threadIdx.x, row = blockIdx.x;
  raw[t] = 1.f / (1.f + expf(-logits[row * 128 + t]));
  adjusted[t] = raw[t] + bias[t];
  __syncthreads();
  if (t < 8) {
    float a = -INFINITY, b = -INFINITY;
    for (int j = 0; j < 16; ++j) {
      float v = adjusted[16 * t + j];
      b = fmaxf(b, fminf(a, v));
      a = fmaxf(a, v);
    }
    group[t] = a + b;
  }
  __syncthreads();
  if (t) return;
  int keep = 0;
  for (int j = 0; j < 4; ++j) {
    int i = 0;
    for (int k = 1; k < 8; k++)
      if (group[k] > group[i]) i = k;
    keep |= 1 << i;
    group[i] = -INFINITY;
  }
  float den = 0;
  for (int j = 0; j < 4; ++j) {
    // Inactive capture rows may carry NaNs. Keep even those accesses
    // in bounds. Live logits use the deterministic lowest-id tie break.
    int id = 0;
    float mx = -INFINITY;
    for (int k = 0; k < 128; k++)
      if ((keep & (1 << (k / 16))) && adjusted[k] > mx) {
        mx = adjusted[k];
        id = k;
      }
    ids[5 * row + j] = id;
    weights[5 * row + j] = raw[id];
    den += raw[id];
    adjusted[id] = -INFINITY;
  }
  for (int j = 0; j < 4; ++j) weights[5 * row + j] *= den > 0.f ? 2.5f / den : 0.f;
  ids[5 * row + 4] = 128;
  weights[5 * row + 4] = 1;
}
__device__ __forceinline__ float dot(const B* x, const B* w, int width) {
  float acc = 0;
  for (int j = 8 * (threadIdx.x % 32); j < width; j += 256) {
    const uint4 aa = *reinterpret_cast<const uint4*>(x + j);
    const uint4 bb = *reinterpret_cast<const uint4*>(w + j);
    const auto* a = reinterpret_cast<const B*>(&aa);
    const auto* b = reinterpret_cast<const B*>(&bb);
#pragma unroll
    for (int k = 0; k < 8; k++) acc = fmaf(float(a[k]), float(b[k]), acc);
  }
  return wsum(acc);
}
__global__ void gate_up(const B* x, const B* matrices, const int* route, B* mid) {
  dgpp_pdl_wait();
  int i = blockIdx.y, j = blockIdx.x * 8 + threadIdx.x / 32;
  auto ex = matrices + route[i] * 3 * H * I;
  float a = dot(x + i / 5 * H, ex + j * H, H);
  float b = dot(x + i / 5 * H, ex + (I + j) * H, H);
  if (!(threadIdx.x & 31)) {
    float g = __float2bfloat16(a), u = __float2bfloat16(b);
    mid[i * I + j] = float(__float2bfloat16(g / (1.f + expf(-g)))) * u;
  }
}
__global__ void expert_down(const B* x, const B* matrices, const int* ids, B* out) {
  dgpp_pdl_wait();
  int i = blockIdx.y, j = blockIdx.x * 8 + threadIdx.x / 32;
  float v = dot(x + i * I, matrices + (ids[i] * 3 + 2) * H * I + j * I, I);
  if (!(threadIdx.x & 31)) out[i * H + j] = v;
}
__global__ void merge(B* x, const float* w, const B* out) {
  dgpp_pdl_wait();
  int i = blockIdx.x * 256 + threadIdx.x, row = i / H, j = i % H;
  float r = 0;
  for (int k = 0; k < 4; k++) r = fmaf(w[5 * row + k], float(out[(5 * row + k) * H + j]), r);
  B val = float(__float2bfloat16(r)) + float(out[(5 * row + 4) * H + j]);
  x[i] = val;
}
}  // namespace

void append(Pages p, const int32_t* requests, const int64_t* positions, int rows,
            const uint16_t* kv, const uint16_t* scale, uint16_t* cache, cudaStream_t s) {
  store<false><<<rows, 256, 0, s>>>(p, requests, positions, 0, 0, reinterpret_cast<const B*>(kv),
                                    reinterpret_cast<const B*>(scale), reinterpret_cast<B*>(cache),
                                    nullptr, nullptr, nullptr);
  DGPP_CUDA_OK(cudaGetLastError());
}

void stage(Pages p, int req, const int64_t* positions, int offset, const uint16_t* kv,
           const uint16_t* scale, uint16_t* cache, uint16_t* q, int* selected, int* counts,
           cudaStream_t s) {
  store<true><<<Block, 256, 0, s>>>(p, nullptr, positions, req, offset,
                                    reinterpret_cast<const B*>(kv),
                                    reinterpret_cast<const B*>(scale), reinterpret_cast<B*>(cache),
                                    reinterpret_cast<B*>(q), selected, counts);
  DGPP_CUDA_OK(cudaGetLastError());
}

void experts(const uint16_t* x, const float* logits, const float* bias, const uint16_t* matrices,
             int* ids, float* weights, uint16_t* mid, uint16_t* out, uint16_t* sum, int rows,
             cudaStream_t s) {
  const auto* w = reinterpret_cast<const B*>(matrices);
  choose<<<rows, E, 0, s>>>(logits, bias, ids, weights);
  gate_up<<<dim3(I / 8, 5 * rows), 256, 0, s>>>(reinterpret_cast<const B*>(x), w, ids,
                                                reinterpret_cast<B*>(mid));
  expert_down<<<dim3(H / 8, 5 * rows), 256, 0, s>>>(reinterpret_cast<const B*>(mid), w, ids,
                                                    reinterpret_cast<B*>(out));
  merge<<<rows * H / 256, 256, 0, s>>>(reinterpret_cast<B*>(sum), weights,
                                       reinterpret_cast<B*>(out));
  DGPP_CUDA_OK(cudaGetLastError());
}
void residual(uint16_t* dst, const uint16_t* src, int rows, cudaStream_t s) {
  add<<<rows * H / 256, 256, 0, s>>>(reinterpret_cast<B*>(dst), reinterpret_cast<const B*>(src));
  DGPP_CUDA_OK(cudaGetLastError());
}
}  // namespace dgpp::ling::dspark
