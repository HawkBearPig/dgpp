// Included only by the interval diagnostic's build of attention.cu,
// inside dgpp::hy41. The graph owns the activation dependency. Early and
// late use the same cubin, with a programmatic or ordinary incoming edge.
namespace {

enum IntervalProduct { PairedOutput, Low, Gate, HighQuery, AttentionOutput, PairedInput };

// Each warp consumes eight output channels. For Low and PairedInput
// stage superblocks 1 and 2 in their packed format, alongside the fully
// decoded first block in registers. Each superblock has three planes of
// 32 uint4s per channel. A four-lane group copies four adjacent vectors
// at a time. XOR the low bit of the shared column on alternate stripes
// so that both the copy and the later even/odd vector reads use distinct
// banks. All exchanges stay within a warp.
template <int Threads, int Planes = 6>
__device__ __forceinline__ void interval_copy_tail(uint4* tile, const uint4* row) {
  const int t = threadIdx.x % 4;
#pragma unroll 1
  for (int plane = 0; plane < Planes; ++plane) {
#pragma unroll
    for (int stripe = 0; stripe < 8; ++stripe) {
      const auto* src = row + 96 + plane * 32 + stripe * 4 + t;
      auto* dst = tile + (plane * 8 + stripe) * Threads + (threadIdx.x ^ (stripe & 1));
      const unsigned address = __cvta_generic_to_shared(dst);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(address), "l"(src)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
}

template <int Threads>
__device__ __forceinline__ uint4 interval_tail(const uint4* tile, int plane, int u) {
  const unsigned stripe = u / 4;
  const unsigned lane = (threadIdx.x & ~3u) + ((u & 3) ^ (stripe & 1));
  return tile[(plane * 8 + stripe) * Threads + lane];
}

// A volatile load keeps mutable data below griddepcontrol.wait even if
// the compiler can fold the whole address from immutable launch data.
__device__ __forceinline__ uint4 interval_activation(const B* act, int off, bool live) {
  uint4 x{};
  if (live)
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "l"(act + off)
                 : "memory");
  return x;
}

__device__ __forceinline__ void interval_mma(float (&sum)[4], uint4 x, uint4 v) {
  const uint32_t x0[] = {x.x, 0, x.y, 0}, x1[] = {x.z, 0, x.w, 0};
  const uint32_t v0[] = {v.x, v.y}, v1[] = {v.z, v.w};
  sink_tc::mma_bf16_16816(sum, x0, v0);
  sink_tc::mma_bf16_16816(sum, x1, v1);
}

template <IntervalProduct Kind>
__global__ __launch_bounds__(128) void interval_product_kernel(const __grid_constant__ PackedGroup g,
                                                               int rows, const int64_t*, int) {
  dgpp_pdl_preamble();
  constexpr bool low = Kind == Low, input = Kind == PairedInput;
  constexpr bool full = low || input;
  constexpr int threads = low ? 32 : input ? 96 : 128;
  constexpr int k = Kind == HighQuery ? 1024 : Kind == AttentionOutput ? 4096 : 3072;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, t = lane % 4;
  // The low projection owns 256 Q channels followed by 144 KV channels.
  // Assign exactly one warp per eight, avoiding the padded half CTA.
  const int j = low ? int(blockIdx.x >= 32) : input ? warp : 0;
  const int base = int(blockIdx.x);
  const int n0 = (low ? base - j * 32 : input ? base : base * 4 + warp) * 8;
  const auto& p = g.p[j];
  const auto& w = p.w;
  const int n = n0 + r;
  const auto* row = reinterpret_cast<const uint4*>(w.packed) + n * (k * 3 / 32);
  const uint32_t eb = w.rows[2*n], ew = w.rows[2*n+1], ee = w.rows[2*n+2];
  const uint32_t base7 = (ew >> 23) << 7;
  auto offset = [&](int s, int i) { return s*256 + (i/2)*64 + t*16 + (i%2)*8; };
  auto decode = [&](uint4 sm, uint32_t exp, int s, int i) {
    const int col = offset(s, i);
    if (ew & kBf12RawRow)
      return *reinterpret_cast<const uint4*>(w.raw + (ew & ~kBf12RawRow) * k + col);
    return expand_pairs((s & 1) ? sm.z : sm.x, (s & 1) ? sm.w : sm.y, exp, base7, col, w.esc,
                        eb, ee);
  };
  uint4 a[8], b[8], e[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int u = (i / 2) * 8 + t * 2 + i % 2;
    a[i] = row[u];
    b[i] = row[32 + u];
    e[i] = row[64 + u];
  }
  extern __shared__ __align__(16) uint4 interval_tile[];
  if constexpr (full) interval_copy_tail<threads>(interval_tile, row);
  uint4 head[4][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int s = 0; s < 4; ++s)
      head[s][i] = decode(s < 2 ? a[i] : b[i], bf12_gemv::word_of(e[i], s), s, i);
  }
  // Nothing above consumes the producer's mutable data. Every fragment
  // below follows the same K and MMA order as packed_narrow_kernel.
  dgpp_pdl_wait();
  float sum[4] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint4 x[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      x[i] = interval_activation(p.act, r*k + offset(s, i), r < rows);
#pragma unroll
    for (int i = 0; i < 8; ++i) interval_mma(sum, x[i], head[s][i]);
  }
  if constexpr (full) {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
  }
  // Gate and O are each 18 MiB. Stream their remaining superblocks
  // directly once rather than retaining the whole projection on chip.
#pragma unroll 1
  for (int sb = 1; sb < k / 1024; ++sb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int u = (i / 2) * 8 + t * 2 + i % 2;
      if constexpr (full) {
        const int plane = (sb - 1) * 3;
        a[i] = interval_tail<threads>(interval_tile, plane, u);
        b[i] = interval_tail<threads>(interval_tile, plane+1, u);
        e[i] = interval_tail<threads>(interval_tile, plane+2, u);
      } else {
        const auto* src = row + sb*96;
        a[i] = src[u];
        b[i] = src[32+u];
        e[i] = src[64+u];
      }
    }
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      uint4 x[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = interval_activation(p.act, r*k + offset(4*sb+s, i), r < rows);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint4 v = decode(s < 2 ? a[i] : b[i], bf12_gemv::word_of(e[i], s), 4*sb+s, i);
        interval_mma(sum, x[i], v);
      }
    }
  }
  const uint32_t bits = sink_tc::pack_bf16x2(sum[0], sum[1]);
  if constexpr (!input) {
    if (r < rows)
      *reinterpret_cast<uint32_t*>(static_cast<B*>(p.out) + r*w.n + n0 + t*2) = bits;
  } else {
    // Reuse only the up warp's retired shared slots for its rounded
    // product. The partner must see this BF16 rounding before SwiGLU.
    if (j == 2) {
      __syncwarp();
      interval_tile[threadIdx.x].x = bits;
    }
    __syncthreads();
    if (r >= rows || j == 2) return;
    B* dst = static_cast<B*>(g.p[0].out) + r*384 + n0 + t*2;
    if (!j) {
      *reinterpret_cast<uint32_t*>(dst) = bits;
    } else {
      const uint32_t partner = interval_tile[64+lane].x;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float gate = bf16_bits_to_float(B(bits >> (16*i)));
        const float up = bf16_bits_to_float(B(partner >> (16*i)));
        dst[rows*384+i] = swiglu_clamp(gate, up, INFINITY);
      }
    }
  }
}

bool interval_shape(const cudaKernelNodeParams& h) {
  return h.kernelParams && !h.extra && h.blockDim.y == 1 && h.blockDim.z == 1 && h.gridDim.z == 1;
}
}  // namespace

extern "C" bool hy41_interval_product(cudaKernelNodeParams* h, int rows, int kind, int mode) {
  if (!h || rows < 1 || rows > 4 || kind < 0 || kind > 5 || mode < 0 || mode > 3 ||
      !interval_shape(*h) || h->gridDim.y != 1)
    return false;
  constexpr unsigned blocks[] = {96, 13, 128, 128, 96, 48};
  constexpr unsigned threads[] = {64, 128, 128, 128, 128, 96};
  constexpr int count[] = {2, 2, 1, 1, 1, 3}, k[] = {1536, 3072, 3072, 1024, 4096, 3072};
  constexpr int width[] = {768, 256, 4096, 4096, 3072, 384};
  void* original = reinterpret_cast<void*>(packed_narrow_kernel<true>);
  if (kind == PairedOutput) original = reinterpret_cast<void*>(hybrid_packed_narrow_kernel<false>);
  if (kind == AttentionOutput) original = reinterpret_cast<void*>(packed_narrow_kernel<false>);
  if (kind == PairedInput)
    original = reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::LatentAndSwiGLU>);
  if (h->func != original || h->gridDim.x != blocks[kind] || h->blockDim.x != threads[kind] ||
      h->sharedMemBytes != (kind == AttentionOutput ? 2*264*rows*sizeof(B) : 0) ||
      *static_cast<const int*>(h->kernelParams[1]) != rows ||
      *static_cast<const int64_t* const*>(h->kernelParams[2]))
    return false;
  const auto& g = *static_cast<const PackedGroup*>(h->kernelParams[0]);
  if (g.count != count[kind] || !g.p[0].out) return false;
  for (int i = 0; i < g.count; ++i) {
    const auto& p = g.p[i];
    const int n = kind == Low && i ? 144 : width[kind];
    if (p.w.n != n || p.w.k != k[kind] || !p.w.packed || !p.w.rows || !p.act ||
        (reinterpret_cast<uintptr_t>(p.w.packed) & 15) ||
        (reinterpret_cast<uintptr_t>(p.act) & 15))
      return false;
    if (kind != PairedOutput && kind != PairedInput &&
        (!p.out || g.first[i] != (kind == Low && i ? 8 : 0)))
      return false;
  }
  // The release output product already preloads and decodes all 1536
  // channels. Keep it for both edge types and every scalar width.
  if (!mode || kind == PairedOutput) return true;
  // Keep the original compute loop and grid. Move just the first packed
  // superblock into the incoming transfer without staging any activations.
  if (mode == 3) {
    if (kind != PairedInput)
      h->func = kind == AttentionOutput
                    ? reinterpret_cast<void*>(packed_narrow_kernel<false, PackedOp::Separate, true>)
                    : reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::Separate, true>);
    return true;
  }
  void* replacements[] = {nullptr, reinterpret_cast<void*>(interval_product_kernel<Low>),
                          reinterpret_cast<void*>(interval_product_kernel<Gate>),
                          reinterpret_cast<void*>(interval_product_kernel<HighQuery>),
                          reinterpret_cast<void*>(interval_product_kernel<AttentionOutput>),
                          reinterpret_cast<void*>(interval_product_kernel<PairedInput>)};
  unsigned shared = 0;
  if (kind == PairedInput) {
    shared = 96*48*sizeof(uint4);
    DGPP_CUDA_OK(cudaFuncSetAttribute(replacements[kind], cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      int(shared)));
  } else if (kind == Low) {
    h->gridDim.x = 50;
    h->blockDim.x = 32;
    shared = 32*48*sizeof(uint4);
  }
  h->func = replacements[kind];
  h->sharedMemBytes = shared;
  return true;
}

extern "C" bool hy41_interval_release(cudaKernelNodeParams* h) {
  if (!h || !interval_shape(*h)) return false;
  if (h->func == reinterpret_cast<void*>(norm_append_kernel<false, false>)) {
    if (h->gridDim.x < 1 || h->gridDim.x > 4 || h->gridDim.y != 2 || h->blockDim.x != 128 ||
        h->sharedMemBytes || *static_cast<const int*>(h->kernelParams[2]) != 1024)
      return false;
    h->func = reinterpret_cast<void*>(norm_append_kernel<false, true>);
    return true;
  }
  if (h->func == reinterpret_cast<void*>(vout_stage_kernel<false>)) {
    const int rows = *static_cast<const int*>(h->kernelParams[4]);
    if (rows < 1 || rows > 4 || h->gridDim.x != 16 || h->gridDim.y != 16 ||
        h->blockDim.x != 64 || h->sharedMemBytes != unsigned(value_smem(rows)) ||
        *static_cast<const int*>(h->kernelParams[5]) != 16)
      return false;
    h->func = reinterpret_cast<void*>(vout_stage_kernel<true>);
    return true;
  }
  return false;
}

// The 400 rank-local low columns occupy 13 four-warp blocks, the last
// one half full. Let the same 50 useful warps be scheduled independently.
extern "C" void* hy41_interval_warp(bool early) {
  return early ? reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::Separate, true, 8>)
               : reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::Separate, false, 8>);
}

// The 4096-wide attention output is the only one of the six projections
// that cycles its activations through two shared tiles. Keep the original
// MMA order, weight stream, CTA geometry and BF16 output for both paths.
extern "C" bool hy41_interval_output(cudaKernelNodeParams* h, int rows, bool direct, bool early) {
  if (!hy41_interval_product(h, rows, AttentionOutput, early ? 3 : 0)) return false;
  if (direct) {
    h->func = early ? reinterpret_cast<void*>(packed_narrow_kernel<true, PackedOp::Separate, true>)
                    : reinterpret_cast<void*>(packed_narrow_kernel<true>);
    h->sharedMemBytes = 0;
  }
  return true;
}

#ifdef DGPP_HY41_TILES
#include "interval_tiles.cuh"
#endif
