// Private to hy41_spec_tiles, included inside dgpp::hy41. One warp
// owns eight output columns and their full dot products. Its register
// tile is live while the copy engine fills the next 12 KiB in shared
// memory. No CTA polls for another CTA to make progress.
namespace {

__device__ __forceinline__ unsigned long long tile_time() {
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory");
  return v;
}

template<IntervalProduct Kind, bool Clock, bool Slim = false>
__global__ void __launch_bounds__(128, Slim ? 3 : 2) tiled_interval(
    const __grid_constant__ PackedGroup g, int rows, unsigned long long* marks, int) {
  dgpp_pdl_preamble();
  constexpr bool input = Kind == PairedInput, low = Kind == Low;
  static_assert(!Slim || (Kind == Gate && !Clock));
  constexpr int planes = Slim ? 2 : 3;
  constexpr int threads = low ? 32 : input ? 96 : 128;
  constexpr int k = Kind == HighQuery ? 1024 : Kind == AttentionOutput ? 4096 : 3072;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, t = lane % 4;
  const int j = low ? int(blockIdx.x >= 32) : input ? warp : 0;
  const int n0 = 8 * (low ? int(blockIdx.x)-j*32 : input ? int(blockIdx.x)
                                                          : int(blockIdx.x)*4+warp);
  const int n = n0+r;
  const auto& p = g.p[j];
  const auto& w = p.w;
  unsigned long long start = 0, issue = 0, ready = 0, stalls = 0;
  if constexpr (Clock) start = tile_time();
  const auto* row = reinterpret_cast<const uint4*>(w.packed) + n * (k*3/32);
  const uint32_t eb = w.rows[2*n], ew = w.rows[2*n+1], ee = w.rows[2*n+2];
  const uint32_t base7 = (ew >> 23) << 7;
  extern __shared__ __align__(16) uint4 tile[];
  uint4 a[8], b[8], e[8];
  auto column = [&](int i) { return (i/2)*8 + t*2 + i%2; };
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int u = column(i);
    a[i] = row[u];
    b[i] = row[32+u];
    e[i] = row[64+u];
  }
  if constexpr (k > 1024) interval_copy_tail<threads, planes>(tile, row);
  if constexpr (Clock) issue = tile_time();
  // The only sources touched before this wait are immutable matrix
  // weights and metadata. The rank-local activations can still be in flight.
  dgpp_pdl_wait();
  if constexpr (Clock) ready = tile_time();
  float sum[4] = {};
#pragma unroll 1
  for (int sb = 0; sb < k / 1024; ++sb) {
    if (sb) {
      unsigned long long from = 0;
      if constexpr (Clock) from = tile_time();
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncwarp();
      if constexpr (Clock) stalls += tile_time()-from;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int u = column(i);
        a[i] = interval_tail<threads>(tile, 0, u);
        b[i] = interval_tail<threads>(tile, 1, u);
        // Leave the exponent plane in the read stream to fit three
        // resident gate blocks. Padding can undo this capacity change
        // while running the same code and reading the same addresses.
        if constexpr (Slim) e[i] = row[96*sb+64+u];
        else e[i] = interval_tail<threads>(tile, 2, u);
      }
      // Readers of another lane's shared columns must all finish before
      // reusing the buffer. No other warp accesses these columns.
      if (sb+1 < k/1024) {
        __syncwarp();
        interval_copy_tail<threads, planes>(tile, row+96*sb);
      }
    }
#pragma unroll 1
    for (int s = 0; s < 4; ++s) {
      const int base = sb*1024+s*256;
      uint4 x[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        x[i] = interval_activation(p.act, r*k+base+8*column(i), r < rows);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int col = base + 8*column(i);
        const uint4 m = s < 2 ? a[i] : b[i];
        const uint4 v = (ew & kBf12RawRow)
          ? *reinterpret_cast<const uint4*>(w.raw + (ew & ~kBf12RawRow)*k + col)
          : expand_pairs((s & 1) ? m.z : m.x, (s & 1) ? m.w : m.y,
                         bf12_gemv::word_of(e[i], s), base7, col, w.esc, eb, ee);
        interval_mma(sum, x[i], v);
      }
    }
  }
  const uint32_t bits = sink_tc::pack_bf16x2(sum[0], sum[1]);
  if constexpr (input) {
    // The up warp's retired shared tile carries its BF16 result. Keep
    // the original rounding point and the original gate/up ordering.
    if (j == 2) {
      __syncwarp();
      tile[threadIdx.x].x = bits;
    }
    __syncthreads();
    if (r < rows && j != 2) {
      B* dst = static_cast<B*>(g.p[0].out) + r*384+n0+t*2;
      if (j == 0) *reinterpret_cast<uint32_t*>(dst) = bits;
      else {
        const uint32_t other = tile[64+lane].x;
#pragma unroll
        for (int i = 0; i < 2; ++i)
          dst[rows*384+i] = swiglu_clamp(bf16_bits_to_float(B(bits >> (16*i))),
                                         bf16_bits_to_float(B(other >> (16*i))), INFINITY);
      }
    }
  } else if (r < rows) {
    *reinterpret_cast<uint32_t*>(static_cast<B*>(p.out) + r*w.n+n0+t*2) = bits;
  }
  if constexpr (Clock) {
    __syncthreads();
    if (!threadIdx.x) {
      auto* m = marks + 5*blockIdx.x;
      m[0] = start;
      m[1] = issue;
      m[2] = ready;
      m[3] = tile_time();
      m[4] = stalls;
    }
  }
}

template<bool Clock>
void tile_shape(cudaKernelNodeParams* h, int k) {
  void* functions[] = {nullptr, reinterpret_cast<void*>(tiled_interval<Low, Clock>),
                       reinterpret_cast<void*>(tiled_interval<Gate, Clock>),
                       reinterpret_cast<void*>(tiled_interval<HighQuery, Clock>),
                       reinterpret_cast<void*>(tiled_interval<AttentionOutput, Clock>),
                       reinterpret_cast<void*>(tiled_interval<PairedInput, Clock>)};
  if (k == Low) {
    h->gridDim.x = 50;
    h->blockDim.x = 32;
  }
  h->func = functions[k];
  h->sharedMemBytes = k == HighQuery ? 0 : h->blockDim.x * 24 * sizeof(uint4);
}
}  // namespace

extern "C" void hy41_interval_tile(cudaKernelNodeParams* h, int k, bool clock) {
  if (clock) tile_shape<true>(h, k);
  else tile_shape<false>(h, k);
}

extern "C" void* hy41_slim_gate() {
  return reinterpret_cast<void*>(tiled_interval<Gate, false, true>);
}

// The standalone fixture uses the same CUDA functions and packed
// descriptors as the graph, including the two-plane gate.
extern "C" void hy41_tile_fixture(const MmaBf12Problem* products, int count, int rows,
                                   int kind, bool slim) {
  PackedGroup g{};
  g.count = count;
  for (int j = 0; j < count; ++j) g.p[j] = products[j];
  const unsigned blocks[] = {0, 50, 128, 128, 96, 48};
  cudaKernelNodeParams h{};
  h.gridDim = dim3(blocks[kind]);
  h.blockDim = dim3(kind == PairedInput ? 96 : 128);
  tile_shape<false>(&h, kind);
  if (slim) {
    h.func = hy41_slim_gate();
    h.sharedMemBytes = 32768;
  }
  unsigned long long* marks = nullptr;
  int unused = 0;
  void* args[] = {&g, &rows, &marks, &unused};
  DGPP_CUDA_OK(cudaLaunchKernel(h.func, h.gridDim, h.blockDim, args, h.sharedMemBytes, nullptr));
}
