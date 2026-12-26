// Included by the diagnostic copy of kernels.cu in dgpp::hy41.
namespace {
using hy41_probe::Grid;
__device__ __forceinline__ unsigned long long critical_time() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
  return t;
}

__global__ void timed_reader(const uint8_t* packed, const MoeTile* tiles, const int32_t* count,
                             int cap, int experts, Grid* trace) {
  dgpp_pdl_preamble();
  const auto start = critical_time();
  dgpp_pdl_wait();
  const auto ready = critical_time();
  read_pair(packed, tiles, count, cap, experts);
  __syncthreads();
  if (!threadIdx.x) trace->reader[blockIdx.x] = {start, ready, critical_time()};
}

template <int M, bool Gate>
__global__ void __launch_bounds__(128, 2) timed_product(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, const int32_t* gather, B* activation, float* partial, float limit,
    Grid* trace) {
  dgpp_pdl_preamble();
  const auto start = critical_time();
  dgpp_pdl_wait();
  const auto ready = critical_time();
  const int y = blockIdx.y, x = blockIdx.x;
  if (y >= *count) return;
  short_product<M, Gate, 4>(input, w, segments, tiles, count, gather, activation, partial,
                             limit, x, y);
  // Wait for all writers, including the two up warps of the gate tile.
  __syncthreads();
  if (!threadIdx.x) {
    trace->tile[y][x + (Gate ? 0 : 24)] = {start, ready, critical_time()};
    if (Gate && !x) {
      if (!y) trace->count = *count;
      trace->id[y] = segments[tiles[y].seg].expert;
    }
  }
}

template <int M, bool Gate>
bool bind_timed(cudaKernelNodeParams* h, int rows) {
  if (h->func != reinterpret_cast<void*>(short_expert<M, Gate, 4>) ||
      h->gridDim.x != (Gate ? 24 : 48) || h->gridDim.y != rows*16 || h->blockDim.x != 128)
    return false;
  h->func = reinterpret_cast<void*>(timed_product<M, Gate>);
  return true;
}
}  // namespace

extern "C" bool hy41_timed_product(cudaKernelNodeParams* h, int rows, int kind) {
  if (kind == 2) {
    if (h->func != reinterpret_cast<void*>(prefetch_routed_pair) ||
        h->gridDim.x != kReaderBlocks || h->blockDim.x != kThreads) return false;
    h->func = reinterpret_cast<void*>(timed_reader);
    return true;
  }
  return kind ? (bind_timed<1, false>(h, rows) || bind_timed<4, false>(h, rows))
              : (bind_timed<1, true>(h, rows) || bind_timed<4, true>(h, rows));
}

namespace {
// At least 16 tiles are active. Move the final four gate tiles beside
// the first eight down tiles. The two sets have disjoint activation rows.
constexpr int kTail = 4, kHead = 8;
static_assert(kHead+kTail <= 16);
enum Part { GatePrefix, GateTail, DownHead, DownRest, Joint };

template<int M, Part PartId>
__global__ void __launch_bounds__(128, 2) split_product(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, const int32_t* gather, B* activation, float* partial, float limit) {
  dgpp_pdl_wait();
  constexpr bool gate = PartId == GatePrefix || PartId == GateTail;
  int y = blockIdx.y;
  if constexpr (PartId == GatePrefix) {
    if (y >= *count-kTail) return;
  } else if constexpr (PartId == GateTail) {
    y += *count-kTail;
  } else if constexpr (PartId == DownRest) {
    y += kHead;
  }
  short_product<M, gate, 4>(input, w, segments, tiles, count, gather, activation, partial, limit,
                             blockIdx.x, y);
}

template<int M>
__global__ void __launch_bounds__(128, 2) joint_product(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, const int32_t* gather, B* activation, float* partial, float limit,
    Bf12Matrix down) {
  dgpp_pdl_wait();
  int y = blockIdx.y;
  if (y < kTail) {
    short_product<M, true, 4>(input, w, segments, tiles, count, gather, activation, nullptr, limit,
                              blockIdx.x, y+*count-kTail);
  } else {
    y -= kTail;
    short_product<M, false, 4>(activation, down, segments, tiles, count, nullptr, nullptr, partial,
                               limit, blockIdx.x+24*(y%2), y/2);
  }
}

template<int M>
bool bind_piece(cudaKernelNodeParams* h, int part, int rows) {
  auto probe = *h;
  if (!bind_timed<M, true>(&probe, rows) && !bind_timed<M, false>(&probe, rows)) return false;
  switch (part) {
    case GatePrefix:
      h->gridDim.y -= kTail;
      h->func = reinterpret_cast<void*>(split_product<M, GatePrefix>);
      break;
    case GateTail:
      h->gridDim.y = kTail;
      h->func = reinterpret_cast<void*>(split_product<M, GateTail>);
      break;
    case DownHead:
      h->gridDim.y = kHead;
      h->func = reinterpret_cast<void*>(split_product<M, DownHead>);
      break;
    case DownRest:
      h->gridDim.y -= kHead;
      h->func = reinterpret_cast<void*>(split_product<M, DownRest>);
      break;
    case Joint:
      h->gridDim.y = kTail+2*kHead;
      h->func = reinterpret_cast<void*>(joint_product<M>);
      break;
    default: return false;
  }
  return true;
}
}  // namespace

extern "C" bool hy41_piece(cudaKernelNodeParams* h, int part, int rows) {
  return bind_piece<1>(h, part, rows) || bind_piece<4>(h, part, rows);
}

namespace {
using hy41_probe::Progress;

// No SM ever parks waiting for another CTA to run. The first eight
// experts give a runway, then schedule each gate tile beside the down
// work of the expert eight places earlier. Scheduling order affects
// hit rate alone. A CTA that misses is computed by the original join.
template<int M>
__global__ void __launch_bounds__(128, 2) progressive_product(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, const int32_t* gather, B* activation, float* partial, float limit,
    Bf12Matrix down, Progress* status, int policy) {
  dgpp_pdl_wait();
  constexpr int lead = 8;
  int n = *count, v = blockIdx.y, x = blockIdx.x;
  const int head = policy == 3 ? n : 4;
  if (v >= n+2*head) return;
  bool gate = v < n;
  int y = v;
  if (policy == 3 && v >= lead) {
    v -= lead;
    if (v < 3*(n-lead)) {
      gate = v%3 == 0;
      y = v/3 + (gate ? lead : 0);
      if (v%3 == 2) x += 24;
    } else {
      gate = false;
      v -= 3*(n-lead);
      y = n-lead + v/2;
      if (v%2) x += 24;
    }
  } else if (!gate) {
    y = (v-n)/2;
    if ((v-n)%2) x += 24;
  }
  if (gate) {
    short_product<M, true, 4>(input, w, segments, tiles, count, gather, activation, nullptr, limit,
                              x, y);
    if (y < head) {
      publish_tile(status, y);
      if (!threadIdx.x && !y && !x) status->live = head*48;
    }
    return;
  }
  const bool hit = claim_down(status, y, x, policy != 1);
  if (!hit && !threadIdx.x) atomicAdd(&status->missed, 1u);
  if (hit)
    short_product<M, false, 4>(activation, down, segments, tiles, count, nullptr, nullptr, partial,
                               limit, x, y);
}

template<int M>
__global__ void __launch_bounds__(128, 2) remaining_product(
    const B* input, Bf12Matrix w, const MoeSegment* segments, const MoeTile* tiles,
    const int32_t* count, const int32_t* gather, B* activation, float* partial, float limit,
    const Progress* status, int policy) {
  dgpp_pdl_wait();
  const int y = blockIdx.y, x = blockIdx.x;
  if (y >= *count || ((policy == 3 || y < 4) && status->consumed[y][x])) return;
  short_product<M, false, 4>(input, w, segments, tiles, count, gather, activation, partial, limit,
                             x, y);
}

template<int M>
bool bind_progress(cudaKernelNodeParams* h, bool gate, int policy, int rows) {
  auto probe = *h;
  if (gate) {
    if (!bind_timed<M, true>(&probe, rows)) return false;
    h->gridDim.y += policy == 3 ? 2*h->gridDim.y : 8;
    h->func = reinterpret_cast<void*>(progressive_product<M>);
  } else {
    if (!bind_timed<M, false>(&probe, rows)) return false;
    h->func = reinterpret_cast<void*>(remaining_product<M>);
  }
  return true;
}
}  // namespace

extern "C" bool hy41_progressive(cudaKernelNodeParams* h, bool gate, int policy, int rows) {
  return bind_progress<1>(h, gate, policy, rows) || bind_progress<4>(h, gate, policy, rows);
}

// Start from a graph captured by the native dispatch. Swap only the
// two product functions and argument lists for the paired control.
template<int M>
bool serial_pair(cudaKernelNodeParams* gate, cudaKernelNodeParams* down) {
  if (gate->func != reinterpret_cast<void*>(early_short_expert<M>) ||
      down->func != reinterpret_cast<void*>(finish_short_expert<M>)) return false;
  gate->func = reinterpret_cast<void*>(short_expert<M, true, 4>);
  down->func = reinterpret_cast<void*>(short_expert<M, false, 4>);
  gate->gridDim.y -= 8;
  return true;
}

extern "C" bool hy41_serial_pair(cudaKernelNodeParams* gate, cudaKernelNodeParams* down, int rows) {
  if (gate->gridDim.x != 24 || down->gridDim.x != 48 || down->gridDim.y != 16*rows ||
      gate->gridDim.y != down->gridDim.y+8 || gate->blockDim.x != 128 || down->blockDim.x != 128)
    return false;
  return rows == 1 ? serial_pair<1>(gate, down) : serial_pair<4>(gate, down);
}
