// Included in the private build of bus_kernel.cu, inside dgpp::net.
// Reuse the real peer proofs, rank order, timeouts and host posting protocol.
namespace hy41_fold {
constexpr int H = 3072;
constexpr int Width = 256;
constexpr int Prefix = 6;
constexpr unsigned Mask = 0xffffffffu;

__device__ __forceinline__ float sum(float value) {
#pragma unroll
  for (int i = 16; i; i >>= 1) value += __shfl_xor_sync(Mask, value, i);
  return value;
}

// Match hc_decode_inv's original sequence of 12 FMAs and both shuffle
// trees. Accumulate the first six terms separately only in the streaming arm.
template<int Begin, int End, typename T>
__device__ __forceinline__ float squares(float sq, const T* x, int tid) {
#pragma unroll
  for (int j = Begin; j < End; ++j) {
    float v;
    if constexpr (std::is_same_v<T, float>) v = x[tid+j*Width];
    else v = bf16_bits_to_float(x[tid+j*Width]);
    sq = fmaf(v, v, sq);
  }
  return sq;
}

__device__ __forceinline__ float inv(float* partial, int lane, float eps) {
  return rsqrtf(sum(lane < 8 ? partial[lane] : 0.f) / H + eps);
}

// Each block receives the entire row into its own shared memory. A
// 248-element chunk can straddle two rows. Both blocks prove that chunk,
// but only one stages it and each consumes just its own 3072 elements.
// Keep the sender immutable throughout. Never require another resident CTA.
template<int Arm, bool Clock>
__global__ __launch_bounds__(1024) void reduce_update(
    BusAllReduceGraphView v, int rank, const uint16_t* src, uint16_t* delivered, unsigned elems,
    BusAllReduceCtl* cell, BusWriteBlockRecord* recs, uint64_t deadline,
    const __grid_constant__ hy41::FoldInput q) {
  dgpp_pdl_wait();
  constexpr bool Fused = Arm != 1, Stream = Arm >= 3;
  constexpr bool ParallelDone = Arm >= 4, ParallelReady = Arm >= 5;
  using Publish = cuda::atomic_ref<unsigned, cuda::thread_scope_system>;
  const int row = blockIdx.x, rows = gridDim.x, t = threadIdx.x;
  const int warp = t/32, lane = t%32, off = row*H;
  const int group = t/Width, tid = t%Width;
  const unsigned chunks = bus_write_chunks(elems), records = bus_write_blocks(chunks);
  const unsigned lo = off/kBusWriteChunkElems, hi = bus_write_chunks(off+H);
  const int n = bus_write_chunks(off+Prefix*Width)-lo;
  __shared__ cuda::barrier<cuda::thread_scope_block> prefix_ready;
  __shared__ unsigned generation, waits, spins;
  __shared__ int peers[kBusMaxPeers], abort_flag, recv_abort[14];
  __shared__ __align__(16) uint16_t buf[4*H];
  __shared__ float channel[H], partial[9][8], gates[4];
  __shared__ unsigned long long arrival[14];
  if (!t) {
    if constexpr (Stream) init(&prefix_ready, (n+Width/32)*32);
    generation = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(cell->gen_seq)
                     .load(cuda::memory_order_acquire);
    waits = spins = 0;
    peers[0] = peers[1] = peers[2] = abort_flag = 0;
    if (!row) cell->gt_start = globaltimer_ns();
  }
  if (t < 14) recv_abort[t] = 0;
  __syncthreads();
  const uint32_t gen = generation, ring = (gen-1)%kBusWriteRing;
  const uint64_t start = clock64();
  // The host expects ceil(chunks/8) records. Distribute those records
  // round robin over rows. Each row stages disjoint chunks exactly once.
  write_stage_chunks(v, gen, ring, src, elems, chunks, row+warp*rows, rows*32, lane, true);
  __threadfence_system();
  __syncthreads();
  auto& rec = recs[row];
  auto* stamp = Clock ? q.times+row : nullptr;
  if (ParallelReady ? row+t*rows < records : !t) {
    const auto stage = globaltimer_ns();
    if constexpr (Clock) if (!t) stamp->stage = stage;
    for (unsigned i = row+(ParallelReady ? t*rows : 0); i < records; i += rows) {
      recs[i].gt_stage = stage;
      Publish(recs[i].ready).store(gen, cuda::memory_order_release);
      if constexpr (ParallelReady) break;
    }
  }
  if constexpr (!Fused) dgpp_pdl_release();

  float sq = 0;
  if (lo+warp < hi) {
    // The helper polls a volatile word in lane zero. Give each warp
    // its own word and combine failures atomically at row scope.
    const WriteFoldShared sh{peers, recv_abort+warp, &waits, &spins};
    const bool failure = write_fold_chunks<false, false, true, true>(
        v, rank, gen, ring, src, buf, elems, chunks, lo+warp, hi, 32, lane, true, cell,
        rec, hi-lo, sh, start, deadline, false, true);
    if (failure && !lane) atomicExch(&abort_flag, 1);
    __syncwarp();
    if constexpr (Clock) if (!lane) arrival[warp] = globaltimer_ns();
  } else if (warp >= 24) {
    if constexpr (Fused) {
      for (int i = row*Width+t-3*Width; i < 8*4*H/32; i += rows*Width)
        asm volatile("prefetch.global.L2 [%0];" : : "l"(q.hc.fn+32*i));
    }
  }
  if constexpr (Stream) {
    // All lanes in the prefix producers (including failed ones) and
    // the eight readers rendezvous. Tail chunks can still be in flight.
    if (warp < n || group == 2) prefix_ready.arrive_and_wait();
    if (group == 2) {
      if (!atomicAdd(&abort_flag, 0)) sq = squares<0, Prefix>(0, buf+off, tid);
      if constexpr (Clock) {
        asm volatile("" :: "f"(sq) : "memory");
        if (t == 2*Width) stamp->prefix = globaltimer_ns();
      }
    }
  }
  __syncthreads();
  const bool failed = abort_flag != 0;
  // The row's only consumer is fused in arms 2/3. Keep the delivered
  // BF16 vectors in a separate buffer when checking the actual wire data.
  if (!failed && delivered) {
#pragma unroll
    for (int j = 0; j < 3; ++j) delivered[off+t+1024*j] = buf[off+t+1024*j];
  }
  __syncthreads();
  // A row owns one or two independent records. Either serialize the
  // system releases on lane zero, or assign one lane to each record.
  if (ParallelDone ? row+t*rows < records : !t) {
    if (!t && waits) {
      atomicAdd_system(&cell->dbg_gate_waits, waits);
      atomicAdd_system(&cell->dbg_gate_spins, spins);
    }
    const auto done = globaltimer_ns();
    for (unsigned i = row+(ParallelDone ? t*rows : 0); i < records; i += rows) {
      if (failed) cell->write_failed[i] = 1;
      if (i != row) for (int p = 0; p < 3; ++p) recs[i].gt_peer[p] = rec.gt_peer[p];
      recs[i].gt_done = done;
      __threadfence_system();
      Publish(recs[i].done).store(gen, cuda::memory_order_release);
      if constexpr (ParallelDone) break;
    }
    if constexpr (Clock) if (!t) {
      auto first = arrival[0], last = first;
      for (unsigned j = 1; j < hi-lo; ++j) {
        first = min(first, arrival[j]);
        last = max(last, arrival[j]);
      }
      stamp->first = first;
      stamp->last = last;
      if constexpr (!Stream) stamp->prefix = 0;
      if constexpr (!Fused) stamp->norm = stamp->finish = 0;
    }
  }
  if constexpr (!Fused) return;
  if (failed) return;
  dgpp_pdl_release();
  if (group == (Stream ? 2 : 0)) {
    sq = squares<Stream ? Prefix : 0, 12>(sq, buf+off, tid);
    sq = sum(sq);
    if (!lane) partial[8][tid/32] = sq;
  }
  __syncthreads();
  const float scale = inv(partial[8], lane, q.eps);
  if constexpr (Clock) if (!t) stamp->norm = globaltimer_ns();
  // From here onward use the original BF16 round points and reductions.
  // Read every input before recycling the shared buffer for four streams.
  float values[4][3], delta[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int col = t+1024*j;
    const float x = bf16_bits_to_float(buf[off+col]);
    const float normalized = bf16_bits_to_float(float_to_bf16_bits(x*scale));
    delta[j] = bf16_bits_to_float(float_to_bf16_bits(normalized*bf16_bits_to_float(q.norm[col])));
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 3; ++j) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int i = s*H+t+1024*j;
      const auto old = bf16_bits_to_float(q.residual[4*off+i]);
      const auto x = float_to_bf16_bits(fmaf(delta[j], q.post[4*row+s], old));
      q.residual[4*off+i] = buf[i] = x;
      values[s][j] = bf16_bits_to_float(x);
    }
  }
  __syncthreads();
  float a = 0.f, b = 0.f;
  sq = 0.f;
  const float* coeff = q.hc.fn+group*4*H;
#pragma unroll 6
  for (int j = 0; j < 4*H/Width; ++j) {
    const int i = tid+j*Width;
    const float x = bf16_bits_to_float(buf[i]);
    a = fmaf(x, coeff[i], a);
    b = fmaf(x, coeff[16*H+i], b);
    sq = fmaf(x, x, sq);
  }
  a = sum(a);
  b = sum(b);
  if (!lane) {
    partial[group][tid/32] = a;
    partial[group+4][tid/32] = b;
  }
  if (!group) {
    sq = sum(sq);
    if (!lane) partial[8][tid/32] = sq;
  }
  __syncthreads();
  if (!group) {
    const float rms = rsqrtf(sum(lane < 8 ? partial[8][lane] : 0.f)/(4*H)+q.eps);
    const float dot = sum(lane < 8 ? partial[warp][lane] : 0.f);
    if (!lane) {
      const float v = dot*rms*q.hc.scale[warp/4]+q.hc.base[warp];
      const float gate = (warp < 4 ? 1.f : q.magnitude)*(1.f/(1.f+expf(-v)))+q.hc_eps;
      q.mixes[row*8+warp] = gate;
      if (warp < 4) gates[warp] = gate;
      else q.post[row*4+warp-4] = gate;
    }
  }
  __syncthreads();
  float z[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    float v = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) v = fmaf(gates[s], values[s][j], v);
    z[j] = channel[t+1024*j] = bf16_bits_to_float(float_to_bf16_bits(v));
  }
  __syncthreads();
  if (!group) {
    sq = sum(squares<0, 12>(0.f, channel, tid));
    if (!lane) partial[8][tid/32] = sq;
  }
  __syncthreads();
  const float norm = inv(partial[8], lane, q.eps);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int col = t+1024*j;
    const float v = bf16_bits_to_float(float_to_bf16_bits(z[j]*norm));
    q.output[off+col] = float_to_bf16_bits(v*bf16_bits_to_float(q.next_norm[col]));
  }
  if constexpr (Clock) {
    __syncthreads();
    if (!t) stamp->finish = globaltimer_ns();
  }
}
}  // namespace hy41_fold

extern "C" void* hy41_fold_kernel(int arm, bool clocked) {
  using namespace hy41_fold;
  if (arm == 1) return clocked ? (void*)reduce_update<1,true> : (void*)reduce_update<1,false>;
  if (arm == 2) return clocked ? (void*)reduce_update<2,true> : (void*)reduce_update<2,false>;
  if (arm == 3) return clocked ? (void*)reduce_update<3,true> : (void*)reduce_update<3,false>;
  if (arm == 4) return clocked ? (void*)reduce_update<4,true> : (void*)reduce_update<4,false>;
  if (arm == 5) return clocked ? (void*)reduce_update<5,true> : (void*)reduce_update<5,false>;
  return nullptr;
}

#include "split_mixer.cuh"
