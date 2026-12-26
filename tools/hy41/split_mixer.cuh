// Private alternative to the receiving grid. Keep the original wire
// and change only hc_decode_expand_collapse, its single dependent.
namespace hy41_fold {

// Use the same 256-lane FMA and shuffle trees as hc_decode_inv.
__device__ __forceinline__ float inverse(float sq, float* partial, float eps) {
  const int t = threadIdx.x, lane = t%32;
  sq = sum(sq);
  if (!lane) partial[t/32] = sq;
  __syncthreads();
  const float scale = inv(partial, lane, eps);
  __syncthreads();
  return scale;
}

template<int Dots, bool Early, bool Clock, int Prepare = 0>
__global__ __launch_bounds__(Width) void split_mixer(
    const __grid_constant__ hy41::FoldInput q, const uint16_t* x, unsigned* tickets) {
  dgpp_pdl_preamble();
  constexpr int Blocks = 8/Dots, Pieces = H/Width;
  constexpr bool Gathered = Prepare == 3;
  const int row = blockIdx.x/Blocks, off = row*H, t = threadIdx.x;
  const int stripe = blockIdx.x%Blocks, lane = t%32;
  const float* coeff = q.hc.fn + stripe*4*H;
  unsigned long long start = 0, loaded = 0, ready = 0, norm = 0, joined = 0;
  if constexpr (Clock) start = globaltimer_ns();
  float weights[Dots][4*Pieces];
  uint16_t gain[Pieces], next_gain[Pieces];
  float slope = 0, base = 0;
  if constexpr (Prepare) {
    static_assert(Dots == 1 && Early);
    // All four tensors are immutable. The old streams and the post
    // gates below have a writer in this graph and stay behind the wait.
    slope = q.hc.scale[stripe/4];
    base = q.hc.base[stripe];
#pragma unroll
    for (int j = 0; j < Pieces; ++j) {
      gain[j] = q.norm[j*Width+t];
      next_gain[j] = q.next_norm[j*Width+t];
    }
  }
  if constexpr (Early) {
    // Only immutable weights may cross the programmatic wait. Load
    // directly into this lane's registers, bypassing the L1 cache.
#pragma unroll
    for (int j = 0; j < 4*Pieces; ++j) {
#pragma unroll
      for (int k = 0; k < Dots; ++k)
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(weights[k][j])
                     : "l"(coeff + k*Blocks*4*H + j*Width+t));
    }
    if constexpr (Clock) {
#pragma unroll
      for (int j = 0; j < 4*Pieces; ++j) {
#pragma unroll
        for (int k = 0; k < Dots; ++k)
          asm volatile("" : : "f"(weights[k][j]) : "memory");
      }
    }
  } else {
    // Control with one distributed L2 prefetch, like the native grid.
    for (int i = blockIdx.x*Width+t; i < 8*4*H/32; i += gridDim.x*Width)
      asm volatile("prefetch.global.L2 [%0];" : : "l"(q.hc.fn+32*i));
  }
  if constexpr (Clock) {
    __syncthreads();
    loaded = globaltimer_ns();
  }
  dgpp_pdl_wait();
  if constexpr (Clock) ready = globaltimer_ns();
  dgpp_pdl_release();
  __shared__ float partial[Dots+1][8], gates[4];
  __shared__ int last;
  float delta[Pieces], values[4*Pieces];
  float sq = 0;
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    // After the paired expert output the bus supplies [owner,row,768].
    // A 256-column piece never straddles two owners. Read each owner
    // directly and retain the logical reduction order across owners.
    constexpr int shard = H/4;
    const int col = j*Width+t;
    const int src = Gathered ? ((col/shard)*int(gridDim.x/Blocks)+row)*shard+col%shard
                             : off+col;
    const float v = bf16_bits_to_float(x[src]);
    sq = fmaf(v, v, sq);
    delta[j] = v;
  }
  float post[4];
  if constexpr (Prepare >= 2) {
#pragma unroll
    for (int s = 0; s < 4; ++s) post[s] = q.post[4*row+s];
#pragma unroll
    for (int j = 0; j < 4*Pieces; ++j)
      values[j] = bf16_bits_to_float(q.residual[4*off+j*Width+t]);
  }
  const float scale = inverse(sq, partial[0], q.eps);
  if constexpr (Clock) norm = globaltimer_ns();
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    const float v = bf16_bits_to_float(float_to_bf16_bits(delta[j]*scale));
    const auto weight = Prepare ? gain[j] : q.norm[j*Width+t];
    delta[j] = bf16_bits_to_float(float_to_bf16_bits(v*bf16_bits_to_float(weight)));
  }
  float dot[Dots] = {};
  sq = 0;
  // Recompute the updated residual per stripe. The extra reads buy
  // independent mixer weights and remove the shared row traversal.
#pragma unroll
  for (int j = 0; j < 4*Pieces; ++j) {
    const int i = j*Width+t;
    const float old = Prepare >= 2 ? values[j] : bf16_bits_to_float(q.residual[4*off+i]);
    const float factor = Prepare >= 2 ? post[j/Pieces] : q.post[4*row+j/Pieces];
    const auto v = float_to_bf16_bits(fmaf(delta[j%Pieces], factor, old));
    const float u = values[j] = bf16_bits_to_float(v);
    sq = fmaf(u, u, sq);
#pragma unroll
    for (int k = 0; k < Dots; ++k) {
      const float w = Early ? weights[k][j] : coeff[k*Blocks*4*H+i];
      dot[k] = fmaf(u, w, dot[k]);
    }
  }
  sq = sum(sq);
  if (!lane) partial[Dots][t/32] = sq;
#pragma unroll
  for (int k = 0; k < Dots; ++k) {
    dot[k] = sum(dot[k]);
    if (!lane) partial[k][t/32] = dot[k];
  }
  __syncthreads();
  // Only the last block writes the activation or post gates. The
  // acquire/release chain publishes the dots and orders every old
  // residual read before that update. No CTA waits for another CTA.
  if (t < 32) {
    const float rms = rsqrtf(sum(lane < 8 ? partial[Dots][lane] : 0.f)/(4*H)+q.eps);
#pragma unroll
    for (int k = 0; k < Dots; ++k) {
      const int g = stripe+k*Blocks;
      const float product = sum(lane < 8 ? partial[k][lane] : 0.f);
      const float v = product*rms*(Prepare ? slope : q.hc.scale[g/4])+(Prepare ? base : q.hc.base[g]);
      if (!lane)
        q.mixes[8*row+g] = (g < 4 ? 1.f : q.magnitude)*(1.f/(1.f+expf(-v)))+q.hc_eps;
    }
  }
  if (!t) {
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> n(tickets[row]);
    last = n.fetch_add(1u, cuda::memory_order_acq_rel) == Blocks-1;
    if (last) n.store(0u, cuda::memory_order_relaxed);
  }
  __syncthreads();
  if (!last) return;
  if constexpr (Clock) joined = globaltimer_ns();
  if (t < 4) {
    gates[t] = q.mixes[8*row+t];
    q.post[4*row+t] = q.mixes[8*row+4+t];
  }
  __syncthreads();
  sq = 0;
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    float v = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int idx = s*Pieces+j;
      q.residual[4*off+idx*Width+t] = float_to_bf16_bits(values[idx]);
      v = fmaf(gates[s], values[idx], v);
    }
    const float z = delta[j] = bf16_bits_to_float(float_to_bf16_bits(v));
    sq = fmaf(z, z, sq);
  }
  const float next = inverse(sq, partial[0], q.eps);
#pragma unroll
  for (int j = 0; j < Pieces; ++j) {
    const float v = bf16_bits_to_float(float_to_bf16_bits(delta[j]*next));
    const auto weight = Prepare ? next_gain[j] : q.next_norm[j*Width+t];
    q.output[off+j*Width+t] = float_to_bf16_bits(v*bf16_bits_to_float(weight));
  }
  if constexpr (Clock) {
    __syncthreads();
    if (!t) q.times[row] = {start, loaded, ready, norm, joined, globaltimer_ns()};
  }
}
}  // namespace hy41_fold

extern "C" void* hy41_split_kernel(int arm, bool clocked) {
  using namespace hy41_fold;
  if (arm == 1) return clocked ? (void*)split_mixer<1,false,true> : (void*)split_mixer<1,false,false>;
  if (arm == 2) return clocked ? (void*)split_mixer<1,true,true> : (void*)split_mixer<1,true,false>;
  if (arm == 3) return clocked ? (void*)split_mixer<2,true,true> : (void*)split_mixer<2,true,false>;
  if (arm == 4) return clocked ? (void*)split_mixer<1,true,true,1> : (void*)split_mixer<1,true,false,1>;
  if (arm == 5) return clocked ? (void*)split_mixer<1,true,true,2> : (void*)split_mixer<1,true,false,2>;
  if (arm == 6 && !clocked) return (void*)split_mixer<1,true,false,3>;
  return nullptr;
}
