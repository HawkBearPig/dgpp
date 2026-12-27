// Included in attention.cu after the MLA selection and fragment helpers.
// The same E4M3 bytes serve as K and V. Keep the rotary suffix in BF16,
// reduce scores and normalize in FP32, and fold each row's latent scale
// into the probability before the second FP8 tensor-core product.
template <int L>
__global__ void encode_queries(B* queries) {
  dgpp_pdl_wait();
  B* row = queries + size_t(blockIdx.x) * (L + kRope);
  float values[L / 128], peak = 0.f;
#pragma unroll
  for (int i = 0; i < L / 128; ++i) {
    const float x = bf16_bits_to_float(row[threadIdx.x + 128 * i]);
    values[i] = x;
    peak = fmaxf(peak, fabsf(x));
  }
  peak = row_amax(peak);
  const float gain = peak > 0.f ? 448.f / peak : 1.f;
#pragma unroll
  for (int i = 0; i < L / 128; ++i)
    reinterpret_cast<uint8_t*>(row)[threadIdx.x + 128 * i] = __nv_fp8_e4m3(values[i] * gain).__x;
  if (threadIdx.x == 0) *reinterpret_cast<float*>(row + L / 2) = peak > 0.f ? peak / 448.f : 1.f;
}

__device__ __forceinline__ void fp8_product(float (&acc)[4], const uint32_t (&a)[4],
                                            const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two keys eight positions apart for each of two adjacent heads.
// Transpose pairs of bytes together, then match the even/odd gather
// of the transposed V fragment below.
__device__ __forceinline__ uint32_t fp8_probability(const float (&x)[4]) {
  uint16_t a, b;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(a) : "f"(x[2]), "f"(x[0]));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(b) : "f"(x[3]), "f"(x[1]));
  return __byte_perm(transpose8(uint32_t(a) | (uint32_t(b) << 16)), 0, 0x3120);
}

// Keep the split and tile boundaries independent of the number of queries.
// The register and packed operands must agree across verification, chunked
// prefill and graph replay.
constexpr int kFp8WindowSplits = 8;
enum class Fp8Pass { Packed, Inline, WindowScores };

// A prefill block of 16 heads stores the quantized probabilities in MMA
// operand order. The value kernel consumes them directly, including both
// the running softmax correction and the FP8 product scale.
struct Fp8Window {
  float2 stats[kFp8WindowSplits][16];
  struct Tile {
    uint2 prob[2][32];
    float gain[2][8], scale[2][8];
  } tiled[16];
};

// Each warp owns one quarter of the latent. Four adjacent lanes form a
// head. Reduce in exactly the same BF16 domain as encode_queries, then
// keep the codes in the registers consumed by the QK instruction.
template <int steps>
__device__ __forceinline__ float encode_fragment(const B* q, uint32_t (&latent)[steps][2]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4;
  __shared__ float maxima[4][8];
  uint2 values[steps][2];
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < steps; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const B* ptr = q + (warp * steps + j) * 32 + i * 16 + lane % 4 * 4;
      uint2 v = *reinterpret_cast<const uint2*>(ptr);
      values[j][i] = v;
      mx = fmaxf(mx, fabsf(bf16_bits_to_float(B(v.x))));
      mx = fmaxf(mx, fabsf(bf16_bits_to_float(v.x >> 16)));
      mx = fmaxf(mx, fabsf(bf16_bits_to_float(B(v.y))));
      mx = fmaxf(mx, fabsf(bf16_bits_to_float(v.y >> 16)));
    }
  }
  mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
  if (lane % 4 == 0) maxima[warp][r] = mx;
  __syncthreads();
  mx = fmaxf(fmaxf(maxima[0][r], maxima[1][r]), fmaxf(maxima[2][r], maxima[3][r]));
  const float scale = mx > 0.f ? 448.f / mx : 1.f;

#pragma unroll
  for (int j = 0; j < steps; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint2 v = values[j][i];
      latent[j][i] = __nv_fp8x4_e4m3(make_float4(bf16_bits_to_float(B(v.x)) * scale,
                                                 bf16_bits_to_float(v.x >> 16) * scale,
                                                 bf16_bits_to_float(B(v.y)) * scale,
                                                 bf16_bits_to_float(v.y >> 16) * scale))
                         .__x;
    }
  }

  return mx > 0.f ? mx / 448.f : 1.f;
}

// The shared-memory transpose operates on pairs of bytes. Separate even
// and odd channels for the m16n8k32 value product.
__device__ __forceinline__ void fp8_values(uint32_t (&codes)[4], const B* src) {
  uint32_t v[4];
  load_tile<true>(v, src);
  codes[0] = __byte_perm(v[0], v[1], 0x6420);
  codes[1] = __byte_perm(v[0], v[1], 0x7531);
  codes[2] = __byte_perm(v[2], v[3], 0x6420);
  codes[3] = __byte_perm(v[2], v[3], 0x7531);
}

template <int L, bool Draft, Fp8Pass Pass = Fp8Pass::Packed>
__global__ __launch_bounds__(128) void fp8_mla_kernel(Batch batch, Selection selection, int offset,
                                                      const B* query, int heads, float2* stats,
                                                      float* partial) {
  dgpp_pdl_wait();
  constexpr bool record = Pass == Fp8Pass::WindowScores;
  static_assert(!record || (!Draft && L == 512));
  constexpr int width = L + kRope, pitch = L / 2 + kRope, stride = pitch + 8;
  constexpr int steps = L / 128, groups = L / 64;
  const int row = offset + blockIdx.y, split = blockIdx.x, h0 = blockIdx.z * 8;
  const auto context = selection.query<Draft>(batch.pos, row);
  const int p = context.end, count = context.total;
  // Both divisors are constants. Keep the position-to-first-load path
  // free of a runtime divide by the launch grid dimension.
  constexpr int window_keys = 32 * kFp8WindowSplits, sparse_keys = 32 * kSparseSplits;
  const int span = 32 * (selection.window ? (count + window_keys - 1) / window_keys
                                          : (count + sparse_keys - 1) / sparse_keys);
  const int first = split * span, live = min(count - first, span);
  if (live <= 0) return;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int r = lane / 4, c = lane % 4 * 2;
  // Target windows and sparse selections take at most two tiles per
  // split. DFly can append seven positions after a full 2,048-key history.
  static_assert(kFp8WindowSplits * 64 >= 512 && kSparseSplits * 64 >= 2048);
  constexpr int max_span = Draft ? 96 : 64;
  __shared__ int addresses[max_span];
  __shared__ float scales[max_span];
  __shared__ __align__(16) B tiles[2][32][stride];
  __shared__ float4 dots[4][2][32];
  if (t < span) {
    int physical = 0;
    const float* scale = reinterpret_cast<const float*>(batch.history);
    if (t < live) {
      const int slot = first + t;
      if (Draft && slot >= context.history) {
        const int local = context.request_row * selection.depth + slot - context.history;
        physical = -1 - local;
        scale = reinterpret_cast<const float*>(batch.cache + local * width + pitch);
      } else {
        const int32_t* table = batch.table(context.request_row);
        const int id_row =
            Draft && p / kGroup > selection.prior ? table[p / kBlock] * kBlock + p % kBlock : row;
        const int token = selection.token(id_row, p, slot, context.history);
        const int page = table[token / kBlock];
        physical = page * kBlock + token % kBlock;
        const B* data = batch.history + int64_t(page) * batch.page_stride;
        scale = reinterpret_cast<const float*>(data + kBlock * pitch) + token % kBlock;
      }
    }
    addresses[t] = physical;
    // Commit the scale copy with the first key tile. Publishing the page
    // addresses to the other warps need not wait for the scales to arrive.
    const unsigned dst = __cvta_generic_to_shared(scales + t);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :
                 : "r"(dst), "l"(scale), "r"(t < live ? 4 : 0)
                 : "memory");
  }
  __syncthreads();
  auto stage = [&](int start) {
#pragma unroll
    for (int i = 0; i < pitch / 32; ++i) {
      const int slot = (i * 128 + t) / (pitch / 8), col = (i * 128 + t) % (pitch / 8) * 8;
      const int physical = addresses[start + slot];
      const B* src = Draft && physical < 0
                         ? batch.cache + (-1 - physical) * width + col
                         : batch.history + int64_t(physical / kBlock) * batch.page_stride +
                               (physical % kBlock) * pitch + col;
      const unsigned dst = __cvta_generic_to_shared(tiles[(start / 32) & 1][slot] + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :
                   : "r"(dst), "l"(src), "r"(start + slot < live ? 16 : 0)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
  };
  stage(0);

  const bool valid = h0 + r < heads;
  const B* q = query + (row * heads + h0 + (valid ? r : 0)) * width;
  Fp8Window* window = nullptr;
  if constexpr (record)
    window = reinterpret_cast<Fp8Window*>(partial) + blockIdx.y * (heads / 16) + blockIdx.z / 2;
  uint32_t latent[steps][2];
  float gain;
  if constexpr (Pass == Fp8Pass::Inline) {
    gain = encode_fragment(q, latent);
  } else {
#pragma unroll
    for (int j = 0; j < steps; ++j) {
      const auto* src = reinterpret_cast<const uint32_t*>(q) + (warp * steps + j) * 8 + lane % 4;
      latent[j][0] = valid ? src[0] : 0;
      latent[j][1] = valid ? src[4] : 0;
    }
    gain = *reinterpret_cast<const float*>(q + L / 2);
  }
  const uint32_t rotary[2] = {valid ? read_pair(q + L + warp * 16 + c) : 0,
                              valid ? read_pair(q + L + warp * 16 + c + 8) : 0};

  const float qscale[2] = {__shfl_sync(~0u, gain, c * 4), __shfl_sync(~0u, gain, (c + 1) * 4)};
  float acc[groups][4] = {};
  float peak[2] = {-INFINITY, -INFINITY}, total[2] = {};
  for (int start = 0; start < live; start += 32) {
    asm volatile("cp.async.wait_group 0;" : : : "memory");
    __syncthreads();
    if (start + 32 < live) stage(start + 32);
    const auto* tile = tiles[(start / 32) & 1];
    float s[2][4] = {};
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const B* key = tile[part * 16 + lane % 16] + lane / 16 * 8;
      uint32_t a[4];
#pragma unroll
      for (int j = 0; j < steps; ++j) {
        load_tile<false>(a, key + (warp * steps + j) * 16);
        fp8_product(s[part], a, latent[j]);
      }
      float rope[4] = {};
      load_tile<false>(a, key + L / 2 + warp * 16);
      sink_tc::mma_bf16_16816(rope, a, rotary);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float k = scales[start + part * 16 + r + (h / 2) * 8];
        s[part][h] = fmaf(s[part][h], k * qscale[h & 1], rope[h]);
      }
      dots[warp][part][lane] = make_float4(s[part][0], s[part][1], s[part][2], s[part][3]);
    }
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const float4 a = dots[0][part][lane], b = dots[1][part][lane];
      const float4 d = dots[2][part][lane], e = dots[3][part][lane];
      s[part][0] = (a.x + b.x + d.x + e.x) * (1.f / 16.f);
      s[part][1] = (a.y + b.y + d.y + e.y) * (1.f / 16.f);
      s[part][2] = (a.z + b.z + d.z + e.z) * (1.f / 16.f);
      s[part][3] = (a.w + b.w + d.w + e.w) * (1.f / 16.f);
    }
    // Window prefill has one writer per probability tile. Other warps
    // rejoin at the next stage barrier before reusing the score buffer.
    if (record && warp != 0) continue;
    float weight_scale[2], carry[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mx = peak[h];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        auto& x = s[j / 2][2 * (j % 2) + h];
        if (start + r + 8 * j >= live) x = -INFINITY;
        mx = fmaxf(mx, x);
      }
#pragma unroll
      for (int step = 16; step >= 4; step >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, step));
      carry[h] = expf(peak[h] - mx);
      peak[h] = mx;
      float sum = 0.f, amax = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        auto& x = s[j / 2][2 * (j % 2) + h];
        const float prob = expf(x - mx);
        sum += prob;
        x = prob * scales[start + r + 8 * j];
        amax = fmaxf(amax, x);
      }
#pragma unroll
      for (int step = 16; step >= 4; step >>= 1) {
        sum += __shfl_xor_sync(~0u, sum, step);
        amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, step));
      }
      total[h] = fmaf(total[h], carry[h], sum);
      weight_scale[h] = amax / 448.f;
      // A tile far below the preceding peak can have only subnormal
      // mass. Avoid an infinite multiplier and 0 * inf in masked lanes.
      const float mul = amax >= 1.e-35f ? 448.f / amax : 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[j / 2][2 * (j % 2) + h] *= mul;
    }
    const uint32_t prob[2] = {fp8_probability(s[0]), fp8_probability(s[1])};
    if constexpr (record) {
      const int group = blockIdx.z % 2;
      auto& wt = window->tiled[(first + start) / 32];
      if (!r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          wt.gain[group][c + h] = carry[h];
          wt.scale[group][c + h] = weight_scale[h];
        }
      }
      wt.prob[group][lane] = make_uint2(prob[0], prob[1]);
    } else {
#pragma unroll
      for (int j = 0; j < groups; ++j) {
        uint32_t codes[4];
        fp8_values(codes, tile[lane] + (warp * groups + j) * 8);
        float product[4] = {};
        fp8_product(product, codes, prob);
#pragma unroll
        for (int k = 0; k < 4; ++k)
          acc[j][k] = fmaf(product[k], weight_scale[k & 1], acc[j][k] * carry[k & 1]);
      }
    }
  }
  if constexpr (record) {
    if (!warp && !r) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
        window->stats[split][h0 % 16 + c + h] = make_float2(peak[h], total[h]);
    }
  } else {
    // The byte permutation pairs adjacent output channels. Each lane
    // can store its pair directly without a shared-memory transpose.
    const int base = (blockIdx.y * gridDim.x + split) * heads + h0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h0 + c + h >= heads) continue;
      if (!warp && !r) stats[base + c + h] = make_float2(peak[h], total[h]);
#pragma unroll
      for (int j = 0; j < groups; ++j) {
        const int i = (base + c + h) * L + (warp * groups + j) * 16 + 2 * r;
        *reinterpret_cast<float2*>(partial + i) = make_float2(acc[j][h], acc[j][h + 2]);
      }
    }
  }
}

// One block owns 128 channels of 16 heads. Share each packed V load
// between the two head groups. Merge on chip in merge_kernel order.
__global__ __launch_bounds__(128) void fp8_window_values_kernel(Batch batch, Selection sel,
                                                                int offset, const float* sinks,
                                                                const Fp8Window* weight,
                                                                float* out) {
  dgpp_pdl_wait();
  constexpr int Groups = 2, heads = 16, splits = kFp8WindowSplits;
  constexpr int width = 256 + kRope, cols = 128, pitch = cols / 2 + 8, steps = cols / 64;
  int t = threadIdx.x, lane = t % 32, warp = t / 32, r = lane / 4, c = lane % 4 * 2;
  int row = offset + blockIdx.y, ch = blockIdx.x * cols;
  out += size_t(row * gridDim.z + blockIdx.z) * heads * 512;
  sinks += blockIdx.z * heads;
  auto context = sel.query<false>(batch.pos, row);
  const int count = context.total;
  if (!count) {
    for (int h = 0; h < heads; h++) out[h * 512 + ch + t] = 0.f;
    return;
  }
  const int nt = (count + 31) / 32, tiles_per = (nt + splits - 1) / splits,
            nparts = (nt + tiles_per - 1) / tiles_per;
  const auto& part = weight[blockIdx.y * gridDim.z + blockIdx.z];
  // The partial sum and denominator reductions mirror merge_kernel.
  __shared__ __align__(16) B tiles[2][32][pitch];
  __shared__ float factors[splits + 1][heads];
  const auto* table = batch.table(row);
  auto stage = [&](int j) {
    // A four-lane group copies 64 bytes per round from the same token.
    // Column offsets below are in 16-bit storage units.
    constexpr int lanes = 128 / 32;
    const int slot = t / lanes, logical = j * 32 + slot;
    const int token = context.end - count + 1 + min(logical, count - 1);
    const int page = table[token / kBlock];
    const B* src =
        batch.history + int64_t(page) * batch.page_stride + (token % kBlock) * width + ch / 2;
#pragma unroll
    for (int col = t % lanes * 8; col < cols / 2; col += lanes * 8) {
      unsigned dest = __cvta_generic_to_shared(tiles[j % 2][slot] + col);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dest), "l"(src + col),
                   "r"(logical < count ? 16 : 0)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  stage(0);
#pragma unroll
  for (int h = warp; h < heads; h += 4) {
    float2 s = lane < nparts ? part.stats[lane][h] : make_float2(-INFINITY, 0);
    float sink = sinks[h];
    float top = fmaxf(s.x, sink);
#pragma unroll
    for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, i));
    float gain = expf(s.x - top);
    float inv = 1.f / (warp_sum(s.y * gain) + expf(sink - top));
    if (lane < nparts) factors[lane][h] = gain;
    if (!lane) factors[splits][h] = inv;
  }
  float acc[Groups][steps][4] = {}, merged[Groups][steps][4] = {};
  // Keep the same order of carry corrections, FP8 rescales and split
  // FMAs as the single-pass path, including the last partial tile.
  int segment = 0, next = tiles_per;
  for (int j = 0; j < nt; ++j) {
    const auto& w = part.tiled[j];
    uint2 prob[Groups];
    float gain[Groups][2], scale[Groups][2];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
      prob[g] = w.prob[g][lane];
      scale[g][0] = w.scale[g][c];
      scale[g][1] = w.scale[g][c + 1];
      gain[g][0] = w.gain[g][c];
      gain[g][1] = w.gain[g][c + 1];
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (j + 1 < nt) stage(j + 1);
    const auto* tile = tiles[j % 2];
#pragma unroll
    for (int k = 0; k < steps; k++) {
      uint32_t codes[4];
      fp8_values(codes, tile[lane] + (warp * steps + k) * 8);
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
        const uint32_t p[2] = {prob[g].x, prob[g].y};
        float product[4] = {};
        fp8_product(product, codes, p);
#pragma unroll
        for (int h = 0; h < 4; ++h)
          acc[g][k][h] = fmaf(product[h], scale[g][h % 2], acc[g][k][h] * gain[g][h % 2]);
      }
    }
    if (j + 1 == next || j + 1 == nt) {
#pragma unroll
      for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int k = 0; k < steps; k++)
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            const float a = factors[segment][g * 8 + c + h % 2];
            merged[g][k][h] = fmaf(a, acc[g][k][h], merged[g][k][h]);
            acc[g][k][h] = 0.f;
          }
      segment++;
      next += tiles_per;
    }
  }

#pragma unroll
  for (int g = 0; g < Groups; ++g)
#pragma unroll
    for (int k = 0; k < steps; ++k)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int head = g * 8 + c + h;
        float inv = factors[splits][head];
        const int i = head * 512 + ch + (warp * steps + k) * 16 + 2 * r;
        *reinterpret_cast<float2*>(out + i) =
            make_float2(merged[g][k][h] * inv, merged[g][k][h + 2] * inv);
      }
}
