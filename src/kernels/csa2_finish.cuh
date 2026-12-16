#pragma once

#include "common/dtypes.hpp"
#include "kernels/csa2.hpp"
#include "kernels/latent_format.hpp"

namespace dgpp {

// Four consecutive values in a head. The caller first rounds the
// normalized attention result to BF16. Keep that rounding even when
// the following projection consumes block FP8.
__device__ __forceinline__ void csa2_inverse_head(uint16_t (&bits)[4], int col, int64_t p, const float* inv_freq) {
  constexpr int start = kCsa2Latent - kCsa2Rope;
  if (col >= start) {
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
      const float ang = __fmul_rn(float(p), inv_freq[(col + e - start) / 2]);
      const float c = cosf(ang), s = -sinf(ang);
      const float x = bf16_bits_to_float(bits[e]), y = bf16_bits_to_float(bits[e + 1]);
      bits[e] = float_to_bf16_bits(x * c - y * s);
      bits[e + 1] = float_to_bf16_bits(y * c + x * s);
    }
  }
}

// Eight consecutive lanes make one scale block.
__device__ __forceinline__ void csa2_store_fp8(const uint16_t (&bits)[4], int col, void* out, uint8_t* scales,
                                               int64_t offset) {
  float values[4], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = bf16_bits_to_float(bits[i]);
    amax = fmaxf(amax, fabsf(values[i]));
  }
#pragma unroll
  for (int d = 4; d; d >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d, 8));
  const uint8_t exponent = latent_fp8_block_scale_byte(amax);
  const float scale = e8m0_byte_to_float(exponent);
  uint32_t packed = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    packed |= uint32_t(latent_fp8_block_encode(values[i], scale)) << (8 * i);
  static_cast<uint32_t*>(out)[offset / 4] = packed;
  if (col % 32 == 0) scales[offset / 32] = exponent;
}

}  // namespace dgpp
