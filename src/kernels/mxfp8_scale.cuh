#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

namespace dgpp {
// ceil(log2(amax / 448)) without rounding at the exponent boundary.
// An all-zero group gets scale byte zero and zero codes.
__device__ __forceinline__ int mxfp8_exponent(float maximum) {
  const int biased = static_cast<int>((__float_as_uint(maximum) >> 23) & 255);
  const float threshold = __uint_as_float((static_cast<unsigned>(biased) << 23) | 0x600000u);
  return max(-127, biased - 135 + (maximum > threshold));
}

// Eight adjacent lanes produce one MXFP8 group. Each supplies four values
// and writes four adjacent codes. Only the first lane stores the scale.
__device__ __forceinline__ void store_mxfp8_group4(const float* values, uint8_t* codes, uint8_t* scale) {
  float maximum =
      fmaxf(fmaxf(fabsf(values[0]), fabsf(values[1])), fmaxf(fabsf(values[2]), fabsf(values[3])));
  const unsigned active = __activemask();
#pragma unroll
  for (int offset = 4; offset; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, offset, 8));
  const int exponent = mxfp8_exponent(maximum);
  const float inverse = __uint_as_float(static_cast<unsigned>(127 - exponent) << 23);
  const uint16_t lo = __nv_cvt_float2_to_fp8x2(
      make_float2(values[0] * inverse, values[1] * inverse), __NV_SATFINITE, __NV_E4M3);
  const uint16_t hi = __nv_cvt_float2_to_fp8x2(
      make_float2(values[2] * inverse, values[3] * inverse), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint32_t*>(codes) =
      static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  if ((threadIdx.x & 7) == 0) *scale = static_cast<uint8_t>(exponent + 127);
}
}  // namespace dgpp
