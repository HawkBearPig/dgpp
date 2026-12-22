#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>

namespace dgpp {
// Block FP8 uses a power-of-two scale. Multiplication by its reciprocal
// retains the scalar encoder's rounding, including at E4M3 midpoints.
__device__ __forceinline__ uint16_t encode_e4m3_pair(const float* x, float inverse) {
  return __nv_cvt_float2_to_fp8x2(make_float2(x[0] * inverse, x[1] * inverse), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t encode_e4m3_four(const float* x, float inverse) {
  return uint32_t(encode_e4m3_pair(x, inverse)) | (uint32_t(encode_e4m3_pair(x + 2, inverse)) << 16);
}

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
  *reinterpret_cast<uint32_t*>(codes) = encode_e4m3_four(values, inverse);
  if ((threadIdx.x & 7) == 0) *scale = static_cast<uint8_t>(exponent + 127);
}
}  // namespace dgpp
