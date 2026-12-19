#pragma once

#include <cuda_runtime.h>

namespace dgpp {
// ceil(log2(amax / 448)) without rounding at the exponent boundary.
// An all-zero group gets scale byte zero and zero codes.
__device__ __forceinline__ int mxfp8_exponent(float maximum) {
  const int biased = static_cast<int>((__float_as_uint(maximum) >> 23) & 255);
  const float threshold = __uint_as_float((static_cast<unsigned>(biased) << 23) | 0x600000u);
  return max(-127, biased - 135 + (maximum > threshold));
}
}  // namespace dgpp
