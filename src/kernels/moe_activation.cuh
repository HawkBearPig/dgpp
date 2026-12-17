#pragma once

#include "common/dtypes.hpp"

namespace dgpp {

// The projected rows are stored as BF16 before activation. Keep both
// subsequent roundings even when a projection and SwiGLU are fused.
__device__ __forceinline__ uint16_t swiglu_product(float gate, float up) {
  const uint16_t silu = float_to_bf16_bits(gate * (1.f / (1.f + expf(-gate))));
  return float_to_bf16_bits(bf16_bits_to_float(silu) * up);
}

__device__ __forceinline__ uint16_t swiglu_clamp(float gate, float up, float limit) {
  if (gate > limit) gate = limit;  // Only the up projection has a lower clamp.
  return swiglu_product(gate, fminf(fmaxf(up, -limit), limit));
}

__device__ __forceinline__ uint16_t slot_swiglu(float gate, float up, float limit) {
  return swiglu_clamp(bf16_bits_to_float(float_to_bf16_bits(gate)),
                       bf16_bits_to_float(float_to_bf16_bits(up)), limit);
}

}  // namespace dgpp
