#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace dgpp {
// Clear the BF16 output of closed rows before the next layer or TP collective.
void zero_padding_rows_bf16(uint16_t* out, const int64_t* positions, int tokens, int width, cudaStream_t stream);
}  // namespace dgpp
