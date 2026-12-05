#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace dgpp {
// Clear the BF16 output of closed rows before the next layer or TP collective.
void zero_padding_rows_bf16(uint16_t* out, const int64_t* positions, int tokens, int width, cudaStream_t stream);
// Add the shared expert to the rounded routed output, clearing closed rows.
void add_live_rows_bf16(uint16_t* routed, const uint16_t* shared, const int64_t* positions,
                        int tokens, int width, cudaStream_t stream);
}  // namespace dgpp
