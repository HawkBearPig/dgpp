#pragma once
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {
// Raster-ordered patches [n, 3, 14, 14] and two axial RoPE tables [n, dim].
void dsv41_vision_prepare(const uint8_t* rgb, uint16_t* patches, float* rope, int pw, int n,
                          int dim, float theta, cudaStream_t stream);
// Head-major [heads,n,64] Q/K/V to token-major [n,heads,64] output.
void dsv41_vision_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                            int n, int heads, cudaStream_t stream);
void dsv41_vision_rmsnorm(const uint16_t* x, const uint16_t* weight, uint16_t* y, int n, int h,
                          cudaStream_t stream);
void dsv41_vision_swiglu(const uint16_t* both, uint16_t* out, int width, int rows,
                         cudaStream_t stream);
void dsv41_vision_unfold(const uint16_t* x, uint16_t* cells, int pw, int ph, int hidden,
                         cudaStream_t stream);
void dsv41_vision_delimit(const uint16_t* x, const uint16_t* start, const uint16_t* newline,
                          const uint16_t* end, uint16_t* out, int tokens, int cols, int hidden,
                          cudaStream_t stream);
}  // namespace dgpp
