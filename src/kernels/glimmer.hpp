#pragma once

#include <cuda_runtime.h>

#include "models/quant_matrix.hpp"

namespace dgpp {

// W4A16 stores both planes in 64-output by 128-input panels. Each
// panel carries the *multiplier* from its own source projection.
struct GlimmerW4A16 {
  const uint8_t *codes = nullptr, *scales = nullptr;
  const float* multipliers = nullptr;
  int n = 0, k = 0;
};
void glimmer_w4a16_linear(GlimmerW4A16 w, const uint16_t* x, uint16_t* out, int rows,
                          cudaStream_t stream);
void glimmer_w4a16_expand(GlimmerW4A16 w, uint16_t* out, cudaStream_t stream);

// Expand raw rows for the assistant's embedding and head. The target
// gathers only selected embeddings and reads the packed head directly.
void glimmer_expand(const Fp4Matrix& w, uint16_t* out, cudaStream_t stream);
void glimmer_embed(const Fp4Matrix& w, const int64_t* ids, uint16_t* out, int rows,
                   cudaStream_t stream);

// Normalize the embedding (branch == nullptr), or post-normalize and
// add the branch to the residual. Apply the next centered pre-norm when
// pre != nullptr. The final output norm is uncentered and separate.
void glimmer_norm(uint16_t* resid, const uint16_t* branch, const uint16_t* post,
                  const uint16_t* pre, uint16_t* out, int rows, int h, float eps, float post_eps,
                  cudaStream_t stream);

struct GlimmerQkv {
  const uint16_t* qkvg;
  uint16_t *q, *k_cache, *v_cache;
  const float* freq;  // null on global layers
  const int32_t *req, *table;
  const int64_t* pos;
  int heads, kv_heads, blocks_per_request, block_tokens;
  float eps, q_scale;
};
void glimmer_qkv(const GlimmerQkv& a, int rows, cudaStream_t stream);
void glimmer_gate(uint16_t* values, const uint16_t* gate, int rows, int q, int stride,
                  cudaStream_t stream);
void glimmer_logits(float* logits, int64_t count, float multiplier, float cap, cudaStream_t stream);

void glimmer_mxfp8(const uint8_t* codes, const uint8_t* scales, uint16_t* out, int count,
                   cudaStream_t stream);
void glimmer_patch(const uint8_t* rgb, const int32_t* order, uint16_t* patches, int w, int h,
                   bool video, cudaStream_t stream);
void glimmer_position(uint16_t* x, const uint16_t* table, const int32_t* order, float* cos,
                      float* sin, int w, int h, cudaStream_t stream);
void glimmer_shuffle(const uint16_t* x, const int32_t* order, uint16_t* out, int w, int h,
                     cudaStream_t stream);
}  // namespace dgpp
