#pragma once

#include <cuda_runtime.h>

#include "models/nemochonk/loader.hpp"

namespace dgpp::nemo {
using B = uint16_t;
struct Batch {
  const int32_t* ids;
  const int64_t* pos;
  const int32_t* spans;
  int count, rows, save;
};

struct GdpState {
  float matrix[heads][64][128];
  B history[3][heads * 704];
};
struct State {
  GdpState layer[recurrent_layers];
};
struct Gdp {
  B *q, *k, *v, *gate, *decay, *beta;
  const B *cq, *ck, *cv, *a_log, *bias, *norm;
  float* qk;
  GdpState *state, *saved;
  B* filtered_v;
  float4* coefficients;
};
struct SparseCache {
  uint8_t *k, *v, *index;
  float *ks, *vs, *scales;
  const int32_t* table;
  int blocks;
};
inline constexpr int block = 64, kv_bytes = 528, cache_bytes = kv_bytes + 128 + 4;
struct Index {
  const B *k, *v, *idx_k, *idx_q, *weights;
  uint8_t* q8;
  float* folded;
  int query_stride = 1;  // one index query per accepted prefix
};

struct WideRead {
  const B *read, *weight;
  B* out;
};
void wide_transition(B* residual, const B* update, const B* extra, const B* write, const B* retention,
                     int rows, cudaStream_t s, WideRead a, WideRead b);
void wide_read(const B* residual, const B* read, const B* weight, B* out, int rows, cudaStream_t,
               const B* read2 = nullptr, const B* weight2 = nullptr, B* out2 = nullptr);
void wide_write(B* residual, const B* update, const B* extra, const B* write, const B* retention,
                int rows, cudaStream_t);
void normalize(const B* x, const B* weight, const B* bias, B* out, int rows, int width, cudaStream_t);
void activate(B* x, int count, cudaStream_t);
void route(const float* logits, const float* bias, int32_t* ids, float* weights, int rows, cudaStream_t);
void combine(const float* x, const float* weights, const int32_t* order, const int64_t* pos, B* out,
             int rows, cudaStream_t);
void gdp(const Batch&, const Gdp&, B* out, cudaStream_t);
void append(const Batch&, SparseCache, Index, bool select, cudaStream_t);
void causal_list(const Batch&, int32_t* selected, int32_t* counts, cudaStream_t);
void cast_rows(const float* x, B* out, int count, cudaStream_t);
// Join the four rank-major projection slices. With logits, each slice holds
// the FP32 gate and BF16 latent projections. Otherwise it holds the BF16 output.
void join_columns(const B* wire, int rows, B* output, float* logits, cudaStream_t);
// One draft prediction per request. The positions are a valid prefix and
// negative padding. The picker expects its logits in the last valid row.
void gather_draft_inputs(const Batch&, const B* residual, const B* query, int32_t* ids, int64_t* last,
                         B* x, B* y, int requests, cudaStream_t);
void scatter_draft_outputs(const int64_t* pos, const B* x, const float* logits, B* states, float* out,
                           int requests, int stride, cudaStream_t);
}  // namespace dgpp::nemo
