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

template <int Heads>
struct GdpStateOf {
  float matrix[Heads][64][128];
  B history[3][Heads * 704];
};
using GdpState = GdpStateOf<heads>;
struct State {
  GdpState layer[recurrent_layers];
};
struct Gdp {
  // Prefill has separate gate, beta and decay matrices with decay
  // immediately following beta. A null beta_decay means the three
  // are concatenated across the columns of each gate row in decode.
  B *q, *k, *v, *gate, *beta_decay;
  const B *cq, *ck, *cv, *a_log, *bias, *norm;
  float* qk;
  void *state, *saved;  // GdpStateOf<local heads>, first layer address for slot zero
  B* filtered_v;
  float4* coefficients;
  // Q, K, V and gate share a row of 768 values per local head.
  bool packed_projection = false;
  // Single Flash prefill only. Save the state after this many rows
  // into verification slot zero without stopping the live recurrence.
  int checkpoint_rows = 0;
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
  int query_stride = 1;  // idx_q and weights have one row per prefix, keys keep all rows
  int index_heads = 8;
  int kv_stride = 256;
};

// E4M3 rows with one UE8M0 scale per group of 32 in cuBLASLt tile order.
struct MxRows {
  uint8_t *codes = nullptr, *scales = nullptr;
};
void encode_mx(const B* x, int rows, int width, MxRows dst, cudaStream_t stream, bool relu2 = false);
void wy_conv(Batch batch, Gdp g, cudaStream_t stream);
void wy_gate(Batch batch, Gdp g, B* out, cudaStream_t stream);

struct WideRead {
  const B *read, *weight;
  B* out;
};
// Update a contiguous range of token rows, keeping the original stride between residual streams.
void wide_transition(B* residual, const B* update, const B* extra, const B* write, const B* retention,
                     int rows, cudaStream_t s, WideRead a, WideRead b, int width = hidden,
                     int first = 0, int count = -1, MxRows mx = {});
void wide_read(const B* residual, const B* read, const B* weight, B* out, int rows, cudaStream_t,
               const B* read2 = nullptr, const B* weight2 = nullptr, B* out2 = nullptr, int width = hidden);
void wide_write(B* residual, const B* update, const B* extra, const B* write, const B* retention,
                int rows, cudaStream_t, bool rank_major = false, int width = hidden, int world = ranks);
void normalize(const B* x, const B* weight, const B* bias, B* out, int rows, int width, cudaStream_t,
               int index_stride = 128);
// Set the GEMV gate when every live query sees the whole causal prefix.
void normalize_index(const B* x, const B* w, const B* bias, B* out, int rows,
                     const int64_t* pos, int32_t* skip, cudaStream_t);
void activate(B* x, int count, cudaStream_t);
void route(const float* logits, const float* bias, int32_t* ids, float* weights, int rows, cudaStream_t,
           bool score_bias = false);
// Equal, aligned slices. The last TP3 slice overlaps the preceding
// slice by 16 gate rows or 32 output rows. Consume every column once.
inline constexpr int third_gate = 176, third_up = 1888;
// Both products come from the same rank-major slices. Consume the
// gate logits directly and quantize the latent input alongside routing.
void route_columns(const B* wire, const float* bias, int32_t* ids, float* weights, uint8_t* codes,
                   uint8_t* scales, int rows, cudaStream_t, bool nano = false, int world = ranks);
struct RouteCounts {
  uint64_t calls, experts;
};
void combine(const float* x, const float* weights, const int32_t* order, const int64_t* pos, B* out,
             int rows, cudaStream_t, RouteCounts* counts = nullptr, const int32_t* tiles = nullptr,
             int width = latent);
void gdp(const Batch&, const Gdp&, B* out, cudaStream_t, int local_heads = heads);
void append(const Batch&, SparseCache, Index, bool select, cudaStream_t);
// Load a single request's prefix as one BF16 page for a warp prefill.
// Scratch holds two [visible,256] BF16 planes, a page ID and row IDs.
void staged_prefill(const SparseCache& p, const int32_t* requests, int visible,
                    const B* q, const int32_t* selected, const int32_t* counts,
                    int rows, int local_heads, float* scratch, float* output, cudaStream_t stream,
                    int query_stride = 0);
void causal_list(const Batch&, int32_t* selected, int32_t* counts, cudaStream_t);
// Full prefill lists only. A null packed source means the 32-bit IDs
// arrived directly in selected, leaving just the row counts to set.
void pack_selected(const int32_t* selected, uint16_t* packed, int rows, cudaStream_t);
void finish_selected(const uint16_t* packed, int32_t* selected, int32_t* counts, int rows, cudaStream_t);
void cast_rows(const float* x, B* out, int count, cudaStream_t);
// Add the draft's shared expert to the gathered output slices.
void add_columns(const B* wire, const B* shared, B* out, int rows, cudaStream_t, int width = hidden, int world = ranks);
// TP1 quantizes the concatenation of both normalized MTP inputs.
void quantize_draft_inputs(const B* embedding, const B* previous, uint8_t* codes, uint8_t* scales,
                           int rows, cudaStream_t);
// One draft prediction per request. The positions are a valid prefix and
// negative padding. The picker expects its logits in the last valid row.
void gather_draft_inputs(const Batch&, const B* residual, const B* normalized, int32_t* ids, int64_t* last,
                         B* x, B* y, int requests, cudaStream_t, int width = hidden);
void scatter_draft_outputs(const int64_t* pos, const B* x, const float* logits, B* states, float* out,
                           int requests, int stride, cudaStream_t, int width = hidden, int vocab_count = vocab / ranks);
}  // namespace dgpp::nemo
