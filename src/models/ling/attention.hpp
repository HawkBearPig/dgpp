#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp::ling {

using B = uint16_t;

struct IndexBatch {
  const int32_t* requests;
  const int64_t* positions;
  const int32_t* spans;
  const int32_t* table;
  int blocks, rows, num_spans, snapshot_rows;
  int4* coordinates;
};

// Store each token's temporal/height/width coordinates with its cache
// page. A resumed prefix supplies both the previous image delta and the
// first position of an unfinished compression pool.
void place_positions(const IndexBatch& b, const int4* image_offsets, const B* rope, B* row_rope,
                     int64_t* row_ids, cudaStream_t stream, int* skip_index = nullptr,
                     int topk = 0);

// Compress the raw keys and gating logits, then normalize the result and
// rotate at the first position of each complete pool. The remaining rows
// stay in the request's ring for the next call.
void update_index(const IndexBatch& b, const B* raw, const B* gate, const B* ape, const B* norm,
                  const B* bias, const B* rope, B* cache, B* tail, B* snapshots,
                  int64_t state_stride, cudaStream_t stream);

void select_index(const IndexBatch& b, const B* query, const B* weights, const B* cache, int topk,
                  int max_pools, uint64_t* workspace, int* selected, int* counts,
                  cudaStream_t stream);

void gate_heads(B* values, const B* gate, int heads, cudaStream_t stream);

// Contiguous [gate | up] rows use the same two BF16 roundings as the
// separate projections. Routed results round before adding to shared.
void paired_swiglu(const B* pair, B* act, int rows, int inner, float limit, cudaStream_t stream);
void add_routed(B* shared, const float* values, int rows, int hidden, cudaStream_t stream,
                const float* weights = nullptr, const int64_t* positions = nullptr);

}  // namespace dgpp::ling
