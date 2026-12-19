#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace dgpp {
struct MoeSegment;
struct MoeTile;

// row_slot[slot_row[s]] = s for every routed slot s: the gathered row's
// flat (token, slot) index.
void moe_invert_slot_rows(const int32_t* slot_row, int slots, int32_t* row_slot, cudaStream_t stream);

// Build grouped expert segments and optional compact and inverse maps.
//   segs[e]     expert e's rows {row0, rows, e}, segs[n_experts] the shared
//               segment {tokens x top_k, tokens, n_experts}
//   rows        the gathered row's token: the routed rows in (expert, token)
//               order, a padding token's slots behind them in token order,
//               then the identity rows [tokens x top_k, tokens x top_k + tokens)
//   slot_row    the gathered row of slot (token, j), row_slot (nullable) its inverse
//   compact     (nullable) the segments that hold rows, in expert order, the
//               entries from their count up to `capacity` zeroed
// One block builds all tables at up to 64 tokens and 256 experts. Larger
// batches use the multi-block segment builder. Each token selects distinct
// expert IDs in [0, n_experts). `positions` (nullable, one per token): a token with a
// negative position is padding and is in no expert's list.
bool moe_route_tables_single_block(int tokens, int top_k, int n_experts);
void build_moe_route_tables(const int32_t* ids, int tokens, int top_k, int n_experts, const int64_t* positions,
                            int32_t* rows, int32_t* slot_row, int32_t* row_slot, MoeSegment* segs, MoeSegment* compact,
                            int capacity, cudaStream_t stream);


// As above, with a tile list for the routed segments only. When each
// expert fits in one tile, the segment scan also gives the tile offsets.
void build_moe_route_tiles(const int32_t* ids, int tokens, int top_k, int n_experts, const int64_t* positions,
                           int32_t* rows, int32_t* slot_row, MoeSegment* segs, int tile_rows,
                           MoeTile* tiles, int32_t* tile_count, cudaStream_t stream);
}  // namespace dgpp
