#pragma once

#include <algorithm>
#include <vector>

#include "engine/boundary_reducer.hpp"
#include "engine/row_batch.hpp"
#include "models/nemochonk/loader.hpp"

namespace dgpp::nemo {

// Match the tensor-core projection dispatch even when fewer decode
// rows are allocated. Otherwise two short prompts can cross into a
// cuBLASLt reduction just because the draft depth changed.
inline constexpr int projection_rows = 32;
inline bool merge_projection_spans(int a, int b) {
  return a > projection_rows && b > projection_rows;
}

// The index projections and cache are replicated. Split long prefill
// queries according to the transport's actual stripe ownership and gather
// logical token IDs. The paged cache on each rank keeps its own mapping.
struct IndexShard {
  struct Range {
    int first, rows;
  };
  int first, rows, words;
  std::vector<Range> owned;
};

struct IndexPlan {
  BoundaryReducer* boundary = nullptr;
  BoundaryReducer* bus = nullptr;
  std::vector<IndexShard> shards;

  IndexPlan() = default;
  IndexPlan(const RowRun& run, BoundaryReducer* reducer, int rank) : boundary(reducer) {
    if (run.decode || run.capture || !boundary || run.T < 512) return;
    bus = boundary->prefill_shards();
    if (!bus) return;
    int first = run.decode_rows();
    for (int i = run.decode_spans; i < std::max(1, run.num_spans); ++i) {
      const int rows = run.num_spans ? run.span_lens[i] : run.T;
      const int64_t pos = run.num_spans ? run.span_pos0[i] : run.pos0;
      const int start = first;
      first += rows;
      // Short scans cost less than the extra exchange. Every participating
      // row has a full list. Position 65535 is a valid unsigned 16-bit ID.
      if (rows < 512 || pos < 8192) continue;
      const int words = pos + rows <= 65536 ? topk : 2 * topk;
      if (!bus->gather_dealt(rows, words)) continue;
      auto& shard = shards.emplace_back(IndexShard{start, rows, words, {}});
      for (int t = 0; t < rows; ++t) {
        if (bus->gather_owner(t, rows, words, ranks) != rank) continue;
        auto& own = shard.owned;
        if (own.empty() || own.back().first + own.back().rows != start + t)
          own.push_back({start + t, 1});
        else
          ++own.back().rows;
      }
    }
  }
};

// The split and warp kernels round softmax partials at different points.
// Choose once per request span before coalescing adjacent compatible spans.
// Otherwise two short prompts can cross the threshold only when paired.
template <class Visit>
void attention_groups(const RowRun& run, Visit&& visit) {
  constexpr int warp_rows = 128;
  if (!run.num_spans) {
    visit(0, run.T, !run.decode && run.T >= warp_rows);
    return;
  }
  int first = 0, rows = 0;
  bool warp = false;
  for (int i = 0; i < run.num_spans; ++i) {
    const bool next = i >= run.decode_spans && run.span_lens[i] >= warp_rows;
    if (rows && warp != next) {
      visit(first, rows, warp);
      first += rows;
      rows = 0;
    }
    rows += run.span_lens[i];
    warp = next;
  }
  if (rows) visit(first, rows, warp);
}
}  // namespace dgpp::nemo
