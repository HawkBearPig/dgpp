#pragma once

#include <algorithm>
#include <vector>

#include "engine/boundary_reducer.hpp"
#include "engine/row_batch.hpp"
#include "models/nemochonk/loader.hpp"

namespace dgpp::nemo {

// A gather block must tile the local heads exactly. Flash TP3 needs
// all eleven in one block, including the zero head on the last rank.
inline constexpr int gather_heads_per_block(int local_heads) {
  return local_heads == 11 ? 11 : std::min(8, local_heads);
}

// Match the tensor-core projection dispatch even when fewer decode
// rows are allocated. Otherwise two short prompts can cross into a
// cuBLASLt reduction just because the draft depth changed.
inline constexpr int projection_rows = 32;
inline bool merge_projection_spans(int a, int b) {
  return a > projection_rows && b > projection_rows;
}

// A reader of at most 32 rows needs the decode reduction. If one
// separates two larger projections, join only the cuBLASLt rows and
// scatter the answers back to their original positions. Attention,
// snapshots and verification still see the caller's span order.
struct ProjectionGroups {
  struct Range { int first, count, packed; };
  std::vector<Range> wide;
  int rows = 0;

  ProjectionGroups(const RowRun& run, const Config& cfg) {
    if (cfg.nano || cfg.ranks != 4 || run.decode || run.decode_spans || run.capture ||
        run.num_spans < 3 || run.T >= 512) return;
    run.for_each_kernel_group(merge_projection_spans, [&](int first, int count, bool, int) {
      if (count <= projection_rows) return;
      wide.push_back({first, count, rows});
      rows += count;
    });
  }
  bool split() const { return wide.size() > 1; }
};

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
  IndexPlan(const RowRun& run, BoundaryReducer* reducer, int rank, int world = ranks) : boundary(reducer) {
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
        if (bus->gather_owner(t, rows, words, world) != rank) continue;
        auto& own = shard.owned;
        if (own.empty() || own.back().first + own.back().rows != start + t)
          own.push_back({start + t, 1});
        else
          ++own.back().rows;
      }
    }
  }
};

// During a warp prefill the split-attention output can hold one
// contiguous request's visible BF16 cache and the temporary page map.
constexpr size_t staged_prefill_floats(int visible, int rows) {
  return size_t(visible) * 256 + 1 + rows;
}

inline int stage_visible_tokens(const Config& cfg, int64_t pos, int rows, size_t scratch_floats) {
  // A sparse walk over a large BF16 prefix eventually costs more than
  // decoding selected FP8 rows in the warp. Short tails also need enough
  // queries to amortize converting the entire prefix.
  // On Flash, dispersed reads of the expanded cache lose their advantage
  // as the prefix outgrows L2.
  const int flash_limit = rows >= 4096 ? 16384 : rows >= 2048 ? 14336 : 12288;
  const int limit = cfg.nano ? (rows >= 4096 ? 131072 : 65536) : flash_limit;
  if (pos < 0 || pos > limit - rows) return 0;
  const int visible = int(pos) + rows;
  if (visible > 128 * rows || staged_prefill_floats(visible, rows) > scratch_floats) return 0;
  return visible;
}

// The split and warp kernels round softmax partials at different points.
// Choose once per request span before coalescing adjacent compatible spans.
// A staged prefix belongs to a single request and uses its own page table.
template <class Visit>
void attention_groups(const Config& cfg, const RowRun& run, size_t scratch_floats, Visit&& visit) {
  constexpr int warp_rows = 128;
  if (!run.num_spans) {
    const bool warp = !run.decode && run.T >= warp_rows;
    visit(0, run.T, warp, warp ? stage_visible_tokens(cfg, run.pos0, run.T, scratch_floats) : 0);
    return;
  }
  int first = 0, rows = 0;
  bool warp = false;
  for (int i = 0; i < run.num_spans; ++i) {
    const int count = run.span_lens[i];
    const bool next = i >= run.decode_spans && count >= warp_rows;
    const int visible = next && scratch_floats && !run.decode
        ? stage_visible_tokens(cfg, run.span_pos0[i], count, scratch_floats) : 0;
    if (rows && (visible || warp != next)) {
      visit(first, rows, warp, 0);
      first += rows;
      rows = 0;
    }
    if (visible) {
      visit(first, count, true, visible);
      first += count;
    } else {
      rows += count;
      warp = next;
    }
  }
  if (rows) visit(first, rows, warp, 0);
}
}  // namespace dgpp::nemo
