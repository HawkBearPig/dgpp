#pragma once

#include "engine/row_batch.hpp"

namespace dgpp::nemo {

// Match the tensor-core projection dispatch even when fewer decode
// rows are allocated. Otherwise two short prompts can cross into a
// cuBLASLt reduction just because the draft depth changed.
inline constexpr int projection_rows = 32;
inline bool merge_projection_spans(int a, int b) {
  return a > projection_rows && b > projection_rows;
}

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
