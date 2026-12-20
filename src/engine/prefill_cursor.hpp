#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dgpp {

// The cache and the session must name the same regular cuts. A model
// can opt into longer spans when the server has allocated a larger
// forward workspace, while retaining its normal construction default.
template <class Model>
constexpr int prefill_chunk_for(const Model& model) {
  if constexpr (requires { Model::prefill_chunk_tokens(model.max_tokens()); })
    return Model::prefill_chunk_tokens(model.max_tokens());
  else
    return Model::prefill_chunk_tokens();
}

// A continuation borrows its prompt and snapshot chain. The owning engine
// task keeps them alive; a session generation prevents reuse after close.
template <class Output, class Snapshot>
struct PrefillContinuation {
  uint64_t epoch = 0;
  int req = -1;
  const int64_t* ids = nullptr;
  int64_t start = 0, end = 0, next = 0, budget_tokens = 0;
  std::vector<int64_t> cuts;
  size_t cut_index = 0;
  bool span_start = true, suspended = false;
  bool relative_budget = false;
  bool final_output_only = false;
  Snapshot* snap = nullptr;
  Output output;

  bool closes_span(int64_t position) const {
    if (position == end) return true;
    for (auto* at = snap; at; at = at->next)
      if (!at->taken && at->position == position) return true;
    return false;
  }
  int64_t span_end() const { return cut_index < cuts.size() ? cuts[cut_index] : end; }
  int64_t chunk_end(int64_t begin, int64_t boundary, int64_t budget) const {
    if (budget <= 0) return boundary;
    const auto limit = relative_budget ? begin + budget : (begin / budget + 1) * budget;
    return std::min(boundary, limit);
  }
  int64_t next_end(int64_t budget) const { return chunk_end(next, span_end(), budget); }

  // Predict the following walk without advancing this cursor. Include
  // a short suffix when the next advance can take its snapshot in place.
  // A change in budget or batch membership can still invalidate the hint.
  template <class Model>
  int64_t predict_end(const Model& model, int64_t begin, int64_t budget) const {
    const auto cut = std::upper_bound(cuts.begin(), cuts.end(), begin);
    const int64_t stop = chunk_end(begin, cut == cuts.end() ? end : *cut, budget);
    if constexpr (requires { model.prefill_snapshot_suffix(*this, begin, stop - begin, budget); })
      if (budget > 0) return stop + model.prefill_snapshot_suffix(*this, begin, stop - begin, budget);
    return stop;
  }
};

}  // namespace dgpp
