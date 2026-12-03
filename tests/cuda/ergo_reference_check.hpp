#pragma once
// The engine's captured forward against the host reference
// (ergo_reference.hpp), teacher-forced: each half-layer runs in the
// reference on the engine's own input state and with the engine's routes,
// and the state it leaves is compared row by row. Shared by the world-1
// forward test and the TP test, which differ in their bounds only.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "ergo_reference.hpp"
#include "models/ergo/config.hpp"

namespace ergoref {

// Per row, |engine - reference| / |reference| of the state a half-layer
// leaves (and of the logits).
struct Bounds {
  double attention = 0;   // the worst row after an attention branch
  double ffn = 0;         // the worst row after a feed-forward branch
  double ffn_mean = 0;    // the rows' mean there
  double logit = 0;
  double logit_mean = 0;
  double route_margin = 1e-4;  // the key gap under which another choice is a tie
  double weight = 8e-3;        // routing weights: one bf16 step
};

struct Capture {
  const std::vector<std::vector<float>>* mids = nullptr;    // after each layer's attention branch
  const std::vector<std::vector<float>>* states = nullptr;  // after each layer
  const std::vector<std::vector<int32_t>>* route_ids = nullptr;    // per MoE layer [T, top_k]
  const std::vector<std::vector<float>>* route_weights = nullptr;
  const std::vector<float>* logits = nullptr;  // [T, vocab], or null
};

template <class A>
double max_row_error(const A& a, const std::vector<double>& b, int rows, int width, double* mean = nullptr) {
  double worst = 0.0, sum = 0.0;
  for (int r = 0; r < rows; ++r) {
    double num = 0.0, den = 0.0;
    for (int c = 0; c < width; ++c) {
      const double x = static_cast<double>(a[static_cast<size_t>(r) * width + c]);
      const double y = b[static_cast<size_t>(r) * width + c];
      num += (x - y) * (x - y);
      den += y * y;
    }
    const double e = std::sqrt(num / std::max(den, 1e-300));
    worst = std::max(worst, e);
    sum += e;
  }
  if (mean) *mean = sum / rows;
  return worst;
}

// Returns the failed checks (0: the capture is the reference's within the
// bounds), printing one line per layer under `label`.
inline int check_capture(const dgpp::ErgoConfig& cfg, const std::string& dir, const std::vector<int64_t>& ids,
                         const Capture& cap, const Bounds& b, const std::string& label) {
  int failures = 0;
  const auto check = [&](bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL: %s: %s\n", label.c_str(), what.c_str());
  };
  const int T = static_cast<int>(ids.size()), H = cfg.hidden_size, K = cfg.num_experts_per_tok;
  const int L = cfg.num_hidden_layers;
  if (!cap.mids || !cap.states || static_cast<int>(cap.mids->size()) != L || static_cast<int>(cap.states->size()) != L) {
    check(false, "a captured state after every branch of every layer");
    return failures;
  }
  Reference ref(cfg, dir);
  std::vector<double> state = ref.embed(ids);
  for (int l = 0; l < L; ++l) {
    const int32_t* route_ids = nullptr;
    const float* route_weights = nullptr;
    if (cfg.is_moe_layer(l)) {
      const size_t ord = static_cast<size_t>(cfg.moe_ordinal(l));
      const bool have = cap.route_ids && cap.route_weights && cap.route_ids->size() > ord &&
                        (*cap.route_ids)[ord].size() == static_cast<size_t>(T) * K &&
                        (*cap.route_weights)[ord].size() == static_cast<size_t>(T) * K;
      check(have, "layer " + std::to_string(l) + " routes captured");
      if (!have) return failures;
      route_ids = (*cap.route_ids)[ord].data();
      route_weights = (*cap.route_weights)[ord].data();
    }
    const std::vector<float>& mid = (*cap.mids)[static_cast<size_t>(l)];
    const std::vector<float>& end = (*cap.states)[static_cast<size_t>(l)];
    double attn_mean = 0.0, ffn_mean = 0.0;
    const double attn_err = max_row_error(mid, ref.attention_half(l, state, T), T, H, &attn_mean);
    RouteCheck rc;
    const std::vector<double> forced(mid.begin(), mid.end());
    const double ffn_err =
        max_row_error(end, ref.ffn_half(l, forced, T, route_ids, route_weights, b.route_margin, &rc), T, H, &ffn_mean);
    std::printf("%s layer %d (%s, %s): attention half max %.3e mean %.3e; feed-forward half max %.3e mean %.3e; "
                "routes near-tie %d mismatch %d weight error %.2e\n",
                label.c_str(), l, cfg.is_full_layer(l) ? "full" : "sliding", cfg.is_moe_layer(l) ? "moe" : "dense",
                attn_err, attn_mean, ffn_err, ffn_mean, rc.near_ties, rc.mismatches, rc.max_weight_err);
    check(attn_err <= b.attention, "layer " + std::to_string(l) + " attention half within the bound");
    check(ffn_err <= b.ffn && ffn_mean <= b.ffn_mean, "layer " + std::to_string(l) + " feed-forward half within the bound");
    check(rc.mismatches == 0, "layer " + std::to_string(l) + " routes are the reference's up to near-ties");
    check(rc.max_weight_err <= b.weight, "layer " + std::to_string(l) + " routing weights within one bf16 step");
    state.assign(end.begin(), end.end());  // the next layer is forced on the engine's state
  }
  if (cap.logits) {
    const std::vector<double> expect = ref.logits(state, T);
    double mean = 0.0;
    const double err = max_row_error(*cap.logits, expect, T, cfg.vocab_size, &mean);
    std::printf("%s logits: row error max %.3e mean %.3e\n", label.c_str(), err, mean);
    check(err <= b.logit && mean <= b.logit_mean, "the logits within the bound of the reference");
  }
  return failures;
}

}  // namespace ergoref
