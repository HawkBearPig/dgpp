#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

#include "engine/verify_schedule.hpp"

namespace dgpp::hy41 {

// All three differences refer to the same winning token. The last
// compares its uncorrected score to the best *other* uncorrected score.
struct DraftEvidence {
  float margin, log_odds, base_margin;
};

// The unit of work is a packed target graph. Adjacent verification
// positions reuse expert weights and pay for one DFly block together.
// Calibrated on greedy TP4 bursts. See docs/hy41_projection.md.
struct VerifyPolicy {
  static constexpr int kDepth = 3;
  static constexpr int kMaxFamily = 4;

  static bool enabled(int world, int slots, int depth) {
    return world == 4 && slots <= 8 && depth == kDepth;
  }

  // NVFP4 scalar graphs share the DFly tail. The three increments are
  // measured separately, relative to a target-only row with that same tail.
  static int scalar_with_evidence(const float* confidence, const DraftEvidence* scores,
                                  const int32_t* ids, int available, const VerifyProgress& progress,
                                  double base_ms, double row_ms, double reservation,
                                  std::span<VerifyPrediction> forecast) {
    const int remaining = progress.remaining;
    // Zero fixed cost is a valid custom setting. Fall back to the
    // ordinary scheduler when there is no pass price to normalize by.
    if (!scores || !ids || !confidence || !(base_ms > 0.) || remaining <= 0 ||
        available < 0 || available > kDepth)
      return -1;
    const int limit = std::min(available, remaining - 1);
    if (!limit) return 0;
    if (int(forecast.size()) < limit) return -1;
    for (int i = 0; i < limit; ++i) {
      const auto& s = scores[i];
      if (ids[i] < 0 || !std::isfinite(confidence[i]) || !std::isfinite(s.margin) ||
          s.margin < 0.f || !std::isfinite(s.log_odds) || !std::isfinite(s.base_margin))
        return -1;
    }
    constexpr double extra[] = {0., 1.59, 3.69, 5.94};
    const auto cost = [&](int d) { return base_ms * (22.74 / 26.) + extra[d] * (row_ms / 8.); };
    // Price a fraction of another pass by the recent progress of this
    // reply, with the same two-round prior as VerifyProgress::weight.
    // A weak prediction should not make its own extra rows cheaper.
    const double price = (progress.tokens + 4.) / (progress.rounds + 2.) / cost(0);
    double survival = 1., reward = 1., best = 0.;
    int winner = 0;
    for (int i = 0; i < limit; ++i) {
      const auto& s = scores[i];
      const double logit = .376 * confidence[i] - .222 * s.margin + .531 * s.log_odds +
                           .074 * s.base_margin - 1.076 + progress.logit_offset;
      forecast[i] = {ids[i], 1. / (1. + std::exp(-logit))};
      survival *= forecast[i].probability;
      reward += survival;
      const double gain = reward - 1. - price * (cost(i + 1) - cost(0));
      if (gain > best && reward > reservation * cost(i + 1)) {
        winner = i + 1;
        best = gain;
      }
    }
    if (limit + 1 == remaining && reward > reservation * cost(limit)) return limit;
    return winner;
  }

  // The greedy bonus also labels the first untested proposal. After
  // the first disagreement no later conditional prediction is observed.
  static void observe(std::span<const VerifyPrediction> forecast, std::span<const int32_t> tokens,
                      double& offset) {
    if (forecast.empty() || forecast.front().id < 0 || tokens.empty()) return;
    double error = 0.;
    for (size_t i = 0; i < std::min(forecast.size(), tokens.size()) && forecast[i].id >= 0; ++i) {
      const bool matched = forecast[i].id == tokens[i];
      error += double(matched) - forecast[i].probability;
      if (!matched) break;
    }
    offset = .99 * offset + .1 * error;
  }

  // Calibrated on greedy scalar TP4 replies. The two highest shard
  // winners can be farther apart than the top two vocabulary scores.
  // Use the ordinary scheduler if the published gaps are unavailable.
  static int scalar(const float* confidence, const float* gaps, int available, int remaining,
                    double base_ms, double row_ms, double reservation) {
    if (!gaps || remaining <= 0 || available < 0 || available > kDepth) return -1;
    const int limit = std::min(available, remaining - 1);
    if (!limit) return 0;
    const double fixed = base_ms + 2., marginal = row_ms * .525;
    double probability = 1., reward = 1., best = std::max(reservation, 1. / fixed);
    int winner = 0;
    for (int i = 0; i < limit; ++i) {
      if (!std::isfinite(confidence[i]) || !std::isfinite(gaps[i]) || gaps[i] < 0.) return -1;
      const double logit = .469 * confidence[i] + .127 * gaps[i] - 1.708;
      probability /= 1. + std::exp(-logit);
      reward += probability;
      const double rate = reward / (fixed + (i + 1) * marginal);
      if (rate > best) {
        winner = i + 1;
        best = rate;
      }
    }
    // A successful final prefix saves an entire pass. Leave one output
    // for the target pick and never test beyond the remaining budget.
    if (limit + 1 == remaining && reward > reservation * (fixed + limit * marginal))
      return limit;
    return winner;
  }

  // Price in ms at the template's (26, 8) settings. Preserve the fixed
  // cost adjustment and scale the variable cost with the row price.
  static double cost(int slots, int extra, double base_ms, double row_ms) {
    const double variable = 4.31 * slots + (extra ? 3.78 : 0.) + (3.68 - .22 * slots) * extra;
    return base_ms + 2.8 + variable * (row_ms / 8.);
  }

  // Return an index into the recorded totals, including zero. Positive
  // priority is constant across a request's prefixes, so a longer prefix
  // cannot precede one of its prerequisites. Break ties by request order.
  static int choose(int slots, std::span<const int> totals,
                    std::span<const float* const> confidence, std::span<const int> available,
                    std::span<const double> priority, double base_ms, double row_ms,
                    double reservation, std::span<int> depths) {
    struct Row {
      double gain;
      int request;
    };
    std::array<Row, kMaxFamily * kDepth> rows;
    int count = 0;
    for (int i = 0; i < int(confidence.size()); ++i) {
      double p = 1.;
      for (int j = 0; j < available[i]; ++j) {
        const float logit = confidence[i][j];
        if (!std::isfinite(logit)) break;
        p /= 1. + std::exp(-double(logit));
        // Fit the probability that the whole prefix survives. The raw
        // product consistently overpredicted acceptance on greedy runs.
        rows[count++] = {std::pow(p, 3.6) * priority[i], i};
      }
    }
    std::sort(rows.begin(), rows.begin() + count, [](Row a, Row b) {
      return a.gain != b.gain ? a.gain > b.gain : a.request < b.request;
    });
    const double live = confidence.size();
    double reward = live, best = std::max(reservation, live / cost(slots, 0, base_ms, row_ms));
    int taken = 0, winner = 0;
    for (int i = 1; i < int(totals.size()) && totals[i] <= count; ++i) {
      const int extra = totals[i];
      while (taken < extra) reward += rows[taken++].gain;
      const double rate = reward / cost(slots, extra, base_ms, row_ms);
      if (rate > best) {
        winner = i;
        best = rate;
      }
    }
    std::fill(depths.begin(), depths.end(), 0);
    for (int i = 0; i < totals[winner]; ++i) ++depths[rows[i].request];
    return winner;
  }
};

}  // namespace dgpp::hy41
