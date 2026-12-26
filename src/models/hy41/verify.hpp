#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>

namespace dgpp::hy41 {

// The unit of work is a packed target graph. Adjacent verification
// positions reuse expert weights and pay for one DFly block together.
// Calibrated on greedy TP4 bursts. See docs/hy41_projection.md.
struct VerifyPolicy {
  static constexpr int kDepth = 3;
  static constexpr int kMaxFamily = 4;

  static bool enabled(int world, int slots, int depth) {
    return world == 4 && slots <= 8 && depth == kDepth;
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
