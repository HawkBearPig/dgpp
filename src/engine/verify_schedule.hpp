#pragma once
// Confidence-scheduled verification depth (docs/deepseek_v41_flash_plan.md
// §D8a; DeepSeek-V4.1-Flash tech report §2.4.3, the DSpark confidence head).
// Engine-level and model-agnostic: any draft that emits a per-position
// acceptance logit can drive it (Model::kVerifyConfidence in the graph
// engine); DSpark is the first.
//
// The draft always computes the whole block of `block` positions in one pass
// (that pass is what produces the confidence, so it is sunk once we are here).
// The confidence head emits a per-position acceptance LOGIT c_i, so
// sigmoid(c_i) = P(draft i accepts | the prefix before it survived), and
// S_i = prod_{j<i} sigmoid(c_j) is the probability the first i drafts all
// survive. S_i is monotone non-increasing in i.
//
// A verify pass over k of the block's drafts runs 1+k rows (the fed token plus
// k drafts) and commits the greedy-matching prefix. That prefix is EXACTLY the
// one a full-block verify would commit, so k changes throughput only, never the
// output.
//
// Objective. We maximize aggregate decode throughput, sum(committed)/sum(time)
// over the run, NOT the per-step ratio committed/time (maximizing a sum of
// ratios is the wrong surrogate for a ratio of sums, and the two disagree
// exactly when confidence varies across steps -- chat vs counting, our case).
// The Dinkelbach optimum of a ratio of sums is a per-step LINEAR tradeoff at a
// single global multiplier lambda* (the achieved throughput, tokens/ms): each
// step maximizes E[committed|k] - lambda*.time(k). With
//   E[committed|k] = 1 + sum_{i=1..k} S_i,   time(k) = base + row.(1+k),
// the gain of extending k->k+1 is S_{k+1} - lambda*.row, so we verify draft i
// while S_i > lambda*.row and stop at the first that falls below (S monotone).
// The fixed base cost drops out of the depth decision; it only sets lambda*.
//
// lambda is supplied by the caller as the value of decode time -- the engine's
// realized throughput, tracked as an EWMA of committed/time, which converges to
// the self-consistent lambda*. Before it warms up, the reservation rate below
// (a plain single-token step's throughput) is a safe floor: speculation is
// taken only when a row beats just decoding one more token the plain way.
//
// Confidence is replicated across ranks and lambda is a scalar the caller keeps
// identical on every rank, so all ranks derive the same k.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace dgpp {

// Throughput of a plain single-token decode step: 1 token over the fixed base
// plus one row. A safe lower bound for lambda (tokens/ms) before an EWMA of
// realized throughput is available.
inline float verify_reservation_lambda(float base_ms, float row_ms) {
  const float t = base_ms + row_ms;
  return t > 0.f ? 1.f / t : 0.f;
}

// A drawn token's own log probability cannot decide whether to test
// that token. Conditioning the ratio test on a favorable draw changes
// its proposal distribution. Use only completed passes of this request.
// Position i counts whole prefixes surviving through i, among passes
// that tested i. Smooth each fraction with one success and one failure.
// Different sample sizes can give increasing fractions, so clamp them
// before converting to the conditional logits used by both schedulers.
template <size_t N>
inline std::array<float, N> sampled_history_logits(const std::array<uint64_t, N>& attempts,
                                                   const std::array<uint64_t, N>& accepts) {
  std::array<float, N> logits{};
  double previous = 1.;
  for (size_t i = 0; i < N; ++i) {
    const double survival = std::min(previous, (accepts[i] + 1.) / (attempts[i] + 2.));
    const double conditional = std::clamp(survival / previous, 1e-7, 1. - 1e-7);
    logits[i] = static_cast<float>(std::log(conditional / (1. - conditional)));
    previous = survival;
  }
  return logits;
}

// conf_logit: [block] the block's per-position confidence logits (replicated
// across ranks). row_ms: cost of one verify row. lambda_tok_per_ms: the value
// of decode time (realized throughput EWMA, floored at the reservation rate).
// Returns k in [0, block]: the number of leading drafts to verify.
// accept_scale: the slot's acceptance per position as a fraction of the
// head's (1 for a greedy slot, whose draft is accepted exactly when it is
// the target's argmax — what the head predicts; under 1 for a sampled slot
// with argmax drafts, accepted with the target's PROBABILITY of the draft.
// Traced on DeepSeek-V4-Flash, 2026-10-02, the whole block verified every
// pass: the head over-states a sampled slot's FIRST draft — 0.75 predicted
// against 0.67 accepted on prose — and is near calibrated behind it; over
// 3,140 prose passes and 819 mixed-class ones the rule at 0.93 commits
// within 0.2 % of the best first-position-only correction and 1.5-4 %
// ahead of 0.8, which stops the deeper drafts short.)
inline int scheduled_verify_depth(const float* conf_logit, int block, float row_ms,
                              float lambda_tok_per_ms, double accept_scale = 1.0) {
  if (block <= 0) return 0;
  const double threshold = static_cast<double>(lambda_tok_per_ms) * row_ms;
  double survival = 1.0;  // S_i, the running prefix-survival product
  int k = 0;
  for (int i = 1; i <= block; ++i) {
    const double p = accept_scale / (1.0 + std::exp(-static_cast<double>(conf_logit[i - 1])));
    survival *= p;  // S_i includes sigmoid(c_{i-1})
    if (survival > threshold)
      k = i;  // this row's expected tokens still beat the value of its time
    else
      break;  // S monotone non-increasing: no later row can qualify
  }
  return k;
}

// Fit the conditional log-odds on teacher-forced passes. The learned
// confidence and the gap between the top two draft logits both help.
inline float dspark_greedy_logit(float confidence, float margin) {
  return .75f * confidence + .55f * margin - .93f;
}

// For one greedy DSpark chain, maximize expected tokens per unit
// time for this step. A one-row walk
// costs about eight incremental rows (23.5 ms / 2.95 ms on four GB10s).
// This keeps a previous request's acceptance rate out of the decision.
inline int dspark_greedy_depth(const float* confidence, const float* margins, int available) {
  constexpr double base_rows = 23.5 / 2.95;
  double survival = 1., expected = 1., best = 1. / base_rows;
  int count = 0;
  for (int i = 0; i < available; ++i) {
    const float logit = dspark_greedy_logit(confidence[i], margins[i]);
    survival /= 1. + std::exp(-static_cast<double>(logit));
    expected += survival;
    const double rate = expected / (base_rows + i + 1);
    if (rate > best) {
      count = i + 1;
      best = rate;
    }
  }
  return count;
}

// The batched replay's one depth for `slots` live slots (conf[s]: slot s's
// block of logits). Extending the batch by one draft position costs one
// verify row PER SLOT (slots * row_ms) and yields the sum over the slots
// of their prefix survivals at that position, so the Dinkelbach gain is
// sum_s S_i(s) - slots * lambda * row: verify position i while the MEAN
// survival over the slots exceeds lambda * row (the scalar rule with the
// mean in place of one slot's S_i; each mean is non-increasing in i, so
// the kept positions are a prefix). The deepest slot's own depth (the
// earlier rule) verifies rows for every slot that a confident one alone
// justifies; the mean rule stops where the batch as a whole stops paying.
// Every slot commits its greedy prefix at any depth, so this is throughput
// only, never output. Deterministic across ranks like the scalar rule.
// The adaptive lambda (D8a): the Dinkelbach multiplier is the achieved
// aggregate throughput, which grows with concurrency (0.048 tok/ms at one
// stream, 0.087 at six on the 2026-09-14 fabric), so one configured
// constant serves one concurrency. Tracked as an EWMA of each MTP step's
// committed tokens over its MODELED time base + rows.row (never wall
// clock: the ranks' clocks differ and would derive different depths) —
// every input is replicated (the verdict's committed counts, the step's
// rows, the configured constants) and the arithmetic is one fixed
// sequence of doubles, so every rank holds the same lambda. The caller
// floors it at the configured lambda (a plain step's reservation rate at
// the least).
inline double verify_lambda_update(double lambda, int committed, int rows, float base_ms,
                                   float row_ms, double alpha) {
  const double t = static_cast<double>(base_ms) + static_cast<double>(rows) * row_ms;
  if (!(t > 0.0) || committed < 0) return lambda;
  const double sample = static_cast<double>(committed) / t;
  return lambda + alpha * (sample - lambda);
}

// The policy option of the largest expected gain (engine.mtp_schedule_best_option).
// An engine records a graph for a few depths only, and the depth the rule
// above wants often lies between two of them. Verifying the first d drafts
// yields the sum of their prefix survivals and costs d rows, so against
// verifying none an option of depth d gains sum_{i <= d} (S_i - threshold).
// The survivals fall with i, so the gain rises up to the wanted depth and
// falls after it: the best option is one of the two around it. Taking the
// deeper one always (verify_depth_option) pays for rows the rule had judged
// not worth their time. A tie keeps the shallower. `slots` > 1: the batch's
// one depth on the mean survival, as scheduled_verify_depth_batch. Options
// deeper than `available` do not count. -1: no policy option fits (the
// caller takes verify_depth_option's).
inline int scheduled_verify_best_option(const float* const* conf_logit, int slots, int block, float row_ms,
                                        float lambda_tok_per_ms, const double* accept_scale,
                                        const std::vector<int>& depths, int first_policy, int available) {
  if (block <= 0 || slots <= 0) return -1;
  const double threshold = static_cast<double>(lambda_tok_per_ms) * row_ms;
  std::vector<double> survival(static_cast<size_t>(slots), 1.0);
  int best = -1;
  double best_gain = 0.0, gain = 0.0;
  int option = first_policy, done = 0;
  const int count = static_cast<int>(depths.size());
  for (; option < count && depths[static_cast<size_t>(option)] <= available; ++option) {
    const int d = std::min(depths[static_cast<size_t>(option)], block);
    for (; done < d; ++done) {
      double sum = 0.0;
      for (int s = 0; s < slots; ++s) {
        const float c = conf_logit[s][done];
        survival[static_cast<size_t>(s)] *=
            (accept_scale != nullptr ? accept_scale[s] : 1.0) / (1.0 + std::exp(-static_cast<double>(c)));
        sum += survival[static_cast<size_t>(s)];
      }
      gain += sum / slots - threshold;
    }
    if (best < 0 || gain > best_gain) {
      best = option;
      best_gain = gain;
    }
  }
  return best;
}

// accept_scale: per slot (null: 1 for every slot), as the scalar rule's.
inline int scheduled_verify_depth_batch(const float* const* conf_logit, int slots, int block,
                                        float row_ms, float lambda_tok_per_ms,
                                        const double* accept_scale = nullptr) {
  if (block <= 0 || slots <= 0) return 0;
  const double threshold = static_cast<double>(lambda_tok_per_ms) * row_ms;
  std::vector<double> survival(static_cast<size_t>(slots), 1.0);
  int k = 0;
  for (int i = 1; i <= block; ++i) {
    double sum = 0.0;
    for (int s = 0; s < slots; ++s) {
      const float c = conf_logit[s][i - 1];
      survival[static_cast<size_t>(s)] *=
          (accept_scale != nullptr ? accept_scale[s] : 1.0) / (1.0 + std::exp(-static_cast<double>(c)));
      sum += survival[static_cast<size_t>(s)];
    }
    if (sum / slots > threshold)
      k = i;
    else
      break;
  }
  return k;
}

// A scalar replay can overwrite the pinned draft buffer before the host
// gets its verdict. Keep the predictions for that replay by value.
struct VerifyPrediction {
  int32_t id = -1;
  double probability = 0.;
};

// Optional calibration for an unbatched greedy request. Only the graph
// choice uses these logits. Keep the drafter's scores and verdict intact.
struct SoloVerifyCalibration {
  int context_limit = 0;
  double slope = 1., bias = 0.;
  double initial_row_price = 0., alpha = 0.;
};

// One row commits the anchor. Keep the cheapest recorded graph that can
// finish and every smaller graph. Rounding down at a gap in the recorded
// depths can force another pass. An unknown output budget imposes no cap.
inline int verify_finish_limit(std::span<const int> depths, int available, int remaining) {
  if (remaining <= 0 || remaining > available) return available;
  const auto it = std::lower_bound(depths.begin(), depths.end(), remaining - 1);
  return it == depths.end() ? available : std::min(*it, available);
}

struct SoloVerifyRate {
  int remaining = 0;
  double rate = 0.;  // committed tokens per modeled millisecond

  void record(bool alone, int committed, int rows, float base_ms, float row_ms, double alpha) {
    // A burst draining to a single slot still belongs to the batch policy.
    remaining = alone ? std::max(0, remaining - committed) : 0;
    if (remaining > 0) rate = verify_lambda_update(rate, committed, rows, base_ms, row_ms, alpha);
  }

  int option(const SoloVerifyCalibration& calibration, int64_t position, const float* conf, int available,
             float row_ms, float floor, const std::vector<int>& depths, std::span<float> scratch) const {
    // Leave headroom for the entire last replay at the model's context boundary.
    if (remaining <= 0 || depths.empty() || position + remaining + available > calibration.context_limit ||
        available != depths.back() || available > static_cast<int>(scratch.size()))
      return -1;
    const int cap = verify_finish_limit(depths, available, remaining);
    for (int i = 0; i < cap; ++i)
      scratch[i] = static_cast<float>(calibration.slope * conf[i] + calibration.bias);
    const float* calibrated = scratch.data();
    return scheduled_verify_best_option(&calibrated, 1, cap, row_ms, std::max(floor, static_cast<float>(rate)),
                                        nullptr, depths, 0, cap);
  }
};

// Progress in emitted tokens, including the pending pick. The scheduler
// supplies an upper bound when it admits the request. Keep the history
// per physical slot so changing the batch layout cannot move it.
struct VerifyProgress {
  int remaining = 0;
  double tokens = 0, rounds = 0;
  int passes = 0;
  double logit_offset = 0.;
  double sampled_rate = 0.;

  void record(int count) {
    ++passes;
    remaining = std::max(0, remaining - count);
    tokens = 0.94 * tokens + count;
    rounds = 0.94 * rounds + 1.;
  }

  // Estimate the work left using two prior rounds at two tokens each.
  // Weight the slower slots a little more to shorten the period when
  // only the last few requests in a burst are still decoding.
  double weight() const {
    const double cost = 1. + (tokens + 4.) / (rounds + 2.);
    return remaining / (cost * std::sqrt(cost));
  }
};

// A burst's aggregate rate can price even good drafts out of the next
// single request. Keep the estimator from before the first batched step.
// A batch draining to one live slot is still the same workload. Resume
// the saved rate only when a fresh request starts decoding alone.
struct VerifyBurstRate {
  std::optional<double> before;

  void batch(double rate) {
    if (!before) before = rate;
  }

  void scalar(const VerifyProgress& request, double& rate) {
    if (before && request.rounds == 0.) {
      rate = *before;
      before.reset();
    }
  }
};

// Only allocate optional rows by progress when every request is known.
// Every request still gets its mandatory row. Clamp relative weights
// before normalizing again so one very long limit cannot dominate.
inline std::vector<double> verify_row_priorities(std::span<const VerifyProgress> progress,
                                                 std::span<const int> requests, std::span<int> available,
                                                 int block = 0, double threshold = 0., bool burst_only = false) {
  std::vector<double> weights;
  weights.reserve(requests.size());
  double sum = 0.;
  for (int req : requests) {
    const auto& p = progress[req];
    if (p.remaining <= 0) return {};
    weights.push_back(p.weight());
    sum += weights.back();
  }
  double total = 0.;
  for (size_t i = 0; i < requests.size(); ++i) {
    weights[i] = std::clamp(weights[i] * requests.size() / sum, 0.25, 2.5);
    total += weights[i];
    // The pass also commits a token after its matching prefix.
    available[i] = std::min(available[i], progress[requests[i]].remaining - 1);
  }
  // A newly admitted request has a larger budget left than an older
  // neighbour, even at equal speed. In a rolling batch the slots refill
  // independently. Keep the output caps above and allocate by confidence.
  if (burst_only) {
    for (int req : requests)
      if (progress[req].passes != progress[requests.front()].passes) return {};
  }
  for (double& w : weights) w *= requests.size() / total;
  // With two requests, a weight at or below the row price rules out
  // even a certain match. If that request can still use a full block,
  // rank both prefixes by confidence alone. Keep the budget caps above
  // and keep balancing when the shorter request is already finishing.
  if (block > 0 && weights.size() == 2) {
    for (size_t i = 0; i < weights.size(); ++i)
      if (available[i] == block && weights[i] <= threshold) return {};
  }
  return weights;
}

// The batch's rows by request (a ragged batch: every request verifies its
// own depth in the one pass). A candidate row (request s, draft i) is worth
// its prefix survival S_i(s) and costs one row, so the Dinkelbach gain of a
// row is S_i(s) - lambda * row whichever request holds it: the batch verifies
// its rows of highest survival while they exceed lambda * row. Survival
// falls along a request, so those rows are a prefix of each request's block.
// The engine holds a graph for some totals of verify rows (`totals`,
// ascending from 0): between the two totals around the wanted count the rule
// takes the one of higher gain, and the rows it adds or drops are the ones
// nearest the threshold.
// conf_logit[s]: request s's block of logits. avail[s]: the drafts request s
// holds. accept_scale: as the scalar rule's (null: 1). Writes depths[s] and
// returns their sum, one of `totals`. An optional priority weights
// the value of each prefix once, leaving the probabilities unchanged.
inline int scheduled_verify_rows_batch(const float* const* conf_logit, int slots, int block, const int* avail,
                                       float row_ms, float lambda_tok_per_ms, const double* accept_scale,
                                       const int* totals, int total_count, int* depths,
                                       const double* priority = nullptr, const float* const* margins = nullptr) {
  for (int s = 0; s < slots; ++s) depths[s] = 0;
  if (block <= 0 || slots <= 0 || total_count <= 0) return 0;
  const double threshold = static_cast<double>(lambda_tok_per_ms) * row_ms;
  std::vector<double> survival(static_cast<size_t>(slots) * block, 0.0);
  std::vector<int> width(static_cast<size_t>(slots), 0);
  for (int s = 0; s < slots; ++s) {
    width[static_cast<size_t>(s)] = std::min(block, std::max(0, avail[s]));
    double running = 1.0;
    for (int i = 0; i < width[static_cast<size_t>(s)]; ++i) {
      const float logit = margins && margins[s] ? dspark_greedy_logit(conf_logit[s][i], margins[s][i])
                                               : conf_logit[s][i];
      running *= (accept_scale != nullptr ? accept_scale[s] : 1.0) /
                 (1.0 + std::exp(-static_cast<double>(logit)));
      survival[static_cast<size_t>(s) * block + i] = running * (priority ? priority[s] : 1.);
    }
  }
  // The rows in the order the batch would take them: the highest survival
  // among the requests' next drafts, the lower request on a tie.
  const int most = totals[total_count - 1];
  std::vector<int> owner;
  std::vector<double> worth;
  std::vector<int> next(static_cast<size_t>(slots), 0);
  while (static_cast<int>(owner.size()) < most) {
    int best = -1;
    double best_s = 0.0;
    for (int s = 0; s < slots; ++s) {
      const int i = next[static_cast<size_t>(s)];
      if (i >= width[static_cast<size_t>(s)]) continue;
      const double v = survival[static_cast<size_t>(s) * block + i];
      if (best < 0 || v > best_s) {
        best = s;
        best_s = v;
      }
    }
    if (best < 0) break;
    owner.push_back(best);
    worth.push_back(best_s);
    ++next[static_cast<size_t>(best)];
  }
  const int have = static_cast<int>(owner.size());
  int wanted = 0;
  while (wanted < have && worth[static_cast<size_t>(wanted)] > threshold) ++wanted;
  int lo = 0, hi = -1;
  for (int t = 0; t < total_count; ++t) {
    if (totals[t] <= wanted) lo = totals[t];
    else if (hi < 0 && totals[t] <= have) hi = totals[t];
  }
  int total = lo;
  if (hi >= 0) {
    // What the rows between the wanted count and the next total lose
    // against what the rows between the total below and the wanted count gain.
    double lose = 0.0, gain = 0.0;
    for (int j = wanted; j < hi; ++j) lose += threshold - worth[static_cast<size_t>(j)];
    for (int j = lo; j < wanted; ++j) gain += worth[static_cast<size_t>(j)] - threshold;
    if (gain > lose) total = hi;
  }
  for (int j = 0; j < total; ++j) ++depths[owner[static_cast<size_t>(j)]];
  return total;
}

// The totals of verify rows a family of `requests` slots holds a graph for
// under the per-request depths: every count up to four rows, then wider
// steps to its slots' whole blocks or the decode rows left beside its pending
// tokens. Include multiples of the five- and seven-draft DSpark blocks in
// their respective schedules so fresh requests can verify whole blocks.
inline std::vector<int> verify_rows_totals(int requests, int depth, int max_rows) {
  static constexpr int kTotals[] = {0, 1, 2, 3, 4, 6, 7, 8, 10, 14, 21, 28, 35, 42, 49, 56};
  // Include every full three-draft batch (2, 3, 4, 6, 8 requests).
  // Small totals also cover a batch whose last few requests are draining.
  static constexpr int kThree[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24};
  static constexpr int kFive[] = {0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 35, 40};
  const int most = std::min(requests * depth, max_rows - requests);
  std::span<const int> totals = kTotals;
  if (depth == 5) totals = kFive;
  if (depth == 3 && requests <= 8) totals = kThree;
  return {totals.begin(), std::upper_bound(totals.begin(), totals.end(), most)};
}

// Bus IDs index executables, independent of which of the two end events
// a replay records. Reserve the same ranges at planning and capture.
struct VerifyGraphIds {
  int slots, families, depths, copies;

  int full(int index, int copy) const { return copies * index + copy; }
  int reduced(int index, int option, int copy) const {
    return copies * (slots + families + index * (depths - 1) + option) + copy;
  }
  int mixed(int family, int option, int copy) const {
    return copies * ((slots + families + family) * depths + option) + copy;
  }
  int packed_begin() const { return copies * (slots + 2 * families) * depths; }
};

// The graph variants a scheduled block drafter's engine records at warm-up,
// for the memory plan: one executable per parity, or a single shared
// executable with reuse_graphs, for each slot and each batch family at
// the full block, for each slot at every reduced depth option, and for each
// family at every reduced option or, by request, at every total of verify
// rows in their place. By request a batch replays the graph of its total
// whatever depths its requests take, a step that also prefills replays a
// graph of its own, and a request without a confidence takes its whole block
// within the totals, so no step is left for a family's graph of one reduced
// depth. The families are those of an engine whose slots' whole blocks fit
// its decode rows: 2, 3, 4, 6, 8 and 12 slots under the batch's width, and
// that width. `options`: the scheduled depth options, the full block among
// them (1: no schedule). A compact family can also map a single active
// request in any physical slot to its one-request graph.
// `shared_rows` (optional): how many of them are the per-request variants,
// a family's graph for one total of verify rows shared out by request. They
// hold less than the others (the memory plan sizes the two kinds apart).
inline int scheduled_graph_variants(int slots, int depth, int max_rows, int options, bool per_request,
                                    int* shared_rows = nullptr, bool reuse_graphs = false,
                                    bool singleton = false, int packed_depth = 0) {
  const int rows_per_request = 1 + depth;
  const int batch_slots = std::min(slots, max_rows / std::max(1, rows_per_request));
  std::vector<int> families;
  if (batch_slots >= 2) {
    if (singleton) families.push_back(1);
    for (const int k : {2, 3, 4, 6, 8, 12})
      if (k < batch_slots) families.push_back(k);
    families.push_back(batch_slots);
  }
  const int reduced = std::max(0, options - 1);
  const int copies = reuse_graphs ? 1 : 2;
  int variants = copies * (slots * (1 + reduced) + static_cast<int>(families.size()));
  int shared = 0;
  if (!packed_depth) packed_depth = depth;
  // Reserve the additional scalar replay that keeps the packed
  // chain width. Capture can omit it when bus IDs are scarce.
  if (per_request && packed_depth < depth && options > 1) variants += copies * slots;
  for (const int k : families) {
    if (per_request) shared += copies * static_cast<int>(verify_rows_totals(k, packed_depth, max_rows).size());
    else variants += copies * reduced;
  }
  if (shared_rows) *shared_rows = shared;
  return variants + shared;
}

// The variants the same warm-up records for steps that also prefill (the
// graph engine's mixed variants: the pick and draft tail of a verify that
// ran beside a prefill group): one or two per batch family at every depth
// option. They hold far less than a whole pass, so the memory plan sizes
// them apart.
inline int scheduled_mixed_graph_variants(int slots, int depth, int max_rows, int options, bool reuse_graphs = false,
                                          bool singleton = false) {
  const int rows_per_request = 1 + depth;
  const int batch_slots = std::min(slots, max_rows / std::max(1, rows_per_request));
  int families = batch_slots >= 2 ? 1 + int(singleton) : 0;
  for (const int k : {2, 3, 4, 6, 8, 12})
    if (batch_slots >= 2 && k < batch_slots) ++families;
  return (reuse_graphs ? 1 : 2) * families * std::max(1, options);
}

// The depth options a scheduled step chooses among, in the order the engine
// indexes them: [narrow] [refill] policy options.
//
// The policy's options are `options` depths spread evenly over [min_depth,
// depth], ascending, the last always the full block (one option is the full
// block alone). A policy depth rounds UP to the next of them, and each of
// them drafts the whole block.
//
// The narrow option (engine.mtp_schedule_max_live) verifies and drafts the
// minimum depth only, and every step past the live limit takes it. A slot
// leaves such a step holding min_depth drafts, so its next step may verify no
// more than those, and has to draft the whole block again before a deeper
// option can follow. The policy's own minimum-depth option does that when the
// policy has one. When it has none (a single option: the full block) the set
// carries the REFILL option: the minimum depth verified, the whole block
// drafted, taken only by a step whose slot holds fewer drafts than the
// policy's lowest option covers.
struct VerifyDepthOptions {
  std::vector<int> depths;  // the drafts each option verifies
  int first_block = 0;      // the first option that drafts the whole block (1 behind the narrow option)
  int first_policy = 0;     // the first option a policy depth rounds to (past the refill option)
  bool narrow() const { return first_block > 0; }
  bool refill() const { return first_policy > first_block; }
};

inline VerifyDepthOptions verify_depth_option_set(int depth, int min_depth, int options, bool narrow) {
  std::vector<int> policy;
  for (int i = 0; i < options; ++i) {
    const int d = options == 1
                      ? depth
                      : min_depth + static_cast<int>(std::lround(static_cast<double>(i) * (depth - min_depth) /
                                                                 static_cast<double>(options - 1)));
    if (policy.empty() || policy.back() != d) policy.push_back(d);
  }
  if (policy.empty() || policy.back() != depth) policy.push_back(depth);
  VerifyDepthOptions set;
  set.depths.reserve(policy.size() + 2);
  if (narrow) {
    set.depths.push_back(min_depth);
    set.first_block = 1;
    if (policy.front() > min_depth) set.depths.push_back(min_depth);  // the refill option
  }
  set.first_policy = static_cast<int>(set.depths.size());
  set.depths.insert(set.depths.end(), policy.begin(), policy.end());
  return set;
}

// The drafts option `option` of a `depth`-draft block leaves in the slot's
// feed for the next step: its own depth for the narrow option, the block for
// every other.
inline int verify_depth_option_drafts(const std::vector<int>& depths, int first_block, int option, int depth) {
  return option < first_block ? depths[static_cast<size_t>(option)] : depth;
}

// The option a step replays when the policy asks for `k` drafts and the slot
// holds `available` (what its last replay drafted): the policy's lowest
// option covering k, the full block when none does, and never an option
// deeper than the drafts available, in whose place the deepest block-drafting
// option within them stands. A draft row past the available ones is an older
// step's token and proposal, which no verify may test. The caller checks the
// result against `available`: it exceeds them only when no block-drafting
// option fits, which a set built by verify_depth_option_set never leaves.
inline int verify_depth_option(const std::vector<int>& depths, int first_block, int first_policy, int k,
                               int available) {
  const int count = static_cast<int>(depths.size());
  int option = count - 1;
  for (int i = first_policy; i < count; ++i)
    if (depths[static_cast<size_t>(i)] >= k) {
      option = i;
      break;
    }
  while (option > first_block && depths[static_cast<size_t>(option)] > available) --option;
  return option;
}

}  // namespace dgpp
