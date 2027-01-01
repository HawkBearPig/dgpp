// The confidence-scheduled verify-depth policy (engine/verify_schedule.hpp): the Dinkelbach-optimal
// depth for aggregate decode throughput. Exactness is not at stake (every k
// commits the same greedy prefix); these pin the economics.
//
// The policy verifies draft i while its prefix-survival S_i exceeds the tokens
// that one row of verify time is worth elsewhere (lambda * row_ms), and stops
// at the first draft that falls below -- S_i is monotone, so kept drafts are a
// prefix. Larger lambda (time more valuable) => shallower; a larger fixed base
// lowers the reservation lambda => deeper (amortization).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "engine/row_batch.hpp"
#include "engine/verify_schedule.hpp"
#include "models/dsa_geometry.hpp"

namespace {
void require(bool c, const char* w) {
  if (!c) throw std::runtime_error(w);
}
float logit(double p) { return static_cast<float>(std::log(p / (1.0 - p))); }
}  // namespace

DGPP_TEST(verify_schedule_drawn_uses_only_previously_tested_prefixes) {
  // Laplace smoothing gives prefix survival .8, .5, .2. The scheduler
  // consumes conditional probabilities, so the last two must divide
  // out the prefix already tested.
  const auto a = dgpp::sampled_history_logits<3>({98, 78, 48}, {79, 39, 9});
  require(std::abs(a[0] - logit(.8)) < 1e-6 && std::abs(a[1] - logit(.5 / .8)) < 1e-6 &&
          std::abs(a[2] - logit(.2 / .5)) < 1e-6, "conditional acceptance from completed passes");
  require(dgpp::scheduled_verify_depth(a.data(), 3, 1.f, .3f) == 2, "drawn depth uses prefix survival");
  // A third proposal checked only on easy passes may have a higher
  // observed fraction. It cannot increase the chance of a full prefix.
  const auto b = dgpp::sampled_history_logits<3>({98, 78, 8}, {79, 7, 7});
  require(std::isfinite(b[2]) && dgpp::scheduled_verify_depth(b.data(), 3, 1.f, .11f) == 1,
          "selected deep rows cannot lift weak prefixes");
  const auto fresh = dgpp::sampled_history_logits<3>({}, {});
  for (float v : fresh) require(std::isfinite(v), "unobserved probabilities are finite");
}

DGPP_TEST(verify_schedule_wide_feeds_keep_the_three_draft_packed_grid) {
  constexpr int options[] = {0, 1, 2, 3, 4, 5, 6, 7};
  require(dgpp::verify_finish_limit(options, 7, 1) == 0, "a pending target needs no extra draft");
  require(dgpp::verify_finish_limit(options, 7, 3) == 2, "finish the remaining three tokens");
  require(dgpp::verify_finish_limit(options, 3, 9) == 3, "a fresh feed has three valid drafts");
  require(dgpp::verify_finish_limit(options, 7, 0) == 7, "unknown output budget");

  for (int depth : {5, 6, 7}) {
    for (bool reuse : {false, true}) {
      int shared = 0;
      const int count = dgpp::scheduled_graph_variants(8, depth, 8 * (1 + depth), depth + 1,
                                                        true, &shared, reuse, true, 3);
      int packed = 0;
      for (int k : {1, 2, 3, 4, 6, 8})
        packed += static_cast<int>(dgpp::verify_rows_totals(k, 3, 32).size());
      const int copies = reuse ? 1 : 2;
      require(shared == copies * packed, "size every packed three-draft executable");
      require(count - shared == copies * (8 * (depth + 2) + 6), "reserve one hold-width graph per scalar slot");
    }
  }
}

DGPP_TEST(verify_schedule_three_drafts_pack_uneven_requests_and_restore_the_full_block) {
  for (int k : {2, 3, 4, 6, 8}) {
    const auto totals = dgpp::verify_rows_totals(k, 3, 32);
    require(totals.front() == 0 && totals.back() == 3 * k, "fresh requests need three rows each");
    require(std::is_sorted(totals.begin(), totals.end()), "ascending graph sizes");
  }
  const auto totals = dgpp::verify_rows_totals(4, 3, 16);
  const float high[]{8.f, 8.f, 8.f}, low[]{-8.f, 8.f, 8.f}, mixed[]{8.f, -8.f, 8.f};
  const float* confidence[]{high, low, mixed, high};
  int avail[]{3, 3, 3, 2}, depths[4]{};
  auto pack = [&] {
    return dgpp::scheduled_verify_rows_batch(confidence, 4, 3, avail, 2.f, .1f, nullptr,
                                             totals.data(), static_cast<int>(totals.size()), depths);
  };
  require(pack() == 6 && depths[0] == 3 && depths[1] == 0 && depths[2] == 1 && depths[3] == 2,
          "a narrower previous scalar chain limits only its own request");
  avail[3] = 3;
  require(pack() == 7 && depths[3] == 3, "a fresh full chain restores the third row");
}

DGPP_TEST(verify_schedule_single_chain_uses_prefix_survival_and_available_rows) {
  const float hot[7]{8, 8, 8, 8, 8, 8, 8};
  const float wide[7]{3, 3, 3, 3, 3, 3, 3};
  const float tied[7]{};
  const float mixed[7]{8, 8, -12, 8, 8, 8, 8};
  require(dgpp::dspark_greedy_depth(hot, wide, 7) == 7, "strong chain");
  require(dgpp::dspark_greedy_depth(hot, wide, 2) == 2, "stay within the available chain");
  require(dgpp::dspark_greedy_depth(hot, wide, 0) == 0, "no proposals");
  require(dgpp::dspark_greedy_depth(mixed, wide, 7) == 2, "late confidence depends on prefix survival");
  require(dgpp::dspark_greedy_depth(tied, tied, 7) < dgpp::dspark_greedy_depth(tied, wide, 7),
          "a larger gap should increase the useful depth");
}

DGPP_TEST(verify_schedule_uses_each_greedy_slots_own_margin) {
  const float tied[] = {0.f, 0.f}, wide[] = {3.75f, 3.75f};
  const float* confs[] = {tied, tied, tied};
  const float* gaps[] = {tied, wide, nullptr};
  const int avail[] = {2, 2, 2}, totals[] = {0, 1, 2, 3, 4, 5, 6};
  int depths[3]{};
  const int rows = dgpp::scheduled_verify_rows_batch(confs, 3, 2, avail, 1.f, .4f, nullptr,
                                                      totals, 7, depths, nullptr, gaps);
  require(rows == 3 && depths[0] == 0 && depths[1] == 2 && depths[2] == 1,
          "the uncalibrated slot must retain its own raw confidence");
}

DGPP_TEST(verify_schedule_hot_stream_verifies_whole_block) {
  // Every position ~99% likely, lambda at the plain-decode reservation rate
  // (profiled curve: base ~20 ms, ~9 ms/row): the whole block clears.
  std::vector<float> c(5, logit(0.99));
  const float lam = dgpp::verify_reservation_lambda(20.0f, 9.0f);
  require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam) == 5,
          "hot draft verifies all five");
}

DGPP_TEST(verify_schedule_cold_stream_verifies_nothing) {
  // Drafts almost certain to be rejected: verify none, decode the target token.
  std::vector<float> c(5, logit(0.02));
  const float lam = dgpp::verify_reservation_lambda(20.0f, 9.0f);
  require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam) == 0,
          "a cold stream verifies zero drafts");
}

DGPP_TEST(verify_schedule_stops_at_the_survival_cliff) {
  // Likely, then a cliff: verify the surviving prefix only.
  const std::vector<float> c = {logit(0.9), logit(0.8), logit(0.1),
                                logit(0.9), logit(0.9)};
  const float lam = dgpp::verify_reservation_lambda(20.0f, 9.0f);
  // S = .9, .72, .072, ... threshold = lam*9 = 9/29 = .310. Prefix over .310 is
  // {.9,.72}; .072 falls below and stops even though a later logit is high.
  require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam) == 2,
          "stops at the first sub-threshold survival, ignoring later spikes");
}

DGPP_TEST(verify_schedule_accept_scale_shortens_a_sampled_slot) {
  // A sampled slot with argmax drafts accepts at a fraction of the head's
  // rate per position: the scaled survival falls under the threshold sooner
  // (never later), scale 1 is the greedy rule, and the batch rule takes a
  // scale per slot.
  std::vector<float> c(5, logit(0.8));
  const float lam = dgpp::verify_reservation_lambda(20.0f, 9.0f);  // threshold .310
  // S = .8, .64, .512, .410, .328: all five clear at scale 1.
  require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam) == 5, "the greedy rule clears the block");
  require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam, 1.0) == 5, "scale 1 is the greedy rule");
  // At 0.9: p = .72 -> S = .72, .518, .373, .269: three.
  require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam, 0.9) == 3, "a scaled slot stops sooner");
  for (double s = 0.5; s < 1.0; s += 0.1)
    require(dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam, s) <=
                dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lam, s + 0.1),
            "the depth is non-decreasing in the scale");
  const float* confs[2] = {c.data(), c.data()};
  const double ones[2] = {1.0, 1.0}, mixed[2] = {1.0, 0.9};
  require(dgpp::scheduled_verify_depth_batch(confs, 2, 5, 9.0f, lam, ones) ==
              dgpp::scheduled_verify_depth_batch(confs, 2, 5, 9.0f, lam),
          "unit scales are the unscaled batch rule");
  // Mean survival of (1.0, 0.9): (.8+.72)/2 .. -> .76, .579, .442, .340, .261: four.
  require(dgpp::scheduled_verify_depth_batch(confs, 2, 5, 9.0f, lam, mixed) == 4,
          "the batch rule averages the slots' scaled survivals");
}

DGPP_TEST(verify_schedule_larger_lambda_verifies_shallower) {
  // Monotone in lambda: the more valuable decode time is, the fewer drafts.
  std::vector<float> c(5, logit(0.85));
  const int a = dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, 0.02f);
  const int b = dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, 0.05f);
  const int d = dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, 0.09f);
  require(a >= b && b >= d, "depth is non-increasing in lambda");
  require(a == 5, "cheap time verifies the whole block");
  require(d < 5, "dear time verifies less than the whole block");
}

DGPP_TEST(verify_schedule_larger_base_verifies_deeper) {
  // Amortization via the reservation rate: a larger fixed base lowers lambda,
  // which lowers the threshold, which verifies deeper.
  std::vector<float> c(5, logit(0.6));
  const float lo_base = dgpp::verify_reservation_lambda(5.0f, 9.0f);
  const float hi_base = dgpp::verify_reservation_lambda(200.0f, 9.0f);
  const int shallow = dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, lo_base);
  const int deep = dgpp::scheduled_verify_depth(c.data(), 5, 9.0f, hi_base);
  require(deep >= shallow, "a larger fixed base never verifies shallower");
}

DGPP_TEST(verify_schedule_batch_takes_the_mean_survival) {
  // Two slots at threshold 0.3 (lambda 0.1/ms x 3 ms): alone, the hot slot
  // verifies 2 (S 0.9, 0.45 > 0.3; 0.09 stops) and the cold one 0; the
  // batch's mean survival (0.5, 0.25) keeps one position: the second
  // position's row would cost two rows of time for 0.5 expected tokens.
  const std::vector<float> hot = {logit(0.9), logit(0.5), logit(0.2)};
  const std::vector<float> cold = {logit(0.1), logit(0.5), logit(0.5)};
  const float* confs[2] = {hot.data(), cold.data()};
  require(dgpp::scheduled_verify_depth(hot.data(), 3, 3.0f, 0.1f) == 2, "the hot slot alone verifies 2");
  require(dgpp::scheduled_verify_depth(cold.data(), 3, 3.0f, 0.1f) == 0, "the cold slot alone verifies 0");
  require(dgpp::scheduled_verify_depth_batch(confs, 2, 3, 3.0f, 0.1f) == 1, "the batch verifies 1");
  // One slot: the batch rule is the scalar rule.
  require(dgpp::scheduled_verify_depth_batch(confs, 1, 3, 3.0f, 0.1f) == 2, "a batch of one is the scalar rule");
  // Two hot slots: the whole block of 2 as alone (the mean is each slot's S).
  const float* hots[2] = {hot.data(), hot.data()};
  require(dgpp::scheduled_verify_depth_batch(hots, 2, 3, 3.0f, 0.1f) == 2, "twin hot slots verify as one");
  require(dgpp::scheduled_verify_depth_batch(confs, 0, 3, 3.0f, 0.1f) == 0, "no slots: nothing");
}

DGPP_TEST(verify_schedule_adaptive_lambda_converges_to_the_modeled_throughput) {
  // Six slots at depth 4 (30 rows, base 28 + 30 x 8 = 268 ms) committing 19
  // tokens a step: the EWMA converges to 19 / 268 = 0.0709 from the
  // one-stream constant 0.045; one slot at 5 rows committing 3.3 lands at
  // 3.3 / 68 = 0.0485. The update is a fixed sequence of doubles on
  // replicated inputs (the ranks agree by construction).
  double lam = 0.045;
  for (int i = 0; i < 2000; ++i) lam = dgpp::verify_lambda_update(lam, 19, 30, 28.f, 8.f, 1.0 / 64.0);
  require(std::fabs(lam - 19.0 / 268.0) < 1e-6, "six slots: the modeled six-stream rate");
  double lam1 = 0.045;
  for (int i = 0; i < 2000; ++i) lam1 = dgpp::verify_lambda_update(lam1, (i % 10 < 3) ? 4 : 3, 5, 28.f, 8.f, 1.0 / 64.0);
  require(std::fabs(lam1 - 3.3 / 68.0) < 2e-3, "one slot: the modeled one-stream rate");
  require(dgpp::verify_lambda_update(0.05, 3, 0, 0.f, 0.f, 0.5) == 0.05, "a degenerate time leaves lambda alone");
  double a = 0.045, b = 0.045;
  for (int i = 0; i < 100; ++i) { a = dgpp::verify_lambda_update(a, 7, 12, 28.f, 8.f, 1.0 / 64.0); b = dgpp::verify_lambda_update(b, 7, 12, 28.f, 8.f, 1.0 / 64.0); }
  require(a == b, "the same inputs give the same doubles");
}

// ---- The option set and the option a step replays ----
// engine.mtp_schedule_options and engine.mtp_schedule_max_live decide the
// set; a step's option follows the policy's depth and the drafts its slot
// holds. These pin that a step never verifies a draft its slot's last replay
// did not write, on every set the engine can build.

namespace {
using dgpp::VerifyDepthOptions;

int option_of(const VerifyDepthOptions& s, int k, int available) {
  return dgpp::verify_depth_option(s.depths, s.first_block, s.first_policy, k, available);
}
int drafts_of(const VerifyDepthOptions& s, int option, int depth) {
  return dgpp::verify_depth_option_drafts(s.depths, s.first_block, option, depth);
}
// The policy's own choice: its lowest option covering k, the full block when
// none does.
int policy_choice(const VerifyDepthOptions& s, int k) {
  for (int i = s.first_policy; i < static_cast<int>(s.depths.size()); ++i)
    if (s.depths[static_cast<size_t>(i)] >= k) return i;
  return static_cast<int>(s.depths.size()) - 1;
}
std::string set_text(int depth, int min_depth, int options, bool narrow) {
  return "depth " + std::to_string(depth) + " min " + std::to_string(min_depth) + " options " +
         std::to_string(options) + (narrow ? " with the live limit" : "");
}
void require_at(bool c, const std::string& where, const char* w) {
  if (!c) throw std::runtime_error(where + ": " + w);
}
// Every set the engine builds: a block of 2 to 7 drafts, a minimum under it,
// one option up to every depth of the span, with and without the live limit.
template <class F>
void for_every_set(F&& f) {
  for (int depth = 2; depth <= 7; ++depth)
    for (int min_depth = 1; min_depth < depth; ++min_depth)
      for (int options = 1; options <= depth - min_depth + 1; ++options)
        for (const bool narrow : {false, true})
          f(depth, min_depth, options, narrow, dgpp::verify_depth_option_set(depth, min_depth, options, narrow));
}
uint64_t next_random(uint64_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 7;
  *s ^= *s << 17;
  return *s;
}
}  // namespace

DGPP_TEST(verify_schedule_options_spread_evenly_and_keep_the_full_block) {
  const auto depths = [](int depth, int min_depth, int options, bool narrow) {
    return dgpp::verify_depth_option_set(depth, min_depth, options, narrow).depths;
  };
  require(depths(4, 1, 3, false) == std::vector<int>{1, 3, 4}, "three options on a 4-draft block are 1, 3 and 4");
  require(depths(2, 1, 2, false) == std::vector<int>{1, 2}, "two options on a 2-draft block are both depths");
  require(depths(2, 1, 1, false) == std::vector<int>{2}, "one option is the full block");
  require(depths(7, 1, 4, false) == std::vector<int>{1, 3, 5, 7}, "four options on a 7-draft block");
  require(depths(5, 3, 2, false) == std::vector<int>{3, 5}, "the spread starts at the minimum depth");
  // The live limit puts the narrow option first. The policy's options follow
  // it, and a set whose policy has a minimum-depth option needs no other.
  const VerifyDepthOptions two = dgpp::verify_depth_option_set(2, 1, 2, true);
  require(two.depths == std::vector<int>{1, 1, 2} && two.first_block == 1 && two.first_policy == 1 && two.narrow() &&
              !two.refill(),
          "the narrow option stands before the policy's two");
  const VerifyDepthOptions four = dgpp::verify_depth_option_set(4, 1, 3, true);
  require(four.depths == std::vector<int>{1, 1, 3, 4} && four.first_policy == 1 && !four.refill(),
          "the narrow option stands before the policy's three");
  // A single option under the limit: the refill option between the two.
  const VerifyDepthOptions one = dgpp::verify_depth_option_set(2, 1, 1, true);
  require(one.depths == std::vector<int>{1, 1, 2} && one.first_block == 1 && one.first_policy == 2 && one.refill(),
          "a single option under the limit carries the refill option");
  const VerifyDepthOptions deep = dgpp::verify_depth_option_set(4, 2, 1, true);
  require(deep.depths == std::vector<int>{2, 2, 4} && deep.first_policy == 2 && deep.refill(),
          "the refill option verifies the minimum depth");
  const VerifyDepthOptions plain = dgpp::verify_depth_option_set(2, 1, 1, false);
  require(plain.first_block == 0 && plain.first_policy == 0 && !plain.narrow() && !plain.refill(),
          "no limit: the policy's options alone");
}

DGPP_TEST(verify_schedule_graph_variants_by_request_leave_out_one_depth_batches) {
  // Four slots of a seven-draft block in 32 decode rows: families of 2, 3
  // and 4 slots. One depth for a batch: two graphs for each slot and each
  // family at every option. By request a family holds the graphs of its
  // totals of verify rows (10, 11 and 12 of them) and none of one reduced depth.
  int shared = 0;
  require(dgpp::scheduled_graph_variants(4, 7, 32, 4, false, &shared) == 2 * (4 + 3) * 4 && shared == 0,
          "one depth for a batch: every slot and family at every option");
  require(dgpp::scheduled_graph_variants(4, 7, 32, 4, true, &shared) == 2 * 4 * 4 + 2 * 3 + 66 && shared == 66,
          "by request: the slots at every option, the families at the full block and at their totals");
  require(dgpp::scheduled_graph_variants(4, 7, 32, 6, true, &shared) == 2 * 4 * 6 + 2 * 3 + 66 && shared == 66,
          "two more options are two more graphs a slot and parity");
  require(dgpp::scheduled_mixed_graph_variants(4, 7, 32, 6) == 2 * 3 * 6, "a step that also prefills: every family at every option");
  require(dgpp::scheduled_graph_variants(4, 7, 32, 4, true, &shared, true) == 52 && shared == 33,
          "sharing executable graphs preserves every slot, depth and row total");
  require(dgpp::scheduled_mixed_graph_variants(4, 7, 32, 4, true) == 12,
          "sharing mixed graphs keeps every family and depth");
  require(dgpp::scheduled_graph_variants(8, 3, 32, 4, true, &shared, true, true) == 104 && shared == 66,
          "compact three-draft batches include the singleton's full and packed graphs");
  require(dgpp::scheduled_mixed_graph_variants(8, 3, 32, 4, true, true) == 24,
          "compact mixed batches include the singleton at each depth");
  require(dgpp::verify_rows_totals(6, 5, 36) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30},
          "six slots can verify any number of fresh five-draft blocks");
}

DGPP_TEST(verify_schedule_graph_ids_follow_executable_count) {
  // Eight request slots, six batch families and all five draft depths plus zero.
  for (int copies : {1, 2}) {
    const dgpp::VerifyGraphIds ids{8, 6, 6, copies};
    std::vector<int> used;
    for (int copy = 0; copy < copies; ++copy) {
      for (int index = 0; index < ids.slots + ids.families; ++index) {
        used.push_back(ids.full(index, copy));
        for (int d = 0; d < ids.depths - 1; ++d) used.push_back(ids.reduced(index, d, copy));
      }
      for (int f = 0; f < ids.families; ++f)
        for (int d = 0; d < ids.depths; ++d) used.push_back(ids.mixed(f, d, copy));
    }
    std::sort(used.begin(), used.end());
    require(static_cast<int>(used.size()) == ids.packed_begin(), "packed IDs follow the mixed IDs");
    for (int i = 0; i < ids.packed_begin(); ++i) require(used[i] == i, "unique contiguous bus IDs");
    // The compact mixed walk also creates a singleton family, which the
    // standard 2/3/4/6/8-slot memory estimate does not count.
    int packed = 0;
    for (int requests : {1, 2, 3, 4, 6, 8})
      packed += static_cast<int>(dgpp::verify_rows_totals(requests, 5, 48).size());
    require(ids.packed_begin() + copies * packed == 184 * copies, "eight slots fit 256 IDs with shared graphs");
  }
}

DGPP_TEST(verify_schedule_single_option_refills_the_block_after_a_narrow_step) {
  // Two drafts, a minimum of one, a single option and a live limit: two
  // requests share narrow steps that draft one token each. When one retires
  // the other holds one draft. Its first step alone verifies that one and
  // drafts the block, and the full depth follows.
  const int depth = 2;
  const VerifyDepthOptions s = dgpp::verify_depth_option_set(depth, 1, 1, true);
  for (int k = 0; k <= depth + 1; ++k)
    require(option_of(s, k, depth) == 2, "a slot holding the block verifies it whatever the policy asks");
  const int after_narrow = drafts_of(s, 0, depth);
  require(after_narrow == 1, "the narrow option drafts the minimum depth");
  for (int k = 0; k <= depth + 1; ++k) {
    const int first_alone = option_of(s, k, after_narrow);
    require(first_alone == 1 && s.depths[1] == 1, "the first step alone verifies the one draft it holds");
    require(drafts_of(s, first_alone, depth) == depth, "and drafts the whole block");
  }
  require(option_of(s, depth, drafts_of(s, 1, depth)) == 2, "the step after it verifies the full depth");
}

DGPP_TEST(verify_schedule_option_stays_within_the_drafts_a_slot_holds) {
  int sets = 0, choices = 0;
  for_every_set([&](int depth, int min_depth, int options, bool narrow, const VerifyDepthOptions& s) {
    const std::string where = set_text(depth, min_depth, options, narrow);
    const int count = static_cast<int>(s.depths.size());
    ++sets;
    // The set's shape.
    require_at(s.depths.back() == depth, where, "the last option is the full block");
    require_at(s.first_block == (narrow ? 1 : 0) && s.first_policy >= s.first_block && s.first_policy < count, where,
               "the narrow option, then the block-drafting ones");
    require_at(s.refill() == (narrow && options == 1), where,
               "the refill option stands exactly beside a single option under the limit");
    require_at(s.first_policy - s.first_block <= 1, where, "at most one refill option");
    if (narrow)
      require_at(s.depths[0] == min_depth && s.depths[static_cast<size_t>(s.first_block)] == min_depth, where,
                 "a block-drafting option at the narrow option's depth");
    for (int i = s.first_policy; i < count; ++i) {
      require_at(s.depths[static_cast<size_t>(i)] >= min_depth && s.depths[static_cast<size_t>(i)] <= depth, where,
                 "a policy option outside [min_depth, depth]");
      if (i > s.first_policy)
        require_at(s.depths[static_cast<size_t>(i)] > s.depths[static_cast<size_t>(i - 1)], where,
                   "the policy's options ascend");
    }
    require_at(count - s.first_policy <= options, where, "more policy options than asked for");
    if (options > 1)
      require_at(s.depths[static_cast<size_t>(s.first_policy)] == min_depth, where,
                 "two or more options start at the minimum depth");
    // Every choice. A slot holds the block, or what a narrow step drafted
    // (the minimum depth). The depths between are checked under the limit
    // too: the rule holds for any count the minimum-depth options cover.
    for (int available = narrow ? min_depth : depth; available <= depth; ++available)
      for (int k = -1; k <= depth + 2; ++k) {
        ++choices;
        const int option = option_of(s, k, available);
        require_at(option >= s.first_block && option < count, where, "a policy depth took the narrow option");
        require_at(s.depths[static_cast<size_t>(option)] <= available, where,
                   "a step verifies more drafts than its slot holds");
        const int policy = policy_choice(s, k);
        if (s.depths[static_cast<size_t>(policy)] <= available) {
          require_at(option == policy, where, "the policy's own option fits the drafts available and was not taken");
        } else {
          require_at(option < policy, where, "an option the drafts available do not cover");
          require_at(s.depths[static_cast<size_t>(option + 1)] > available, where,
                     "a deeper block-drafting option fits the drafts available");
        }
        require_at(drafts_of(s, option, depth) == depth, where, "a step under the limit drafts the whole block");
        // A set whose policy has an option at the minimum depth, and any set
        // without the limit, rounds up exactly as it did before the drafts
        // available bounded the chosen option. Only the states a slot
        // reaches are compared.
        if (!s.refill() && (available == depth || available == min_depth)) {
          const int clamped = std::min(std::max(k, min_depth), depth);
          require_at(option == policy_choice(s, std::min(clamped, available)), where,
                     "a set with a minimum-depth policy option chooses differently");
        }
      }
  });
  require(sets == 2 * (2 + 5 + 9 + 14 + 20 + 27), "every option set was built");
  require(choices > 2000, "every choice was checked");
}

DGPP_TEST(verify_schedule_option_walk_returns_to_the_policy_after_a_narrow_step) {
  // Random runs of steps over every set: a step past the live limit takes
  // the narrow option, any other the option the rule gives for a random
  // policy depth. No step verifies past what the step before it drafted, a
  // slot is back on the policy's own options one step after it leaves the
  // limit, and the refill option is taken only by that one step.
  const char* env = std::getenv("DGPP_TEST_SCHEDULE_WALK_RUNS");
  const int runs = env != nullptr ? std::max(1, std::atoi(env)) : 64;
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  uint64_t steps = 0, narrow_steps = 0, refill_steps = 0;
  for_every_set([&](int depth, int min_depth, int options, bool narrow, const VerifyDepthOptions& s) {
    const std::string where = set_text(depth, min_depth, options, narrow);
    for (int run = 0; run < runs; ++run) {
      int available = depth;  // a request opens holding the block
      bool last_narrow = false;
      for (int step = 0; step < 48; ++step) {
        const bool gated = narrow && next_random(&rng) % 3 == 0;
        const int k = static_cast<int>(next_random(&rng) % static_cast<uint64_t>(depth + 2));
        const int option = gated ? 0 : option_of(s, std::min(k, available), available);
        ++steps;
        require_at(s.depths[static_cast<size_t>(option)] <= available, where,
                   "a step verifies more drafts than the step before it drafted");
        if (gated) {
          ++narrow_steps;
        } else {
          require_at(option >= s.first_block, where, "a step under the limit took the narrow option");
          const bool refill = s.refill() && option == s.first_block;
          if (refill) ++refill_steps;
          require_at(refill == (s.refill() && last_narrow), where,
                     "the refill option belongs to the step after a narrow one, and to no other");
          if (!last_narrow)
            require_at(option == policy_choice(s, k), where, "a slot holding the block takes the policy's own option");
        }
        available = drafts_of(s, option, depth);
        require_at(available == (gated ? min_depth : depth), where, "the drafts a step leaves");
        last_narrow = gated;
      }
    }
  });
  require(steps > 0 && narrow_steps > 0 && refill_steps > 0, "the walk reached the narrow and the refill options");
}

// The batch's rows by request: a confident request takes its whole block
// while an unsure neighbour takes none, where the one-depth rule gives both
// the mean's depth.
DGPP_TEST(verify_schedule_rows_by_request_follow_each_request) {
  const std::vector<float> hot(7, logit(0.97)), cold(7, logit(0.20));
  const float* conf[] = {cold.data(), hot.data(), cold.data()};
  const int avail[] = {7, 7, 7};
  const std::vector<int> totals{0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20};
  int depths[3] = {-1, -1, -1};
  // lambda * row = 0.045 * 9 = 0.405: the hot request's seventh draft survives at 0.81.
  const int total = dgpp::scheduled_verify_rows_batch(conf, 3, 7, avail, 9.0f, 0.045f, nullptr, totals.data(),
                                                      static_cast<int>(totals.size()), depths);
  // Seven rows are wanted and the family holds 6 and 8: the eighth row (a
  // cold request's first, 0.20) loses 0.205 where the seventh gains 0.403.
  require(total == 8, "the batch takes the total above when its last wanted row gains more than the filler loses");
  require(depths[1] == 7 && depths[0] + depths[2] == 1 && depths[0] == 1,
          "the confident request holds its block and the spare row goes to the lower request on a tie");
  require(dgpp::scheduled_verify_depth_batch(conf, 3, 7, 9.0f, 0.045f) == 1,
          "the one-depth rule verifies one draft of each (mean 0.457) and no more");
}

DGPP_TEST(verify_schedule_resumes_single_rate_only_on_a_new_request) {
  dgpp::VerifyBurstRate burst;
  dgpp::VerifyProgress request{255};
  double rate = 0.025;
  burst.scalar(request, rate);
  require(rate == 0.025, "an initial scalar step uses the configured rate");
  burst.batch(rate);
  rate = 0.067;
  burst.batch(rate);
  request.record(3);
  burst.scalar(request, rate);
  require(rate == 0.067, "the last live request keeps its burst history");
  burst.batch(rate);
  burst.scalar(dgpp::VerifyProgress{255}, rate);
  require(rate == 0.025, "the first new request resumes the pre-burst rate");
  rate = 0.032;
  burst.scalar(dgpp::VerifyProgress{255}, rate);
  require(rate == 0.032, "the saved estimate is consumed once");
  burst.batch(rate);
  rate = 0.072;
  burst.scalar(dgpp::VerifyProgress{255}, rate);
  require(rate == 0.032, "the next burst saves the updated rate");
}

DGPP_TEST(verify_schedule_pair_can_verify_a_profitable_block_despite_unequal_progress) {
  dgpp::VerifyProgress progress[] = {{24}, {96}, {24}};
  int requests[] = {1, 0};
  int available[] = {7, 7};
  auto weights = dgpp::verify_row_priorities(progress, requests, available);
  require(weights.size() == 2 && weights[1] < .5, "the ordinary policy discounts the shorter request");
  require(dgpp::verify_row_priorities(progress, requests, available, 7, weights[1] - .01) == weights,
          "keep the weights when both slots can buy a row");
  require(dgpp::verify_row_priorities(progress, requests, available, 7, weights[1]).empty(),
          "a tie cannot buy a row, so use raw confidence");
  const float hot[7]{12, 12, 12, 12, 12, 12, 12}, cold[7]{-12};
  const float* conf[] = {cold, hot};
  const int totals[] = {0, 7, 14};
  int depths[2]{};
  const auto choose = [&](const double* priority) {
    return dgpp::scheduled_verify_rows_batch(conf, 2, 7, available, 1.f, .5f, nullptr, totals, 3, depths, priority);
  };
  require(choose(weights.data()) == 0, "the discounted slot would lose every draft");
  weights = dgpp::verify_row_priorities(progress, requests, available, 7, .5);
  require(choose(weights.empty() ? nullptr : weights.data()) == 7 && depths[1] == 7,
          "the confident slot can take its full block");
  int three[] = {0, 1, 2}, rows[] = {7, 7, 7};
  require(dgpp::verify_row_priorities(progress, three, rows, 7, .6).size() == 3,
          "a wider batch retains progress balancing");
  progress[0].remaining = 7;
  require(dgpp::verify_row_priorities(progress, requests, available, 7, .5).size() == 2 && available[1] == 6,
          "a partial last block retains both progress balancing and the output cap");
}

DGPP_TEST(verify_schedule_progress_tracks_physical_slots_and_limits) {
  dgpp::VerifyProgress progress[] = {{10}, {}, {10}};
  int requests[] = {2, 0};
  int available[] = {7, 7};
  auto weights = [&] { return dgpp::verify_row_priorities(progress, requests, available); };
  require(weights() == std::vector<double>({1., 1.}), "equal budgets start with equal priority");
  progress[0].record(4);
  progress[2].record(1);
  auto values = weights();
  require(values[0] > values[1] && available[0] == 7 && available[1] == 5,
          "slow request gets priority and the fast request retains a final pick");
  progress[0] = {1000000};
  progress[2] = {1};
  values = weights();
  require(values[1] <= 10 * values[0] && std::abs(values[0] + values[1] - 2.) < 1e-10 && available[0] == 0,
          "different limits bound the priority ratio and keep the mean at one");
  available[0] = 7;
  progress[0] = {};
  require(weights().empty() && available[0] == 7, "unknown budget leaves the entire batch alone");
}

DGPP_TEST(verify_schedule_rolling_admission_keeps_caps_without_burst_priorities) {
  dgpp::VerifyProgress progress[] = {{10}, {}, {10}};
  int requests[] = {2, 0};
  int available[] = {7, 7};
  auto weights = [&] { return dgpp::verify_row_priorities(progress, requests, available, 0, 0., true); };
  progress[0].record(4);
  progress[2].record(1);
  auto together = weights();
  require(together.size() == 2 && together[0] > together[1], "same burst keeps progress weighting");
  progress[0].record(3);
  progress[2] = {10};
  require(weights().empty() && available[0] == 7 && available[1] == 2,
          "a replacement slot does not displace the older request, whose output cap still applies");
  require(dgpp::verify_row_priorities(progress, requests, available).size() == 2,
          "the default policy still balances mixed arrivals");
}

DGPP_TEST(verify_schedule_weighted_rows_match_exhaustive_prefix_search) {
  // The graph grid can leave holes between attainable totals. Compare
  // with every legal split of each total, including very short budgets.
  uint64_t rng = 0x31bbd46a1120ULL;
  const auto draw = [&](int n) { return static_cast<int>(next_random(&rng) % n); };
  for (int iter = 0; iter < 2048; ++iter) {
    constexpr int slots = 3;
    const int block = 2 + draw(6);
    auto totals = dgpp::verify_rows_totals(slots, block, slots + draw(slots * block + 1));
    const float cost = static_cast<float>(draw(100)) / 100.f;
    dgpp::VerifyProgress progress[5]{};
    const int requests[slots] = {4, 0, 2};
    int available[slots], depths[slots];
    float scores[slots][7];
    const float* conf[slots];
    for (int s = 0; s < slots; ++s) {
      auto& p = progress[requests[s]];
      p.record(1 + draw(block));
      p.remaining = 1 + draw(2 * block);
      available[s] = draw(block + 1);
      for (int i = 0; i < block; ++i) scores[s][i] = logit(0.01 * (1 + draw(99)));
      conf[s] = scores[s];
    }
    auto weights = dgpp::verify_row_priorities(progress, requests, available);
    const int rows = dgpp::scheduled_verify_rows_batch(conf, slots, block, available, 1.f, cost, nullptr,
                                                       totals.data(), static_cast<int>(totals.size()), depths,
                                                       weights.data());
    const auto legal = [&](int n) { return std::binary_search(totals.begin(), totals.end(), n); };
    require(legal(rows) && rows == depths[0] + depths[1] + depths[2], "missing graph for chosen depths");
    double gain[slots][8]{};
    double actual = 0.;
    for (int s = 0; s < slots; ++s) {
      require(depths[s] >= 0 && depths[s] <= available[s] && depths[s] < progress[requests[s]].remaining,
              "too many drafts requested");
      double survival = 1.;
      for (int i = 0; i < available[s]; ++i) {
        survival /= 1. + std::exp(-static_cast<double>(scores[s][i]));
        gain[s][i + 1] = gain[s][i] + weights[s] * survival - cost;
      }
      actual += gain[s][depths[s]];
    }
    for (int a = 0; a <= available[0]; ++a)
      for (int b = 0; b <= available[1]; ++b)
        for (int c = 0; c <= available[2]; ++c)
          if (legal(a + b + c))
            require(actual + 1.e-10 >= gain[0][a] + gain[1][b] + gain[2][c], "better legal prefix split");
  }
}

DGPP_TEST(verify_schedule_priority_applies_once_to_the_whole_prefix) {
  const std::vector<float> logits(3, logit(0.5));
  const float* conf[] = {logits.data(), logits.data()};
  const int totals[] = {0, 1, 2, 3, 4, 5, 6};
  const double priority[] = {0.5, 1.5};
  int avail[] = {3, 3}, depths[2]{};
  auto choose = [&] {
    return dgpp::scheduled_verify_rows_batch(conf, 2, 3, avail, 1.f, 0.3f, nullptr, totals, 7, depths, priority);
  };
  require(choose() == 2 && depths[0] == 0 && depths[1] == 2,
          "weighted survival should be 0.75, 0.375, 0.1875 for the second request");
  avail[1] = 1;
  require(choose() == 1 && depths[0] == 0 && depths[1] == 1, "a higher priority still respects the row limit");
  avail[1] = 0;
  require(choose() == 0, "a request finishing on its pending token needs no more drafts");
}

DGPP_TEST(verify_schedule_rows_by_request_respect_totals_and_drafts) {
  const std::vector<float> hot(7, logit(0.97)), warm(7, logit(0.75));
  const float* conf[] = {hot.data(), warm.data()};
  const std::vector<int> totals{0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14};
  int depths[2];
  // A request that holds two drafts verifies no more than two.
  const int held[] = {2, 7};
  int total = dgpp::scheduled_verify_rows_batch(conf, 2, 7, held, 9.0f, 0.045f, nullptr, totals.data(),
                                                static_cast<int>(totals.size()), depths);
  require(depths[0] == 2, "a request verifies no more drafts than it holds");
  // 0.75^3 = 0.42 > 0.405 > 0.75^4: the warm request wants three.
  require(depths[1] == 3 && total == 5, "the warm request stops where its survival crosses the row's worth");
  // Nothing worth a row: no rows.
  const std::vector<float> cold(7, logit(0.10));
  const float* none[] = {cold.data(), cold.data()};
  const int all[] = {7, 7};
  total = dgpp::scheduled_verify_rows_batch(none, 2, 7, all, 9.0f, 0.045f, nullptr, totals.data(),
                                            static_cast<int>(totals.size()), depths);
  require(total == 0 && depths[0] == 0 && depths[1] == 0, "a batch with no row worth its time verifies none");
  // The result is always one of the totals and never past the drafts held.
  for (int a = 0; a <= 7; ++a)
    for (int b = 0; b <= 7; ++b) {
      const int av[] = {a, b};
      const int t = dgpp::scheduled_verify_rows_batch(conf, 2, 7, av, 9.0f, 0.01f, nullptr, totals.data(),
                                                      static_cast<int>(totals.size()), depths);
      require(std::find(totals.begin(), totals.end(), t) != totals.end() && t == depths[0] + depths[1] &&
                  depths[0] <= a && depths[1] <= b,
              "the rows sum to one of the totals within the drafts held");
    }
}

// Between the recorded depths the engine may take the one of the largest
// expected gain. With options 0, 2, 5, 7 and a threshold of 0.3:
DGPP_TEST(verify_schedule_best_option_weighs_the_two_recorded_depths_around_the_wanted_one) {
  const std::vector<int> depths = {0, 2, 5, 7};
  const float row_ms = 10.0f, lam = 0.03f;  // threshold 0.3
  const auto best = [&](const std::vector<float>& c, int available = 7) {
    const float* p = c.data();
    return dgpp::scheduled_verify_best_option(&p, 1, 7, row_ms, lam, nullptr, depths, 0, available);
  };
  // Survivals 0.9, 0.81, 0.73, 0.07, ...: three drafts are wanted. Depth 2
  // gains 1.11, depth 5 gains 1.61 - 2 x 0.3 - ... = 1.03: the shallower wins.
  const std::vector<float> three = {logit(0.9), logit(0.9), logit(0.9), logit(0.1), logit(0.1), logit(0.1), logit(0.1)};
  require(dgpp::scheduled_verify_depth(three.data(), 7, row_ms, lam) == 3, "the rule wants three drafts");
  require(dgpp::verify_depth_option(depths, 0, 0, 3, 7) == 2, "the covering option is five drafts");
  require(best(three) == 1, "two drafts gain more than five when the fourth and fifth do not pay");
  // Survivals 0.95, 0.90, 0.86, 0.81, 0.24, ...: four are wanted and the
  // fifth nearly pays: five drafts gain more than two.
  const std::vector<float> four = {logit(0.95), logit(0.95), logit(0.95), logit(0.95), logit(0.3), logit(0.3), logit(0.3)};
  require(dgpp::scheduled_verify_depth(four.data(), 7, row_ms, lam) == 4, "the rule wants four drafts");
  require(best(four) == 2, "five drafts gain more than two when the third and fourth pay well");
  // Nothing pays: no drafts. Everything pays: the whole block.
  require(best(std::vector<float>(7, logit(0.05))) == 0, "no draft worth its row: verify none");
  require(best(std::vector<float>(7, logit(0.99))) == 3, "every draft pays: the whole block");
  // A slot holding five drafts cannot take the seven-draft option.
  require(best(std::vector<float>(7, logit(0.99)), 5) == 2, "no option deeper than the drafts available");
  // Two slots: the batch's one depth on the mean survival.
  const std::vector<float> sure(7, logit(0.99)), poor(7, logit(0.05));
  const float* two[2] = {sure.data(), poor.data()};
  require(dgpp::scheduled_verify_best_option(two, 2, 7, row_ms, lam, nullptr, depths, 0, 7) == 3,
          "a mean survival near one half still pays at a threshold of 0.3");
  const float lam_high = 0.06f;  // threshold 0.6
  require(dgpp::scheduled_verify_best_option(two, 2, 7, row_ms, lam_high, nullptr, depths, 0, 7) == 0,
          "and does not at 0.6");
}

DGPP_TEST(verify_schedule_degenerate_block) {
  const float lam = dgpp::verify_reservation_lambda(20.0f, 9.0f);
  require(dgpp::scheduled_verify_depth(nullptr, 0, 9.0f, lam) == 0,
          "empty block verifies nothing");
  std::vector<float> c(1, logit(0.99));
  require(dgpp::scheduled_verify_depth(c.data(), 1, 9.0f, lam) == 1,
          "a single confident draft is worth verifying");
}

DGPP_TEST(verify_schedule_sparse_finish_keeps_the_first_graph_that_can_finish) {
  const std::vector<int> depths{0, 2, 5, 7};
  const int expected[] = {7, 0, 2, 2, 5, 5, 5, 7, 7, 7};
  std::array<float, 7> logits;
  logits.fill(30.f);
  const float* conf = logits.data();
  for (int left = 0; left <= 9; ++left) {
    const int cap = dgpp::verify_finish_limit(depths, 7, left);
    const int best = dgpp::scheduled_verify_best_option(&conf, 1, 7, 9.5f, .02f, nullptr, depths, 0, cap);
    require(best >= 0 && depths[best] == expected[left], "wrong finish graph for sparse depths");
  }
  require(dgpp::verify_finish_limit(depths, 4, 4) == 4, "never authorize an unavailable draft");
  logits.fill(-30.f);
  const int cap = dgpp::verify_finish_limit(depths, 7, 5);
  require(dgpp::scheduled_verify_best_option(&conf, 1, 7, 9.5f, .02f, nullptr, depths, 0, cap) == 0,
          "a weak prefix may still choose a cheaper graph");
}

DGPP_TEST(verify_schedule_solo_budget_and_batch_handoff) {
  const dgpp::SoloVerifyCalibration cal{2048, .85, -.30, .35, .125};
  const std::vector<int> depths{1, 3, 5, 7};
  std::array<float, 7> logits, scratch;
  logits.fill(30.f);
  dgpp::SoloVerifyRate local{9, cal.initial_row_price / 14.};
  const auto choose = [&](int64_t pos, int avail = 7) {
    return local.option(cal, pos, logits.data(), avail, 14.f, 1.f / 81.f, depths, scratch);
  };
  require(choose(2032) == 3 && choose(2033) == -1, "keep the entire replay inside the calibrated prefix");
  require(choose(10, 5) == -1, "incomplete block must fall back");
  for (int left = 9; left >= 1; --left) {
    require(choose(10) == std::min(3, (left - 1) / 2), "smallest graph that can finish");
    local.record(true, 1, 2, 67.f, 14.f, cal.alpha);
  }
  require(choose(10) == -1, "no output budget");
  local = {80, cal.initial_row_price / 14.};
  const double initial = local.rate;
  local.record(true, 4, 6, 67.f, 14.f, cal.alpha);
  require(std::abs(local.rate - (initial * .875 + .125 * 4. / 151.)) < 1e-12, "local modeled rate");
  local.record(false, 2, 6, 67.f, 14.f, cal.alpha);
  local.record(true, 3, 4, 67.f, 14.f, cal.alpha);
  require(choose(20) == -1, "a batch draining to one slot must stay on the batch schedule");
}

DGPP_TEST(verify_schedule_solo_matches_direct_utility) {
  const dgpp::SoloVerifyCalibration cal{2048, .85, -.30, .35, .125};
  const std::vector<int> depths{1, 3, 5, 7};
  std::array<float, 7> logits, scratch;
  for (int trial = 0; trial < 400; ++trial) {
    for (int j = 0; j < 7; ++j) logits[j] = ((trial * (j + 7) + 13 * j) % 79 - 16) / 8.f;
    const auto original = logits;
    const dgpp::SoloVerifyRate local{1 + trial % 17, (trial % 20) / 400.};
    const double rate = std::max(local.rate, 1. / 81.);
    double best = -1e9;
    int expected = -1;
    for (int option = 0; option < 4; ++option) {
      const int d = depths[option];
      double survival = 1., gain = 1. - rate * (67. + (1 + d) * 14.);
      for (int j = 0; j < d; ++j) {
        survival /= 1. + std::exp(.30 - .85 * logits[j]);
        gain += survival;
      }
      if (gain > best) {
        best = gain;
        expected = option;
      }
      if (d + 1 >= local.remaining) break;
    }
    require(local.option(cal, 100, logits.data(), 7, 14.f, 1.f / 81.f, depths, scratch) == expected,
            "calibrated schedule differs from expected committed tokens minus time cost");
    require(original == logits, "never overwrite the published scores");
  }
}

DGPP_TEST(verify_schedule_extended_context_includes_output_budget_and_lookahead) {
  const dgpp::SoloVerifyCalibration cal{16384, .85, -.30, .35, .125};
  const std::vector<int> depths{1, 3, 5, 7};
  std::array<float, 7> logits, scratch;
  logits.fill(30.f);
  // The first prediction consumed one of the template's default 8192 tokens.
  dgpp::SoloVerifyRate local{8191, cal.initial_row_price / 14.};
  const auto choose = [&](int64_t pos) {
    return local.option(cal, pos, logits.data(), 7, 14.f, 1.f / 81.f, depths, scratch);
  };
  require(choose(8186) == 3 && choose(8187) == -1, "include the entire final graph");
  local.record(true, 6, 8, 67.f, 14.f, cal.alpha);
  require(choose(8192) == 3 && choose(8193) == -1, "committed rows replace remaining budget");
  local.record(false, 1, 2, 67.f, 14.f, cal.alpha);
  require(choose(8193) == -1 && choose(4096) == -1, "draining a batch cannot reenable the solo path");
}

DGPP_TEST(verify_schedule_replay_preserves_the_cached_prefill_tile) {
  dgpp::PrefillTail first;
  first.record(4096, 23);
  require(first.at(4117).rows == 0 && first.at(4119).rows == 0, "only the original last token can replay");
  auto repeat = first.at(4118);
  repeat.record(4118, 1);
  require(repeat.at(4118).rows == 23, "repeated hits keep the original projection shape");
  repeat.record(4118, 5);
  require(repeat.at(4122).rows == 5 && first.rows == 23, "a new suffix owns its span");
  for (const int width : {1, 2, 15, 16, 23, 127, 128, 129, 143, 144, 1024}) {
    for (const int start : {1024, 1999, 2047, 2048, 4096}) {
      for (const int dense_last : {-1, 2047}) {
        int tile = 0;
        for (int i = 0; i < width; ++i) {
          if (tile == 128 || start + i == dense_last + 1) tile = 0;
          ++tile;
        }
        const int actual = dgpp::dsa_replay_tile_rows(start + width - 1, width, dense_last, 128);
        require(actual == (width == 1 ? 0 : tile), "projection choice must follow the original attention tile");
      }
    }
  }
}
