// Context-lookup drafting (engine/lookup_draft.hpp): the history scan, the
// MTP fusion rule, the copy trigger, and the GreedySpeculator hook — all on
// scripted host models, no device.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "engine/decode_outputs.hpp"
#include "engine/lookup_draft.hpp"
#include "engine/speculative.hpp"

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

// Deliberately independent of lookup_propose's reverse walk, early outs
// and candidate links. A later end wins a tie on a nonempty suffix.
dgpp::LookupDraft exhaustive(const std::vector<int64_t>& tokens, int depth, int nmin, int cap, int64_t end) {
  dgpp::LookupDraft out;
  const int64_t last = static_cast<int64_t>(tokens.size()) - 1;
  for (int64_t i = 0; i < last && (end < 0 || i <= end); ++i) {
    int len = 0;
    while (len < cap && len <= i && tokens[i - len] == tokens[last - len]) ++len;
    if (len > 0 && len >= out.match_len) {
      out.match_len = len;
      out.match_end = i;
    }
  }
  out.strong = out.match_len >= 8;
  if (out.match_len >= nmin)
    for (int64_t j = out.match_end + 1; j <= last && j <= out.match_end + depth; ++j)
      out.drafts.push_back(static_cast<int32_t>(tokens[j]));
  return out;
}

DGPP_TEST(lookup_index_matches_exhaustive_scan) {
  dgpp::LookupHistory hist;
  uint32_t seed = 0x5ab10007u;
  for (int round = 0; round < 4; ++round) {
    // Exercise a short history growing into the index, an already-long
    // prompt, hash collisions, exact ties, overlapping runs and slot reuse.
    std::vector<int64_t> tokens(round == 1 ? 4096 : 3, 17);
    hist.reset(tokens, 4);
    tokens.push_back(4);
    for (int i = 0; i < 1200; ++i) {
      seed = seed * 1664525u + 1013904223u;
      const int64_t t = round == 0 ? i % 5 : round == 1 ? 17 :
                        round == 2 ? 3 + 16384 * ((seed >> 16) % 8) : (seed >> 16) % 512;
      tokens.push_back(t);
      hist.append(t);
      const int depth = 1 + i % 7, nmin = 1 + i % 6, cap = 1 + i % 64;
      for (int64_t end : {int64_t{-1}, static_cast<int64_t>(i / 2), hist.size() - 2}) {
        const auto want = exhaustive(tokens, depth, nmin, cap, end);
        const auto got = hist.propose(depth, nmin, 8, end, cap);
        require(got.match_end == want.match_end && got.match_len == want.match_len &&
                    got.strong == want.strong && got.drafts == want.drafts, "indexed match differs from full scan");
      }
    }
    hist.clear();
    require(hist.size() == 0 && hist.propose(7, 1, 1).drafts.empty(), "closed slot has no history");
  }
}

// Prompt [10..19] then a repeat of [10..15] currently ending at 15.
DGPP_TEST(lookup_propose_verbatim_copy) {
  const std::vector<int64_t> h = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
                                  10, 11, 12, 13, 14, 15};
  const dgpp::LookupDraft lu = dgpp::lookup_propose(h.data(), 16, 4);
  require(lu.match_len == 6, "six-token suffix match");
  require(lu.match_end == 5, "earlier occurrence");
  require(!lu.strong, "six is below the strong threshold");
  require(lu.drafts == std::vector<int32_t>({16, 17, 18, 19}), "continuation follows the match");
}

DGPP_TEST(lookup_propose_no_match_is_empty) {
  const std::vector<int64_t> h = {1, 2, 3, 4, 5, 6, 7, 8};
  const dgpp::LookupDraft lu = dgpp::lookup_propose(h.data(), 8, 4);
  require(lu.drafts.empty() && lu.match_len == 0, "no proposal without a repeat");
}

DGPP_TEST(lookup_propose_short_match_rejected) {
  // Only a 2-token repeat at the end; nmin=6 rejects it (prose protection).
  const std::vector<int64_t> h = {1, 2, 3, 4, 5, 6, 5, 6};
  const dgpp::LookupDraft lu = dgpp::lookup_propose(h.data(), 8, 4);
  require(lu.drafts.empty(), "coincidental short match proposes nothing");
}

DGPP_TEST(lookup_propose_most_recent_wins_ties) {
  // Suffix [7,8] occurs ending at 1 and at 5; the most recent (5) proposes 9.
  const std::vector<int64_t> h = {7, 8, 1, 2, 7, 8, 9, 10, 7, 8};
  const dgpp::LookupDraft lu = dgpp::lookup_propose(h.data(), 10, 2, /*nmin=*/2);
  require(lu.match_end == 5, "most recent occurrence");
  require(lu.drafts == std::vector<int32_t>({9, 10}), "its continuation");
}

DGPP_TEST(lookup_propose_overlapping_period) {
  // Period-2 repeat: the suffix also ends inside itself; proposes the period.
  const std::vector<int64_t> h = {5, 6, 5, 6, 5, 6};
  const dgpp::LookupDraft lu = dgpp::lookup_propose(h.data(), 6, 2, /*nmin=*/2);
  require(!lu.drafts.empty(), "overlap proposes");
  require(lu.drafts[0] == 5, "from its own period");
}

DGPP_TEST(lookup_fuse_strong_takes_lookup) {
  const std::vector<int32_t> mtp = {1, 2, 3};
  dgpp::LookupDraft lu;
  lu.match_len = 9;
  lu.match_end = 3;
  lu.strong = true;
  lu.drafts = {7, 8, 9};
  const dgpp::LookupDraft f = dgpp::lookup_fuse(mtp, lu);
  require(f.drafts == std::vector<int32_t>({7, 8, 9}), "strong match stands alone");
}

DGPP_TEST(lookup_fuse_weak_needs_agreement) {
  const std::vector<int32_t> mtp = {7, 8, 1};
  dgpp::LookupDraft lu;
  lu.match_len = 6;
  lu.drafts = {7, 8, 9};
  const dgpp::LookupDraft agree = dgpp::lookup_fuse(mtp, lu);
  require(agree.drafts == std::vector<int32_t>({7, 8, 9}), "agreeing weak match taken");
  const std::vector<int32_t> other = {1, 2, 3};
  const dgpp::LookupDraft disagree = dgpp::lookup_fuse(other, lu);
  require(disagree.drafts == other, "disagreeing weak match keeps MTP");
}

DGPP_TEST(sampled_lookup_requires_an_independent_complete_block) {
  dgpp::LookupHistory history;
  history.reset({1, 2, 3, 4, 7, 8, 9, 1, 2, 3}, 4);
  require(history.sampled_block(3, 4).drafts == std::vector<int32_t>({7, 8, 9}),
          "strong history continuation");
  require(history.sampled_block(3, 5).drafts.empty(), "weak continuation cannot use neural agreement");
  history.reset({1, 2, 3, 4, 1, 2, 3}, 4);
  require(history.sampled_block(5, 4).drafts.empty(), "partial continuation cannot reuse the neural tail");
}

DGPP_TEST(lookup_trigger_needs_two_saturated_steps) {
  dgpp::LookupTrigger t;
  require(!t.update(3, 3), "one saturated step is not a copy");
  require(t.update(3, 3), "two in a row is");
  require(!t.update(3, 1), "a rejection resets");
  require(!t.update(3, 3), "streak restarts at one");
}

// Scripted copy target: the transcript repeats `pattern` forever. The MTP
// drafter always proposes `wrong`, so MTP-only acceptance is zero and any
// accepted draft comes from the lookup path. pos is the truth index of the
// pending token.
struct CopyModel {
  bool mtp_enabled() const { return true; }
  std::vector<int32_t> pattern = {5, 6, 7, 8};
  int32_t wrong = 1;
  int64_t pos = 0;
  int depth = 2;
  int committed_runs = 0, chain_runs = 0;

  int32_t truth(int64_t idx) const {
    const size_t p = static_cast<size_t>((pos + idx) % static_cast<int64_t>(pattern.size()));
    return pattern[p];
  }
  dgpp::DecodeOutputs session_draft(int, const std::vector<int64_t>&) {
    ++committed_runs;
    dgpp::DecodeOutputs o;
    o.lm_vocab_begin = 0;
    o.lm_vocab_count = 16;
    o.logits.assign(16, -1.0f);
    o.logits[static_cast<size_t>(wrong)] = 1.0f;
    return o;
  }
  bool session_draft_chain_fits(int, int) const { return true; }
  dgpp::DecodeOutputs session_draft_chain(int, int32_t, int, bool, bool) {
    ++chain_runs;
    return session_draft(0, {});
  }
  dgpp::DecodeOutputs session_verify(int, const std::vector<int64_t>& fed) {
    const int T = static_cast<int>(fed.size());
    dgpp::DecodeOutputs o;
    o.lm_vocab_begin = 0;
    o.lm_vocab_count = 16;
    o.logits.assign(static_cast<size_t>(T) * 16, -1.0f);
    // Row r predicts position pos+r+1: accept iff fed[r+1] is the truth.
    // Either way the winner is the truth (a reject ends the step on it).
    for (int r = 0; r < T; ++r) o.logits[static_cast<size_t>(r) * 16 + truth(r + 1)] = 1.0f;
    return o;
  }
  void session_rollback(int, int accepted) { pos += accepted; }
};

dgpp::SpecPickRows identity_pick() {
  return [](const std::vector<dgpp::sample::Candidate>& locals) {
    std::vector<int32_t> w;
    for (const auto& c : locals) w.push_back(c.id);
    return w;
  };
}

DGPP_TEST(lookup_fused_speculator_copies_exactly) {
  // History seeds the copy: two full periods before decoding starts.
  // Only the initial prompt should be read back from the caller.
  std::vector<int64_t> hist = {5, 6, 7, 8, 5, 6, 7, 8};
  CopyModel m;
  dgpp::GreedySpeculator<CopyModel> spec(m, 0, identity_pick(), /*depth=*/2);
  int history_reads = 0;
  spec.set_lookup([&]() { ++history_reads; return hist; }, /*nmin=*/2, /*nstrong=*/4);
  spec.start(5);
  std::vector<int32_t> out;
  for (int i = 0; i < 6; ++i) {
    for (int32_t t : spec.step()) {
      out.push_back(t);
      hist.push_back(t);
    }
  }
  require(history_reads == 1, "lookup reads the prompt once");
  // The copy target emits the period, and every step verifies both drafts.
  for (size_t i = 0; i < out.size(); ++i)
    require(out[i] == std::vector<int32_t>({5, 6, 7, 8})[i % 4], "lookup transcript follows the period");
  require(spec.accepted_drafts() == spec.steps() * 2, "every fused draft accepted");
  require(m.committed_runs == spec.steps() + 1 && m.chain_runs == 0,
          "strong full-depth matches advance MTP state but skip the tentative chain");
}

DGPP_TEST(lookup_off_mtp_only_rejects_on_copy_workload) {
  std::vector<int64_t> hist = {5, 6, 7, 8, 5, 6, 7, 8};
  CopyModel m;
  dgpp::GreedySpeculator<CopyModel> spec(m, 0, identity_pick(), /*depth=*/2);
  spec.start(5);
  int accepted = 0;
  for (int i = 0; i < 6; ++i) {
    const int before = spec.accepted_drafts();
    for (int32_t t : spec.step()) hist.push_back(t);
    accepted += spec.accepted_drafts() - before;
  }
  require(accepted == 0, "the wrong drafter never verifies on a copy workload");
  require(m.chain_runs == spec.steps() + 1, "without lookup every chain runs");
}

DGPP_TEST(lookup_propose_bounded_takes_only_occurrences_out_of_reach) {
  // 5 6 7 8 occurs at 0..3 and at 10..13, and the suffix is 5 6 7 8 again.
  const std::vector<int64_t> h = {5, 6, 7, 8, 1, 2, 3, 4, 9, 9, 5, 6, 7, 8, 30, 31, 32, 33, 5, 6, 7, 8};
  const int64_t n = static_cast<int64_t>(h.size());
  // Unbounded: the most recent occurrence, whose continuation is 30 31 32 33.
  const dgpp::LookupDraft recent = dgpp::lookup_propose(h.data(), n, 4, 4, 64, 4);
  require(recent.match_len == 4 && recent.match_end == 13 && recent.strong, "the most recent occurrence wins");
  require(recent.drafts == std::vector<int32_t>({30, 31, 32, 33}), "its continuation is proposed");
  // Bounded at index 9: only the first occurrence counts, whose continuation is 1 2 3 4.
  const dgpp::LookupDraft far = dgpp::lookup_propose(h.data(), n, 4, 4, 64, 4, /*last_end=*/9);
  require(far.match_len == 4 && far.match_end == 3 && far.strong, "an occurrence past the bound does not count");
  require(far.drafts == std::vector<int32_t>({1, 2, 3, 4}), "the far occurrence's continuation is proposed");
  // Bounded before any occurrence ends: nothing.
  const dgpp::LookupDraft none = dgpp::lookup_propose(h.data(), n, 4, 4, 64, 4, /*last_end=*/2);
  require(none.drafts.empty() && !none.strong, "no occurrence within the bound, no proposal");
}

}  // namespace
