// Private TP4 diagnostic. Alternate ordinary greedy verification and
// a one-row target graph. Both execute all three draft corrections.
#include "spec_positions.hpp"
#include "continuation.hpp"
#include "common/cuda_check.hpp"
#include "kernels/device_copy.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace dgpp::hy41::positions {
namespace {
using Clock = std::chrono::steady_clock;
struct Pending {
  int rank, request = -1, pass, remaining, selected, applied;
  std::array<int32_t, 3> ids;
  std::array<float, 3> confidence, gaps;
  Clock::time_point start;
  bool active = false, packed = false;
};
thread_local Pending s;
thread_local std::vector<int32_t> history;
bool compare_continuation() {
  static const bool enabled = [] {
    const char* value = std::getenv("DGPP_HY41_COMPARE_CONTINUATION");
    if (value && std::strcmp(value, "1"))
      throw std::invalid_argument("set DGPP_HY41_COMPARE_CONTINUATION to 1 or leave unset");
    return value != nullptr;
  }();
  return enabled;
}
}  // namespace

ReplayTokens::~ReplayTokens() {
  if (staged_) cudaFreeHost(staged_);
}

void ReplayTokens::init(int64_t vocab) {
  const char* replay = std::getenv("DGPP_HY41_REPLAY");
  const char* packed = std::getenv("DGPP_HY41_REPLAY_PASSES");
  if (!replay && !packed) return;
  if (compare_continuation() || (replay && packed))
    throw std::invalid_argument("conflicting position experiments");
  packed_ = packed != nullptr;
  std::istringstream programs(packed ? packed : replay);
  std::string program;
  while (std::getline(programs, program, ';')) {
    std::istringstream ids(program);
    const auto token = [&]() -> int32_t {
      int64_t id;
      if (!(ids >> id) || id < 0 || id >= vocab)
        throw std::invalid_argument("invalid replay token");
      return int32_t(id);
    };
    auto& passes = programs_.emplace_back();
    int32_t anchor = token();
    while (ids >> std::ws && !ids.eof()) {
      Pass p{{anchor}, 1, 0, 1, 0};
      if (packed_) {
        if (!(ids >> p.rows >> p.accepted) || p.rows < 1 || p.rows > 4 ||
            p.accepted < 1 || p.accepted > p.rows)
          throw std::invalid_argument("invalid replay width or advance");
        for (int j = 1; j < 4; ++j) p.input[j] = token();
      }
      anchor = p.next = token();
      passes.push_back(p);
    }
    if (passes.empty()) throw std::invalid_argument("missing replay passes");
    int remaining = 0;
    for (auto it = passes.rbegin(); it != passes.rend(); ++it) {
      remaining += it->accepted;
      it->remaining = remaining;
      if (it->rows > remaining) throw std::invalid_argument("replay exceeds output budget");
    }
  }
  if (programs_.empty()) throw std::invalid_argument("missing replay");
  DGPP_CUDA_OK(cudaMallocHost(&staged_, sizeof(Pass)));
  *staged_ = programs_.front().front();
}

void ReplayTokens::capture_feed(const int64_t* feed, cudaStream_t stream) {
  // The previous graph has finished proposing. Seed the complete input,
  // including guesses that will be rejected, before running the target.
  if (packed_) device_copy(const_cast<int64_t*>(feed), staged_->input.data(),
                           sizeof(staged_->input), stream);
}

void ReplayTokens::capture_pick(const PickVerdict* verdict, cudaStream_t stream) {
  // Keep the genuine host pick. The device commit and DFly see the
  // prescribed advance and bonus. Publish the verdict fence afterwards,
  // so the host may reuse the pinned pass on the next call to stage().
  static_assert(offsetof(PickVerdict, next) == offsetof(PickVerdict, accepted) + sizeof(int32_t));
  static_assert(offsetof(Pass, next) == offsetof(Pass, accepted) + sizeof(int32_t));
  if (staged_) device_copy(&const_cast<PickVerdict*>(verdict)->accepted, &staged_->accepted,
                           2 * sizeof(int32_t), stream);
}

int ReplayTokens::stage(int rank, int pass, int remaining, int64_t pending, int selected) {
  if (!pass) std::fprintf(stderr, "SPEC_ANCHOR %d %d %lld\n", rank, s.request,
                          static_cast<long long>(pending));
  if (!staged_) return selected;
  const auto& program = programs_[s.request % programs_.size()];
  const Pass& p = program.at(pass);
  if (p.remaining != remaining || p.input[0] != pending)
    throw std::logic_error("wrong replay cursor, anchor or output budget");
  *staged_ = p;
  s.packed = packed_;
  if (!packed_)
    std::fprintf(stderr, "SPEC_REPLAY %d %d %d %d\n", rank, s.request, pass, p.next);
  s.applied = p.rows - 1;
  return s.applied;
}

void ReplayTokens::settle(PickVerdict& verdict) const {
  if (!packed_) return;
  const auto& p = *staged_;
  if (!s.active || verdict.rows != p.rows || verdict.accepted < 1 || verdict.accepted > p.rows)
    throw std::logic_error("unexpected packed replay verdict");
  // Preserve the real proposal and pick for comparison with the original
  // run. Only the diagnostic scheduler sees the recorded completion.
  std::fprintf(stderr, "SPEC_PACKED %d %d %d %d %d %d %d %d %d %d %d\n",
               s.rank, s.request, s.pass, p.rows, s.ids[0], s.ids[1], s.ids[2],
               verdict.accepted, verdict.next, p.accepted, p.next);
  verdict.accepted = p.accepted;
  verdict.next = p.next;
  for (int j = 0; j < p.accepted - 1; ++j) verdict.winners[j] = p.input[j + 1];
  verdict.winners[p.accepted - 1] = p.next;
}

void ReplayTokens::commit(std::span<int32_t> result, int64_t& pending) const {
  if (!staged_ || packed_) return;
  if (result.size() != 1) throw std::logic_error("replay requires single-row verification");
  pending = result[0] = staged_->next;
}

int decide(int rank, int pass, int remaining, int available, const float* confidence,
           const float* gaps, const int32_t* proposals, int selected, double offset,
           const DraftEvidence* evidence) {
  if (s.active || available != 3 || !confidence || !gaps || !proposals || remaining <= 0)
    throw std::logic_error("expected serial cold TP4 requests with depth three and finite budgets");
  if (pass == 0) {
    ++s.request;
    history.clear();
  }
  s.rank = rank;
  s.pass = pass;
  s.remaining = remaining;
  s.selected = selected;
  for (int j = 0; j < 3; ++j) {
    if (!std::isfinite(confidence[j]) || !std::isfinite(gaps[j]) ||
        (pass == 0 ? gaps[j] != -1.f : gaps[j] < 0.f) || proposals[j] < 0)
      throw std::logic_error("invalid scalar observation");
    s.ids[j] = proposals[j];
    s.confidence[j] = confidence[j];
    s.gaps[j] = gaps[j];
  }
  if (evidence && !std::getenv("DGPP_HY41_REPLAY_PASSES"))
    std::fprintf(stderr, "SPEC_EVIDENCE %d %d %d %a %a %a %a %a %a %a %a %a %a\n",
                 rank, s.request, pass, offset,
                 evidence[0].margin, evidence[0].log_odds, evidence[0].base_margin,
                 evidence[1].margin, evidence[1].log_odds, evidence[1].base_margin,
                 evidence[2].margin, evidence[2].log_odds, evidence[2].base_margin);
  s.applied = s.request % 2 ? 0 : selected;
  if (compare_continuation()) {
    const bool candidate = (s.request + 1) % 4 >= 2;
    s.applied = candidate && pass && remaining > 4 ?
        continuation_depth(history, proposals, confidence, gaps) : selected;
    if (!pass)
      std::fprintf(stderr, "SPEC_CONTINUATION %d %d %d\n", rank, s.request, int(candidate));
  }
  s.active = true;
  s.start = Clock::now();
  return s.applied;
}

void verdict(int rows, std::span<const int32_t> tokens) {
  if (s.packed) {
    s.active = false;
    return;
  }
  const auto now = Clock::now();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - s.start).count();
  if (!s.active || rows < 1 || rows > 4 || tokens.empty() || int(tokens.size()) > rows ||
      (s.applied >= 0 && s.applied + 1 != rows) ||
      !std::equal(tokens.begin(), tokens.end() - 1, s.ids.begin()))
    throw std::logic_error("unmatched position or inconsistent target decision");
  std::array<int32_t, 4> result{-1, -1, -1, -1};
  std::copy(tokens.begin(), tokens.end(), result.begin());
  if (compare_continuation()) history.insert(history.end(), tokens.begin(), tokens.end());
  std::fprintf(stderr,
      "SPEC_POSITION %d %d %d %d %d %d %lld %d %d %d %a %a %a %a %a %a %d %d %d %d\n",
      s.rank, s.request, s.pass, s.remaining, s.selected, rows, static_cast<long long>(ns),
      s.ids[0], s.ids[1], s.ids[2], s.confidence[0], s.confidence[1], s.confidence[2],
      s.gaps[0], s.gaps[1], s.gaps[2], result[0], result[1], result[2], result[3]);
  s.active = false;
}
}  // namespace dgpp::hy41::positions
