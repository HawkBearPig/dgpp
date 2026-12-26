// Private TP4 diagnostic. Alternate ordinary greedy verification and
// a one-row target graph. Both execute all three draft corrections.
#include "spec_positions.hpp"
#include "continuation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
  bool active = false;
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

int decide(int rank, int pass, int remaining, int available, const float* confidence,
           const float* gaps, const int32_t* proposals, int selected) {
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
