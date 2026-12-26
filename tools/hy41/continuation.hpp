#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

namespace dgpp::hy41::positions {
// Estimate the change in time to finish if each extra draft survives.
// Use only tokens committed before the decision and the three proposals.
inline int continuation_depth(std::span<const int32_t> history, const int32_t* proposed,
                              const float* confidence, const float* gaps) {
  constexpr double marginal_ms[] = {4.060708, 4.331060, 4.749544};
  constexpr double logit_offset[] = {0., -.12482999, -.21377792};
  constexpr double adjustment_ms[] = {0., .57169956, .78968702};
  constexpr double coefficients[] = {-.68052242, -7.42346923, -3.49283737};
  double value = 20.93712399;
  for (int i = 0; i < 3; ++i)
    value += coefficients[i] / (1. + std::exp(1.708 - .469*confidence[i] - .127*gaps[i]));
  const int size = static_cast<int>(history.size());
  const auto token = [&](int i) { return i < size ? history[i] : proposed[i - size]; };
  double gain = 0., highest = 0., survival = 1.;
  int depth = 0;
  for (int i = 0; i < 3; ++i) {
    int frequency = 0, agree = 0, differ = 0;
    for (int end = 0; end < size; ++end) {
      const bool matched = history[end] == proposed[i];
      frequency += matched;
      int len = 0;
      while (len < std::min(4, end) && history[end-1-len] == token(size+i-1-len)) ++len;
      int& longest = matched ? agree : differ;
      longest = std::max(longest, len);
    }
    const double logit = -1.52925882 + .50921554*confidence[i] + .10144110*gaps[i]
                         + logit_offset[i] + .14087020*std::min(3, frequency)
                         + .40700578*agree + .02770844*differ;
    survival /= 1. + std::exp(-logit);
    gain += survival * (value + adjustment_ms[i]) - marginal_ms[i];
    if (gain > highest) {
      highest = gain;
      depth = i + 1;
    }
  }
  return depth;
}
}  // namespace dgpp::hy41::positions
