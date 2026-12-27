#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <cuda_runtime.h>

#include "kernels/pick.hpp"
#include "models/hy41/verify.hpp"

namespace dgpp::hy41::positions {
// Replay the same continuation either one row at a time to measure
// agreement, or with recorded verification widths to measure cost.
class ReplayTokens {
 public:
  ReplayTokens() = default;
  ReplayTokens(const ReplayTokens&) = delete;
  ~ReplayTokens();
  void init(int64_t vocab);
  void capture_feed(const int64_t* feed, cudaStream_t stream);
  void capture_pick(const PickVerdict* verdict, cudaStream_t stream);
  int stage(int rank, int pass, int remaining, int64_t pending, int selected);
  void settle(PickVerdict& verdict) const;
  void commit(std::span<int32_t> result, int64_t& pending) const;

 private:
  struct Pass {
    std::array<int64_t, 4> input;
    int32_t accepted, next, rows, remaining;
  };
  std::vector<std::vector<Pass>> programs_;
  Pass* staged_ = nullptr;
  bool packed_ = false;
};

int decide(int rank, int pass, int remaining, int available, const float* confidence,
           const float* gaps, const int32_t* proposals, int selected, double offset,
           const DraftEvidence* evidence);
void verdict(int rows, std::span<const int32_t> tokens);
}  // namespace dgpp::hy41::positions
