#pragma once
#include <cstdint>

#include "kernels/l2_prefetch.hpp"

namespace dgpp {
struct MoeExpertView;

// Per physical layer, on device. Unused predictions and padded rows
// contribute no work. Only the router supplies the actual expert IDs.
struct GlmExpertHints {
  int32_t ids[4];
};

void glm_rank_experts(const int32_t* ids, const float* weights, const int64_t* positions,
                      int rows, int count, GlmExpertHints* dst, cudaStream_t stream);

void glm_priority_order(const int32_t* ids, int32_t* order, int32_t* runs, int rows,
                        const int64_t* positions, const GlmExpertHints* hints, cudaStream_t stream);

struct GlmExpertPrefetch {
  const GlmExpertHints* hints = nullptr;
  const MoeExpertView* table = nullptr;
  int count = 0;

  bool issue(WeightPrefetcher& prefetch, cudaStream_t main) const;
};
}  // namespace dgpp
