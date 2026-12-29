#pragma once
#include <cstdint>

namespace dgpp {

// Optional, device-side condition on a small decode batch. All warps of
// a split projection must make the same decision, including padding rows.
struct PositionGuard {
  const int64_t* positions = nullptr;
  int rows = 0;
  int cutoff = 0;

#ifdef __CUDACC__
  __device__ bool below_cutoff() const {
    if (!positions || rows <= 0 || rows > 32) return false;
    const int lane = threadIdx.x & 31;
    return __all_sync(0xffffffffu, lane >= rows || positions[lane] < cutoff);
  }
#endif
};

}  // namespace dgpp
