#pragma once
// A top-K candidate, its order and the fold of sorted K-lists: what the
// draft's chunked top-K (kernels/dflash2.cu) and the screened head's
// candidate top-K (kernels/head_screen.cu) share. The order is total while
// ids are distinct (descending score, ties to the lower id), so the first K
// of a union of lists do not depend on how the union is split into lists.
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {
namespace topk_lists {

struct Cand {
  float score;
  int32_t id;
};
__device__ __forceinline__ bool better_cand(const Cand& a, const Cand& b) {
  return a.score > b.score || (a.score == b.score && a.id < b.id);
}

constexpr int kTopkThreads = 128;

// Fold `count` descending K-lists (a power of two, kTopkThreads at most.
// List i's slot j is at X[j * kTopkThreads + i]) into list 0, halving the
// count a round: thread t merges lists 2t and 2t+1 into list t of the other
// buffer (two-pointer, K steps, ties to the lower id). Every index is a
// shared-memory one: no register array is indexed at run time (such arrays
// spill to local memory, which is what made the first chunked form 0.53 ms).
// Returns the buffer that holds the result.
template <int K>
__device__ __forceinline__ Cand* block_fold_lists(Cand* X, Cand* Y, int count) {
  constexpr int S = kTopkThreads;
  for (int n = count >> 1; n >= 1; n >>= 1) {
    const int t = threadIdx.x;
    if (t < n) {
      int i = 0, j = 0;
      for (int o = 0; o < K; ++o) {
        const Cand a = X[i * S + 2 * t], b = X[j * S + 2 * t + 1];
        if (better_cand(a, b)) {
          Y[o * S + t] = a;
          ++i;
        } else {
          Y[o * S + t] = b;
          ++j;
        }
      }
    }
    __syncthreads();
    Cand* tmp = X;
    X = Y;
    Y = tmp;
  }
  return X;
}

}  // namespace topk_lists
}  // namespace dgpp
