#pragma once
#include "models/hy41/kernels.hpp"

namespace dgpp::hy41 {
struct FoldTimes {
  unsigned long long stage, first, last, prefix, norm, finish;
};

struct FoldInput {
  Hyper hc;
  const B *norm, *next_norm;
  B *residual, *output;
  float *mixes, *post;
  float eps, hc_eps, magnitude;
  FoldTimes* times;
};
}  // namespace dgpp::hy41

extern "C" void* hy41_fold_kernel(int arm, bool clocked);
extern "C" void* hy41_split_kernel(int arm, bool clocked);
