#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {
struct Bf12Matrix;

namespace gemv {

// Every block reads contiguous activations directly and retains the
// single-row reduction tree. Run complete tiles together. The caller
// sends the remaining rows through its ordinary GEMV dispatcher.
constexpr int kBatchRows = 8;
inline bool direct_rows(const uint16_t* act, size_t stride, int k) {
  return stride == static_cast<size_t>(k) && k % 8 == 0 && (reinterpret_cast<uintptr_t>(act) & 15u) == 0;
}

// Both matrix forms have already passed the GEMV geometry checks.
// If a companion is present, the original BF16 pointer may be released.
void launch_batches(const uint16_t* act, const uint16_t* weight, const Bf12Matrix* packed,
                    void* out, bool out_f32, int batches, int n, int k, cudaStream_t stream);

}  // namespace gemv
}  // namespace dgpp
