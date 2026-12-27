#include "models/hy41/engram.hpp"

#include <cstring>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "loaders/ngram_gather.hpp"

namespace dgpp::hy41 {

EngramGather::EngramGather(int capacity, const std::vector<Weights>& weights)
    : layers_(weights.size()) {
  if (capacity <= 0) throw std::invalid_argument("Hy4.1: invalid Engram staging capacity");
  DGPP_CUDA_OK(cudaHostAlloc(&storage_, bytes(capacity), cudaHostAllocMapped));
  auto* rows = static_cast<B*>(storage_);
  auto* indices = reinterpret_cast<int32_t*>(rows + size_t(capacity) * kEngramWidth);
  for (size_t l = 0; l < weights.size(); ++l)
    layers_[l] = {weights[l].mapped_engram.get(), indices + 16 * capacity, indices, rows};
}

EngramGather::~EngramGather() {
  if (storage_) cudaFreeHost(storage_);
}

void EngramStage::gather(void* arg) noexcept {
  auto& stage = *static_cast<EngramStage*>(arg);
  const int count = *stage.count;
  constexpr int width = kEngramWidth / 16;
  const auto source = [&](int i) { return stage.table + size_t(stage.indices[i]) * width; };
  const auto copy = [&](int64_t begin, int64_t end) {
    for (int i = int(begin); i < end; ++i)
      if (stage.indices[i] >= 0)
        std::memcpy(stage.rows + size_t(i) * width, source(i), width * sizeof(B));
  };
  // No CUDA calls on this callback thread. The following lookup kernel
  // zeroes padding rows before accessing the staged embeddings.
  try {
    ngram::prefetch(count, true, [&](const auto& visit) {
      for (int i = 0; i < count; ++i)
        if (stage.indices[i] >= 0)
          visit(reinterpret_cast<const uint8_t*>(source(i)), width * sizeof(B));
    });
    ngram::copy_rows(count, copy);
  } catch (...) {
    // The rows are still readable if allocating prefetch or worker
    // storage fails. Never let an exception cross a CUDA host callback.
    copy(0, count);
  }
}

}  // namespace dgpp::hy41
