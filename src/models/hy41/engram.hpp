#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {

// All layers of the single-rank model execute in stream order. The
// callback for a captured shape reads its length from the same mapped
// buffer as the indices. No pointer can refer to a temporary RowRun.
struct EngramStage {
  const B* table;
  int32_t* count;
  int32_t* indices;
  B* rows;
  static void gather(void* arg) noexcept;
};

class EngramGather {
 public:
  static size_t bytes(size_t rows) {
    return (16 * rows + 1) * sizeof(int32_t) + rows * kEngramWidth * sizeof(B);
  }
  EngramGather(int capacity, const std::vector<Weights>& weights);
  ~EngramGather();
  EngramGather(const EngramGather&) = delete;
  EngramGather& operator=(const EngramGather&) = delete;
  EngramStage* layer(int i) { return &layers_.at(i); }

 private:
  void* storage_ = nullptr;
  std::vector<EngramStage> layers_;
};

}  // namespace dgpp::hy41
