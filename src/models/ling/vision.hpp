#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/memory_plan.hpp"
#include "models/qwen/vision.hpp"

namespace dgpp::ling {

// Bailing uses a Qwen3-VL tower followed by its own two-layer projector.
// Each rank independently fills the same spans in the text residual.
class Vision {
 public:
  static constexpr ImageTokens tokens() { return {157158, 157157, 157159}; }
  static constexpr int64_t video_pad = 156909;
  static QwenVisionConfig config(const std::string& checkpoint, int hidden);
  static void plan(MemoryPlan& plan, const std::string& checkpoint, int hidden);

  Vision(const std::string& checkpoint, int hidden, cudaStream_t stream);
  void apply(uint16_t* residual, const std::vector<ImageInput>& images, int64_t start, int rows,
             cudaStream_t stream);
  uint64_t digest() const { return encoder_.digest(); }

 private:
  int hidden_;
  cudaStream_t stream_;
  QwenVisionEncoder encoder_;
};

}  // namespace dgpp::ling
