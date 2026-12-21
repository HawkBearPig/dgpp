#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <cuda_runtime.h>

#include "common/image_input.hpp"

namespace dgpp {
struct Dsv41TextConfig;
struct Dsv41VisionWeights;

// Replicated on each TP rank. The weights are owned by the language
// model's globals. The workspace is independent of prompt length.
class Dsv41VisionEncoder {
 public:
  Dsv41VisionEncoder(const Dsv41TextConfig& cfg, const Dsv41VisionWeights& weights,
                     cudaStream_t stream);
  ~Dsv41VisionEncoder();
  static size_t workspace_bytes(const Dsv41TextConfig& cfg);

  // BF16 [im.tokens, text_hidden] including all learned delimiters.
  // Valid until the next encode. Reuse the last image across chunk cuts.
  const uint16_t* encode(const ImageInput& im);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace dgpp
