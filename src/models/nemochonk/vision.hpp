#pragma once

#include <functional>
#include <memory>

#include <cuda_runtime.h>

#include "common/image_input.hpp"
#include "models/nemochonk/loader.hpp"

namespace dgpp::nemo {
// [2H, 2W, 2048] -> [H*W, 2048, 2, 2]. cols = 2W, tokens = H*W.
void pixtral_merge(const uint16_t* in, uint16_t* out, int cols, int tokens, cudaStream_t stream);

// Replicated Pixtral encoder. Returned rows remain valid through the
// next call, so neighboring chunks can reuse a previously encoded image.
class Vision {
 public:
  using Lookup = std::function<const uint16_t*(int, const char*)>;
  static size_t scratch_bytes(const Config& cfg = flash);
  explicit Vision(const Config& cfg = flash);
  ~Vision();
  const uint16_t* encode(const ImageInput& image, const Lookup& weight, cudaStream_t stream);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace dgpp::nemo
