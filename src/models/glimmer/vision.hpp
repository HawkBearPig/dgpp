#pragma once

#include "common/image_input.hpp"
#include "kernels/gemm.hpp"
#include "loaders/resident_stream.hpp"

namespace dgpp {

// Replicated image tower. A video pair is one independent spatial grid.
// The same layout computes the memory plan and binds the model.
class GlimmerVision {
 public:
  static size_t bytes();
  GlimmerVision(const LoaderTensorMap&, cudaStream_t);
  uint64_t digest() const { return digest_; }
  const uint16_t* encode(const ImageInput& image);

 private:
  struct Linear {
    uint16_t *weight, *bias;
  };
  struct Block {
    Linear norm1, norm2, qkv, projection, fc1, fc2;
  };
  struct Layout {
    Block layers[50];
    Linear before, after;
    uint16_t *patch, *positions, *adapter1, *adapter2, *projection;
    uint16_t *patches, *hidden, *x, *temp, *qkv, *q, *k, *v, *attention, *probs, *result;
    float *scores, *cos, *sin;
    uint8_t* rgb;
    int32_t* order;
    void* workspace;
    size_t assign(LayerBump& b);
  } w_;
  LayerBump arena_;
  CublasLtGemm gemm_;
  cudaStream_t stream_;
  uint64_t digest_ = 14695981039346656037ull;
  ImageInput cached_;
  void attention(int n, int begin, int count);
};
}  // namespace dgpp
