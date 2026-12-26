#pragma once

#include <cuda_runtime.h>

#include "common/image_input.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp {
class CublasLtGemm;

namespace hy41 {
// All ranks read the same RGB bytes and replicate the vision tower.
// Bind Q, K and V contiguously, including a separate contiguous bias
// triplet. Each tensor is an exact multiple of the loader alignment.
template <class Add>
void add_vision_bindings(Add&& add) {
  add("vit.embeddings.patch_embedding.weight", {1152, 3, 16, 16});
  add("vit.embeddings.patch_embedding.bias", {1152});
  add("vit.embeddings.position_embedding.weight", {16385, 1152});
  for (int i = 0; i < 27; ++i) {
    const std::string p = "vit.layers." + std::to_string(i) + ".";
    for (const auto* norm : {"input_layernorm", "post_attention_layernorm"}) {
      add(p + norm + ".weight", {1152});
      add(p + norm + ".bias", {1152});
    }
    for (const auto* proj : {"q_proj", "k_proj", "v_proj", "o_proj"})
      add(p + "self_attn." + proj + ".weight", {1152, 1152});
    for (const auto* proj : {"q_proj", "k_proj", "v_proj", "o_proj"})
      add(p + "self_attn." + proj + ".bias", {1152});
    add(p + "mlp.dense_h_to_4h.weight", {4304, 1152});
    add(p + "mlp.dense_h_to_4h.bias", {4304});
    add(p + "mlp.dense_4h_to_h.weight", {1152, 4304});
    add(p + "mlp.dense_4h_to_h.bias", {1152});
  }
  add("vit.perceive.norm.weight", {1152});
  add("vit.perceive.proj.0.weight", {4608, 1152, 2, 2});
  add("vit.perceive.proj.0.bias", {4608});
  add("vit.perceive.proj.2.weight", {3072, 4608, 1, 1});
  add("vit.perceive.proj.2.bias", {3072});
  add("vit.perceive.image_newline", {3072});
}

class Vision {
 public:
  static size_t scratch_bytes();
  Vision();
  void apply(const std::vector<ImageInput>& images, int64_t first, int rows, B* streams,
             const Weights& globals, CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes,
             cudaStream_t stream);

 private:
  DeviceStorage scratch_;
  std::vector<uint8_t> last_rgb_;
  int last_width_ = 0;
};
}  // namespace hy41
}  // namespace dgpp
