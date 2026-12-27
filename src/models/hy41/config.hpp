#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace dgpp {
namespace minijson {
class Value;
}

// Tensor names use zero-based layer indices. Only the config's Engram keys
// use one-based indices. Resolve that difference once, before binding.
struct Hy41TextConfig {
  bool vision = false;
  bool fp8_kv = false;         // Runtime latent storage. RoPE and index keys stay BF16.
  bool nvfp4_experts = false;  // ModelOpt quantizes only the routed triples.
  bool mmap_engram = false;    // TP1 file-backed table lookup, selected at deployment.
  int dfly_depth = 0, dfly_mask_token_id = 120009;
  int dfly_intermediate_size = 9216, dfly_correction_size = 3072, dfly_rank = 128;
  std::vector<int> dfly_layers;
  int hidden_size = 3072, vocab_size = 120832, num_hidden_layers = 42;
  int num_attention_heads = 32, swa_num_attention_heads = 64;
  int q_lora_rank = 1024, kv_lora_rank = 512;
  int qk_nope_head_dim = 192, qk_rope_head_dim = 64, v_head_dim = 256;
  int intermediate_size = 13824, moe_intermediate_size = 1536;
  int routed_expert_hidden_size = 1536, n_routed_experts = 512, num_experts_per_tok = 16;
  int index_n_heads = 16, index_head_dim = 128, index_topk = 2048;
  int sliding_window = 512, max_position_embeddings = 1048576;
  int engram_pad_id = 120002, image_token_id = 120120, video_token_id = 120124;
  int image_start_token_id = 120118, image_end_token_id = 120119;
  float rms_norm_eps = 1e-5f, hc_eps = 1e-6f, hc_magnitude = 2.0f;
  float swiglu_limit = 10.0f, routed_scaling_factor = 3.998f;
  float rope_theta = 1e7f, swa_rope_theta = 1e4f;
  std::vector<int64_t> eos_token_ids;
  std::vector<std::array<int, 16>> engram_vocab;

  bool is_swa_layer(int layer) const { return layer >= 2 && layer % 4 != 1; }
  void enable_dfly(int depth);
  bool is_moe_layer(int layer) const { return layer > 0; }

  static Hy41TextConfig parse(const minijson::Value& root);
  static Hy41TextConfig from_json_file(const std::string& path);
};

}  // namespace dgpp
