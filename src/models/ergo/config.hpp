#pragma once
// Amazon Ergo (ErgoForCausalLM, model_type ergo) configuration, parsed from
// the checkpoint's config.json (docs/ergo_plan.md §1). Every field the
// assembly consumes is parsed into a supported value or rejected with a
// message naming the field, at load time. The architecture is Amazon's:
// the model card (Amazon-FMR/Ergo), the released config.json and the
// Transformers implementation the card names (transformers 5.25,
// models/ergo/modeling_ergo.py and configuration_ergo.py).
//
// The model: 64 decoder layers on an fp32 residual stream, hidden 8192.
// Every layer is
//   h = gate_a(post_attention_norm(attn(bf16(attention_norm(h)))), h)
//   h = gate_f(post_ffn_norm(ffn(bf16(ffn_norm(h)))), h)
// with gate(b, r) = sigmoid(w) b + sqrt(1 + sigmoid(w)) exp(-softplus(w) / 2) r
// per hidden dimension, the norms and gates in fp32 and the branches in
// bf16. Attention is grouped-query (64 query heads over 8 key/value heads
// of 128) from one fused projection [Q | K | V], an RMSNorm per head on q
// and k, softmax scale 128^-0.5. Layer l is a FULL layer when (l + 1) is a
// multiple of global_attention_every_n_layers (the whole context, no
// position encoding) and a SLIDING layer otherwise (the row and the
// local_attention_window - 1 tokens before it, rotary embeddings on
// adjacent pairs (2i, 2i + 1) with float64 angles). The first
// num_dense_blocks layers carry a dense MLP down(relu(up(x))^2); the rest a
// mixture of experts: a sigmoid router over num_experts experts (the
// selection bias on the key only, the num_experts_per_tok picked scores
// normalized and scaled by moe_routed_scaling_factor), each routed expert
// down_e(relu(up_e(x))^2) followed by its own RMSNorm with a learned scale
// per expert, the weighted sum, plus one shared expert with its own norm.
// The head reads bf16(norm(h)) and accumulates logits in fp32.
//
// The weight format this family serves is the EXL3 trellis pack
// (quantization_config.quant_method exl3). Layout ergoq-1 has per-layer
// widths and an EXL3 head. Layout ergoq-2 gives each expert independent
// widths and losslessly codes the FP32 embedding and BF16 output matrix.
#include <cstdint>
#include <string>
#include <vector>

#include "loaders/minijson.hpp"
#include "models/moe.hpp"

namespace dgpp {

struct ErgoConfig {
  // --- model shape -------------------------------------------------------
  int hidden_size = 8192;
  int vocab_size = 262144;
  int num_hidden_layers = 64;
  float rms_norm_eps = 1e-12f;
  int64_t max_position_embeddings = 1048576;
  std::vector<int64_t> eos_token_ids;  // config.json's; serving resolves generation stop IDs separately
  int64_t bos_token_id = -1;
  int64_t pad_token_id = -1;

  // --- attention -----------------------------------------------------------
  int num_attention_heads = 64;
  int num_key_value_heads = 8;
  int head_dim = 128;
  double rope_theta = 1e6;
  int local_attention_window = 512;         // a sliding row attends [pos - W + 1, pos]
  int global_attention_every_n_layers = 4;  // layer l is full when (l + 1) % n == 0

  // --- MLP / MoE -----------------------------------------------------------
  int num_dense_blocks = 1;
  int first_dense_intermediate_size = 32768;
  int moe_intermediate_size = 4096;
  int shared_intermediate_size = 8192;
  int num_experts = 256;
  int num_experts_per_tok = 8;
  double moe_routed_scaling_factor = 2.8284271247461903;

  // --- the EXL3 pack's widths (bits per weight of each matrix class) --------
  // Attention, the shared expert and the dense MLP of each layer. A pack
  // gives one width for every layer or a width a layer: the 3.08 bpw pack
  // keeps the 3.25 pack's first seven layers at 6 bits and holds the rest
  // at 5.
  std::vector<int> dense_layer_bits;   // [num_hidden_layers]
  int head_bits = 6;
  bool exact_top = false;
  // A uniform projection keeps the fixed-width kernel. Zero selects
  // per-expert dispatch and the corresponding row in the mixed table.
  std::vector<int> expert_up_bits;     // [num_hidden_layers]; a dense layer's entry is unused
  std::vector<int> expert_down_bits;   // [num_hidden_layers]
  std::vector<std::vector<int>> mixed_up, mixed_down;

  static ErgoConfig parse(const minijson::Value& root);
  static ErgoConfig from_json_file(const std::string& path);
  static ErgoConfig from_checkpoint_dir(const std::string& dir);

  bool is_full_layer(int l) const { return (l + 1) % global_attention_every_n_layers == 0; }
  bool is_sliding_layer(int l) const { return !is_full_layer(l); }
  bool is_moe_layer(int l) const { return l >= num_dense_blocks; }
  int num_moe_layers() const { return num_hidden_layers - num_dense_blocks; }
  int num_full_layers() const { return num_hidden_layers / global_attention_every_n_layers; }
  int num_sliding_layers() const { return num_hidden_layers - num_full_layers(); }
  // The ordinal of layer l among its kind (the cache planes' index).
  int full_ordinal(int l) const { return (l + 1) / global_attention_every_n_layers - 1; }
  int sliding_ordinal(int l) const { return l - (l + 1) / global_attention_every_n_layers; }
  int moe_ordinal(int l) const { return l - num_dense_blocks; }
  int dense_bits(int l) const { return dense_layer_bits[static_cast<size_t>(l)]; }
  int up_bits(int l) const { return expert_up_bits[static_cast<size_t>(l)]; }
  int down_bits(int l) const { return expert_down_bits[static_cast<size_t>(l)]; }
  int up_bits(int l, int e) const { return up_bits(l) ? up_bits(l) : mixed_up.at(l).at(e); }
  int down_bits(int l, int e) const { return down_bits(l) ? down_bits(l) : mixed_down.at(l).at(e); }
  // The fused [Q | K | V] projection's rows and the output projection's columns.
  int64_t qkv_rows() const {
    return static_cast<int64_t>(num_attention_heads + 2 * num_key_value_heads) * head_dim;
  }
  int64_t o_proj_cols() const { return static_cast<int64_t>(num_attention_heads) * head_dim; }
  // The router's configuration for the shared router kernels (models/glm/
  // moe.hpp): sigmoid scores, the bias on the selection key, the picked
  // scores normalized with + 1e-20 and scaled. `local_inter` is this rank's
  // slice of moe_intermediate_size.
  MoeConfig router_config(int local_inter) const;
};

}  // namespace dgpp
