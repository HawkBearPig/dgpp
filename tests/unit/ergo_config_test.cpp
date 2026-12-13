// The Ergo config parser: the pack's values parse, the derived geometry
// (the layer kinds and their ordinals, the fused projection, the per-layer
// expert widths), and the unsupported shapes are refused by name.
#include <stdexcept>
#include <string>

#include "common/test.hpp"
#include "ergo_config_json.hpp"
#include "loaders/architecture.hpp"
#include "loaders/minijson.hpp"
#include "models/ergo/config.hpp"

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

dgpp::ErgoConfig parse(const std::string& text) {
  const auto t = dgpp::minijson::parse(text);
  return dgpp::ErgoConfig::parse(t.root);
}

std::string refusal(const std::string& text) {
  try {
    (void)parse(text);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

// The pack's config with `from` replaced by `to` (the text must occur once).
std::string edited(const std::string& from, const std::string& to) {
  std::string s = ergo_test::config_json();
  const size_t at = s.find(from);
  if (at == std::string::npos || s.find(from, at + 1) != std::string::npos)
    throw std::logic_error("edited: '" + from + "' does not occur exactly once");
  s.replace(at, from.size(), to);
  return s;
}

void require_refused(const std::string& text, const std::string& needle) {
  const std::string why = refusal(text);
  require(why.find(needle) != std::string::npos, "expected a refusal naming '" + needle + "', got '" + why + "'");
}

}  // namespace

DGPP_TEST(ergo_config_parses_the_pack) {
  const dgpp::ErgoConfig c = parse(ergo_test::config_json());
  require(c.hidden_size == 8192 && c.vocab_size == 262144 && c.num_hidden_layers == 64, "shape");
  require(c.num_attention_heads == 64 && c.num_key_value_heads == 8 && c.head_dim == 128, "heads");
  require(c.qkv_rows() == (64 + 16) * 128 && c.o_proj_cols() == 8192, "fused projection rows and output columns");
  require(c.rope_theta == 1e6 && c.local_attention_window == 512 && c.global_attention_every_n_layers == 4,
          "rotary base, window, full-layer period");
  require(c.rms_norm_eps == 1e-12f && c.max_position_embeddings == 1048576, "eps and positions");
  require(c.num_dense_blocks == 1 && c.first_dense_intermediate_size == 32768 && c.moe_intermediate_size == 4096 &&
              c.shared_intermediate_size == 8192,
          "mlp widths");
  require(c.num_experts == 256 && c.num_experts_per_tok == 8, "experts");
  require(c.moe_routed_scaling_factor > 2.8284 && c.moe_routed_scaling_factor < 2.8285, "routed scaling factor");
  require(c.eos_token_ids.size() == 1 && c.eos_token_ids[0] == 1 && c.bos_token_id == 2 && c.pad_token_id == 0, "ids");
  // Every fourth layer is a full layer: 3, 7, ..., 63.
  require(c.num_full_layers() == 16 && c.num_sliding_layers() == 48 && c.num_moe_layers() == 63, "layer kinds");
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    require(c.is_full_layer(l) == (l % 4 == 3), "is_full_layer at " + std::to_string(l));
    require(c.is_moe_layer(l) == (l > 0), "is_moe_layer at " + std::to_string(l));
  }
  require(c.full_ordinal(3) == 0 && c.full_ordinal(63) == 15, "full ordinals");
  require(c.sliding_ordinal(0) == 0 && c.sliding_ordinal(2) == 2 && c.sliding_ordinal(4) == 3 && c.sliding_ordinal(62) == 47,
          "sliding ordinals");
  require(c.moe_ordinal(1) == 0 && c.moe_ordinal(63) == 62, "moe ordinals");
  // The pack's widths.
  require(c.dense_bits(0) == 6 && c.dense_bits(63) == 6 && c.head_bits == 6, "dense and head widths");
  require(c.up_bits(1) == 2 && c.up_bits(9) == 3 && c.up_bits(35) == 4 && c.down_bits(1) == 3 && c.down_bits(7) == 4,
          "expert widths");
  const dgpp::MoeConfig r = c.router_config(1024);
  require(r.hidden == 8192 && r.n_experts == 256 && r.top_k == 8 && r.inter == 1024 && r.norm_topk_prob &&
              r.router_mode == dgpp::MoeRouterMode::SigmoidBias,
          "router configuration");
}

// The 3.23 bpw pack: the 3.25 pack's routed experts with the attention,
// shared expert and dense layer at 5 bits, the head at 6, and a note of
// where its tensors came from.
DGPP_TEST(ergo_config_parses_the_five_bit_dense_pack) {
  std::string text = edited("\"dense\": 6", "\"dense\": 5");
  const std::string anchor = "\"widths\": {";
  const size_t at = text.find(anchor);
  require(at != std::string::npos, "the test config has a widths block");
  text.insert(at, "\"variant_of\": {\"repo\": \"HawkBearPig/Ergo-EXL3-3.25bpw\", \"dense\": \"attention at 5 bits\", "
                  "\"head\": \"6 bits\", \"routed_experts\": \"the same tensors, copied\"},\n  ");
  const dgpp::ErgoConfig c = parse(text);
  require(c.dense_bits(0) == 5 && c.dense_bits(63) == 5 && c.head_bits == 6, "dense at 5 bits, the head at 6");
  require(c.up_bits(1) == 2 && c.down_bits(7) == 4, "the routed experts' widths are the 3.25 pack's");
}

// The 3.08 bpw pack: its first seven layers are the 3.25 pack's files, with
// 6-bit attention, shared expert and dense layer, and the other fifty-seven
// hold them at 5 bits. Its config lists the dense width a layer.
DGPP_TEST(ergo_config_parses_a_dense_width_for_each_layer) {
  std::string list = "[";
  for (int l = 0; l < 64; ++l) list += std::string(l ? ", " : "") + (l < 7 ? "6" : "5");
  list += "]";
  const dgpp::ErgoConfig c = parse(edited("\"dense\": 6", "\"dense\": " + list));
  require(c.dense_bits(0) == 6 && c.dense_bits(6) == 6 && c.dense_bits(7) == 5 && c.dense_bits(63) == 5,
          "six bits through layer 6, five from layer 7");
  require(c.head_bits == 6, "the head's width");
  require_refused(edited("\"dense\": 6", "\"dense\": [6, 5]"), "quantization_config.widths.dense");
  std::string too_wide = list;
  too_wide.replace(too_wide.rfind("5"), 1, "9");
  require_refused(edited("\"dense\": 6", "\"dense\": " + too_wide), "quantization_config.widths.dense");
}

DGPP_TEST(ergo_config_reads_independent_expert_widths) {
  const auto c = parse(ergo_test::mixed_config_json());
  require(c.exact_top && c.head_bits == 16, "the exact output matrix");
  require(c.up_bits(1) == 0 && c.down_bits(1) == 0 && c.up_bits(2) == 3 && c.down_bits(2) == 0,
          "only uniform projections select fixed-width kernels");
  for (int e = 0; e < 3; ++e) {
    require(c.up_bits(1, e) == 2 + e && c.down_bits(1, e) == 4 - e, "mixed widths");
    require(c.up_bits(2, e) == 3 && c.down_bits(2, e) == (e == 0 ? 2 : 3), "one uniform projection");
  }
  const auto changed = [](const std::string& from, const std::string& to) {
    auto s = ergo_test::mixed_config_json();
    s.replace(s.find(from), from.size(), to);
    return s;
  };
  require_refused(changed("null", "3"), "widths.expert_up");
  require_refused(changed("[2,3,4]", "[2,3]"), "widths.expert_up");
  require_refused(changed("[4,3,2]", "[4,3,5]"), "widths.expert_down");
  require_refused(changed("[6,5,5]", "[6,4,5]"), "widths.dense");
  require_refused(changed("bf16_exact", "exl3"), "head_format");
  require_refused(changed("fp32_exact", "bf16_exact"), "embedding");
  require_refused(changed("exact_exponents_v1", "unsupported"), "top_layout");
  require_refused(changed("\"head\":16", "\"head\":6"), "widths.head");
}

DGPP_TEST(ergo_config_refuses_unsupported_shapes_by_name) {
  require_refused(edited("\"global_attention_scale\": null", "\"global_attention_scale\": 1.5"), "global_attention_scale");
  require_refused(edited("\"head_dim\": 128", "\"head_dim\": 64"), "head_dim");
  require_refused(edited("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 6"), "num_key_value_heads");
  require_refused(edited("\"moe_expert_output_rms_norm\": true", "\"moe_expert_output_rms_norm\": false"),
                  "moe_expert_output_rms_norm");
  require_refused(edited("\"moe_routing_method\": \"sigmoid_topk\"", "\"moe_routing_method\": \"softmax_topk\""),
                  "moe_routing_method");
  require_refused(edited("\"moe_latent_size\": 0", "\"moe_latent_size\": 64"), "moe_latent_size");
  require_refused(edited("\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true"), "tie_word_embeddings");
  require_refused(edited("\"model_type\": \"ergo\"", "\"model_type\": \"flint\""), "model_type");
  require_refused(edited("\"quant_method\": \"exl3\"", "\"quant_method\": \"mxfp4\""), "quantization_config.quant_method");
  require_refused(edited("\"layout\": \"ergoq-1\"", "\"layout\": \"other\""), "quantization_config.layout");
  require_refused(edited("\"codebook\": \"mul1\"", "\"codebook\": \"3inst\""), "quantization_config.codebook");
  require_refused(edited("\"dense\": 6", "\"dense\": 9"), "quantization_config.widths.dense");
  require_refused(edited("\"head\": 6", "\"head\": 1"), "quantization_config.widths.head");
  // A release without the pack's quantization block (Amazon's own files).
  {
    std::string s = ergo_test::config_json();
    const size_t at = s.find(",\n \"quantization_config\"");
    require(at != std::string::npos, "the test config ends with its quantization block");
    s = s.substr(0, at) + "\n}";
    require_refused(s, "quantization_config");
  }
}

DGPP_TEST(ergo_architecture_is_detected) {
  // The parsed tree reads its strings out of the source text.
  const std::string full = ergo_test::config_json();
  const auto d = dgpp::minijson::parse(full);
  require(dgpp::detect_architecture(d.root) == dgpp::ModelArchitecture::Ergo, "by class name");
  require(std::string(dgpp::model_architecture_name(dgpp::ModelArchitecture::Ergo)) == "ergo", "the family's name");
  const std::string bare = "{\"model_type\": \"ergo\"}";
  const auto t = dgpp::minijson::parse(bare);
  require(dgpp::detect_architecture(t.root) == dgpp::ModelArchitecture::Ergo, "by model_type");
}
