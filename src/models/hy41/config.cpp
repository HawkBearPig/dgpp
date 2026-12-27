#include "models/hy41/config.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>

#include "common/image_input.hpp"
#include "loaders/minijson.hpp"

namespace dgpp {
namespace {
using minijson::Value;

[[noreturn]] void reject(std::string_view field, std::string_view reason) {
  throw std::runtime_error(std::format("Hy4.1-flash config.{}: {}", field, reason));
}

const Value& required(const Value& v, std::string_view field) {
  const auto* p = v.find(field);
  if (!p || p->is_null()) reject(field, "missing");
  return *p;
}

void expect(const Value& v, std::string_view field, std::string_view expected) {
  if (required(v, field).as_string() != expected)
    reject(field, std::format("expected {}", expected));
}

int integer(const Value& v, std::string_view field, int low, int high, int multiple = 1) {
  const auto& f = required(v, field);
  if (f.kind() != Value::Kind::Int || f.as_int() < low || f.as_int() > high ||
      f.as_int() % multiple)
    reject(field,
           std::format("expected an integer in [{}, {}] divisible by {}", low, high, multiple));
  return static_cast<int>(f.as_int());
}

void fixed(const Value& v, std::string_view field, int expected) {
  integer(v, field, expected, expected);
}

float positive(const Value& v, std::string_view field) {
  const float x = static_cast<float>(required(v, field).as_double());
  if (!(x > 0 && std::isfinite(x))) reject(field, "expected a finite positive number");
  return x;
}

void flag(const Value& v, std::string_view field, bool want) {
  if (required(v, field).as_bool(!want) != want)
    reject(field, want ? "must be true" : "must be false");
}

const std::vector<Value>& array(const Value& v, std::string_view field, size_t length) {
  if (!v.is_array() || v.items().size() != length)
    reject(field, std::format("expected {} entries", length));
  return v.items();
}

void sequence(const Value& v, std::string_view field, std::initializer_list<int> values) {
  const auto& a = array(required(v, field), field, values.size());
  size_t i = 0;
  for (int x : values) {
    const auto& item = a[i++];
    if (item.kind() != Value::Kind::Int || item.as_int() != x)
      reject(field, "unsupported sequence");
  }
}

float theta(const Value& rope, std::string_view layer) {
  const Value& params = required(rope, layer);
  expect(params, "rope_type", "default");
  flag(params, "mrope_interleaved", true);
  sequence(params, "mrope_section", {12, 10, 10});
  return positive(params, "rope_theta");
}

void check_nvfp4(const Value& q) {
  expect(q, "quant_method", "modelopt");
  expect(q, "quant_algo", "NVFP4");
  expect(q, "input_scale_policy", "calibrated");
  // Runtime FP8 KV computes its own row scales on append. The RadixArk
  // weight export must not supply a second, static KV calibration.
  expect(q, "kv_scale_policy", "forbidden");
  for (auto key : {"kv_cache_quant_algo", "kv_cache_scheme"})
    if (const auto* v = q.find(key); v && !v->is_null())
      reject(key, "expected no checkpoint KV calibration");
  fixed(q, "group_size", 16);
  flag(q, "four_over_six", false);
  const auto& groups = required(q, "config_groups");
  if (!groups.is_object() || groups.members().size() != 1)
    reject("config_groups", "expected one calibrated NVFP4 group");
  const auto& group = required(groups, "group_0");
  if (array(required(group, "targets"), "targets", 1).front().as_string() != "Linear")
    reject("targets", "expected Linear");
  for (auto key : {"weights", "input_activations"}) {
    const auto& v = required(group, key);
    fixed(v, "num_bits", 4);
    fixed(v, "group_size", 16);
    expect(v, "type", "float");
    flag(v, "dynamic", false);
  }
  flag(required(group, "weights"), "four_over_six", false);
  // The loader checks every actual tensor against the routed-only schema,
  // independently of the exporter's ignore patterns.
}

void check_vision(const Hy41TextConfig& c, const Value& root) {
  const auto& v = required(root, "vision_config");
  if (c.hidden_size != 3072) reject("hidden_size", "image projection requires 3072 channels");
  fixed(root, "vision_start_token_id", c.image_start_token_id);
  fixed(root, "image_start_token_id", c.image_start_token_id);
  fixed(root, "image_end_token_id", c.image_end_token_id);
  fixed(root, "image_token_id", 120120);
  fixed(root, "video_start_token_id", kHy41VideoTokens.start);
  fixed(root, "video_token_id", kHy41VideoTokens.pad);
  fixed(root, "video_end_token_id", kHy41VideoTokens.end);
  flag(v, "video_spatial_compression", false);
  flag(v, "video_temporal_compression", false);
  expect(v, "hidden_act", "gelu");
  expect(v, "interpolate_mode", "bilinear");
  expect(v, "projector_type", "rmsnorm_mlp_adapter");
  fixed(v, "num_channels", 3);
  fixed(v, "hidden_size", 1152);
  fixed(v, "num_hidden_layers", 27);
  fixed(v, "num_attention_heads", 16);
  fixed(v, "num_key_value_heads", 16);
  fixed(v, "intermediate_size", 4304);
  fixed(v, "max_image_size", 2048);
  fixed(v, "patch_size", 16);
  fixed(v, "spatial_merge_size", 2);
  fixed(v, "temporal_patch_size", 1);
  fixed(v, "spatial_patch_size", 1);
  fixed(v, "out_hidden_size", c.hidden_size);
  flag(v, "add_patchemb_bias", true);
  flag(v, "perceive_pre_norm", true);
  flag(v, "perceive_post_norm", false);
  if (positive(v, "rms_norm_eps") != 1e-5f) reject("vision_config.rms_norm_eps", "expected 1e-5");
}

void parse_dfly(Hy41TextConfig& c, const Value& root) {
  if (!root.find("dfly_num_hidden_layers")) return;
  const int count = integer(root, "dfly_num_hidden_layers", 1, 5);
  fixed(root, "dfly_block_size", 8);
  fixed(root, "dfly_logit_correction_num_slots", 7);
  fixed(root, "dfly_target_index_topk", c.index_topk);
  if (positive(root, "dfly_rms_norm_eps") != c.rms_norm_eps)
    reject("dfly_rms_norm_eps", "must match target norm");
  expect(root, "dfly_mlp_type", "dense");
  expect(root, "dfly_mtp_fusion", "fuse012");
  for (auto f : {"dfly_attn_post_proj_norm", "dfly_sample_from_anchor",
                 "dfly_confidence_head_with_lc", "dfly_enable_logit_correction",
                 "dfly_enable_confidence_head", "dfly_attn_causal", "dfly_use_mtp_fuse012"})
    flag(root, f, true);
  for (auto f : {"dfly_has_own_lm_head", "dfly_enable_lm_head_fp32",
                 "dfly_enable_hidden_correction", "dfly_enable_ihc"})
    flag(root, f, false);
  if (const auto* window = root.find("dfly_context_local_window"); window && !window->is_null())
    reject("dfly_context_local_window", "draft must reuse the target's sparse groups");
  c.dfly_mask_token_id = integer(root, "dfly_mask_token_id", 0, c.vocab_size - 1);
  c.dfly_intermediate_size = integer(root, "dfly_intermediate_size", 128, 9216, 128);
  c.dfly_correction_size = integer(root, "dfly_logit_correction_intermediate_size", 128, 3072, 128);
  c.dfly_rank = integer(root, "dfly_logit_correction_rank", 128, 128);
  const auto& kv = array(required(root, "dfly_target_kv_layers"), "dfly_target_kv_layers", count);
  const auto& index =
      array(required(root, "dfly_target_index_layer"), "dfly_target_index_layer", count);
  for (int i = 0; i < count; ++i) {
    if (kv[i].kind() != Value::Kind::Int || kv[i].as_int() < 0 ||
        kv[i].as_int() >= c.num_hidden_layers || c.is_swa_layer(int(kv[i].as_int())) ||
        (i && kv[i].as_int() <= c.dfly_layers.back()))
      reject("dfly_target_kv_layers", "expected increasing sparse target layer indices");
    if (index[i].kind() != Value::Kind::Int || index[i].as_int() != kv[i].as_int())
      reject("dfly_target_index_layer", "must match the draft KV mapping");
    c.dfly_layers.push_back(static_cast<int>(kv[i].as_int()));
  }
}

void parse_engram(Hy41TextConfig& c, const Value& t) {
  fixed(t, "engram_seed", 0);
  fixed(t, "engram_n_head_per_ngram", 8);
  fixed(t, "engram_max_ngram_size", 3);
  fixed(t, "engram_n_embed_per_ngram", 768);
  if (t.find("engram_lookup_table_size")) fixed(t, "engram_lookup_table_size", 120818);
  c.engram_pad_id = integer(t, "engram_pad_id", 0, std::min(120818, c.vocab_size) - 1);
  fixed(t, "pad_token_id", c.engram_pad_id);
  c.engram_vocab.resize(c.num_hidden_layers);
  const Value& sizes = required(t, "engram_layer_head_vocab_sizes");
  const size_t count = std::min(4, (c.num_hidden_layers + 8) / 10);
  const auto& ids = array(required(t, "engram_layer_ids"), "engram_layer_ids", count);
  if (!sizes.is_object() || sizes.members().size() != count)
    reject("engram_layer_head_vocab_sizes", "expected one map entry per Engram layer");
  for (size_t i = 0; i < count; ++i) {
    // Multipliers are fixed by the upstream hash seed and one-based layer ID.
    const int id = 2 + 10 * static_cast<int>(i);
    if (ids[i].kind() != Value::Kind::Int || ids[i].as_int() != id)
      reject("engram_layer_ids", "expected one-based IDs 2, 12, 22, 32 within the stack");
    constexpr auto field = "engram_layer_head_vocab_sizes";
    const Value* value = sizes.find(std::to_string(id));
    if (!value) reject(field, "missing Engram layer");
    const auto& orders = array(*value, field, 2);
    int head = 0;
    for (const auto& order : orders) {
      for (const auto& n : array(order, field, 8)) {
        if (n.kind() != Value::Kind::Int || n.as_int() <= 0 || n.as_int() > (1 << 24))
          reject(field, "invalid hash modulus");
        c.engram_vocab[id - 1][head++] = static_cast<int>(n.as_int());
      }
    }
  }
}
}  // namespace

Hy41TextConfig Hy41TextConfig::parse(const Value& root) {
  Hy41TextConfig c;
  c.vision = root.find("vision_config") != nullptr;
  expect(root, "model_type", "hy_v4_flash");
  expect(root, "dtype", "bfloat16");
  if (const auto* a = root.find("architectures"))
    if (array(*a, "architectures", 1).front().as_string() != "HYV4FlashForConditionalGeneration")
      reject("architectures", "expected HYV4FlashForConditionalGeneration");
  const auto& t = required(root, "text_config");
  expect(t, "model_type", "hy_v4_flash");
  if (const auto* q = t.find("quantization_config"); q && !q->is_null())
    reject("text_config.quantization_config", "expected root-level quantization only");
  if (const auto* q = root.find("quantization_config"); q && !q->is_null()) {
    check_nvfp4(*q);
    c.nvfp4_experts = true;
  }
  c.num_hidden_layers = integer(t, "num_hidden_layers", 2, 42);
  c.hidden_size = integer(t, "hidden_size", 128, 3072, 128);
  c.vocab_size = integer(t, "vocab_size", 128, 120832, 128);
  c.max_position_embeddings = integer(t, "max_position_embeddings", 1, 1048576);
  c.eos_token_ids = {integer(t, "eos_token_id", 0, c.vocab_size - 1)};
  c.image_token_id = integer(root, "image_token_id", 0, c.vocab_size - 1);
  c.video_token_id = integer(root, "video_token_id", 0, c.vocab_size - 1);
  if (c.vision) check_vision(c, root);
  c.rms_norm_eps = positive(t, "rms_norm_eps");
  c.hc_eps = positive(t, "hc_eps");
  c.hc_magnitude = positive(t, "hc_magnitude");
  fixed(t, "hc_mult", 4);
  for (auto f : {"enable_ihc", "sandwich_norm", "learnable_sink", "gated_mla", "use_mla", "use_dsa",
                 "use_compressed_indexer", "compressed_indexer_skip_fine_select", "norm_topk_prob",
                 "moe_router_use_sigmoid", "moe_router_enable_expert_bias", "enable_lm_head_fp32"})
    flag(t, f, true);
  for (auto f : {"attention_bias", "tie_word_embeddings", "dsa_skip_attn_post_norm", "full_nope"})
    flag(t, f, false);

  c.num_attention_heads = integer(t, "num_attention_heads", 1, 32);
  c.swa_num_attention_heads = integer(t, "swa_num_attention_heads", 1, 64);
  fixed(t, "num_key_value_heads", c.num_attention_heads);
  c.q_lora_rank = integer(t, "q_lora_rank", 128, 1024, 128);
  c.kv_lora_rank = integer(t, "kv_lora_rank", 128, 512, 128);
  if (c.kv_lora_rank != 128 && c.kv_lora_rank != 512) reject("kv_lora_rank", "expected 128 or 512");
  for (auto prefix : {std::string(""), std::string("swa_")}) {
    fixed(t, prefix + "qk_nope_head_dim", c.qk_nope_head_dim);
    fixed(t, prefix + "qk_rope_head_dim", c.qk_rope_head_dim);
    fixed(t, prefix + "qk_head_dim", c.qk_nope_head_dim + c.qk_rope_head_dim);
    fixed(t, prefix + "v_head_dim", c.v_head_dim);
  }
  expect(t, "gating_type", "elementwise");
  expect(t, "gate_lora_op", "none");
  expect(t, "o_lora_op", "none");
  c.sliding_window = integer(t, "sliding_window", 1, 512);
  sequence(t, "window_size", {c.sliding_window - 1, 0});
  const auto& rope = required(t, "rope_parameters");
  c.rope_theta = theta(rope, "deepseek_sparse_attention");
  c.swa_rope_theta = theta(rope, "sliding_attention");

  c.index_topk = integer(t, "index_topk", 4, 2048, 4);
  fixed(t, "index_n_heads", c.index_n_heads);
  fixed(t, "index_head_dim", c.index_head_dim);
  fixed(t, "compressed_indexer_num_attention_heads", c.index_n_heads);
  fixed(t, "compressed_indexer_head_dim", c.index_head_dim);
  fixed(t, "compressed_indexer_compress_ratio", 4);
  fixed(t, "compressed_indexer_group_topk", c.index_topk / 4);
  fixed(t, "compressed_indexer_candidate_topk", c.index_topk);
  expect(t, "compressed_indexer_key_pooling", "gated");

  expect(t, "hidden_act", "silu");
  fixed(t, "first_k_dense_replace", 1);
  fixed(t, "n_shared_experts", 1);
  fixed(t, "n_group", 1);
  fixed(t, "topk_group", 1);
  c.intermediate_size = integer(t, "intermediate_size", 128, 13824, 128);
  c.moe_intermediate_size = integer(t, "moe_intermediate_size", 128, 1536, 128);
  c.routed_expert_hidden_size = integer(t, "routed_expert_hidden_size", 128, 1536, 128);
  c.n_routed_experts = integer(t, "n_routed_experts", 2, 512);
  c.num_experts_per_tok = integer(t, "num_experts_per_tok", 1, std::min(16, c.n_routed_experts));
  c.swiglu_limit = positive(t, "swiglu_limit");
  c.routed_scaling_factor = positive(t, "routed_scaling_factor");

  auto layers = [&](const char* field) -> const auto& {
    return array(required(t, field), field, c.num_hidden_layers);
  };
  const auto& attention = layers("layer_types");
  const auto& sw = layers("swa_pattern");
  const auto& mlp = layers("mlp_layer_types");
  const auto& indexers = layers("indexer_types");
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    const bool window = c.is_swa_layer(i);
    if (attention[i].as_string() != (window ? "sliding_attention" : "deepseek_sparse_attention"))
      reject("layer_types", std::format("unsupported attention at layer {}", i));
    if (sw[i].kind() != Value::Kind::Int || sw[i].as_int() != window)
      reject("swa_pattern", "inconsistent with layer_types");
    if (mlp[i].as_string() != (c.is_moe_layer(i) ? "sparse" : "dense"))
      reject("mlp_layer_types", "only the first layer is dense");
    if (indexers[i].as_string() != "full")
      reject("indexer_types", "shared indexers are unsupported");
  }
  parse_engram(c, t);
  parse_dfly(c, root);
  return c;
}

void Hy41TextConfig::enable_dfly(int depth) {
  if (dfly_layers.empty()) reject("dfly_num_hidden_layers", "this checkpoint has no DFly block");
  if (depth < 1 || depth > 7) reject("mtp_depth", "DFly supports 1 through 7 proposals");
  dfly_depth = depth;
}

Hy41TextConfig Hy41TextConfig::from_json_file(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot read Hy4.1-flash config " + path);
  const std::string text(std::istreambuf_iterator<char>{input}, {});
  return parse(minijson::parse_document(text).root);
}
}  // namespace dgpp
