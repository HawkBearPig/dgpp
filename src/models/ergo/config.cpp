#include "models/ergo/config.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>

namespace dgpp {
namespace {

[[noreturn]] void reject(std::string_view field, std::string_view why) {
  throw std::runtime_error(std::format("Ergo config.{}: {}", field, why));
}

const minijson::Value* present(const minijson::Value& v, std::string_view field) {
  const minijson::Value* f = v.find(field);
  return (f && !f->is_null()) ? f : nullptr;
}
int64_t require_int(const minijson::Value& v, std::string_view field) {
  const minijson::Value* f = present(v, field);
  if (!f) reject(field, "missing");
  if (!f->is_number()) reject(field, "not a number");
  return f->as_int();
}
int64_t optional_int(const minijson::Value& v, std::string_view field, int64_t dflt) {
  const minijson::Value* f = present(v, field);
  if (!f) return dflt;
  if (!f->is_number()) reject(field, "not a number");
  return f->as_int();
}
double optional_double(const minijson::Value& v, std::string_view field, double dflt) {
  const minijson::Value* f = present(v, field);
  if (!f) return dflt;
  if (!f->is_number()) reject(field, "not a number");
  const double d = f->as_double();
  if (!std::isfinite(d)) reject(field, "not finite");
  return d;
}
bool optional_bool(const minijson::Value& v, std::string_view field, bool dflt) {
  const minijson::Value* f = present(v, field);
  if (!f) return dflt;
  if (!f->is_bool()) reject(field, "not a bool");
  return f->as_bool();
}
std::string optional_string(const minijson::Value& v, std::string_view field, const std::string& dflt) {
  const minijson::Value* f = present(v, field);
  if (!f) return dflt;
  if (!f->is_string()) reject(field, "not a string");
  return std::string(f->as_string());
}

int positive(const minijson::Value& v, std::string_view field) {
  const int64_t n = require_int(v, field);
  if (n <= 0 || n > (int64_t{1} << 30)) reject(field, "must be a positive integer");
  return static_cast<int>(n);
}

std::string read_file(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error(std::format("cannot open config {}: {}", path, std::strerror(errno)));
  std::string text;
  char buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
  std::fclose(f);
  return text;
}

// A per-layer type list the config may spell out must be the one the
// release's rule derives (configuration_ergo.py __post_init__).
template <class Rule>
void check_layer_list(const minijson::Value& root, std::string_view field, int layers, Rule&& rule) {
  const minijson::Value* f = present(root, field);
  if (!f) return;
  if (!f->is_array() || static_cast<int>(f->items().size()) != layers)
    reject(field, "must list one type per layer");
  for (int l = 0; l < layers; ++l) {
    const minijson::Value& item = f->items()[static_cast<size_t>(l)];
    if (!item.is_string() || item.as_string() != rule(l))
      reject(field, std::format("layer {} differs from the release's rule (the engine derives the layer kinds from "
                                "global_attention_every_n_layers and num_dense_blocks)", l));
  }
}

// The rotary base: the flat rope_theta the released configs carry, or the
// per-layer-type table Transformers writes back (sliding_attention with the
// default type, full_attention none).
double parse_rope_theta(const minijson::Value& root) {
  double theta = optional_double(root, "rope_theta", 1e6);
  if (const minijson::Value* rp = present(root, "rope_parameters")) {
    if (!rp->is_object()) reject("rope_parameters", "not an object");
    const minijson::Value* table = rp;
    if (const minijson::Value* sliding = rp->find("sliding_attention")) {
      if (const minijson::Value* full = present(*rp, "full_attention"))
        if (!full->is_null()) reject("rope_parameters.full_attention", "the full layers take no position encoding");
      if (sliding->is_null()) reject("rope_parameters.sliding_attention", "the sliding layers need rotary parameters");
      table = sliding;
    }
    if (const std::string type = optional_string(*table, "rope_type", "default"); type != "default")
      reject("rope_parameters.rope_type", "only the default rotary embedding is implemented, got '" + type + "'");
    theta = optional_double(*table, "rope_theta", theta);
  }
  if (!(theta > 1.0)) reject("rope_theta", "must be greater than 1");
  return theta;
}

std::vector<int> width_list(const minijson::Value& widths, std::string_view field, int layers) {
  const minijson::Value* f = present(widths, field);
  const std::string name = "quantization_config.widths." + std::string(field);
  if (!f) reject(name, "missing");
  if (!f->is_array() || static_cast<int>(f->items().size()) != layers) reject(name, "must list one width per layer");
  std::vector<int> out;
  for (const auto& item : f->items()) {
    if (!item.is_number()) reject(name, "non-numeric element");
    const int64_t b = item.as_int();
    if (static_cast<double>(b) != item.as_double() || b < 2 || b > 8)
      reject(name, "an EXL3 width must be an integer from 2 to 8");
    out.push_back(static_cast<int>(b));
  }
  return out;
}

int width(const minijson::Value& widths, std::string_view field) {
  const minijson::Value* f = present(widths, field);
  const std::string name = "quantization_config.widths." + std::string(field);
  if (!f) reject(name, "missing");
  if (!f->is_number()) reject(name, "not a number");
  const int64_t b = f->as_int();
  if (static_cast<double>(b) != f->as_double() || b < 2 || b > 8) reject(name, "an EXL3 width must be an integer from 2 to 8");
  return static_cast<int>(b);
}

// One width for every layer, or a list of one a layer.
std::vector<int> width_or_list(const minijson::Value& widths, std::string_view field, int layers) {
  const minijson::Value* f = present(widths, field);
  if (f && f->is_array()) return width_list(widths, field, layers);
  return std::vector<int>(static_cast<size_t>(layers), width(widths, field));
}

void parse_expert_rows(const minijson::Value& widths, std::string_view field, const ErgoConfig& c,
                       std::vector<int>& uniform, std::vector<std::vector<int>>& mixed) {
  const auto* rows = present(widths, field);
  const std::string name = "quantization_config.widths." + std::string(field);
  if (!rows || !rows->is_array() || rows->items().size() != static_cast<size_t>(c.num_hidden_layers))
    reject(name, "expected one entry per layer");
  uniform.resize(c.num_hidden_layers);
  mixed.resize(c.num_hidden_layers);
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    const auto& row = rows->items()[l];
    if (!c.is_moe_layer(l)) {
      if (!row.is_null()) reject(name, "expected null for a dense layer");
      continue;
    }
    if (!row.is_array() || row.items().size() != static_cast<size_t>(c.num_experts))
      reject(name, std::format("layer {} must list one width per expert", l));
    std::vector<int> bits;
    for (const auto& v : row.items()) {
      if (!v.is_number() || !(v.as_double() == 2 || v.as_double() == 3 || v.as_double() == 4))
        reject(name, std::format("unsupported width at layer {}, expert {} (expected 2, 3 or 4)", l, bits.size()));
      bits.push_back(static_cast<int>(v.as_int()));
    }
    if (std::all_of(bits.begin(), bits.end(), [&](int b) { return b == bits.front(); }))
      uniform[l] = bits.front();
    else
      mixed[l] = std::move(bits);
  }
}

void parse_quantization(const minijson::Value& root, ErgoConfig& c) {
  const minijson::Value* qc = present(root, "quantization_config");
  if (!qc)
    reject("quantization_config",
           "missing: this family serves the EXL3 trellis packs (quant_method exl3, layout ergoq-1 or ergoq-2). The BF16, "
           "MXFP8 and MXFP4 releases are not implemented");
  if (!qc->is_object()) reject("quantization_config", "not an object");
  if (const std::string method = optional_string(*qc, "quant_method", ""); method != "exl3")
    reject("quantization_config.quant_method", "only exl3 is implemented, got '" + method + "'");
  if (const std::string book = optional_string(*qc, "codebook", ""); book != "mul1")
    reject("quantization_config.codebook", "only the mul1 codebook is implemented, got '" + book + "'");
  const std::string layout = optional_string(*qc, "layout", "");
  c.exact_top = layout == "ergoq-2";
  if (!c.exact_top && layout != "ergoq-1")
    reject("quantization_config.layout", "expected ergoq-1 or ergoq-2, got '" + layout + "'");
  const minijson::Value* widths = present(*qc, "widths");
  if (!widths || !widths->is_object()) reject("quantization_config.widths", "missing");
  c.dense_layer_bits = width_or_list(*widths, "dense", c.num_hidden_layers);
  if (c.exact_top) {
    if (optional_string(*qc, "top_layout", "") != "exact_exponents_v1")
      reject("quantization_config.top_layout", "expected exact_exponents_v1");
    if (optional_string(*qc, "embedding", "") != "fp32_exact")
      reject("quantization_config.embedding", "expected fp32_exact");
    if (optional_string(*qc, "head_format", "") != "bf16_exact")
      reject("quantization_config.head_format", "expected bf16_exact");
    for (const auto* entry : {present(*widths, "head"), present(*qc, "head_bits")})
      if (!entry || !entry->is_number() || entry->as_double() != 16)
        reject("quantization_config.widths.head", "both head widths must be 16");
    if (c.hidden_size % 256 != 0) reject("hidden_size", "exponent coding needs whole blocks of 256 values per row");
    for (int l = c.num_dense_blocks; l < c.num_hidden_layers; ++l)
      if (c.dense_bits(l) != 5 && c.dense_bits(l) != 6)
        reject("quantization_config.widths.dense", "the shared expert requires 5 or 6 bits");
    c.head_bits = 16;
    parse_expert_rows(*widths, "expert_up", c, c.expert_up_bits, c.mixed_up);
    parse_expert_rows(*widths, "expert_down", c, c.expert_down_bits, c.mixed_down);
    return;
  }
  c.head_bits = width(*widths, "head");
  c.expert_up_bits = width_list(*widths, "expert_up", c.num_hidden_layers);
  c.expert_down_bits = width_list(*widths, "expert_down", c.num_hidden_layers);
}

}  // namespace

ErgoConfig ErgoConfig::parse(const minijson::Value& root) {
  if (!root.is_object()) throw std::runtime_error("Ergo config: root is not an object");
  if (const std::string type = optional_string(root, "model_type", "ergo"); type != "ergo")
    reject("model_type", "expected 'ergo', got '" + type + "'");
  ErgoConfig c;
  c.hidden_size = positive(root, "hidden_size");
  c.vocab_size = positive(root, "vocab_size");
  c.num_hidden_layers = positive(root, "num_hidden_layers");
  c.num_attention_heads = positive(root, "num_attention_heads");
  c.num_key_value_heads = positive(root, "num_key_value_heads");
  c.head_dim = static_cast<int>(optional_int(root, "head_dim", c.hidden_size / c.num_attention_heads));
  if (c.head_dim != 128) reject("head_dim", "the attention kernels implement 128-wide heads");
  if (c.num_attention_heads * c.head_dim != c.hidden_size)
    reject("num_attention_heads", "num_attention_heads x head_dim must equal hidden_size (the release's attention)");
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    reject("num_key_value_heads", "must divide num_attention_heads");
  if (c.hidden_size % 128 != 0) reject("hidden_size", "must be a multiple of 128 (the EXL3 rotation block)");
  if (c.vocab_size % 128 != 0) reject("vocab_size", "must be a multiple of 128 (the EXL3 head's rotation block)");

  const double eps = optional_double(root, "rms_norm_eps", 1e-12);
  if (!(eps > 0.0)) reject("rms_norm_eps", "must be positive");
  c.rms_norm_eps = static_cast<float>(eps);
  c.max_position_embeddings = optional_int(root, "max_position_embeddings", 524288);
  if (c.max_position_embeddings <= 0) reject("max_position_embeddings", "must be positive");
  c.rope_theta = parse_rope_theta(root);

  // The window: the released configs name it local_attention_window,
  // Transformers' attribute is sliding_window.
  int64_t window = optional_int(root, "local_attention_window", 0);
  if (window == 0) window = optional_int(root, "sliding_window", 512);
  if (window <= 0 || window > (1 << 20)) reject("local_attention_window", "must be a positive token count");
  c.local_attention_window = static_cast<int>(window);
  c.global_attention_every_n_layers = static_cast<int>(optional_int(root, "global_attention_every_n_layers", 4));
  if (c.global_attention_every_n_layers < 1) reject("global_attention_every_n_layers", "must be at least 1");
  if (present(root, "global_attention_scale"))
    reject("global_attention_scale",
           "a full-layer attention scale is not implemented (the released checkpoints set none)");

  c.num_dense_blocks = static_cast<int>(optional_int(root, "num_dense_blocks", 1));
  if (c.num_dense_blocks < 0 || c.num_dense_blocks > c.num_hidden_layers)
    reject("num_dense_blocks", "must be within the layer count");
  c.first_dense_intermediate_size = static_cast<int>(optional_int(root, "first_dense_intermediate_size", 32768));
  c.moe_intermediate_size = static_cast<int>(optional_int(root, "moe_intermediate_size", 4096));
  c.shared_intermediate_size = static_cast<int>(optional_int(root, "shared_intermediate_size", 8192));
  c.num_experts = static_cast<int>(optional_int(root, "num_experts", 256));
  c.num_experts_per_tok = static_cast<int>(optional_int(root, "num_experts_per_tok", 8));
  for (const auto& [name, v] : {std::pair<const char*, int>{"first_dense_intermediate_size", c.first_dense_intermediate_size},
                                {"moe_intermediate_size", c.moe_intermediate_size},
                                {"shared_intermediate_size", c.shared_intermediate_size}})
    if (v <= 0 || v % 128 != 0) reject(name, "must be a positive multiple of 128 (the EXL3 rotation block)");
  if (c.num_experts <= 0) reject("num_experts", "must be positive");
  if (c.num_experts_per_tok <= 0 || c.num_experts_per_tok > c.num_experts)
    reject("num_experts_per_tok", "must be within the expert count");
  c.moe_routed_scaling_factor = optional_double(root, "moe_routed_scaling_factor", std::sqrt(8.0));
  if (!(c.moe_routed_scaling_factor > 0.0)) reject("moe_routed_scaling_factor", "must be positive");

  // The release's fixed choices: named so that a checkpoint of another
  // variant is refused instead of served with this one's arithmetic.
  if (!optional_bool(root, "moe_expert_output_rms_norm", true))
    reject("moe_expert_output_rms_norm", "the engine implements the per-expert output RMSNorm (true)");
  if (const std::string m = optional_string(root, "moe_routing_method", "sigmoid_topk"); m != "sigmoid_topk")
    reject("moe_routing_method", "only sigmoid_topk is implemented, got '" + m + "'");
  if (optional_int(root, "moe_latent_size", 0) != 0) reject("moe_latent_size", "a latent MoE is not implemented");
  if (optional_bool(root, "tie_word_embeddings", false))
    reject("tie_word_embeddings", "tied embeddings are not implemented (the release has its own head)");
  check_layer_list(root, "layer_types", c.num_hidden_layers,
                   [&](int l) { return c.is_full_layer(l) ? "full_attention" : "sliding_attention"; });
  check_layer_list(root, "mlp_layer_types", c.num_hidden_layers,
                   [&](int l) { return c.is_moe_layer(l) ? "sparse" : "dense"; });

  if (const minijson::Value* eos = present(root, "eos_token_id")) {
    if (eos->is_number()) {
      c.eos_token_ids.push_back(eos->as_int());
    } else if (eos->is_array()) {
      for (const auto& item : eos->items()) {
        if (!item.is_number()) reject("eos_token_id", "non-numeric element");
        c.eos_token_ids.push_back(item.as_int());
      }
    } else {
      reject("eos_token_id", "must be a number or a list of numbers");
    }
  }
  for (int64_t id : c.eos_token_ids)
    if (id < 0 || id >= c.vocab_size) reject("eos_token_id", "out of the vocabulary");
  c.bos_token_id = optional_int(root, "bos_token_id", -1);
  c.pad_token_id = optional_int(root, "pad_token_id", -1);

  parse_quantization(root, c);
  return c;
}

ErgoConfig ErgoConfig::from_json_file(const std::string& path) {
  const std::string text = read_file(path);
  const auto parsed = minijson::parse(text);
  return parse(parsed.root);
}

ErgoConfig ErgoConfig::from_checkpoint_dir(const std::string& dir) {
  return from_json_file((std::filesystem::path(dir) / "config.json").string());
}

MoeConfig ErgoConfig::router_config(int local_inter) const {
  MoeConfig m;
  m.hidden = hidden_size;
  m.inter = local_inter;
  m.n_experts = num_experts;
  m.top_k = num_experts_per_tok;
  m.n_shared_experts = 0;
  m.routed_scaling_factor = static_cast<float>(moe_routed_scaling_factor);
  m.norm_topk_prob = true;
  m.router_mode = MoeRouterMode::SigmoidBias;
  return m;
}

}  // namespace dgpp
