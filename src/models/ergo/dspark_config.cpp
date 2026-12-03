#include "models/ergo/dspark.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "engine/decode_outputs.hpp"

namespace dgpp {
namespace {

using V = minijson::Value;

[[noreturn]] void bad(std::string_view field, const char* why) {
  throw std::invalid_argument("Ergo DSpark config." + std::string(field) + ": " + why);
}
const V& need(const V& v, std::string_view field) {
  const auto* p = v.find(field);
  if (!p) bad(field, "missing");
  return *p;
}
int integer(const V& v, std::string_view field, int64_t low, int64_t high) {
  const auto& p = need(v, field);
  if (p.kind() != V::Kind::Int || p.as_int() < low || p.as_int() > high) bad(field, "integer outside the supported range");
  return static_cast<int>(p.as_int());
}
double number(const V& v, std::string_view field) {
  const auto& p = need(v, field);
  if (!p.is_number() || !std::isfinite(p.as_double()) || p.as_double() <= 0) bad(field, "positive finite number required");
  return p.as_double();
}
void word(const V& v, std::string_view field, const char* expected) {
  const auto& p = need(v, field);
  if (!p.is_string() || p.as_string() != expected) bad(field, "unsupported value");
}

}  // namespace

DFlash2Config ergo_dspark_config(const V& root) {
  const auto& arch = need(root, "architectures");
  if (!arch.is_array() || arch.items().size() != 1 || !arch.items()[0].is_string() ||
      arch.items()[0].as_string() != "DSparkDraftModel")
    bad("architectures", "DSparkDraftModel required");
  word(root, "model_type", "qwen3");
  word(root, "hidden_act", "silu");
  const auto& d = need(root, "dflash_config");
  word(d, "projector_type", "dspark");
  word(d, "attention_mode", "gqa");
  word(d, "markov_head_type", "vanilla");

  DFlash2Config c;
  c.backbone = DFlash2Config::Backbone::DSparkQwen3;
  c.conv_taps = 0;
  c.sample_from_anchor = true;
  c.hidden_size = integer(root, "hidden_size", 64, 1 << 20);
  c.vocab_size = integer(root, "vocab_size", 2, 1 << 30);
  c.num_hidden_layers = integer(root, "num_hidden_layers", 1, 64);
  c.num_attention_heads = integer(root, "num_attention_heads", 1, 4096);
  c.num_key_value_heads = integer(root, "num_key_value_heads", 1, c.num_attention_heads);
  c.head_dim = integer(root, "head_dim", 128, 128);
  c.rotary_dim = c.head_dim;
  c.intermediate_size = integer(root, "intermediate_size", 64, 1 << 24);
  c.rms_norm_eps = static_cast<float>(number(root, "rms_norm_eps"));
  c.rope_theta = number(root, "rope_theta");
  c.max_position_embeddings = need(root, "max_position_embeddings").as_int();
  c.sliding_window = integer(root, "sliding_window", 2, 1 << 30);
  if (c.num_attention_heads % c.num_key_value_heads != 0 ||
      c.num_attention_heads * c.head_dim != c.hidden_size)
    bad("num_attention_heads", "the heads must tile the hidden width and group over the key/value heads");
  // The checkpoint's block counts proposals. A pass verifies the pending
  // token and at most kSpecRows - 1 of them.
  const int proposals = std::min(integer(root, "block_size", 1, 64), kSpecRows - 1);
  c.block_size = 1 + proposals;
  c.mask_token_id = integer(d, "mask_token_id", 0, c.vocab_size - 1);
  c.selector_rank = integer(d, "markov_rank", 256, 256);
  c.selector_top_k = 16;
  const auto& taps = need(d, "target_layer_ids");
  if (!taps.is_array() || taps.items().empty() || taps.items().size() > 16) bad("target_layer_ids", "1..16 taps required");
  std::unordered_set<int64_t> seen;
  for (const auto& v : taps.items()) {
    if (v.kind() != V::Kind::Int || v.as_int() < 0 || v.as_int() >= 4096 || !seen.insert(v.as_int()).second)
      bad("target_layer_ids", "distinct target layer indices required");
    c.target_layer_ids.push_back(static_cast<int>(v.as_int()));  // the projection's columns keep this order
  }
  const auto& types = need(root, "layer_types");
  if (!types.is_array() || static_cast<int>(types.items().size()) != c.num_hidden_layers)
    bad("layer_types", "one entry a layer required");
  for (const auto& t : types.items())
    if (!t.is_string() || t.as_string() != "sliding_attention") bad("layer_types", "sliding_attention required");
  // A sliding layer is a decoder layer unless the config says otherwise: a
  // block's row reads the rows before it and itself.
  c.block_causal = true;
  if (const V* causal = root.find("is_causal")) {
    if (causal->kind() != V::Kind::Bool) bad("is_causal", "true or false required");
    c.block_causal = causal->as_bool();
  }
  // A quantized pack names the EXL3 bit width of each matrix class. A pack
  // with its own output head names that head's width and its rows.
  if (const V* x = root.find("exl3")) {
    if (x->kind() != V::Kind::Object) bad("exl3", "an object of bit widths required");
    const auto bits = [&](std::string_view field) {
      const int b = integer(*x, field, 2, 8);
      if (b == 7) bad(field, "bit widths 2, 3, 4, 5, 6 and 8 are served");
      return b;
    };
    c.exl3.qkv = bits("qkv");
    c.exl3.o = bits("o");
    c.exl3.gate = bits("gate");
    c.exl3.up = bits("up");
    c.exl3.down = bits("down");
    c.exl3.fc = bits("fc");
    if (x->find("head")) c.exl3.head = bits("head");
  }
  if (const V* rows = root.find("draft_vocab_size")) {
    if (rows->kind() != V::Kind::Int) bad("draft_vocab_size", "integer required");
    if (rows->as_int() != c.vocab_size) {
      if (c.exl3.head == 0) bad("draft_vocab_size", "a draft vocabulary of its own needs the pack's head (exl3.head)");
      if (rows->as_int() < kExl3Block || rows->as_int() > c.vocab_size || rows->as_int() % kExl3Block != 0)
        bad("draft_vocab_size", "whole 128-row blocks within the target's vocabulary required");
      c.draft_vocab_size = static_cast<int>(rows->as_int());
    }
  }
  if ((c.exl3.head != 0) != c.own_head()) bad("exl3.head", "the pack's head and draft_vocab_size go together");
  return c;
}

DFlash2Config ergo_dspark_config_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::invalid_argument("Ergo DSpark: cannot read " + path);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return ergo_dspark_config(minijson::parse(text).root);
}

}  // namespace dgpp
