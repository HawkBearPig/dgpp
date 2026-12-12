// Amazon's DSpark draft config for Ergo (models/ergo/dspark.hpp) against the
// published config.json.
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "common/test.hpp"
#include "engine/decode_outputs.hpp"
#include "models/ergo/dspark.hpp"

namespace {
std::string source() {
  std::ifstream in(DGPP_SOURCE_DIR "/tests/data/ergo/dspark_config.json");
  if (!in) throw std::runtime_error("Ergo DSpark fixture missing");
  return {(std::istreambuf_iterator<char>(in)), {}};
}
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
auto parse(const std::string& text) { return dgpp::ergo_dspark_config(dgpp::minijson::parse(text).root); }
void rejects(const std::string& from, const std::string& to, const std::string& field) {
  auto text = source();
  const auto at = text.find(from);
  require(at != std::string::npos, "missing substitution");
  text.replace(at, from.size(), to);
  try {
    (void)parse(text);
  } catch (const std::invalid_argument& e) {
    require(std::string(e.what()).find(field) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted an invalid Ergo DSpark " + field);
}
}  // namespace

DGPP_TEST(ergo_dspark_config_release) {
  const auto c = parse(source());
  require(c.backbone == dgpp::DFlash2Config::Backbone::DSparkQwen3, "the plain Qwen3 DSpark backbone");
  require(c.hidden_size == 8192 && c.vocab_size == 262144 && c.num_hidden_layers == 5, "backbone geometry");
  require(c.num_attention_heads == 64 && c.num_key_value_heads == 8 && c.head_dim == 128, "attention geometry");
  require(c.intermediate_size == 16384 && c.conv_taps == 0, "a dense MLP without convolutions");
  require(c.sliding_window == 32768 && c.max_position_embeddings == 1048576, "window and position limit");
  require(c.selector_rank == 256 && c.mask_token_id == 4 && c.sample_from_anchor, "Markov rank, mask token, anchor row");
  // The checkpoint's block of 8 proposals meets the verify pass's row bound.
  require(c.drafts() == dgpp::kSpecRows - 1 && c.query_rows() == dgpp::kSpecRows - 1, "seven proposals from seven rows");
  require(c.target_layer_ids == std::vector<int>({1, 16, 31, 46, 61}), "tap layers in the projection's order");
  require(c.tp_divisible(4), "the heads and MLP rows divide across four ranks");
  require(c.block_causal, "sliding layers are decoder layers: a causal block");
  dgpp::DFlash2TargetShape target{8192, 262144, 64, 1048576};
  c.validate_against(target);
}

DGPP_TEST(ergo_dspark_config_rejects_other_recipes) {
  rejects("\"DSparkDraftModel\"", "\"DFlashDraftModel\"", "architectures");
  rejects("\"markov_head_type\": \"vanilla\",\n    \"markov_rank\"", "\"markov_head_type\": \"gated\",\n    \"markov_rank\"",
          "markov_head_type");
  rejects("\"projector_type\": \"dspark\"", "\"projector_type\": \"mlp\"", "projector_type");
  rejects("\"hidden_act\": \"silu\"", "\"hidden_act\": \"gelu\"", "hidden_act");
  rejects("\"head_dim\": 128", "\"head_dim\": 64", "head_dim");
}

namespace {
// The fixture with its draft_vocab_size line replaced: a quantized pack adds
// an "exl3" object, and a pack with its own head also names the head's rows.
std::string pack(const std::string& line) {
  auto text = source();
  const std::string from = "\"draft_vocab_size\": 262144";
  const auto at = text.find(from);
  require(at != std::string::npos, "the fixture names draft_vocab_size");
  text.replace(at, from.size(), line);
  return text;
}
void pack_rejects(const std::string& line, const std::string& field) {
  try {
    (void)parse(pack(line));
  } catch (const std::invalid_argument& e) {
    require(std::string(e.what()).find(field) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted an invalid Ergo DSpark pack: " + field);
}
const char* const kWidths = "\"exl3\": {\"qkv\": 5, \"o\": 4, \"gate\": 4, \"up\": 4, \"down\": 3, \"fc\": 6";
}  // namespace

DGPP_TEST(ergo_dspark_config_exl3_pack) {
  require(!parse(source()).exl3_pack() && !parse(source()).own_head(), "the published checkpoint is bf16");
  const auto c = parse(pack(std::string("\"draft_vocab_size\": 262144, ") + kWidths + "}"));
  require(c.exl3_pack() && !c.own_head(), "a quantized pack through the target's head");
  require(c.exl3.qkv == 5 && c.exl3.o == 4 && c.exl3.gate == 4 && c.exl3.up == 4 && c.exl3.down == 3 && c.exl3.fc == 6,
          "a width a matrix class");
  const auto h = parse(pack(std::string("\"draft_vocab_size\": 152064, ") + kWidths + ", \"head\": 4}"));
  require(h.exl3_pack() && h.own_head() && h.exl3.head == 4 && h.draft_vocab_size == 152064, "a pack with its own head");
  require(h.head_slice(1, 4) == std::pair{38016, 38016} && h.vocab_size == 262144, "equal four-way head slices");
  int next = 0;
  for (int rank = 0; rank < 5; ++rank) {
    const auto [begin, count] = h.head_slice(rank, 5);
    require(begin == next && count == (rank < 3 ? 238 : 237) * 128, "five contiguous whole-block head slices");
    next += count;
  }
  require(next == h.draft_vocab_size, "five ranks cover every draft row exactly once");
}

DGPP_TEST(ergo_dspark_config_rejects_bad_packs) {
  pack_rejects("\"draft_vocab_size\": 152064", "draft_vocab_size");                                  // rows without a head
  pack_rejects(std::string("\"draft_vocab_size\": 262144, ") + kWidths + ", \"head\": 4}", "head");  // a head without rows
  pack_rejects(std::string("\"draft_vocab_size\": 152000, ") + kWidths + ", \"head\": 4}", "draft_vocab_size");
  pack_rejects("\"draft_vocab_size\": 262144, \"exl3\": {\"qkv\": 7, \"o\": 4, \"gate\": 4, \"up\": 4, \"down\": 4, \"fc\": 4}",
               "qkv");
  pack_rejects("\"draft_vocab_size\": 262144, \"exl3\": {\"qkv\": 4, \"o\": 4, \"gate\": 4, \"up\": 4, \"fc\": 4}", "down");
}
