// The DFlash2 drafter's config parse: the released checkpoint's values,
// the refusals (v1 drafter, causal layers, unsupported knobs) and the
// cross-checks against the target (widths, taps, block vs window).
#include <stdexcept>
#include <string>

#include "common/test.hpp"
#include "engine/decode_outputs.hpp"
#include "loaders/minijson.hpp"
#include "models/dflash2/dflash2.hpp"

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

// A trimmed fixture of z-lab/Qwen3.8-27B-DFlash2's config.json.
const char* kFixture = R"({
  "architectures": ["DFlash2DraftModel"],
  "model_type": "qwen3",
  "dtype": "bfloat16",
  "hidden_size": 5120,
  "num_hidden_layers": 5,
  "vocab_size": 248320,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "intermediate_size": 17408,
  "rms_norm_eps": 1e-6,
  "rope_parameters": {"rope_type": "default", "rope_theta": 10000000},
  "max_position_embeddings": 262144,
  "use_sliding_window": true,
  "sliding_window": 2048,
  "is_causal": false,
  "tie_word_embeddings": false,
  "dflash_config": {
    "block_size": 8,
    "conv_group_size": 16,
    "conv_kernel_size": 2,
    "mask_token_id": 248070,
    "selector_rank": 256,
    "selector_top_k": 16,
    "target_layer_ids": [5, 19, 33, 47, 61]
  }
})";

dgpp::DFlash2Config parse(const std::string& text) {
  return dgpp::DFlash2Config::parse(dgpp::minijson::parse(text).root);
}

std::string refusal(const std::string& text) {
  try {
    (void)parse(text);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

std::string patched(const std::string& from, const std::string& to) {
  std::string s = kFixture;
  const size_t at = s.find(from);
  require(at != std::string::npos, "patch anchor missing: " + from);
  s.replace(at, from.size(), to);
  return s;
}

dgpp::DFlash2TargetShape target_like() {
  dgpp::DFlash2TargetShape t;
  t.hidden_size = 5120;
  t.vocab_size = 248320;
  t.num_hidden_layers = 64;
  t.context_limit = 262144;
  return t;
}

std::string refusal_against(const dgpp::DFlash2Config& c, const dgpp::DFlash2TargetShape& t) {
  try {
    c.validate_against(t);
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

}  // namespace

DGPP_TEST(dflash2_config_parses_the_release) {
  const auto c = parse(kFixture);
  c.validate_against(target_like());  // must not throw
  require(c.block_size == 8 && c.drafts() == 7 && c.query_rows() == 8, "block");
  require(c.mask_token_id == 248070, "mask token");
  require(c.conv_taps == 2 && c.conv_group_size == 16 && c.conv_groups() == 320, "conv");
  require(c.selector_rank == 256 && c.selector_top_k == 16, "selector");
  require(c.target_layer_ids.size() == 5 && c.fc_in() == 5 * 5120, "taps");
  require(c.num_hidden_layers == 5 && c.kv_row() == 8 * 128 && c.q_row() == 32 * 128, "widths");
  require(c.sliding_window == 2048, "window");
  require(c.rope_theta == 1e7, "theta");
  require(!c.block_causal, "the release drafter is bidirectional");
}

// A causal drafter (incoai/Qwen4-35B-A3B-DFlash2): the block's rows read one
// another as a decoder's sequence. The flag parses and the pair passes.
DGPP_TEST(dflash2_config_reads_the_causal_flag) {
  const auto c = parse(patched("\"is_causal\": false", "\"is_causal\": true"));
  require(c.block_causal, "is_causal true sets the causal block");
  c.validate_against(target_like());  // must not throw
  const auto d = parse(patched("\"selector_top_k\": 16",
                               "\"selector_top_k\": 16, \"causal\": true"));
  require(d.block_causal, "dflash_config.causal sets the causal block");
}

DGPP_TEST(dflash2_config_refuses_the_wrong_checkpoints) {
  require(!refusal(patched("\"architectures\": [\"DFlash2DraftModel\"]",
                           "\"architectures\": [\"DFlashDraftModel\"]"))
               .empty(),
          "DFlash v1 must be refused by name");
  require(!refusal(patched("\"architectures\": [\"DFlash2DraftModel\"]",
                           "\"architectures\": [\"LlamaForCausalLM\"]"))
               .empty(),
          "a foreign architecture must be refused");
  require(!refusal(patched("\"is_causal\": false", "\"is_causal\": \"yes\"")).empty(),
          "a non-boolean is_causal must be refused");
  require(!refusal(patched("\"model_type\": \"qwen3\"", "\"model_type\": \"llama\"")).empty(),
          "a non-qwen3 backbone must be refused");
  require(!refusal(patched("\"conv_kernel_size\": 2", "\"conv_kernel_size\": 4")).empty(),
          "only the 2-tap conv is implemented");
  require(!refusal(patched("\"selector_top_k\": 16", "\"selector_top_k\": 8")).empty(),
          "only top_k 16 is implemented");
  require(!refusal(patched("\"block_size\": 8", "\"block_size\": 1")).empty(), "block_size 1");
  require(!refusal(patched("\"head_dim\": 128", "\"head_dim\": 64")).empty(), "head_dim 64");
  require(!refusal(patched("\"rope_parameters\": {\"rope_type\": \"default\", \"rope_theta\": 10000000}",
                           "\"rope_parameters\": {\"rope_type\": \"yarn\", \"rope_theta\": 10000000}"))
               .empty(),
          "scaled draft rope must be refused");
  require(!refusal(patched("\"mask_token_id\": 248070", "\"mask_token_id\": 248070, \"sample_from_anchor\": true"))
               .empty(),
          "sample_from_anchor must be refused");
}

DGPP_TEST(dflash2_config_cross_checks_the_target) {
  dgpp::DFlash2TargetShape t = target_like();
  auto c = parse(kFixture);
  require(refusal_against(c, t).empty(), "the pair must pass");
  t.hidden_size = 4096;
  require(!refusal_against(c, t).empty(), "width mismatch must be refused");
  t = target_like();
  t.num_hidden_layers = 48;
  require(!refusal_against(c, t).empty(), "a tap past the target stack must be refused");
  t = target_like();
  c.sliding_window = 8;  // a window not covering the block
  require(!refusal_against(c, t).empty(), "block past the window must be refused");
  c = parse(kFixture);
  auto big = parse(patched("\"block_size\": 8",
                           "\"block_size\": " + std::to_string(dgpp::kSpecRows + 1)));
  require(refusal_against(big, target_like()).empty() == false, "an over-deep block must be refused");
}

// A capped target head (incoai/Inkling-2-Mini-DFlash2): the cap and where the
// selector applies it. A checkpoint that names no mode caps a candidate's own
// logit, and one that names no cap applies none.
DGPP_TEST(dflash2_config_reads_the_logit_cap) {
  const auto plain = parse(kFixture);
  require(plain.logit_softcap == 0.0f && !plain.softcap_after_correction, "no cap by default");
  const auto before = parse(patched("\"selector_top_k\": 16", "\"selector_top_k\": 16, \"final_logit_softcapping\": 30.0"));
  require(before.logit_softcap == 30.0f && !before.softcap_after_correction, "a cap without a mode sits before the correction");
  const auto after = parse(patched("\"selector_top_k\": 16",
                                   "\"selector_top_k\": 16, \"final_logit_softcapping\": 30.0, "
                                   "\"selector_softcap_mode\": \"after_correction\""));
  require(after.logit_softcap == 30.0f && after.softcap_after_correction, "the cap on the corrected score");
  require(!refusal(patched("\"selector_top_k\": 16",
                           "\"selector_top_k\": 16, \"final_logit_softcapping\": 30.0, "
                           "\"selector_softcap_mode\": \"sideways\""))
               .empty(),
          "an unknown cap mode must be refused");
  require(!refusal(patched("\"selector_top_k\": 16", "\"selector_top_k\": 16, \"final_logit_softcapping\": -1.0")).empty(),
          "a negative cap must be refused");
  // The Inkling 2 Mini pair: taps named as visits with the visit count for
  // the final-norm output, the padded vocabulary in the token tables.
  std::string text = patched("\"hidden_size\": 5120", "\"hidden_size\": 2304");
  const auto swap = [&](const std::string& from, const std::string& to) {
    const size_t at = text.find(from);
    require(at != std::string::npos, "patch anchor missing: " + from);
    text.replace(at, from.size(), to);
  };
  swap("\"vocab_size\": 248320", "\"vocab_size\": 201024");
  swap("\"mask_token_id\": 248070", "\"mask_token_id\": 200056");
  swap("\"target_layer_ids\": [5, 19, 33, 47, 61]", "\"target_layer_ids\": [5, 23, 41, 48]");
  swap("\"max_position_embeddings\": 262144", "\"max_position_embeddings\": 1048576");
  const auto ink = parse(text);
  dgpp::DFlash2TargetShape t;
  t.hidden_size = 2304;
  t.vocab_size = 201024;
  t.num_hidden_layers = 49;  // 48 visits and the final-norm output
  t.context_limit = 1048576;
  require(refusal_against(ink, t).empty(), "the Inkling 2 Mini pair must pass");
  require(ink.fc_in() == 4 * 2304, "four tapped states");
  t.num_hidden_layers = 48;
  require(!refusal_against(ink, t).empty(), "the final-norm tap needs the host to name it");
}

// The Qwen3.8-Flash-Next target geometry (the 2026-10-20 drafter port):
// the qwen4_exp shape of incoai/Qwen3.8-Flash-Next-DFlash2, through the
// single DFlash2TargetShape cross-check.
DGPP_TEST(dflash2_config_cross_checks_the_flash_next_target) {
  std::string text = patched("\"hidden_size\": 5120", "\"hidden_size\": 2560");
  const size_t at = text.find("\"target_layer_ids\": [5, 19, 33, 47, 61]");
  require(at != std::string::npos, "patch anchor missing: target_layer_ids");
  text.replace(at, std::string("\"target_layer_ids\": [5, 19, 33, 47, 61]").size(),
               "\"target_layer_ids\": [5, 15, 25, 35, 45]");
  const auto c = parse(text);
  dgpp::DFlash2TargetShape t;
  t.hidden_size = 2560;
  t.vocab_size = 248320;
  t.num_hidden_layers = 48;
  t.context_limit = 262144;
  require(refusal_against(c, t).empty(), "the Flash-Next pair must pass");
  auto wide = t;
  wide.hidden_size = 2048;
  require(!refusal_against(c, wide).empty(), "width mismatch must be refused");
  auto short_stack = t;
  short_stack.num_hidden_layers = 45;
  require(!refusal_against(c, short_stack).empty(), "a tap past the target stack must be refused");
  auto small_ctx = t;
  small_ctx.context_limit = 65536;
  require(!refusal_against(c, small_ctx).empty(), "a draft past the target's context must be refused");
}

DGPP_TEST(dflash2_glm_loop_maps_completed_visits) {
  std::string fixture = R"({
    "architectures": ["DFlash2DraftModel"],
    "dtype": "bfloat16", "speculators_model_type": "dflash2",
    "sliding_window_non_causal": true, "block_size": 8,
    "draft_vocab_size": 154880, "mask_token_id": 154856,
    "selector_rank": 256, "selector_top_k": 16,
    "aux_hidden_state_layer_ids": [82, 88, 94, 100, 106],
    "transformer_layer_config": {
      "model_type": "qwen3", "num_hidden_layers": 5, "vocab_size": 154880,
      "hidden_size": 6144, "intermediate_size": 12288, "head_dim": 64,
      "num_attention_heads": 96, "num_key_value_heads": 12,
      "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
      "max_position_embeddings": 1048576, "sliding_window": 2048
    }
  })";
  const auto c = parse(fixture);
  c.validate_against({6144, 154880, 106, 1048576});
  require(c.target_layer_ids == std::vector<int>{81, 87, 93, 99, 105}, "GLM visit mapping");
  require(c.rotary_dim == 64 && c.local_kv_row(4) == 192, "GLM draft geometry");
  require(!refusal_against(c, {6144, 154880, 78, 1048576}).empty(), "physical layer count");
  fixture.replace(fixture.find("106]"), 3, "105");
  require(!refusal(fixture).empty(), "unexpected GLM tap");
}
