#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

#include "common/test.hpp"
#include "loaders/architecture.hpp"
#include "models/glm/config.hpp"
#include "models/hy41/config.hpp"
#include "models/hy41/verify.hpp"

namespace {
void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

std::string fixture(bool nvfp4 = false) {
  std::ifstream in(DGPP_SOURCE_DIR "/tests/data/hy41_tiny_config.json");
  check(in.good(), "Hy4.1 test configuration missing");
  std::string s(std::istreambuf_iterator<char>{in}, {});
  if (nvfp4) {
    std::ifstream q(DGPP_SOURCE_DIR "/tests/data/hy41_tiny_nvfp4.json");
    check(q.good(), "Hy4.1 test quantization missing");
    const std::string quant(std::istreambuf_iterator<char>{q}, {});
    s.insert(s.find('{') + 1, R"("quantization_config":)" + quant + ",");
  }
  return s;
}

template <typename F>
void refuses(F fn, const std::string& field) {
  try {
    fn();
  } catch (const std::exception& e) {
    check(std::string(e.what()).find(field) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("expected rejection of " + field);
}
}  // namespace

DGPP_TEST(hy41_dfly_scalar_verify_selection) {
  using Policy = dgpp::hy41::VerifyPolicy;
  const float conf[] = {2.f, 1.f, .5f};
  const float gaps[] = {0.f, 0.f, 0.f}, strong[] = {50.f, 50.f, 50.f};
  const float stale[] = {-1.f, 2.f, 3.f};
  const float invalid[] = {0.f, std::numeric_limits<float>::infinity(), 0.f};
  auto choose = [&](const float* input, int remaining, int avail = 3, double floor = 1. / 34.) {
    return Policy::scalar(conf, input, avail, remaining, 26., 8., floor);
  };
  check(choose(gaps, 90) == 1 && choose(strong, 90) == 3, "shard winners change depth");
  check(choose(strong, 90, 2) == 2 && choose(gaps, 90, 0) == 0, "available drafts");
  check(choose(strong, 10, 3, 1.) == 0 && choose(strong, 2, 3, 1.) == 0, "reservation");
  check(choose(gaps, 3) == 2 && choose(strong, 1) == 0, "finish within remaining budget");
  check(choose(nullptr, 9) == -1 && choose(stale, 9) == -1 && choose(invalid, 9) == -1 &&
            choose(gaps, 0) == -1, "fall back without a complete observation");
}

DGPP_TEST(hy41_nvfp4_greedy_evidence_and_feedback) {
  using Policy = dgpp::hy41::VerifyPolicy;
  const float conf[] = {1.f, 1.f, 1.f};
  int32_t ids[] = {4, 8, 12};
  dgpp::hy41::DraftEvidence scores[3] = {};
  std::array<dgpp::VerifyPrediction, 3> forecast{};
  check(Policy::scalar_with_evidence(conf, scores, ids, 3, {10}, 0., 8., 1. / 8., forecast) == -1,
        "a zero base price falls back without dividing by zero");
  auto choose = [&](int remaining, double offset = 0., double floor = 1. / 34.) {
    forecast = {};
    dgpp::VerifyProgress progress{remaining};
    progress.logit_offset = offset;
    return Policy::scalar_with_evidence(conf, scores, ids, 3, progress, 26., 8., floor, forecast);
  };
  check(choose(50, -5.) == 0 && choose(50, 5.) == 3, "reply-specific calibration");
  for (auto& s : scores) s = {0.f, -8.f, -2.f};
  check(choose(50) == 0 && forecast[0].id == 4, "retain even a skipped prediction");
  const int32_t bonus[] = {4};
  double offset = 0.;
  ids[0] = 5;
  Policy::observe(forecast, bonus, offset);
  check(offset > .09 && offset < .1, "label the skipped proposal before its mirror is overwritten");
  for (auto& s : scores) s = {12.f, 12.f, 12.f};
  check(choose(50) == 3 && choose(50, 0., 1.) == 0, "rate reservation");
  check(choose(1) == 0 && choose(2) == 1 && forecast[1].id == -1, "preserve the last target token");
  scores[1].log_odds = std::numeric_limits<float>::quiet_NaN();
  check(choose(50) == -1 && forecast[0].id == -1, "invalid evidence cannot train the next pass");
  forecast = {{{4, .5}, {8, .25}, {12, .75}}};
  const int32_t picks[] = {4, 9, 12};
  offset = .5;
  Policy::observe(forecast, picks, offset);
  check(std::abs(offset - .52) < 1.e-10, "stop feedback at the first mismatch");
  dgpp::VerifyProgress slot{50};
  slot.logit_offset = offset;
  slot = {12};
  check(slot.logit_offset == 0., "physical slot reuse clears reply feedback");
}

DGPP_TEST(hy41_dfly_packed_verify_selection) {
  using Policy = dgpp::hy41::VerifyPolicy;
  check(Policy::enabled(4, 8, 3) && !Policy::enabled(2, 8, 3) && !Policy::enabled(4, 8, 5) &&
            !Policy::enabled(4, 16, 3),
        "calibrated geometry");
  const float certain[] = {80.f, 80.f, 80.f};
  const float uncertain[] = {0.f, 0.f, 0.f};
  const float invalid[] = {std::numeric_limits<float>::quiet_NaN(), 80.f, 80.f};
  const float* conf[] = {certain, certain};
  const int options[] = {0, 1, 2, 4, 6};
  int avail[] = {3, 3}, depths[] = {-1, -1};
  double priority[] = {1., 1.};
  auto choose = [&](std::span<const int> choices, double floor = 0.) {
    int i = Policy::choose(2, choices, conf, avail, priority, 26., 8., floor, depths);
    check(choices[i] == depths[0] + depths[1], "recorded total matches chosen prefixes");
    return choices[i];
  };
  check(choose(options) == 6 && depths[0] == 3 && depths[1] == 3, "full block");
  check(choose(options, 1.) == 0, "reservation can rule out the extra rows");
  const int sparse[] = {0, 2};
  check(choose(sparse) == 2 && depths[0] == 2, "equal prefixes choose lower slot");
  priority[0] = .5;
  priority[1] = 1.5;
  check(choose(sparse) == 2 && depths[1] == 2, "progress weights change the allocator");
  avail[1] = 1;
  check(choose(options) == 4 && depths[0] == 3 && depths[1] == 1, "output budget");
  avail[0] = 0;
  check(choose(sparse) == 0, "never fill a graph with unavailable drafts");
  avail[0] = avail[1] = 3;
  conf[0] = invalid;
  conf[1] = uncertain;
  check(choose(options) == 0, "invalid and low confidence");
}

DGPP_TEST(hy41_config_architecture_and_geometry) {
  const auto s = fixture();
  const auto doc = dgpp::minijson::parse_document(s);
  const auto detected = dgpp::detect_architecture(doc.root);
  check(detected == dgpp::ModelArchitecture::Hy41Flash, "conditional class");
  check(std::string(dgpp::model_architecture_name(detected)) == "hy_v4_flash", "architecture name");
  const auto by_type = dgpp::minijson::parse(R"({"model_type":"hy_v4_flash"})");
  check(dgpp::detect_architecture(by_type.root) == detected, "model_type fallback");
  const auto c = dgpp::Hy41TextConfig::parse(doc.root);
  check(!c.nvfp4_experts && !c.mmap_engram, "default BF16 resident configuration");
  check(!c.is_swa_layer(0) && !c.is_swa_layer(1) && c.is_swa_layer(2), "hybrid attention order");
  check(!c.is_moe_layer(0) && c.is_moe_layer(1), "dense / latent MoE");
  check(c.engram_vocab[0][0] == 0 && c.engram_vocab[1][0] == 101 && c.engram_vocab[1][8] == 139 &&
            c.engram_vocab[1][15] == 179 && c.engram_vocab[2][0] == 0,
        "one-based Engram vocabulary");
  check(c.rope_theta == 1e7f && c.swa_rope_theta == 1e4f, "independent RoPE bases");
  check(c.routed_scaling_factor == 3.998f && c.swiglu_limit == 10.0f, "routing scales");
}

DGPP_TEST(hy41_config_modelopt_nvfp4) {
  const auto s = fixture(true);
  const auto doc = dgpp::minijson::parse_document(s);
  check(dgpp::detect_architecture(doc.root) == dgpp::ModelArchitecture::Hy41Flash,
        "NVFP4 architecture");
  auto c = dgpp::Hy41TextConfig::parse(doc.root);
  check(c.nvfp4_experts && !c.mmap_engram && !c.is_moe_layer(0) && c.is_moe_layer(1),
        "only routed experts selected by checkpoint");
  c.enable_dfly(3);
  check(c.dfly_layers == std::vector<int>({0, 1}) && c.engram_vocab[1][15] == 179,
        "DFly and Engram geometry retained");
}

DGPP_TEST(hy41_config_rejects_incompatible_formats) {
  auto source = fixture();
  auto invalid = [&](std::string before, std::string after, std::string field) {
    auto text = source;
    const auto pos = text.find(before);
    check(pos != std::string::npos, "fixture missing " + before);
    text.replace(pos, before.size(), after);
    refuses([&] { dgpp::Hy41TextConfig::parse(dgpp::minijson::parse_document(text).root); }, field);
  };
  invalid(R"("bfloat16")", R"("float16")", "dtype");
  invalid(R"("text_config":)", R"("quantization_config": {}, "text_config":)", "quant_method");
  invalid(R"("kv_lora_rank": 128)", R"("kv_lora_rank": 256)", "kv_lora_rank");
  invalid(R"("hc_mult": 4)", R"("hc_mult": 4.5)", "hc_mult");
  invalid(R"("index_topk": 16)", R"("index_topk": 15)", "index_topk");
  invalid(R"("use_mla": true)", R"("use_mla": false)", "use_mla");
  invalid(R"("num_experts_per_tok": 4)", R"("num_experts_per_tok": 17)", "num_experts_per_tok");
  invalid(R"("engram_seed": 0)", R"("engram_seed": 1)", "engram_seed");
  invalid("179", "0", "engram_layer_head_vocab_sizes");
  invalid(R"("2": [)", R"("1": [)", "engram_layer_head_vocab_sizes");
  invalid(R"("deepseek_sparse_attention",)", R"("sliding_attention",)", "layer_types");
  invalid(R"("tie_word_embeddings": false)", R"("tie_word_embeddings": true)",
          "tie_word_embeddings");
  invalid(R"("text_config":)", R"("vision_config": {}, "text_config":)", "hidden_size");
  source = fixture(true);
  invalid("modelopt", "compressed-tensors", "quant_method");
  invalid("NVFP4", "W4A16_NVFP4", "quant_algo");
  invalid("calibrated", "dynamic", "input_scale_policy");
  invalid(R"("group_size": 16)", R"("group_size": 32)", "group_size");
  invalid(R"("four_over_six": false)", R"("four_over_six": true)", "four_over_six");
  invalid(R"("dynamic": false)", R"("dynamic": true)", "dynamic");
  invalid(R"("num_bits": 4)", R"("num_bits": 8)", "num_bits");
  invalid(R"("kv_cache_quant_algo": null)", R"("kv_cache_quant_algo": "FP8")", "kv_cache");
  invalid(R"("text_config": {)", R"("text_config": {"quantization_config": {},)",
          "text_config.quantization_config");
}

DGPP_TEST(hy41_generation_unlimited_top_k) {
  using Defaults = dgpp::GlmGenerationDefaults;
  const auto gen =
      dgpp::minijson::parse(R"({"top_k":-1,"temperature":0.9,"top_p":1,"eos_token_id":120025})");
  const auto settings = Defaults::parse(gen.root, 120832, true);
  check(settings.top_k == 0 && settings.temperature == 0.9f && settings.effective_top_p() == 1.0f &&
            settings.effective_eos_token_ids({}) == std::vector<int64_t>{120025},
        "HY generation defaults");
  refuses([&] { Defaults::parse(gen.root, 120832); }, "top_k");
  refuses([] { Defaults::parse(dgpp::minijson::parse(R"({"top_k":-2})").root, 120832, true); },
          "top_k");
}

DGPP_TEST(hy41_dfly_contract) {
  auto s = fixture();
  auto c = dgpp::Hy41TextConfig::parse(dgpp::minijson::parse(s).root);
  check(c.dfly_depth == 0 && c.dfly_layers == std::vector<int>({0, 1}), "draft must be opt-in");
  c.enable_dfly(7);
  check(c.dfly_depth == 7, "full block");
  refuses([&] { c.enable_dfly(0); }, "mtp_depth");
  refuses([&] { c.enable_dfly(8); }, "mtp_depth");
  const auto pos = s.find('1', s.find("\"dfly_target_index_layer\""));
  s[pos] = '2';
  refuses([&] { dgpp::Hy41TextConfig::parse(dgpp::minijson::parse(s).root); },
          "dfly_target_index_layer");
}
