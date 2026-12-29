#include "loaders/architecture.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace dgpp {

ModelArchitecture detect_architecture(const minijson::Value& root) {
  if (!root.is_object())
    throw std::runtime_error("config.json: root is not an object");
  // The consolidated Mistral release has no Transformers class name.
  if (!root.find("architectures") && !root.find("model_type") && root.find("gdp") &&
      root.find("hybrid_layer_pattern") && root.find("dsa") && root.find("moe") &&
      root.find("dim") && root.find("n_layers")) {
    const auto dim = root.at("dim").as_int();
    const auto layers = root.at("n_layers").as_int();
    if (dim == 5632 && layers == 92) return ModelArchitecture::NemoChonkFlash;
    if (dim == 3072 && layers == 72) return ModelArchitecture::NemoChonkNano;
  }
  std::string arch;
  if (const minijson::Value* a = root.find("architectures")) {
    if (!a->is_array() || a->items().empty() || !a->items()[0].is_string())
      throw std::runtime_error("config.json: architectures must be a non-empty string array");
    arch = std::string(a->items()[0].as_string());
  }
  std::string type;
  if (const minijson::Value* t = root.find("model_type"))
    if (t->is_string()) type = std::string(t->as_string());
  // Full GLM-5.3 (2026-09-12) is `GlmMoeDsaForCausalLM` / `glm_moe_dsa`;
  // the Flash checkpoint's class starts with `Glm5` (its model_type is
  // `glm5_next`, an older release wrote `glm_moe_dsa` there too, which is
  // why the class name is read first).
  if (type == "glm_loop" && (arch.empty() || arch == "GlmLoopForConditionalGeneration"))
    return ModelArchitecture::GlmMoeDsa;
  if (arch.rfind("GlmMoeDsa", 0) == 0 || (arch.empty() && type == "glm_moe_dsa"))
    return ModelArchitecture::GlmMoeDsa;
  if (arch.rfind("Glm5", 0) == 0 || (arch.empty() && type == "glm5_next"))
    return ModelArchitecture::Glm5;
  // Qwen4-35B-A3B (2026-12-04): `Qwen4MoeForConditionalGeneration` /
  // `qwen4_moe` — the qwen4_exp text stack (Gated DeltaNet, QSA, the gated
  // residual, the n-gram PLE, the MTP block) at its own geometry; the
  // class is read first because its text_config says `qwen4_moe_text`.
  if (arch.rfind("Qwen4Moe", 0) == 0 || (arch.empty() && type == "qwen4_moe"))
    return ModelArchitecture::Qwen4Moe;
  if (arch.rfind("Qwen4Exp", 0) == 0 || (arch.empty() && type == "qwen4_exp"))
    return ModelArchitecture::Qwen4Exp;
  if (arch.rfind("Glm4Moe", 0) == 0 || (arch.empty() && type == "glm4_moe"))
    return ModelArchitecture::Glm4Moe;
  // DeepSeek-V4.1-Flash (2026-09-13, docs/deepseek_v41_flash_plan.md):
  // `DeepseekV41ForCausalLM` / `deepseek_v41` (its text_config's type is
  // `deepseek_v41_text`).
  if (arch.rfind("DeepseekV41", 0) == 0 || (arch.empty() && type == "deepseek_v41"))
    return ModelArchitecture::DeepseekV41;
  // DeepSeek-V4-Flash (the 0731 release, 2026-10-01): `DeepseekV4ForCausalLM`
  // / `deepseek_v4` — a flat config, not V4.1's nested text_config.
  if (arch.rfind("DeepseekV4For", 0) == 0 || (arch.empty() && type == "deepseek_v4"))
    return ModelArchitecture::DeepseekV4;
  // MiMo-V2.6-Flash (2026-09-22, docs/mimo_v26_flash_plan.md):
  // `MiMoV2ForCausalLM` / `mimo_v2`.
  if (arch.rfind("MiMoV2", 0) == 0 || (arch.empty() && type == "mimo_v2"))
    return ModelArchitecture::MimoV2;
  // Qwen3.8-27B (2026-09-27): `Qwen3_5ForConditionalGeneration` / `qwen3_5`
  // (its text_config's type is `qwen3_5_text`).
  if (arch.rfind("Qwen3_5", 0) == 0 || (arch.empty() && type == "qwen3_5"))
    return ModelArchitecture::Qwen3_5;
  // Dory1.0-4B (2026-10-16, docs/dory_plan.md): `DoryForCausalLM` /
  // `dory` — a looped normalized GPT, single rank (no TP slices).
  if (arch.rfind("Dory", 0) == 0 || (arch.empty() && type == "dory"))
    return ModelArchitecture::Dory;
  if (arch == "MuseGlimmerForConditionalGeneration" || (arch.empty() && type == "muse_glimmer"))
    return ModelArchitecture::MuseGlimmer;
  // Flint (2026-10-22, docs/flint_plan.md): `FlintForCausalLM` / `flint`.
  if (arch.rfind("Flint", 0) == 0 || (arch.empty() && type == "flint"))
    return ModelArchitecture::Flint;
  if (arch == "MiniMaxM3SparseForConditionalGeneration" ||
      (arch.empty() && type == "minimax_m3_vl"))
    return ModelArchitecture::MinimaxM3;
  // Inkling 2 Mini (docs/inkling2_mini_plan.md): `Inkling2LoopForConditionalGeneration`
  // / `inkling2_loop`, the looped model. The loop-free `inkling2` checkpoints
  // are another architecture.
  if (arch.rfind("Inkling2Loop", 0) == 0 || (arch.empty() && type == "inkling2_loop"))
    return ModelArchitecture::Inkling2Loop;
  if (arch == "BailingMoeV3VLForConditionalGeneration" || (arch.empty() && type == "bailing_moe_v3_vl"))
    return ModelArchitecture::Ling33;
  if (arch == "HYV4FlashForConditionalGeneration" || (arch.empty() && type == "hy_v4_flash"))
    return ModelArchitecture::Hy41Flash;
  // Amazon Ergo (docs/ergo_plan.md): `ErgoForCausalLM` / `ergo`.
  if (arch.rfind("ErgoFor", 0) == 0 || (arch.empty() && type == "ergo"))
    return ModelArchitecture::Ergo;
  throw std::runtime_error(
      "config.json: unsupported architecture '" + arch + "' (model_type '" + type +
      "'); the engine implements Glm5*, Qwen4Exp*, Qwen4Moe*, Glm4Moe*, GlmMoeDsa*, DeepseekV41*, "
      "DeepseekV4*, MiMoV2*, Qwen3_5*, MuseGlimmer*, Flint*, MiniMaxM3Sparse*, Inkling2Loop*, ErgoFor*, "
      "Dory*, BailingMoeV3VLForConditionalGeneration, HYV4FlashForConditionalGeneration, NemoChonk Flash and Nano");
}

ModelArchitecture detect_architecture_file(const std::string& path) {
  namespace fs = std::filesystem;
  fs::path p(path);
  if (fs::is_directory(p))
    p /= !fs::is_regular_file(p / "config.json") && fs::is_regular_file(p / "params.json")
             ? "params.json" : "config.json";
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f)
    throw std::runtime_error("cannot open config " + p.string() + ": " +
                             std::strerror(errno));
  std::string text;
  char buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
  std::fclose(f);
  const auto parsed = minijson::parse(text);
  return detect_architecture(parsed.root);
}

}  // namespace dgpp
