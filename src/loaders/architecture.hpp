#pragma once
// Which model family a checkpoint's config.json describes (Q1/Q2,
// 2026-09-09): the apps dispatch on this before parsing a family's config.
// Read from `architectures[0]` (the transformers class name), with
// `model_type` as the cross-check; anything else is refused by name — the
// engine serves the families it implements, it does not guess.
#include <string>

#include "loaders/minijson.hpp"

namespace dgpp {

enum class ModelArchitecture : int {
  Glm5,         // Glm5ForConditionalGeneration / glm5_next (GLM-5.3-Flash)
  Qwen4Exp,     // Qwen4ExpForConditionalGeneration / qwen4_exp (Qwen3.8-Flash-Next)
  Qwen4Moe,     // Qwen4MoeForConditionalGeneration / qwen4_moe (Qwen4-35B-A3B)
  Glm4Moe,      // Glm4MoeForCausalLM / glm4_moe (GLM-4.7, 2026-09-09)
  GlmMoeDsa,    // GlmMoeDsaForCausalLM / glm_moe_dsa (full GLM-5.3, 2026-09-12)
  DeepseekV41,  // DeepseekV41ForCausalLM / deepseek_v41 (DeepSeek-V4.1-Flash, 2026-09-13)
  MimoV2,       // MiMoV2ForCausalLM / mimo_v2 (MiMo-V2.6-Flash, 2026-09-22)
  Qwen3_5,      // Qwen3_5ForConditionalGeneration / qwen3_5 (Qwen3.8-27B, text-only support lands
                // first)
  DeepseekV4,   // DeepseekV4ForCausalLM / deepseek_v4 (DeepSeek-V4-Flash-0731, 2026-10-01)
  Dory,         // DoryForCausalLM / dory (Dory1.0-4B, 2026-10-16, docs/dory_plan.md)
  MuseGlimmer,  // MuseGlimmerForConditionalGeneration (ModelOpt NVFP4)
  Flint,  // FlintForCausalLM / flint (RecursiveSI/flint, the HawkBearPig mixed export, 2026-10-22)
  MinimaxM3,  // MiniMaxM3SparseForConditionalGeneration / minimax_m3_vl
  Inkling2Loop,  // Inkling2LoopForConditionalGeneration / inkling2_loop (Inkling 2 Mini, docs/inkling2_mini_plan.md)
  NemoChonkFlash,  // Mistral consolidated params.json
  Ergo,  // ErgoForCausalLM / ergo (Amazon Ergo, the EXL3 trellis packs, docs/ergo_plan.md)
  NemoChonkNano,  // Mistral consolidated params.json
  Hy41Flash,  // HYV4FlashForConditionalGeneration / hy_v4_flash
  Ling33,       // BailingMoeV3VLForConditionalGeneration (Ling-3.3-flash)
};

constexpr const char* model_architecture_name(ModelArchitecture a) {
  switch (a) {
    case ModelArchitecture::Qwen4Exp: return "qwen4_exp";
    case ModelArchitecture::Qwen4Moe: return "qwen4_moe";
    case ModelArchitecture::Glm4Moe: return "glm4_moe";
    case ModelArchitecture::GlmMoeDsa: return "glm_moe_dsa";
    case ModelArchitecture::Glm5: return "glm5";
    case ModelArchitecture::DeepseekV41: return "deepseek_v41";
    case ModelArchitecture::MimoV2: return "mimo_v2";
    case ModelArchitecture::Qwen3_5: return "qwen3_5";
    case ModelArchitecture::DeepseekV4: return "deepseek_v4";
    case ModelArchitecture::Dory: return "dory";
    case ModelArchitecture::MuseGlimmer: return "muse_glimmer";
    case ModelArchitecture::Flint: return "flint";
    case ModelArchitecture::MinimaxM3:
      return "minimax_m3";
    case ModelArchitecture::Inkling2Loop:
      return "inkling2_loop";
    case ModelArchitecture::NemoChonkFlash: return "nemochonk_flash";
    case ModelArchitecture::NemoChonkNano: return "nemochonk_nano";
    case ModelArchitecture::Ling33: return "bailing_moe_v3_vl";
    case ModelArchitecture::Hy41Flash: return "hy_v4_flash";
    case ModelArchitecture::Ergo:
      return "ergo";
  }
  return "glm5";
}

// From a parsed config.json root; throws std::runtime_error naming the
// unsupported value.
ModelArchitecture detect_architecture(const minijson::Value& root);
// Reads DIR/config.json, Mistral's DIR/params.json, or a config file path.
ModelArchitecture detect_architecture_file(const std::string& path);

}  // namespace dgpp
