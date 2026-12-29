#pragma once

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

#include "models/ling/loader.hpp"

namespace ling_fixture {
namespace fs = std::filesystem;
inline const std::vector<int64_t> prompt{1, 4, 7, 2, 300, 9, 113, 3, 8, 11, 10, 31, 1};

inline void write(const std::string& dir) {
  using namespace dgpp;
  fs::create_directories(dir);
  std::ofstream(fs::path(dir) / "config.json") << R"({
    "model_type": "bailing_moe_v3_vl", "architectures": ["BailingMoeV3VLForConditionalGeneration"],
    "tie_word_embeddings": false, "norm_query_embeds": false,
    "quantization_config": {"quant_method":"modelopt_fp4","quant_algo":"W4A16_NVFP4","group_size":16},
    "text_config": {
      "model_type":"bailing_hybrid","hidden_size":256,"vocab_size":512,"eos_token_id":511,
      "max_position_embeddings":4096,"num_hidden_layers":3,"layer_group_size":[1,1,0],
      "num_attention_heads":16,"num_key_value_heads":16,"q_lora_rank":128,"kv_lora_rank":512,
      "qk_nope_head_dim":128,"qk_rope_head_dim":64,"qk_head_dim":192,"v_head_dim":128,"head_dim":128,
      "no_kda_lora":true,"kda_safe_gate":true,"kda_lower_bound":-5.0,"short_conv_kernel_size":4,
      "index_n_heads":32,"index_head_dim":128,"index_compress_ratio":4,"index_topk":8,
      "index_k_norm_eps":1e-6,"index_k_norm_type":"LayerNorm","index_weighted_pooling":true,
      "indexer_rope_interleave":true,"rope_interleave":true,"rms_norm_eps":1e-6,"rope_theta":20000000,
      "gated_attention_proj_granularity_type":"head_wise","rope_scaling":null,
      "first_k_dense_replace":1,"intermediate_size":512,"moe_intermediate_size":320,
      "moe_shared_expert_intermediate_size":320,"num_experts":32,"num_experts_per_tok":8,
      "num_shared_experts":1,"n_group":8,"topk_group":4,"routed_scaling_factor":2.5,"norm_topk_prob":true,
      "router_dtype":"fp32","moe_router_enable_expert_bias":true,"scoring_func":"sigmoid","topk_method":"noaux_tc",
      "expert_swiglu_limit_list":[0,0,10],"share_expert_swiglu_limit_list":[0,0,10],
      "num_nextn_predict_layers":0,"use_mla_nope":false,"use_bias":false,"use_qkv_bias":false,
      "linear_silu":true,"hidden_act":"silu","use_latent_moe":false,"use_power_adaptive_activation":false,
      "use_attention_residual":false,"tie_word_embeddings":false
    }
  })";
  const auto c = ling::Config::read(dir, 1);
  std::mt19937 rng(48233);
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  std::vector<uint8_t> data;
  std::ostringstream header;
  header << '{';
  for (int layer = 0; layer <= c.layers(); ++layer) {
    const auto l = ling::layout(c, layer);
    for (const auto& b : l.tensors) {
      if (!data.empty()) header << ',';
      const auto& name = b.name;
      header << '"' << name << R"(":{"dtype":")" << dtype_name(b.dtype) << R"(","shape":[)";
      size_t n = 1;
      for (size_t i = 0; i < b.shape.size(); ++i) {
        header << (i ? "," : "") << b.shape[i];
        n *= b.shape[i];
      }
      const size_t offset = data.size();
      data.resize(offset + n * dtype_size(b.dtype));
      header << "],\"data_offsets\":[" << offset << ',' << data.size() << "]}";
      const auto store = [&]<class T>(size_t i, T v) {
        std::memcpy(data.data() + offset + i * sizeof(v), &v, sizeof(v));
      };
      for (size_t i = 0; i < n; ++i) {
        const float r = sample(rng);
        if (b.dtype == DType::U8)
          store(i, uint8_t(rng()));
        else if (b.dtype == DType::F8_E4M3)
          store(i, uint8_t(47 + rng() % 15));
        else if (b.dtype == DType::F32) {
          float v = 0.25f * r;
          if (name.ends_with("weight_scale_2")) v = 0.005f + r * 0.001f;
          if (name.ends_with("input_scale")) v = 1.f;
          store(i, v);
        } else {
          float v = r * 0.035f;
          if (name.ends_with("norm.weight")) v = 1.f + 0.05f * r;
          if (name.ends_with("_conv1d.weight")) v = 0.45f * r;
          if (name.ends_with("embeddings.weight")) v = 0.5f * r;
          if (name.ends_with("w_vc") || name.ends_with("dense.weight")) v *= 0.5f;
          store(i, float_to_bf16_bits(v));
        }
      }
    }
  }
  header << '}';
  auto json = header.str();
  json.resize((json.size() + 7) & ~size_t(7), ' ');
  const uint64_t length = json.size();
  std::ofstream f(fs::path(dir) / "model.safetensors", std::ios::binary);
  f.write(reinterpret_cast<const char*>(&length), sizeof(length));
  f << json;
  f.write(reinterpret_cast<const char*>(data.data()), data.size());
  if (!f) throw std::runtime_error("failed to write Ling fixture");
}
}  // namespace ling_fixture
