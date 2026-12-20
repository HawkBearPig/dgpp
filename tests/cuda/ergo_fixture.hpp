#pragma once
// Synthetic mini-checkpoint writer for the Ergo tests: enumerates the
// binding table for a small config and writes config.json plus the pack's
// own files (top.safetensors and one layer-NNN.safetensors per layer), so
// fixture and table cannot disagree. Values are deterministic per tensor
// NAME. The EXL3 matrices carry random trellis words (every bit pattern is
// a valid trellis), an input factor near 1 / sqrt(K) and an output factor
// near 1, which keeps a projection of a unit-rms row near unit rms.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/dtypes.hpp"
#include "glm_rng.hpp"
#include "loaders/minijson.hpp"
#include "models/ergo/binding.hpp"
#include "models/ergo/config.hpp"
#include "models/exl3_matrix.hpp"

namespace ergofx {

// All ranks share a CUDA context in the loopback tests. A first launch
// on the expert-only rank can otherwise wait for a device sync while
// another rank's collective waits for it (see bus_preload_kernels).
inline void configure_loopback() {
  ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
  ::setenv("CUDA_MODULE_LOADING", "EAGER", 0);
}


namespace fs = std::filesystem;
using dgpp::ErgoConfig;
using dgpp::ErgoExpectedTensor;
using dgpp::ErgoTensorRole;
using dgpp::ErgoWeightClass;
using glmrng::Rng;
using glmrng::seed_for;

// The tiny release: 128-wide heads at 16 query / 4 key/value heads (worlds
// 1, 2 and 4 legal), hidden 2048, five layers. Layer 0 is the dense layer;
// layers 1 and 3 are full-attention layers and 0, 2 and 4 sliding ones
// (every second layer is full). 16 experts of 512 with 4 routes, a 1024
// wide shared expert, dense intermediate 1024, vocab 512, a 40-token
// window (not a tile multiple; the tests' prompts look past it). The MoE
// layers carry every routed width: up 2, 3, 4, 5 and down 3, 4, 5, 6.
// `dense`: the attention, shared expert and dense MLP width as the config
// writes it, one number (6 or 5) or a list of one a layer.
inline std::string tiny_config_json(const std::string& dense = "6") {
  std::string s = R"json({
  "architectures": ["ErgoForCausalLM"], "model_type": "ergo",
  "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
  "first_dense_intermediate_size": 1024, "global_attention_every_n_layers": 2, "global_attention_scale": null,
  "head_dim": 128, "hidden_size": 2048, "local_attention_window": 40, "max_position_embeddings": 4096,
  "moe_expert_output_rms_norm": true, "moe_intermediate_size": 512, "moe_latent_size": 0,
  "moe_routed_scaling_factor": 2.0, "moe_routing_method": "sigmoid_topk",
  "num_attention_heads": 16, "num_dense_blocks": 1, "num_experts": 16, "num_experts_per_tok": 4,
  "num_hidden_layers": 5, "num_key_value_heads": 4, "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
  "shared_intermediate_size": 1024, "tie_word_embeddings": false, "torch_dtype": "bfloat16", "vocab_size": 512,
  "quantization_config": {
    "quant_method": "exl3", "codebook": "mul1", "layout": "ergoq-1", "head_bits": 6,
    "widths": {"dense": DENSE, "head": 6, "expert_up": [3, 2, 3, 4, 5], "expert_down": [3, 3, 4, 5, 6]}
  }
})json";
  s.replace(s.find("DENSE"), 5, dense);
  return s;
}

inline ErgoConfig tiny_config(const std::string& dense = "6") {
  const std::string text = tiny_config_json(dense);
  const auto t = dgpp::minijson::parse(text);
  return ErgoConfig::parse(t.root);
}

inline std::vector<uint8_t> tensor_bytes(const ErgoExpectedTensor& e) {
  std::vector<uint8_t> out(e.nbytes());
  Rng rng(seed_for(e.name));
  const size_t n = e.numel();
  // An ergoq-2 table with one-bit exponent codes. Scatter low outliers
  // through the head so the lossless resident form needs escapes too.
  if (e.name.starts_with("embedding.") || e.name.starts_with("head.")) {
    if (e.name.ends_with(".raw")) {
      for (auto& b : out) b = static_cast<uint8_t>(rng.next());
    } else if (e.name.ends_with(".length")) {
      out[121] = out[95] = 1;
    } else if (e.name.ends_with(".code")) {
      const uint64_t one = 1;
      std::memcpy(out.data() + 95 * sizeof(one), &one, sizeof(one));
    } else if (e.name.ends_with(".offset")) {
      for (uint32_t i = 0; i < n; ++i) {
        const uint32_t offset = i * 32;
        std::memcpy(out.data() + i * sizeof(offset), &offset, sizeof(offset));
      }
    } else if (e.name == "head.stream") {
      for (size_t i = 0; i < n; i += 193) out[i] = 1;
    }
    return out;
  }
  if (e.role == ErgoTensorRole::Exl3Trellis) {
    for (auto& b : out) b = static_cast<uint8_t>(rng.next());
    return out;
  }
  if (e.role == ErgoTensorRole::Exl3Marker) {
    const int32_t marker = dgpp::kExl3Mul1Marker;
    std::memcpy(out.data(), &marker, 4);
    return out;
  }
  // The input factor's scale: the sibling trellis is [K / 16, N / 16, .],
  // and this suh has K entries.
  const float suh_scale = e.role == ErgoTensorRole::Exl3Suh ? 1.5f / std::sqrt(static_cast<float>(n)) : 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float v;
    const float u = rng.unit();
    switch (e.role) {
      case ErgoTensorRole::Exl3Suh:
        v = (u < 0 ? -1.0f : 1.0f) * suh_scale * (0.5f + 0.5f * std::fabs(u));
        break;
      case ErgoTensorRole::Exl3Svh:
        v = (u < 0 ? -1.0f : 1.0f) * (0.5f + 0.5f * std::fabs(u));
        break;
      default:
        switch (e.cls) {
          case ErgoWeightClass::LayerNorm:
          case ErgoWeightClass::FinalNorm:
          case ErgoWeightClass::HeadNorm:
            v = 0.9f + 0.1f * (u + 1.0f);  // gains near 1
            break;
          case ErgoWeightClass::ResidualGate:
            v = 2.0f * u;                  // sigmoid from 0.12 to 0.88
            break;
          case ErgoWeightClass::ExpertNorm:
            v = 1.0f + 0.5f * u;
            break;
          case ErgoWeightClass::Router:
            v = e.shape.size() == 2 ? 0.05f * (u + rng.unit() + rng.unit()) : 0.1f * u;
            break;
          case ErgoWeightClass::Embed:
            v = 0.3f * (u + rng.unit() + rng.unit());
            break;
          default:
            throw std::runtime_error("fixture class not handled: " + e.name);
        }
        break;
    }
    if (e.dtype == dgpp::DType::BF16) {
      const uint16_t bits = dgpp::float_to_bf16_bits(v);
      std::memcpy(&out[i * 2], &bits, 2);
    } else if (e.dtype == dgpp::DType::F16) {
      const uint16_t bits = dgpp::float_to_fp16_bits(v);
      std::memcpy(&out[i * 2], &bits, 2);
    } else if (e.dtype == dgpp::DType::F32) {
      std::memcpy(&out[i * 4], &v, 4);
    } else {
      throw std::runtime_error("fixture dtype not handled: " + e.name);
    }
  }
  return out;
}

inline void write_safetensors(const fs::path& path, const std::vector<ErgoExpectedTensor>& table) {
  std::string header = "{";
  std::vector<uint8_t> data;
  size_t off = 0;
  bool first = true;
  for (const auto& e : table) {
    const auto b = tensor_bytes(e);
    std::string shape = "[";
    for (size_t i = 0; i < e.shape.size(); ++i) {
      if (i) shape += ",";
      shape += std::to_string(e.shape[i]);
    }
    shape += "]";
    if (!first) header += ",";
    first = false;
    header += "\"" + e.name + "\":{\"dtype\":\"" + std::string(dgpp::dtype_name(e.dtype)) + "\",\"shape\":" + shape +
              ",\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + b.size()) + "]}";
    data.insert(data.end(), b.begin(), b.end());
    off += b.size();
  }
  header += "}";
  while ((header.size() + 8) % 8 != 0) header += " ";
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path.string());
  const uint64_t hlen = header.size();
  std::fwrite(&hlen, 8, 1, f);
  std::fwrite(header.data(), 1, hlen, f);
  std::fwrite(data.data(), 1, data.size(), f);
  std::fclose(f);
}

// Writes `dir`: config.json, top.safetensors and layer-NNN.safetensors.
inline void write_fixture(const ErgoConfig& cfg, const std::string& dir, const std::string& config_json) {
  fs::path root(dir);
  fs::remove_all(root);
  fs::create_directories(root);
  {
    const fs::path p = root / "config.json";
    std::FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write config.json");
    std::fwrite(config_json.data(), 1, config_json.size(), f);
    std::fclose(f);
  }
  auto top = dgpp::ergo_expected_global_tensors(cfg);
  for (auto& e : top)
    if (e.role == ErgoTensorRole::ExponentStream)
      e.shape[0] = static_cast<int64_t>(cfg.vocab_size) * cfg.hidden_size / 8;
  write_safetensors(root / "top.safetensors", top);
  size_t tensors = top.size();
  for (int l = 0; l < cfg.num_hidden_layers; ++l) {
    char name[64];
    std::snprintf(name, sizeof name, "layer-%03d.safetensors", l);
    const auto table = dgpp::ergo_expected_layer_tensors(cfg, l);
    write_safetensors(root / name, table);
    tensors += table.size();
  }
  std::printf("ergo fixture written: %zu tensors in %d files\n", tensors, cfg.num_hidden_layers + 1);
}

inline void write_fixture(const std::string& dir, const std::string& dense = "6") {
  write_fixture(tiny_config(dense), dir, tiny_config_json(dense));
}

}  // namespace ergofx
