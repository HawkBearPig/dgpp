// A tiny real-layout checkpoint with the same 64-token pages, rotary
// dimensions, hash width and four residual streams as the release.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16_residency.hpp"
#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "glm_rng.hpp"
#include "models/hy41/forward.hpp"
#include "models/hy41/loader.hpp"

namespace fs = std::filesystem;
using dgpp::Hy41Model;
using dgpp::Hy41TextConfig;

namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

void fixture(const fs::path& dir, bool nvfp4 = false) {
  fs::create_directories(dir);
  const auto file = dir / "config.json";
  {
    std::ifstream base(DGPP_SOURCE_DIR "/tests/data/hy41_tiny_config.json");
    std::ofstream config(file);
    if (nvfp4) {
      std::ifstream quant(DGPP_SOURCE_DIR "/tests/data/hy41_tiny_nvfp4.json");
      require(base.get() == '{', "fixture config");
      config << R"({"quantization_config":)" << quant.rdbuf() << ",";
    }
    config << base.rdbuf();
  }
  auto c = Hy41TextConfig::from_json_file(file.string());
  c.enable_dfly(7);  // Store the optional block alongside the target, as in the release.
  std::string header = "{", index = R"({"weight_map":{)";
  std::vector<uint8_t> data;
  for (const auto& b : dgpp::hy41::bindings(c, 0, 1)) {
    auto& name = b.name;
    if (header.size() > 1) {
      header += ",";
      index += ",";
    }
    index += "\"" + name + "\":\"model.safetensors\"";
    header += "\"" + name + "\":{\"dtype\":\"" + std::string(dgpp::dtype_name(b.dtype)) +
              "\",\"shape\":[";
    for (size_t i = 0; i < b.shape.size(); ++i) {
      if (i) header += ",";
      header += std::to_string(b.shape[i]);
    }
    const size_t start = data.size();
    data.resize(start + b.bytes);
    header +=
        "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
    glmrng::Rng rng(glmrng::seed_for(name));
    const size_t width = dgpp::dtype_size(b.dtype);
    const bool norm =
        b.shape.size() == 1 && (name.find("norm") != name.npos || name.ends_with("_gamma"));
    for (size_t i = 0; i < b.bytes / width; ++i) {
      auto* dst = data.data() + start + i * width;
      if (b.dtype == dgpp::DType::U8) {
        *dst = rng.next() & 255;  // Two independent E2M1 values.
        continue;
      }
      if (b.dtype == dgpp::DType::F8_E4M3) {
        *dst = 0x30 + (rng.next() % 17);  // Positive block scales in [0.5, 2].
        continue;
      }
      if (b.dtype == dgpp::DType::I32) {
        // Exercise the frozen remap independently of the token ID.
        const int32_t id = (i * 37 + 29) % dgpp::hy41::kLookupSize;
        std::memcpy(dst, &id, width);
        continue;
      }
      const float scale =
          b.shape.size() > 1 ? 1.4f / std::sqrt(static_cast<float>(b.shape.back())) : 0.12f;
      float value = norm ? 1.0f + 0.1f * rng.unit() : scale * rng.normal3();
      if (name.ends_with(".weight_scale_2")) value = (1 + rng.next() % 3) / 128.f;
      if (name.ends_with(".input_scale")) {
        const bool down = name.ends_with(".down_proj.input_scale");
        value = (1 + rng.next() % 4) / (down ? 1024.f : 2048.f);
      }
      if (name.ends_with("hc_scale")) value += 0.5f;
      if (name.ends_with("learnable_sink_param")) value *= 8;
      // Force a margin at the routing boundary for the host vs device
      // comparison. All selected weights still depend on the real sigmoid.
      if (name.ends_with("e_score_correction_bias")) value += (i % 4 == 1 ? 1.0f : -1.0f);
      if (b.dtype == dgpp::DType::F32) {
        std::memcpy(dst, &value, width);
      } else {
        require(b.dtype == dgpp::DType::BF16, "fixture weight type");
        const auto bits = dgpp::float_to_bf16_bits(value);
        std::memcpy(dst, &bits, width);
      }
    }
  }
  std::ofstream(dir / "model.safetensors.index.json") << index << "}}";
  header += "}";
  header.append((-header.size()) % 8, ' ');
  const uint64_t size = header.size();
  std::ofstream out(dir / "model.safetensors", std::ios::binary);
  out.write(reinterpret_cast<const char*>(&size), sizeof(size));
  out << header;
  out.write(reinterpret_cast<const char*>(data.data()), data.size());
  out.close();
  require(out.good(), "fixture serialization failed");
}

std::vector<int64_t> tokens(int n) {
  std::vector<int64_t> result;
  for (int i = 0; i < n; ++i) result.push_back((i * 37 + 11) % 251);
  return result;
}

void smoke(const fs::path& dir) {
  const auto c = Hy41TextConfig::from_json_file((dir / "config.json").string());
  dgpp::Hy41LayerStream::set_resident_image_dir((dir / "resident").string());
  const auto input = tokens(71);
  Hy41Model::Outputs first;
  for (int load = 0; load < 2; ++load) {
    Hy41Model model(c, dir.string(), 128, 512);
    const auto output = model.forward(input, true);
    require(output.logits.size() == input.size() * c.vocab_size, "logit shape");
    require(output.layer_states.size() == static_cast<size_t>(c.num_hidden_layers),
            "layer captures");
    for (const auto& v : output.layer_states)
      require(v.size() == input.size() * 4 * c.hidden_size, "four residual streams");
    for (float x : output.logits) require(std::isfinite(x), "non-finite logit");
    if (!load)
      first = output;
    else
      require(first.logits == output.logits && first.layer_states == output.layer_states,
              "resident replay");
  }
}

// Compare both resident forms across the GEMV/GEMM boundary, including
// the first load from the original tensors and a replay from local images.
void bf12(const fs::path& dir) {
  auto c = Hy41TextConfig::from_json_file((dir / "config.json").string());
  dgpp::Hy41LayerStream::set_resident_image_dir((dir / "resident").string());
  const int sizes[] = {1, 4, 13, 71};
  std::vector<Hy41Model::Outputs> baseline;
  for (int load = 0; load < 3; ++load) {
    c.mmap_engram = c.nvfp4_experts && load != 0;
    dgpp::set_bf16_residency(load ? dgpp::Bf16Residency::Bf12 : dgpp::Bf16Residency::Checkpoint);
    Hy41Model model(c, dir.string(), 128, 512);
    require(model.session_graph_host_nodes() == size_t(c.mmap_engram),
            "tiny model declares one host callback for its mapped layer only");
    size_t row = 0;
    for (int n : sizes) {
      auto output = model.forward(tokens(n), true);
      if (!load) {
        baseline.push_back(std::move(output));
        continue;
      }
      const auto& expected = baseline.at(row++);
      const auto label = "BF12 load " + std::to_string(load) + ", rows " + std::to_string(n);
      for (int i = 0; i < c.num_hidden_layers; ++i)
        require(output.layer_states.at(i) == expected.layer_states.at(i),
                label + ", layer " + std::to_string(i));
      require(output.final_hidden_bits == expected.final_hidden_bits, label + ", final states");
      require(output.logits == expected.logits, label + ", logits");
    }
  }
  dgpp::Hy41LayerStream::LoadReport report;
  const auto layers = dgpp::Hy41LayerStream::load(c, dir.string(), 0, 1, &report);
  require(report.target_chunks > 0 && report.target_restored == report.target_chunks,
          "expected target image reuse");
  const auto& layer = layers.at(1);
  if (c.nvfp4_experts) {
    require(layer.mapped_engram != nullptr, "missing mapped Engram table");
    require(layer.moe.nvfp4() && layer.expert_views, "missing NVFP4 views");
    require(layer.moe.act_scale_w13 == 4.f / 2048 && layer.moe.act_scale_w2 == 3.f / 1024,
            "calibration maxima");
  } else {
    for (const auto* key : {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"})
      require(layer.companion(key).packed, std::string("missing packed ") + key);
  }
  require(layer.companion("self_attn.q_b_proj.weight").packed, "missing packed attention");
  require(layers.back().companion("lm_head.weight").packed, "missing packed head");
}

void compare(const std::string& label, const std::vector<float>& got, std::ifstream& source,
             double limit) {
  std::vector<float> want(got.size());
  source.read(reinterpret_cast<char*>(want.data()),
              static_cast<std::streamsize>(want.size() * sizeof(float)));
  require(!got.empty() && source.good(), "missing reference rows for " + label);
  double err = 0, norm = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    err += std::pow(double(got[i]) - want[i], 2);
    norm += std::pow(double(want[i]), 2);
  }
  const double relative = std::sqrt(err / norm);
  std::cout << label << " relative L2 " << relative << std::endl;
  require(relative <= limit, "first divergent stage: " + label);
}

std::vector<float> widen(const std::vector<uint16_t>& values) {
  std::vector<float> out(values.size());
  std::transform(values.begin(), values.end(), out.begin(), dgpp::bf16_bits_to_float);
  return out;
}

void reference(const fs::path& dir) {
  auto c = Hy41TextConfig::from_json_file((dir / "config.json").string());
  std::ifstream file(dir / "reference.bin", std::ios::binary);
  std::vector<int64_t> ids;
  for (int64_t id : tokens(13)) ids.push_back(id);
  const int t = static_cast<int>(ids.size());
  Hy41Model model(c, dir.string(), 128, 512);
  const auto result = model.forward(ids, true);
  require(result.layer_states.size() == static_cast<size_t>(c.num_hidden_layers),
          "all layer states");
  // With FP4 activations an upstream rounding difference can cross a
  // quantization boundary at each routed layer. Check the whole chain
  // here and each layer with identical inputs in hy41_nvfp4_stages.
  const double limit = c.nvfp4_experts ? 0.05 : 0.03;
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    require(result.layer_states[i].size() == static_cast<size_t>(t * 4 * c.hidden_size),
            "residual shape");
    compare("layer " + std::to_string(i), widen(result.layer_states[i]), file, i ? limit : 0.03);
  }
  require(result.final_hidden_bits.size() == static_cast<size_t>(t * c.hidden_size), "final shape");
  compare("head input", widen(result.final_hidden_bits), file, limit);
  require(result.logits.size() == static_cast<size_t>(t * c.vocab_size), "reference logit shape");
  compare("all logits", result.logits, file, limit);
  if (c.nvfp4_experts) {
    std::ofstream states(dir / "native.bin", std::ios::binary);
    for (const auto& state : result.layer_states)
      states.write(reinterpret_cast<const char*>(state.data()), state.size() * sizeof(uint16_t));
    states.write(reinterpret_cast<const char*>(result.logits.data()),
                 result.logits.size() * sizeof(float));
    require(states.good(), "writing layer comparison");
  }
  require(file.peek() == EOF, "unexpected reference size");
}

void dfly(const fs::path& dir, dgpp::LatentFormat format) {
  auto c = Hy41TextConfig::from_json_file((dir / "config.json").string());
  c.mmap_engram = c.nvfp4_experts;
  c.enable_dfly(7);
  Hy41Model model(c, dir.string(), 128, 1024, dgpp::Hy41Residency::Resident, nullptr, 0, 1, 3, true,
                  24, format);
  require(model.kv_format() == format, "DFly KV format");
  // Cross the first cache page with an eight-row verification, reject
  // its tail at every possible offset and compare the next proposals
  // with a clean prefill of the accepted prefix.
  const auto ids = tokens(68);
  const auto prefix = tokens(60);
  const std::vector<int64_t> fed(ids.begin() + 60, ids.end());
  for (int keep : {1, 2, 3, 4, 5, 6, 7, 8}) {
    auto input = tokens(60 + keep);
    (void)model.session_prefill(0, input);
    (void)model.session_prefill(2, prefix, {3, 17, 29});
    (void)model.session_verify(2, fed);
    model.session_rollback(2, keep, int(fed.size()));
    const int64_t next = ids.at(42);
    std::vector<int32_t> expected, got;
    require(model.dflash2_draft(0, next, &expected) && expected.size() == 7, "DFly block missing");
    for (int id : expected) require(id >= 0 && id < c.vocab_size, "draft outside vocabulary");
    require(model.dflash2_draft(2, next, &got) && expected == got, "DFly after partial rollback");
    // Place a different live history in a slot the next batch skips.
    (void)model.session_prefill(1, tokens(35));
    std::vector<int32_t> pending;
    require(model.dflash2_draft(1, ids.at(12), &pending), "inactive DFly slot");
    const auto confidence = [&] {
      std::vector<float> values(3 * 7);
      DGPP_CUDA_OK(cudaMemcpy(values.data(), model.dflash2_confidence(),
                              values.size() * sizeof(float), cudaMemcpyDeviceToHost));
      return values;
    };
    const auto before = confidence();
    require(std::equal(before.begin(), before.begin() + 7, before.begin() + 14),
            "single-slot confidence mapping");
    require(std::equal(got.begin(), got.end(), model.block_drafts_host(2)),
            "single-slot proposal mirror");
    std::vector<std::vector<int32_t>> batch;
    model.dflash2_draft_batch({2, 0}, {next, next}, &batch);
    const auto after = confidence();
    require(std::memcmp(before.data() + 7, after.data() + 7, 7 * sizeof(float)) == 0,
            "draft overwrote inactive confidence");
    require(std::equal(pending.begin(), pending.end(), model.block_drafts_host(1)),
            "draft overwrote inactive proposals");
    model.session_close(1);
    require(batch.size() == 2 && expected == batch[0] && expected == batch[1],
            "DFly request mapping");
    const auto a = model.session_step(0, next), b = model.session_step(2, next);
    require(a.logits == b.logits, "DFly changed target cache");
    model.session_close(0);
    model.session_close(2);
  }
  require(!model.kv_blocks_in_use(), "draft cache pages leaked");
}

void decode(const fs::path& dir, dgpp::LatentFormat format) {
  const auto c = Hy41TextConfig::from_json_file((dir / "config.json").string());
  const auto bytes = [&](dgpp::LatentFormat f) {
    return Hy41Model::kv_block_bytes_static(c, 0, 1, f);
  };
  const size_t saving =
      size_t(c.num_hidden_layers) * (c.kv_lora_rank - sizeof(float)) * dgpp::hy41::kBlock;
  require(bytes(dgpp::LatentFormat::kBf16) == saving + bytes(dgpp::LatentFormat::kFp8),
          "FP8 latent cache layout");
  Hy41Model model(c, dir.string(), 128, 512, dgpp::Hy41Residency::Resident, nullptr, 0, 1, 3, false,
                  0, format);
  require(model.kv_format() == format, "decode KV format");
  auto ids = tokens(72);
  const auto cold = model.session_prefill(0, ids);
  model.session_close(0);
  // Split a compression group, cross the sparse budget and cross a page.
  const auto split = model.session_prefill(1, ids, {1, 3, 4, 15, 16, 17, 61, 63, 64, 65});
  require(!cold.logits.empty() && cold.logits == split.logits, "chunk-dependent logits");
  model.session_close(1);
  const auto prefix = tokens(13);
  auto next = model.session_prefill(2, prefix);
  for (size_t i = prefix.size(); i < ids.size(); ++i) next = model.session_step(2, ids[i]);
  require(next.logits == cold.logits, "decode differs from cold prefill");
  model.session_close(2);
  require(!model.kv_blocks_in_use(), "pages leaked");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage: hy41_forward_test MODE DIR");
    const std::string mode(argv[1]);
    if (mode == "--write-fixture")
      fixture(argv[2]);
    else if (mode == "--write-nvfp4-fixture")
      fixture(argv[2], true);
    else if (mode == "--smoke")
      smoke(argv[2]);
    else if (mode == "--reference")
      reference(argv[2]);
    else if (mode == "--bf12")
      bf12(argv[2]);
    else if (mode == "--dfly" || mode == "--dfly-fp8")
      dfly(argv[2], mode.ends_with("-fp8") ? dgpp::LatentFormat::kFp8 : dgpp::LatentFormat::kBf16);
    else if (mode == "--decode" || mode == "--decode-fp8")
      decode(argv[2],
             mode.ends_with("-fp8") ? dgpp::LatentFormat::kFp8 : dgpp::LatentFormat::kBf16);
    else
      throw std::runtime_error("unknown mode " + mode);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
