// Small text checkpoint in the release's mixed NVFP4 layout. The independent
// numpy reader in glimmer_reference.py sees only the serialized tensors.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

#include "common/dtypes.hpp"
#include "models/glimmer/forward.hpp"

namespace {
using namespace dgpp;

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
constexpr char config[] = R"({
  "architectures":["MuseGlimmerForConditionalGeneration"],"model_type":"muse_glimmer",
  "quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"},
  "text_config":{"model_type":"muse_glimmer_text","attention_bias":false,"tie_word_embeddings":false,
    "head_dim":128,"hidden_activation":"silu","hidden_size":256,"intermediate_size":512,
    "num_attention_heads":4,"num_key_value_heads":2,"num_hidden_layers":4,
    "max_position_embeddings":4096,"sliding_window":5,"vocab_size":256,"eos_token_id":1,
    "rms_norm_eps":0.00001,"post_norm_eps":1e-8,"output_multiplier":0.19611613513818404,
    "qk_scale_factor":3.87,"final_logit_softcapping":20.0,
    "layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"],
    "layer_rope_theta":[500000,500000,500000,0],
    "rope_parameters":{"rope_type":"default","rope_theta":500000}}
})";

void fixture(const std::string& dir) {
  std::filesystem::create_directories(dir);
  std::ofstream(dir + "/config.json") << config;
  std::ofstream(dir + "/generation_config.json") << R"({"eos_token_id":[1,2]})";
  const auto c = GlimmerConfig::load(dir);
  require(c.eos_token_ids == std::vector<int64_t>{1, 2}, "EOS list");
  for (int w : {1, 2, 4}) {
    for (int rank = 0; rank < w; ++rank) {
      const auto g = GlimmerGeometry::from_config(c, rank, w, LoaderHeadSharding::VocabSharded);
      require(g.heads == 4 / w && g.kv_heads == (w == 1 ? 2 : 1) && g.kv_begin == 2 * rank / w,
              "adjacent ranks must share a KV head");
      require(g.lm_vocab_count == 256 / w && g.lm_vocab_begin == rank * 256 / w, "vocab shard");
    }
  }
  bool rejected = false;
  try {
    (void)GlimmerGeometry::from_config(c, 0, 3, LoaderHeadSharding::Full);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "invalid TP width");
  auto table = GlimmerLoaderFamily::global_table(c);
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    const auto layer = GlimmerLoaderFamily::layer_table(c, i);
    table.insert(table.end(), layer.begin(), layer.end());
  }
  std::mt19937 rng(462);
  std::vector<uint8_t> bytes;
  std::ostringstream header;
  header << "{";
  for (const auto& e : table) {
    const size_t off = bytes.size();
    if (off) header << ",";
    header << "\"" << e.name << "\":{\"dtype\":\"" << dtype_name(e.dtype) << "\",\"shape\":[";
    for (size_t j = 0; j < e.shape.size(); ++j) header << (j ? "," : "") << e.shape[j];
    header << "],\"data_offsets\":[" << off << "," << off + e.nbytes() << "]}";
    bytes.resize(off + e.nbytes());
    for (size_t j = 0; j < e.numel(); ++j) {
      if (e.dtype == DType::BF16) {
        float val = (static_cast<int>(rng() % 65) - 32) / 256.f;
        if (e.name == "model.language_model.norm.weight") val += 1.f;
        const auto b = float_to_bf16_bits(val);
        std::memcpy(bytes.data() + off + 2 * j, &b, 2);
      } else if (e.dtype == DType::F32) {
        const float scale = e.name.ends_with("input_scale") ? 1.f / 512 : 1.f / 32;
        std::memcpy(bytes.data() + off, &scale, 4);
      } else {
        bytes[off + j] = e.dtype == DType::U8 ? rng() % 256 : 44 + rng() % 15;
      }
    }
  }
  header << "}";
  const auto json = header.str();
  const uint64_t length = json.size();
  std::ofstream f(dir + "/model.safetensors", std::ios::binary);
  f.write(reinterpret_cast<const char*>(&length), sizeof(length));
  f << json;
  f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  require(f.good(), "fixture write");
}

void exercise(const std::string& dir, bool native, const std::string& mode) {
  auto c = GlimmerConfig::load(dir);
  c.native = native;
  require(c.w4a16 == dir.ends_with("_hybrid"), "weight format detection");
  GlimmerModel model(c, dir, 512, 2048, nullptr, 0, 1, 2, 16);
  std::vector<int64_t> ids{13, 254, 8, 155, 31, 9, 44, 112, 17};
  auto all = model.forward(ids, true);
  require(all.layer_states.size() == 4 && all.logits.size() == ids.size() * c.vocab_size,
          "output shape");
  for (auto v : all.logits)
    require(std::isfinite(v) && std::abs(v) <= c.cap, "nonfinite or uncapped logit");
  if (mode == "--smoke") {
    require(model.forward(ids).logits == all.logits, "repeatability");
    // Extend past the packed prefill tile boundary. The causal prefix
    // must match the same rows through the small dense path.
    auto longer = ids;
    longer.resize(129, 42);
    const auto large = model.forward(longer);
    require(std::equal(all.logits.begin(), all.logits.end(), large.logits.begin()),
            "causal prefix changed across the small and large prefill paths");
    auto broken = c;
    ++broken.vocab_size;
    bool threw = false;
    try {
      (void)GlimmerGeometry::from_config(broken, 0, 1, LoaderHeadSharding::Full);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "invalid vocab accepted");
    return;
  }
  if (mode == "--generate") {
    std::ofstream f(dir + (native ? "/native.bin" : "/bf16.bin"), std::ios::binary);
    for (const auto& layer : all.layer_states)
      f.write(reinterpret_cast<const char*>(layer.data()), layer.size() * 2);
    f.write(reinterpret_cast<const char*>(all.logits.data()), all.logits.size() * 4);
    require(f.good(), "forward output write");
    return;
  }
  require(mode == "--decode", "unknown test mode");
  auto prompt = std::vector<int64_t>(ids.begin(), ids.begin() + 3);
  (void)model.session_prefill(0, prompt);
  (void)model.session_prefill(1, prompt);
  const auto verified = model.session_verify(0, {155, 31, 97, 132});
  model.session_rollback(0, 2);
  require(model.session_position(0) == 5, "rollback cursor");
  for (size_t i = 3; i < ids.size(); ++i) {
    const auto step = model.session_step(1, ids[i]);
    const auto* actual = i < 5 ? verified.logits.data() + (i - 3) * c.vocab_size : nullptr;
    if (actual)
      require(std::equal(step.logits.begin(), step.logits.end(), actual), "verify and step differ");
    else
      require(step.logits == model.session_step(0, ids[i]).logits,
              "stale rejected KV after rollback");
  }
  model.session_close(0);
  model.session_close(1);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "expected mode and fixture directory");
    const std::string mode = argv[1];
    if (mode == "--write-fixture")
      fixture(argv[2]);
    else {
      for (bool native : {false, true}) exercise(argv[2], native, mode);
      exercise(std::string(argv[2]) + "_hybrid", false, mode);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
