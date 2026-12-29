#include "models/ling/loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

#include "common/log.hpp"
#include "loaders/architecture.hpp"
#include "loaders/resident_image.hpp"
#include "loaders/safetensors.hpp"

namespace dgpp::ling {
namespace fs = std::filesystem;
namespace {
std::string file_text(const fs::path& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("Ling: missing " + path.string());
  return std::string(std::istreambuf_iterator<char>(f), {});
}

void require(bool ok, const std::string& field) {
  if (!ok) throw std::invalid_argument("Ling: missing or unsupported " + field);
}
}  // namespace

int Config::sparse_layers() const {
  return static_cast<int>(std::count(linear.begin(), linear.end(), false));
}

KdaConfig Config::kda() const {
  KdaConfig c;
  c.hidden = hidden;
  c.heads = heads;
  c.num_kda_layers = layers() - sparse_layers();
  c.tp_size = world;
  c.spec_width = 0;
  c.direct_gates = true;
  return c;
}

MoeConfig Config::moe() const {
  MoeConfig c;
  c.hidden = hidden;
  c.inter = inner / world;
  c.n_experts = experts;
  c.n_shared_experts = 0;
  c.route_groups = 8;
  c.topk_groups = 4;
  c.swiglu_limit = std::numeric_limits<float>::infinity();
  return c;
}

Config Config::read(const std::string& dir, int world) {
  const std::string text = file_text(fs::path(dir) / "config.json");
  const auto parsed = minijson::parse_document(text);
  const auto& root = parsed.root;
  require(detect_architecture(root) == ModelArchitecture::Ling33 &&
              root.at("model_type").as_string() == "bailing_moe_v3_vl",
          "model_type");
  const auto& q = root.at("quantization_config");
  require(q.at("quant_method").as_string() == "modelopt_fp4", "quant_method");
  require(q.at("quant_algo").as_string() == "W4A16_NVFP4", "quant_algo");
  require(q.at("group_size").as_double() == 16, "group_size");
  require(!root.at("tie_word_embeddings").as_bool(true), "tie_word_embeddings");
  require(!root.at("norm_query_embeds").as_bool(true), "norm_query_embeds");

  const auto& t = root.at("text_config");
  const auto integer = [&](const char* key, int lo, int hi) {
    const auto& v = t.at(key);
    require(v.kind() == minijson::Value::Kind::Int && v.as_int() >= lo && v.as_int() <= hi, key);
    return static_cast<int>(v.as_int());
  };
  Config c;
  c.world = world;
  c.vision = root.find("vision_config") && root.at("vision_config").is_object();
  c.hidden = integer("hidden_size", 256, 4096);
  require((c.hidden == 4096 && world == 4) || (c.hidden == 256 && world == 1),
          "world size or hidden_size (Ling-3.3-flash requires four ranks)");
  c.vocab = integer("vocab_size", 1, 262144);
  c.eos = integer("eos_token_id", 0, c.vocab - 1);
  if (c.hidden == 4096)
    require(c.vision && c.eos == 156895 && c.vocab == 157184, "vision_config or token IDs");
  else
    require(!c.vision, "vision_config for reduced geometry");
  c.context = integer("max_position_embeddings", 1, 1048576);
  c.heads = integer("num_attention_heads", 1, 64);
  c.q_rank = integer("q_lora_rank", 128, 1536);
  c.topk = integer("index_topk", 8, 2048);
  c.dense = integer("intermediate_size", 128, 10240);
  c.inner = integer("moe_intermediate_size", 320, 1280);
  c.experts = integer("num_experts", 16, 512);
  const int n = integer("num_hidden_layers", 2, 72);
  c.first_moe = integer("first_k_dense_replace", 1, n - 1);
  require(c.heads == 16 * world, "num_attention_heads");
  require(c.q_rank % 128 == 0, "q_lora_rank");
  require(c.vocab % (world * 8) == 0, "vocab_size");
  require(c.dense % (world * 32) == 0, "intermediate_size");
  require(c.inner == 320 * world, "moe_intermediate_size");
  require((c.topk & (c.topk - 1)) == 0, "index_topk");
  for (const auto& [key, val] : std::initializer_list<std::pair<const char*, double>>{
           {"head_dim", head_dim},
           {"qk_nope_head_dim", head_dim},
           {"v_head_dim", head_dim},
           {"qk_rope_head_dim", rope_dim},
           {"kv_lora_rank", latent_dim},
           {"qk_head_dim", query_dim},
           {"index_n_heads", index_heads},
           {"index_head_dim", head_dim},
           {"index_compress_ratio", pool_size},
           {"index_k_norm_eps", 1e-6},
           {"rms_norm_eps", 1e-6},
           {"rope_theta", theta},
           {"num_key_value_heads", c.heads},
           {"short_conv_kernel_size", 4},
           {"kda_lower_bound", -5},
           {"num_experts_per_tok", 8},
           {"num_shared_experts", 1},
           {"moe_shared_expert_intermediate_size", c.inner},
           {"n_group", 8},
           {"topk_group", 4},
           {"routed_scaling_factor", 2.5},
           {"num_nextn_predict_layers", 0}})
    require(t.at(key).is_number() && t.at(key).as_double() == val, key);
  for (const char* key :
       {"no_kda_lora", "kda_safe_gate", "index_weighted_pooling", "indexer_rope_interleave",
        "rope_interleave", "norm_topk_prob", "moe_router_enable_expert_bias", "linear_silu"})
    require(t.at(key).as_bool(), key);
  for (const char* key :
       {"use_latent_moe", "use_power_adaptive_activation", "use_attention_residual",
        "tie_word_embeddings", "use_bias", "use_qkv_bias", "use_mla_nope"})
    require(!t.at(key).as_bool(true), key);
  require(t.at("rope_scaling").is_null(), "rope_scaling");
  require(t.at("gated_attention_proj_granularity_type").as_string() == "head_wise",
          "gated_attention_proj_granularity_type");
  require(t.at("index_k_norm_type").as_string() == "LayerNorm", "index_k_norm_type");
  require(t.at("router_dtype").as_string() == "fp32", "router_dtype");
  require(t.at("scoring_func").as_string() == "sigmoid", "scoring_func");
  require(t.at("topk_method").as_string() == "noaux_tc", "topk_method");
  require(t.at("hidden_act").as_string() == "silu", "hidden_act");
  const auto& kinds = t.at("layer_group_size").items();
  const auto& limits = t.at("expert_swiglu_limit_list").items();
  const auto& shared = t.at("share_expert_swiglu_limit_list").items();
  require(int(kinds.size()) == n, "layer_group_size");
  require(int(limits.size()) == n && int(shared.size()) == n, "expert_swiglu_limit_list");
  for (int i = 0; i < n; ++i) {
    const double kind = kinds[i].as_double(-1), cap = limits[i].as_double(-1);
    require(kind == 1 || kind == 0, "layer_group_size");
    require((cap == 0 || (cap == 10 && i >= c.first_moe)) && shared[i].as_double(-1) == cap,
            "expert_swiglu_limit_list / share_expert_swiglu_limit_list");
    c.linear.push_back(kind == 1);
    c.limits.push_back(cap ? float(cap) : std::numeric_limits<float>::infinity());
  }
  require(c.sparse_layers() > 0 && c.sparse_layers() < n, "layer_group_size");
  MoeConfig::validate_config(c.moe());
  return c;
}

Layout layout(const Config& c, int layer) {
  const int h = c.hidden, p = c.heads * head_dim;
  Layout l;
  const bool globals = layer == c.layers();
  const auto prefix = globals ? std::string{} : "model.layers." + std::to_string(layer) + ".";
  auto add = [&](const std::string& name, std::vector<int64_t> shape,
                 Split split = Split::Replicate, DType dtype = DType::BF16) {
    size_t bytes = dtype_size(dtype);
    for (int64_t d : shape) bytes *= d;
    if (split == Split::Rows || split == Split::Columns || split == Split::Key ||
        split == Split::Value)
      bytes /= c.world;
    // Align each projection. The merged Q/K/V/beta and convolution
    // pieces are all multiples of 256 bytes on both supported geometries.
    const size_t offset = (l.bytes + 255) & ~size_t(255);
    l.tensors.push_back({prefix + name, dtype, std::move(shape), split, offset, bytes});
    l.bytes = offset + bytes;
  };
  if (globals) {
    add("model.word_embeddings.weight", {c.vocab, h});
    add("model.norm.weight", {h});
    add("lm_head.weight", {c.vocab, h}, Split::Rows);
    return l;
  }
  add("input_layernorm.weight", {h});
  add("post_attention_layernorm.weight", {h});
  const std::string a = "attention.";
  if (c.linear.at(layer)) {
    for (const auto x : {"q", "k", "v"}) add(a + x + "_proj.weight", {p, h}, Split::Rows);
    add(a + "b_proj.weight", {c.heads, h}, Split::Rows);
    for (const auto x : {"f", "g"}) add(a + x + "_proj.weight", {p, h}, Split::Rows);
    for (const auto x : {"q", "k", "v"}) add(a + x + "_conv1d.weight", {p, 1, 4}, Split::Rows);
    add(a + "A_log", {c.heads}, Split::Rows, DType::F32);
    add(a + "dt_bias", {p}, Split::Rows, DType::F32);
    add(a + "o_norm.weight", {head_dim});
    add(a + "o_proj.weight", {h, p}, Split::Columns);
  } else {
    add(a + "q_a_proj.weight", {c.q_rank, h});
    add(a + "kv_a_proj_with_mqa.weight", {latent_dim + rope_dim, h});
    add(a + "q_a_layernorm.weight", {c.q_rank});
    add(a + "kv_a_layernorm.weight", {latent_dim});
    add(a + "q_b_proj.weight", {c.heads * query_dim, c.q_rank}, Split::Rows);
    add(a + "w_kc", {c.heads, head_dim, latent_dim}, Split::Key);
    add(a + "w_vc", {c.heads, latent_dim, head_dim}, Split::Value);
    add(a + "g_proj.weight", {c.heads, h}, Split::Rows);
    add(a + "dense.weight", {h, p}, Split::Columns);
    add(a + "indexer.wq_b.weight", {index_heads * head_dim, c.q_rank});
    for (const auto x : {"wk", "wk_gate"}) add(a + "indexer." + x + ".weight", {head_dim, h});
    add(a + "indexer.weights_proj.weight", {index_heads, h});
    add(a + "indexer.wk_gate_ape", {pool_size, head_dim});
    for (const auto x : {"weight", "bias"}) add(a + "indexer.k_norm." + x, {head_dim});
  }
  const bool moe = layer >= c.first_moe;
  const int inter = moe ? c.inner : c.dense;
  const std::string mlp = moe ? "mlp.shared_experts." : "mlp.";
  for (const auto x : {"gate", "up"}) add(mlp + x + "_proj.weight", {inter, h}, Split::Rows);
  add(mlp + "down_proj.weight", {h, inter}, Split::Columns);
  if (moe) {
    add("mlp.gate.weight", {c.experts, h});
    add("mlp.gate.expert_bias", {c.experts}, Split::Replicate, DType::F32);
    for (int i = 0; i < c.experts; ++i) {
      for (const auto x : {"gate", "up", "down"}) {
        const auto base = "mlp.experts." + std::to_string(i) + "." + x + "_proj.";
        const bool down = std::string_view(x) == "down";
        const int n = down ? h : inter, k = down ? inter : h;
        const auto split = down ? Split::Columns : Split::Rows;
        add(base + "weight", {n, k / 2}, split, DType::U8);
        add(base + "weight_scale", {n, k / 16}, split, DType::F8_E4M3);
        add(base + "weight_scale_2", {}, Split::InverseScale, DType::F32);
        add(base + "input_scale", {}, Split::InputScale, DType::F32);
      }
    }
  }
  return l;
}

size_t resident_bytes(const Config& cfg) {
  size_t bytes = 0;
  for (int i = 0; i <= cfg.layers(); ++i) bytes += layout(cfg, i).bytes;
  return bytes;
}

size_t staging_bytes(const Config& cfg) {
  size_t bytes = 0;
  for (int i = 0; i <= cfg.layers(); ++i) bytes = std::max(bytes, layout(cfg, i).bytes);
  return (bytes + 4095) & ~size_t(4095);
}

void Layout::materialize(const TensorTable& source, int rank, int world, uint8_t* base) const {
  require(rank >= 0 && rank < world, "rank");
  std::memset(base, 0, bytes);
  for (const auto& b : tensors) {
    auto it = source.find(b.name);
    require(it != source.end(), b.name);
    const auto& t = *it->second;
    require(
        t.shape == b.shape && t.dtype == b.dtype && t.nbytes() == t.numel() * dtype_size(t.dtype),
        "shape or dtype for " + b.name);
    const auto* src = static_cast<const uint8_t*>(t.data);
    auto* dst = base + b.offset;
    switch (b.split) {
      case Split::Replicate:
      case Split::Rows:
        std::memcpy(dst, src + (b.split == Split::Rows ? rank * b.bytes : 0), b.bytes);
        break;
      case Split::Columns: {
        const size_t width = b.bytes / b.shape[0];
        for (int row = 0; row < b.shape[0]; ++row)
          std::memcpy(dst + row * width, src + (row * world + rank) * width, width);
        break;
      }
      case Split::InverseScale:
      case Split::InputScale: {
        float value;
        std::memcpy(&value, src, sizeof(value));
        require(value > 0.f && std::isfinite(value) && std::isfinite(1.f / value), b.name);
        // ModelOpt multiplies by weight_scale_2. The shared NVFP4
        // accumulator divides by its resident global scale.
        if (b.split == Split::InverseScale) value = 1.f / value;
        std::memcpy(dst, &value, sizeof(value));
        break;
      }
      case Split::Key:
      case Split::Value: {
        // Each local head is [K; V^T] in the shared absorbed MLA kernels.
        constexpr size_t plane = head_dim * latent_dim;
        const auto* in = reinterpret_cast<const uint16_t*>(src + rank * b.bytes);
        auto* out = reinterpret_cast<uint16_t*>(b.split == Split::Key ? dst : dst - b.bytes);
        for (int i = 0; i < b.shape[0] / world; ++i) {
          if (b.split == Split::Key)
            std::memcpy(out, in, plane * sizeof(uint16_t));
          else
            for (int j = 0; j < latent_dim; ++j)
              for (int k = 0; k < head_dim; ++k)
                out[plane + k * latent_dim + j] = in[j * head_dim + k];
          in += plane;
          out += plane * 2;
        }
        break;
      }
    }
    if (t.owner && b.bytes >= 4096) t.owner->discard(t);
  }
}

void load(const std::string& checkpoint, const Config& c, int rank, const std::string& cache,
          const Upload& upload) {
  require(rank >= 0 && rank < c.world, "rank");
  const fs::path root(checkpoint);
  std::set<std::string> shards;
  std::unordered_map<std::string, std::string> owners;
  if (fs::exists(root / "model.safetensors.index.json")) {
    const auto text = file_text(root / "model.safetensors.index.json");
    const auto index = minijson::parse_document(text);
    for (const auto& entry : index.root.at("weight_map").members()) {
      const std::string name(entry.value.as_string());
      require(fs::path(name).filename() == name && name.ends_with(".safetensors"),
              "shard name " + name);
      require(owners.emplace(entry.key, name).second, "duplicate index entry " + entry.key);
      shards.insert(name);
    }
    require(!shards.empty(), "weight_map");
  } else {
    shards.emplace("model.safetensors");
  }
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  TensorTable tensors;
  uint64_t key = 0x4c494e4700000100ull + 16 * c.world + rank, payload = 0;
  for (const auto& shard : shards) {
    auto file = SafetensorsFile::open((root / shard).string());
    key = (key ^ file->header_fold()) * 1099511628211ull;
    payload = (payload ^ file->payload_sample_fold()) * 1099511628211ull;
    file->for_each([&](const TensorInfo& t) {
      require(tensors.emplace(t.name, &t).second, "duplicate tensor " + t.name);
      if (!owners.empty()) {
        auto it = owners.find(t.name);
        require(it != owners.end() && it->second == shard, "weight_map entry for " + t.name);
      }
    });
    files.push_back(std::move(file));
  }
  require(owners.empty() || tensors.size() == owners.size(), "incomplete shard index");
  owners.clear();
  std::unique_ptr<ResidentImage> image;
  if (!cache.empty()) {
    bool replaced = false;
    image = ResidentImage::open_for(cache, key, c.layers() + 1, payload, &replaced);
    if (replaced)
      DGPP_LOG_WARN("Ling rank {}: rebuilding {} after checkpoint payload changed", rank,
                    image->path());
    // The launcher recognizes an incomplete image and extends its cold-start timeout.
    DGPP_LOG_INFO("Ling rank {}: resident image {} — {}/{} layers present, {} I/O", rank,
                  image->path(), image->present(), image->layers(),
                  image->direct_io() ? "direct" : "buffered");
  }
  std::unique_ptr<void, decltype(&std::free)> staging(std::aligned_alloc(4096, staging_bytes(c)),
                                                      &std::free);
  if (!staging) throw std::bad_alloc();
  auto* base = static_cast<uint8_t*>(staging.get());
  for (int i = 0; i <= c.layers(); ++i) {
    const auto l = layout(c, i);
    if (!image || !image->try_read_layer(i, base, l.bytes)) {
      l.materialize(tensors, rank, c.world, base);
      if (image) image->write_layer(i, base, l.bytes);
    }
    for (const auto& b : l.tensors) {
      auto it = tensors.find(b.name);
      require(it != tensors.end() && it->second->shape == b.shape && it->second->dtype == b.dtype,
              "shape or dtype for " + b.name);
      tensors.erase(it);
    }
    upload(i, l, base);
    if (i % 8 == 0) DGPP_LOG_INFO("Ling rank {}: loaded layer {}/{}", rank, i, c.layers());
  }
  for (const auto& [name, t] : tensors)
    require(c.vision && (name.starts_with("model.visual.") || name.starts_with("linear_proj.")),
            "unexpected tensor " + name);
}
}  // namespace dgpp::ling
