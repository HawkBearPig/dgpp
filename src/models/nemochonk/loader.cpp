#include "models/nemochonk/loader.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unordered_map>

#include "common/log.hpp"
#include "loaders/minijson.hpp"
#include "loaders/resident_image.hpp"
#include "loaders/safetensors.hpp"

namespace dgpp::nemo {
namespace fs = std::filesystem;

void validate(const std::string& checkpoint, int world) {
  if (world != ranks) throw std::invalid_argument("NemoChonk Flash requires four ranks");
  std::ifstream file(fs::path(checkpoint) / "params.json");
  if (!file) throw std::runtime_error("NemoChonk: missing params.json");
  const std::string json(std::istreambuf_iterator<char>(file), {});
  const auto doc = minijson::parse(json);
  const auto& p = doc.root;
  const auto& m = p.at("moe");
  const auto& g = p.at("gdp");
  const auto& d = p.at("dsa");
  const auto& r = p.at("residual").at("wide_residual");
  if (p.at("hybrid_layer_pattern").as_string() != pattern || p.at("dim").as_int() != hidden ||
      p.at("vocab_size").as_int() != vocab || p.at("n_layers").as_int() != layers ||
      p.at("hidden_dim").as_int() != 22528 || p.at("max_position_embeddings").as_int() != context ||
      p.at("n_heads").as_int() != sparse_heads * ranks || p.at("n_kv_heads").as_int() != 1 ||
      p.at("head_dim").as_int() != 256 || p.at("nope").as_string() != "nope" ||
      p.at("norm_eps").as_double() != 1e-5 || p.at("ffn_type").as_string() != "squared_relu" ||
      p.at("squared_relu_tanh_clamp_scale").as_double() != 16 ||
      !p.at("converted").at("PackMxfp4RoutedExperts").as_bool() ||
      r.at("num_residuals").as_int() != 3 || r.at("retention").at("max_forget").as_double() != 0.1 ||
      r.at("wide_embedding").as_bool(true) || !p.at("unemb_logits_in_fp32").as_bool())
    throw std::invalid_argument("NemoChonk: unsupported Flash layout or residuals");
  if (g.at("n_qk_heads").as_int() != heads * ranks || g.at("n_v_heads").as_int() != heads * ranks ||
      g.at("qk_head_dim").as_int() != 128 || g.at("v_head_dim").as_int() != 64 ||
      g.at("conv_kernel_size").as_int() != 4 || g.at("num_householder").as_int() != 3 ||
      g.at("decay").at("activation").as_string() != "softplus" ||
      g.at("decay").at("lower_bound").as_double() != -20 || g.at("output_gate").as_string() != "mamba2" ||
      d.at("topk").as_int() != topk || d.at("n_heads").as_int() != 8 ||
      d.at("head_dim").as_int() != 128 || d.at("rope_head_dim").as_int(-1) != 0 ||
      d.at("norm_eps").as_double() != 1e-6 || !d.at("fp8_indexer").as_bool() ||
      !d.at("fp8_kv_cache").as_bool() || d.at("ssmax_scaling").as_bool() || p.at("ssmax_scaling").as_bool())
    throw std::invalid_argument("NemoChonk: unsupported GDP or sparse MQA");
  if (m.at("num_experts").as_int() != experts || m.at("num_experts_per_tok").as_int() != routes ||
      m.at("expert_hidden_dim").as_int() != inner * ranks || m.at("expert_latent_dim").as_int() != latent ||
      m.at("num_shared_experts").as_int() != 1 || !m.at("shortcut_moe_pos1").as_bool() ||
      !m.at("expert_latent_rms_norm").as_bool() || !m.at("use_load_balancing_bias").as_bool() ||
      m.at("router_bias_space").as_string() != "logit" || m.at("routed_scale").as_double() != 3.16 ||
      m.at("renorm_strategy").as_string() != "NORMALIZED_SIGMOID" ||
      m.at("experts_fake_quant").as_string() != "mxfp4")
    throw std::invalid_argument("NemoChonk: unsupported shortcut MoE");
  const auto& mtp = p.at("mtp");
  const auto& index = mtp.at("dsa");
  if (mtp.at("n_layers").as_int() != 1 || mtp.at("depth").as_int() != 3 ||
      mtp.at("norm_strategy").as_string() != "megatron" || mtp.at("target_activation_layers").as_string() != "-1" ||
      mtp.at("nope").as_string() != "nope" || !mtp.at("is_moe").as_bool() ||
      index.at("topk").as_int() != topk || index.at("n_heads").as_int() != 8 ||
      index.at("head_dim").as_int() != 128 || !index.at("fp8_indexer").as_bool())
    throw std::invalid_argument("NemoChonk: unsupported MTP layout");
  const auto& v = p.at("vision_encoder");
  if (v.at("image_token_id").as_int() != 10 || v.at("image_break_token_id").as_int() != 12 ||
      v.at("image_end_token_id").as_int() != 13 || v.at("num_hidden_layers").as_int() != 30 ||
      v.at("hidden_size").as_int() != 2048 || v.at("intermediate_size").as_int() != 6144 ||
      v.at("num_attention_heads").as_int() != 16 || v.at("patch_size").as_int() != 14 ||
      v.at("max_image_size").as_int() != 1540 || v.at("spatial_merge_size").as_int() != 2 ||
      v.at("num_channels").as_int() != 3 || v.at("rope_theta").as_double() != 10000 ||
      v.at("mm_projector_id").as_string() != "patch_merge" || v.at("adapter_bias").as_bool() ||
      !v.at("projector_gelu_tanh_approximate").as_bool() || !v.at("add_pre_mm_projector_layer_norm").as_bool())
    throw std::invalid_argument("NemoChonk: unsupported Pixtral layout");
}

size_t Binding::bytes() const {
  return size_t(rows) * std::max(1, cols) * dtype_size(dtype) / (placement == Split::Replicate ? 1 : ranks);
}

void Layout::add(std::string name, int rows, int cols, Split placement, DType dtype) {
  if ((placement == Split::Rows && rows % ranks) || (placement == Split::Columns && (!cols || cols % ranks)))
    throw std::logic_error("NemoChonk: uneven tensor slice");
  tensors.push_back({std::move(name), dtype, rows, cols, placement, bytes});
  bytes = (bytes + tensors.back().bytes() + 15) & ~size_t(15);
}

Layout layout(int layer) {
  Layout l;
  using enum Split;
  if (layer == vision_global) {
    l.add("vision_encoder.patch_conv.weight", 2048, 3 * 14 * 14);
    l.add("vision_encoder.ln_pre.weight", 2048);
    l.add("pre_mm_projector_norm.weight", 2048);
    l.add("patch_merger.merging_layer.weight", 2048, 8192);
    l.add("vision_language_adapter.w_in.weight", hidden, 2048);
    l.add("vision_language_adapter.w_out.weight", hidden, hidden);
    return l;
  }
  if (layer >= vision_first && layer < vision_global) {
    l.add("attention_norm.weight", 2048);
    for (const auto* key : {"wq", "wk", "wv", "wo"})
      l.add(std::string("attention.") + key + ".weight", 2048, 2048);
    l.add("ffn_norm.weight", 2048);
    l.add("feed_forward.w1.weight", 6144, 2048);
    l.add("feed_forward.w2.weight", 2048, 6144);
    l.add("feed_forward.w3.weight", 6144, 2048);
    return l;
  }
  if (layer == layers) {
    l.add("tok_embeddings.weight", vocab, hidden);
    l.add("output.weight", vocab, hidden, Rows);
    l.add("wide_residual_readout.read_logit", 3);
    l.add("norm.weight", hidden);
    return l;
  }
  if (layer == draft) {
    l.add("mtp_norm_e.weight", hidden);
    l.add("mtp_norm_h.weight", hidden);
    l.add("mtp_linear.weight", hidden, 2 * hidden, Columns);
    l.add("mtp_norm.weight", hidden);
    // The draft is an ordinary sparse mixer and MoE, without the
    // three-stream connections or the target's pre-mixer shortcut.
    static_assert(pattern[5] == '*' && pattern[6] == 'E');
    for (int target : {5, 6}) {
      for (const auto& b : layout(target).tensors) {
        if (b.name.find("_connection.") == std::string::npos && !b.name.starts_with("shortcut_"))
          l.add(b.name, b.rows, b.cols, b.placement, b.dtype);
      }
    }
    return l;
  }
  if (layer < 0 || layer >= layers) throw std::out_of_range("NemoChonk: invalid layer");
  const char kind = pattern[layer];
  const bool attn = kind == 'M' || kind == '*';
  const std::string branch = attn ? "attention" : "ffn";
  l.add(branch + "_norm.weight", hidden);
  l.add(branch + "_connection.reader.read_logit", 3);
  l.add(branch + "_connection.writer.write_logit", 3);
  l.add(branch + "_connection.writer.discount.retention_logit", 3);
  if (kind == 'M') {
    for (const std::string s : {"q", "k", "v"}) {
      const int n = s == "q" ? 5120 : s == "k" ? 15360 : 7680;
      l.add("attention.w" + s + ".weight", n, hidden, Rows);
      l.add("attention." + s + "_conv1d.weight", n, 4, Rows);
    }
    l.add("attention.wo_gate.weight", 2560, hidden, Rows);
    // The GDP coefficient projection reads these two row slices as one matrix.
    l.add("attention.w_beta.weight", 120, hidden, Rows);
    l.add("attention.w_decay.weight", 40, hidden, Rows);
    l.add("attention.decay.A_log", 40, 0, Rows);
    l.add("attention.decay.dt_bias", 40, 0, Rows);
    l.add("attention.o_norm.weight", 2560, 0, Rows);
    l.add("attention.wo.weight", hidden, 2560, Columns);
  } else if (kind == '*') {
    l.add("attention.wq.weight", 8192, hidden, Rows);
    l.add("attention.wk.weight", 256, hidden);
    l.add("attention.wv.weight", 256, hidden);
    l.add("attention.wo.weight", hidden, 8192, Columns);
    l.add("attention.indexer.wq_b.weight", 1024, hidden);
    l.add("attention.indexer.wk.weight", 128, hidden);
    l.add("attention.indexer.weights_proj.weight", 8, hidden);
    for (const std::string suffix : {".weight", ".bias"}) {
      l.add("attention.indexer.k_norm" + suffix, 128);
      l.add("attention.indexer.q_input_norm" + suffix, hidden);
    }
  } else if (kind == '-') {
    l.add("ffn.ffn.w1.weight", 22528, hidden, Rows);
    l.add("ffn.ffn.w2.weight", hidden, 22528, Columns);
  } else {
    l.add("shortcut_moe_reader.read_logit", 3);
    l.add("shortcut_moe_pre_norm.weight", hidden);
    l.add("gate.weight", experts, hidden);
    l.add("router_biases", experts, 0, Replicate, DType::F32);
    l.add("routed_expert_down_proj.weight", latent, hidden);
    l.add("routed_expert_norm.weight", latent);
    l.add("routed_expert_up_proj.weight", hidden, latent);
    l.add("shared_experts.w1.weight", inner * ranks, hidden, Rows);
    l.add("shared_experts.w2.weight", hidden, inner * ranks, Columns);
    // Each projection has a dense expert axis for the device route table.
    for (int w : {1, 2})
      for (int pack : {2, 32})
        for (int e = 0; e < experts; ++e) {
          const std::string name = "experts." + std::to_string(e) + ".w" + std::to_string(w) +
                                   (pack == 2 ? ".weight" : ".weight_scale");
          if (w == 1) l.add(name, inner * ranks, latent / pack, Rows, DType::U8);
          else l.add(name, latent, inner * ranks / pack, Columns, DType::U8);
        }
  }
  return l;
}

size_t resident_bytes() {
  size_t total = 0;
  for (int i = 0; i <= layers; ++i) total += layout(i).bytes;
  return total;
}

size_t vision_bytes() {
  return 30 * layout(vision_first).bytes + layout(vision_global).bytes;
}

size_t staging_bytes() {
  size_t largest = 0;
  for (int i = 0; i <= layers; ++i) largest = std::max(largest, layout(i).bytes);
  return largest;
}

void load(const std::string& checkpoint, int rank, const std::string& cache, const Upload& upload,
          bool mtp, bool vision) {
  validate(checkpoint, ranks);
  if (rank < 0 || rank >= ranks) throw std::invalid_argument("NemoChonk: invalid rank");
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  std::unordered_map<std::string, const TensorInfo*> tensors;
  uint64_t key = 0x4e454d4f00000100ull + rank, payload = 0;
  for (int i = 1; i <= 13; ++i) {
    char shard[80];
    std::snprintf(shard, sizeof shard, "consolidated-%05d-of-00013.safetensors", i);
    auto f = SafetensorsFile::open((fs::path(checkpoint) / shard).string());
    key = (key ^ f->header_fold()) * 1099511628211ull;
    payload = (payload ^ f->payload_sample_fold()) * 1099511628211ull;
    f->for_each([&](const TensorInfo& t) {
      if (!tensors.emplace(t.name, &t).second) throw std::runtime_error("duplicate tensor " + t.name);
    });
    files.push_back(std::move(f));
  }
  std::unique_ptr<ResidentImage> image;
  if (!cache.empty()) {
    bool replaced = false;
    image = ResidentImage::open_for(cache, key, layers + 1, payload, &replaced);
    DGPP_LOG_INFO("NemoChonk rank {}: resident image {}/{} layers", rank, image->present(), layers + 1);
  }
  std::unique_ptr<void, decltype(&std::free)> staging(
      std::aligned_alloc(4096, (staging_bytes() + 4095) & ~size_t(4095)), &std::free);
  if (!staging) throw std::bad_alloc();
  auto* base = static_cast<uint8_t*>(staging.get());
  for (int i = 0; i <= (vision ? vision_global : layers + int(mtp)); ++i) {
    if (i == draft && !mtp) continue;
    // A distinct image keeps the target reusable when switching MTP.
    if (i == draft && !cache.empty()) {
      bool replaced = false;
      image = ResidentImage::open_for(cache, key ^ 0x4d54500000000001ull, 1, payload, &replaced);
    }
    if (i == vision_first && !cache.empty()) {
      bool replaced = false;
      image = ResidentImage::open_for(cache, key ^ 0x5649540000000001ull, 31, payload, &replaced);
    }
    const int entry = i >= vision_first ? i - vision_first : i == draft ? 0 : i;
    const auto l = layout(i);
    std::string prefix;
    if (i < layers) prefix = "layers." + std::to_string(i - (pattern[i] == 'E')) + ".";
    else if (i == draft) prefix = "mtp_layers.0.";
    else if (i < vision_global && i >= vision_first)
      prefix = "vision_encoder.transformer.layers." + std::to_string(entry) + ".";
    if (!image || !image->try_read_layer(entry, base, l.bytes)) {
      std::memset(base, 0, l.bytes);
      for (const auto& b : l.tensors) {
        const std::string name = b.name.starts_with("mtp_") ? b.name : prefix + b.name;
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("NemoChonk: missing " + name);
        const auto& t = *it->second;
        const bool patch = name == "vision_encoder.patch_conv.weight";
        const bool shape_ok = patch ? t.shape.size() == 4 && t.shape[0] == 2048 && t.shape[1] == 3 &&
                                      t.shape[2] == 14 && t.shape[3] == 14
                                    : t.shape.size() == (b.cols ? 2u : 1u) && t.shape[0] == b.rows &&
                                      (!b.cols || t.shape[1] == b.cols);
        if (t.dtype != b.dtype || !shape_ok || t.nbytes() != t.numel() * dtype_size(b.dtype))
          throw std::runtime_error("NemoChonk: bad shape or dtype for " + name);
        const auto* src = static_cast<const uint8_t*>(t.data);
        auto* dst = base + b.offset;
        if (b.placement == Split::Columns) {
          const size_t row = b.bytes() / b.rows;
          for (int j = 0; j < b.rows; ++j)
            std::memcpy(dst + j * row, src + (j * ranks + rank) * row, row);
        } else {
          std::memcpy(dst, src + (b.placement == Split::Rows ? rank * b.bytes() : 0), b.bytes());
        }
        t.owner->discard(t);
      }
      if (image) image->write_layer(entry, base, l.bytes);
    }
    upload(i, l, base);
    if (i < layers && i % 10 == 0) DGPP_LOG_INFO("NemoChonk rank {}: loaded layer {}/{}", rank, i, layers);
  }
}
}  // namespace dgpp::nemo
