#include "models/nemochonk/loader.hpp"

#include <algorithm>
#include <array>
#include <bit>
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

Config validate(const std::string& checkpoint, int world) {
  std::ifstream file(fs::path(checkpoint) / "params.json");
  if (!file) throw std::runtime_error("NemoChonk: missing params.json");
  const std::string json(std::istreambuf_iterator<char>(file), {});
  const auto doc = minijson::parse_document(json);
  const auto& p = doc.root;
  const bool nano = p.at("dim").as_int() == nano_hidden;
  const Config cfg = nano ? Config::nano_config(world) : flash;
  if (world != cfg.ranks) throw std::invalid_argument("NemoChonk Flash requires four ranks");
  const auto& m = p.at("moe");
  const auto& g = p.at("gdp");
  const auto& d = p.at("dsa");
  const auto& r = p.at("residual").at("wide_residual");
  if (p.at("hybrid_layer_pattern").as_string() != cfg.pattern || p.at("dim").as_int() != cfg.hidden ||
      p.at("vocab_size").as_int() != vocab || p.at("n_layers").as_int() != cfg.layers ||
      p.at("hidden_dim").as_int() != 4 * cfg.hidden || p.at("max_position_embeddings").as_int() != context ||
      p.at("n_heads").as_int() != cfg.sparse_heads * cfg.ranks || p.at("n_kv_heads").as_int() != 1 ||
      p.at("head_dim").as_int() != 256 || p.at("nope").as_string() != "nope" ||
      p.at("norm_eps").as_double() != 1e-5 || p.at("ffn_type").as_string() != "squared_relu" ||
      p.at("squared_relu_tanh_clamp_scale").as_double() != 16 ||
      !p.at("converted").at("PackMxfp4RoutedExperts").as_bool() ||
      r.at("num_residuals").as_int() != 3 || r.at("retention").at("max_forget").as_double() != 0.1 ||
      r.at("wide_embedding").as_bool(true) || !p.at("unemb_logits_in_fp32").as_bool() ||
      p.at("tied_embeddings").as_bool(true))
    throw std::invalid_argument("NemoChonk: unsupported layout or residuals");
  if (g.at("n_qk_heads").as_int() != cfg.heads * cfg.ranks || g.at("n_v_heads").as_int() != cfg.heads * cfg.ranks ||
      g.at("qk_head_dim").as_int() != 128 || g.at("v_head_dim").as_int() != 64 ||
      g.at("conv_kernel_size").as_int() != 4 || g.at("num_householder").as_int() != 3 ||
      g.at("decay").at("activation").as_string() != "softplus" ||
      (nano ? !g.at("decay").at("lower_bound").is_null() : g.at("decay").at("lower_bound").as_double() != -20) ||
       g.at("output_gate").as_string() != "mamba2" ||
      d.at("topk").as_int() != topk || d.at("n_heads").as_int() != cfg.index_heads ||
      d.at("head_dim").as_int() != 128 || d.at("rope_head_dim").as_int(-1) != 0 ||
      d.at("norm_eps").as_double() != 1e-6 || !d.at("fp8_indexer").as_bool() ||
      !d.at("fp8_kv_cache").as_bool() || d.at("ssmax_scaling").as_bool() || p.at("ssmax_scaling").as_bool())
    throw std::invalid_argument("NemoChonk: unsupported GDP or sparse MQA");
  if (m.at("num_experts").as_int() != experts || m.at("num_experts_per_tok").as_int() != routes ||
      m.at("expert_hidden_dim").as_int() != cfg.inner * cfg.ranks || m.at("expert_latent_dim").as_int() != cfg.latent ||
      m.at("num_shared_experts").as_int() != 1 || !m.at("shortcut_moe_pos1").as_bool() ||
      !m.at("expert_latent_rms_norm").as_bool() || !m.at("use_load_balancing_bias").as_bool() ||
      m.at("router_bias_space").as_string() != (nano ? "score" : "logit") || m.at("routed_scale").as_double() != 3.16 ||
      m.at("renorm_strategy").as_string() != "NORMALIZED_SIGMOID" ||
      m.at("experts_fake_quant").as_string() != "mxfp4")
    throw std::invalid_argument("NemoChonk: unsupported shortcut MoE");
  const auto& mtp = p.at("mtp");
  const auto& index = mtp.at("dsa");
  if (mtp.at("n_layers").as_int() != 1 || mtp.at("depth").as_int() != 3 ||
      mtp.at("norm_strategy").as_string() != "megatron" || mtp.at("target_activation_layers").as_string() != "-1" ||
      mtp.at("nope").as_string() != "nope" || !mtp.at("is_moe").as_bool() ||
      index.at("topk").as_int() != topk || index.at("n_heads").as_int() != cfg.index_heads ||
      index.at("head_dim").as_int() != 128 || !index.at("fp8_indexer").as_bool())
    throw std::invalid_argument("NemoChonk: unsupported MTP layout");
  const auto* shortcut = mtp.find("shortcut_moe");
  if ((shortcut && shortcut->as_bool()) != nano)
    throw std::invalid_argument("NemoChonk: invalid mtp.shortcut_moe");
  std::string sharing;
  for (int i = 0; i < cfg.layers; ++i) {
    if (i) sharing += ',';
    sharing += cfg.pattern[i] == '*' ? "full" : "off";
  }
  if (d.at("sharing").as_string() != sharing)
    throw std::invalid_argument("NemoChonk: unsupported dsa.sharing");
  if (nano) {
    const auto& q = p.at("quantization");
    if (q.at("qscheme_weight").as_string() != "BLOCK" || q.at("qscheme_act").as_string() != "BLOCK" ||
        q.at("qformat_weight").as_string() != "fp8_e4m3" || q.at("qformat_act").as_string() != "fp8_e4m3" ||
        !q.at("qdynamic_act").as_bool() || !q.at("use_ue8m0_for_qscales").as_bool() ||
        q.at("block_size_in").as_int() != 32 || q.at("block_size_out").as_int() != 1 ||
        !q.at("quantize_attn_projections").as_bool() || !q.at("quantize_indexer_q_projection").as_bool())
      throw std::invalid_argument("NemoChonk Nano: unsupported MXFP8 quantization");
  }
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
  return cfg;
}

size_t Binding::bytes() const {
  return size_t(local_rows()) * std::max(1, local_cols()) * (mxfp8 ? 1 : dtype_size(dtype));
}

void Layout::add(std::string name, int rows, int cols, Split placement, DType dtype, bool mxfp8) {
  if ((placement == Split::Rows && rows % world) || (placement == Split::Columns && (!cols || cols % world)))
    throw std::logic_error("NemoChonk: uneven tensor slice");
  tensors.push_back({std::move(name), dtype, rows, cols, placement, bytes, world, mxfp8});
  bytes = (bytes + tensors.back().bytes() + 15) & ~size_t(15);
}

Layout layout(int layer, const Config& cfg) {
  Layout l(cfg.ranks);
  using enum Split;
  // Only these projections have scales in Nano. Their scales follow
  // the codes directly in memory and partition along the same axis.
  const auto dense = [&](const std::string& name, int rows, int cols, Split split = Replicate) {
    l.add(name + ".weight", rows, cols, split, DType::BF16, cfg.nano);
    if (cfg.nano) l.add(name + ".qscale_weight", rows, cols / 32, split, DType::F32, true);
  };
  if (layer == cfg.vision_global) {
    l.add("vision_encoder.patch_conv.weight", 2048, 3 * 14 * 14);
    l.add("vision_encoder.ln_pre.weight", 2048);
    l.add("pre_mm_projector_norm.weight", 2048);
    l.add("patch_merger.merging_layer.weight", 2048, 8192);
    l.add("vision_language_adapter.w_in.weight", cfg.hidden, 2048);
    l.add("vision_language_adapter.w_out.weight", cfg.hidden, cfg.hidden);
    return l;
  }
  if (layer >= cfg.vision_first && layer < cfg.vision_global) {
    l.add("attention_norm.weight", 2048);
    for (const auto* key : {"wq", "wk", "wv", "wo"})
      l.add(std::string("attention.") + key + ".weight", 2048, 2048);
    l.add("ffn_norm.weight", 2048);
    l.add("feed_forward.w1.weight", 6144, 2048);
    l.add("feed_forward.w2.weight", 2048, 6144);
    l.add("feed_forward.w3.weight", 6144, 2048);
    return l;
  }
  if (layer == cfg.layers) {
    l.add("tok_embeddings.weight", vocab, cfg.hidden);
    l.add("output.weight", vocab, cfg.hidden, Rows);
    l.add("wide_residual_readout.read_logit", 3);
    l.add("norm.weight", cfg.hidden);
    return l;
  }
  if (layer == cfg.draft) {
    l.add("mtp_norm_e.weight", cfg.hidden);
    l.add("mtp_norm_h.weight", cfg.hidden);
    dense("mtp_linear", cfg.hidden, 2 * cfg.hidden, Columns);
    l.add("mtp_norm.weight", cfg.hidden);
    // The draft has a single residual stream. Nano still normalizes a
    // separate routed input before the mixer, without a learned reader.
    static_assert(pattern[5] == '*' && pattern[6] == 'E' && nano_pattern[5] == '*' && nano_pattern[6] == 'E');
    for (int target : {5, 6}) {
      for (const auto& b : layout(target, cfg).tensors) {
        if (b.name.find("_connection.") != std::string::npos || b.name.starts_with("shortcut_moe_reader")) continue;
        if (b.name.starts_with("shortcut_moe_pre_norm") && !cfg.nano) continue;
        l.add(b.name, b.rows, b.cols, b.placement, b.dtype, b.mxfp8);
      }
    }
    return l;
  }
  if (layer < 0 || layer >= cfg.layers) throw std::out_of_range("NemoChonk: invalid layer");
  const char kind = cfg.pattern[layer];
  const bool attn = kind == 'M' || kind == '*';
  const std::string branch = attn ? "attention" : "ffn";
  l.add(branch + "_norm.weight", cfg.hidden);
  l.add(branch + "_connection.reader.read_logit", 3);
  l.add(branch + "_connection.writer.write_logit", 3);
  l.add(branch + "_connection.writer.discount.retention_logit", 3);
  if (kind == 'M') {
    const int total = cfg.heads * cfg.ranks;
    for (const std::string s : {"q", "k", "v"}) {
      const int n = total * (s == "q" ? 128 : s == "k" ? 384 : 192);
      l.add("attention.w" + s + ".weight", n, cfg.hidden, Rows);
      l.add("attention." + s + "_conv1d.weight", n, 4, Rows);
    }
    l.add("attention.wo_gate.weight", total * 64, cfg.hidden, Rows);
    // The GDP coefficient projection reads these two row slices as one matrix.
    l.add("attention.w_beta.weight", total * 3, cfg.hidden, Rows);
    l.add("attention.w_decay.weight", total, cfg.hidden, Rows);
    l.add("attention.decay.A_log", total, 0, Rows);
    l.add("attention.decay.dt_bias", total, 0, Rows);
    l.add("attention.o_norm.weight", total * 64, 0, Rows);
    l.add("attention.wo.weight", cfg.hidden, total * 64, Columns);
  } else if (kind == '*') {
    const int width = cfg.sparse_heads * cfg.ranks * 256;
    dense("attention.wq", width, cfg.hidden, Rows);
    dense("attention.wk", 256, cfg.hidden);
    dense("attention.wv", 256, cfg.hidden);
    dense("attention.wo", cfg.hidden, width, Columns);
    dense("attention.indexer.wq_b", cfg.index_heads * 128, cfg.hidden);
    l.add("attention.indexer.wk.weight", 128, cfg.hidden);
    l.add("attention.indexer.weights_proj.weight", cfg.index_heads, cfg.hidden);
    for (const std::string suffix : {".weight", ".bias"}) {
      l.add("attention.indexer.k_norm" + suffix, 128);
      l.add("attention.indexer.q_input_norm" + suffix, cfg.hidden);
    }
  } else if (kind == '-') {
    dense("ffn.ffn.w1", 4 * cfg.hidden, cfg.hidden, Rows);
    dense("ffn.ffn.w2", cfg.hidden, 4 * cfg.hidden, Columns);
  } else {
    l.add("shortcut_moe_reader.read_logit", 3);
    l.add("shortcut_moe_pre_norm.weight", cfg.hidden);
    l.add("gate.weight", experts, cfg.hidden);
    l.add("router_biases", experts, 0, Replicate, DType::F32);
    l.add("routed_expert_down_proj.weight", cfg.latent, cfg.hidden);
    l.add("routed_expert_norm.weight", cfg.latent);
    l.add("routed_expert_up_proj.weight", cfg.hidden, cfg.latent);
    dense("shared_experts.w1", cfg.inner * cfg.ranks, cfg.hidden, Rows);
    dense("shared_experts.w2", cfg.hidden, cfg.inner * cfg.ranks, Columns);
    // Each projection has a dense expert axis for the device route table.
    for (int w : {1, 2})
      for (int pack : {2, 32})
        for (int e = 0; e < experts; ++e) {
          const std::string name = "experts." + std::to_string(e) + ".w" + std::to_string(w) +
                                   (pack == 2 ? ".weight" : ".weight_scale");
          if (w == 1) l.add(name, cfg.inner * cfg.ranks, cfg.latent / pack, Rows, DType::U8);
          else l.add(name, cfg.latent, cfg.inner * cfg.ranks / pack, Columns, DType::U8);
        }
  }
  return l;
}

size_t resident_bytes(const Config& cfg) {
  size_t total = 0;
  for (int i = 0; i <= cfg.layers; ++i) total += layout(i, cfg).bytes;
  return total;
}

size_t vision_bytes(const Config& cfg) {
  return 30 * layout(cfg.vision_first, cfg).bytes + layout(cfg.vision_global, cfg).bytes;
}

size_t staging_bytes(const Config& cfg) {
  size_t largest = 0;
  for (int i = 0; i <= cfg.vision_global; ++i) largest = std::max(largest, layout(i, cfg).bytes);
  return largest;
}

void pack_mxfp8(const void* weight, const void* scales, int stride, int rows, int cols, uint8_t* dst) {
  if (rows <= 0 || cols <= 0 || cols % 32 || stride % 32 || stride < cols)
    throw std::invalid_argument("NemoChonk: incomplete MXFP8 block");
  // Dividing a normal BF16 value by 2^e shifts its exponent by -e.
  // Tabulate all normal magnitudes once for saturating nearest-even
  // conversion. The very small and very large results clamp to 0/448.
  static const auto codes = [] {
    std::array<uint8_t, 32768> table{};
    for (int i = 0; i < 0x7f80; ++i)
      table[i] = float_to_fp8_e4m3_bits(bf16_bits_to_float(i));
    return table;
  }();
  auto* exponent = dst + size_t(rows) * cols;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; col += 32) {
      const size_t offset = size_t(row) * stride + col;
      uint32_t scale;
      std::memcpy(&scale, static_cast<const uint8_t*>(scales) + offset / 32 * sizeof(scale), sizeof(scale));
      const int exp = scale >> 23;
      if (exp < 1 || exp > 254 || (scale & 0x7fffff))
        throw std::runtime_error("NemoChonk: qscale_weight must be a positive normal power of two");
      *exponent++ = uint8_t(exp);
      for (int j = 0; j < 32; ++j) {
        uint16_t x;
        std::memcpy(&x, static_cast<const uint8_t*>(weight) + (offset + j) * 2, 2);
        const int mag = x & 0x7fff;
        if (mag >= 0x7f80) throw std::runtime_error("NemoChonk: non-finite MXFP8 weight");
        const int shifted = std::clamp(mag + (127 - exp) * 128, 0, 0x7f7f);
        const auto code = mag >= 128 ? codes[shifted] :
            mag == 0 ? 0 : float_to_fp8_e4m3_bits(bf16_bits_to_float(mag) / std::bit_cast<float>(scale));
        *dst++ = uint8_t((x >> 8 & 0x80) | code);
      }
    }
  }
}

void Layout::materialize(const TensorTable& source, const std::string& prefix, int rank, uint8_t* base) const {
  if (rank < 0 || rank >= world) throw std::invalid_argument("NemoChonk: invalid rank");
  std::memset(base, 0, bytes);
  const auto tensor = [&](const Binding& b) -> const TensorInfo& {
    const std::string name = b.name.starts_with("mtp_") ? b.name : prefix + b.name;
    auto it = source.find(name);
    if (it == source.end()) throw std::runtime_error("NemoChonk: missing " + name);
    const auto& t = *it->second;
    const bool patch = name == "vision_encoder.patch_conv.weight";
    const bool shape_ok = patch ? t.shape.size() == 4 && t.shape[0] == 2048 && t.shape[1] == 3 &&
                                  t.shape[2] == 14 && t.shape[3] == 14
                                : t.shape.size() == (b.cols ? 2u : 1u) && t.shape[0] == b.rows &&
                                  (!b.cols || t.shape[1] == b.cols);
    if (t.dtype != b.dtype || !shape_ok || t.nbytes() != t.numel() * dtype_size(b.dtype))
      throw std::runtime_error("NemoChonk: bad shape or dtype for " + name);
    return t;
  };
  for (size_t j = 0; j < tensors.size(); ++j) {
    const auto& b = tensors[j];
    const auto& t = tensor(b);
    const auto* src = static_cast<const uint8_t*>(t.data);
    auto* dst = base + b.offset;
    if (b.mxfp8) {
      const auto& scale = tensors.at(++j);
      const auto& st = tensor(scale);
      if (scale.offset != b.offset + b.bytes() || scale.bytes() * 32 != b.bytes())
        throw std::logic_error("NemoChonk: noncontiguous MXFP8 pair");
      const size_t start = b.placement == Split::Columns ? rank * b.local_cols() :
                           b.placement == Split::Rows ? rank * b.bytes() : 0;
      pack_mxfp8(src + start * 2, static_cast<const uint8_t*>(st.data) + start / 32 * 4,
                 b.cols, b.local_rows(), b.local_cols(), dst);
      st.owner->discard(st);
    } else if (b.placement == Split::Columns) {
      const size_t row = b.bytes() / b.rows;
      for (int r = 0; r < b.rows; ++r)
        std::memcpy(dst + r * row, src + (r * world + rank) * row, row);
    } else {
      std::memcpy(dst, src + (b.placement == Split::Rows ? rank * b.bytes() : 0), b.bytes());
    }
    t.owner->discard(t);
  }
}

void load(const std::string& checkpoint, int rank, const std::string& cache, const Upload& upload,
          bool mtp, bool vision, const Config& cfg) {
  if (validate(checkpoint, cfg.ranks).nano != cfg.nano) throw std::invalid_argument("NemoChonk: incompatible placement");
  if (rank < 0 || rank >= cfg.ranks) throw std::invalid_argument("NemoChonk: invalid rank");
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  TensorTable tensors;
  uint64_t key = 0x4e454d4f00000100ull + rank, payload = 0;
  if (cfg.nano) key ^= 0x4e414e4f00000000ull | (uint64_t(cfg.ranks) << 8);
  const int shards = cfg.nano ? 4 : 13;
  for (int i = 1; i <= shards; ++i) {
    char shard[80];
    std::snprintf(shard, sizeof shard, "consolidated-%05d-of-%05d.safetensors", i, shards);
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
    image = ResidentImage::open_for(cache, key, cfg.layers + 1, payload, &replaced);
    DGPP_LOG_INFO("NemoChonk rank {}: resident image {}/{} layers", rank, image->present(), cfg.layers + 1);
  }
  std::unique_ptr<void, decltype(&std::free)> staging(
      std::aligned_alloc(4096, (staging_bytes(cfg) + 4095) & ~size_t(4095)), &std::free);
  if (!staging) throw std::bad_alloc();
  auto* base = static_cast<uint8_t*>(staging.get());
  for (int i = 0; i <= (vision ? cfg.vision_global : cfg.layers + int(mtp)); ++i) {
    if (i == cfg.draft && !mtp) continue;
    // A distinct image keeps the target reusable when switching MTP.
    if (i == cfg.draft && !cache.empty()) {
      bool replaced = false;
      image = ResidentImage::open_for(cache, key ^ 0x4d54500000000001ull, 1, payload, &replaced);
    }
    if (i == cfg.vision_first && !cache.empty()) {
      bool replaced = false;
      image = ResidentImage::open_for(cache, key ^ 0x5649540000000001ull, 31, payload, &replaced);
    }
    const int entry = i >= cfg.vision_first ? i - cfg.vision_first : i == cfg.draft ? 0 : i;
    const auto l = layout(i, cfg);
    std::string prefix;
    if (i < cfg.layers) prefix = "layers." + std::to_string(i - (cfg.pattern[i] == 'E')) + ".";
    else if (i == cfg.draft) prefix = "mtp_layers.0.";
    else if (i < cfg.vision_global && i >= cfg.vision_first)
      prefix = "vision_encoder.transformer.layers." + std::to_string(entry) + ".";
    if (!image || !image->try_read_layer(entry, base, l.bytes)) {
      l.materialize(tensors, prefix, rank, base);
      if (image) image->write_layer(entry, base, l.bytes);
    }
    upload(i, l, base);
    if (i < cfg.layers && i % 10 == 0) DGPP_LOG_INFO("NemoChonk rank {}: loaded layer {}/{}", rank, i, cfg.layers);
  }
}
}  // namespace dgpp::nemo
