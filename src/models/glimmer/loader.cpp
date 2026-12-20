#include "models/glimmer/loader.hpp"

#include <cmath>
#include <fstream>
#include <unordered_set>

#include "engine/decode_outputs.hpp"
#include "kernels/moe_w4a4.hpp"
#include "loaders/architecture.hpp"
#include "models/dflash2/drafter.hpp"
#include "models/moe.hpp"

namespace dgpp {
namespace {
using minijson::Value;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("Muse Glimmer: " + what);
}
std::string contents(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(f), {}};
}
int dim(const Value& o, const char* name, int limit = 1048576) {
  const auto& v = o.at(name);
  require(v.kind() == Value::Kind::Int && v.as_int() > 0 && v.as_int() <= limit, name);
  return static_cast<int>(v.as_int());
}
float positive(const Value& o, const char* name) {
  const auto v = static_cast<float>(o.at(name).as_double());
  require(std::isfinite(v) && v > 0, name);
  return v;
}
const std::string prefix = "model.language_model.";
std::string layer_prefix(int i) {
  return prefix + "layers." + std::to_string(i) + ".";
}

void add_matrix(std::vector<GlimmerTensor>& t, const std::string& base, int n, int k,
                bool mlp = false, bool w4a16 = false) {
  t.push_back({base + ".weight", DType::U8, {n, k / 2}});
  t.push_back({base + ".weight_scale", DType::F8_E4M3, {n, k / 16}});
  t.push_back({base + ".weight_scale_2", DType::F32,
               mlp ? std::vector<int64_t>{} : std::vector<int64_t>{1}});
  if (mlp && !w4a16) t.push_back({base + ".input_scale", DType::F32, {}});
}

float scalar(const LoaderTensorMap& tensors, const std::string& name) {
  float v;
  std::memcpy(&v, tensors.at(name)->data, sizeof(v));
  require(v > 0 && std::isfinite(v) && std::isfinite(1.f / v), "bad scale " + name);
  return v;
}
}  // namespace

GlimmerConfig GlimmerConfig::load(const std::string& dir) {
  const auto source = contents(dir + "/config.json");
  const auto root = minijson::parse_document(source).root;
  require(detect_architecture(root) == ModelArchitecture::MuseGlimmer, "architecture");
  const auto& quant = root.at("quantization_config");
  require(quant.at("quant_method").as_string() == "modelopt" &&
              quant.at("quant_algo").as_string() == "MIXED_PRECISION",
          "expected the NVFP4 ModelOpt release");
  const auto& t = root.at("text_config");
  require(t.at("model_type").as_string() == "muse_glimmer_text" && dim(t, "head_dim") == 128 &&
              !t.at("attention_bias").as_bool(true) && !t.at("tie_word_embeddings").as_bool(true) &&
              t.at("hidden_activation").as_string() == "silu",
          "unsupported text architecture");
  GlimmerConfig c;
  c.hidden_size = dim(t, "hidden_size", 8192);
  c.intermediate_size = dim(t, "intermediate_size", 65536);
  c.num_hidden_layers = dim(t, "num_hidden_layers", 256);
  c.num_attention_heads = dim(t, "num_attention_heads", 128);
  c.num_key_value_heads = dim(t, "num_key_value_heads", 128);
  c.vocab_size = dim(t, "vocab_size");
  // The mixed-precision layer map distinguishes the weight-only export
  // from running the official NVFP4 checkpoint with BF16 activations.
  if (const auto* map = quant.find("quantized_layers")) {
    const bool embed = map->find(prefix + "embed_tokens") != nullptr;
    require(map->is_object() && embed == (map->find("lm_head") != nullptr),
            "embedding and head must use the same precision");
    c.w4a16 = !embed;
    if (c.w4a16) {
      for (int l = 0; l < c.num_hidden_layers; ++l) {
        for (const char* proj : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                 "self_attn.gate_proj", "self_attn.o_proj", "mlp.gate_proj",
                                 "mlp.up_proj", "mlp.down_proj"}) {
          const auto key = layer_prefix(l) + proj;
          const auto* entry = map->find(key);
          require(entry && entry->at("quant_algo").as_string() == "W4A16_NVFP4" &&
                      dim(*entry, "group_size") == 16,
                  "expected W4A16_NVFP4 group 16 for " + key);
        }
      }
    }
  }
  c.sliding_window = dim(t, "sliding_window");
  c.max_position_embeddings = dim(t, "max_position_embeddings");
  c.eps = positive(t, "rms_norm_eps");
  c.post_eps = positive(t, "post_norm_eps");
  c.q_scale = positive(t, "qk_scale_factor");
  c.multiplier = positive(t, "output_multiplier");
  c.cap = positive(t, "final_logit_softcapping");
  const auto& rope = t.at("rope_parameters");
  require(rope.at("rope_type").as_string() == "default", "unsupported rotary scaling");
  c.theta = positive(rope, "rope_theta");
  const auto& types = t.at("layer_types").items();
  const auto& bases = t.at("layer_rope_theta").items();
  require(types.size() == static_cast<size_t>(c.num_hidden_layers) && bases.size() == types.size(),
          "layer type or rotary base count");
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    require(types[l].as_string() == (c.local(l) ? "sliding_attention" : "full_attention") &&
                bases[l].as_double(-1) == (c.local(l) ? c.theta : 0.),
            "layer pattern at " + std::to_string(l));
  }
  if (const auto* v = root.find("vision_config")) {
    require(c.hidden_size == 6656 && v->at("model_type").as_string() == "muse_glimmer_vision" &&
                dim(*v, "hidden_size") == 1536 && dim(*v, "intermediate_size") == 8960 &&
                dim(*v, "num_hidden_layers") == 50 && dim(*v, "num_attention_heads") == 16 &&
                dim(*v, "patch_size") == 14 && dim(*v, "patch_temporal") == 2 &&
                dim(*v, "merge_size") == 2 && dim(*v, "pos_emb_height") == 32 &&
                dim(*v, "pos_emb_width") == 32 && positive(*v, "layer_norm_eps") == 1e-5f &&
                v->at("hidden_act").as_string() == "gelu" &&
                positive(v->at("rope_parameters"), "rope_theta") == 10000.f &&
                dim(root, "out_hidden_size") == 6144 &&
                dim(root, "projector_hidden_size") == 4096 &&
                root.at("projector_hidden_act").as_string() == "gelu" &&
                dim(root, "image_token_id") == 200092 && dim(root, "video_token_id") == 200091 &&
                c.vocab_size > 200092,
            "unsupported vision_config or media tokens");
    c.vision = true;
  }
  const auto generation = contents(dir + "/generation_config.json");
  const auto gen = minijson::parse_document(generation).root;
  for (const auto& id : gen.at("eos_token_id").items()) {
    require(id.kind() == Value::Kind::Int && id.as_int() >= 0 && id.as_int() < c.vocab_size,
            "eos_token_id");
    c.eos_token_ids.push_back(id.as_int());
  }
  require(!c.eos_token_ids.empty() && c.eos_token_ids.front() == t.at("eos_token_id").as_int(-1),
          "EOS mismatch");
  GlimmerGeometry::from_config(c, 0, 1, LoaderHeadSharding::Full);
  return c;
}

void GlimmerConfig::set_draft(const std::string& dir) {
  const auto source = contents(dir + "/config.json");
  const auto root = minijson::parse_document(source).root;
  const auto& q = root.at("quantization_config");
  require(q.at("quant_method").as_string() == "modelopt" &&
              q.at("quant_algo").as_string() == "W4A16_NVFP4" && dim(q, "group_size") == 16 &&
              dim(root, "num_target_layers") == num_hidden_layers,
          "engine.dflash_model requires the matching NVFP4 assistant");
  auto d = DFlash2Config::parse(root);
  require(!d.block_causal && d.block_size == 16 && d.selector_rank == 256 && d.logit_softcap == 0,
          "assistant block or selector");
  // The convolution and attention are length-polymorphic. Run an anchor
  // and seven masks within the engine's per-request rollback capacity.
  d.block_size = std::min(d.block_size, kSpecRows);
  d.validate_against({hidden_size, vocab_size, num_hidden_layers, max_position_embeddings});
  draft = std::move(d);
  draft_dir = dir;
}

GlimmerGeometry GlimmerGeometry::from_config(const GlimmerConfig& c, int rank, int w,
                                             LoaderHeadSharding head) {
  require((w == 1 || w == 2 || w == 4) && rank >= 0 && rank < w, "requires 1, 2 or 4 ranks");
  const int q = c.num_attention_heads, k = c.num_key_value_heads;
  require(q > 0 && k > 0 && q % w == 0 && q % k == 0 && (k % w == 0 || w % k == 0) &&
              c.intermediate_size % (128 * w) == 0 && c.hidden_size % 128 == 0 &&
              c.vocab_size % (16 * w) == 0,
          "invalid TP geometry");
  const int kv = std::max(1, k / w);
  const int group = q / w / kv;
  require(group >= 1 && group <= 16 && 16 % group == 0, "unsupported GQA ratio");
  const int v = head == LoaderHeadSharding::Full ? c.vocab_size : c.vocab_size / w;
  return {rank,
          w,
          q / w,
          kv,
          rank * k / w,
          c.intermediate_size / w,
          head == LoaderHeadSharding::Full ? 0 : v * rank,
          v};
}

std::vector<GlimmerTensor> GlimmerLoaderFamily::layer_table(const Config& c, int l) {
  const auto p = layer_prefix(l);
  std::vector<Expected> t;
  for (const char* norm : {"input", "post_attention", "pre_feedforward", "post_feedforward"})
    t.push_back({p + norm + "_layernorm.weight", DType::BF16, {c.hidden_size}});
  const int H = c.hidden_size, Q = 128 * c.num_attention_heads, K = 128 * c.num_key_value_heads;
  const auto a = p + "self_attn.";
  add_matrix(t, a + "q_proj", Q, H);
  add_matrix(t, a + "k_proj", K, H);
  add_matrix(t, a + "v_proj", K, H);
  add_matrix(t, a + "gate_proj", Q, H);
  add_matrix(t, a + "o_proj", H, Q);
  add_matrix(t, p + "mlp.gate_proj", c.intermediate_size, H, true, c.w4a16);
  add_matrix(t, p + "mlp.up_proj", c.intermediate_size, H, true, c.w4a16);
  add_matrix(t, p + "mlp.down_proj", H, c.intermediate_size, true, c.w4a16);
  return t;
}

std::vector<GlimmerTensor> GlimmerLoaderFamily::global_table(const Config& c) {
  std::vector<Expected> t{{prefix + "norm.weight", DType::BF16, {c.hidden_size}}};
  if (c.w4a16) {
    t.push_back({prefix + "embed_tokens.weight", DType::BF16, {c.vocab_size, c.hidden_size}});
    t.push_back({"lm_head.weight", DType::BF16, {c.vocab_size, c.hidden_size}});
  } else {
    add_matrix(t, prefix + "embed_tokens", c.vocab_size, c.hidden_size);
    add_matrix(t, "lm_head", c.vocab_size, c.hidden_size);
  }
  return t;
}

void GlimmerLoaderFamily::validate_binding(const Config& c, const PresentMap& present) {
  std::unordered_set<std::string> names;
  auto check = [&](const std::vector<Expected>& entries) {
    for (const auto& e : entries) {
      const auto it = present.find(e.name);
      require(it != present.end() && it->second.dtype == e.dtype && it->second.shape == e.shape,
              "missing or malformed tensor " + e.name);
      names.insert(e.name);
    }
  };
  check(global_table(c));
  for (int l = 0; l < c.num_hidden_layers; ++l) check(layer_table(c, l));
  for (const auto& [name, desc] : present)
    require(names.count(name) || (c.vision && name.starts_with("model.vision_")),
            "unexpected tensor " + name);
}

void GlimmerLoaderFamily::check_sources(const Config& c, const LoaderTensorMap& t) {
  for (int l = 0; l < c.num_hidden_layers; ++l) {
    const auto p = layer_prefix(l);
    const auto a = p + "self_attn.";
    if (!c.w4a16) {
      const float q = scalar(t, a + "q_proj.weight_scale_2");
      for (const char* m : {"k_proj", "v_proj", "gate_proj"})
        require(scalar(t, a + m + ".weight_scale_2") == q, "QKVG scales differ at " + p);
      require(scalar(t, p + "mlp.gate_proj.input_scale") == scalar(t, p + "mlp.up_proj.input_scale"),
              "gate and up activation scales differ at " + p);
    }
    for (const auto& e : layer_table(c, l))
      if (e.dtype == DType::F32) scalar(t, e.name);
  }
}

bool GlimmerLoaderFamily::digest_included(const Expected& e) {
  return (e.dtype == DType::BF16 && e.name != "lm_head.weight") || e.dtype == DType::F32 ||
         e.name.starts_with(prefix + "embed_tokens.");
}

// The same row/column slice operates on codes and scale bytes. Q, K, V
// and the output gate share one destination, with per-panel scales on W4A16.
struct GlimmerLoaderFamily::Builder : WeightBuilder<Expected> {
  const Geometry& geo;
  GlimmerLayer& layer;
  bool native, w4a16;
  Builder(const Config& c, const Geometry& g, const std::vector<Expected>& table_,
          const std::unordered_map<std::string, const Expected*>& by_name_, LayerBump& b,
          GlimmerLayer& out, const LoaderTensorMap& tensors_, std::vector<DequantJob>& jobs_,
          std::vector<PackJob>& packs_, bool copy_)
      : WeightBuilder(table_, by_name_, b, tensors_, jobs_, packs_, copy_, g.rank, g.world,
                      who_name()),
        geo(g),
        layer(out),
        native(c.native), w4a16(c.w4a16) {}
  static const char* who_name() { return GlimmerLoaderFamily::who(); }
  bool replicated(const Expected& e) const override { return digest_included(e); }

  struct Slice {
    std::string name;
    int row, rows, col = 0;
  };
  template <bool WeightOnly = false>
  auto matrix(int k, std::initializer_list<Slice> slices, bool pack = false) {
    int n = 0;
    for (const auto& s : slices) n += s.rows;
    const int factors = WeightOnly ? n / 64 : 1;
    auto* scale = static_cast<float*>(bump.alloc(factors * sizeof(float)));
    auto plane = [&](const char* suffix, int divisor) {
      const size_t width = static_cast<size_t>(k / divisor);
      auto* dst = static_cast<uint8_t*>(bump.alloc(width * n));
      size_t at = 0;
      for (const auto& s : slices) {
        const auto& e = expected(s.name + suffix);
        const size_t stride = static_cast<size_t>(e.shape[1]);
        check_range(e.name, s.row, s.rows, e.shape[0]);
        check_range(e.name, s.col / divisor, k / divisor, e.shape[1]);
        if (copy) {
          const auto& t = source(e.name);
          const auto* src = static_cast<const uint8_t*>(t.data) + stride * s.row + s.col / divisor;
          auto* p = bump.host(dst) + at;
          if (WeightOnly || pack) {
            if (divisor == 2)
              pack_dense_nvfp4_plane<64>(p, src, stride, s.rows, k);
            else
              pack_dense_nvfp4_plane<8>(p, src, stride, s.rows, k);
          } else if (stride == width)
            std::memcpy(p, src, width * s.rows);
          else
            for (int i = 0; i < s.rows; ++i) std::memcpy(p + i * width, src + i * stride, width);
          consumed(t);
        }
        note_read(e, width * s.rows);
        at += width * s.rows;
      }
      return dst;
    };
    if constexpr (WeightOnly) {
      int panel = 0;
      for (const auto& s : slices) {
        require(s.rows % 64 == 0 && k % 128 == 0, "invalid W4A16 panel dimensions");
        const auto& eg = expected(s.name + ".weight_scale_2");
        if (copy)
          std::fill_n(bump.host(scale) + panel, s.rows / 64, scalar(tensors, eg.name));
        note_read(eg, sizeof(float));
        panel += s.rows / 64;
      }
      return GlimmerW4A16{plane(".weight", 2), plane(".weight_scale", 16), scale, n, k};
    } else {
      const auto& eg = expected(slices.begin()->name + ".weight_scale_2");
      if (copy) *bump.host(scale) = 1.f / scalar(tensors, eg.name);
      note_read(eg, sizeof(float));
      return Fp4Matrix{plane(".weight", 2), plane(".weight_scale", 16), scale, n, k};
    }
  }

  void build_layer(int l) {
    layer.layer = l;
    const auto p = layer_prefix(l);
    layer.pre_attn = load_bf16(p + "input_layernorm.weight");
    layer.post_attn = load_bf16(p + "post_attention_layernorm.weight");
    layer.pre_ffn = load_bf16(p + "pre_feedforward_layernorm.weight");
    layer.post_ffn = load_bf16(p + "post_feedforward_layernorm.weight");
    const int h = static_cast<int>(expected(p + "input_layernorm.weight").numel());
    const int q = geo.heads * 128, k = geo.kv_heads * 128, i = geo.inter;
    const auto a = p + "self_attn.";
    auto bind = [&]<bool WeightOnly>(auto& dst) {
      dst.qkvg = matrix<WeightOnly>(h, {{a + "q_proj", rank * q, q},
                                        {a + "k_proj", geo.kv_begin * 128, k},
                                        {a + "v_proj", geo.kv_begin * 128, k},
                                        {a + "gate_proj", rank * q, q}});
      dst.o = matrix<WeightOnly>(q, {{a + "o_proj", 0, h, rank * q}});
      dst.gate = matrix<WeightOnly>(h, {{p + "mlp.gate_proj", rank * i, i}}, native);
      dst.up = matrix<WeightOnly>(h, {{p + "mlp.up_proj", rank * i, i}}, native);
      dst.down = matrix<WeightOnly>(i, {{p + "mlp.down_proj", 0, h, rank * i}}, native);
    };
    if (w4a16) {
      bind.template operator()<true>(layer.w4);
      return;
    }
    bind.template operator()<false>(layer);
    layer.input_scale = load_f32(p + "mlp.gate_proj.input_scale");
    layer.down_scale = load_f32(p + "mlp.down_proj.input_scale");
  }
};

void GlimmerLoaderFamily::build_globals(const Config& c, const Geometry& geo,
                                        const LoaderTensorMap& tensors, LayerBump& bump,
                                        GlobalsResident& out, uint64_t& bytes, uint64_t& verbatim,
                                        LoaderHeadSharding) {
  auto table = global_table(c);
  std::unordered_map<std::string, const Expected*> names;
  for (const auto& e : table) names.emplace(e.name, &e);
  GlimmerLayer unused;
  std::vector<DequantJob> jobs;
  std::vector<PackJob> packs;
  Builder b(c, geo, table, names, bump, unused, tensors, jobs, packs, !bump.counting);
  out.norm = b.load_bf16(prefix + "norm.weight");
  if (c.w4a16) {
    out.bf16_embed = b.load_bf16(prefix + "embed_tokens.weight", true);
    out.bf16_head = b.load_bf16_rows("lm_head.weight", geo.lm_vocab_begin, geo.lm_vocab_count, true);
  } else {
    out.embed = b.matrix(c.hidden_size, {{prefix + "embed_tokens", 0, c.vocab_size}});
    out.head = b.matrix(c.hidden_size, {{"lm_head", geo.lm_vocab_begin, geo.lm_vocab_count}});
  }
  bytes += b.source_bytes;
  verbatim += b.verbatim_bytes;
}

size_t GlimmerLoaderFamily::globals_bytes(const Config& c, int rank, int world,
                                          LoaderHeadSharding head) {
  LayerBump b;
  b.counting = true;
  b.capacity = SIZE_MAX;
  GlimmerGlobals globals;
  uint64_t bytes = 0, verbatim = 0;
  build_globals(c, Geometry::from_config(c, rank, world, head), {}, b, globals, bytes, verbatim,
                head);
  return b.cursor;
}

bool GlimmerConfig::bf12_vocabulary() const {
  return w4a16 && hidden_size >= kBf12Super && hidden_size % 256 == 0 &&
         bf12_shape_ok(vocab_size, hidden_size);
}

size_t GlimmerLoaderFamily::globals_side_bytes(const Config& c, int rank, int world,
                                               LoaderHeadSharding head) {
  if (!c.bf12_vocabulary()) return 0;
  const auto g = Geometry::from_config(c, rank, world, head);
  return (static_cast<size_t>(c.vocab_size) + g.lm_vocab_count) * c.hidden_size * sizeof(uint16_t);
}

template class ResidentLayerStream<GlimmerLoaderFamily>;

GlimmerStream::GlimmerStream(const GlimmerConfig& c, const std::string& dir, int rank, int world)
    : ResidentLayerStream(c, dir, rank, world, LoaderResidency::Resident,
                          LoaderHeadSharding::VocabSharded, false) {
  open_resident_image();
}

namespace {
size_t build_draft(const GlimmerConfig& c, const GlimmerGeometry& g, const LoaderTensorMap& tensors,
                   LayerBump& bump, DFlash2Weights& w, const MoeExpertView*& views) {
  using Family = GlimmerLoaderFamily;
  using Layout = DFlash2Nvfp4;
  const auto& d = c.draft;
  const int h = d.hidden_size, t = d.conv_taps, r = d.selector_rank, v = d.vocab_size;
  require(d.tp_divisible(g.world) && d.local_intermediate(g.world) % 128 == 0,
          "assistant TP dimensions");
  const auto slice = d.tp_slice(g.rank, g.world);
  const int q = slice.heads * 128, k = slice.kv_heads * 128, i = slice.inter;
  const int q0 = slice.head_begin * 128, k0 = slice.kv_begin * 128, i0 = slice.inter_begin;
  std::vector<GlimmerTensor> table;
  auto bf = [&](const std::string& name, std::vector<int64_t> shape) {
    table.push_back({name, DType::BF16, std::move(shape)});
  };
  auto fp = [&](const std::string& name, int n, int cols) {
    add_matrix(table, name, n, cols);
    table.back().shape.clear();  // assistant globals are rank-zero scalars
  };
  bf("hidden_norm.weight", {h});
  bf("norm.weight", {h});
  bf("candidate_selector.predecessor_codebook", {v, r});
  bf("candidate_selector.successor_codebook", {v, r});
  bf("candidate_selector.hidden_projection.weight", {r, h});
  fp("fc", h, d.fc_in());
  for (int l = 0; l < d.num_hidden_layers; ++l) {
    const auto p = "layers." + std::to_string(l) + ".";
    bf(p + "input_layernorm.weight", {h});
    bf(p + "post_attention_layernorm.weight", {h});
    for (const char* n : {"attention_conv.", "mlp_conv."}) {
      bf(p + n + "base_kernel", {2, t, h});
      bf(p + n + "kernel_projection.weight", {2 * t * d.conv_groups(), h});
    }
    const auto a = p + "self_attn.";
    bf(a + "q_norm.weight", {128});
    bf(a + "k_norm.weight", {128});
    fp(a + "q_proj", d.q_row(), h);
    fp(a + "k_proj", d.kv_row(), h);
    fp(a + "v_proj", d.kv_row(), h);
    fp(a + "o_proj", h, d.q_row());
    fp(p + "mlp.gate_proj", d.intermediate_size, h);
    fp(p + "mlp.up_proj", d.intermediate_size, h);
    fp(p + "mlp.down_proj", h, d.intermediate_size);
  }
  std::unordered_map<std::string, const GlimmerTensor*> names;
  for (const auto& e : table) {
    names.emplace(e.name, &e);
    if (bump.counting) continue;
    auto it = tensors.find(e.name);
    require(it != tensors.end() && it->second->dtype == e.dtype && it->second->shape == e.shape,
            "invalid assistant tensor " + e.name);
  }
  require(bump.counting || tensors.size() == names.size(), "unexpected assistant tensors");
  GlimmerLayer unused;
  std::vector<DequantJob> jobs;
  std::vector<PackJob> packs;
  Family::Builder b(c, g, table, names, bump, unused, tensors, jobs, packs, !bump.counting);
  w.hidden_norm = b.load_bf16("hidden_norm.weight");
  w.norm = b.load_bf16("norm.weight");
  w.pred_codebook = b.load_bf16("candidate_selector.predecessor_codebook");
  w.succ_codebook = b.load_bf16("candidate_selector.successor_codebook");
  w.hidden_projection = b.load_bf16("candidate_selector.hidden_projection.weight");
  const int start = Layout::Count * d.num_hidden_layers;
  std::vector<MoeExpertView> host(start + d.target_layer_ids.size());
  for (int l = 0; l < d.num_hidden_layers; ++l) {
    const auto p = "layers." + std::to_string(l) + ".";
    const auto a = p + "self_attn.";
    auto& x = w.layers.emplace_back();
    x.input_norm = b.load_bf16(p + "input_layernorm.weight");
    x.post_norm = b.load_bf16(p + "post_attention_layernorm.weight");
    x.q_norm = b.load_bf16(a + "q_norm.weight");
    x.k_norm = b.load_bf16(a + "k_norm.weight");
    x.attn_conv_base = b.load_bf16(p + "attention_conv.base_kernel");
    x.attn_conv_kp = b.load_bf16(p + "attention_conv.kernel_projection.weight");
    x.mlp_conv_base = b.load_bf16(p + "mlp_conv.base_kernel");
    x.mlp_conv_kp = b.load_bf16(p + "mlp_conv.kernel_projection.weight");
    if (!bump.counting) {
      const float s = scalar(tensors, a + "q_proj.weight_scale_2");
      require(s == scalar(tensors, a + "k_proj.weight_scale_2") &&
                  s == scalar(tensors, a + "v_proj.weight_scale_2"),
              "assistant QKV scales differ at " + p);
    }
    auto* m = host.data() + l * Layout::Count;
    auto qkv = b.matrix(h, {{a + "q_proj", q0, q}, {a + "k_proj", k0, k}, {a + "v_proj", k0, k}});
    m[Layout::Qkv] = MoeExpertView::of(qkv);
    if (!bump.counting) {
      qkv.payload += static_cast<size_t>(q) * h / 2;
      qkv.scales += static_cast<size_t>(q) * h / 16;
      qkv.rows -= q;
      m[Layout::Kv] = MoeExpertView::of(qkv);
    }
    m[Layout::Output] = MoeExpertView::of(b.matrix(q, {{a + "o_proj", 0, h, q0}}));
    m[Layout::Gate] = MoeExpertView::of(b.matrix(h, {{p + "mlp.gate_proj", i0, i}}));
    m[Layout::Up] = MoeExpertView::of(b.matrix(h, {{p + "mlp.up_proj", i0, i}}));
    m[Layout::Down] = MoeExpertView::of(b.matrix(i, {{p + "mlp.down_proj", 0, h, i0}}));
  }
  for (int j = 0; j < static_cast<int>(d.target_layer_ids.size()); ++j)
    host[start + j] = MoeExpertView::of(b.matrix(h, {{"fc", 0, h, j * h}}));
  const size_t bytes = host.size() * sizeof(MoeExpertView);
  auto* dst = static_cast<MoeExpertView*>(bump.alloc(bytes));
  if (!bump.counting) std::memcpy(bump.host(dst), host.data(), bytes);
  views = dst;
  return bump.cursor;
}
}  // namespace

size_t GlimmerLoaderFamily::draft_bytes(const Config& c, const Geometry& g) {
  LayerBump b;
  b.counting = true;
  b.capacity = SIZE_MAX;
  DFlash2Weights w;
  const MoeExpertView* unused = nullptr;
  return build_draft(c, g, {}, b, w, unused);
}

DFlash2Weights GlimmerLoaderFamily::load_draft(const Config& c, const Geometry& g,
                                               const MoeExpertView*& views) {
  auto file = SafetensorsFile::open(c.draft_dir + "/model.safetensors");
  LoaderTensorMap tensors;
  file->for_each([&](const TensorInfo& t) { tensors.emplace(t.name, &t); });
  LayerBump b;
  b.init(draft_bytes(c, g));
  std::vector<uint8_t> mirror(b.capacity);
  b.stage = mirror.data();
  DFlash2Weights w;
  w.bytes = build_draft(c, g, tensors, b, w, views);
  DGPP_CUDA_OK(cudaMemcpy(b.base, b.stage, w.bytes, cudaMemcpyHostToDevice));
  w.arena = std::exchange(b.base, nullptr);
  return w;
}

}  // namespace dgpp
