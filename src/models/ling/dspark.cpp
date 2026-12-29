#include "models/ling/dspark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "common/resident_image_dir.hpp"
#include "kernels/dflash2.hpp"
#include "kernels/dsa.hpp"
#include "kernels/kernels.hpp"
#include "loaders/resident_image.hpp"
#include "loaders/safetensors.hpp"
#include "models/ling/attention.hpp"
#include "models/ling/dspark_kernels.hpp"
#include "models/ling/forward.hpp"

namespace dgpp::ling::dspark {
namespace {
constexpr int TP = 4, Rank = 256, Splits = 8, Heads = A * TP;
static_assert(Page == kv_block && L == latent_dim && Rot == rope_dim);
using std::string;
void require(bool ok, const string& what) {
  if (!ok) throw std::invalid_argument("Ling DSpark: unsupported or missing " + what);
}
}  // namespace

DFlash2Config config(const Config& c) {
  require(c.world == TP && c.layers() == 72 && c.hidden == H && c.vocab == V && c.heads == Heads &&
              c.q_rank == Q && c.inner == TP * I,
          "target geometry (Ling 3.3 Flash TP4)");
  std::ifstream f(c.dspark_dir + "/config.json");
  require(bool(f), "config.json");
  const string text(std::istreambuf_iterator<char>(f), {});
  const auto document = minijson::parse_document(text);
  const auto& root = document.root;
  const auto& t = root.at("text_config");
  const auto& d = root.at("dspark_config");
  const auto& architectures = d.at("architectures").items();
  require(root.at("dspark_bundle_format").as_string() == "namespaced_safetensors" &&
              root.at("dspark_bundle_version").as_int() == 1 && architectures.size() == 1 &&
              architectures.front().as_string() == "LingV3ForCausalLMDSparkMLA",
          "architecture");
  require(d.at("quantization_config").is_null() && d.at("attention_type").as_string() == "mla" &&
              d.at("markov_head_type").as_string() == "vanilla" &&
              d.at("confidence_head_with_markov").as_bool() &&
              d.at("confidence_head_pre_norm").as_bool(),
          "draft heads or precision");
  for (auto [name, expected] :
       std::initializer_list<std::pair<const char*, int>>{{"num_hidden_layers", Layers},
                                                          {"num_target_layers", 72},
                                                          {"layer_group_size", 1},
                                                          {"num_attention_heads", Heads},
                                                          {"num_key_value_heads", Heads},
                                                          {"num_experts", E},
                                                          {"num_experts_per_tok", 4},
                                                          {"q_lora_rank", Q},
                                                          {"kv_lora_rank", L},
                                                          {"qk_nope_head_dim", head_dim},
                                                          {"qk_rope_head_dim", Rot},
                                                          {"v_head_dim", head_dim},
                                                          {"markov_rank", Rank},
                                                          {"block_size", Block},
                                                          {"swa_window_size", Window},
                                                          {"mask_token_id", 156894},
                                                          {"first_k_dense_replace", 0},
                                                          {"num_nextn_predict_layers", 0}})
    require(d.at(name).as_int(-1) == expected, name);
  for (auto [name, expected] :
       std::initializer_list<std::pair<const char*, double>>{{"hidden_size", H},
                                                             {"vocab_size", V},
                                                             {"num_hidden_layers", 72},
                                                             {"moe_intermediate_size", TP * I},
                                                             {"rms_norm_eps", 1e-6},
                                                             {"rope_theta", theta},
                                                             {"n_group", 8},
                                                             {"topk_group", 4},
                                                             {"routed_scaling_factor", 2.5}})
    require(t.at(name).as_double(-1) == expected, name);
  require(t.at("rope_interleave").as_bool() && t.at("norm_topk_prob").as_bool() &&
              t.at("scoring_func").as_string() == "sigmoid",
          "router or RoPE");
  DFlash2Config cfg;
  cfg.backbone = DFlash2Config::Backbone::LingMLA;
  cfg.num_hidden_layers = Layers;
  cfg.num_attention_heads = cfg.num_key_value_heads = Heads;
  cfg.intermediate_size = I * TP;
  cfg.hidden_size = H;
  cfg.vocab_size = V;
  cfg.head_dim = head_dim;
  cfg.rotary_dim = Rot;
  cfg.rope_theta = theta;
  cfg.max_position_embeddings = t.at("max_position_embeddings").as_int();
  require(cfg.max_position_embeddings == c.context, "max_position_embeddings");
  cfg.sliding_window = Window;
  cfg.mask_token_id = 156894;
  cfg.sample_from_anchor = true;
  cfg.selector_rank = Rank;
  cfg.conv_taps = 0;
  cfg.block_size = Block + 1;
  const auto& taps = d.at("target_layer_ids").items();
  require(taps.size() == Layers, "feature count");
  for (int i = 0; i < Layers; ++i) {
    const int layer = 55 + i * 8;
    require(taps[i].as_int(-1) == layer && !c.linear.at(layer), "target_layer_ids");
    cfg.target_layer_ids.push_back(layer);
  }
  cfg.validate_against({c.hidden, c.vocab, c.layers(), c.context});
  return cfg;
}

namespace {
struct Layer {
  const B *pre, *post, *qa, *qn, *qb, *ka, *kn, *kb, *gate, *output, *router, *experts;
  const float* bias;
};

// A sizing pass, an upload pass and a resident restore use the same layout.
// Expert gate/up rows and down columns are sharded at identical offsets.
// The three matrices of an expert are adjacent, with no per-matrix padding.
struct Layout {
  const SafetensorsFile* file = nullptr;
  std::unordered_set<string> seen;
  int rank = 0;
  uint8_t* device = nullptr;
  uint8_t* stage = nullptr;
  size_t bytes = 0;
  string prefix;
  template <class T>
  const T* take(size_t n, T*& dest) {
    const size_t at = bytes;
    bytes = (bytes + n * sizeof(T) + 255) & ~size_t{255};
    dest = stage ? reinterpret_cast<T*>(stage + at) : nullptr;
    return device ? reinterpret_cast<T*>(device + at) : nullptr;
  }
  const TensorInfo* tensor(const string& name, std::vector<int64_t> shape,
                           DType type = DType::BF16) {
    if (!file) return nullptr;
    const auto key = "dspark." + prefix + name;
    const auto& t = file->at(key);
    require(seen.insert(key).second && t.dtype == type && t.shape == shape, key);
    return &t;
  }
  enum class Slice { Whole, Rows, Columns, Taps };
  const B* matrix(const string& name, int n, int k = 0, Slice split = Slice::Whole) {
    const auto* t =
        tensor(name + ".weight", k ? std::vector<int64_t>{n, k} : std::vector<int64_t>{n});
    const int nr = split == Slice::Rows ? n / TP : n;
    const int nc = split == Slice::Columns ? k / TP : std::max(1, k);
    B* dest;
    auto dst = take(size_t(nr) * nc, dest);
    if (dest) {
      const auto* src = static_cast<const B*>(t->data);
      if (split == Slice::Taps) {
        for (int j = 0; j < Layers; ++j)
          for (int i = 0; i < n; ++i)
            std::memcpy(dest + (j * n + i) * H, src + i * k + j * H, H * 2);
      } else if (split == Slice::Columns) {
        for (int i = 0; i < n; ++i) std::memcpy(dest + i * nc, src + i * k + rank * nc, nc * 2);
      } else {
        if (split == Slice::Rows) src += size_t(rank) * nr * nc;
        std::memcpy(dest, src, size_t(nr) * nc * 2);
      }
    }
    return dst;
  }
  const float* confidence(const string& key, int n) {
    auto* t = tensor("confidence_head.proj." + key,
                     n == 1 ? std::vector<int64_t>{1} : std::vector<int64_t>{1, n});
    float* dst;
    auto result = take(n, dst);
    if (dst)
      for (int j = 0; j < n; ++j) dst[j] = bf16_bits_to_float(static_cast<const B*>(t->data)[j]);
    return result;
  }
  void layer(int i, DFlash2Weights& w, Layer* layers) {
    bytes = 0;
    prefix.clear();
    if (i == Layers) {
      w.fc = matrix("target_proj", H, Layers * H, Slice::Taps);
      w.hidden_norm = matrix("target_norm", H);
      w.norm = matrix("final_layernorm", H);
      w.pred_codebook = matrix("markov_head.markov_w1", V, Rank);
      w.succ_codebook = matrix("markov_head.markov_w2", V, Rank, Slice::Rows);
      w.succ_row0 = rank * (V / TP);
      w.confidence_weight = confidence("weight", H + Rank);
      w.confidence_bias = confidence("bias", 1);
      return;
    }
    auto& l = layers[i];
    prefix = "layers." + std::to_string(i) + ".";
    l.pre = matrix("input_layernorm", H);
    l.post = matrix("post_attention_layernorm", H);
    l.qa = matrix("attention.q_a_proj", Q, H);
    l.qn = matrix("attention.q_a_layernorm", Q);
    l.qb = matrix("attention.q_b_proj", Heads * query_dim, Q, Slice::Rows);
    l.ka = matrix("attention.kv_a_proj_with_mqa", L + Rot, H);
    l.kn = matrix("attention.kv_a_layernorm", L);
    l.kb = matrix("attention.kv_b_proj", Heads * 2 * head_dim, L, Slice::Rows);
    l.gate = matrix("attention.g_proj", Heads, H, Slice::Rows);
    l.output = matrix("attention.dense", H, Heads * head_dim, Slice::Columns);
    l.router = matrix("mlp.gate", E, H);
    auto* bias = tensor("mlp.gate.expert_bias", {E}, DType::F32);
    float* host;
    l.bias = take(E, host);
    if (host) std::memcpy(host, bias->data, E * 4);
    for (int e = 0; e <= E; ++e) {
      const string root = e == E ? "mlp.shared_experts." : "mlp.experts." + std::to_string(e) + ".";
      auto* gate = matrix(root + "gate_proj", I * TP, H, Slice::Rows);
      if (!e) l.experts = gate;
      matrix(root + "up_proj", I * TP, H, Slice::Rows);
      matrix(root + "down_proj", H, I * TP, Slice::Columns);
    }
  }
};

struct Sizes {
  size_t total = 0, peak = 0;
  std::array<size_t, Layers + 1> size;
  Sizes() {
    Layout layout;
    DFlash2Weights w;
    Layer layers[Layers];
    for (int j = 0; j <= Layers; ++j) {
      layout.layer(j, w, layers);
      size[j] = layout.bytes;
      total += layout.bytes;
      peak = std::max(peak, layout.bytes);
    }
  }
};

DFlash2Weights load_weights(const Config& c, int rank, Layer* layers) {
  auto file = SafetensorsFile::open(c.dspark_dir + "/draft_model.safetensors");
  std::unique_ptr<ResidentImage> image;
  const auto cache = resident_image_dir();
  if (!cache.empty()) {
    bool replaced = false;
    const uint64_t key = (0x4c44535000000100ull + rank) ^ file->header_fold();
    image = ResidentImage::open_for(cache, key, Layers + 1, file->payload_sample_fold(), &replaced);
    DGPP_LOG_INFO("Ling DSpark rank {}: resident image {} — {}/{} layers present", rank,
                  image->path(), image->present(), image->layers());
  }
  const Sizes sizes;
  DFlash2Weights w;
  w.bytes = sizes.total;
  DGPP_CUDA_OK(cudaMalloc(&w.arena, w.bytes));
  std::unique_ptr<void, decltype(&std::free)> stage(
      std::aligned_alloc(4096, (sizes.peak + 4095) & ~size_t(4095)), &std::free);
  if (!stage) throw std::bad_alloc();
  Layout layout;
  layout.rank = rank;
  layout.file = file.get();
  layout.device = static_cast<uint8_t*>(w.arena);
  for (int j = 0; j <= Layers; ++j) {
    const bool restored = image && image->try_read_layer(j, stage.get(), sizes.size[j]);
    layout.stage = restored ? nullptr : static_cast<uint8_t*>(stage.get());
    if (!restored) std::memset(stage.get(), 0, sizes.size[j]);
    layout.layer(j, w, layers);
    if (image && !restored) image->write_layer(j, stage.get(), layout.bytes);
    DGPP_CUDA_OK(cudaMemcpy(layout.device, stage.get(), layout.bytes, cudaMemcpyHostToDevice));
    layout.device += layout.bytes;
  }
  require(layout.seen.size() == file->tensor_count(), "unexpected draft weights");
  file->close_mapping(true);
  return w;
}

struct Work {
  uint8_t* base;
  size_t bytes = 0;
  template <class T>
  T* take(size_t count) {
    T* ptr = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
    bytes = (bytes + count * sizeof(T) + 255) & ~size_t{255};
    return ptr;
  }
  B *features, *kv, *normalized, *qa, *q, *g, *absorbed, *attention, *partial, *mid, *out;
  float *m, *l, *c, *context, *gate, *weights;
  int *selection, *counts, *ids, *identity, *zeros;
  Work(uint8_t* p, int tokens, int blocks, int decode) : base(p) {
    const size_t rows = std::max(1, decode / (Block + 1)) * Block;
    require(rows <= Page, "draft batch");
    features = take<B>(size_t(tokens) * H);
    kv = take<B>(std::max(rows, size_t(tokens)) * (L + Rot));
    normalized = take<B>(rows * H);
    qa = take<B>(rows * Q);
    q = take<B>(rows * A * query_dim);
    g = take<B>(rows * A);
    absorbed = take<B>(rows * A * (L + Rot));
    attention = take<B>(rows * A * head_dim);
    partial = take<B>(rows * H);
    m = take<float>(rows * Splits * A);
    l = take<float>(rows * Splits * A);
    c = take<float>(rows * Splits * A * L);
    context = take<float>(rows * A * L);
    gate = take<float>(rows * E);
    ids = take<int>(rows * 5);
    weights = take<float>(rows * 5);
    mid = take<B>(rows * 5 * I);
    out = take<B>(rows * 5 * H);
    selection = take<int>(rows * List);
    counts = take<int>(rows);
    identity = take<int>(blocks + 1);
    zeros = take<int>(rows);
  }
};
struct Free {
  void operator()(uint8_t* p) const { cudaFree(p); }
};
}  // namespace

void plan(MemoryPlan& p, const Config& c, int rows, int slots, int decode) {
  const auto cfg = config(c);
  require(rows >= Block && decode >= Block + 1, "row capacity");
  std::vector<std::pair<string, size_t>> entries;
  DFlash2Drafter::plan_entries(cfg, TP, decode, rows, slots, V / TP, false, &entries,
                               Sizes{}.total);
  for (auto& [label, bytes] : entries) p.add(label, bytes);
  p.add("Ling DSpark MLA and MoE scratch",
        Work(nullptr, rows, p.context_tokens / Page, decode).bytes +
            size_t(Layers) * Page * (L + Rot) * sizeof(B));
}

struct Draft::Impl {
  DFlash2Host host;
  DFlash2Drafter& draft;
  Pool& pool;
  Pages pages;
  std::unique_ptr<uint8_t, Free> memory;
  Work w;
  Layer layers[Layers];
  Impl(const Config& c, Pool& pool_, const B* rope, DFlash2Host h, DFlash2Drafter& df)
      : host(std::move(h)),
        draft(df),
        pool(pool_),
        pages{host.device_tables, host.total_blocks, pool.coordinates(), rope},
        w(nullptr, host.max_tokens, host.total_blocks, host.max_decode_rows) {
    uint8_t* storage = nullptr;
    DGPP_CUDA_OK(cudaMalloc(&storage, w.bytes));
    memory.reset(storage);
    w = Work(storage, host.max_tokens, host.total_blocks, host.max_decode_rows);
    std::vector<int> mapping(host.total_blocks + 1);
    std::iota(mapping.begin(), mapping.end(), 0);
    DGPP_CUDA_OK(cudaMemcpy(w.identity, mapping.data(), mapping.size() * sizeof(int),
                            cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(cudaMemset(w.zeros, 0,
                            std::max(1, host.max_decode_rows / (Block + 1)) * Block * sizeof(int)));
    host.mla_layers = [this](int slots, const int* reqs, bool capture, const int64_t* pos,
                             B* residual,
                             B* hidden) { forward(slots, reqs, capture, pos, residual, hidden); };
    const auto cfg = config(c);
    draft.init(host, cfg, load_weights(c, host.rank, layers));
  }

  void linear(const B* x, const B* matrix, void* y, int rows, int n, int k,
              GemmOut type = GemmOut::BF16) {
    host.gemm->matmul(x, matrix, y, rows, n, k, DType::BF16, type, k, host.gemm_ws,
                      host.gemm_ws_bytes, host.stream);
  }

  void store(int rows, const int* reqs, const int64_t* positions) {
    dflash2_norm_f32_bf16(draft.acc(), draft.weights().hidden_norm, w.features, rows, H, eps,
                          host.stream);
    for (int i = 0; i < Layers; ++i) {
      linear(w.features, layers[i].ka, w.kv, rows, L + Rot, H);
      append(pages, reqs, positions, rows, w.kv, layers[i].kn, pool.draft_latent(i), host.stream);
    }
  }

  void forward(int slots, const int* reqs, bool capture, const int64_t* positions, B* x,
               B* hidden) {
    const int rows = slots * Block;
    const auto s = host.stream;
    auto* reducer = host.boundary();
    const auto destination = [&]() {
      auto* p = reducer->stage(rows, H);
      if (!p && capture) throw std::logic_error("Ling DSpark: graph fold exceeds latency slot");
      return p ? p : w.partial;
    };
    const auto fold = [&](B* p) {
      if (!capture && !reducer->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(s));
      reducer->reduce(p, rows, H);
      residual(x, p, rows, s);
    };
    for (int i = 0; i < Layers; ++i) {
      const auto& layer = layers[i];
      rmsnorm_bf16(x, layer.pre, w.normalized, rows, H, eps, s);
      linear(w.normalized, layer.qa, w.qa, rows, Q, H);
      rmsnorm_bf16(w.qa, layer.qn, w.qa, rows, Q, eps, s);
      linear(w.qa, layer.qb, w.q, rows, A * query_dim, Q);
      linear(w.normalized, layer.gate, w.g, rows, A, H);
      linear(w.normalized, layer.ka, w.kv, rows, L + Rot, H);
      B* cache = pool.draft_latent(i);
      for (int k = 0; k < slots; ++k)
        stage(pages, reqs[k], positions, k * Block, w.kv, layer.kn, cache, w.q, w.selection,
              w.counts, s);
      dsa_absorb_q(w.q, layer.kb, w.absorbed, rows, A, head_dim, head_dim, L, s, Rot, false);
      if (!dsa_attn_listed(w.absorbed, cache, w.zeros, w.selection, List, w.counts, rows, Splits, A,
                           L, Page, w.identity, pages.blocks + 1, 1.f / std::sqrt(float(query_dim)),
                           w.m, w.l, w.c, s, LatentFormat::kBf16, nullptr, Rot))
        throw std::logic_error("Ling DSpark: MLA geometry");
      dsa_attn_combine(w.m, w.l, w.c, rows, Splits, A, L, w.context, s);
      dsa_vout_gemm(w.context, layer.kb, w.attention, rows, A, head_dim, head_dim, L, s, false);
      gate_heads(w.attention, w.g, rows * A, s);
      auto* partial = destination();
      linear(w.attention, layer.output, partial, rows, H, A * head_dim);
      fold(partial);
      rmsnorm_bf16(x, layer.post, w.normalized, rows, H, eps, s);
      linear(w.normalized, layer.router, w.gate, rows, E, H, GemmOut::F32);
      partial = destination();
      experts(w.normalized, w.gate, layer.bias, layer.experts, w.ids, w.weights, w.mid, w.out,
              partial, rows, s);
      fold(partial);
    }
    rmsnorm_bf16(x, draft.weights().norm, hidden, rows, H, eps, s);
  }
};

Draft::Draft(const Config& c, Pool& pool, const B* rope, DFlash2Host h, DFlash2Drafter& df)
    : impl_(std::make_unique<Impl>(c, pool, rope, std::move(h), df)) {}
Draft::~Draft() = default;
void Draft::store(int rows, const int* reqs, const int64_t* positions) {
  impl_->store(rows, reqs, positions);
}
}  // namespace dgpp::ling::dspark
