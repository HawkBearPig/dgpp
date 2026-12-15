#include "models/ergo/loader.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "loaders/exl3_build.hpp"
#include "models/ergo/exponents.hpp"

namespace dgpp {
namespace {

// The replicated set (rank-invariant reads at world > 1): the norms, the
// residual gates, the head norms, the router with its bias and the expert
// norm scales. Everything else is a slice: the EXL3 matrices, the head's
// vocabulary rows and the embedding's.
bool is_replicated(const ErgoExpectedTensor& e) {
  switch (e.cls) {
    case ErgoWeightClass::FinalNorm:
    case ErgoWeightClass::LayerNorm:
    case ErgoWeightClass::ResidualGate:
    case ErgoWeightClass::HeadNorm:
    case ErgoWeightClass::Router:
    case ErgoWeightClass::ExpertNorm:
      return true;
    case ErgoWeightClass::Embed:
    case ErgoWeightClass::LmHead:
    case ErgoWeightClass::Attention:
    case ErgoWeightClass::DenseMlp:
    case ErgoWeightClass::SharedExpert:
    case ErgoWeightClass::RoutedExpert:
      return false;
  }
  return false;
}

std::string& resident_image_dir_storage() {
  static std::string dir;
  return dir;
}

bool& expert_parallel_storage() {
  static bool on = false;
  return on;
}

// The head's vocabulary rows of a rank: whole 128-blocks (the output
// rotation), the remainder blocks on the lowest ranks.
std::pair<int, int> lm_head_slice(const ErgoConfig& cfg, int rank, int world) {
  int64_t begin = 0, count = 0;
  exl3_block_split(cfg.vocab_size, world, rank, begin, count);
  return {static_cast<int>(begin), static_cast<int>(count)};
}

// An intermediate width's slice of a rank: whole 128-blocks, the remainder
// blocks on the HIGHEST ranks. Equal shares (rank * width / world) whenever
// the world divides the blocks, so worlds 1, 2 and 4 keep their slices.
void inter_block_split(int64_t total, int world, int rank, int64_t& begin, int64_t& count) {
  if (total <= 0 || total % kExl3Block != 0 || world < 1 || rank < 0 || rank >= world)
    throw std::invalid_argument("ergo loader: bad intermediate geometry");
  const int64_t blocks = total / kExl3Block, base = blocks / world, rem = blocks % world;
  if (base < 1) throw std::invalid_argument("ergo loader: fewer 128-blocks than ranks");
  const int64_t first_heavy = world - rem;  // ranks >= first_heavy hold one more block
  begin =
      (static_cast<int64_t>(rank) * base + std::max<int64_t>(0, rank - first_heavy)) * kExl3Block;
  count = (base + (rank >= first_heavy ? 1 : 0)) * kExl3Block;
}

// The embedding's rows of a rank: any split covers (a row gather).
std::pair<int, int> embed_slice(const ErgoConfig& cfg, int rank, int world) {
  const int64_t V = cfg.vocab_size;
  const int64_t begin = V * rank / world, end = V * (rank + 1) / world;
  return {static_cast<int>(begin), static_cast<int>(end - begin)};
}

// A sharded embedding row crosses the bus as three bf16 terms whose fp32
// sum is the value (models/ergo/forward.hpp): exact for every finite fp32
// whose low terms are not subnormal. The loader proves it on the rank's
// rows instead of assuming it.
bool three_bf16_terms_exact(float x) {
  const float a = bf16_bits_to_float(float_to_bf16_bits(x));
  const float r1 = x - a;
  const float b = bf16_bits_to_float(float_to_bf16_bits(r1));
  const float r2 = r1 - b;
  const float c = bf16_bits_to_float(float_to_bf16_bits(r2));
  const float sum = (a + b) + c;
  return c == r2 && std::memcmp(&sum, &x, 4) == 0;
}

// The globals' build as the layer builders are written: one grant
// sequence for the counting pass (the byte formula) and the copy.
struct GlobalsBuild {
  const std::vector<ErgoExpectedTensor>& table;
  std::unordered_map<std::string, const ErgoExpectedTensor*> by_name;
  const LoaderTensorMap* tensors;
  LayerBump& bump;
  bool copy;
  uint64_t source_bytes = 0;
  uint64_t verbatim_bytes = 0;
  std::string who = "ergo loader";

  GlobalsBuild(const std::vector<ErgoExpectedTensor>& table_, const LoaderTensorMap* tensors_, LayerBump& bump_,
               bool copy_)
      : table(table_), tensors(tensors_), bump(bump_), copy(copy_) {
    for (const auto& e : table) by_name.emplace(e.name, &e);
  }
  [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error(who + ": " + what); }
  const ErgoExpectedTensor& expected(const std::string& name) const {
    auto it = by_name.find(name);
    if (it == by_name.end()) fail("'" + name + "' missing from the global table (builder bug)");
    return *it->second;
  }
  const TensorInfo& source(const std::string& name) const {
    auto it = tensors->find(name);
    if (it == tensors->end() || !it->second) fail("global tensor not in checkpoint: " + name);
    return *it->second;
  }
  void consumed(const TensorInfo&) const {}
  void note_read(const ErgoExpectedTensor& e, size_t bytes) {
    source_bytes += bytes;
    if (is_replicated(e)) verbatim_bytes += bytes;
  }
  void check_range(const std::string& name, int64_t start, int64_t count, int64_t dim) const {
    if (start < 0 || count < 0 || count > dim || start > dim - count) fail("slice of '" + name + "' out of bounds");
  }

  template <int Bytes>
  void decode_table(const std::string& name, size_t row, size_t rows, size_t hidden, void* dst) {
    const auto span = [&](const char* suffix) {
      const auto& t = source(name + suffix);
      return std::span<const uint8_t>(static_cast<const uint8_t*>(t.data), t.nbytes());
    };
    const ErgoExponentDecoder decoder(span(".code"), span(".length"));
    const size_t blocks = rows * hidden / ErgoExponentDecoder::kBlock;
    const size_t stream_bytes = decoder.decode<Bytes>(
        span(".raw"), span(".offset"), span(".stream"), row * hidden / ErgoExponentDecoder::kBlock, blocks,
        {static_cast<uint8_t*>(dst), rows * hidden * Bytes});
    source_bytes += rows * hidden * (Bytes - 1) + stream_bytes + (blocks + 1) * 4 + 256 * 9;
  }

  void build(const ErgoConfig& cfg, const ErgoLocalGeometry& geo, ErgoGlobalsResident& out) {
    const size_t H = static_cast<size_t>(cfg.hidden_size);
    if (geo.embed_vocab_count > 0) {
      const size_t bytes = static_cast<size_t>(geo.embed_vocab_count) * H * 4;
      float* dst = static_cast<float*>(bump.alloc(bytes));
      if (copy) {
        float* h = bump.host(dst);
        if (cfg.exact_top) {
          decode_table<4>("embedding", geo.embed_vocab_begin, geo.embed_vocab_count, H, h);
        } else {
          const auto& e = expected("tok_embeddings.weight");
          const auto* src = static_cast<const uint8_t*>(source(e.name).data);
          std::memcpy(h, src + static_cast<size_t>(geo.embed_vocab_begin) * H * 4, bytes);
          note_read(e, bytes);
        }
        if (geo.world > 1) {
          const size_t n = static_cast<size_t>(geo.embed_vocab_count) * H;
          for (size_t i = 0; i < n; ++i)
            if (!three_bf16_terms_exact(h[i]))
              fail("tok_embeddings.weight holds a value that three bf16 terms cannot carry exactly (row " +
                   std::to_string(geo.embed_vocab_begin + static_cast<int64_t>(i / H)) +
                   "): the sharded embedding's transport would round it");
        }
      }
      out.embed = dst;
      out.embed_vocab_begin = geo.embed_vocab_begin;
      out.embed_vocab_count = geo.embed_vocab_count;
    } else {
      out.embed = nullptr;
      out.embed_vocab_begin = 0;
      out.embed_vocab_count = 0;
    }
    {
      const ErgoExpectedTensor& e = expected("norm.weight");
      float* dst = static_cast<float*>(bump.alloc(e.nbytes()));
      if (copy) std::memcpy(bump.host(dst), source(e.name).data, e.nbytes());
      note_read(e, e.nbytes());
      out.final_norm = dst;
    }
    if (geo.lm_vocab_count > 0 && cfg.exact_top) {
      auto* dst = static_cast<uint16_t*>(bump.alloc_side(static_cast<size_t>(geo.lm_vocab_count) * H * 2));
      if (copy) decode_table<2>("head", geo.lm_vocab_begin, geo.lm_vocab_count, H, bump.host(dst));
      out.bf16_head = dst;
    } else if (geo.lm_vocab_count > 0) {
      out.lm_head = exl3_load_rows(*this, "output", geo.lm_vocab_begin, geo.lm_vocab_count);
    } else {
      out.lm_head = Exl3Matrix{};
    }
    out.lm_vocab_begin = geo.lm_vocab_begin;
    out.lm_vocab_count = geo.lm_vocab_count;
  }
};

}  // namespace

// The per-class builders (loaders/weight_build.hpp's primitives and the
// EXL3 slices of loaders/exl3_build.hpp).
struct ErgoLoaderFamily::Builder : WeightBuilder<ErgoExpectedTensor> {
  const ErgoConfig& cfg;
  const ErgoLocalGeometry& geo;
  ErgoLayerResident& out;

  Builder(const ErgoConfig& cfg_, const ErgoLocalGeometry& geo_, const std::vector<ErgoExpectedTensor>& table_,
          const std::unordered_map<std::string, const ErgoExpectedTensor*>& by_name_, LayerBump& bump_,
          ErgoLayerResident& out_, const std::unordered_map<std::string, const TensorInfo*>& tensors_,
          std::vector<DequantJob>& jobs_, std::vector<PackJob>& packs_, bool copy_)
      : WeightBuilder<ErgoExpectedTensor>(table_, by_name_, bump_, tensors_, jobs_, packs_, copy_, geo_.rank,
                                          geo_.world, "ergo loader"),
        cfg(cfg_), geo(geo_), out(out_) {}

  bool replicated(const ErgoExpectedTensor& e) const override { return is_replicated(e); }

  // A residual gate's two multipliers from the checkpoint's weight.
  ErgoGate load_gate(const std::string& name) {
    const ErgoExpectedTensor& e = expected(name);
    const size_t n = e.numel();
    float* branch = static_cast<float*>(bump.alloc(n * 4));
    float* residual = static_cast<float*>(bump.alloc(n * 4));
    if (copy) {
      const TensorInfo& t = source(name);
      float* hb = bump.host(branch);
      float* hr = bump.host(residual);
      for (size_t i = 0; i < n; ++i) {
        float w;
        std::memcpy(&w, static_cast<const uint8_t*>(t.data) + i * 4, 4);
        ergo_residual_gate(w, hb[i], hr[i]);
      }
      consumed(t);
    }
    note_read(e, n * 4);
    return ErgoGate{branch, residual};
  }

  // The router: the checkpoint's kernel is [hidden, experts]; the router
  // kernels read one expert's row [hidden] at a time.
  const uint16_t* load_router(const std::string& name) {
    const ErgoExpectedTensor& e = expected(name);
    const size_t H = static_cast<size_t>(cfg.hidden_size), E = static_cast<size_t>(cfg.num_experts);
    if (e.shape != std::vector<int64_t>{cfg.hidden_size, cfg.num_experts}) fail("'" + name + "' is not [hidden, experts]");
    uint16_t* dst = static_cast<uint16_t*>(bump.alloc(E * H * 2));
    if (copy) {
      const TensorInfo& t = source(name);
      const uint8_t* src = static_cast<const uint8_t*>(t.data);
      uint16_t* h = bump.host(dst);
      for (size_t k = 0; k < H; ++k)
        for (size_t x = 0; x < E; ++x) std::memcpy(h + x * H + k, src + (k * E + x) * 2, 2);
      consumed(t);
    }
    note_read(e, E * H * 2);
    return dst;
  }

  void build_attention(const std::string& p, int layer) {
    ErgoAttnResident& a = out.attn;
    a.sliding = cfg.is_sliding_layer(layer);
    a.local_heads = geo.local_heads;
    a.head_begin = geo.head_begin;
    a.local_kv_heads = geo.local_kv_heads;
    a.kv_head_begin = geo.kv_head_begin;
    if (geo.local_heads == 0) {
      a.qkv = Exl3Matrix{};
      a.o_proj = Exl3Matrix{};
      a.q_norm = nullptr;
      a.k_norm = nullptr;
      return;
    }
    const int64_t D = cfg.head_dim, H = cfg.hidden_size;
    const int64_t q0 = static_cast<int64_t>(geo.head_begin) * D, qn = static_cast<int64_t>(geo.local_heads) * D;
    const int64_t kn = static_cast<int64_t>(geo.local_kv_heads) * D;
    const int64_t k0 = static_cast<int64_t>(cfg.num_attention_heads + geo.kv_head_begin) * D;
    const int64_t v0 = static_cast<int64_t>(cfg.num_attention_heads + cfg.num_key_value_heads + geo.kv_head_begin) * D;
    a.qkv = exl3_load_ranges(*this, p + "wqkv", {{q0, qn}, {k0, kn}, {v0, kn}}, {{0, H}});
    a.o_proj = exl3_load_cols(*this, p + "wo", q0, qn);
    a.q_norm = load_f32(p + "q_norm.weight");
    a.k_norm = load_f32(p + "k_norm.weight");
  }

  void build_dense(const std::string& p) {
    ErgoDenseResident& d = out.dense;
    const int64_t I = geo.local_dense_inter, I0 = geo.dense_inter_begin;
    d.local_inter = I;
    if (I == 0) {
      d.up = Exl3Matrix{};
      d.down = Exl3Matrix{};
      return;
    }
    d.up = exl3_load_rows(*this, p + "up", I0, I);
    d.down = exl3_load_cols(*this, p + "down", I0, I);
  }

  void build_moe(const std::string& p, int layer) {
    ErgoMoeResident& m = out.moe_w;
    const int64_t I = geo.local_inter, S = geo.local_shared_inter;
    const int64_t I0 = geo.inter_begin, S0 = geo.shared_inter_begin;
    m.router = load_router(p + "gate_kernel");
    m.router_bias = load_f32(p + "router_bias");
    m.expert_scale = load_f32(p + "expert_output_norm.scale");
    m.shared_scale = load_f32(p + "shared_expert_output_norm.scale");
    m.local_inter = I;
    m.local_shared_inter = S;
    // The down projections by input columns, or by the rank's output rows
    // over the whole intermediate width (ErgoPlacement).
    const int64_t O = geo.local_out, O0 = geo.out_begin;
    m.down_by_rows = geo.down_by_rows;
    m.local_out = O;
    m.expert_parallel = geo.expert_parallel;
    m.expert_begin = geo.expert_begin;
    m.expert_count = geo.expert_count;
    if (S > 0) {
      m.shared_up = exl3_load_rows(*this, p + "shared_up_proj", S0, S);
      m.shared_down = geo.down_by_rows ? exl3_load_rows(*this, p + "shared_down_proj", O0, O)
                                       : exl3_load_cols(*this, p + "shared_down_proj", S0, S);
    } else {
      m.shared_up = Exl3Matrix{};
      m.shared_down = Exl3Matrix{};
    }
    m.up_bits = cfg.up_bits(layer);
    m.down_bits = cfg.down_bits(layer);
    m.shared_bits = cfg.dense_bits(layer);
    const int E = cfg.num_experts;
    m.experts.assign(static_cast<size_t>(E) * 2, Exl3Matrix{});
    if (geo.expert_parallel) {
      for (int e = geo.expert_begin; e < geo.expert_begin + geo.expert_count; ++e) {
        const std::string id = "." + std::to_string(e);
        m.experts[static_cast<size_t>(e) * 2] = exl3_load(*this, p + "up_proj" + id);
        m.experts[static_cast<size_t>(e) * 2 + 1] = exl3_load(*this, p + "down_proj" + id);
      }
    } else {
      for (int e = 0; e < E; ++e) {
        const std::string id = "." + std::to_string(e);
        m.experts[static_cast<size_t>(e) * 2] = exl3_load_rows(*this, p + "up_proj" + id, I0, I);
        m.experts[static_cast<size_t>(e) * 2 + 1] =
            geo.down_by_rows ? exl3_load_rows(*this, p + "down_proj" + id, O0, O)
                             : exl3_load_cols(*this, p + "down_proj" + id, I0, I);
      }
    }
  }

  void build_layer(int layer) {
    if (layer < 0 || layer >= cfg.num_hidden_layers) fail("layer index out of range: " + std::to_string(layer));
    const std::string p = ergo_layer_prefix(layer);
    out.layer = layer;
    out.moe = cfg.is_moe_layer(layer);
    out.sliding = cfg.is_sliding_layer(layer);
    out.attention_norm = load_f32(p + "attention_norm.weight");
    out.post_attention_norm = load_f32(p + "post_attention_norm.weight");
    out.ffn_norm = load_f32(p + "ffn_norm.weight");
    out.post_ffn_norm = load_f32(p + "post_ffn_norm.weight");
    out.attention_gate = load_gate(p + "post_attention_residual.scale");
    out.ffn_gate = load_gate(p + "post_ffn_residual.scale");
    build_attention(p + "attention.", layer);
    if (out.moe)
      build_moe(p + "feed_forward.", layer);
    else
      build_dense(p + "feed_forward.");
  }
};

// ---------------------------------------------------------------------------

ErgoExchangeLayout ErgoExchangeLayout::from_config(const ErgoConfig& cfg, int world) {
  static_assert(kExl3Block == 128, "the layout's accessors count 128-blocks");
  if (world < 1) throw std::invalid_argument("ergo exchange layout: bad world");
  ErgoExchangeLayout x;
  x.world = world;
  x.top_k = cfg.num_experts_per_tok;
  const auto blocks_of = [&](int64_t total, const char* what) {
    if (total <= 0 || total % kExl3Block != 0 || total / kExl3Block < world)
      throw std::invalid_argument(std::string("ergo exchange layout: ") + what +
                                  " has no whole 128-block for every rank");
    return static_cast<int>(total / kExl3Block);
  };
  // The intermediate widths, as inter_block_split() slices them.
  const int rb = blocks_of(cfg.moe_intermediate_size, "moe_intermediate_size");
  const int sb = blocks_of(cfg.shared_intermediate_size, "shared_intermediate_size");
  x.routed_piece = rb / world * kExl3Block;
  x.routed_heavy_from = world - rb % world;
  x.shared_piece = sb / world * kExl3Block;
  x.shared_heavy_from = world - sb % world;
  const int routed_max = x.routed_piece + (rb % world ? kExl3Block : 0);
  const int shared_max = x.shared_piece + (sb % world ? kExl3Block : 0);
  x.routed_stride = routed_max;
  x.shared_stride = (shared_max + routed_max - 1) / routed_max * routed_max;
  x.shared_off =
      (x.top_k * x.routed_stride + x.shared_stride - 1) / x.shared_stride * x.shared_stride;
  x.act_unit = x.shared_off + x.shared_stride;
  // The output rows.
  const int ob = blocks_of(cfg.hidden_size, "hidden_size");
  x.out_piece = ob / world * kExl3Block;
  x.out_heavy_until = ob % world;
  x.out_unit = x.out_piece + (ob % world ? kExl3Block : 0);
  return x;
}

size_t ErgoExchangeLayout::decode_slot_bytes(int rows) const {
  // The embedding folds three BF16 terms for every hidden column.
  // Gather slots must hold all ranks' padded units, even on a bus that
  // sends only the local piece. Each route's activation uses at least a
  // 128-element block, so the sums of squares fit in that space too.
  const int hidden = out_begin(world);
  const int width = std::max(3 * hidden, world * std::max(act_unit, out_unit));
  return static_cast<size_t>(rows) * width * sizeof(uint16_t);
}

void ErgoLoaderFamily::set_expert_parallel(bool on) { expert_parallel_storage() = on; }
bool ErgoLoaderFamily::expert_parallel() { return expert_parallel_storage(); }

ErgoLocalGeometry ErgoLocalGeometry::from_config(const ErgoConfig& cfg, int rank, int world, ErgoHeadSharding head) {
  if (world < 1 || rank < 0 || rank >= world) throw std::invalid_argument("ergo loader: rank/world out of range");
  const bool ep = world > 1 && ErgoLoaderFamily::expert_parallel();
  if (world > 1) ergo_tp_validate_geometry(cfg, rank, world, ep);
  ErgoLocalGeometry g;
  g.world = world;
  g.rank = rank;
  g.tp_world = ergo_tp_world(cfg, world, ep);
  g.ep_only = ep && rank >= g.tp_world;
  g.expert_parallel = ep;
  if (g.ep_only) {
    g.local_heads = g.head_begin = 0;
    g.local_kv_heads = g.kv_head_begin = 0;
    g.local_shared_inter = 0;
    g.local_dense_inter = 0;
    g.lm_vocab_begin = g.lm_vocab_count = 0;
    g.embed_vocab_begin = g.embed_vocab_count = 0;
  } else {
    const int per_kv = cfg.num_attention_heads / cfg.num_key_value_heads;
    const int kv_base = cfg.num_key_value_heads / g.tp_world, kv_rem = cfg.num_key_value_heads % g.tp_world;
    g.local_kv_heads = kv_base + (rank < kv_rem ? 1 : 0);
    g.kv_head_begin = rank * kv_base + std::min(rank, kv_rem);
    g.local_heads = g.local_kv_heads * per_kv;
    g.head_begin = g.kv_head_begin * per_kv;
    inter_block_split(cfg.shared_intermediate_size, g.tp_world, rank, g.shared_inter_begin,
                      g.local_shared_inter);
    inter_block_split(cfg.first_dense_intermediate_size, g.tp_world, rank, g.dense_inter_begin,
                      g.local_dense_inter);
    if (head == ErgoHeadSharding::VocabSharded) {
      std::tie(g.lm_vocab_begin, g.lm_vocab_count) = lm_head_slice(cfg, rank, g.tp_world);
      std::tie(g.embed_vocab_begin, g.embed_vocab_count) = embed_slice(cfg, rank, g.tp_world);
    } else {
      g.lm_vocab_begin = g.embed_vocab_begin = 0;
      g.lm_vocab_count = g.embed_vocab_count = cfg.vocab_size;
    }
  }
  if (ep) {
    const int base = cfg.num_experts / world;
    const int rem = cfg.num_experts % world;
    // Place remainder experts on the highest ranks so KV-carrying ranks
    // 0..tp_world-1 stay uniform while ep_only ranks absorb any extra.
    const int extra_from = world - rem;
    g.expert_begin = rank * base + std::max(0, rank - extra_from);
    g.expert_count = base + (rank >= extra_from ? 1 : 0);
    g.local_inter = cfg.moe_intermediate_size;
  } else {
    g.expert_begin = 0;
    g.expert_count = cfg.num_experts;
    inter_block_split(cfg.moe_intermediate_size, world, rank, g.inter_begin, g.local_inter);
  }
  g.down_by_rows = ErgoPlacement::down_by_rows() && world > 1;
  if (ep && g.down_by_rows)
    throw std::invalid_argument("ergo loader: expert_parallel and ergo_activation_gather cannot both be enabled");
  g.local_out = cfg.hidden_size;
  g.out_begin = 0;
  if (g.down_by_rows) {
    const ErgoExchangeLayout x = ErgoExchangeLayout::from_config(cfg, world);
    g.local_out = x.out_cols(rank);
    g.out_begin = x.out_begin(rank);
  }
  return g;
}

// ---- the family hooks (loaders/resident_stream.hpp) -------------------------

void ErgoLoaderFamily::validate_binding(const ErgoConfig& cfg, const PresentMap& present) {
  const ErgoBindReport rep = ergo_validate_binding(cfg, present);
  if (rep.ok()) return;
  std::string msg = "ergo loader: checkpoint binding failed: ";
  for (size_t i = 0; i < rep.errors.size() && i < 8; ++i) {
    if (i) msg += "; ";
    msg += rep.errors[i];
  }
  throw std::runtime_error(msg);
}

bool ErgoLoaderFamily::digest_included(const ErgoExpectedTensor& e) { return is_replicated(e); }

size_t ErgoLoaderFamily::globals_bytes(const ErgoConfig& cfg, int rank, int world, LoaderHeadSharding head) {
  const std::vector<ErgoExpectedTensor> table = ergo_expected_global_tensors(cfg);
  LayerBump bump;
  bump.counting = true;
  bump.capacity = std::numeric_limits<size_t>::max() / 2;
  GlobalsBuild build(table, nullptr, bump, /*copy=*/false);
  ErgoGlobalsResident out;
  build.build(cfg, ErgoLocalGeometry::from_config(cfg, rank, world, head), out);
  return bump.cursor;
}

size_t ErgoLoaderFamily::globals_side_bytes(const ErgoConfig& cfg, int rank, int world, LoaderHeadSharding head) {
  if (!cfg.exact_top) return 0;
  const int rows = ErgoLocalGeometry::from_config(cfg, rank, world, head).lm_vocab_count;
  return align_up_256(static_cast<size_t>(rows) * cfg.hidden_size * 2);
}

void ErgoLoaderFamily::build_globals(const ErgoConfig& cfg, const ErgoLocalGeometry& geo, const LoaderTensorMap& tensors,
                                     LayerBump& bump, ErgoGlobalsResident& out, uint64_t& source_bytes,
                                     uint64_t& verbatim_bytes, LoaderHeadSharding) {
  const std::vector<ErgoExpectedTensor> table = ergo_expected_global_tensors(cfg);
  GlobalsBuild build(table, &tensors, bump, /*copy=*/true);
  build.build(cfg, geo, out);
  source_bytes += build.source_bytes;
  verbatim_bytes += build.verbatim_bytes;
}

template class ResidentLayerStream<ErgoLoaderFamily>;

// ---------------------------------------------------------------------------

ErgoLayerStream::ErgoLayerStream(const ErgoConfig& cfg, const std::string& checkpoint_dir, int rank, int world,
                                 ErgoResidency residency, ErgoHeadSharding head)
    : ResidentLayerStream<ErgoLoaderFamily>(cfg, checkpoint_dir, rank, world, residency, head, /*resident_mtp=*/false) {
  open_resident_image();
}

void ErgoLayerStream::set_resident_image_dir(const std::string& dir) { resident_image_dir_storage() = dir; }
const std::string& ErgoLayerStream::resident_image_dir() { return resident_image_dir_storage(); }

}  // namespace dgpp
