#include "models/ergo/binding.hpp"

#include <format>
#include <stdexcept>

#include "models/exl3_matrix.hpp"

namespace dgpp {
namespace {

using TensorList = std::vector<ErgoExpectedTensor>;

void add(TensorList& out, std::string name, DType dtype, std::vector<int64_t> shape, ErgoWeightClass cls, int layer,
         int expert = -1, ErgoTensorRole role = ErgoTensorRole::Plain) {
  out.push_back(ErgoExpectedTensor{std::move(name), dtype, std::move(shape), cls, layer, expert, role});
}

// One EXL3 matrix of input width K and output width N.
void add_exl3(TensorList& out, const std::string& base, int64_t K, int64_t N, int bits, ErgoWeightClass cls,
              int layer, int expert = -1) {
  exl3_check_geometry(N, K, bits, base.c_str());
  add(out, base + ".trellis", DType::I16, {K / kExl3Tile, N / kExl3Tile, static_cast<int64_t>(kExl3Tile) * bits}, cls,
      layer, expert, ErgoTensorRole::Exl3Trellis);
  add(out, base + ".suh", DType::F16, {K}, cls, layer, expert, ErgoTensorRole::Exl3Suh);
  add(out, base + ".svh", DType::F16, {N}, cls, layer, expert, ErgoTensorRole::Exl3Svh);
  add(out, base + ".mul1", DType::I32, {}, cls, layer, expert, ErgoTensorRole::Exl3Marker);
}

}  // namespace

std::string ergo_layer_prefix(int layer) { return "layers." + std::to_string(layer) + "."; }

std::vector<ErgoExpectedTensor> ergo_expected_layer_tensors(const ErgoConfig& cfg, int layer) {
  if (layer < 0 || layer >= cfg.num_hidden_layers)
    throw std::invalid_argument("ergo_expected_layer_tensors: layer out of range");
  const std::string p = ergo_layer_prefix(layer);
  const int64_t H = cfg.hidden_size, D = cfg.head_dim;
  TensorList out;
  for (const char* norm : {"attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"})
    add(out, p + norm + ".weight", DType::F32, {H}, ErgoWeightClass::LayerNorm, layer);
  for (const char* gate : {"post_attention_residual", "post_ffn_residual"})
    add(out, p + gate + ".scale", DType::F32, {H}, ErgoWeightClass::ResidualGate, layer);
  add(out, p + "attention.q_norm.weight", DType::F32, {D}, ErgoWeightClass::HeadNorm, layer);
  add(out, p + "attention.k_norm.weight", DType::F32, {D}, ErgoWeightClass::HeadNorm, layer);
  add_exl3(out, p + "attention.wqkv", H, cfg.qkv_rows(), cfg.dense_bits(layer), ErgoWeightClass::Attention, layer);
  add_exl3(out, p + "attention.wo", cfg.o_proj_cols(), H, cfg.dense_bits(layer), ErgoWeightClass::Attention, layer);
  const std::string f = p + "feed_forward.";
  if (!cfg.is_moe_layer(layer)) {
    const int64_t I = cfg.first_dense_intermediate_size;
    add_exl3(out, f + "up", H, I, cfg.dense_bits(layer), ErgoWeightClass::DenseMlp, layer);
    add_exl3(out, f + "down", I, H, cfg.dense_bits(layer), ErgoWeightClass::DenseMlp, layer);
    return out;
  }
  const int64_t E = cfg.num_experts, I = cfg.moe_intermediate_size, S = cfg.shared_intermediate_size;
  add(out, f + "gate_kernel", DType::BF16, {H, E}, ErgoWeightClass::Router, layer);
  add(out, f + "router_bias", DType::F32, {E}, ErgoWeightClass::Router, layer);
  add(out, f + "expert_output_norm.scale", DType::F32, {E, H}, ErgoWeightClass::ExpertNorm, layer);
  add(out, f + "shared_expert_output_norm.scale", DType::F32, {H}, ErgoWeightClass::ExpertNorm, layer);
  add_exl3(out, f + "shared_up_proj", H, S, cfg.dense_bits(layer), ErgoWeightClass::SharedExpert, layer);
  add_exl3(out, f + "shared_down_proj", S, H, cfg.dense_bits(layer), ErgoWeightClass::SharedExpert, layer);
  for (int e = 0; e < cfg.num_experts; ++e) {
    const std::string id = "." + std::to_string(e);
    add_exl3(out, f + "up_proj" + id, H, I, cfg.up_bits(layer, e), ErgoWeightClass::RoutedExpert, layer, e);
    add_exl3(out, f + "down_proj" + id, I, H, cfg.down_bits(layer, e), ErgoWeightClass::RoutedExpert, layer, e);
  }
  return out;
}

std::vector<ErgoExpectedTensor> ergo_expected_global_tensors(const ErgoConfig& cfg) {
  TensorList out;
  const int64_t H = cfg.hidden_size, V = cfg.vocab_size;
  if (cfg.exact_top) {
    const auto table = [&](const std::string& name, int raw_bytes, ErgoWeightClass cls) {
      add(out, name + ".raw", DType::U8, {V, H, raw_bytes}, cls, -1);
      add(out, name + ".code", DType::I64, {256}, cls, -1);
      add(out, name + ".length", DType::U8, {256}, cls, -1);
      add(out, name + ".offset", DType::I32, {V * H / 256 + 1}, cls, -1);
      add(out, name + ".stream", DType::U8, {0}, cls, -1, -1, ErgoTensorRole::ExponentStream);
    };
    table("embedding", 3, ErgoWeightClass::Embed);
    table("head", 1, ErgoWeightClass::LmHead);
  } else {
    add(out, "tok_embeddings.weight", DType::F32, {V, H}, ErgoWeightClass::Embed, -1);
  }
  add(out, "norm.weight", DType::F32, {H}, ErgoWeightClass::FinalNorm, -1);
  if (!cfg.exact_top) add_exl3(out, "output", H, V, cfg.head_bits, ErgoWeightClass::LmHead, -1);
  return out;
}

std::vector<ErgoExpectedTensor> ergo_expected_tensors(const ErgoConfig& cfg) {
  TensorList out = ergo_expected_global_tensors(cfg);
  for (int l = 0; l < cfg.num_hidden_layers; ++l) {
    TensorList layer = ergo_expected_layer_tensors(cfg, l);
    out.insert(out.end(), std::make_move_iterator(layer.begin()), std::make_move_iterator(layer.end()));
  }
  return out;
}

ErgoBindReport ergo_validate_binding(const ErgoConfig& cfg,
                                     const std::unordered_map<std::string, ErgoTensorDesc>& present,
                                     size_t max_errors) {
  ErgoBindReport rep;
  const auto expected = ergo_expected_tensors(cfg);
  rep.expected = expected.size();
  auto push_error = [&](std::string msg) {
    if (rep.errors.size() < max_errors) rep.errors.push_back(std::move(msg));
  };
  auto shape_str = [](const std::vector<int64_t>& s) {
    std::string out = "[";
    for (size_t i = 0; i < s.size(); ++i) {
      if (i) out += ",";
      out += std::to_string(s[i]);
    }
    return out + "]";
  };
  std::unordered_map<std::string, int8_t> consumed;
  consumed.reserve(present.size());
  for (const auto& e : expected) {
    auto it = present.find(e.name);
    if (it == present.end()) {
      ++rep.missing;
      push_error(std::format("missing tensor '{}'", e.name));
      continue;
    }
    consumed.emplace(e.name, 1);
    if (it->second.dtype != e.dtype) {
      ++rep.dtype_mismatch;
      push_error(std::format("'{}' dtype {} != expected {}", e.name, dtype_name(it->second.dtype), dtype_name(e.dtype)));
      continue;
    }
    const auto& shape = it->second.shape;
    if (e.role == ErgoTensorRole::ExponentStream) {
      if (shape.size() != 1 || shape[0] < 1 || shape[0] > INT32_MAX) {
        ++rep.shape_mismatch;
        push_error(std::format("'{}' must be a nonempty byte vector with signed 32-bit offsets", e.name));
        continue;
      }
    } else if (shape != e.shape) {
      ++rep.shape_mismatch;
      push_error(std::format("'{}' shape {} != expected {}", e.name, shape_str(it->second.shape), shape_str(e.shape)));
      continue;
    }
    ++rep.matched;
    if (e.role == ErgoTensorRole::Exl3Trellis) ++rep.exl3_matrices;
  }
  for (const auto& [name, desc] : present) {
    if (consumed.count(name)) continue;
    ++rep.unexpected;
    push_error(std::format("unexpected tensor '{}'", name));
  }
  return rep;
}

int ergo_tp_world(const ErgoConfig& cfg, int world, bool expert_parallel) {
  if (world <= 1 || !expert_parallel) return world;
  const auto tp_ok = [&](int tw) {
    if (cfg.num_key_value_heads % tw != 0) return false;
    if (cfg.num_attention_heads % tw != 0) return false;
    if (cfg.shared_intermediate_size % tw != 0 || (cfg.shared_intermediate_size / tw) % kExl3Block != 0) return false;
    if (cfg.num_dense_blocks > 0 &&
        (cfg.first_dense_intermediate_size % tw != 0 ||
         (cfg.first_dense_intermediate_size / tw) % kExl3Block != 0))
      return false;
    if (cfg.vocab_size % tw != 0 || (cfg.vocab_size / tw) % kExl3Block != 0) return false;
    return true;
  };
  if (tp_ok(world)) return world;
  for (int tw = world - 1; tw >= 1; --tw)
    if (tp_ok(tw)) return tw;
  return 1;
}

void ergo_tp_validate_geometry(const ErgoConfig& cfg, int rank, int world, bool expert_parallel) {
  auto fail = [](const std::string& what) { throw std::invalid_argument("ergo tp geometry: " + what); };
  if (world < 1 || rank < 0 || rank >= world) fail("rank/world out of range");
  const int tw = ergo_tp_world(cfg, world, expert_parallel);
  if (cfg.num_key_value_heads <= 0 || cfg.num_attention_heads % cfg.num_key_value_heads != 0)
    fail("num_attention_heads must be a multiple of num_key_value_heads");
  if (tw > cfg.num_key_value_heads)
    fail(
        "world must not exceed num_key_value_heads (every rank holds at least one key/value head "
        "with its query "
        "heads: worlds 1 to 8 for the release; the heads are uneven when the world does not divide "
        "them)");
  const auto blocks = [&](int64_t width, const char* name) {
    if (width % kExl3Block != 0 || width / kExl3Block < tw)
      fail(std::string(name) +
           " must be whole 128-blocks, at least one per rank (the EXL3 rotations act per block)");
  };
  if (expert_parallel) {
    if (tw < world && !(world == 5 && tw == 4))
      fail("hybrid expert-parallel currently supports only world=5 (4 TP+EP + 1 ep_only)");
    if (tw == world) {
      if (cfg.num_experts < world || cfg.num_experts % world != 0)
        fail("num_experts must be a multiple of world in non-hybrid expert-parallel mode");
    } else if (cfg.num_experts < world) {
      fail("num_experts must be at least world in hybrid expert-parallel mode");
    }
    if (cfg.moe_intermediate_size % kExl3Block != 0)
      fail("moe_intermediate_size must be whole 128-blocks in expert-parallel mode");
  } else {
    blocks(cfg.moe_intermediate_size, "moe_intermediate_size");
  }
  blocks(cfg.shared_intermediate_size, "shared_intermediate_size");
  if (cfg.num_dense_blocks > 0) blocks(cfg.first_dense_intermediate_size, "first_dense_intermediate_size");
  blocks(cfg.vocab_size, "vocab_size");
}

}  // namespace dgpp
