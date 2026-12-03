#include "models/ergo/dspark.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "loaders/fp8_quant.hpp"
#include "loaders/safetensors.hpp"

namespace dgpp {
namespace {

using Tensors = std::unordered_map<std::string, const TensorInfo*>;

// One walk over the tensors in three modes: sizes alone, the host staging
// copy, the device pointers.
struct Layout {
  Layout(const Tensors* t = nullptr, uint8_t* h = nullptr, uint8_t* d = nullptr) : tensors(t), host(h), device(d) {}
  const Tensors* tensors = nullptr;
  uint8_t* host = nullptr;
  uint8_t* device = nullptr;
  size_t bytes = 0;
  std::unordered_set<std::string> used;

  size_t alloc(size_t n) {
    const size_t at = bytes;
    bytes += (n + 255) & ~size_t{255};
    return at;
  }
  template <class T>
  const T* ptr(size_t at) const {
    return device ? reinterpret_cast<const T*>(device + at) : nullptr;
  }
  const TensorInfo* need(const std::string& name, const std::vector<int64_t>& shape) {
    used.insert(name);
    if (!tensors) return nullptr;
    const auto it = tensors->find(name);
    if (it == tensors->end()) throw std::invalid_argument("Ergo DSpark: missing tensor " + name);
    if (it->second->dtype != DType::BF16 || it->second->shape != shape)
      throw std::invalid_argument("Ergo DSpark: tensor dtype or shape: " + name);
    return it->second;
  }
  // rows [row0, row0 + nrow) x columns [col0, col0 + ncol) of a bf16 matrix.
  void slice(const std::string& name, int rows, int cols, int row0, int nrow, int col0, int ncol, size_t dst) {
    const auto* t = need(name, {rows, cols});
    if (!host) return;
    const auto* src = static_cast<const uint8_t*>(t->data);
    for (int r = 0; r < nrow; ++r)
      std::memcpy(host + dst + static_cast<size_t>(r) * ncol * 2,
                  src + (static_cast<size_t>(r + row0) * cols + col0) * 2, static_cast<size_t>(ncol) * 2);
  }
  const uint16_t* matrix(const std::string& name, int rows, int cols, int row0, int nrow, int col0, int ncol) {
    const size_t at = alloc(static_cast<size_t>(nrow) * ncol * 2);
    slice(name, rows, cols, row0, nrow, col0, ncol, at);
    return ptr<uint16_t>(at);
  }
  const uint16_t* whole(const std::string& name, const std::vector<int64_t>& shape) {
    size_t elems = 1;
    for (auto d : shape) elems *= static_cast<size_t>(d);
    const size_t at = alloc(elems * 2);
    const auto* t = need(name, shape);
    if (host) std::memcpy(host + at, t->data, elems * 2);
    return ptr<uint16_t>(at);
  }
  const float* fp32(const std::string& name, const std::vector<int64_t>& shape) {
    size_t elems = 1;
    for (auto d : shape) elems *= static_cast<size_t>(d);
    const size_t at = alloc(elems * 4);
    const auto* t = need(name, shape);
    if (host) {
      const auto* src = static_cast<const uint16_t*>(t->data);
      auto* out = reinterpret_cast<float*>(host + at);
      for (size_t i = 0; i < elems; ++i) out[i] = bf16_bits_to_float(src[i]);
    }
    return ptr<float>(at);
  }

  // The slice as e4m3 codes with block-128 scales.
  std::vector<uint16_t> gathered;
  void quant_gathered(int rows, int cols, const uint8_t*& payload, const float*& scales) {
    const size_t p = alloc(static_cast<size_t>(rows) * cols);
    const size_t s = alloc(static_cast<size_t>(fp8_quant::scale_rows(rows)) * fp8_quant::scale_cols(cols) * 4);
    if (host)
      fp8_quant::encode_block128(gathered.data(), static_cast<size_t>(cols), rows, cols, host + p,
                                 reinterpret_cast<float*>(host + s));
    payload = ptr<uint8_t>(p);
    scales = ptr<float>(s);
  }
  // Rows of a matrix slice appended to the gather buffer (host pass only).
  void gather(const std::string& name, int rows, int cols, int row0, int nrow, int col0, int ncol, bool first) {
    const auto* t = need(name, {rows, cols});
    if (!host) return;
    if (first) gathered.clear();
    const auto* src = static_cast<const uint16_t*>(t->data);
    for (int r = 0; r < nrow; ++r)
      gathered.insert(gathered.end(), src + static_cast<size_t>(r + row0) * cols + col0,
                      src + static_cast<size_t>(r + row0) * cols + col0 + ncol);
  }
  void quant(const std::string& name, int rows, int cols, int row0, int nrow, int col0, int ncol,
             const uint8_t*& payload, const float*& scales) {
    gather(name, rows, cols, row0, nrow, col0, ncol, true);
    quant_gathered(nrow, ncol, payload, scales);
  }

  // The successor matrix's rows this rank keeps (count 0: all).
  int succ_begin = 0, succ_count = 0;
  void build(const DFlash2Config& c, int rank, int world, bool fp8, DFlash2Weights& w) {
    if (c.backbone != DFlash2Config::Backbone::DSparkQwen3 || !c.tp_divisible(world) || rank < 0 || rank >= world)
      throw std::invalid_argument("Ergo DSpark: the draft's heads and MLP rows must divide across the world");
    const int H = c.hidden_size, Q = c.local_q_row(world), K = c.local_kv_row(world);
    const int I = c.local_intermediate(world), HD = c.head_dim;
    w.layers.resize(static_cast<size_t>(c.num_hidden_layers));
    for (int l = 0; l < c.num_hidden_layers; ++l) {
      auto& x = w.layers[static_cast<size_t>(l)];
      const std::string p = "layers." + std::to_string(l) + ".";
      x.input_norm = whole(p + "input_layernorm.weight", {H});
      x.post_norm = whole(p + "post_attention_layernorm.weight", {H});
      x.q_norm = whole(p + "self_attn.q_norm.weight", {HD});
      x.k_norm = whole(p + "self_attn.k_norm.weight", {HD});
      if (fp8) {
        // q | k | v rows stacked as one fp8 matrix, and the k | v rows once
        // more in bf16 for the context's product.
        gather(p + "self_attn.q_proj.weight", c.q_row(), H, rank * Q, Q, 0, H, true);
        gather(p + "self_attn.k_proj.weight", c.kv_row(), H, rank * K, K, 0, H, false);
        gather(p + "self_attn.v_proj.weight", c.kv_row(), H, rank * K, K, 0, H, false);
        quant_gathered(Q + 2 * K, H, x.qkv_fp8, x.qkv_scales);
        const size_t kv = alloc(static_cast<size_t>(2 * K) * H * 2);
        slice(p + "self_attn.k_proj.weight", c.kv_row(), H, rank * K, K, 0, H, kv);
        slice(p + "self_attn.v_proj.weight", c.kv_row(), H, rank * K, K, 0, H, kv + static_cast<size_t>(K) * H * 2);
        x.kv_rows = ptr<uint16_t>(kv);
        quant(p + "self_attn.o_proj.weight", H, c.q_row(), 0, H, rank * Q, Q, x.o_fp8, x.o_scales);
        quant(p + "mlp.gate_proj.weight", c.intermediate_size, H, rank * I, I, 0, H, x.gate_fp8, x.gate_scales);
        quant(p + "mlp.up_proj.weight", c.intermediate_size, H, rank * I, I, 0, H, x.up_fp8, x.up_scales);
        quant(p + "mlp.down_proj.weight", H, c.intermediate_size, 0, H, rank * I, I, x.down_fp8, x.down_scales);
        continue;
      }
      // q | k | v rows stacked: one product a layer.
      const size_t qkv = alloc(static_cast<size_t>(Q + 2 * K) * H * 2);
      slice(p + "self_attn.q_proj.weight", c.q_row(), H, rank * Q, Q, 0, H, qkv);
      slice(p + "self_attn.k_proj.weight", c.kv_row(), H, rank * K, K, 0, H, qkv + static_cast<size_t>(Q) * H * 2);
      slice(p + "self_attn.v_proj.weight", c.kv_row(), H, rank * K, K, 0, H,
            qkv + static_cast<size_t>(Q + K) * H * 2);
      x.qkv = ptr<uint16_t>(qkv);
      x.kv_rows = device ? x.qkv + static_cast<size_t>(Q) * H : nullptr;
      x.o = matrix(p + "self_attn.o_proj.weight", H, c.q_row(), 0, H, rank * Q, Q);
      x.gate = matrix(p + "mlp.gate_proj.weight", c.intermediate_size, H, rank * I, I, 0, H);
      x.up = matrix(p + "mlp.up_proj.weight", c.intermediate_size, H, rank * I, I, 0, H);
      x.down = matrix(p + "mlp.down_proj.weight", H, c.intermediate_size, 0, H, rank * I, I);
    }
    const int nt = static_cast<int>(c.target_layer_ids.size());
    // A rank of a world keeps its share of the projection's output rows.
    // The walk folds the ranks' slices of the tap sums into whole rows, so
    // a rank reads a quarter of the projection where it read all of it.
    const bool fc_split = world > 1 && H % (world * 128) == 0;
    const int FR = fc_split ? H / world : H, FR0 = fc_split ? rank * FR : 0;
    const size_t fc_elems = static_cast<size_t>(FR) * H;
    if (fp8) {
      // The projection's slices as nt fp8 matrices, back to back.
      const size_t block_scales = static_cast<size_t>(fp8_quant::scale_rows(FR)) * fp8_quant::scale_cols(H) * 4;
      const size_t pay = alloc(static_cast<size_t>(nt) * fc_elems);
      const size_t scl = alloc(static_cast<size_t>(nt) * block_scales);
      for (int i = 0; i < nt; ++i) {
        gather("fc.weight", H, nt * H, FR0, FR, i * H, H, true);
        if (host)
          fp8_quant::encode_block128(gathered.data(), static_cast<size_t>(H), FR, H, host + pay + static_cast<size_t>(i) * fc_elems,
                                     reinterpret_cast<float*>(host + scl + static_cast<size_t>(i) * block_scales));
      }
      w.fc_fp8 = ptr<uint8_t>(pay);
      w.fc_scales = ptr<float>(scl);
    } else {
      const size_t fc = alloc(static_cast<size_t>(nt) * fc_elems * 2);
      for (int i = 0; i < nt; ++i)
        slice("fc.weight", H, nt * H, FR0, FR, i * H, H, fc + static_cast<size_t>(i) * fc_elems * 2);
      w.fc = ptr<uint16_t>(fc);
    }
    w.fc_rows = fc_split ? FR : 0;
    w.fc_row0 = FR0;
    w.hidden_norm = whole("hidden_norm.weight", {H});
    w.norm = whole("norm.weight", {H});
    w.pred_codebook = whole("markov_head.markov_w1.weight", {c.vocab_size, c.selector_rank});
    if (succ_count > 0) {
      w.succ_codebook = matrix("markov_head.markov_w2.weight", c.vocab_size, c.selector_rank, succ_begin, succ_count, 0,
                               c.selector_rank);
      w.succ_row0 = succ_begin;
    } else {
      w.succ_codebook = whole("markov_head.markov_w2.weight", {c.vocab_size, c.selector_rank});
    }
    w.confidence_weight = fp32("confidence_head.proj.weight", {1, H + c.selector_rank});
    w.confidence_bias = fp32("confidence_head.proj.bias", {1});
    if (tensors)
      for (const auto& [name, info] : *tensors)
        if (!used.contains(name)) throw std::invalid_argument("Ergo DSpark: unexpected tensor " + name);
  }
};

}  // namespace

size_t ergo_dspark_weights_bytes(const DFlash2Config& c, int world, bool fp8) {
  Layout plan;
  // A rank of a world serves an equal share of the vocabulary.
  if (world > 1) plan.succ_count = c.vocab_size / world;
  DFlash2Weights views;
  plan.build(c, 0, world, fp8, views);
  return plan.bytes;
}

DFlash2Weights load_ergo_dspark(const DFlash2Config& c, const std::string& dir, cudaStream_t stream, int rank,
                                int world, bool fp8, int vocab_begin, int vocab_count) {
  if (vocab_count < 0 || vocab_begin < 0 || vocab_begin + vocab_count > c.vocab_size)
    throw std::invalid_argument("Ergo DSpark: the served vocabulary range is outside the draft's vocabulary");
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    if (entry.path().extension() == ".safetensors") paths.push_back(entry.path());
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) throw std::invalid_argument("Ergo DSpark: no safetensors file in " + dir);
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  Tensors tensors;
  for (const auto& path : paths) {
    files.push_back(SafetensorsFile::open(path.string()));
    files.back()->for_each([&](const TensorInfo& t) {
      if (!tensors.emplace(t.name, &t).second) throw std::invalid_argument("Ergo DSpark: duplicate tensor " + t.name);
    });
  }
  Layout preflight{&tensors};
  preflight.succ_begin = vocab_begin;
  preflight.succ_count = vocab_count;
  DFlash2Weights w;
  preflight.build(c, rank, world, fp8, w);  // every name, dtype and shape before any allocation
  std::vector<uint8_t> staging(preflight.bytes);
  Layout copy{&tensors, staging.data()};
  copy.succ_begin = vocab_begin;
  copy.succ_count = vocab_count;
  copy.build(c, rank, world, fp8, w);
  w.bytes = preflight.bytes;
  DGPP_CUDA_OK(cudaMalloc(&w.arena, w.bytes));
  Layout bind{nullptr, nullptr, static_cast<uint8_t*>(w.arena)};
  bind.succ_begin = vocab_begin;
  bind.succ_count = vocab_count;
  bind.build(c, rank, world, fp8, w);
  DGPP_CUDA_OK(cudaMemcpyAsync(w.arena, staging.data(), w.bytes, cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  for (auto& f : files) f->close_mapping(true);
  return w;
}

}  // namespace dgpp
