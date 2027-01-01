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
#include "kernels/dsv41_dspark.hpp"
#include "loaders/fp8_quant.hpp"
#include "loaders/safetensors.hpp"
#include "models/exl3_matrix.hpp"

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

  // A tensor of another dtype than bf16.
  const TensorInfo* need_as(const std::string& name, DType dtype, const std::vector<int64_t>& shape) {
    used.insert(name);
    if (!tensors) return nullptr;
    const auto it = tensors->find(name);
    if (it == tensors->end()) throw std::invalid_argument("Ergo DSpark: missing tensor " + name);
    if (it->second->dtype != dtype || it->second->shape != shape)
      throw std::invalid_argument("Ergo DSpark: tensor dtype or shape: " + name);
    return it->second;
  }
  // Output rows x input columns of the EXL3 matrix `base` ([N, K] at `bits`),
  // the ranges concatenated in order. A range is whole 128-blocks, the unit of
  // the two rotations, so a slice is a re-tiling of whole tiles (n-tile major,
  // an output tile's stream contiguous) beside its ranges of suh and svh.
  using Ranges = std::vector<std::pair<int64_t, int64_t>>;
  Exl3Matrix exl3(const std::string& base, int64_t N, int64_t K, int bits, const Ranges& row_ranges,
                  const Ranges& col_ranges) {
    exl3_check_geometry(N, K, bits, "Ergo DSpark");
    const auto total = [&](const Ranges& ranges, int64_t dim) {
      int64_t n = 0;
      for (const auto& [start, count] : ranges) {
        if (count <= 0 || start < 0 || start + count > dim || start % kExl3Block != 0 || count % kExl3Block != 0)
          throw std::invalid_argument("Ergo DSpark: a rank's slice of " + base + " is not whole 128-blocks");
        n += count;
      }
      return n;
    };
    Exl3Matrix m;
    m.rows = total(row_ranges, N);
    m.cols = total(col_ranges, K);
    m.bits = bits;
    const size_t tb = exl3_tile_bytes(bits);
    const size_t at_t = alloc(m.tiles_bytes()), at_s = alloc(m.suh_bytes()), at_v = alloc(m.svh_bytes());
    const auto* tt = need_as(base + ".trellis", DType::I16, {K / kExl3Tile, N / kExl3Tile, int64_t{kExl3Tile} * bits});
    const auto* ts = need_as(base + ".suh", DType::F16, {K});
    const auto* tv = need_as(base + ".svh", DType::F16, {N});
    const auto* tm = need_as(base + ".mul1", DType::I32, {});
    if (host) {
      int32_t marker = 0;
      std::memcpy(&marker, tm->data, 4);
      if (marker != kExl3Mul1Marker) throw std::invalid_argument("Ergo DSpark: " + base + " is not a mul1-codebook EXL3 matrix");
      const auto* src = static_cast<const uint8_t*>(tt->data);
      const size_t nt_full = static_cast<size_t>(N / kExl3Tile), ktn = static_cast<size_t>(m.k_tiles());
      size_t at_k = 0;
      for (const auto& [kstart, kcount] : col_ranges)
        for (int64_t kt = kstart / kExl3Tile; kt < (kstart + kcount) / kExl3Tile; ++kt, ++at_k) {
          const uint8_t* src_k = src + static_cast<size_t>(kt) * nt_full * tb;
          size_t at_n = 0;
          for (const auto& [nstart, ncount] : row_ranges)
            for (int64_t nt = nstart / kExl3Tile; nt < (nstart + ncount) / kExl3Tile; ++nt, ++at_n)
              std::memcpy(host + at_t + (at_n * ktn + at_k) * tb, src_k + static_cast<size_t>(nt) * tb, tb);
        }
      size_t at = 0;
      for (const auto& [start, count] : col_ranges) {
        std::memcpy(host + at_s + at, static_cast<const uint8_t*>(ts->data) + static_cast<size_t>(start) * 2,
                    static_cast<size_t>(count) * 2);
        at += static_cast<size_t>(count) * 2;
      }
      at = 0;
      for (const auto& [start, count] : row_ranges) {
        std::memcpy(host + at_v + at, static_cast<const uint8_t*>(tv->data) + static_cast<size_t>(start) * 2,
                    static_cast<size_t>(count) * 2);
        at += static_cast<size_t>(count) * 2;
      }
    }
    m.tiles = ptr<uint8_t>(at_t);
    m.suh = ptr<uint16_t>(at_s);
    m.svh = ptr<uint16_t>(at_v);
    return m;
  }

  // The successor matrix's rows this rank keeps (count 0: all).
  int succ_begin = 0, succ_count = 0;
  void build(const DFlash2Config& c, int rank, int world, bool fp8, DFlash2Weights& w) {
    if (c.backbone != DFlash2Config::Backbone::DSparkQwen3 || !c.tp_splittable(world) || rank < 0 ||
        rank >= world)
      throw std::invalid_argument(
          "Ergo DSpark: the draft's heads and MLP rows do not split across the world");
    const DFlash2Config::TpSlice sl = c.tp_slice(rank, world);
    const int H = c.hidden_size, HD = c.head_dim, Q = sl.heads * HD, K = sl.kv_heads * HD,
              I = sl.inter;
    // Where this rank's query rows, key/value rows and MLP rows begin.
    const int q0 = sl.head_begin * HD, k0 = sl.kv_begin * HD, i0 = sl.inter_begin;
    w.layers.resize(static_cast<size_t>(c.num_hidden_layers));
    for (int l = 0; l < c.num_hidden_layers; ++l) {
      auto& x = w.layers[static_cast<size_t>(l)];
      const std::string p = "layers." + std::to_string(l) + ".";
      x.input_norm = whole(p + "input_layernorm.weight", {H});
      x.post_norm = whole(p + "post_attention_layernorm.weight", {H});
      x.q_norm = whole(p + "self_attn.q_norm.weight", {HD});
      x.k_norm = whole(p + "self_attn.k_norm.weight", {HD});
      if (c.exl3_pack()) {
        // The pack's matrices as they are stored: this rank's rows of the
        // stacked q | k | v matrix, its columns of o and down, its rows of
        // gate and up.
        const int64_t QF = c.q_row(), KF = c.kv_row(), IF = c.intermediate_size;
        x.x_qkv =
            exl3(p + "self_attn.qkv_proj", QF + 2 * KF, H, c.exl3.qkv,
                 {{int64_t{q0}, Q}, {QF + int64_t{k0}, K}, {QF + KF + int64_t{k0}, K}}, {{0, H}});
        x.x_o = exl3(p + "self_attn.o_proj", H, QF, c.exl3.o, {{0, H}}, {{int64_t{q0}, Q}});
        x.x_gate = exl3(p + "mlp.gate_proj", IF, H, c.exl3.gate, {{int64_t{i0}, I}}, {{0, H}});
        x.x_up = exl3(p + "mlp.up_proj", IF, H, c.exl3.up, {{int64_t{i0}, I}}, {{0, H}});
        x.x_down = exl3(p + "mlp.down_proj", H, IF, c.exl3.down, {{0, H}}, {{int64_t{i0}, I}});
        continue;
      }
      if (fp8) {
        // q | k | v rows stacked as one fp8 matrix, and the k | v rows once
        // more in bf16 for the context's product.
        gather(p + "self_attn.q_proj.weight", c.q_row(), H, q0, Q, 0, H, true);
        gather(p + "self_attn.k_proj.weight", c.kv_row(), H, k0, K, 0, H, false);
        gather(p + "self_attn.v_proj.weight", c.kv_row(), H, k0, K, 0, H, false);
        quant_gathered(Q + 2 * K, H, x.qkv_fp8, x.qkv_scales);
        const size_t kv = alloc(static_cast<size_t>(2 * K) * H * 2);
        slice(p + "self_attn.k_proj.weight", c.kv_row(), H, k0, K, 0, H, kv);
        slice(p + "self_attn.v_proj.weight", c.kv_row(), H, k0, K, 0, H,
              kv + static_cast<size_t>(K) * H * 2);
        x.kv_rows = ptr<uint16_t>(kv);
        quant(p + "self_attn.o_proj.weight", H, c.q_row(), 0, H, q0, Q, x.o_fp8, x.o_scales);
        quant(p + "mlp.gate_proj.weight", c.intermediate_size, H, i0, I, 0, H, x.gate_fp8,
              x.gate_scales);
        quant(p + "mlp.up_proj.weight", c.intermediate_size, H, i0, I, 0, H, x.up_fp8, x.up_scales);
        quant(p + "mlp.down_proj.weight", H, c.intermediate_size, 0, H, i0, I, x.down_fp8,
              x.down_scales);
        continue;
      }
      // q | k | v rows stacked: one product a layer.
      const size_t qkv = alloc(static_cast<size_t>(Q + 2 * K) * H * 2);
      slice(p + "self_attn.q_proj.weight", c.q_row(), H, q0, Q, 0, H, qkv);
      slice(p + "self_attn.k_proj.weight", c.kv_row(), H, k0, K, 0, H,
            qkv + static_cast<size_t>(Q) * H * 2);
      slice(p + "self_attn.v_proj.weight", c.kv_row(), H, k0, K, 0, H,
            qkv + static_cast<size_t>(Q + K) * H * 2);
      x.qkv = ptr<uint16_t>(qkv);
      x.kv_rows = device ? x.qkv + static_cast<size_t>(Q) * H : nullptr;
      x.o = matrix(p + "self_attn.o_proj.weight", H, c.q_row(), 0, H, q0, Q);
      x.gate = matrix(p + "mlp.gate_proj.weight", c.intermediate_size, H, i0, I, 0, H);
      x.up = matrix(p + "mlp.up_proj.weight", c.intermediate_size, H, i0, I, 0, H);
      x.down = matrix(p + "mlp.down_proj.weight", H, c.intermediate_size, 0, H, i0, I);
    }
    const int nt = static_cast<int>(c.target_layer_ids.size());
    // A rank of a world keeps its share of the projection's output rows.
    // The walk folds the ranks' slices of the tap sums into whole rows, so
    // a rank reads a quarter of the projection where it read all of it.
    const bool fc_split = world > 1 && H % (world * 128) == 0;
    const int FR = fc_split ? H / world : H, FR0 = fc_split ? rank * FR : 0;
    const size_t fc_elems = static_cast<size_t>(FR) * H;
    if (c.exl3_pack()) {
      // A tap's columns of the one projection, this rank's rows of them.
      w.x.fc.resize(static_cast<size_t>(nt));
      for (int i = 0; i < nt; ++i)
        w.x.fc[static_cast<size_t>(i)] = exl3("fc", H, int64_t{nt} * H, c.exl3.fc, {{FR0, FR}}, {{int64_t{i} * H, H}});
    } else if (fp8) {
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
    // The successor matrix has a row for each row of the head the draft
    // proposes through: the target's vocabulary, or the pack's own head rows.
    const int succ_rows = c.own_head() ? c.draft_vocab_size : c.vocab_size;
    if (c.own_head() && c.markov_head() && c.selector_rank == 256 && succ_count > 0 && succ_count % 32 == 0) {
      // Reorder each shard in the existing staging allocation. All seven
      // proposal steps read it, including steps that draw from the top K.
      const auto* t = need("markov_head.markov_w2.weight", {succ_rows, c.selector_rank});
      const size_t at = alloc(static_cast<size_t>(succ_count) * 256 * sizeof(uint16_t));
      if (host)
        pack_dspark_markov_256(static_cast<const uint16_t*>(t->data) + static_cast<size_t>(succ_begin) * 256,
                               reinterpret_cast<uint32_t*>(host + at), succ_count);
      w.x.succ_pairs = ptr<uint32_t>(at);
      w.succ_row0 = succ_begin;
    } else if (succ_count > 0) {
      w.succ_codebook = matrix("markov_head.markov_w2.weight", succ_rows, c.selector_rank, succ_begin, succ_count, 0,
                               c.selector_rank);
      w.succ_row0 = succ_begin;
    } else {
      w.succ_codebook = whole("markov_head.markov_w2.weight", {succ_rows, c.selector_rank});
    }
    if (c.own_head()) {
      // The pack's head: this rank's rows of it, and the target id of every
      // head row. The ids ascend, so a tie between two rows still goes to
      // the lower id.
      const int64_t rows = succ_count > 0 ? succ_count : c.draft_vocab_size;
      w.x.head = exl3("draft_head", c.draft_vocab_size, H, c.exl3.head, {{succ_begin, rows}}, {{0, H}});
      w.x.head_row0 = succ_begin;
      const size_t at = alloc(static_cast<size_t>(c.draft_vocab_size) * 4);
      const auto* t = need_as("d2t", DType::I32, {c.draft_vocab_size});
      if (host) {
        const auto* ids = static_cast<const int32_t*>(t->data);
        for (int i = 0; i < c.draft_vocab_size; ++i)
          if (ids[i] < 0 || ids[i] >= c.vocab_size || (i > 0 && ids[i] <= ids[i - 1]))
            throw std::invalid_argument("Ergo DSpark: d2t must hold ascending ids of the target's vocabulary");
        std::memcpy(host + at, ids, static_cast<size_t>(c.draft_vocab_size) * 4);
      }
      w.x.d2t = ptr<int32_t>(at);
    }
    w.confidence_weight = fp32("confidence_head.proj.weight", {1, H + c.selector_rank});
    w.confidence_bias = fp32("confidence_head.proj.bias", {1});
    if (tensors)
      for (const auto& [name, info] : *tensors)
        if (!used.contains(name)) throw std::invalid_argument("Ergo DSpark: unexpected tensor " + name);
  }
};

}  // namespace

size_t ergo_dspark_weights_bytes(const DFlash2Config& c, int world, bool fp8, int rank) {
  // One rank's bytes, or the widest rank's (rank < 0): the slices differ
  // when the world does not divide the heads or the MLP rows.
  size_t bytes = 0;
  for (int r = rank < 0 ? 0 : rank; r < (rank < 0 ? world : rank + 1); ++r) {
    Layout plan;
    if (world > 1) std::tie(plan.succ_begin, plan.succ_count) = c.head_slice(r, world);
    DFlash2Weights views;
    plan.build(c, r, world, fp8, views);
    bytes = std::max(bytes, static_cast<size_t>(plan.bytes));
  }
  return bytes;
}

DFlash2Weights load_ergo_dspark(const DFlash2Config& c, const std::string& dir, cudaStream_t stream, int rank,
                                int world, bool fp8, int vocab_begin, int vocab_count) {
  if (vocab_count < 0 || vocab_begin < 0 || vocab_begin + vocab_count > (c.own_head() ? c.draft_vocab_size : c.vocab_size))
    throw std::invalid_argument("Ergo DSpark: the served head rows are outside the draft's head");
  if (fp8 && c.exl3_pack())
    throw std::invalid_argument("Ergo DSpark: engine.dflash_weights fp8 converts a bf16 checkpoint, and this draft pack is EXL3");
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

size_t ergo_dspark_ep_only_weights_bytes(const DFlash2Config& c) {
  if (!c.own_head()) return 0;
  return (static_cast<size_t>(c.draft_vocab_size) * 4 + 255) & ~size_t{255};
}

DFlash2Weights load_ergo_dspark_ep_only(const DFlash2Config& c, const std::string& dir, cudaStream_t stream) {
  DFlash2Weights w;
  if (!c.own_head()) return w;
  std::vector<std::filesystem::path> paths;
  for (const auto& entry : std::filesystem::directory_iterator(dir))
    if (entry.path().extension() == ".safetensors") paths.push_back(entry.path());
  std::sort(paths.begin(), paths.end());
  if (paths.empty()) throw std::invalid_argument("Ergo DSpark: no safetensors file in " + dir);
  std::vector<std::unique_ptr<SafetensorsFile>> files;
  const TensorInfo* d2t = nullptr;
  for (const auto& path : paths) {
    files.push_back(SafetensorsFile::open(path.string()));
    files.back()->for_each([&](const TensorInfo& t) {
      if (t.name == "d2t") d2t = &t;
    });
  }
  if (!d2t) throw std::invalid_argument("Ergo DSpark: missing tensor d2t");
  if (d2t->dtype != DType::I32 || d2t->shape != std::vector<int64_t>{c.draft_vocab_size})
    throw std::invalid_argument("Ergo DSpark: tensor dtype or shape: d2t");
  const auto* ids = static_cast<const int32_t*>(d2t->data);
  for (int i = 0; i < c.draft_vocab_size; ++i)
    if (ids[i] < 0 || ids[i] >= c.vocab_size || (i > 0 && ids[i] <= ids[i - 1]))
      throw std::invalid_argument("Ergo DSpark: d2t must hold ascending ids of the target's vocabulary");
  w.bytes = ergo_dspark_ep_only_weights_bytes(c);
  DGPP_CUDA_OK(cudaMalloc(&w.arena, w.bytes));
  DGPP_CUDA_OK(cudaMemcpyAsync(w.arena, ids, static_cast<size_t>(c.draft_vocab_size) * 4, cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  w.x.d2t = static_cast<const int32_t*>(w.arena);
  for (auto& f : files) f->close_mapping(true);
  return w;
}

}  // namespace dgpp
