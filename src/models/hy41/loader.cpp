#include "models/hy41/loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_w4a4.hpp"
#include "loaders/minijson.hpp"
#include "loaders/ngram_cache.hpp"
#include "loaders/resident_image.hpp"
#include "loaders/safetensors.hpp"
#include "models/hy41/vision.hpp"

namespace dgpp {
namespace hy41 {
namespace {
using Storage = Binding::Storage;
constexpr size_t kChunk = 128u << 20;
std::string image_dir;

size_t aligned(size_t bytes) {
  return (bytes + 255) & ~size_t(255);
}

std::string prefix(int layer) {
  return "model.layers." + std::to_string(layer) + ".";
}

struct Checkpoint {
  std::vector<std::unique_ptr<SafetensorsFile>> shards;
  std::unordered_map<std::string, const TensorInfo*> tensors;
  uint64_t key, draft_key, payload = 0;

  Checkpoint(const std::string& dir, int rank, int world, const std::vector<Binding>& table)
      : key(0x4859343100010000ull + (world << 8) + rank) {
    namespace fs = std::filesystem;
    const fs::path root(dir);
    std::set<std::string> paths;
    std::unordered_map<std::string, std::string> index;
    const auto path = root / "model.safetensors.index.json";
    if (fs::exists(path)) {
      std::ifstream file(path);
      const std::string json(std::istreambuf_iterator<char>(file), {});
      const auto doc = minijson::parse_document(json);
      for (const auto& entry : doc.root.at("weight_map").members()) {
        const std::string shard(entry.value.as_string());
        if (fs::path(shard).filename() != shard || fs::path(shard).extension() != ".safetensors" ||
            !index.emplace(entry.key, shard).second)
          throw std::runtime_error("Hy4.1: malformed weight_map entry " + entry.key);
        paths.insert(shard);
      }
    } else {
      for (const auto& entry : fs::directory_iterator(root))
        if (entry.path().extension() == ".safetensors")
          paths.insert(entry.path().filename().string());
    }
    for (const auto& shard : paths) {
      auto f = SafetensorsFile::open((root / shard).string());
      key = (key ^ f->header_fold()) * 1099511628211ull;
      payload = (payload ^ f->payload_sample_fold()) * 1099511628211ull;
      f->for_each([&](const TensorInfo& t) {
        if (!tensors.emplace(t.name, &t).second)
          throw std::runtime_error("Hy4.1: duplicate tensor " + t.name);
        if (!index.empty() && (!index.contains(t.name) || index.at(t.name) != shard))
          throw std::runtime_error("Hy4.1: weight_map does not match " + t.name);
      });
      shards.push_back(std::move(f));
    }
    if (!index.empty() && index.size() != tensors.size())
      throw std::runtime_error("Hy4.1: missing indexed tensor");
    // Preserve the plain target key, including its original ordering.
    // Draft depth never changes a weight shape or placement.
    draft_key = key ^ UINT64_C(0x44464c5900010000);
    for (const auto& b : table) {
      const auto found = tensors.find(b.name);
      if (found == tensors.end()) throw std::runtime_error("Hy4.1: missing " + b.name);
      const auto& t = *found->second;
      if (t.dtype != b.dtype || t.shape != b.shape || t.nbytes() != t.numel() * dtype_size(t.dtype))
        throw std::runtime_error("Hy4.1: wrong shape or dtype for " + b.name);
      // A recalibration can leave the sampled shard windows unchanged.
      // Cover all 503,808 bytes of the released model's scalar planes.
      if (b.storage == Storage::WeightScale || b.storage == Storage::InputScale)
        payload = (payload ^ ResidentImage::fold(t.data, t.nbytes())) * 1099511628211ull;
      // In addition to shape and dtype include the actual range. Two
      // Engram partitions with equal totals can have different offsets.
      auto& id = b.name.starts_with("model.dfly_layers.") ? draft_key : key;
      for (size_t v : {b.offset, b.bytes, b.source_begin, b.run_bytes, b.source_stride})
        id = (id ^ v) * 1099511628211ull;
    }
  }
};
}  // namespace

void FreeDevice::operator()(uint8_t* p) const {
  cudaFree(p);
}
DeviceStorage allocate(size_t bytes) {
  uint8_t* data;
  DGPP_CUDA_OK(cudaMalloc(&data, bytes));
  return DeviceStorage(data);
}

void Binding::copy_range(const void* source, size_t begin, size_t length, void* destination) const {
  if (begin > bytes || length > bytes - begin || !run_bytes)
    throw std::invalid_argument("Hy4.1: invalid slice of " + name);
  auto* dst = static_cast<uint8_t*>(destination);
  const auto* src = static_cast<const uint8_t*>(source) + source_begin;
  while (length) {
    const size_t start = begin % run_bytes;
    const size_t n = std::min(length, run_bytes - start);
    std::memcpy(dst, src + (begin / run_bytes) * source_stride + start, n);
    begin += n;
    dst += n;
    length -= n;
  }
}

std::vector<Binding> bindings(const Hy41TextConfig& c, int rank, int world) {
  if ((world != 1 && world != 2 && world != 4) || rank < 0 || rank >= world)
    throw std::invalid_argument("Hy4.1: invalid tensor parallel rank or world");
  if (c.mmap_engram && (world != 1 || !c.nvfp4_experts))
    throw std::invalid_argument("Hy4.1: mapped Engram requires single-rank NVFP4");
  const int H = c.hidden_size, R = c.routed_expert_hidden_size, I = c.moe_intermediate_size;
  const int Q = c.q_lora_rank, K = c.kv_lora_rank, A = c.qk_nope_head_dim, P = c.qk_rope_head_dim;
  const int V = c.v_head_dim, D = c.index_head_dim, N = c.index_n_heads;
  if (c.num_attention_heads % world || c.swa_num_attention_heads % world || c.vocab_size % world ||
      c.intermediate_size % world || I % (32 * world) || R % 32 ||
      (c.nvfp4_experts && (I % (128 * world) || R % 128)))
    throw std::invalid_argument("Hy4.1: invalid head, vocabulary or expert partition");
  std::vector<Binding> result;
  if (c.nvfp4_experts)
    result.reserve(2048 + size_t(c.num_hidden_layers - 1) * c.n_routed_experts * 12);
  size_t offset = 0;
  int l = c.num_hidden_layers;
  std::string p;
  // parts is the number of independently sharded runs. Zero replicates.
  auto add = [&](const std::string& name, std::vector<int64_t> shape, int parts = 0,
                 DType dtype = DType::BF16, Storage storage = Storage::Tensor) {
    const size_t total =
        std::accumulate(shape.begin(), shape.end(), dtype_size(dtype), std::multiplies<>());
    const size_t stride = total / std::max(parts, 1);
    const size_t run = parts ? stride / world : stride;
    const size_t bytes = parts ? total / world : total;
    if (!run || (parts && run * parts * world != total))
      throw std::invalid_argument("Hy4.1: incomplete tensor partition " + name);
    result.push_back({p + name, dtype, std::move(shape), l, offset, bytes, parts ? rank * run : 0,
                      run, stride, storage});
    offset = aligned(offset + bytes);
  };
  add("model.embed_tokens.weight", {c.vocab_size, H});
  add("model.hc_head.hc_head_fn", {4, 4 * H}, 0, DType::F32);
  add("model.hc_head.hc_head_base", {4}, 0, DType::F32);
  add("model.hc_head.hc_head_scale", {1}, 0, DType::F32);
  add("model.norm.weight", {H});
  add("lm_head.weight", {c.vocab_size, H}, 1);
  if (c.vision) add_vision_bindings(add);
  if (c.dfly_depth) {
    if (c.dfly_layers.empty() || c.dfly_depth < 1 || c.dfly_depth > 7 ||
        c.dfly_intermediate_size % world)
      throw std::invalid_argument("Hy4.1: invalid DFly geometry");
    const int C = c.dfly_correction_size, D = c.dfly_rank, heads = c.num_attention_heads;
    for (size_t j = 0; j < c.dfly_layers.size(); ++j) {
      p = "model.dfly_layers." + std::to_string(j) + ".";
      add("input_layernorm.weight", {H});
      add("post_attention_layernorm.weight", {H});
      add("self_attn.q_a_proj.weight", {Q, H});
      add("self_attn.q_a_layernorm.weight", {Q});
      add("self_attn.q_b_proj.weight", {heads * (A + P), Q}, 1);
      add("self_attn.kv_a_proj_with_mqa.weight", {K + P, H});
      add("self_attn.kv_a_layernorm.weight", {K});
      add("self_attn.kv_b_proj.weight", {heads * (A + V), K}, 1);
      // The draft's sink is BF16. The target's sink is FP32.
      add("self_attn.learnable_sink_param", {heads}, 1);
      add("self_attn.linear_gate.weight", {heads * V, H}, 1);
      add("self_attn.o_proj.weight", {H, heads * V}, H);
      add("self_attn.post_proj_norm.weight", {H});
      add("mlp.gate_proj.weight", {c.dfly_intermediate_size, H}, 1);
      add("mlp.up_proj.weight", {c.dfly_intermediate_size, H}, 1);
      add("mlp.down_proj.weight", {H, c.dfly_intermediate_size}, H);
    }
    p = "model.dfly_layers.";
    add("final_norm.weight", {H});
    add("mtp_fusion.hnorm.weight", {H});
    add("mtp_fusion.enorm.weight", {H});
    add("mtp_fusion.eh_proj.weight", {H, 2 * H});
    add("mtp_fusion.gate", {H});
    add("mtp_fusion.gate1", {H});
    add("mtp_fusion.gate2", {H});
    add("logit_correction.embed_norm.weight", {H});
    add("logit_correction.hidden_norm.weight", {H});
    add("logit_correction.gate_proj.weight", {C, 2 * H});
    add("logit_correction.up_proj.weight", {C, 2 * H});
    add("logit_correction.down_proj.weight", {D, C});
    add("logit_correction.out_proj.weight", {c.vocab_size, D}, 1);
    add("logit_correction.slot_scale", {7});
    add("confidence_head.proj.weight", {1, H + D});
    add("confidence_head.proj.bias", {1});
  }
  for (l = 0; l < c.num_hidden_layers; ++l) {
    p = prefix(l);
    offset = 0;
    for (const std::string hc : {"hc_attn_layer.hc_pre.", "hc_mlp_layer.hc_pre."}) {
      add(hc + "hc_fn", {8, 4 * H}, 0, DType::F32);
      add(hc + "hc_base", {8}, 0, DType::F32);
      add(hc + "hc_scale", {2}, 0, DType::F32);
    }
    add("input_layernorm.weight", {H});
    add("post_attention_layernorm.weight", {H});
    const int heads = c.is_swa_layer(l) ? c.swa_num_attention_heads : c.num_attention_heads;
    add("self_attn.q_a_proj.weight", {Q, H});
    add("self_attn.q_a_layernorm.weight", {Q});
    add("self_attn.q_b_proj.weight", {heads * (A + P), Q}, 1);
    add("self_attn.kv_a_proj_with_mqa.weight", {K + P, H});
    add("self_attn.kv_a_layernorm.weight", {K});
    add("self_attn.kv_b_proj.weight", {heads * (A + V), K}, 1);
    add("self_attn.learnable_sink_param", {heads}, 1, DType::F32);
    add("self_attn.linear_gate.weight", {heads * V, H}, 1);
    add("self_attn.o_proj.weight", {H, heads * V}, H);
    add("self_attn.post_proj_norm.weight", {H});
    if (!c.is_swa_layer(l)) {
      const std::string s = "self_attn.compressed_indexer.";
      add(s + "query_projection.weight", {N * D, Q});
      add(s + "token_key_projection.weight", {D, H});
      add(s + "token_key_norm.weight", {D});
      add(s + "head_weight_projection.weight", {N, H});
      add(s + "key_gate_projection.weight", {D, D}, 0, DType::F32);
      add(s + "key_value_projection.weight", {D, D}, 0, DType::F32);
      add(s + "intra_group_ape", {4, D}, 0, DType::F32);
      add(s + "key_norm.weight", {D}, 0, DType::F32);
    }
    const bool moe = c.is_moe_layer(l);
    const int inner = moe ? I : c.intermediate_size;
    const std::string m = moe ? "mlp.shared_experts." : "mlp.";
    add(m + "gate_proj.weight", {inner, H}, moe ? 0 : 1);
    add(m + "up_proj.weight", {inner, H}, moe ? 0 : 1);
    add(m + "down_proj.weight", {H, inner}, moe ? 0 : H);
    if (moe) {
      const int E = c.n_routed_experts;
      add("mlp.gate.weight", {E, H});
      add("mlp.gate.e_score_correction_bias", {E}, 0, DType::F32);
      add("mlp.routed_expert_down_proj.weight", {R, H});
      add("mlp.routed_expert_up_proj.weight", {H, R});
      if (c.nvfp4_experts) {
        // Each plane is contiguous in [expert][gate, up, down] order.
        // Shard the intermediate dimension before any device placement.
        // Each down slice begins on a group of 16, even at TP4 (K=384).
        constexpr const char* proj[] = {"gate_proj.", "up_proj.", "down_proj."};
        for (auto plane :
             {Storage::Codes, Storage::Blocks, Storage::WeightScale, Storage::InputScale}) {
          for (int e = 0; e < E; ++e) {
            const auto expert = "mlp.experts." + std::to_string(e) + ".";
            for (int j = 0; j < 3; ++j) {
              const auto name = expert + proj[j];
              const int n = j == 2 ? R : I, k = j == 2 ? I : R, parts = j == 2 ? R : 1;
              if (plane == Storage::Codes)
                add(name + "weight", {n, k / 2}, parts, DType::U8, plane);
              else if (plane == Storage::Blocks)
                add(name + "weight_scale", {n, k / kFp4Group}, parts, DType::F8_E4M3, plane);
              else
                add(name + (plane == Storage::WeightScale ? "weight_scale_2" : "input_scale"), {},
                    0, DType::F32, plane);
            }
          }
        }
      } else {
        add("mlp.experts.gate_up_proj", {E, 2 * I, R}, 2 * E);
        add("mlp.experts.down_proj", {E, R, I}, E * R);
      }
      add("mlp.combine_output_norm.weight", {H});
    } else {
      add("mlp.post_fc2_norm.weight", {H});
    }
    const auto& vocab = c.engram_vocab.at(l);
    if (!vocab[0]) continue;
    const std::string e = "engram_layer.";
    add(e + "lookup_table", {kLookupSize}, 0, DType::I32);
    for (int i = 0; i < 16; ++i)
      add(e + "lookup_per_head_norms." + std::to_string(i) + ".weight", {96});
    for (int i = 0; i < 4; ++i) {
      const auto j = std::to_string(i);
      add(e + "key_projs." + j + ".weight", {H, kEngramWidth});
      add(e + "key_projs." + j + ".bias", {H});
      add(e + "norm_key." + j + ".weight", {H});
      add(e + "norm_query." + j + ".weight", {H});
      add(e + "unified_per_hc_scales." + j, {H});
    }
    add(e + "value_proj.weight", {H, kEngramWidth});
    add(e + "value_proj.bias", {H});
    add(e + "unified_pre_gamma", {H});
    const auto row = [&](int head) {
      return std::accumulate(vocab.begin(), vocab.begin() + head, int64_t{0});
    };
    add(e + "multi_head_embedding.embedding.weight", {row(16), 96});
    auto& b = result.back();
    if (c.mmap_engram) b.storage = Storage::Mapped;
    b.source_begin = row(16 * rank / world) * 192;
    b.bytes = b.run_bytes = row(16 * (rank + 1) / world) * 192 - b.source_begin;
  }
  return result;
}

namespace {
// This is the input bound for an encoded chunk. The output (including
// row metadata and exceptional values) uses the same pinned staging area.
constexpr size_t kEncode = kChunk / 4;
struct Matrix {
  Binding b;
  int n, k;
  int chunk_rows() const { return int(kEncode / (2 * k)); }
  size_t planned() const { return aligned(Bf12Companions::planned_bytes(n, k)); }
  // Exceptional rows can cluster in one expert. The resident budget is
  // shared across the entire layout, but the encoder holds one matrix's
  // exceptional values on the host at a time.
  size_t side_limit() const {
    return std::max(kChunk, planned() - bf12_packed_bytes(n, k) - (n + 1) * 8);
  }
};

// The image contains four contiguous, unmodified planes. The process-local
// descriptor table, reciprocal globals and two layer maxima follow in a
// separate allocation whose size is independent of the checkpoint values.
struct ExpertLayout {
  struct Plane {
    size_t offset = 0, bytes = 0;
  };
  Plane codes, blocks, weights, inputs;

  size_t append(const Binding& b, size_t& next) {
    auto& plane = b.storage == Storage::Codes         ? codes
                  : b.storage == Storage::Blocks      ? blocks
                  : b.storage == Storage::WeightScale ? weights
                                                      : inputs;
    if (!plane.bytes) plane.offset = next = aligned(next);
    const size_t offset = next;
    next += b.bytes;
    plane.bytes += b.bytes;
    return offset;
  }
  size_t count() const { return weights.bytes / sizeof(float); }
  size_t view_bytes() const { return aligned(count() * sizeof(MoeExpertView)); }
  size_t metadata_bytes() const {
    return count() ? view_bytes() + aligned((count() + 2) * sizeof(float)) : 0;
  }
};

struct Layout {
  struct Slice {
    const Binding* tensor;
    size_t offset;
  };
  std::vector<std::vector<Slice>> raw;
  std::vector<ExpertLayout> experts;
  std::vector<Matrix> packed;
  std::vector<size_t> sizes;
  size_t bytes = 0;
  int entries = 0;

  enum Part { All, Target, Draft };
  Layout(const std::vector<Binding>& table, int layers, int world, Part part = All)
      : raw(layers + 1), experts(layers + 1), sizes(layers + 1) {
    const bool pack = Bf12Companions::enabled();
    const bool only = Bf12Companions::packed_only();
    for (const auto& b : table) {
      if (b.storage == Storage::Mapped) continue;
      const bool draft = b.name.starts_with("model.dfly_layers.");
      if (part != All && draft != (part == Draft)) continue;
      // kv_b is read directly by both latent products. The router's
      // scalar reduction, token embedding and vision weights stay native.
      // Every row of the checkpoint's first dense down projection
      // exceeds the codec's escape limit on all four TP slices. Keep
      // this one matrix native instead of allocating two copies.
      if (pack && b.dtype == DType::BF16 && b.shape.size() >= 2 &&
          (b.layer < layers || b.name == "lm_head.weight" || draft) &&
          b.name != "model.layers.0.mlp.down_proj.weight" &&
          !b.name.ends_with(".confidence_head.proj.weight") &&
          !b.name.ends_with(".kv_b_proj.weight") && !b.name.ends_with(".mlp.gate.weight")) {
        const bool columns = b.name.ends_with(".o_proj.weight") ||
                             b.name.ends_with(".mlp.down_proj.weight") ||
                             b.name.ends_with(".experts.down_proj");
        const int k = int(b.shape.back()) / (columns ? world : 1);
        const int n = int(b.bytes / (2 * k));
        if (size_t(n) * k * 2 != b.bytes || !bf12_shape_ok(n, k))
          throw std::invalid_argument("Hy4.1: unsupported BF12 shape for " + b.name);
        const auto& m = packed.emplace_back(Matrix{b, n, k});
        bytes += m.planned();
        entries += (n + m.chunk_rows() - 1) / m.chunk_rows();
        if (only) continue;
      }
      auto& size = sizes[b.layer];
      size_t offset;
      if (b.storage == Storage::Tensor) {
        offset = aligned(size);
        size = offset + aligned(b.bytes);
      } else {
        offset = experts[b.layer].append(b, size);
      }
      // Only the loader retains references to the binding table. Index
      // them per layer so a raw chunk never scans all 250k+ NVFP4 names.
      if (part != All) raw[b.layer].push_back({&b, offset});
    }
    for (const auto& e : experts) bytes += e.metadata_bytes();
    for (size_t size : sizes) {
      bytes += size;
      entries += int((size + kChunk - 1) / kChunk);
    }
  }
};

void copy(const Checkpoint& source, const Binding& b, size_t first, size_t length,
          uint8_t* output) {
  const auto& t = *source.tensors.at(b.name);
  b.copy_range(t.data, first, length, output);
  // Thousands of adjacent calibration scalars share a handful of pages.
  if (b.shape.empty()) return;
  // Drop only the range this chunk touched. A rank never evicts
  // the rest of a shared Engram table.
  TensorInfo used = t;
  used.data_begin += b.source_begin + (first / b.run_bytes) * b.source_stride + first % b.run_bytes;
  const size_t end = first + length - 1;
  used.data_end =
      t.data_begin + b.source_begin + (end / b.run_bytes) * b.source_stride + end % b.run_bytes + 1;
  t.owner->discard(used);
}

size_t load_experts(const Hy41TextConfig& c, int world, const ExpertLayout& e, Weights& w) {
  const size_t count = e.count();
  const int i = c.moe_intermediate_size / world, r = c.routed_expert_hidden_size;
  const size_t elements = size_t(i) * r;
  if (count != 3u * c.n_routed_experts || e.inputs.bytes != count * sizeof(float) ||
      e.codes.bytes != count * elements / 2 || e.blocks.bytes != count * elements / kFp4Group)
    throw std::logic_error("Hy4.1: inconsistent NVFP4 expert planes");

  // Cold reads and resident images both supply checkpoint-order planes.
  // Reorder only the live device allocation before publishing the views.
  auto* base = w.data.get();
  pack_tiled_w4a4_experts(base + e.codes.offset, base + e.blocks.offset, c.n_routed_experts, i, r,
                          nullptr);
  auto* metadata = w.allocations.emplace_back(allocate(e.metadata_bytes())).get();
  auto* globals = reinterpret_cast<float*>(metadata + e.view_bytes());
  // Rebuild from the same small resident planes on cold load and image restore.
  // ModelOpt stores a multiplier, Fp4Matrix stores a divisor. The activation
  // quantizer uses one calibrated maximum for gate/up and another for down.
  std::vector<float> scales(count + 2), inputs(count);
  DGPP_CUDA_OK(
      cudaMemcpy(scales.data(), base + e.weights.offset, e.weights.bytes, cudaMemcpyDeviceToHost));
  DGPP_CUDA_OK(
      cudaMemcpy(inputs.data(), base + e.inputs.offset, e.inputs.bytes, cudaMemcpyDeviceToHost));
  std::vector<MoeExpertView> views(count);
  w.experts_fp4.resize(count);
  for (size_t j = 0; j < count; ++j) {
    if (!(scales[j] > 0 && std::isfinite(scales[j]) && std::isfinite(1.0f / scales[j]) &&
          inputs[j] > 0 && std::isfinite(inputs[j])))
      throw std::runtime_error("Hy4.1: invalid NVFP4 calibration at expert matrix " +
                               std::to_string(j));
    scales[j] = 1.0f / scales[j];
    const bool down = j % 3 == 2;
    auto& maximum = scales[count + down];
    maximum = std::max(maximum, inputs[j]);
    auto& m = w.experts_fp4[j];
    m = {base + e.codes.offset + j * elements / 2,
         base + e.blocks.offset + j * elements / kFp4Group, globals + j, down ? r : i,
         down ? i : r};
    views[j] = MoeExpertView::of(m);
  }
  DGPP_CUDA_OK(
      cudaMemcpy(globals, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(metadata, views.data(), views.size() * sizeof(MoeExpertView),
                          cudaMemcpyHostToDevice));
  w.expert_views = reinterpret_cast<const MoeExpertView*>(metadata);
  w.moe.router_gate = w["mlp.gate.weight"];
  w.moe.router_bias = w.f("mlp.gate.e_score_correction_bias");
  w.moe.experts_fp4 = w.experts_fp4.data();
  w.moe.act_scale_w13 = scales[count];
  w.moe.act_scale_w2 = scales[count + 1];
  w.moe.act_scales_dev = globals + count;
  return e.metadata_bytes();
}

// Only the BF16 table is file-backed. Each mapped range owns its lifetime
// independently of the checkpoint reader and of the target resident image.
std::shared_ptr<const B> map_engram(const TensorInfo& t, const Binding& b, bool first) {
  if (b.source_begin || b.run_bytes != t.nbytes() || b.bytes != t.nbytes() ||
      t.data_begin % alignof(B))
    throw std::runtime_error("Hy4.1: expected a complete aligned Engram table " + b.name);
  const auto dir = ngram_cache_dir();
  NgramExtent extent{t.owner->path(), t.data_begin, b.bytes};
  if (!dir.empty()) {
    extent.path = cache_ngram_table(dir, {&extent, 1}, first ? ngram_cache_keep_bytes() : 0);
    extent.offset = 0;
  }
  const auto page = size_t(sysconf(_SC_PAGESIZE));
  const size_t prefix = extent.offset % page, length = prefix + b.bytes;
  const int fd = ::open(extent.path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("Hy4.1: cannot open Engram table " + extent.path);
  struct stat file{}, source{};
  const bool valid =
      !fstat(fd, &file) && S_ISREG(file.st_mode) &&
      uint64_t(file.st_size) >= extent.offset + extent.bytes &&
      (!dir.empty() || (t.owner->mapped_stat(source) && source.st_dev == file.st_dev &&
                        source.st_ino == file.st_ino));
  void* mapping = valid ? mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, extent.offset - prefix)
                        : MAP_FAILED;
  ::close(fd);
  if (mapping == MAP_FAILED)
    throw std::runtime_error("Hy4.1: cannot map Engram table " + extent.path);
  const auto* data = reinterpret_cast<const B*>(static_cast<const uint8_t*>(mapping) + prefix);
  std::shared_ptr<const B> table(data, [mapping, length](const B*) { munmap(mapping, length); });
  if (madvise(mapping, length, MADV_RANDOM))
    throw std::runtime_error("Hy4.1: cannot set random access for " + extent.path);
  DGPP_LOG_INFO("Hy4.1: mapped {} ({} BF16 bytes) from {}", b.name, b.bytes, extent.path);
  return table;
}

struct Encoded {
  uint32_t rows, cols, escapes, raw;
};

// A checkpoint matrix can be >7 GiB per rank. Build its device view as
// the rows arrive. The image stores self-contained BF12 chunks, so a
// failed read is repaired independently. Concatenate their escape lists
// and rebase each row index exactly once, including the closing sentinel.
size_t load_matrix(const Matrix& m, const Checkpoint& source, Weights& layer,
                   const std::string& name, uint8_t* scratch, ResidentImage* image, int& entry,
                   int& hits) {
  const int k = m.k, n = m.n;
  auto storage = [&](size_t bytes) {
    return layer.allocations.emplace_back(allocate(aligned(bytes))).get();
  };
  const size_t body = bf12_packed_bytes(n, k), main = aligned(body + (size_t(n) + 1) * 8);
  auto* packed = storage(main);
  auto* rows = reinterpret_cast<uint32_t*>(packed + body);
  std::vector<B> raw;
  std::vector<uint32_t> esc;
  for (int i = 0; i < n; i += m.chunk_rows(), ++entry) {
    const int count = std::min(m.chunk_rows(), n - i);
    const size_t pb = bf12_packed_bytes(count, k), rb = (count + 1) * 8;
    auto* data = scratch + sizeof(Encoded);
    auto* indices = reinterpret_cast<uint32_t*>(data + pb);
    auto* escapes = reinterpret_cast<uint32_t*>(data + pb + rb);
    const size_t fixed = sizeof(Encoded) + pb + rb;
    const auto bytes = [&](Encoded h) { return fixed + 4ull * h.escapes + 2ull * k * h.raw; };
    Encoded h{};
    const size_t cached = image ? image->layer_bytes(entry) : 0;
    bool restored =
        cached >= fixed && cached <= kChunk && image->try_read_layer(entry, scratch, cached);
    if (restored) {
      std::memcpy(&h, scratch, sizeof(h));
      restored = bytes(h) == cached && h.rows == unsigned(count) && h.cols == unsigned(k) &&
                 h.escapes == indices[2 * count] && h.raw <= h.rows;
    }
    if (restored)
      ++hits;
    else {
      copy(source, m.b, size_t(i) * k * 2, size_t(count) * k * 2, scratch);
      auto encoded = bf12_encode(reinterpret_cast<const B*>(scratch), count, k);
      h = {unsigned(count), unsigned(k), unsigned(encoded.escapes), unsigned(encoded.raw_rows)};
      // The encoder's ok flag applies the raw-row fraction to its
      // input. Here the input is a chunk, not the complete matrix.
      // Its representation is complete even over that threshold.
      if (encoded.packed.size() != pb || encoded.rows.size() * sizeof(uint32_t) != rb ||
          h.raw > h.rows || bytes(h) > kChunk)
        throw std::runtime_error("Hy4.1: invalid BF12 chunk for " + m.b.name);
      std::memcpy(scratch, &h, sizeof(h));
      std::memcpy(data, encoded.packed.data(), pb);
      std::memcpy(indices, encoded.rows.data(), rb);
      std::memcpy(escapes, encoded.esc.data(), h.escapes * 4);
      std::memcpy(escapes + h.escapes, encoded.raw.data(), size_t(h.raw) * k * 2);
      if (image) image->write_layer(entry, scratch, bytes(h));
    }
    // Bound both cold loads and resident image restores by the full
    // matrix's allowance, independently of where the chunks split.
    if ((raw.size() / k + h.raw) * kBf12MaxRawFraction > size_t(n) ||
        (esc.size() + h.escapes) * 4 + (raw.size() + size_t(h.raw) * k) * 2 > m.side_limit())
      throw std::runtime_error("Hy4.1: BF12 matrix side budget exceeded for " + m.b.name);
    if (esc.size() + h.escapes > UINT32_MAX || raw.size() / k + h.raw >= kBf12RawRow)
      throw std::runtime_error("Hy4.1: BF12 side index overflow for " + m.b.name);
    const auto base = uint32_t(raw.size() / k);
    for (int r = 0; r <= count; ++r) {
      indices[r * 2] += uint32_t(esc.size());
      if (indices[r * 2 + 1] & kBf12RawRow) indices[r * 2 + 1] += base;
    }
    const auto* raw_rows = reinterpret_cast<const B*>(escapes + h.escapes);
    esc.insert(esc.end(), escapes, escapes + h.escapes);
    raw.insert(raw.end(), raw_rows, raw_rows + size_t(h.raw) * k);
    DGPP_CUDA_OK(cudaMemcpy(packed + bf12_packed_bytes(i, k), data, pb, cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(cudaMemcpy(rows + 2 * size_t(i), indices, rb, cudaMemcpyHostToDevice));
  }
  // Empty sides still need non-null, aligned pointers for the common
  // kernels. Their elements are never dereferenced.
  const size_t raw_bytes = raw.size() * 2, esc_bytes = esc.size() * 4;
  const size_t side = aligned(raw_bytes + esc_bytes);
  auto* aux = side ? storage(side) : packed;
  if (raw_bytes) DGPP_CUDA_OK(cudaMemcpy(aux, raw.data(), raw_bytes, cudaMemcpyHostToDevice));
  if (esc_bytes)
    DGPP_CUDA_OK(cudaMemcpy(aux + raw_bytes, esc.data(), esc_bytes, cudaMemcpyHostToDevice));
  layer.packed.emplace(name,
                       Bf12Matrix{packed, rows, reinterpret_cast<const uint32_t*>(aux + raw_bytes),
                                  reinterpret_cast<const B*>(aux), n, k});
  return main + side;
}

Layout placement(const Hy41TextConfig& c, int rank, int world) {
  return Layout(bindings(c, rank, world), c.num_hidden_layers, world);
}

size_t staging_for(const Layout& layout) {
  return layout.packed.empty()
             ? std::min(kChunk, *std::max_element(layout.sizes.begin(), layout.sizes.end()))
             : kChunk;
}
}  // namespace

size_t resident_bytes(const Hy41TextConfig& c, int rank, int world) {
  return placement(c, rank, world).bytes;
}

size_t staging_bytes(const Hy41TextConfig& c, int rank, int world) {
  return staging_for(placement(c, rank, world));
}

size_t encoding_bytes(const Hy41TextConfig& c, int rank, int world) {
  const auto layout = placement(c, rank, world);
  size_t peak = 0;
  for (const auto& m : layout.packed) {
    const size_t sides = std::min(m.b.bytes, m.side_limit());
    // Host encoder histograms, packed chunk, row counters, and the
    // growing exceptional values vector (including reallocation).
    peak = std::max(peak, 2 * std::min(kEncode, m.b.bytes) + 3 * sides);
  }
  return peak;
}

void linear(const Weights& layer, const std::string& name, const B* act, void* out, int rows, int n,
            int k, GemmOut type, CublasLtGemm& gemm, void* workspace, size_t ws_bytes,
            cudaStream_t stream) {
  const auto w = layer.companion(name);
  if (w.packed) {
    if (n != w.n || k != w.k)
      throw std::invalid_argument("Hy4.1: unexpected BF12 geometry for " + name);
    const bool fp32 = type == GemmOut::F32;
    if (mma_gemv_bf12_multi_accepts(w, act, k, rows) &&
        mma_gemv_bf12_multi_pays(bf12_packed_bytes(n, k))) {
      const MmaBf12Problem p{act, w, out};
      launch_mma_gemv_bf12_multi(&p, 1, fp32, k, rows, k, stream);
      return;
    }
    if (fp32 ? launch_mma_gemv_bf12_f32(act, k, w, static_cast<float*>(out), rows, n, k, n, stream)
             : launch_mma_gemv_bf12_bf16(act, k, w, static_cast<B*>(out), rows, n, k, n, stream))
      return;
    if (!layer.raw(name)) {
      if (fp32 && name == "lm_head.weight" && mma_gemv_bf12_multi_accepts(w, act, k, 1)) {
        launch_mma_gemv_bf12_head(act, w, static_cast<float*>(out), rows, stream);
        return;
      }
      // Larger prefill or a short/tail K: expand at most one weight-row
      // block into the model's stream-ordered GEMM scratch. Keep the
      // unsplit MMA chain and write each block at the full output stride.
      const int block = int(std::min<size_t>(n, ws_bytes / (k * 2)));
      if (block < 1) throw std::runtime_error("Hy4.1: insufficient BF12 expansion workspace");
      auto* expanded = static_cast<B*>(workspace);
      for (int i = 0; i < n; i += block) {
        const int count = std::min(block, n - i);
        launch_bf12_expand(w, i, count, expanded, stream);
        auto* dst = static_cast<uint8_t*>(out) + size_t(i) * (fp32 ? sizeof(float) : sizeof(B));
        if (prefill_linear(act, expanded, dst, rows, count, k, n, type, stream)) continue;
        if (fp32)
          launch_mma_gemv_bf16_f32(act, k, expanded, static_cast<float*>(out) + i, rows, count, k,
                                   n, stream);
        else
          launch_mma_gemv_bf16_bf16(act, k, expanded, static_cast<B*>(out) + i, rows, count, k, n,
                                    stream);
      }
      return;
    }
  }
  const auto* weight = layer[name];
  if (!prefill_linear(act, weight, out, rows, n, k, n, type, stream))
    gemm.matmul(act, weight, out, rows, n, k, DType::BF16, type, k, workspace, ws_bytes, stream);
}
void linear_pair(const Weights& layer, const std::string& first, const std::string& second,
                 const B* act, B* out0, B* out1, int rows, int n, int k, CublasLtGemm& gemm,
                 void* workspace, size_t ws_bytes, cudaStream_t stream) {
  const auto g = layer.companion(first), u = layer.companion(second);
  if (g.n == n && u.n == n && g.k == k && u.k == k &&
      mma_gemv_bf12_multi_accepts(g, act, k, rows) &&
      mma_gemv_bf12_multi_accepts(u, act, k, rows) &&
      mma_gemv_bf12_multi_pays(2 * bf12_packed_bytes(n, k))) {
    const MmaBf12Problem group[] = {{act, g, out0}, {act, u, out1}};
    launch_mma_gemv_bf12_multi(group, 2, false, k, rows, k, stream);
    return;
  }
  linear(layer, first, act, out0, rows, n, k, GemmOut::BF16, gemm, workspace, ws_bytes, stream);
  linear(layer, second, act, out1, rows, n, k, GemmOut::BF16, gemm, workspace, ws_bytes, stream);
}

void engram_keys(const Weights& layer, const B* input, float* output, int rows, int hidden,
                 CublasLtGemm& gemm, void* workspace, size_t ws_bytes, cudaStream_t stream) {
  static const std::string names[] = {
      "engram_layer.key_projs.0.weight", "engram_layer.key_projs.1.weight",
      "engram_layer.key_projs.2.weight", "engram_layer.key_projs.3.weight"};
  MmaBf12Problem group[4];
  bool grouped = mma_gemv_bf12_multi_pays(4 * bf12_packed_bytes(hidden, kEngramWidth));
  for (int j = 0; j < 4; ++j) {
    const auto w = layer.companion(names[j]);
    group[j] = {input, w, output + size_t(j) * rows * hidden};
    grouped = grouped && w.n == hidden && w.k == kEngramWidth &&
              mma_gemv_bf12_multi_accepts(w, input, kEngramWidth, rows);
  }
  if (grouped) {
    launch_mma_gemv_bf12_multi(group, 4, true, kEngramWidth, rows, kEngramWidth, stream);
    return;
  }
  for (int j = 0; j < 4; ++j)
    linear(layer, names[j], input, group[j].out, rows, hidden, kEngramWidth, GemmOut::F32, gemm,
           workspace, ws_bytes, stream);
}
}  // namespace hy41

void Hy41LayerStream::set_resident_image_dir(const std::string& dir) {
  hy41::image_dir = dir;
}

std::vector<hy41::Weights> Hy41LayerStream::load(const Hy41TextConfig& c,
                                                 const std::string& checkpoint, int rank, int world,
                                                 LoadReport* report) {
  using namespace hy41;
  const auto table = bindings(c, rank, world);
  Checkpoint source(checkpoint, rank, world, table);
  std::vector<Weights> layers(c.num_hidden_layers + 1);
  if (c.mmap_engram) {
    bool first = true;
    for (const auto& b : table) {
      if (b.storage != Storage::Mapped) continue;
      layers[b.layer].mapped_engram = map_engram(*source.tensors.at(b.name), b, first);
      first = false;
    }
  }
  uint8_t* scratch;
  DGPP_CUDA_OK(cudaMallocHost(&scratch, staging_for(Layout(table, c.num_hidden_layers, world))));
  std::unique_ptr<void, decltype(&cudaFreeHost)> staging(scratch, &cudaFreeHost);
  LoadReport result;
  size_t planned = 0, matrices = 0;
  auto load_part = [&](Layout::Part part, int& entries, int& hits) {
    const bool draft = part == Layout::Draft;
    const auto label = draft ? "DFly" : "target";
    const Layout layout(table, c.num_hidden_layers, world, part);
    entries = layout.entries;
    planned += layout.bytes;
    matrices += layout.packed.size();
    std::unique_ptr<ResidentImage> image;
    if (!image_dir.empty()) {
      uint64_t key = (draft ? source.draft_key : source.key) ^ (uint64_t(bf16_residency()) << 48) ^
                     UINT64_C(0x4859410000040000);
      if (!draft && c.nvfp4_experts) key ^= UINT64_C(0x4e56463400010000);
      if (!draft && c.mmap_engram) key ^= UINT64_C(0x454e475200010000);
      bool replaced;
      image = ResidentImage::open_for(image_dir, key, entries, source.payload, &replaced);
      DGPP_LOG_INFO("Hy4.1 rank {}: {} image {}/{} chunks", rank, label, image->present(), entries);
    }
    int entry = 0;
    for (int l = draft ? c.num_hidden_layers : 0; l <= c.num_hidden_layers; ++l) {
      auto& w = layers[l];
      const size_t size = layout.sizes[l];
      auto& owned = draft ? w.allocations.emplace_back() : w.data;
      owned = allocate(size);
      result.bytes += size;
      const size_t prefix_len = l == c.num_hidden_layers ? 0 : prefix(l).size();
      for (const auto& [b, offset] : layout.raw[l])
        if (b->storage == Storage::Tensor)
          w.addresses.emplace(b->name.substr(prefix_len), owned.get() + offset);
      for (size_t base = 0; base < size; base += kChunk, ++entry) {
        const size_t n = std::min(kChunk, size - base);
        if (image && image->try_read_layer(entry, scratch, n)) {
          ++hits;
        } else {
          std::memset(scratch, 0, n);
          for (const auto& [b, offset] : layout.raw[l]) {
            if (offset >= base + n) break;
            if (offset + b->bytes <= base) continue;
            const size_t first = std::max(base, offset);
            const size_t last = std::min(base + n, offset + b->bytes);
            copy(source, *b, first - offset, last - first, scratch + (first - base));
          }
          if (image) image->write_layer(entry, scratch, n);
        }
        DGPP_CUDA_OK(cudaMemcpy(owned.get() + base, scratch, n, cudaMemcpyHostToDevice));
      }
      if (layout.experts[l].count()) result.bytes += load_experts(c, world, layout.experts[l], w);
      for (const auto& m : layout.packed)
        if (m.b.layer == l)
          result.bytes += load_matrix(m, source, w, m.b.name.substr(prefix_len), scratch,
                                      image.get(), entry, hits);
      if (!draft)
        DGPP_LOG_INFO("Hy4.1 rank {}: loaded {}/{} weight groups", rank, l + 1, layers.size());
    }
    if (entry != entries) throw std::logic_error("Hy4.1: resident image entry count mismatch");
    DGPP_LOG_INFO("Hy4.1 rank {}: {} restored {}/{} chunks", rank, label, hits, entries);
  };
  load_part(Layout::Target, result.target_chunks, result.target_restored);
  if (c.dfly_depth) load_part(Layout::Draft, result.draft_chunks, result.draft_restored);
  if (result.bytes > planned)
    throw std::runtime_error("Hy4.1: BF12 exceptional values exceeded the planned storage");
  DGPP_LOG_INFO("Hy4.1 rank {}: {} residency, {} packed matrices, {} resident bytes (planned {})",
                rank, bf16_residency_name(bf16_residency()), matrices, result.bytes, planned);
  if (report) *report = result;
  return layers;
}
}  // namespace dgpp
