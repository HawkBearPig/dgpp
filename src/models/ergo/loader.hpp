#pragma once
// Amazon Ergo weight loader on ResidentLayerStream (docs/ergo_plan.md §3).
// The family supplies the tensor bindings, the TP geometry and the EXL3
// slices; the shared stream owns allocations, staging, resident images,
// byte accounting and digests.
//
// Placement at world W (W divides the key/value head count 8: worlds 1, 2,
// 4, 8). Every EXL3 slice is whole 128-blocks of its sliced axis:
//   attention  the fused projection's output rows of the rank's heads as
//              ONE matrix [(64 + 16) x 128 / W, hidden] in [Q | K | V]
//              order (three row ranges of the checkpoint's wqkv); the
//              output projection's input columns of the rank's query heads
//              [hidden, 64 x 128 / W]; q_norm and k_norm replicated.
//   dense MLP  up's output rows and down's input columns at 32768 / W.
//   MoE        the router replicated (the checkpoint's [hidden, experts]
//              kernel transposed to [experts, hidden]) with its selection
//              bias; the shared expert's up rows and down columns at
//              8192 / W; every routed expert's up rows and down columns at
//              4096 / W; the expert norm scales replicated. With
//              engine.ergo_activation_gather a down projection is the
//              rank's hidden / W OUTPUT rows over the whole intermediate
//              width instead (ErgoPlacement).
//   layer      the four norms replicated; each residual gate as the two
//              fp32 vectors the stream update multiplies by (branch and
//              residual, computed once from the checkpoint's weight).
//   globals    the embedding's rows of the rank's vocabulary range (the
//              whole table at world 1), the final norm, the head's output
//              rows of the rank's vocabulary range.
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "common/dtypes.hpp"
#include "loaders/resident_stream.hpp"
#include "loaders/safetensors.hpp"
#include "loaders/weight_build.hpp"
#include "models/ergo/binding.hpp"
#include "models/ergo/config.hpp"
#include "models/exl3_matrix.hpp"

namespace dgpp {

using ErgoResidency = LoaderResidency;
using ErgoHeadSharding = LoaderHeadSharding;

// engine.ergo_activation_gather: which slice of an expert's down projection
// a rank holds at world > 1. By input columns (the default), a rank
// multiplies its own slice of the activation and its output is a partial of
// the whole row: the ranks' rows are summed, nine rows of 8,192 values a
// token because each expert's norm needs the whole row first. By output
// rows, a rank computes its hidden / W values of every row from the whole
// activation: the ranks exchange their activation slices (10,240 values a
// token instead of 73,728), each normalizes and combines its own columns,
// and the columns are gathered. The bytes a rank reads per token are the
// same either way. Set before a stream is built or planned, the same on
// every rank; a resident image is keyed by it.
struct ErgoPlacement {
  static void set_down_by_rows(bool on) { down_by_rows_ = on; }
  static bool down_by_rows() { return down_by_rows_; }

 private:
  inline static bool down_by_rows_ = false;
};

// The residual gate of one learned weight (ErgoResidualGate): the stream
// update is h = branch * b + residual * h with branch = sigmoid(w) and
// residual = sqrt(1 + branch) * exp(-softplus(w) / 2), in fp32 in the
// reference's order of operations (softplus with its threshold of 20).
inline void ergo_residual_gate(float w, float& branch, float& residual) {
  branch = 1.0f / (1.0f + std::exp(-w));
  const float softplus = w > 20.0f ? w : std::log1p(std::exp(w));
  residual = std::sqrt(1.0f + branch) * std::exp(-0.5f * softplus);
}

struct ErgoGate {
  const float* branch = nullptr;    // F32 [hidden]
  const float* residual = nullptr;  // F32 [hidden]
};

struct ErgoAttnResident {
  Exl3Matrix qkv;                   // [(lh + 2 lkv) x 128, hidden]: the rank's [Q | K | V] output rows
  Exl3Matrix o_proj;                // [hidden, lh x 128]: the rank's input columns
  const float* q_norm = nullptr;    // F32 [128]
  const float* k_norm = nullptr;    // F32 [128]
  int local_heads = 0;
  int head_begin = 0;
  int local_kv_heads = 0;
  int kv_head_begin = 0;
  bool sliding = false;             // the window and the rotary embedding apply
  int64_t qkv_rows() const { return static_cast<int64_t>(local_heads + 2 * local_kv_heads) * 128; }
};

struct ErgoDenseResident {
  Exl3Matrix up;    // [I / W, hidden]
  Exl3Matrix down;  // [hidden, I / W]
  int64_t local_inter = 0;
};

struct ErgoMoeResident {
  const uint16_t* router = nullptr;      // BF16 [experts, hidden]
  const float* router_bias = nullptr;    // F32 [experts]: the selection bias
  const float* expert_scale = nullptr;   // F32 [experts, hidden]: each expert's output norm scale
  const float* shared_scale = nullptr;   // F32 [hidden]: the shared expert's
  Exl3Matrix shared_up;                  // [S / W, hidden]
  Exl3Matrix shared_down;                // [hidden, S / W]
  std::vector<Exl3Matrix> experts;       // [experts * 2]: up [local_inter, hidden], down [hidden, local_inter]
  int64_t local_inter = 0;               // I / W in TP mode, I (whole) in EP mode
  int64_t local_shared_inter = 0;        // S / W
  // ErgoPlacement::down_by_rows at world > 1: the down matrices are
  // [hidden / W, I] and [hidden / W, S], the rank's output rows.
  bool down_by_rows = false;
  int64_t local_out = 0;                 // the down matrices' output rows here: hidden, or hidden / W
  int up_bits = 0, down_bits = 0, shared_bits = 0;
  bool expert_parallel = false;          // whole routed experts owned per rank
  int expert_begin = 0;                  // first routed expert owned by this rank
  int expert_count = 0;                  // routed experts owned by this rank
};

struct ErgoLayerResident {
  int layer = -1;
  bool moe = false;
  bool sliding = false;
  const float* attention_norm = nullptr;       // F32 [hidden]
  const float* post_attention_norm = nullptr;  // F32 [hidden]
  const float* ffn_norm = nullptr;             // F32 [hidden]
  const float* post_ffn_norm = nullptr;        // F32 [hidden]
  ErgoGate attention_gate;
  ErgoGate ffn_gate;
  ErgoAttnResident attn;
  ErgoDenseResident dense;  // the dense layers
  ErgoMoeResident moe_w;    // the MoE layers
  size_t bytes = 0;
};

struct ErgoGlobalsResident {
  const float* embed = nullptr;       // F32 [embed_vocab_count, hidden]
  int embed_vocab_begin = 0;
  int embed_vocab_count = 0;
  const float* final_norm = nullptr;  // F32 [hidden]
  Exl3Matrix lm_head;                 // [lm_vocab_count, hidden]
  int lm_vocab_begin = 0;
  int lm_vocab_count = 0;
  size_t bytes = 0;
};

// The local TP/EP geometry at (rank, world): every slice bound the builders
// and the views use, in one place.
struct ErgoLocalGeometry {
  int world = 1, rank = 0;
  int tp_world = 1;                // TP ranks carrying KV/attention/dense/shared/vocab
  bool ep_only = false;            // rank >= tp_world: routed experts only
  int local_heads = 0, head_begin = 0;        // query heads
  int local_kv_heads = 0, kv_head_begin = 0;  // key/value heads
  int64_t local_inter = 0;         // moe_intermediate_size / W (TP) or moe_intermediate_size (EP)
  int64_t local_shared_inter = 0;  // shared_intermediate_size / tp_world (0 on ep_only)
  int64_t local_dense_inter = 0;   // first_dense_intermediate_size / tp_world (0 on ep_only)
  bool down_by_rows = false;       // the experts' down projections by output rows (ErgoPlacement, world > 1)
  int64_t local_out = 0;           // their output rows here: hidden_size, or hidden_size / tp_world
  bool expert_parallel = false;    // routed experts sharded by expert ID (whole intermediate)
  int expert_begin = 0, expert_count = 0;
  int lm_vocab_begin = 0, lm_vocab_count = 0;
  int embed_vocab_begin = 0, embed_vocab_count = 0;
  static ErgoLocalGeometry from_config(const ErgoConfig& cfg, int rank, int world, ErgoHeadSharding head);
};

// The family behind the shared stream (loaders/resident_stream.hpp).
struct ErgoLoaderFamily {
  using Config = ErgoConfig;
  using Expected = ErgoExpectedTensor;
  using LayerResident = ErgoLayerResident;
  using GlobalsResident = ErgoGlobalsResident;
  using Geometry = ErgoLocalGeometry;
  using PresentMap = std::unordered_map<std::string, ErgoTensorDesc>;
  struct Builder;  // models/ergo/loader.cpp
  static const char* who() { return "ergo loader"; }
  static void set_expert_parallel(bool on);
  static bool expert_parallel();
  // The resident layout's version: 1 = TP, 2 = TP activation exchange, 3 = whole-expert EP.
  static uint64_t loader_format() {
    return expert_parallel() ? 3 : (ErgoPlacement::down_by_rows() ? 2 : 1);
  }
  static int max_layer(const Config& c) { return c.num_hidden_layers; }
  static int main_layers(const Config& c) { return c.num_hidden_layers; }
  static std::vector<Expected> layer_table(const Config& c, int layer) { return ergo_expected_layer_tensors(c, layer); }
  static std::vector<Expected> global_table(const Config& c) { return ergo_expected_global_tensors(c); }
  static void validate_binding(const Config& c, const PresentMap& present);
  static void check_sources(const Config&, const LoaderTensorMap&) {}
  static bool digest_included(const Expected& e);
  static bool discard_after_pack(const Expected&) { return false; }
  static void build_globals(const Config& c, const Geometry& geo, const LoaderTensorMap& tensors, LayerBump& bump,
                            GlobalsResident& out, uint64_t& source_bytes, uint64_t& verbatim_bytes,
                            LoaderHeadSharding head);
  static size_t globals_bytes(const Config& c, int rank, int world, LoaderHeadSharding head);
  static size_t extra_resident_bytes(const Config&, int, int) { return 0; }
  static size_t min_staging_bytes() { return 0; }
  static void after_restore(const Config&, int, const LoaderTensorMap&, LayerResident&) {}
};

extern template class ResidentLayerStream<ErgoLoaderFamily>;

class ErgoLayerStream : public ResidentLayerStream<ErgoLoaderFamily> {
 public:
  ErgoLayerStream(const ErgoConfig& cfg, const std::string& checkpoint_dir, int rank = 0, int world = 1,
                  ErgoResidency residency = ErgoResidency::Streaming, ErgoHeadSharding head = ErgoHeadSharding::Full);
  ~ErgoLayerStream() override = default;

  static void set_resident_image_dir(const std::string& dir);
  static const std::string& resident_image_dir();

 protected:
  const std::string& image_dir() const override { return resident_image_dir(); }
};

}  // namespace dgpp
