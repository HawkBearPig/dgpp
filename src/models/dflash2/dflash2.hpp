#pragma once
// The DFlash2 block drafter — the drafter MODEL (config, the standalone
// weight load, the target cross-checks): a block-diffusion draft model from
// a SEPARATE checkpoint (incoai/Qwen3.8-Flash-Next-DFlash2,
// z-lab/Qwen3.8-27B-DFlash2, …) — five bidirectional sliding-window Qwen3
// layers over a KV context built from fused target features (the tap
// layers' outputs concatenated through fc), two-tap dynamic grouped
// convolutions, and a codebook path selector over the mask rows' top-K
// candidates. The embeddings and lm head are the target's (the draft
// checkpoint ships neither); the draft planes live in the target's KV pool
// so block tables, prefix sharing and rollback ride the existing protocol
// (models/dflash2/draft_planes.hpp). The DFlash2 parser enforces the Qwen3
// checkpoint architecture. MiniMax supplies a separately validated native
// DSpark configuration and weights through models/minimax/dspark.hpp, and
// Inkling 2 its bundled draft model through models/inkling2/draft.hpp.
// The host owns the feature tap locations, output head and pool planes;
// models/dflash2/drafter.hpp carries eager, batched and graph execution.
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "loaders/minijson.hpp"
#include "models/exl3_matrix.hpp"

namespace dgpp {

// The target geometry the drafter cross-checks against (the family adapts
// its own text config into this; the position bound is the YaRN-scaled
// context ceiling where the target ramps it).
struct DFlash2TargetShape {
  int hidden_size = 0;
  int vocab_size = 0;
  int num_hidden_layers = 0;
  int64_t context_limit = 0;
};

struct DFlash2Config {
  // DSparkQwen3: a DSpark draft on plain Qwen3 layers (Amazon's Ergo draft):
  // no convolutions, the Markov and confidence heads of the MiniMax backbone.
  enum class Backbone { Qwen3, MiniMaxM3, Inkling2, DSparkQwen3, LingMLA };
  Backbone backbone = Backbone::Qwen3;
  int rotary_dim = 128;
  float swiglu_alpha = 1.702f, swiglu_limit = 7.0f;
  // dflash_config.
  int block_size = 8;             // target verification rows: anchor + proposals
  bool sample_from_anchor = false;  // DSpark predicts from row 0; DFlash2 from row 1.
  int mask_token_id = -1;
  int conv_taps = 2;
  int conv_group_size = 16;
  int selector_rank = 256;
  int selector_top_k = 16;
  std::vector<int> target_layer_ids;  // into the TARGET stack (features = layer outputs)
  // Qwen3 backbone.
  int num_hidden_layers = 5;
  int hidden_size = 5120;
  int vocab_size = 248320;
  int num_attention_heads = 32;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int intermediate_size = 17408;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 1e7;
  int64_t sliding_window = 2048;  // INT64_MAX when the backbone is not sliding
  int64_t max_position_embeddings = 262144;
  // Inkling 2: the layers that slide (empty: every layer does), and the cap
  // on the head's logits (0: none). Its window ends at the block's last row
  // and counts the block's own rows, the same span for every row.
  std::vector<uint8_t> local_layer;
  float logit_softcap = 0.0f;
  // A DFlash2 checkpoint for a target whose head is capped
  // (dflash_config.final_logit_softcapping) names where its selector applies
  // the cap (dflash_config.selector_softcap_mode): to a candidate's own logit
  // before the path correction is added, or to the corrected score.
  bool softcap_after_correction = false;
  int64_t layer_window(int l) const {
    return local_layer.empty() || local_layer[static_cast<size_t>(l)] != 0 ? sliding_window : INT64_MAX;
  }
  bool markov_head() const {
    return backbone == Backbone::MiniMaxM3 || backbone == Backbone::DSparkQwen3 || backbone == Backbone::LingMLA;
  }
  bool block_window() const { return backbone == Backbone::Inkling2; }
  // The block's rows read one another causally: a row sees the rows before
  // it and itself. A DFlash2 block is bidirectional.
  bool block_causal = false;
  // A draft pack whose matrices are EXL3 (the pack's config names each
  // class's bit width; 0 everywhere: a bf16 checkpoint). `head`: the pack
  // brings its own output head over draft_vocab_size rows of the target's
  // vocabulary, and the Markov successor matrix for the same rows.
  struct Exl3Bits {
    int qkv = 0, o = 0, gate = 0, up = 0, down = 0, fc = 0, head = 0;
  };
  Exl3Bits exl3;
  bool exl3_pack() const { return exl3.qkv != 0; }
  // The rows of the draft's own head (0: the draft proposes through the
  // target's head over the target's vocabulary).
  int draft_vocab_size = 0;
  bool own_head() const { return draft_vocab_size > 0; }
  // A draft pack's output rows and successor codebook share one slice.
  // Keep each 128-row output rotation on one rank.
  std::pair<int, int> head_slice(int rank, int world) const {
    int64_t begin = 0, count = 0;
    exl3_block_split(own_head() ? draft_vocab_size : vocab_size, world, rank, begin, count);
    return {static_cast<int>(begin), static_cast<int>(count)};
  }

  static DFlash2Config from_json_file(const std::string& path);
  static DFlash2Config parse(const minijson::Value& root);

  int drafts() const { return block_size - 1; }
  int query_rows() const { return block_size - (sample_from_anchor ? 1 : 0); }
  int proposal_row_offset() const { return sample_from_anchor ? 0 : 1; }
  int kv_row() const { return num_key_value_heads * head_dim; }
  int q_row() const { return num_attention_heads * head_dim; }
  // The tensor-parallel slices (2026-10-04): the attention heads, the kv
  // heads and the MLP rows split across `world` ranks (each must divide);
  // the convs, norms, fc taps and the selector stay replicated, and the
  // o / down projections' partial outputs fold at the boundary.
  bool tp_divisible(int world) const {
    return world >= 1 && num_attention_heads % world == 0 && num_key_value_heads % world == 0 &&
           intermediate_size % world == 0;
  }
  int local_heads(int world) const { return num_attention_heads / world; }
  int local_kv_heads(int world) const { return num_key_value_heads / world; }
  int local_q_row(int world) const { return local_heads(world) * head_dim; }
  int local_kv_row(int world) const { return local_kv_heads(world) * head_dim; }
  int local_intermediate(int world) const { return intermediate_size / world; }
  // A rank's slice in a world that need not divide the heads or the MLP
  // rows (a world of six, say): key/value heads go out whole with
  // their query heads, the remainder on the lowest ranks; the MLP rows in
  // whole 128-blocks, the remainder on the highest ranks. Equal shares,
  // the local_* figures above, whenever the world divides them.
  struct TpSlice {
    int kv_begin = 0, kv_heads = 0, head_begin = 0, heads = 0, inter_begin = 0, inter = 0;
  };
  bool tp_splittable(int world) const {
    if (tp_divisible(world)) return true;
    return world >= 1 && num_key_value_heads > 0 &&
           num_attention_heads % num_key_value_heads == 0 && world <= num_key_value_heads &&
           intermediate_size % 128 == 0 && intermediate_size / 128 >= world;
  }
  TpSlice tp_slice(int rank, int world) const {
    TpSlice s;
    if (tp_divisible(world)) {
      s.kv_heads = local_kv_heads(world);
      s.kv_begin = rank * s.kv_heads;
      s.heads = local_heads(world);
      s.head_begin = rank * s.heads;
      s.inter = local_intermediate(world);
      s.inter_begin = rank * s.inter;
      return s;
    }
    const int per_kv = num_attention_heads / num_key_value_heads;
    const int kv_base = num_key_value_heads / world, kv_rem = num_key_value_heads % world;
    s.kv_heads = kv_base + (rank < kv_rem ? 1 : 0);
    s.kv_begin = rank * kv_base + (rank < kv_rem ? rank : kv_rem);
    s.heads = s.kv_heads * per_kv;
    s.head_begin = s.kv_begin * per_kv;
    const int blocks = intermediate_size / 128, base = blocks / world, rem = blocks % world;
    const int first_heavy = world - rem;
    s.inter_begin = (rank * base + (rank > first_heavy ? rank - first_heavy : 0)) * 128;
    s.inter = (base + (rank >= first_heavy ? 1 : 0)) * 128;
    return s;
  }
  // The widest slice of any rank, a field at a time (a plan's bound).
  TpSlice tp_slice_widest(int world) const {
    TpSlice w;
    for (int r = 0; r < world; ++r) {
      const TpSlice s = tp_slice(r, world);
      w.kv_heads = s.kv_heads > w.kv_heads ? s.kv_heads : w.kv_heads;
      w.heads = s.heads > w.heads ? s.heads : w.heads;
      w.inter = s.inter > w.inter ? s.inter : w.inter;
    }
    return w;
  }
  int conv_groups() const { return hidden_size / conv_group_size; }
  // fc's input width: the taps' outputs concatenated.
  int fc_in() const { return static_cast<int>(target_layer_ids.size()) * hidden_size; }

  // Cross-checks the draft/target pair (silent-acceptance-failure hazards:
  // §7 step 2 — widths, vocab and the tap indices). Throws with a message
  // naming the field.
  void validate_against(const DFlash2TargetShape& target) const;
};

// The checkpoint's first `architectures` entry ("" without the field): the
// drafter's own name decides v1 (DFlashDraftModel) vs v2
// (DFlash2DraftModel) — never a guess from the target's family.
std::string drafter_architecture(const std::string& dir);

// One draft layer's device weights (BF16, arena-resident; at world > 1 the
// q|k|v rows, o columns, gate/up rows and down columns are this rank's
// slices — QW, KW and I below are the local widths).
struct DFlash2LayerWeights {
  const uint16_t* input_norm = nullptr;   // [H]
  const uint16_t* post_norm = nullptr;    // [H]
  const uint16_t* qkv = nullptr;          // [QW + 2*KW, H] q|k|v rows stacked (null under fp8)
  const uint16_t* kv_rows = nullptr;      // [2*KW, H] the k|v rows: a view into qkv, or their own bf16 slot under fp8 (the context features' GEMM reads bf16)
  const uint16_t* o = nullptr;            // [H, QW]
  const uint16_t* gate = nullptr;         // [I, H]
  const uint16_t* up = nullptr;           // [I, H]
  const uint16_t* down = nullptr;         // [H, I]
  const uint16_t* q_norm = nullptr;       // [head_dim]
  const uint16_t* k_norm = nullptr;       // [head_dim]
  const uint16_t* attn_conv_base = nullptr;   // [2 sides][taps][H]
  const uint16_t* attn_conv_kp = nullptr;     // [2*taps*groups, H]
  const uint16_t* mlp_conv_base = nullptr;    // [2 sides][taps][H]
  const uint16_t* mlp_conv_kp = nullptr;      // [2*taps*groups, H]
  // engine.dflash_weights fp8 (2026-10-05): the five block matrices as
  // block-128 E4M3 payloads with fp32 scales (kernels/mma_gemv's decode
  // form); no bf16 copy of the five is kept — only the k|v rows (kv_rows),
  // which the feature path's GEMM reads.
  // Null without the recipe. Lossy for the PROPOSALS only (the target's
  // verify is exact whatever the drafter proposes).
  const uint8_t* qkv_fp8 = nullptr;   const float* qkv_scales = nullptr;
  const uint8_t* o_fp8 = nullptr;     const float* o_scales = nullptr;
  const uint8_t* gate_fp8 = nullptr;  const float* gate_scales = nullptr;
  const uint8_t* up_fp8 = nullptr;    const float* up_scales = nullptr;
  const uint8_t* down_fp8 = nullptr;  const float* down_scales = nullptr;
  // Native MiniMax MXFP8 uses one E8M0 byte per row and 32 columns.
  const uint8_t *qkv_e8m0 = nullptr, *o_e8m0 = nullptr, *gate_e8m0 = nullptr, *up_e8m0 = nullptr,
                *down_e8m0 = nullptr;
  // An EXL3 draft pack: the five matrices as the rank's slices (the q | k | v
  // rows of one matrix, as the fp8 form stacks them). Set, the bf16 and fp8
  // pointers above are null, and the context's keys and values come from the
  // same matrix's k | v rows (x_kv).
  Exl3Matrix x_qkv, x_o, x_gate, x_up, x_down;
  bool exl3() const { return x_qkv.tiles != nullptr; }
  // The k | v rows of x_qkv behind its q_rows query rows: a view.
  Exl3Matrix x_kv(int q_rows) const {
    Exl3Matrix m = x_qkv;
    m.tiles += static_cast<size_t>(q_rows / kExl3Tile) * x_qkv.n_tile_bytes();
    m.svh += q_rows;
    m.rows = x_qkv.rows - q_rows;
    return m;
  }
  // Inkling 2: the context features take their own norm, K/V projection
  // ([2*KW, H], the key rows first) and key norm.
  const uint16_t* dflare_norm = nullptr;  // [H]
  const uint16_t* kv_ctx = nullptr;       // [2*KW, H]
  const uint16_t* k_norm_ctx = nullptr;   // [head_dim]
};

// Inkling 2's own pieces around the shared layers: the feature mix, the
// learned mask row and the recurrent head with the target's head folded
// through its output projection (models/inkling2/draft.hpp builds them).
struct DFlash2Inkling2Weights {
  const float* fuse_alpha = nullptr;       // F32 [(layers + 1), taps]: a mix per draft layer, then the head's
  const uint16_t* mask_embed = nullptr;    // [H]
  const uint16_t* embed_norm = nullptr;    // [H], the target's (not owned)
  const uint16_t* feature_norm = nullptr;  // [H], the head's norm of its context feature
  const uint16_t* markov_w1 = nullptr;     // [padded vocab, rank]
  const uint16_t* rnn_w = nullptr;         // [3 rank, 2 rank + 2 H]
  const float* rnn_bias = nullptr;         // F32 [3 rank]
  const uint16_t* fold_w = nullptr;        // [served vocab rows, rank]
  const uint16_t* fold_b = nullptr;        // [served vocab rows]
};

struct DFlash2Weights {
  std::vector<DFlash2LayerWeights> layers;
  const uint16_t* fc = nullptr;        // nTaps slices [H, H] (the [H, nTaps*H] split)
  // The same slices as e4m3 codes with block-128 scales (a loader that
  // converts the projection too): fc_fp8 [nTaps][H, H], fc_scales
  // [nTaps][H / 128, H / 128]. When set, fc is null.
  const uint8_t* fc_fp8 = nullptr;
  const float* fc_scales = nullptr;
  // The projection's output rows a rank of a world keeps: fc_rows of them
  // from fc_row0 (0: all H rows). The slices are then [nTaps][fc_rows, H].
  int fc_rows = 0;
  int fc_row0 = 0;
  const uint16_t* hidden_norm = nullptr;  // [H]
  const uint16_t* norm = nullptr;      // [H]
  const uint16_t* pred_codebook = nullptr;  // [vocab, rank]
  const uint16_t* succ_codebook = nullptr;  // [vocab, rank]
  // A loader that keeps only the rows of this rank's served vocabulary: the
  // first row succ_codebook holds (the Markov step reads no other rows).
  int64_t succ_row0 = 0;
  const uint16_t* hidden_projection = nullptr;  // [rank, H]
  const float* confidence_weight = nullptr;     // [hidden + selector_rank]
  const float* confidence_bias = nullptr;       // [1]
  DFlash2Inkling2Weights ink;
  // An EXL3 draft pack's projection, a slice a tap ([fc_rows, H] each: the
  // tap's columns of the one matrix), and a pack's own output head: this
  // rank's rows [head_row0, + head.rows) of it, with d2t [draft rows] the
  // target id of each head row (whole on every rank).
  struct Exl3 {
    std::vector<Exl3Matrix> fc;
    Exl3Matrix head;
    int64_t head_row0 = 0;
    const int32_t* d2t = nullptr;
    // Ergo's rank-256 Markov successors in head-row order, packed
    // [head.rows/32,128,32] BF16 pairs in place of succ_codebook.
    const uint32_t* succ_pairs = nullptr;
  };
  Exl3 x;
  void* arena = nullptr;
  size_t bytes = 0;
  void* fp8_arena = nullptr;  // the fp8 payloads + scales (engine.dflash_weights fp8)
  size_t fp8_bytes = 0;
  ~DFlash2Weights();
  DFlash2Weights() = default;
  DFlash2Weights(const DFlash2Weights&) = delete;
  DFlash2Weights& operator=(const DFlash2Weights&) = delete;
  DFlash2Weights(DFlash2Weights&& o) noexcept
      : layers(std::move(o.layers)),
        fc(o.fc),
        fc_fp8(o.fc_fp8),
        fc_scales(o.fc_scales),
        fc_rows(o.fc_rows),
        fc_row0(o.fc_row0),
        hidden_norm(o.hidden_norm),
        norm(o.norm),
        pred_codebook(o.pred_codebook),
        succ_codebook(o.succ_codebook),
        succ_row0(o.succ_row0),
        hidden_projection(o.hidden_projection),
        confidence_weight(o.confidence_weight),
        confidence_bias(o.confidence_bias),
        ink(o.ink),
        x(std::move(o.x)),
        arena(o.arena),
        bytes(o.bytes),
        fp8_arena(o.fp8_arena),
        fp8_bytes(o.fp8_bytes) {
    o.arena = nullptr;
    o.bytes = 0;
    o.fp8_arena = nullptr;
    o.fp8_bytes = 0;
  }
  DFlash2Weights& operator=(DFlash2Weights&& o) noexcept {
    if (this != &o) {
      cudaFree(arena);
      cudaFree(fp8_arena);
      layers = std::move(o.layers);
      fc = o.fc;
      fc_fp8 = o.fc_fp8;
      fc_scales = o.fc_scales;
      fc_rows = o.fc_rows;
      fc_row0 = o.fc_row0;
      hidden_norm = o.hidden_norm;
      norm = o.norm;
      pred_codebook = o.pred_codebook;
      succ_codebook = o.succ_codebook;
      succ_row0 = o.succ_row0;
      hidden_projection = o.hidden_projection;
      confidence_weight = o.confidence_weight;
      confidence_bias = o.confidence_bias;
      ink = o.ink;
      x = std::move(o.x);
      arena = o.arena;
      bytes = o.bytes;
      fp8_arena = o.fp8_arena;
      fp8_bytes = o.fp8_bytes;
      o.arena = nullptr;
      o.bytes = 0;
      o.fp8_arena = nullptr;
      o.fp8_bytes = 0;
    }
    return *this;
  }
};

// Reads the checkpoint's safetensors shards (BF16, full-vocab), validates
// every name/shape against cfg and leaves the device-resident set — rank
// `rank` of `world`'s slices of the sharded matrices (cfg.tp_divisible).
// The caller's stream orders the uploads.
DFlash2Weights load_dflash2_weights(const DFlash2Config& cfg, const std::string& dir,
                                    cudaStream_t stream, int rank = 0, int world = 1, bool fp8 = false);
// The arena size load_dflash2_weights allocates (the memory plan's line).
size_t dflash2_weights_bytes(const DFlash2Config& cfg, int world = 1, bool fp8 = false);

}  // namespace dgpp
