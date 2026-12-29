#pragma once
// The full GLM-5.3 (GlmMoeDsaForCausalLM) on the shared session core
// (2026-09-12, docs/glm53_plan.md G5). The layer walk follows transformers'
// GlmMoeDsaDecoderLayer:
//
//   h = embed(x)
//   per layer: h += attn(input_norm(h))   (MLA with the decoupled interleaved
//                                          RoPE, the DSA indexer on the "full"
//                                          layers, the last full layer's
//                                          selection on the "shared" ones)
//              h += mlp(post_norm(h))     (the BF16 dense MLP on the first
//                                          layers, the sigmoid-routed MoE with
//                                          its packed-int experts after)
//   logits = lm_head(final_norm(h))
//
// One row walk (run_rows) serves every entry point — the cold diagnostic
// forward, a session's prefill chunks, the eager decode rows and the
// captured decode graphs — the engine/session_model.hpp core owns
// everything around it (positions, feeds, chunking, snapshots, the graph
// era, the draft block's plumbing).
//
// Attention state per request slot: its row of the DSA pool's block table
// (models/dsa_state.hpp: the latent rows with their rope keys on every
// layer, the fp8 index cache on the 21 indexed layers, 128-token blocks).
// Per-token selection (index_kpool 1) leaves no tail-ring state that any
// later row reads, so — as for GLM-4.7 — a rejected verify row leaves
// stale cache rows past the position that nothing reads: the speculative
// commit table is empty and the prefix snapshot is the block list plus the
// draft's hidden row.
//
// The shared selection (plan D4): the walk enqueues a "full" layer with
// its indexer view and each following "shared" layer with a view that
// carries no indexer tensors; DsaLayer then reuses the topk/counts its
// last indexed enqueue left in the (one, shared) scratch, and checks the
// call shape matches. Nothing else touches that scratch between the two.
//
// TP: `tp_world` > 1 loads this rank's slices (64/W heads, every expert's
// intermediate slice, the dense MLP's slice, the lm-head vocab slice) and
// folds the attention and MLP block outputs per layer through `boundary`.
// The indexer, the fused q_a/kv_a projection, the router and the norms
// are replicated; every rank's residual is bitwise the others'.
//
// The MTP draft block (plan §1.4, D5): the draft layer resident beside the
// stack (its BF16 experts requantized to the packed format at load), one
// more pool layer (with its own indexer), the hidden window per slot; its
// input is eh_proj([enorm(embed(tok_{q+1})) | hnorm(h_q)]) with h_q the
// main stack's output hidden at q (POST final norm — vLLM's DeepSeek MTP
// convention; the alternative is one flag away and acceptance decides).
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "core/arena.hpp"
#include "engine/boundary_reducer.hpp"
#include "engine/decode_outputs.hpp"
#include "engine/memory_plan.hpp"
#include "engine/session_model.hpp"
#include "engine/verify_schedule.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/draft_head.hpp"
#include "models/dflash2/drafter.hpp"
#include "kernels/gemm.hpp"
#include "kernels/spec_step.hpp"
#include "kernels/l2_prefetch.hpp"
#include "kernels/glm_expert_prefetch.hpp"
#include "kernels/latent_format.hpp"
#include "models/dsa_geometry.hpp"
#include "kernels/glm_projection.hpp"
#include "models/dsa_layer.hpp"
#include "models/dsa_state.hpp"
#include "models/moe_layer.hpp"
#include "models/glm_dsa/config.hpp"
#include "models/glm_dsa/loader.hpp"

namespace dgpp {
namespace adapters {
class Runtime;
}

class GlmDsaModel : public SessionModel<GlmDsaModel> {
 public:
  // Several cold prompts as the spans of one walk (session_prefill_group,
  // 2026-09-14, the group prefill ported from DeepSeek): the DSA attention
  // runs per span (its selection state and cache are per request), the
  // dense, MoE and head sites over every row; every span within max_tokens.
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  using Base = SessionModel<GlmDsaModel>;
  static constexpr bool kPrefillChunkGrid = false;
  using Outputs = Base::Outputs;
  using SessionSnapshotMeta = Base::SessionSnapshotMeta;
  using SnapshotRequest = Base::SnapshotRequest;
  using RowRun = Base::RowRun;

  // max_tokens bounds a walk's rows (a prefill chunk, the diagnostic
  // forward); max_cache_tokens the pool's capacity in tokens (rounded up
  // to a block) — shared by every slot (max_context()). max_requests: the
  // session slots (at most 16: the decode batch's cap, plan D9 — the fused
  // select runs its rows in groups of eight). mtp: the draft block.
  // decode_rows: the fixed decode batch's row ceiling (at most 16, the
  // same bound; 0 = kDecodeRows). latent_format:
  // the latent cache's storage (bf16, fp8 or fp4; the rope key and the
  // index cache are unaffected).
  GlmDsaModel(const GlmDsaTextConfig& cfg, const std::string& checkpoint_dir, int max_tokens,
              int64_t max_cache_tokens, GlmDsaResidency residency = GlmDsaResidency::Streaming,
              BoundaryReducer* boundary = nullptr, int tp_rank = 0, int tp_world = 1,
              int max_requests = 1, bool mtp = false, int decode_rows = 0,
              LatentFormat latent_format = LatentFormat::kBf16, bool serving_logits = false);
  ~GlmDsaModel();

  static void set_dflash_options(bool verify_graph, bool draft_batch, int depth) {
    dflash_verify_graph_ = verify_graph;
    dflash_draft_batch_ = draft_batch;
    dflash_depth_ = depth;
  }
  static bool dflash_verify_graph() { return dflash_verify_graph_; }
  static bool dflash_draft_batch() { return dflash_draft_batch_; }
  static int dflash_depth() { return dflash_depth_; }
  bool dflash2_enabled() const { return dflash2_; }
  int dflash2_drafts() const { return dflash2_ ? df_.drafts() : 0; }
  int preferred_verify_rows() const { return cfg_.loop ? kGlmProjectionRows : max_decode_rows(); }
  int block_draft_rows() const { return dflash2_ ? df_.query_rows() : 0; }
  bool dflash2_draft(int req, int64_t bonus, std::vector<int32_t>* drafts);
  void dflash2_draft_batch(const std::vector<int>& reqs,
                           const std::vector<int64_t>& bonuses,
                           std::vector<std::vector<int32_t>>* drafts);
  // Fit on conditional draft matches for the GLM-5.4 EXL3 screened head.
  // Beyond the dense prefix, require the row-stable split index projections.
  // The limit includes the requested output and the last graph's lookahead.
  SoloVerifyCalibration solo_verify_calibration(const std::vector<int>& depths) const {
    if (!dflash2_ || !cfg_.xy_exl3 || !cfg_.dflash_fp8 || draft_head_.blocks() != 16 ||
        depths != std::vector<int>{1, 3, 5, 7})
      return {};
    const bool split_index = cfg_.split_qkv && cfg_.hidden_size == 6144 &&
                             cfg_.index_n_heads == 32 && cfg_.index_head_dim == 128;
    return {.context_limit = split_index ? 16384 : cfg_.index_topk, .slope = .85,
            .bias = -.30, .initial_row_price = .35, .alpha = .125};
  }
  int dflash2_batch_slots() const { return df_.batch_slots(); }
  bool dflash_graph_verify_available() const {
    return dflash2_ && max_decode_rows() >= block_draft_rows();
  }
  void session_graph_settle(int req, int accepted, int rows = 0);
  void session_graph_capture_block_draft(int req, const PickVerdict* verdict);
  void session_graph_capture_block_draft_batch(const PickVerdict* verdicts, int requests);
  const int32_t* block_drafts_host(int req) const { return df_.drafts_host(req); }
  int block_candidates() const { return df_.cfg().selector_top_k; }
  const int32_t* block_candidates_host(int req) const { return df_.candidates_host(req); }
  void dflash2_arm_proposals(const SampleSpec* specs, DraftProposal* proposals,
                             DraftProposal* proposals_host, int stride) {
    df_.arm_proposals(specs, proposals, proposals_host, stride);
  }
  bool dflash2_proposals_armed() const { return df_.proposals_armed(); }
  const float* dflash2_confidence() const { return df_.confidence(); }
  int64_t dflash2_context_reach() const { return df_.context_reach(); }
  GlmDsaModel(const GlmDsaModel&) = delete;
  GlmDsaModel& operator=(const GlmDsaModel&) = delete;

  // Every byte the constructor (and its layer objects) will allocate for
  // a shape, from the same formulas BEFORE anything is allocated.
  using MemoryPlan = dgpp::MemoryPlan;
  static MemoryPlan plan_memory(const GlmDsaTextConfig& cfg, int max_tokens,
                                int64_t max_cache_tokens, int tp_rank = 0, int tp_world = 1,
                                GlmDsaResidency residency = GlmDsaResidency::Streaming,
                                int max_requests = 1, bool mtp = false, int decode_rows = 0,
                                LatentFormat latent_format = LatentFormat::kBf16,
                                bool serving_logits = false);

  // The cold diagnostic forward: one request on slot 0 (which must be
  // closed), fresh state, every row's logits; the slot is closed after.
  // capture_layers: every layer's residual output [T, H] in layer_states.
  Outputs forward(const std::vector<int64_t>& token_ids, bool capture_layers = false);
  struct ProjectionCapture {
    std::string id;
    std::vector<uint16_t> input;  // this rank's input-column slice
    std::vector<float> output;    // shared: FP32 local partial; others: replicated widened BF16
  };
  struct ResearchOutputs {
    Outputs prediction;  // raw last-prompt-position logits only
    std::vector<ProjectionCapture> projections;
    std::vector<uint16_t> residuals;  // [layers + 1, hidden]: embedding, boundaries, final norm
  };
  // A separate compiled walk: no capture branches/allocations in normal
  // serving. The caller passes the explicit cluster research flag.
  ResearchOutputs research_forward(const std::vector<int64_t>& token_ids, bool enabled);
  // A bounded row slice of one immutable target, in this rank's input columns.
  // Decode the resident representation to FP32 without rounding through BF16.
  std::vector<float> research_projection_rows(const std::string& target_id, int row_begin,
                                              int row_count, bool enabled);
  void set_runtime_adapter(std::unique_ptr<adapters::Runtime> adapter, bool enabled);
  bool has_runtime_adapter() const { return runtime_adapter_ != nullptr; }
  // A test's capture of the session walks too (the Qwen families' form):
  // every session prefill / step keeps its layer rows and DSA selections
  // (a sync per layer — diagnostics only). Process-wide.
  static void set_session_capture_layers(bool on) { session_capture_layers_ = on; }
  inline static bool session_capture_layers_ = false;
  // The draft block over a prompt (the parity gate's surface): the cold
  // forward, then the draft rows q = 0 .. T-2 (token q+1, the hidden at q)
  // with the head on every row — logits [T-1, count], the draft's normed
  // final hidden [T-1, hidden].
  Outputs mtp_forward(const std::vector<int64_t>& token_ids);

  static constexpr int prefill_chunk_tokens() { return kPrefillChunkTokens; }
  static constexpr int kv_block_tokens_static() { return kBlockTokens; }
  // Keep one complete draft block per live slot even when the
  // verification graph consumes a shorter prefix of each block.
  static constexpr int decode_rows_cap() { return DsaLayer::kMaxDecodeRows; }
  // The same number for a shape that is not built yet (the memory plan).
  static size_t session_snapshot_bytes(const GlmDsaTextConfig& cfg, int tp_world, bool mtp);
  using Base::session_snapshot_bytes;
  // The DSA configuration the pool and the layer run (the geometry's
  // formulas for a shape).
  static DsaConfig dsa_config(const GlmDsaTextConfig& cfg, int tp_world, bool mtp, LatentFormat format);
  // One cache block's bytes across every pool plane (the NVMe cold tier's
  // record, issue #26) for a shape that is not built yet.
  static size_t kv_block_bytes_static(const GlmDsaTextConfig& cfg, int tp_world, bool mtp, LatentFormat format);

  const GlmDsaTextConfig& config() const { return cfg_; }
  const DsaStatePool& dsa_pool() const { return pool_; }
  const DsaConfig& dsa_cfg() const { return dsa_cfg_; }

  // ---- the session core's hooks (engine/session_model.hpp) --------------------
  Outputs run_rows(const RowRun& run);
  void reset_slot_state(int req);
  PrefillTail& prefill_tail(int req) { return prefill_tails_[static_cast<size_t>(req)]; }
  SpecSegments spec_segments(int req, int snapshot_row0 = 0) const;
  // The snapshot is the pool's blocks and the two counters: a request may
  // open on the first tokens of a deeper one.
  bool attaches_within_snapshot() const { return true; }
  size_t snapshot_state_bytes() const { return kSnapshotStamp; }
  size_t draft_state_bytes() const { return 0; }
  void write_state_snapshot(int req, uint8_t* dst, int spec_row);
  void write_draft_snapshot(int, uint8_t*, bool, int64_t) {}
  void read_state_snapshot(int, const uint8_t*) {}
  void read_draft_snapshot(int, const uint8_t*) {}
  bool has_pool() const { return true; }
  DsaStatePool& pool() { return pool_; }
  const DsaStatePool& pool() const { return pool_; }
  void graph_prepare();
  void mtp_run_rows(int req, const int64_t* tokens, int64_t first_pos, int T, bool decode_row,
                    bool capture, int head_rows, int batch_requests, int hidden_row = 0);
  void snapshot_draft_state(int) {}
  void restore_draft_state(int) {}
  // Depth >= 2: the chain rows take the block's output residual (pre
  // shared_head.norm) from mtp_r_; no state to snapshot around them.
  static constexpr bool kDraftChain = true;
  static constexpr bool kBatchedDraftChain = true;
  const uint16_t* draft_hidden_rows() const { return mtp_r_; }
  void snapshot_chain_state(int) {}
  void restore_chain_state(int) {}

 private:
  std::unique_ptr<adapters::Runtime> runtime_adapter_;
  static constexpr int kBlockTokens = 128;
  static constexpr int kPrefillChunkTokens = 2048;
  // No state families beside the pool's blocks: a 16-byte zero stamp keeps
  // the prefix arena's slots addressable (it refuses a zero-byte model).
  static constexpr size_t kSnapshotStamp = 16;
  static constexpr int kDsaDecodeSplit = 32;
  static constexpr size_t kDotBudget = 64ull << 20;

  void build_layer_objects(const GlmDsaLayerResident& r);
  DsaLayerWeights dsa_view(const GlmDsaAttnResident& a) const;
  // `hadamard32`: the layer's routed experts take the H32-rotated input
  // (the NF4I8 checkpoint's main layers; never the draft).
  static MoeWeights moe_view(const GlmDsaMoeResident& m, bool hadamard32, bool int8_activations = false);
  int moe_ordinal(int layer) const { return layer - cfg_.first_k_dense_replace; }
  int table_slots() const;
  int pool_layers() const { return cfg_.visits() + (mtp_ ? 1 : 0); }
  static std::vector<int> index_ordinals(const GlmDsaTextConfig& cfg, bool mtp);
  // The layer's two blocks over `resid` (the residual, updated in place):
  // the attention block and the MLP/MoE block with their folds.
  struct WalkRows {
    const RowRun* run = nullptr;
    int decode_spans = 0;
    const int32_t* req_ids = nullptr;
    const int64_t* pos = nullptr;
    const int32_t* spans = nullptr;
    int num_requests = 1;
    int req = 0;
    int64_t pos0 = 0;          // prefill: the chunk's first position
    bool decode = false;
    bool capture = false;
    int moe_table_slot = -1;   // >= 0: the capture's graph table
    MoeTraceStaging* trace = nullptr;
    // A group prefill (session_prefill_group, 2026-09-14): the walk's rows
    // are several requests' spans, span-major; the attention runs per span
    // (its selection state and cache are per request), everything else
    // over all rows. 0 spans: the one-request prefill above.
    const int32_t* span_reqs = nullptr;
    const int64_t* span_pos0 = nullptr;
    const int32_t* span_lens = nullptr;
    int num_spans = 0;
  };
  template <bool Research, bool Adapted = false>
  Outputs run_rows_impl(const RowRun& run, ResearchOutputs* research);
  template <bool Research, bool Adapted = false>
  void enqueue_layer(const GlmDsaLayerResident& r, int pool_layer, uint16_t* resid, int T,
                     const WalkRows& rows, ResearchOutputs* research = nullptr);
  // A layer's closing residual add (its folded FFN output) is deferred into
  // the next norm that reads the residual — the next layer's input norm,
  // the final norm or the draft head's — as one fused kernel
  // (glm_residual_add_rmsnorm_bf16, 2026-10-13). `pending_add_` holds the
  // folded rows until then; flush_pending_add applies it alone when a
  // reader needs the residual itself (a layer snapshot, the draft rows).
  void flush_pending_add(uint16_t* resid, int T);
  void enqueue_dense(const GlmDsaDenseMlpResident& d, const uint16_t* x, int T, uint16_t* out);
  uint16_t* stage(uint16_t* fallback, int T, int width, bool capture);
  void fold(uint16_t* buf, int T, int width, bool capture);
  uint16_t* adapter_rider(int layer, bool attention, uint16_t* buf, int T, int width, bool capture);
  void fold_adapted(int layer, bool attention, uint16_t* buf, int T, int width, bool capture, uint16_t* rider);

  // The vocab-sharded embedding (the loader's setting at world > 1):
  // each rank gathers the rows it holds and one fold sums them — bitwise
  // the replicated lookup. The draft's rows go through a scratch the
  // fused input kernel then reads by row (an iota index).
  bool embed_sharded_ = false;
  uint16_t* mtp_embed_rows_ = nullptr;  // [max_tokens, hidden]
  int64_t* d_iota_ = nullptr;           // 0..max_tokens-1
  void gather_embedding(const int64_t* tokens, uint16_t* dst, int T, bool capture);

  GlmDsaTextConfig cfg_;
  GlmDsaLayerStream loader_;
  CublasLtGemm gemm_;
  // The draft head's screen (kernels/draft_head.hpp): built from the served
  // head at construction under engine.draft_head; answers a decode draft's
  // head call with the masked row or declines (the exact head runs).
  DraftHead draft_head_;
  DFlash2Drafter df_;
  bool dflash2_ = false;
  inline static bool dflash_verify_graph_ = true, dflash_draft_batch_ = true;
  inline static int dflash_depth_ = 0;
  DFlash2CaptureCtx df_capture_ctx() const;
  void init_dflash();
  uint16_t* df_cache_ = nullptr;
  HeadMatrix draft_head_matrix() const;
  // The bf16 decode weights' 12-bit companions (kernels/bf12_companions.hpp),
  // their planned bytes, and the rows of the walk in flight (the prefetch
  // windows' view).
  static constexpr int kBf12ExpandSlots = 1;
  void pack_layer_companions(int layer, const GlmDsaLayerResident& r);
  void finish_companions();
  void prefetch_bf16(const uint16_t* w, size_t bytes);
  static size_t bf12_plan_bytes(const GlmDsaTextConfig& cfg, int tp_rank, int tp_world, GlmDsaHeadSharding head,
                                bool mtp);
  static size_t bf12_slot_bytes(const GlmDsaTextConfig& cfg, int tp_rank, int tp_world, GlmDsaHeadSharding head,
                                bool mtp);
  Bf12Companions bf12_;
  double bf12_s_ = 0.0;
  int walk_rows_ = 1;
  void* gemm_ws_ = nullptr;
  size_t gemm_ws_bytes_ = 0;
  GlmDsaGlobalsResident globals_;
  MoeConfig moe_cfg_;
  DsaConfig dsa_cfg_;
  std::vector<PrefillTail> prefill_tails_;
  LatentFormat latent_format_ = LatentFormat::kBf16;

  // Layer objects (built at first use, rebound per layer).
  std::unique_ptr<DsaLayer> dsa_;
  std::unique_ptr<MoeLayer> moe_;

  // The DSA pool (every layer's latent rows, the indexed layers' caches)
  // and the layer's shared scratch, both from one arena.
  Arena arena_;
  DsaStatePool pool_;
  void* dsa_scratch_ = nullptr;
  size_t dsa_scratch_bytes_ = 0;
  // The rotary table (bf16 [positions][2][rope/2]) the layer and the
  // oracle read; positions = the pool's token capacity.
  uint16_t* rope_table_ = nullptr;
  int64_t rope_positions_ = 0;

  // Activations [M rows] (the token rows, the head's outputs and the tail
  // mirrors are the core's).
  uint16_t* resid_ = nullptr;  // [M, H] the residual
  const uint16_t* pending_add_ = nullptr;  // [T, H] the folded FFN rows not yet added to the residual
  uint16_t* x_ = nullptr;      // [M, H] the normed block input
  uint16_t* y_ = nullptr;      // [M, H] the block output (the fold's fallback)
  // The BF16 dense MLP's scratch [M, I/W] (the first layers).
  void xy_logits(const uint16_t* x, float* y, int rows);
  uint16_t* xy_draft_table_ = nullptr;
  float* xy_head_rows_ = nullptr;
  size_t xy_ws_bytes_ = 0;
  uint16_t* rotated_workspace_ = nullptr;
  uint16_t* loop_start_ = nullptr;
  float* routed_out_ = nullptr;
  float* loop_beta_ = nullptr;
  int32_t* loop_lists_ = nullptr;
  int32_t* loop_tables_ = nullptr;
  uint16_t* dense_g_ = nullptr;
  uint16_t* dense_u_ = nullptr;
  uint16_t* dense_act_ = nullptr;
  // The prefill walk's route traces: one pinned staging slot per MoE layer
  // ([moe layers + draft][M][top_k]), materialized after the walk's final
  // sync.
  // Opt-in rank-zero, single-request DFlash2 diagnostic.
  float* h_verify_conf_ = nullptr;
  std::string verify_trace_path_;
  int32_t* h_route_ids_ = nullptr;
  float* h_route_weights_ = nullptr;

  // The L2 weight prefetcher (the boundary windows, bit-identical on or
  // off; engine.l2_prefetch false A/Bs).
  GlmExpertHints* loop_hints_ = nullptr;
  int expert_prefetch_count_ = 0;
  bool expert_prefetch_early_ = false;
  WeightPrefetcher prefetch_;
  size_t prefetch_window_bytes_ = 0;
  void prefetch_ffn_side(const GlmDsaLayerResident& r);
  void prefetch_attention_side(int layer, bool split, const int64_t* positions, bool reuse);
  void prefetch_head();
  void prefetch_packed(const PackedMatrix& m);

  // The draft block (mtp_): its fusion scratch and residual (the window,
  // the counters and the feeds are the core's).
  uint16_t* mtp_h_ = nullptr;   // [M, H] the gathered hidden rows (decode rows)
  uint16_t* mtp_in_ = nullptr;  // [M, 2H] [enorm(embed) | hnorm(h)]
  uint16_t* mtp_r_ = nullptr;   // [M, H] the draft's residual
};

}  // namespace dgpp
