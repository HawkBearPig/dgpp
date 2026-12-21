#pragma once
// Amazon Ergo on the shared session core (docs/ergo_plan.md §4). The layer
// walk is the release's ErgoDecoderLayer (transformers 5.25,
// models/ergo/modeling_ergo.py) on an fp32 residual stream:
//
//   h = embed(tokens)                                              fp32
//   per layer:
//     x = bf16(attention_norm(h))
//     a = wo(attention(wqkv(x)))                                   bf16 branch
//     h = gate_a(post_attention_norm(a), h)
//     x = bf16(ffn_norm(h))
//     f = down(relu(up(x))^2)                                      the dense layers
//       | bf16(sum_j w_j norm_j(expert_j(x))) + norm_s(shared(x))  the MoE layers
//     h = gate_f(post_ffn_norm(f), h)
//   logits = head(bf16(norm(h)))                                   fp32
//
// One row walk (run_rows) serves every entry point: the cold diagnostic
// forward, a session's prefill chunks, the eager decode rows and the
// captured decode graphs. The engine/session_model.hpp core owns
// everything around it. No draft block yet (engine.mtp is refused).
//
// State per request slot: its blocks of the paged K/V pool for the FULL
// layers (models/kv_pool.hpp at 128 / 128, 64-token blocks) and its
// rings of the window caches for the SLIDING layers
// (models/window_cache.hpp). The prefix snapshot is the pool's block
// list plus the sliding layers' windows.
//
// TP: `tp_world` > 1 loads this rank's slices (models/ergo/loader.hpp) and
// folds three kinds of partial through `boundary`, the canonical rank-order
// sum of bf16 rows:
//   the attention output [T, hidden], wo's input columns being sliced;
//   the MLP output [T, hidden] on a dense layer, or on a MoE layer EVERY
//   ROUTE'S ROW [T x (top_k + 1), hidden], the down projections' input
//   columns being sliced: an expert's output norm needs its whole row, so
//   the rows cross before the norm and each rank then runs the same combine;
//   the embedding's rows [T, 3 x hidden] of a vocabulary-sharded table as
//   three bf16 terms (kernels/ergo.hpp), exact.
// The router, the norms, the gates and the expert norm scales are
// replicated; every rank's residual is bitwise the others'.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "engine/boundary_reducer.hpp"
#include "engine/decode_outputs.hpp"
#include "engine/memory_plan.hpp"
#include "engine/session_model.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/spec_step.hpp"
#include "kernels/l2_prefetch.hpp"
#include "kernels/latent_format.hpp"
#include "models/dflash2/drafter.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/layers.hpp"
#include "models/ergo/loader.hpp"
#include "models/window_cache.hpp"
#include "models/kv_pool.hpp"

namespace dgpp {

class ErgoModel : public SessionModel<ErgoModel> {
 public:
  // Several cold prompts as the spans of one walk: the attention rows
  // carry their own request ids and positions; every span within max_tokens.
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  using Base = SessionModel<ErgoModel>;
  static constexpr bool kPrefillChunkGrid = false;
  using Outputs = Base::Outputs;
  using SessionSnapshotMeta = Base::SessionSnapshotMeta;
  using SnapshotRequest = Base::SnapshotRequest;
  using RowRun = Base::RowRun;

  // max_tokens bounds a walk's rows (a prefill chunk, the diagnostic
  // forward); max_cache_tokens the paged pool's capacity in tokens (rounded
  // up to a block), shared by every slot. max_requests: the session slots.
  // decode_rows: the fixed decode batch's row ceiling (0: kDecodeRows).
  // mtp must be false: the family's draft is a checkpoint of its own.
  // draft_dir: Amazon's DSpark draft (models/ergo/dspark.hpp), empty for
  // plain decode. kv_format: the full layers' key/value rows, bf16 or the
  // fp8 row form (engine.kv_dtype). The sliding layers' rings and the
  // draft's planes hold bf16 rows. draft_fp8: the draft's matrices as fp8,
  // converted at load (engine.dflash_weights fp8).
  ErgoModel(const ErgoConfig& cfg, const std::string& checkpoint_dir, int max_tokens, int64_t max_cache_tokens,
            ErgoResidency residency = ErgoResidency::Streaming, BoundaryReducer* boundary = nullptr, int tp_rank = 0,
            int tp_world = 1, int max_requests = 1, bool mtp = false, int decode_rows = 0,
            bool serving_logits = false, const std::string& draft_dir = "",
            LatentFormat kv_format = LatentFormat::kBf16, bool draft_fp8 = false);
  ~ErgoModel();
  ErgoModel(const ErgoModel&) = delete;
  ErgoModel& operator=(const ErgoModel&) = delete;

  // Every byte the constructor (and its layer objects) will allocate for a
  // shape, from the same formulas before anything is allocated.
  using MemoryPlan = dgpp::MemoryPlan;
  static MemoryPlan plan_memory(const ErgoConfig& cfg, int max_tokens, int64_t max_cache_tokens, int tp_rank = 0,
                                int tp_world = 1, ErgoResidency residency = ErgoResidency::Streaming,
                                int max_requests = 1, bool mtp = false, int decode_rows = 0,
                                bool serving_logits = false, const std::string& draft_dir = "",
                                LatentFormat kv_format = LatentFormat::kBf16, bool draft_fp8 = false);

  // The cold diagnostic forward: one request on slot 0 (which must be
  // closed), fresh state, every row's logits; the slot is closed after.
  // capture_layers: every layer's residual output [T, hidden] fp32 in
  // captured_states(), the state after its attention branch in
  // captured_mid_states(), and the routes of every MoE layer in the outputs.
  Outputs forward(const std::vector<int64_t>& token_ids, bool capture_layers = false);
  const std::vector<std::vector<float>>& captured_states() const { return captured_states_; }
  // The same forward's states between a layer's two branches, and the
  // embedded rows the walk started from.
  const std::vector<std::vector<float>>& captured_mid_states() const { return captured_mid_states_; }
  const std::vector<float>& captured_embedding() const { return captured_embedding_; }

  static constexpr int decode_rows_cap() { return ErgoMoeLayer::kGroupTokens; }
  // The most prompt tokens one forward takes (engine.prefill_chunk_tokens).
  // Every chunk streams the routed experts it touches once, and from about a
  // thousand tokens a chunk touches all of them: a longer chunk shares that
  // pass over the weights among more tokens. Its rows cost activation memory
  // (about 0.75 GiB a rank for each 1,024). Set before a model is built or
  // planned, and the same on every rank.
  static int prefill_chunk_tokens() { return prefill_chunk_tokens_; }
  static void set_prefill_chunk_tokens(int tokens);
  static bool expert_parallel() { return ErgoLoaderFamily::expert_parallel(); }
  static void set_expert_parallel(bool on) { ErgoLoaderFamily::set_expert_parallel(on); }
  static constexpr int default_prefill_chunk_tokens() { return kPrefillChunkTokens; }
  static constexpr int max_prefill_chunk_tokens() { return 8 * kPrefillChunkTokens; }
  static constexpr int kv_block_tokens_static() { return kBlockTokens; }
  // The prefix snapshot's bytes for a shape that is not built yet.
  static size_t session_snapshot_bytes(const ErgoConfig& cfg, int tp_world, bool mtp);
  // One cache block's bytes across every pool plane (the NVMe cold tier's
  // record) for a shape that is not built yet.
  static size_t kv_block_bytes_static(const ErgoConfig& cfg, int tp_rank, int tp_world,
                                      const std::string& draft_dir = "",
                                      LatentFormat kv_format = LatentFormat::kBf16);
  using Base::session_snapshot_bytes;

  const ErgoConfig& config() const { return cfg_; }
  bool has_packed_head() const { return packed_head_.packed != nullptr; }
  const KvPool& kv_pool() const { return pool_; }
  LatentFormat kv_format() const { return pool_.shape().format; }
  int64_t kv_blocks_in_use() const { return pool_.blocks_in_use(); }
  void set_graph_batch_min_live(int live) { multi_request_graphs_only_ = live >= 2; }
  // Route traces on the eager walks' rows (off by default: a copy per MoE
  // layer per walk). The diagnostic forward's captures carry them always.
  void set_route_traces(bool on) { trace_routes_ = on; }
  // The window inside the attention layer (the output projection read
  // ahead beside the attention kernels), on by default.
  void set_layer_windows(bool on);
  // Offline sweeps change policies only between drained captures.
  void set_exl3_policy(Exl3MoePolicy policy);
  void set_prefetch_windows(PrefetchRate attention, PrefetchRate ffn, PrefetchRate layer, size_t boundary_bytes) {
    attention_rate_ = attention;
    ffn_rate_ = ffn;
    layer_rate_ = layer;
    prefetch_window_bytes_ = boundary_bytes;
  }

  // ---- the session core's hooks (engine/session_model.hpp) --------------------
  Outputs run_rows(const RowRun& run);
  void reset_slot_state(int req);
  SpecSegments spec_segments(int, int = 0) const { return SpecSegments{}; }
  // An expert-only rank has a block table and a zero stamp, but no K/V
  // payload or local state to persist.
  bool cache_metadata_only() const { return ep_only_; }
  size_t snapshot_state_bytes() const { return snapshot_bytes_; }
  size_t draft_state_bytes() const { return 0; }
  void write_state_snapshot(int req, uint8_t* dst, int spec_row);
  void write_draft_snapshot(int, uint8_t*, bool, int64_t) {}
  void read_state_snapshot(int req, const uint8_t* src);
  void read_draft_snapshot(int, const uint8_t*) {}
  bool has_pool() const { return true; }
  KvPool& pool() { return pool_; }
  const KvPool& pool() const { return pool_; }
  void graph_prepare();
  [[noreturn]] void mtp_run_rows(int, const int64_t*, int64_t, int, bool, bool, int, int, int = 0) {
    refuse_mtp("the Ergo draft runs through the block-draft interface");
  }
  void snapshot_draft_state(int) {}
  void restore_draft_state(int) {}
  // Every row's request and position come from the device tables, and a
  // commit only advances the request's position (no rollback segment).
  static constexpr bool kRaggedVerify = true;
  // Spend optional verification rows on the slower requests of a burst.
  static constexpr bool balance_verify(int depth) { return depth > 1; }
  // Four-rank DSpark uses a single-request cost curve across batch sizes.
  static constexpr bool guard_verify_bursts(int world, int depth) { return world == 4 && depth == 7; }
  // A snapshot may stand behind the live position: the state at a
  // position is the pool's rows before it (the full layers' and the draft
  // planes') and the window - 1 ring positions before it, none of which a
  // later row rewrites, and a ring keeps the window and a whole walk's rows
  // (window_cache.hpp), more than a step can run past a position.
  static constexpr bool kSnapshotBehind = true;
  static constexpr bool kDraftChain = true;
  static constexpr bool kBatchedDraftChain = true;
  const uint16_t* draft_hidden_rows() const { return nullptr; }
  void snapshot_chain_state(int) {}
  void restore_chain_state(int) {}

  // ---- the block draft (models/dflash2/drafter.hpp) ---------------------------
  const DFlash2Drafter& dspark_drafter() const { return df_; }
  DFlash2Drafter& dspark_drafter() { return df_; }
  bool dflash2_enabled() const { return df_.on(); }
  int dflash_depth() const { return 0; }
  int dflash2_drafts() const { return df_.on() ? df_.drafts() : 0; }
  int block_draft_rows() const { return df_.on() ? df_.query_rows() : 0; }
  int dflash2_batch_slots() const { return df_.batch_slots(); }
  bool dflash_graph_verify_available() const { return df_.on() && max_decode_rows() >= df_.drafts() + 1; }
  bool dflash2_draft(int req, int64_t bonus, std::vector<int32_t>* drafts) { return df_.draft(req, bonus, drafts); }
  void dflash2_draft_batch(const std::vector<int>& reqs, const std::vector<int64_t>& bonuses,
                           std::vector<std::vector<int32_t>>* drafts) {
    df_.draft_batch(reqs, bonuses, drafts);
  }
  void session_graph_capture_block_draft(int req, const PickVerdict* v) {
    df_.capture_block_draft(req, v, df_capture_ctx());
  }
  void session_graph_capture_block_draft_batch(const PickVerdict* v, int requests) {
    df_.capture_block_draft_batch(v, requests, df_capture_ctx());
  }
  const int32_t* block_drafts_host(int req) const { return df_.drafts_host(req); }
  int block_candidates() const { return df_.cfg().selector_top_k; }
  const int32_t* block_candidates_host(int req) const { return df_.candidates_host(req); }
  void dflash2_arm_proposals(const SampleSpec* specs, DraftProposal* proposals, DraftProposal* host, int stride) {
    df_.arm_proposals(specs, proposals, host, stride);
  }
  bool dflash2_proposals_armed() const { return df_.proposals_armed(); }
  const float* dflash2_confidence() const { return df_.confidence(); }
  int64_t dflash2_context_reach() const { return df_.context_reach(); }

 private:
  static constexpr int kBlockTokens = 64;
  static constexpr int kPrefillChunkTokens = 1024;
  inline static int prefill_chunk_tokens_ = kPrefillChunkTokens;
  // A stack with no sliding layer keeps a stamp so the prefix arena's
  // slots stay addressable (it refuses a zero-byte model).
  static constexpr size_t kSnapshotStamp = 16;

  struct WalkRows {
    const RowRun* run = nullptr;
    const int32_t* req_ids = nullptr;
    const int64_t* pos = nullptr;
    bool decode = false;
    bool capture = false;
    bool owned_routes = false;
  };
  void build_layer_objects();
  void enqueue_layer(const ErgoLayerResident& r, int T, const WalkRows& rows);
  void gather_embedding(const int64_t* tokens, int T, bool capture, bool decode);
  KvCache cache_view(int layer) const;
  const MoeExpertView* views_of(const ErgoLayerResident& r, bool capture);
  uint16_t* stage(uint16_t* fallback, int rows, int width, bool capture);
  void fold(uint16_t* buf, int rows, int width, bool capture);
  // A prefill-size MoE layer's fold with less on the wire: a reduce-scatter
  // gives each rank the whole sums of the tokens it owns, the rank combines
  // those into y_, and the fold of y_ (zeros for the tokens of the other
  // ranks) gives every rank every token's row. False: the reducer or the
  // shape has no such form and nothing was done.
  bool fold_routes_owned(const ErgoMoeResident& w, uint16_t* routes, int T, bool capture, const int64_t* positions);
  // The activation exchange (ErgoPlacement::down_by_rows): a MoE layer's
  // three gathers of per-rank units (kernels/ergo.hpp). A gather's units
  // stand as `world` contiguous runs of T, or, where the reducer's gather
  // deals them (a prefill chunk on the bulk machine), at the places a map
  // names: unit(r, t) = map[r * max_tokens + t].
  struct GatherMap {
    int32_t* d = nullptr;   // device [world][max_tokens]
    int32_t* h = nullptr;   // pinned
    int cap = 0;            // the buffer's units
    int built_for = -1;     // the T the table was last built for
    int built_units = 0;
    int units = 0;          // the units of the gather in hand
    bool dealt = false;     // the table applies to the gather in hand
  };
  // Lays out a gather of T tokens' units: the device table, or null for
  // the contiguous runs.
  const int32_t* gather_layout(GatherMap& map, size_t unit_elems, int T, bool capture);
  void gather(uint16_t* buf, const GatherMap& map, size_t unit_elems, int T, bool capture);
  bool gather_sparse_activations(const int32_t* act_units, int tokens);
  void enqueue_moe_exchange(const ErgoLayerResident& r, int T, const WalkRows& rows);
  static int gather_slack_units(size_t unit_elems);
  // The units a dealt gather's buffer holds so that every one of W ranks
  // can own M of them.
  static size_t gather_units_cap(size_t W, size_t M, size_t unit_elems);
  // The draft's side of a walk. A tapped layer's output, rounded to bf16,
  // goes through its slice of the draft's projection into the drafter's
  // accumulator. draft_embed writes a block's input rows.
  void accumulate_draft_tap(int completed_layer, int rows, bool capture);
  void draft_embed(const int64_t* tokens, uint16_t* out, int rows, bool capture);
  DFlash2CaptureCtx df_capture_ctx() const;
  DFlash2Drafter df_;
  int draft_planes_ = 0;  // the draft's K/V planes, behind the full layers' in the pool
  // The draft's own product workspace. A bf16 or fp8 draft's products split
  // their inner range into it. An EXL3 draft pack's products use it as their
  // streaming workspace, which takes no other writer: with a pack no other
  // product of the draft runs, and the target's EXL3 sites keep their own.
  static constexpr size_t kDraftWorkspaceBytes = size_t{64} << 20;
  char* draft_ws_ = nullptr;
  // The L2 weight prefetcher: a decode walk's windows beside its folds, each
  // reading the weights the chain takes next while the fold holds it
  // (bit-identical on or off; engine.l2_prefetch).
  WeightPrefetcher prefetch_;
  PrefetchRate attention_rate_, ffn_rate_, layer_rate_;
  size_t prefetch_window_bytes_ = 0;
  void prefetch_matrix(const Exl3Matrix& m);
  void prefetch_ffn_side(const ErgoLayerResident& r);
  void prefetch_attention_side(int layer);
  void fill_layer_windows(const ErgoLayerResident& r, ErgoAttnWindows& w);
  bool layer_windows_ = true;
  size_t l2_bytes_ = 0;  // the device's L2 cache: what the windows inside a layer share
  static KvWindowShape window_shape(const ErgoConfig& cfg, int local_kv_heads, int max_requests, int64_t context,
                                      int max_tokens);
  static size_t gemm_ws_bytes(const ErgoConfig& cfg, const ErgoLocalGeometry& geo);

  ErgoConfig cfg_;
  ErgoLayerStream loader_;
  ErgoGlobalsResident globals_;
  Bf12Companions head_storage_;
  Bf12Matrix packed_head_;
  ErgoGemmWorkspace gw_;
  int tp_world_ = 1;
  bool ep_only_ = false;
  int n_split_ = ErgoAttentionLayer::default_decode_splits();
  size_t snapshot_bytes_ = kSnapshotStamp;

  std::unique_ptr<ErgoAttentionLayer> attn_;
  std::unique_ptr<ErgoDenseMlp> dense_;
  std::unique_ptr<ErgoMoeLayer> moe_;

  KvPool pool_;         // the full layers' paged K/V
  KvWindowCache window_;  // the sliding layers' rings

  // Activations [M rows].
  float* resid_ = nullptr;      // [M, H] fp32: the residual stream
  uint16_t* x_ = nullptr;       // [M, H] the normed branch input
  uint16_t* y_ = nullptr;       // [M, H] a branch output (a fold's fallback)
  uint16_t* routes_ = nullptr;  // [M x (top_k + 1), H] TP route rows / EP local routed scratch
  uint16_t* ep_buf_ = nullptr;  // [2 x M, H] EP fold buffer ([y_routed | shared_partial])
  uint16_t* terms_ = nullptr;   // [M, 3 H] the sharded embedding's terms (world > 1)
  float* rope_ = nullptr;       // [M, 128] the walk's rotary table
  float* d_inv_freq_ = nullptr; // [64]
  // The tokens this rank owns after a reduce-scatter of T tokens' routes
  // (fold_routes_owned): the list as last built, and the T it was built for.
  int32_t* d_owned_ = nullptr;  // [M]
  int32_t* h_owned_ = nullptr;  // pinned [M]
  int owned_for_ = -1;
  int owned_count_ = 0;
  // The activation exchange's buffers: routes_ then holds this rank's
  // columns of the route rows, [M x (top_k + 1), hidden / world].
  uint16_t* act_wire_ = nullptr;  // the activation pieces' units
  uint16_t* squares_ = nullptr;   // [world x M] units of the route rows' sums of squares
  uint16_t* out_wire_ = nullptr;  // the combined columns' units (act_wire_ when they fit it)
  // What the pieces' buffer also holds: out_wire_ and terms_ when they fit.
  struct ExchangeWire {
    size_t act_elems = 0, out_elems = 0;
    bool out_shares = false, terms_share = false;
  };
  static ExchangeWire exchange_wire(size_t M, size_t W, size_t H, size_t act_unit, size_t cols);
  GatherMap act_map_, out_map_, squares_map_, packet_map_;

  // The MoE layers' expert-view tables: one per MoE layer on a resident
  // stack (written once), one rewritten per layer on a streaming one.
  MoeExpertView* d_views_ = nullptr;
  MoeExpertView* h_views_ = nullptr;  // pinned
  std::vector<uint8_t> views_ready_;

  std::vector<std::vector<float>> captured_states_;
  std::vector<std::vector<float>> captured_mid_states_;
  std::vector<float> captured_embedding_;
  bool capturing_states_ = false;
  bool trace_routes_ = false;
  bool multi_request_graphs_only_ = false;
  void capture_state(std::vector<std::vector<float>>& into, int T);
  int32_t* h_route_ids_ = nullptr;    // pinned [moe layers][M][top_k] (the diagnostic forward)
  float* h_route_weights_ = nullptr;
};

}  // namespace dgpp
