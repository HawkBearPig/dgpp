#pragma once

#include "engine/memory_plan.hpp"
#include "engine/session_model.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/draft_head.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/moe_w4a4.hpp"
#include "models/dflash2/drafter.hpp"
#include "models/glimmer/loader.hpp"
#include "models/glimmer/vision.hpp"
#include "models/kv_pool.hpp"

namespace dgpp {

class GlimmerModel : public SessionModel<GlimmerModel> {
 public:
  using Base = SessionModel<GlimmerModel>;
  using Base::session_snapshot_bytes;
  static constexpr bool kPrefillChunkGrid = false;
  static constexpr bool kRaggedVerify = true;
  static constexpr int decode_rows_cap() { return 64; }
  static constexpr int prefill_chunk_tokens() { return 4096; }
  static constexpr int kv_block_tokens_static() { return 64; }
  static constexpr size_t snapshot_stamp = 16;
  static size_t kv_block_bytes_static(const GlimmerConfig&, int world);
  static MemoryPlan plan_memory(const GlimmerConfig&, int rows, int64_t capacity, int rank,
                                int world, int slots, int decode_rows, bool serving);
  GlimmerModel(const GlimmerConfig&, const std::string& dir, int rows, int64_t capacity,
               BoundaryReducer* reducer = nullptr, int rank = 0, int world = 1, int slots = 1,
               int decode_rows = 0, bool serving = false);

  const GlimmerConfig& config() const { return cfg_; }
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  bool supports_images() const { return vision_ != nullptr; }
  bool supports_video() const { return supports_images(); }
  ImageTokens image_tokens() const { return {200080, 200092, 200081}; }
  uint64_t vision_digest() const { return vision_ ? vision_->digest() : 0; }
  struct PrefillCursor : Base::PrefillCursor {
    const std::vector<ImageInput>* images = nullptr;
  };
  Outputs session_prefill_images(int req, const std::vector<int64_t>& ids,
                                 const std::vector<ImageInput>& images);
  Outputs session_prefill_images(int req, const std::vector<int64_t>& ids,
                                 const std::vector<ImageInput>& images,
                                 const std::vector<int64_t>& boundaries, SnapshotRequest* snap);
  Outputs session_prefill_resume_images(int req, const std::vector<int64_t>& ids,
                                        const std::vector<ImageInput>& images,
                                        const std::vector<int64_t>& boundaries,
                                        SnapshotRequest* snap);
  PrefillCursor session_prefill_begin(int req, const std::vector<int64_t>& prompt,
                                      int64_t reserve_tokens, int64_t chunk_tokens,
                                      const std::vector<int64_t>& boundaries = {},
                                      SnapshotRequest* snap = nullptr, int64_t attach_position = 0,
                                      const std::vector<ImageInput>* images = nullptr);
  bool session_prefill_advance(PrefillCursor&, int64_t chunk_tokens = 0);
  std::vector<bool> session_prefill_advance_group(const std::vector<PrefillCursor*>& cursors,
                                                  const std::vector<int64_t>& budgets) {
    return Base::session_prefill_advance_group(cursors, budgets);
  }
  void validate_mixed_prefill_cursor(const PrefillCursor& cursor) const {
    if (cursor.images && !cursor.images->empty())
      throw std::invalid_argument("Glimmer: image spans require their own prefill walk");
  }
  Outputs forward(const std::vector<int64_t>& token_ids, bool capture_layers = false);
  Outputs run_rows(const RowRun&);
  bool has_pool() const { return true; }
  KvPool& pool() { return pool_; }
  const KvPool& pool() const { return pool_; }
  const KvPool& kv_pool() const { return pool_; }
  void reset_slot_state(int req) { pool_.release_request_blocks(req, stream_); }
  void graph_prepare() {}  // All weights and device descriptors are resident at construction.
  // Both stacks write only paged K/V. Rollback moves the cursor, and
  // later rows overwrite rejected entries before they become visible.
  SpecSegments spec_segments(int, int = 0) const { return {}; }
  bool attaches_within_snapshot() const { return true; }
  size_t snapshot_state_bytes() const { return snapshot_stamp; }
  size_t draft_state_bytes() const { return 0; }
  void write_state_snapshot(int, uint8_t* dst, int) {
    DGPP_CUDA_OK(cudaMemsetAsync(dst, 0, snapshot_stamp, stream_));
  }
  void read_state_snapshot(int, const uint8_t*) {}
  void write_draft_snapshot(int, uint8_t*, bool, int64_t) {}
  void read_draft_snapshot(int, const uint8_t*) {}
  [[noreturn]] void mtp_run_rows(int, const int64_t*, int64_t, int, bool, bool, int, int, int = 0) {
    throw std::logic_error(
        "GlimmerModel: the draft model is a block drafter, not a chained draft block");
  }
  void snapshot_draft_state(int) {}
  void restore_draft_state(int) {}
  // The widest pass of one request: its pending token and seven proposals.
  static constexpr int kRequestRows = 8;
  static constexpr bool kDraftChain = true;
  static constexpr bool kBatchedDraftChain = true;
  const uint16_t* draft_hidden_rows() const { return nullptr; }
  void snapshot_chain_state(int) {}
  void restore_chain_state(int) {}

  // ---- the block drafter's hooks (the engines find them by name) ----------------
  const DFlash2Drafter& drafter() const { return df_; }
  DFlash2Drafter& drafter() { return df_; }
  bool dflash2_enabled() const { return df_.on(); }
  int dflash_depth() const { return 0; }
  int dflash2_drafts() const { return df_.on() ? df_.drafts() : 0; }
  int block_draft_rows() const { return df_.on() ? df_.query_rows() : 0; }
  int dflash2_batch_slots() const { return df_.batch_slots(); }
  bool dflash_graph_verify_available() const {
    return df_.on() && max_decode_rows() >= df_.drafts() + 1;
  }
  bool dflash2_draft(int req, int64_t bonus, std::vector<int32_t>* drafts) {
    return df_.draft(req, bonus, drafts);
  }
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
  void dflash2_arm_proposals(const SampleSpec* specs, DraftProposal* proposals, DraftProposal* host,
                             int stride) {
    df_.arm_proposals(specs, proposals, host, stride);
  }
  bool dflash2_proposals_armed() const { return df_.proposals_armed(); }
  const float* dflash2_confidence() const { return df_.confidence(); }
  int64_t dflash2_context_reach() const { return df_.context_reach(); }
  float* dflash2_stop_floor() { return df_.on() ? df_.stop_floor() : nullptr; }

 private:
  static constexpr int splits = 16;
  struct Workspace {
    uint16_t *resid, *x, *y, *qkvg, *q, *attention, *gate, *up, *draft_head, *expanded;
    float *freq, *m, *l, *partials, *gs;
    uint8_t *codes, *scales;
    MoeExpertView* views;
    MoeSegment* segments;
    void* gemm;
    size_t layout(LayerBump&, const GlimmerConfig&, const GlimmerGeometry&, int rows,
                  int decode_rows);
  };
  // Descriptors point at the same packed data as the small-row kernels.
  struct MlpMaps {
    CUtensorMap gate, up, down;
  };
  std::vector<MlpMaps> mlp_maps_;
  CUtensorMap input_map_{}, intermediate_map_{};
  GlimmerConfig cfg_;
  GlimmerStream loader_;
  GlimmerGlobals globals_;
  std::vector<GlimmerLayer> layers_;
  KvPool pool_;
  LayerBump arena_;
  Workspace ws_{};
  Bf12Companions packed_;
  Bf12Matrix packed_embed_, packed_head_;
  DraftHead screen_;
  CublasLtGemm gemm_;
  DFlash2Drafter df_;
  class ImagePrefillScope;
  std::unique_ptr<GlimmerVision> vision_;
  std::vector<const std::vector<ImageInput>*> request_images_;
  void validate_images(const std::vector<int64_t>& ids, const std::vector<ImageInput>& images,
                       int64_t start = 0) const;
  void apply_image_embeddings(uint16_t*, const RowRun&);

  DFlash2CaptureCtx df_capture_ctx() const;
  void init_vocabulary();
  void embed(const int64_t* ids, uint16_t* out, int rows);
  void linear(GlimmerW4A16 w, const uint16_t* in, uint16_t* out, int rows);
  void init_drafter();
  uint16_t* stage(int rows, bool capture);
  void fold(uint16_t* buffer, int rows, bool capture);
  void attention(int layer, const RowInputs& in, int offset, int rows, bool decode, uint16_t* out);
  void mlp(int layer, int rows, uint16_t* out);
  void head(const uint16_t* hidden, float* out, int rows);
};
}  // namespace dgpp
