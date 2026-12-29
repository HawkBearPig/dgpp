#pragma once

#include <memory>

#include "common/image_input.hpp"
#include "engine/memory_plan.hpp"
#include "engine/paged_blocks.hpp"
#include "engine/session_model.hpp"
#include "models/dflash2/drafter.hpp"
#include "models/ling/loader.hpp"

namespace dgpp::ling {

class Pool : public PagedBlockTable {
 public:
  ~Pool() { cudaFree(data_); }
  void allocate(int slots, int64_t tokens, const Config& cfg);
  uint16_t* latent(int layer) const;
  uint16_t* index(int layer) const;
  int4* coordinates() const;
  uint16_t* draft_latent(int layer) const;
  std::vector<CachePlane> planes() const;
  void copy_block_contents(int32_t src, int32_t dst, cudaStream_t stream);

 private:
  uint16_t* data_ = nullptr;
  int sparse_ = 0;
  bool draft_ = false;
};

class Model : public SessionModel<Model> {
 public:
  using Base = SessionModel<Model>;
  struct PrefillCursor : Base::PrefillCursor {
    const std::vector<ImageInput>* images = nullptr;
  };
  bool supports_images() const;
  bool supports_video() const { return supports_images(); }
  ImageTokens image_tokens() const;
  Outputs session_prefill_images(int req, const std::vector<int64_t>& ids,
                                 const std::vector<ImageInput>& images,
                                 const std::vector<int64_t>& boundaries = {},
                                 SnapshotRequest* snap = nullptr);
  Outputs session_prefill_resume_images(int req, const std::vector<int64_t>& ids,
                                        const std::vector<ImageInput>& images,
                                        const std::vector<int64_t>& boundaries,
                                        SnapshotRequest* snap);
  PrefillCursor session_prefill_begin(int req, const std::vector<int64_t>& ids, int64_t reserve,
                                      int64_t chunk, const std::vector<int64_t>& boundaries = {},
                                      SnapshotRequest* snap = nullptr, int64_t attach = 0,
                                      const std::vector<ImageInput>* images = nullptr);
  bool session_prefill_advance(PrefillCursor& cursor, int64_t chunk = 0);
  void validate_mixed_prefill_cursor(const PrefillCursor& cursor) const {
    if (cursor.images && !cursor.images->empty())
      throw std::invalid_argument("Ling: images require a single prefill walk");
  }
  static constexpr bool kPrefillChunkGrid = false;
  static constexpr bool kDraftChain = false;
  static constexpr bool kBatchedDraftChain = true;
  static constexpr bool kRaggedVerify = true;
  // At most 32 target rows stay on both the packed decode projections
  // and the one-warp dense-context test. A full feed still fits 48 rows.
  int preferred_verify_rows() const { return 32; }
  static constexpr int prefill_chunk_tokens() { return 2048; }
  static size_t state_bytes(const Config& c);
  static size_t block_bytes(const Config& c);
  static MemoryPlan plan_memory(const Config& c, int rows, int64_t tokens, int slots, int decode,
                                bool serving = true);
  Model(const std::string& checkpoint, const Config& cfg, int rank, BoundaryReducer* reducer,
        int rows, int64_t tokens, int slots, int decode, bool serving = true);
  ~Model();
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  Outputs forward(const std::vector<int64_t>& ids);
  Outputs run_rows(const RowRun& run);
  void reset_slot_state(int req);
  SpecSegments spec_segments(int req, int row = 0) const;
  size_t snapshot_state_bytes() const { return state_bytes(cfg_); }
  void write_state_snapshot(int req, uint8_t* dst, int row);
  void read_state_snapshot(int req, const uint8_t* src);
  bool has_pool() const { return true; }
  Pool& pool() { return pool_; }
  const Pool& pool() const { return pool_; }
  void graph_prepare();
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

  size_t draft_state_bytes() const { return 0; }
  void write_draft_snapshot(int, uint8_t*, bool, int64_t) {}
  void read_draft_snapshot(int, const uint8_t*) {}
  const uint16_t* draft_hidden_rows() const { return nullptr; }
  void snapshot_draft_state(int) {}
  void restore_draft_state(int) {}
  void snapshot_chain_state(int) {}
  void restore_chain_state(int) {}
  void mtp_run_rows(int, const int64_t*, int64_t, int, bool, bool, int, int, int = 0) {
    throw std::logic_error("Ling: no bundled MTP layer");
  }

 private:
  const Config cfg_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Pool pool_;
  DFlash2Drafter df_;
  DFlash2CaptureCtx df_capture_ctx() const {
    return {step_tokens_, decode_rows_, graph_feed_rows_, graph_batch_requests_, graph_rows_per_request_,
            graph_batch_map_source_, graph_device_positions_, graph_device_tokens_};
  }
};
}  // namespace dgpp::ling
