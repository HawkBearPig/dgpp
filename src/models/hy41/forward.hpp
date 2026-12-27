#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/image_input.hpp"
#include "engine/memory_plan.hpp"
#include "engine/paged_blocks.hpp"
#include "engine/session_model.hpp"
#include "kernels/latent_format.hpp"
#include "models/hy41/loader.hpp"
#include "models/hy41/verify.hpp"

namespace dgpp {
namespace hy41 {
class Vision;
struct DFlySession;
class EngramGather;

class Pool : public PagedBlockTable {
 public:
  void allocate_planes(const Hy41TextConfig& cfg, int slots, int64_t tokens);
  uint8_t* layer(int index) const { return planes_.at(index).base; }
  int32_t* token_ids() const { return ids_; }
  int32_t* mrope() const { return mrope_; }
  B* hidden() const { return hidden_; }
  int32_t* groups(int layer) const { return groups_.empty() ? nullptr : groups_.at(layer); }
  const std::vector<CachePlane>& planes() const { return planes_; }
  void copy_block_contents(int32_t src, int32_t dst, cudaStream_t stream);

 private:
  std::vector<DeviceStorage> storage_;
  std::vector<CachePlane> planes_;
  B* hidden_ = nullptr;
  std::vector<int32_t*> groups_;
  int32_t *ids_ = nullptr, *mrope_ = nullptr;
};
struct DecodeOverlap;
}  // namespace hy41

class Hy41Model : public SessionModel<Hy41Model> {
 public:
  using Base = SessionModel<Hy41Model>;
  using Base::session_snapshot_bytes;
  struct PrefillCursor : Base::PrefillCursor {
    const std::vector<ImageInput>* images = nullptr;
  };
  bool supports_images() const { return cfg_.vision; }
  bool supports_video() const { return supports_images(); }
  ImageTokens image_tokens() const {
    return {cfg_.image_start_token_id, cfg_.image_token_id, cfg_.image_end_token_id};
  }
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
      throw std::invalid_argument("Hy4.1-flash images require an individual prefill walk");
  }
  static constexpr bool kPrefillChunkGrid = false;
  // The shared verifier uses these gates for multi-row block proposals
  // too. DFly supplies them in one pass via the block-draft interface.
  static constexpr bool kDraftChain = true;
  static constexpr bool kBatchedDraftChain = true;
  // Target rows carry independent request IDs and positions. DFly
  // always writes the full proposal block back to each slot's feed.
  static constexpr bool kRaggedVerify = true;
  using BatchVerifyPolicy = hy41::VerifyPolicy;
  static constexpr int decode_rows_cap() { return 32; }
  static constexpr int prefill_chunk_tokens() { return 2048; }
  static constexpr int kv_block_tokens_static() { return hy41::kBlock; }
  static size_t session_snapshot_bytes(const Hy41TextConfig&, int, bool) { return 16; }
  static size_t kv_block_bytes_static(const Hy41TextConfig& c, int rank, int world,
                                      LatentFormat format);
  static MemoryPlan plan_memory(const Hy41TextConfig& c, int max_tokens, int64_t cache_tokens,
                                int rank = 0, int world = 1,
                                Hy41Residency residency = Hy41Residency::Resident,
                                int max_requests = 1, bool mtp = false, int decode_rows = 0,
                                LatentFormat format = LatentFormat::kBf16,
                                bool serving_logits = false);

  Hy41Model(const Hy41TextConfig& c, const std::string& checkpoint, int max_tokens,
            int64_t cache_tokens, Hy41Residency residency = Hy41Residency::Resident,
            BoundaryReducer* boundary = nullptr, int rank = 0, int world = 1, int max_requests = 1,
            bool mtp = false, int decode_rows = 0, LatentFormat format = LatentFormat::kBf16,
            bool serving_logits = false);
  ~Hy41Model();

  const Hy41TextConfig& config() const { return cfg_; }
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  Outputs forward(const std::vector<int64_t>& token_ids, bool capture_layers = false);
  Outputs run_rows(const RowRun& run);
  void reset_slot_state(int req) { pool_.release_request_blocks(req, stream_); }
  bool has_pool() const { return true; }
  hy41::Pool& pool() { return pool_; }
  const hy41::Pool& pool() const { return pool_; }
  const hy41::Pool& kv_pool() const { return pool_; }
  LatentFormat kv_format() const { return cfg_.fp8_kv ? LatentFormat::kFp8 : LatentFormat::kBf16; }
  // The single-rank mapped path records exactly one CPU gather per
  // Engram layer. Resident worlds retain the kernels-only graph check.
  size_t session_graph_host_nodes() const {
    size_t count = 0;
    for (const auto& layer : weights_) count += bool(layer.mapped_engram);
    return count;
  }
  void graph_prepare() {}
  std::vector<cudaGraphNode_t>& graph_completion_nodes() { return completion_nodes_; }

  // There is no recurrent state outside the copy-on-write paged cache.
  // A nonempty stamp keeps prefix arena slots addressable.
  bool attaches_within_snapshot() const { return true; }
  size_t snapshot_state_bytes() const { return 16; }
  void write_state_snapshot(int, uint8_t* dst, int);
  void read_state_snapshot(int, const uint8_t*) {}
  SpecSegments spec_segments(int, int = 0) const { return {}; }
  size_t draft_state_bytes() const { return 0; }
  void write_draft_snapshot(int, uint8_t*, bool, int64_t) {}
  void read_draft_snapshot(int, const uint8_t*) {}
  void mtp_run_rows(int, const int64_t*, int64_t, int, bool, bool, int, int, int = 0) {
    refuse_mtp("Hy4.1 target: mtp_run_rows");
  }
  const uint16_t* draft_hidden_rows() const { return nullptr; }
  void snapshot_draft_state(int) {}
  void restore_draft_state(int) {}
  void snapshot_chain_state(int) {}
  void restore_chain_state(int) {}

  bool dflash2_enabled() const { return dfly_ != nullptr; }
  int dflash2_drafts() const { return cfg_.dfly_depth; }
  int block_draft_rows() const { return cfg_.dfly_depth; }
  int dflash_depth() const { return 0; }
  bool dflash_draft_batch() const { return dflash2_enabled(); }
  bool dflash2_draft(int req, int64_t bonus, std::vector<int32_t>* drafts);
  void dflash2_draft_batch(const std::vector<int>& reqs, const std::vector<int64_t>& bonuses,
                           std::vector<std::vector<int32_t>>* drafts);
  void session_graph_capture_block_draft(int req, const PickVerdict* verdict);
  void session_graph_capture_block_draft_batch(const PickVerdict* verdicts, int count);
  const int32_t* block_drafts_host(int req) const;
  const float* block_gaps_host(int req) const;
  const hy41::DraftEvidence* block_evidence_host(int req) const;
  const float* dflash2_confidence() const;

 private:
  const std::vector<ImageInput>* images_ = nullptr;
  void apply_images(const RowRun& run, const RowInputs& in);
  const Hy41TextConfig cfg_;
  hy41::Pool pool_;
  CublasLtGemm gemm_;
  std::vector<hy41::Weights> weights_;
  std::unique_ptr<hy41::EngramGather> mapped_engram_;
  std::unique_ptr<hy41::Vision> vision_;
  std::unique_ptr<hy41::DFlySession> dfly_;
  void capture_dfly(int first, const PickVerdict* verdicts, int count, int64_t* feeds);
  hy41::DeviceStorage scratch_;
  static constexpr size_t gemm_ws_bytes_ = 64u << 20;
  void* gemm_ws_ = nullptr;
  uint16_t* streams_ = nullptr;
  cudaEvent_t routed_ready_ = nullptr;
  std::unique_ptr<hy41::DecodeOverlap> overlap_;
  std::vector<cudaGraphNode_t> completion_nodes_;
};

}  // namespace dgpp
