#pragma once

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>

#include "common/image_input.hpp"
#include "engine/memory_plan.hpp"
#include "engine/paged_blocks.hpp"
#include "engine/session_model.hpp"
#include "kernels/nemochonk.hpp"
#include "models/nemochonk/prefill.hpp"

namespace dgpp::nemo {

class Pool : public PagedBlockTable {
 public:
  ~Pool() { cudaFree(data_); }
  void allocate(int slots, int64_t tokens, bool mtp, const Config& cfg = flash);
  SparseCache view(int layer) const;
  std::vector<CachePlane> planes() const;
  void copy_block_contents(int32_t src, int32_t dst, cudaStream_t stream);

 private:
  int planes_ = 0;
  uint8_t* data_ = nullptr;
};

class Model : public SessionModel<Model> {
 public:
  using Base = SessionModel<Model>;
  struct PrefillCursor : Base::PrefillCursor {
    const std::vector<ImageInput>* images = nullptr;
  };
  bool supports_images() const { return true; }
  ImageTokens image_tokens() const { return {-1, 10, 13}; }
  Outputs session_prefill_images(int req, const std::vector<int64_t>& ids, const std::vector<ImageInput>& images,
                                 const std::vector<int64_t>& boundaries = {}, SnapshotRequest* snap = nullptr);
  Outputs session_prefill_resume_images(int req, const std::vector<int64_t>& ids, const std::vector<ImageInput>& images,
                                        const std::vector<int64_t>& boundaries, SnapshotRequest* snap);
  PrefillCursor session_prefill_begin(int req, const std::vector<int64_t>& ids, int64_t reserve,
                                      int64_t chunk, const std::vector<int64_t>& boundaries = {},
                                      SnapshotRequest* snap = nullptr, int64_t attach = 0,
                                      const std::vector<ImageInput>* images = nullptr);
  bool session_prefill_advance(PrefillCursor& cursor, int64_t chunk = 0);
  void enable_prefill_checkpoint(bool enabled) { prefill_checkpoint_ = enabled; }
  static bool can_checkpoint(const PrefillCursor& cursor, int64_t budget) {
    const int64_t cut = cursor.span_end(), rows = cut - cursor.next;
    return cursor.cut_index + 1 == cursor.cuts.size() && budget > 0 &&
           cursor.chunk_end(cursor.next, cursor.end, budget) == cursor.end &&
           rows >= 4096 && rows % 4096 == 0 && cut % 4096 == 0 && cursor.end - cut == 4096 &&
           (!cursor.images || cursor.images->empty());
  }
  void write_prefill_snapshot(int req, const SnapshotRequest& snap, int suffix, int last_prefix_row);
  void validate_mixed_prefill_cursor(const PrefillCursor& cursor) const {
    if (cursor.images && !cursor.images->empty())
      throw std::invalid_argument("NemoChonk: images require a single prefill walk");
  }
  static constexpr bool kPrefillChunkGrid = false;
  static constexpr bool kDraftChain = true;
  static constexpr bool kBatchedDraftChain = true;
  static constexpr bool kRaggedVerify = true;
  static constexpr bool kSampledLookup = true;
  // At most two nodes per target fold and one input gather per MoE.
  // When the hidden fold costs one node the MoE also gathers the output.
  // The target pick costs one. Each draft has three folds, two gathers
  // and a pick. Only the first fusion sees the full verification width.
  static constexpr int graph_node_bound(int rows, int depth) {
    constexpr int moe = std::count(pattern, pattern + layers, 'E');
    const bool wide = rows * hidden >= 32 * 5120;
    const int target = wide ? 2 * layers + moe : layers + 3 * moe;
    return target + 1 + 6 * depth + (wide && depth > 0);
  }
  static constexpr bool balance_verify(int depth) { return depth == 3; }
  static constexpr bool guard_verify_bursts(int world, int depth) { return world == 4 && depth == 3; }
  // A weak prefix makes another long chain less useful. Keep one extra
  // proposal so a stronger prefix can return to full depth on the next pass.
  static constexpr int next_chain_depth(int depth, int verified) {
    return depth == 3 && verified < 2 ? 2 : depth;
  }
  static constexpr int next_solo_depth(int depth, int verified) {
    return depth < 3 ? depth : std::clamp(verified + 1, 2, depth);
  }
  // The graph shape fixes the number of requests and verify rows.
  // Give a mixed pass one third proposal for each row beyond two per
  // request, plus half a batch of headroom to recover from weak steps.
  static constexpr int last_chain_requests(int depth, int requests, int total) {
    // At four or fewer requests the measured savings do not cover
    // the lost proposals. Keep those graphs at their original width.
    if (depth != 3 || requests <= 4 || total < 3 * requests) return requests;
    return std::min(requests, total - 3 * requests + (requests + 1) / 2);
  }
  // Charge for deeper sampled rows only after observing strong prefixes.
  // Inspect completed rounds only. Looking at the pending draw when
  // choosing a width would bias the rejection test.
  static constexpr int sampled_chain_limit(int available, const std::array<uint64_t, 8>& attempts,
                                           const std::array<uint64_t, 8>& accepts) {
    int width = std::min(3, available);
    while (width < available && attempts[width - 1] >= 8 &&
           accepts[width - 1] * 2 >= attempts[width - 1])
      ++width;
    return width;
  }
  // Each extra proposal needs another sparse draft index scan. Use
  // the measured long-context row cost for greedy scalar verification
  // on four ranks, leaving any higher configured price intact.
  static constexpr int64_t long_chain_position = 131072;
  static constexpr float greedy_row_ms(int64_t position, float configured) {
    return position >= long_chain_position ? std::max(configured, 6.5f) : configured;
  }
  // A graph that verifies three proposals normally produces four for
  // the following step. Use the three-output graph on weak prefixes.
  // Only completed steps of this slot can affect the choice. For a
  // sampled chain, speculate on growth just before its eighth trial
  // if even one more success could clear the verification threshold.
  static constexpr bool grow_solo_chain(bool sampled, uint64_t tried, uint64_t survived,
                                        int64_t greedy_position = 0) {
    if (sampled) return tried >= 7 && 2 * (survived + 1) >= tried + 1;
    // One lucky opening prefix can otherwise leave the slot generating
    // and checking expensive fourth through seventh drafts for many steps.
    if (greedy_position >= long_chain_position) return tried >= 8 && 5 * survived >= 3 * tried;
    return tried >= 1 && 2 * survived >= tried;
  }
  // Keep the three-draft verify grid and work budget in a batch. The
  // persistent feed still holds all drafts when a slot goes solo.
  static constexpr int batch_chain_limit(const Config& cfg, int depth) {
    return !cfg.nano && cfg.ranks == 4 ? std::min(depth, 3) : depth;
  }
  int batch_chain_limit(int depth) const { return batch_chain_limit(cfg_, depth); }
  static int prefill_chunk_tokens() { return chunk_tokens_; }
  static void set_prefill_chunk_tokens(int tokens) {
    if (tokens < 1024 || tokens > 16384 || tokens % 1024)
      throw std::invalid_argument("NemoChonk: prefill chunk must be a multiple of 1024 from 1024 to 16384");
    chunk_tokens_ = tokens;
  }
  static constexpr size_t block_bytes(bool mtp, const Config& cfg = flash) {
    return size_t(block) * (cfg.sparse_layers + mtp) * cache_bytes;
  }
  static MemoryPlan plan_memory(int rows, int64_t tokens, int slots, int decode, bool mtp,
                                const Config& cfg = flash, PrefillOptions options = {});
  Model(const std::string& checkpoint, int rank, BoundaryReducer* reducer, int rows,
        int64_t tokens, int slots, int decode, bool mtp, const Config& cfg = flash, PrefillOptions options = {});
  ~Model();
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  Outputs run_rows(const RowRun& run);
  void reset_slot_state(int req);
  SpecSegments spec_segments(int req, int row = 0) const;
  size_t snapshot_state_bytes() const { return cfg_.state_bytes(); }
  void write_state_snapshot(int req, uint8_t* dst, int row);
  void read_state_snapshot(int req, const uint8_t* src);
  bool has_pool() const { return true; }
  Pool& pool() { return pool_; }
  const Pool& pool() const { return pool_; }
  bool supports_prompt_endpoint() const { return mtp_ && !cfg_.nano && cfg_.ranks == 4; }
  // Changing the idle compute limit must not drop existing cache cuts.
  static int prefix_chunk_tokens() { return std::min(4096, chunk_tokens_); }
  Outputs resume_prompt_logits(int req);
  void graph_prepare();
  size_t draft_state_bytes() const { return 0; }
  void write_draft_snapshot(int, uint8_t*, bool, int64_t) {}
  void read_draft_snapshot(int, const uint8_t*) {}
  const B* draft_hidden_rows() const;
  void snapshot_draft_state(int) {}
  void restore_draft_state(int) {}
  void snapshot_chain_state(int) {}
  void restore_chain_state(int) {}
  void mtp_run_rows(int req, const int64_t* tokens, int64_t first_pos, int n, bool decode,
                    bool capture, int head_rows, int batch_requests, int hidden_row = 0);

 private:
  inline static int chunk_tokens_ = 2048;
  bool prefill_checkpoint_ = false;
  int checkpoint_rows_ = 0;
  const Config cfg_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void apply_images(B* dst, int64_t start, int n);
  Pool pool_;
};
}  // namespace dgpp::nemo
