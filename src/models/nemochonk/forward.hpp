#pragma once

#include <memory>

#include "engine/memory_plan.hpp"
#include "engine/paged_blocks.hpp"
#include "engine/session_model.hpp"
#include "kernels/nemochonk.hpp"

namespace dgpp::nemo {

class Pool : public PagedBlockTable {
 public:
  ~Pool() { cudaFree(data_); }
  void allocate(int slots, int64_t tokens, bool mtp);
  SparseCache view(int layer) const;
  std::vector<CachePlane> planes() const;
  void copy_block_contents(int32_t src, int32_t dst, cudaStream_t stream);

 private:
  int planes_ = 0;
  uint8_t* data_ = nullptr;
};

class Model : public SessionModel<Model> {
 public:
  static constexpr bool kPrefillChunkGrid = false;
  static constexpr bool kDraftChain = true;
  static constexpr bool kBatchedDraftChain = true;
  static constexpr int prefill_chunk_tokens() { return 2048; }
  static constexpr size_t block_bytes(bool mtp) { return size_t(block) * (sparse_layers + mtp) * cache_bytes; }
  static MemoryPlan plan_memory(int rows, int64_t tokens, int slots, int decode, bool mtp);
  Model(const std::string& checkpoint, int rank, BoundaryReducer* reducer, int rows,
        int64_t tokens, int slots, int decode, bool mtp);
  ~Model();
  int64_t prefill_group_span_limit() const { return max_tokens_; }
  Outputs run_rows(const RowRun& run);
  void reset_slot_state(int req);
  SpecSegments spec_segments(int req, int row = 0) const;
  size_t snapshot_state_bytes() const { return sizeof(State); }
  void write_state_snapshot(int req, uint8_t* dst, int row);
  void read_state_snapshot(int req, const uint8_t* src);
  bool has_pool() const { return true; }
  Pool& pool() { return pool_; }
  const Pool& pool() const { return pool_; }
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
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Pool pool_;
};
}  // namespace dgpp::nemo
