#pragma once

#include <vector>

#include "engine/boundary_reducer.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {
struct DecodeOverlap;
struct DraftEvidence;

// A packed TP4 correction quarter for three slots. The input is [batch, 3, 3072].
// Step zero prepares all hidden rows and the bonus embedding. Later steps use
// only the previous winner, the saved FP32 accumulators and the same weights.
struct DFlyCorrection {
  Bf12Matrix gate, up;
  const B *embed, *hnorm, *enorm;
  float eps;
  B *hidden_rows, *token_rows;  // [3, batch, 3072] and [batch, 3072]
  float* carry;                 // [2 future slots, batch, 2 matrices, 768]

  // Call in order on one stream. False leaves unsupported shapes untouched.
  bool run(const B* hidden, const int64_t* anchors, const int64_t* bonus, const int32_t* winners,
           int batch, int step, B* activation, cudaStream_t stream) const;
};

// Non-owning views into the target pool. The prior groups and hidden
// vectors are paged alongside the target latents and follow its rollback.
struct DFlyContext {
  const int32_t* tables;
  int total_blocks;
  const int32_t* mrope;
  const B* hidden;
  std::vector<const uint8_t*> caches;
  std::vector<const int32_t*> groups;
};

// The target owns globals, including the shared embedding and LM head.
// DFly has no persistent KV state and may never overwrite the target.
class DFly {
 public:
  static size_t workspace_bytes(const Hy41TextConfig& cfg, int world, int max_batch);
  DFly(const Hy41TextConfig& cfg, int rank, int world, int max_batch, const Weights& globals,
       const DFlyContext& context);
  // The input arrays are device rows [batch]. anchors[i] is the next
  // position after the accepted target prefix. A negative anchor pads
  // the batch. Proposals follow batch order [batch, dfly_depth].
  // The scheduler reads confidence by physical request slot, including
  // after a single eager draft. Pass the base of [max_batch, dfly_depth]
  // and a distinct valid request index per row (including padding).
  void run(int batch, const int32_t* req_ids, const int64_t* anchors, const int64_t* bonus_ids,
           int32_t* proposals, float* confidence, BoundaryReducer* boundary, bool capture,
           CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes, cudaStream_t stream,
           DecodeOverlap* overlap = nullptr, float* shard_gaps = nullptr,
           DraftEvidence* evidence = nullptr);

 private:
  Hy41TextConfig cfg_;
  int rank_, world_, max_batch_;
  const Weights& globals_;
  DFlyContext context_;
  std::vector<Weights> layers_;
  Weights columns_;
  DeviceStorage scratch_;
};
}  // namespace dgpp::hy41
