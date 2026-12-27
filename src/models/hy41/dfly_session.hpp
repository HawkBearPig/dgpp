#pragma once

#include "models/hy41/dfly.hpp"

namespace dgpp::hy41 {
class Pool;

void save_hidden(const B* hidden, B* pages, const int32_t* req_ids, const int64_t* positions,
                 const int32_t* tables, int blocks, int rows, int width, cudaStream_t stream);

// The graph reads device verdicts. It writes the next verification feed
// and a pinned copy of the proposals for the host session driver.
struct DFlySession {
  static size_t device_bytes(const Hy41TextConfig& cfg, int world, int slots);
  static size_t pinned_bytes(const Hy41TextConfig& cfg, int slots);

  DFlySession(const Hy41TextConfig& cfg, int rank, int world, int slots, const Weights& globals,
              const Pool& pool);
  DFly draft;
  DeviceStorage storage;
  int64_t *anchors, *bonuses;
  int32_t *order, *requests, *proposals;
  float* confidence;
  struct FreeHost {
    void operator()(int32_t* ptr) const { cudaFreeHost(ptr); }
  };
  std::unique_ptr<int32_t, FreeHost> mirror;
  float* shard_gaps;  // Pinned with mirror, indexed by physical request.
  DraftEvidence* evidence = nullptr;
};
}  // namespace dgpp::hy41
