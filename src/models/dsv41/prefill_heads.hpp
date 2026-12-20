#pragma once

#include <span>
#include <vector>

#include "engine/boundary_reducer.hpp"
#include "models/dsv41/csa2_layer.hpp"

namespace dgpp {

// TP4 Flash encoder attention. Each rank keeps its original local shard
// and three copies received during graph preparation. Decoder and draft
// weights never participate in the exchange.
class Dsv41PrefillHeads {
 public:
  static size_t bytes(const Csa2Config& cfg, int layers, int max_tokens);
  bool init(BoundaryReducer& reducer, int rank, int layers, std::span<uint8_t> storage);
  void gather(int layer, const Csa2LayerWeights& w, std::span<float> scratch, cudaStream_t stream);

  const Csa2PrefillHeads& at(int layer) const { return layers_.at(layer); }
  int32_t* indices() const { return indices_; }

 private:
  struct Run {
    int rank, stripe, offset, count;
  };
  std::vector<Run> runs_;
  std::vector<Csa2PrefillHeads> layers_;
  BoundaryReducer* reducer_ = nullptr;
  int rank_ = 0;
  uint8_t* cache_ = nullptr;
  int32_t* indices_ = nullptr;
};

}  // namespace dgpp
