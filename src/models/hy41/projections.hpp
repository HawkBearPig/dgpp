#pragma once

#include "engine/boundary_reducer.hpp"
#include "kernels/l2_prefetch.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {
struct BoundaryRead;
// Borrow the decode graph's side stream while the gate has no consumers.
// All four owners produce complete dots. Only the BF16 results travel.
struct AttentionGather {
  BoundaryReducer& bus;
  B* message;
  int rank;
  cudaStream_t side;
  cudaEvent_t ready, done;
  WeightPrefetcher* reads = nullptr;
  BoundaryRead* query = nullptr;
  BoundaryRead* key_value = nullptr;

  bool begin(const Weights& layer, const B* x, int rows, int gate_width, B* q, B* kv, B* keys,
             B* scores, B* gate, cudaStream_t stream, size_t kv_b_bytes = 0) const;
  void join(cudaStream_t stream) const;
};

// Graph-only TP4 MoE projections. The two branches share a gather on
// either side of the routed experts. Each dot still reads every input.
struct Projections {
  Bf12Matrix latent_down, gate, up, latent_up, down;
  int rank, rows;
  cudaStream_t stream;

  Projections(const Weights& layer, int rank, int rows, cudaStream_t stream);
  bool supported(const B* input) const;
  bool prefetch_input(WeightPrefetcher& reads) const;

  void input(const B* x, B* g, B* u, B* message) const;
  void unpack_input(const B* message, B* latent, B* shared, unsigned* ready = nullptr) const;
  // For a single captured DFly request the owner can expand both
  // immutable weights while the latent reduction is still in flight.
  void output(const B* latent, const B* shared, B* tmp, B* message,
              bool predecode = false) const;
  void unpack_output(const B* message, B* y) const;
  void gather(BoundaryReducer& bus, B* message, bool preload = false) const;
};

struct TokenPages;
// Graph-only TP4 Engram. Return false before launching if unsupported.
bool split_engram(const Hy41TextConfig& cfg, const Weights& w, TokenPages pages, const B* input,
                  float* products, B* residual, B* message, BoundaryReducer& bus, int rows,
                  int rank, cudaStream_t stream);
}  // namespace dgpp::hy41
