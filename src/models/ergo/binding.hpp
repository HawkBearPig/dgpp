#pragma once
// Expected-tensor table for Amazon Ergo in the EXL3 trellis pack (layout
// ergoq-1, docs/ergo_plan.md §2): every tensor the pack must contain, its
// name, dtype and exact shape, derived from the parsed config. The table
// drives the offline validator, the resident loader and the test fixture.
//
// Naming is the pack's, which keeps Amazon's checkpoint keys: layers under
// `layers.L.`, the globals `tok_embeddings.weight`, `norm.weight` and
// `output`. A quantized matrix X of input width K and output width N is
// the EXL3 quadruple (models/exl3_matrix.hpp)
//   X.trellis I16 [K/16, N/16, 16 * bits]   X.suh F16 [K]
//   X.svh     F16 [N]                        X.mul1 I32 []
// under the checkpoint key without its `.weight` suffix, the routed experts
// one quadruple per expert as `feed_forward.up_proj.E` and
// `feed_forward.down_proj.E`. Every other tensor is the release's own:
// the norms, the gates, the head norms, the router bias, the expert norm
// scales and the embedding F32, the router kernel BF16 [hidden, experts].
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/dtypes.hpp"
#include "models/ergo/config.hpp"

namespace dgpp {

enum class ErgoWeightClass : int {
  Embed,         // tok_embeddings.weight
  LmHead,        // output (EXL3)
  FinalNorm,     // norm.weight
  LayerNorm,     // attention_norm, post_attention_norm, ffn_norm, post_ffn_norm
  ResidualGate,  // post_attention_residual.scale, post_ffn_residual.scale
  HeadNorm,      // attention.q_norm, attention.k_norm
  Attention,     // attention.wqkv, attention.wo (EXL3)
  DenseMlp,      // feed_forward.up, feed_forward.down (EXL3)
  Router,        // feed_forward.gate_kernel, feed_forward.router_bias
  ExpertNorm,    // feed_forward.expert_output_norm.scale, shared_expert_output_norm.scale
  SharedExpert,  // feed_forward.shared_up_proj, shared_down_proj (EXL3)
  RoutedExpert,  // feed_forward.up_proj.E, down_proj.E (EXL3)
};

enum class ErgoTensorRole : uint8_t {
  Plain,
  Exl3Trellis,
  Exl3Suh,
  Exl3Svh,
  Exl3Marker,
};

struct ErgoExpectedTensor {
  std::string name;
  DType dtype{};
  std::vector<int64_t> shape;
  ErgoWeightClass cls = ErgoWeightClass::Attention;
  int layer = -1;   // layer index; -1 for globals
  int expert = -1;  // routed-expert id, -1 otherwise
  ErgoTensorRole role = ErgoTensorRole::Plain;

  size_t numel() const {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    return n;
  }
  size_t nbytes() const { return numel() * dtype_size(dtype); }
  bool unused() const { return false; }
};

std::string ergo_layer_prefix(int layer);

std::vector<ErgoExpectedTensor> ergo_expected_tensors(const ErgoConfig& cfg);
std::vector<ErgoExpectedTensor> ergo_expected_layer_tensors(const ErgoConfig& cfg, int layer);
std::vector<ErgoExpectedTensor> ergo_expected_global_tensors(const ErgoConfig& cfg);

struct ErgoTensorDesc {
  DType dtype{};
  std::vector<int64_t> shape;
};

struct ErgoBindReport {
  size_t expected = 0;
  size_t matched = 0;
  size_t missing = 0;
  size_t dtype_mismatch = 0;
  size_t shape_mismatch = 0;
  size_t unexpected = 0;
  size_t exl3_matrices = 0;
  std::vector<std::string> errors;
  bool ok() const { return missing == 0 && dtype_mismatch == 0 && shape_mismatch == 0 && unexpected == 0; }
};

ErgoBindReport ergo_validate_binding(const ErgoConfig& cfg,
                                     const std::unordered_map<std::string, ErgoTensorDesc>& present,
                                     size_t max_errors = 32);

// Number of tensor-parallel (KV / attention / dense / shared / vocab) ranks in
// a world. Equals `world` in TP mode or whenever `world` divides every TP
// dimension; in expert-parallel mode at a non-dividing world (e.g. 4+1 EP=5),
// returns the largest `tw < world` whose TP slices are whole 128-blocks (4 for
// Ergo at world 5), with ranks `tw .. world-1` serving routed experts only.
int ergo_tp_world(const ErgoConfig& cfg, int world, bool expert_parallel = false);

// Tensor-parallel / hybrid expert-parallel geometry acceptance
// (docs/ergo_plan.md §3): throws std::invalid_argument naming the dimension
// that does not divide.
void ergo_tp_validate_geometry(const ErgoConfig& cfg, int rank, int world, bool expert_parallel = false);

}  // namespace dgpp
