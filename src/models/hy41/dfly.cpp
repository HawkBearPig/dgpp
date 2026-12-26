#include "models/hy41/dfly.hpp"

#include <stdexcept>
#include <string>

#include "common/bf16_residency.hpp"
#include "common/cuda_check.hpp"

namespace dgpp::hy41 {
DFly::DFly(const Hy41TextConfig& cfg, int rank, int world, int max_batch, const Weights& globals,
           const DFlyContext& context)
    : cfg_(cfg),
      rank_(rank),
      world_(world),
      max_batch_(max_batch),
      globals_(globals),
      context_(context) {
  if (rank < 0 || rank >= world || cfg.dfly_depth == 0 || cfg.dfly_layers.empty() ||
      !context.tables || context.total_blocks < 1 || !context.hidden ||
      context.caches.size() != cfg.dfly_layers.size() ||
      context.groups.size() != cfg.dfly_layers.size())
    throw std::invalid_argument("Hy4.1: missing DFly target context");
  // Only the name lookup is local to the draft. All projections, including
  // packed matrices, remain owned by the target's resident global layer.
  layers_.resize(cfg.dfly_layers.size());
  for (size_t i = 0; i < layers_.size(); ++i) {
    if (!context.caches[i] || (cfg.index_topk > 4 && !context.groups[i]))
      throw std::invalid_argument("Hy4.1: missing DFly target cache or index groups");
    const auto prefix = "model.dfly_layers." + std::to_string(i) + ".";
    for (const auto& [name, ptr] : globals.addresses)
      if (name.starts_with(prefix)) layers_[i].addresses.emplace(name.substr(prefix.size()), ptr);
    for (const auto& [name, matrix] : globals.packed)
      if (name.starts_with(prefix)) layers_[i].packed.emplace(name.substr(prefix.size()), matrix);
  }
  // Each quarter consists of complete output rows. The packed row
  // descriptors still address the original escape and raw-row arrays.
  if (world == 4 && cfg.dfly_correction_size == cfg.hidden_size) {
    const int rows = cfg.hidden_size / world, first = rank * rows;
    const int k = 2 * cfg.hidden_size;
    for (const auto* suffix : {"mtp_fusion.eh_proj.weight", "logit_correction.gate_proj.weight",
                               "logit_correction.up_proj.weight"}) {
      const std::string name = std::string("model.dfly_layers.") + suffix;
      if (const auto* raw = globals.raw(name))
        columns_.addresses[name] = reinterpret_cast<const uint8_t*>(raw + size_t(first) * k);
      if (auto matrix = globals.companion(name); matrix.packed) {
        if (matrix.n != cfg.hidden_size || matrix.k != k)
          throw std::invalid_argument("Hy4.1: unexpected DFly projection geometry");
        matrix.n = rows;
        matrix.packed += bf12_packed_bytes(first, k);
        matrix.rows += 2 * first;
        columns_.packed.emplace(name, matrix);
      }
    }
  }
  const size_t bytes = workspace_bytes(cfg, world, max_batch);
  scratch_ = allocate(bytes);
  // The correction's K=128 lies below the packed MMA minimum. Share
  // one expansion among all requests and all sequential draft steps.
  const std::string output = "model.dfly_layers.logit_correction.out_proj.weight";
  if (const auto m = globals.companion(output);
      bf16_side_grants() && m.packed && !globals.raw(output)) {
    if (m.n != cfg.vocab_size / world || m.k != cfg.dfly_rank)
      throw std::invalid_argument("Hy4.1: unexpected DFly correction geometry");
    auto* tail = scratch_.get() + bytes - size_t(m.n) * m.k * sizeof(B);
    launch_bf12_expand(m, 0, m.n, reinterpret_cast<B*>(tail), nullptr);
    DGPP_CUDA_OK(cudaStreamSynchronize(nullptr));
    columns_.addresses[output] = tail;
  }
}
}  // namespace dgpp::hy41
