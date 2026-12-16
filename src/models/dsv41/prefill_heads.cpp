#include "models/dsv41/prefill_heads.hpp"

#include <array>
#include <stdexcept>

#include "common/cuda_check.hpp"

namespace dgpp {
namespace {
constexpr int world = 4;
constexpr size_t stripe = 256 * 1024;
constexpr size_t words = stripe / sizeof(uint16_t);
constexpr size_t grid_bytes(size_t payload) { return payload / (32 * 32) * sizeof(float); }
constexpr size_t query = 8192 * 1280, output_a = 2048 * 4096, output_b = 5120 * 2048;
constexpr size_t matrices = query + output_a + output_b + grid_bytes(query + output_a + output_b);
constexpr size_t sink = 16 * sizeof(float);
constexpr int stripes = (matrices + sink + stripe - 1) / stripe;
constexpr size_t shard = stripes * stripe;
constexpr size_t layer_bytes = (world - 1) * shard + world * sink;
}  // namespace

size_t Dsv41PrefillHeads::bytes(const Csa2Config& cfg, int layers, int max_tokens) {
  if (cfg.tp != world || cfg.hidden != 5120 || cfg.num_heads != 64 || cfg.o_groups != 8 ||
      cfg.q_lora != 1280 || cfg.o_lora != 1024 || cfg.index_topk != 512 || cfg.index_heads != 32 ||
      cfg.window != 128 || layers <= 0 || max_tokens < 4096)
    return 0;
  return layer_bytes * layers + size_t(max_tokens) * sizeof(int32_t);
}

bool Dsv41PrefillHeads::init(BoundaryReducer& reducer, int rank, int layers, std::span<uint8_t> storage) {
  // Preflight the complete deal. Interleaving may change with the bulk
  // transport, but every rank must own exactly one shard's worth of stripes.
  constexpr int units = stripes * world;
  if (storage.size() < layers * layer_bytes || !reducer.gather_dealt(units, words)) return false;
  std::array<int, world> counts{};
  runs_.clear();
  for (int i = 0; i < units;) {
    const int owner = reducer.gather_owner(i, units, words, world);
    if (owner < 0 || owner >= world) return false;
    int end = i + 1;
    while (end < units && reducer.gather_owner(end, units, words, world) == owner) ++end;
    runs_.push_back({owner, i, counts[owner], end - i});
    counts[owner] += end - i;
    i = end;
  }
  for (int count : counts)
    if (count != stripes) return false;
  reducer_ = &reducer;
  rank_ = rank;
  cache_ = storage.data();
  indices_ = reinterpret_cast<int32_t*>(cache_ + layer_bytes * layers);
  layers_.resize(layers);
  return true;
}

void Dsv41PrefillHeads::gather(int layer, const Csa2LayerWeights& w, std::span<float> scratch, cudaStream_t stream) {
  if (scratch.size_bytes() < world * shard || w.exl3() || !w.attn_sink)
    throw std::logic_error("CSA2: incompatible attention replication");
  auto& heads = layers_.at(layer);
  auto* base = cache_ + layer_bytes * layer;
  auto* sinks = base + shard * (world - 1);
  auto* wire = reinterpret_cast<uint8_t*>(scratch.data());
  const auto copy = [stream](void* dst, const void* src, size_t bytes) {
    DGPP_CUDA_OK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
  };
  // Use the first remote slot temporarily for the local wire image.
  const auto pack = [&](const QuantMatrix& m, size_t n, size_t offset) {
    if (!m.payload || !m.scales || size_t(m.rows) * m.cols != n)
      throw std::logic_error("CSA2: unexpected attention matrix");
    copy(base + offset, m.payload, n);
    copy(base + offset + n, m.scales, grid_bytes(n));
  };
  constexpr size_t a = query + grid_bytes(query), b = a + output_a + grid_bytes(output_a);
  pack(w.wq_b, query, 0);
  pack(w.wo_a, output_a, a);
  pack(w.wo_b, output_b, b);
  copy(base + matrices, w.attn_sink, sink);
  DGPP_CUDA_OK(cudaMemsetAsync(base + matrices + sink, 0, shard - matrices - sink, stream));
  for (const auto& run : runs_)
    if (run.rank == rank_) copy(wire + run.stripe * stripe, base + run.offset * stripe, run.count * stripe);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  if (!reducer_->all_gather(reinterpret_cast<uint16_t*>(wire), stripes * world, words))
    throw std::runtime_error("CSA2: encoder weight exchange failed");
  const auto remote = [&](int rank) { return base + (rank - int(rank > rank_)) * shard; };
  for (const auto& run : runs_)
    if (run.rank != rank_) copy(remote(run.rank) + run.offset * stripe, wire + run.stripe * stripe, run.count * stripe);
  for (int rank = 0; rank < world; ++rank) {
    const auto view = [&](QuantMatrix m, size_t n, size_t offset) {
      if (rank != rank_) {
        m.payload = remote(rank) + offset;
        m.scales = reinterpret_cast<const float*>(m.payload + n);
      }
      return m;
    };
    heads.query[rank] = view(w.wq_b, query, 0);
    heads.output_a[rank] = view(w.wo_a, output_a, a);
    heads.output_b[rank] = view(w.wo_b, output_b, b);
    const void* src = rank == rank_ ? static_cast<const void*>(w.attn_sink) : remote(rank) + matrices;
    copy(sinks + rank * sink, src, sink);
  }
  heads.sink = reinterpret_cast<const float*>(sinks);
}
}  // namespace dgpp
