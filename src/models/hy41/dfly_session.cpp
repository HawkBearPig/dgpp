#include "models/hy41/dfly_session.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/dflash2.hpp"
#include "models/hy41/forward.hpp"

namespace dgpp {
namespace hy41 {
namespace {
DFlyContext context_for(const Hy41TextConfig& cfg, const Pool& pool) {
  DFlyContext context{
      pool.device_tables(), int(pool.total_blocks()), pool.mrope(), pool.hidden(), {}, {}};
  for (int layer : cfg.dfly_layers) {
    context.caches.push_back(pool.layer(layer));
    context.groups.push_back(pool.groups(layer));
  }
  return context;
}

size_t feed_bytes(const Hy41TextConfig& cfg, int slots) {
  return slots * (2 * sizeof(int64_t) + 2 * sizeof(int32_t) +
                  cfg.dfly_depth * (sizeof(int32_t) + sizeof(float)));
}
}  // namespace

size_t DFlySession::device_bytes(const Hy41TextConfig& cfg, int world, int slots) {
  return DFly::workspace_bytes(cfg, world, slots) + feed_bytes(cfg, slots);
}

size_t DFlySession::pinned_bytes(const Hy41TextConfig& cfg, int slots) {
  return size_t(slots) * cfg.dfly_depth *
         (sizeof(int32_t) + sizeof(float) + (cfg.nvfp4_experts ? sizeof(DraftEvidence) : 0));
}

DFlySession::DFlySession(const Hy41TextConfig& cfg, int rank, int world, int slots,
                         const Weights& globals, const Pool& pool)
    : draft(cfg, rank, world, slots, globals, context_for(cfg, pool)),
      storage(allocate(feed_bytes(cfg, slots))) {
  anchors = reinterpret_cast<int64_t*>(storage.get());
  bonuses = anchors + slots;
  order = reinterpret_cast<int32_t*>(bonuses + slots);
  requests = order + slots;
  proposals = requests + slots;
  confidence = reinterpret_cast<float*>(proposals + slots * cfg.dfly_depth);
  std::vector<int32_t> identity(slots);
  std::iota(identity.begin(), identity.end(), 0);
  DGPP_CUDA_OK(cudaMemcpy(order, identity.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice));
  int32_t* host = nullptr;
  DGPP_CUDA_OK(cudaMallocHost(&host, pinned_bytes(cfg, slots)));
  mirror.reset(host);
  shard_gaps = reinterpret_cast<float*>(host + slots * cfg.dfly_depth);
  std::fill_n(shard_gaps, slots * cfg.dfly_depth, -1.f);
  if (cfg.nvfp4_experts && VerifyPolicy::enabled(world, slots, cfg.dfly_depth))
    evidence = reinterpret_cast<DraftEvidence*>(shard_gaps + slots * cfg.dfly_depth);
}
}  // namespace hy41

const float* Hy41Model::dflash2_confidence() const {
  return dfly_ ? dfly_->confidence : nullptr;
}

const int32_t* Hy41Model::block_drafts_host(int req) const {
  return dfly_ ? dfly_->mirror.get() + req * cfg_.dfly_depth : nullptr;
}

const float* Hy41Model::block_gaps_host(int req) const {
  return dfly_ ? dfly_->shard_gaps + req * cfg_.dfly_depth : nullptr;
}

const hy41::DraftEvidence* Hy41Model::block_evidence_host(int req) const {
  return dfly_ && dfly_->evidence ? dfly_->evidence + req * cfg_.dfly_depth : nullptr;
}

bool Hy41Model::dflash2_draft(int req, int64_t bonus, std::vector<int32_t>* drafts) {
  if (!dfly_) return false;
  std::vector<std::vector<int32_t>> block;
  dflash2_draft_batch({req}, {bonus}, &block);
  *drafts = std::move(block.front());
  return true;
}

void Hy41Model::dflash2_draft_batch(const std::vector<int>& reqs,
                                    const std::vector<int64_t>& bonuses,
                                    std::vector<std::vector<int32_t>>* drafts) {
  const int count = int(reqs.size()), depth = cfg_.dfly_depth;
  if (!dfly_ || !drafts || count < 1 || count > max_requests_ || bonuses.size() != reqs.size())
    throw std::invalid_argument("Hy4.1: invalid DFly batch");
  auto& d = *dfly_;
  std::vector<int64_t> positions(count);
  for (int i = 0; i < count; ++i) {
    if (std::find(reqs.begin(), reqs.begin() + i, reqs[i]) != reqs.begin() + i)
      throw std::invalid_argument("Hy4.1: duplicate DFly request");
    const auto pos = session_position(reqs[i]);
    if (pos <= 0 || bonuses[i] < 0 || bonuses[i] >= cfg_.vocab_size)
      throw std::invalid_argument("Hy4.1: invalid DFly anchor");
    positions[i] = pos < max_context_ ? pos : -1;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(d.anchors, positions.data(), count * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_));
  DGPP_CUDA_OK(cudaMemcpyAsync(d.requests, reqs.data(), count * sizeof(int), cudaMemcpyHostToDevice,
                               stream_));
  DGPP_CUDA_OK(cudaMemcpyAsync(d.bonuses, bonuses.data(), count * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream_));
  d.draft.run(count, d.requests, d.anchors, d.bonuses, d.proposals, d.confidence, boundary_, false,
              gemm_, gemm_ws_, gemm_ws_bytes_, stream_, nullptr, d.shard_gaps);
  if (boundary_) boundary_->settle();
  // A newly opened or re-drafted request can be in any slot. Keep
  // other slots' pending graph proposals intact.
  for (int i = 0; i < count; ++i)
    DGPP_CUDA_OK(cudaMemcpyAsync(d.mirror.get() + reqs[i] * depth, d.proposals + i * depth,
                                 depth * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  drafts->resize(count);
  for (int i = 0; i < count; ++i) {
    auto* begin = d.mirror.get() + reqs[i] * depth;
    (*drafts)[i].assign(begin, begin + depth);
  }
}

void Hy41Model::session_graph_capture_block_draft(int req, const PickVerdict* verdict) {
  const int feed = graph_feed_rows_ ? graph_feed_rows_ : decode_rows_;
  if (!dfly_ || req < 0 || req >= max_requests_ || !graph_device_positions_ ||
      !graph_device_tokens_ || feed != cfg_.dfly_depth + 1)
    throw std::logic_error("Hy4.1: DFly requires a full device verification feed");
  capture_dfly(req, verdict, 1, step_tokens_);
}

void Hy41Model::session_graph_capture_block_draft_batch(const PickVerdict* verdicts, int count) {
  const int feed = graph_feed_rows_ ? graph_feed_rows_ : graph_rows_per_request_;
  if (!dfly_ || count < 1 || count > max_requests_ || graph_batch_requests_ != count ||
      graph_batch_map_source_ || !graph_device_positions_ || !graph_device_tokens_ ||
      feed != cfg_.dfly_depth + 1)
    throw std::logic_error("Hy4.1: DFly requires fixed-slot device feeds");
  capture_dfly(0, verdicts, count, d_tokens_ + max_decode_rows_);
}

void Hy41Model::capture_dfly(int first, const PickVerdict* verdicts, int count, int64_t* feeds) {
  auto& d = *dfly_;
  const int depth = cfg_.dfly_depth;
  // Commit already advanced the position by exactly the accepted rows.
  // Only the anchor is staged. DFly creates its own mask rows in scratch.
  dflash2_stage_block_batched(verdicts, d_session_pos_ + first, cfg_.dfly_mask_token_id, 1, count,
                              max_context_, d.anchors, d.bonuses, stream_);
  d.draft.run(count, d.order + first, d.anchors, d.bonuses, d.proposals, d.confidence, boundary_,
              true, gemm_, gemm_ws_, gemm_ws_bytes_, stream_, overlap_.get(), d.shard_gaps, d.evidence);
  dflash2_block_feed_batched(verdicts, d.proposals, depth, count, depth + 1, feeds, stream_);
  dflash2_publish_drafts_batched(d.proposals, d.mirror.get() + first * depth, depth, count,
                                 stream_);
}
}  // namespace dgpp
