#pragma once
// Device storage for prefix-cache session snapshots. Each slot holds
// Model::session_snapshot_bytes() bytes; the model supplies snapshot,
// attach and release operations. The scheduler's PrefixCache tracks which
// prefix owns each slot, while this arena owns the snapshot storage.
//
// Snapshot contents are model-specific. Paged cache blocks are held through
// the snapshot metadata: complete blocks by reference and partial blocks
// by private copy. Snapshots and attaches follow the model stream's order.
// Timing events are collected lazily without synchronizing the decode path.
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "engine/pool_exhausted.hpp"

namespace dgpp {

template <class Model>
class PrefixArena {
 public:
  PrefixArena(Model* model, int slots)
      : model_(model), slots_(slots) {
    if (model_ == nullptr) throw std::invalid_argument("PrefixArena: null model");
    if (slots_ < 0) throw std::invalid_argument("PrefixArena: negative slots");
    bytes_ = model_->session_snapshot_bytes();
    if (slots_ > 0) {
      if (bytes_ == 0)
        throw std::invalid_argument(
            "PrefixArena: the model has no session state to snapshot");
      DGPP_CUDA_OK(cudaMalloc(&base_, bytes_ * static_cast<size_t>(slots_)));
      metas_.resize(static_cast<size_t>(slots_));
      filled_.assign(static_cast<size_t>(slots_), false);
      for (Timer& t : timers_) {  // timing events (the default flags)
        DGPP_CUDA_OK(cudaEventCreate(&t.start));
        DGPP_CUDA_OK(cudaEventCreate(&t.end));
      }
    }
  }
  ~PrefixArena() {
    for (int s = 0; s < slots_; ++s) {
      try {
        release(s);
      } catch (...) {
      }
    }
    if (slots_ > 0)
      for (Timer& t : timers_) {
        cudaEventDestroy(t.start);
        cudaEventDestroy(t.end);
      }
    if (base_) cudaFree(base_);
  }
  PrefixArena(const PrefixArena&) = delete;
  PrefixArena& operator=(const PrefixArena&) = delete;

  int slots() const { return slots_; }
  size_t bytes() const { return bytes_; }
  bool filled(int slot) const { return filled_.at(static_cast<size_t>(slot)); }
  int64_t position(int slot) const {
    check(slot);
    if (!filled_[static_cast<size_t>(slot)])
      throw std::logic_error("PrefixArena: slot " + std::to_string(slot) + " is empty");
    return metas_[static_cast<size_t>(slot)].position;
  }
  int64_t mtp_position(int slot) const {
    if constexpr (requires { model_->mtp_enabled(); meta(slot).mtp_position; })
      if (model_->mtp_enabled()) return meta(slot).mtp_position;
    return -1;
  }

  // A live session's state at its current (pool-aligned) position into
  // `slot`, replacing what the slot held. `expected_position` (>= 0) is
  // the caller's view of the session position, verified.
  void snapshot(int req, int slot, int64_t expected_position) {
    check(slot);
    if (expected_position >= 0 &&
        model_->session_position(req) != expected_position)
      throw std::logic_error(
          "PrefixArena: session " + std::to_string(req) + " sits at " +
          std::to_string(model_->session_position(req)) + ", the snapshot expects " +
          std::to_string(expected_position));
    release(slot);
    Timer& t = begin_timer();
    metas_[static_cast<size_t>(slot)] = model_->session_snapshot(req, ptr(slot));
    end_timer(t, &snapshot_ms_, &snapshots_);
    filled_[static_cast<size_t>(slot)] = true;
  }

  // The hop snapshot (M7 under the two-row step): the state after the last
  // step's first row — the aligned position `expected_position` the step
  // committed past — into `slot`, from the model's spec snapshot rows
  // (`spec_row` the slot's first row of that step).
  // Returns false on pool exhaustion, leaving the slot empty even when
  // this was a replacement. Other failures propagate.
  // `rows_after`: the rows the step committed past the position (1 under
  // the two-row step; a deeper verify's accepted - 1).
  bool snapshot_post_row0(int req, int slot, int64_t expected_position, int spec_row,
                          int rows_after = 1) {
    check(slot);
    if (model_->session_position(req) != expected_position + rows_after)
      throw std::logic_error(
          "PrefixArena: session " + std::to_string(req) + " sits at " +
          std::to_string(model_->session_position(req)) + ", the hop snapshot expects " +
          std::to_string(expected_position + rows_after) + " (" +
          std::to_string(rows_after) + " past the position)");
    release(slot);
    Timer& t = begin_timer();
    // A full pool leaves the slot empty, including any previous snapshot
    // released above. The scheduler must inspect the arena after the step
    // before publishing a hop. The timer stays unarmed on failure.
    try {
      metas_[static_cast<size_t>(slot)] =
          model_->session_snapshot_post_row0(req, ptr(slot), spec_row, rows_after);
    } catch (const CachePoolExhausted& e) {
      DGPP_LOG_WARN("prefix cache: hop snapshot at {} skipped for session {}: {}", expected_position, req,
                    e.what());
      return false;
    }
    end_timer(t, &snapshot_ms_, &snapshots_);
    filled_[static_cast<size_t>(slot)] = true;
    return true;
  }
  // The state `rows_behind` rows behind a live session's position, at
  // `expected_position`, into `slot`: a step committed past a position the
  // scheduler wants (an answer that ended on an earlier token of a
  // multi-row step). Only where model_->snapshots_behind().
  // Returns false on pool exhaustion, leaving the slot empty even when
  // this was a replacement. Other failures propagate.
  bool snapshot_behind(int req, int slot, int64_t expected_position, int rows_behind) {
    check(slot);
    if (model_->session_position(req) != expected_position + rows_behind)
      throw std::logic_error(
          "PrefixArena: session " + std::to_string(req) + " sits at " +
          std::to_string(model_->session_position(req)) + ", the snapshot " + std::to_string(rows_behind) +
          " rows behind expects " + std::to_string(expected_position + rows_behind));
    release(slot);
    Timer& t = begin_timer();
    try {
      metas_[static_cast<size_t>(slot)] = model_->session_snapshot_behind(req, ptr(slot), rows_behind);
    } catch (const CachePoolExhausted& e) {
      DGPP_LOG_WARN("prefix cache: snapshot behind the position at {} skipped for session {}: {}",
                    expected_position, req, e.what());
      return false;
    }
    end_timer(t, &snapshot_ms_, &snapshots_);
    filled_[static_cast<size_t>(slot)] = true;
    return true;
  }
  // The slot's bytes and metadata (the gates compare them).
  const void* slot_data(int slot) const {
    check(slot);
    return ptr(slot);
  }
  const typename Model::SessionSnapshotMeta& meta(int slot) const {
    check(slot);
    return metas_.at(static_cast<size_t>(slot));
  }
  // The NVMe cold tier's restore (issue #26): the slot's bytes for the
  // tier to fill, and the metadata it adopts once the blocks a restore
  // acquired are the slot's own — the slot reads as filled from then on
  // (a release drops those blocks exactly as it drops a snapshot's).
  void* slot_data_mutable(int slot) {
    check(slot);
    return ptr(slot);
  }
  void adopt(int slot, typename Model::SessionSnapshotMeta meta) {
    check(slot);
    release(slot);
    metas_[static_cast<size_t>(slot)] = std::move(meta);
    filled_[static_cast<size_t>(slot)] = true;
  }

  // Only prefill cuts need an advance claim. Rolling snapshots know
  // their overlap with existing pages at the time they are taken.
  bool reserve_window(int slot, int64_t position) {
    if constexpr (requires { model_->reserve_windows(metas_[slot], position); }) {
      check(slot);
      if (filled_[slot]) throw std::logic_error("PrefixArena: reserve on a filled slot");
      return model_->reserve_windows(metas_[slot], position);
    }
    return true;
  }

  // A snapshot request for the model's prefill (taken mid-prefill when a
  // chunk ends at `position`); commit() afterwards records whether it was.
  typename Model::SnapshotRequest request(int slot, int64_t position) {
    check(slot);
    if (filled_[slot]) release(slot);  // retain the empty slot's reservation
    typename Model::SnapshotRequest r;
    r.position = position;
    r.dst = ptr(slot);
    r.meta = &metas_[static_cast<size_t>(slot)];
    return r;
  }
  void commit(int slot, const typename Model::SnapshotRequest& r) {
    check(slot);
    filled_[static_cast<size_t>(slot)] = r.taken;
    if (r.taken) ++snapshots_;
  }

  // Opens closed session `req` from `slot`.
  void attach(int req, int slot) {
    check(slot);
    if (!filled_[static_cast<size_t>(slot)])
      throw std::logic_error("PrefixArena: attach from empty slot " +
                             std::to_string(slot));
    Timer& t = begin_timer();
    model_->session_attach(req, ptr(slot), metas_[static_cast<size_t>(slot)]);
    end_timer(t, &attach_ms_, &attaches_);
  }

  // Opens closed session `req` at `position`: the slot's own position, or
  // one inside it on a family that opens on a snapshot's first tokens.
  void attach(int req, int slot, int64_t position) {
    check(slot);
    if (!filled_[static_cast<size_t>(slot)])
      throw std::logic_error("PrefixArena: attach from empty slot " + std::to_string(slot));
    const auto& meta = metas_[static_cast<size_t>(slot)];
    if (position == meta.position) {
      attach(req, slot);
      return;
    }
    if constexpr (requires { model_->session_attach_within(req, meta, position); }) {
      Timer& t = begin_timer();
      model_->session_attach_within(req, meta, position);
      end_timer(t, &attach_ms_, &attaches_);
    } else {
      throw std::logic_error("PrefixArena: slot " + std::to_string(slot) + " sits at " +
                             std::to_string(meta.position) + ", the attach expects " + std::to_string(position));
    }
  }

  // Drops the slot's block references; the slot is empty afterwards.
  void release(int slot) {
    check(slot);
    if constexpr (requires { model_->cancel_window_reservation(metas_[slot]); })
      model_->cancel_window_reservation(metas_[slot]);
    if (!filled_[static_cast<size_t>(slot)]) return;
    model_->session_release_snapshot(metas_[static_cast<size_t>(slot)]);
    metas_[static_cast<size_t>(slot)] = typename Model::SessionSnapshotMeta{};
    filled_[static_cast<size_t>(slot)] = false;
  }

  // The measured device time so far (events harvested as they complete).
  int64_t snapshots() const { harvest(); return snapshots_; }
  double snapshot_ms() const { harvest(); return snapshot_ms_; }
  int64_t attaches() const { harvest(); return attaches_; }
  double attach_ms() const { harvest(); return attach_ms_; }

 private:
  struct Timer {
    cudaEvent_t start = nullptr, end = nullptr;
    bool armed = false;
    double* sink = nullptr;
  };
  void check(int slot) const {
    if (slot < 0 || slot >= slots_)
      throw std::out_of_range("PrefixArena: slot " + std::to_string(slot) +
                              " outside [0, " + std::to_string(slots_) + ")");
  }
  void* ptr(int slot) const {
    return static_cast<uint8_t*>(base_) + bytes_ * static_cast<size_t>(slot);
  }
  // A ring of event pairs: the oldest armed one is harvested (or waited
  // for, if still in flight — four ops later it never is) before reuse.
  Timer& begin_timer() {
    Timer& t = timers_[next_timer_];
    next_timer_ = (next_timer_ + 1) % kTimers;
    if (t.armed) {
      DGPP_CUDA_OK(cudaEventSynchronize(t.end));
      float ms = 0;
      DGPP_CUDA_OK(cudaEventElapsedTime(&ms, t.start, t.end));
      *t.sink += ms;
      t.armed = false;
    }
    DGPP_CUDA_OK(cudaEventRecord(t.start, model_->stream()));
    return t;
  }
  void end_timer(Timer& t, double* sink, int64_t* count) {
    DGPP_CUDA_OK(cudaEventRecord(t.end, model_->stream()));
    t.sink = sink;
    t.armed = true;
    ++*count;
  }
  void harvest() const {
    for (Timer& t : timers_) {
      if (!t.armed) continue;
      if (cudaEventQuery(t.end) != cudaSuccess) continue;
      float ms = 0;
      if (cudaEventElapsedTime(&ms, t.start, t.end) == cudaSuccess) *t.sink += ms;
      t.armed = false;
    }
  }

  Model* model_;
  int slots_ = 0;
  size_t bytes_ = 0;
  void* base_ = nullptr;
  std::vector<typename Model::SessionSnapshotMeta> metas_;
  std::vector<bool> filled_;
  static constexpr int kTimers = 4;
  mutable Timer timers_[kTimers];
  int next_timer_ = 0;
  int64_t snapshots_ = 0, attaches_ = 0;
  mutable double snapshot_ms_ = 0, attach_ms_ = 0;
};

}  // namespace dgpp
