#pragma once

#include <cstdint>
#include <span>
#include <stdexcept>

#include "kernels/spec_step.hpp"

namespace dgpp {

// The graph's row index and a request's persistent slot are independent.
// Both session facades use the same feed gather, row map and rollback commit.
template <class Core>
struct GraphBatchMapping {
  using Verdicts = std::span<const PickVerdict* const>;

  // A narrow replay writes the prefix [next, draft_1 .. draft_n] of
  // the persistent feed. The engine tracks how many drafts are valid
  // and verifies only that prefix when filling the feed again.
  static SpecDrafts feed_drafts(Verdicts verdicts, int feed_rows) {
    if (verdicts.empty() || verdicts.size() > kSpecMaxDrafts)
      throw std::invalid_argument("graph token feed: invalid draft count");
    SpecDrafts drafts;
    drafts.count = static_cast<int>(verdicts.size());
    if (feed_rows < 1 + drafts.count)
      throw std::logic_error("graph token feed: insufficient space for next token and drafts");
    for (int i = 0; i < drafts.count; ++i) drafts.v[i] = verdicts[i];
    return drafts;
  }

  static void next_tokens(Core& core, int req, Verdicts verdicts) {
    core.check_req(req, "session_graph_capture_next_tokens");
    if (!core.graph_device_tokens_ || !core.graph_has_draft_)
      throw std::logic_error("session_graph_capture_next_tokens: needs a device-token capture with the draft");
    const int rows = core.graph_feed_rows_ > 0 ? core.graph_feed_rows_ : core.decode_rows_;
    spec_next_tokens(core.d_next_ + req, feed_drafts(verdicts, rows), core.step_tokens_, core.stream_);
  }

  static void next_tokens_batch(Core& core, Verdicts verdicts, int last_requests = 0) {
    const int rows = core.graph_feed_rows_ > 0 ? core.graph_feed_rows_ : core.graph_rows_per_request_;
    if (!core.graph_device_tokens_ || !core.graph_has_draft_ || core.graph_batch_requests_ <= 0 || rows < 2)
      throw std::logic_error("session_graph_capture_next_tokens_batch: requires the fixed draft graph");
    auto* feeds = (core.graph_feed_rows_ > 0 || core.graph_batch_map_source_)
                      ? core.d_tokens_ + core.max_decode_rows()
                      : core.step_tokens_;
    auto drafts = feed_drafts(verdicts, rows);
    drafts.last_requests = last_requests;
    spec_next_tokens_batched(core.d_next_, drafts, core.graph_batch_requests_, rows, feeds,
                             core.stream_, core.graph_batch_map_source_ ? core.d_batch_map_ : nullptr);
  }

  static void inputs(Core& core, int requests, int rows, int feed_rows) {
    auto* feeds = core.d_tokens_ + core.max_decode_rows();
    core.step_tokens_ = feeds;
    if (core.graph_batch_map_source_)
      spec_upload_i32(core.graph_batch_map_source_, core.d_batch_map_, requests, core.stream_);
    if (feed_rows > rows || core.graph_batch_map_source_) {
      spec_gather_feed(feeds, requests, feed_rows, rows, core.d_tokens_, core.stream_,
                          core.graph_batch_map_source_ ? core.d_batch_map_ : nullptr);
      core.step_tokens_ = core.d_tokens_;
    }
    for (int q = 0; q < requests; ++q) {
      core.h_req_spans_[2 * q] = q * rows;
      core.h_req_spans_[2 * q + 1] = rows;
      for (int r = 0; r < rows; ++r) core.h_req_ids_[q * rows + r] = q;
    }
    if (core.graph_batch_map_source_)
      spec_batch_rows(core.d_batch_map_, requests, rows, core.d_req_ids_, core.d_req_spans_, core.stream_);
    else {
      spec_upload_i32(core.h_req_ids_, core.d_req_ids_, requests * rows, core.stream_);
      spec_upload_i32(core.h_req_spans_, core.d_req_spans_, 2 * requests, core.stream_);
    }
    spec_positions_batched(core.d_session_pos_, core.d_req_ids_, requests * rows, rows,
                               core.max_context_, core.d_step_pos_, core.stream_);
  }

  // The ragged batch: `rows` rows in all. The host stages the pinned request
  // ids and spans before every replay (a request's rows are contiguous and
  // read a prefix of its feed), and the tokens and positions follow them.
  static void inputs_rows(Core& core, int requests, int rows, int feed_rows) {
    auto* feeds = core.d_tokens_ + core.max_decode_rows();
    if (core.graph_batch_map_source_) {
      spec_upload_i32(core.graph_batch_map_source_, core.d_batch_map_, requests, core.stream_);
      spec_upload_i32(core.h_req_spans_, core.d_req_spans_, 2 * requests, core.stream_);
      core.step_tokens_ = core.d_tokens_;
      spec_packed_inputs(feeds, feed_rows, core.d_session_pos_, core.max_context_, core.d_batch_map_,
                         core.d_req_spans_, requests, core.d_req_ids_, core.step_tokens_, core.d_step_pos_, core.stream_);
      return;
    }
    spec_upload_i32(core.h_req_ids_, core.d_req_ids_, rows, core.stream_);
    spec_upload_i32(core.h_req_spans_, core.d_req_spans_, 2 * requests, core.stream_);
    spec_gather_feed_spans(feeds, rows, feed_rows, core.d_req_ids_, core.d_req_spans_, core.d_tokens_,
                               core.stream_);
    core.step_tokens_ = core.d_tokens_;
    spec_positions_spans(core.d_session_pos_, core.d_req_ids_, core.d_req_spans_, rows, core.max_context_,
                             core.d_step_pos_, core.stream_);
  }

  static void commit(Core& core, const PickVerdict* verdicts, int requests, int rows,
                     const int32_t* spans = nullptr) {
    for (int q = 0; q < requests; ++q) {
      const int row0 = spans ? 0 : q * rows;
      if (!core.graph_batch_map_source_) {
        spec_commit(verdicts + q, rows, core.derived().spec_segments(q, row0),
                        core.d_session_pos_ + q, core.stream_, nullptr, q, spans);
        continue;
      }
      if (core.max_requests_ < 2)
        throw std::logic_error("compact commit: stride requires at least two request slots");
      auto segments = core.derived().spec_segments(0, row0);
      const auto next = core.derived().spec_segments(1, row0);
      for (int i = 0; i < segments.count; ++i)
        segments.seg[i].request_stride_bytes = reinterpret_cast<uintptr_t>(next.seg[i].dst) -
                                               reinterpret_cast<uintptr_t>(segments.seg[i].dst);
      if (segments.replay_dst != nullptr)
        segments.replay_request_stride_bytes = reinterpret_cast<uintptr_t>(next.replay_dst) -
                                               reinterpret_cast<uintptr_t>(segments.replay_dst);
#ifndef NDEBUG
      for (int req = 0; req < core.max_requests_; ++req) {
        const auto actual = core.derived().spec_segments(req, row0);
        if (actual.count != segments.count)
          throw std::logic_error("compact commit: segment count differs by request");
        for (int i = 0; i < segments.count; ++i) {
          const auto expected = reinterpret_cast<uintptr_t>(segments.seg[i].dst) +
                                req * segments.seg[i].request_stride_bytes;
          if (reinterpret_cast<uintptr_t>(actual.seg[i].dst) != expected)
            throw std::logic_error("compact commit: nonuniform request destination stride");
        }
      }
#endif
      spec_commit(verdicts + q, rows, segments, core.d_session_pos_, core.stream_, core.d_batch_map_, q, spans);
    }
  }
};

}  // namespace dgpp
