#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "engine/boundary_reducer.hpp"

namespace dgpp {

// Both projections still see all the tokens. Between projections the
// owner of a reduced row alone maintains its four residual streams and
// coefficients. The two halves can be at different stages of a layer.
struct Dsv41PrefillShards {
  struct Range {
    int first, count;
  };
  struct Block {
    int first, count;
    std::vector<Range> owned;
  };
  struct Tail {
    int first, packed, count;
    bool local;
  };
  std::array<Block, 2> blocks;
  // Separate transfers for the first block of expert outputs. Event 3
  // is reserved for the second block, which can cross a layer boundary.
  std::vector<Range> first_transfers;
  std::vector<int32_t> queries;
  int second_query = 0;
  bool local_queries = false;
  std::vector<Tail> tails;
  BoundaryReducer* bulk = nullptr;
  int records = 0;
  size_t stride = 0;  // BF16 words in the packed decoder tail record

  // Start sending complete segments while the GPU adds the remaining
  // expert outputs. Each transfer restarts the transport's stripe map.
  // Only split where every row keeps the owner chosen for the full block.
  void plan_transfers(int hidden) {
    constexpr int quantum = 3200;  // two segments of 64 stripes x 25 Flash rows
    constexpr int min_tail = 640;
    const int rows = blocks[0].count;
    // Use larger multiples for longer prefills to stay within three events.
    const int segment = (1 + (rows - 1) / (3 * quantum)) * quantum;
    first_transfers.clear();
    for (int first = 0; first < rows;) {
      const int remaining = rows - first;
      const int n = remaining <= segment + min_tail ? remaining : segment;
      if (!bulk->gather_dealt(n, hidden)) {
        first_transfers.clear();
        return;
      }
      for (int i = 0; i < n; ++i) {
        if (bulk->gather_owner(first + i, rows, hidden, 4) != bulk->gather_owner(i, n, hidden, 4)) {
          first_transfers.clear();
          return;
        }
      }
      first_transfers.push_back({first, n});
      first += n;
    }
  }

  // Check the maximum on all four ranks, even when this rank has no
  // queries in a span. Every rank must opt into the same wire format.
  bool plan_queries(int hidden, int capacity) {
    local_queries = false;
    queries.clear();
    if (!bulk) return false;
    for (int i = 0; i < 2; ++i) {
      const auto& b = blocks[i];
      if (i) second_query = static_cast<int>(queries.size());
      std::array<int, 4> counts{};
      for (int row = 0; row < b.count; ++row) {
        const int rank = bulk->gather_owner(row, b.count, hidden, 4);
        if (rank < 0 || rank >= 4 || ++counts[rank] > capacity) return false;
      }
      for (auto [first, count] : b.owned)
        for (int j = 0; j < count; ++j) queries.push_back(first + j);
    }
    local_queries = true;
    return true;
  }

  // Plan the entire walk before changing ownership. In particular, every
  // rank has to reach the same decision if a tail cannot be exchanged.
  bool plan(BoundaryReducer* reducer, int rows, int split, int hidden, int window,
            const int32_t* lengths, int spans, int capacity_rows) {
    constexpr int world = 4;
    if (!reducer || rows > capacity_rows || split < 1024 || rows - split < 1024 || window <= 0) return false;
    blocks[0] = {0, split, {}};
    blocks[1] = {split, rows - split, {}};
    for (auto& b : blocks) {
      if (!reducer->gather_dealt(b.count, hidden)) return false;
      for (int i = 0; i < b.count; ++i) {
        if (!reducer->owns_unit(i, b.count, hidden)) continue;
        const int row = b.first + i;
        if (b.owned.empty() || b.owned.back().first + b.owned.back().count != row)
          b.owned.push_back({row, 1});
        else
          ++b.owned.back().count;
      }
    }

    // Only the retained window of each prompt is read by the decoder.
    // Pack its four streams followed by the original four FP32 pre
    // coefficients in one 64-byte-aligned record. Use the idle y buffer.
    stride = 4 * static_cast<size_t>(hidden) + 32;
    std::array<int, world> needed{};
    auto visit = [&](auto f) {
      int end = 0;
      for (int s = 0; s < std::max(1, spans); ++s) {
        const int n = spans ? lengths[s] : rows;
        end += n;
        for (int t = end - std::min(window, n); t < end; ++t) {
          const auto& b = blocks[t >= split];
          const int owner = reducer->gather_owner(t - b.first, b.count, hidden, world);
          if (owner < 0 || owner >= world || !f(t, b, owner)) return false;
        }
      }
      return end == rows;
    };
    if (!visit([&](int, const Block&, int owner) { ++needed[owner]; return true; })) return false;
    // Even the last, short chunk has the full y allocation available.
    // Its prompts can still need a whole window each. Leave room for
    // partially filled stripes and verify the transport's actual deal.
    records = std::min<int>(static_cast<size_t>(capacity_rows) * hidden / stride,
                            world * (*std::max_element(needed.begin(), needed.end()) + 32));
    if (!reducer->gather_dealt(records, stride)) return false;
    std::array<int, world> next{};
    tails.clear();
    const bool fits = visit([&](int t, const Block& b, int owner) {
      int& dst = next[owner];
      while (dst < records && reducer->gather_owner(dst, records, stride, world) != owner) ++dst;
      if (dst == records) return false;
      const bool local = reducer->owns_unit(t - b.first, b.count, hidden);
      if (tails.empty() || tails.back().first + tails.back().count != t ||
          tails.back().packed + tails.back().count != dst || tails.back().local != local)
        tails.push_back({t, dst, 1, local});
      else
        ++tails.back().count;
      ++dst;
      return true;
    });
    if (fits) {
      bulk = reducer;
      plan_transfers(hidden);
    }
    return fits;
  }
};

}  // namespace dgpp
