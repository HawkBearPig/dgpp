// Host simulation with a plain append-only history as the oracle. The only
// way the emulated device sees pages is through the published table ranges.
#include <algorithm>
#include <cstdint>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

#include "common/test.hpp"
#include "engine/window_budget.hpp"
#include "engine/window_pages.hpp"

namespace {

void check(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

DGPP_TEST(window_budget_respects_both_memory_limits) {
  // The old serialized allocation used 500 bytes for rings and 3 x 100
  // for snapshots. Sharing costs 100 active + 110 per independent set
  // and each set can support four shorter cuts at five bytes per cut.
  const auto base = dgpp::WindowBudget::make(310, 100, 5, 500, 100, 110, 4);
  check(base.histories == 3 && base.slots == 12 && base.spare_bytes == 310, "wrong baseline");
  check(base.grow(2, 500).histories == 3, "lost existing capacity");
  check(base.grow(5, 129).histories == 3, "grew without room for state");
  check(base.grow(5, 130).histories == 4, "exact memory fit rejected");
  check(base.grow(4, 500).histories == 4, "grew beyond expected reuse");
  const auto cap = base.grow(4096, 500);
  check(cap.histories == 5 && cap.slots == 20 && cap.spare_bytes == 50, "exceeded serialized plan");
  for (size_t budget : {0, 99, 310}) {
    check(!dgpp::WindowBudget::make(budget, 100, 5, 500, 490, 110, 4).grow(10, 500).histories,
          "failed to retain private ring fallback");
  }
}

DGPP_TEST(window_budget_random_shapes_and_pressure) {
  std::mt19937 rng(7341);
  for (int i = 0; i < 20000; ++i) {
    const size_t state = 1 + rng() % 500, packed = state + 1 + rng() % 10000;
    const size_t budget = rng() % 500000, rings = rng() % 400000, active = rng() % 400000;
    const size_t pages = 1 + rng() % 100, history = packed - state + rng() % 200;
    const size_t available = rng() % 200000, target = rng() % 5000;
    const auto base = dgpp::WindowBudget::make(budget, packed, state, rings, active, history, pages);
    const auto plan = base.grow(target, available);
    const size_t sets = std::min<size_t>(4096, budget / packed);
    const size_t ceiling = rings + sets * packed;
    if (!sets || active + sets * (history + state) > ceiling) {
      check(!plan.histories && !plan.slots, "invalid shared plan");
      continue;
    }
    const auto total = [&](const auto& p) { return active + p.histories * history + p.slots * state; };
    check(base.histories == sets && plan.histories >= sets && plan.histories <= std::max(sets, target),
          "lost baseline or exceeded target");
    check(plan.slots >= base.slots && plan.slots >= plan.histories && plan.slots <= 4096 &&
          plan.slots <= plan.histories * pages && plan.slots * state <= budget, "bad state slot count");
    check(total(plan) + plan.spare_bytes == ceiling && total(plan) <= total(base) + available,
          "combined allocation exceeded a memory limit");
    check(base.grow(plan.histories, base.spare_bytes).slots == plan.slots, "rank-dependent slots");
  }
}

DGPP_TEST(window_pages_share_until_a_partial_tail_is_written) {
  dgpp::WindowPages pool;
  pool.init(2, 32, 6, 3, 4, 9);
  int32_t row[2][32]{};
  int copies = 0;
  auto map = [&](int req) {
    return [&, req](int i, const int32_t* src, int n) { std::copy_n(src, n, row[req] + i); };
  };
  auto copy = [&](int, int) { ++copies; };
  pool.prepare(0, 0, 0, 10, copy, map(0));
  int32_t a[2], b[3];
  pool.pin(0, 8, a);
  pool.pin(0, 10, b);
  check(pool.pinned() == 3 && a[0] == b[0] && a[1] == b[1], "overlap duplicated complete pages");
  pool.attach(1, 10, b, map(1));
  check(pool.used() == 3 && copies == 0, "attach copied shared history");
  pool.prepare(1, 10, 10, 13, copy, map(1));
  check(row[1][0] == row[0][0] && row[1][1] == row[0][1] && row[1][2] != row[0][2] && copies == 1,
        "only the partial page should split");
  check(!pool.fits(1, 13) && pool.pinned() == 3, "pin budget exceeded");
  pool.unpin(a);
  pool.unpin(b);
  pool.prepare(0, 10, 10, 15, copy, map(0));
  check(copies == 1, "sole remaining writer should reuse its tail");
  pool.close(0);
  check(pool.used() == 4, "source close released a branch's page");
  pool.close(1);
  check(!pool.used() && !pool.pinned(), "pages leaked");
}

DGPP_TEST(window_pages_prefill_reservations_protect_multiple_readers) {
  dgpp::WindowPages pool;
  pool.init(2, 32, 6, 5, 4, 9);
  pool.reserve(10);  // three pages
  pool.reserve(8);   // two more
  check(!pool.available(), "readers spent the same capacity twice");
  pool.prepare(0, 0, 0, 10, [](int, int) {}, [](int, const int32_t*, int) {});
  check(!pool.fits(0, 8), "an earlier optional cut took a pending reader's space");
  pool.cancel(10);
  int32_t pages[3];
  pool.pin(0, 10, pages);
  check(pool.pinned() == 3 && pool.available() == 0, "reservation to pin accounting");
  pool.cancel(8);
  pool.close(0);
  pool.unpin(pages);
  check(pool.available() == 5 && !pool.used(), "reservation cleanup");
}

DGPP_TEST(window_pages_share_one_append_reserve_across_requests) {
  // Eight requests each hold a 31-row history with 12 extra decode rows.
  // The walk may append up to 128 rows total, in any partition.
  constexpr int requests = 8, block = 8, history = 31, guard = 12, batch = 128;
  constexpr int steady = (history + guard + block - 1) / block + 1;
  constexpr int pool_size = requests * steady + batch / block;
  dgpp::WindowPages pool;
  pool.init(requests, 4096, (history + batch + block - 1) / block + 1,
            5, block, history, pool_size);
  int pos[requests]{};
  auto publish = [](int, const int32_t*, int) {};
  auto copy = [](int, int) {};
  std::mt19937 rng(736);
  std::vector<int32_t> saved;
  for (int step = 0; step < 800; ++step) {
    int remaining = batch;
    for (int i = 0; i < requests; ++i) {
      const int r = (step + i) % requests;
      const int n = i + 1 == requests || step % 3 == 0 ? remaining : int(rng() % (remaining + 1));
      if (n) pool.prepare(r, pos[r], pos[r], pos[r] + n, copy, publish);
      pos[r] += n;
      remaining -= n;
    }
    for (int r = 0; r < requests; ++r)
      pool.prepare(r, pos[r], pos[r], pos[r] + guard, copy, publish);
    if (step % 7 == 0) {
      pool.unpin(saved);
      const int r = step % requests;
      saved.resize(pool.count(pos[r]));
      pool.pin(r, pos[r], saved);
    }
    check(pool.used() <= requests * steady + pool.pinned(), "walk failed to release the append reserve");
  }
  pool.unpin(saved);
  for (int i = 0; i < requests; ++i) pool.close(i);
  check(pool.used() == 0, "batch leaked pages");
}

DGPP_TEST(window_pages_random_branches_recycle_and_rollback) {
  std::mt19937 rng(0x0badf00d);
  constexpr int slots = 3, budget = 9, limit = 257, max_rows = 13;
  struct Saved {
    std::vector<int32_t> pages;
    std::vector<int> rows;
  };
  for (int block : {1, 4, 7, 16}) {
    for (int window : {1, 8, 17, 31}) {
      dgpp::WindowPages pool;
      const int active = (window + max_rows + block - 1) / block + 1;
      pool.init(slots, (limit + block - 1) / block, active, budget, block, window);
      std::vector<int> memory((slots * active + budget + 1) * block, -1);
      std::vector<int> seq[slots], table[slots];
      for (auto& row : table) row.resize((limit + block - 1) / block);
      Saved saved[8];
      auto copy = [&](int src, int dst) {
        std::copy_n(memory.data() + src * block, block, memory.data() + dst * block);
      };
      auto verify = [&](const auto& ids, const auto& rows, int base) {
        for (int i = std::max(0, int(rows.size()) - window); i < int(rows.size()); ++i) {
          const auto page = ids.at(i / block - base);
          check(page && memory.at(page * block + i % block) == rows[i], "stale, aliased or lost row");
        }
      };
      for (int step = 1; step <= 2000; ++step) {
        const int req = rng() % slots;
        auto& live = seq[req];
        auto& snap = saved[rng() % 8];
        auto publish = [&](int i, const int32_t* src, int n) { std::copy_n(src, n, table[req].begin() + i); };
        if (rng() % 6 == 0 || live.size() + max_rows > limit) {
          pool.close(req);
          live = snap.rows;
          if (!live.empty()) pool.attach(req, live.size(), snap.pages, publish);
        } else if (!live.empty() && rng() % 3 == 0) {
          pool.unpin(snap.pages);
          snap = {};
          if (pool.fits(req, live.size())) {
            snap.rows = live;
            snap.pages.resize(pool.count(live.size()));
            pool.pin(req, live.size(), snap.pages);
          }
        } else {
          const int pos = live.size(), n = 1 + rng() % max_rows;
          pool.prepare(req, pos, pos, pos + n, copy, publish);
          for (int i = pos; i < pos + n; ++i) {
            live.push_back(step * max_rows + i);
            memory.at(table[req][i / block] * block + i % block) = live.back();
          }
          live.resize(pos + 1 + rng() % n);
        }
        std::set<int> distinct;
        for (const auto& x : saved) {
          verify(x.pages, x.rows, std::max(0, int(x.rows.size()) - window) / block);
          distinct.insert(x.pages.begin(), x.pages.end());
        }
        for (int r = 0; r < slots; ++r) verify(table[r], seq[r], 0);
        check(pool.pinned() == int(distinct.size()) && pool.pinned() <= budget, "pin accounting");
      }
      for (auto& x : saved) pool.unpin(x.pages);
      for (int r = 0; r < slots; ++r) pool.close(r);
      check(pool.used() == 0 && pool.pinned() == 0, "leaked after branch teardown");
    }
  }
}

}  // namespace
