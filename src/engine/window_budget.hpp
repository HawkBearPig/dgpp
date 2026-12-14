#pragma once
// A saved prefix can own pages in several sliding stacks, plus a private
// state slot. All stacks must cover the same number of independent histories.
#include <algorithm>
#include <cstddef>

namespace dgpp {

struct WindowBudget {
  size_t histories = 0;  // zero keeps the self-contained serialized layout
  size_t slots = 0;
  size_t state_bytes = 0;
  size_t history_bytes = 0;  // worst-aligned pages across all stacks
  size_t pages = 0;           // pages per history in the smallest stack
  size_t max_slots = 0;
  size_t spare_bytes = 0;    // savings against private rings + serialized arena

  // First preserve the capacity of the serialized arena, including as
  // many extra state slots for overlapping cuts as the original plan can
  // afford. The shared active reserve includes the padding page per stack.
  static WindowBudget make(size_t budget, size_t serialized, size_t state, size_t rings,
                           size_t active, size_t history, size_t min_pages) {
    if (!state || serialized <= state || !history || !min_pages) return {};
    const size_t sets = std::min<size_t>(4096, budget / serialized);
    const size_t ceiling = rings + sets * serialized;
    if (!sets || active > ceiling || (ceiling - active) / sets < history + state) return {};
    const size_t left = ceiling - active - sets * history;
    const size_t limit = std::min<size_t>(4096, budget / state);
    const size_t slots = std::min({limit, sets * min_pages, left / state});
    return {sets, slots, state, history, min_pages, limit, left - slots * state};
  }

  // Reinvest only the unused part of the original allocation. A tight
  // machine keeps its baseline. Never sacrifice state slots for more pins.
  WindowBudget grow(size_t target, size_t available) const {
    auto result = *this;
    if (!histories) return result;
    available = std::min(available, spare_bytes);
    target = std::min(max_slots, target);
    while (result.histories < target) {
      const size_t next = std::min(max_slots, (result.histories + 1) * pages);
      const size_t cost = history_bytes + (next - result.slots) * state_bytes;
      if (cost > available) break;
      available -= cost;
      result.spare_bytes -= cost;
      ++result.histories;
      result.slots = next;
    }
    return result;
  }
};

}  // namespace dgpp
