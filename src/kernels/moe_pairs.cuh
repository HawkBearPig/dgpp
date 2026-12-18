#pragma once

#include "models/moe.hpp"

namespace dgpp::moe_pair {

// Each block reads one pair descriptor. The slots may belong to
// nonadjacent tokens after sorting. Only the first expert ID is needed.
struct Tile {
  int slots[2];
  const MoeExpertView* expert;
};

template <int Slots, bool Shared = false>
__device__ inline Tile tile_at(int item, const int32_t* ids, const MoeExpertView* views,
                               int shared_view_base = -1) {
  const int first = item & 0xffff;
  const int second = (item >> 16) - 1;
  if constexpr (Shared) {
    if (first % Slots == Slots - 1) return {{first, second}, views + shared_view_base};
  }
  const int id = ids[first - first / Slots];  // ids omits each shared slot
  return {{first, second}, views + 3 * id};
}

}  // namespace dgpp::moe_pair
