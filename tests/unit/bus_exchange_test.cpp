#include "common/test.hpp"
#include "net/bus_types.hpp"

#include <stdexcept>
#include <vector>

namespace {
// A world's rendezvous table in which every rank uses device `gid(rank, peer)`
// for each peer.
template <typename Gid>
std::vector<dgpp::net::BusRankExchange> table(int world, Gid gid) {
  std::vector<dgpp::net::BusRankExchange> ranks(static_cast<size_t>(world));
  for (int r = 0; r < world; ++r) {
    ranks[static_cast<size_t>(r)].rank = r;
    ranks[static_cast<size_t>(r)].lane_count = 1;
    ranks[static_cast<size_t>(r)].peer_count = static_cast<uint8_t>(world - 1);
    for (int peer = 0; peer < world; ++peer)
      if (peer != r)
        ranks[static_cast<size_t>(r)].peers[dgpp::net::bus_peer_index(peer, r)][0].gid[15] =
            static_cast<uint8_t>(gid(r, peer));
  }
  return ranks;
}
}  // namespace

DGPP_TEST(bus_world_behind_a_switch_is_not_split) {
  for (const int world : {2, 3, 4}) {
    const auto ranks = table(world, [](int rank, int) { return 10 + rank; });
    if (dgpp::net::bus_world_is_split(ranks.data(), ranks.size()))
      throw std::runtime_error("one device a rank was read as a world without a switch");
  }
}

DGPP_TEST(bus_world_without_a_switch_is_split_on_every_rank) {
  // A chain 0 - 1 - 2 - 3: the middle ranks reach one neighbour through
  // their other port. The end ranks have one device and still share the table.
  const auto chain = table(4, [](int rank, int peer) {
    if (rank == 1 && peer == 0) return 20;
    if (rank == 2 && peer == 3) return 30;
    return 10 + rank;
  });
  // A triangle: every rank has a port for each neighbour.
  const auto triangle = table(3, [](int rank, int peer) { return 10 * rank + peer; });
  if (!dgpp::net::bus_world_is_split(chain.data(), chain.size()) ||
      !dgpp::net::bus_world_is_split(triangle.data(), triangle.size()))
    throw std::runtime_error("a rank with a device for one peer was not read as a split world");
  // Two nodes on one cable are a world behind nothing, and need no split.
  const auto pair = table(2, [](int rank, int) { return 10 + rank; });
  if (dgpp::net::bus_world_is_split(pair.data(), pair.size()))
    throw std::runtime_error("two ranks cannot be split");
}

DGPP_TEST(bus_busiest_device_counts_the_peers_behind_one_port) {
  using dgpp::net::bus_busiest_device_peers;
  // Behind a switch every peer sits behind the one device.
  const auto switched = table(4, [](int rank, int) { return 10 + rank; });
  // A chain 0 - 1 - 2 - 3: the end ranks have all three peers behind their one cabled port.
  const auto chain = table(4, [](int rank, int peer) {
    if (rank == 1 && peer == 0) return 20;
    if (rank == 2 && peer == 3) return 30;
    return 10 + rank;
  });
  // A ring 0 - 1 - 2 - 3 - 0, where 0 <-> 2 passes through 1 and 1 <-> 3 through 2:
  // every rank has two peers behind one port and one behind the other.
  const auto ring = table(4, [](int rank, int peer) {
    const bool other_port = (rank == 0 && peer == 3) || (rank == 1 && peer == 0) || (rank == 2 && peer == 3) ||
                            (rank == 3 && peer == 0);
    return 10 * (rank + 1) + (other_port ? 1 : 0);
  });
  const auto triangle = table(3, [](int rank, int peer) { return 10 * rank + peer; });
  if (bus_busiest_device_peers(switched.data(), switched.size()) != 3 ||
      bus_busiest_device_peers(chain.data(), chain.size()) != 3 ||
      bus_busiest_device_peers(ring.data(), ring.size()) != 2 ||
      bus_busiest_device_peers(triangle.data(), triangle.size()) != 1)
    throw std::runtime_error("the peers behind the busiest device were miscounted");
  if (!dgpp::net::bus_world_is_split(ring.data(), ring.size()))
    throw std::runtime_error("a ring was not read as a world without a switch");
}

DGPP_TEST(bus_derived_bulk_pace_follows_the_layout_without_a_switch) {
  using dgpp::net::bus_derived_bulk_pace_gbps;
  // Behind a switch: the port rate over the inbound queue pairs, at 85 %.
  if (bus_derived_bulk_pace_gbps(200.0, 4, 2, 0) != 200.0 / 6 * 0.85 ||
      bus_derived_bulk_pace_gbps(200.0, 4, 1, 0) != 200.0 / 3 * 0.85 ||
      bus_derived_bulk_pace_gbps(100.0, 2, 1, 0) != 100.0 / 1 * 0.85)
    throw std::runtime_error("the derived pace behind a switch changed");
  // Without one, a chain of four has three peers behind an end node's port: a lane paces as one of two.
  if (bus_derived_bulk_pace_gbps(200.0, 4, 1, 3) != bus_derived_bulk_pace_gbps(200.0, 4, 2, 0))
    throw std::runtime_error("a chain of four must pace a lane as one of two");
  // A ring of four has two: half of one function's share each.
  if (bus_derived_bulk_pace_gbps(200.0, 4, 1, 2) != 200.0 / 4 * 0.85)
    throw std::runtime_error("a ring of four must pace two queue pairs a function");
  // A device with one peer keeps the pace of two, as a triangle did before.
  if (bus_derived_bulk_pace_gbps(200.0, 3, 1, 1) != 200.0 / 4 * 0.85)
    throw std::runtime_error("a device with one peer must pace as one of two");
}
