#include "common/test.hpp"
#include "net/bus_types.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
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
  // A chain 0 - 1 - 2 - 3 - 4: end ranks have all four peers behind one port.
  const auto chain5 = table(5, [](int rank, int peer) {
    if (rank == 0 || rank == 4) return 10 + rank;
    return 10 * (rank + 1) + (peer < rank ? 0 : 1);
  });
  // A ring 0 - 1 - 2 - 3 - 4 - 0: every rank has two clockwise peers on one port
  // and two counter-clockwise peers on the other.
  const auto ring5 = table(5, [](int rank, int peer) {
    const int cw = (peer - rank + 5) % 5;
    return 10 * (rank + 1) + (cw <= 2 ? 0 : 1);
  });
  if (bus_busiest_device_peers(switched.data(), switched.size()) != 3 ||
      bus_busiest_device_peers(chain.data(), chain.size()) != 3 ||
      bus_busiest_device_peers(ring.data(), ring.size()) != 2 ||
      bus_busiest_device_peers(triangle.data(), triangle.size()) != 1 ||
      bus_busiest_device_peers(chain5.data(), chain5.size()) != 4 ||
      bus_busiest_device_peers(ring5.data(), ring5.size()) != 2)
    throw std::runtime_error("the peers behind the busiest device were miscounted");
  if (!dgpp::net::bus_world_is_split(ring.data(), ring.size()) ||
      !dgpp::net::bus_world_is_split(chain5.data(), chain5.size()) ||
      !dgpp::net::bus_world_is_split(ring5.data(), ring5.size()))
    throw std::runtime_error("a ring or chain was not read as a world without a switch");
}

DGPP_TEST(bus_derived_bulk_pace_follows_the_layout_without_a_switch) {
  using dgpp::net::bus_derived_bulk_pace_gbps;
  // Behind a switch: the port rate over the inbound queue pairs, at 85 %.
  if (bus_derived_bulk_pace_gbps(200.0, 4, 2, 0) != 200.0 / 6 * 0.85 ||
      bus_derived_bulk_pace_gbps(200.0, 4, 1, 0) != 200.0 / 3 * 0.85 ||
      bus_derived_bulk_pace_gbps(200.0, 5, 1, 0) != 200.0 / 4 * 0.85 ||
      bus_derived_bulk_pace_gbps(100.0, 2, 1, 0) != 100.0 / 1 * 0.85)
    throw std::runtime_error("the derived pace behind a switch changed");
  // Without one, a chain of four has three peers behind an end node's port: a lane paces as one of two.
  if (bus_derived_bulk_pace_gbps(200.0, 4, 1, 3) != bus_derived_bulk_pace_gbps(200.0, 4, 2, 0))
    throw std::runtime_error("a chain of four must pace a lane as one of two");
  // A closed ring of four or five puts three QPs per direction on a cable
  // (one adjacent pair plus two forwarded 2-hop pairs): 28.3 Gb/s at 200 Gb/s.
  if (bus_derived_bulk_pace_gbps(200.0, 4, 1, 2) != 200.0 / 6 * 0.85 ||
      bus_derived_bulk_pace_gbps(200.0, 5, 1, 2) != 200.0 / 6 * 0.85)
    throw std::runtime_error("a ring of four or five must pace for the three-QP cable cut");
  // A closed ring of six carries up to six QPs per direction on a cable (14.2 Gb/s at 200 Gb/s).
  if (bus_derived_bulk_pace_gbps(200.0, 6, 1, 3) != 200.0 / 12 * 0.85)
    throw std::runtime_error("a ring of six must pace for the six-QP cable cut");
  // A chain of five carries a 6-QP bisection cut through the center card (14.2 Gb/s at 200 Gb/s).
  if (bus_derived_bulk_pace_gbps(200.0, 5, 1, 4) != 200.0 / 12 * 0.85)
    throw std::runtime_error("a chain of five must pace for the six-QP center bisection cut");
  // A device with one peer keeps the pace of two, as a triangle did before.
  if (bus_derived_bulk_pace_gbps(200.0, 3, 1, 1) != 200.0 / 4 * 0.85)
    throw std::runtime_error("a device with one peer must pace as one of two");
}

DGPP_TEST(bus_two_lane_ring_paces_like_one_lane) {
  using namespace dgpp::net;
  // A ring 0 - 1 - 2 - 3 - 0 on two lanes, where an opposite pair goes round one way on
  // the first lane and the other way on the second.
  std::vector<BusRankExchange> ring(4);
  std::vector<int> cable_qps(4);  // clockwise, out of rank r
  for (int r = 0; r < 4; ++r) {
    ring[static_cast<size_t>(r)].lane_count = 2;
    for (int peer = 0; peer < 4; ++peer)
      for (size_t lane = 0; peer != r && lane < 2; ++lane) {
        const int hops = (peer - r + 4) % 4;
        const bool clockwise = hops == 1 || (hops == 2 && (lane == 0) == (r < peer));
        if (clockwise)
          for (int i = 0; i < hops; ++i) ++cable_qps[static_cast<size_t>((r + i) % 4)];
        ring[static_cast<size_t>(r)].peers[bus_peer_index(peer, r)][lane].gid[15] =
            static_cast<uint8_t>(1 + 4 * r + 2 * static_cast<int>(lane) + (clockwise ? 1 : 0));
      }
  }
  if (!bus_world_is_split(ring.data(), ring.size()) || bus_busiest_device_peers(ring.data(), ring.size()) != 2)
    throw std::runtime_error("a two-lane ring was misread");
  const double pace = bus_derived_bulk_pace_gbps(200.0, 4, 2, 2);
  if (pace != bus_derived_bulk_pace_gbps(200.0, 4, 1, 2))
    throw std::runtime_error("the second lane brings its own share of the port and must not change the pace");
  for (const int qps : cable_qps)
    if (qps != 4 || qps * pace > 0.85 * 200.0)
      throw std::runtime_error("the two-lane ring overruns a cable");
}

DGPP_TEST(bus_opposite_nodes_of_a_two_lane_ring_relay_through_the_one_between) {
  using namespace dgpp::net;
  // `order` is the cable order. An opposite pair goes round one way on the first lane and
  // the other way on the second.
  const auto ring_table = [](const std::vector<int>& order, size_t lanes, uint32_t relay_qpn) {
    std::vector<BusRankExchange> ring(4);
    for (int i = 0; i < 4; ++i) {
      const int rank = order[static_cast<size_t>(i)];
      BusRankExchange& frame = ring[static_cast<size_t>(rank)];
      frame.lane_count = static_cast<uint8_t>(lanes);
      for (int hops = 1; hops < 4; ++hops) {
        const int peer = order[static_cast<size_t>((i + hops) % 4)];
        for (size_t lane = 0; lane < lanes; ++lane) {
          const bool clockwise = hops == 1 || (hops == 2 && (lane == 0) == (i < 2));
          BusLaneEndpoint& end = frame.peers[bus_peer_index(peer, rank)][lane];
          end.gid[15] = static_cast<uint8_t>(1 + 4 * rank + 2 * static_cast<int>(lane) + (clockwise ? 1 : 0));
          end.relay_qpn = relay_qpn;
        }
      }
    }
    return ring;
  };
  for (const std::vector<int>& order : {std::vector<int>{0, 1, 2, 3}, std::vector<int>{0, 2, 1, 3}}) {
    const auto ring = ring_table(order, 2, 7);
    const auto at = [&](int i) { return order[static_cast<size_t>(i % 4)]; };
    for (int i = 0; i < 4; ++i)
      for (size_t lane = 0; lane < 2; ++lane) {
        if (bus_relay_rank(ring.data(), 4, at(i), at(i + 1), lane) != -1 ||
            bus_relay_rank(ring.data(), 4, at(i + 1), at(i), lane) != -1)
          throw std::runtime_error("neighbours must not relay");
        // Both ends must name the same rank, or a queue pair waits for one that never answers.
        const int between = (lane == 0) == (i < 2) ? at(i + 1) : at(i + 3);
        if (bus_relay_rank(ring.data(), 4, at(i), at(i + 2), lane) != between ||
            bus_relay_rank(ring.data(), 4, at(i + 2), at(i), lane) != between)
          throw std::runtime_error("opposite nodes relay through the wrong rank");
      }
  }
  // One lane, or a rank that offers no relay queue pair: the card forwards as before.
  const auto one_lane = ring_table({0, 1, 2, 3}, 1, 7);
  const auto no_offer = ring_table({0, 1, 2, 3}, 2, 0);
  // Behind a switch each rank has one device a lane for everyone.
  std::vector<BusRankExchange> switched(4);
  for (int r = 0; r < 4; ++r) {
    switched[static_cast<size_t>(r)].lane_count = 2;
    for (auto& peer : switched[static_cast<size_t>(r)].peers)
      for (size_t lane = 0; lane < 2; ++lane) {
        peer[lane].gid[15] = static_cast<uint8_t>(1 + 2 * r + static_cast<int>(lane));
        peer[lane].relay_qpn = 7;
      }
  }
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b)
      if (a != b && (bus_relay_rank(one_lane.data(), 4, a, b, 0) != -1 || bus_relay_rank(no_offer.data(), 4, a, b, 0) != -1 ||
                     bus_relay_rank(switched.data(), 4, a, b, 0) != -1))
        throw std::runtime_error("only a two-lane ring relays");
}

DGPP_TEST(bus_relay_requires_a_complete_ring_on_both_lanes) {
  using namespace dgpp::net;
  // All five partitions of three peers by local GID, independently for
  // each of four ranks on each lane. Include switches, partial overrides,
  // chains, and inconsistent routes across lanes.
  constexpr uint8_t groups[5][3] = {{0, 0, 0}, {0, 0, 1}, {0, 1, 0}, {0, 1, 1}, {0, 1, 2}};
  BusRankExchange ranks[4]{};
  for (auto& rank : ranks) rank.lane_count = 2;
  int valid = 0;
  for (int layout = 0; layout < 390625; ++layout) {  // 5^8
    int code = layout;
    for (auto& rank : ranks)
      for (size_t l = 0; l < 2; ++l) {
        for (size_t p = 0; p < 3; ++p) {
          rank.peers[p][l].gid[15] = groups[code % 5][p];
          rank.peers[p][l].relay_qpn = static_cast<uint32_t>(1 + p);
        }
        code /= 5;
      }
    int pairs = 0;
    bool used[4]{};
    for (int a = 0; a < 4; ++a)
      for (int b = a + 1; b < 4; ++b) {
        const int first = bus_relay_rank(ranks, 4, a, b, 0);
        const int second = bus_relay_rank(ranks, 4, a, b, 1);
        if (first < 0 && second < 0) continue;
        if (first < 0 || second < 0 || used[a] || used[b] ||
            first != bus_relay_rank(ranks, 4, b, a, 0) || second != bus_relay_rank(ranks, 4, b, a, 1))
          throw std::runtime_error("inconsistent or overlapping relay pairs");
        used[a] = used[b] = true;
        ++pairs;
      }
    if (pairs == 1) throw std::runtime_error("partial topology enabled the relay");
    if (pairs == 2) ++valid;
  }
  // Three matchings, with two possible intermediates per pair and lane.
  if (valid != 3 * 2 * 2 * 2 * 2) throw std::runtime_error("unexpected number of two-lane rings");
}

DGPP_TEST(bus_relayed_rows_travel_in_pieces_that_fit_a_slot) {
  using dgpp::net::bus_relay_piece;
  constexpr uint32_t slot = 262144;
  for (const uint32_t bytes : {512u, 32768u, 73728u, 101888u, 524288u, 1690624u}) {
    const uint32_t piece = bus_relay_piece(bytes, slot);
    if (piece == 0 || piece > slot || piece % 512 != 0) throw std::runtime_error("a piece does not fit a relay slot");
    // A relay has 64 slots a direction, and two generations can overlap in it.
    if ((bytes + piece - 1) / piece > 8) throw std::runtime_error("a row takes too many relay slots");
  }
  if (bus_relay_piece(1690624, 65536) != 65536) throw std::runtime_error("a short slot must bound the piece");
}

DGPP_TEST(bus_relay_row_limit_reserves_room_for_all_outstanding_posts) {
  using namespace dgpp::net;
  if (bus_relay_row_limit(64, 8, 1024) >= kBusRelayRowBytes ||
      bus_relay_row_limit(262144, 32, 1024) < 1690624 || bus_relay_row_limit(262144, 32, 64) != 0)
    throw std::runtime_error("unsafe relay limit or unexpected fallback on ordinary slots");
  for (size_t slot : {64u, 576u, 4096u, 16384u, 65536u, 262144u}) {
    for (int depth : {256, 768, 1024, 2048}) {
      const size_t limit = bus_relay_row_limit(slot, 32, depth);
      for (size_t run = kBusRelayRowBytes; run <= limit; run += 512 * 7) {
        for (uint32_t parts = 1; parts <= kBusFlagMaxParts; ++parts) {
          const uint32_t bytes = static_cast<uint32_t>((run / 512 + parts - 1) / parts * 512);
          const uint32_t piece = bus_relay_piece(bytes, static_cast<uint32_t>(slot));
          const size_t pieces = parts * ((bytes + piece - 1) / piece);
          if (2 * (32 + kBusWriteRing * pieces) > static_cast<size_t>(depth))
            throw std::runtime_error("a full write ring would exceed the send queue");
        }
      }
    }
  }
}

DGPP_TEST(bus_ring_pace_covers_every_shortest_path_routing) {
  for (const int world : {4, 5, 6}) {
    // Each opposite pair on an even ring can choose either path. Both
    // directions of the pair must traverse the same cables.
    const int ties = world % 2 == 0 ? world / 2 : 0;
    double peak_gbps = 0;
    for (int mask = 0; mask < (1 << ties); ++mask) {
      std::vector<int> cable_qps(world);
      const auto ring = table(world, [&](int rank, int peer) {
        const int hops = (peer - rank + world) % world;
        bool clockwise = 2 * hops < world;
        if (2 * hops == world) {
          const bool lower_clockwise = (mask & (1 << std::min(rank, peer))) != 0;
          clockwise = (rank < peer) == lower_clockwise;
        }
        // Count one direction. The reverse sends have identical loads.
        if (clockwise)
          for (int i = 0; i < hops; ++i) ++cable_qps[(rank + i) % world];
        return 2 * rank + (clockwise ? 1 : 0);
      });
      if (!dgpp::net::bus_world_is_split(ring.data(), ring.size()))
        throw std::runtime_error("a ring must be detected as a split world");
      const size_t peers = dgpp::net::bus_busiest_device_peers(ring.data(), ring.size());
      const double pace = dgpp::net::bus_derived_bulk_pace_gbps(200.0, world, 1, peers);
      for (const int qps : cable_qps) peak_gbps = std::max(peak_gbps, qps * pace);
    }
    // The worst routing should fill 85% of one 100 Gb/s function.
    if (std::abs(peak_gbps - 85.0) > 1e-9)
      throw std::runtime_error("pace missed the busiest cable on a ring of " + std::to_string(world));
  }
}
