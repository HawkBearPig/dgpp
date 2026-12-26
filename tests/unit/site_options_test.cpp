#include "common/test.hpp"
#include "net/site_options.hpp"

#include <optional>

namespace {
struct SavedEnvironment {
  const char* key;
  std::optional<std::string> previous;
  SavedEnvironment(const char* name, const char* value) : key(name) {
    if (const char* old = std::getenv(key)) previous = old;
    ::setenv(key, value, 1);
  }
  ~SavedEnvironment() {
    if (previous) ::setenv(key, previous->c_str(), 1);
    else ::unsetenv(key);
  }
};
}

DGPP_TEST(site_options_preserve_explicit_lane_order_and_gid_mapping) {
  SavedEnvironment devices("DGPP_ROCE_DEVICES", "nic_b  nic_a");
  SavedEnvironment indices("DGPP_ROCE_GID_INDICES", "5 3");
  const auto lanes = dgpp::net::configured_lane_devices();
  if (lanes != std::vector<std::string>{"nic_b", "nic_a"} ||
      dgpp::net::configured_gid_index("nic_b") != 5 ||
      dgpp::net::configured_gid_index("nic_a") != 3)
    throw std::runtime_error("explicit lane order or GID mapping changed");
}

DGPP_TEST(site_options_reject_invalid_gid_mapping) {
  SavedEnvironment devices("DGPP_ROCE_DEVICES", "nic_a nic_b");
  for (const char* value : {"1", "256 3", "3x 4", "-1 2"}) {
    SavedEnvironment indices("DGPP_ROCE_GID_INDICES", value);
    bool rejected = false;
    try { (void)dgpp::net::configured_gid_index("nic_a"); }
    catch (const std::exception&) { rejected = true; }
    if (!rejected) throw std::runtime_error("invalid GID mapping accepted");
  }
  SavedEnvironment indices("DGPP_ROCE_GID_INDICES", "");
  if (dgpp::net::configured_gid_index("nic_a") != -1)
    throw std::runtime_error("unset GID indices must request automatic selection");
}

DGPP_TEST(site_options_parse_peer_devices) {
  using dgpp::net::PeerDevice;
  if (dgpp::net::parse_peer_devices(" 2=nic_b@5  3=nic_a ") !=
          std::vector<PeerDevice>{{2, "nic_b", 5}, {3, "nic_a", -1}} ||
      !dgpp::net::parse_peer_devices("").empty())
    throw std::runtime_error("peer device entries changed");
  // Two lanes: an entry names a device for each, in lane order.
  if (dgpp::net::parse_peer_devices("2=nic_b@5,nic_d@4 3=nic_a,nic_c") !=
      std::vector<PeerDevice>{{2, "nic_b", 5, 0}, {2, "nic_d", 4, 1}, {3, "nic_a", -1, 0}, {3, "nic_c", -1, 1}})
    throw std::runtime_error("peer device entries for two lanes changed");
  for (const char* value : {"2", "=nic_a", "x=nic_a", "-1=nic_a", "2=", "2=@5", "2=nic_a@",
                            "2=nic_a@256", "2=nic_a@x", "2=nic_a 2=nic_b", "2=nic_a,", "2=,nic_a",
                            "2=nic_a,nic_b@", "2=nic_a@3,nic_a@4", "2=nic_a,nic_c 2=nic_b,nic_d"}) {
    std::string message;
    try {
      (void)dgpp::net::parse_peer_devices(value);
    } catch (const std::invalid_argument& error) {
      message = error.what();
    }
    if (message.find("DGPP_ROCE_PEER_DEVICES") == std::string::npos)
      throw std::runtime_error(
          std::string("invalid peer device entry accepted or its error names no setting: ") +
          value);
  }
  SavedEnvironment configured("DGPP_ROCE_PEER_DEVICES", "1=nic_a");
  if (dgpp::net::configured_peer_devices() != "1=nic_a")
    throw std::runtime_error("the peer device setting was not read");
}

DGPP_TEST(site_options_peer_devices_must_fit_the_world) {
  const auto peers = dgpp::net::parse_peer_devices("2=nic_b");
  if (!dgpp::net::peer_devices_error(peers, 4, 1, 1).empty() ||
      !dgpp::net::peer_devices_error({}, 4, 1, 2).empty())
    throw std::runtime_error("a valid peer device map was refused");
  const auto both_lanes = dgpp::net::parse_peer_devices("2=nic_b,nic_d");
  if (!dgpp::net::peer_devices_error(both_lanes, 4, 1, 2).empty() ||
      dgpp::net::peer_devices_error(both_lanes, 4, 1, 1).empty() ||
      dgpp::net::peer_devices_error(dgpp::net::parse_peer_devices("0=nic_a 2=nic_b,nic_d"), 4, 1, 2).empty())
    throw std::runtime_error("a listed peer must have a device for each lane");
  // One device for two lanes, a rank outside the world, and the node's own rank.
  struct World {
    int size, rank;
    size_t lanes;
  };
  for (const World& world : {World{4, 1, 2}, World{2, 1, 1}, World{4, 2, 1}})
    if (dgpp::net::peer_devices_error(peers, world.size, world.rank, world.lanes)
            .find("DGPP_ROCE_PEER_DEVICES") == std::string::npos)
      throw std::runtime_error("a peer device map that does not fit the world was accepted");
}
