#pragma once
// Local RoCE device selection shared by serving, probes and loopback tests.
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgpp::net {

inline std::vector<std::string> words(const std::string& value) {
  std::istringstream input(value);
  std::vector<std::string> result;
  for (std::string word; input >> word;) result.push_back(word);
  return result;
}

inline std::vector<std::string> configured_lane_devices() {
  if (const char* value = std::getenv("DGPP_ROCE_DEVICES"); value && *value)
    return words(value);
  // Sorted active Ethernet/RoCE devices. Explicit configuration is preferable
  // on hosts with multiple fabrics or unused-but-active ports.
  std::vector<std::string> devices;
  std::error_code error;
  for (const auto& device : std::filesystem::directory_iterator("/sys/class/infiniband", error)) {
    for (const auto& port : std::filesystem::directory_iterator(device.path() / "ports", error)) {
      if (port.path().filename() != "1") continue;
      std::string state, layer;
      std::ifstream(port.path() / "state") >> state;
      std::ifstream(port.path() / "link_layer") >> layer;
      if (state == "4:" && layer == "Ethernet") {
        devices.push_back(device.path().filename().string());
        break;
      }
    }
  }
  std::sort(devices.begin(), devices.end());
  return devices;
}

inline int configured_gid_index(const std::string& device) {
  const char* value = std::getenv("DGPP_ROCE_GID_INDICES");
  if (!value || !*value) return -1;
  const auto indices = words(value);
  const auto devices = configured_lane_devices();
  if (indices.size() != devices.size())
    throw std::invalid_argument("DGPP_ROCE_GID_INDICES must match DGPP_ROCE_DEVICES");
  for (size_t i = 0; i < devices.size(); ++i) {
    if (devices[i] != device) continue;
    size_t used = 0;
    const int index = std::stoi(indices[i], &used);
    if (used != indices[i].size() || index < 0 || index > 255)
      throw std::invalid_argument("RoCE GID index must be in [0, 255]");
    return index;
  }
  return -1;
}

// For nodes cabled straight to each other, without a switch. A node with a
// neighbour on each of its ports cannot reach both through one device, so it
// is told which device to use for which peer, one for each lane. Peers without
// a PeerDevice use the lane devices.
struct PeerDevice {
  int rank = -1;
  std::string device;
  int gid_index = -1;  // -1: chosen the same way as for a lane device
  size_t lane = 0;

  bool operator==(const PeerDevice&) const = default;
};

// Reads DGPP_ROCE_PEER_DEVICES: RANK=DEVICE[@GID] entries separated by
// spaces, for example "3=rocep1s0f0@5". With two lanes an entry names both
// devices in lane order: "3=rocep1s0f0@5,roceP2p1s0f0@5". The result has one
// PeerDevice for each device.
inline std::vector<PeerDevice> parse_peer_devices(const std::string& value) {
  // Digits only: std::stoi on its own would also take "+3", " 3" and "3x".
  const auto number = [](const std::string& text, int limit) {
    if (text.empty() || text.size() > 3 ||
        !std::all_of(text.begin(), text.end(),
                     [](unsigned char c) { return c >= '0' && c <= '9'; }))
      return -1;
    const int parsed = std::stoi(text);
    return parsed <= limit ? parsed : -1;
  };
  std::vector<PeerDevice> peers;
  for (const std::string& entry : words(value)) {
    const auto invalid = [&entry](const std::string& reason) {
      return std::invalid_argument("DGPP_ROCE_PEER_DEVICES entry '" + entry + "' " + reason +
                                   "; expected RANK=DEVICE[@GID][,DEVICE[@GID]]");
    };
    const size_t equals = entry.find('=');
    if (equals == std::string::npos) throw invalid("has no '='");
    const int rank = number(entry.substr(0, equals), 255);
    if (rank < 0) throw invalid("has an invalid peer rank");
    if (std::any_of(peers.begin(), peers.end(),
                    [rank](const PeerDevice& other) { return other.rank == rank; }))
      throw invalid("repeats a peer rank");
    const size_t first = peers.size();
    for (size_t begin = equals + 1, end = 0; end != std::string::npos; begin = end + 1) {
      end = entry.find(',', begin);
      PeerDevice peer;
      peer.rank = rank;
      peer.lane = peers.size() - first;
      peer.device = entry.substr(begin, end == std::string::npos ? end : end - begin);
      if (const size_t at = peer.device.find('@'); at != std::string::npos) {
        peer.gid_index = number(peer.device.substr(at + 1), 255);
        if (peer.gid_index < 0) throw invalid("has a GID index outside [0, 255]");
        peer.device.resize(at);
      }
      if (peer.device.empty()) throw invalid("names no device");
      if (std::any_of(peers.begin() + static_cast<std::ptrdiff_t>(first), peers.end(),
                      [&peer](const PeerDevice& other) { return other.device == peer.device; }))
        throw invalid("uses one device for two lanes");
      peers.push_back(std::move(peer));
    }
  }
  return peers;
}

// What is wrong with `peers` for this rank, or "" when nothing is. A listed
// peer needs a device for each lane.
inline std::string peer_devices_error(const std::vector<PeerDevice>& peers, int world_size,
                                      int my_rank, size_t lanes) {
  for (const PeerDevice& peer : peers) {
    if (peer.rank >= world_size || peer.rank == my_rank)
      return "DGPP_ROCE_PEER_DEVICES names rank " + std::to_string(peer.rank) +
             ", which is not a peer of rank " + std::to_string(my_rank) + " in a world of " +
             std::to_string(world_size);
    const auto named = static_cast<size_t>(
        std::count_if(peers.begin(), peers.end(),
                      [&peer](const PeerDevice& other) { return other.rank == peer.rank; }));
    if (named != lanes)
      return "DGPP_ROCE_PEER_DEVICES names " + std::to_string(named) + " device(s) for rank " +
             std::to_string(peer.rank) + ", and " + std::to_string(lanes) +
             " lane device(s) are configured";
  }
  return "";
}

inline std::string configured_peer_devices() {
  const char* value = std::getenv("DGPP_ROCE_PEER_DEVICES");
  return value ? value : "";
}

}  // namespace dgpp::net
