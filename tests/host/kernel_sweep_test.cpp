// Offline policy schedules. No device, model or fabric is required.
#include <array>
#include <set>
#include <utility>

#include "common/test.hpp"
#include "kernel_sweep.hpp"

namespace {
using namespace dgpp::tuning;

DGPP_TEST(discovery_rotates_positions_without_adding_controls) {
  for (auto [mode, n] : {std::pair{Sweep::Prefetch, 16}, {Sweep::Exl3Slots, 9},
                         {Sweep::Exl3Groups, 9}, {Sweep::Decode, 16}}) {
    for (int rounds : {3, n}) {
      const auto policies = sweep_policies(mode, "grid", {}, rounds);
      if (static_cast<int>(policies.size()) != n * rounds) throw std::runtime_error("wrong grid size");
      std::vector<std::set<std::string>> positions(n);
      for (int r = 0; r < rounds; ++r) {
        std::set<std::string> seen;
        for (int i = 0; i < n; ++i) {
          const auto key = policies[r * n + i].fields(mode);
          if (!seen.insert(key).second || !positions[i].insert(key).second)
            throw std::runtime_error("duplicate policy or position");
        }
        if (!seen.contains(Policy{}.fields(mode))) throw std::runtime_error("serving point absent from grid");
      }
    }
  }
  const auto custom = sweep_policies(Sweep::Exl3Slots, "3/3,4/4", {}, 3);
  if (custom.size() != 6 || std::find(custom.begin(), custom.end(), Policy{}) != custom.end())
    throw std::runtime_error("implicit control during discovery");
}

DGPP_TEST(joint_and_slot_grids_cover_all_decode_pairs) {
  using Values = std::array<int, 6>;
  std::vector<Values> points;
  for (Sweep mode : {Sweep::Decode, Sweep::Exl3Slots}) {
    for (auto p : sweep_policies(mode, "grid", {}, 3)) {
      points.push_back({static_cast<int>(p.attention), static_cast<int>(p.ffn), static_cast<int>(p.layer),
                        p.boundary_mib, p.exl3.up_stages, p.exl3.down_stages});
    }
  }
  constexpr Values levels{4, 4, 4, 4, 3, 3};
  for (size_t i = 0; i < levels.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      std::set<std::pair<int, int>> pairs;
      for (const auto& p : points) pairs.emplace(p[i], p[j]);
      if (static_cast<int>(pairs.size()) != levels[i] * levels[j]) throw std::runtime_error("missing interaction");
    }
  }
}

DGPP_TEST(joint_sweep_validates_explicit_policies) {
  const auto list = sweep_policies(Sweep::Decode, "off/full/medium/12/4/8", {});
  if (list.size() != 3 || list[0] != Policy{} || list[2] != Policy{} ||
      list[1].fields(Sweep::Decode) != "off full medium 12 4 8") throw std::runtime_error("wrong policy");
  for (auto s : {"light/light/light/20/8/8", "light/light/4/8", "off/off/off/65/3/3", "off/light/full/20/5/8",
                 "off/light/full/20/4/8/", "grid"}) {
    try {
      (void)sweep_policies(Sweep::Decode, s, {});
    } catch (const std::invalid_argument&) {
      continue;
    }
    throw std::runtime_error("accepted invalid policy or repeated control");
  }
}
}  // namespace

int main() { return dgpp::test::run_all(); }
