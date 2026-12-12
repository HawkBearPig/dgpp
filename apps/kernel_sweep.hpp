#pragma once
// Offline candidate schedules shared by forward harnesses. The caller
// installs each policy on a drained model before recapturing its graphs.
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/exl3_moe_policy.hpp"
#include "kernels/l2_prefetch.hpp"

namespace dgpp::tuning {

enum class Sweep { None, Prefetch, Exl3Slots, Exl3Groups, Decode };

inline const char* sweep_tag(Sweep mode) {
  switch (mode) {
    case Sweep::Prefetch: return "PREFETCH";
    case Sweep::Exl3Slots: return "EXL3_SLOTS";
    case Sweep::Exl3Groups: return "EXL3_GROUPS";
    case Sweep::Decode: return "DECODE";
    default: return "";
  }
}

struct Policy {
  PrefetchRate attention = PrefetchRate::Light, ffn = PrefetchRate::Light;
  PrefetchRate layer = PrefetchRate::Light;
  int boundary_mib = 20;
  Exl3MoePolicy exl3;

  bool operator==(const Policy&) const = default;
  std::string fields(Sweep mode) const {
    if (mode == Sweep::Exl3Groups) return std::to_string(exl3.wide_min_rows);
    if (mode == Sweep::Exl3Slots) return std::to_string(exl3.up_stages) + " " + std::to_string(exl3.down_stages);
    std::string rates = std::string(l2_prefetch_rate_name(attention)) + " " + l2_prefetch_rate_name(ffn);
    if (mode == Sweep::Decode)
      return rates + " " + l2_prefetch_rate_name(layer) + " " + std::to_string(boundary_mib) + " " +
             fields(Sweep::Exl3Slots);
    return rates;
  }
};

inline int policy_number(const std::string& s) {
  if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("expected a nonnegative integer in tuning policy");
  return std::stoi(s);
}

// A 16-run orthogonal array over GF(4). Each pair of columns out of
// a, b, a+b, a+2b, a+3b has all 16 combinations. The last column
// chooses a stage pair. The slots grid covers the remaining cap pairs.
// No inference about individual effects is made from these joint trials.
inline std::string decode_grid() {
  constexpr int twice[] = {0, 2, 3, 1};  // multiplication by x modulo x^2+x+1
  constexpr const char* rates[] = {"light", "off", "medium", "full"};
  constexpr int budgets[] = {20, 4, 8, 12};
  constexpr const char* stages[] = {"8/8", "3/4", "4/3", "4/4"};
  std::string list;
  for (int i = 0; i < 16; ++i) {
    const int a = (i / 4) ^ 1, b = i % 4;
    if (i) list += ',';
    list += std::string(rates[a]) + "/" + rates[b] + "/" + rates[a ^ b] + "/" +
            std::to_string(budgets[a ^ twice[b]]) + "/" + stages[a ^ twice[b] ^ b];
  }
  return list;
}

// Enumerate discrete launch settings. Row thresholds are a sampled
// range around the 64-row tile boundary, plus the two extreme policies.
inline std::string discovery_grid(Sweep mode) {
  if (mode == Sweep::Decode) return decode_grid();
  if (mode == Sweep::Exl3Groups) return "0,1,32,48,64,65,80,96,128";
  std::vector<std::string> choices;
  if (mode == Sweep::Exl3Slots) choices = {"3", "4", "8"};
  else choices = {"off", "light", "medium", "full"};
  std::string list;
  for (const auto& a : choices) {
    for (const auto& b : choices) {
      if (!list.empty()) list += ',';
      list += a + "/" + b;
    }
  }
  return list;
}

// Build a finite rank-independent schedule
// before allocating the model or bringing up the fabric.
inline std::vector<Policy> sweep_policies(Sweep mode, const std::string& list, Policy control, int rounds = 0) {
  if (mode == Sweep::None) {
    if (rounds) throw std::invalid_argument("--discovery-rounds requires a tuning sweep");
    return {};
  }
  if (rounds && (rounds < 3 || rounds > 16))
    throw std::invalid_argument("discovery requires 3 to 16 rounds");
  if (!rounds && list == "grid")
    throw std::invalid_argument("grid requires --discovery-rounds");
  if (list.empty() || list.back() == ',') throw std::invalid_argument("empty tuning policy");
  std::vector<Policy> result;
  if (!rounds) result.push_back(control);
  std::stringstream ss(list == "grid" ? discovery_grid(mode) : list);
  std::string entry;
  while (std::getline(ss, entry, ',')) {
    if (result.size() >= 16) throw std::invalid_argument("at most 16 distinct tuning policies including any control");
    Policy p = control;
    if (mode == Sweep::Exl3Groups) {
      p.exl3.wide_min_rows = policy_number(entry);
      p.exl3.validate();
    } else if (mode == Sweep::Decode) {
      std::istringstream parts(entry);
      std::vector<std::string> values;
      for (std::string v; std::getline(parts, v, '/');) values.push_back(v);
      if (values.size() != 6 || entry.back() == '/')
        throw std::invalid_argument("expected attention/ffn/layer/boundary_MiB/up/down");
      p.attention = l2_prefetch_rate(values[0]);
      p.ffn = l2_prefetch_rate(values[1]);
      p.layer = l2_prefetch_rate(values[2]);
      p.boundary_mib = policy_number(values[3]);
      if (p.boundary_mib > 64) throw std::invalid_argument("boundary window must be 0..64 MiB");
      p.exl3.up_stages = policy_number(values[4]);
      p.exl3.down_stages = policy_number(values[5]);
      p.exl3.validate();
    } else {
      const auto sep = entry.find('/');
      if (sep == std::string::npos) throw std::invalid_argument("expected a tuning pair separated by /");
      if (mode == Sweep::Exl3Slots) {
        p.exl3.up_stages = policy_number(entry.substr(0, sep));
        p.exl3.down_stages = policy_number(entry.substr(sep + 1));
        p.exl3.validate();
      } else {
        p.attention = l2_prefetch_rate(entry.substr(0, sep));
        p.ffn = l2_prefetch_rate(entry.substr(sep + 1));
      }
    }
    if (std::find(result.begin(), result.end(), p) != result.end())
      throw std::invalid_argument("duplicate tuning policy or explicit control in candidate list");
    result.push_back(p);
  }
  if (!rounds) {
    result.push_back(control);
    return result;
  }
  // Discovery uses exactly the listed policies. In each round walk
  // +0,+1,-1,+2,-2,... from a different starting index. Over N rounds
  // each of N policies occupies each position once, including first.
  const int n = static_cast<int>(result.size());
  if (n < 2) throw std::invalid_argument("discovery needs at least two distinct policies");
  std::vector<Policy> schedule;
  schedule.reserve(static_cast<size_t>(n * rounds));
  for (int r = 0; r < rounds; ++r) {
    const int start = rounds < n ? r * n / rounds : r % n;
    for (int i = 0; i < n; ++i) {
      const int step = i % 2 ? (i + 1) / 2 : -i / 2;
      schedule.push_back(result[static_cast<size_t>((n + start + step) % n)]);
    }
  }
  return schedule;
}

}  // namespace dgpp::tuning
