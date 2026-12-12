#pragma once
// Host choices for EXL3 expert products. The slot kernels stream the
// weights of one expert run. The grouped kernels choose a row tile for
// each segment. Both choices preserve the order of the products.
#include <stdexcept>

namespace dgpp {

struct Exl3MoePolicy {
  static constexpr int kDefaultStageCap = 8;
  static constexpr int kDefaultWideMinRows = 65;
  static constexpr int kWideRows = 128;
  int up_stages = kDefaultStageCap;
  int down_stages = kDefaultStageCap;
  int wide_min_rows = kDefaultWideMinRows;  // zero disables wide tiles

  bool operator==(const Exl3MoePolicy&) const = default;

  static constexpr bool valid_cap(int cap) { return cap == 8 || cap == 4 || cap == 3; }
  void validate() const {
    if (!valid_cap(up_stages) || !valid_cap(down_stages))
      throw std::invalid_argument("EXL3 slot stage caps must be 3, 4 or 8");
    if (wide_min_rows < 0 || wide_min_rows > kWideRows)
      throw std::invalid_argument("EXL3 grouped wide tile threshold must be in 0..128");
  }
  bool use_wide(int rows) const { return wide_min_rows > 0 && rows >= wide_min_rows; }
};

}  // namespace dgpp
