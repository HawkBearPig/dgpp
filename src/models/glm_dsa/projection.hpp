#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace dgpp {
// Widen the signed codes to a byte once on load. Preserve every
// original group and scale. No further quantization or fitting.
inline void glm_pack_groups(uint8_t* dst, const uint8_t* planes, int groups, int bits) {
  if (bits != 6 && bits != 7) throw std::invalid_argument("GLM projection bit width");
  for (int g = 0; g < groups; ++g, planes += bits * 16, dst += 128) {
    for (int j = 0; j < 128; ++j) dst[j] = 1 - (1 << (bits - 1));
    for (int b = 0; b < bits; ++b)
      for (int j = 0; j < 128; ++j) dst[j] += ((planes[b * 16 + j / 8] >> (j % 8)) & 1) << b;
  }
}
}  // namespace dgpp
