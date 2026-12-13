#pragma once
// Lossless exact_exponents_v1 tables. Each 256-value block starts at a
// byte offset. The exponent codes are read least significant bit first.
// Raw bytes store sign and fraction without rounding, even for FP32.
#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace dgpp {

class ErgoExponentDecoder {
 public:
  static constexpr size_t kBlock = 256;

  ErgoExponentDecoder(std::span<const uint8_t> codes, std::span<const uint8_t> lengths) {
    if (codes.size() != 256 * sizeof(uint64_t) || lengths.size() != 256) fail();
    int next = 1;
    for (int e = 0; e < 256; ++e) {
      const int n = lengths[e];
      if (n == 0) continue;
      uint64_t code;
      std::memcpy(&code, codes.data() + e * sizeof(code), sizeof(code));
      if (n > 55 || (code >> n) != 0) fail();
      int node = 0;
      for (int i = 0; i < n; ++i) {
        auto& child = tree_[node][(code >> i) & 1];
        if (i + 1 == n) {
          if (child != 0) fail();
          child = -1 - e;
        } else {
          if (child == 0) child = next++;
          if (child < 0 || child >= static_cast<int>(tree_.size())) fail();
          node = child;
        }
      }
    }
    // Resolve common codes in one lookup. Longer codes continue at
    // the recorded subtree and never read past the current block.
    for (unsigned prefix = 0; prefix < fast_.size(); ++prefix) {
      int node = 0;
      unsigned n = 0;
      do {
        node = tree_[node][(prefix >> n) & 1];
        ++n;
      } while (node > 0 && n < 8);
      fast_[prefix] = {node, n};
    }
  }

  // offsets contains the whole table. Only decode the rank's vocabulary
  // slice, directly into its preallocated host staging area.
  template <int Bytes>
  size_t decode(std::span<const uint8_t> raw, std::span<const uint8_t> offsets, std::span<const uint8_t> stream,
                size_t first, size_t count, std::span<uint8_t> dst) const {
    static_assert(Bytes == 2 || Bytes == 4);
    if (offsets.size() < 8 || offsets.size() % 4) fail();
    const size_t blocks = offsets.size() / 4 - 1;
    if (first > blocks || count > blocks - first || raw.size() != blocks * kBlock * (Bytes - 1) ||
        dst.size() != count * kBlock * Bytes) fail();
    const auto offset = [&](size_t b) {
      uint32_t pos;
      std::memcpy(&pos, offsets.data() + 4 * b, 4);
      return static_cast<size_t>(pos);
    };
    if (offset(0) != 0 || offset(blocks) != stream.size()) fail();
    size_t start = offset(first);
    for (size_t b = first; b < first + count; ++b) {
      const size_t stop = offset(b + 1);
      if (start >= stop || stop > stream.size()) fail();
      size_t bit = start * 8;
      const size_t end = stop * 8;
      for (size_t j = 0; j < kBlock; ++j) {
        if (bit >= end) fail();
        const size_t pos = bit / 8;
        unsigned word = stream[pos];
        if (pos + 1 < stop) word |= static_cast<unsigned>(stream[pos + 1]) << 8;
        auto [node, used] = fast_[(word >> (bit % 8)) & 255];
        bit += used;
        while (node > 0) {
          if (bit >= end) fail();
          node = tree_[node][(stream[bit / 8] >> (bit % 8)) & 1];
          ++bit;
        }
        if (node == 0 || bit > end) fail();
        const unsigned e = static_cast<unsigned>(-1 - node);
        const uint8_t* r = raw.data() + (b * kBlock + j) * (Bytes - 1);
        uint8_t* d = dst.data() + ((b - first) * kBlock + j) * Bytes;
        if constexpr (Bytes == 4) {
          d[0] = r[0];
          d[1] = r[1];
        }
        d[Bytes - 2] = static_cast<uint8_t>((r[Bytes - 2] & 127) | ((e & 1) << 7));
        d[Bytes - 1] = static_cast<uint8_t>((r[Bytes - 2] & 128) | (e >> 1));
      }
      if (end - bit >= 8 || (bit < end && (stream[stop - 1] >> (bit % 8)) != 0)) fail();
      start = stop;
    }
    return start - offset(first);
  }

 private:
  [[noreturn]] static void fail() { throw std::runtime_error("ergo loader: malformed exact exponent table"); }
  struct Prefix {
    int node;
    unsigned bits;
  };
  std::array<std::array<int, 2>, 512> tree_{};
  std::array<Prefix, 256> fast_{};
};

}  // namespace dgpp
