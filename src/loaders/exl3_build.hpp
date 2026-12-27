#pragma once
// Resident EXL3 matrices from a checkpoint's quadruples (models/
// exl3_matrix.hpp: X.trellis / X.suh / X.svh / X.mul1), for the family
// builders on loaders/weight_build.hpp. A rank's slice is a set of output
// row ranges and a set of input column ranges, each whole 128-blocks (the
// two rotations act per block): the n-tiles of the row ranges and the
// k-tiles of the column ranges are re-tiled n-tile-major into the grant in
// range order, with the svh and suh ranges beside them. A pure permutation
// of whole tiles.
//
// `Builder` is a WeightBuilder<Expected> (expected(), source(), consumed(),
// note_read(), check_range(), fail(), bump, copy). The quadruple is
// recognized by its tensors' dtypes and shapes, not by a family's role tag.
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "common/dtypes.hpp"
#include "loaders/weight_build.hpp"
#include "models/exl3_matrix.hpp"

namespace dgpp {

using Exl3Ranges = std::vector<std::pair<int64_t, int64_t>>;  // (start, count) each

// The geometry of the quadruple `base` in the builder's expected table.
struct Exl3SourceShape {
  int64_t K = 0;  // input width
  int64_t N = 0;  // output width
  int bits = 0;
};

template <class Builder>
Exl3SourceShape exl3_source_shape(const Builder& b, const std::string& base) {
  const auto& trellis = b.expected(base + ".trellis");
  const auto& suh = b.expected(base + ".suh");
  const auto& svh = b.expected(base + ".svh");
  const auto& marker = b.expected(base + ".mul1");
  if (trellis.dtype != DType::I16 || trellis.shape.size() != 3 || suh.dtype != DType::F16 || svh.dtype != DType::F16 ||
      marker.dtype != DType::I32 || !marker.shape.empty() || trellis.shape[2] % 8 != 0 || trellis.shape[2] <= 0 || trellis.shape[2] > 128)
    b.fail("'" + base + "' is not an EXL3 quadruple");
  Exl3SourceShape s;
  s.K = trellis.shape[0] * kExl3Tile;
  s.N = trellis.shape[1] * kExl3Tile;
  const int pair = trellis.shape[2] / 8;
  if ((pair & 1) && !exl3_fractional(pair * 5)) b.fail("unsupported fractional EXL3 width");
  s.bits = pair & 1 ? pair * 5 : pair / 2;
  exl3_check_geometry(s.N, s.K, s.bits, b.who.c_str());
  if (suh.shape != std::vector<int64_t>{s.K} || svh.shape != std::vector<int64_t>{s.N})
    b.fail("EXL3 suh / svh geometry mismatch on " + base);
  return s;
}

// The grant of a [rows, cols] matrix at `bits`: tiles, suh, svh.
template <class Builder>
Exl3Matrix exl3_alloc(Builder& b, int64_t rows, int64_t cols, int bits) {
  Exl3Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.bits = bits;
  m.tiles = static_cast<const uint8_t*>(b.bump.alloc(m.tiles_bytes()));
  m.suh = static_cast<const uint16_t*>(b.bump.alloc(m.suh_bytes()));
  m.svh = static_cast<const uint16_t*>(b.bump.alloc(m.svh_bytes()));
  return m;
}

// Output row ranges x input column ranges of `base`, concatenated in range
// order. The source is read in its own order (k-tile major), one run of
// tiles per (k tile, row range).
template <class Builder>
Exl3Matrix exl3_load_ranges(Builder& b, const std::string& base, const Exl3Ranges& row_ranges,
                            const Exl3Ranges& col_ranges) {
  const Exl3SourceShape f = exl3_source_shape(b, base);
  const auto total = [&](const Exl3Ranges& ranges, int64_t dim, const char* axis) {
    int64_t n = 0;
    for (const auto& [start, count] : ranges) {
      if (count <= 0 || start % kExl3Block != 0 || count % kExl3Block != 0)
        b.fail(std::string("EXL3 ") + axis + " slice of '" + base + "' must be whole 128-blocks");
      b.check_range(base, start, count, dim);
      n += count;
    }
    if (n == 0) b.fail(std::string("EXL3 ") + axis + " slice of '" + base + "' is empty");
    return n;
  };
  const int64_t rows = total(row_ranges, f.N, "row"), cols = total(col_ranges, f.K, "column");
  Exl3Matrix m = exl3_alloc(b, rows, cols, f.bits);
  const size_t tb = exl3_tile_bytes(f.bits);
  const int64_t nt_full = f.N / kExl3Tile, ktn = cols / kExl3Tile;
  const auto& e_trellis = b.expected(base + ".trellis");
  const auto& e_suh = b.expected(base + ".suh");
  const auto& e_svh = b.expected(base + ".svh");
  const auto& e_marker = b.expected(base + ".mul1");
  if (b.copy) {
    const TensorInfo& tt = b.source(e_trellis.name);
    const TensorInfo& ts = b.source(e_suh.name);
    const TensorInfo& tv = b.source(e_svh.name);
    const TensorInfo& tm = b.source(e_marker.name);
    int32_t marker = 0;
    std::memcpy(&marker, tm.data, 4);
    if (marker != kExl3Mul1Marker)
      b.fail("'" + base + "' is not a mul1-codebook EXL3 matrix (marker " + std::to_string(marker) + ")");
    b.consumed(tm);
    uint8_t* ht = b.bump.host(const_cast<uint8_t*>(m.tiles));
    const uint8_t* src = static_cast<const uint8_t*>(tt.data);
    int64_t at_k = 0;
    for (const auto& [kstart, kcount] : col_ranges)
      for (int64_t kt = kstart / kExl3Tile; kt < (kstart + kcount) / kExl3Tile; ++kt, ++at_k) {
        const uint8_t* src_k = src + static_cast<size_t>(kt) * static_cast<size_t>(nt_full) * tb;
        int64_t at_n = 0;
        for (const auto& [nstart, ncount] : row_ranges)
          for (int64_t nt = nstart / kExl3Tile; nt < (nstart + ncount) / kExl3Tile; ++nt, ++at_n)
            std::memcpy(ht + (static_cast<size_t>(at_n) * static_cast<size_t>(ktn) + static_cast<size_t>(at_k)) * tb,
                        src_k + static_cast<size_t>(nt) * tb, tb);
      }
    uint16_t* hs = b.bump.host(const_cast<uint16_t*>(m.suh));
    int64_t at = 0;
    for (const auto& [start, count] : col_ranges) {
      std::memcpy(hs + at, static_cast<const uint8_t*>(ts.data) + static_cast<size_t>(start) * 2,
                  static_cast<size_t>(count) * 2);
      at += count;
    }
    uint16_t* hv = b.bump.host(const_cast<uint16_t*>(m.svh));
    at = 0;
    for (const auto& [start, count] : row_ranges) {
      std::memcpy(hv + at, static_cast<const uint8_t*>(tv.data) + static_cast<size_t>(start) * 2,
                  static_cast<size_t>(count) * 2);
      at += count;
    }
    b.consumed(tt);
    b.consumed(ts);
    b.consumed(tv);
  }
  b.note_read(e_trellis, static_cast<size_t>(rows / kExl3Tile) * static_cast<size_t>(ktn) * tb);
  b.note_read(e_suh, static_cast<size_t>(cols) * 2);
  b.note_read(e_svh, static_cast<size_t>(rows) * 2);
  b.note_read(e_marker, 4);
  return m;
}

// The whole matrix, an output slice, an input slice.
template <class Builder>
Exl3Matrix exl3_load(Builder& b, const std::string& base) {
  const Exl3SourceShape f = exl3_source_shape(b, base);
  return exl3_load_ranges(b, base, {{0, f.N}}, {{0, f.K}});
}
template <class Builder>
Exl3Matrix exl3_load_rows(Builder& b, const std::string& base, int64_t row0, int64_t rows) {
  const Exl3SourceShape f = exl3_source_shape(b, base);
  return exl3_load_ranges(b, base, {{row0, rows}}, {{0, f.K}});
}
template <class Builder>
Exl3Matrix exl3_load_cols(Builder& b, const std::string& base, int64_t col0, int64_t cols) {
  const Exl3SourceShape f = exl3_source_shape(b, base);
  return exl3_load_ranges(b, base, {{0, f.N}}, {{col0, cols}});
}

}  // namespace dgpp
