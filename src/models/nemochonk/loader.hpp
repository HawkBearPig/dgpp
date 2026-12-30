#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/dtypes.hpp"

namespace dgpp {
struct TensorInfo;
}

namespace dgpp::nemo {

// A '-' has its own layer number. An E's parameters live under the
// preceding mixer.
inline constexpr char pattern[] =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
inline constexpr char nano_pattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int vocab = 262144, context = 1048576;
inline constexpr int experts = 512, routes = 10, topk = 2048;
inline constexpr int nano_hidden = 3072, nano_latent = 768;
static_assert(sizeof(pattern) == 93 && sizeof(nano_pattern) == 73);

// A contiguous interval on the split axis. For tiled products the last
// interval can extend past the checkpoint, with a zero-filled tail.
struct Slice {
  int begin = 0, size = 0;
};

struct Config {
  bool nano;
  int ranks;
  const char* pattern;
  int layers, hidden, latent, inner, heads, sparse_heads, index_heads;
  int draft, vision_first, vision_global, recurrent_layers, sparse_layers, moe_layers;

  constexpr Config(bool nano, int ranks, const char* pattern, int layers, int hidden, int latent,
                   int inner, int heads, int sparse_heads, int index_heads)
      : nano(nano), ranks(ranks), pattern(pattern), layers(layers), hidden(hidden), latent(latent),
        inner(inner), heads(heads), sparse_heads(sparse_heads), index_heads(index_heads),
        draft(layers + 1), vision_first(layers + 2), vision_global(layers + 32),
        recurrent_layers(std::count(pattern, pattern + layers, 'M')),
        sparse_layers(std::count(pattern, pattern + layers, '*')),
        moe_layers(std::count(pattern, pattern + layers, 'E')) {}

  static constexpr Config flash_config(int world = 4) {
    if (world == 3)
      return {false, 3, nemo::pattern, 92, 5632, 1536, 2432, 14, 11, 8};
    if (world != 4) throw std::invalid_argument("NemoChonk Flash requires three or four ranks");
    return {false, 4, nemo::pattern, 92, 5632, 1536, 1792, 10, 8, 8};
  }
  constexpr int total_heads() const { return nano ? 24 : 40; }
  constexpr int total_sparse_heads() const { return nano ? 16 : 32; }
  constexpr int total_inner() const { return nano ? 4096 : 7168; }
  constexpr int dense_width() const { return ranks == 3 ? 7552 : 4 * hidden / ranks; }
  // Keep complete 128-row screen blocks. The last rank scores only real IDs.
  constexpr Slice vocab_slice(int rank) const {
    const int width = (vocab / 128 + ranks - 1) / ranks * 128;
    return {rank * width, std::min(width, vocab - rank * width)};
  }
  // Never split one local dot product across the two independently
  // normalized inputs. At TP3 rank zero takes the entire embedding.
  constexpr Slice fusion_slice(int rank) const {
    if (ranks == 3) return rank == 0 ? Slice{0, hidden} : Slice{(rank + 1) * (hidden / 2), hidden / 2};
    const int width = 2 * hidden / ranks;
    return {rank * width, width};
  }
  static constexpr Config nano_config(int world) {
    if (world != 1 && world != 2 && world != 4)
      throw std::invalid_argument("NemoChonk Nano requires one, two or four ranks");
    return {true, world, nano_pattern, 72, nano_hidden, nano_latent, 4096 / world, 24 / world, 16 / world, 4};
  }
  constexpr size_t gdp_bytes() const {
    return heads * (64 * 128 * sizeof(float) + 3 * 704 * sizeof(uint16_t));
  }
  constexpr size_t state_bytes() const { return recurrent_layers * gdp_bytes(); }
};
Config validate(const std::string& checkpoint, int world);

// Flash constants are also the default geometry of the low-level kernel API.
inline constexpr auto flash = Config::flash_config();
inline constexpr int layers = flash.layers, ranks = flash.ranks, hidden = flash.hidden;
inline constexpr int latent = flash.latent, inner = flash.inner, heads = flash.heads;
inline constexpr int sparse_heads = flash.sparse_heads, recurrent_layers = flash.recurrent_layers;
inline constexpr int sparse_layers = flash.sparse_layers;

enum class Split { Replicate, Rows, Columns };
struct Binding {
  std::string name;
  DType dtype;     // serialized dtype
  int rows, cols;  // cols == 0 for vectors
  Split placement;
  size_t offset;
  Slice slice;
  bool mxfp8;  // BF16 weight or FP32 scale to encode at one byte per element
  int local_rows() const { return placement == Split::Rows ? slice.size : rows; }
  int local_cols() const { return placement == Split::Columns ? slice.size : cols; }
  size_t bytes() const;
};

using TensorTable = std::unordered_map<std::string, const TensorInfo*>;

struct Layout {
  explicit Layout(int world, int rank = 0) : world(world), rank(rank) {
    if (rank < 0 || rank >= world) throw std::invalid_argument("NemoChonk: invalid rank");
  }
  int world, rank;
  std::vector<Binding> tensors;
  size_t bytes = 0;
  void add(std::string name, int rows, int cols = 0, Split placement = Split::Replicate,
           DType dtype = DType::BF16, bool mxfp8 = false, Slice slice = {});
  void materialize(const TensorTable& source, const std::string& prefix, uint8_t* dst) const;
};

// Encode one local projection from a release BF16/F32 pair. Both slices
// begin at a whole 32-element group and retain their on-disk row stride.
void pack_mxfp8(const void* weight, const void* scales, int stride, int rows, int cols, uint8_t* dst);

// Layer 'layers' contains the embedding, readout and output projection.
// Rank zero also gives the maximum allocation for planning before load.
Layout layout(int layer, const Config& cfg = flash, int rank = 0);
size_t resident_bytes(const Config& cfg = flash, int rank = 0);
size_t vision_bytes(const Config& cfg = flash);
size_t staging_bytes(const Config& cfg = flash, int rank = 0);
using Upload = std::function<void(int, const Layout&, const void*)>;
void load(const std::string& checkpoint, int rank, const std::string& cache, const Upload& upload,
          bool mtp = false, bool vision = false, const Config& cfg = flash);

}  // namespace dgpp::nemo
