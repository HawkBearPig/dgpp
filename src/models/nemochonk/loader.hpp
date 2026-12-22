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
// preceding mixer. Flash has a single placement, the original TP4.
inline constexpr char pattern[] =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
inline constexpr char nano_pattern[] =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int vocab = 262144, context = 1048576;
inline constexpr int experts = 512, routes = 10, topk = 2048;
inline constexpr int nano_hidden = 3072, nano_latent = 768;
static_assert(sizeof(pattern) == 93 && sizeof(nano_pattern) == 73);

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

  static constexpr Config flash_config() {
    return {false, 4, nemo::pattern, 92, 5632, 1536, 1792, 10, 8, 8};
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
  int world;
  bool mxfp8;  // BF16 weight or FP32 scale to encode at one byte per element
  int local_rows() const { return rows / (placement == Split::Rows ? world : 1); }
  int local_cols() const { return cols / (placement == Split::Columns ? world : 1); }
  size_t bytes() const;
};

using TensorTable = std::unordered_map<std::string, const TensorInfo*>;

struct Layout {
  explicit Layout(int world) : world(world) {}
  int world;
  std::vector<Binding> tensors;
  size_t bytes = 0;
  void add(std::string name, int rows, int cols = 0, Split placement = Split::Replicate,
           DType dtype = DType::BF16, bool mxfp8 = false);
  void materialize(const TensorTable& source, const std::string& prefix, int rank, uint8_t* dst) const;
};

// Encode one local projection from a release BF16/F32 pair. Both slices
// begin at a whole 32-element group and retain their on-disk row stride.
void pack_mxfp8(const void* weight, const void* scales, int stride, int rows, int cols, uint8_t* dst);

// Layer 'layers' contains the embedding, readout and output projection.
Layout layout(int layer, const Config& cfg = flash);
size_t resident_bytes(const Config& cfg = flash);
size_t vision_bytes(const Config& cfg = flash);
size_t staging_bytes(const Config& cfg = flash);
using Upload = std::function<void(int, const Layout&, const void*)>;
void load(const std::string& checkpoint, int rank, const std::string& cache, const Upload& upload,
          bool mtp = false, bool vision = false, const Config& cfg = flash);

}  // namespace dgpp::nemo
