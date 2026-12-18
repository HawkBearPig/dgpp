#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/dtypes.hpp"

namespace dgpp::nemo {

// Mistral 5 Flash Preview, four-way tensor parallelism. A '-' has its
// own layer number. An E's parameters live under the preceding mixer.
inline constexpr char pattern[] =
    "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
inline constexpr int layers = sizeof(pattern) - 1;
inline constexpr int draft = layers + 1;
inline constexpr int vision_first = draft + 1, vision_global = vision_first + 30;
inline constexpr int ranks = 4, hidden = 5632, vocab = 262144, context = 1048576;
inline constexpr int latent = 1536, experts = 512, routes = 10, inner = 7168 / ranks;
inline constexpr int heads = 40 / ranks, sparse_heads = 32 / ranks, topk = 2048;
inline constexpr int recurrent_layers = 40, sparse_layers = 12;
static_assert(layers == 92);
void validate(const std::string& checkpoint, int world);

enum class Split { Replicate, Rows, Columns };
struct Binding {
  std::string name;
  DType dtype;
  int rows, cols;  // cols == 0 for vectors
  Split placement;
  size_t offset;
  size_t bytes() const;
};

struct Layout {
  std::vector<Binding> tensors;
  size_t bytes = 0;
  void add(std::string name, int rows, int cols = 0, Split placement = Split::Replicate,
           DType dtype = DType::BF16);
};

// Layer 'layers' contains the embedding, readout and output projection.
Layout layout(int layer);
size_t resident_bytes();
size_t vision_bytes();
size_t staging_bytes();
using Upload = std::function<void(int, const Layout&, const void*)>;
void load(const std::string& checkpoint, int rank, const std::string& cache, const Upload& upload,
          bool mtp = false, bool vision = false);

}  // namespace dgpp::nemo
