#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/dtypes.hpp"
#include "models/kda_geometry.hpp"
#include "models/moe.hpp"

namespace dgpp {
struct TensorInfo;
}

namespace dgpp::ling {

inline constexpr int head_dim = 128, rope_dim = 64, query_dim = 192;
inline constexpr int latent_dim = 512, index_heads = 32, pool_size = 4;
inline constexpr int kv_block = 128;
inline constexpr double theta = 20000000.;
inline constexpr float eps = 1.e-6f;

struct Config {
  int world = 4, hidden = 4096, vocab = 157184, context = 1048576;
  int heads = 64, q_rank = 1536, topk = 2048;
  int dense = 10240, inner = 1280, experts = 512, first_moe = 4;
  int eos = 156895;
  bool vision = false;
  std::string dspark_dir;  // optional external LingV3ForCausalLMDSparkMLA snapshot
  std::vector<bool> linear;
  std::vector<float> limits;

  int layers() const { return static_cast<int>(linear.size()); }
  int local_heads() const { return heads / world; }
  int sparse_layers() const;
  KdaConfig kda() const;
  MoeConfig moe() const;
  static Config read(const std::string& dir, int world);
};

enum class Split {
  Replicate,
  Rows,
  Columns,
  // The release stores K and V separately with V transposed.
  Key,
  Value,
  InverseScale,
  InputScale
};
struct Binding {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  Split split;
  size_t offset, bytes;
};
using TensorTable = std::unordered_map<std::string, const TensorInfo*>;
struct Layout {
  std::vector<Binding> tensors;
  size_t bytes = 0;
  void materialize(const TensorTable& tensors, int rank, int world, uint8_t* dst) const;
};

// Layer number cfg.layers() holds the embedding, final norm and LM head.
Layout layout(const Config& cfg, int layer);
size_t resident_bytes(const Config& cfg);
size_t staging_bytes(const Config& cfg);
using Upload = std::function<void(int, const Layout&, const uint8_t*)>;
void load(const std::string& checkpoint, const Config& cfg, int rank, const std::string& cache,
          const Upload& upload);

}  // namespace dgpp::ling
