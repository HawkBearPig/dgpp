#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/dtypes.hpp"
#include "kernels/bf12_gemv.hpp"
#include "kernels/gemm.hpp"
#include "models/hy41/config.hpp"
#include "models/moe.hpp"

namespace dgpp {

enum class Hy41Residency { Resident };

namespace hy41 {

using B = uint16_t;
constexpr int kLookupSize = 120818;
constexpr int kEngramWidth = 16 * 96;
constexpr int kBlock = 64;

// A rank's slice is a series of equal byte runs in the serialized tensor.
// Gate/up uses one run per half per expert. Down uses one run per row.
// An Engram head owns its entire prime-sized table, with no row padding.
struct Binding {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  int layer;
  size_t offset;
  size_t bytes;
  size_t source_begin;
  size_t run_bytes;
  size_t source_stride;
  enum class Storage { Tensor, Mapped, Codes, Blocks, WeightScale, InputScale };
  Storage storage = Storage::Tensor;

  void copy_range(const void* source, size_t begin, size_t length, void* destination) const;
};
std::vector<Binding> bindings(const Hy41TextConfig& cfg, int rank, int world);
size_t resident_bytes(const Hy41TextConfig& cfg, int rank, int world);
size_t encoding_bytes(const Hy41TextConfig& cfg, int rank, int world);
size_t staging_bytes(const Hy41TextConfig& cfg, int rank, int world);

struct FreeDevice {
  void operator()(uint8_t* p) const;
};
using DeviceStorage = std::unique_ptr<uint8_t, FreeDevice>;
DeviceStorage allocate(size_t bytes);

// Layer-relative names keep the hot path independent of checkpoint paths.
// The last entry (layer number num_hidden_layers) has absolute names.
struct Weights {
  DeviceStorage data;
  std::vector<DeviceStorage> allocations;
  // Device views are rebuilt on image restore. The host table owns the
  // Fp4Matrix descriptors referenced by moe.experts_fp4, in [E][3] order.
  // Expert planes use the tiled W4A4 layout for both prefill and decode.
  std::vector<Fp4Matrix> experts_fp4;
  MoeWeights moe;
  const MoeExpertView* expert_views = nullptr;
  std::shared_ptr<const B> mapped_engram;  // Host BF16, complete TP1 table.
  std::unordered_map<std::string, Bf12Matrix> packed;
  Bf12Matrix companion(const std::string& name) const {
    const auto it = packed.find(name);
    return it == packed.end() ? Bf12Matrix{} : it->second;
  }
  std::unordered_map<std::string, const uint8_t*> addresses;

  const B* raw(const std::string& name) const {
    const auto it = addresses.find(name);
    return it == addresses.end() ? nullptr : reinterpret_cast<const B*>(it->second);
  }
  const B* operator[](const std::string& name) const {
    return reinterpret_cast<const B*>(addresses.at(name));
  }
  const float* f(const std::string& name) const {
    return reinterpret_cast<const float*>(addresses.at(name));
  }
};
// Dispatch to the prefill tile when the shape supports it. The
// destination may be a row-block of a wider expansion.
bool prefill_linear(const B* x, const B* w, void* y, int m, int n, int k, int stride, GemmOut type,
                    cudaStream_t stream);
// Use the same tensor-core reduction order for packed and raw products.
void linear(const Weights& layer, const std::string& name, const B* act, void* out, int rows, int n,
            int k, GemmOut type, CublasLtGemm& gemm, void* workspace, size_t ws_bytes,
            cudaStream_t stream);
// Paired gate and up projections share the activation stride and MMA launch.
void linear_pair(const Weights& layer, const std::string& first, const std::string& second,
                 const B* act, B* out0, B* out1, int rows, int n, int k, CublasLtGemm& gemm,
                 void* workspace, size_t ws_bytes, cudaStream_t stream);
void engram_keys(const Weights& layer, const B* input, float* output, int rows, int hidden,
                 CublasLtGemm& gemm, void* workspace, size_t ws_bytes, cudaStream_t stream);
}  // namespace hy41

class Hy41LayerStream {
 public:
  struct LoadReport {
    int target_chunks = 0, target_restored = 0;
    int draft_chunks = 0, draft_restored = 0;
    size_t bytes = 0;
  };
  static void set_resident_image_dir(const std::string& dir);
  static std::vector<hy41::Weights> load(const Hy41TextConfig& cfg, const std::string& checkpoint,
                                         int rank, int world, LoadReport* report = nullptr);
};

}  // namespace dgpp
