#pragma once

#include <memory>
#include <unordered_map>

#include "kernels/nemochonk.hpp"

namespace dgpp::nemo {

struct PrefillOptions {
  bool wy = false;
  bool mxfp8 = false;
};

// These paths own extra weights and launch plans. Keep them out of the
// regular decode, draft and mixed-span forwards even when enabled.
class Prefill {
 public:
  static constexpr int step = 4096, limit = 16384;
  static constexpr bool eligible(int rows) { return rows >= step && rows <= limit && rows % step == 0; }
  static size_t bytes(PrefillOptions options, const Config& cfg, int rows);
  static bool wy_available();
  Prefill(PrefillOptions options, int rows, size_t workspace_bytes);
  ~Prefill();
  void pack(int layer, const std::unordered_map<std::string, const B*>& weights, cudaStream_t stream);
  MxRows activations() const;
  bool multiply(const B* x, const B* weight, B* out, int m, int n, int k, void* workspace, cudaStream_t stream);
  void recurrence(Batch batch, const Gdp& g, B* out, int slot, cudaStream_t stream);
  const PrefillOptions options;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace dgpp::nemo
