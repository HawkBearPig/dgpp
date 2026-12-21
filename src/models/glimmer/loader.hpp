#pragma once

#include "kernels/glimmer.hpp"
#include "loaders/resident_stream.hpp"
#include "models/dflash2/dflash2.hpp"

namespace dgpp {

struct MoeExpertView;

struct GlimmerConfig {
  int hidden_size = 0, intermediate_size = 0, num_hidden_layers = 0;
  int num_attention_heads = 0, num_key_value_heads = 0, vocab_size = 0;
  int sliding_window = 0, max_position_embeddings = 0;
  float eps = 0, post_eps = 0, q_scale = 0, multiplier = 0, cap = 0;
  double theta = 0;
  std::vector<int64_t> eos_token_ids;
  std::string draft_dir;
  DFlash2Config draft;
  bool native = false, vision = false;
  bool w4a16 = false;  // BF16 embedding/head, weight-only attention and MLP
  static GlimmerConfig load(const std::string& dir);
  void set_draft(const std::string& dir);
  bool bf12_vocabulary() const;
  bool local(int l) const { return l % 4 != 3; }
};

struct GlimmerGeometry {
  int rank, world, heads, kv_heads, kv_begin, inter, lm_vocab_begin, lm_vocab_count;
  static GlimmerGeometry from_config(const GlimmerConfig&, int rank, int world, LoaderHeadSharding);
};

struct GlimmerTensor {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  size_t numel() const {
    size_t n = 1;
    for (auto d : shape) n *= static_cast<size_t>(d);
    return n;
  }
  size_t nbytes() const { return numel() * dtype_size(dtype); }
};

struct GlimmerLayer {
  int layer = -1;
  size_t bytes = 0;
  const uint16_t *pre_attn = nullptr, *post_attn = nullptr, *pre_ffn = nullptr, *post_ffn = nullptr;
  Fp4Matrix qkvg, o, gate, up, down;
  struct {
    GlimmerW4A16 qkvg, o, gate, up, down;
  } w4;
  const float *input_scale = nullptr, *down_scale = nullptr;
};

struct GlimmerGlobals {
  size_t bytes = 0;
  Fp4Matrix embed, head;
  const uint16_t *bf16_embed = nullptr, *bf16_head = nullptr;
  const uint16_t* norm = nullptr;
};

struct GlimmerLoaderFamily {
  using Config = GlimmerConfig;
  using Expected = GlimmerTensor;
  using LayerResident = GlimmerLayer;
  using GlobalsResident = GlimmerGlobals;
  using Geometry = GlimmerGeometry;
  struct Descriptor {
    DType dtype;
    std::vector<int64_t> shape;
  };
  using PresentMap = std::unordered_map<std::string, Descriptor>;
  struct Builder;
  static const char* who() { return "Glimmer loader"; }
  static uint64_t loader_format(const Config& c) { return c.w4a16 ? 3 : (c.native ? 2 : 1); }
  static int max_layer(const Config& c) { return c.num_hidden_layers; }
  static int main_layers(const Config& c) { return c.num_hidden_layers; }
  static std::vector<Expected> layer_table(const Config&, int);
  static std::vector<Expected> global_table(const Config&);
  static void validate_binding(const Config&, const PresentMap&);
  static void check_sources(const Config&, const LoaderTensorMap&);
  static bool digest_included(const Expected& e);
  static bool discard_after_pack(const Expected&) { return false; }
  static void build_globals(const Config&, const Geometry&, const LoaderTensorMap&, LayerBump&,
                            GlobalsResident&, uint64_t&, uint64_t&, LoaderHeadSharding);
  static size_t globals_bytes(const Config&, int, int, LoaderHeadSharding);
  static size_t globals_side_bytes(const Config&, int, int, LoaderHeadSharding);
  static size_t extra_resident_bytes(const Config&, int, int) { return 0; }
  static size_t min_staging_bytes() { return 0; }
  static size_t draft_bytes(const Config&, const Geometry&);
  static DFlash2Weights load_draft(const Config&, const Geometry&, const MoeExpertView*& views);
  static void after_restore(const Config&, int, const LoaderTensorMap&, LayerResident&) {}
};

extern template class ResidentLayerStream<GlimmerLoaderFamily>;
class GlimmerStream : public ResidentLayerStream<GlimmerLoaderFamily> {
 public:
  GlimmerStream(const GlimmerConfig&, const std::string&, int, int);
  const LoaderTensorMap& sources() const { return tensors_; }
  static void set_resident_image_dir(const std::string& dir) { image_directory_ = dir; }

 protected:
  inline static std::string image_directory_;
  const std::string& image_dir() const override { return image_directory_; }
};

}  // namespace dgpp
