// The Ergo binding table: its shape for the pack, the validator's report,
// the TP geometry at the deployment worlds, and the landed pack's headers
// when the snapshot is in the Hugging Face cache.
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "common/test.hpp"
#include "ergo_config_json.hpp"
#include "loaders/hf_cache.hpp"
#include "loaders/minijson.hpp"
#include "loaders/safetensors.hpp"
#include "models/ergo/binding.hpp"
#include "models/ergo/config.hpp"

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

dgpp::ErgoConfig pack_config() {
  const std::string text = ergo_test::config_json();  // the tree reads its strings out of the source text
  const auto t = dgpp::minijson::parse(text);
  return dgpp::ErgoConfig::parse(t.root);
}

std::unordered_map<std::string, dgpp::ErgoTensorDesc> as_present(const std::vector<dgpp::ErgoExpectedTensor>& table) {
  std::unordered_map<std::string, dgpp::ErgoTensorDesc> present;
  for (const auto& e : table) present.emplace(e.name, dgpp::ErgoTensorDesc{e.dtype, e.shape});
  return present;
}

}  // namespace

DGPP_TEST(ergo_binding_table_shape) {
  const dgpp::ErgoConfig cfg = pack_config();
  // The dense layer: four norms, two gates, two head norms, four EXL3 quadruples.
  const auto dense = dgpp::ergo_expected_layer_tensors(cfg, 0);
  require(dense.size() == 8 + 4 * 4, "the dense layer's tensor count");
  // A MoE layer: the same eight, the router and its bias, two norm scales,
  // attention and the shared expert (four quadruples), 512 expert quadruples.
  const auto moe = dgpp::ergo_expected_layer_tensors(cfg, 1);
  require(moe.size() == 8 + 4 + 4 * 4 + 512 * 4, "a MoE layer's tensor count");
  const auto globals = dgpp::ergo_expected_global_tensors(cfg);
  require(globals.size() == 2 + 4, "the globals' tensor count");
  std::unordered_map<std::string, const dgpp::ErgoExpectedTensor*> by_name;
  for (const auto& e : moe) by_name.emplace(e.name, &e);
  const auto shape = [&](const std::string& n) { return by_name.at(n)->shape; };
  // K is the input width, N the output width: [K / 16, N / 16, 16 * bits].
  require(shape("layers.1.attention.wqkv.trellis") == std::vector<int64_t>{512, 640, 96}, "wqkv trellis");
  require(shape("layers.1.attention.wo.trellis") == std::vector<int64_t>{512, 512, 96}, "wo trellis");
  require(shape("layers.1.feed_forward.up_proj.0.trellis") == std::vector<int64_t>{512, 256, 32}, "up_proj trellis at 2 bits");
  require(shape("layers.1.feed_forward.down_proj.255.trellis") == std::vector<int64_t>{256, 512, 48}, "down_proj trellis at 3 bits");
  require(shape("layers.1.feed_forward.down_proj.255.suh") == std::vector<int64_t>{4096} &&
              shape("layers.1.feed_forward.down_proj.255.svh") == std::vector<int64_t>{8192},
          "down_proj factors");
  require(shape("layers.1.feed_forward.gate_kernel") == std::vector<int64_t>{8192, 256} &&
              by_name.at("layers.1.feed_forward.gate_kernel")->dtype == dgpp::DType::BF16,
          "the router kernel");
  require(shape("layers.1.feed_forward.expert_output_norm.scale") == std::vector<int64_t>{256, 8192}, "expert norm scales");
  require(shape("layers.1.feed_forward.up_proj.0.mul1").empty(), "the codebook marker is a scalar");
  for (const auto& e : globals)
    if (e.name == "output.trellis") require(e.shape == std::vector<int64_t>{512, 16384, 96}, "the head's trellis");
  require(dgpp::ergo_expected_tensors(cfg).size() == globals.size() + dense.size() + 63 * moe.size(), "the whole table");
}

DGPP_TEST(ergo_binding_validator_reports_by_name) {
  const dgpp::ErgoConfig cfg = pack_config();
  auto present = as_present(dgpp::ergo_expected_tensors(cfg));
  {
    const dgpp::ErgoBindReport rep = dgpp::ergo_validate_binding(cfg, present);
    require(rep.ok() && rep.matched == rep.expected, "the table validates against itself");
    // 64 x (wqkv, wo) + (up, down) + 63 x (shared up, down + 512 experts) + the head.
    require(rep.exl3_matrices == 64 * 2 + 2 + 63 * (2 + 512) + 1, "EXL3 matrix count");
  }
  present.erase("layers.5.feed_forward.router_bias");
  present["layers.6.attention.wo.trellis"].shape = {512, 512, 80};
  present["layers.7.ffn_norm.weight"].dtype = dgpp::DType::BF16;
  present.emplace("layers.8.extra", dgpp::ErgoTensorDesc{dgpp::DType::F32, {1}});
  const dgpp::ErgoBindReport rep = dgpp::ergo_validate_binding(cfg, present);
  require(!rep.ok() && rep.missing == 1 && rep.shape_mismatch == 1 && rep.dtype_mismatch == 1 && rep.unexpected == 1,
          "one of each defect");
}

DGPP_TEST(ergo_tp_geometry_at_the_deployment_worlds) {
  const dgpp::ErgoConfig cfg = pack_config();
  for (const int world : {1, 2, 4, 8})
    for (int r = 0; r < world; ++r) {
      require(dgpp::ergo_tp_world(cfg, world, false) == world, "TP tp_world");
      require(dgpp::ergo_tp_world(cfg, world, true) == world, "EP dividing tp_world");
      dgpp::ergo_tp_validate_geometry(cfg, r, world, false);
      dgpp::ergo_tp_validate_geometry(cfg, r, world, true);
    }
  // World five uses all ranks for ordinary TP and four TP ranks in hybrid EP.
  require(dgpp::ergo_tp_world(cfg, 5, true) == 4, "EP world=5 selects 4+1 (tp_world=4)");
  for (int r = 0; r < 5; ++r) dgpp::ergo_tp_validate_geometry(cfg, r, 5, true);
  // Every world up to the key/value heads: the heads and the 128-blocks go
  // out unevenly where the world does not divide them (3, 5, 6 and 7).
  for (const int world : {1, 2, 3, 4, 5, 6, 7, 8})
    for (int r = 0; r < world; ++r) dgpp::ergo_tp_validate_geometry(cfg, r, world);
  for (const int world : {9, 16}) {
    bool refused = false;
    try {
      dgpp::ergo_tp_validate_geometry(cfg, 0, world, false);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, "TP world " + std::to_string(world) + " is refused");
  }
  for (const int world : {3, 6, 7}) {
    bool refused = false;
    try {
      dgpp::ergo_tp_validate_geometry(cfg, 0, world, /*expert_parallel=*/true);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, "EP refuses unvalidated hybrid world " + std::to_string(world));
  }
  {
    dgpp::ErgoConfig uneven = cfg;
    uneven.num_experts = 9;
    bool refused = false;
    try {
      dgpp::ergo_tp_validate_geometry(uneven, 0, 4, /*expert_parallel=*/true);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    require(refused, "EP refuses num_experts not divisible by world on non-hybrid worlds");
  }
}

// The landed pack's headers against the table, when its snapshot is cached.
DGPP_TEST(ergo_binding_matches_the_landed_pack) {
  std::string err;
  const std::string dir = dgpp::hf::model_dir("HawkBearPig/Ergo-EXL3-3.25bpw", &err);
  if (dir.empty() || !fs::exists(fs::path(dir) / "top.safetensors"))
    dgpp::test::skip("HawkBearPig/Ergo-EXL3-3.25bpw is not in the Hugging Face cache");
  const dgpp::ErgoConfig cfg = dgpp::ErgoConfig::from_checkpoint_dir(dir);
  std::unordered_map<std::string, dgpp::ErgoTensorDesc> present;
  int files = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() != ".safetensors") continue;
    if (!fs::exists(entry.path())) dgpp::test::skip("checkpoint download incomplete: " + entry.path().string());
    auto f = dgpp::SafetensorsFile::open(entry.path().string());
    f->for_each([&](const dgpp::TensorInfo& t) { present.emplace(t.name, dgpp::ErgoTensorDesc{t.dtype, t.shape}); });
    ++files;
  }
  if (files != cfg.num_hidden_layers + 1) dgpp::test::skip("checkpoint download incomplete");
  const dgpp::ErgoBindReport rep = dgpp::ergo_validate_binding(cfg, present);
  std::string errs;
  for (const auto& e : rep.errors) errs += "\n  " + e;
  require(rep.ok(), "binding: missing " + std::to_string(rep.missing) + ", dtype " + std::to_string(rep.dtype_mismatch) +
                        ", shape " + std::to_string(rep.shape_mismatch) + ", unexpected " + std::to_string(rep.unexpected) + errs);
}
