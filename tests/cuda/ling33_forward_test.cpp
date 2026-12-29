#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include "common/bf16_residency.hpp"
#include "common/cuda_check.hpp"
#include "ling33_fixture.hpp"
#include "models/ling/dspark.hpp"
#include "models/ling/forward.hpp"

namespace {
using dgpp::ling::Model;
using ling_fixture::prompt;

template <class T>
void print(const std::vector<T>& values) {
  std::cout << '[';
  bool first = true;
  for (auto v : values) {
    if (!first) std::cout << ',';
    if constexpr (std::is_same_v<T, uint16_t>)
      std::cout << dgpp::bf16_bits_to_float(v);
    else
      std::cout << v;
    first = false;
  }
  std::cout << ']';
}

// The small forward fixture has no external weights. Exercise the full
// bundle geometry independently of an installed 12 GiB checkpoint.
void check_draft_config(const std::string& dir) {
  namespace l = dgpp::ling;
  const auto path = std::filesystem::path(dir) / "draft";
  std::filesystem::create_directories(path);
  std::ofstream(path / "config.json") << R"({
    "dspark_bundle_format":"namespaced_safetensors", "dspark_bundle_version":1,
    "text_config":{
      "hidden_size":4096,"vocab_size":157184,"num_hidden_layers":72,
      "moe_intermediate_size":1280, "rms_norm_eps":1e-6, "rope_theta":20000000,
      "n_group":8, "topk_group":4, "routed_scaling_factor":2.5,
      "norm_topk_prob":true,"rope_interleave":true,"scoring_func":"sigmoid",
      "max_position_embeddings":1048576
    },
    "dspark_config":{
      "architectures":["LingV3ForCausalLMDSparkMLA"], "quantization_config":null,
      "attention_type":"mla", "markov_head_type":"vanilla",
      "confidence_head_with_markov":true, "confidence_head_pre_norm":true,
      "num_hidden_layers":3, "num_target_layers":72, "layer_group_size":1, "target_layer_ids":[55,63,71],
      "num_attention_heads":64,"num_key_value_heads":64, "num_experts":128,
      "num_experts_per_tok":4,"q_lora_rank":1536,"kv_lora_rank":512,
      "qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,
      "markov_rank":256, "block_size":5, "swa_window_size":2048,
      "mask_token_id":156894,"first_k_dense_replace":0,"num_nextn_predict_layers":0
    }
  })";
  l::Config c;
  for (int i = 0; i < 72; ++i) c.linear.push_back((i + 1) % 8 != 0);
  const size_t plain = Model::block_bytes(c);
  c.dspark_dir = path.string();
  const auto cfg = l::dspark::config(c);
  if (!cfg.markov_head() || cfg.drafts() != 5 || cfg.query_rows() != 5 ||
      cfg.proposal_row_offset() != 0 || cfg.target_layer_ids != std::vector<int>({55, 63, 71}) ||
      Model::block_bytes(c) != plain + 3 * 128 * 576 * sizeof(uint16_t))
    throw std::runtime_error("wrong Ling DSpark geometry or pool charge");
  auto reject = [](const l::Config& bad) {
    try {
      (void)l::dspark::config(bad);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("incompatible DSpark bundle accepted");
  };
  c.world = 2;
  reject(c);
  c.world = 4;
  c.linear[55] = true;
  reject(c);
  c.linear[55] = false;
  c.vocab -= 4;
  reject(c);
}

void dump(Model& model) {
  const auto full = model.forward(prompt);
  const auto pf = model.session_prefill(0, prompt);
  const auto token = std::max_element(pf.logits.begin(), pf.logits.end()) - pf.logits.begin();
  const auto step = model.session_step(0, token);
  model.session_close(0);
  std::cout << std::setprecision(9) << R"({"ids":)";
  print(prompt);
  std::cout << R"(,"layers":[)";
  for (size_t i = 0; i < full.layer_states.size(); ++i) {
    if (i) std::cout << ',';
    print(full.layer_states[i]);
  }
  std::cout << R"(],"logits":)";
  print(full.logits);
  std::cout << R"(,"decode":)";
  print(step.logits);
  std::cout << "}\n";
}

void check(const Model::Outputs& a, const Model::Outputs& b, const std::string& name) {
  if (a.logits.empty() || a.logits != b.logits || a.final_hidden_bits != b.final_hidden_bits)
    throw std::runtime_error(name + " differs from the eager control");
}

void smoke(Model& model) {
  const auto full = model.session_prefill(0, prompt);
  const auto decoded = model.session_step(0, 196);
  model.session_close(0);
  auto cursor = model.session_prefill_begin(2, prompt, 64, 5);
  model.session_prefill_advance(cursor);
  model.session_close(2);
  cursor = model.session_prefill_begin(2, prompt, 64, 5);
  while (!model.session_prefill_advance(cursor)) {
  }
  check(cursor.output, full, "cancel, reuse, and split prefill");
  void* snapshot;
  DGPP_CUDA_OK(cudaMalloc(&snapshot, model.session_snapshot_bytes()));
  const auto meta = model.session_snapshot(2, snapshot);
  model.session_close(2);
  model.session_attach(1, snapshot, meta);
  model.session_release_snapshot(meta);
  check(model.session_step(1, 196), decoded, "partial-page restore");
  model.session_close(1);
  DGPP_CUDA_OK(cudaFree(snapshot));

  model.session_prefill(1, prompt);
  cursor = model.session_prefill_begin(3, prompt, 64, 16);
  const auto mix = model.session_prefill_verify(cursor, 16, {1}, {{196}});
  check(mix.at(0), decoded, "mixed decode");
  check(cursor.output, full, "mixed prefill");
  model.session_close(1);
  model.session_close(3);
}

void graph(Model& model) {
  // Cross the first sparse exclusion (position 11 for topk 8 and pool
  // size 4) while replaying one graph. Earlier keys must remain available.
  const std::vector<int64_t> prefix(prompt.begin(), prompt.begin() + 3);
  model.session_prefill(0, prefix);
  std::vector<Model::Outputs> eager;
  for (auto id : prompt) eager.push_back(model.session_step(0, id));
  model.session_close(0);
  model.session_prefill(0, prefix);
  model.session_graph_prepare();
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  DGPP_CUDA_OK(cudaStreamBeginCapture(model.stream(), cudaStreamCaptureModeThreadLocal));
  model.session_graph_capture_step(0, {prompt.front()});
  DGPP_CUDA_OK(cudaStreamEndCapture(model.stream(), &graph));
  DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (size_t at = 0; at < prompt.size(); ++at) {
    model.session_graph_stage(0, {prompt[at]});
    DGPP_CUDA_OK(cudaGraphLaunch(exec, model.stream()));
    DGPP_CUDA_OK(cudaStreamSynchronize(model.stream()));
    check(model.session_graph_collect(0), eager[at], "graph replay " + std::to_string(at));
  }
  DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
  DGPP_CUDA_OK(cudaGraphDestroy(graph));
  model.session_close(0);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) throw std::invalid_argument("expected mode and checkpoint directory");
  const std::string mode = argv[1], dir = argv[2];
  if (mode == "--write-fixture") {
    ling_fixture::write(dir);
    check_draft_config(dir);
    return 0;
  }
  const auto cfg = dgpp::ling::Config::read(dir, 1);
  Model model(dir, cfg, 0, nullptr, 256, 512, 4, 8, false);
  if (mode == "--dump")
    dump(model);
  else if (mode == "--smoke")
    smoke(model);
  else if (mode == "--graph") {
    graph(model);
    dgpp::set_bf16_residency(dgpp::Bf16Residency::Bf12AndBf16);
    Model packed(dir, cfg, 0, nullptr, 256, 512, 4, 8, false);
    check(packed.session_prefill(1, prompt), model.session_prefill(1, prompt), "BF12 prefill");
    for (int64_t token : prompt)
      check(packed.session_step(1, token), model.session_step(1, token), "BF12 decode");
    packed.session_close(1);
    model.session_close(1);
    graph(packed);
  } else
    throw std::invalid_argument("unknown mode " + mode);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
