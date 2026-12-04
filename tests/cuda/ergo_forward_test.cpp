// The Ergo forward gates (docs/ergo_plan.md §6):
//   --write-fixture DIR [--dense-bits N]  the tiny checkpoint in the pack's layout, from the binding table
//   --smoke DIR                           finite logits, a bitwise repeat, streaming and resident stacks agree
//   --reference DIR                       every layer and the logits against the host reference
//                                         (ergo_reference.hpp), teacher-forced layer by layer
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "ergo_fixture.hpp"
#include "ergo_reference_check.hpp"
#include "glm_rng.hpp"
#include "models/ergo/forward.hpp"

namespace {

using dgpp::ErgoConfig;
using dgpp::ErgoModel;
using dgpp::ErgoResidency;

int g_failures = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

std::vector<int64_t> prompt(const ErgoConfig& cfg, int n, uint64_t seed) {
  glmrng::Rng rng(seed);
  std::vector<int64_t> ids(static_cast<size_t>(n));
  for (auto& id : ids) id = static_cast<int64_t>(rng.next() % static_cast<uint64_t>(cfg.vocab_size));
  return ids;
}

bool finite(const std::vector<float>& v) {
  for (float x : v)
    if (!std::isfinite(x)) return false;
  return true;
}

int smoke(const std::string& dir) {
  const ErgoConfig cfg = ErgoConfig::from_checkpoint_dir(dir);
  const std::vector<int64_t> ids = prompt(cfg, 56, 0x5eed);
  std::vector<float> first;
  for (const ErgoResidency residency : {ErgoResidency::Streaming, ErgoResidency::Resident}) {
    ErgoModel model(cfg, dir, 64, 256, residency);
    const auto a = model.forward(ids);
    const auto b = model.forward(ids);
    check(a.logits.size() == ids.size() * static_cast<size_t>(cfg.vocab_size), "every row's logits");
    check(finite(a.logits), "finite logits");
    check(a.logits == b.logits && a.final_hidden_bits == b.final_hidden_bits, "a repeated forward is bitwise equal");
    if (first.empty())
      first = a.logits;
    else
      check(first == a.logits, "the streaming and the resident stack agree bitwise");
  }
  std::printf("ergo forward smoke: %s\n", g_failures ? "FAILED" : "ok");
  return g_failures ? 1 : 0;
}

int reference(const std::string& dir) {
  const ErgoConfig cfg = ErgoConfig::from_checkpoint_dir(dir);
  const std::vector<int64_t> ids = prompt(cfg, 56, 0x5eed);
  ErgoModel model(cfg, dir, 64, 256, ErgoResidency::Resident);
  const auto out = model.forward(ids, /*capture_layers=*/true);
  // The bounds. The feed-forward half and the head follow the format's
  // chain exactly, so the engine differs by its fp32 sums and the bf16
  // roundings those flip: one flipped intermediate moves every output of
  // its route by a fraction of a bf16 step, which flips a few percent of
  // them in turn, so a row sits near 1e-4 or near 1.5e-3. The attention
  // half also differs by where a probability rounds (ergo_reference.hpp).
  // A wiring error (a wrong scale, gate, expert or rounding point) is
  // percent-sized or larger.
  ergoref::Bounds b;
  b.attention = 6e-3;
  b.ffn = 4e-3;
  b.ffn_mean = 1e-3;
  b.logit = 5e-4;
  b.logit_mean = 2e-5;
  ergoref::Capture cap;
  cap.mids = &model.captured_mid_states();
  cap.states = &model.captured_states();
  cap.route_ids = &out.route_ids;
  cap.route_weights = &out.route_weights;
  cap.logits = &out.logits;
  g_failures += ergoref::check_capture(cfg, dir, ids, cap, b, "world 1");
  std::printf("ergo forward reference: %s\n", g_failures ? "FAILED" : "ok");
  return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode, dir;
  std::string dense = "6";  // one width, or a list of one a layer: 6,6,5,5,5
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--write-fixture" || a == "--smoke" || a == "--reference") {
      mode = a;
      if (i + 1 < argc) dir = argv[++i];
    } else if (a == "--dense-bits" && i + 1 < argc) {
      dense = argv[++i];
      if (dense.find(',') != std::string::npos) dense = "[" + dense + "]";
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (mode.empty() || dir.empty()) {
    std::fprintf(stderr, "usage: ergo_forward_test --write-fixture DIR [--dense-bits N] | --smoke DIR | --reference DIR\n");
    return 2;
  }
  try {
    if (mode == "--write-fixture") {
      ergofx::write_fixture(dir, dense);
      return 0;
    }
    if (mode == "--smoke") return smoke(dir);
    return reference(dir);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ergo_forward_test: %s\n", e.what());
    return 1;
  }
}
