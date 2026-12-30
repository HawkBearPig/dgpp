// Exercise the real one-rank checkpoint. Serial controls and the mixed
// walk share one model so the check fits in a single GB10's memory.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/resident_image_dir.hpp"
#include "loaders/hf_cache.hpp"
#include "models/nemochonk/forward.hpp"
#include "serve/cluster_config.hpp"

namespace {
using dgpp::nemo::Model;
using dgpp::nemo::vocab;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

int pick(const Model::Outputs& out) {
  check(out.logits.size() == vocab, "expected one row of logits");
  for (float x : out.logits) check(std::isfinite(x), "nonfinite logits");
  return std::max_element(out.logits.begin(), out.logits.end()) - out.logits.begin();
}

void check_target(Model& model, const char* dump) {
  // The first four tokens of the low-effort settings in the Tekken fixture.
  // tests/python/nemochonk_nano_oracle.py, revision 8b1fcd46eae2.
  // The first two candidates at the BOS position differ by only 0.041.
  const std::vector<int64_t> ids{1, 36, 3745, 69242};
  constexpr int expected[] = {1468, 1032, 4803, 1322};
  const auto full = model.session_prefill(0, ids);
  model.session_close(0);
  auto result = model.session_prefill(2, {ids.front()});
  std::ofstream file;
  if (dump) file.open(dump, std::ios::binary);
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i) result = model.session_step(2, ids[i]);
    const int id = pick(result);
    std::printf("prefix %zu top token %d logit %.5f\n", i + 1, id, result.logits[id]);
    check(id == expected[i] || (!i && id == 1035), "teacher-forced decode prediction");
    if (dump) {
      file.write(reinterpret_cast<const char*>(result.logits.data()), vocab * sizeof(float));
      check(file.good(), "cannot write logits");
    }
  }
  check(pick(full) == expected[3], "teacher-forced prefill prediction");
  model.session_close(2);
}

// Reproduce the stream-ordered fabric contract without relying on timing.
// A device sync can complete while the host still sees a pending fold.
void check_draft_settle(Model& model) {
  struct PendingFold final : dgpp::BoundaryReducer {
    bool pending = false;
    bool stream_ordered() const override { return true; }
    void reduce(uint16_t*, int, int) override { pending = true; }
    void settle() override { pending = false; }
  } boundary;
  auto* saved = model.set_boundary(&boundary);
  const auto prompt = model.session_prefill(0, {1, 36, 3745, 69242});
  const bool prefill_pending = boundary.pending;
  boundary.pending = false;
  const auto draft = model.session_draft(0, {pick(prompt)});
  model.set_boundary(saved);
  model.session_close(0);
  check(!prefill_pending, "draft cache fill returned before the fusion fold settled");
  check(!boundary.pending, "eager draft returned before its last fold settled");
  pick(draft);
}

void check_sessions(Model& model, int chunk, int cut) {
  const int reserve = cut + chunk + 64;
  std::vector<int64_t> prompt(cut + chunk + 1);
  for (int i = 0; i < int(prompt.size()); ++i) prompt[i] = 1600 + i * 7;
  const std::vector<int64_t> prefix{1, 36, 3745, 69242};
  const std::vector<int64_t> feed{1322, 7435, 1719, 1449};
  // Control for an incumbent decoder that accepts the first two tokens.
  model.session_prefill(2, prefix);
  const auto verification = model.session_verify(2, feed);
  model.session_rollback(2, 2, 4);
  const auto continuation = model.session_step(2, 1557);
  model.session_close(2);
  model.session_prefill(1, prefix);
  for (int i = 0; i < 2; ++i) {
    const auto step = model.session_step(1, feed[i]);
    check(verification.logits.size() == feed.size() * vocab &&
              std::equal(step.logits.begin(), step.logits.end(), verification.logits.begin() + i * vocab),
          "verification differs from scalar decode");
  }
  check(model.session_step(1, 1557).logits == continuation.logits, "rollback changed scalar continuation");
  model.session_close(1);

  auto cancelled = model.session_prefill_begin(0, prompt, reserve, chunk);
  check(!model.session_prefill_advance(cancelled), "prefill should yield");
  model.session_close(0);
  check(model.kv_blocks_in_use() == 0, "cancelled reader retained pages");

  uint8_t* snapshot = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&snapshot, model.session_snapshot_bytes()));
  Model::SessionSnapshotMeta meta;
  Model::SnapshotRequest request{cut, snapshot, &meta};
  auto cursor = model.session_prefill_begin(0, prompt, reserve, chunk, {cut}, &request);
  model.session_prefill(2, prefix);
  const auto mixed = model.session_prefill_verify(cursor, chunk, {2}, {feed});
  check(mixed.at(0).logits == verification.logits, "reader changed verification logits");
  model.session_rollback(2, 2, 4);
  check(model.session_step(2, 1557).logits == continuation.logits, "mixed rollback changed continuation");
  model.session_close(2);
  while (!model.session_prefill_advance(cursor)) {}
  check(request.taken, "missed snapshot boundary");
  const auto token = pick(cursor.output);
  const auto draft = model.session_draft(0, {token});
  pick(draft);
  model.session_close(0);

  model.session_attach(1, snapshot, meta);
  auto resumed = model.session_prefill_begin(1, prompt, reserve, chunk, {cut}, nullptr, cut);
  while (!model.session_prefill_advance(resumed)) {}
  check(resumed.output.logits == cursor.output.logits, "snapshot changed target logits");
  check(model.session_draft(1, {token}).logits == draft.logits, "snapshot changed draft logits");
  model.session_close(1);
  model.session_release_snapshot(meta);
  DGPP_CUDA_OK(cudaFree(snapshot));
  check(model.kv_blocks_in_use() == 0, "snapshot retained pages");
}
}  // namespace

int main(int argc, char** argv) try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 2;
  std::string error;
  const auto path = dgpp::hf::model_dir("mistralai/NemoChonk-Nano-95B-A7B-Preview", &error);
  if (path.empty()) {
    std::fprintf(stderr, "NemoChonk Nano: %s\n", error.c_str());
    return 2;
  }
  check(argc == 1 || (argc == 3 && std::string_view(argv[1]) == "--dump-logits"),
        "usage: nemochonk_nano_forward_test [--dump-logits FILE]");
  // ci-local exports literal site values. Resolve the rank's path as
  // dgpp-serve does before opening the same resident image.
  constexpr auto cache_key = "DGPP_RESIDENT_CACHE_DIR";
  if (const char* dir = std::getenv(cache_key); dir && *dir == '~')
    check(setenv(cache_key, dgpp::serve::expand_home(dir).c_str(), 1) == 0, "cannot resolve resident cache");
  dgpp::configure_resident_image_cache(0);
  Model model(path, 0, nullptr, 1024, 4096, 3, 8, true, dgpp::nemo::validate(path, 1));
  check_target(model, argc == 3 ? argv[2] : nullptr);
  check_draft_settle(model);
  check_sessions(model, 16, 64);
  // The first full span shares a walk with verification. The next
  // stages both the attached prefix and newly appended K/V rows.
  check_sessions(model, 128, 128);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
