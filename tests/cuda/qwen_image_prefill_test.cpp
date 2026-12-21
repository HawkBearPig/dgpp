// Exercise image ownership through the real session/model/vision paths.
// The tiny vision weights live beside the existing synthetic text fixture.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/test.hpp"
#include "engine/prefill_task.hpp"
#include "models/qwen/forward.hpp"
#include "../common/scoped_env.hpp"
#include "../common/temp_dir.hpp"
#include "qwen_fixture.hpp"
#include "resident_image_fixture.hpp"

namespace {
using namespace dgpp;
QwenTextConfig config;
std::string fixture;

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

std::vector<QwenExpectedTensor> vision_tensors(const QwenVisionConfig& c) {
  std::vector<QwenExpectedTensor> tensors;
  const auto add = [&](const std::string& name, std::vector<int64_t> shape) {
    tensors.push_back({"model.visual." + name, DType::BF16, std::move(shape)});
  };
  const auto linear = [&](const std::string& name, int out, int in) {
    add(name + ".weight", {out, in});
    add(name + ".bias", {out});
  };
  add("patch_embed.proj.weight", {c.hidden, 3, c.kTemporal, c.kPatch, c.kPatch});
  add("patch_embed.proj.bias", {c.hidden});
  add("pos_embed.weight", {c.num_position_embeddings, c.hidden});
  for (int b = 0; b < c.depth; ++b) {
    const std::string p = "blocks." + std::to_string(b) + ".";
    for (const char* norm : {"norm1", "norm2"}) {
      add(p + norm + ".weight", {c.hidden});
      add(p + norm + ".bias", {c.hidden});
    }
    linear(p + "attn.qkv", 3 * c.hidden, c.hidden);
    linear(p + "attn.proj", c.hidden, c.hidden);
    linear(p + "mlp.linear_fc1", c.intermediate, c.hidden);
    linear(p + "mlp.linear_fc2", c.hidden, c.intermediate);
  }
  add("merger.norm.weight", {c.hidden});
  add("merger.norm.bias", {c.hidden});
  linear("merger.linear_fc1", c.merged(), c.merged());
  linear("merger.linear_fc2", c.output, c.merged());
  return tensors;
}

std::vector<ImageInput> images(int color, int64_t offset = 0) {
  ImageInput im;
  im.grid = kQwenImageGrid;
  im.offset = offset;
  im.tokens = 8;
  im.width = 128;
  im.height = 64;
  im.rgb.resize(static_cast<size_t>(im.width) * im.height * 3);
  for (size_t i = 0; i < im.rgb.size(); ++i)
    im.rgb[i] = static_cast<uint8_t>((i * 13 + color * (i % 3 + 1)) % 256);
  return {im};
}

std::vector<int64_t> prompt_for(const std::vector<ImageInput>& input) {
  std::vector<int64_t> prompt(20, 42);
  for (const auto& im : input)
    std::fill(prompt.begin() + im.offset, prompt.begin() + im.offset + im.tokens,
              config.vision->tokens.pad);
  return prompt;
}

const std::vector<int64_t> cuts{4, 8, 12, 16};

auto image_startup(bool mtp) {
  const auto input = images(11);
  QwenModel model(config, fixture, 64, 512, QwenResidency::Resident, nullptr, 0, 1, 2, mtp);
  auto out = model.session_prefill_images(0, prompt_for(input), input, cuts, nullptr);
  model.session_close(0);
  return std::pair{model.vision_digest(), std::move(out.logits)};
}

DGPP_TEST(qwen_image_prefill_batched_upload_is_opt_in) {
  constexpr const char* flag = "DGPP_QWEN_VISION_BATCH_UPLOAD";
  test::ScopedEnv overlap("DGPP_QWEN_VISION_OVERLAP", "0");
  test::ScopedEnv unset(flag, nullptr);
  const auto& vision = *config.vision;
  const auto per_tensor = vision.weight_upload();
  require(per_tensor.device_bytes == vision.weight_bytes() && per_tensor.staging_bytes == 0,
          "default startup keeps the per-tensor memory plan");
  const auto reference = image_startup(false);
  {
    test::ScopedEnv disabled(flag, "0");
    require(vision.weight_upload().staging_bytes == 0, "zero must disable batching");
  }
  test::ScopedEnv enabled(flag, "1");
  const auto arena = vision.weight_upload();
  require(arena.device_bytes > per_tensor.device_bytes && arena.staging_bytes == arena.device_bytes,
          "small tower fits in one aligned upload");
  require(QwenVisionConfig{}.weight_upload().staging_bytes == (size_t{32} << 20),
          "full tower caps pinned staging at 32 MiB");
  const auto batched = image_startup(false);
  require(reference.first == batched.first && same(reference.second, batched.second),
          "batching changed the vision digest or image logits");
}

DGPP_TEST(qwen_image_prefill_overlap_matches_serial_startup) {
  test::TempDir dir("qwen-vision-overlap");
  imagefx::Cache<QwenLayerStream> cache(dir.path() / "cache");
  test::ScopedEnv preload("DGPP_PRELOAD_THREADS", "2");
  test::ScopedEnv overlap("DGPP_QWEN_VISION_OVERLAP", "1");
  const auto ready = [&](bool mtp) {
    QwenLayerStream stream(config, fixture, 0, 1, QwenResidency::Resident, QwenHeadSharding::Full, mtp);
    return stream.has_preload_image();
  };
  for (bool mtp : {false, true}) {
    require(!ready(mtp), "missing layers must keep vision startup serial");
    const auto serial = image_startup(mtp);
    require(ready(mtp), "every requested layer is available for overlap");
    const auto parallel = image_startup(mtp);
    require(serial.first == parallel.first && same(serial.second, parallel.second),
            "overlapped startup changed the vision digest or image logits");
  }
  cache.corrupt(0);  // All except the first main layer, including the draft.
  require(!ready(false), "a cached draft cannot substitute for a missing main layer");
}

void ownership(bool mtp) {
  QwenModel m(config, fixture, 64, 512, QwenResidency::Resident, nullptr, 0, 1, 2, mtp);
  const auto a = images(11), b = images(99);
  const auto prompt = prompt_for(a);
  const auto text = m.session_prefill(0, prompt, cuts);
  m.session_close(0);
  const auto solo_a = m.session_prefill_images(0, prompt, a, cuts, nullptr);
  const auto draft_a = mtp ? m.session_draft(0, {7}) : QwenModel::Outputs{};
  m.session_close(0);
  const auto solo_b = m.session_prefill_images(0, prompt, b, cuts, nullptr);
  const auto draft_b = mtp ? m.session_draft(0, {7}) : QwenModel::Outputs{};
  m.session_close(0);
  require(!same(solo_a.logits, text.logits), "cold image prefill ignored the image");
  require(!same(solo_a.logits, solo_b.logits), "different images must affect the model");

  // Both cursors begin before either advances; their windows have identical
  // positions but different pixels. The shared window must change owners.
  auto ca = m.session_prefill_begin(0, prompt, 32, 4, {}, nullptr, 0, &a);
  auto cb = m.session_prefill_begin(1, prompt, 32, 4, {}, nullptr, 0, &b);
  bool done_a = false, done_b = false;
  while (!done_a || !done_b) {
    if (!done_a) done_a = m.session_prefill_advance(ca);
    if (!done_b) done_b = m.session_prefill_advance(cb);
  }
  require(same(ca.output.logits, solo_a.logits), "interleaving changed A's image prefill");
  require(same(cb.output.logits, solo_b.logits), "interleaving changed B's image prefill");
  if (mtp) {
    require(same(m.session_draft(0, {7}).logits, draft_a.logits), "interleaving changed A's draft");
    require(same(m.session_draft(1, {7}).logits, draft_b.logits), "interleaving changed B's draft");
  }
  m.session_close(0);
  m.session_close(1);

  auto cancelled = m.session_prefill_begin(0, prompt, 32, 4, {}, nullptr, 0, &a);
  require(!m.session_prefill_advance(cancelled), "cancellation needs an unfinished prefill");
  bool rejected = false;
  try {
    (void)m.session_prefill_advance(cancelled, 3);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "invalid advance budget must be rejected");
  m.session_close(0);
  auto reused = m.session_prefill_begin(0, prompt, 32, 4);
  while (!m.session_prefill_advance(reused)) {
  }
  require(same(reused.output.logits, text.logits),
          "cancelled image prefill leaked into text slot reuse");
  (void)m.session_step(0, 7);
  m.session_close(0);
}

DGPP_TEST(qwen_image_prefill_ownership) {
  ownership(false);
}
DGPP_TEST(qwen_image_prefill_ownership_mtp) {
  ownership(true);
}

DGPP_TEST(qwen_image_prefill_attached_mtp_catchup) {
  QwenModel m(config, fixture, 64, 512, QwenResidency::Resident, nullptr, 0, 1, 2, true);
  const auto input = images(99, 4);
  const auto prompt = prompt_for(input);
  // A final-prompt snapshot leaves MTP one row behind. Its catch-up token
  // here is the first image row, so begin must expose the image too.
  (void)m.session_prefill(0, {prompt.begin(), prompt.begin() + 4});
  void* snapshot = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&snapshot, m.session_snapshot_bytes()));
  const auto meta = m.session_snapshot(0, snapshot);
  m.session_close(0);
  m.session_attach(0, snapshot, meta);
  const auto expected =
      m.session_prefill_resume_images(0, {prompt.begin() + 4, prompt.end()}, input, cuts, nullptr);
  const auto expected_draft = m.session_draft(0, {7});
  m.session_close(0);
  m.session_attach(1, snapshot, meta);
  auto cursor = m.session_prefill_begin(1, prompt, 32, 4, {}, nullptr, 4, &input);
  while (!m.session_prefill_advance(cursor)) {
  }
  require(same(cursor.output.logits, expected.logits),
          "yielding changed the attached image target");
  require(same(m.session_draft(1, {7}).logits, expected_draft.logits),
          "attached image MTP catch-up differs");
  m.session_close(1);
  m.session_release_snapshot(meta);
  DGPP_CUDA_OK(cudaFree(snapshot));
}

DGPP_TEST(qwen_image_prefill_shared_task_lifetime) {
  for (const bool mtp : {false, true}) {
    QwenModel m(config, fixture, 64, 512, QwenResidency::Resident, nullptr, 0, 1, 2, mtp);
    const auto input = images(99);
    const auto prompt = prompt_for(input);
    const auto expected = m.session_prefill_images(0, prompt, input, cuts, nullptr);
    const auto expected_draft = mtp ? m.session_draft(0, {7}) : QwenModel::Outputs{};
    m.session_close(0);
    PrefixArena<QwenModel> arena(&m, 2);
    int completions = 0;
    std::unique_ptr<PrefillTask<QwenModel>> task;
    {
      // The scheduler's input storage need not survive a yielded task.
      auto temporary_prompt = prompt;
      auto temporary_images = input;
      auto temporary_cuts = cuts;
      sched::SchedulerEngine::PrefixPrefill plan;
      plan.boundaries = &temporary_cuts;
      plan.images = &temporary_images;
      plan.snap_slot = 0;
      plan.snap_position = 8;
      plan.head_snap_slot = 1;
      plan.head_snap_position = 4;
      task = PrefillTask<QwenModel>::begin(m, arena, 0, temporary_prompt, 32, 4, plan,
          [&](const auto& ids, const auto& out) {
            require(ids == prompt, "yielded task lost its prompt");
            require(same(out.logits, expected.logits), "yielded task changed the image target");
            ++completions;
            return 7;
          });
      temporary_prompt.assign(prompt.size(), 99);
      temporary_images.front().rgb.assign(temporary_images.front().rgb.size(), 0);
      temporary_cuts.clear();
    }
    int64_t processed = 0;
    for (;;) {
      const auto progress = task->advance(4);
      require(progress.computed_tokens > 0 && progress.computed_tokens <= 4,
              "image task did not preserve its work bound");
      processed += progress.computed_tokens;
      if (progress.first_token >= 0) break;
    }
    require(processed == static_cast<int64_t>(prompt.size()) && completions == 1,
            "image task completion or token accounting differs");
    require(arena.position(0) == 8 && arena.position(1) == 4,
            "yielded task lost its snapshot chain");
    if (mtp)
      require(same(m.session_draft(0, {7}).logits, expected_draft.logits),
              "yielded image task changed the draft state");
    m.session_close(0);
    task.reset();
    arena.release(0);
    arena.release(1);
    require(m.kv_pool().blocks_in_use() == 0, "image task retained KV blocks");
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 2;
  fixture = argv[1];
  config = qwenfx::tiny_config();
  config.vision = QwenVisionConfig{};
  auto& vision = *config.vision;
  vision.depth = 1;
  vision.hidden = 32;
  vision.heads = 1;
  vision.intermediate = 64;
  vision.output = config.hidden_size;
  vision.tokens = {3, 2, 4};
  qwenfx::write_fixture(config, fixture, qwenfx::tiny_text_json(), qwenfx::tiny_quant_json(),
                        vision_tensors(vision));
  return test::run_all();
}
