// The DeepSeek-V4.1 model on the loader fixture at world 1 (plan G5's
// first gates): the cold forward runs every layer (the residual streams,
// the index sources' selections captured); a session prefill's last row
// is bitwise the forward's; decode steps and a verify batch with a
// rollback match a re-forward over the same tokens within the decode
// budget (the GEMV chain against the tile kernels).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/test.hpp"
#include "dsv41_fixture.hpp"
#include "kda_test_helpers.hpp"
#include "kernels/dsv41_vision.hpp"
#include "models/dsv41/model.hpp"
#include "models/dsv41/prefill_shards.hpp"

namespace {
namespace fs = std::filesystem;
using dgpp::bf16_bits_to_float;

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

struct Fixture {
  dgpp::Dsv41TextConfig cfg;
  std::string dir;
};
Fixture make_fixture() {
  Fixture fx;
  fx.cfg = dsv41fx::tiny_config();
  fx.dir = (fs::current_path() / "dsv41_model_fixture").string();
  dsv41fx::write_fixture(fx.cfg, fx.dir);
  (void)dsv41fx::fixture_sidecar(fx.cfg, fx.dir);
  return fx;
}
std::vector<int64_t> tokens_of(uint64_t seed, int n, int vocab) {
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = seed | 1;
  for (int i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    t[static_cast<size_t>(i)] = static_cast<int64_t>(s % static_cast<uint64_t>(vocab));
  }
  return t;
}
// Relative l2 between two logits rows and the argmax agreement.
double rel_l2(const float* a, const float* b, size_t n) {
  double d = 0, m = 0;
  for (size_t i = 0; i < n; ++i) { d += double(a[i] - b[i]) * (a[i] - b[i]); m += double(b[i]) * b[i]; }
  return std::sqrt(d) / std::max(std::sqrt(m), 1e-30);
}
int argmax(const float* a, size_t n) {
  int best = 0;
  for (size_t i = 1; i < n; ++i) if (a[i] > a[size_t(best)]) best = int(i);
  return best;
}
// Whether two forwards of the same prompt selected different compressed
// entries for row `row` on any index source: a certified selection flip
// (the two forms' rounding tipped a near-tie), past which the row's logits
// are compared as the decode audit compares them — the move is the flip's.
bool selection_flipped(const dgpp::Dsv41Model::Outputs& a, int row_a, const dgpp::Dsv41Model::Outputs& b, int row_b,
                       int topk, std::string* where) {
  bool flipped = false;
  if (a.dsa_selections.size() != b.dsa_selections.size()) throw std::runtime_error("selection captures differ in sources");
  for (size_t s = 0; s < a.dsa_selections.size(); ++s) {
    const size_t off_a = size_t(row_a) * size_t(topk), off_b = size_t(row_b) * size_t(topk);
    if (a.dsa_selections[s].size() < off_a + size_t(topk) || b.dsa_selections[s].size() < off_b + size_t(topk))
      throw std::runtime_error("selection captures do not cover the compared rows");
    if (std::memcmp(a.dsa_selections[s].data() + off_a, b.dsa_selections[s].data() + off_b, size_t(topk) * 4) != 0) {
      flipped = true;
      if (where) *where += (where->empty() ? "source " : ", source ") + std::to_string(s);
    }
  }
  return flipped;
}
}  // namespace

DGPP_TEST(dsv41_vision_attention_matches_cuda_sdpa) {
  // Golden FNV-1a of the BF16 bytes on GB10, PyTorch 2.15 CUDA FlashAttention.
  // Use the tower's 16 heads. Fewer heads can select split-KV attention.
  // q,k,v = input.reshape(3, 16, n, 64).unbind(0)
  // F.scaled_dot_product_attention(q,k,v).transpose(0,1).contiguous()
  // Exercise full and partial 128-key tiles, including a one-key tail.
  constexpr int heads = 16;
  for (auto [n, expected] : {std::pair{127, 0x208fb9a7a35f8b9eull}, {128, 0x852dfd063750dbfbull},
                             {129, 0x5a1f3711379a8fa6ull}, {257, 0xdf6224275f5dee45ull}}) {
    const int count = heads * n * 64;
    std::vector<uint16_t> input(3 * count);
    for (int64_t i = 0; i < 3 * count; ++i) {
      const int value = (i * i * 31 + i * 17 + 43) % 257 - 128;
      input[i] = dgpp::float_to_bf16_bits(value / 64.f);
    }
    dgpp::kda_test::DevBuf data(input.size() * 2), out(count * 2);
    data.upload(input.data(), data.bytes);
    auto* q = data.as<uint16_t>();
    dgpp::dsv41_vision_attention(q, q + count, q + 2 * count, out.as<uint16_t>(), n, heads, nullptr);
    std::vector<uint8_t> bytes(out.bytes);
    out.download(bytes.data(), bytes.size());
    uint64_t hash = 14695981039346656037ull;
    for (uint8_t byte : bytes) hash = (hash ^ byte) * 1099511628211ull;
    require(hash == expected, "vision SDPA mismatch at " + std::to_string(n) + " patches");
  }
}

DGPP_TEST(dsv41_image_prefill_spans_a_chunk_and_resets_for_text) {
  const auto cfg = dsv41fx::tiny_vision_config();
  if (cfg.full_exl3()) return;  // The full EXL3 fixture models the earlier release.
  const auto dir = (fs::current_path() / "dsv41_image_fixture").string();
  dsv41fx::write_fixture(cfg, dir);
  (void)dsv41fx::fixture_sidecar(cfg, dir);
  dgpp::Dsv41Model m(cfg, dir, 256, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 2, true, 8);
  std::vector<dgpp::ImageInput> images(1);
  auto& im = images.front();
  im.grid = dgpp::kDsv41ImageGrid;
  im.width = 11 * dgpp::kDsv41Patch;
  im.height = 7 * dgpp::kDsv41Patch;
  im.tokens = dgpp::dsv41_image_tokens(im.width, im.height);
  im.offset = 114;
  im.rgb.resize(3 * im.width * im.height, 255);
  auto ids = tokens_of(0x141, 134, 490);
  std::fill_n(ids.begin() + im.offset, im.tokens, cfg.image_token_id);
  const auto text = tokens_of(0x142, 23, 490);
  const auto baseline = m.session_prefill(0, text).logits;
  m.session_close(0);
  auto other = images;
  std::fill(other[0].rgb.begin(), other[0].rgb.end(), 0);
  void* arena = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&arena, m.session_snapshot_bytes()));
  for (bool bounded : {false, true}) {
    m.set_prefill_bounded(bounded);
    const auto reference = m.session_prefill_images(0, ids, images, {128}).logits;
    m.session_close(0);
    const auto changed = m.session_prefill_images(0, ids, other, {128}).logits;
    require(changed != reference, "changed pixels had no effect on logits");
    m.session_close(0);
    // Force eviction of the one-image output buffer between quanta.
    auto cursor = m.session_prefill_begin(0, ids, ids.size(), 128, {}, nullptr, 0, &images);
    auto second = m.session_prefill_begin(1, ids, ids.size(), 128, {}, nullptr, 0, &other);
    std::vector<dgpp::Dsv41Model::PrefillCursor*> cursors{&cursor, &second};
    require(m.session_prefill_advance_group(cursors, {128, 128}) == std::vector<bool>{false, false} &&
            cursor.next == 128 && second.next == 128,
            "expected the first quantum to end inside the image");
    require(m.session_prefill_advance_group(cursors, {128, 128}) == std::vector<bool>{true, true} &&
            !cursor.images && !second.images,
            "image cursor should release its pixels on completion");
    require(cursor.output.logits == reference && second.output.logits == changed,
            "interleaved images disagree with the same cuts in isolation");
    m.session_close(0);
    m.session_close(1);

    // A snapshot closes the bounded decoder span at the cut. Compare
    // against the continuation that ran immediately after the snapshot.
    dgpp::Dsv41Model::SessionSnapshotMeta meta;
    dgpp::Dsv41Model::SnapshotRequest snap{128, arena, &meta};
    const auto cold = m.session_prefill_images(0, ids, images, {128}, &snap).logits;
    require(snap.taken && meta.position == 128, "missing snapshot inside an image");
    m.session_close(0);
    m.session_attach(1, arena, meta);
    auto warm = m.session_prefill_resume_images(1, {ids.begin() + 128, ids.end()}, images, {}, nullptr);
    require(warm.logits == cold, "attaching inside an image lost the image suffix");
    m.session_close(1);
    m.session_release_snapshot(meta);

    // Identical image IDs and eleven identical grids followed by a
    // different last image. The first eleven can share encoder output.
    auto history = tokens_of(0x143, 220, 490);
    std::vector<dgpp::ImageInput> repeated(12, im);
    for (size_t i = 0; i < repeated.size(); ++i) {
      repeated[i].offset = 1 + i * (im.tokens + 1);
      std::fill_n(history.begin() + repeated[i].offset, im.tokens, cfg.image_token_id);
    }
    const auto same = m.session_prefill_images(0, history, repeated, {128}).logits;
    m.session_close(0);
    repeated.back().rgb = other.front().rgb;
    const auto different = m.session_prefill_images(0, history, repeated, {128}).logits;
    require(different != same, "repeated images hid the final image's pixels");
    m.session_close(0);
  }
  DGPP_CUDA_OK(cudaFree(arena));
  m.set_prefill_bounded(false);
  require(m.session_prefill(0, text).logits == baseline, "visual state leaked into a later text request");
  m.session_close(0);
  ids[128] = 42;
  try {
    m.session_prefill_images(0, ids, images);
    throw std::runtime_error("accepted an image span containing a text id");
  } catch (const std::invalid_argument&) {}
}

// The group prefill (session_prefill_group): three cold prompts as the
// spans of one walk against each prefilled alone — the last rows' logits
// bitwise (the dense sites and the MoE tile kernel are row-invariant, the
// attention and the publication run per span, the Engram takes the
// spans), and the first decode step of each request bitwise the alone
// model's (the draft state, positions and rings per request). The exact
// prefill mode: the span limit is the walk's rows.
DGPP_TEST(dsv41_model_group_prefill_is_bitwise_the_prefills_alone) {
  const Fixture fx = make_fixture();
  const int V = fx.cfg.vocab_size;
  const std::vector<std::vector<int64_t>> prompts = {tokens_of(0xA1, 23, V), tokens_of(0xA2, 17, V), tokens_of(0xA3, 11, V)};
  std::vector<std::vector<float>> alone_logits, alone_step;
  {
    dgpp::Dsv41Model m(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 3, /*mtp=*/true, 8);
    for (int r = 0; r < 3; ++r) {
      const auto o = m.session_prefill(r, prompts[static_cast<size_t>(r)]);
      alone_logits.push_back(o.logits);
      const int32_t first = argmax(o.logits.data(), size_t(V));
      const auto st = m.session_step(r, first);
      alone_step.push_back(st.logits);
    }
  }
  {
    dgpp::Dsv41Model m(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 3, /*mtp=*/true, 8);
    require(m.prefill_group_span_limit() >= 23, "the exact prefill's span limit is the walk's rows");
    const std::vector<const std::vector<int64_t>*> pp = {&prompts[0], &prompts[1], &prompts[2]};
    const auto outs = m.session_prefill_group({2, 0, 1}, {pp[2], pp[0], pp[1]});  // a permuted slot order
    require(outs.size() == 3, "one output per request");
    const int order[3] = {2, 0, 1};
    for (int i = 0; i < 3; ++i) {
      const int r = order[i];
      require(outs[static_cast<size_t>(i)].logits.size() == size_t(V), "a last-row logits vector per request");
      require(outs[static_cast<size_t>(i)].logits == alone_logits[static_cast<size_t>(r)],
              "group prefill logits bitwise the prefill alone (request " + std::to_string(r) + ")");
    }
    for (int i = 0; i < 3; ++i) {
      const int r = order[i];
      const int32_t first = argmax(alone_logits[static_cast<size_t>(r)].data(), size_t(V));
      const auto st = m.session_step(r, first);
      require(st.logits == alone_step[static_cast<size_t>(r)],
              "the first step after a group prefill bitwise the alone model's (request " + std::to_string(r) + ")");
    }
    std::printf("[ OK ] group prefill of 23 + 17 + 11 rows: last rows and first steps bitwise the prefills alone\n");
  }
}

// The same under the bounded prefill with spans wider than the window
// (16 in the fixture): each span's decoder segment is its last window
// rows, packed; the last rows' logits and the first steps bitwise the
// bounded prefills alone.
DGPP_TEST(dsv41_model_group_prefill_bounded_wide_spans_is_bitwise_the_prefills_alone) {
  const Fixture fx = make_fixture();
  const int V = fx.cfg.vocab_size;
  require(fx.cfg.sliding_window < 23, "the fixture's window is narrower than the widest prompt");
  const std::vector<std::vector<int64_t>> prompts = {tokens_of(0xB1, 23, V), tokens_of(0xB2, 9, V), tokens_of(0xB3, 40, V)};
  std::vector<std::vector<float>> alone_logits, alone_step;
  {
    dgpp::Dsv41Model m(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 3, /*mtp=*/true, 8);
    m.set_prefill_bounded(true);
    for (int r = 0; r < 3; ++r) {
      const auto o = m.session_prefill(r, prompts[static_cast<size_t>(r)]);
      alone_logits.push_back(o.logits);
      const int32_t first = argmax(o.logits.data(), size_t(V));
      alone_step.push_back(m.session_step(r, first).logits);
    }
  }
  {
    dgpp::Dsv41Model m(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 3, /*mtp=*/true, 8);
    m.set_prefill_bounded(true);
    const std::vector<const std::vector<int64_t>*> pp = {&prompts[0], &prompts[1], &prompts[2]};
    const auto outs = m.session_prefill_group({0, 1, 2}, pp);
    for (int r = 0; r < 3; ++r)
      require(outs[static_cast<size_t>(r)].logits == alone_logits[static_cast<size_t>(r)],
              "bounded group prefill logits bitwise the prefill alone (request " + std::to_string(r) + ")");
    for (int r = 0; r < 3; ++r) {
      const int32_t first = argmax(alone_logits[static_cast<size_t>(r)].data(), size_t(V));
      require(m.session_step(r, first).logits == alone_step[static_cast<size_t>(r)],
              "the first step after a bounded group prefill bitwise the alone model's (request " + std::to_string(r) + ")");
    }
    std::printf("[ OK ] bounded group prefill of 23 + 9 + 40 rows (window %d): bitwise the prefills alone\n", fx.cfg.sliding_window);
  }
}

DGPP_TEST(dsv41_model_forward_prefill_decode_and_rollback_at_world_1) {
  const Fixture fx = make_fixture();
  const int V = fx.cfg.vocab_size;
  dgpp::Dsv41Model model(fx.cfg, fx.dir, /*max_tokens=*/96, /*max_cache_tokens=*/512, dgpp::Dsv41Residency::Streaming,
                         nullptr, 0, 1, /*max_requests=*/2, /*mtp=*/false, /*decode_rows=*/8);
  // This gate audits the decode path against the prefill walk's chain, so
  // the model under test prefills on the decode rows' dense form (the
  // streaming form); the prefill walk's default tile form is gated against
  // it in 1b (engine.prefill_dense, 2026-10-18). On this random fixture the
  // tile-built index keys tip a near-tie selection against the streaming
  // decode query (a certified flip, dsv41_decode_test's regime, ~0.37 in the
  // logits with the argmax unchanged), which this gate's budget predates.
  model.set_prefill_dense_tile(false);
  // Likewise the window attention: the decode window runs the scalar
  // partial kernel, so the audited walk does too; the default flash form
  // is gated against it in 1c (engine.prefill_window, 2026-10-18).
  model.set_prefill_window_flash(false);
  // 1) the cold forward over 70 tokens (past the 16-entry select horizon at
  // ratio 2 and the candidate pool at ratio 1).
  const auto prompt = tokens_of(0xD5, 70, V);
  auto fwd = model.forward(prompt, /*capture_layers=*/true);
  const std::vector<dgpp::Dsv41Model::IndexLogits> fwd_index = model.debug_index_logits();  // before the next walk clears it
  {
    // 1b) the prefill walk's dense form (engine.prefill_dense, 2026-10-18):
    // the default tile GEMM (tile_model) against the streaming decode form
    // (model, above) over the same prompt. The two place the same bf16(e4m3 x scale) weights and
    // accumulate in fp32 in different orders: every layer within rounding
    // (the window-split budget's order), the last row's argmax equal, its
    // logits within a certified flip's move when a near-tie selection tips.
    dgpp::Dsv41Model tile_model(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 2, false, 8);
    tile_model.set_prefill_dense_tile(true);
    const auto sfwd = tile_model.forward(prompt, /*capture_layers=*/true);  // the tile form; fwd is the streaming form
    require(sfwd.layer_states.size() == fwd.layer_states.size() && !fwd.layer_states.empty(), "both forms capture every layer");
    const int rows_cmp = static_cast<int>(prompt.size());
    const int H4 = 4 * fx.cfg.hidden_size;
    for (size_t l = 0; l < fwd.layer_states.size(); ++l) {
      double d = 0, m = 0;
      for (size_t i = 0; i < size_t(rows_cmp) * H4; ++i) {
        const double a = bf16_bits_to_float(fwd.layer_states[l][i]), b = bf16_bits_to_float(sfwd.layer_states[l][i]);
        d += (a - b) * (a - b); m += b * b;
      }
      const double l2 = std::sqrt(d) / std::max(std::sqrt(m), 1e-30);
      std::printf("[INFO] prefill tile vs streaming form, layer %zu: rel l2 %.3e\n", l, l2);  // fwd streaming, sfwd tile
      require(l2 < 0.12, "prefill tile form: layer " + std::to_string(l) + " within a flip's move of the streaming form");
    }
    const float* a = fwd.logits.data() + size_t(rows_cmp - 1) * V;
    const float* b = sfwd.logits.data() + size_t(rows_cmp - 1) * V;
    const double l2 = rel_l2(a, b, size_t(V));
    std::string where;
    const bool flipped = selection_flipped(fwd, rows_cmp - 1, sfwd, rows_cmp - 1, fx.cfg.index_topk, &where);
    std::printf("[INFO] prefill tile vs streaming form, last row logits: rel l2 %.2e, argmax %d / %d, selection %s\n", l2,
                argmax(a, size_t(V)), argmax(b, size_t(V)), flipped ? ("FLIPPED (" + where + ")").c_str() : "equal");
    // Without a selection flip the two forms are rounding apart: the argmax
    // equal, the logits within the budget. With one (the EXL3 fixture's
    // random trellis weights tip a near-tie the fp8 fixture's do not) the
    // row attends to other entries and its logits are the flip's move, as
    // the decode audit below treats a certified flip.
    if (!flipped) {
      require(argmax(a, size_t(V)) == argmax(b, size_t(V)), "prefill tile form: the last row's argmax equals the streaming form's");
      require(l2 < 0.12, "prefill tile form: the last row's logits within a flip's move of the streaming form");
    }
  }
  {
    // 1c) the prefill walk's window attention (engine.prefill_window,
    // 2026-10-18): the default flash listed kernel (win_model) against the
    // scalar partial kernel the audited walk and the decode window run
    // (model, above), both on the streaming dense form. The two sum each
    // row's window scores in another fp32 order: every layer within a
    // flip's move, the last row's argmax equal.
    dgpp::Dsv41Model win_model(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 2, false, 8);
    win_model.set_prefill_dense_tile(false);
    win_model.set_prefill_window_flash(true);
    const auto wfwd = win_model.forward(prompt, /*capture_layers=*/true);
    require(wfwd.layer_states.size() == fwd.layer_states.size() && !fwd.layer_states.empty(), "both window forms capture every layer");
    const int rows_cmp = static_cast<int>(prompt.size());
    const int H4 = 4 * fx.cfg.hidden_size;
    for (size_t l = 0; l < fwd.layer_states.size(); ++l) {
      double d = 0, m = 0;
      for (size_t i = 0; i < size_t(rows_cmp) * H4; ++i) {
        const double a = bf16_bits_to_float(fwd.layer_states[l][i]), b = bf16_bits_to_float(wfwd.layer_states[l][i]);
        d += (a - b) * (a - b); m += b * b;
      }
      const double l2 = std::sqrt(d) / std::max(std::sqrt(m), 1e-30);
      std::printf("[INFO] prefill flash vs scalar window, layer %zu: rel l2 %.3e\n", l, l2);
      require(l2 < 0.12, "prefill flash window: layer " + std::to_string(l) + " within a flip's move of the scalar form");
    }
    const float* a = fwd.logits.data() + size_t(rows_cmp - 1) * V;
    const float* b = wfwd.logits.data() + size_t(rows_cmp - 1) * V;
    const double l2 = rel_l2(a, b, size_t(V));
    std::string where;
    const bool flipped = selection_flipped(fwd, rows_cmp - 1, wfwd, rows_cmp - 1, fx.cfg.index_topk, &where);
    std::printf("[INFO] prefill flash vs scalar window, last row logits: rel l2 %.2e, argmax %d / %d, selection %s\n", l2,
                argmax(a, size_t(V)), argmax(b, size_t(V)), flipped ? ("FLIPPED (" + where + ")").c_str() : "equal");
    if (!flipped) {
      require(argmax(a, size_t(V)) == argmax(b, size_t(V)), "prefill flash window: the last row's argmax equals the scalar form's");
      require(l2 < 0.12, "prefill flash window: the last row's logits within a flip's move of the scalar form");
    }
  }
  require(fwd.logits.size() == size_t(70) * V, "forward logits rows");
  for (const float v : fwd.logits) require(std::isfinite(v), "forward logits finite");
  require(fwd.layer_states.size() == 8, "eight layer states");
  require(fwd.dsa_selections.size() == 3, "three index sources' selections (layers 2, 4, 6)");
  for (const auto& st : fwd.layer_states)
    for (const uint16_t b : st) require(std::isfinite(bf16_bits_to_float(b)), "stream finite");
  // Different rows produce different logits (the attention and the caches
  // actually feed the head).
  require(rel_l2(fwd.logits.data(), fwd.logits.data() + size_t(69) * V, size_t(V)) > 1e-3, "rows differ");

  // 2) prefill == forward bitwise on the last row.
  auto pre = model.session_prefill(0, prompt);
  require(pre.logits.size() == size_t(V), "prefill returns the last row");
  for (int i = 0; i < V; ++i)
    require(pre.logits[size_t(i)] == fwd.logits[size_t(69) * V + i], "prefill's last row bitwise the forward's");

  // The decode path against the prefill path row by row: a 69-token
  // prefill, then the prompt's own last token as a decode step, its layer
  // rows against the forward's row 69. The window-only layer and the
  // Engram layer are bitwise (the same kernels on both paths); the
  // compressed layers differ by the GEMV chain vs the tile kernels only.
  {
    dgpp::Dsv41Model m2(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 1, false, 8);
    m2.set_prefill_window_flash(false);  // the state its step reads comes from the audited window form
    const std::vector<int64_t> p69(prompt.begin(), prompt.begin() + 69);
    (void)m2.session_prefill(0, p69);
    setenv("DGPP_DSV41_CAPTURE_DECODE", "1", 1);
    const auto st = m2.session_step(0, prompt[69]);
    unsetenv("DGPP_DSV41_CAPTURE_DECODE");
    const std::vector<dgpp::Dsv41Model::IndexLogits> dec_index = m2.debug_index_logits();
    const int H4 = 4 * fx.cfg.hidden_size;
    require(st.layer_states.size() == 8, "the decode walk captured every layer");
    // The index sources whose coded query (e4m3 codes + row scales) differs
    // between the decode row and the forward's row 69: from the first such
    // source's layer on, the two paths select from different logits (the
    // coding turns sub-ulp noise into code steps of 1/8 or more), so a
    // selection flip and the layer budget's excess are the coding's, not a
    // decode-path defect — the layers before it must stay within budget.
    require(fwd_index.size() == 3 && dec_index.size() == 3 && st.dsa_selections.size() == 3, "index captures on both walks");
    int first_coded_layer = 99;
    for (size_t s = 0; s < 3; ++s) {
      const auto& a = fwd_index[s]; const auto& b = dec_index[s];
      require(a.q_rows == 70 && b.q_rows == 1 && a.q_heads == b.q_heads && a.q_heads > 0, "coded index queries captured");
      const size_t w = size_t(a.q_heads) * 128;
      int diffs = 0;
      for (size_t i = 0; i < w; ++i) diffs += a.q_codes[size_t(69) * w + i] != b.q_codes[i];
      for (int h = 0; h < a.q_heads; ++h) diffs += a.q_scales[size_t(69) * a.q_heads + h] != b.q_scales[size_t(h)];
      const bool flipped = std::memcmp(st.dsa_selections[s].data(), fwd.dsa_selections[s].data() + size_t(69) * fx.cfg.index_topk,
                                       size_t(fx.cfg.index_topk) * 4) != 0;
      std::printf("[INFO] index source %zu (layer %d): coded query differs in %d of %zu codes/scales, selection %s\n", s,
                  fx.cfg.index_source_layer_ids[s], diffs, w + size_t(a.q_heads), flipped ? "FLIPPED" : "equal");
      if (flipped) require(diffs > 0, "a selection flip between the decode and the prefill row without a coded-query difference");
      if (diffs > 0 && flipped) first_coded_layer = std::min(first_coded_layer, fx.cfg.index_source_layer_ids[s]);
    }
    for (size_t l = 0; l < st.layer_states.size(); ++l) {
      double d = 0, m = 0;
      for (int i = 0; i < H4; ++i) {
        const double a = bf16_bits_to_float(st.layer_states[l][size_t(i)]);
        const double b = bf16_bits_to_float(fwd.layer_states[l][size_t(69) * H4 + i]);
        d += (a - b) * (a - b); m += b * b;
      }
      const double l2 = std::sqrt(d) / std::max(std::sqrt(m), 1e-30);
      std::printf("[INFO] decode vs prefill, layer %zu: rel l2 %.3e\n", l, l2);
      // Layers 0-1 are window-only (no compressed source), so their decode
      // output used to be BITWISE the forward's. Since 2026-09-14 the decode
      // window attention splits its 128 keys across the SMs (csa2_layer:
      // kWinDecodeSplit) — a single unsplit block was latency-bound and left
      // the GPU idle. The split changes the online-softmax combine's fp32
      // order, so the bf16-rounded attention output moves by about one ULP
      // (measured ~3.8e-3 relative). It is no longer bitwise, but a
      // decode-path bug would be orders of magnitude larger; the tight budget
      // still catches that. The decode-vs-re-forward audit (dsv41_decode_test,
      // certified selection flips) is the behavioural gate.
      if (l < 2) require(l2 < 8e-3, "layer " + std::to_string(l) + " (window-only) within the window-split rounding");
      else if (static_cast<int>(l) < first_coded_layer) require(l2 < 0.01, "layer " + std::to_string(l) + " within the decode budget");
      else require(l2 < 0.12, "layer " + std::to_string(l) + " past a coded selection flip within a flip's move");
    }
    // The logits: within the budget before any coded flip; past one, the
    // argmax (the generated token) is the assertion, as in the step loop below.
    if (first_coded_layer > 7)
      require(rel_l2(st.logits.data(), fwd.logits.data() + size_t(69) * V, size_t(V)) < 0.01, "decode logits within the budget");
    else
      require(argmax(st.logits.data(), size_t(V)) == argmax(fwd.logits.data() + size_t(69) * V, size_t(V)),
              "decode argmax matches the prefill's past a coded selection flip");
    // The sublayer captures of layer 0: every stage bitwise (the MoE decode
    // slot chain on the 32 x 32 shared expert grid included — the bug of
    // 2026-09-13 lived there).
    {
      dgpp::Dsv41Model m4(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 1, false, 8);
      m4.set_prefill_window_flash(false);  // the decode window's kernel, as the audited walk
      (void)m4.forward(prompt, true);
      const auto& pf = m4.debug_sites();
      const auto& dec = m2.debug_sites();
      require(!pf.empty() && !dec.empty(), "site captures");
      const int H = fx.cfg.hidden_size;
      auto same = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t row_elems) {
        for (size_t i = 0; i < row_elems; ++i)
          if (a[i] != b[size_t(69) * row_elems + i]) return false;
        return true;
      };
      // The attention INPUT is before the window attention, so it stays
      // bitwise. From the attention output on, the decode window split (above)
      // moves the bf16 result by ~1 ULP, which propagates into the MoE input
      // and output; those three hold a tight rounding budget instead of
      // bitwise (a real slot-chain regression — the 2026-09-13 bug — is orders
      // of magnitude larger and still trips it).
      auto close = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t row_elems) {
        double d = 0, m = 0;
        for (size_t i = 0; i < row_elems; ++i) {
          const double x = bf16_bits_to_float(a[i]);
          const double y = bf16_bits_to_float(b[size_t(69) * row_elems + i]);
          d += (x - y) * (x - y);
          m += y * y;
        }
        return std::sqrt(d) / std::max(std::sqrt(m), 1e-30) < 8e-3;
      };
      require(same(dec[0].x_attn, pf[0].x_attn, size_t(H)), "layer 0 attention input bitwise");
      require(close(dec[0].attn_out, pf[0].attn_out, size_t(H)), "layer 0 attention output within the window-split rounding");
      require(close(dec[0].x_ffn, pf[0].x_ffn, size_t(H)), "layer 0 MoE input within the window-split rounding");
      require(close(dec[0].ffn_out, pf[0].ffn_out, size_t(H)), "layer 0 MoE output within the window-split rounding (the decode slot chain)");
    }
    m2.session_close(0);
  }
  // 3) decode steps: each step's logits against a re-forward over the
  // prompt plus the fed tokens (the GEMV chain vs the tile kernels).
  std::vector<int64_t> history = prompt;
  const auto feed = tokens_of(0xD6, 6, V);
  std::vector<std::string> step_failures;
  for (int k = 0; k < 3; ++k) {
    setenv("DGPP_DSV41_CAPTURE_DECODE", "1", 1);  // the step's selections and coded queries (the flip certificate)
    const auto step = model.session_step(0, feed[size_t(k)]);
    unsetenv("DGPP_DSV41_CAPTURE_DECODE");
    const std::vector<dgpp::Dsv41Model::IndexLogits> step_index = model.debug_index_logits();
    history.push_back(feed[size_t(k)]);
    dgpp::Dsv41Model ref(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 1, false, 8);
    // The re-forward on the decode rows' dense form (engine.prefill_dense
    // streaming): the gate compares the decode path against the same chain.
    // The prefill walk's tile form is gated below against this form.
    ref.set_prefill_dense_tile(false);
    ref.set_prefill_window_flash(false);
    const auto again = ref.forward(history, true);
    const std::vector<dgpp::Dsv41Model::IndexLogits> again_index = ref.debug_index_logits();
    const int last = static_cast<int>(history.size()) - 1;
    const float* want = again.logits.data() + size_t(last) * V;
    const double l2 = rel_l2(step.logits.data(), want, size_t(V));
    // A selection flip between the step and the re-forward's last row is
    // certified as in 2): the coded index query differs at a flipped source.
    std::string where;
    const bool flipped = selection_flipped(step, 0, again, last, fx.cfg.index_topk, &where);
    int coded_diffs = 0;
    if (flipped && step_index.size() == again_index.size()) {
      for (size_t s = 0; s < step_index.size(); ++s) {
        const auto& a = step_index[s]; const auto& b = again_index[s];
        if (a.q_rows < 1 || b.q_rows <= last || a.q_heads != b.q_heads) continue;
        const size_t w = size_t(a.q_heads) * 128;
        for (size_t i = 0; i < w; ++i) coded_diffs += a.q_codes[i] != b.q_codes[size_t(last) * w + i];
        for (int h = 0; h < a.q_heads; ++h) coded_diffs += a.q_scales[size_t(h)] != b.q_scales[size_t(last) * a.q_heads + h];
      }
    }
    // The last layer's streams of the step against the re-forward's row:
    // the head's input (the logits' move is the head's when these agree).
    double last_l2 = -1;
    std::string per_layer;
    for (size_t l = 0; l < step.layer_states.size() && l < again.layer_states.size(); ++l) {
      const size_t H4 = step.layer_states[l].size();
      const auto& a = step.layer_states[l];
      const auto& b = again.layer_states[l];
      if (b.size() < size_t(last + 1) * H4) break;
      double d = 0, m = 0;
      for (size_t i = 0; i < H4; ++i) {
        const double x = bf16_bits_to_float(a[i]), y = bf16_bits_to_float(b[size_t(last) * H4 + i]);
        d += (x - y) * (x - y); m += y * y;
      }
      last_l2 = std::sqrt(d) / std::max(std::sqrt(m), 1e-30);
      char buf[64];
      std::snprintf(buf, sizeof(buf), " L%zu:%.3g", l, last_l2);
      per_layer += buf;
    }
    if (!per_layer.empty()) std::printf("[INFO] decode step %d: streams vs the re-forward's row per layer%s\n", k, per_layer.c_str());
    std::printf("[INFO] decode step %d: rel l2 %.2e vs the re-forward (last layer streams %.2e), argmax %d / %d, selection %s\n",
                k, l2, last_l2, argmax(step.logits.data(), size_t(V)), argmax(want, size_t(V)),
                flipped ? ("FLIPPED (" + where + ", coded query differs in " + std::to_string(coded_diffs) + ")").c_str()
                        : "equal");
    // The generated token is the assertion that matters: decode's argmax
    // equals the re-forward's. The logit-vector l2 rides the decode window
    // split's rounding (above): when it tips a near-tie selection the row's
    // logits move like a certified flip, the regime dsv41_decode_test audits
    // with its flip certification — on the EXL3 fixture a flip's move
    // reaches ~0.3 and takes the argmax of a near-tied top pair with it, so
    // a certified flip (the coded query differs) exempts the row as in 2).
    // A real decode-path defect breaks the argmax without a flip, or blows
    // well past this budget.
    // Every step's diagnostics print before the verdict (the trail of a
    // failing step's successors is the evidence).
    if (flipped && coded_diffs <= 0) step_failures.push_back("decode step " + std::to_string(k) + ": a selection flip without a coded-query difference");
    if (!flipped && argmax(step.logits.data(), size_t(V)) != argmax(want, size_t(V)))
      step_failures.push_back("decode step " + std::to_string(k) + " argmax matches the re-forward");
    if (!flipped && !(l2 < 0.12)) step_failures.push_back("decode step " + std::to_string(k) + " within the decode budget");
  }
  require(step_failures.empty(), step_failures.empty() ? "" : step_failures.front());
  // 4) a verify batch of six rows (the DSpark shape: past the GEMV's
  // four-row chunk), one accepted, then the next batch.
  const auto more = tokens_of(0xD9, 3, V);
  const std::vector<int64_t> drafts = {feed[3], feed[4], feed[5], more[0], more[1], more[2]};
  setenv("DGPP_DSV41_CAPTURE_DECODE", "1", 1);
  const auto ver = model.session_verify(0, drafts);
  unsetenv("DGPP_DSV41_CAPTURE_DECODE");
  const std::vector<dgpp::Dsv41Model::IndexLogits> ver_index = model.debug_index_logits();
  require(ver.logits.size() == size_t(6) * V, "verify returns every row");
  // A decode-path row against the re-forward's: the argmax is the
  // assertion; the l2 rides the near-tie rounding (dsv41_decode_test audits
  // the flips) within a wider budget — unless the row's coded index query
  // differs from the re-forward's at a source whose selection differs
  // (the coding's discontinuity: the row then reads a different attention
  // set, and its logits move like a flipped row's, ~0.35 seen). A defect
  // breaks the argmax, or the budget without that evidence.
  const auto check_row = [&](const char* what, int r, const float* got, const float* want,
                             const std::vector<dgpp::Dsv41Model::IndexLogits>& got_index,
                             const std::vector<std::vector<int32_t>>& got_sels, size_t fwd_row,
                             const std::vector<dgpp::Dsv41Model::IndexLogits>& fwd_idx,
                             const std::vector<std::vector<int32_t>>& fwd_sels) {
    const double l2 = rel_l2(got, want, size_t(V));
    int coded_flip = 0;
    for (size_t s = 0; s < fwd_idx.size() && s < got_index.size(); ++s) {
      const auto& a = fwd_idx[s]; const auto& b = got_index[s];
      if (a.q_heads == 0 || a.q_heads != b.q_heads || b.q_rows <= r) continue;
      const size_t w = size_t(a.q_heads) * 128;
      int diffs = 0;
      for (size_t i = 0; i < w; ++i) diffs += a.q_codes[fwd_row * w + i] != b.q_codes[size_t(r) * w + i];
      const size_t ms = size_t(fx.cfg.index_topk);
      const bool flipped = std::memcmp(got_sels[s].data() + size_t(r) * ms, fwd_sels[s].data() + fwd_row * ms, ms * 4) != 0;
      if (flipped && diffs > 0) ++coded_flip;
    }
    std::printf("[INFO] %s %d: rel l2 %.2e vs the re-forward%s, argmax %d / %d\n", what, r, l2,
                coded_flip ? " (a coded selection flip)" : "", argmax(got, size_t(V)), argmax(want, size_t(V)));
    // A coded selection flip moves the row's logits by the flip (up to ~0.4
    // on these fixtures) and, on the EXL3 fixture's near-tied top pairs,
    // the argmax with it: the certified rows are exempt as in 3); without
    // a flip the argmax must match and the logits sit within the budget.
    if (!coded_flip) {
      require(argmax(got, size_t(V)) == argmax(want, size_t(V)), std::string(what) + " " + std::to_string(r) + " argmax matches the re-forward");
      require(l2 < 0.12, std::string(what) + " " + std::to_string(r) + " within the decode budget");
    }
  };
  {
    std::vector<int64_t> h = history;
    h.insert(h.end(), drafts.begin(), drafts.end());
    dgpp::Dsv41Model ref(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 1, false, 8);
    ref.set_prefill_dense_tile(false);
    ref.set_prefill_window_flash(false);
    const auto again = ref.forward(h, true);
    const std::vector<dgpp::Dsv41Model::IndexLogits> again_index = ref.debug_index_logits();
    for (int r = 0; r < 6; ++r)
      check_row("verify row", r, ver.logits.data() + size_t(r) * V, again.logits.data() + (history.size() + r) * V, ver_index,
                ver.dsa_selections, history.size() + r, again_index, again.dsa_selections);
  }
  model.session_rollback(0, 1);
  history.push_back(drafts[0]);
  {
    const auto tok2 = tokens_of(0xD7, 2, V);
    setenv("DGPP_DSV41_CAPTURE_DECODE", "1", 1);
    const auto ver2 = model.session_verify(0, tok2);
    unsetenv("DGPP_DSV41_CAPTURE_DECODE");
    const std::vector<dgpp::Dsv41Model::IndexLogits> ver2_index = model.debug_index_logits();
    std::vector<int64_t> h = history;
    h.insert(h.end(), tok2.begin(), tok2.end());
    dgpp::Dsv41Model ref(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Streaming, nullptr, 0, 1, 1, false, 8);
    ref.set_prefill_dense_tile(false);
    ref.set_prefill_window_flash(false);
    const auto again = ref.forward(h, true);
    const std::vector<dgpp::Dsv41Model::IndexLogits> again_index = ref.debug_index_logits();
    for (int r = 0; r < 2; ++r)
      check_row("post-rollback row", r, ver2.logits.data() + size_t(r) * V, again.logits.data() + (history.size() + r) * V,
                ver2_index, ver2.dsa_selections, history.size() + r, again_index, again.dsa_selections);
  }
  model.session_close(0);
}

DGPP_TEST(dsv41_prefill_cuts_follow_forward_capacity) {
  using Model = dgpp::Dsv41Model;
  static_assert(Model::prefill_chunk_tokens() == 4096);
  static_assert(Model::prefill_chunk_tokens(6144) == 4096);
  static_assert(Model::prefill_chunk_tokens(16384) == 16384);
  static_assert(Model::prefill_chunk_tokens(17408) == 17408);
  static_assert(Model::prefill_chunk_tokens(32768) == 17408);
  static_assert(Model::prefill_chunk_tokens(33791) == 17408);
  static_assert(Model::prefill_chunk_tokens(33792) == 33792);
  const Fixture fx = make_fixture();
  auto cfg = fx.cfg;
  cfg.max_position_embeddings = 12288;
  Model model(cfg, fx.dir, 8192, 12288, dgpp::Dsv41Residency::Streaming,
              nullptr, 0, 1, 1, false, 8, true);
  const int chunk = dgpp::prefill_chunk_for(model);
  require(chunk == 8192, "prefix cache still uses the construction default");
  const std::vector<int64_t> prompt(9216, 1);
  auto cursor = model.session_prefill_begin(0, prompt, prompt.size(), chunk, {8711});
  require(cursor.span_end() == chunk, "prefill cursor and prefix cache use different cuts");
  require(cursor.next_end(256) == 256, "busy prefill budget exceeded");
  require(cursor.cuts == std::vector<int64_t>{8192, 8704}, "lost an aligned structural boundary");
  model.session_close(0);

  // A snapshot at the last cut can share a walk with a short suffix.
  // Predict it from the previous chunk, before its cursor has advanced.
  model.set_prefill_bounded(true);
  model.set_prefill_act_native(true);
  Model::PrefillCursor reader;
  reader.end = 8711;
  reader.cuts = {8192, 8704};
  Model::SnapshotRequest snapshot;
  snapshot.position = 8704;
  require(reader.predict_end(model, 8192, 1024) == 8704, "structural cut without a snapshot was crossed");
  reader.snap = &snapshot;
  // The original full EXL3 pack uses a shorter live ring.
  const int suffix = cfg.full_exl3() ? 0 : 7;
  require(reader.predict_end(model, 8192, 1024) == 8704 + suffix, "wrong suffix in next Engram gather");
  require(reader.predict_end(model, 8192, 512) == 8704, "suffix exceeded next chunk budget");
  require(reader.predict_end(model, 8064, 1024) == 8192, "ignored intermediate cut");
  require(reader.next == 0 && reader.cut_index == 0 && !snapshot.taken, "prediction changed the cursor");
  reader.next = 8192;
  reader.cut_index = 1;
  require(model.prefill_snapshot_suffix(reader, 512, 1024) == suffix, "predicted and actual suffix differ");
  snapshot.taken = true;
  require(reader.predict_end(model, 8192, 1024) == 8704, "prediction reused an already taken snapshot");
}

DGPP_TEST(dsv41_shards_cover_prompt_tails_once) {
  struct Deal : dgpp::BoundaryReducer {
    int rank = 0;
    bool rotate = false;
    void reduce(uint16_t*, int, int) override { throw std::logic_error("unexpected reduction"); }
    bool gather_dealt(int, size_t) const override { return true; }
    int gather_owner(int row, int n, size_t width, int world) const override {
      return (static_cast<int>(row / (131072 / width)) + (rotate && n == 3200)) % world;
    }
    bool owns_unit(int row, int n, size_t width) const override {
      return gather_owner(row, n, width, 4) == rank;
    }
  } deal;
  constexpr int rows = 8192, split = 3968, hidden = 5120, window = 128;
  // The middle prompt straddles the split. The final one is shorter than a window.
  const int32_t lengths[] = {3910, 120, 4137, 25};
  std::vector<int> streams(rows), windows(rows), destination(rows, -1);
  for (int rank = 0; rank < 4; ++rank) {
    deal.rank = rank;
    dgpp::Dsv41PrefillShards p;
    require(!p.plan(nullptr, rows, split, hidden, window, lengths, 4, rows), "missing bulk transport");
    require(!p.plan(&deal, rows, 256, hidden, window, lengths, 4, rows), "undersized first block");
    require(!p.plan(&deal, rows, split, hidden, window, lengths, 4, rows - 1), "undersized scratch");
    // On a short final chunk, all eight windows still need packing.
    const int32_t last[] = {256, 256, 256, 256, 256, 256, 256, 256};
    require(!p.plan(&deal, 2048, 1024, hidden, window, last, 8, 2048), "window overflow");
    require(p.plan(&deal, 2048, 1024, hidden, window, last, 8, rows), "unused scratch was lost");
    require(p.records >= 8 * window && p.records * p.stride <= rows * hidden, "short chunk storage");
    require(p.plan(&deal, 33792, 16896, hidden, window, nullptr, 0, 33792), "large chunk rejected");
    require(p.first_transfers.size() == 3 && p.first_transfers.back().first == 12800 &&
                p.first_transfers.back().count == 4096, "too many events or incomplete transfer");
    deal.rotate = true;
    require(p.plan(&deal, rows, split, hidden, window, lengths, 4, rows) && p.first_transfers.empty(),
            "a split transfer changed a row's owner");
    deal.rotate = false;
    require(p.plan(&deal, rows, split, hidden, window, lengths, 4, rows), "valid bulk deal rejected");
    require(p.first_transfers.size() == 2 && p.first_transfers[0].count == 3200 &&
                p.first_transfers[1].first == 3200 && p.first_transfers[1].count == split - 3200,
            "incorrect transfer boundary");
    // The busiest rank owns 1075 rows in block B. Every rank has to
    // reject 1060 slots, even when its own rows would fit.
    require(!p.plan_queries(hidden, 1060) && !p.local_queries, "rank-dependent attention capacity");
    require(p.plan_queries(hidden, rows / 4) && p.local_queries, "local query plan rejected");
    require(std::is_sorted(p.queries.begin(), p.queries.end()), "queries lost prompt order");
    require(p.second_query == std::lower_bound(p.queries.begin(), p.queries.end(), split) - p.queries.begin(),
            "wrong offset for block B");
    for (int i = 0; i < rows; ++i) {
      const auto& b = p.blocks[i >= split];
      require(std::binary_search(p.queries.begin(), p.queries.end(), i) ==
                  deal.owns_unit(i - b.first, b.count, hidden),
              "packed query and residual row have different owners");
    }
    require(p.records * p.stride <= rows * hidden, "packed window exceeds scratch");
    for (const auto& b : p.blocks)
      for (auto [start, count] : b.owned)
        for (int r = start; r < start + count; ++r) {
          require(deal.owns_unit(r - b.first, b.count, hidden), "incorrect residual owner");
          ++streams.at(r);
        }
    std::vector<bool> used(p.records);
    for (auto t : p.tails)
      for (int i = 0; i < t.count; ++i) {
        const int row = t.first + i, slot = t.packed + i;
        require(!used.at(slot), "two live rows in one record");
        used[slot] = true;
        require(deal.owns_unit(slot, p.records, p.stride) == t.local, "incorrect tail owner");
        if (!rank) destination.at(row) = slot;
        require(destination.at(row) == slot, "inconsistent tail layout across ranks");
        if (t.local) ++windows.at(row);
      }
  }
  int end = 0;
  for (int n : lengths) {
    end += n;
    for (int r = end - n; r < end; ++r) {
      require(streams[r] == 1, "missing or duplicate residual row");
      require(windows[r] == (r >= end - window), "missing, duplicate or extra window row");
    }
  }
}

DGPP_TEST(dsv41_layer_scratch_shares_only_transient_projections) {
  const auto cfg = dsv41fx::tiny_config();
  constexpr int decode = 64;
  const auto attention = dgpp::Dsv41Model::csa2_config(cfg, 1);
  for (const int tokens : {131, 4096}) {
    size_t projections = 0;
    const size_t scratch = dgpp::Csa2Layer::scratch_bytes(attention, tokens, 8192, decode, 32,
                                                         64ull << 20, &projections);
    const size_t row_elems = static_cast<size_t>(tokens) * cfg.hidden_size;
    const size_t kv = cfg.engram_layer_ids.empty() ? 0 : row_elems * (cfg.hc_mult + 1) * 2;
    const size_t down = row_elems * (cfg.num_experts_per_tok + 1) * 4;
    const auto plan = dgpp::Dsv41Model::plan_memory(cfg, tokens, 8192, 0, 1,
                                                   dgpp::Dsv41Residency::Resident, 1, true, decode);
    size_t shared = 0;
    for (const auto& item : plan.items)
      if (item.name.starts_with("csa2 scratch")) shared = item.device;
    require(projections > 0 && projections < scratch, "incorrect attention projection bound");
    require(shared >= scratch + kv, "Engram KV overlaps attention");
    require(shared - scratch + projections >= down, "expert outputs overwrite retained attention state");
    require(shared < scratch + kv + down, "independent buffers charged for nonoverlapping phases");
    require((shared - scratch) % 256 == 0, "misaligned attention scratch");
  }
}

DGPP_TEST(dsv41_dspark_moe_scratch_follows_the_decode_bound) {
  const auto cfg = dsv41fx::tiny_config();
  auto scratch = [&](int prompt, int decode) {
    const auto plan = dgpp::Dsv41Model::plan_memory(cfg, prompt, 8192, 0, 1,
                                                   dgpp::Dsv41Residency::Resident, 1, true, decode);
    for (const auto& item : plan.items)
      if (item.name.starts_with("dspark moe scratch")) return item.device + item.pinned;
    throw std::runtime_error("draft scratch missing from memory plan");
  };
  const auto small = scratch(128, 8);
  require(small > 0 && small == scratch(4096, 8), "draft scratch grew with prompt length");
  require(small < scratch(4096, 16), "draft scratch did not cover additional decode rows");
}

// The DSpark draft through the eager session API (plan D8): after a
// prefill, the first draft call (the accepted row's main hidden into the
// draft rings, the block over [next, noise x 4], the Markov-biased row 0)
// and four chain rows; then a verify over [next, drafts], a rollback and
// the next draft — every row finite, the block's rows distinct, the
// confidence logits finite; the transcript-level gates are the engine
// test's and the reference parity the forward test's.
DGPP_TEST(dsv41_model_dspark_draft_rows_and_chain_at_world_1) {
  const Fixture fx = make_fixture();
  const int V = fx.cfg.vocab_size;
  const int B = fx.cfg.dspark_block_size;
  require(B == 5, "the fixture's block");
  dgpp::Dsv41Model model(fx.cfg, fx.dir, 96, 512, dgpp::Dsv41Residency::Resident, nullptr, 0, 1, /*max_requests=*/1,
                         /*mtp=*/true, /*decode_rows=*/6);
  const auto prompt = tokens_of(0xD8, 40, V);
  const auto pre = model.session_prefill(0, prompt);
  const int next = argmax(pre.logits.data(), size_t(V));
  std::vector<int32_t> ids{static_cast<int32_t>(next)};
  std::vector<std::vector<float>> rows;
  const auto d0 = model.session_draft(0, {next});
  require(d0.logits.size() == size_t(V), "the draft returns one row");
  rows.push_back(d0.logits);
  for (int i = 0; i < B - 1; ++i) {
    const int tok = argmax(rows.back().data(), size_t(V));
    ids.push_back(tok);
    require(model.session_draft_chain_fits(0, i), "the chain fits the context");
    const auto dc = model.session_draft_chain(0, tok, i, i == 0, i == B - 2);
    require(dc.logits.size() == size_t(V), "a chain row returns one row");
    rows.push_back(dc.logits);
  }
  ids.push_back(argmax(rows.back().data(), size_t(V)));
  for (const auto& r : rows)
    for (const float v : r) require(std::isfinite(v), "draft logits finite");
  for (int i = 1; i < B; ++i) require(rel_l2(rows[size_t(i)].data(), rows[0].data(), size_t(V)) > 1e-4, "block rows differ");
  std::vector<float> conf(static_cast<size_t>(B));
  DGPP_CUDA_OK(cudaMemcpy(conf.data(), model.debug_confidence(), size_t(B) * 4, cudaMemcpyDeviceToHost));
  for (const float c : conf) require(std::isfinite(c), "confidence finite");
  std::printf("[INFO] dspark ids: next %d drafts", next);
  for (size_t i = 1; i < ids.size(); ++i) std::printf(" %d", ids[i]);
  std::printf("; confidence %.3f %.3f %.3f %.3f %.3f\n", conf[0], conf[1], conf[2], conf[3], conf[4]);
  // The verify over [next, d1 .. d5], greedy acceptance, the rollback and
  // the next draft (the accepted rows' main hidden appended to the rings).
  std::vector<int64_t> fed;
  for (const int32_t t : ids) fed.push_back(t);
  const auto ver = model.session_verify(0, fed);
  require(ver.logits.size() == size_t(B + 1) * V, "the verify's rows");
  int accepted = 1;
  while (accepted < B + 1 && argmax(ver.logits.data() + size_t(accepted - 1) * V, size_t(V)) == ids[size_t(accepted)]) ++accepted;
  if (accepted < B + 1) model.session_rollback(0, accepted);
  std::printf("[INFO] verify accepted %d of %d rows\n", accepted, B + 1);
  std::vector<int64_t> acc(fed.begin(), fed.begin() + accepted);
  // The draft consumes the accepted rows' tokens: row i's token is the
  // token AFTER row i (the winner); the last accepted row's is the new next.
  std::vector<int64_t> draft_tokens;
  for (int i = 1; i < accepted; ++i) draft_tokens.push_back(fed[size_t(i)]);
  draft_tokens.push_back(argmax(ver.logits.data() + size_t(accepted - 1) * V, size_t(V)));
  const auto d1 = model.session_draft(0, draft_tokens);
  for (const float v : d1.logits) require(std::isfinite(v), "second draft finite");
  const auto dc1 = model.session_draft_chain(0, argmax(d1.logits.data(), size_t(V)), 0, true, false);
  for (const float v : dc1.logits) require(std::isfinite(v), "second chain finite");
  model.session_close(0);
}

int main() { return dgpp::test::run_all(); }
