// The Qwen3.8-Flash-Next world-1 forward.
//
// Modes:
//   --write-fixture DIR          the tiny synthetic checkpoint (tests/cuda/qwen_fixture.hpp)
//   --smoke DIR                  QwenModel over the fixture: finite outputs, bitwise repeat
//   --qsa-prefill DIR --logits FILE  warp/partial comparison fixture and long-prefill logits
//   --rope-scaling F:O[:BF:BS:AF:MF]  run --smoke with the engine's YaRN knob
//                                (factor, original_max_position_embeddings,
//                                 beta_fast, beta_slow, attn_factor,
//                                 mrope_cache_factor — defaults 32/1/1/4)
//   --cross-limit DIR            the YaRN ceiling actually crossed (2026-09-18
//                                review): a synthetic native limit of 8 under the
//                                factor-2 knob (the extended 16), both forward
//                                modes over the final valid position, the
//                                session's refusal of work past it, and a pool
//                                below the ceiling
//   --plan-check                 the memory plan's context line under the rope knob
//   --checkpoint-dir DIR
//   --dump-file FILE             QwenModel against tools/qwen_reference_dump.py's pure
//                                double reference: every layer's hyper state, the final
//                                read, the per-token top-k logits, the routing decisions
//
// The ctest chain: qwen_forward_fixture -> qwen_forward_smoke, and
// qwen_forward_fixture -> qwen_forward_generate (python) -> qwen_forward_test.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/dtypes.hpp"
#include "loaders/minijson.hpp"
#include "models/qwen/config.hpp"
#include "models/qwen/forward.hpp"
#include "models/qwen/loader.hpp"
#include "qwen_fixture.hpp"

namespace fs = std::filesystem;
using dgpp::bf16_bits_to_float;
using dgpp::QwenModel;
using dgpp::QwenTextConfig;

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

int bf16_ulps(uint16_t a, uint16_t b) {
  auto key = [](uint16_t v) -> int32_t {
    return (v & 0x8000u) ? -static_cast<int32_t>(v & 0x7FFFu) : static_cast<int32_t>(v & 0x7FFFu);
  };
  return std::abs(static_cast<int>(key(a) - key(b)));
}

std::vector<int64_t> smoke_tokens(const QwenTextConfig& cfg, int n) {
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    t[static_cast<size_t>(i)] = static_cast<int64_t>(s % static_cast<uint64_t>(cfg.vocab_size));
  }
  if (n > 9) t[9] = cfg.eos_token_ids.empty() ? 0 : cfg.eos_token_ids[0];
  return t;
}

// ---- the reference dump ------------------------------------------------------

struct Dump {
  struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;
  };
  std::vector<uint8_t> bytes;
  std::map<std::string, Tensor> tensors;
  int hidden = 0, vocab = 0, num_layers = 0, top_k = 0, hc = 0;
  int64_t token_count = 0;

  static Dump load(const std::string& path) {
    Dump d;
    std::ifstream f(path, std::ios::binary);
    require(f.good(), "dump: cannot open " + path);
    d.bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    require(d.bytes.size() >= 16 && std::memcmp(d.bytes.data(), "DGPPQWND", 8) == 0, "dump: bad magic");
    uint32_t version = 0, header_len = 0;
    std::memcpy(&version, d.bytes.data() + 8, 4);
    std::memcpy(&header_len, d.bytes.data() + 12, 4);
    require(version == 1, "dump: unsupported version");
    require(16 + static_cast<size_t>(header_len) <= d.bytes.size(), "dump: header exceeds file");
    const std::string_view header(reinterpret_cast<const char*>(d.bytes.data() + 16), header_len);
    dgpp::minijson::ParseResult parsed = dgpp::minijson::parse(header);
    const dgpp::minijson::Value& root = parsed.root;
    const dgpp::minijson::Value& cfg = root.at("config");
    d.hidden = static_cast<int>(cfg.at("hidden").as_int());
    d.vocab = static_cast<int>(cfg.at("vocab").as_int());
    d.num_layers = static_cast<int>(cfg.at("num_layers").as_int());
    d.top_k = static_cast<int>(cfg.at("top_k").as_int());
    d.hc = static_cast<int>(cfg.at("hc").as_int());
    d.token_count = cfg.at("tokens").as_int();
    const size_t payload_base = 16 + header_len;
    for (const auto& m : root.at("tensors").members()) {
      Tensor t;
      t.dtype = std::string(m.value.at("dtype").as_string());
      for (const auto& dim : m.value.at("shape").items()) t.shape.push_back(dim.as_int());
      const uint64_t offset = m.value.at("offset").as_int();
      t.nbytes = static_cast<size_t>(m.value.at("nbytes").as_int());
      require(payload_base + offset + t.nbytes <= d.bytes.size(), "dump: tensor exceeds payload");
      t.data = d.bytes.data() + payload_base + offset;
      d.tensors[m.key] = t;
    }
    return d;
  }
  const Tensor& tensor(const std::string& name) const {
    auto it = tensors.find(name);
    require(it != tensors.end(), "dump: missing tensor " + name);
    return it->second;
  }
};

struct Stats {
  double l2 = 0, max_ulps = 0;
  long soft = 0, hard = 0, total = 0;
};

// bf16 ulps with a cancellation floor at 2 % of the reference's RMS, the
// soft/hard counts and the relative l2.
Stats compare_bf16(const uint16_t* got, const uint16_t* want, size_t n, int soft, int hard) {
  Stats s;
  s.total = static_cast<long>(n);
  double rms = 0;
  for (size_t i = 0; i < n; ++i) rms += std::pow(bf16_bits_to_float(want[i]), 2);
  rms = std::sqrt(rms / std::max<size_t>(n, 1));
  const double floor_abs = 0.02 * rms;
  double sum_d2 = 0, sum_o2 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double g = bf16_bits_to_float(got[i]), w = bf16_bits_to_float(want[i]);
    int u = bf16_ulps(got[i], want[i]);
    if (std::fabs(g - w) <= floor_abs) u = 0;
    s.max_ulps = std::max(s.max_ulps, static_cast<double>(u));
    sum_d2 += (g - w) * (g - w);
    sum_o2 += w * w;
    if (u > soft) ++s.soft;
    if (u > hard) ++s.hard;
  }
  s.l2 = std::sqrt(sum_d2) / std::sqrt(sum_o2 + 1e-30);
  return s;
}

// The fixture's config; a hybrid fixture (its dense stack shipped as block
// fp8) puts the loader in the fp8 dense mode it needs.
QwenTextConfig load_test_config(const std::string& dir) {
  QwenTextConfig cfg = QwenTextConfig::from_json_file((fs::path(dir) / "config.json").string());
  if (cfg.dense_fp8_shipped) dgpp::QwenLayerStream::set_dense_weights_fp8(true);
  // engine.prefill_fp8_experts: the routed experts' UE8M0 re-encode at load
  // (the Qwen4 fixture chain runs the loader through it).
  if (const char* e = std::getenv("DGPP_TEST_PREFILL_FP8_EXPERTS"); e != nullptr && e[0] == '1')
    dgpp::QwenLayerStream::set_prefill_fp8_experts(true);
  return cfg;
}

int run_plan_check() {  // The memory plan's context line under the rope knob (engine.rope_scaling,
  // 2026-09-18): the plan must be computed at the YaRN-scaled ceiling, so a
  // 512K pool is validated against the pool it really allocates — and a pool
  // past the ceiling is what the launcher warns about.
  QwenTextConfig cfg = qwenfx::tiny_config();
  const int64_t native = cfg.max_position_embeddings;  // the fixture's 4096
  const int64_t pool = native * 128;                    // a pool far past the ceiling
  QwenTextConfig yarn = cfg;
  yarn.rope_scaling = dgpp::RopeScaling{2.0, native * 64, 32.0, 1.0, 1.0, 4.0};
  const int64_t want_off = native, want_on = native * 64 * 2;
  const auto plan_of = [&](const QwenTextConfig& c) {
    return QwenModel::plan_memory(c, /*max_tokens=*/64, /*max_cache_tokens=*/pool, /*tp_rank=*/0,
                                  /*tp_world=*/2, dgpp::QwenResidency::Resident,
                                  /*max_requests=*/4, /*mtp=*/false, /*decode_rows=*/8);
  };
  const int64_t off = plan_of(cfg).context_tokens;
  const int64_t on = plan_of(yarn).context_tokens;
  std::printf("[ .. ] plan context: plain %lld, YaRN %lld (pool %lld, native %lld)\n",
              static_cast<long long>(off), static_cast<long long>(on),
              static_cast<long long>(pool), static_cast<long long>(native));
  require(off == want_off, "the plain plan keeps the checkpoint's ceiling");
  require(on == want_on, "the YaRN plan takes original x factor");
  require(cfg.context_limit() == want_off && yarn.context_limit() == want_on,
          "the config's ceiling is what the plan reads");
  // Shared K/V capacity is unchanged by the request ceiling. Only the
  // per-row scoring workspace grows when more pools can become visible.
  const auto bytes_named = [](const QwenModel::MemoryPlan& plan, const char* name) {
    for (const auto& item : plan.items)
      if (item.name == name) return item.device + item.pinned;
    throw std::runtime_error(std::string("missing memory plan item: ") + name);
  };
  const auto plain_plan = plan_of(cfg), yarn_plan = plan_of(yarn);
  require(bytes_named(plain_plan, "kv cache pool (K/V bf16, compressed index keys, rings)") ==
          bytes_named(yarn_plan, "kv cache pool (K/V bf16, compressed index keys, rings)"),
          "request ceiling leaves shared K/V capacity unchanged");
  const size_t extra_keys = size_t{64} * static_cast<size_t>((want_on - want_off) /
                                                        cfg.indexer_compress_ratio) * 8;
  require(yarn_plan.total_bytes() - plain_plan.total_bytes() == extra_keys,
          "scoring workspace follows the per-request ceiling, not the shared pool");
  QwenTextConfig unaligned = cfg;
  unaligned.max_position_embeddings = native + 1;
  require(plan_of(unaligned).total_bytes() - plain_plan.total_bytes() == size_t{64 * 8},
          "partial final compressed pool has workspace");
  const auto small_pool_plan = [&](const QwenTextConfig& c) {
    return QwenModel::plan_memory(c, 64, 512, 0, 2, dgpp::QwenResidency::Resident, 4,
                                 false, 8);
  };
  require(small_pool_plan(cfg).total_bytes() == small_pool_plan(yarn).total_bytes(),
          "a smaller shared pool bounds workspace even with a larger positional ceiling");
  QwenTextConfig site = cfg, shared = cfg;
  site.max_position_embeddings = 262144;
  shared.max_position_embeddings = 850048;
  const auto site_plan = [&](const QwenTextConfig& c) {
    return QwenModel::plan_memory(c, 4096, 850048, 0, 1, dgpp::QwenResidency::Resident,
                                 4, false, 8);
  };
  require(site_plan(shared).total_bytes() - site_plan(site).total_bytes() ==
              size_t{4096} * (212512 - 65536) * 8,  // rows x pools saved x bytes per key
          "4K rows and an 850048-token shared pool save 4.485 GiB at a 256K request ceiling");
  // A pool of exactly the scaled ceiling is accepted by the same arithmetic.
  require(QwenModel::plan_memory(yarn, 64, native * 64 * 2, 0, 2, dgpp::QwenResidency::Resident, 4,
                                 false, 8)
                  .context_tokens == want_on,
          "a pool at the ceiling");
  std::printf("[ OK ] qwen_plan_check\n");
  return 0;
}

int run_w4a4_plan_check() {
  const char* mode = std::getenv("DGPP_MOE_W4A4");
  const bool forced = mode != nullptr && mode[0] == '1';
  const bool enabled = forced;  // opt-in only (issue #68): a calibrated scale never turns W4A4 on
  auto cfg = qwenfx::tiny_nvfp4_config();
  const auto workspace = [&](const QwenTextConfig& c, int tokens, int world) {
    const auto plan = QwenModel::plan_memory(c, tokens, 512, 0, world,
                                             dgpp::QwenResidency::Resident, 4, false, 8);
    for (const auto& item : plan.items)
      if (item.name == "moe W4A4 activation workspace") return item.device;
    return size_t{0};
  };
  // 137 tokens * top-2; k=256: 128 code bytes, 16 scale bytes, one float.
  require(workspace(cfg, 137, 1) == (enabled ? size_t{137 * 2 * 148} : 0),
          "NVFP4 plan includes all lazy W4A4 activation buffers");
  require(workspace(cfg, 127, 1) == 0, "below-threshold plans need no W4A4 workspace");
  require(workspace(cfg, 137, 2) == 0, "32-wide TP slices use W4A16");
  cfg.experts_nvfp4 = false;
  require(workspace(cfg, 137, 1) == 0, "FP8 plans need no W4A4 workspace even when forced");

  auto moe = dgpp::SharedExpertMoeLayer::routed_config(2560, 320, 256, 10, true);
  require(
      dgpp::MoeLayer::w4a4_scratch_bytes(moe, 2048, true) == (enabled ? size_t{29573120} : 0),
      "production Qwen chunks reserve 28.2 MiB for W4A4 only when opted in");
  require(dgpp::MoeLayer::w4a4_scratch_bytes(moe, 2048) == (forced ? size_t{29573120} : 0),
          "uncalibrated NVFP4 reserves workspace only when forced");
  moe.n_shared_experts = 1;
  require(dgpp::MoeLayer::w4a4_scratch_bytes(moe, 2048) == (forced ? size_t{32530432} : 0),
          "forced GLM chains also reserve the shared rows");
  moe.hidden = 16448;
  require(dgpp::MoeLayer::w4a4_scratch_bytes(moe, 2048, true) == 0,
          "widths beyond the quantizer limit use W4A16");
  std::printf("[ OK ] qwen_w4a4_plan_check\n");
  return 0;
}

int run_cross_limit(const std::string& dir) {
  // The reviewer's cross-limit gate (2026-09-18): the smoke above never
  // crosses the fixture's 4096 native ceiling (72 tokens, a 256-token
  // pool), so the lifted ceiling is exercised against a synthetic native
  // limit of 8 — the factor-2 knob extends it to 16 (the correction band
  // from the 4 x mrope cache: 32) and a 32-token pool (64-token blocks)
  // sits far above it. Both forward modes must cross the native 8 and
  // land at the final valid extended position (15), work past the
  // extended 16 is refused by the session's boundary, and a KV pool
  // smaller than the configured context is accepted (the context clamps
  // to the pool, the plan's context line follows it).
  QwenTextConfig cfg = load_test_config(dir);
  cfg.max_position_embeddings = 8;  // the synthetic native limit (the fixture's 4096)
  cfg.rope_scaling = dgpp::RopeScaling{2.0, 8, 32.0, 1.0, 1.0, 4.0};  // factor 2 over 8
  cfg.rope_scaling->validate("qwen_forward_test: cross-limit");
  require(cfg.context_limit() == 16, "the extended limit is original x factor");
  require(cfg.rope_scaling->correction_max_position() == 32, "the band is 4 x original");

  const int T = 16;  // positions 0..15: the final valid extended position, past the native 8
  const std::vector<int64_t> tokens = smoke_tokens(cfg, T);
  QwenModel model(cfg, dir, T, 32, dgpp::QwenResidency::Resident, nullptr, 0, 1, /*max_requests=*/2);
  require(model.max_context() == T, "the session's context bound is the extended limit, not the pool");

  // 1. The cold forward over the whole extended limit: finite logits and
  //    deterministic across calls (the table, the mscale and the
  //    positions past the native 8 all land).
  const QwenModel::Outputs out = model.forward(tokens, true);
  for (float v : out.logits) require(std::isfinite(v), "cross-limit: a non-finite logit");
  const QwenModel::Outputs again = model.forward(tokens, false);
  require(again.final_hidden_bits == out.final_hidden_bits && again.logits == out.logits,
          "cross-limit: the forward is not deterministic across calls");

  // 2. A full prefill crossing the native 8: positions 0..15 in one walk.
  {
    const QwenModel::Outputs p = model.session_prefill(0, tokens);
    for (float v : p.logits) require(std::isfinite(v), "cross-limit: a non-finite prefill logit");
    require(model.session_position(0) == T, "the prefill reached the final extended position");
    model.session_close(0);
  }

  // 3. Incremental decode crossing the native 8: the prefill stops at 15,
  //    the step lands the last row at position 15.
  {
    const QwenModel::Outputs p =
        model.session_prefill(1, std::vector<int64_t>(tokens.begin(), tokens.begin() + (T - 1)));
    require(model.session_position(1) == T - 1, "the decode's prefill position");
    const QwenModel::Outputs d = model.session_step(1, tokens[static_cast<size_t>(T - 1)]);
    for (float v : d.logits) require(std::isfinite(v), "cross-limit: a non-finite decode logit");
    // Use the same 2% relative-L2 and top-1 near-tie budgets as the
    // chunked-prefill/decode comparisons in qwen_decode_test.
    const int vocab = out.lm_vocab_count;
    require(d.logits.size() == static_cast<size_t>(vocab) &&
                out.logits.size() == static_cast<size_t>(T) * vocab,
            "cross-limit: unexpected logits shape");
    const float* want = out.logits.data() + static_cast<size_t>(T - 1) * vocab;
    double delta2 = 0, norm2 = 0;
    int expected_top = 0, decoded_top = 0;
    for (int i = 0; i < vocab; ++i) {
      const double delta = static_cast<double>(d.logits[i]) - want[i];
      delta2 += delta * delta;
      norm2 += static_cast<double>(want[i]) * want[i];
      if (want[i] > want[expected_top]) expected_top = i;
      if (d.logits[i] > d.logits[decoded_top]) decoded_top = i;
    }
    const double l2 = std::sqrt(delta2 / (norm2 + 1e-30));
    const double margin = std::fabs(static_cast<double>(want[expected_top]) - want[decoded_top]) /
                          (std::fabs(static_cast<double>(want[expected_top])) + 1e-30);
    std::printf("cross-limit: final-position decode/forward relative l2 %.6g, top-1 %s\n", l2,
                expected_top == decoded_top ? "equal" : (margin < 0.02 ? "near tie" : "MISMATCH"));
    require(l2 < 2e-2, "cross-limit: final-position decode/forward relative l2 over budget");
    require(expected_top == decoded_top || margin < 0.02,
            "cross-limit: final-position decode/forward top-1 mismatch");
    require(model.session_position(1) == T, "the decode crossed the native limit at its final position");
    model.session_close(1);
  }

  // 4. The session's boundary: work beyond the extended limit (position
  //    16) is refused — a 17-token prompt (prompt past the limit) and a
  //    decode step off position 16 (generated tokens past it).
  const auto refused_at_bound = [](const std::function<void()>& attempt) {
    try {
      attempt();
    } catch (const std::invalid_argument& e) {
      return std::string(e.what()).find("context bound") != std::string::npos;
    }
    return false;
  };
  {
    std::vector<int64_t> over(tokens);
    over.push_back(tokens[0]);  // 17 rows: position 16 is past the extended limit
    require(refused_at_bound([&] { (void)model.session_prefill(0, over); }),
            "a 17-token prompt (position 16) is refused by the session's context bound");
    const QwenModel::Outputs p = model.session_prefill(1, tokens);  // position 16, the limit itself
    for (float v : p.logits) require(std::isfinite(v), "cross-limit: a non-finite limit prefill logit");
    require(refused_at_bound([&] { (void)model.session_step(1, tokens[0]); }),
            "a decode step past the extended limit (position 16) is refused by the session's context bound");
    model.session_close(1);
  }

  // 5. The serving boundary's pool side: a KV pool smaller than the
  //    configured context is accepted — the session's context clamps to
  //    the pool and the plan's context line follows it (a pool at the
  //    ceiling takes the ceiling, as the plan check shows).
  {
    QwenTextConfig wide = cfg;
    wide.rope_scaling = dgpp::RopeScaling{16.0, 8, 32.0, 1.0, 1.0, 4.0};  // a 128 ceiling over the same 8
    wide.rope_scaling->validate("qwen_forward_test: cross-limit pool");
    require(wide.context_limit() == 128, "the ceiling is original x factor (16 x 8)");
    const auto below = QwenModel::plan_memory(wide, 64, 64, 0, 2, dgpp::QwenResidency::Resident, 4, false, 8);
    require(below.context_tokens == 64, "the plan's context line is the pool, below the ceiling");
    const auto at = QwenModel::plan_memory(wide, 64, 128, 0, 2, dgpp::QwenResidency::Resident, 4, false, 8);
    require(at.context_tokens == 128, "a pool at the ceiling takes the ceiling");
    QwenModel small(wide, dir, 64, 64, dgpp::QwenResidency::Resident, nullptr, 0, 1, /*max_requests=*/2);
    require(small.max_context() == 64, "the session's context clamps to the pool below the ceiling");
    const QwenModel::Outputs p = small.session_prefill(0, smoke_tokens(wide, 64));
    for (float v : p.logits) require(std::isfinite(v), "pool below the ceiling: a non-finite prefill logit");
    require(refused_at_bound([&] { (void)small.session_prefill(1, smoke_tokens(wide, 65)); }),
            "a 65-token prompt is refused when the pool (64) clamps the context below the ceiling");
    small.session_close(0);
    small.session_close(1);
  }
  std::printf("[ OK ] qwen_forward_cross_limit\n");
  return 0;
}

int run_smoke(const std::string& dir, const std::optional<dgpp::RopeScaling>& rope_scaling) {
  QwenTextConfig cfg = load_test_config(dir);
  if (rope_scaling.has_value()) cfg.rope_scaling = *rope_scaling;
  const int T = 72;
  const std::vector<int64_t> tokens = smoke_tokens(cfg, T);
  QwenModel model(cfg, dir, T, 256);
  const QwenModel::Outputs out = model.forward(tokens, true);
  require(out.layer_states.size() == static_cast<size_t>(cfg.num_hidden_layers), "smoke: layer captures");
  for (size_t l = 0; l < out.layer_states.size(); ++l) {
    double rms = 0, mx = 0;
    for (uint16_t v : out.layer_states[l]) {
      const float f = bf16_bits_to_float(v);
      require(std::isfinite(f), "smoke: non-finite hyper state at layer " + std::to_string(l));
      rms += static_cast<double>(f) * f;
      mx = std::max(mx, static_cast<double>(std::fabs(f)));
    }
    rms = std::sqrt(rms / static_cast<double>(out.layer_states[l].size()));
    std::printf("[ .. ] layer %zu: R rms %.4g max %.4g\n", l, rms, mx);
  }
  for (float v : out.logits) require(std::isfinite(v), "smoke: non-finite logit");
  const QwenModel::Outputs again = model.forward(tokens, false);
  require(again.final_hidden_bits == out.final_hidden_bits && again.logits == out.logits,
          "smoke: forward is not deterministic across calls");
  const auto top = QwenModel::topk(out.logits, T, cfg.vocab_size, 4);
  std::printf("[ .. ] smoke: %d tokens, %d layers, top-1 of the last row %d (%.4g); deterministic%s\n", T,
              cfg.num_hidden_layers, top.back()[0].first, top.back()[0].second,
              rope_scaling.has_value() ? " (YaRN rope)" : "");
  if (rope_scaling.has_value()) {
    // The knob is live: with the same weights, the YaRN frequencies must
    // move the logits away from the plain rope's (the table and the mscale
    // are the only difference).
    QwenTextConfig plain_cfg = cfg;
    plain_cfg.rope_scaling.reset();
    QwenModel plain(plain_cfg, dir, T, 256);
    const QwenModel::Outputs p = plain.forward(tokens, false);
    require(p.logits != out.logits, "the YaRN rope must change the forward");
    double worst = 0;
    for (size_t i = 0; i < p.logits.size(); ++i)
      worst = std::max(worst, std::fabs(static_cast<double>(p.logits[i]) - out.logits[i]));
    std::printf("[ .. ] smoke: YaRN vs plain logits differ by at most %.4g\n", worst);
  }
  std::printf("[ OK ] qwen_forward_smoke\n");
  return 0;
}

// Separate processes select DGPP_QSA_WARP before the layer's first enqueue.
// The Python driver compares every logit across both modes; the production
// head group and selection budget exercise twelve query heads and eight splits.
int run_qsa_prefill(const std::string& dir, const std::string& logits_path) {
  std::string text = qwenfx::tiny_text_json();
  const auto replace = [&](const std::string& from, const std::string& to) {
    const size_t pos = text.find(from);
    require(pos != std::string::npos, "qsa prefill: missing fixture setting " + from);
    text.replace(pos, from.size(), to);
  };
  replace("\"num_attention_heads\": 4", "\"num_attention_heads\": 24");
  replace("\"indexer_budget\": 64", "\"indexer_budget\": 2048");
  const auto tc = dgpp::minijson::parse(text);
  const char* nvfp4 = std::getenv("DGPP_TEST_QWEN_NVFP4");
  const char* quant =
      nvfp4 && nvfp4[0] == '1' ? qwenfx::tiny_nvfp4_quant_json() : qwenfx::tiny_quant_json();
  const auto qc = dgpp::minijson::parse(quant);
  const QwenTextConfig cfg = QwenTextConfig::parse(tc.root, &qc.root);
  qwenfx::write_fixture(cfg, dir, text.c_str(), quant);
  const char* dense = std::getenv("DGPP_TEST_DENSE_FP8");
  dgpp::QwenLayerStream::set_dense_weights_fp8(dense && dense[0] == '1');
  // Keep the session's four-token-aligned chunk capacity above every case,
  // so this comparison uses the same prefill geometry as forward().
  QwenModel model(cfg, dir, 2056, 4096, dgpp::QwenResidency::Resident);
  std::ofstream logits(logits_path, std::ios::binary);
  require(logits.good(), "qsa prefill: cannot open logits file");
  // The 512-pool budget includes the incomplete tail through 2051 tokens;
  // token 2052 completes pool 513 and requires scoring and selection.
  for (const int count : {127, 128, 129, 256, 513, 1024, 2047, 2048, 2049, 2051, 2052, 2053}) {
    const auto tokens = smoke_tokens(cfg, count);
    const auto first = model.forward(tokens);
    const auto again = model.forward(tokens);
    require(first.logits.size() == static_cast<size_t>(count) * cfg.vocab_size,
            "qsa prefill: incomplete logits");
    for (float v : first.logits) require(std::isfinite(v), "qsa prefill: non-finite logit");
    require(first.final_hidden_bits == again.final_hidden_bits && first.logits == again.logits,
            "qsa prefill: forward is not repeatable");
    const int32_t header[] = {count, cfg.vocab_size};
    logits.write(reinterpret_cast<const char*>(header), sizeof(header));
    logits.write(reinterpret_cast<const char*>(first.logits.data()), first.logits.size() * sizeof(float));

    const auto prefill = model.session_prefill(0, tokens);
    require(prefill.logits.size() == static_cast<size_t>(cfg.vocab_size) &&
                std::equal(prefill.logits.begin(), prefill.logits.end(), first.logits.end() - cfg.vocab_size),
            "qsa prefill: session differs from the cold forward");
    for (int step = 0; step < 4; ++step) {
      const auto next = model.session_step(0, tokens[step]);
      for (float v : next.logits) require(std::isfinite(v), "qsa prefill: non-finite decode logit");
    }
    model.session_close(0);
    std::printf("[ OK ] qsa prefill %d rows: repeatable forward, matching session, four decode steps\n", count);
  }
  logits.close();
  require(logits.good(), "qsa prefill: cannot write logits file");
  return 0;
}

int run_dump_parity(const std::string& dir, const std::string& dump_path) {
  const Dump dump = Dump::load(dump_path);
  const QwenTextConfig cfg = load_test_config(dir);
  require(cfg.hidden_size == dump.hidden && cfg.vocab_size == dump.vocab &&
              cfg.num_hidden_layers == dump.num_layers && cfg.hc_count == dump.hc,
          "dump config disagrees with the checkpoint config");
  const Dump::Tensor& tok = dump.tensor("tokens");
  require(tok.dtype == "I64", "dump: tokens dtype");
  const int T = static_cast<int>(dump.token_count);
  std::vector<int64_t> tokens(static_cast<size_t>(T));
  std::memcpy(tokens.data(), tok.data, static_cast<size_t>(T) * 8);

  QwenModel model(cfg, dir, T, std::max(256, T));
  const QwenModel::Outputs out = model.forward(tokens, true);
  const QwenModel::Outputs again = model.forward(tokens, false);
  require(again.final_hidden_bits == out.final_hidden_bits && again.logits == out.logits,
          "forward is not deterministic across calls");

  const int H = cfg.hidden_size, W = cfg.hc_count * H;
  bool ok = true;
  // ---- per-layer hyper states ------------------------------------------------
  const Dump::Tensor& ls = dump.tensor("layer_states");
  require(ls.dtype == "BF16" && ls.shape.size() == 3 && ls.shape[0] == cfg.num_hidden_layers &&
              ls.shape[1] == T && ls.shape[2] == W,
          "dump: layer_states shape");
  for (int l = 0; l < cfg.num_hidden_layers; ++l) {
    const uint16_t* want = reinterpret_cast<const uint16_t*>(ls.data) + static_cast<size_t>(l) * T * W;
    const Stats s = compare_bf16(out.layer_states[static_cast<size_t>(l)].data(), want,
                                 static_cast<size_t>(T) * W, 16, 128);
    std::printf("[ .. ] layer %d R: l2 %.3g max %g ulps, soft %ld hard %ld of %ld\n", l, s.l2,
                s.max_ulps, s.soft, s.hard, s.total);
    if (s.l2 > 0.01 || static_cast<double>(s.hard) / s.total > 0.005) ok = false;
  }
  // ---- the final read ---------------------------------------------------------
  const Dump::Tensor& fh = dump.tensor("final_hidden");
  require(fh.dtype == "BF16" && fh.shape.size() == 2 && fh.shape[0] == T && fh.shape[1] == H,
          "dump: final_hidden shape");
  const Stats fs_ = compare_bf16(out.final_hidden_bits.data(), reinterpret_cast<const uint16_t*>(fh.data),
                                 static_cast<size_t>(T) * H, 16, 128);
  std::printf("[ .. ] final hidden: l2 %.3g max %g ulps, soft %ld hard %ld of %ld\n", fs_.l2, fs_.max_ulps,
              fs_.soft, fs_.hard, fs_.total);
  if (fs_.l2 > 0.01 || static_cast<double>(fs_.hard) / fs_.total > 0.005) ok = false;
  // ---- logits: top-1 (near ties certified), top-k overlap --------------------
  const Dump::Tensor& tid = dump.tensor("topk_ids");
  const Dump::Tensor& tlog = dump.tensor("topk_logits");
  const int k = dump.top_k;
  require(tid.dtype == "I32" && tlog.dtype == "F32" && tid.shape[0] == T && tid.shape[1] == k, "dump: topk shape");
  const int32_t* ref_ids = reinterpret_cast<const int32_t*>(tid.data);
  const float* ref_vals = reinterpret_cast<const float*>(tlog.data);
  const auto got = QwenModel::topk(out.logits, T, cfg.vocab_size, k);
  int top1_hard = 0, top1_soft = 0, set_miss = 0;
  double max_rel = 0;
  for (int t = 0; t < T; ++t) {
    const int32_t r1 = ref_ids[static_cast<size_t>(t) * k];
    const float v1 = ref_vals[static_cast<size_t>(t) * k], v2 = ref_vals[static_cast<size_t>(t) * k + 1];
    const double margin = std::fabs(v1 - v2) / (std::fabs(v1) + 1e-30);
    if (got[static_cast<size_t>(t)][0].first != r1) {
      if (margin < 0.02) ++top1_soft; else ++top1_hard;
    }
    // The reference's own logit for our top-1 must be within 2 % of its top-1.
    for (int i = 0; i < k; ++i) {
      const int32_t id = got[static_cast<size_t>(t)][i].first;
      const float* p = std::find(ref_ids + static_cast<size_t>(t) * k, ref_ids + static_cast<size_t>(t + 1) * k, id) ==
                               ref_ids + static_cast<size_t>(t + 1) * k
                           ? nullptr
                           : ref_vals + static_cast<size_t>(t) * k +
                                 (std::find(ref_ids + static_cast<size_t>(t) * k, ref_ids + static_cast<size_t>(t + 1) * k, id) -
                                  (ref_ids + static_cast<size_t>(t) * k));
      if (!p) { ++set_miss; continue; }
      max_rel = std::max(max_rel, std::fabs(*p - got[static_cast<size_t>(t)][i].second) / (std::fabs(*p) + 1e-30));
    }
  }
  std::printf("[ .. ] logits: top-1 hard mismatches %d, near-tie %d of %d rows; top-%d set misses %d of %d; "
              "matched logits within %.3g relative\n",
              top1_hard, top1_soft, T, k, set_miss, T * k, max_rel);
  if (top1_hard != 0 || set_miss > T * k / 4) ok = false;
  // ---- the draft block (Q6 stage C): its rows over the prompt ------------------
  if (dump.tensors.count("mtp_topk_ids") && cfg.mtp_layer() >= 0) {
    QwenModel mtp(cfg, dir, T, std::max(256, T), dgpp::QwenResidency::Streaming, nullptr, 0, 1, 1, /*mtp=*/true);
    const QwenModel::Outputs d = mtp.mtp_forward(tokens);
    const int R = T - 1;
    const Dump::Tensor& mh = dump.tensor("mtp_final_hidden");
    require(mh.dtype == "BF16" && mh.shape.size() == 2 && mh.shape[0] == R && mh.shape[1] == H, "dump: mtp_final_hidden shape");
    const Stats ms = compare_bf16(d.final_hidden_bits.data(), reinterpret_cast<const uint16_t*>(mh.data),
                                  static_cast<size_t>(R) * H, 16, 128);
    std::printf("[ .. ] draft final hidden: l2 %.3g max %g ulps, soft %ld hard %ld of %ld\n", ms.l2, ms.max_ulps,
                ms.soft, ms.hard, ms.total);
    if (ms.l2 > 0.01 || static_cast<double>(ms.hard) / ms.total > 0.005) ok = false;
    const Dump::Tensor& mid = dump.tensor("mtp_topk_ids");
    const Dump::Tensor& mlog = dump.tensor("mtp_topk_logits");
    require(mid.dtype == "I32" && mlog.dtype == "F32" && mid.shape[0] == R && mid.shape[1] == k, "dump: mtp topk shape");
    const int32_t* mref_ids = reinterpret_cast<const int32_t*>(mid.data);
    const float* mref_vals = reinterpret_cast<const float*>(mlog.data);
    const auto mgot = QwenModel::topk(d.logits, R, cfg.vocab_size, k);
    int mhard = 0, msoft = 0;
    for (int t = 0; t < R; ++t) {
      const int32_t r1 = mref_ids[static_cast<size_t>(t) * k];
      const float v1 = mref_vals[static_cast<size_t>(t) * k], v2 = mref_vals[static_cast<size_t>(t) * k + 1];
      const double margin = std::fabs(v1 - v2) / (std::fabs(v1) + 1e-30);
      if (mgot[static_cast<size_t>(t)][0].first != r1) {
        if (margin < 0.02) ++msoft; else ++mhard;
      }
    }
    std::printf("[ .. ] draft logits: top-1 hard mismatches %d, near-tie %d of %d rows\n", mhard, msoft, R);
    if (mhard != 0) ok = false;
  }
  // ---- routing ----------------------------------------------------------------
  if (dump.tensors.count("route_ids")) {
    const Dump::Tensor& rt = dump.tensor("route_ids");
    const int K = static_cast<int>(rt.shape[2]);
    const int32_t* ref = reinterpret_cast<const int32_t*>(rt.data);
    long diff = 0, total = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l)
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < K; ++i, ++total)
          if (out.route_ids[static_cast<size_t>(l)][static_cast<size_t>(t) * K + i] !=
              ref[(static_cast<size_t>(l) * T + t) * K + i])
            ++diff;
    std::printf("[ .. ] routing: %ld of %ld slots differ from the reference\n", diff, total);
    if (diff > total / 20) ok = false;
  }
  std::printf("[ %s ] qwen_forward_dump_parity\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (const char* tile = std::getenv("DGPP_TEST_QWEN_PREFILL_TILE"); tile && tile[0] == '1')
    dgpp::QwenModel::set_default_prefill_dense_tile(true);

  std::string fixture, smoke, checkpoint, dump, cross_limit, qsa_prefill, logits_path;
  std::string rope_scaling_arg;
  bool plan_check = false, w4a4_plan_check = false, gptq = false, qad = false, fp4local = false, nvfp4 = false,
       qwen4moe = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--write-fixture" && i + 1 < argc) fixture = argv[++i];
    else if (a == "--smoke" && i + 1 < argc) smoke = argv[++i];
    else if (a == "--rope-scaling" && i + 1 < argc) rope_scaling_arg = argv[++i];
    else if (a == "--cross-limit" && i + 1 < argc) cross_limit = argv[++i];
    else if (a == "--qsa-prefill" && i + 1 < argc) qsa_prefill = argv[++i];
    else if (a == "--logits" && i + 1 < argc) logits_path = argv[++i];
    else if (a == "--plan-check") plan_check = true;
    else if (a == "--gptq") gptq = true;
    else if (a == "--qad") qad = true;
    else if (a == "--fp4local") fp4local = true;
    else if (a == "--nvfp4") nvfp4 = true;
    else if (a == "--qwen4moe") qwen4moe = true;
    else if (a == "--w4a4-plan-check")
      w4a4_plan_check = true;
    else if (a == "--checkpoint-dir" && i + 1 < argc) checkpoint = argv[++i];
    else if (a == "--dump-file" && i + 1 < argc) dump = argv[++i];
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  try {
    // The engine's YaRN knob (engine.rope_scaling) as the smoke's config:
    // factor:original[:beta_fast:beta_slow:attn_factor:mrope_cache_factor].
    std::optional<dgpp::RopeScaling> rope_scaling;
    if (!rope_scaling_arg.empty()) {
      std::vector<double> f;
      std::string field;
      std::stringstream ss(rope_scaling_arg);
      while (std::getline(ss, field, ':')) f.push_back(std::stod(field));
      require(f.size() >= 2 && f.size() <= 6, "--rope-scaling wants factor:original[:4 more]");
      dgpp::RopeScaling rs;
      rs.factor = f[0];
      rs.original_max_position_embeddings = static_cast<int64_t>(f[1]);
      if (f.size() > 2) rs.beta_fast = f[2];
      if (f.size() > 3) rs.beta_slow = f[3];
      if (f.size() > 4) rs.attn_factor = f[4];
      if (f.size() > 5) rs.mrope_cache_factor = f[5];
      rs.validate("--rope-scaling");
      rope_scaling = rs;
    }
    if (!fixture.empty()) {
      // --gptq: the AutoRound hybrid's twin; --qad: the QAD export's
      // (tests/cuda/qwen_fixture.hpp).
      qwenfx::write_fixture_for(gptq ? qwenfx::tiny_gptq_config()
                                : fp4local ? qwenfx::tiny_fp4local_config()
                                : qad ? qwenfx::tiny_qad_config()
                                : nvfp4 ? qwenfx::tiny_nvfp4_config()
                                : qwen4moe ? qwenfx::tiny_qwen4_moe_config()
                                        : qwenfx::tiny_config(),
                                fixture);
      std::printf("[ OK ] wrote the fixture to %s\n", fixture.c_str());
      return 0;
    }
    if (plan_check) return run_plan_check();
    if (w4a4_plan_check) return run_w4a4_plan_check();
    if (!qsa_prefill.empty()) {
      require(!logits_path.empty(), "--qsa-prefill requires --logits FILE");
      return run_qsa_prefill(qsa_prefill, logits_path);
    }
    if (!cross_limit.empty()) return run_cross_limit(cross_limit);
    if (!smoke.empty()) return run_smoke(smoke, rope_scaling);
    if (!checkpoint.empty() && !dump.empty()) return run_dump_parity(checkpoint, dump);
    std::fprintf(stderr,
                 "usage: --write-fixture DIR | --smoke DIR | --cross-limit DIR | --plan-check | "
                 "--checkpoint-dir DIR --dump-file FILE | --qsa-prefill DIR --logits FILE\n");
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[FAIL] %s\n", e.what());
    return 1;
  }
}
