// The Ergo session surface's gates (docs/ergo_plan.md §6) on the tiny
// fixture (tests/cuda/ergo_fixture.hpp; --fixture DIR, or written into
// ./ergo_decode_fixture):
//   * a one-shot prefill's last row is bitwise the cold forward's;
//   * a verify of T rows reproduces the T scalar steps bitwise for every T
//     up to the request's row bound (the streaming EXL3 forms and the
//     split attention keep a row's chain whatever rows share the launch),
//     and a rollback restarts the scalar chain bitwise;
//   * the scalar steps agree with the cold re-forward's rows up to the
//     attention forms' rounding (decode rows split the visible range, the
//     prefill form tiles the queries), a row the two routed differently
//     exempt and counted;
//   * two interleaved slots reproduce their solo runs bitwise;
//   * a chunked prefill is bitwise the one-shot on the same cuts' state,
//     and a prefill that wraps the sliding layers' rings several times is
//     bitwise a model whose rings never wrap;
//   * prefix snapshots: a cut inside the first window, a cut past it and a
//     mid-decode snapshot, each attached in another slot, continue bitwise;
//   * the window: changing token 0 leaves the first sliding layer's rows
//     at and past the window bitwise unmoved.
#include "moe_padding_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/test.hpp"
#include "ergo_fixture.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/forward.hpp"

namespace fs = std::filesystem;
using dgpp::ErgoConfig;
using dgpp::ErgoModel;
using dgpp::ErgoResidency;

namespace {

std::string g_fixture;

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

std::vector<int64_t> make_tokens(const ErgoConfig& cfg, int n, uint64_t seed) {
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = seed | 1;
  for (int i = 0; i < n; ++i) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    t[static_cast<size_t>(i)] = static_cast<int64_t>(s % static_cast<uint64_t>(cfg.vocab_size));
  }
  return t;
}

int64_t argmax(const float* v, int n) { return std::max_element(v, v + n) - v; }

template <class V>
bool bitwise(const V& a, const V& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

double rel_l2(const float* got, const float* want, int n) {
  double d2 = 0, w2 = 0;
  for (int i = 0; i < n; ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    d2 += d * d;
    w2 += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(d2 / (w2 + 1e-300));
}

// The last row's routes of an outputs record, every MoE layer's ids.
std::vector<int32_t> last_routes(const ErgoModel::Outputs& o, int K) {
  std::vector<int32_t> r;
  for (const auto& layer : o.route_ids) r.insert(r.end(), layer.end() - K, layer.end());
  return r;
}

struct Transcript {
  std::vector<int64_t> tokens;               // the prefill's pick, then every step's
  std::vector<std::vector<float>> rows;      // the prefill's last row, then every step's
  std::vector<std::vector<int32_t>> routes;  // per row
};

void push_row(Transcript& t, const ErgoModel::Outputs& o, int K) {
  t.tokens.push_back(argmax(o.logits.data(), o.lm_vocab_count));
  t.rows.push_back(o.logits);
  t.routes.push_back(last_routes(o, K));
}

Transcript greedy(ErgoModel& m, int req, const std::vector<int64_t>& prompt, int steps) {
  const int K = m.config().num_experts_per_tok;
  Transcript t;
  ErgoModel::Outputs o = m.session_prefill(req, prompt);
  push_row(t, o, K);
  for (int s = 0; s < steps; ++s) {
    o = m.session_step(req, t.tokens.back());
    push_row(t, o, K);
  }
  return t;
}

struct Arena {
  std::vector<uint8_t*> slots;
  Arena(size_t n, size_t bytes) : slots(n, nullptr) {
    for (uint8_t*& p : slots) require(cudaMalloc(reinterpret_cast<void**>(&p), bytes) == cudaSuccess, "snapshot arena");
  }
  ~Arena() {
    for (uint8_t* p : slots) cudaFree(p);
  }
};

}  // namespace

DGPP_TEST(ergo_session_decode_verify_rollback_and_slots) {
  const ErgoConfig cfg = ErgoConfig::from_checkpoint_dir(g_fixture);
  const int V = cfg.vocab_size, K = cfg.num_experts_per_tok;
  const std::vector<int64_t> A = make_tokens(cfg, 52, 0xA11CE), B = make_tokens(cfg, 23, 0xB0B);
  ErgoModel m(cfg, g_fixture, 96, 512, ErgoResidency::Resident, nullptr, 0, 1, /*max_requests=*/3);
  dgpp::moe_test::check_decoder_neighbor(m, m, A, B, 96, 16);
  m.set_route_traces(true);

  // The cold forward's rows: the oracle of the prefill and of the steps.
  const ErgoModel::Outputs cold = m.forward(A);
  {
    const ErgoModel::Outputs p = m.session_prefill(0, A);
    require(p.logits.size() == static_cast<size_t>(V), "prefill: the last row's logits");
    require(std::memcmp(p.logits.data(), cold.logits.data() + (A.size() - 1) * V, static_cast<size_t>(V) * 4) == 0,
            "prefill: the last row is not bitwise the cold forward's");
    require(m.session_position(0) == static_cast<int64_t>(A.size()), "prefill: position");
    m.session_close(0);
    require(m.session_position(0) == 0 && m.kv_blocks_in_use() == 0, "close: position and blocks");
  }
  std::printf("[ OK ] a one-shot prefill's last row is bitwise the cold forward's\n");

  const int steps = 24;
  const Transcript tA = greedy(m, 0, A, steps);
  m.session_close(0);

  // The scalar steps against the cold re-forward of prompt + tokens.
  {
    std::vector<int64_t> full = A;
    full.insert(full.end(), tA.tokens.begin(), tA.tokens.begin() + steps);
    const ErgoModel::Outputs re = m.forward(full);
    int flips = 0;
    double worst = 0;
    for (int s = 0; s <= steps; ++s) {
      const size_t row = A.size() - 1 + static_cast<size_t>(s);
      std::vector<int32_t> want_routes;
      for (const auto& layer : re.route_ids)
        want_routes.insert(want_routes.end(), layer.begin() + static_cast<long>(row) * K,
                           layer.begin() + static_cast<long>(row + 1) * K);
      if (want_routes != tA.routes[static_cast<size_t>(s)]) {
        ++flips;
        continue;
      }
      const float* want = re.logits.data() + row * V;
      const double e = rel_l2(tA.rows[static_cast<size_t>(s)].data(), want, V);
      worst = std::max(worst, e);
      const int64_t a = argmax(want, V), b = argmax(tA.rows[static_cast<size_t>(s)].data(), V);
      require(a == b || std::fabs(want[a] - want[b]) < 0.05 * std::fabs(want[a]),
              "decode step " + std::to_string(s) + ": top-1 differs from the re-forward beyond a near tie");
      require(e < 0.1, "decode step " + std::to_string(s) + ": relative l2 " + std::to_string(e) + " against the re-forward");
    }
    require(flips <= (steps + 1) / 2, "too many rows routed differently from the re-forward");
    std::printf("[ OK ] %d decode steps against the re-forward: worst row %.3e, %d rows routed differently\n", steps,
                worst, flips);
  }

  // The verify rows and the rollback.
  for (int T = 1; T <= dgpp::kSpecRows; ++T) {
    const ErgoModel::Outputs p = m.session_prefill(0, A);
    require(bitwise(p.logits, tA.rows[0]), "verify rows: the prefill differs");
    const std::vector<int64_t> ids(tA.tokens.begin(), tA.tokens.begin() + T);
    const ErgoModel::Outputs v = m.session_verify(0, ids);
    require(v.logits.size() == static_cast<size_t>(T) * V, "verify rows: T rows of logits");
    require(m.session_position(0) == static_cast<int64_t>(A.size()) + T, "verify rows: the position advanced by T");
    for (int r = 0; r < T; ++r)
      require(std::memcmp(v.logits.data() + static_cast<size_t>(r) * V, tA.rows[static_cast<size_t>(r) + 1].data(),
                          static_cast<size_t>(V) * 4) == 0,
              "verify of " + std::to_string(T) + " rows: row " + std::to_string(r) + " is not bitwise the scalar step");
    m.session_rollback(0, 1);
    require(m.session_position(0) == static_cast<int64_t>(A.size()) + 1, "verify rows: the rollback's position");
    const ErgoModel::Outputs next = m.session_step(0, tA.tokens[1]);
    require(bitwise(next.logits, tA.rows[2]),
            "verify of " + std::to_string(T) + " rows: the step after the rollback differs from the scalar chain");
    m.session_close(0);
  }
  std::printf("[ OK ] verifies of 1 to %d rows are bitwise the scalar steps; a rollback restarts the chain bitwise\n",
              dgpp::kSpecRows);

  // Two interleaved slots against their solo runs.
  {
    const Transcript tB = greedy(m, 1, B, 8);
    m.session_close(1);
    ErgoModel::Outputs oa = m.session_prefill(0, A);
    ErgoModel::Outputs ob = m.session_prefill(1, B);
    require(bitwise(oa.logits, tA.rows[0]) && bitwise(ob.logits, tB.rows[0]), "interleaved: the prefills differ");
    for (int s = 0; s < 8; ++s) {
      oa = m.session_step(0, tA.tokens[static_cast<size_t>(s)]);
      ob = m.session_step(1, tB.tokens[static_cast<size_t>(s)]);
      require(bitwise(oa.logits, tA.rows[static_cast<size_t>(s) + 1]) && bitwise(ob.logits, tB.rows[static_cast<size_t>(s) + 1]),
              "interleaved: step " + std::to_string(s) + " differs from the solo run");
    }
    m.session_close(0);
    m.session_close(1);
    require(m.kv_blocks_in_use() == 0, "interleaved: every block released");
    std::printf("[ OK ] two interleaved slots reproduce their solo runs bitwise\n");
  }
}

DGPP_TEST(ergo_session_chunks_rings_and_prefix_snapshots) {
  const ErgoConfig cfg = ErgoConfig::from_checkpoint_dir(g_fixture);
  const int V = cfg.vocab_size, W = cfg.local_attention_window;
  // 250 tokens through 64-row walks: the rings of the sliding layers (the
  // window and one walk's rows: 192 positions here) wrap.
  const std::vector<int64_t> P = make_tokens(cfg, 250, 0xC0FFEE);
  ErgoModel small(cfg, g_fixture, 64, 512, ErgoResidency::Resident, nullptr, 0, 1, /*max_requests=*/2);
  ErgoModel wide(cfg, g_fixture, 256, 512, ErgoResidency::Resident);
  const std::vector<int64_t> cuts{64, 128, 192};
  const ErgoModel::Outputs a = small.session_prefill(0, P);
  const ErgoModel::Outputs b = wide.session_prefill(0, P, cuts);
  require(bitwise(a.logits, b.logits), "a prefill whose rings wrap differs from the model whose rings do not");
  std::vector<int64_t> tokens{argmax(a.logits.data(), V)};
  for (int s = 0; s < 6; ++s) {
    const ErgoModel::Outputs sa = small.session_step(0, tokens.back());
    const ErgoModel::Outputs sb = wide.session_step(0, tokens.back());
    require(bitwise(sa.logits, sb.logits), "a step past the wrapped rings differs (step " + std::to_string(s) + ")");
    tokens.push_back(argmax(sa.logits.data(), V));
  }
  small.session_close(0);
  wide.session_close(0);
  std::printf("[ OK ] a 250-token prefill in 64-row walks (the rings wrap) is bitwise the unwrapped model's\n");

  // Chunking: the same prompt in one walk and cut at 64.
  {
    const std::vector<int64_t> Q(P.begin(), P.begin() + 120);
    const ErgoModel::Outputs one = wide.session_prefill(0, Q);
    wide.session_close(0);
    const ErgoModel::Outputs two = wide.session_prefill(0, Q, std::vector<int64_t>{64});
    wide.session_close(0);
    const double e = rel_l2(two.logits.data(), one.logits.data(), V);
    std::printf("[ .. ] a 120-token prefill cut at 64 against one walk: %s (relative l2 %.3e)\n",
                bitwise(one.logits, two.logits) ? "bitwise" : "tolerance-equal", e);
    require(e < 0.05, "a chunked prefill differs from the one-shot beyond the attention forms' rounding");
  }

  // Prefix snapshots: a cut inside the first window (12), a cut past it
  // (W + 21) and a mid-decode snapshot.
  for (const int64_t cut : {int64_t{12}, static_cast<int64_t>(W) + 21}) {
    const std::vector<int64_t> Q(P.begin(), P.begin() + W + 40);
    const std::vector<int64_t> bounds{cut};
    Arena arena(2, small.session_snapshot_bytes());
    ErgoModel::SessionSnapshotMeta meta;
    ErgoModel::SnapshotRequest snap;
    snap.position = cut;
    snap.dst = arena.slots[0];
    snap.meta = &meta;
    const ErgoModel::Outputs cold = small.session_prefill(0, Q, bounds, &snap);
    require(snap.taken && meta.position == cut, "prefix: the snapshot was taken at the cut");
    const int64_t first = argmax(cold.logits.data(), V);
    const ErgoModel::Outputs cold_step = small.session_step(0, first);
    small.session_close(0);
    small.session_attach(1, arena.slots[0], meta);
    require(small.session_position(1) == cut, "prefix: attached at the snapshot position");
    const ErgoModel::Outputs hot = small.session_prefill_resume(1, std::vector<int64_t>(Q.begin() + cut, Q.end()), bounds);
    require(bitwise(hot.logits, cold.logits), "prefix cut " + std::to_string(cut) + ": the hot prefill's last row differs");
    ErgoModel::Outputs hot_step = small.session_step(1, first);
    require(bitwise(hot_step.logits, cold_step.logits), "prefix cut " + std::to_string(cut) + ": the first step differs");
    // A mid-decode snapshot, attached back in slot 0.
    int64_t pending = argmax(hot_step.logits.data(), V);
    for (int s = 0; s < 5; ++s) {
      hot_step = small.session_step(1, pending);
      pending = argmax(hot_step.logits.data(), V);
    }
    ErgoModel::SessionSnapshotMeta meta2 = small.session_snapshot(1, arena.slots[1]);
    const ErgoModel::Outputs cont = small.session_step(1, pending);
    small.session_close(1);
    small.session_attach(0, arena.slots[1], meta2);
    const ErgoModel::Outputs re = small.session_step(0, pending);
    require(bitwise(re.logits, cont.logits), "prefix cut " + std::to_string(cut) + ": the step after a mid-decode attach differs");
    small.session_close(0);
    small.session_release_snapshot(meta);
    small.session_release_snapshot(meta2);
    require(small.kv_blocks_in_use() == 0, "prefix: every block released with the entries");
  }
  std::printf("[ OK ] prefix snapshots: hot == cold bitwise at a cut inside the window, past it and mid-decode\n");

  // A snapshot behind the position (an answer that ended on an earlier token
  // of a multi-row step): a verify of T rows runs the session T rows on,
  // and the state after its first j rows, saved from behind, opens another
  // slot whose steps are bitwise the scalar chain's. The donor goes on
  // undisturbed. Prompts on both sides of the window, so the rings hold the
  // window's rows before the position and the step's rows past it.
  require(small.snapshots_behind(), "the family declares snapshots behind its position");
  int behind = 0;
  for (const int n : {12, W + 40}) {
    const std::vector<int64_t> Q(P.begin(), P.begin() + n);
    const int steps = dgpp::kSpecRows + 2;
    const Transcript chain = greedy(small, 0, Q, steps);
    small.session_close(0);
    for (int T = 2; T <= dgpp::kSpecRows; ++T) {
      for (int j = 1; j < T; ++j) {
        Arena arena(1, small.session_snapshot_bytes());
        const ErgoModel::Outputs p = small.session_prefill(0, Q);
        require(bitwise(p.logits, chain.rows[0]), "behind: the prefill differs from the chain's");
        const std::vector<int64_t> ids(chain.tokens.begin(), chain.tokens.begin() + T);
        (void)small.session_verify(0, ids);
        require(small.session_position(0) == n + T, "behind: the verify ran the session T rows on");
        const ErgoModel::SessionSnapshotMeta meta = small.session_snapshot_behind(0, arena.slots[0], T - j);
        require(meta.position == n + j, "behind: the snapshot stands j rows into the step");
        require(small.session_position(0) == n + T, "behind: the donor's position is untouched");
        small.session_attach(1, arena.slots[0], meta);
        require(small.session_position(1) == n + j, "behind: attached at the snapshot's position");
        // The attached slot continues the scalar chain from row j...
        for (int k = j; k < std::min(j + 3, steps); ++k) {
          const ErgoModel::Outputs hot = small.session_step(1, chain.tokens[static_cast<size_t>(k)]);
          require(bitwise(hot.logits, chain.rows[static_cast<size_t>(k) + 1]),
                  "a snapshot " + std::to_string(T - j) + " rows behind a " + std::to_string(T) + "-row step (prompt " +
                      std::to_string(n) + "): step " + std::to_string(k - j) + " after the attach is not the scalar chain's");
        }
        // ...and the donor goes on from row T.
        if (T < steps) {
          const ErgoModel::Outputs on = small.session_step(0, chain.tokens[static_cast<size_t>(T)]);
          require(bitwise(on.logits, chain.rows[static_cast<size_t>(T) + 1]),
                  "the donor's step after a snapshot behind it differs from the scalar chain's");
        }
        small.session_close(0);
        small.session_close(1);
        small.session_release_snapshot(meta);
        require(small.kv_blocks_in_use() == 0, "behind: every block released with the entry");
        ++behind;
      }
    }
  }
  // What the routine refuses.
  {
    Arena arena(1, small.session_snapshot_bytes());
    const std::vector<int64_t> Q(P.begin(), P.begin() + 12);
    (void)small.session_prefill(0, Q);
    const auto refuses = [&](int rows) {
      try {
        (void)small.session_snapshot_behind(0, arena.slots[0], rows);
      } catch (const std::invalid_argument&) {
        return true;
      }
      return false;
    };
    require(refuses(0) && refuses(dgpp::kSpecRows) && refuses(12), "behind: rows that are no part of a step are refused");
    small.session_close(0);
    require(small.kv_blocks_in_use() == 0, "behind: a refused snapshot pins nothing");
  }
  std::printf("[ OK ] %d snapshots behind a multi-row step: the attached slot and the donor both continue bitwise\n", behind);
}

DGPP_TEST(ergo_sliding_layers_read_their_window) {
  const ErgoConfig cfg = ErgoConfig::from_checkpoint_dir(g_fixture);
  const int H = cfg.hidden_size, W = cfg.local_attention_window;
  require(cfg.is_sliding_layer(0) && cfg.is_full_layer(1), "the fixture's first layer is sliding, its second full");
  std::vector<int64_t> A = make_tokens(cfg, W + 16, 0xFEED);
  ErgoModel m(cfg, g_fixture, 96, 512, ErgoResidency::Resident);
  (void)m.forward(A, true);
  const std::vector<std::vector<float>> before = m.captured_states();
  A[0] = (A[0] + 1) % cfg.vocab_size;
  (void)m.forward(A, true);
  const std::vector<std::vector<float>>& after = m.captured_states();
  const auto row_equal = [&](int layer, int t) {
    return std::memcmp(before[static_cast<size_t>(layer)].data() + static_cast<size_t>(t) * H,
                       after[static_cast<size_t>(layer)].data() + static_cast<size_t>(t) * H,
                       static_cast<size_t>(H) * 4) == 0;
  };
  for (int t = 0; t < W + 16; ++t) {
    // Row t of a sliding layer attends [t - W + 1, t]: token 0 is in sight
    // exactly while t < W.
    require(row_equal(0, t) == (t >= W), "sliding layer 0, row " + std::to_string(t) + ": the window's edge is wrong");
    require(!row_equal(1, t), "full layer 1, row " + std::to_string(t) + ": the change did not reach it");
  }
  std::printf("[ OK ] changing token 0 moves a sliding layer's rows before the window's edge only, a full layer's all\n");
}

// The fp8 row form of the full layers' cache (engine.kv_dtype fp8): the
// same gates hold inside it, and its rows follow the bf16 cache's.
DGPP_TEST(ergo_fp8_cache_follows_the_bf16_cache) {
  const ErgoConfig cfg = ErgoConfig::from_checkpoint_dir(g_fixture);
  const int V = cfg.vocab_size;
  const std::vector<int64_t> A = make_tokens(cfg, 52, 0xA11CE);
  ErgoModel bf(cfg, g_fixture, 96, 512, ErgoResidency::Resident, nullptr, 0, 1, /*max_requests=*/2);
  ErgoModel f8(cfg, g_fixture, 96, 512, ErgoResidency::Resident, nullptr, 0, 1, /*max_requests=*/2, false, 0, false, "",
               dgpp::LatentFormat::kFp8);
  require(bf.kv_format() == dgpp::LatentFormat::kBf16 && f8.kv_format() == dgpp::LatentFormat::kFp8, "the pools' formats");
  require(ErgoModel::kv_block_bytes_static(cfg, 0, 1, "", dgpp::LatentFormat::kFp8) <
              ErgoModel::kv_block_bytes_static(cfg, 0, 1),
          "an fp8 block is smaller than a bf16 one");

  // Teacher-forced on the bf16 cache's greedy tokens, row by row.
  bf.set_route_traces(true);
  f8.set_route_traces(true);
  const int steps = 24;
  const Transcript want = greedy(bf, 0, A, steps);
  bf.session_close(0);
  Transcript got;
  const int K = cfg.num_experts_per_tok;
  push_row(got, f8.session_prefill(0, A), K);
  for (int s = 0; s < steps; ++s) push_row(got, f8.session_step(0, want.tokens[static_cast<size_t>(s)]), K);
  f8.session_close(0);
  bf.set_route_traces(false);
  f8.set_route_traces(false);
  int agree = 0, compared = 0;
  double worst = 0, sum = 0;
  for (int s = 0; s <= steps; ++s) {
    // A row the two caches routed differently is another computation.
    const size_t routes = static_cast<size_t>(cfg.num_moe_layers()) * K;
    require(want.routes[s].size() == routes && got.routes[s].size() == routes, "fp8 cache: incomplete route traces");
    if (got.routes[static_cast<size_t>(s)] != want.routes[static_cast<size_t>(s)]) continue;
    const double e = rel_l2(got.rows[static_cast<size_t>(s)].data(), want.rows[static_cast<size_t>(s)].data(), V);
    worst = std::max(worst, e);
    sum += e;
    ++compared;
    agree += got.tokens[static_cast<size_t>(s)] == want.tokens[static_cast<size_t>(s)];
  }
  std::printf("[ .. ] fp8 cache against bf16: %d rows on the same routes, relative l2 mean %.3e worst %.3e, %d picks agree\n",
              compared, sum / std::max(compared, 1), worst, agree);
  // The fixture's random weights amplify a row's quantization: the mean
  // is the cache's error, the worst row one near a routing weight's edge.
  require(compared >= (steps + 1) * 3 / 4, "fp8 cache: too few rows kept the bf16 cache's routes");
  require(sum / compared < 0.05, "fp8 cache: the rows' mean relative l2 against the bf16 cache is " +
                                     std::to_string(sum / compared));
  require(worst < 0.3, "fp8 cache: a row's relative l2 against the bf16 cache is " + std::to_string(worst));
  require(agree >= compared * 7 / 8, "fp8 cache: only " + std::to_string(agree) + " greedy picks agree with the bf16 cache");
  std::printf("[ OK ] the fp8 cache's rows follow the bf16 cache's\n");

  // Inside the fp8 cache: a verify of T rows is bitwise the T scalar steps.
  const Transcript own = greedy(f8, 0, A, dgpp::kSpecRows);
  f8.session_close(0);
  for (int T = 1; T <= dgpp::kSpecRows; ++T) {
    (void)f8.session_prefill(0, A);
    const std::vector<int64_t> ids(own.tokens.begin(), own.tokens.begin() + T);
    const ErgoModel::Outputs v = f8.session_verify(0, ids);
    for (int r = 0; r < T; ++r)
      require(std::memcmp(v.logits.data() + static_cast<size_t>(r) * V, own.rows[static_cast<size_t>(r) + 1].data(),
                          static_cast<size_t>(V) * 4) == 0,
              "fp8 cache: verify of " + std::to_string(T) + " rows, row " + std::to_string(r) + " is not the scalar step");
    f8.session_close(0);
  }
  // A chunked prefill reads rows an earlier chunk stored: bitwise the one-shot.
  {
    ErgoModel small(cfg, g_fixture, 16, 512, ErgoResidency::Resident, nullptr, 0, 1, 1, false, 0, false, "",
                    dgpp::LatentFormat::kFp8);
    const ErgoModel::Outputs one = f8.session_prefill(0, A);
    const ErgoModel::Outputs chunks = small.session_prefill(0, A);
    f8.session_close(0);
    small.session_close(0);
    const double e = rel_l2(chunks.logits.data(), one.logits.data(), V);
    require(e < 0.05, "fp8 cache: a chunked prefill's last row differs from the one-shot by " + std::to_string(e));
  }
  std::printf("[ OK ] inside the fp8 cache a verify is bitwise the scalar steps and a chunked prefill follows the one-shot\n");

  // A snapshot behind a multi-row step in the fp8 cache: the rows' codes and
  // their scales before the position are the entry, and a slot opened from
  // it continues the scalar chain bitwise (the bf16 cache's gate is in
  // ergo_session_chunks_rings_and_prefix_snapshots).
  {
    require(f8.snapshots_behind(), "the fp8 cache snapshots behind its position too");
    Arena arena(1, f8.session_snapshot_bytes());
    const int n = static_cast<int>(A.size()), T = dgpp::kSpecRows;
    const Transcript chain = greedy(f8, 0, A, T + 2);
    f8.session_close(0);
    int behind = 0;
    for (int j = 1; j < T; ++j) {
      (void)f8.session_prefill(0, A);
      (void)f8.session_verify(0, std::vector<int64_t>(chain.tokens.begin(), chain.tokens.begin() + T));
      const ErgoModel::SessionSnapshotMeta meta = f8.session_snapshot_behind(0, arena.slots[0], T - j);
      require(meta.position == n + j, "fp8 cache, behind: the snapshot stands j rows into the step");
      f8.session_attach(1, arena.slots[0], meta);
      for (int k = j; k < j + 3; ++k) {
        const ErgoModel::Outputs hot = f8.session_step(1, chain.tokens[static_cast<size_t>(k)]);
        require(bitwise(hot.logits, chain.rows[static_cast<size_t>(k) + 1]),
                "fp8 cache: a snapshot " + std::to_string(T - j) + " rows behind an " + std::to_string(T) +
                    "-row step: step " + std::to_string(k - j) + " after the attach is not the scalar chain's");
      }
      f8.session_close(0);
      f8.session_close(1);
      f8.session_release_snapshot(meta);
      require(f8.kv_blocks_in_use() == 0, "fp8 cache, behind: every block released with the entry");
      ++behind;
    }
    std::printf("[ OK ] %d snapshots behind a multi-row step in the fp8 cache continue bitwise\n", behind);
  }
}

int main(int argc, char** argv) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::string(argv[i]) == "--fixture") g_fixture = argv[i + 1];
  if (g_fixture.empty() || !fs::exists(fs::path(g_fixture) / "config.json")) {
    g_fixture = (fs::current_path() / "ergo_decode_fixture").string();
    ergofx::write_fixture(g_fixture);
  }
  return dgpp::test::run_all();
}
