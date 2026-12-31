// The Ergo TP forwards (docs/ergo_plan.md §3): loopback worlds of 2 and 4
// ranks in one process (real verbs QPs over 127.0.0.1, the bus the fabric
// uses) over the tiny fixture, against the world-1 model. Asserted:
//   * cross-rank: every layer's residual (after each branch), the final
//     read and the routing decisions are bitwise identical on every rank
//     (the canonical rank-order fold; a divergence is the silent-corruption
//     class);
//   * vs world 1: per-layer residuals within the numerics budget (the
//     partials round to bf16 on the wire), the merged top-1 per token equal
//     or a near tie;
//   * the three folds: the attention output, every route's row of a MoE
//     layer (the per-expert norm runs after the fold) and the dense MLP's
//     output, and the vocabulary-sharded embedding's three bf16 terms,
//     which must give the world-1 embedding EXACTLY;
//   * 72 tokens: past the 40-token window, so the sliding rows read their
//     window through the ring at every world.
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/log.hpp"
#include "common/test.hpp"
#include "engine/tp_bus.hpp"
#include "ergo_fixture.hpp"
#include "ergo_reference_check.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/forward.hpp"
#include "net/collective_bus.hpp"

namespace fs = std::filesystem;
using dgpp::BusBoundaryReducer;
using dgpp::ErgoConfig;
using dgpp::ErgoLocalGeometry;
using dgpp::ErgoModel;
using dgpp::ErgoResidency;
using dgpp::net::BusOptions;
using dgpp::net::CollectiveBus;

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

// A numerics budget: DGPP_TEST_REPORT_ONLY=1 reports a miss and carries on.
void budget(bool cond, const std::string& what) {
  if (cond) return;
  if (std::getenv("DGPP_TEST_REPORT_ONLY")) {
    std::printf("[MISS] %s\n", what.c_str());
    return;
  }
  throw std::runtime_error(what);
}

int wait_timeout_ms() {
  const char* v = std::getenv("DGPP_TEST_WAIT_TIMEOUT_MS");
  return v ? std::atoi(v) : 60000;
}

BusOptions loop_options(int rank, int world, uint16_t port) {
  BusOptions o;
  o.world_size = world;
  o.my_rank = rank;
  o.rendezvous_port = port;
  o.rendezvous_host = rank == 0 ? "" : "127.0.0.1";
  o.rendezvous_timeout_ms = 20000;
  o.lat_slots = 8;
  o.lat_slot_bytes = 262144;
  o.bulk_slots = 8;
  o.bulk_slot_bytes = 262144;
  o.qp_depth = 1024;
  o.completion_timeout_ms = [] {
    const char* ms = std::getenv("DGPP_TEST_BUS_TIMEOUT_MS");
    return ms ? std::atoi(ms) : 5000;
  }();
  o.consumer_deadline_s = [] {
    const char* s = std::getenv("DGPP_TEST_CONSUMER_DEADLINE_S");
    return s ? std::atof(s) : 20.0;
  }();
  o.launch_consumers = false;
  return o;
}

std::vector<std::unique_ptr<CollectiveBus>> start_world(int world, uint16_t port) {
  std::vector<std::unique_ptr<CollectiveBus>> out;
  for (int r = 0; r < world; ++r) out.push_back(std::make_unique<CollectiveBus>(loop_options(r, world, port)));
  std::vector<std::string> errors(static_cast<size_t>(world));
  std::thread listener([&] {
    if (!out[0]->start(&errors[0])) DGPP_LOG_ERROR("ergo tp world rank 0: {}", errors[0]);
  });
  std::vector<std::thread> connectors;
  for (int r = 1; r < world; ++r)
    connectors.emplace_back([&, r] {
      if (!out[static_cast<size_t>(r)]->start(&errors[static_cast<size_t>(r)]))
        DGPP_LOG_ERROR("ergo tp world rank {}: {}", r, errors[static_cast<size_t>(r)]);
    });
  listener.join();
  for (auto& t : connectors) t.join();
  for (int r = 0; r < world; ++r)
    if (!errors[static_cast<size_t>(r)].empty()) return {};
  return out;
}

struct ConstructBarrier {
  std::mutex mu;
  std::condition_variable cv;
  int left;
  explicit ConstructBarrier(int world) : left(world) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mu);
    if (--left == 0) cv.notify_all();
    else cv.wait(lock, [this] { return left == 0; });
  }
};

struct Forward {
  std::string error;
  ErgoModel::Outputs out;
  std::vector<std::vector<float>> states;  // after each layer
  std::vector<std::vector<float>> mids;    // after each layer's attention branch
  std::vector<float> embedded;             // the rows the walk started from
};

void rank_work(int rank, int world, const std::string& dir, const ErgoConfig& cfg, const std::vector<int64_t>& tokens,
               CollectiveBus* bus, ConstructBarrier* barrier, Forward* out) {
  bool arrived = false;
  auto arrive_once = [&] {
    if (arrived) return;
    arrived = true;
    barrier->arrive_and_wait();
  };
  try {
    BusBoundaryReducer reducer(*bus, wait_timeout_ms());
    ErgoModel model(cfg, dir, static_cast<int>(tokens.size()), 256, ErgoResidency::Streaming, &reducer, rank, world);
    arrive_once();
    out->out = model.forward(tokens, true);
    out->states = model.captured_states();
    out->mids = model.captured_mid_states();
    out->embedded = model.captured_embedding();
  } catch (const std::exception& e) {
    DGPP_LOG_ERROR("ergo tp rank {} failed: {}", rank, e.what());
    out->error = "rank " + std::to_string(rank) + ": " + e.what();
    arrive_once();
  }
}

std::vector<int64_t> make_tokens(const ErgoConfig& cfg, int n) {
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = 0xA5A5F00DBEEF1234ull;
  for (int i = 0; i < n; ++i) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    t[static_cast<size_t>(i)] = static_cast<int64_t>(s % static_cast<uint64_t>(cfg.vocab_size));
  }
  return t;
}

template <class V>
bool bits_equal(const V& a, const V& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
}

// Row t's relative error |got - want| / |want| over [T, H].
double row_error(const std::vector<float>& got, const std::vector<float>& want, int t, int H) {
  double num = 0, den = 0;
  for (int c = 0; c < H; ++c) {
    const double g = got[static_cast<size_t>(t) * H + c], w = want[static_cast<size_t>(t) * H + c];
    num += (g - w) * (g - w);
    den += w * w;
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

void check_geometry_tp(const ErgoConfig& cfg, int world) {
  int vocab = 0, embed = 0, kv = 0;
  int64_t inter = 0, shared = 0, dense = 0;
  const int per_kv = cfg.num_attention_heads / cfg.num_key_value_heads;
  for (int r = 0; r < world; ++r) {
    const ErgoLocalGeometry g = ErgoLocalGeometry::from_config(cfg, r, world, dgpp::ErgoHeadSharding::VocabSharded);
    require(g.local_kv_heads >= 1 && g.kv_head_begin == kv,
            "geometry: the key/value heads are contiguous");
    require(g.local_heads == g.local_kv_heads * per_kv && g.head_begin == g.kv_head_begin * per_kv,
            "geometry: the query heads sit on their own key/value heads");
    if (cfg.num_key_value_heads % world == 0)
      require(g.local_heads == cfg.num_attention_heads / world &&
                  g.head_begin == r * g.local_heads &&
                  g.local_kv_heads == cfg.num_key_value_heads / world,
              "geometry: equal head shares when the world divides them");
    require(g.local_inter > 0 && g.local_shared_inter > 0 && g.local_dense_inter > 0 &&
                g.local_inter % 128 == 0 && g.local_shared_inter % 128 == 0 &&
                g.local_dense_inter % 128 == 0,
            "geometry: the intermediate slices are whole 128-blocks");
    require(
        g.inter_begin == inter && g.shared_inter_begin == shared && g.dense_inter_begin == dense,
        "geometry: the intermediate slices are contiguous");
    if (cfg.moe_intermediate_size % (128 * world) == 0)
      require(
          g.local_inter == cfg.moe_intermediate_size / world && g.inter_begin == r * g.local_inter,
          "geometry: equal expert shares when the world divides the blocks");
    require(g.lm_vocab_begin == vocab && g.lm_vocab_count % 128 == 0, "geometry: the head's vocabulary blocks");
    require(g.embed_vocab_begin == embed, "geometry: the embedding's vocabulary rows");
    vocab += g.lm_vocab_count;
    embed += g.embed_vocab_count;
    kv += g.local_kv_heads;
    inter += g.local_inter;
    shared += g.local_shared_inter;
    dense += g.local_dense_inter;
  }
  require(vocab == cfg.vocab_size && embed == cfg.vocab_size, "geometry: the vocabulary is covered once");
  require(kv == cfg.num_key_value_heads, "geometry: the key/value heads are covered once");
  require(inter == cfg.moe_intermediate_size && shared == cfg.shared_intermediate_size &&
              dense == cfg.first_dense_intermediate_size,
          "geometry: the intermediate widths are covered once");
}

void check_geometry(const ErgoConfig& cfg, int world, bool ep) {
  if (!ep) return check_geometry_tp(cfg, world);
  const int tw = dgpp::ergo_tp_world(cfg, world, ep);
  int vocab = 0, embed = 0, experts = 0;
  for (int r = 0; r < world; ++r) {
    const ErgoLocalGeometry g = ErgoLocalGeometry::from_config(cfg, r, world, dgpp::ErgoHeadSharding::VocabSharded);
    const bool ep_only = world > 1 && ep && r >= tw;
    require(g.tp_world == tw && g.ep_only == ep_only, "geometry: tp_world / ep_only");
    if (ep_only) {
      require(g.local_heads == 0 && g.local_kv_heads == 0 && g.local_shared_inter == 0 && g.local_dense_inter == 0 &&
                  g.lm_vocab_count == 0 && g.embed_vocab_count == 0,
              "geometry: ep_only rank carries zero TP slices");
    } else {
      require(g.local_heads == cfg.num_attention_heads / tw && g.head_begin == r * g.local_heads,
              "geometry: the query heads");
      require(g.local_kv_heads == cfg.num_key_value_heads / tw && g.kv_head_begin == r * g.local_kv_heads,
              "geometry: the key/value heads");
      require(g.head_begin / (cfg.num_attention_heads / cfg.num_key_value_heads) == g.kv_head_begin,
              "geometry: the query heads straddle key/value heads");
      require(g.local_shared_inter % 128 == 0 && g.local_dense_inter % 128 == 0,
              "geometry: the intermediate slices are whole 128-blocks");
      require(g.lm_vocab_begin == vocab && g.lm_vocab_count % 128 == 0, "geometry: the head's vocabulary blocks");
      require(g.embed_vocab_begin == embed, "geometry: the embedding's vocabulary rows");
    }
    require(g.local_inter % 128 == 0, "geometry: local_inter is whole 128-blocks");
    require(g.expert_parallel == (world > 1 && ep), "geometry: expert_parallel flag");
    if (g.expert_parallel) {
      require(g.local_inter == cfg.moe_intermediate_size, "geometry: EP keeps whole expert intermediate");
      require(g.expert_begin == experts && g.expert_count > 0, "geometry: EP expert range");
      experts += g.expert_count;
    } else {
      require(g.local_inter == cfg.moe_intermediate_size / tw, "geometry: TP slices expert intermediate");
      require(g.expert_begin == 0 && g.expert_count == cfg.num_experts, "geometry: TP owns all expert slices");
    }
    vocab += g.lm_vocab_count;
    embed += g.embed_vocab_count;
  }
  require(vocab == cfg.vocab_size && embed == cfg.vocab_size, "geometry: the vocabulary is covered once");
  if (world > 1 && ep) require(experts == cfg.num_experts, "geometry: EP covers every expert once");
}

struct EpGuard {
  bool prev;
  explicit EpGuard(bool on) : prev(ErgoModel::expert_parallel()) { ErgoModel::set_expert_parallel(on); }
  ~EpGuard() { ErgoModel::set_expert_parallel(prev); }
};

void check_world(int world, uint16_t port, const std::string& dir, const ErgoConfig& cfg,
                 const std::vector<int64_t>& tokens, const Forward& ref, bool ep = false) {
  EpGuard guard(ep);
  DGPP_LOG_INFO("ergo {} loopback world={} tokens={}", ep ? "EP" : "TP", world, tokens.size());
  check_geometry(cfg, world, ep);
  std::vector<std::unique_ptr<CollectiveBus>> buses = start_world(world, port);
  require(!buses.empty(), "tp bus world failed to start");
  std::vector<Forward> ranks(static_cast<size_t>(world));
  ConstructBarrier barrier(world);
  std::vector<std::thread> workers;
  for (int r = 0; r < world; ++r)
    workers.emplace_back(rank_work, r, world, dir, std::cref(cfg), std::cref(tokens), buses[static_cast<size_t>(r)].get(),
                         &barrier, &ranks[static_cast<size_t>(r)]);
  for (auto& t : workers) t.join();
  for (int r = 0; r < world; ++r) require(ranks[static_cast<size_t>(r)].error.empty(), ranks[static_cast<size_t>(r)].error);
  const int T = static_cast<int>(tokens.size()), L = cfg.num_hidden_layers, H = cfg.hidden_size;
  const int K = cfg.num_experts_per_tok;
  // ---- cross-rank bitwise ------------------------------------------------------
  const Forward& o = ranks[0];
  require(o.states.size() == static_cast<size_t>(L) && o.mids.size() == static_cast<size_t>(L), "layer captures missing");
  for (int r = 1; r < world; ++r) {
    const Forward& b = ranks[static_cast<size_t>(r)];
    require(bits_equal(o.out.final_hidden_bits, b.out.final_hidden_bits), "final hidden differs across ranks");
    for (int l = 0; l < L; ++l) {
      require(bits_equal(o.mids[static_cast<size_t>(l)], b.mids[static_cast<size_t>(l)]),
              "layer " + std::to_string(l) + " state after the attention branch differs across ranks");
      require(bits_equal(o.states[static_cast<size_t>(l)], b.states[static_cast<size_t>(l)]),
              "layer " + std::to_string(l) + " residual differs across ranks");
    }
    require(o.out.route_ids == b.out.route_ids, "routing differs across ranks");
  }
  // ---- vs world 1 ---------------------------------------------------------------
  // The sharded embedding crosses the bus as three bf16 terms: exact.
  for (int r = 0; r < world; ++r)
    require(bits_equal(ranks[static_cast<size_t>(r)].embedded, ref.embedded),
            "the sharded embedding differs from the whole table's rows");
  // Against the host reference, teacher-forced half-layer by half-layer
  // with this world's own routes (ergo_reference_check.hpp): the folds
  // round each rank's partial to bf16 on the wire, which widens the
  // world-1 bounds a little. The silent-corruption class (a wrong slice, a
  // mis-stacked projection, a route's row normalized before its fold)
  // moves every row by tens of percent.
  {
    std::vector<float> logits(static_cast<size_t>(T) * cfg.vocab_size);
    for (const Forward& f : ranks)
      for (int t = 0; t < T; ++t)
        std::copy(f.out.logits.begin() + static_cast<size_t>(t) * f.out.lm_vocab_count,
                  f.out.logits.begin() + static_cast<size_t>(t + 1) * f.out.lm_vocab_count,
                  logits.begin() + static_cast<size_t>(t) * cfg.vocab_size + f.out.lm_vocab_begin);
    ergoref::Bounds b;
    b.attention = 8e-3;
    b.ffn = 8e-3;
    b.ffn_mean = 3e-3;
    b.logit = 5e-4;
    b.logit_mean = 2e-5;
    ergoref::Capture cap;
    cap.mids = &o.mids;
    cap.states = &o.states;
    cap.route_ids = &o.out.route_ids;
    cap.route_weights = &o.out.route_weights;
    cap.logits = &logits;
    const int failures = ergoref::check_capture(cfg, dir, tokens, cap, b, "world " + std::to_string(world));
    budget(failures == 0, "world " + std::to_string(world) + " differs from the host reference");
  }
  // Against world 1, as a report: the two worlds round at different places,
  // so a router near tie can go the other way and move that row.
  require(o.out.route_ids.size() == static_cast<size_t>(cfg.num_moe_layers()) &&
              ref.out.route_ids.size() == o.out.route_ids.size(),
          "route captures");
  long flips = 0, slots = 0;
  for (size_t m = 0; m < o.out.route_ids.size(); ++m)
    for (size_t i = 0; i < o.out.route_ids[m].size(); ++i, ++slots)
      flips += o.out.route_ids[m][i] != ref.out.route_ids[m][i];
  double first = 0;
  for (int t = 0; t < T; ++t) first = std::max(first, row_error(o.states[0], ref.states[0], t, H));
  std::printf("[ .. ] world %d against world 1: layer 0 worst row %.3e, %ld of %ld routes differ\n", world, first, flips,
              slots);
  budget(first < 0.02, "world " + std::to_string(world) + " layer 0 against world 1");
  budget(flips <= slots / 10, "too many routing flips against world 1");
  (void)K;
  (void)L;
}

}  // namespace

DGPP_TEST(ergo_exact_head_preserves_all_logits) {
  const auto dir = (fs::current_path() / "ergo_tp_fixture_exact").string();
  std::string json = ergofx::tiny_config_json();
  const std::string experts = "[2,3,4,2,3,4,2,3,4,2,3,4,2,3,4,2]";
  const auto widths = "[null," + experts + "," + experts + "," + experts + "," + experts + "]";
  json.replace(json.find("\"layout\""), std::string::npos,
               R"("layout":"ergoq-2","top_layout":"exact_exponents_v1","embedding":"fp32_exact",)"
               R"("head_format":"bf16_exact","head_bits":16,"widths":{"dense":6,"head":16,"expert_up":)" +
                   widths + ",\"expert_down\":" + widths + "}}}");
  const ErgoConfig cfg = ErgoConfig::parse(dgpp::minijson::parse(json).root);
  ergofx::write_fixture(cfg, dir, json);
  const auto ids = make_tokens(cfg, 65);  // two full packed launches and a tail
  using Mode = dgpp::Bf16Residency;
  struct Reset {
    Mode saved = dgpp::bf16_residency();
    ~Reset() { dgpp::set_bf16_residency(saved); }
  } reset;
  std::vector<float> reference;
  for (auto mode : {Mode::Checkpoint, Mode::Bf12, Mode::Bf12AndBf16}) {
    dgpp::set_bf16_residency(mode);
    ErgoModel model(cfg, dir, 128, 256, ErgoResidency::Resident);
    require(model.has_packed_head() == (mode != Mode::Checkpoint), "exact head residency");
    const auto out = model.forward(ids);
    require(out.logits.size() == ids.size() * cfg.vocab_size, "all requested logits");
    if (reference.empty()) reference = out.logits;
    require(std::memcmp(out.logits.data(), reference.data(), reference.size() * sizeof(float)) == 0,
            "the packed head must preserve every FP32 logit");
  }
}

DGPP_TEST(ergo_tp_loopback_worlds_2_and_4_match_world_1) {
  const std::string dir = (fs::current_path() / "ergo_tp_fixture").string();
  const ErgoConfig cfg = ergofx::tiny_config();
  ergofx::write_fixture(dir);
  // 98 tokens: past the window, and past the 64 rows of a slot launch, so
  // the MoE layers take the grouped form.
  const std::vector<int64_t> tokens = make_tokens(cfg, 98);
  require(static_cast<int>(tokens.size()) > cfg.local_attention_window, "the prompt reaches past the window");
  require(static_cast<int>(tokens.size()) > dgpp::ErgoMoeLayer::kGroupTokens, "the prompt takes the grouped MoE form");
  Forward ref;
  {
    ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
    ref.out = single.forward(tokens, true);
    ref.states = single.captured_states();
    ref.mids = single.captured_mid_states();
    ref.embedded = single.captured_embedding();
  }
  check_world(2, 29974, dir, cfg, tokens, ref);
  check_world(4, 29975, dir, cfg, tokens, ref);
  // An uneven world: 4 key/value heads as 2/1/1, 4 expert blocks as 1/1/2.
  check_world(3, 29976, dir, cfg, tokens, ref);
}

// Six ranks, the shape of a six-Spark cluster: the release's 8 key/value
// heads go out as 2/2/1/1/1/1 and no width divides by six. The fixture
// keeps the release's 8 key/value heads; its 7 expert blocks split as
// 1/1/1/1/1/2, the shared expert's and the dense MLP's 8 as 1/1/1/1/2/2
// and the head's 8 vocabulary blocks as 2/2/1/1/1/1.
std::string six_rank_config_json() {
  std::string s = ergofx::tiny_config_json();
  const auto swap = [&](const std::string& from, const std::string& to) {
    const size_t at = s.find(from);
    if (at == std::string::npos)
      throw std::runtime_error("six-rank fixture: '" + from + "' not in the tiny config");
    s.replace(at, from.size(), to);
  };
  swap("\"hidden_size\": 2048", "\"hidden_size\": 4096");
  swap("\"num_attention_heads\": 16", "\"num_attention_heads\": 32");
  swap("\"num_key_value_heads\": 4", "\"num_key_value_heads\": 8");
  swap("\"moe_intermediate_size\": 512", "\"moe_intermediate_size\": 896");
  swap("\"vocab_size\": 512", "\"vocab_size\": 1024");
  return s;
}

DGPP_TEST(ergo_tp_loopback_world_6_uneven_matches_world_1) {
  const std::string dir = (fs::current_path() / "ergo_tp_fixture_w6").string();
  const std::string json = six_rank_config_json();
  const ErgoConfig cfg = ErgoConfig::parse(dgpp::minijson::parse(json).root);
  ergofx::write_fixture(cfg, dir, json);
  const std::vector<int64_t> tokens = make_tokens(cfg, 98);
  Forward ref;
  {
    ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
    ref.out = single.forward(tokens, true);
    ref.states = single.captured_states();
    ref.mids = single.captured_mid_states();
    ref.embedded = single.captured_embedding();
  }
  {
    const ErgoLocalGeometry g0 =
        ErgoLocalGeometry::from_config(cfg, 0, 6, dgpp::ErgoHeadSharding::VocabSharded);
    const ErgoLocalGeometry g5 =
        ErgoLocalGeometry::from_config(cfg, 5, 6, dgpp::ErgoHeadSharding::VocabSharded);
    require(g0.local_kv_heads == 2 && g5.local_kv_heads == 1,
            "six ranks: key/value heads 2/2/1/1/1/1");
    require(g0.local_inter == 128 && g5.local_inter == 256, "six ranks: expert blocks 1/1/1/1/1/2");
  }
  check_world(4, 29977, dir, cfg, tokens, ref);
  check_world(6, 29978, dir, cfg, tokens, ref);
  check_world(5, 29979, dir, cfg, tokens, ref);
}

DGPP_TEST(ergo_ep_loopback_worlds_2_4_and_5_match_world_1) {
  const std::string dir = (fs::current_path() / "ergo_tp_fixture").string();
  const ErgoConfig cfg = ergofx::tiny_config();
  ergofx::write_fixture(dir);
  // Loader format separates TP and EP resident images.
  {
    EpGuard tp(false);
    const uint64_t tp_fmt = dgpp::ErgoLoaderFamily::loader_format();
    EpGuard ep(true);
    const uint64_t ep_fmt = dgpp::ErgoLoaderFamily::loader_format();
    require(tp_fmt != ep_fmt, "EP and TP must use distinct resident image loader formats");
  }
  // 1. Grouped MoE path (98 tokens > kGroupTokens).
  {
    const std::vector<int64_t> tokens = make_tokens(cfg, 98);
    Forward ref;
    {
      ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
      ref.out = single.forward(tokens, true);
      ref.states = single.captured_states();
      ref.mids = single.captured_mid_states();
      ref.embedded = single.captured_embedding();
    }
    check_world(2, 29978, dir, cfg, tokens, ref, /*ep=*/true);
    check_world(4, 29979, dir, cfg, tokens, ref, /*ep=*/true);
    check_world(5, 29980, dir, cfg, tokens, ref, /*ep=*/true);
  }
  // 2. Slot MoE path (12 tokens <= kGroupTokens, plus 1 token — exercises
  //    both multi-token slot order and single-row EP route filtering,
  //    including 0-hit ranks at world=4 and hybrid 4+1 EP=5 with ep_only rank 4).
  for (const int n : {1, 12}) {
    const std::vector<int64_t> tokens = make_tokens(cfg, n);
    Forward ref;
    {
      ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
      ref.out = single.forward(tokens, true);
      ref.states = single.captured_states();
      ref.mids = single.captured_mid_states();
      ref.embedded = single.captured_embedding();
    }
    check_world(4, static_cast<uint16_t>(29980 + n), dir, cfg, tokens, ref, /*ep=*/true);
    check_world(5, static_cast<uint16_t>(29995 + n), dir, cfg, tokens, ref, /*ep=*/true);
  }
}

// engine.ergo_activation_gather: the down projections by output rows, the
// ranks' activation pieces, sums of squares and combined columns gathered.
// The same forward against the same reference, at both worlds.
DGPP_TEST(ergo_tp_activation_exchange_worlds_2_and_4_match_world_1) {
  const std::string dir = (fs::current_path() / "ergo_tp_exchange_fixture").string();
  const ErgoConfig cfg = ergofx::tiny_config();
  ergofx::write_fixture(dir);
  const std::vector<int64_t> tokens = make_tokens(cfg, 98);
  Forward ref;
  {
    ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
    ref.out = single.forward(tokens, true);
    ref.states = single.captured_states();
    ref.mids = single.captured_mid_states();
    ref.embedded = single.captured_embedding();
  }
  struct Placement {
    Placement() { dgpp::ErgoPlacement::set_down_by_rows(true); }
    ~Placement() { dgpp::ErgoPlacement::set_down_by_rows(false); }
  } placement;
  check_world(2, 29978, dir, cfg, tokens, ref);
  check_world(4, 29979, dir, cfg, tokens, ref);
  // The grouped form's rows in several batches, the attention walk in
  // parts, and then the 64-row blocks alone.
  struct Parts {
    Parts() {
      dgpp::ErgoMoeLayer::set_exchange_batch_rows(128);
      dgpp::ErgoAttentionLayer::set_walk_rows(40);
    }
    ~Parts() {
      dgpp::ErgoMoeLayer::set_exchange_batch_rows(dgpp::ErgoMoeLayer::kExchangeBatchRows);
      dgpp::ErgoAttentionLayer::set_walk_rows(dgpp::ErgoAttentionLayer::kWalkRows);
      dgpp::ErgoMoeLayer::set_wide_min_rows(dgpp::ErgoMoeLayer::kWideMinRows);
    }
  } parts;
  check_world(4, 29984, dir, cfg, tokens, ref);
  dgpp::ErgoMoeLayer::set_wide_min_rows(0);
  check_world(2, 29985, dir, cfg, tokens, ref);
}

DGPP_TEST(ergo_wide_graph_preserves_prefill_gather_cutoffs) {
  ErgoConfig cfg = ErgoConfig::parse(dgpp::minijson::parse(six_rank_config_json()).root);
  cfg.hidden_size = 8192;
  cfg.moe_intermediate_size = 4096;
  cfg.shared_intermediate_size = 8192;
  cfg.num_experts_per_tok = 8;
  const auto layout = dgpp::ErgoExchangeLayout::from_config(cfg, 4);
  BusOptions options;
  options.lat_slot_bytes = layout.decode_slot_bytes(64);
  options.bulk_slot_bytes = 262144;
  CollectiveBus bus(options);
  BusBoundaryReducer original(bus);
  BusBoundaryReducer limited(bus, wait_timeout_ms(), layout.decode_slot_bytes(32));
  require(!original.gather_dealt(4 * 527, layout.out_unit), "wide slots alone move 527 rows to latency");
  require(limited.gather_dealt(4 * 527, layout.out_unit), "527 output rows use bulk");
  require(!limited.gather_dealt(4 * 320, layout.out_unit) && limited.gather_dealt(4 * 321, layout.out_unit),
          "output crossover after 320 tokens");
  require(!limited.gather_dealt(4 * 64, layout.act_unit) && limited.gather_dealt(4 * 65, layout.act_unit),
          "activation crossover after 64 tokens");
  require(dgpp::bus_latency_slot_elems(bus) * 2 == layout.decode_slot_bytes(64),
          "the recorder retains its entire physical slot");
  options.lat_slot_bytes = layout.decode_slot_bytes(16);
  CollectiveBus small_bus(options);
  BusBoundaryReducer small(small_bus, wait_timeout_ms(), layout.decode_slot_bytes(32));
  require(small.gather_dealt(4 * 33, layout.act_unit), "a larger limit cannot widen a physical slot");
}

// The exchange's shapes where the world does not divide the widths: the
// release's widths at six ranks, and the equal shares at four.
DGPP_TEST(ergo_exchange_layout_at_even_and_uneven_worlds) {
  ErgoConfig cfg = ErgoConfig::parse(dgpp::minijson::parse(six_rank_config_json()).root);
  cfg.hidden_size = 8192;
  cfg.moe_intermediate_size = 4096;
  cfg.shared_intermediate_size = 8192;
  cfg.num_experts_per_tok = 8;
  const dgpp::ErgoExchangeLayout four = dgpp::ErgoExchangeLayout::from_config(cfg, 4);
  require(four.routed_piece == 1024 && four.routed_heavy_from == 4 && four.shared_piece == 2048 &&
              four.shared_heavy_from == 4 && four.routed_stride == 1024 &&
              four.shared_stride == 2048 && four.shared_off == 8192 && four.act_unit == 10240 &&
              four.out_piece == 2048 && four.out_heavy_until == 0 && four.out_unit == 2048,
          "four ranks: the equal shares, a unit of 10,240 values with nothing spare");
  require(four.decode_slot_bytes(32) == 32 * 4 * 10240 * 2, "four ranks: cover the full activation gather");
  ErgoConfig narrow = cfg;
  narrow.num_experts_per_tok = 1;
  require(dgpp::ErgoExchangeLayout::from_config(narrow, 4).decode_slot_bytes(32) == 32 * 3 * 8192 * 2,
          "small activation pieces still need the three embedding terms");
  const dgpp::ErgoExchangeLayout six = dgpp::ErgoExchangeLayout::from_config(cfg, 6);
  require(six.routed_piece == 640 && six.routed_heavy_from == 4 && six.shared_piece == 1280 &&
              six.shared_heavy_from == 2,
          "six ranks: the routed pieces 5/5/5/5/6/6 blocks, the shared 10/10/11/11/11/11");
  require(
      six.routed_stride == 768 && six.shared_stride == 1536 && six.shared_off == 6144 &&
          six.act_unit == 7680,
      "six ranks: a unit of 7,680 values, eight routed places of 768 and a shared place of 1,536");
  require(six.out_piece == 1280 && six.out_heavy_until == 4 && six.out_unit == 1408,
          "six ranks: the output rows 11/11/11/11/10/10 blocks");
  require(six.decode_slot_bytes(32) == 32 * 6 * 7680 * 2, "six ranks: cover the padded units on every rank");
  for (const int world : {2, 3, 4, 5, 6}) {
    const dgpp::ErgoExchangeLayout x = dgpp::ErgoExchangeLayout::from_config(cfg, world);
    int cols = 0, inter = 0, shared = 0;
    for (int r = 0; r < world; ++r) {
      require(x.out_begin(r) == cols, "the ranks' output rows stand one behind another");
      cols += x.out_cols(r);
      require(x.out_cols(r) <= x.out_unit, "a rank's columns fit a unit");
      const int ri = x.routed_piece + (r >= x.routed_heavy_from ? 128 : 0);
      const int si = x.shared_piece + (r >= x.shared_heavy_from ? 128 : 0);
      inter += ri;
      shared += si;
      require(ri <= x.routed_stride && si <= x.shared_stride, "a rank's pieces fit their places");
      const ErgoLocalGeometry g =
          ErgoLocalGeometry::from_config(cfg, r, world, dgpp::ErgoHeadSharding::VocabSharded);
      require(g.local_inter == ri && g.local_shared_inter == si,
              "the pieces are the up projections' slices");
    }
    require(cols == cfg.hidden_size && inter == cfg.moe_intermediate_size &&
                shared == cfg.shared_intermediate_size,
            "the shares cover the widths");
    require(x.act_unit % x.routed_stride == 0 && x.act_unit % x.shared_stride == 0 &&
                x.shared_off % x.shared_stride == 0 &&
                x.shared_off >= cfg.num_experts_per_tok * x.routed_stride,
            "the unit is whole rows of either stride");
  }
}

// The exchange at worlds that do not divide the widths: unequal pieces of
// the activations, unequal runs of output columns, units of one size.
DGPP_TEST(ergo_tp_activation_exchange_uneven_worlds_match_world_1) {
  // Three ranks on the small fixture: 4 expert blocks as 1/1/2, the shared
  // expert's 8 as 2/3/3, the 16 output blocks as 6/5/5.
  {
    const std::string dir = (fs::current_path() / "ergo_tp_exchange_fixture").string();
    const ErgoConfig cfg = ergofx::tiny_config();
    ergofx::write_fixture(dir);
    const std::vector<int64_t> tokens = make_tokens(cfg, 98);
    Forward ref;
    {
      ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
      ref.out = single.forward(tokens, true);
      ref.states = single.captured_states();
      ref.mids = single.captured_mid_states();
      ref.embedded = single.captured_embedding();
    }
    struct Placement {
      Placement() { dgpp::ErgoPlacement::set_down_by_rows(true); }
      ~Placement() { dgpp::ErgoPlacement::set_down_by_rows(false); }
    } placement;
    const ErgoLocalGeometry g0 =
        ErgoLocalGeometry::from_config(cfg, 0, 3, dgpp::ErgoHeadSharding::VocabSharded);
    const ErgoLocalGeometry g2 =
        ErgoLocalGeometry::from_config(cfg, 2, 3, dgpp::ErgoHeadSharding::VocabSharded);
    require(g0.down_by_rows && g0.local_out == 768 && g0.out_begin == 0 && g2.local_out == 640 &&
                g2.out_begin == 1408,
            "three ranks: the output rows 6/5/5 blocks");
    check_world(3, 29986, dir, cfg, tokens, ref);
  }
  // The six-rank fixture: 7 expert blocks, the shared expert's 8 and the 32
  // output blocks, at six, five and four ranks.
  {
    const std::string dir = (fs::current_path() / "ergo_tp_exchange_fixture_w6").string();
    const std::string json = six_rank_config_json();
    const ErgoConfig cfg = ErgoConfig::parse(dgpp::minijson::parse(json).root);
    ergofx::write_fixture(cfg, dir, json);
    const std::vector<int64_t> tokens = make_tokens(cfg, 98);
    Forward ref;
    {
      ErgoModel single(cfg, dir, static_cast<int>(tokens.size()), 256);
      ref.out = single.forward(tokens, true);
      ref.states = single.captured_states();
      ref.mids = single.captured_mid_states();
      ref.embedded = single.captured_embedding();
    }
    struct Placement {
      Placement() { dgpp::ErgoPlacement::set_down_by_rows(true); }
      ~Placement() { dgpp::ErgoPlacement::set_down_by_rows(false); }
    } placement;
    const ErgoLocalGeometry g0 =
        ErgoLocalGeometry::from_config(cfg, 0, 6, dgpp::ErgoHeadSharding::VocabSharded);
    const ErgoLocalGeometry g5 =
        ErgoLocalGeometry::from_config(cfg, 5, 6, dgpp::ErgoHeadSharding::VocabSharded);
    require(g0.local_out == 768 && g5.local_out == 640 && g5.out_begin == 4096 - 640,
            "six ranks: the output rows 6/6/5/5/5/5 blocks");
    check_world(6, 29987, dir, cfg, tokens, ref);
    check_world(5, 29988, dir, cfg, tokens, ref);
    check_world(4, 29989, dir, cfg, tokens, ref);
    // The grouped form's rows in several batches and the attention walk in parts.
    struct Parts {
      Parts() {
        dgpp::ErgoMoeLayer::set_exchange_batch_rows(128);
        dgpp::ErgoAttentionLayer::set_walk_rows(40);
      }
      ~Parts() {
        dgpp::ErgoMoeLayer::set_exchange_batch_rows(dgpp::ErgoMoeLayer::kExchangeBatchRows);
        dgpp::ErgoAttentionLayer::set_walk_rows(dgpp::ErgoAttentionLayer::kWalkRows);
      }
    } parts;
    check_world(6, 29990, dir, cfg, tokens, ref);
  }
}

int main() {
  ergofx::configure_loopback();
  return dgpp::test::run_all();
}
