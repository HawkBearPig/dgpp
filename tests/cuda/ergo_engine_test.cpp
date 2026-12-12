// The Ergo engines (docs/ergo_plan.md §6): EagerEngineAdapter<ErgoModel> and
// GraphEngineAdapter<ErgoModel> on the fixture, a loopback world of 2 (real
// verbs QPs over 127.0.0.1) against the world-1 eager engine. The graph
// engine's scalar and row-batched replays are the eager engine's
// transcripts at the same world; the world-2 eager transcripts follow
// world 1's under the near-tie rule (engine_test_ties.hpp). No draft
// block yet: the family refuses engine.mtp.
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
#include "models/ergo/config.hpp"
#include "models/ergo/forward.hpp"
#include "net/collective_bus.hpp"
#include "ergo_fixture.hpp"
#include "engine/eager_engine.hpp"
#include "engine/verify_schedule.hpp"
#include "engine/graph_engine.hpp"
#include "engine_test_ties.hpp"
#include "engine/tp_bus.hpp"

namespace fs = std::filesystem;
using dgpp::BusBoundaryReducer;
using dgpp::EagerEngineAdapter;
using dgpp::GraphEngineAdapter;
using dgpp::ErgoModel;
using dgpp::ErgoResidency;
using dgpp::ErgoConfig;
using dgpp::net::BusOptions;
using dgpp::net::CollectiveBus;

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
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
  o.lat_slot_bytes = 262144;  // every fold on the latency path (mimo_tp_test's note)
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
    if (!out[0]->start(&errors[0])) DGPP_LOG_ERROR("ergo engine world rank 0: {}", errors[0]);
  });
  std::vector<std::thread> connectors;
  for (int r = 1; r < world; ++r)
    connectors.emplace_back([&, r] {
      if (!out[static_cast<size_t>(r)]->start(&errors[static_cast<size_t>(r)]))
        DGPP_LOG_ERROR("ergo engine world rank {}: {}", r, errors[static_cast<size_t>(r)]);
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

std::vector<int64_t> smoke_tokens(const ErgoConfig& cfg, int n, uint64_t seed) {
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = seed;
  for (int i = 0; i < n; ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    t[static_cast<size_t>(i)] = static_cast<int64_t>(s % static_cast<uint64_t>(cfg.vocab_size));
  }
  return t;
}

std::string ids_text(const std::vector<int32_t>& ids) {
  std::string s;
  for (size_t i = 0; i < ids.size(); ++i) s += (i ? "," : "") + std::to_string(ids[i]);
  return s;
}

// The engine's greedy transcript for one prompt in slot `req`: the
// prefill's pick then `steps` scalar steps.
template <class Engine>
std::vector<int32_t> solo(Engine& eng, int req, const std::vector<int64_t>& prompt, int steps) {
  std::vector<int32_t> out;
  out.push_back(eng.prefill(req, prompt));
  eng.reserve(req, static_cast<int64_t>(prompt.size()) + steps + 1);
  for (int s = 0; s < steps; ++s) {
    const std::vector<int32_t> t = eng.step(req);
    require(t.size() == 1, "a scalar step decides one token");
    out.push_back(t[0]);
  }
  eng.close(req);
  return out;
}

size_t agreeing_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  size_t n = 0;
  while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
  return n;
}

constexpr int kSlots = 3;
constexpr int kSteps = 60;
constexpr int kMaxTokens = 64;
constexpr int64_t kCache = 512;
int kWorld = 2;  // the world a test runs: 2, or the uneven 3 (2/1/1 key/value heads)
constexpr uint16_t kPort = 29976;


// The world-2 transcripts against world 1: the folds round at other
// places, and on this fixture's random router about one route in twenty
// sits on a near tie that the other world breaks the other way
// (ergo_tp_test counts them). A flipped route moves that row's logits by a
// large share of their norm, so a transcript follows world 1's until its
// first flipped row and is free after it; the flip is not a near tie of
// the LOGITS, which the shared tie rule (engine_test_ties.hpp) looks for.
// The numerics of a world are judged against the host reference in
// ergo_tp_test. Here the worlds must be the same function: the longest
// agreement among the three transcripts covers kAgreeTokens decisions (a
// different function agrees on a token one time in the vocabulary size).
constexpr size_t kAgreeTokens = 16;

struct Ref {
  std::vector<int32_t> a, b, c;
};

Ref world1_reference(const ErgoConfig& cfg, const std::string& dir, const std::vector<int64_t>& A,
                     const std::vector<int64_t>& B, const std::vector<int64_t>& C) {
  ErgoModel m(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, nullptr, 0, 1, kSlots);
  std::vector<float> margins;
  EagerEngineAdapter<ErgoModel> eng(&m, kSlots, engine_ties::margin_pick(cfg.vocab_size, &margins));
  Ref r;
  r.a = solo(eng, 0, A, kSteps);
  r.b = solo(eng, 1, B, kSteps);
  r.c = solo(eng, 2, C, kSteps);
  return r;
}

struct RankOutcome {
  std::string error;
  std::vector<int32_t> ea, eb, ec;   // the eager engine, world 2
  std::vector<int32_t> ga;           // the graph engine, scalar
  std::vector<int32_t> ba, bb, bc;   // the graph engine, batched
  std::vector<int32_t> sa_eager;     // sampled eager (optional)
  std::vector<int32_t> sa_graph;     // sampled graph (optional)
};

void rank_work(int r, const ErgoConfig& cfg, const std::string& dir, const std::vector<int64_t>& A,
               const std::vector<int64_t>& B, const std::vector<int64_t>& C, CollectiveBus* bus,
               ConstructBarrier* barrier, RankOutcome* out) {
  bool arrived = false;
  const auto arrive_once = [&] {
    if (arrived) return;
    arrived = true;
    barrier->arrive_and_wait();
  };
  uint16_t* scratch = nullptr;
  try {
    BusBoundaryReducer reducer(*bus, wait_timeout_ms());
    ErgoModel eager(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kWorld, kSlots);
    ErgoModel graph(
        cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kWorld, kSlots,
        /*mtp=*/false, /*decode_rows=*/0, /*serving_logits=*/true);
    DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&scratch),
                               sizeof(uint16_t) * dgpp::kPickScratchElems(kWorld), cudaHostAllocDefault));
    arrive_once();
    EagerEngineAdapter<ErgoModel> eager_engine(
        &eager, kSlots, dgpp::make_fabric_pick(bus, r, kWorld, scratch, cfg.vocab_size, wait_timeout_ms()));
    GraphEngineAdapter<ErgoModel> graph_engine(&graph, bus, r, kWorld, scratch, cfg.vocab_size,
                                               wait_timeout_ms(), /*batch_min_live=*/2);

    // 1. The eager engine at world 2.
    out->ea = solo(eager_engine, 0, A, kSteps);
    out->eb = solo(eager_engine, 1, B, kSteps);
    out->ec = solo(eager_engine, 2, C, kSteps);

    // 2. The graph engine, scalar replays (one live slot).
    out->ga = solo(graph_engine, 1, A, kSteps);
    graph_engine.drain();

    // 3. The row-batched replays: A and B live (the 2-slot family), then
    //    C joins (the full family), then B closes (slot 1 pads).
    out->ba.push_back(graph_engine.prefill(0, A));
    graph_engine.reserve(0, static_cast<int64_t>(A.size()) + kSteps + 1);
    out->bb.push_back(graph_engine.prefill(1, B));
    graph_engine.reserve(1, static_cast<int64_t>(B.size()) + kSteps + 1);
    for (int s = 0; s < 25; ++s) {
      const auto t = graph_engine.step_batch({0, 1});
      require(t.size() == 2 && t[0].size() == 1 && t[1].size() == 1, "batch step shape");
      out->ba.push_back(t[0][0]);
      out->bb.push_back(t[1][0]);
    }
    graph_engine.drain();
    out->bc.push_back(graph_engine.prefill(2, C));
    graph_engine.reserve(2, static_cast<int64_t>(C.size()) + kSteps + 1);
    for (int s = 0; s < 20; ++s) {
      const auto t = graph_engine.step_batch({0, 1, 2});
      require(t.size() == 3, "batch step shape");
      out->ba.push_back(t[0][0]);
      out->bb.push_back(t[1][0]);
      out->bc.push_back(t[2][0]);
    }
    graph_engine.close(1);
    for (int s = 0; s < 15; ++s) {
      const auto t = graph_engine.step_batch({0, 2});
      require(t.size() == 2, "batch step shape");
      out->ba.push_back(t[0][0]);
      out->bc.push_back(t[1][0]);
    }
    graph_engine.close(0);
    graph_engine.close(2);
    graph_engine.drain();
    cudaFreeHost(scratch);
  } catch (const std::exception& e) {
    if (scratch) cudaFreeHost(scratch);
    out->error = "rank " + std::to_string(r) + ": " + e.what();
    arrive_once();
  }
}

}  // namespace

DGPP_TEST(ergo_model_rejects_decode_rows_above_family_cap) {
  const auto cfg = ergofx::tiny_config();
  const std::string dir = "ergo_engine_cap_fixture";
  ergofx::write_fixture(dir);
  require(ErgoModel::decode_rows_cap() == 64, "the family's row cap");
  for (const int rows : {65, 96}) {
    for (const bool construct : {false, true}) {
      bool rejected = false;
      try {
        if (construct) {
          ErgoModel model(cfg, dir, 128, 2048, ErgoResidency::Resident, nullptr, 0, 1, 16, false,
                          rows);
        } else {
          (void)ErgoModel::plan_memory(cfg, 128, 2048, 0, 1, ErgoResidency::Resident, 16, false,
                                       rows);
        }
      } catch (const std::invalid_argument& e) {
        const std::string message = e.what();
        rejected = message.find("decode_rows") != std::string::npos &&
                   message.find("64") != std::string::npos;
      }
      require(rejected, "oversized decode_rows are rejected at the model boundary");
    }
  }
}

// A loopback world against world 1 and against itself: the graph engine's
// transcripts are the eager engine's.
void engines_world_graph_matches_eager(int world, uint16_t port, const std::string& dir) {
  kWorld = world;
  const ErgoConfig cfg = ergofx::tiny_config();
  ergofx::write_fixture(dir);
  const std::vector<int64_t> A = smoke_tokens(cfg, 23, 0x9E3779B97F4A7C15ull);
  const std::vector<int64_t> B = smoke_tokens(cfg, 17, 0xD1B54A32D192ED03ull);
  const std::vector<int64_t> C = smoke_tokens(cfg, 11, 0x2545F4914F6CDD1Dull);
  const Ref ref = world1_reference(cfg, dir, A, B, C);
  DGPP_LOG_INFO("world 1 eager: A {} | B {} | C {}", ids_text(ref.a), ids_text(ref.b), ids_text(ref.c));

  std::vector<std::unique_ptr<CollectiveBus>> buses = start_world(kWorld, port);
  require(!buses.empty(), "the loopback bus world failed to start");
  std::vector<RankOutcome> outs(static_cast<size_t>(kWorld));
  ConstructBarrier barrier(kWorld);
  std::vector<std::thread> workers;
  for (int r = 0; r < kWorld; ++r)
    workers.emplace_back(rank_work, r, std::cref(cfg), std::cref(dir), std::cref(A), std::cref(B), std::cref(C),
                         buses[static_cast<size_t>(r)].get(), &barrier, &outs[static_cast<size_t>(r)]);
  for (auto& t : workers) t.join();
  for (int r = 0; r < kWorld; ++r) require(outs[static_cast<size_t>(r)].error.empty(), outs[static_cast<size_t>(r)].error);
  for (int r = 1; r < kWorld; ++r) {
    require(outs[static_cast<size_t>(r)].ea == outs[0].ea && outs[static_cast<size_t>(r)].ga == outs[0].ga &&
                outs[static_cast<size_t>(r)].ba == outs[0].ba,
            "the ranks' transcripts differ");
  }
  const RankOutcome& o = outs[0];
  DGPP_LOG_INFO("world 2 eager: A {} | B {} | C {}", ids_text(o.ea), ids_text(o.eb), ids_text(o.ec));
  DGPP_LOG_INFO("world 2 graph scalar A {}", ids_text(o.ga));
  DGPP_LOG_INFO("world 2 graph batched: A {} | B {} | C {}", ids_text(o.ba), ids_text(o.bb), ids_text(o.bc));
  // The world-2 eager engine against world 1 under the near-tie rule.
  const size_t pa = agreeing_prefix(o.ea, ref.a), pb = agreeing_prefix(o.eb, ref.b), pc = agreeing_prefix(o.ec, ref.c);
  DGPP_LOG_INFO("world 2 vs world 1 agreeing prefixes: A {}/{} B {}/{} C {}/{}", pa, ref.a.size(), pb, ref.b.size(),
                pc, ref.c.size());
  require(std::max({pa, pb, pc}) >= kAgreeTokens,
          "no world-2 transcript follows world 1's for " + std::to_string(kAgreeTokens) + " tokens");
  // The graph engine against the eager engine at the same world: exact.
  require(o.ga == o.ea, "the scalar graph transcript differs from the eager engine's");
  // Every batched transcript is a prefix of the eager engine's (A crosses
  // the pool's 64-token block).
  require(o.ba == o.ea, "the batched graph transcript of A differs from the eager engine's");
  require(std::equal(o.bb.begin(), o.bb.end(), o.eb.begin()), "the batched graph transcript of B differs");
  require(std::equal(o.bc.begin(), o.bc.end(), o.ec.begin()), "the batched graph transcript of C differs");
  require(o.bb.size() == 46 && o.bc.size() == 36, "the batched transcripts' lengths");
}

DGPP_TEST(ergo_engines_loopback_world_2_graph_matches_eager) {
  engines_world_graph_matches_eager(2, kPort, "ergo_engine_fixture");
}

// engine.ergo_activation_gather: the same world with the down projections
// by output rows, the decode rows' activation pieces, sums of squares and
// combined columns gathered (a recorded pass folds the runs with zeros in
// the other rank's places: a world of two has no recorded gather).
DGPP_TEST(ergo_engines_loopback_world_2_activation_exchange_graph_matches_eager) {
  struct Placement {
    Placement() { dgpp::ErgoPlacement::set_down_by_rows(true); }
    ~Placement() { dgpp::ErgoPlacement::set_down_by_rows(false); }
  } placement;
  engines_world_graph_matches_eager(2, kPort, "ergo_engine_exchange_fixture");
}

// The uneven world: the graph engine's recorded folds and the
// fabric pick over three ranks' unequal slices.
DGPP_TEST(ergo_engines_loopback_uneven_world_3_graph_matches_eager) {
  engines_world_graph_matches_eager(3, kPort + 1, "ergo_engine_fixture");
}

// The activation exchange at the uneven world: the gathers' units of one
// size over unequal pieces, recorded as folds.
DGPP_TEST(ergo_engines_loopback_uneven_world_3_activation_exchange_graph_matches_eager) {
  struct Placement {
    Placement() { dgpp::ErgoPlacement::set_down_by_rows(true); }
    ~Placement() { dgpp::ErgoPlacement::set_down_by_rows(false); }
  } placement;
  engines_world_graph_matches_eager(3, kPort + 2, "ergo_engine_exchange_fixture");
}

DGPP_TEST(ergo_engines_ep_loopback_world_4_graph_matches_eager) {
  struct EpGuard {
    bool prev;
    explicit EpGuard(bool on) : prev(ErgoModel::expert_parallel()) { ErgoModel::set_expert_parallel(on); }
    ~EpGuard() { ErgoModel::set_expert_parallel(prev); }
  };
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_engine_fixture";
  ergofx::write_fixture(dir);
  const std::vector<int64_t> A = smoke_tokens(cfg, 23, 0x9E3779B97F4A7C15ull);
  const std::vector<int64_t> B = smoke_tokens(cfg, 17, 0xD1B54A32D192ED03ull);
  const std::vector<int64_t> C = smoke_tokens(cfg, 11, 0x2545F4914F6CDD1Dull);
  const Ref ref = world1_reference(cfg, dir, A, B, C);

  EpGuard ep(true);
  constexpr int kEpWorld = 4;
  constexpr uint16_t kEpPort = 29977;
  std::vector<std::unique_ptr<CollectiveBus>> buses = start_world(kEpWorld, kEpPort);
  require(!buses.empty(), "the EP loopback bus world failed to start");
  std::vector<RankOutcome> outs(kEpWorld);
  ConstructBarrier barrier(kEpWorld);
  std::vector<std::thread> workers;
  for (int r = 0; r < kEpWorld; ++r) {
    workers.emplace_back([&, r] {
      bool arrived = false;
      const auto arrive_once = [&] {
        if (arrived) return;
        arrived = true;
        barrier.arrive_and_wait();
      };
      uint16_t* scratch = nullptr;
      try {
        BusBoundaryReducer reducer(*buses[static_cast<size_t>(r)], wait_timeout_ms());
        ErgoModel eager(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kEpWorld, kSlots);
        ErgoModel graph(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kEpWorld, kSlots,
                        /*mtp=*/false, /*decode_rows=*/0, /*serving_logits=*/true);
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&scratch),
                                   sizeof(uint16_t) * dgpp::kPickScratchElems(kEpWorld), cudaHostAllocDefault));
        arrive_once();
        EagerEngineAdapter<ErgoModel> eager_engine(
            &eager, kSlots,
            dgpp::make_fabric_pick(buses[static_cast<size_t>(r)].get(), r, kEpWorld, scratch, cfg.vocab_size,
                                   wait_timeout_ms()));
        GraphEngineAdapter<ErgoModel> graph_engine(&graph, buses[static_cast<size_t>(r)].get(), r, kEpWorld, scratch,
                                                   cfg.vocab_size, wait_timeout_ms(), /*batch_min_live=*/2);
        outs[static_cast<size_t>(r)].ea = solo(eager_engine, 0, A, kSteps);
        outs[static_cast<size_t>(r)].eb = solo(eager_engine, 1, B, kSteps);
        outs[static_cast<size_t>(r)].ec = solo(eager_engine, 2, C, kSteps);
        outs[static_cast<size_t>(r)].ga = solo(graph_engine, 1, A, kSteps);
        graph_engine.drain();

        outs[static_cast<size_t>(r)].ba.push_back(graph_engine.prefill(0, A));
        graph_engine.reserve(0, static_cast<int64_t>(A.size()) + kSteps + 1);
        outs[static_cast<size_t>(r)].bb.push_back(graph_engine.prefill(1, B));
        graph_engine.reserve(1, static_cast<int64_t>(B.size()) + kSteps + 1);
        for (int s = 0; s < 25; ++s) {
          const auto t = graph_engine.step_batch({0, 1});
          require(t.size() == 2 && t[0].size() == 1 && t[1].size() == 1, "EP batch step shape");
          outs[static_cast<size_t>(r)].ba.push_back(t[0][0]);
          outs[static_cast<size_t>(r)].bb.push_back(t[1][0]);
        }
        graph_engine.drain();
        outs[static_cast<size_t>(r)].bc.push_back(graph_engine.prefill(2, C));
        graph_engine.reserve(2, static_cast<int64_t>(C.size()) + kSteps + 1);
        for (int s = 0; s < 20; ++s) {
          const auto t = graph_engine.step_batch({0, 1, 2});
          require(t.size() == 3, "EP batch step shape");
          outs[static_cast<size_t>(r)].ba.push_back(t[0][0]);
          outs[static_cast<size_t>(r)].bb.push_back(t[1][0]);
          outs[static_cast<size_t>(r)].bc.push_back(t[2][0]);
        }
        graph_engine.close(1);
        for (int s = 0; s < 15; ++s) {
          const auto t = graph_engine.step_batch({0, 2});
          require(t.size() == 2, "EP batch step shape");
          outs[static_cast<size_t>(r)].ba.push_back(t[0][0]);
          outs[static_cast<size_t>(r)].bc.push_back(t[1][0]);
        }
        graph_engine.close(0);
        graph_engine.close(2);
        graph_engine.drain();
        cudaFreeHost(scratch);
      } catch (const std::exception& e) {
        if (scratch) cudaFreeHost(scratch);
        outs[static_cast<size_t>(r)].error = "rank " + std::to_string(r) + ": " + e.what();
        arrive_once();
      }
    });
  }
  for (auto& t : workers) t.join();
  for (int r = 0; r < kEpWorld; ++r)
    require(outs[static_cast<size_t>(r)].error.empty(), outs[static_cast<size_t>(r)].error);
  for (int r = 1; r < kEpWorld; ++r) {
    require(outs[static_cast<size_t>(r)].ea == outs[0].ea && outs[static_cast<size_t>(r)].ga == outs[0].ga &&
                outs[static_cast<size_t>(r)].ba == outs[0].ba,
            "EP ranks' transcripts differ");
  }
  const RankOutcome& o = outs[0];
  const size_t pa = agreeing_prefix(o.ea, ref.a), pb = agreeing_prefix(o.eb, ref.b), pc = agreeing_prefix(o.ec, ref.c);
  DGPP_LOG_INFO("EP world 4 vs world 1 agreeing prefixes: A {}/{} B {}/{} C {}/{}", pa, ref.a.size(), pb, ref.b.size(),
                pc, ref.c.size());
  require(std::max({pa, pb, pc}) >= kAgreeTokens,
          "no EP world-4 transcript follows world 1's for " + std::to_string(kAgreeTokens) + " tokens");
  require(o.ga == o.ea, "EP scalar graph transcript differs from eager engine");
  require(o.ba == o.ea, "EP batched graph transcript of A differs from eager engine");
  require(std::equal(o.bb.begin(), o.bb.end(), o.eb.begin()), "EP batched graph transcript of B differs");
  require(std::equal(o.bc.begin(), o.bc.end(), o.ec.begin()), "EP batched graph transcript of C differs");
  require(o.bb.size() == 46 && o.bc.size() == 36, "EP batched transcripts' lengths");
}

DGPP_TEST(ergo_engines_ep_loopback_world_5_4plus1_graph_matches_eager) {
  struct EpGuard {
    bool prev;
    explicit EpGuard(bool on) : prev(ErgoModel::expert_parallel()) { ErgoModel::set_expert_parallel(on); }
    ~EpGuard() { ErgoModel::set_expert_parallel(prev); }
  };
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_engine_fixture";
  ergofx::write_fixture(dir);
  const std::vector<int64_t> A = smoke_tokens(cfg, 23, 0x9E3779B97F4A7C15ull);
  const std::vector<int64_t> B = smoke_tokens(cfg, 17, 0xD1B54A32D192ED03ull);
  const std::vector<int64_t> C = smoke_tokens(cfg, 11, 0x2545F4914F6CDD1Dull);
  const Ref ref = world1_reference(cfg, dir, A, B, C);

  EpGuard ep(true);
  constexpr int kEpWorld = 5;
  constexpr uint16_t kEpPort = 29978;
  // Verify plan_memory on both KV ranks (0..3) and ep_only rank 4.
  const auto plan0 = ErgoModel::plan_memory(cfg, kMaxTokens, kCache, 0, kEpWorld, ErgoResidency::Resident, kSlots);
  const auto plan4 = ErgoModel::plan_memory(cfg, kMaxTokens, kCache, 4, kEpWorld, ErgoResidency::Resident, kSlots);
  require(plan4.total_bytes() < plan0.total_bytes(), "ep_only rank 4 memory plan should be smaller than KV rank 0");

  std::vector<std::unique_ptr<CollectiveBus>> buses = start_world(kEpWorld, kEpPort);
  require(!buses.empty(), "the EP=5 loopback bus world failed to start");
  std::vector<RankOutcome> outs(kEpWorld);
  ConstructBarrier barrier(kEpWorld);
  std::vector<std::thread> workers;
  for (int r = 0; r < kEpWorld; ++r) {
    workers.emplace_back([&, r] {
      bool arrived = false;
      const auto arrive_once = [&] {
        if (arrived) return;
        arrived = true;
        barrier.arrive_and_wait();
      };
      uint16_t* scratch = nullptr;
      uint16_t* prefix_scratch = nullptr;
      uint16_t* gather_scratch = nullptr;
      auto free_scratches = [&] {
        if (scratch) cudaFreeHost(scratch);
        if (prefix_scratch) cudaFreeHost(prefix_scratch);
        if (gather_scratch) cudaFreeHost(gather_scratch);
        scratch = prefix_scratch = gather_scratch = nullptr;
      };
      try {
        BusBoundaryReducer reducer(*buses[static_cast<size_t>(r)], wait_timeout_ms());
        ErgoModel eager(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kEpWorld, kSlots);
        ErgoModel graph(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kEpWorld, kSlots,
                        /*mtp=*/false, /*decode_rows=*/0, /*serving_logits=*/true);
        // Verify rank 4 keeps identical block pool count for deterministic scheduling.
        require(eager.kv_blocks_total() > 0 && graph.kv_blocks_total() == eager.kv_blocks_total(),
                "all 5 ranks must expose identical KV block table counts");
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&scratch),
                                   sizeof(uint16_t) * dgpp::kPickScratchElems(kEpWorld), cudaHostAllocDefault));
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&prefix_scratch),
                                   sizeof(uint16_t) * dgpp::sampling_prefix_scratch_elems(kEpWorld, dgpp::kSamplingCandidates),
                                   cudaHostAllocDefault));
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&gather_scratch),
                                   sizeof(uint16_t) * dgpp::sampling_gather_scratch_elems(cfg.vocab_size),
                                   cudaHostAllocDefault));
        arrive_once();
        EagerEngineAdapter<ErgoModel> eager_engine(
            &eager, kSlots,
            dgpp::make_fabric_pick(buses[static_cast<size_t>(r)].get(), r, kEpWorld, scratch, cfg.vocab_size,
                                   wait_timeout_ms()),
            dgpp::make_fabric_sample(buses[static_cast<size_t>(r)].get(), r, kEpWorld, prefix_scratch, gather_scratch,
                                     cfg.vocab_size, wait_timeout_ms()));
        GraphEngineAdapter<ErgoModel> graph_engine(
            &graph, buses[static_cast<size_t>(r)].get(), r, kEpWorld, scratch, cfg.vocab_size, wait_timeout_ms(),
            /*batch_min_live=*/2, prefix_scratch, gather_scratch, dgpp::kSamplingCandidates);
        outs[static_cast<size_t>(r)].ea = solo(eager_engine, 0, A, kSteps);
        outs[static_cast<size_t>(r)].eb = solo(eager_engine, 1, B, kSteps);
        outs[static_cast<size_t>(r)].ec = solo(eager_engine, 2, C, kSteps);
        outs[static_cast<size_t>(r)].ga = solo(graph_engine, 1, A, kSteps);
        graph_engine.drain();

        // Sampled decode with vocab_count == 0 on rank 4 (exercises device_sample_local + bus_sampling_fold).
        {
          dgpp::sample::Params sp;
          sp.temperature = 0.8f;
          sp.top_p = 0.9f;
          sp.top_k = 32;
          eager_engine.configure_sampling(0, sp, 42ull);
          outs[static_cast<size_t>(r)].sa_eager = solo(eager_engine, 0, A, 12);
          graph_engine.configure_sampling(0, sp, 42ull);
          outs[static_cast<size_t>(r)].sa_graph = solo(graph_engine, 0, A, 12);
          graph_engine.drain();
          eager_engine.configure_sampling(0, dgpp::sample::greedy_params(), 0ull);
          graph_engine.configure_sampling(0, dgpp::sample::greedy_params(), 0ull);
        }

        outs[static_cast<size_t>(r)].ba.push_back(graph_engine.prefill(0, A));
        graph_engine.reserve(0, static_cast<int64_t>(A.size()) + kSteps + 1);
        outs[static_cast<size_t>(r)].bb.push_back(graph_engine.prefill(1, B));
        graph_engine.reserve(1, static_cast<int64_t>(B.size()) + kSteps + 1);
        for (int s = 0; s < 25; ++s) {
          const auto t = graph_engine.step_batch({0, 1});
          require(t.size() == 2 && t[0].size() == 1 && t[1].size() == 1, "EP=5 batch step shape");
          outs[static_cast<size_t>(r)].ba.push_back(t[0][0]);
          outs[static_cast<size_t>(r)].bb.push_back(t[1][0]);
        }
        graph_engine.drain();
        outs[static_cast<size_t>(r)].bc.push_back(graph_engine.prefill(2, C));
        graph_engine.reserve(2, static_cast<int64_t>(C.size()) + kSteps + 1);
        for (int s = 0; s < 20; ++s) {
          const auto t = graph_engine.step_batch({0, 1, 2});
          require(t.size() == 3, "EP=5 batch step shape");
          outs[static_cast<size_t>(r)].ba.push_back(t[0][0]);
          outs[static_cast<size_t>(r)].bb.push_back(t[1][0]);
          outs[static_cast<size_t>(r)].bc.push_back(t[2][0]);
        }
        graph_engine.close(1);
        for (int s = 0; s < 15; ++s) {
          const auto t = graph_engine.step_batch({0, 2});
          require(t.size() == 2, "EP=5 batch step shape");
          outs[static_cast<size_t>(r)].ba.push_back(t[0][0]);
          outs[static_cast<size_t>(r)].bc.push_back(t[1][0]);
        }
        graph_engine.close(0);
        graph_engine.close(2);
        graph_engine.drain();
        free_scratches();
      } catch (const std::exception& e) {
        free_scratches();
        outs[static_cast<size_t>(r)].error = "rank " + std::to_string(r) + ": " + e.what();
        arrive_once();
      }
    });
  }
  for (auto& t : workers) t.join();
  for (int r = 0; r < kEpWorld; ++r)
    require(outs[static_cast<size_t>(r)].error.empty(), outs[static_cast<size_t>(r)].error);
  for (int r = 1; r < kEpWorld; ++r) {
    require(outs[static_cast<size_t>(r)].ea == outs[0].ea && outs[static_cast<size_t>(r)].ga == outs[0].ga &&
                outs[static_cast<size_t>(r)].ba == outs[0].ba &&
                outs[static_cast<size_t>(r)].sa_eager == outs[0].sa_eager &&
                outs[static_cast<size_t>(r)].sa_graph == outs[0].sa_graph,
            "EP=5 ranks' transcripts differ (rank " + std::to_string(r) + ")");
  }
  const RankOutcome& o = outs[0];
  require(o.sa_graph == o.sa_eager, "EP=5 sampled graph transcript differs from eager engine");
  const size_t pa = agreeing_prefix(o.ea, ref.a), pb = agreeing_prefix(o.eb, ref.b), pc = agreeing_prefix(o.ec, ref.c);
  DGPP_LOG_INFO("EP=5 (4+1) vs world 1 agreeing prefixes: A {}/{} B {}/{} C {}/{}", pa, ref.a.size(), pb, ref.b.size(),
                pc, ref.c.size());
  require(std::max({pa, pb, pc}) >= kAgreeTokens,
          "no EP=5 (4+1) transcript follows world 1's for " + std::to_string(kAgreeTokens) + " tokens");
  require(o.ga == o.ea, "EP=5 scalar graph transcript differs from eager engine");
  require(o.ba == o.ea, "EP=5 batched graph transcript of A differs from eager engine");
  require(std::equal(o.bb.begin(), o.bb.end(), o.eb.begin()), "EP=5 batched graph transcript of B differs");
  require(std::equal(o.bc.begin(), o.bc.end(), o.ec.begin()), "EP=5 batched graph transcript of C differs");
  require(o.bb.size() == 46 && o.bc.size() == 36, "EP=5 batched transcripts' lengths");
}

int main() {
  ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
  return dgpp::test::run_all();
}
