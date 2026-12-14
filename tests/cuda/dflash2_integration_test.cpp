// Shared drafter lifecycle: prefix snapshots and eager/recorded reducer changes.
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/test.hpp"
#include "engine/eager_engine.hpp"
#include "engine/graph_engine.hpp"
#include "engine/nvme_tier.hpp"
#include "engine/prefix_arena.hpp"
#include "engine/tp_bus.hpp"
#include "inkling2_fixture.hpp"
#include "models/inkling2/draft.hpp"
#include "models/inkling2/forward.hpp"
#include "models/minimax/forward.hpp"
#include "models/qwen/forward.hpp"
#include "models/qwen/model35.hpp"
#include "qwen35_fixture.hpp"
#include "qwen_dflash2_fixture.hpp"

namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

std::vector<int64_t> prompt(int rows, int salt) {
  std::vector<int64_t> out(rows);
  for (int i = 0; i < rows; ++i) out[i] = 2 + (37 * i + salt * 101) % 509;
  return out;
}

struct ReplaySetting {
  const char* value = std::getenv("DGPP_QWEN_GDN_REPLAY");
  bool present = value != nullptr;
  std::string old = value ? value : "";
  ~ReplaySetting() {
    if (present) setenv("DGPP_QWEN_GDN_REPLAY", old.c_str(), 1);
    else unsetenv("DGPP_QWEN_GDN_REPLAY");
  }
};

template <class Model>
auto draft_plane(Model& model, int layer) {
  if constexpr (std::is_same_v<Model, dgpp::MinimaxModel>) {
    const auto v = model.pool().draft_view(layer);
    struct Plane {
      uint16_t* k_cache;
      uint16_t* v_cache;
    };
    return Plane{v.k, v.v};
  } else if constexpr (std::is_same_v<Model, dgpp::Inkling2Model>) {
    const auto& cfg = model.config();
    return model.pool().view((cfg.windowed_kv ? cfg.num_full_visits() : cfg.num_visits()) + layer);
  } else if constexpr (requires { model.pool().draft_view(layer); })
    return model.pool().draft_view(layer);
  else
    return model.pool().view(1 + layer);  // the tiny Qwen35 target has one full layer
}

template <class Model>
std::vector<uint16_t> context(Model& model, int req) {
  DGPP_CUDA_OK(cudaStreamSynchronize(model.stream()));
  const int rows = static_cast<int>(model.session_position(req));
  constexpr int width =
      std::is_same_v<Model, dgpp::MinimaxModel> || std::is_same_v<Model, dgpp::Inkling2Model> ? 4 * 128 : 2 * 128;
  const auto* table = model.pool().request_table_row(req);
  const int block = model.kv_block_tokens();
  std::vector<uint16_t> out;
  for (int layer = 0; layer < 2; ++layer) {
    const auto plane = draft_plane(model, layer);
    for (const uint16_t* data : {plane.k_cache, plane.v_cache}) {
      const size_t start = out.size();
      out.resize(start + rows * width);
      for (int r = 0; r < rows; ++r) {
        const size_t physical = static_cast<size_t>(table[r / block]) * block + r % block;
        DGPP_CUDA_OK(cudaMemcpy(out.data() + start + r * width, data + physical * width,
                                width * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      }
    }
  }
  return out;
}

template <class Model, class Factory>
void check_prefix(Factory make) {
  auto model = make(nullptr, 0, 1);
  dgpp::PrefixArena<Model> arena(model.get(), 1);
  for (int round = 0; round < 3; ++round) {
    // A neighboring live request owns physical block zero. The snapshot
    // includes both a shared full block and an independently copied tail.
    model->session_prefill(0, prompt(40, 1 + round));
    model->session_prefill(1, prompt(model->kv_block_tokens() + 16, 4 + round));
    const auto peer = context(*model, 0), original = context(*model, 1);
    arena.snapshot(1, 0, model->kv_block_tokens() + 16);
    require(context(*model, 0) == peer, "snapshot overwrote a neighboring request's draft context");
    require(context(*model, 1) == original, "snapshot overwrote the source draft context");
    model->session_close(1);
    arena.attach(1, 0);
    require(context(*model, 1) == original, "attached draft context differs from the cold prefix");
    require(context(*model, 0) == peer, "attach overwrote a neighboring request's draft context");
    // A subsequent eager redraft also exercises the restored table.
    std::vector<int32_t> drafts;
    require(model->dflash2_draft(1, 7, &drafts) && drafts.size() == 7, "attached prefix cannot draft");
    model->session_close(0);
    model->session_close(1);
    arena.release(0);
    require(model->kv_blocks_in_use() == 0, "snapshot or attach leaked draft blocks");
  }
}

template <class Model, class Factory>
auto check_graph(Factory make, uint16_t port, bool sampled = false, bool screened = false,
                 std::vector<std::vector<uint8_t>>* states = nullptr, int slots = 2, bool per_request = false,
                 bool sampling_picker = false, bool mixed = false, int lookup = 0, bool reuse_graphs = false) {
  constexpr int world = 2;
  std::vector<std::unique_ptr<dgpp::net::CollectiveBus>> buses;
  for (int rank = 0; rank < world; ++rank) {
    dgpp::net::BusOptions o;
    o.world_size = world;
    o.my_rank = rank;
    o.rendezvous_port = port;
    o.rendezvous_host = rank ? "127.0.0.1" : "";
    o.rendezvous_timeout_ms = 20000;
    o.lat_slots = o.bulk_slots = 8;
    o.lat_slot_bytes = o.bulk_slot_bytes = 262144;
    o.qp_depth = 1024;
    o.completion_timeout_ms = 10000;
    o.consumer_deadline_s = 60;
    o.launch_consumers = false;
    buses.push_back(std::make_unique<dgpp::net::CollectiveBus>(o));
  }
  std::vector<std::string> errors(world);
  std::vector<std::thread> workers;
  for (int rank = 0; rank < world; ++rank)
    workers.emplace_back([&, rank] { (void)buses[rank]->start(&errors[rank]); });
  for (auto& worker : workers) worker.join();
  for (const auto& error : errors) require(error.empty(), "start bus: " + error);
  workers.clear();
  std::barrier ready(world);
  std::vector<std::vector<std::vector<int32_t>>> transcripts(world);
  std::vector<int> mixed_steps(world, 0);  // the passes that also prefilled (the per-request run)
  std::vector<uint64_t> lookup_fed(world, 0);  // the passes the lookup fed (the lookup run)
  for (int rank = 0; rank < world; ++rank) workers.emplace_back([&, rank] {
    uint16_t *scratch = nullptr, *prefix = nullptr, *gather = nullptr;
    bool arrived = false;
    try {
      dgpp::BusBoundaryReducer reducer(*buses[rank]);
      auto model = make(&reducer, rank, world);
      dgpp::PrefixArena<Model> snapshots(model.get(), states ? 1 : 0);
      if constexpr (requires { model->draft_head_blocks(); })
        if (screened) require(model->draft_head_blocks() == 1, "drafter did not initialize its requested head screen");
      DGPP_CUDA_OK(cudaHostAlloc(&scratch, sizeof(uint16_t) * dgpp::kPickScratchElems(world),
                                  cudaHostAllocDefault));
      // The sampling picker (as dgpp-serve builds every engine), with greedy
      // requests when `sampled` is off.
      if (sampled || sampling_picker) {
        DGPP_CUDA_OK(cudaHostAlloc(&prefix, 2 * dgpp::fabric_sampling_prefix_scratch_elems(world),
                                    cudaHostAllocDefault));
        DGPP_CUDA_OK(cudaHostAlloc(&gather, 2 * dgpp::sampling_gather_scratch_elems(512),
                                    cudaHostAllocDefault));
      }
      {
        dgpp::GraphEngineAdapter<Model> engine(model.get(), buses[rank].get(), rank, world,
                                               scratch, 512, 60000, 2, prefix, gather);
        require(model->dflash2_proposals_armed() == (sampled || sampling_picker),
                "engine did not arm sampled draft proposals");
        // A block drafter's schedule may verify no draft at all: the
        // pending token alone, then the next block.
        engine.configure_verify_schedule(true, 8.f, 0.045f, 0, 28.f, false, 3);
        // By request: each request of a batched pass verifies the depth the
        // hook gives it (the hook turns once a request, so a pass of four
        // holds 0, 1, 4 and 7 drafts), where the one-depth batch takes the
        // deepest of them.
        if (per_request) engine.configure_schedule_per_request(true, reuse_graphs);
        // `lookup` 2: the lookup wherever the pending token has occurred
        // before. A request decoding alone takes it, sampled or greedy.
        // `lookup` 1: the same run without it, for the tokens to compare.
        if (lookup == 2) engine.set_lookup_drafts(true, 1, 1, 0, /*block_reach=*/0);
        int tick = 0;
        engine.set_verify_depth_hook([&](int, int, const float*, int) {
          const int depths[] = {0, 1, 4, 7};
          return depths[tick++ % 4];
        });
        arrived = true;
        ready.arrive_and_wait();
        engine.warm_captures(prompt(4, 0));
        transcripts[rank].resize(slots);
        std::vector<int> live;
        for (int req = 0; req < slots; ++req) live.push_back(req);
        for (int req : live) {
          dgpp::sample::Params params;
          // `mixed`: the even requests sample and the odd ones are greedy.
          params.temperature = sampled && (!mixed || req % 2 == 0) ? .8f : 0.f;
          params.top_k = 16;
          engine.configure_sampling(req, params, 1234 + req);
          transcripts[rank][req].push_back(engine.prefill(req, prompt(48 + req * 4, req)));
        }
        for (int step = 0; step < 8; ++step) {
          for (int req : live) engine.reserve(req, model->session_position(req) + 8);
          const auto generated = engine.step_batch(live);
          engine.drain();
          for (size_t i = 0; i < live.size(); ++i) {
            const int req = live[i];
            auto& out = transcripts[rank][req];
            require(!generated[i].empty(), "graph made no progress");
            out.insert(out.end(), generated[i].begin(), generated[i].end());
            if (screened) {
              const int k = model->block_candidates();
              const int32_t* ids = model->block_candidates_host(req);
              for (int d = 0; d < 7; ++d) {
                std::set<int> blocks;
                for (int c = 0; c < k; ++c) {
                  require(ids[d * k + c] >= 0 && ids[d * k + c] < 512, "invalid screened candidate");
                  blocks.insert(ids[d * k + c] / 128);
                }
                require(blocks.size() <= world, "drafter bypassed its one-block-per-rank head screen");
              }
            }
            std::vector<int32_t> eager;
            require(model->dflash2_draft(req, out.back(), &eager), "eager draft after replay failed");
            require(sampled || std::equal(eager.begin(), eager.end(), model->block_drafts_host(req)),
                    "recorded draft differs from eager draft after restoring the reducer");
          }
          if (states && rank == 0 &&
              model->session_position(live.back()) % model->session_snapshot_align() == 0) {
            // Snapshot after speculative commits: replay must materialize
            // exactly the accepted recurrent state, including after a
            // batched-to-scalar transition and changing verify depths.
            const int req = live.back();
            snapshots.snapshot(req, 0, model->session_position(req));
            DGPP_CUDA_OK(cudaStreamSynchronize(model->stream()));
            states->emplace_back(snapshots.bytes());
            DGPP_CUDA_OK(cudaMemcpy(states->back().data(), snapshots.slot_data(0), snapshots.bytes(),
                                    cudaMemcpyDeviceToHost));
            snapshots.release(0);
          }
          if (step >= 3 && live.size() > 1) {
            engine.close(live.front());
            // Scalar replay after fixed-batch replays. A copy, not erase():
            // GCC 13's -Warray-bounds misreads the erase's move once the
            // TU's inlining changes (a one-element vector's end pointer).
            live = std::vector<int>(live.begin() + 1, live.end());
          }
        }
        if (per_request) {
          // A step that also prefills takes one depth for the batch and
          // replays the mixed graph of that depth: a closed slot reads a new
          // prompt beside the request still decoding.
          const int64_t unit = engine.prefill_chunk_alignment();
          if (unit > 0 && engine.supports_mixed_prefill() && !live.empty()) {
            const int reader = 0;
            const std::vector<int64_t> late = prompt(40, 5);
            engine.begin_prefill(reader, late, static_cast<int64_t>(late.size()) + 64, unit, {});
            if (engine.can_mix_prefill(reader, live)) {
              for (int chunk = 0; chunk < 64; ++chunk) {
                for (int req : live) engine.reserve(req, model->session_position(req) + 8);
                const auto mixed_step = engine.advance_prefill_and_step(reader, unit, live);
                require(mixed_step.decoded.size() == live.size() && !mixed_step.decoded[0].empty(),
                        "a decoder made no progress beside the prefill");
                for (size_t i = 0; i < live.size(); ++i)
                  transcripts[rank][live[i]].insert(transcripts[rank][live[i]].end(), mixed_step.decoded[i].begin(),
                                                    mixed_step.decoded[i].end());
                ++mixed_steps[rank];
                if (mixed_step.prefill.first_token >= 0) break;
              }
              engine.drain();
            }
            engine.close(reader);  // the slot it opened, or the prefill it could not mix
          }
          // The warm-up holds every graph these passes replayed, and none of
          // them was a family's graph of one reduced depth.
          require(engine.late_graph_captures() == 0, "a graph was recorded after the warm-up under the per-request depths");
          require(engine.reduced_batch_replays() == 0,
                  "a batch replayed a graph of one reduced depth under the per-request depths");
        }
        if (lookup != 0) {
          // Alone from here: enough passes for the lookup to feed some.
          for (int step = 0; step < 24 && !live.empty(); ++step) {
            const int req = live.back();
            engine.reserve(req, model->session_position(req) + 8);
            const auto generated = engine.step_batch(std::vector<int>{req});
            engine.drain();
            require(!generated[0].empty(), "graph made no progress under the lookup");
            transcripts[rank][req].insert(transcripts[rank][req].end(), generated[0].begin(), generated[0].end());
          }
          lookup_fed[rank] = engine.lookup_block_fed();
        }
        for (int req : live) engine.close(req);
      }
    } catch (const std::exception& e) {
      errors[rank] = e.what();
      if (!arrived) ready.arrive_and_wait();
    }
    if (scratch) cudaFreeHost(scratch);
    if (prefix) cudaFreeHost(prefix);
    if (gather) cudaFreeHost(gather);
  });
  for (auto& worker : workers) worker.join();
  for (auto& bus : buses) bus->stop();
  for (const auto& error : errors) require(error.empty(), error);
  require(transcripts[0] == transcripts[1], "ranks produced different transcripts");
  if (per_request)
    std::printf("per-request run: %d passes also prefilled on rank 0, %d on rank 1\n", mixed_steps[0], mixed_steps[1]);
  if (lookup == 2) {
    std::printf("lookup run: %llu passes fed on rank 0, %llu on rank 1\n", static_cast<unsigned long long>(lookup_fed[0]),
                static_cast<unsigned long long>(lookup_fed[1]));
    require(lookup_fed[0] > 0 && lookup_fed[0] == lookup_fed[1], "the lookup must feed the same passes on every rank");
  }
  return transcripts[0];
}

// One request at a time through the recorded passes, with and without the
// draft: the committed tokens must be the same, whatever depth a pass
// verified. Two requests share the slot one after the other, the second with
// a shorter prompt, so the second decodes over positions the first left
// behind. A verify row is the plain step at its position bit for bit, or a
// draft would change what the model writes.
// `lookup`: the drafted run also takes a lookup proposal wherever the pending
// token has occurred before (a reach of 0 and matches of one token, so it
// feeds as many passes as the text allows, most of them wrong): the target
// still decides every token, so the transcript is the plain one.
template <class Model, class DraftFactory, class PlainFactory>
void check_graph_matches_plain(DraftFactory make_draft, PlainFactory make_plain, uint16_t port, bool lookup = false,
                               int first_length = 61) {
  constexpr int world = 2, tokens = 40;
  uint64_t lookup_fed = 0, lookup_accepted = 0;
  const auto run = [&](auto make, bool draft) {
    std::vector<std::unique_ptr<dgpp::net::CollectiveBus>> buses;
    for (int rank = 0; rank < world; ++rank) {
      dgpp::net::BusOptions o;
      o.world_size = world;
      o.my_rank = rank;
      o.rendezvous_port = port;
      o.rendezvous_host = rank ? "127.0.0.1" : "";
      o.rendezvous_timeout_ms = 20000;
      o.lat_slots = o.bulk_slots = 8;
      o.lat_slot_bytes = o.bulk_slot_bytes = 262144;
      o.qp_depth = 1024;
      o.completion_timeout_ms = 10000;
      o.consumer_deadline_s = 60;
      o.launch_consumers = false;
      buses.push_back(std::make_unique<dgpp::net::CollectiveBus>(o));
    }
    std::vector<std::string> errors(world);
    std::vector<std::thread> workers;
    for (int rank = 0; rank < world; ++rank)
      workers.emplace_back([&, rank] { (void)buses[rank]->start(&errors[rank]); });
    for (auto& worker : workers) worker.join();
    for (const auto& error : errors) require(error.empty(), "start bus: " + error);
    workers.clear();
    std::barrier ready(world);
    std::vector<std::vector<std::vector<int32_t>>> transcripts(world);
    for (int rank = 0; rank < world; ++rank) workers.emplace_back([&, rank] {
      uint16_t* scratch = nullptr;
      bool arrived = false;
      try {
        dgpp::BusBoundaryReducer reducer(*buses[rank]);
        auto model = make(&reducer, rank, world);
        DGPP_CUDA_OK(cudaHostAlloc(&scratch, sizeof(uint16_t) * dgpp::kPickScratchElems(world), cudaHostAllocDefault));
        {
          dgpp::GraphEngineAdapter<Model> engine(model.get(), buses[rank].get(), rank, world, scratch, 512, 60000, 2,
                                                 nullptr, nullptr);
          int tick = 0;
          if (draft) {
            engine.configure_verify_schedule(true, 8.f, 0.045f, 0, 28.f, false, 6);
            engine.set_verify_depth_hook([&](int, int, const float*, int) {
              const int depths[] = {7, 4, 0, 1, 5, 2, 6, 3};
              return depths[tick++ % 8];
            });
            if (lookup) engine.set_lookup_drafts(true, 1, 1, 0, /*block_reach=*/0);
          }
          arrived = true;
          ready.arrive_and_wait();
          engine.warm_captures(prompt(4, 0));
          for (const int length : {first_length, 37, 44}) {
            std::vector<int32_t> out{engine.prefill(0, prompt(length, 3 + length))};
            while (static_cast<int>(out.size()) < tokens) {
              engine.reserve(0, model->session_position(0) + 8);
              const auto generated = engine.step_batch(std::vector<int>{0});
              engine.drain();
              require(!generated[0].empty(), "graph made no progress");
              out.insert(out.end(), generated[0].begin(), generated[0].end());
            }
            engine.close(0);
            out.resize(tokens);
            transcripts[rank].push_back(std::move(out));
          }
          if (rank == 0) {
            lookup_fed = engine.lookup_block_fed();
            lookup_accepted = engine.lookup_block_accepted();
          }
        }
      } catch (const std::exception& e) {
        errors[rank] = e.what();
        if (!arrived) ready.arrive_and_wait();
      }
      if (scratch) cudaFreeHost(scratch);
    });
    for (auto& worker : workers) worker.join();
    for (auto& bus : buses) bus->stop();
    for (const auto& error : errors) require(error.empty(), error);
    require(transcripts[0] == transcripts[1], "ranks produced different transcripts");
    return transcripts[0];
  };
  const auto plain = run(make_plain, false);
  const auto drafted = run(make_draft, true);
  if (lookup) {
    std::printf("lookup run: %llu passes fed, %llu proposals accepted\n", static_cast<unsigned long long>(lookup_fed),
                static_cast<unsigned long long>(lookup_accepted));
    require(lookup_fed > 0, "the lookup fed no pass: the run does not test it");
  }
  for (size_t r = 0; r < plain.size(); ++r) {
    size_t agree = 0;
    while (agree < plain[r].size() && plain[r][agree] == drafted[r][agree]) ++agree;
    require(agree == plain[r].size(), "request " + std::to_string(r) + ": the draft model changed the committed tokens after " +
                                          std::to_string(agree) + " of " + std::to_string(plain[r].size()));
  }
}

auto minimax_factory(bool draft = true, int slots = 2, bool native = false) {
  const std::string dir = "minimax_dspark_target_fixture";
  const auto cfg = dgpp::MinimaxConfig::from_json_file(dir + "/config.json");
  return [=](dgpp::BoundaryReducer* reducer, int rank, int world) {
    return std::make_unique<dgpp::MinimaxModel>(cfg, dir, 256, 1024,
                                                dgpp::LoaderResidency::Resident, reducer, rank,
                                                world, slots, draft, slots * 8,
                                                dgpp::LatentFormat::kBf16, false, native);
  };
}
// The prompts draw over all 512 ids in the tiny Inkling 2 release.
enum class InklingDraft { None, Bundled, WindowedBundled, WindowedExternal };
auto inkling_factory(int slots = 2, bool native = false, InklingDraft draft = InklingDraft::Bundled) {
  const std::string dir = "inkling2_dflash2_fixture";
  auto cfg = ink2fx::with_test_loop(ink2fx::draft_config(/*full_vocabulary=*/true));
  cfg.windowed_kv = draft == InklingDraft::WindowedBundled || draft == InklingDraft::WindowedExternal;
  const bool bundled = draft == InklingDraft::Bundled || draft == InklingDraft::WindowedBundled;
  ink2fx::write_draft_fixture(dir, /*full_vocabulary=*/true);
  if (draft == InklingDraft::WindowedExternal) {
    const std::string external = "inkling2_external_draft_fixture";
    ink2fx::write_dflash2_fixture(external);
    dgpp::inkling2_use_dflash2(cfg, external, /*weights_fp8=*/true);
    cfg.window_pin_sets = 2;
  }
  return [=](dgpp::BoundaryReducer* reducer, int rank, int world) {
    return std::make_unique<dgpp::Inkling2Model>(cfg, dir, 128, 1024, dgpp::Inkling2Residency::Resident, reducer,
                                                 rank, world, slots, /*mtp=*/bundled, slots * 8,
                                                 dgpp::LatentFormat::kBf16, false, native);
  };
}
auto flash_factory() {
  const std::string dir = "qwen_dflash2_target_fixture", draft = "qwen_dflash2_draft_fixture";
  const auto cfg = qwenfx::tiny_config();
  qwenfx::write_fixture_for(cfg, dir);
  qwenfx::write_dflash2_fixture(draft);
  return [=](dgpp::BoundaryReducer* reducer, int rank, int world) {
    return std::make_unique<dgpp::QwenModel>(cfg, dir, 128, 1024, dgpp::QwenResidency::Resident,
        reducer, rank, world, 2, false, 16, false, false, dgpp::LatentFormat::kBf16, draft);
  };
}

auto qwen35_factory() {
  const std::string dir = "qwen35_dflash2_target_fixture", draft = "qwen_dflash2_draft_fixture";
  const auto cfg = qwen35fx::tiny_config();
  qwen35fx::write_fixture(dir);
  qwenfx::write_dflash2_fixture(draft);
  return [=](dgpp::BoundaryReducer* reducer, int rank, int world) {
    return std::make_unique<dgpp::Qwen35Model>(cfg, dir, 128, 1024, dgpp::LoaderResidency::Resident,
        reducer, rank, world, 2, 16, false, draft);
  };
}
}  // namespace

// The NVMe cold tier's round trip (issue #26) over a drafter world: the
// snapshot's blocks carry the drafter's K/V context on the shared table, so
// the planes the tier lists must include the draft's — a restored entry
// that attached with stale draft context would still verify exactly and
// collapse the acceptance with no diagnostic.
template <class Model, class Factory>
void check_prefix_tier(Factory make, const char* tag) {
  auto model = make(nullptr, 0, 1);
  const int prefix_tokens = static_cast<int>(model->kv_block_tokens()) + 16;
  dgpp::PrefixArena<Model> arena(model.get(), 2);
  model->session_prefill(0, prompt(40, 1));
  model->session_prefill(1, prompt(prefix_tokens, 4));
  const auto peer = context(*model, 0), original = context(*model, 1);
  arena.snapshot(1, 0, prefix_tokens);
  std::vector<float> cold;
  if constexpr (std::is_same_v<Model, dgpp::Inkling2Model>) {
    if (model->config().windowed_kv) cold = model->session_step(1, 29).logits;
  }
  model->session_close(1);
  if (!cold.empty()) {
    // Overwrite the source ring so the tier needs the snapshot's local
    // history even when restoring into the same request slot.
    model->session_prefill(1, prompt(prefix_tokens, 9));
    model->session_close(1);
  }
  const int64_t blocks_before = model->kv_blocks_in_use();
  const std::string slab_dir =
      (std::filesystem::temp_directory_path() / ("dgpp_dflash2_tier_" + std::string(tag))).string();
  std::filesystem::create_directories(slab_dir);
  dgpp::sched::SchedulerEngine::DiskEnable en;
  en.slab_path = slab_dir + "/rank0.slab";
  en.capacity_bytes = size_t{64} << 20;
  en.chunk_bytes = size_t{1} << 20;
  size_t cache_block_bytes = 0;
  for (const auto& plane : model->pool().planes()) cache_block_bytes += plane.block_bytes;
  while (en.chunk_bytes < cache_block_bytes) en.chunk_bytes *= 2;
  en.rank = 0;
  en.allow_buffered = true;  // a tmpfs temp directory refuses direct I/O
  auto tier = std::make_unique<dgpp::NvmeTier<Model>>(model.get(), &arena, en);
  const std::vector<dgpp::CachePlane> planes = model->cache_planes();
  require(tier->block_bytes() == dgpp::cache_block_bytes(planes), "tier: the record is the planes' bytes");
  const auto draft0 = draft_plane(*model, 0);
  bool draft_listed = false;
  for (const dgpp::CachePlane& pl : planes)
    draft_listed = draft_listed || pl.base == reinterpret_cast<const uint8_t*>(draft0.k_cache);
  require(draft_listed, "tier: the planes omit the drafter's K/V context");
  const auto wait = [&](uint64_t op) {
    for (int i = 0; i < 2000; ++i) {
      tier->pump();
      for (const auto& c : tier->poll())
        if (c.op == op) return c.ok;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    throw std::runtime_error("tier: op " + std::to_string(op) + " never completed");
  };
  // One full block and a partial copy, at this family's physical block size.
  const dgpp::sched::SchedulerEngine::DiskBlocks ids = tier->entry_blocks(0);
  require(ids.identities.size() == 1 && ids.partial_identity != 0, "tier: the entry is one full block and a partial");
  dgpp::sched::SchedulerEngine::DiskSpill spill;
  spill.op = 1;
  spill.slot = 0;
  spill.blob_page = 0;
  spill.pages = {tier->blob_pages()};
  spill.partial_page = tier->blob_pages() + 1;
  spill.ids = prompt(prefix_tokens, 4);
  spill.ids_page = tier->blob_pages() + 2;
  spill.ids_pages = 1;
  tier->spill_begin(spill);
  require(wait(1), "tier: the spill completed");
  dgpp::sched::SchedulerEngine::DiskRestore rs;
  rs.op = 2;
  rs.slot = 1;
  rs.position = prefix_tokens;
  rs.mtp_position = arena.meta(0).mtp_position;
  rs.blob_page = 0;
  rs.pages = {tier->blob_pages()};
  rs.partial_page = tier->blob_pages() + 1;
  (void)tier->restore_begin(rs);
  require(wait(2), "tier: the restore completed");
  require(model->kv_blocks_in_use() == blocks_before + 2, "tier: the restore took two fresh blocks");
  // Attached from the restored slot: the draft context is the cold prefix's.
  arena.attach(1, 1);
  require(context(*model, 1) == original, "tier: the restored draft context differs from the cold prefix");
  require(context(*model, 0) == peer, "tier: the restore overwrote a neighboring request's draft context");
  std::vector<int32_t> drafts;
  require(model->dflash2_draft(1, 7, &drafts) && drafts.size() == 7, "tier: the restored prefix cannot draft");
  if constexpr (std::is_same_v<Model, dgpp::Inkling2Model>) {
    if (model->config().windowed_kv)
      require(!cold.empty() && model->session_step(1, 29).logits == cold, "tier: restored window changed the logits");
  }
  model->session_close(0);
  model->session_close(1);
  arena.release(0);
  arena.release(1);
  tier.reset();
  require(model->kv_blocks_in_use() == 0, "tier: the round trip leaked blocks");
  std::filesystem::remove_all(slab_dir);
}

DGPP_TEST(minimax_dspark_prefix_snapshot) {
  check_prefix<dgpp::MinimaxModel>(minimax_factory());
}
DGPP_TEST(minimax_dspark_prefix_tier) {
  check_prefix_tier<dgpp::MinimaxModel>(minimax_factory(), "minimax");
}
DGPP_TEST(minimax_dspark_graph_reducer_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(), 29978);
}
DGPP_TEST(minimax_dspark_sampled_graph_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(), 29978, true);
}
DGPP_TEST(minimax_dspark_four_slot_graph_tp) {
  // Capture and replay 32/24/16/8-row verification batches. The published
  // FC shape previously introduced cuBLAS memset nodes at 24 rows.
  check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4);
}
DGPP_TEST(minimax_dspark_four_slot_graph_by_request_tp) {
  // The same four requests with one verify depth a pass and with a depth a
  // request: a request commits the same tokens either way, whatever its
  // neighbours verify. The live set shrinks from the front, so the ragged
  // passes also run beside a closed slot.
  const auto one_depth = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4);
  const auto by_request =
      check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4, /*per_request=*/true);
  // The depth hook repeats one total across successive four-slot replays.
  // Reusing its bus cells must also survive the switch to fewer slots,
  // scalar decoding and the final prefill alongside a decoder.
  const auto reused = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4,
                                                     true, false, false, 0, /*reuse_graphs=*/true);
  require(by_request == reused, "reusing the scheduled graphs changed the transcript");
  require(one_depth.size() == by_request.size(), "the two runs decoded different request counts");
  for (size_t req = 0; req < one_depth.size(); ++req) {
    const size_t n = std::min(one_depth[req].size(), by_request[req].size());
    require(n >= 5, "a request committed too few tokens to compare");
    require(std::equal(one_depth[req].begin(), one_depth[req].begin() + static_cast<std::ptrdiff_t>(n),
                       by_request[req].begin()),
            "a request's tokens differ between one depth a pass and a depth a request");
  }
}
DGPP_TEST(minimax_dspark_four_slot_graph_by_request_sampling_picker_tp) {
  // The engine as dgpp-serve builds it, with the sampling picker: greedy
  // requests still take a depth each, on the greedy verdict, and commit the
  // tokens of the one-depth run on the greedy picker.
  const auto one_depth = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4);
  const auto by_request = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4,
                                                          /*per_request=*/true, /*sampling_picker=*/true);
  require(one_depth.size() == by_request.size(), "the two runs decoded different request counts");
  for (size_t req = 0; req < one_depth.size(); ++req) {
    const size_t n = std::min(one_depth[req].size(), by_request[req].size());
    require(n >= 5, "a request committed too few tokens to compare");
    require(std::equal(one_depth[req].begin(), one_depth[req].begin() + static_cast<std::ptrdiff_t>(n),
                       by_request[req].begin()),
            "a greedy request's tokens differ on the sampling picker with a depth a request");
  }
}
// Sampled requests verify their whole block in both forms, so they draw the
// same numbers and commit the same tokens whether the batch is packed at one
// depth or by request. In the mixed run the greedy requests beside them take
// the hook's depths, which a one-depth batch cannot (a sampled request holds
// it at the whole block), and still commit the one-depth run's tokens.
DGPP_TEST(minimax_dspark_four_slot_sampled_graph_by_request_tp) {
  const auto same_prefix = [](const auto& a, const auto& b, const char* what) {
    require(a.size() == b.size(), "the two runs decoded different request counts");
    for (size_t req = 0; req < a.size(); ++req) {
      const size_t n = std::min(a[req].size(), b[req].size());
      require(n >= 5, "a request committed too few tokens to compare");
      require(std::equal(a[req].begin(), a[req].begin() + static_cast<std::ptrdiff_t>(n), b[req].begin()), what);
    }
  };
  const auto one_depth = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, true, false, nullptr, 4);
  const auto by_request =
      check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, true, false, nullptr, 4, /*per_request=*/true);
  same_prefix(one_depth, by_request, "a sampled request's tokens differ between one depth a pass and a depth a request");
  const auto mixed_one = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, true, false, nullptr, 4,
                                                         false, false, /*mixed=*/true);
  const auto mixed_rows = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, true, false, nullptr, 4,
                                                          /*per_request=*/true, false, /*mixed=*/true);
  same_prefix(mixed_one, mixed_rows, "a request's tokens differ in a batch of sampled and greedy requests");
}
DGPP_TEST(minimax_dspark_four_slot_sampled_graph_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, true, false, nullptr, 4);
}
// The lookup on the engine as dgpp-serve builds it: greedy requests commit
// the tokens they commit without it, and sampled requests take its proposals
// as point masses and run to the end with the ranks in step.
DGPP_TEST(minimax_dspark_lookup_beyond_the_draft_tp) {
  const auto plain = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4,
                                                     /*per_request=*/true, /*sampling_picker=*/true, false,
                                                     /*lookup=*/1);
  const auto looked = check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, false, false, nullptr, 4,
                                                      /*per_request=*/true, /*sampling_picker=*/true, false,
                                                      /*lookup=*/2);
  for (size_t req = 0; req < plain.size(); ++req) {
    const size_t n = std::min(plain[req].size(), looked[req].size());
    require(n >= 5 && std::equal(plain[req].begin(), plain[req].begin() + static_cast<std::ptrdiff_t>(n), looked[req].begin()),
            "a greedy request's tokens differ under the lookup");
  }
  (void)check_graph<dgpp::MinimaxModel>(minimax_factory(true, 4), 29978, true, false, nullptr, 4, /*per_request=*/true,
                                        false, false, /*lookup=*/2);
}
DGPP_TEST(minimax_dspark_eight_slot_graph_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(true, 8), 29978, false, false, nullptr, 8);
}
DGPP_TEST(minimax_dspark_eight_slot_sampled_graph_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(true, 8), 29978, true, false, nullptr, 8);
}
DGPP_TEST(minimax_dspark_native_eight_slot_graph_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(true, 8, true), 29978, false, false, nullptr, 8);
}
DGPP_TEST(minimax_dspark_native_eight_slot_sampled_graph_tp) {
  check_graph<dgpp::MinimaxModel>(minimax_factory(true, 8, true), 29978, true, false, nullptr, 8);
}
DGPP_TEST(minimax_dspark_eight_slot_verify_logits) {
  auto model = minimax_factory(true, 8)(nullptr, 0, 1);
  model->graph_prepare();
  const int vocab = model->config().vocab_size;
  std::vector<dgpp::MinimaxModel::Outputs> expected;
  std::vector<std::vector<int64_t>> feeds;
  std::vector<int> requests;
  for (int req = 0; req < 8; ++req) {
    feeds.push_back(prompt(8, req + 37));
    model->session_prefill(0, prompt(48 + req * 4, req));
    expected.push_back(model->session_verify(0, feeds.back()));
    model->session_close(0);
    requests.push_back(req);
  }
  for (int req : requests) model->session_prefill(req, prompt(48 + req * 4, req));
  const auto together = model->session_verify_batch(requests, feeds);
  require(together.size() == 8, "eight-slot verification lost requests");
  for (int req : requests) {
    require(together[req].final_hidden_bits == expected[req].final_hidden_bits,
            "64-row verification changed an isolated request's hidden state");
    require(expected[req].logits.size() == size_t(8) * vocab &&
                together[req].logits == expected[req].logits,
            "64-row verification changed an isolated request's logits");
    model->session_close(req);
  }
  require(model->kv_blocks_in_use() == 0, "eight-slot verification leaked KV blocks");
}
DGPP_TEST(minimax_dspark_features_independent_of_row_count) {
  auto model = minimax_factory(true, 8)(nullptr, 0, 1);
  const auto ids = prompt(129, 19);
  const int h = model->config().hidden_size;
  auto features = [&](int rows) {
    DGPP_CUDA_OK(cudaStreamSynchronize(model->stream()));
    std::vector<float> out(rows * h);
    DGPP_CUDA_OK(cudaMemcpy(out.data(), model->dspark_drafter().acc(), out.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
    return out;
  };
  model->session_prefill(0, ids);
  const auto reference = features(ids.size());
  model->session_close(0);
  for (int rows : {1, 8, 16, 24, 32, 40, 48, 56, 64}) {
    model->session_prefill(0, {ids.front()});
    const auto first = features(1);
    require(std::equal(first.begin(), first.end(), reference.begin()),
            "DSpark first-row features differ from full prefill");
    for (size_t at = 1; at < ids.size();) {
      const int n = std::min<size_t>(rows, ids.size() - at);
      const std::vector<int64_t> next{ids.begin() + at, ids.begin() + at + n};
      if (rows <= 8)
        model->session_verify(0, next);
      else
        model->session_prefill_resume(0, next, {});
      const auto got = features(n);
      require(std::equal(got.begin(), got.end(), reference.begin() + at * h),
              "DSpark features depend on row count " + std::to_string(rows));
      if (rows <= 8) model->session_rollback(0, n, n);
      at += n;
    }
    model->session_close(0);
  }
  for (int slots = 2; slots <= 8; ++slots) {
    std::vector<int> reqs;
    std::vector<std::vector<int64_t>> feeds;
    for (int req = 0; req < slots; ++req) {
      model->session_prefill(req, {ids.front()});
      reqs.push_back(req);
      feeds.emplace_back(ids.begin() + 1, ids.begin() + 9);
    }
    model->session_verify_batch(reqs, feeds);
    const auto got = features(slots * 8);
    for (int req : reqs) {
      require(std::equal(got.begin() + req * 8 * h, got.begin() + (req + 1) * 8 * h,
                         reference.begin() + h),
              "DSpark batched features differ from full prefill");
      model->session_close(req);
    }
  }
}
DGPP_TEST(minimax_dspark_preserves_target_and_all_accept_lengths) {
  auto plain = minimax_factory(false)(nullptr, 0, 1);
  auto draft = minimax_factory()(nullptr, 0, 1);
  for (int accepted = 1; accepted <= 8; ++accepted) {
    const auto a = plain->session_prefill(0, prompt(129, accepted));
    const auto b = draft->session_prefill(0, prompt(129, accepted));
    require(a.logits == b.logits, "feature taps change target prefill logits");
    std::vector<int32_t> proposals;
    require(draft->dflash2_draft(0, 7, &proposals) && proposals.size() == 7,
            "native block proposal");
    const auto feeds = prompt(8, accepted + 10);
    require(plain->session_verify(0, feeds).logits == draft->session_verify(0, feeds).logits,
            "draft changes target verify logits");
    plain->session_rollback(0, accepted, 8);
    draft->session_rollback(0, accepted, 8);
    require(plain->session_step(0, 117).logits == draft->session_step(0, 117).logits,
            "draft rollback changes continuation");
    require(draft->dflash2_draft(0, 117, &proposals), "draft after rollback");
    plain->session_close(0);
    draft->session_close(0);
  }
}
DGPP_TEST(minimax_dspark_eager_transcripts_match_plain) {
  auto transcript = [](bool draft) {
    auto m = minimax_factory(draft)(nullptr, 0, 1);
    dgpp::EagerEngineAdapter<dgpp::MinimaxModel> engine(m.get(), 2, dgpp::make_w1_pick(512));
    std::vector<int32_t> out{engine.prefill(0, prompt(63, 1))};
    while (out.size() < 24) {
      engine.reserve(0, m->session_position(0) + 8);
      const auto next = engine.step(0);
      require(!next.empty(), "eager draft makes progress");
      out.insert(out.end(), next.begin(), next.end());
    }
    engine.close(0);
    out.resize(24);
    return out;
  };
  require(transcript(true) == transcript(false), "DSpark changes the greedy transcript");
}
DGPP_TEST(minimax_dspark_ordinary_tp_skips_hybrid_confidence_broadcast) {
  // MiniMax leaves DFlash2Host::tp_world at its default (0 => full world).
  // Verify that ordinary multi-rank TP does not inject the hybrid 4+1
  // confidence broadcast collective (rows=1, hidden=slots*D*6).
  struct CountingReducer final : dgpp::BoundaryReducer {
    dgpp::BusBoundaryReducer inner;
    int conf_elems = 0;
    int conf_broadcasts = 0;
    CountingReducer(dgpp::net::CollectiveBus& bus, int ce) : inner(bus), conf_elems(ce) {}
    uint16_t* stage(int rows, int hidden) override { return inner.stage(rows, hidden); }
    void reduce(uint16_t* partial, int rows, int hidden) override {
      if (rows == 1 && hidden == conf_elems) ++conf_broadcasts;
      inner.reduce(partial, rows, hidden);
    }
  };
  constexpr int kWorld = 2;
  constexpr uint16_t kPort = 29992;
  std::vector<std::unique_ptr<dgpp::net::CollectiveBus>> buses;
  for (int r = 0; r < kWorld; ++r) {
    dgpp::net::BusOptions o;
    o.world_size = kWorld;
    o.my_rank = r;
    o.rendezvous_port = kPort;
    o.rendezvous_host = r ? "127.0.0.1" : "";
    o.rendezvous_timeout_ms = 20000;
    o.lat_slots = o.bulk_slots = 8;
    o.lat_slot_bytes = o.bulk_slot_bytes = 262144;
    o.qp_depth = 1024;
    o.completion_timeout_ms = 10000;
    o.consumer_deadline_s = 60;
    o.launch_consumers = false;
    buses.push_back(std::make_unique<dgpp::net::CollectiveBus>(o));
  }
  std::vector<std::string> errors(kWorld);
  std::vector<std::thread> workers;
  for (int r = 0; r < kWorld; ++r)
    workers.emplace_back([&, r] { (void)buses[r]->start(&errors[r]); });
  for (auto& w : workers) w.join();
  for (const auto& e : errors) require(e.empty(), "start bus: " + e);
  workers.clear();

  std::barrier ready(kWorld);
  std::vector<int> broadcasts(kWorld, -1);
  auto make = minimax_factory();
  for (int r = 0; r < kWorld; ++r) {
    workers.emplace_back([&, r] {
      try {
        CountingReducer reducer(*buses[r], /*slots=1, D=7 -> 42*/ 7 * 6);
        auto m = make(&reducer, r, kWorld);
        ready.arrive_and_wait();
        (void)m->session_prefill(0, prompt(33, 3));
        std::vector<int32_t> proposals;
        require(m->dflash2_draft(0, 7, &proposals) && proposals.size() == 7,
                "MiniMax TP world=2 DSpark draft failed");
        broadcasts[r] = reducer.conf_broadcasts;
        m->session_close(0);
      } catch (const std::exception& e) {
        errors[r] = e.what();
      }
    });
  }
  for (auto& w : workers) w.join();
  for (const auto& e : errors) require(e.empty(), e);
  for (int r = 0; r < kWorld; ++r)
    require(broadcasts[r] == 0, "ordinary TP MiniMax DSpark emitted hybrid confidence broadcast");
}

DGPP_TEST(inkling2_draft_prefix_snapshot) { check_prefix<dgpp::Inkling2Model>(inkling_factory()); }
DGPP_TEST(inkling2_draft_prefix_tier) { check_prefix_tier<dgpp::Inkling2Model>(inkling_factory(), "inkling2"); }
DGPP_TEST(inkling2_windowed_draft_tier) {
  check_prefix_tier<dgpp::Inkling2Model>(inkling_factory(2, false, InklingDraft::WindowedBundled), "inkling2-windowed");
}
DGPP_TEST(inkling2_windowed_draft_graph_matches_paged) {
  check_graph_matches_plain<dgpp::Inkling2Model>(inkling_factory(1, false, InklingDraft::WindowedBundled),
                                                 inkling_factory(1, false, InklingDraft::None), 29980, /*lookup=*/true);
}
DGPP_TEST(inkling2_windowed_external_graph_matches_paged) {
  // The first request recycles both window page pools and builds the lookup index.
  // The next two reuse that slot with short histories and different widths.
  check_graph_matches_plain<dgpp::Inkling2Model>(inkling_factory(1, true, InklingDraft::WindowedExternal),
                                                 inkling_factory(1, true, InklingDraft::None), 29980,
                                                 /*lookup=*/true, /*first_length=*/319);
}
DGPP_TEST(inkling2_draft_graph_matches_plain) {
  check_graph_matches_plain<dgpp::Inkling2Model>(inkling_factory(1),
                                                 inkling_factory(1, false, InklingDraft::None), 29980);
}
DGPP_TEST(inkling2_draft_native_graph_matches_plain) {
  check_graph_matches_plain<dgpp::Inkling2Model>(inkling_factory(1, true),
                                                 inkling_factory(1, true, InklingDraft::None), 29980);
}
DGPP_TEST(inkling2_draft_graph_with_lookup_matches_plain) {
  check_graph_matches_plain<dgpp::Inkling2Model>(inkling_factory(1),
                                                 inkling_factory(1, false, InklingDraft::None), 29980,
                                                 /*lookup=*/true);
}
DGPP_TEST(inkling2_draft_graph_reducer_tp) { check_graph<dgpp::Inkling2Model>(inkling_factory(), 29980); }
DGPP_TEST(inkling2_draft_sampled_graph_tp) { check_graph<dgpp::Inkling2Model>(inkling_factory(), 29980, true); }
DGPP_TEST(inkling2_draft_four_slot_graph_tp) {
  check_graph<dgpp::Inkling2Model>(inkling_factory(4), 29980, false, false, nullptr, 4);
}
DGPP_TEST(inkling2_draft_eight_slot_graph_tp) {
  check_graph<dgpp::Inkling2Model>(inkling_factory(8), 29980, false, false, nullptr, 8);
}
DGPP_TEST(inkling2_draft_eight_slot_sampled_graph_tp) {
  check_graph<dgpp::Inkling2Model>(inkling_factory(8), 29980, true, false, nullptr, 8);
}
DGPP_TEST(inkling2_draft_native_eight_slot_graph_tp) {
  check_graph<dgpp::Inkling2Model>(inkling_factory(8, true), 29980, false, false, nullptr, 8);
}

DGPP_TEST(dflash2_flash_next_prefix_snapshot) { check_prefix<dgpp::QwenModel>(flash_factory()); }
DGPP_TEST(dflash2_flash_next_prefix_tier) { check_prefix_tier<dgpp::QwenModel>(flash_factory(), "flash"); }
DGPP_TEST(dflash2_qwen35_prefix_snapshot) { check_prefix<dgpp::Qwen35Model>(qwen35_factory()); }
DGPP_TEST(dflash2_qwen35_prefix_tier) { check_prefix_tier<dgpp::Qwen35Model>(qwen35_factory(), "qwen35"); }
DGPP_TEST(dflash2_flash_next_graph_reducer_tp) { check_graph<dgpp::QwenModel>(flash_factory(), 29978); }
DGPP_TEST(dflash2_qwen35_graph_reducer_tp) { check_graph<dgpp::Qwen35Model>(qwen35_factory(), 29979); }
DGPP_TEST(dflash2_flash_next_sampled_graph_tp) { check_graph<dgpp::QwenModel>(flash_factory(), 29978, true); }
DGPP_TEST(dflash2_qwen35_sampled_graph_tp) { check_graph<dgpp::Qwen35Model>(qwen35_factory(), 29979, true); }

DGPP_TEST(dflash2_flash_next_head_screen) {
  struct Restore {
    dgpp::DraftHeadSettings old = dgpp::draft_head_settings();
    ~Restore() { dgpp::draft_head_configure(old); }
  } restore;
  dgpp::draft_head_configure({1});
  const auto make = flash_factory();
  const auto cfg = qwenfx::tiny_config();
  const auto plan = dgpp::QwenModel::plan_memory(cfg, 128, 1024, 0, 2,
      dgpp::QwenResidency::Resident, 2, false, 16, false, dgpp::LatentFormat::kBf16,
      "qwen_dflash2_draft_fixture");
  const auto item = std::find_if(plan.items.begin(), plan.items.end(),
      [](const auto& i) { return i.name.find("draft head screen") != std::string::npos; });
  require(item != plan.items.end() && item->device > 0, "drafter plan omits the requested head screen");
  check_graph<dgpp::QwenModel>(make, 29978, false, true);
  check_graph<dgpp::QwenModel>(make, 29978, true, true);
}

DGPP_TEST(dflash2_flash_next_replay_matches_snapshots) {
  ReplaySetting restore;
  const auto make = flash_factory();
  const auto cfg = qwenfx::tiny_config();
  const auto plan = [&] {
    return dgpp::QwenModel::plan_memory(cfg, 128, 1024, 0, 2,
        dgpp::QwenResidency::Resident, 2, false, 16, false, dgpp::LatentFormat::kBf16,
        "qwen_dflash2_draft_fixture");
  };
  const auto has_replay = [](const auto& p) {
    return std::any_of(p.items.begin(), p.items.end(),
        [](const auto& i) { return i.name.find("GDN replay rows") != std::string::npos && i.device > 0; });
  };
  std::vector<std::vector<uint8_t>> replay_states, snapshot_states;
  setenv("DGPP_QWEN_GDN_REPLAY", "off", 1);
  require(!has_replay(plan()), "disabled replay remains in the memory plan");
  const auto reference = check_graph<dgpp::QwenModel>(make, 29978, false, false, &snapshot_states);
  setenv("DGPP_QWEN_GDN_REPLAY", "on", 1);
  require(has_replay(plan()), "DFlash2 omits recurrent-state replay from its memory plan");
  const auto replay = check_graph<dgpp::QwenModel>(make, 29978, false, false, &replay_states);
  require(replay == reference, "replay changes speculative transcripts");
  require(snapshot_states.size() >= 2, "too few aligned decode snapshots exercised replay");
  require(replay_states == snapshot_states, "replay changes materialized session state");
}

DGPP_TEST(dflash2_flash_next_replay_all_accept_lengths) {
  ReplaySetting restore;
  const auto make = flash_factory();
  setenv("DGPP_QWEN_GDN_REPLAY", "off", 1);
  auto reference = make(nullptr, 0, 1);
  setenv("DGPP_QWEN_GDN_REPLAY", "on", 1);
  auto replay = make(nullptr, 0, 1);
  dgpp::PrefixArena<dgpp::QwenModel> old_cache(reference.get(), 1), new_cache(replay.get(), 1);
  for (int accepted = 1; accepted <= 8; ++accepted) {
    reference->session_prefill(0, prompt(48, accepted));
    replay->session_prefill(0, prompt(48, accepted));
    // Force every accepted prefix length, including all eight verified
    // rows; random draft fixtures otherwise mostly reject the first draft.
    const auto feeds = prompt(8, accepted + 10);
    const auto want = reference->session_verify(0, feeds);
    const auto got = replay->session_verify(0, feeds);
    require(got.logits == want.logits, "replay changes block verify logits");
    reference->session_rollback(0, accepted, 8);
    replay->session_rollback(0, accepted, 8);
    do {
      const auto a = reference->session_step(0, 117);
      const auto b = replay->session_step(0, 117);
      require(a.logits == b.logits, "replay restores the wrong accepted prefix");
    } while (reference->session_position(0) % reference->session_snapshot_align() != 0);
    const auto pos = reference->session_position(0);
    old_cache.snapshot(0, 0, pos);
    new_cache.snapshot(0, 0, pos);
    reference->session_close(0);
    replay->session_close(0);
    old_cache.attach(0, 0);
    new_cache.attach(0, 0);
    const auto a = reference->session_step(0, 211);
    const auto b = replay->session_step(0, 211);
    require(a.logits == b.logits, "replay changes continuation from a decoded prefix snapshot");
    reference->session_close(0);
    replay->session_close(0);
    old_cache.release(0);
    new_cache.release(0);
  }
}

DGPP_TEST(dflash2_qwen35_plan_uses_local_vocabulary) {
  const auto cfg = qwen35fx::tiny_config();
  const std::string draft = "qwen_dflash2_draft_fixture";
  qwenfx::write_dflash2_fixture(draft);
  for (int world : {1, 2}) {
    const auto plan = dgpp::Qwen35Model::plan_memory(cfg, 128, 1024, 0, world,
        dgpp::LoaderResidency::Resident, 2, false, 16, draft);
    const auto it = std::find_if(plan.items.begin(), plan.items.end(),
        [](const auto& item) { return item.name == "dflash2 head logits"; });
    require(it != plan.items.end(), "plan omits drafter head logits");
    require(it->device == 16 * (cfg.vocab_size / world) * sizeof(float),
            "plan does not shard drafter head logits with the target head");
  }
}

int main() { return dgpp::test::run_all(); }
