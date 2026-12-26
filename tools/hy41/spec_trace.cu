// Trace the deployed speculative graph, including the verifier and the
// draft for the next step. Do not collect the separate prefill sampler.
#include "kernels/mma_gemv.hpp"
#include "net/bus_kernel.hpp"
#include "trace_clock.cuh"
#ifdef DGPP_HY41_FOLD
#include "fold_types.cuh"
#include "issue_router.cuh"
#endif
#ifdef DGPP_HY41_CRITICAL
#include "critical_types.cuh"
#endif
#if defined(DGPP_HY41_STREAM) || defined(DGPP_HY41_WAVE) || defined(DGPP_HY41_INTERVAL) || defined(DGPP_HY41_CRITICAL)
#include "replay_payload.cuh"
#endif
#ifdef DGPP_HY41_STREAM
#include "models/hy41/dfly.hpp"
#ifdef DGPP_HY41_WIRE
#include "net/collective_bus.hpp"
// Only the private replay executable observes the engine's TP4 window.
using StreamBus = dgpp::net::CollectiveBus;
namespace {
void drain_wires();
thread_local unsigned windows = 0;
thread_local bool in_wires = false;
}
static thread_local StreamBus* active_bus;
static thread_local int active_variant = -1;
#define DGPP_ARM_SYM(prefix) \
  prefix##_ZN4dgpp3net13CollectiveBus16graph_replay_armEPNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEi
extern "C" bool DGPP_ARM_SYM(__real_)(StreamBus*, std::string*, int);
extern "C" bool DGPP_ARM_SYM(__wrap_)(StreamBus* bus, std::string* error, int variant) {
  if (in_wires) return DGPP_ARM_SYM(__real_)(bus, error, variant);
  drain_wires();
  active_bus = bus;
  ++windows;
  active_variant = variant;
  return DGPP_ARM_SYM(__real_)(bus, error, variant);
}
#undef DGPP_ARM_SYM
#define DGPP_FINISH_SYM(prefix) \
  prefix##_ZN4dgpp3net13CollectiveBus19graph_replay_finishEiPNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE
extern "C" bool DGPP_FINISH_SYM(__real_)(StreamBus*, int, std::string*);
extern "C" bool DGPP_FINISH_SYM(__wrap_)(StreamBus* bus, int timeout, std::string* error) {
  if (!in_wires) {
    CHECK_REPLAY(windows >= 1);
    if (windows == 1) drain_wires();
    --windows;
  }
  return DGPP_FINISH_SYM(__real_)(bus, timeout, error);
}
#undef DGPP_FINISH_SYM
#endif
#endif
#include <cmath>
#ifdef DGPP_HY41_FILL
#include "fill.cuh"
#elif defined(DGPP_HY41_PROGRESS)
#include "progress.cuh"
#endif
#ifdef DGPP_HY41_KERNEL_TRACE
#include "kernel_timeline.cuh"
#endif

namespace {
constexpr int kMessages = 239;
#ifdef DGPP_HY41_SPEC_PAIR
constexpr int kCapacity = 8192;  // Both policies on each of two scalar sweeps.
int pair_request = -1, pair_reads = 0;
bool pair_candidate = false;
#else
constexpr int kCapacity = 4096;
#endif
#ifdef DGPP_HY41_SUFFIX
// The suffix experiment exclusively runs serial, single-client replays.
__device__ int64_t expert_positions[4];
#endif

struct Slot {
  const dgpp::net::BusAllReduceCtl* cell;
  const dgpp::net::BusWriteBlockRecord* records;
  unsigned blocks;
};
#ifdef DGPP_HY41_WAVE
__device__ unsigned* window_state;
constexpr int kReaderWindows = 176;
struct ReadWindow {
  Tick first, last;
};
__device__ ReadWindow worker_stats[16][kReaderWindows];
#endif
struct Trace {
  Tick start, finish, entry[kMessages], done[kMessages];
#ifdef DGPP_HY41_CRITICAL
  Tick stage[kMessages], pause[kMessages];
  unsigned tried[kLayers], missed[kLayers];
  unsigned differences;
#endif
#ifdef DGPP_HY41_INTERVAL
  unsigned differences;
#endif
#ifdef DGPP_HY41_ISSUE
  unsigned wrong;
  Tick release[5*28];
#endif
#ifdef DGPP_HY41_WAVE
  ReadWindow groups[kReaderWindows];
  unsigned events;
#endif
  int64_t before, after;
  int call, arm;
#ifdef DGPP_HY41_SPEC_PAIR
  int request, policy;
#endif
#ifdef DGPP_HY41_SUFFIX
  int rows, keep;
  int64_t expected;
#endif
  Tick pulses[2 * kPulses];
#ifdef DGPP_HY41_WINDOWS
  unsigned first_window, last_window;
#endif
};
#ifdef DGPP_HY41_INTERVAL
__device__ int interval_call;
#endif
#ifdef DGPP_HY41_CRITICAL
__device__ int critical_call;
__device__ Tick delayed[kMessages];
#endif
__global__ void begin(const int64_t* position, Trace* t) {
  t->before = position ? *position : -1;
#ifdef DGPP_HY41_CRITICAL
  critical_call = t->call;
#endif
#ifdef DGPP_HY41_INTERVAL
  interval_call = t->call;
#endif
#ifdef DGPP_HY41_WAVE
  atomicExch(window_state, 0u);
#endif
#ifdef DGPP_HY41_SUFFIX
  for (int i = 0; i < 4; ++i)
    expert_positions[i] = t->before == t->expected && i >= t->keep ? -1 : 0;
#endif
#ifdef DGPP_HY41_WINDOWS
  t->first_window = atomicAdd(progress::state, 0u);
#endif
  t->start = now();
#ifdef DGPP_HY41_FILL
  atomicExch(&progress::started[t->call], 1u);
#endif
}
__global__ void end_trace(const Slot* slots, const int64_t* position, Trace* t) {
  Tick when = now();
  const int i = threadIdx.x;
  if (!i) {
    t->finish = when;
#ifdef DGPP_HY41_WAVE
    t->events = atomicAdd(window_state, 0u);
#endif
#ifdef DGPP_HY41_WINDOWS
    t->last_window = atomicAdd(progress::state, 0u);
#endif
    t->after = position ? *position : -1;
#ifdef DGPP_HY41_PROGRESS
    atomicExch(&progress::stop[t->call], 1u);
#endif
  }
#ifdef DGPP_HY41_WAVE
  if (i < kReaderWindows && t->arm >= 1) {
    ReadWindow w{~0ull, 0};
    for (int j = 0; j < 16; ++j) {
      const auto block = worker_stats[j][i];
      if (block.first < w.first) w.first = block.first;
      if (block.last > w.last) w.last = block.last;
    }
    t->groups[i] = w;
  }
#endif
  if (i >= kMessages) return;
  const auto s = slots[i];
  t->entry[i] = s.cell->gt_start;
  Tick last = s.blocks ? 0 : s.cell->gt_done;
  for (unsigned j = 0; j < s.blocks; ++j) {
    const Tick done = s.records[j].gt_done;
    if (last < done) last = done;
  }
  t->done[i] = last;
#ifdef DGPP_HY41_CRITICAL
  Tick staged = s.blocks ? 0 : s.cell->gt_stage;
  for (unsigned j = 0; j < s.blocks; ++j) {
    const Tick stage = s.records[j].gt_stage;
    if (stage > staged) staged = stage;
  }
  t->stage[i] = staged;
  t->pause[i] = t->arm ? delayed[i] : 0;
#endif
}
struct Plan {
  int id = 0, rank = -1, rows = 0, slots = 0;
  const int64_t* position = nullptr;
  Slot* device = nullptr;
  std::vector<Trace*> log;
  Exec arm[4]{};
#ifdef DGPP_HY41_INTERVAL
  Exec seed = nullptr;
#endif
  ~Plan() {
#ifdef DGPP_HY41_INTERVAL
    if (seed) CUDA_CHECK(__real_cudaGraphExecDestroy(seed));
#endif
    for (auto e : arm)
      if (e) CUDA_CHECK(__real_cudaGraphExecDestroy(e));
    if (device) CUDA_CHECK(cudaFree(device));
  }
};
std::unordered_map<Exec, std::unique_ptr<Plan>> plans;
std::mutex lock_plans;
Trace* host = nullptr;
// When requested, bracket each fixed-length burst across all adaptive
// variants. A single pulse allocation serves every graph on this rank.
std::unique_ptr<TraceClock> pulse_clock;
int burst_steps = 0;
int calls = 0, captured = 0;
#ifdef DGPP_HY41_CRITICAL
#include "spec_critical.cuh"
#elif defined(DGPP_HY41_INTERVAL)
#include "spec_interval.cuh"
#elif defined(DGPP_HY41_SPEC_REPLAY)
#include "spec_branches.cuh"
#elif defined(DGPP_HY41_STREAM)
#include "spec_stream.cuh"
#elif defined(DGPP_HY41_SUFFIX)
#include "spec_suffix.cuh"
#else
void variants(Plan&, GraphHandle, Graph&, unsigned long long) {}
int choose(const Plan&, int) {
  return 0;
}
#endif
}  // namespace

#ifdef DGPP_HY41_SPEC_PAIR
// Interpose only on Hy41Model::block_gaps_host(int) const. Every cold
// scalar request starts with an eager draft (all gaps invalid) and then
// publishes a valid score on every graph. Keep the ordinary adaptive
// scheduler and its updates running across both arms, in ABBA order.
namespace dgpp { class Hy41Model; }
extern "C" const float* __real__ZNK4dgpp9Hy41Model15block_gaps_hostEi(const dgpp::Hy41Model*, int);
extern "C" const float* __wrap__ZNK4dgpp9Hy41Model15block_gaps_hostEi(const dgpp::Hy41Model* model,
                                                                    int req) {
  const float* gaps = __real__ZNK4dgpp9Hy41Model15block_gaps_hostEi(model, req);
  CHECK_REPLAY(gaps && pair_reads == calls);
  if (gaps[0] < 0.f) {
    CHECK_REPLAY(gaps[0] == -1.f && gaps[1] == -1.f && gaps[2] == -1.f);
    ++pair_request;
    pair_candidate = (pair_request + 1) % 4 >= 2;
  } else {
    for (int i = 0; i < 3; ++i) CHECK_REPLAY(gaps[i] >= 0.f && std::isfinite(gaps[i]));
  }
  CHECK_REPLAY(pair_request >= 0);
  ++pair_reads;
#ifdef DGPP_HY41_STAGED_OUTPUT
  return gaps;  // Keep both schedules identical for the output kernel comparison.
#else
  return pair_candidate ? gaps : nullptr;
#endif
}
#endif

extern "C" cudaError_t __wrap_cudaGraphInstantiate(Exec* out, GraphHandle g,
                                                   unsigned long long flags) {
#ifdef DGPP_HY41_KERNEL_TRACE
  timeline::start();
#endif
  CUDA_CHECK(__real_cudaGraphInstantiate(out, g, flags));
  size_t count = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &count));
  if (count < 1000) return cudaSuccess;
  std::lock_guard guard(lock_plans);
  Graph a(g);
  std::vector<Slot> bus;
  std::vector<int> sizes;
  auto p = std::make_unique<Plan>();
  int hybrid_outputs = 0, early = 0, remaining = 0;
  for (auto n : a.order) {
    if (a.has(n, "early_short_expert")) {
      const auto h = params(n);
      CHECK_REPLAY(h.gridDim.x == 24 && h.blockDim.x == 128 && h.gridDim.y == 16*p->rows+8);
      ++early;
    }
    if (a.has(n, "finish_short_expert")) {
      const auto h = params(n);
      CHECK_REPLAY(h.gridDim.x == 48 && h.blockDim.x == 128 && h.gridDim.y == 16*p->rows);
      ++remaining;
    }
    if (a.has(n, "hybrid_packed_narrow_kernel")) {
      const auto h = params(n);
      CHECK_REPLAY(h.gridDim.x == 96 && h.blockDim.x == 64);
      ++hybrid_outputs;
    }
    if (a.has(n, "hy41") && a.has(n, "embed_kernel")) {
      CHECK_REPLAY(!p->rows);
      p->rows = params(n).gridDim.x;
    }
    if (a.has(n, "stage_block_batched_kernel")) {
      auto h = params(n);
      CHECK_REPLAY(!p->slots);
      p->slots = h.gridDim.x;
      if (p->slots == 1) p->position = argument<const int64_t*>(h, 1);
    }
    if (!a.has(n, "bus_allreduce")) continue;
    auto h = params(n);
    int rank = argument<int>(h, 1);
    CHECK_REPLAY(rank >= 0 && rank < 4 && (p->rank < 0 || rank == p->rank));
    p->rank = rank;
    int size = argument<unsigned>(h, 4);
    if (a.has(n, "BusTokenGraphView")) size *= -4;
    bool blocks = a.has(n, "bus_allreduce_flag") || a.has(n, "bus_allreduce_write");
    auto* cell = argument<dgpp::net::BusAllReduceCtl*>(h, 5);
    auto* rec = blocks ? argument<dgpp::net::BusWriteBlockRecord*>(h, 6) : nullptr;
    bus.push_back({cell, rec, blocks ? h.gridDim.x : 0});
    sizes.push_back(size);
  }
  // The shorter sampler-only graphs generate the initial token and
  // its drafts during prefill. Record only full target verification.
  if (!p->rows) return cudaSuccess;
  CHECK_REPLAY(p->slots > 0 && p->slots <= 8 && p->rows >= p->slots && p->rows <= 4 * p->slots &&
               bus.size() == kMessages);
  p->id = captured++;
#ifdef DGPP_HY41_KERNEL_TRACE
  if (p->slots == 1) timeline::describe(p->id, a);
#endif
  std::string dims;
  for (int v : sizes) dims += " " + std::to_string(v);
  fprintf(stderr, "SPEC_SHAPE %d %d %d %d%s\n", p->rank, p->id, p->slots, p->rows, dims.c_str());
  CHECK_REPLAY(early == remaining && (!early || (p->slots == 1 && early == 41)));
  fprintf(stderr, "SPEC_EARLY_DOWN %d %d %d\n", p->rank, p->id, early);
  fprintf(stderr, "SPEC_HYBRID_OUTPUTS %d %d %d\n", p->rank, p->id, hybrid_outputs);
  if (!host) {
    CUDA_CHECK(cudaMallocHost(&host, kCapacity * sizeof(Trace)));
#ifdef DGPP_HY41_PROGRESS
    progress::init();
#endif
    if (const char* value = std::getenv("DGPP_HY41_TRACE_STEPS")) {
      char* end = nullptr;
      long steps = std::strtol(value, &end, 10);
      CHECK_REPLAY(!*end && steps >= 4 && steps <= kCapacity);
      burst_steps = static_cast<int>(steps);
      pulse_clock = std::make_unique<TraceClock>();
    }
  }
  CUDA_CHECK(cudaMalloc(&p->device, kMessages * sizeof(Slot)));
  CUDA_CHECK(cudaMemcpy(p->device, bus.data(), kMessages * sizeof(Slot), cudaMemcpyHostToDevice));
  variants(*p, g, a, flags);
  plans.emplace(*out, std::move(p));
  return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphLaunch(Exec exec, cudaStream_t s) {
  std::lock_guard guard(lock_plans);
  if (!plans.count(exec)) return __real_cudaGraphLaunch(exec, s);
  auto& p = *plans.at(exec);
  CHECK_REPLAY(calls < kCapacity);
  Trace* t = host + calls;
  t->call = calls++;
#ifdef DGPP_HY41_SPEC_PAIR
  CHECK_REPLAY(p.slots == 1 && pair_reads == calls && pair_request >= 0 && !pulse_clock);
  t->request = pair_request;
  t->policy = pair_candidate;
#endif
  t->arm = choose(p, t->call);
  p.log.push_back(t);
#ifdef DGPP_HY41_ISSUE
  issue::stage(p, t, s);
#ifdef DGPP_HY41_FOLD
  if (issue::oracle_mode()) issue::oracle_stage(p, t, s);
#endif
#endif
  if (pulse_clock && t->call % burst_steps == 0) pulse_clock->calibrate(s, p.rank, p.slots, t);
#ifdef DGPP_HY41_PROGRESS
  progress::launch(s, t->call);
#endif
#ifdef DGPP_HY41_CRITICAL
  if (progress_data) CUDA_CHECK(cudaMemsetAsync(progress_data, 0, sizeof(Progress)*kLayers, s));
#endif
  begin<<<1, 1, 0, s>>>(p.position, t);
#if defined(DGPP_HY41_WAVE)
  run_wave(p, exec, t->arm, s);
#elif defined(DGPP_HY41_STREAM)
  CHECK_REPLAY(p.arm[0]);
  CUDA_CHECK(__real_cudaGraphLaunch(p.arm[0], s));
#elif defined(DGPP_HY41_INTERVAL)
  Exec e = p.arm[t->arm];
  if (p.seed && t->call < 2 * scalar_burst_steps()) e = p.seed;
  CHECK_REPLAY(!t->arm || e);
  CUDA_CHECK(__real_cudaGraphLaunch(e ? e : exec, s));
#elif defined(DGPP_HY41_CRITICAL) || (defined(DGPP_HY41_STAGED_OUTPUT) && !defined(DGPP_HY41_OCCUPANCY))
  // The clock experiment also instruments the baseline.
  CHECK_REPLAY(!t->arm || p.arm[t->arm]);
  CUDA_CHECK(__real_cudaGraphLaunch(p.arm[t->arm] ? p.arm[t->arm] : exec, s));
#else
  CUDA_CHECK(__real_cudaGraphLaunch(t->arm ? p.arm[t->arm] : exec, s));
#endif
  end_trace<<<1, 256, 0, s>>>(p.device, p.position, t);
#ifdef DGPP_HY41_CRITICAL
  finish_critical(p, t, s);
#endif
#ifdef DGPP_HY41_INTERVAL
  compare_interval(p, t, s);
#ifdef DGPP_HY41_ISSUE
  issue::finish(p, t, s);
#ifdef DGPP_HY41_FOLD
  issue::collect_fold(p, t, s);
#endif
#endif
#endif
#ifdef DGPP_HY41_TILES
  tile_collect(*t, s);
#endif
#ifdef DGPP_HY41_STREAM
  stream_weights(p, *t, s);
#endif
  if (pulse_clock && calls % burst_steps == 0) pulse_clock->train(s, t->pulses);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGraphExecDestroy(Exec exec) {
  std::lock_guard guard(lock_plans);
  if (plans.count(exec)) {
#ifdef DGPP_HY41_KERNEL_TRACE
    timeline::finish();
#endif
    const auto& p = *plans.at(exec);
    if (!p.log.empty()) CUDA_CHECK(cudaDeviceSynchronize());
#ifdef DGPP_HY41_STREAM
    report_streams(p);
#elif defined(DGPP_HY41_WAVE)
    report_workers(p);
#endif
#if defined(DGPP_HY41_STAGED_OUTPUT) && !defined(DGPP_HY41_OCCUPANCY)
    dump_staged(p);
#endif
    for (const auto* t : p.log) {
#ifdef DGPP_HY41_CRITICAL
      dump_critical(p, t);
#endif
#ifdef DGPP_HY41_INTERVAL
#ifdef DGPP_HY41_ISSUE
      issue::dump(p, t);
#ifdef DGPP_HY41_FOLD
      if (issue::oracle_mode()) issue::oracle_dump(p, t);
      if (issue::experiment == issue::Direct) issue::direct_dump(p, t);
      issue::dump_fold(p, t);
#endif
#endif
      dump_routes(p, t);
#ifdef DGPP_HY41_TILES
      tile_dump(p, *t);
#endif
      if (audit && t->call >= 3 * scalar_burst_steps())
        fprintf(stderr, "INTERVAL_CHECK %d %d %d %u\n", p.rank, t->call, t->arm, t->differences);
#endif
#ifdef DGPP_HY41_SPEC_PAIR
      fprintf(stderr, "SPEC_POLICY %d %d %d %d\n", p.rank, t->call, t->request, t->policy);
#endif
#ifdef DGPP_HY41_PROGRESS
#ifdef DGPP_HY41_WINDOWS
      CHECK_REPLAY(!(t->first_window & 65535u) &&
                   t->last_window - t->first_window == kMessages * 65536u);
#endif
      progress::dump(p.rank, t->call);
#endif
      if (pulse_clock && (t->call % burst_steps == 0 || (t->call + 1) % burst_steps == 0)) {
        std::string marks;
        for (auto v : t->pulses) marks += " " + std::to_string(v);
        fprintf(stderr, "PULSES %d %d %d%s\n", p.rank, p.slots, t->call, marks.c_str());
      }
      std::string times;
      for (int i = 0; i < kMessages; ++i)
        times += " " + std::to_string(t->entry[i]) + " " + std::to_string(t->done[i]);
      fprintf(stderr, "SPEC_STEP %d %d %d %d %lld %lld %llu %llu%s\n", p.rank, p.id, t->call,
              t->arm, (long long)t->before, (long long)t->after, t->start, t->finish,
              times.c_str());
    }
    plans.erase(exec);
    if (plans.empty()) {
#ifdef DGPP_HY41_CRITICAL
      release_critical();
#endif
#ifdef DGPP_HY41_INTERVAL
      release_interval();
#endif
#ifdef DGPP_HY41_PROGRESS
      progress::finish();
#endif
      CUDA_CHECK(cudaFreeHost(host));
      pulse_clock.reset();
      host = nullptr;
      calls = captured = 0;
#ifdef DGPP_HY41_SPEC_PAIR
      pair_request = -1;
      pair_reads = 0;
#endif
    }
  }
  return __real_cudaGraphExecDestroy(exec);
}
