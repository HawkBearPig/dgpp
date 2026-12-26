// Timestamp the unmodified TP4 graph and its 217 exchanges. Run the two
// plain, cold controls in docs/hy41_projection.md, then repeat under CUPTI.
// This diagnostic expects exactly those bursts and no other traffic.
#include "net/bus_kernel.hpp"
#include "trace_clock.cuh"

namespace {
constexpr int kMessages = 217;

struct Slot {
  const dgpp::net::BusAllReduceCtl* cell;
  const dgpp::net::BusWriteBlockRecord* record;
  int blocks;
};
struct Trace {
  int call;
  Tick start, finish;
  Tick entry[kMessages], done[kMessages];
  Tick pulses[2 * kPulses];
};
// The two bus cell sets alternate on successive steps. Save each set
// before reuse and defer text formatting until after the workload.
__global__ void record(const Slot* slots, Trace* trace) {
  Tick t = now();
  int i = threadIdx.x;
  if (!i) trace->finish = t;
  if (i >= kMessages) return;
  Slot s = slots[i];
  trace->entry[i] = s.cell->gt_start;
  Tick end = s.blocks ? 0 : s.cell->gt_done;
  for (int b = 0; b < s.blocks; b++) {
    Tick v = s.record[b].gt_done;
    if (v > end) end = v;
  }
  trace->done[i] = end;
}
struct Plan {
  int rows, rank, steps, count = 0;
  Trace* host;
  Slot* device;
  TraceClock clock;

  Plan(int width, int owner, const std::vector<Slot>& slots)
      : rows(width), rank(owner), steps(width == 1 ? 99 : 47) {
    CUDA_CHECK(cudaMallocHost(&host, 2 * steps * sizeof(Trace)));
    CUDA_CHECK(cudaMalloc(&device, slots.size() * sizeof(Slot)));
    CUDA_CHECK(cudaMemcpy(device, slots.data(), slots.size() * sizeof(Slot), cudaMemcpyHostToDevice));
  }
  Plan(const Plan&) = delete;
  Plan& operator=(const Plan&) = delete;

  ~Plan() {
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < count; i++) {
      const auto& row = host[i];
      if (row.call % steps == 0 || (row.call + 1) % steps == 0) {
        std::string marks;
        for (auto t : row.pulses) marks += " " + std::to_string(t);
        fprintf(stderr, "PULSES %d %d %d%s\n", rank, rows, row.call, marks.c_str());
      }
      std::string times;
      for (int j = 0; j < kMessages; j++)
        times += " " + std::to_string(row.entry[j]) + " " + std::to_string(row.done[j]);
      fprintf(stderr, "PHASES %d %d %d %llu %llu%s\n", rank, rows, row.call, row.start,
              row.finish, times.c_str());
    }
    CUDA_CHECK(cudaFreeHost(host));
    CUDA_CHECK(cudaFree(device));
  }
};
std::unordered_map<Exec, std::unique_ptr<Plan>> plans;
std::mutex lock_plans;
int tracked[9]{}, calls[9]{};
}  // namespace

extern "C" cudaError_t __wrap_cudaGraphInstantiate(Exec* output, GraphHandle graph,
                                                  unsigned long long flags) {
  CUDA_CHECK(__real_cudaGraphInstantiate(output, graph, flags));
  size_t count = 0;
  CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &count));
  if (count < 1000 || count > 2400) return cudaSuccess;
  std::lock_guard lock(lock_plans);
  Graph a(graph);
  int width = -1, rank = -1;
  for (auto n : a.order)
    if (a.has(n, "hy41") && a.has(n, "embed_kernel")) width = params(n).gridDim.x;
  if ((width != 1 && width != 8) || tracked[width] >= 2) return cudaSuccess;
  std::vector<Slot> slots;
  std::string sizes;
  for (auto n : a.order) {
    if (!a.has(n, "bus_allreduce")) continue;
    auto h = params(n);
    int owner = argument<int>(h, 1);
    CHECK_REPLAY(owner >= 0 && owner < 4 && (rank < 0 || rank == owner));
    rank = owner;
    int size = argument<unsigned>(h, 4);
    if (a.has(n, "BusTokenGraphView")) size *= -4;
    bool per_block = a.has(n, "bus_allreduce_flag") || a.has(n, "bus_allreduce_write");
    auto* cell = argument<dgpp::net::BusAllReduceCtl*>(h, 5);
    auto* rec = per_block ? argument<dgpp::net::BusWriteBlockRecord*>(h, 6) : nullptr;
    slots.push_back({cell, rec, per_block ? int(h.gridDim.x) : 0});
    sizes += " " + std::to_string(size / width);
  }
  CHECK_REPLAY(slots.size() == kMessages);
  fprintf(stderr, "TRAFFIC %d %d %zu%s\n", rank, width, slots.size(), sizes.c_str());
  plans[*output] = std::make_unique<Plan>(width, rank, slots);
  tracked[width]++;
  return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGraphLaunch(Exec exec, cudaStream_t s) {
  std::lock_guard lock(lock_plans);
  if (!plans.count(exec)) return __real_cudaGraphLaunch(exec, s);
  auto& p = *plans.at(exec);
  int i = calls[p.rows]++;
  CHECK_REPLAY(i < 2 * p.steps);
  Trace* q = p.host + p.count++;
  q->call = i;
  if (i % p.steps == 0) p.clock.calibrate(s, p.rank, p.rows, q);
  stamp<<<1, 1, 0, s>>>(&q->start);
  CUDA_CHECK(__real_cudaGraphLaunch(exec, s));
  // Leave the host free to publish sampler masks during graph execution.
  record<<<1, 256, 0, s>>>(p.device, q);
  if ((i + 1) % p.steps == 0) p.clock.train(s, q->pulses);
  CUDA_CHECK(cudaGetLastError());
  return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGraphExecDestroy(Exec exec) {
  std::lock_guard lock(lock_plans);
  if (plans.count(exec)) {
    --tracked[plans.at(exec)->rows];
    plans.erase(exec);
  }
  return __real_cudaGraphExecDestroy(exec);
}
