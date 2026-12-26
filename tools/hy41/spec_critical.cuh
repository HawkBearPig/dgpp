// Causal probes on the scalar TP4 depth-three graph. Retain every original
// edge, sender, delivery and consumer. Arm 1 pays for the extra graph nodes.
#include "critical_clock.cuh"
int experiment() {
  const char* names[] = {"CLOCK", "FORK", "PIPE", "PROGRESSIVE", "ADMIT", "NATIVE"};
  int selected = 0;
  for (int i = 0; i < 6; ++i) {
    if (!std::getenv((std::string("DGPP_HY41_CRITICAL_")+names[i]).c_str())) continue;
    CHECK_REPLAY(!selected);
    selected = i+1;
  }
  return selected;
}
const int mode = experiment();
const bool audit = std::getenv("DGPP_HY41_CRITICAL_CHECK") != nullptr;
constexpr int kMaxWords = 4*2*kLayers*1536;
#include "critical_audit.cuh"
#include "critical_pipeline.cuh"
#include "critical_admission.cuh"
int audit_words[4]{};

__global__ void postpone(int index, int site, int rank, int arm, int steps) {
  dgpp_pdl_wait();
  const int i = critical_call % steps;
  const bool active = arm == 3 || (arm == 2 && (site+i)%4 == rank);
  const Tick ns = active ? ((site+i/4)%2 ? 24000 : 6000) : 0;
  const Tick start = now();
  while (now()-start < ns) {}
  delayed[index] = now()-start;
}

void variants(Plan& p, GraphHandle graph, Graph& a, unsigned long long flags) {
  if (p.slots != 1 || p.id >= 4) return;
  CHECK_REPLAY(!audit || mode >= 3);
  if (mode == 4 && !progress_data)
    CUDA_CHECK(cudaMalloc(&progress_data, sizeof(Progress)*kLayers));
  init_audit();
  std::vector<Node> bus, products, readers, tables;
  std::vector<int> sites;
  for (auto n : a.order) {
    if (a.has(n, "route_tables_kernel")) tables.push_back(n);
    if (a.has(n, "short_expert")) products.push_back(n);
    if (a.has(n, "prefetch_routed_pair")) readers.push_back(n);
    if (a.has(n, "accum_ordered_vec_kernel")) sites.push_back(int(bus.size()));
    if (a.has(n, "bus_allreduce")) bus.push_back(n);
  }
  CHECK_REPLAY(sites.size() == kLayers && bus.size() == kMessages);
  for (int m : {216, 218, 221, 224, 227, 230, 233, 235, 237}) sites.push_back(m);
  for (int arm = mode == 2 || mode == 6 || audit ? 0 : 1; arm < 4; ++arm) {
    GraphHandle g;
    CUDA_CHECK(cudaGraphClone(&g, graph));
    auto mapped = [&](Node n) {
      Node x;
      CUDA_CHECK(cudaGraphNodeFindInClone(&x, n, g));
      return x;
    };
    if (mode >= 3) {
      CHECK_REPLAY(products.size() == kLayers*2 && tables.size() == kLayers);
      audit_words[p.id] = mode == 5 ? admit_gathers(g, a, mapped, bus, p.rows, arm)
                                    : int(p.rows*2*kLayers*1536);
      for (unsigned j = 0; j < kLayers; ++j) {
        Node gate = products[2*j], down = products[2*j+1];
        CHECK_REPLAY(a.to.at(gate).size() == 1 && a.to.at(gate).front() == down);
        if (mode == 6) native_pair(mapped, gate, down, p.rows, arm);
        if (arm && mode == 4) progressive(mapped(gate), mapped(down), j, p.rows, arm);
        if (arm && mode == 3) pipeline(g, mapped(gate), mapped(down), p.rows, arm);
        if (audit) {
          if (mode != 5) observe_layer(g, a, mapped, bus[sites[j]], j, p.rows);
          observe_ids(g, mapped, gate, down, tables[j], j);
        }
      }
    }
    if (mode == 1) {
      CHECK_REPLAY(products.size() == kLayers*2 && readers.size() == kLayers);
      for (unsigned j = 0; j < kLayers; ++j) {
        if (arm & 1) instrument(mapped(readers[j]), j, p.rows, 2);
        if (arm & 2) {
          instrument(mapped(products[2*j]), j, p.rows, 0);
          instrument(mapped(products[2*j+1]), j, p.rows, 1);
        }
      }
    }
    if (mode == 0 || mode == 2) for (int j = 0; j < int(sites.size()); ++j) {
      int m = sites[j], steps = scalar_burst_steps();
      Node dst = mapped(bus[m]), node;
      std::vector<Node> prev;
      for (auto n : a.from.at(bus[m])) prev.push_back(mapped(n));
      CHECK_REPLAY(!prev.empty());
      int dose = mode == 2 ? (arm & 2 ? 3 : 1) : arm;
      void* args[]{&m, &j, &p.rank, &dose, &steps};
      Params h{};
      h.func = reinterpret_cast<void*>(postpone);
      h.gridDim = h.blockDim = dim3(1);
      h.kernelParams = args;
      CUDA_CHECK(cudaGraphAddKernelNode(&node, g, prev.data(), prev.size(), &h));
      CUDA_CHECK(cudaGraphAddDependencies(g, &node, &dst, nullptr, 1));
      // Hold the other branch back as well. Preserve its original
      // dependencies, including the chain of fixed-weight readers.
      if (mode == 2 && (arm & 1) && (j < 41 || (m >= 218 && m <= 230))) {
        bool found = false;
        for (auto parent : a.from.at(bus[m])) {
          for (auto next : a.to.at(parent)) {
            if (!a.has(next, j < 41 ? "l2_prefetch_kernel" : "packed_narrow_kernel")) continue;
            CHECK_REPLAY(!found);
            Node branch = mapped(next);
            CUDA_CHECK(cudaGraphAddDependencies(g, &node, &branch, nullptr, 1));
            found = true;
          }
        }
        CHECK_REPLAY(found);
      }
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[arm], g, flags));
    CUDA_CHECK(cudaGraphDestroy(g));
  }
  fprintf(stderr, "SPEC_CRITICAL %d %d %d %d %d\n", p.rank, p.id, p.rows, mode, int(audit));
}

int choose(const Plan& p, int index) {
  CHECK_REPLAY(p.slots == 1 && p.position && p.id < 4 && index < 18*scalar_burst_steps());
  constexpr int order[4][4] = {{0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}};
  const int j = index / scalar_burst_steps() - 2;
  return j < 0 ? 0 : order[j/4][j%4];
}

void finish_critical(const Plan& p, Trace* t, cudaStream_t stream) {
  if (mode == 4 && t->arm) progress_counts<<<1, 1, 0, stream>>>(progress_data, t);
  if (audit) compare_saved(audit_words[p.id], t, stream);
  if (mode == 1 && t->arm) {
    CHECK_REPLAY(t->call < 6*scalar_burst_steps());
    collect<<<kLayers, 64, 0, stream>>>(grids, compact, t->arm);
    CUDA_CHECK(cudaMemcpyAsync(records+kLayers*t->call, compact, sizeof(Summary)*kLayers,
                               cudaMemcpyDeviceToHost, stream));
  }
}
void release_critical() {
  release_audit();
  if (progress_data) {
    CUDA_CHECK(cudaFree(progress_data));
    progress_data = nullptr;
  }
  if (grids) {
    CUDA_CHECK(cudaFree(grids));
    CUDA_CHECK(cudaFree(compact));
    CUDA_CHECK(cudaFreeHost(records));
    grids = nullptr;
  }
}

void dump_critical(const Plan& p, const Trace* t) {
  if (mode == 1 && t->arm) clock_log(p, t);
  if (mode == 4 && t->arm) {
    std::string counts;
    for (unsigned j = 0; j < kLayers; ++j)
      counts += " " + std::to_string(t->tried[j]) + " " + std::to_string(t->missed[j]);
    fprintf(stderr, "CRITICAL_HIT %d %d%s\n", p.rank, t->call, counts.c_str());
  }
  dump_routes(p, t);
  if (audit && t->call >= 3 * scalar_burst_steps())
    fprintf(stderr, "INTERVAL_CHECK %d %d %d %u\n", p.rank, t->call, t->arm, t->differences);
  std::string line;
  for (int m = 0; m < kMessages; ++m) {
    CHECK_REPLAY(t->entry[m] <= t->stage[m] && t->stage[m] <= t->done[m]);
    line += " " + std::to_string(t->stage[m] - t->entry[m]) + " " + std::to_string(t->pause[m]);
  }
  fprintf(stderr, "CRITICAL_STAGE %d %d%s\n", p.rank, t->call, line.c_str());
}
