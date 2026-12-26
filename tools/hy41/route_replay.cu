// Live TP4 diagnostic. Repeat the same cold code burst sixteen times
// at C1 (100 tokens) or C2–4 (48 tokens), with fixed admission order.
// Every arm executes the complete decode graph. Nothing from one step
// supplies an activation, route or answer to another.
#include <array>

#include "net/bus_kernel.hpp"
#include "replay_graph.cuh"

namespace {
using Tick = unsigned long long;
constexpr int kRows = 4, kRoutes = 16, kExperts = 512, kThreads = 256;
constexpr int kSlots = kRows * kRoutes;
constexpr int kHidden = 3072, kBytes = 2 * 384 * 1536 * 3 / 2;
enum Mode { Original, Empty, Touch, Lines1, Lines2, Lines4, Load1, Load2, Modes };
int steps(int rows) {
  return rows == 1 ? 99 : 47;
}
const char* marker(int rows) {
  constexpr const char* labels[] = {nullptr, "HY41_ROUTE", "HY41_ROUTE2", "HY41_ROUTE3",
                                    "HY41_ROUTE4"};
  return labels[rows];
}

// Each CTA handles one or more stripes of a single expert. Inspect
// actual tile order, which differs from the top-k router score order.
struct Routes {
  int live;
  Word slots[kSlots], tiles[kSlots];
};
struct Trace {
  Tick start[kRoutes], end[kRoutes];
  Routes routes;
  unsigned sink;
};
__device__ __forceinline__ Tick now() {
  Tick t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}

__global__ void read_selected(const uint8_t* weights, const dgpp::MoeTile* tiles, const int* count,
                              const int* ids, int capacity, Trace* trace, int mode) {
  dgpp_pdl_wait();
  const int tid = threadIdx.x, block = blockIdx.x;
  if (!tid) trace->start[block] = now();
  // Each distinct expert has a single tile, even if all active rows
  // selected it. Only the live prefix of the tile buffer was written.
  const int live = *count;
  const bool valid = live >= kRoutes && live <= capacity;
  if (!block && tid < capacity) {
    if (!tid) trace->routes.live = live;
    const int id = ids[tid];
    trace->routes.slots[tid] = unsigned(id) < kExperts ? id : 0xffff;
    if (valid && tid < live) {
      const auto tile = tiles[tid];
      trace->routes.tiles[tid] = !tile.m0 && unsigned(tile.seg) < kExperts ? tile.seg : 0xffff;
    }
  }
  const int n = mode == Touch                     ? kRoutes
                : mode == Lines4                  ? 4
                : mode == Lines2 || mode == Load2 ? 2
                                                  : 1;
  const int stripe = block / n, limit = mode == Touch ? live : n;
  for (int slot = block % n; valid && mode != Empty && slot < limit; slot += n) {
    const int expert = tiles[slot].seg;
    if (unsigned(expert) >= kExperts) continue;
    const auto* src = weights + size_t(expert) * kBytes;
    const int first = stripe * kThreads + tid, stride = kThreads * (kRoutes / n);
    if (mode < Load1) {
      // Completion here means that hints were issued. The demand
      // reader below also waits for each loaded vector to come back.
      const int unit = mode == Touch ? 65536 : 128;
      for (int off = first * unit; off < kBytes; off += stride * unit)
        asm volatile("prefetch.global.L2 [%0];" : : "l"(src + off));
    } else {
      // Match the light L2 reader's two 16-byte loads in flight.
      unsigned fold = 0;
      const auto* p = reinterpret_cast<const uint4*>(src);
      for (int i = first; i < kBytes / 16; i += 2 * stride) {
        const auto a = __ldcg(p + i);
        const auto b = i + stride < kBytes / 16 ? __ldcg(p + i + stride) : make_uint4(0, 0, 0, 0);
        fold ^= a.x ^ a.w ^ b.x ^ b.w;
      }
      if (fold == 0x2d747ecbu) atomicOr(&trace->sink, 1u);
    }
  }
  __syncthreads();
  if (!tid) trace->end[block] = now();
}

// Read the same control cells as phase_trace.cu. Both the cell snapshot
// and the two final-state copies run after the timed event.
struct Bus {
  const dgpp::net::BusAllReduceCtl* cell;
  const dgpp::net::BusWriteBlockRecord* records;
  unsigned blocks;
};
struct Slot {
  Bus input, latent;
};
struct Observation {
  Tick begin, end, next, first, last;
  Routes routes;
};
__global__ void observe(const Slot* slots, const Trace* trace, Observation* out) {
  dgpp_pdl_wait();
  const int j = threadIdx.x;
  if (j >= kLayers) return;
  const auto s = slots[j];
  auto& r = out[j];
  r.begin = s.input.cell->gt_start;
  Tick done = s.input.blocks ? 0 : s.input.cell->gt_done;
  for (unsigned i = 0; i < s.input.blocks; ++i) {
    const Tick stamp = s.input.records[i].gt_done;
    if (stamp > done) done = stamp;
  }
  r.end = done;
  r.next = s.latent.cell->gt_start;
  if (!trace) return;
  Tick first = ~Tick{}, last = 0;
  for (int i = 0; i < kRoutes; ++i) {
    if (trace[j].start[i] < first) first = trace[j].start[i];
    if (trace[j].end[i] > last) last = trace[j].end[i];
  }
  r.routes = trace[j].routes;
  r.first = first;
  r.last = last;
}

struct Reference {
  std::vector<Word> state, routes;
};
// The two captured bus parities alternate, including across requests.
std::vector<Reference> reference[kRows + 1];
struct Plan {
  int rank = -1, rows = 0;
  Exec exec[Modes]{};
  const Word *residual = nullptr, *hidden = nullptr;
  Trace* trace = nullptr;
  Slot* slots = nullptr;
  Observation* host = nullptr;
  Word* words = nullptr;
  ~Plan() {
    for (auto e : exec)
      if (e) __real_cudaGraphExecDestroy(e);
    cudaFree(trace);
    cudaFree(slots);
    cudaFreeHost(host);
    cudaFreeHost(words);
  }
};
std::mutex guard;
std::unordered_map<Exec, std::unique_ptr<Plan>> plans;
int calls[kRows + 1]{}, captures[kRows + 1]{};

std::unique_ptr<Plan> design(GraphHandle g, Graph& a, int rows, unsigned long long flags) {
  auto p = std::make_unique<Plan>();
  p->rows = rows;
  reference[rows].resize(steps(rows));
  int capacity = rows * kRoutes;
  std::vector<Node> gates, downs, tables, readers;
  std::vector<Bus> buses;
  std::vector<int> shape;
  for (auto n : a.order) {
    auto h = params(n);
    if (a.has(n, "bus_allreduce")) {
      const int rank = argument<int>(h, 1);
      CHECK_REPLAY(rank >= 0 && rank < 4 && (p->rank < 0 || rank == p->rank));
      p->rank = rank;
      int size = argument<unsigned>(h, 4);
      shape.push_back((a.has(n, "BusTokenGraphView") ? -4 * size : size) / rows);
      bool multi = a.has(n, "bus_allreduce_flag") || a.has(n, "bus_allreduce_write");
      auto* cell = argument<dgpp::net::BusAllReduceCtl*>(h, 5);
      auto* rec = multi ? argument<dgpp::net::BusWriteBlockRecord*>(h, 6) : nullptr;
      buses.push_back({cell, rec, multi ? h.gridDim.x : 0u});
    } else if (a.has(n, "short_expert")) {
      auto w = argument<dgpp::Bf12Matrix>(h, 1);
      if (w.k == 1536) {
        CHECK_REPLAY(w.n == kExperts * 768 && w.packed && !(size_t(w.packed) & 127));
        CHECK_REPLAY(h.gridDim.x == 24 && int(h.gridDim.y) == capacity && h.blockDim.x == 128);
        gates.push_back(n);
        Node parent = nullptr;
        for (auto x : a.from.at(n))
          if (a.has(x, "route_tables_kernel")) parent = x;
        CHECK_REPLAY(parent);
        auto table = params(parent);
        CHECK_REPLAY(argument<int>(table, 1) == rows && argument<int>(table, 2) == kRoutes &&
                     argument<int>(table, 3) == kExperts);
        tables.push_back(parent);
      } else {
        const auto& parents = a.from.at(n);
        CHECK_REPLAY(w.k == 384 && gates.size() == downs.size() + 1 &&
                     std::count(parents.begin(), parents.end(), gates.back()) == 1);
        for (auto x : parents) {
          if (x == gates.back()) continue;
          CHECK_REPLAY(parents.size() == 2 && a.has(x, "prefetch_routed_pair") &&
                       a.from.at(x).size() == 1 && a.from.at(x)[0] == tables.back());
          readers.push_back(x);
        }
        downs.push_back(n);
      }
    } else if (a.has(n, "hc_collapse") && !argument<float*>(h, 3)) {
      CHECK_REPLAY(!p->hidden && argument<int>(h, 5) == kHidden && int(h.gridDim.x) == rows);
      p->residual = argument<const Word*>(h, 0);
      p->hidden = argument<const Word*>(h, 4);
    }
  }
  CHECK_REPLAY(gates.size() == kLayers && downs.size() == kLayers && buses.size() == 217);
  CHECK_REPLAY(readers.empty() || readers.size() == kLayers);
  CHECK_REPLAY(p->residual && p->hidden);
  std::vector<Slot> slots;
  for (size_t j = 1; j + 2 < shape.size(); ++j)
    if (shape[j - 1] == 3072 && shape[j] == -3072 && shape[j + 1] == 1536 && shape[j + 2] == -3072)
      slots.push_back({buses[j], buses[j + 1]});
  CHECK_REPLAY(slots.size() == kLayers);
  CUDA_CHECK(cudaMalloc(&p->slots, kLayers * sizeof(Slot)));
  CUDA_CHECK(cudaMemcpy(p->slots, slots.data(), kLayers * sizeof(Slot), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&p->trace, kLayers * sizeof(Trace)));
  CUDA_CHECK(cudaMemset(p->trace, 0, kLayers * sizeof(Trace)));
  CUDA_CHECK(cudaMallocHost(&p->host, kLayers * sizeof(Observation)));
  CUDA_CHECK(cudaMallocHost(&p->words, rows * 5 * kHidden * sizeof(Word)));
  // Every arm starts from the graph before the two-expert read was
  // introduced. Remove it even for Original, leaving the captured
  // table -> gate -> down edges in place. Only our clone is edited.
  for (int mode = readers.empty() ? Empty : Original; mode < Modes; ++mode) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto mapped = [&](Node n) {
      Node x;
      CUDA_CHECK(cudaGraphNodeFindInClone(&x, n, t));
      return x;
    };
    for (unsigned j = 0; j < kLayers; ++j) {
      if (!readers.empty()) CUDA_CHECK(cudaGraphDestroyNode(mapped(readers[j])));
      if (mode == Original) continue;
      auto h = params(gates[j]);
      auto weights = argument<dgpp::Bf12Matrix>(h, 1).packed;
      auto tiles = argument<const dgpp::MoeTile*>(h, 3);
      auto count = argument<const int*>(h, 4);
      auto ids = argument<const int*>(params(tables[j]), 0);
      auto trace = p->trace + j;
      void* args[] = {&weights, &tiles, &count, &ids, &capacity, &trace, &mode};
      Params q{};
      q.func = (void*)read_selected;
      q.blockDim = dim3(kThreads);
      q.gridDim = dim3(kRoutes);
      q.kernelParams = args;
      // A hard dependency protects the mutable tile list. Keep the
      // original gate launch independent of this reader. Join at down
      // so the list cannot be reused while a block is inspecting it.
      Node before = mapped(tables[j]), after = mapped(downs[j]), reader;
      CUDA_CHECK(cudaGraphAddKernelNode(&reader, t, &before, 1, &q));
      CUDA_CHECK(cudaGraphAddDependencies(t, &reader, &after, nullptr, 1));
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(&p->exec[mode], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
  fprintf(stderr, "%s layout %d %zu %zu %d\n", marker(rows), p->rank, gates.size(), buses.size(),
          kBytes);
  return p;
}

// The full arrays are compared on this rank. Identifiers in the log
// additionally let the report reject cross-rank disagreement.
Tick signature(const Word* words, int n) {
  Tick tag = 14695981039346656037ull;
  for (int i = 0; i < n; ++i) tag = (tag ^ words[i]) * 1099511628211ull;
  return tag;
}

// For these widths the exact tile list is the ordered union of the
// rows' top-k assignments. Check it on every reader pass. Retain the
// assignments themselves so a permutation or a different multiplicity
// cannot pass just because it produced the same set of tiles.
void check_tiles(const Routes& r, int capacity, Word* dst) {
  std::array<unsigned char, kExperts> seen{};
  int live = 0;
  for (int i = 0; i < capacity; ++i) {
    const int id = r.slots[i], row = 1 << (i / kRoutes);
    CHECK_REPLAY(id < kExperts && !(seen[id] & row));
    live += !seen[id];
    seen[id] |= row;
    dst[i] = id;
  }
  CHECK_REPLAY(live == r.live);
  for (int i = 0; i < live; ++i) {
    const int id = r.tiles[i];
    CHECK_REPLAY(id < kExperts && seen[id] && (!i || id > r.tiles[i - 1]));
  }
}

// Print each verified position only once, after the final timed pass
// at this width. The report can compare complete lists across ranks.
void dump_routes(int rank, int rows) {
  const int capacity = rows * kRoutes;
  for (int pos = 0; pos < steps(rows); ++pos) {
    const auto& ids = reference[rows][pos].routes;
    CHECK_REPLAY(ids.size() == kLayers * capacity);
    for (unsigned j = 0; j < kLayers; ++j) {
      std::string line;
      for (int i = 0; i < capacity; ++i) line += " " + std::to_string(ids[j * capacity + i]);
      fprintf(stderr, "HY41_ROUTE_TABLE %d %d %d %u%s\n", rank, rows, pos, j, line.c_str());
    }
  }
}

struct Pending {
  Plan* plan;
  int index, mode;
  cudaEvent_t start, stop, ready;
};
std::deque<Pending> queue;
void report(bool drain = false) {
  while (!queue.empty()) {
    auto [p, index, mode, start, stop, ready] = queue.front();
    auto status = drain ? cudaEventSynchronize(ready) : cudaEventQuery(ready);
    if (status == cudaErrorNotReady) break;
    CUDA_CHECK(status);
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    const int rows = p->rows, capacity = rows * kRoutes;
    auto& ref = reference[rows][index % steps(rows)];
    if (ref.state.empty()) ref.state.assign(p->words, p->words + rows * 5 * kHidden);
    CHECK_REPLAY(std::equal(ref.state.begin(), ref.state.end(), p->words));
    std::vector<Word> ids(mode == Original ? 0 : kLayers * capacity);
    Tick bus = 0, products = 0, duration = 0, overlap = 0;
    long long lead = 0, margin = 0;
    int ahead = 0, finished = 0;
    for (unsigned j = 0; j < kLayers; ++j) {
      auto& h = p->host[j];
      CHECK_REPLAY(h.begin && h.begin <= h.end && h.end <= h.next);
      bus += h.end - h.begin;
      products += h.next - h.end;
      if (mode == Original) continue;
      CHECK_REPLAY(h.first && h.last >= h.first && h.last <= h.next);
      duration += h.last - h.first;
      lead += static_cast<long long>(h.begin) - static_cast<long long>(h.first);
      margin += static_cast<long long>(h.end) - static_cast<long long>(h.last);
      ahead += h.first < h.end;
      finished += h.last <= h.end;
      auto lo = std::max(h.first, h.begin), hi = std::min(h.last, h.end);
      if (hi > lo) overlap += hi - lo;
      check_tiles(h.routes, capacity, ids.data() + j * capacity);
    }
    if (mode != Original) {
      if (ref.routes.empty()) ref.routes = ids;
      CHECK_REPLAY(ref.routes == ids);
    }
    fprintf(stderr, "%s sample %d %d %d %.6f %llu %llu %llu %llu %llu %lld %lld %llu %d %d\n",
            marker(rows), p->rank, index, mode, ms, signature(ref.state.data(), ref.state.size()),
            mode == Original ? 0ull : signature(ids.data(), ids.size()), bus, products, duration,
            lead, margin, overlap, ahead, finished);
    if (index + 1 == 2 * Modes * steps(rows)) dump_routes(p->rank, rows);
    for (auto ev : {start, stop, ready}) CUDA_CHECK(cudaEventDestroy(ev));
    queue.pop_front();
  }
}
}  // namespace

extern "C" cudaError_t __wrap_cudaGraphInstantiate(Exec* out, GraphHandle g,
                                                   unsigned long long flags) {
  CUDA_CHECK(__real_cudaGraphInstantiate(out, g, flags));
  size_t nodes = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &nodes));
  if (nodes < 1000 || nodes > 2400) return cudaSuccess;
  std::lock_guard lock(guard);
  Graph a(g);
  for (auto n : a.order)
    if (a.has(n, "hy41") && a.has(n, "embed_kernel")) {
      const int rows = params(n).gridDim.x;
      if (rows >= 1 && rows <= kRows && captures[rows] < 2) {
        plans[*out] = design(g, a, rows, flags);
        ++captures[rows];
      }
      break;
    }
  return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGraphLaunch(Exec exec, cudaStream_t stream) {
  std::lock_guard lock(guard);
  report();
  if (!plans.count(exec)) return __real_cudaGraphLaunch(exec, stream);
  auto* p = plans.at(exec).get();
  for (auto item : queue) CHECK_REPLAY(item.plan != p);
  const int rows = p->rows, index = calls[rows]++;
  const int round = index / steps(rows), pos = index % steps(rows);
  CHECK_REPLAY(round < 2 * Modes);
  // Balance predecessor modes over each group of eight positions.
  const int arm = (std::min(round, 2 * Modes - 1 - round) + pos * (pos + 1) / 2) % Modes;
  Pending r{p, index, arm};
  CUDA_CHECK(cudaEventCreate(&r.start));
  CUDA_CHECK(cudaEventCreate(&r.stop));
  CUDA_CHECK(cudaEventCreate(&r.ready));
  CUDA_CHECK(cudaEventRecord(r.start, stream));
  CUDA_CHECK(__real_cudaGraphLaunch(p->exec[arm] ? p->exec[arm] : exec, stream));
  CUDA_CHECK(cudaEventRecord(r.stop, stream));
  observe<<<1, 64, 0, stream>>>(p->slots, arm == Original ? nullptr : p->trace, p->host);
  CUDA_CHECK(cudaGetLastError());
  const int words = rows * kHidden;
  CUDA_CHECK(cudaMemcpyAsync(p->words, p->residual, 4 * words * sizeof(Word),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(p->words + 4 * words, p->hidden, words * sizeof(Word),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaEventRecord(r.ready, stream));
  queue.push_back(r);
  return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGraphExecDestroy(Exec exec) {
  std::lock_guard lock(guard);
  if (plans.count(exec)) {
    report(true);
    const int rows = plans.at(exec)->rows;
    plans.erase(exec);
    if (!--captures[rows]) {
      calls[rows] = 0;
      reference[rows].clear();
    }
  }
  return __real_cudaGraphExecDestroy(exec);
}
