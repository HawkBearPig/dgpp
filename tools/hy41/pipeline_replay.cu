// Live TP4 scheduling experiment. Repeating a fixed workload supplies
// advance knowledge of every expert input. The original collectives,
// sampler and KV path run on every pass. This binary is diagnostic only.
#include "net/bus_kernel.hpp"
#include "replay_graph.cuh"

namespace {
constexpr int kWidth = 1536;
constexpr int kRows = 8;
constexpr int kTopK = 16;
constexpr int kSlots = kRows * kTopK;
constexpr int kExperts = 512;
constexpr int kVectors = kWidth / 8;
enum Mode { Record = -1, Normal, Unrestricted, Paced, Late, Omit, Modes };
struct alignas(16) Routed {
  Word x[kRows * kWidth];
  dgpp::MoeSegment segments[kExperts + 1];
  dgpp::MoeTile tiles[kSlots];
  int count, gather[kSlots], ids[kSlots], slots[kSlots];
  float weights[kSlots];
  int64_t pos[kRows];
  alignas(16) Word result[kRows * kWidth];
  Word expected[kRows * kWidth];
};
struct LocalView {
  const Word* x;
  const dgpp::MoeSegment* segments;
  const dgpp::MoeTile* tiles;
  const int *count, *gather, *ids, *slots;
  const float* weights;
  const int64_t* pos;
  Word* expect;
  Word* observed;
};
struct alignas(16) Branch {
  Word act[kSlots * 384];
  float partial[kSlots * 1536];
  Routed layers[kLayers];
};
__global__ void save_inputs(LocalView in, Routed* r, int rows) {
  dgpp_pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = *in.count;
  if (n < kTopK || n > rows * kTopK) asm volatile("trap;");
  if (i == 0) r->count = n;
  if (i < rows * kWidth / 8)
    reinterpret_cast<uint4*>(r->x)[i] = reinterpret_cast<const uint4*>(in.x)[i];
  if (i < rows * kTopK) {
    in.observed[i] = in.ids[i];
    r->ids[i] = in.ids[i];
    r->slots[i] = in.slots[i];
    r->weights[i] = in.weights[i];
    r->gather[i] = in.gather[i];
  }
  if (i < rows) r->pos[i] = in.pos ? in.pos[i] : 0;
  if (i < n) {
    const auto tile = in.tiles[i];
    r->tiles[i] = tile;
    r->segments[tile.seg] = in.segments[tile.seg];
  }
}
__device__ __forceinline__ bool differ(uint4 a, uint4 b) {
  return (a.x ^ b.x) | (a.y ^ b.y) | (a.z ^ b.z) | (a.w ^ b.w);
}
__global__ void publish(LocalView in, Routed* r, int rows, int mode, unsigned* errors) {
  dgpp_pdl_wait();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // Request admission can permute the eight slots on each repetition.
  // The first eight BF16 words identify a candidate. Check every word,
  // the position, all 16 assignments and both table inverses afterwards.
  __shared__ int order[kRows];
  if (threadIdx.x < rows) {
    const int x = threadIdx.x;
    int mapped = x;
    if (mode != Record) {
      auto tag = reinterpret_cast<const uint4*>(in.x)[kVectors * x];
      int matches = 0;
      for (int k = 0; k < rows; k++) {
        if (!differ(tag, reinterpret_cast<uint4*>(r->x)[kVectors * k])) {
          mapped = k;
          matches++;
        }
      }
      if (matches != 1 || r->pos[mapped] != (in.pos ? in.pos[x] : 0)) atomicAdd(errors, 1u);
    }
    order[x] = mapped;
  }
  __syncthreads();
  if (i >= rows * kVectors) return;
  int j = order[i / kVectors] * kVectors + i % kVectors;
  auto* values = reinterpret_cast<uint4*>(r->result);
  auto* saved = reinterpret_cast<uint4*>(r->expected);
  auto v = mode == Omit ? saved[j] : values[mode <= Normal ? i : j];
  if (mode == Record) {
    // Poison the destination in the recording. A product that failed
    // to write a vector would otherwise compare equal to its own input.
    saved[i] = v;
    values[i] = make_uint4(~v.x, ~v.y, ~v.z, ~v.w);
  } else {
    bool mismatch = differ(v, saved[j]);
    mismatch |=
        differ(reinterpret_cast<const uint4*>(in.x)[i], reinterpret_cast<const uint4*>(r->x)[j]);
    if (i == 0) {
      mismatch |= r->count != *in.count;
      unsigned bits = 0;
      for (int k = 0; k < rows; k++) bits |= 1u << order[k];
      mismatch |= bits != ((1u << rows) - 1);
    }
    if (i < rows * kTopK) {
      const int slot = order[i / kTopK] * kTopK + i % kTopK;
      const int expert = r->ids[slot], a = r->slots[slot], b = in.slots[i];
      bool bad = expert != in.ids[i] || unsigned(expert) >= kExperts ||
                 __float_as_uint(r->weights[slot]) != __float_as_uint(in.weights[i]);
      if (!bad) {
        const auto group = r->segments[expert];
        bad = unsigned(a - group.row0) >= unsigned(group.rows) ||
              unsigned(b - group.row0) >= unsigned(group.rows) ||
              r->gather[a] != order[i / kTopK] || in.gather[b] != i / kTopK;
      }
      mismatch |= bad;
    }
    if (i < r->count) {
      auto t = r->tiles[i], u = in.tiles[i];
      auto a = r->segments[t.seg], b = in.segments[t.seg];
      mismatch |= (u.seg != t.seg || u.m0 != t.m0 || a.expert != b.expert || a.rows != b.rows ||
                   a.row0 != b.row0);
    }
    if (mismatch) atomicAdd(errors, 1u);
  }
  reinterpret_cast<uint4*>(in.expect)[i] = v;
}
struct Plan {
  int rank = -1, rows;
  Exec exec[Modes + 1] = {};
  std::vector<dgpp::net::BusAllReduceCtl*> cells;
  Branch* branch = nullptr;
  unsigned* errors = nullptr;
  Word* observed = nullptr;
  ~Plan() {
    for (auto e : exec)
      if (e) __real_cudaGraphExecDestroy(e);
    cudaFree(branch);
    cudaFreeHost(errors);
    cudaFreeHost(observed);
  }
};
std::mutex guard;
std::unordered_map<Exec, std::unique_ptr<Plan>> plans;
int counts[9] = {}, inst[9] = {};
Branch* bank[9] = {};
int length(int rows) {
  return rows == 1 ? 99 : 47;
}
std::unique_ptr<Plan> design(GraphHandle g, Graph& a, int rows, unsigned long long flags) {
  auto p = std::make_unique<Plan>();
  p->rows = rows;
  // Both graph parities replay the same recording. The odd sequence
  // length changes parity between repetitions.
  if (!bank[rows]) CUDA_CHECK(cudaMalloc(&bank[rows], length(rows) * sizeof(Branch)));
  CUDA_CHECK(cudaMalloc(&p->branch, sizeof(Branch)));
  CUDA_CHECK(cudaMallocHost(&p->errors, kLayers * sizeof(unsigned)));
  std::fill_n(p->errors, kLayers, 0u);
  CUDA_CHECK(cudaMallocHost(&p->observed, kLayers * kSlots * sizeof(Word)));
  std::vector<Node> buses, experts, readers;
  for (auto n : a.order) {
    if (a.has(n, "bus_allreduce")) {
      auto h = params(n);
      p->rank = argument<int>(h, 1);
      p->cells.push_back(argument<dgpp::net::BusAllReduceCtl*>(h, 5));
      buses.push_back(n);
    }
    if (a.has(n, "short_expert") || a.has(n, "accum_ordered_vec_kernel")) experts.push_back(n);
    if (a.has(n, "prefetch_routed_pair")) readers.push_back(n);
  }
  CHECK_REPLAY(buses.size() == 217 && experts.size() == 3 * kLayers);
  CHECK_REPLAY(readers.empty() || (rows == 1 && readers.size() == kLayers));
  for (int mode = Record; mode < Modes; ++mode) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto mapped = [&](Node n) {
      Node x;
      CUDA_CHECK(cudaGraphNodeFindInClone(&x, n, t));
      return x;
    };
    auto link = [&](Node x, Node y) {
      CUDA_CHECK(cudaGraphAddDependencies(t, &x, &y, nullptr, 1));
    };
    Node prev = nullptr;
    for (unsigned j = 0; j < kLayers; j++) {
      Node gate = experts[j * 3], down = experts[j * 3 + 1], add = experts[j * 3 + 2],
           end = nullptr;
      CHECK_REPLAY(a.has(gate, "short_expert") && a.has(down, "short_expert") &&
                   a.has(add, "accum_ordered_vec_kernel"));
      for (auto c : a.to.at(add))
        if (a.has(c, "bus_allreduce")) end = c;
      CHECK_REPLAY(end);
      int bi = std::find(buses.begin(), buses.end(), end) - buses.begin();
      CHECK_REPLAY(bi >= 5 && bi < 216);
      CHECK_REPLAY(argument<unsigned>(params(end), 4) == static_cast<unsigned>(rows) * kWidth);
      CHECK_REPLAY(argument<unsigned>(params(buses[bi - 2]), 4) ==
                   static_cast<unsigned>(rows) * 3072);
      CHECK_REPLAY(a.has(buses[bi - 1], "BusTokenGraphView"));
      auto g0 = params(gate), g1 = params(down), sum = params(add);
      CHECK_REPLAY(argument<dgpp::Bf12Matrix>(g0, 1).k == 1536);
      CHECK_REPLAY(argument<dgpp::Bf12Matrix>(g1, 1).k == 384);
      CHECK_REPLAY(argument<int>(sum, 7) == kWidth);
      CHECK_REPLAY(argument<Word*>(sum, 0) == argument<Word*>(params(end), 2));
      LocalView in{argument<const Word*>(g0, 0),
                   argument<const dgpp::MoeSegment*>(g0, 2),
                   argument<const dgpp::MoeTile*>(g0, 3),
                   argument<const int*>(g0, 4),
                   argument<const int*>(g0, 5),
                   argument<const int*>(sum, 4),
                   argument<const int*>(sum, 3),
                   argument<const float*>(sum, 5),
                   argument<const int64_t*>(sum, 8),
                   argument<Word*>(sum, 0),
                   p->observed + kSlots * j};
      auto* b = p->branch;
      auto* place = &b->layers[j];
      Node first = mapped(gate), last = mapped(add);
      std::vector<Node> parents;
      for (auto n : a.from[gate]) parents.push_back(mapped(n));
      Params h{};
      h.blockDim = dim3(128);
      h.gridDim = dim3((rows * kWidth + 1023) / 1024);
      if (mode == Record) {
        h.func = (void*)save_inputs;
        void* args[] = {&in, &place, &rows};
        h.kernelParams = args;
        Node copy;
        CUDA_CHECK(cudaGraphAddKernelNode(&copy, t, parents.data(), parents.size(), &h));
        link(copy, first);
      }
      auto* errors = p->errors + j;
      void* args[] = {&in, &place, &rows, &mode, &errors};
      h.func = (void*)publish;
      h.kernelParams = args;
      Node pub;
      CUDA_CHECK(cudaGraphAddKernelNode(&pub, t, &last, 1, &h));
      for (auto n : a.to[add]) link(pub, mapped(n));
      // The publisher waits for the original producers in every
      // mode. Only the three expert nodes move onto the new branch.
      // Reuse activation and partial storage after the previous sum.
      bool detached = mode > Normal && mode < Omit;
      if (!readers.empty()) {
        Node r = readers[j], reader = mapped(r);
        auto q = params(r);
        const auto w = argument<dgpp::Bf12Matrix>(g0, 1);
        CHECK_REPLAY(q.gridDim.x == 16 && q.blockDim.x == 256 && g0.gridDim.y == kTopK &&
                     w.n == kExperts * 768 && argument<const uint8_t*>(q, 0) == w.packed &&
                     argument<const dgpp::MoeTile*>(q, 1) == in.tiles &&
                     argument<const int*>(q, 2) == in.count);
        CHECK_REPLAY(a.from.at(r).size() == 1 && a.from.at(down).size() == 2);
        Node table = a.from.at(r)[0];
        CHECK_REPLAY(a.has(table, "route_tables_kernel") &&
                     std::count(parents.begin(), parents.end(), mapped(table)) == 1);
        if (detached) {
          // Keep the live reader on its original route table. Move its
          // join to publication so it protects the mutable tile list
          // without pinning the recorded down product to the live router.
          Node second = mapped(down), deps[2];
          cudaGraphEdgeData data[2]{};
          size_t count = 2;
          CUDA_CHECK(cudaGraphNodeGetDependencies(second, deps, data, &count));
          const int i = deps[0] == reader ? 0 : 1;
          CHECK_REPLAY(count == 2 && deps[i] == reader && deps[1 - i] == first);
          CUDA_CHECK(cudaGraphRemoveDependencies(t, &reader, &second, &data[i], 1));
          link(reader, pub);
        } else if (mode == Omit) {
          // Omitting the product must also omit its early weight reads.
          CUDA_CHECK(cudaGraphDestroyNode(reader));
        }
      }
      if (detached) {
        size_t num = parents.size();
        std::vector<cudaGraphEdgeData> edges(num);
        CUDA_CHECK(cudaGraphNodeGetDependencies(first, parents.data(), edges.data(), &num));
        for (size_t i = 0; i < num; ++i) {
          CUDA_CHECK(cudaGraphRemoveDependencies(t, &parents[i], &first, &edges[i], 1));
          link(parents[i], pub);
        }
        if (prev) link(prev, first);
        // Two earlier is the same layer's attention reduction. Five
        // earlier permits nearly one layer of lookahead, less at Engram.
        if (mode == Paced) link(mapped(buses[bi - 5]), first);
        if (mode == Late) link(mapped(buses[bi - 2]), first);
      }
      prev = last;
      // Both short_expert specializations and the ordered sum use
      // nine arguments. Keep the original matrix, clamp and stride.
      for (int part = 0; part < 3; part++) {
        Node n = experts[j * 3 + part], dst = mapped(n);
        if (mode == Omit) {
          Params skip{};
          skip.func = (void*)blank;
          skip.gridDim = skip.blockDim = dim3(1);
          CUDA_CHECK(cudaGraphKernelNodeSetParams(dst, &skip));
          continue;
        }
        if (!detached && part != 2) continue;
        auto& l = *place;
        auto q = params(n);
        void* k[9];
        for (int i = 0; i < 9; i++) k[i] = q.kernelParams[i];
        auto* seg = l.segments;
        auto* tile = l.tiles;
        auto* cnt = &l.count;
        auto* inp = l.x;
        auto* act = b->act;
        auto* tmp = b->partial;
        auto* result = l.result;
        auto* ids = l.ids;
        auto* slots = l.slots;
        auto* prob = l.weights;
        auto* gather = l.gather;
        auto* pos = l.pos;
        if (part < 2) {
          k[2] = &seg;
          k[3] = &tile;
          k[4] = &cnt;
          if (part == 0) {
            k[0] = &inp;
            k[5] = &gather;
            k[6] = &act;
          } else {
            k[0] = &act;
            k[7] = &tmp;
          }
        } else {
          k[0] = &result;
          if (detached) {
            k[1] = &tmp;
            k[3] = &slots;
            k[4] = &ids;
            k[5] = &prob;
            k[8] = &pos;
          }
        }
        q.kernelParams = k;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(dst, &q));
      }
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(&p->exec[mode + 1], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
  return p;
}

// One outstanding launch per parity. Read mapped host data only after its event.
struct Log {
  Plan* p;
  int index, mode;
  cudaEvent_t a, b;
};
std::deque<Log> pending;
void report(bool drain = false) {
  while (!pending.empty()) {
    auto item = pending.front();
    auto* p = item.p;
    auto st = drain ? cudaEventSynchronize(item.b) : cudaEventQuery(item.b);
    if (st == cudaErrorNotReady) break;
    CUDA_CHECK(st);
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, item.a, item.b));
    // The full event span includes any work moved ahead of the
    // first collective. Keep the inner interval for cross-checks.
    auto first = p->cells[1]->gt_start;
    auto last = p->cells.back()->gt_start;
    fprintf(stderr, "HY41_PIPE time %d %d %d %d %.6f %.6f\n", p->rank, p->rows, item.index,
            item.mode, ms, last > first && first ? (last - first) * 1e-6 : 0.);
    for (unsigned j = 0; j < kLayers; j++)
      if (p->errors[j]) {
        fprintf(stderr, "HY41_PIPE mismatch %d %d %d %d layer %u errors %u\n", p->rank, p->rows,
                item.index, item.mode, j, p->errors[j]);
        abort();
      }
    if (item.mode == Record) {
      std::string ids;
      for (unsigned j = 0; j < kLayers; j++)
        for (int k = 0; k < p->rows * kTopK; k++)
          ids += " " + std::to_string(p->observed[kSlots * j + k]);
      fprintf(stderr, "HY41_PIPE routes %d %d %d%s\n", p->rank, p->rows, item.index, ids.c_str());
    }
    CUDA_CHECK(cudaEventDestroy(item.a));
    CUDA_CHECK(cudaEventDestroy(item.b));
    pending.pop_front();
  }
}
}  // namespace
extern "C" cudaError_t __wrap_cudaGraphInstantiate(Exec* output, GraphHandle g,
                                                   unsigned long long flags) {
  CUDA_CHECK(__real_cudaGraphInstantiate(output, g, flags));
  size_t size = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &size));
  if (size < 1400 || size > 1950) return cudaSuccess;
  std::lock_guard<std::mutex> lock(guard);
  Graph a(g);
  for (auto node : a.order)
    if (a.has(node, "hy41") && a.has(node, "embed_kernel")) {
      int rows = params(node).gridDim.x;
      if ((rows == 1 || rows == kRows) && inst[rows] < 2) {
        plans[*output] = design(g, a, rows, flags);
        ++inst[rows];
      }
      break;
    }
  return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphLaunch(Exec x, cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(guard);
  report();
  if (!plans.count(x)) return __real_cudaGraphLaunch(x, stream);
  auto* p = plans.at(x).get();
  for (const auto& run : pending) CHECK_REPLAY(run.p != p);
  int rows = p->rows, step = counts[rows]++, n = length(rows);
  int round = step / n - 1, pos = step % n;
  // First record, then rotate by token position and reverse the run
  // order for the second half. Never reuse recordings for a new workload.
  CHECK_REPLAY(round < 2 * Modes);
  int mode = round < 0 ? Record : ((round < Modes ? round : 2 * Modes - 1 - round) + pos) % Modes;
  if (mode != Record)
    CUDA_CHECK(cudaMemcpyAsync(p->branch, bank[rows] + pos, sizeof(Branch),
                               cudaMemcpyDeviceToDevice, stream));
  Log item{p, step, mode};
  CUDA_CHECK(cudaEventCreate(&item.a));
  CUDA_CHECK(cudaEventCreate(&item.b));
  CUDA_CHECK(cudaEventRecord(item.a, stream));
  CUDA_CHECK(__real_cudaGraphLaunch(p->exec[mode + 1], stream));
  CUDA_CHECK(cudaEventRecord(item.b, stream));
  if (mode == Record)
    CUDA_CHECK(cudaMemcpyAsync(bank[rows] + pos, p->branch, sizeof(Branch),
                               cudaMemcpyDeviceToDevice, stream));
  pending.push_back(item);
  return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphExecDestroy(Exec x) {
  std::lock_guard<std::mutex> lock(guard);
  if (plans.count(x)) {
    report(true);
    const int rows = plans.at(x)->rows;
    plans.erase(x);
    if (--inst[rows] == 0) {
      CUDA_CHECK(cudaFree(bank[rows]));
      bank[rows] = nullptr;
      counts[rows] = 0;
    }
  }
  return __real_cudaGraphExecDestroy(x);
}
