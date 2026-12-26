// Four-rank Hy4.1 graph replay diagnostic. This file is linked only
// into hy41_graph_replay. The real server and its graphs stay unchanged.
// See docs/hy41_projection.md for the workload, method and interpretation.
#include "replay_payload.cuh"

namespace {
enum Pass {
  Record,
  Validate,
  Local,
  NoPrefetch,
  NoExperts,
  ReadExperts,
  Flat,
  Layer,
  Serial,
  Shaped,
  Prefetched,
  Bare,
  Passes
};
__global__ void stamp(unsigned long long* times, int i) {
  dgpp_pdl_wait();
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  times[i] = t;
}
struct Plan {
  Strip* strips = nullptr;
  Routes* routes = nullptr;
  unsigned* recorded = nullptr;
  size_t fixed_bytes = 0;
  Exec compound[2] = {};
  unsigned long long* times = nullptr;
  unsigned* observed = nullptr;
  Word* space = nullptr;
  int rows = 0, rank = -1, calls = 0;
  unsigned* errors = nullptr;
  ~Plan() {
    for (auto exec : compound)
      if (exec) __real_cudaGraphExecDestroy(exec);
    cudaFreeHost(times);
    cudaFreeHost(observed);
    cudaFreeHost(errors);
    cudaFree(space);
    cudaFree(strips);
    cudaFree(routes);
    cudaFreeHost(recorded);
  }
  size_t traffic = 0;
};
// The serving thread can differ from the warm capture thread. Track
// only the first parity pair per width to bound graph storage.
std::mutex guard;
std::unordered_map<Exec, std::unique_ptr<Plan>> plans;
std::unordered_map<int, int> tracked;
constexpr int kMaxBoundaries = 256;

std::unique_ptr<Plan> design(GraphHandle g, Graph& a, int rows) {
  auto plan = std::make_unique<Plan>();
  std::unordered_map<Node, Slice> areas;
  plan->rows = rows;
  const size_t words = size_t(rows) * 2048 * 1024;
  Word* space;
  CUDA_CHECK(cudaMalloc(&space, size_t(words) * sizeof(Word)));
  CUDA_CHECK(cudaMallocHost(&plan->errors, kMaxBoundaries * sizeof(unsigned)));
  CUDA_CHECK(cudaMallocHost(&plan->times, (Passes + 1) * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMallocHost(&plan->observed, 2 * kLayers * sizeof(unsigned)));
  std::fill_n(plan->observed, 2 * kLayers, 0u);
  plan->space = space;
  std::fill_n(plan->errors, kMaxBoundaries, 0u);
  std::vector<Node> outside, buses, prefetch, experts, pair_readers;
  Node embed = nullptr;
  size_t offset = 0;
  // Start at the embedding, whose result seeds the residual. Stop
  // before mask publication, sampling, and the single commit. Repeated
  // forward passes overwrite the same KV slots at the same positions.
  // The extra collectives in the sampler must run only in the original.
  bool active = false, found_stop = false;
  for (Node n : a.order) {
    if (a.has(n, "embed_kernel")) {
      CHECK_REPLAY(!embed);
      embed = n;
      active = true;
      auto p = params(n);
      int count = rows * 3072 * 4;
      CHECK_REPLAY(argument<int>(p, 4) == 3072);
      areas[n] = Slice{argument<Word*>(p, 3), nullptr, space, count, 0, 0, 0, plan->errors};
      offset = count;
      continue;
    }
    if (a.has(n, "stage_wait_kernel")) {
      active = false;
      found_stop = true;
    }
    if (!active) {
      outside.push_back(n);
      continue;
    }
    if (a.has(n, "l2_prefetch")) prefetch.push_back(n);
    if (a.has(n, "prefetch_routed_pair")) pair_readers.push_back(n);
    if (a.has(n, "short_expert") || a.has(n, "accum_ordered_vec_kernel")) experts.push_back(n);
    if (!a.has(n, "bus_allreduce")) continue;
    auto p = params(n);
    const int rank = argument<int>(p, 1),
              count = argument<unsigned>(p, 4) * (a.has(n, "BusTokenGraphView") ? 4 : 1);
    CHECK_REPLAY(rank >= 0 && rank < 4 && buses.size() < kMaxBoundaries - 1);
    plan->rank = rank;
    // The one-run gather passes the local count and offsets src.
    // The output pointer addresses the full, rank-ordered message.
    bool part = a.has(n, "BusTokenGraphView");
    int lo = part ? count / 4 * rank : 0, hi = part ? lo + count / 4 : count;
    if (count <= 0 || count % 8 || lo % 8 || hi % 8 || count > rows * 8192) {
      fprintf(stderr, "HY41_REPLAY invalid %s %d %d %d\n", a.names.at(n).c_str(), count, lo, hi);
      abort();
    }
    CHECK_REPLAY(argument<Word*>(p, 2) == argument<Word*>(p, 3) + lo);
    CHECK_REPLAY(offset + 2 * count <= words);
    buses.push_back(n);
    areas[n] = Slice{argument<Word*>(p, 3), space + offset, space + offset + count, count, lo, hi,
                     int(buses.size()),     plan->errors};
    offset += 2 * count;
    plan->traffic += 2 * (hi - lo);
  }
  CHECK_REPLAY(found_stop && buses.size() == 216 && experts.size() == 123 && embed &&
               !outside.empty());
  CHECK_REPLAY(pair_readers.empty() || (rows == 1 && pair_readers.size() == kLayers));
  for (size_t j = 0; j < pair_readers.size(); ++j) {
    Node r = pair_readers[j], gate = experts[3 * j], down = experts[3 * j + 1];
    const auto& inputs = a.from.at(down);
    CHECK_REPLAY(a.has(gate, "short_expert") && a.has(down, "short_expert") && inputs.size() == 2 &&
                 std::count(inputs.begin(), inputs.end(), gate) == 1 &&
                 std::count(inputs.begin(), inputs.end(), r) == 1 && a.from.at(r).size() == 1);
    Node table = a.from.at(r)[0];
    const auto& parents = a.from.at(gate);
    CHECK_REPLAY(a.has(table, "route_tables_kernel") &&
                 std::count(parents.begin(), parents.end(), table) == 1);
    auto h = params(r), g0 = params(gate);
    auto w = argument<dgpp::Bf12Matrix>(g0, 1);
    CHECK_REPLAY(h.gridDim.x == 16 && h.blockDim.x == 256 && g0.gridDim.y == 16 &&
                 w.n == 512 * 768 && w.k == 1536 && argument<const uint8_t*>(h, 0) == w.packed &&
                 argument<const dgpp::MoeTile*>(h, 1) == argument<const dgpp::MoeTile*>(g0, 3) &&
                 argument<const int*>(h, 2) == argument<const int*>(g0, 4));
  }
  std::vector<Node> body = buses;
  body.push_back(embed);
  // Expand the actual matrices into one list. Every read pass walks
  // exactly this list with a different set of launch boundaries.
  std::vector<Strip> payload;
  std::vector<Node> conditional;
  std::unordered_map<Node, Span> spans;
  std::vector<Span> layers, ordered;
  std::unordered_map<std::string, int64_t> amounts;
  int ordinal = 0;
  int last = 0;
  auto finish_layer = [&] {
    if (last != int(payload.size())) layers.push_back({last, int(payload.size()) - last});
    last = payload.size();
  };
  for (auto n : a.order) {
    const auto start = int(payload.size());
    auto slice = [&](const void* ptr, int bytes, const char* group, int tile = -1) {
      CHECK_REPLAY(ptr && !((size_t)ptr & 15) && bytes > 0 && !(bytes % 16));
      const uint4* p = (const uint4*)ptr;
      for (int off = 0; off < bytes / 16; off += 1024)
        payload.push_back(
            {p + off, tile, tile >= 0 ? bytes / 16 : std::min(1024, bytes / 16 - off)});
      if (tile < 0) amounts[group] += bytes;
    };
    auto h = params(n);
    if (a.has(n, "packed_narrow_kernel")) {
      auto g = argument<Group>(h, 0);
      CHECK_REPLAY(g.count >= 1 && g.count <= 5);
      CHECK_REPLAY(argument<int>(h, 1) == rows);
      if (argument<const int64_t*>(h, 2)) {
        CHECK_REPLAY(g.count == 2 && argument<int>(h, 3) > 200);
        conditional.push_back(n);
        g.count = 1;
      }
      for (int j = 0; j < g.count; j++)
        slice(g.p[j].w.packed, g.p[j].w.n * g.p[j].w.k * 3 / 2, "narrow");
    } else if (a.has(n, "mma_gemv_bf12_multi_kernel")) {
      auto g = argument<Multi>(h, 0);
      int k = argument<int>(h, 3);
      CHECK_REPLAY(g.count >= 1 && g.count <= 4 && k > 0 && k <= 16384);
      for (int j = 0; j < g.count; j++) slice(g.packed[j], g.n[j] * k * 3 / 2, "multi");
    } else if (a.has(n, "grouped_router_dots_kernel")) {
      slice(argument<Word*>(h, 1), 512 * 3072 * 2, "router");
    } else if (a.has(n, "absorb_narrow_kernel") || a.has(n, "vout_stage_kernel")) {
      const auto* kv = argument<const Word*>(h, 1);
      bool key = a.has(n, "absorb_narrow_kernel");
      CHECK_REPLAY(h.gridDim.y == 8 || h.gridDim.y == 16);
      for (int j = 0; j < int(h.gridDim.y); j++)
        slice(kv + (j * 448 + (key ? 0 : 192)) * 512, (key ? 192 : 256) * 512 * 2, "kv");
    } else if (a.has(n, "short_expert")) {
      int bytes = (ordinal % 2 == 0 ? 2 : 1) * 384 * 1536 * 3 / 2;
      auto w = argument<dgpp::Bf12Matrix>(h, 1);
      CHECK_REPLAY(w.packed && w.k * (long long)w.n * 3 / 2 == 512LL * bytes);
      for (int i = 0; i < rows * 16; i++) slice(w.packed, bytes, "expert", 128 * (ordinal / 2) + i);
      ordinal++;
    }
    if (start != int(payload.size())) {
      spans[n] = Span{start, int(payload.size()) - start};
      ordered.push_back(spans[n]);
    }
    // Exactly 41 routed sums stop a group. The last group holds
    // the remaining projections and the local vocabulary shard.
    if (a.has(n, "accum_ordered_vec_kernel")) finish_layer();
  }
  finish_layer();
  CHECK_REPLAY(ordinal == 82);
  CHECK_REPLAY(amounts.size() == 4 && layers.size() == kLayers + 1 && conditional.size() == 12);
  for (auto [kind, bytes] : amounts) plan->fixed_bytes += bytes;
  CUDA_CHECK(cudaMallocHost(&plan->recorded, 2 * kLayers * sizeof(unsigned)));
  std::fill_n(plan->recorded, 2 * kLayers, 0u);
  CUDA_CHECK(cudaMalloc(&plan->strips, payload.size() * sizeof(Strip)));
  CUDA_CHECK(cudaMemcpy(plan->strips, payload.data(), payload.size() * sizeof(Strip),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&plan->routes, sizeof(Routes)));

  auto clone = [&](Pass mode) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto mapped = [&](Node node) {
      Node x;
      CUDA_CHECK(cudaGraphNodeFindInClone(&x, node, t));
      return x;
    };
    auto mapall = [&](const std::vector<Node>& v) {
      std::vector<Node> r;
      for (auto n : v) r.push_back(mapped(n));
      return r;
    };
    // Keep the real control and Record intact. For all local comparisons
    // restore the pre-lookahead graph. Otherwise NoExperts still streams
    // two experts per layer and the scan-only arms have no live tables.
    if (mode != Record)
      for (auto n : pair_readers) CUDA_CHECK(cudaGraphDestroyNode(mapped(n)));
    // Flat, Layer and Serial discard the model DAG. Shaped retains
    // its edges with empty nodes between reads. Prefetched also keeps
    // the original weight lookahead. Bare measures empty nodes alone.
    if (mode >= Flat) {
      Params q{};
      q.func = (void*)scan;
      q.blockDim = dim3(128);
      auto* routes = plan->routes;
      auto issue = [&](Span range, Node replace, Node* prev) {
        Strip* st = plan->strips + range.start;
        void* args[] = {&st, &routes};
        q.kernelParams = args;
        q.gridDim = dim3(range.count);
        if (replace)
          CUDA_CHECK(cudaGraphKernelNodeSetParams(replace, &q));
        else {
          Node z;
          CUDA_CHECK(cudaGraphAddKernelNode(&z, t, *prev ? prev : nullptr, *prev ? 1 : 0, &q));
          *prev = z;
        }
      };
      if (mode == Flat || mode == Layer || mode == Serial) {
        CUDA_CHECK(cudaGraphDestroy(t));
        CUDA_CHECK(cudaGraphCreate(&t, 0));
        Node tail = nullptr;
        if (mode == Flat)
          issue(Span{0, int(payload.size())}, nullptr, &tail);
        else
          for (auto group : (mode == Layer ? layers : ordered)) issue(group, nullptr, &tail);
      } else {
        Params skip{};
        skip.func = (void*)blank;
        skip.gridDim = skip.blockDim = dim3(1);
        for (auto n : a.order) {
          if (a.has(n, "prefetch_routed_pair")) continue;
          if (mode == Prefetched && a.has(n, "l2_prefetch")) continue;
          if (mode != Bare && spans.count(n))
            issue(spans[n], mapped(n), nullptr);
          else
            CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &skip));
        }
      }
      return t;
    }
    if (mode == Validate) {
      // Capture the live tile lists before rotating the measured
      // passes. Reuse their IDs even when no router executes.
      for (auto n : conditional) {
        auto p = params(n);
        auto* err = plan->errors;
        Params q{};
        q.func = (void*)check_context;
        q.blockDim = dim3(32);
        q.gridDim = dim3(1);
        void* args[] = {p.kernelParams[2], p.kernelParams[3], &rows, &err};
        q.kernelParams = args;
        Node anchor = mapped(n), now;
        CUDA_CHECK(cudaGraphAddKernelNode(&now, t, &anchor, 1, &q));
      }
      int j = 0;
      for (auto n : experts)
        if (a.has(n, "short_expert")) {
          auto p = params(n);
          Params q{};
          q.func = (void*)note;
          q.blockDim = dim3(128);
          q.gridDim = dim3(1);
          auto* r = plan->routes->layer + j / 2;
          auto* obs = plan->recorded + j;
          void* args[] = {&r, p.kernelParams[2], p.kernelParams[3], p.kernelParams[4], &obs};
          q.kernelParams = args;
          Node anchor = mapped(n), now;
          CUDA_CHECK(cudaGraphAddKernelNode(&now, t, &anchor, 1, &q));
          for (auto z : a.to[n]) {
            auto dst = mapped(z);
            CUDA_CHECK(cudaGraphAddDependencies(t, &now, &dst, nullptr, 1));
          }
          j++;
        }
    }
    for (auto n : body) {
      Node u = mapped(n);
      if (mode == Record) {
        if (n != embed) attach<SaveSend>(t, nullptr, mapall(a.from.at(n)), {u}, areas.at(n));
        attach<SaveResult>(t, nullptr, {u}, mapall(a.to.at(n)), areas.at(n));
      } else if (mode == Validate)
        attach<CheckAndRestore>(t, u, {}, {}, areas.at(n));
      else
        attach<Restore>(t, u, {}, {}, areas.at(n));
    }
    Params skip{};
    skip.func = reinterpret_cast<void*>(blank);
    skip.gridDim = skip.blockDim = dim3(1);
    if (mode != Record) {
      for (auto n : outside) CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &skip));
      if (mode == NoPrefetch)
        for (auto n : prefetch) CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &skip));
      if (mode == NoExperts || mode == ReadExperts) {
        unsigned products = 0;
        for (auto n : experts) {
          if (mode == NoExperts || !a.has(n, "short_expert")) {
            CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &skip));
            continue;
          }
          auto p = params(n);
          auto w = argument<dgpp::Bf12Matrix>(p, 1);
          const bool gate = products % 2 == 0;
          CHECK_REPLAY(products < 2 * kLayers && w.packed && w.k == (gate ? 1536 : 384) &&
                       w.n == 512 * (gate ? 768 : 1536));
          ExpertRead read{reinterpret_cast<const uint4*>(w.packed),
                          argument<const dgpp::MoeSegment*>(p, 2),
                          argument<const dgpp::MoeTile*>(p, 3), argument<const int32_t*>(p, 4),
                          plan->observed + products++};
          static_assert(kDownBytes % kBlockBytes == 0);
          Params q{};
          q.func = reinterpret_cast<void*>(read_packed);
          q.gridDim = dim3((gate ? 2 : 1) * (kDownBytes / kBlockBytes), p.gridDim.y);
          q.blockDim = dim3(128);
          void* args[] = {&read};
          q.kernelParams = args;
          CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &q));
        }
        CHECK_REPLAY(mode == NoExperts || products == 2 * kLayers);
      }
    }
    return t;
  };
  fprintf(stderr,
          "HY41_REPLAY design rows %d rank %d bus %zu checks %zu bytes saved %zu experts %zu "
          "prefetch %zu outside %zu\n",
          rows, plan->rank, buses.size(), plan->traffic, 2 * offset, experts.size(),
          prefetch.size(), outside.size());
  // Use one launch. Enqueuing extra graphs while the first is still
  // waiting for mask publication can deadlock the publishing host.
  // Empty kernels preserve the dependency graph in each ablation.
  GraphHandle children[Passes];
  for (int i = 0; i < Passes; i++) children[i] = clone(Pass(i));
  for (int reverse = 0; reverse < 2; ++reverse) {
    GraphHandle parent;
    CUDA_CHECK(cudaGraphCreate(&parent, 0));
    Node prev = nullptr;
    for (int i = 0; i <= Passes; ++i) {
      Params p{};
      p.func = reinterpret_cast<void*>(stamp);
      p.gridDim = p.blockDim = dim3(1);
      void* args[] = {&plan->times, &i};
      p.kernelParams = args;
      Node cur;
      CUDA_CHECK(cudaGraphAddKernelNode(&cur, parent, prev ? &prev : nullptr, prev ? 1 : 0, &p));
      if (i < Passes) {
        int j = reverse && i >= Local ? Passes - 1 + Local - i : i;
        CUDA_CHECK(cudaGraphAddChildGraphNode(&prev, parent, &cur, 1, children[j]));
      }
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(&plan->compound[reverse], parent, 0));
    CUDA_CHECK(cudaGraphDestroy(parent));
  }
  for (auto c : children) CUDA_CHECK(cudaGraphDestroy(c));

  return plan;
}
struct Run {
  Plan* p;
  int call;
  cudaEvent_t start[2];
  bool reverse, record;
};
std::deque<Run> running;
void report(bool drain = false) {
  while (!running.empty()) {
    auto w = running.front();
    auto p = w.p;
    const int last = 1;
    auto status = drain ? cudaEventSynchronize(w.start[last]) : cudaEventQuery(w.start[last]);
    if (status == cudaErrorNotReady) break;
    CUDA_CHECK(status);
    unsigned errors = 0;
    if (w.record)
      for (int i = 0; i < kMaxBoundaries; i++) {
        errors += p->errors[i];
        if (p->errors[i])
          fprintf(stderr, "HY41_REPLAY mismatch rows %d call %d boundary %d groups %u\n", p->rows,
                  w.call, i, p->errors[i]);
      }
    CHECK_REPLAY(errors == 0);
    float ms[Passes] = {};
    for (int i = 0; i < last; i++)
      CUDA_CHECK(cudaEventElapsedTime(&ms[i], w.start[i], w.start[i + 1]));
    unsigned tiles = 0;
    if (w.record) {
      for (int j = 0; j < Passes; ++j) ms[j] = (p->times[j + 1] - p->times[j]) * 1e-6;
      for (unsigned j = 0; j < 2 * kLayers; j += 2) {
        const unsigned t = p->observed[j];
        CHECK_REPLAY(t >= 16 && t <= 16u * p->rows && t == p->observed[j + 1]);
        CHECK_REPLAY(p->recorded[j] == t && p->recorded[j + 1] == t);
        tiles += t;
      }
    }
    if (w.reverse) std::reverse(ms + Local, ms + Passes);
    fprintf(stderr, "HY41_REPLAY result %d %d %d %d %u %.6f %.6f %.6f %.6f %.6f %.6f %u\n", p->rank,
            p->rows, w.call, int(w.record), errors, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5],
            tiles);
    if (w.record)
      fprintf(stderr, "HY41_WEIGHTS %d %d %d %zu %.6f %.6f %.6f %.6f %.6f %.6f\n", p->rank, p->rows,
              w.call, p->fixed_bytes, ms[Flat], ms[Layer], ms[Serial], ms[Shaped], ms[Prefetched],
              ms[Bare]);
    for (int i = 0; i <= last; ++i) CUDA_CHECK(cudaEventDestroy(w.start[i]));
    running.pop_front();
  }
}
}  // namespace
extern "C" cudaError_t __wrap_cudaGraphInstantiate(Exec* output, GraphHandle g,
                                                   unsigned long long flags) {
  CUDA_CHECK(__real_cudaGraphInstantiate(output, g, flags));
  size_t size = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &size));
  if (size < 1000 || size > 2400) return cudaSuccess;
  std::lock_guard lock(guard);
  Graph a(g);
  for (auto node : a.order)
    if (a.has(node, "hy41") && a.has(node, "embed_kernel")) {
      int rows = params(node).gridDim.x;
      if ((rows == 1 || rows == 8) && tracked[rows] < 2) {
        plans[*output] = design(g, a, rows);
        ++tracked[rows];
      }
      break;
    }
  return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphLaunch(Exec x, cudaStream_t stream) {
  std::lock_guard lock(guard);
  report();
  if (!plans.count(x)) return __real_cudaGraphLaunch(x, stream);
  auto* p = plans.at(x).get();
  for (const auto& prior : running) CHECK_REPLAY(prior.p != p);
  int call = p->calls++;
  bool on = call % 4 >= 1 && call % 4 <= 2;
  Run w{p, call, {}, bool(call % 2), on};
  auto mark = [&](int i) {
    CUDA_CHECK(cudaEventCreate(&w.start[i]));
    CUDA_CHECK(cudaEventRecord(w.start[i], stream));
  };
  mark(0);
  CUDA_CHECK(__real_cudaGraphLaunch(on ? p->compound[w.reverse] : x, stream));
  mark(1);
  running.push_back(w);
  return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaGraphExecDestroy(cudaGraphExec_t x) {
  std::lock_guard lock(guard);
  if (plans.count(x)) {
    report(true);
    --tracked[plans.at(x)->rows];
    plans.erase(x);
  }
  return __real_cudaGraphExecDestroy(x);
}
