// TP4 short-context diagnostic. Repeat an identical cold burst nineteen
// times per width, or 31 times at one row for the wait experiment.
// With DFly, condition on one cold 100-token code burst before recording
// and repeating it. These diagnostics cannot serve new prompts.
#include "replay_payload.cuh"

namespace {
// The first run records local contributions and deliveries. Each following
// sweep compares the original graph with all eight combinations of three
// interventions. Reversing order and rotating by position balances time
// and route changes across the comparisons.
constexpr int total = 216;
constexpr int Record = -1, Normal = 0;
constexpr int Fixed = 1, Experts = 2, Release = 4;
enum Family { Low, Attention, Input, Latent, Output, Other, Families };
#ifdef DGPP_HY41_WAIT_REPLAY
constexpr bool by_family = true;
#else
constexpr bool by_family = false;
#endif
// Keep all computation live. Compare a release on its own (3..8)
// and the same release after all the others have gone (9..14).
constexpr int Modes = by_family ? 3 + 2 * Families : 9;
#ifdef DGPP_HY41_SPEC_WAIT
constexpr bool speculative = true;
#else
constexpr bool speculative = false;
#endif
// One request advances by 1–4 tokens per step. Index by step in the
// request, independently of which scalar graph the scheduler selected.
const int kSteps = speculative ? scalar_burst_steps() : 0;
// Space for both the contribution and the delivery at all 216 target exchanges.
constexpr int kWordsPerRow = 1068288;
int recorded_width[kMaxBurstSteps]{};
__global__ void save_position(const int64_t* src, int64_t* dst) {
  *dst = *src;
}
bool needs_delivery(int mode, Family group) {
  if (mode == 1) return true;
  if (mode == 2) return false;
  return mode < 3 + Families ? group != mode - 3 : group == mode - 3 - Families;
}
struct Buffer {
  Word* ptr = nullptr;
  size_t words = 0;
  void init(size_t n) {
    CHECK_REPLAY(!ptr && n);
    CUDA_CHECK(cudaMalloc(&ptr, n * 2));
    words = n;
  }
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
};
struct Bank {
  Buffer tape;
};
std::shared_ptr<Bank> bank[9];
struct Plan {
  int rows, rank;
  const int64_t* cursor = nullptr;
  int64_t* positions = nullptr;
  Exec exec[Modes + 1] = {};
  std::shared_ptr<Bank> ref;
  Buffer tape, received;
  unsigned* errors;
  Slice* table;
  Strip* strips = nullptr;
  ~Plan() {
    if (positions) cudaFreeHost(positions);
    for (auto h : exec)
      if (h) __real_cudaGraphExecDestroy(h);
    cudaFree(strips);
    cudaFree(table);
    cudaFreeHost(errors);
  }
};
__global__ void validate(Slice* table, const Word* inbox, const Word* tape) {
  int j = blockIdx.y;
  auto s = table[j];
  const Word* dst = inbox + (s.delivered - tape);
  for (int u = (blockIdx.x * blockDim.x + threadIdx.x) * 8; u < s.count;
       u += gridDim.x * blockDim.x * 8) {
    auto a = *reinterpret_cast<const uint4*>(s.delivered + u);
    auto b = *reinterpret_cast<const uint4*>(dst + u);
    if (((a.x ^ b.x) | (a.y ^ b.y) | (a.z ^ b.z) | (a.w ^ b.w)) != 0)
      atomicOr(&s.errors[j], 0x80000000u);
  }
}
std::mutex guard;
std::unordered_map<Exec, std::unique_ptr<Plan>> plans;
int counts[9] = {}, inst[9] = {};
int length(int rows) {
  if (speculative) return kSteps;
  return rows == 1 ? 99 : 47;
}
std::unique_ptr<Plan> design(GraphHandle g, Graph& a, int width, unsigned long long flags) {
  auto p = std::make_unique<Plan>();
  p->rows = width;
  std::vector<Node> buses;
  std::vector<int> shape;
  int words = 0;
  for (Node n : a.order)
    if (a.has(n, "bus_allreduce")) {
      auto h = params(n);
      int rank = argument<int>(h, 1);
      CHECK_REPLAY(rank >= 0 && rank < 4 && (buses.empty() || rank == p->rank));
      p->rank = rank;
      int count = argument<unsigned>(h, 4);
      if (a.has(n, "BusTokenGraphView")) count *= -4;
      CHECK_REPLAY(int(buses.size()) >= total || count % width == 0);
      shape.push_back(count / width);
      if (int(buses.size()) < total) words += 2 * abs(count);
      buses.push_back(n);
    }
  CHECK_REPLAY(buses.size() == total + (speculative ? 23 : 1) && words > 0 &&
               words <= width * 1200000);
  if (speculative) {
    CHECK_REPLAY(words == width * kWordsPerRow);
    CUDA_CHECK(cudaMallocHost(&p->positions, 2 * kSteps * (1 + 2 * Modes) * sizeof(int64_t)));
  }
  auto& storage = bank[speculative ? 0 : width];
  const size_t capacity = size_t(length(width)) * (speculative ? 4 * kWordsPerRow : words);
  if (!storage) {
    storage = std::make_shared<Bank>();
    storage->tape.init(capacity);
  }
  p->ref = storage;
  CHECK_REPLAY(p->ref->tape.words == capacity);
  p->tape.init(words);
  p->received.init(words);
  CUDA_CHECK(cudaMemset(p->tape.ptr, 0, words * 2));
  CUDA_CHECK(cudaMallocHost(&p->errors, total * sizeof(unsigned)));
  std::fill_n(p->errors, total, 0u);
  int offset = 0;
  Slice subsets[total];
  int owner[total] = {};
  Family family[total];
  std::fill_n(family, total, Other);
  int early = 0, ff = 0;
  for (int j = 0; j < total; j++) {
    auto h = params(buses[j]);
    int n = abs(shape[j]) * width;
    int start = shape[j] < 0 ? n * p->rank / 4 : 0;
    int stop = shape[j] < 0 ? start + n / 4 : n;
    auto dst = argument<Word*>(h, 3);
    CHECK_REPLAY(n > 0 && n % 8 == 0 && start % 8 == 0 && stop % 8 == 0 &&
                 argument<Word*>(h, 2) == dst + start);
    subsets[j] = {dst,      p->tape.ptr + offset, p->tape.ptr + offset + n, n, start, stop, j,
                  p->errors};
    if (shape[j] == -1728 || shape[j] == -1600) {
      CHECK_REPLAY(j + 1 < total && shape[j + 1] == 3072);
      owner[j] = owner[j + 1] = Fixed;
      family[j] = Low;
      family[j + 1] = Attention;
      early += 2;
    }
    // Only the latent reduction in the routed triplet follows both a
    // 3072-wide attention reduction and a 3072-wide input gather.
    if (j >= 2 && j + 1 < total && shape[j] == 1536 && shape[j - 1] == -3072 &&
        shape[j + 1] == -3072 && shape[j - 2] == 3072) {
      owner[j - 1] = owner[j + 1] = Fixed;
      owner[j] = Experts;
      family[j - 1] = Input;
      family[j] = Latent;
      family[j + 1] = Output;
      ++ff;
    }
    offset += 2 * n;
  }
  CHECK_REPLAY(offset == words && early == 84 && ff == 41);
  for (int f = 0; f < Families; ++f)
    CHECK_REPLAY(std::count(family, family + total, f) == (f < Input ? 42 : f < Other ? 41 : 9));
  CUDA_CHECK(cudaMalloc(&p->table, sizeof(subsets)));
  CUDA_CHECK(cudaMemcpy(p->table, subsets, sizeof(subsets), cudaMemcpyHostToDevice));

  // Original packed addresses, including the 1536-wide tail of the paired
  // output. Keep the router, hyper-connections, page writes, Engram,
  // first dense layer, vocabulary, sampling and prefetches live.
  std::vector<Strip> payload;
  size_t bytes = 0;
  std::unordered_map<Node, Span> spans;
  std::vector<Node> skip, experts, sums, conditional;
  // Wait replay with DFly keeps all products live. Only dependencies
  // at the 216 target exchanges change, so it needs no weight strips.
  if (!speculative) {
    int layers = 0;
    bool attention = false;
    for (auto n : a.order) {
      auto h = params(n);
      int start = payload.size();
      auto add = [&](const void* ptr, int length) {
        CHECK_REPLAY(ptr && !(size_t(ptr) & 15) && length > 0 && !(length % 16));
        for (int i = 0; i < length / 16; i += 1024)
          payload.push_back({(const uint4*)ptr + i, -1, std::min(length / 16 - i, 1024)});
        bytes += length;
      };
      if (a.has(n, "short_expert")) experts.push_back(n);
      if (a.has(n, "accum_ordered_vec_kernel")) sums.push_back(n);
      if (a.has(n, "packed_narrow_kernel")) {
        auto group = argument<Group>(h, 0);
        CHECK_REPLAY(group.count >= 1 && group.count <= 5 && argument<int>(h, 1) == width);
        int k = group.p[0].w.k, out = group.p[0].w.n;
        if (k == 3072 && out == 256) {
          CHECK_REPLAY(!attention && (group.count == 2 || group.count == 4));
          attention = true;
        }
        bool side = (k == 3072 && out == 384 && group.count == 3) ||
                    (k == 1536 && out == 768 && group.count == 2);
        if (argument<const int64_t*>(h, 2)) {
          CHECK_REPLAY(group.count == 2 && argument<int>(h, 3) > 200);
          conditional.push_back(n);
          group.count = 1;
        }
        if (attention || side) {
          CHECK_REPLAY(side != attention);
          for (int i = 0; i < group.count; i++) {
            auto w = group.p[i].w;
            add(w.packed, w.n * w.k * 3 / 2);
          }
        }
        if (attention && out == 3072) {
          attention = false;
          layers++;
        }
      } else if (a.has(n, "absorb_narrow_kernel") || a.has(n, "vout_stage_kernel")) {
        const auto* kv = argument<const Word*>(h, 1);
        bool key = a.has(n, "absorb_narrow_kernel");
        CHECK_REPLAY(attention && (h.gridDim.y == 8 || h.gridDim.y == 16));
        for (int j = 0; j < int(h.gridDim.y); j++)
          add(kv + (j * 448 + (key ? 0 : 192)) * 512, (key ? 192 : 256) * 512 * 2);
      } else if (a.has(n, "hy41") && (a.has(n, "rotate_queries_kernel") || a.has(n, "mla_kernel") ||
                                      a.has(n, "merge_kernel"))) {
        skip.push_back(n);
      }
      if (int(payload.size()) > start) spans[n] = Span{start, int(payload.size()) - start};
    }
    CHECK_REPLAY(!attention && layers == 42 && spans.size() == 334 && skip.size() == 126 &&
                 bytes == 2292498432ULL);
    CHECK_REPLAY(experts.size() == 82 && sums.size() == 41 && conditional.size() == 12);
    CUDA_CHECK(cudaMalloc(&p->strips, payload.size() * sizeof(Strip)));
    CUDA_CHECK(cudaMemcpy(p->strips, payload.data(), payload.size() * sizeof(Strip),
                          cudaMemcpyHostToDevice));
  }
  fprintf(stderr, "HY41_LAYER layout %d %d %zu %zu %zu %d\n", p->rank, width, bytes, spans.size(),
          experts.size(), words);
  for (int mode = Record; mode < Modes; mode++) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto mapped = [&](Node n) {
      Node x;
      CUDA_CHECK(cudaGraphNodeFindInClone(&x, n, t));
      return x;
    };
    auto mapall = [&](const std::vector<Node>& list) {
      std::vector<Node> v;
      for (auto n : list) v.push_back(mapped(n));
      return v;
    };
    auto link = [&](Node x, Node y) {
      CUDA_CHECK(cudaGraphAddDependencies(t, &x, &y, nullptr, 1));
    };

    int mask = mode > Normal && !by_family ? mode - 1 : 0;
    if (mode == Record)
      for (Node n : conditional) {
        auto h = params(n);
        Params q{};
        q.func = (void*)check_context;
        q.blockDim = dim3(32);
        q.gridDim = dim3(1);
        void* args[] = {h.kernelParams[2], h.kernelParams[3], &width, &p->errors};
        q.kernelParams = args;
        Node anchor = mapped(n), now;
        CUDA_CHECK(cudaGraphAddKernelNode(&now, t, &anchor, 1, &q));
      }
    Params empty{};
    empty.func = (void*)blank;
    empty.blockDim = empty.gridDim = dim3(1);
    if (mask & Fixed) {
      for (auto n : skip) CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &empty));
      for (auto [n, range] : spans) {
        Strip* begin = p->strips + range.start;
        Routes* routes = nullptr;
        void* args[] = {&begin, &routes};
        Params q{};
        q.func = (void*)scan;
        q.gridDim = dim3(range.count);
        q.blockDim = dim3(128);
        q.kernelParams = args;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &q));
      }
    }
    if (mask & Experts) {
      for (auto n : sums) CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &empty));
      for (auto n : experts) {
        auto h = params(n);
        auto w = argument<dgpp::Bf12Matrix>(h, 1);
        bool gate = w.k == 1536;
        CHECK_REPLAY((gate || w.k == 384) && w.n == 512 * (gate ? 768 : 1536));
        ExpertRead read{
            reinterpret_cast<const uint4*>(w.packed), argument<const dgpp::MoeSegment*>(h, 2),
            argument<const dgpp::MoeTile*>(h, 3), argument<const int32_t*>(h, 4), nullptr};
        Params q{};
        q.func = (void*)read_packed;
        q.gridDim = dim3((gate ? 2 : 1) * (kDownBytes / kBlockBytes), h.gridDim.y);
        q.blockDim = dim3(128);
        void* args[] = {&read};
        q.kernelParams = args;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &q));
      }
    }
    Node prior = nullptr;
    if (mode != Normal)
      for (int j = 0; j < total; j++) {
        auto original = buses[j];
        auto model = mapped(original);
        auto s = subsets[j];
        if (mode == Record) {
          attach<SaveSend>(t, nullptr, mapall(a.from.at(original)), {model}, s);
          attach<SaveResult>(t, nullptr, {model}, mapall(a.to.at(original)), s);
          continue;
        }
        // A skipped producer sends its recorded contribution. Otherwise
        // require a bitwise match and use the current producer. A consumer
        // can only leave early when it has a saved delivery to read.
        auto h = params(original);
        void* args[8];
        for (int k = 0; k < 8; k++) args[k] = h.kernelParams[k];
        Word* sender = s.sent + s.first;
        Word* landing = p->received.ptr + (s.delivered - p->tape.ptr);
        args[2] = &sender;
        args[3] = &landing;
        h.kernelParams = args;
        std::vector<Node> parents = {model};
        if (prior) parents.push_back(prior);
        Node wire;
        CUDA_CHECK(cudaGraphAddKernelNode(&wire, t, parents.data(), parents.size(), &h));
        prior = wire;
        if (owner[j] & mask)
          attach<Restore>(t, model, {}, {}, s);
        else
          attach<ForwardAndRestore>(t, model, {}, {}, s);
        bool wait = by_family ? needs_delivery(mode, family[j]) : !(mask & Release);
        if (wait)
          for (auto v : a.to.at(original)) link(wire, mapped(v));
      }
    // The verifier must see all sends complete before it can advance
    // the cursor and launch the next draft.
    if (prior) link(prior, mapped(buses[total]));
    CUDA_CHECK(__real_cudaGraphInstantiate(&p->exec[mode + 1], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
  return p;
}
struct Entry {
  Plan* p;
  int step, arm;
  cudaEvent_t start, stop, ready;
};
std::deque<Entry> pending;
void report(bool drain = false) {
  while (!pending.empty()) {
    auto [p, i, k, begin, end, ready] = pending.front();
    auto st = drain ? cudaEventSynchronize(ready) : cudaEventQuery(ready);
    if (st == cudaErrorNotReady) break;
    CUDA_CHECK(st);
    float elapsed;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    int failures = 0, first = -1;
    for (int j = 0; j < total; j++)
      if (p->errors[j]) {
        failures++;
        if (first < 0) first = j;
      }

    if (speculative)
      fprintf(stderr, "HY41_WAIT %d %d %d %d %ld %ld %.6f %d %d %u\n", p->rank, p->rows, i, k,
              p->positions[2 * i], p->positions[2 * i + 1], elapsed, failures, first,
              first < 0 ? 0 : p->errors[first]);
    else
      fprintf(stderr, "HY41_LAYER sample %d %d %d %d %.6f %d %d %u\n", p->rank, p->rows, i, k,
              elapsed, failures, first, first < 0 ? 0 : p->errors[first]);
    CHECK_REPLAY(!failures);
    for (auto ev : {begin, end, ready}) CUDA_CHECK(cudaEventDestroy(ev));
    pending.pop_front();
  }
}
}  // namespace
extern "C" cudaError_t __wrap_cudaGraphInstantiate(Exec* out, GraphHandle g,
                                                   unsigned long long flags) {
  CUDA_CHECK(__real_cudaGraphInstantiate(out, g, flags));
  size_t n = 0;
  CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
  if (n < 1200 || n > 2100) return cudaSuccess;
  std::lock_guard lock(guard);
  Graph a(g);
  if (speculative) {
    // The first scalar capture of each width belongs to request slot
    // zero. Avoid cloning the other seven slots or any batch graph.
    int w = 0;
    const int64_t* cursor = nullptr;
    for (auto node : a.order) {
      if (a.has(node, "hy41") && a.has(node, "embed_kernel")) w = params(node).gridDim.x;
      if (a.has(node, "stage_block_batched_kernel")) {
        auto h = params(node);
        if (h.gridDim.x == 1) cursor = argument<const int64_t*>(h, 1);
      }
    }
    if (cursor && w >= 1 && w <= 4 && !inst[w]) {
      auto p = design(g, a, w, flags);
      p->cursor = cursor;
      plans[*out] = std::move(p);
      ++inst[w];
    }
    return cudaSuccess;
  }
  for (auto node : a.order)
    if (a.has(node, "hy41") && a.has(node, "embed_kernel")) {
      int w = params(node).gridDim.x;
      if ((w == 1 || (!by_family && w == 8)) && inst[w] < 2) {
        plans[*out] = design(g, a, w, flags);
        ++inst[w];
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
  for (auto z : pending) CHECK_REPLAY(z.p != p);
  int w = p->rows, n = length(w), index = counts[speculative ? 0 : w]++;
  if (speculative) {
    if (index < n) return __real_cudaGraphLaunch(x, stream);
    index -= n;
  }
  int round = index / n - 1, pos = index % n;
  CHECK_REPLAY(round < 2 * Modes);
  if (speculative) {
    if (round < 0) recorded_width[pos] = w;
    CHECK_REPLAY(recorded_width[pos] == w);
  }
  // Advancing by pos makes every mode follow every other mode exactly once
  // per cycle in each sweep. A constant stride confounds carryover.
  int offset = pos * (pos + 1) / 2;
  int k = round < 0 ? Record : ((round < Modes ? round : 2 * Modes - 1 - round) + offset) % Modes;
  size_t size = p->tape.words;
  auto dest = p->ref->tape.ptr + pos * (p->ref->tape.words / n);
  if (k != Record) {
    CUDA_CHECK(cudaMemcpyAsync(p->tape.ptr, dest, size * 2, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(p->received.ptr, 0x5a, size * 2, stream));
  }
  Entry r{p, index, k};
  CUDA_CHECK(cudaEventCreate(&r.start));
  CUDA_CHECK(cudaEventCreate(&r.stop));
  CUDA_CHECK(cudaEventCreate(&r.ready));
  if (speculative)
    save_position<<<1, 1, 0, stream>>>(p->cursor, p->positions + 2 * index);
  CUDA_CHECK(cudaEventRecord(r.start, stream));
  CUDA_CHECK(__real_cudaGraphLaunch(p->exec[k + 1], stream));
  CUDA_CHECK(cudaEventRecord(r.stop, stream));
  if (speculative) {
    save_position<<<1, 1, 0, stream>>>(p->cursor, p->positions + 2 * index + 1);
    CUDA_CHECK(cudaGetLastError());
  }
  if (k == Record)
    CUDA_CHECK(cudaMemcpyAsync(dest, p->tape.ptr, size * 2, cudaMemcpyDeviceToDevice, stream));
  if (k > Normal) {
    validate<<<dim3(16, total), 128, 0, stream>>>(p->table, p->received.ptr, p->tape.ptr);
    CUDA_CHECK(cudaGetLastError());
  }
  CUDA_CHECK(cudaEventRecord(r.ready, stream));
  pending.push_back(r);
  return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGraphExecDestroy(Exec x) {
  std::lock_guard lock(guard);
  if (plans.count(x)) {
    report(true);
    int w = plans.at(x)->rows;
    plans.erase(x);
    if (--inst[w] == 0) {
      bank[w].reset();
      counts[w] = 0;
    }
    if (speculative && plans.empty()) {
      bank[0].reset();
      counts[0] = 0;
    }
  }
  return __real_cudaGraphExecDestroy(x);
}
