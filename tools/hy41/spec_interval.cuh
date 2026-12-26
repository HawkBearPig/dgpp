// Between adjacent routed products of a scalar speculative forward. The
// live controls compute every sender. Only the explicit replay modes
// can substitute saved products. No arm bypasses a collective.
extern "C" bool hy41_interval_product(Params*, int rows, int kind, int mode);
extern "C" bool hy41_interval_release(Params*);
extern "C" void* hy41_interval_warp(bool early);
extern "C" bool hy41_interval_output(Params*, int rows, bool direct, bool early);

const bool audit = std::getenv("DGPP_HY41_INTERVAL_CHECK") != nullptr;
const bool all_sliding = std::getenv("DGPP_HY41_INTERVAL_ALL") != nullptr;
const bool order_control = std::getenv("DGPP_HY41_INTERVAL_ORDER") != nullptr;
const bool pipe_control = std::getenv("DGPP_HY41_INTERVAL_PIPE") != nullptr;
const bool spread_control = std::getenv("DGPP_HY41_INTERVAL_SPREAD") != nullptr;
const bool output_control = std::getenv("DGPP_HY41_INTERVAL_OUTPUT") != nullptr;
constexpr int kExample = 100;
constexpr int kSliding = 28;
constexpr int kCommonWords = 18896 + 4096 + 4096 + 64;
#ifdef DGPP_HY41_FOLD
constexpr int kResidualWords = 5*3072 + 2*(8+4);
constexpr int kRouterWords = 2*512*2;  // FP32 sigmoid scores, then scores plus bias.
extern const int kMaxWords;  // Defined once the issue mode is known.
#else
constexpr int kMaxWords = 4*kSliding*kCommonWords;
#endif
#include "critical_audit.cuh"

#include "replay_edge.cuh"

struct Interval {
  int m;
  Node product[6], norm, value, hc[2], select;
  size_t bytes;
};
#include "interval_replay.cuh"
#ifdef DGPP_HY41_TILES
#include "tile_schedule.cuh"
#endif
#ifdef DGPP_HY41_ISSUE
#include "issue_schedule.cuh"
#endif
#ifdef DGPP_HY41_FOLD
const int kWordsPerRow = kCommonWords+(issue::both_ends() ? 2 : 1)*kResidualWords+
                         (issue::check_router() ? kRouterWords : 0);
const int kExtraWords = issue::experiment == issue::Indexed ? issue::kIndexedWords : 0;
const int kMaxWords = 4*(kSliding*(kCommonWords+2*kResidualWords+kRouterWords)+kExtraWords);
#else
constexpr int kWordsPerRow = kCommonWords;
constexpr int kExtraWords = 0;
#endif

void compare_interval(const Plan& p, Trace* t, cudaStream_t s) {
  compare_saved(p.rows * ((all_sliding ? kSliding : 1)*kWordsPerRow + kExtraWords), t, s);
}

void release_interval() {
#ifdef DGPP_HY41_FOLD
  if (issue::oracle_mode()) issue::oracle_shutdown();
  if (issue::experiment == issue::Direct) issue::direct_shutdown();
  issue::shutdown_fold();
#endif
#ifdef DGPP_HY41_ISSUE
  issue::shutdown();
#endif
#ifdef DGPP_HY41_TILES
  tile_release();
#endif
  if (substitute) {
    CUDA_CHECK(cudaFree(recording));
    CUDA_CHECK(cudaFree(folds));
    recording = nullptr;
  }
  release_audit();
}

void variants(Plan& p, GraphHandle graph, Graph& a, unsigned long long flags) {
  if (p.slots != 1 || p.id >= 4) return;
  CHECK_REPLAY(int(order_control)+int(pipe_control)+int(spread_control)+int(output_control)+
               int(substitute) <= 1);
  CHECK_REPLAY(int(by_product)+int(one_attention)+int(replay_all) <= 1);
  bool seed = substitute;
#ifdef DGPP_HY41_ISSUE
  CHECK_REPLAY(!order_control && !pipe_control && !spread_control && !output_control &&
               !substitute && all_sliding);
  issue::init();
  seed = issue::delivery();
#ifdef DGPP_HY41_FOLD
  issue::init_fold();
  if (issue::experiment == issue::Direct) issue::direct_init();
  if (issue::oracle_mode()) {
    issue::oracle_init();
    seed = true;
  }
#endif
#endif
#ifdef DGPP_HY41_TILES
  CHECK_REPLAY(!order_control && !pipe_control && !spread_control && !output_control &&
               !substitute && !(clock_tiles && audit));
  CHECK_REPLAY(int(own_reads) + int(gate_control) + int(parts_control) <= 1 &&
               !(clock_tiles && (gate_control || parts_control)));
  tile_init();
#endif
  if (substitute && !recording) {
    CUDA_CHECK(cudaMalloc(&recording, size_t(kProductStride)*scalar_burst_steps()*sizeof(Word)));
    CUDA_CHECK(cudaMalloc(&folds, 6*kSliding*4*kGrid*sizeof(unsigned)));
  }
  init_audit();
  std::vector<Node> bus, select, tables, experts;
  std::vector<int> gates;
  std::vector<Node> bins[kMessages+1];
  for (Node n : a.order) {
    if (a.has(n, "bus_allreduce")) bus.push_back(n);
    else bins[bus.size()].push_back(n);
    if (a.has(n, "accum_ordered_vec_kernel")) gates.push_back(int(bus.size()));
    if (a.has(n, "router_select_16_kernel")) select.push_back(n);
    if (a.has(n, "route_tables_kernel")) tables.push_back(n);
    if (a.has(n, "short_expert")) experts.push_back(n);
  }
  CHECK_REPLAY(gates.size() == kLayers && select.size() == kLayers &&
               tables.size() == kLayers && experts.size() == kLayers*2 && bus.size() == kMessages);
#if defined(DGPP_HY41_TILES) || defined(DGPP_HY41_ISSUE)
  for (int j = 0; j < kLayers; ++j)
    CHECK_REPLAY(a.has(experts[j*2], "early_short_expert") &&
                 a.has(experts[j*2+1], "finish_short_expert"));
#endif
  std::vector<Interval> windows;
  // Assign a reader by the product consuming the very same weight range.
  // Neither its topological position nor its stream is an ownership test.
  std::unordered_map<const void*, std::pair<size_t,int>> weights;
  auto find = [&](int bin, const char* shape) {
    std::vector<Node> result;
    for (auto n : bins[bin]) if (a.has(n, shape)) result.push_back(n);
    return result;
  };
  auto one = [&](int bin, const char* shape) {
    auto list = find(bin, shape);
    CHECK_REPLAY(list.size() == 1);
    return list[0];
  };
  for (unsigned layer = 0; layer + 1 < kLayers; ++layer) {
    const int m = gates[layer];
    if (gates[layer+1] != m+5 || !a.has(bus[m+2], "BusTokenGraphView") ||
        argument<unsigned>(params(bus[m+2]), 4) != 400u*p.rows || (!all_sliding && m != kExample))
      continue;
    const int sizes[] = {1536, -768, -400, 3072, -768};
    for (int j = 0; j < 5; ++j) {
      auto h = params(bus[m+j]);
      CHECK_REPLAY(a.has(bus[m+j], "BusTokenGraphView") == (sizes[j] < 0) &&
                   argument<unsigned>(h, 4) == unsigned(std::abs(sizes[j])*p.rows) &&
                   h.blockDim.x == (sizes[j] < 0 ? 512 : 256));
    }
    Node low = nullptr, gate = nullptr;
    for (auto n : find(m+2, "packed_narrow_kernel")) {
      if (params(n).gridDim.x == 13) low = n;
      else gate = n;
    }
    CHECK_REPLAY(low && gate);
    Node high = nullptr, output = nullptr;
    for (auto n : find(m+3, "packed_narrow_kernel")) {
      if (params(n).gridDim.x == 128) high = n;
      else output = n;
    }
    CHECK_REPLAY(high && output);
    Interval w{m, {one(m+1, "hybrid_packed_narrow_kernel"), low, gate, high, output,
                   one(m+4, "packed_narrow_kernel")},
               one(m+3, "norm_append_kernel"), one(m+3, "vout_stage_kernel"),
               {one(m+2, "hc_decode_expand_collapse"), one(m+4, "hc_decode_expand_collapse")},
               select[layer+1], 0};
    CHECK_REPLAY(argument<Group>(params(low), 0).p[0].act == argument<Group>(params(gate), 0).p[0].act);
    for (int k = 0; k < 6; ++k) {
      auto h = params(w.product[k]);
      CHECK_REPLAY(hy41_interval_product(&h, p.rows, k, 0));
      const auto group = argument<Group>(h, 0);
      for (int j = 0; j < group.count; ++j) {
        const auto& mat = group.p[j].w;
        size_t bytes = size_t(mat.n)*mat.k*3/2;
        CHECK_REPLAY(weights.emplace(mat.packed, std::make_pair(bytes,k)).second);
        w.bytes += bytes;
      }
    }
    // BF16 key and value projections, then router. Same inventory as the wire walk.
    CHECK_REPLAY(params(one(m+3, "absorb_narrow_kernel")).gridDim.y == 16 &&
                 params(w.value).gridDim.y == 16);
    const auto router = params(one(m+4, "grouped_router_dots_kernel"));
    CHECK_REPLAY(argument<int>(router, 6) == 3072 && argument<int>(router, 7) == 512);
    w.bytes += (16*448*512 + 512*3072)*2;
    windows.push_back(w);
  }
  CHECK_REPLAY(windows.size() == (all_sliding ? kSliding : 1));
  auto reader = [&](Node n) {
    return a.has(n, "l2_prefetch_kernel") || a.has(n, "prefetch_ffn_input");
  };
  std::unordered_map<Node,bool> removed;
  size_t fetched = 0;
  int mask = 0;
  for (auto n : a.order) {
    if (!reader(n)) continue;
    const auto h = params(n);
    if (!weights.count(argument<const void*>(h, 0))) continue;
    bool triple = a.has(n, "prefetch_ffn_input");
    for (int j = 0; j < (triple ? 3 : 1); ++j) {
      const auto [bytes, k] = weights.at(argument<const void*>(h, j));
      const size_t length = triple ? size_t(j == 2 ? 10 : 27)*65536 : argument<size_t>(h, 1)*16;
      CHECK_REPLAY(length && length <= bytes);
      fetched += length;
      mask |= 1<<k;
    }
    removed[n] = true;
  }
  CHECK_REPLAY(mask == 63 && removed.size() == windows.size() * (p.rows >= 3 ? 8 : 10));
  // If a contiguous part of the serial reader was removed, reconnect
  // the preceding reader to the next surviving reader. All other
  // prerequisites must already reach the join through the model graph.
  std::vector<std::pair<Node,Node>> bridges;
  for (auto [last, _] : removed) {
    for (Node next : a.to.at(last)) {
      if (removed.count(next)) continue;
      std::vector<Node> todo{next};
      std::unordered_map<Node,bool> retained;
      while (!todo.empty()) {
        auto x = todo.back();
        todo.pop_back();
        if (removed.count(x) || retained.count(x)) continue;
        retained[x] = true;
        for (Node src : a.from.at(x)) todo.push_back(src);
      }
      todo = {last};
      while (!todo.empty()) {
        auto x = todo.back();
        todo.pop_back();
        for (Node src : a.from.at(x)) {
          if (removed.count(src)) todo.push_back(src);
          else if (!retained.count(src)) {
            CHECK_REPLAY(reader(src) && reader(next));
            bridges.emplace_back(src,next);
          }
        }
      }
    }
  }
  bool clone_control = audit;
#ifdef DGPP_HY41_FOLD
  clone_control |= issue::parallel_base();
#endif
  for (int arm = clone_control ? 0 : 1; arm < (seed ? 5 : 4); ++arm) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, graph));
    auto mapped = [&](Node n) {
      Node result;
      CUDA_CHECK(cudaGraphNodeFindInClone(&result, n, t));
      return result;
    };
#ifdef DGPP_HY41_FOLD
    if (issue::experiment == issue::Indexed)
      issue::indexed(p, t, a, mapped, bus, gates, arm);
#endif
#ifdef DGPP_HY41_ISSUE
    const bool drop = false;
#elif defined(DGPP_HY41_TILES)
    const bool drop = own_reads && (arm & 2);
#else
    const bool drop = substitute ? replay_all && arm == 3 :
                                   arm && !pipe_control && !spread_control && !output_control;
#endif
    if (drop) {
      for (auto [a,b] : bridges) {
        Node from = mapped(a), to = mapped(b);
        CUDA_CHECK(cudaGraphAddDependencies(t, &from, &to, nullptr, 1));
      }
      for (auto [n,_] : removed) CUDA_CHECK(cudaGraphDestroyNode(mapped(n)));
    }
    int offset = 0;
    // Interpose the observer only in the numerical boot. Capture every
    // send before the bus may overwrite it, then every delivered word
    // before another kernel can reuse that area.
    auto save = [&](Node n, const void* data, int count, bool before) {
      std::vector<Node> prev, next;
      for (auto x : before ? a.from.at(n) : a.to.at(n)) {
        if (drop && removed.count(x)) continue;
        (before ? prev : next).push_back(mapped(x));
      }
      (before ? next : prev).push_back(mapped(n));
      CHECK_REPLAY(!prev.empty() && !next.empty() && data && offset+count <= kMaxWords);
      auto* dest = scratch + offset;
      offset += count;
      void* args[] = {&data, &dest, &count};
      Params q{};
      q.func = reinterpret_cast<void*>(capture_words);
      q.gridDim = dim3((count+255)/256);
      q.blockDim = dim3(256);
      q.kernelParams = args;
      Node observer;
      CUDA_CHECK(cudaGraphAddKernelNode(&observer, t, prev.data(), prev.size(), &q));
      for (auto x : next) CUDA_CHECK(cudaGraphAddDependencies(t, &observer, &x, nullptr, 1));
    };
    for (const auto& w : windows) {
#ifdef DGPP_HY41_ISSUE
      const int site = int(&w-windows.data());
      issue_schedule(p, t, a, mapped, bus, w, removed, site, arm);
#elif defined(DGPP_HY41_TILES)
      tile_schedule(p, t, mapped, bus, w, one(w.m+3, "unpack_low"), arm);
#else
      if (substitute && arm) {
        replace_products(t, a, mapped, w, int(&w-windows.data()), arm, p.rows);
        if (arm == 2 && replay_all) {
          // Same reader and results. Allow the read to start at launch
          // of the preceding producer. Gate order stays fixed.
          auto admit = [&](Node from, Node to) {
            change_edge(t, mapped(from), mapped(to), mapped(from),
                        cudaGraphKernelNodePortLaunchCompletion);
          };
          auto unpack = one(w.m+3, "unpack_low");
          admit(bus[w.m+1], w.hc[0]);
          admit(w.hc[0], w.product[1]);
          admit(bus[w.m+2], unpack);
          admit(unpack, w.norm);
          admit(w.norm, w.product[3]);
          admit(w.value, w.product[4]);
          admit(bus[w.m+3], w.hc[1]);
          admit(w.hc[1], w.product[5]);
        }
      } else if (output_control && arm) {
        // Only the value producer and the output consumer change.
        auto output = mapped(w.product[4]);
        auto h = params(w.product[4]);
        CHECK_REPLAY(hy41_interval_output(&h, p.rows, arm & 1, arm & 2));
        CUDA_CHECK(cudaGraphKernelNodeSetParams(output, &h));
        if (arm & 2) {
          auto value = mapped(w.value);
          auto v = params(w.value);
          CHECK_REPLAY(hy41_interval_release(&v));
          CUDA_CHECK(cudaGraphKernelNodeSetParams(value, &v));
          change_edge(t, value, output, value, cudaGraphKernelNodePortProgrammatic);
        }
      } else if (spread_control && arm) {
        auto h = params(w.product[1]);
        auto group = argument<Group>(h, 0);
        CHECK_REPLAY(group.count == 2 && group.first[0] == 0 && group.first[1] == 8);
        group.first[1] = 32;
        void* args[]{&group, h.kernelParams[1], h.kernelParams[2], h.kernelParams[3]};
        h.kernelParams = args;
        h.func = hy41_interval_warp(arm >= 2);
        h.blockDim.x = 32;
        h.gridDim.x = 50;
        auto low = mapped(w.product[1]);
        CUDA_CHECK(cudaGraphKernelNodeSetParams(low, &h));
        if (arm == 3) {
          auto bus_out = mapped(bus[w.m+1]), hc = mapped(w.hc[0]);
          change_edge(t, bus_out, hc, bus_out, cudaGraphKernelNodePortLaunchCompletion);
          change_edge(t, hc, low, hc, cudaGraphKernelNodePortLaunchCompletion);
        }
      } else if (arm >= 2 || (arm && (order_control || pipe_control))) {
        for (auto n : {w.norm, w.value}) {
          auto h = params(n);
          CHECK_REPLAY(hy41_interval_release(&h));
          CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &h));
        }
        // Both products read x. The original fork waits for the small
        // product before admitting the gate. Test that order separately.
        const bool ordered = pipe_control || (order_control && arm >= 2);
        const bool advance = pipe_control ? arm >= 2 : order_control && arm == 3;
        const bool early = pipe_control || order_control || arm == 3;
        const int port = advance ? cudaGraphKernelNodePortLaunchCompletion
                                 : early ? cudaGraphKernelNodePortProgrammatic : 0;
        if (advance) {
          Node unpack = mapped(one(w.m+3, "unpack_low"));
          auto admit = [&](Node from, Node to) { change_edge(t, from, to, from, port); };
          admit(mapped(bus[w.m+1]), mapped(w.hc[0]));
          admit(mapped(bus[w.m+2]), unpack);
          admit(unpack, mapped(w.norm));
          admit(mapped(bus[w.m+3]), mapped(w.hc[1]));
        }
        const Node act[] = {bus[w.m], w.hc[0], w.hc[0], w.norm, w.value, w.hc[1]};
        for (int k = 1; k < 6; ++k) {
          auto h = params(w.product[k]);
          const int mode = pipe_control ? 3 : early ? 1 : 2;
          CHECK_REPLAY(hy41_interval_product(&h, p.rows, k, mode));
          auto node = mapped(w.product[k]);
          CUDA_CHECK(cudaGraphKernelNodeSetParams(node, &h));
          auto parent = mapped(k == 2 ? w.product[1] : act[k]);
          if (k != 2 || !ordered) change_edge(t, parent, node, mapped(act[k]), port);
          else change_edge(t, parent, node, parent, cudaGraphKernelNodePortProgrammatic);
          if (pipe_control && arm == 3 && k == 2) {
            // The counter run puts extra pre-gather traffic
            // at about 5 MB. Compute 32/128 gate tiles (4.72 MB) beside
            // the low projection. The other 96 wait for both products.
            constexpr int stripe = 32;
            std::vector<Node> parents;
            for (Node n : a.from.at(w.product[k]))
              parents.push_back(mapped(n == w.product[1] ? w.hc[0] : n));
            CHECK_REPLAY(h.gridDim.x == 128);
            Node prefix;
            h.gridDim.x = stripe;
            CUDA_CHECK(cudaGraphAddKernelNode(&prefix, t, parents.data(), parents.size(), &h));
            auto hc = mapped(w.hc[0]);
            change_edge(t, hc, prefix, hc, port);
            CUDA_CHECK(cudaGraphAddDependencies(t, &prefix, &node, nullptr, 1));
            // packed_narrow_kernel maps each block to (block - first)*32.
            auto group = argument<Group>(h, 0);
            CHECK_REPLAY(group.count == 1 && group.first[0] == 0);
            group.first[0] = -stripe;
            void* args[]{&group, h.kernelParams[1], h.kernelParams[2], h.kernelParams[3]};
            h.kernelParams = args;
            h.gridDim.x = 128-stripe;
            CUDA_CHECK(cudaGraphKernelNodeSetParams(node, &h));
          }
        }
      }
#endif
      if (!audit || arm == 4) continue;
#ifdef DGPP_HY41_ISSUE
      auto capture_private = [&](Node last, Word* data, int size) {
        CHECK_REPLAY(offset+size <= kMaxWords);
        auto* dest = scratch+offset;
        void* args[] = {&data, &dest, &size};
        Params q{};
        q.func = reinterpret_cast<void*>(capture_words);
        q.gridDim = dim3((size+255)/256);
        q.blockDim = dim3(256);
        q.kernelParams = args;
        Node observer;
        CUDA_CHECK(cudaGraphAddKernelNode(&observer, t, &last, 1, &q));
        offset += size;
      };
      if (issue::delivery() && !issue::residual() && arm) {
        // The private buffers live to the end of this graph. The
        // fifth exchange depends on all four preceding exchanges.
        const int size = issue::kPayload*p.rows;
        capture_private(mapped(bus[w.m+4]), issue::actual+site*size, size);
      } else
#endif
      for (int j = 0; j < 5; ++j) {
        Node n = bus[w.m+j];
        auto h = params(n);
        int count = argument<unsigned>(h, 4);
        const bool gather = a.has(n, "BusTokenGraphView");
#ifdef DGPP_HY41_ISSUE
        if (issue::residual() && arm && (j == 1 || j == 3)) {
          auto* data = issue::actual + issue::pair_slot(site, j, p.rows);
          capture_private(mapped(n), data, count + 3072*p.rows);
          continue;
        }
#endif
        auto src = argument<const Word*>(h, 2), dst = argument<const Word*>(h, 3);
        CHECK_REPLAY(src == dst + (gather ? count*p.rank : 0));
#ifdef DGPP_HY41_FOLD
        if (arm && j == 3 && !issue::split()) dst = issue::delivery_buffer(site);
#endif
        save(n, src, count, true);
        save(n, dst, gather ? 4*count : count, false);
      }
#ifdef DGPP_HY41_FOLD
      auto save_update = [&](Node update) {
        const auto hc = params(update);
        save(update, argument<Word*>(hc, 5), p.rows*4*3072, false);
        save(update, argument<Word*>(hc, 6), p.rows*3072, false);
        save(update, argument<float*>(hc, 7), p.rows*8*2, false);
        save(update, argument<float*>(hc, 8), p.rows*4*2, false);
      };
      if (issue::early_chain()) save_update(w.hc[0]);
      if (issue::experiment != issue::Opening) save_update(w.hc[1]);
      if (issue::check_router()) {
        const Node router = issue::router_node(a, w);
        for (int index : {3,4})
          save(router, argument<float*>(params(router), index), p.rows*512*2, false);
      }
#endif
      for (int k : {2,3}) {
        const auto group = argument<Group>(params(w.product[k]), 0);
        CHECK_REPLAY(group.count == 1 && group.p[0].w.n == 4096);
        save(w.product[k], group.p[0].out, p.rows*4096, false);
      }
      for (int j : {2,3}) save(w.select, argument<void*>(params(w.select), j), p.rows*16*2, false);
    }
    if (audit && arm != 4) {
      CHECK_REPLAY(offset == kWordsPerRow*p.rows*int(windows.size()));
#ifdef DGPP_HY41_FOLD
      if (issue::experiment == issue::Indexed)
        issue::save_indexed(p, a, bus, save);
      CHECK_REPLAY(offset == (kWordsPerRow*int(windows.size()) + kExtraWords)*p.rows);
#endif
      for (unsigned j = 0; j < kLayers; ++j) {
        auto h = params(experts[j*2]);
        auto* record = &routed->layer[j];
        auto* seen = differences+j;
        void* args[] = {&record, h.kernelParams[2], h.kernelParams[3], h.kernelParams[4], &seen};
        Params q{};
        q.func = reinterpret_cast<void*>(note);
        q.gridDim = dim3(1);
        q.blockDim = dim3(128);
        q.kernelParams = args;
        Node builder = mapped(tables[j]), down = mapped(experts[j*2+1]), observer;
        CUDA_CHECK(cudaGraphAddKernelNode(&observer, t, &builder, 1, &q));
        CUDA_CHECK(cudaGraphAddDependencies(t, &observer, &down, nullptr, 1));
      }
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(arm == 4 ? &p.seed : &p.arm[arm], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
  std::string layout;
  for (auto w : windows) layout += " " + std::to_string(w.m) + " " + std::to_string(w.bytes);
#ifdef DGPP_HY41_ISSUE
  if (issue::cross) fprintf(stderr, "ISSUE_CROSS %d %d %d\n", p.rank, p.id, issue::cross);
#endif
#ifdef DGPP_HY41_TILES
  fprintf(stderr, "INTERVAL_TILES %d %d %d %d\n", p.rank, p.id,
          parts_control ? 3 : gate_control ? 2 : int(own_reads), int(clock_tiles));
#endif
  if (order_control) fprintf(stderr, "INTERVAL_ORDER %d %d\n", p.rank, p.id);
  if (pipe_control) fprintf(stderr, "INTERVAL_PIPE %d %d\n", p.rank, p.id);
  if (spread_control) fprintf(stderr, "INTERVAL_SPREAD %d %d\n", p.rank, p.id);
  if (output_control) fprintf(stderr, "INTERVAL_OUTPUT %d %d\n", p.rank, p.id);
  if (by_product) fprintf(stderr, "INTERVAL_GROUPS %d %d\n", p.rank, p.id);
  if (one_attention) fprintf(stderr, "INTERVAL_ATTENTION %d %d\n", p.rank, p.id);
  if (replay_all) fprintf(stderr, "INTERVAL_REPLAY %d %d\n", p.rank, p.id);
  fprintf(stderr, "SPEC_INTERVAL %d %d %d %d %zu %zu %zu %d%s\n", p.rank, p.id, p.rows, int(audit),
          windows.size(), removed.size(), fetched, kWordsPerRow, layout.c_str());
}

int choose(const Plan& p, int index) {
  CHECK_REPLAY(p.slots == 1 && p.position && p.id < 4 && index < 18*scalar_burst_steps());
#ifdef DGPP_HY41_TILES
  if (clock_tiles || audit) CHECK_REPLAY(index < 6*scalar_burst_steps());
#endif
  constexpr int order[4][4] = {{0,1,3,2}, {1,2,0,3}, {2,3,1,0}, {3,0,2,1}};
  const int j = index / scalar_burst_steps() - 2;
#ifdef DGPP_HY41_ISSUE
  // Every four consecutive verification steps include all arms. At a
  // given position each arm appears once across the same four replies.
  if (issue::cross && j >= 0) {
    const int k = index % scalar_burst_steps();
    return order[(j/4+k/4)%4][(j%4+4+issue::cross*(k%4))%4];
  }
#endif
  return j < 0 ? 0 : order[j/4][j%4];
}
