// Live speculative forward. Replace the complete serial side reader chain
// with one grid. Its only signal is the bus entry counter. No model kernel
// waits on the reader and there is no inter-rank speculation about routes.
extern "C" void* hy41_wire_gather(unsigned threads);
extern "C" cudaError_t hy41_windows_address(void**);
constexpr int kSpanVectors = 16 * 256;
struct ReadyRange {
  const uint4* data[3];
  unsigned count, trigger;  // 0xffffffff continues the preceding fork
};
struct Wave {
  ReadyRange* ranges;
  int count, base;
  bool idle;
};
const bool segmented = std::getenv("DGPP_HY41_WAVE_SEGMENTS") != nullptr;
std::unordered_map<int, Wave> producers;
cudaStream_t read_stream;
cudaEvent_t start_reads, done_reads;

__global__ __launch_bounds__(256) void produce(Wave plan) {
  dgpp_pdl_wait();
  const Tick start = now();
  int index = plan.base - 1;
  unsigned fold = 0;
  const unsigned lane = threadIdx.x + blockIdx.x * 256;
  __shared__ unsigned ready;
  for (int r = 0; r < plan.count; ++r) {
    const auto item = plan.ranges[r];
    if (item.trigger != ~0u) {
      __syncthreads();
      if (!threadIdx.x) {
        if (index >= plan.base) worker_stats[blockIdx.x][index].last = now();
        unsigned seen;
        do {
          seen = atomicAdd(window_state, 0u) >> 16;
          if (seen >= item.trigger) break;
          if (now() - start > 200000000ull) break;
          __nanosleep(100);
        } while (true);
        ready = seen;
        worker_stats[blockIdx.x][index+1].first = now();
      }
      __syncthreads();
      // Fail closed at validation if the main graph never progressed.
      if (ready < item.trigger) {
        if (!threadIdx.x) worker_stats[blockIdx.x][index+1].last = ~0ull;
        return;
      }
      ++index;
    }
    if (plan.idle) continue;
    if (item.data[1]) {
      // Same 10 triples and 17 pairs as prefetch_ffn_input.
      auto address = [&](unsigned s) {
        const unsigned m = s < 30 ? s % 3 : (s-30) % 2;
        const unsigned j = s < 30 ? s / 3 : 10 + (s-30) / 2;
        return item.data[m] + j*kSpanVectors + lane;
      };
#pragma unroll 1
      for (unsigned s = 0; s < 64; s += 2) {
        const auto a = __ldcg(address(s)), b = __ldcg(address(s+1));
        fold ^= a.x ^ a.w ^ b.x ^ b.w;
      }
    } else {
      const auto* src = item.data[0];
      unsigned i = lane;
#pragma unroll 1
      for (; i + kSpanVectors < item.count; i += 2*kSpanVectors) {
        const auto a = __ldcg(src+i), b = __ldcg(src+i+kSpanVectors);
        fold ^= a.x ^ a.w ^ b.x ^ b.w;
      }
      if (i < item.count) {
        const auto a = __ldcg(src+i);
        fold ^= a.x ^ a.w;
      }
    }
  }
  __shared__ volatile unsigned keep_reads[256];
  keep_reads[threadIdx.x] = fold;
  __syncthreads();
  if (!threadIdx.x) worker_stats[blockIdx.x][index].last = now();
}

void variants(Plan& p, GraphHandle g, Graph& graph, unsigned long long flags) {
  if (p.slots != 1) return;
  if (producers.empty()) {
    void* counter = nullptr;
    CUDA_CHECK(hy41_windows_address(&counter));
    CUDA_CHECK(cudaMemcpyToSymbol(window_state, &counter, sizeof(counter)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&read_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&start_reads, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done_reads, cudaEventDisableTiming));
  }
  // Match addresses to their first actual product. An output projection
  // is used *before* its output reduction, while FFN input uses the same
  // reduction's result. A single release for both is too late for one.
  const int lead = std::getenv("DGPP_HY41_WAVE_BY_USE") ? 1 : 0;
  struct Use {
    unsigned bin;
    size_t size, index;
  };
  std::unordered_map<const void*, std::vector<Use>> uses;
  std::unordered_map<Node, size_t> ordinal;
  unsigned m = 0;
  for (Node node : graph.order) {
    const size_t index = ordinal.size();
    ordinal[node] = index;
    auto h = params(node);
    if (graph.has(node, "bus_allreduce")) ++m;
    if (graph.has(node, "packed_narrow_kernel")) {
      auto group = argument<Group>(h, 0);
      CHECK_REPLAY(group.count > 0 && group.count <= 5);
      if (argument<const void*>(h, 2)) group.count = 1;
      for (int j = 0; j < group.count; ++j) {
        const auto& w = group.p[j].w;
        uses[w.packed].push_back({m, size_t(w.n)*w.k*3/2, index});
      }
    } else if (graph.has(node, "mma_gemv_bf12_multi_kernel")) {
      auto group = argument<Multi>(h, 0);
      const int k = argument<int>(h, 3);
      CHECK_REPLAY(group.count > 0 && group.count <= 4);
      for (int j = 0; j < group.count; ++j)
        uses[group.packed[j]].push_back({m, size_t(group.n[j])*k*3/2, index});
    }
  }
  std::vector<unsigned> demands;
  auto candidate = [&](Node n) {
    return graph.has(n, "l2_prefetch_kernel") || graph.has(n, "prefetch_ffn_input");
  };
  std::vector<Node> chain, gathers;
  std::vector<ReadyRange> ranges;
  std::vector<std::pair<int, int>> starts;
  std::vector<std::pair<unsigned, size_t>> groups;
  std::unordered_map<Node, unsigned> release;
  unsigned message = 0;
  size_t bytes = 0, after = 0;
  int expert_sums = 0;
  for (auto n : graph.order) {
    if (graph.has(n, "bus_allreduce")) {
      release[n] = ++message;
      if (graph.has(n, "BusTokenGraphView")) gathers.push_back(n);
    } else {
      release[n] = std::min<unsigned>(kMessages, message + 1);
    }
    if (!candidate(n)) continue;
    Node previous = nullptr, source = nullptr;
    for (auto pred : graph.from.at(n)) {
      auto& edge = candidate(pred) ? previous : source;
      CHECK_REPLAY(!edge);
      edge = pred;
    }
    const auto& next = graph.to.at(n);
    if (!previous && std::none_of(next.begin(), next.end(), candidate)) continue;
    CHECK_REPLAY((chain.empty() ? previous == nullptr : previous == chain.back()) &&
                 (source || previous));
    chain.push_back(n);
    auto h = params(n);
    const bool split = graph.has(n, "prefetch_ffn_input");
    const size_t count = split ? 64*kSpanVectors : argument<size_t>(h, 1);
    CHECK_REPLAY(count > 0 && count <= (128u << 20)/16 &&
                 h.gridDim.x == 16 && h.blockDim.x == 256);
    ReadyRange item{{}, unsigned(count), ~0u};
    for (int j = 0; j < (split ? 3 : 1); ++j) {
      item.data[j] = argument<const uint4*>(h, j);
      CHECK_REPLAY(item.data[j] && size_t(item.data[j]) % 16 == 0);
    }
    if (source) {
      // Delay the first post-expert window until the latent sum. An
      // earlier release here would cross all of that layer's expert reads.
      const bool expert = graph.has(source, "accum_ordered_vec_kernel");
      expert_sums += expert;
      if (expert || ranges.empty()) starts.emplace_back(int(ranges.size()), int(groups.size()));
      auto when = release.at(source);
      after = ordinal.at(source);
      demands.push_back(kMessages+1);
      if (!groups.empty()) when = std::max(when, groups.back().first);
      groups.emplace_back(when, 0);
      item.trigger = when;
    }
    for (int j = 0; j < (split ? 3 : 1); ++j) {
      // The shared output head occurs in both the target and draft.
      // Resolve the first use after this reader's original fork.
      const auto& list = uses[item.data[j]];
      const size_t length = split ? (j == 2 ? 10u : 27u)*kSpanVectors : count;
      const auto use = std::find_if(list.begin(), list.end(),
                                    [after](const Use& u) { return u.index > after; });
      if (use == list.end() || use->size < length*16)
        fprintf(stderr, "WAVE_UNBOUND group=%zu part=%d trigger=%u vectors=%zu uses=%zu\n",
                groups.size(), j, groups.back().first, length, list.size());
      CHECK_REPLAY(use != list.end() && use->size >= length*16);
      demands.back() = std::min(demands.back(), use->bin);
    }
    ranges.push_back(item);
    groups.back().second += count*16;
    bytes += count*16;
  }
  CHECK_REPLAY(message == kMessages && gathers.size() == 137 && expert_sums == 41 &&
               groups.size() == kReaderWindows && chain.size() == (p.rows >= 3 ? 300 : 382));
  // A read-only side stream also joins the verifier and the draft
  // publisher. Require all incoming model producers to reach each join
  // through paths that survive deletion of the side stream.
  std::unordered_map<Node, bool> removed;
  for (auto n : chain) removed[n] = true;
  int joins = 0;
  std::vector<Node> inputs;
  for (auto n : chain) {
    for (auto parent : graph.from.at(n))
      if (!removed.count(parent)) inputs.push_back(parent);
    for (auto join : graph.to.at(n)) {
      if (removed.count(join)) continue;
      CHECK_REPLAY(graph.has(join, "stage_wait_kernel") || graph.has(join, "block_feed_batched_kernel"));
      std::unordered_map<Node, bool> reachable;
      std::vector<Node> todo{join};
      while (!todo.empty()) {
        auto child = todo.back();
        todo.pop_back();
        if (removed.count(child) || reachable.count(child)) continue;
        reachable[child] = true;
        for (auto parent : graph.from.at(child)) todo.push_back(parent);
      }
      for (auto producer : inputs) CHECK_REPLAY(reachable.count(producer));
      ++joins;
    }
  }
  CHECK_REPLAY(joins == 2);
  // The matched first-use run showed that the LowQKV group almost
  // always overran its work interval. Test bringing it up to the
  // latent sum in this same layer, never across an expert scan.
  const bool advance = std::getenv("DGPP_HY41_WAVE_ADVANCE") != nullptr;
  CHECK_REPLAY(!advance || (segmented && lead));
  size_t cursor = 0, moved = 0;
  int advances = 0;
  std::string bins;
  for (auto& range : ranges) {
    if (range.trigger == ~0u) continue;
    const unsigned use = demands.at(cursor);
    CHECK_REPLAY(use <= kMessages);
    if (lead) {
      range.trigger = std::min(range.trigger, use);
      if (advance && cursor) {
        for (auto [start, group] : starts) {
          if (!group || cursor != size_t(group+1)) continue;
          auto earlier = groups[group];
          if (range.trigger != earlier.first+1) continue;
          if (use != range.trigger || earlier.second + groups[cursor].second > (18u << 20)) continue;
          range.trigger = earlier.first;
          moved += groups[cursor].second;
          ++advances;
        }
      }
      if (cursor && range.trigger < groups[cursor-1].first)
        fprintf(stderr, "WAVE_ORDER %zu %u %u %u\n", cursor, range.trigger, groups[cursor-1].first, use);
      CHECK_REPLAY(!cursor || range.trigger >= groups[cursor-1].first);
      groups[cursor].first = range.trigger;
    }
    ++cursor;
    bins += " " + std::to_string(use);
  }
  CHECK_REPLAY(cursor == groups.size());
  if (advance) {
    fprintf(stderr, "WAVE_ADVANCE %d %d %d %zu\n", p.rank, p.id, advances, moved);
    CHECK_REPLAY(advances == 37 && moved == 455172096);
  }
  fprintf(stderr, "WAVE_USE %d %d%s\n", p.rank, p.id, bins.c_str());
  auto& wave = producers[p.id];
  wave.count = int(ranges.size());
  wave.base = 0;
  wave.idle = false;
  CHECK_REPLAY(starts.size() == 42 && (!segmented || lead));
  CUDA_CHECK(cudaMalloc(&wave.ranges, ranges.size()*sizeof(ReadyRange)));
  CUDA_CHECK(cudaMemcpy(wave.ranges, ranges.data(), ranges.size()*sizeof(ReadyRange),
                        cudaMemcpyHostToDevice));
  for (int arm = 1; arm < 4; ++arm) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto mapped = [&](Node n) {
      Node clone;
      CUDA_CHECK(cudaGraphNodeFindInClone(&clone, n, t));
      return clone;
    };
    if ((arm & 1) && !segmented)
      for (auto n : gathers) {
        auto h = params(n);
        CHECK_REPLAY(h.blockDim.x == 512 && h.func == hy41_wire_gather(512));
        h.blockDim.x = 256;
        h.func = hy41_wire_gather(256);
        CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(n), &h));
      }
    if (arm == 3 && segmented) {
      // Keep precisely the first original fork and the 41 post-expert
      // forks. Each grid returns after issuing the last fixed range
      // before the next selected-expert sweep. It need not poll there.
      size_t part = 0;
      for (int i = 0; i < wave.count; ++i) {
        auto node = mapped(chain[i]);
        if (part == starts.size() || starts[part].first != i) {
          CUDA_CHECK(cudaGraphDestroyNode(node));
          continue;
        }
        int stop = part+1 == starts.size() ? wave.count : starts[part+1].first;
        CHECK_REPLAY(stop > i+1 && ranges[i].trigger != ~0u);
        Wave section{wave.ranges+i, stop-i, starts[part].second, false};
        auto h = params(chain[i]);
        void* args[] = {&section};
        h.func = reinterpret_cast<void*>(produce);
        h.kernelParams = args;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(node, &h));
        ++part;
      }
      CHECK_REPLAY(part == starts.size());
    } else if (arm >= 2) {
      for (auto n : chain) CUDA_CHECK(cudaGraphDestroyNode(mapped(n)));
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[arm], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
  std::string windows;
  for (auto [trigger, size] : groups)
    windows += " " + std::to_string(trigger) + " " + std::to_string(size);
  fprintf(stderr, "SPEC_WAVE %d %d %d %zu %zu %zu %zu %d\n", p.rank, p.id, p.rows, gathers.size(),
          ranges.size(), groups.size(), bytes, lead);
  if (segmented) fprintf(stderr, "WAVE_SEGMENTS %d %d %zu\n", p.rank, p.id, starts.size());
  fprintf(stderr, "WAVE_PLAN %d %d%s\n", p.rank, p.id, windows.c_str());
}

int choose(const Plan& p, int index) {
  static const int burst = scalar_burst_steps();
  CHECK_REPLAY(p.slots == 1 && p.position && index < 18*burst);
  constexpr int order[4][4] = {{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
  int i = index / burst - 2;
  return i < 0 ? 0 : order[i/4][i%4];
}

void run_wave(const Plan& p, Exec original, int arm, cudaStream_t s) {
  bool side = segmented ? (arm == 1 || arm == 2) : arm >= 2;
  if (side) {
    CUDA_CHECK(cudaEventRecord(start_reads, s));
    CUDA_CHECK(cudaStreamWaitEvent(read_stream, start_reads));
    auto job = producers.at(p.id);
    job.idle = arm == 1;
    produce<<<16, 256, 0, read_stream>>>(job);
    CUDA_CHECK(cudaEventRecord(done_reads, read_stream));
  }
  CUDA_CHECK(__real_cudaGraphLaunch(arm ? p.arm[arm] : original, s));
  if (side) CUDA_CHECK(cudaStreamWaitEvent(s, done_reads));
}

void report_workers(const Plan& p) {
  if (p.slots != 1) return;
  for (auto* t : p.log) {
    CHECK_REPLAY(t->events == unsigned(kMessages)*65536u);
    if (t->arm < (segmented ? 1 : 2)) continue;
    std::string line;
    for (auto group : t->groups) {
      CHECK_REPLAY(t->start <= group.first && group.first < group.last && group.last <= t->finish);
      line += " " + std::to_string(group.first) + " " + std::to_string(group.last);
    }
    fprintf(stderr, "%s %d %d %d%s\n", t->arm == 1 ? "WAVE_IDLE" : "WAVE_STEP",
            p.rank, t->call, t->arm, line.c_str());
  }
  CUDA_CHECK(cudaFree(producers.at(p.id).ranges));
  producers.erase(p.id);
  if (producers.empty()) {
    CUDA_CHECK(cudaStreamDestroy(read_stream));
    CUDA_CHECK(cudaEventDestroy(start_reads));
    CUDA_CHECK(cudaEventDestroy(done_reads));
  }
}
