// Optional TP4 wire oracle. Only the real graph updates model state. Each
// subsequent pass gets a fresh bus generation for every captured sender.
// The assumption of known messages is deliberately stronger than inference.
extern "C" void* hy41_wire_gather(unsigned threads);
constexpr int kTapeWords = 4 * 1024 * 1024;
constexpr int kWorkerLimit = 384, kMaxWork = 2*kMessages + 1;
const bool deadlines = std::getenv("DGPP_HY41_WIRE_DEADLINES") != nullptr;
const bool chains = std::getenv("DGPP_HY41_WIRE_CHAINS") != nullptr;
struct TimePair {
  Tick start, stop;
};
struct WireTime {
  Tick begin, end;
  TimePair wire[kMessages], work[kMaxWork];
  unsigned errors;
};
struct WireStep {
  WireTime arm[kStreamArms];
};
struct WireArg {
  Word *src, *dst, *sender, *gold, *output;
  int count, first, span;
};
struct WireState {
  Word* tape = nullptr;
  WireStep* records = nullptr;
  TimePair* blocks = nullptr;
  WireArg* args[4]{};
  int workers = 192, threads = 512, groups[4][4]{};
  // For an immediate successor, record the product bin and whether
  // the preceding wire may execute concurrently with this read.
  std::vector<std::pair<int, bool>> due[4][4];
} waves;

// Handle the 36-word winner exchange without reading a padded tail.
template <bool Output>
__global__ void copy_message(WireArg a) {
  for (unsigned i = threadIdx.x; i < (Output ? a.count : a.span); i += blockDim.x) {
    if (Output) a.gold[i] = a.dst[i];
    else a.sender[a.first + i] = a.src[i];
  }
}

__global__ void travel(const Strip* table, const Routes* routes, unsigned* hashes, Span range,
                       TimePair* times) {
  Tick t = now();
  for (int i = blockIdx.x; i < range.count; i += gridDim.x)
    digest_strip(table, routes, hashes, range.start + i);
  __syncthreads();
  if (!threadIdx.x && times) times[blockIdx.x] = {t, now()};
}

__global__ void check_wire(const WireArg* args, const Slot* slots, const TimePair* times,
                           int groups, int workers, WireTime* t) {
  const int i = blockIdx.x;
  if (i < groups && !threadIdx.x) {
    TimePair v = {~0ull, 0};
    for (int j = 0; j < workers; ++j) {
      const auto value = times[i*workers + j];
      if (value.start < v.start) v.start = value.start;
      if (value.stop > v.stop) v.stop = value.stop;
    }
    t->work[i] = v;
  }
  if (i >= kMessages) return;
  if (!threadIdx.x) {
    auto s = slots[i];
    Tick last = s.blocks ? 0 : s.cell->gt_done;
    for (int j = 0; j < s.blocks; ++j)
      if (last < s.records[j].gt_done) last = s.records[j].gt_done;
    t->wire[i] = {s.cell->gt_start, last};
  }
  auto a = args[i];
  for (int j = threadIdx.x; j < a.count; j += blockDim.x)
    if (a.gold[j] != a.output[j]) atomicAdd(&t->errors, 1u);
}

void prepare_wires(const Plan& p, ReadSchedule& cal, Graph& g, GraphHandle copy,
                   unsigned long long flags) {
  if (!waves.tape) {
    if (const char* v = std::getenv("DGPP_HY41_READ_BLOCKS")) {
      waves.workers = std::atoi(v);
      CHECK_REPLAY(waves.workers > 0 && waves.workers <= kWorkerLimit);
    }
    if (const char* v = std::getenv("DGPP_HY41_WIRE_THREADS")) {
      waves.threads = std::atoi(v);
      CHECK_REPLAY(hy41_wire_gather(waves.threads));
    }
    CUDA_CHECK(cudaMalloc(&waves.tape, 3*kTapeWords*sizeof(Word)));
    CUDA_CHECK(cudaMallocHost(&waves.records, 8*kMaxBurstSteps*sizeof(WireStep)));
    CUDA_CHECK(cudaMalloc(&waves.blocks, kMaxWork*waves.workers*sizeof(TimePair)));
  }
  auto mapped = [&](Node old) {
    Node n;
    CUDA_CHECK(cudaGraphNodeFindInClone(&n, old, copy));
    return n;
  };
  std::vector<Node> nodes;
  std::vector<WireArg> slices;
  int offset = 0, largest = 0;
  for (auto old : g.order) {
    if (!g.has(old, "bus_allreduce")) continue;
    auto h = params(old);
    CHECK_REPLAY(h.kernelParams && !h.extra && argument<int>(h, 1) == p.rank);
    const bool gather = g.has(old, "BusTokenGraphView");
    CHECK_REPLAY(gather ? (h.func == hy41_wire_gather(512) && h.blockDim.x == 512)
                        : (g.has(old, "bus_allreduce_write") && h.blockDim.x == 256));
    largest = std::max(largest, gather ? waves.threads : int(h.blockDim.x));
    const int count = argument<unsigned>(h, 4), total = gather ? 4*count : count;
    auto* src = argument<Word*>(h, 2);
    auto* dst = argument<Word*>(h, 3);
    const int skip = gather ? p.rank * count : 0;
    CHECK_REPLAY(count > 0 && total + offset <= kTapeWords && src == dst + skip);
    auto* storage = waves.tape + offset;
    WireArg entry{src, dst, storage, storage+kTapeWords, storage+2*kTapeWords,
                  total, skip, count};
    offset += (total + 7) & ~7;
    slices.push_back(entry);
    nodes.push_back(old);
    auto attach = [&](bool sent) {
      std::vector<Node> before, after;
      for (Node n : sent ? g.from.at(old) : g.to.at(old))
        (sent ? before : after).push_back(mapped(n));
      (sent ? after : before).push_back(mapped(old));
      Node save;
      Params q{};
      q.func = sent ? reinterpret_cast<void*>(copy_message<false>)
                    : reinterpret_cast<void*>(copy_message<true>);
      void* args[]{&entry};
      q.kernelParams = args;
      q.gridDim = dim3(1);
      q.blockDim = dim3(256);
      CUDA_CHECK(cudaGraphAddKernelNode(&save, copy, before.data(), before.size(), &q));
      for (Node v : after) CUDA_CHECK(cudaGraphAddDependencies(copy, &save, &v, nullptr, 1));
    };
    attach(true);
    attach(false);
  }
  CHECK_REPLAY(nodes.size() == kMessages && cal.gates.size() == 41);
  auto& table = waves.args[p.id];
  CUDA_CHECK(cudaMalloc(&table, kMessages*sizeof(WireArg)));
  CUDA_CHECK(cudaMemcpy(table, slices.data(), kMessages*sizeof(WireArg), cudaMemcpyHostToDevice));
  CHECK_REPLAY(!chains || !deadlines);
  if (chains) {
    std::string bins;
    for (int m = 0; m <= kMessages; ++m)
      if (cal.offsets[m] < cal.offsets[m+1]) bins += " " + std::to_string(m);
    fprintf(stderr, "WIRE_CHAINS %d %d%s\n", p.rank, p.id, bins.c_str());
  }
  // A boundary has a matrix-strip offset and a count of completed
  // exchanges. Associate each group of reads with the wire interval
  // permitted to run concurrently. Every group rejoins before the next.
  for (int arm = 0; arm < kStreamArms; ++arm) {
    using Cut = std::pair<int, int>;
    std::vector<Cut> stops;
    const bool separate = chains && arm != 0;
    if (separate) {
      // Two independent chains, built below. Only required edges cross.
    } else if (!chains && arm == 0) {  // One wait at every exchange.
      for (int m = 0; m <= kMessages; ++m) {
        stops.emplace_back(cal.offsets[m+1], m);
        if (m < kMessages) stops.emplace_back(cal.offsets[m+1], m+1);
      }
    } else if (deadlines && arm >= 2) {
      // Before exchange m+1 is eligible, all the reads in its product
      // must have completed. A fixed product can overlap the arrival
      // of its inputs. Expert lists are unknown through the input gather.
      // Arm 3 limits that lookahead to 18 MiB, charging full strips.
      const int cap = arm == 2 ? kMaxStrips : (18 << 20) / 16384;
      auto& due = waves.due[p.id][arm];
      int split = 0;
      for (int m = 0; m <= kMessages; ++m) {
        int first = cal.offsets[m], last = cal.offsets[m+1];
        bool routed = std::binary_search(cal.gates.begin(), cal.gates.end(), m);
        if (routed) stops.emplace_back(first, m);
        const int through = (!m || routed) ? last : std::min(first+cap, last);
        stops.emplace_back(through, m);
        if (first < through) due.emplace_back(m, m && !routed);
        if (through < last) {
          stops.emplace_back(last, m);
          due.emplace_back(m, false);
          ++split;
        }
      }
      std::string schedule;
      for (const auto& [bin, overlap] : due)
        schedule += " " + std::to_string(2*bin + int(overlap));
      fprintf(stderr, "WIRE_DUE %d %d %d %d %d%s\n", p.rank, p.id, arm,
              arm == 2 ? 0 : 18, split, schedule.c_str());
    } else {
      if (arm != 3)
        for (int m : cal.gates) {
          CHECK_REPLAY(m > 0 && m < 216 && cal.offsets[m+1] > cal.offsets[m]);
          // No selected-expert reads until this layer's input gather.
          stops.emplace_back(cal.offsets[m], m);
          // Arm 1 also keeps the selected reads ahead of the latent sum.
          if (chains || arm == 1) stops.emplace_back(cal.offsets[m+1], m);
        }
      stops.emplace_back(cal.count, kMessages);
    }
    for (bool connected : {false, true}) {
      GraphHandle pass;
      CUDA_CHECK(cudaGraphCreate(&pass, 0));
      int index = 0, issued = 0, groups = 0;
      std::vector<Node> deps;
      auto append = [&](Params h, const std::vector<Node>& before) {
        Node n;
        CUDA_CHECK(cudaGraphAddKernelNode(&n, pass, before.data(), before.size(), &h));
        return n;
      };
      auto send = [&](int j, const std::vector<Node>& parents) {
        auto h = params(nodes[j]);
        if (g.has(nodes[j], "BusTokenGraphView")) {
          h.func = hy41_wire_gather(waves.threads);
          h.blockDim.x = waves.threads;
        }
        void* args[8];
        for (int i = 0; i < 8; ++i) args[i] = h.kernelParams[i];
        auto* sender = slices[j].sender + slices[j].first;
        args[2] = &sender;
        args[3] = &slices[j].output;
        h.kernelParams = args;
        return append(h, parents);
      };
      auto read = [&](int last, const std::vector<Node>& parents) {
        Span span{index, last-index};
        auto* result = reinterpret_cast<unsigned*>(fingerprints + (connected ? 4 : arm)*kMaxStrips);
        auto* marks = connected ? waves.blocks + groups*waves.workers : nullptr;
        void* args[] = {&cal.strips, &live_routes, &result, &span, &marks};
        Params h{};
        h.func = reinterpret_cast<void*>(travel);
        h.kernelParams = args;
        h.gridDim = dim3(waves.workers);
        h.blockDim = dim3(128);
        ++groups;
        return append(h, parents);
      };
      if (separate) {
        // All arms preserve both expert dependencies. Arm 1 splits
        // fixed reads without new waits. Arm 2 holds each send until
        // its weights have been read. Arm 3 also limits lookahead to
        // the product that consumes the current incoming transfer.
        auto parents = [](Node a, Node b) {
          std::vector<Node> v;
          if (a) v.push_back(a);
          if (b) v.push_back(b);
          return v;
        };
        Node reader = nullptr, previous = nullptr, earlier = nullptr;
        for (int m = 0; m <= kMessages; ++m) {
          const bool routed = std::binary_search(cal.gates.begin(), cal.gates.end(), m);
          const int last = cal.offsets[m+1];
          CHECK_REPLAY(last >= index && (!routed || last > index));
          if (last > index) {
            Node wait = routed ? previous : arm == 3 ? earlier : nullptr;
            reader = read(last, parents(reader, wait));
          }
          if (m < kMessages) {
            earlier = previous;
            if (connected)
              previous = send(m, parents(previous, routed || arm >= 2 ? reader : nullptr));
            ++issued;
          }
          index = last;
        }
      }
      for (auto [last, count] : stops) {
        CHECK_REPLAY(last >= index && count >= issued);
        std::vector<Node> next;
        if (connected && issued < count) {
          auto parents = deps;
          for (int j = issued; j < count; ++j) parents = {send(j, parents)};
          next.push_back(parents.front());
        }
        if (last > index) next.push_back(read(last, deps));
        if (!next.empty()) deps = next;
        index = last;
        issued = count;
      }
      CHECK_REPLAY(index == cal.count && issued == kMessages && groups <= kMaxWork);
      if (deadlines && arm >= 2)
        CHECK_REPLAY(waves.due[p.id][arm].size() == size_t(groups));
      waves.groups[p.id][arm] = groups;
      auto& exec = connected ? cal.network[arm] : cal.local[arm];
      CUDA_CHECK(__real_cudaGraphInstantiate(&exec, pass, flags));
      CUDA_CHECK(cudaGraphDestroy(pass));
    }
  }
  cudaFuncAttributes info;
  CUDA_CHECK(cudaFuncGetAttributes(&info, travel));
  cudaFuncAttributes gather{};
  CUDA_CHECK(cudaFuncGetAttributes(&gather, hy41_wire_gather(waves.threads)));
  fprintf(stderr, "WIRE_RESOURCES %d %d %d %d %d %d\n", p.rank, p.id, waves.threads,
          gather.numRegs, gather.localSizeBytes > 0, info.localSizeBytes > 0);
  auto* sizes = waves.groups[p.id];
  fprintf(stderr, "WIRE_LAYOUT %d %d %d %d %d %d %d %d %d %d\n", p.rank, p.id, offset,
          waves.workers, info.numRegs, largest, sizes[0], sizes[1], sizes[2], sizes[3]);
}

__global__ void compare_strips(const uint4* results, int count, unsigned* errors) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  uint4 a = results[i], b = results[4*kMaxStrips+i];
  if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) atomicAdd(errors, 1u);
}

void launch_wires(const Plan& p, const ReadSchedule& cal, int call, const StreamRun& trial,
                  cudaStream_t stream) {
  CHECK_REPLAY(active_bus && active_variant >= 0 && p.id < 4);
  auto* bus = active_bus;
  const int variant = active_variant;
  for (int arm : trial.order) {
    // This private probe only runs one client, one outstanding generation.
    // Retire the actual graph, then successive replays, in FIFO order.
    // The engine retires the last replay through its usual finish call.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::string error;
    if (!bus->graph_replay_finish(120000, &error) || !bus->graph_replay_arm(&error, variant)) {
      fprintf(stderr, "HY41_REPLAY wire arm failure %s\n", error.c_str());
      std::abort();
    }
    auto& t = waves.records[call].arm[arm];
    t.errors = 0;
    CUDA_CHECK(cudaMemsetAsync(waves.tape + 2*kTapeWords, 0x5a, kTapeWords*sizeof(Word), stream));
    stamp<<<1, 1, 0, stream>>>(&t.begin);
    CUDA_CHECK(__real_cudaGraphLaunch(cal.network[arm], stream));
    stamp<<<1, 1, 0, stream>>>(&t.end);
    check_wire<<<kMaxWork, 128, 0, stream>>>(waves.args[p.id], p.device, waves.blocks,
                                                waves.groups[p.id][arm], waves.workers, &t);
    compare_strips<<<(cal.count+255)/256, 256, 0, stream>>>(fingerprints, cal.count, &t.errors);
  }
}

// The engine publishes its masks only after cudaGraphLaunch returns.
// A previous verdict can also be awaiting retirement at that point.
// Drain before reusing this client's buffers or retiring its last window.
struct PendingRead {
  const Plan* plan;
  int call;
  cudaStream_t stream;
};
thread_local PendingRead pending{};
void drain_wires() {
  if (!pending.plan) return;
  CHECK_REPLAY(!in_wires && windows == 1);
  in_wires = true;
  const auto& p = *pending.plan;
  launch_wires(p, schedules.at(p.id), pending.call, readings[pending.call], pending.stream);
  CUDA_CHECK(cudaStreamSynchronize(pending.stream));
  pending = {};
  in_wires = false;
}

void report_wires(const Plan& p, ReadSchedule& cal) {
  if (p.id >= 4) {
    CHECK_REPLAY(p.log.empty());
    return;
  }
  for (auto* step : p.log) {
    if (step->call < scalar_burst_steps()) continue;
    for (int arm : readings[step->call].order) {
      const auto& t = waves.records[step->call].arm[arm];
      if (t.errors) fprintf(stderr, "HY41_REPLAY wire mismatch call %d arm %d errors %u\n",
                            step->call, arm, t.errors);
      CHECK_REPLAY(!t.errors && t.end > t.begin);
      std::string line;
      auto write = [&](const TimePair* data, int n) {
        Tick prev = t.begin;
        for (int i = 0; i < n; ++i) {
          auto v = data[i];
          CHECK_REPLAY(v.start >= prev && v.stop >= v.start && v.stop <= t.end);
          line += " " + std::to_string(v.start-t.begin) + " " + std::to_string(v.stop-t.begin);
          prev = v.stop;
        }
      };
      write(t.wire, kMessages);
      write(t.work, waves.groups[p.id][arm]);
      int i = 0;
      for (const auto& [bin, overlap] : waves.due[p.id][arm]) {
        const auto w = t.work[i++];
        if (bin < kMessages) CHECK_REPLAY(w.stop <= t.wire[bin].start);
        const int prior = bin-1-int(overlap);
        if (prior >= 0) CHECK_REPLAY(w.start >= t.wire[prior].stop);
      }
      fprintf(stderr, "WIRE_TRIAL %d %d %d %d %u %llu%s\n", p.rank, step->call, p.id, arm,
              t.errors, t.end-t.begin, line.c_str());
    }
  }
  for (auto e : cal.local) CUDA_CHECK(__real_cudaGraphExecDestroy(e));
  for (auto e : cal.network) CUDA_CHECK(__real_cudaGraphExecDestroy(e));
  CUDA_CHECK(cudaFree(waves.args[p.id]));
  waves.args[p.id] = nullptr;
  for (auto arg : waves.args) if (arg) return;
  CUDA_CHECK(cudaFree(waves.blocks));
  CUDA_CHECK(cudaFree(waves.tape));
  CUDA_CHECK(cudaFreeHost(waves.records));
  waves = {};
}
