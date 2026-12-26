// A separate build of attention.cu exposes the exact launch replacement.
// No staging selector or timing hooks in the deployed kernel.
extern "C" bool hy41_stage_output(cudaKernelNodeParams*, int, const void**);
extern "C" void hy41_time_output(cudaKernelNodeParams*, bool);
extern "C" void hy41_hybrid_output(cudaKernelNodeParams*, bool);
#include "models/hy41/output_clock.cuh"

bool staged_option(const char* name) {
  const char* v = std::getenv(name);
  CHECK_REPLAY(!v || !std::strcmp(v, "1"));
  return v;
}

struct OutputSamples {
  OutputClock* data = nullptr;
  int bus[kLayers]{};
};
std::unordered_map<int, OutputSamples> sampled;
OutputClock* shared_samples = nullptr;

void dump_staged(const Plan& p) {
  if (!sampled.count(p.id)) return;
  const auto& rec = sampled.at(p.id);
  // All graph variants run serially on the same decode stream. A global
  // call ordinal permits one allocation across every captured shape.
  std::vector<OutputClock> stamps((calls + 1) * OutputClock::stride);
  CUDA_CHECK(cudaMemcpy(stamps.data(), rec.data, stamps.size() * sizeof(OutputClock),
                        cudaMemcpyDeviceToHost));
  for (int j = 0; j < OutputClock::stride; ++j)
    CHECK_REPLAY(stamps[j].start == static_cast<unsigned>(calls));
  long long blocks[4][OutputClock::samples][9]{};
  const int burst = scalar_burst_steps();
  for (size_t i = 0; i < p.log.size(); ++i) {
    const auto& t = *p.log[i];
    const auto* frame = stamps.data() + (t.call + 1) * OutputClock::stride;
    const bool interior = t.call >= 2 * burst && t.call % burst >= 1 && t.call % burst < burst - 2;
    long long sums[7]{};
    for (int j = 0; j < OutputClock::stride; ++j) {
      const auto& c = frame[j];
      const int bus = rec.bus[j / OutputClock::samples];
      const Tick done = t.done[bus];
      CHECK_REPLAY(t.start <= c.start && c.start <= c.before && c.before <= c.after &&
                   c.after <= c.end && c.end <= t.finish);
      sums[0] += c.before - c.start;
      sums[1] += c.after - c.before;
      sums[2] += c.end - c.after;
      sums[3] += std::min(c.before, std::max(c.start, done)) - c.start;
      sums[4] += static_cast<long long>(c.start) - static_cast<long long>(done);
      sums[5] += static_cast<long long>(c.end) - static_cast<long long>(done);
      sums[6] += c.before <= done;
    }
    fprintf(stderr, "SPEC_STAGE_TIME %d %d %d %d %lld %lld %lld %lld %lld %lld %lld\n",
            p.rank, t.call, t.arm, OutputClock::stride, sums[0], sums[1], sums[2], sums[3],
            sums[4], sums[5], sums[6]);
    // Recover a tail estimate from exactly the same samples.
    // Pick the latest observed output per layer, retaining all phases
    // from that block. Other extrema can belong to different blocks.
    long long tail[10]{};
    for (unsigned l = 0; l < kLayers; ++l) {
      const auto* row = frame + l * OutputClock::samples;
      const auto* last = row;
      Tick lo = row->start, hi = lo, wait = row->before;
      for (int j = 1; j < OutputClock::samples; ++j) {
        lo = std::min(lo, row[j].start);
        hi = std::max(hi, row[j].start);
        wait = std::max(wait, row[j].before);
        if (row[j].end > last->end) last = row + j;
      }
      const Tick done = t.done[rec.bus[l]];
      auto rel = [&](Tick v) { return static_cast<long long>(v) - static_cast<long long>(done); };
      tail[0] += rel(lo);
      tail[1] += rel(hi);
      tail[2] += rel(wait);
      tail[3] += rel(last->start);
      tail[4] += last->before - last->start;
      tail[5] += std::min(last->before, std::max(last->start, done)) - last->start;
      tail[6] += last->after - last->before;
      tail[7] += last->end - last->after;
      tail[8] += rel(last->end);
      tail[9] += last->before <= done;
      if (interior) {
        for (int j = 0; j < OutputClock::samples; ++j) {
          const auto& c = row[j];
          auto& b = blocks[t.arm][j];
          b[0]++;
          b[1] += rel(c.start);
          b[2] += c.before - c.start;
          b[3] += c.after - c.before;
          b[4] += c.end - c.after;
          b[5] += rel(c.end);
          b[6] += c.before <= done;
          b[7] += row + j == last;
          b[8] += c.end == last->end;
        }
      }
    }
    fprintf(stderr, "SPEC_STAGE_TAIL %d %d %d %u %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
            p.rank, t.call, t.arm, kLayers, tail[0], tail[1], tail[2], tail[3], tail[4],
            tail[5], tail[6], tail[7], tail[8], tail[9]);
  }
  for (int arm = 0; arm < 4; ++arm)
    for (int j = 0; j < OutputClock::samples; ++j) {
      const auto& b = blocks[arm][j];
      if (b[0])
        fprintf(stderr, "SPEC_STAGE_BLOCK %d %d %d %d %lld %lld %lld %lld %lld %lld %lld %lld %lld\n",
                p.rank, p.id, arm, j, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]);
    }
  sampled.erase(p.id);
  if (sampled.empty()) {
    CUDA_CHECK(cudaFree(shared_samples));
    shared_samples = nullptr;
  }
}

void variants(Plan& p, GraphHandle g, Graph& graph, unsigned long long flags) {
  if (p.slots != 1) return;
  const bool clock = staged_option("DGPP_HY41_STAGE_CLOCK");
  const bool wait = staged_option("DGPP_HY41_STAGE_WAIT") || clock;
#ifdef DGPP_HY41_SPEC_PAIR
  CHECK_REPLAY(!wait);
  constexpr bool hybrid = true;
#else
  const bool hybrid = staged_option("DGPP_HY41_STAGE_HYBRID");
#endif
  const bool pad = staged_option("DGPP_HY41_STAGE_PAD");
  CHECK_REPLAY(!pad || (clock && !hybrid));
  void* timed_original = nullptr;
  cudaFuncAttributes base{}, staged{};
  int staged_limit = 0;
  std::unordered_map<const void*, Node> reads;
  std::unordered_map<Node, int> bus;
  int messages = 0;
  for (Node n : graph.order) {
    if (graph.has(n, "bus_allreduce")) bus[n] = messages++;
    if (!graph.has(n, "l2_prefetch_kernel")) continue;
    const auto h = params(n);
    if (argument<size_t>(h, 1) == dgpp::bf12_packed_bytes(768, 1536) / 16)
      reads[argument<const void*>(h, 0)] = n;
  }
  if (clock) {
    const size_t bytes = (18 * scalar_burst_steps() + 1) * OutputClock::stride * sizeof(OutputClock);
    if (!shared_samples) {
      CUDA_CHECK(cudaMalloc(&shared_samples, bytes));
      CUDA_CHECK(cudaMemset(shared_samples, 0, OutputClock::stride * sizeof(OutputClock)));
    }
    sampled[p.id].data = shared_samples;
  }
  for (int arm = clock ? 0 : 1; arm <= 3; ++arm) {
#ifdef DGPP_HY41_SPEC_PAIR
    if (arm != 2) continue;
#endif
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto copy = [&](Node n) {
      Node c;
      CUDA_CHECK(cudaGraphNodeFindInClone(&c, n, t));
      return c;
    };
    unsigned layers = 0;
    for (Node n : graph.order) {
      if (!graph.has(n, "packed_narrow_kernel")) continue;
      auto h = params(n);
      const void* weights[2];
      if (!hy41_stage_output(&h, p.rows, weights)) continue;
      ++layers;
      CHECK_REPLAY(graph.from.at(n).size() == 1);
      Node sum = graph.from.at(n)[0];
      CHECK_REPLAY(graph.has(sum, "bus_allreduce") && !graph.has(sum, "BusTokenGraphView") &&
                   argument<unsigned>(params(sum), 4) == unsigned(1536 * p.rows));
      if (clock) {
        CHECK_REPLAY(layers <= kLayers && bus.at(sum) < 216);
        auto& rec = sampled.at(p.id);
        rec.bus[layers - 1] = bus.at(sum);
        auto* slot = rec.data + (layers - 1) * OutputClock::samples;
        if (pad) {
          // Isolate the reservation. All four graphs run the very same
          // timed kernel, including the number and placement of timers.
          if (!timed_original) {
            hy41_time_output(&h, true);
            CUDA_CHECK(cudaFuncGetAttributes(&staged, h.func));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &staged_limit, h.func, int(h.blockDim.x), 0));
            hy41_time_output(&h, false);
            timed_original = h.func;
            CUDA_CHECK(cudaFuncGetAttributes(&base, timed_original));
            CHECK_REPLAY(staged.sharedSizeBytes == base.sharedSizeBytes + 48 * 1024 - 128 &&
                         staged_limit > 0 && base.numRegs > 0);
          }
          hy41_time_output(&h, false);
          CHECK_REPLAY(h.func == timed_original && h.sharedMemBytes == 0);
          if (arm & 2) h.sharedMemBytes = staged.sharedSizeBytes - base.sharedSizeBytes;
        } else if (hybrid && (arm & 2))
          hy41_hybrid_output(&h, true);
        else
          hy41_time_output(&h, arm & 2);
        void* args[] = {h.kernelParams[0], h.kernelParams[1], &slot, h.kernelParams[3]};
        h.kernelParams = args;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(copy(n), &h));
        if (pad) {
          const auto captured = params(copy(n));
          CHECK_REPLAY(captured.func == timed_original &&
                       captured.sharedMemBytes == h.sharedMemBytes);
          if (layers == 1) {
            cudaFuncAttributes actual{};
            int limit = 0;
            CUDA_CHECK(cudaFuncGetAttributes(&actual, captured.func));
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &limit, captured.func, int(captured.blockDim.x), captured.sharedMemBytes));
            CHECK_REPLAY(actual.numRegs == base.numRegs &&
                         actual.sharedSizeBytes == base.sharedSizeBytes &&
                         ((arm & 2) ? limit == staged_limit : limit > staged_limit));
            fprintf(stderr, "SPEC_STAGE_PAD %d %d %d %d %d %zu %u %d %zu %d\n", p.rank, p.id,
                    p.rows, arm, actual.numRegs, actual.sharedSizeBytes, captured.sharedMemBytes,
                    limit, staged.sharedSizeBytes, staged_limit);
          }
        }
      } else if (arm & 2) {
        if (hybrid) hy41_hybrid_output(&h, false);
        CUDA_CHECK(cudaGraphKernelNodeSetParams(copy(n), &h));
      }
      if (!(arm & 1)) continue;
      if (wait) {
        // Keep both side readers, resource limits and the exact same
        // consumer binary. Delay its entire grid until the sum is ready.
        Node from = copy(sum), to = copy(n);
        cudaGraphEdgeData early{};
        early.from_port = cudaGraphKernelNodePortProgrammatic;
        early.type = cudaGraphDependencyTypeProgrammatic;
        CUDA_CHECK(cudaGraphRemoveDependencies(t, &from, &to, &early, 1));
        CUDA_CHECK(cudaGraphAddDependencies(t, &from, &to, nullptr, 1));
        continue;
      }

      // Remove exactly the two readers of the captured owner addresses.
      // The earlier window must still reach the next one and the final
      // side-stream join. Recreate its edges with the same PDL attributes.
      CHECK_REPLAY(reads.count(weights[0]) && reads.count(weights[1]));
      Node first = reads.at(weights[0]), last = reads.at(weights[1]);
      CHECK_REPLAY(graph.to.at(first).size() == 1 && graph.to.at(first)[0] == last &&
                   graph.from.at(last).size() == 1 && graph.from.at(first).size() == 2);
      Node prior = nullptr;
      for (Node from : graph.from.at(first)) {
        if (graph.has(from, "accum_ordered_vec_kernel")) continue;
        CHECK_REPLAY(!prior && (graph.has(from, "l2_prefetch_kernel") ||
                                graph.has(from, "prefetch_ffn_input")));
        prior = copy(from);
      }
      CHECK_REPLAY(prior && !graph.to.at(last).empty());
      for (Node to : graph.to.at(last)) {
        size_t count = graph.from.at(to).size();
        std::vector<Node> deps(count);
        std::vector<cudaGraphEdgeData> attrs(count);
        CUDA_CHECK(cudaGraphNodeGetDependencies(to, deps.data(), attrs.data(), &count));
        const auto it = std::find(deps.begin(), deps.end(), last);
        CHECK_REPLAY(it != deps.end());
        Node dst = copy(to);
        CUDA_CHECK(cudaGraphAddDependencies(t, &prior, &dst, &attrs[it - deps.begin()], 1));
      }
      CUDA_CHECK(cudaGraphDestroyNode(copy(first)));
      CUDA_CHECK(cudaGraphDestroyNode(copy(last)));
    }
    CHECK_REPLAY(layers == kLayers);
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[arm], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
  fprintf(stderr, "SPEC_STAGED %d %d %d %u %u\n", p.rank, p.id, p.rows, kLayers, kLayers * 2);
  if (wait) fprintf(stderr, "SPEC_STAGE_WAIT %d %d\n", p.rank, p.id);
  if (clock) fprintf(stderr, "SPEC_STAGE_CLOCK %d %d\n", p.rank, p.id);
  if (hybrid) fprintf(stderr, "SPEC_STAGE_HYBRID %d %d\n", p.rank, p.id);
}

int choose(const Plan& p, int index) {
#ifdef DGPP_HY41_SPEC_PAIR
  CHECK_REPLAY(p.slots == 1 && p.position && index + 1 == pair_reads);
  return pair_candidate ? 2 : 0;
#else
  static const int burst = scalar_burst_steps();
  CHECK_REPLAY(p.slots == 1 && p.position && index < 18 * burst);
  // Two complete controls, then each arm once at each sweep position.
  // Each directed pair of neighboring arms occurs once within a sweep.
  constexpr int order[4][4] = {{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
  const int trial = index / burst - 2;
  return trial < 0 ? 0 : order[trial / 4][trial % 4];
#endif
}
