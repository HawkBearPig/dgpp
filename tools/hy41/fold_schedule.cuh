// Private, live TP4 experiment. No recorded inputs and no change to the
// ordinary capture. Change the selected exchange or its sole residual
// consumer at the 28 sliding-attention sites.
using dgpp::hy41::FoldInput;
using dgpp::hy41::FoldTimes;
const bool clock_fold = std::getenv("DGPP_HY41_FOLD_CLOCK") != nullptr;
Word* received = nullptr;
unsigned* tickets = nullptr;
FoldTimes *samples = nullptr, *history = nullptr;
constexpr int kRows = kSliding*4;

void init_fold() {
  if (received || tickets) return;
  CHECK_REPLAY(!clock_fold || (!audit && !cross && !reader_study()));
  if (split()) {
    CUDA_CHECK(cudaMalloc(&tickets, kRows*sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(tickets, 0, kRows*sizeof(unsigned)));
  } else CUDA_CHECK(cudaMalloc(&received, kRows*3072*sizeof(Word)));
  if (clock_fold) {
    CUDA_CHECK(cudaMalloc(&samples, kRows*sizeof(FoldTimes)));
    CUDA_CHECK(cudaMallocHost(&history, 6*scalar_burst_steps()*kRows*sizeof(FoldTimes)));
  }
}

void shutdown_fold() {
  if (samples) CUDA_CHECK(cudaFree(samples));
  if (history) CUDA_CHECK(cudaFreeHost(history));
  if (received) CUDA_CHECK(cudaFree(received));
  if (tickets) CUDA_CHECK(cudaFree(tickets));
  tickets = nullptr;
  samples = history = nullptr;
  received = nullptr;
}

Word* delivery_buffer(int site) { return received + site*4*3072; }

void collect_fold(const Plan&, const Trace* t, cudaStream_t s) {
  if (!clock_fold || !t->arm) return;
  CHECK_REPLAY(t->call < 6*scalar_burst_steps());
  CUDA_CHECK(cudaMemcpyAsync(history+t->call*kRows, samples, kRows*sizeof(FoldTimes),
                             cudaMemcpyDeviceToHost, s));
}

void dump_fold(const Plan& p, const Trace* t) {
  if (!clock_fold || !t->arm) return;
  for (int i = 0; i < kSliding; ++i) {
    for (int r = 0; r < p.rows; ++r) {
      const auto& c = history[t->call*kRows+4*i+r];
      std::string line;
      for (auto v : {c.stage, c.first, c.last, c.prefix, c.norm, c.finish}) {
        CHECK_REPLAY(!v || (v >= t->start && v <= t->finish));
        line += " " + std::to_string(v ? v-t->start : 0);
      }
      fprintf(stderr, "FOLD_ROW %d %d %d %d %d%s\n", p.rank, t->call, t->arm, i, r, line.c_str());
    }
  }
}

template<class Map>
void fold(const Plan& p, GraphHandle g, const Graph& a, Map mapped,
          const std::vector<Node>& bus, const Interval& w, int site, int arm) {
  const bool opening = experiment == Opening;
  Node n = bus[w.m+(opening ? 1 : 3)], hc = w.hc[opening ? 0 : 1];
  Node fused = mapped(n), consumer = mapped(hc);
  auto h = params(n), c = params(hc);
  const int count = argument<unsigned>(h, 4);
  CHECK_REPLAY(a.to.at(n) == std::vector<Node>{hc} && a.from.at(hc) == std::vector<Node>{n} &&
               c.gridDim.x == unsigned(p.rows) && c.blockDim.x == 1024 && !c.sharedMemBytes &&
               argument<Word*>(h, 3) == argument<Word*>(c, 1) && !argument<const Word*>(c, 2) &&
               argument<bool>(c, 12) == opening && !(uintptr_t(argument<Word*>(h, 2))&15));
  if (opening) {
    CHECK_REPLAY(a.has(n, "BusTokenGraphView") && h.blockDim.x == 512 && count == p.rows*768 &&
                 argument<Word*>(h, 2) == argument<Word*>(h, 3)+p.rank*count &&
                 argument<dgpp::net::BusTokenGraphView>(h, 0).release_dependents);
  } else {
    const auto v = argument<dgpp::net::BusAllReduceGraphView>(h, 0);
    CHECK_REPLAY(a.has(n, "bus_allreduce_write_kernel") && v.release_dependents &&
                 v.send_peers == 3 && v.lanes_per_peer == 2 && count == p.rows*3072 &&
                 h.gridDim.x == dgpp::net::bus_write_blocks(dgpp::net::bus_write_chunks(count)) &&
                 h.blockDim.x == 256 && argument<Word*>(h, 2) == argument<Word*>(h, 3));
  }
  FoldInput args{argument<dgpp::hy41::Hyper>(c, 0), argument<const Word*>(c, 3),
                 argument<const Word*>(c, 4), argument<Word*>(c, 5), argument<Word*>(c, 6),
                 argument<float*>(c, 7), argument<float*>(c, 8), argument<float>(c, 9),
                 argument<float>(c, 10), argument<float>(c, 11), samples ? samples+4*site : nullptr};
  const bool separate = experiment == Fold && arm == 1;
  auto* target = !split() && (separate || audit) ? delivery_buffer(site) : nullptr;
  void* params_bus[9];
  auto* joins = tickets ? tickets+4*site : nullptr;
  void* params_split[] = {&args, c.kernelParams[1], &joins};
  const bool ordinary = reader_study() && experiment != Fork && !parallel_base() && arm == 2;
  if (ordinary) {
    h = c;
  } else if (split()) {
    h = c;
    const int kernel = opening ? 6 : reader_study() ? 5 :
                       experiment == Prepared ? (arm == 1 ? 2 : arm+2) : arm;
    h.func = hy41_split_kernel(kernel, clock_fold);
    h.kernelParams = params_split;
    h.blockDim = dim3(256);
    h.gridDim = dim3(p.rows*(kernel == 3 ? 4 : 8));
  } else {
    std::copy_n(h.kernelParams, 8, params_bus);
    params_bus[3] = &target;
    params_bus[8] = &args;
    h.func = hy41_fold_kernel(experiment == Publish ? arm+2 : arm, clock_fold);
    h.kernelParams = params_bus;
    h.blockDim = dim3(1024);
    h.gridDim = dim3(p.rows);
  }
  CHECK_REPLAY(h.func && !h.extra && !h.sharedMemBytes);
  if (!site && arm) {
    cudaFuncAttributes info{};
    int resident;
    CUDA_CHECK(cudaFuncGetAttributes(&info, h.func));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, h.func, h.blockDim.x, 0));
    CHECK_REPLAY(resident);
    fprintf(stderr, "FOLD_GRID %d %d %d %d %d %d %zu %zu %d\n", p.rank, p.id, arm,
            p.rows, int(clock_fold), info.numRegs, info.sharedSizeBytes, info.localSizeBytes, resident);
  }
  if (split()) {
    if (!ordinary) CUDA_CHECK(cudaGraphKernelNodeSetParams(consumer, &h));
    return;
  }
  CUDA_CHECK(cudaGraphKernelNodeSetParams(fused, &h));
  if (separate || audit) {
    void* params_hc[13];
    std::copy_n(c.kernelParams, 13, params_hc);
    params_hc[1] = &target;
    c.kernelParams = params_hc;
    if (!separate) {
      // Retain the observation point for the audited residual only.
      c.func = reinterpret_cast<void*>(blank);
      c.gridDim = dim3(1);
      c.blockDim = dim3(1);
      c.kernelParams = nullptr;
    }
    CUDA_CHECK(cudaGraphKernelNodeSetParams(consumer, &c));
    return;
  }
  // The fused kernel writes all outputs of the original residual. Preserve
  // each successor's original launch semantics and every other parent.
  for (Node child : a.to.at(hc)) {
    Node to = mapped(child);
    size_t count = 0;
    CUDA_CHECK(cudaGraphNodeGetDependencies(to, nullptr, nullptr, &count));
    std::vector<Node> parents(count);
    std::vector<cudaGraphEdgeData> edges(count);
    CUDA_CHECK(cudaGraphNodeGetDependencies(to, parents.data(), edges.data(), &count));
    const auto i = std::find(parents.begin(), parents.end(), consumer)-parents.begin();
    CHECK_REPLAY(size_t(i) < count);
    CUDA_CHECK(cudaGraphRemoveDependencies(g, &consumer, &to, &edges[i], 1));
    CUDA_CHECK(cudaGraphAddDependencies(g, &fused, &to, &edges[i], 1));
  }
  CUDA_CHECK(cudaGraphDestroyNode(consumer));
}
