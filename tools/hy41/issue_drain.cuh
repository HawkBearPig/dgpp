// Included in the private issue namespace. The original reader waits
// at entry. Use one identical light reader for the three timing controls
// so admission at the last down blocks can actually issue memory requests.
__device__ unsigned drain_sink[2];

__global__ __launch_bounds__(256) void read_during_down(const uint4* weights, size_t vectors) {
  dgpp_pdl_preamble();
  constexpr unsigned stride = 16*256;
  const unsigned start = blockIdx.x*256 + threadIdx.x;
  unsigned fold = 0;
  unsigned i = start;
  for (; i+stride < vectors; i += 2*stride) {
    const uint4 a = __ldcg(weights+i);
    const uint4 b = __ldcg(weights+i+stride);
    fold ^= a.x ^ a.w ^ b.x ^ b.w;
  }
  if (i < vectors) {
    const uint4 a = __ldcg(weights+i);
    fold ^= a.x ^ a.w;
  }
  // Match the native reader's conditional sink after the wait. Only
  // the immutable matrix can be accessed before down is complete.
  dgpp_pdl_wait();
  if (fold == drain_sink[0]+0x9E3779B9u) atomicExch(drain_sink+1, fold);
}

template<class Map>
void drain(const Plan& p, GraphHandle graph, const Graph& a, Map mapped,
           Node sum, int m, int arm, Node paired, Node query) {
  const int recorded_arm = arm;
  if (projection_study()) arm = 3;
  // Only the two first readers change. Both must retain the previous
  // reader as a completion dependency. The actual down -> accumulation
  // -> sum path and the join before the attention gate are untouched.
  Node accum = nullptr, prior = nullptr;
  CHECK_REPLAY(a.from.at(paired).size() == 2);
  for (auto n : a.from.at(paired)) {
    if (a.has(n, "accum_ordered_vec_kernel")) accum = n;
    else prior = n;
  }
  CHECK_REPLAY(accum && prior && a.from.at(accum).size() == 1 &&
               (a.has(prior, "prefetch_ffn_input") || a.has(prior, "l2_prefetch_kernel")) &&
               std::find(a.from.at(sum).begin(), a.from.at(sum).end(), accum) != a.from.at(sum).end());
  auto down = a.from.at(accum).front();
  CHECK_REPLAY(a.has(down, "finish_short_expert"));
  Node parent = mapped(arm < 2 ? accum : down);
  const int port = arm == 3 ? cudaGraphKernelNodePortLaunchCompletion : 0;
  for (Node src : {paired, query}) {
    auto h = params(src);
    const auto vectors = argument<size_t>(h, 1);
    CHECK_REPLAY(a.has(src, "l2_prefetch_kernel") && h.gridDim.x == 16 &&
                 h.blockDim.x == 256 && !h.extra && !h.sharedMemBytes &&
                 vectors*16 == (src == paired ? 1769472 : 1179648) &&
                 vectors%(16*256) == 0);
    auto n = mapped(src);
    if (arm) {
      h.func = reinterpret_cast<void*>(read_during_down);
      CUDA_CHECK(cudaGraphKernelNodeSetParams(n, &h));
      change_edge(graph, mapped(prior), n, mapped(prior), 0);
      change_edge(graph, mapped(accum), n, parent, port);
    }
    Node deps[2];
    cudaGraphEdgeData data[2];
    size_t count = 2;
    CUDA_CHECK(cudaGraphNodeGetDependencies(n, deps, data, &count));
    const int j = deps[0] == parent ? 0 : 1;
    CHECK_REPLAY(count == 2 && deps[j] == parent && deps[1-j] == mapped(prior));
    if (arm) {
      CHECK_REPLAY(data[1-j].type == cudaGraphDependencyTypeDefault &&
                   data[j].from_port == port &&
                   data[j].type == (port ? cudaGraphDependencyTypeProgrammatic
                                         : cudaGraphDependencyTypeDefault));
      const auto changed = params(n);
      CHECK_REPLAY(changed.func == h.func && argument<size_t>(changed, 1) == vectors &&
                   argument<const void*>(changed, 0) == argument<const void*>(h, 0));
    }
  }
  fprintf(stderr, "ISSUE_DRAIN %d %d %d %d %d %d\n", p.rank, p.id, m, recorded_arm,
          int(arm >= 2), int(port != 0));
}
