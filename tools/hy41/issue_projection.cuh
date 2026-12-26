// Private consumer and router controls, included in namespace issue.
extern "C" bool hy41_relay_projection(cudaKernelNodeParams*, int, bool, int);

// Keep the fork, drain readers and closing split mixer identical.
// In Relay each bit replaces one consumer. Compact uses the same
// independent changes with separate resource policies for Low and Input.
template<class Map>
void projections(const Plan& p, Map mapped, const Interval& w, int arm) {
  for (int side : {0, 1}) {
    const Node parent = mapped(w.hc[side]), node = mapped(w.product[side ? 5 : 1]);
    const bool selected = arm & (1 << side);
    int replace = selected ? (experiment == Compact ? 2 + side : 1) : 0;
    if (experiment == Balance) replace = side && (arm & 1) ? 3 : 0;
    if (experiment == Supplement) replace = side && arm ? 3 : 0;
    if (oracle_mode() || experiment == Direct || experiment == Indexed)
      replace = side && experiment == OracleInput ? 3 : 0;
    auto h = params(node);
    if (replace) {
      CHECK_REPLAY(hy41_relay_projection(&h, p.rows, side, replace));
      CUDA_CHECK(cudaGraphKernelNodeSetParams(node, &h));
    }
    size_t count = 0;
    CUDA_CHECK(cudaGraphNodeGetDependencies(node, nullptr, nullptr, &count));
    CHECK_REPLAY(count == 1);
    Node dep;
    cudaGraphEdgeData edge{};
    CUDA_CHECK(cudaGraphNodeGetDependencies(node, &dep, &edge, &count));
    const auto actual = params(node);
    CHECK_REPLAY(dep == parent && edge.type == cudaGraphDependencyTypeProgrammatic &&
                 edge.from_port == cudaGraphKernelNodePortProgrammatic &&
                 actual.func == h.func && !actual.sharedMemBytes &&
                 actual.gridDim.x == h.gridDim.x && actual.blockDim.x == h.blockDim.x);
    cudaFuncAttributes info{};
    int resident;
    CUDA_CHECK(cudaFuncGetAttributes(&info, actual.func));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, actual.func, actual.blockDim.x, 0));
    fprintf(stderr, "ISSUE_RELAY %d %d %d %d %d %d %d %d %u %u %d %zu %d\n",
            p.rank, p.id, w.m, arm, side, int(replace), int(edge.type), int(edge.from_port),
            actual.gridDim.x, actual.blockDim.x, info.numRegs, info.localSizeBytes, resident);
  }
}


constexpr size_t kRouterReadBytes = 384u * 3072 * 3 / 2;
static_assert(kRouterReadBytes == 288u * 3072 * sizeof(uint16_t));

const void* router_weights(const Plan& p, const Graph& a, const Interval& w) {
  const auto router = router_node(a, w);
  CHECK_REPLAY(a.has(router, "grouped_router_dots_kernelILi0ELi4ELi1ELi4ELi4E"));
  const auto r = params(router);
  const void* gate = argument<const void*>(r, 1);
  CHECK_REPLAY(p.rows >= 2 && p.rows <= 4 && argument<int>(r, 5) == p.rows &&
               argument<int>(r, 6) == 3072 && argument<int>(r, 7) == 512 &&
               gate && !(uintptr_t(gate) & 15));
  return gate;
}

// Reassign exactly the latent quarter of the existing 4 MiB window.
// The 2-row graph uses a separate light grid. The 3/4-row graph
// interleaves it with gate and up in prefetch_ffn_input. Width 1
// already has a dedicated router read. No new read or edge is needed.
template<class Map>
void balance(const Plan& p, const Graph& a, const Interval& w, const Readers& jobs,
             Map mapped, int arm) {
  constexpr size_t bytes = kRouterReadBytes;
  const bool move = p.rows > 1 && (arm & 2);
  if (p.rows > 1) {
    const void* gate = router_weights(p, a, w);
    const auto group = argument<Group>(params(w.product[5]), 0);
    const void* latent = group.p[0].w.packed;
    CHECK_REPLAY(group.count == 3 && gate != latent);
    Node source = nullptr;
    for (auto n : jobs.cohort[2]) {
      if (argument<const void*>(params(n), 0) != latent) continue;
      CHECK_REPLAY(!source);
      source = n;
    }
    CHECK_REPLAY(source && jobs.bytes[2] == (4u << 20));
    const bool triple = p.rows > 2;
    const auto h = params(source);
    if (triple) {
      CHECK_REPLAY(a.has(source, "prefetch_ffn_input") &&
                   argument<const void*>(h, 1) == group.p[1].w.packed &&
                   argument<const void*>(h, 2) == group.p[2].w.packed);
    } else {
      CHECK_REPLAY(a.has(source, "l2_prefetch_kernel") && argument<size_t>(h, 1)*16 == bytes);
    }
    if (move) {
      auto replacement = h;
      void* args[3] = {&gate, h.kernelParams[1], triple ? h.kernelParams[2] : nullptr};
      replacement.kernelParams = args;
      CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(source), &replacement));
    }
    const auto actual = params(mapped(source));
    CHECK_REPLAY(actual.func == h.func && actual.gridDim.x == 16 && actual.blockDim.x == 256 &&
                 argument<const void*>(actual, 0) == (move ? gate : latent));
    for (int j = 1; j < (triple ? 3 : 2); ++j)
      CHECK_REPLAY(!std::memcmp(h.kernelParams[j], actual.kernelParams[j], sizeof(size_t)));
  }
  fprintf(stderr, "ISSUE_BALANCE %d %d %d %d %d %zu\n", p.rank, p.id, w.m, arm, p.rows,
          move ? bytes : size_t(0));
}

// Keep the full native input read and add the same 288 router rows
// on a separate branch. It reads immutable data only. Neither the
// consumer nor its producer is required to wait for the extra branch.
template<class Map>
void supplement(const Plan& p, GraphHandle graph, const Graph& a, const Interval& w,
                const Readers& jobs, Map mapped, int arm) {
  const bool enabled = p.rows > 1 && arm >= 2;
  const int placement = enabled ? arm - 1 : 0;
  size_t vectors = 0;
  if (enabled) {
    const void* gate = router_weights(p, a, w);
    auto h = params(jobs.query);
    CHECK_REPLAY(a.has(jobs.query, "l2_prefetch_kernelILi2E") &&
                 h.gridDim.x == 16 && h.blockDim.x == 256 && jobs.bytes[2] == (4u << 20));
    vectors = kRouterReadBytes / sizeof(uint4);
    void* args[] = {&gate, &vectors};
    h.kernelParams = args;
    Node node, parent = mapped(placement == 1 ? w.product[4] : w.value);
    CUDA_CHECK(cudaGraphAddKernelNode(&node, graph, &parent, 1, &h));
    const auto actual = params(node);
    CHECK_REPLAY(actual.func == h.func && argument<const void*>(actual, 0) == gate &&
                 argument<size_t>(actual, 1) == vectors);
    Node dep;
    cudaGraphEdgeData edge{};
    size_t count = 1;
    CUDA_CHECK(cudaGraphNodeGetDependencies(node, &dep, &edge, &count));
    CHECK_REPLAY(count == 1 && dep == parent && !edge.type && !edge.from_port);
#ifdef DGPP_HY41_KERNEL_TRACE
    fprintf(stderr, "ISSUE_AUX_NODE %d %d %d %d %llu\n", p.rank, p.id, w.m, arm,
            (unsigned long long)timeline::id(node));
#endif
  }
  fprintf(stderr, "ISSUE_AUX %d %d %d %d %d %d %zu\n", p.rank, p.id, w.m, arm, p.rows,
          placement, vectors * sizeof(uint4));
}
