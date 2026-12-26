// Indexed layers without an intervening Engram lookup. The sliding
// layers keep the same Drain schedule in all four arms.
constexpr int kIndexedSites[] = {23, 43, 65, 85, 127, 147, 169, 189, 209};
constexpr int kIndexedCount = sizeof(kIndexedSites) / sizeof(int);
constexpr int kIndexedWords = kIndexedCount*(2*(1536 + 3072) + 5*(768 + 432 + 768));
static_assert(kIndexedWords == 171504);

template<class Save>
void save_indexed(const Plan& p, const Graph& a, const std::vector<Node>& bus, Save save) {
  for (int m : kIndexedSites) {
    for (int j = 0; j < 5; ++j) {
      const auto n = bus[m+j];
      const auto h = params(n);
      const int count = argument<unsigned>(h, 4);
      const bool gather = a.has(n, "BusTokenGraphView");
      const auto *src = argument<const Word*>(h, 2), *dst = argument<const Word*>(h, 3);
      CHECK_REPLAY(src == dst + (gather ? count*p.rank : 0));
      save(n, src, count, true);
      save(n, dst, gather ? 4*count : count, false);
    }
  }
}

cudaGraphEdgeData indexed_edge(Node parent, Node node, size_t expected) {
  size_t n = 2;
  Node from[2];
  cudaGraphEdgeData data[2];
  CUDA_CHECK(cudaGraphNodeGetDependencies(node, from, data, &n));
  CHECK_REPLAY(n == expected && n <= 2);
  for (size_t j = 0; j < n; ++j)
    if (from[j] == parent) return data[j];
  CHECK_REPLAY(false);
  return {};
}

template<class Map>
void indexed(const Plan& p, GraphHandle t, const Graph& a, Map mapped,
             const std::vector<Node>& bus, const std::vector<int>& gates, int arm) {
  CHECK_REPLAY(experiment == Indexed && unsigned(arm) < 4 && p.slots == 1 &&
               p.rows >= 1 && p.rows <= 4 && gates.size() == kLayers);
  // Resolve by actual dependencies. Reader order in a topological list
  // depends on the scheduling of independent branches.
  auto child = [&](Node n, const char* name) {
    Node found = nullptr;
    for (auto v : a.to.at(n)) if (a.has(v, name)) {
      CHECK_REPLAY(!found);
      found = v;
    }
    CHECK_REPLAY(found);
    return found;
  };
  auto light = [&](Node n) { return child(n, "l2_prefetch_kernelILi2E"); };
  int sites = 0;
  for (unsigned l = 0; l+1 < gates.size(); ++l) {
    const int m = gates[l];
    if (gates[l+1] != m+5 || !a.has(bus[m+2], "BusTokenGraphView") ||
        argument<unsigned>(params(bus[m+2]), 4) != 432u*p.rows) continue;
    CHECK_REPLAY(sites < kIndexedCount && kIndexedSites[sites] == m);
    ++sites;
    constexpr int sizes[] = {1536, -768, -432, 3072, -768};
    for (int j = 0; j < 5; ++j) {
      const auto h = params(bus[m+j]);
      CHECK_REPLAY(a.has(bus[m+j], "BusTokenGraphView") == (sizes[j] < 0) &&
                   argument<unsigned>(h, 4) == unsigned(std::abs(sizes[j])*p.rows) &&
                   h.blockDim.x == (sizes[j] < 0 ? 512 : 256));
    }
    const Node sum = bus[m];
    CHECK_REPLAY(a.from.at(sum).size() == 1);
    const Node accum = a.from.at(sum).front();
    CHECK_REPLAY(a.has(accum, "accum_ordered_vec_kernel") && a.from.at(accum).size() == 1);
    const Node down = a.from.at(accum).front();
    CHECK_REPLAY(a.has(down, "finish_short_expert"));
    const Node product = child(sum, "hybrid_packed_narrow_kernel");
    const Node hc = child(bus[m+1], "hc_decode_expand_collapse");
    const Node low = child(hc, "packed_narrow_kernel");
    const Node gate = child(low, "packed_narrow_kernel");
    auto output = params(product);
    CHECK_REPLAY(hy41_interval_product(&output, p.rows, 0, 0));
    const auto pair = argument<Group>(output, 0);
    const auto heads = argument<Group>(params(low), 0), mask = argument<Group>(params(gate), 0);
    CHECK_REPLAY(pair.count == 2 && heads.count == 4 && mask.count == 1 &&
                 heads.p[3].w.n == 16 && heads.p[3].w.k == 3072 &&
                 heads.p[0].act == mask.p[0].act &&
                 params(low).gridDim.x == 15 && params(gate).gridDim.x == 64);

    const Node first = light(accum), second = light(first), q = light(second);
    const Node kv = light(q), key = light(kv), tail = light(key);
    const Node nodes[] = {first, second, q, kv, key, tail};
    const dgpp::Bf12Matrix matrices[] = {pair.p[0].w, pair.p[1].w, heads.p[0].w,
                                         heads.p[1].w, heads.p[2].w, mask.p[0].w};
    constexpr int widths[] = {768, 768, 256, 144, 32, 2048};
    size_t bytes[6];
    for (int i = 0; i < 6; ++i) {
      const auto h = params(nodes[i]);
      const auto& mat = matrices[i];
      bytes[i] = argument<size_t>(h, 1)*sizeof(uint4);
      CHECK_REPLAY(h.gridDim.x == 16 && h.blockDim.x == 256 && !h.sharedMemBytes && !h.extra &&
                   h.gridDim.y == 1 && h.gridDim.z == 1 && h.blockDim.y == 1 && h.blockDim.z == 1 &&
                   mat.n == widths[i] && mat.k == (i < 2 ? 1536 : 3072) && mat.packed &&
                   argument<const void*>(h, 0) == mat.packed &&
                   bytes[i] == dgpp::bf12_packed_bytes(mat.n, mat.k));
    }
    const auto& parents = a.from.at(first);
    CHECK_REPLAY(parents.size() == 2);
    const Node prior = parents[parents[0] == accum ? 1 : 0];
    CHECK_REPLAY(a.has(prior, "prefetch_ffn_input") || a.has(prior, "l2_prefetch_kernel"));
    const auto paired_edge = indexed_edge(accum, first, 2);
    const auto query_edge = indexed_edge(product, q, 2);
    const auto link = indexed_edge(second, q, 2);
    const Node start = mapped(arm >= 2 ? down : accum), before = mapped(prior);
    const Node left = mapped(first), right = mapped(q), last = mapped(second), join = mapped(tail);
    if (arm) {
      // Mirror Drain. Keep completion of the preceding light reader as
      // a prerequisite on both sides. Only immutable loads can overlap
      // down. Rejoin before the gate after the additional token-key read.
      const int port = arm == 3 ? cudaGraphKernelNodePortLaunchCompletion : 0;
      for (Node src : {first, q}) {
        auto h = params(src);
        h.func = reinterpret_cast<void*>(read_during_down);
        CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(src), &h));
      }
      change_edge(t, before, left, before, 0);
      change_edge(t, mapped(accum), left, start, port);
      change_edge(t, last, right, before, 0);
      change_edge(t, mapped(product), right, start, port);
      CUDA_CHECK(cudaGraphAddDependencies(t, &last, &join, &link, 1));
    }
    const auto x = indexed_edge(start, left, 2);
    const auto y = indexed_edge(arm ? start : mapped(product), right, 2);
    if (arm) {
      const int port = arm == 3 ? cudaGraphKernelNodePortLaunchCompletion : 0;
      const auto type = port ? cudaGraphDependencyTypeProgrammatic : cudaGraphDependencyTypeDefault;
      CHECK_REPLAY(x.type == type && y.type == type && x.from_port == port && y.from_port == port);
      for (Node n : {left, right}) {
        const auto prev = indexed_edge(before, n, 2);
        CHECK_REPLAY(prev.type == cudaGraphDependencyTypeDefault && !prev.from_port);
      }
      const auto extra = indexed_edge(last, join, 2);
      CHECK_REPLAY(extra.type == link.type && extra.from_port == link.from_port);
    } else {
      CHECK_REPLAY(x.type == paired_edge.type && x.from_port == paired_edge.from_port &&
                   y.type == query_edge.type && y.from_port == query_edge.from_port);
      indexed_edge(before, left, 2);
      indexed_edge(last, right, 2);
    }
    indexed_edge(left, last, 1);
    indexed_edge(right, mapped(kv), 1);
    indexed_edge(mapped(kv), mapped(key), 1);
    indexed_edge(mapped(key), join, arm ? 2 : 1);
    for (int i = 0; i < 6; ++i) {
      const auto h = params(mapped(nodes[i]));
      const bool replace = arm && (i == 0 || i == 2);
      CHECK_REPLAY(h.func == (replace ? reinterpret_cast<void*>(read_during_down) : params(nodes[i]).func) &&
                   argument<const void*>(h, 0) == matrices[i].packed &&
                   argument<size_t>(h, 1)*sizeof(uint4) == bytes[i]);
    }
    fprintf(stderr, "ISSUE_INDEXED %d %d %d %d %d %zu %zu %zu %zu %zu %zu %d %d %d %d %d %d %zu\n",
            p.rank, p.id, m, arm, p.rows, bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5],
            int(arm != 0), int(arm >= 2), int(x.type), int(x.from_port), int(y.type), int(y.from_port),
            size_t(1 + (arm != 0)));
  }
  CHECK_REPLAY(sites == kIndexedCount);
  if (!arm) fprintf(stderr, "ISSUE_INDEXED_WORDS %d %d %d\n", p.rank, p.id, kIndexedWords);
}
