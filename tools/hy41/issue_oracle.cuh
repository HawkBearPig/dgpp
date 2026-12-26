// Private scalar replay, included in namespace issue. Only the two-tile
// immutable-weight reader gets advance knowledge. The real router, table,
// gate and down continue to use the live buffers on every graph.
struct OraclePair {
  dgpp::MoeTile tiles[2];
  int32_t count;
  int rows;
};
struct OracleStep {
  OraclePair pair[kSliding];
};
struct OracleState {
  OracleStep *seed, *live, *observed;
  int steps, width[kMaxBurstSteps], layer[kSliding];
};
OracleState oracle_data{};

void oracle_init() {
  auto& d = oracle_data;
  if (d.seed) return;
  d.steps = scalar_burst_steps();
  CUDA_CHECK(cudaMalloc(&d.seed, 2*d.steps*sizeof(OracleStep)));
  CUDA_CHECK(cudaMemset(d.seed, 0, 2*d.steps*sizeof(OracleStep)));
  CUDA_CHECK(cudaMalloc(&d.live, sizeof(OracleStep)));
  if (audit) CUDA_CHECK(cudaMallocHost(&d.observed, kCapacity*sizeof(OracleStep)));
}

void oracle_shutdown() {
  auto& d = oracle_data;
  if (d.observed) CUDA_CHECK(cudaFreeHost(d.observed));
  if (d.live) CUDA_CHECK(cudaFree(d.live));
  if (d.seed) CUDA_CHECK(cudaFree(d.seed));
  d = {};
}

// This one-thread observer is ordered after the live table and before the
// real down join. No later layer can recycle the descriptors underneath it.
__global__ void oracle_record(const dgpp::MoeSegment* segments, const dgpp::MoeTile* tiles,
                              const int32_t* count, OracleStep* seed, int site, int rows,
                              int steps) {
  dgpp_pdl_wait();
  const int call = interval_call, n = *count;
  if (unsigned(call) >= unsigned(2*steps) || n < 16 || n > 16*rows) {
    asm volatile("trap;");
    return;
  }
  OraclePair saved{};
  saved.rows = rows;
  saved.count = n;
  int first = 0;
  for (int i = 0; i < 2; ++i) {
    const auto tile = tiles[i];
    if (unsigned(tile.seg) >= 512 || tile.m0 || (i && tile.seg <= saved.tiles[0].seg)) {
      asm volatile("trap;");
      return;
    }
    const auto seg = segments[tile.seg];
    if (tile.seg != seg.expert || seg.row0 != first || seg.rows < 1 || seg.rows > rows) {
      asm volatile("trap;");
      return;
    }
    first += seg.rows;
    saved.tiles[i] = tile;
  }
  seed[call].pair[site] = saved;
}

void oracle_stage(const Plan& p, const Trace* t, cudaStream_t s) {
  auto& d = oracle_data;
  CHECK_REPLAY(d.seed && p.seed && t->call >= 0 && t->call < kCapacity);
  const int pos = t->call % d.steps;
  if (t->call < d.steps) d.width[pos] = p.rows;
  CHECK_REPLAY(d.width[pos] == p.rows);
  if (t->call < 2*d.steps) return;
  // Same stable address and small copy on all four arms, including the
  // native control. The launch stream serializes reuse after every join.
  CUDA_CHECK(cudaMemcpyAsync(d.live, d.seed+d.steps+pos, sizeof(OracleStep),
                             cudaMemcpyDeviceToDevice, s));
  if (audit)
    CUDA_CHECK(cudaMemcpyAsync(d.observed+t->call, d.live, sizeof(OracleStep),
                               cudaMemcpyDeviceToHost, s));
}

void oracle_dump(const Plan& p, const Trace* t) {
  const auto& d = oracle_data;
  const int call = t->call;
  const bool seed = call < 2*d.steps;
  if (!seed && !audit) return;
  // Dump runs only after synchronization. Compare both conditioning
  // replies and the actual staged bytes against the captured live routes.
  OracleStep real{}, prior{};
  if (seed)
    CUDA_CHECK(cudaMemcpy(&real, d.seed+call, sizeof(real), cudaMemcpyDeviceToHost));
  else
    real = d.observed[call];
  if (call >= d.steps) {
    const int ref = (seed ? 0 : d.steps) + call % d.steps;
    CUDA_CHECK(cudaMemcpy(&prior, d.seed+ref, sizeof(prior), cudaMemcpyDeviceToHost));
  }
  std::string values;
  for (int site = 0; site < kSliding; ++site) {
    const auto& b = real.pair[site];
    const int x = b.tiles[0].seg, y = b.tiles[1].seg;
    CHECK_REPLAY(b.rows == p.rows && b.count >= 16 && b.count <= 16*p.rows &&
                 !b.tiles[0].m0 && !b.tiles[1].m0 && 0 <= x && x < y && y < 512);
    if (call >= d.steps) {
      const auto& ref = prior.pair[site];
      CHECK_REPLAY(b.rows == ref.rows && b.count == ref.count &&
                   x == ref.tiles[0].seg && y == ref.tiles[1].seg);
    }
    if (!seed) {
      const auto& r = audited[call].layer[d.layer[site]];
      CHECK_REPLAY(b.count == r.used && x == r.selected[0] && y == r.selected[1]);
    }
    values += " " + std::to_string(b.count) + " " + std::to_string(x) + " " + std::to_string(y);
  }
  fprintf(stderr, "ISSUE_ORACLE_STEP %d %d %d %d %d%s\n", p.rank, p.id, call,
          seed ? 4 : t->arm, p.rows, values.c_str());
}

cudaGraphEdgeData oracle_incoming(Node reader, Node parent) {
  Node source{};
  cudaGraphEdgeData edge{};
  size_t count = 1;
  CUDA_CHECK(cudaGraphNodeGetDependencies(reader, &source, &edge, &count));
  CHECK_REPLAY(count == 1 && source == parent && edge.to_port == 0);
  return edge;
}

template<class Map>
void oracle(const Plan& p, GraphHandle t, const Graph& a, Map mapped,
            const std::vector<Node>& bus, const Interval& w, int site, int arm) {
  auto& d = oracle_data;
  CHECK_REPLAY(d.seed && site >= 0 && site < kSliding && arm >= 0 && arm <= 4 &&
               p.rows >= 1 && p.rows <= 4 && a.has(bus.at(w.m+4), "BusTokenGraphView"));
  auto child = [&](Node src, const char* kernel) {
    Node result = nullptr;
    for (Node n : a.to.at(src)) {
      if (!a.has(n, kernel)) continue;
      CHECK_REPLAY(!result);
      result = n;
    }
    CHECK_REPLAY(result);
    return result;
  };
  const Node table = child(w.select, "route_tables_kernel");
  const Node gate = child(table, "early_short_expert");
  const Node reader = child(table, "prefetch_routed_pair");
  const Node down = child(gate, "finish_short_expert");
  CHECK_REPLAY(child(reader, "finish_short_expert") == down &&
               a.from.at(reader) == std::vector<Node>{table} && a.from.at(down).size() == 2);
  // The shared audit indexes by the topological early_short_expert order.
  int layer = 0;
  for (auto n : a.order) {
    if (n == gate) break;
    layer += a.has(n, "early_short_expert");
  }
  CHECK_REPLAY(layer > 0 && layer < int(kLayers) &&
               (!d.layer[site] || d.layer[site] == layer) && (!site || d.layer[site-1] < layer));
  d.layer[site] = layer;
  const auto build = params(table), h = params(reader), product = params(gate);
  const auto weights = argument<dgpp::Bf12Matrix>(product, 1);
  const auto* segments = argument<const dgpp::MoeSegment*>(product, 2);
  const auto* tiles = argument<const dgpp::MoeTile*>(product, 3);
  const auto* count = argument<const int32_t*>(product, 4);
  CHECK_REPLAY(a.has(table, "route_tables_kernelILi512ELb1E") &&
               argument<const void*>(build, 0) == argument<const void*>(params(w.select), 2) &&
               argument<int>(build, 1) == p.rows && argument<int>(build, 2) == 16 &&
               argument<int>(build, 3) == 512 && segments && tiles && count &&
               argument<const void*>(build, 8) == segments &&
               argument<const void*>(build, 11) == tiles && argument<const void*>(build, 12) == count);
  CHECK_REPLAY(weights.k == 1536 && weights.n == 512*768 && weights.packed &&
               !(uintptr_t(weights.packed) & 15) && argument<const void*>(h, 0) == weights.packed &&
               argument<const void*>(h, 1) == tiles && argument<const void*>(h, 2) == count &&
               argument<int>(h, 3) == p.rows*16 && argument<int>(h, 4) == 512);
  for (Node n : {mapped(gate), mapped(down)}) {
    const auto e = params(n);
    CHECK_REPLAY(argument<const void*>(e, 2) == segments && argument<const void*>(e, 3) == tiles &&
                 argument<const void*>(e, 4) == count);
  }
  const Node builder = mapped(table), read = mapped(reader), last = mapped(down);
  const auto original = oracle_incoming(reader, table);
  if (arm == 4) {
    int rows = p.rows;
    void* args[] = {&segments, &tiles, &count, &d.seed, &site, &rows, &d.steps};
    Params q{};
    q.func = reinterpret_cast<void*>(oracle_record);
    q.gridDim = q.blockDim = dim3(1);
    q.kernelParams = args;
    Node record;
    CUDA_CHECK(cudaGraphAddKernelNode(&record, t, &builder, 1, &q));
    CUDA_CHECK(cudaGraphAddDependencies(t, &record, &last, nullptr, 1));
#ifdef DGPP_HY41_KERNEL_TRACE
    fprintf(stderr, "ISSUE_ORACLE_NODE %d %d %d 4 %llu\n", p.rank, p.id, w.m,
            (unsigned long long)timeline::id(record));
#endif
    return;
  }
  if (arm) {
    tiles = d.live->pair[site].tiles;
    count = &d.live->pair[site].count;
    void* args[] = {h.kernelParams[0], &tiles, &count, h.kernelParams[3], h.kernelParams[4]};
    auto patch = h;
    patch.kernelParams = args;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(read, &patch));
  }
  // Start at a natural completion. Never hold a product or a gather for
  // the reader. Sharing keeps the native input projection on every arm.
  constexpr int sharing[] = {0, 3, 1, 4};
  const int parent = experiment == Sharing ? sharing[arm] : (arm >= 2 ? arm-1 : 0);
  const Node gather = bus[w.m+4], input = w.product[5], mixer = w.hc[1];
  const Node releases[] = {table, mixer, w.product[4], input, gather};
  const Node source = mapped(releases[parent]);
  if (parent) change_edge(t, builder, read, source, 0);
  const auto edge = oracle_incoming(read, source);
  CHECK_REPLAY(edge.type == (parent ? int(cudaGraphDependencyTypeDefault) : int(original.type)) &&
               edge.from_port == (parent ? 0 : original.from_port));
  if (experiment == Sharing) {
    // Check the captured data path before fold() replaces the mixer
    // function. Match every original parent in the clone, including the
    // extra light reader that also joins the single-row gather.
    const Node unpack = child(gather, "unpack_kernel");
    const auto group = argument<Group>(params(input), 0);
    const auto message = params(gather), output = params(unpack);
    CHECK_REPLAY(a.from.at(mixer) == std::vector<Node>{bus[w.m+3]} &&
                 a.from.at(input) == std::vector<Node>{mixer} &&
                 std::count(a.from.at(gather).begin(), a.from.at(gather).end(), input) == 1 &&
                 a.from.at(unpack) == std::vector<Node>{gather} &&
                 a.from.at(gate).size() == 2 && child(unpack, "early_short_expert") == gate &&
                 group.p[0].act == argument<const void*>(params(mixer), 6) &&
                 group.p[0].out == argument<const void*>(message, 2) &&
                 argument<const void*>(message, 3) == argument<const void*>(output, 0) &&
                 argument<const void*>(output, 1) == argument<const void*>(product, 0) &&
                 argument<int>(output, 3) == p.rows);
    for (Node n : {mixer, input, gather, unpack, gate, down}) {
      const auto& incoming = a.from.at(n);
      size_t size = incoming.size();
      std::vector<Node> from(size);
      std::vector<cudaGraphEdgeData> data(size);
      CUDA_CHECK(cudaGraphNodeGetDependencies(mapped(n), from.data(), data.data(), &size));
      CHECK_REPLAY(size == incoming.size());
      for (Node prev : incoming)
        CHECK_REPLAY(std::count(from.begin(), from.end(), mapped(prev)) == 1);
    }
  }
  const auto actual = params(read);
  CHECK_REPLAY(actual.func == h.func && !actual.sharedMemBytes && !actual.extra &&
               actual.gridDim.x == 16 && actual.gridDim.y == 1 && actual.gridDim.z == 1 &&
               actual.blockDim.x == 256 && actual.blockDim.y == 1 && actual.blockDim.z == 1 &&
               argument<const void*>(actual, 0) == weights.packed &&
               argument<const void*>(actual, 1) == tiles && argument<const void*>(actual, 2) == count &&
               argument<int>(actual, 3) == p.rows*16 && argument<int>(actual, 4) == 512);
  Node joins[2];
  cudaGraphEdgeData edges[2];
  size_t n = 2;
  CUDA_CHECK(cudaGraphNodeGetDependencies(last, joins, edges, &n));
  CHECK_REPLAY(n == 2 && ((joins[0] == read && joins[1] == mapped(gate)) ||
                          (joins[1] == read && joins[0] == mapped(gate))));
  constexpr int bytes = 2*768*1536*3/2;
  fprintf(stderr, "ISSUE_ORACLE %d %d %d %d %d %d %d %d %d %d %d %d\n",
          p.rank, p.id, w.m, arm, site, layer, p.rows, int(arm != 0), parent,
          int(edge.type), int(edge.from_port), bytes);
}
