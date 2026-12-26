// Live reader study inside namespace issue. The same grid and binary
// read either the first two tiles or the router's own sorted IDs.
constexpr int kDirectBytes = 768*1536*3/2;
struct DirectStep {
  int chosen[kSliding][16];
};
DirectStep* direct_seen = nullptr;
int direct_layer[kSliding]{};
struct DirectRead {
  const uint8_t* packed;
  const dgpp::MoeTile* tiles;
  const int32_t* count;
  const int32_t* ids;
  const int64_t* positions;
  int rows, site;
  DirectStep* seen;
};

__global__ void direct_pair(DirectRead a) {
  dgpp_pdl_wait();
  const int slot = blockIdx.x % 2;
  int expert = -1;
  if (a.ids) {
    // router_select_16_kernel writes each row's distinct winners in
    // ascending ID order. Only rows containing the global minimum can
    // contribute their second ID. Other rows contribute their first.
    const int row = threadIdx.x % 32;
    int x = 512, y = 512;
    const volatile int64_t* positions = a.positions;
    if (row < a.rows && (!positions || positions[row] >= 0)) {
      asm volatile("ld.global.v2.s32 {%0, %1}, [%2];" : "=r"(x), "=r"(y)
                   : "l"(a.ids + row*16) : "memory");
      if (x < 0 || y <= x || y >= 512) x = -1;
    }
    const int first = __reduce_min_sync(0xffffffffu, x);
    const int second = __reduce_min_sync(0xffffffffu, x == first ? y : x);
    if (first >= 0 && first < second && second < 512) expert = slot ? second : first;
  } else {
    const volatile int32_t* count = a.count;
    const volatile dgpp::MoeTile* tiles = a.tiles;
    const int live = *count;
    if (live >= 16 && live <= a.rows*16 && !tiles[slot].m0) expert = tiles[slot].seg;
  }
  if (a.seen && threadIdx.x == 0)
    a.seen[interval_call].chosen[a.site][blockIdx.x] = unsigned(expert) < 512 ? expert : -1;
  if (unsigned(expert) >= 512) return;
  // Match read_pair in kernels.cu, including both retained loads per
  // iteration and the shared sink. No observer writes in timed runs.
  constexpr int vectors = kDirectBytes / sizeof(uint4), stride = 8*256;
  static_assert(vectors % (2*stride) == 0);
  const auto* p = reinterpret_cast<const uint4*>(a.packed) + size_t(expert)*vectors;
  const int start = (blockIdx.x / 2)*256 + threadIdx.x;
  unsigned fold = 0;
#pragma unroll 1
  for (int i = start; i < vectors; i += 2*stride) {
    const auto u = __ldcg(p+i), v = __ldcg(p+i+stride);
    fold ^= u.x ^ u.y ^ u.z ^ u.w ^ v.x ^ v.y ^ v.z ^ v.w;
  }
  __shared__ volatile unsigned sink[256];
  sink[threadIdx.x] = fold;
}

void direct_init() {
  if (!audit || direct_seen) return;
  CUDA_CHECK(cudaMalloc(&direct_seen, kCapacity*sizeof(DirectStep)));
  CUDA_CHECK(cudaMemset(direct_seen, 0xff, kCapacity*sizeof(DirectStep)));
}

void direct_shutdown() {
  if (direct_seen) CUDA_CHECK(cudaFree(direct_seen));
  direct_seen = nullptr;
  std::fill_n(direct_layer, kSliding, 0);
}

void direct_dump(const Plan& p, const Trace* t) {
  if (!audit || !t->arm || t->call < 2*scalar_burst_steps()) return;
  DirectStep actual;
  CUDA_CHECK(cudaMemcpy(&actual, direct_seen+t->call, sizeof(actual), cudaMemcpyDeviceToHost));
  for (int site = 0; site < kSliding; ++site) {
    CHECK_REPLAY(direct_layer[site] > 0);
    const auto& r = audited[t->call].layer[direct_layer[site]];
    CHECK_REPLAY(r.used >= 16 && r.used <= 16*p.rows &&
                 r.selected[0] >= 0 && r.selected[0] < r.selected[1] && r.selected[1] < 512);
    for (int i = 0; i < 16; ++i)
      CHECK_REPLAY(actual.chosen[site][i] == r.selected[i%2]);
  }
  fprintf(stderr, "ISSUE_DIRECT_CHECK %d %d %d %d\n", p.rank, t->call, t->arm, kSliding*16);
}

template<class Map>
void direct(const Plan& p, GraphHandle t, const Graph& a, Map mapped,
            const std::vector<Node>& bus, const Interval& w, int site, int arm) {
  CHECK_REPLAY(unsigned(site) < kSliding && unsigned(arm) < 4 && p.rows >= 1 && p.rows <= 4 &&
               a.has(w.select, "router_select_16_kernel") && a.has(bus.at(w.m+4), "BusTokenGraphView"));
  auto child = [&](Node parent, const char* name) {
    Node found = nullptr;
    for (auto x : a.to.at(parent)) if (a.has(x, name)) {
      CHECK_REPLAY(!found);
      found = x;
    }
    CHECK_REPLAY(found);
    return found;
  };
  const Node table = child(w.select, "route_tables_kernelILi512ELb1E");
  const Node reader = child(table, "prefetch_routed_pair");
  const Node gate = child(table, "early_short_expert");
  const Node down = child(gate, "finish_short_expert");
  CHECK_REPLAY(child(reader, "finish_short_expert") == down &&
               child(child(bus[w.m+4], "unpack_kernel"), "early_short_expert") == gate);
  int layer = 0;
  for (auto n : a.order) {
    if (n == gate) break;
    layer += a.has(n, "early_short_expert");
  }
  CHECK_REPLAY(layer > 0 && layer < int(kLayers) &&
               (!direct_layer[site] || direct_layer[site] == layer) &&
               (!site || direct_layer[site-1] < layer));
  direct_layer[site] = layer;

  const auto select = params(mapped(w.select)), build = params(mapped(table));
  const auto h = params(reader), product = params(mapped(gate));
  const auto weights = argument<dgpp::Bf12Matrix>(product, 1);
  const auto* ids = argument<const int32_t*>(build, 0);
  const auto* positions = argument<const int64_t*>(build, 4);
  const auto* tiles = argument<const dgpp::MoeTile*>(build, 11);
  const auto* count = argument<const int32_t*>(build, 12);
  CHECK_REPLAY(select.gridDim.x == unsigned(p.rows) && select.blockDim.x == 32 &&
               ids && !(uintptr_t(ids) & 7) && ids == argument<const void*>(select, 2) &&
               argument<int>(build, 1) == p.rows && argument<int>(build, 2) == 16 &&
               argument<int>(build, 3) == 512 && tiles && count &&
               weights.n == 512*768 && weights.k == 1536 && weights.packed &&
               !(uintptr_t(weights.packed) & 15) && argument<const void*>(h, 0) == weights.packed &&
               argument<const void*>(h, 1) == tiles && argument<const void*>(h, 2) == count &&
               argument<int>(h, 3) == p.rows*16 && argument<int>(h, 4) == 512);
  for (Node n : {gate, down}) {
    const auto expert = params(mapped(n));
    CHECK_REPLAY(argument<const void*>(expert, 2) == argument<const void*>(build, 8) &&
                 argument<const void*>(expert, 3) == tiles && argument<const void*>(expert, 4) == count);
  }
  const int source = std::min(arm, 2), early = arm == 3;
  const Node read = mapped(reader), builder = mapped(table), chosen = mapped(w.select);
  const auto native = oracle_incoming(reader, table);
  CHECK_REPLAY((native.type == cudaGraphDependencyTypeProgrammatic &&
                native.from_port == cudaGraphKernelNodePortProgrammatic) ||
               (native.type == cudaGraphDependencyTypeDefault && !native.from_port));
  if (arm) {
    // Null the unused inputs. In the early arm the table can be changing
    // throughout this grid. Only the select IDs and positions are live.
    DirectRead args{weights.packed, source == 1 ? tiles : nullptr, source == 1 ? count : nullptr,
                    source == 2 ? ids : nullptr, source == 2 ? positions : nullptr,
                    p.rows, site, direct_seen};
    auto replacement = h;
    void* argv[] = {&args};
    replacement.func = reinterpret_cast<void*>(direct_pair);
    replacement.kernelParams = argv;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(read, &replacement));
    if (early) change_edge(t, builder, read, chosen, native.from_port);
    const auto actual = argument<DirectRead>(params(read), 0);
    CHECK_REPLAY(actual.packed == args.packed && actual.tiles == args.tiles &&
                 actual.count == args.count && actual.ids == args.ids && actual.positions == args.positions &&
                 actual.rows == p.rows && actual.site == site && actual.seen == direct_seen);
  }
  const auto edge = oracle_incoming(read, early ? chosen : builder);
  const auto actual = params(read);
  CHECK_REPLAY(edge.type == native.type && edge.from_port == native.from_port &&
               actual.func == (arm ? reinterpret_cast<void*>(direct_pair) : h.func) &&
               !actual.sharedMemBytes && !actual.extra && actual.gridDim.x == 16 &&
               actual.gridDim.y == 1 && actual.gridDim.z == 1 && actual.blockDim.x == 256 &&
               actual.blockDim.y == 1 && actual.blockDim.z == 1);
  // Keep select -> table -> gate and the reader join at down. The main
  // stream only reuses the overlaid ID storage after down has completed.
  for (Node node : {table, gate, down}) {
    const auto& deps = a.from.at(node);
    size_t n = deps.size();
    CHECK_REPLAY(n == (node == table ? 1 : 2));
    Node from[2];
    cudaGraphEdgeData data[2];
    CUDA_CHECK(cudaGraphNodeGetDependencies(mapped(node), from, data, &n));
    CHECK_REPLAY(n == deps.size());
    for (auto prev : deps) CHECK_REPLAY(std::count(from, from+n, mapped(prev)) == 1);
  }
  cudaFuncAttributes info{};
  int resident = 0;
  CUDA_CHECK(cudaFuncGetAttributes(&info, actual.func));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, actual.func, 256, 0));
  CHECK_REPLAY(resident > 0);
  fprintf(stderr, "ISSUE_DIRECT %d %d %d %d %d %d %d %d %d %d %d %d %d %zu %d\n",
          p.rank, p.id, w.m, arm, site, layer, p.rows, source, early, int(edge.type),
          int(edge.from_port), 2*kDirectBytes, info.numRegs, info.localSizeBytes, resident);
}
