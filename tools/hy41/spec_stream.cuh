// Private single-client TP4 diagnostic. Run the *real* speculative graph and
// snapshot its route lists. Then time four read-only traversals of the same
// matrix strips before allowing another graph to reuse the route scratch.
// These passes produce no logits. Their times must never be used as token rates.
constexpr int kStreamArms = 4, kMaxStrips = 768 * 1024;
enum Boundary { Flat, Layer, Exchange, Product };
struct StreamRun {
  Tick stamps[kStreamArms + 1];
  Routes routes;
  unsigned mismatches;
  int order[kStreamArms];
};
struct ReadSchedule {
  std::vector<Span> spans[kStreamArms];
  Strip* strips = nullptr;
  int count = 0;
  // Split at the final transformer fold. Bin 216 itself holds the
  // target LM head, which the report groups with target products.
  long long target = 0, draft = 0;
  int limit = 0;
#ifdef DGPP_HY41_WIRE
  int offsets[kMessages + 2]{};
  std::vector<int> gates;
  Exec local[kStreamArms]{}, network[kStreamArms]{};
#endif
};
std::unordered_map<int, ReadSchedule> schedules;
Routes* live_routes = nullptr;
unsigned* live_counts = nullptr;
uint4* fingerprints = nullptr;
StreamRun* readings = nullptr;

// Every live 16-byte load contributes to one of four independent warp
// checksums per strip. Keep the same kernel, checks and tail padding in
// all four schedules. No device-wide atomics on the measured path.
__device__ __forceinline__ void digest_strip(const Strip* strips, const Routes* routes,
                                               unsigned* result, int index) {
  const auto d = strips[index];
  const auto* ptr = d.ptr;
  bool used = true;
  if (d.tile >= 0) {
    const auto& r = routes->layer[d.tile / 128];
    const int slot = d.tile % 128;
    used = slot < r.used;
    if (used) ptr += size_t(r.selected[slot]) * d.stride;
  }
  unsigned digest = 0x783af612u;
  if (used) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int i = threadIdx.x + j * 128;
      if (d.tile < 0 && i >= d.stride) break;
      const uint4 v = __ldcg(ptr + i);
      digest ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  digest = __reduce_xor_sync(0xffffffff, digest);
  if (!(threadIdx.x & 31))
    result[index * 4 + threadIdx.x / 32] = used ? digest : 0xfc0356e9u;
}

__global__ void walk_weights(const Strip* strips, const Routes* routes, unsigned* result) {
  dgpp_pdl_wait();
  digest_strip(strips, routes, result, blockIdx.x);
}

__global__ void verify_walks(const uint4* results, int count, unsigned* errors) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const auto first = results[i];
  for (int arm = 1; arm < kStreamArms; ++arm) {
    const auto next = results[i + arm * kMaxStrips];
    if (first.x != next.x || first.y != next.y || first.z != next.z || first.w != next.w)
      atomicAdd(errors, 1u);
  }
}

#ifdef DGPP_HY41_WIRE
#include "spec_wire.cuh"
#endif

void variants(Plan& p, GraphHandle g, Graph& graph, unsigned long long flags) {
  if (p.slots != 1) return;
  if (!readings) {
    CUDA_CHECK(cudaMallocHost(&readings, sizeof(StreamRun) * kMaxBurstSteps * 8));
    CUDA_CHECK(cudaMalloc(&fingerprints, sizeof(uint4) * (kStreamArms + 1) * kMaxStrips));
    CUDA_CHECK(cudaMalloc(&live_routes, sizeof(Routes)));
    CUDA_CHECK(cudaMalloc(&live_counts, kLayers * sizeof(unsigned)));
  }
  auto& cal = schedules[p.id];
  std::vector<Strip> strips;
  std::vector<Node> builders, experts;
  int msg = 0, cutoff = 0, conditional = 0;
  int first[kStreamArms]{};
  auto close = [&](Boundary mode) {
    int last = static_cast<int>(strips.size());
    if (first[mode] < last)
      cal.spans[mode].push_back({first[mode], last - first[mode]});
    first[mode] = last;
  };
  const void* expanded = nullptr;
  int matrices = 0, reused = 0, corrections = 0;
  long long fixed[240]{};
  for (Node n : graph.order) {
    auto h = params(n);
    auto add = [&](const void* ptr, long long bytes, int route = -1) {
      CHECK_REPLAY(ptr && (size_t(ptr) & 15) == 0 && bytes > 0 && !(bytes % 16) &&
                   bytes < (1ll << 29));
      const auto* base = static_cast<const uint4*>(ptr);
      int size = int(bytes/16);
      if (route < 0) {
        ++matrices;
        fixed[msg] += bytes;
        (msg < 216 ? cal.target : cal.draft) += bytes;
      } else {
        CHECK_REPLAY(size % 1024 == 0);
      }
      for (int i = 0; i < size; i += 1024)
        strips.push_back({base+i, route, route < 0 ? std::min(1024, size-i) : size});
    };
    if (graph.has(n, "route_tables_kernel")) builders.push_back(n);
    if (graph.has(n, "bus_allreduce")) {
      close(Exchange);
      ++msg;
      CHECK_REPLAY(msg <= kMessages);
#ifdef DGPP_HY41_WIRE
      cal.offsets[msg] = int(strips.size());
#endif
      if (msg == 216 || (msg >= 220 && msg <= 232 && (msg-220)%3 == 0)) close(Layer);
    } else if (graph.has(n, "accum_ordered_vec_kernel")) {
      close(Layer);
    } else if (graph.has(n, "packed_narrow_kernel")) {
      auto m = argument<Group>(h, 0);
      CHECK_REPLAY(m.count >= 1 && m.count <= 5);
      if (argument<const int64_t*>(h, 2)) {
        CHECK_REPLAY(m.count == 2 && msg < 216);
        ++conditional;
        int threshold = argument<int>(h, 3);
        cutoff = !cutoff ? threshold : std::min(cutoff, threshold);
        m.count = 1;
      }
      for (int i = 0; i < m.count; ++i) {
        const auto& w = m.p[i].w;
        add(w.packed, 3ll * w.n * w.k / 2);
      }
    } else if (graph.has(n, "mma_gemv_bf12_multi_kernel")) {
      const auto m = argument<Multi>(h, 0);
      const int k = argument<int>(h, 3);
      CHECK_REPLAY(m.count >= 1 && m.count <= 4 && k > 0 && k <= 16384);
      for (int i = 0; i < m.count; ++i) add(m.packed[i], 3ll * m.n[i] * k / 2);
    } else if (graph.has(n, "mma_gemv_kernel")) {
      // Dense target and scalar correction products use the BF16 specialization.
      CHECK_REPLAY((msg == 2 || msg >= 216) && !argument<const void*>(h, 3) &&
                   !argument<const void*>(h, 21) && !argument<const int*>(h, 24) &&
                   h.gridDim.y == 1);
      int k = argument<int>(h, 7);
      if (expanded && expanded == argument<const void*>(h, 2)) {
        ++reused;  // Expanded into scratch. Count the packed source once.
      } else {
        add(argument<const void*>(h, 2), 2ll * k * argument<int>(h, 6));
      }
      if (argument<const void*>(h, 15))
        add(argument<const void*>(h, 15), 2ll * k * argument<int>(h, 18));
    } else if (graph.has(n, "bf12_expand_kernel")) {
      CHECK_REPLAY(!expanded && !argument<int>(h, 5) && !argument<const void*>(h, 9));
      expanded = argument<const void*>(h, 4);
      add(argument<const void*>(h, 0), 3ll * argument<int>(h, 6) * argument<int>(h, 7) / 2);
    } else if (graph.has(n, "correction_swiglu")) {
      const auto tile = argument<dgpp::hy41::DFlyCorrection>(h, 0);
      const int step = argument<int>(h, 2);
      CHECK_REPLAY(step == corrections);
      ++corrections;
      for (const auto& w : {tile.gate, tile.up}) {
        CHECK_REPLAY(w.k == 6144 && w.n == 768);
        if (!step) {
          add(w.packed, 3ll * w.n * w.k / 2);
        } else {
          // Subsequent steps resume at the token half of every row.
          for (int r = 0; r < w.n; ++r) add(w.packed + (2*r+1) * 4608, 4608);
        }
      }
    } else if (graph.has(n, "grouped_router_dots_kernel")) {
      add(argument<const Word*>(h, 1), 512 * 3072 * 2);
    } else if (graph.has(n, "absorb_narrow_kernel") || graph.has(n, "vout_stage_kernel")) {
      const auto* kv = argument<const Word*>(h, 1);
      const bool key = graph.has(n, "absorb_narrow_kernel");
      CHECK_REPLAY(h.gridDim.y == 8 || h.gridDim.y == 16);
      for (unsigned j = 0; j < h.gridDim.y; ++j)
        add(kv + (j*448 + (key ? 0 : 192))*512, (key ? 192 : 256) * 512 * 2);
    } else if (graph.has(n, "short_expert")) {
      const int layer = int(experts.size())/2;
#ifdef DGPP_HY41_WIRE
      if (experts.size() % 2 == 0) cal.gates.push_back(msg);
#endif
      int bytes = experts.size()%2 == 0 ? 2*kDownBytes : kDownBytes;
      auto w = argument<dgpp::Bf12Matrix>(h, 1);
      CHECK_REPLAY(w.packed && 3ll*w.n*w.k/2 == 512ll*bytes && layer < int(kLayers));
      for (int i = 0; i < p.rows * 16; ++i)
        add(w.packed, bytes, 128*layer+i);
      if (!(experts.size()%2)) fprintf(stderr, "STREAM_ROUTE %d %d %d %d\n", p.rank, p.id, layer, msg);
      experts.push_back(n);
    }
    close(Product);
  }
  for (auto mode : {Flat, Layer, Exchange}) close(mode);
  fprintf(stderr, "HY41_LAYOUT msg=%d experts=%zu builders=%zu conditional=%d cutoff=%d target=%lld draft=%lld reused=%d corrections=%d\n",
          msg, experts.size(), builders.size(), conditional, cutoff, cal.target, cal.draft, reused, corrections);
  CHECK_REPLAY(reused == 3 && corrections == 3);
  CHECK_REPLAY(msg == kMessages && experts.size() == 2*kLayers && builders.size() == kLayers &&
               conditional == 12 && cutoff > 200 && cal.target > 2000000000 && cal.draft > 300000000);
  cal.limit = cutoff;
  cal.count = int(strips.size());
  CHECK_REPLAY(cal.count <= kMaxStrips);
  CUDA_CHECK(cudaMalloc(&cal.strips, sizeof(Strip)*strips.size()));
  CUDA_CHECK(cudaMemcpy(cal.strips, strips.data(), sizeof(Strip)*strips.size(), cudaMemcpyHostToDevice));
  GraphHandle copy;
  CUDA_CHECK(cudaGraphClone(&copy, g));
  // Capture the live table after generation and before it can be reused.
  // The down projection joins this observer. All actual model kernels remain.
  auto mapped = [&](Node n) {
    Node c;
    CUDA_CHECK(cudaGraphNodeFindInClone(&c, n, copy));
    return c;
  };
  for (unsigned j = 0; j < kLayers; ++j) {
    auto h = params(experts[j*2]);
    auto* record = &live_routes->layer[j];
    auto* seen = live_counts+j;
    void* args[] = {&record, h.kernelParams[2], h.kernelParams[3], h.kernelParams[4], &seen};
    Params q{};
    q.func = reinterpret_cast<void*>(note);
    q.gridDim = dim3(1);
    q.blockDim = dim3(128);
    q.kernelParams = args;
    Node builder = mapped(builders[j]), down = mapped(experts[j*2+1]), observer;
    CUDA_CHECK(cudaGraphAddKernelNode(&observer, copy, &builder, 1, &q));
    CUDA_CHECK(cudaGraphAddDependencies(copy, &observer, &down, nullptr, 1));
  }
#ifdef DGPP_HY41_WIRE
  cal.offsets[kMessages + 1] = cal.count;
  if (p.id < 4) prepare_wires(p, cal, graph, copy, flags);
#endif
  CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[0], copy, flags));
  CUDA_CHECK(cudaGraphDestroy(copy));
  fprintf(stderr, "STREAM_SHAPE %d %d %d %lld %lld %d %d %zu %zu %zu %zu\n",
          p.rank, p.id, p.rows, cal.target, cal.draft, matrices, cal.count, cal.spans[Flat].size(),
          cal.spans[Layer].size(), cal.spans[Exchange].size(), cal.spans[Product].size());
  std::string line;
  for (auto bytes : fixed) line += " " + std::to_string(bytes);
  fprintf(stderr, "STREAM_FIXED %d %d%s\n", p.rank, p.id, line.c_str());
}

int choose(const Plan& p, int index) {
  CHECK_REPLAY(p.slots == 1 && p.position && index < scalar_burst_steps()*8 && !pulse_clock);
  return 0;
}

void stream_weights(const Plan& p, const Trace& t, cudaStream_t s) {
  const auto& cal = schedules.at(p.id);
  auto& trial = readings[t.call];
  const int n = scalar_burst_steps();
  CUDA_CHECK(cudaMemcpyAsync(&trial.routes, live_routes, sizeof(Routes), cudaMemcpyDeviceToHost, s));
  if (t.call < n) return;
  trial.mismatches = 0;
  // Each arm starts in each slot once per four repeats, including the
  // consecutive pairs masked by the preceding read-only pass.
  constexpr int order[4][4] = {{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
  const int rotation = ((t.call / n) - 1 + (t.call % n)) % 4;
  for (int j = 0; j < kStreamArms; ++j) {
    const int arm = order[rotation][j];
    trial.order[j] = arm;
    stamp<<<1, 1, 0, s>>>(&trial.stamps[j]);
#ifdef DGPP_HY41_WIRE
    CHECK_REPLAY(cal.local[arm]);
    CUDA_CHECK(__real_cudaGraphLaunch(cal.local[arm], s));
#else
    for (auto span : cal.spans[arm]) {
      auto* hashes = fingerprints + arm*kMaxStrips + span.start;
      walk_weights<<<span.count, 128, 0, s>>>(cal.strips + span.start, live_routes,
                                              reinterpret_cast<unsigned*>(hashes));
    }
#endif
  }
  stamp<<<1, 1, 0, s>>>(&trial.stamps[kStreamArms]);
  verify_walks<<<(cal.count+255)/256, 256, 0, s>>>(fingerprints, cal.count, &trial.mismatches);
#ifdef DGPP_HY41_WIRE
  CHECK_REPLAY(!pending.plan);
  pending = {&p, t.call, s};
#endif
}

void report_streams(const Plan& p) {
  if (p.slots != 1) return;
  auto& cal = schedules.at(p.id);
  const int n = scalar_burst_steps();
  for (auto* t : p.log) {
    const auto& tr = readings[t->call];
    CHECK_REPLAY(t->before >= 0 && t->before + p.rows < cal.limit);
    if (t->call < n) continue;
    CHECK_REPLAY(tr.mismatches == 0 && tr.stamps[0] >= t->finish);
    std::string payload, durations;
    for (const auto& layer : tr.routes.layer) {
      CHECK_REPLAY(layer.used >= 16 && layer.used <= p.rows * 16);
      bool seen[512]{};
      payload += " " + std::to_string(layer.used);
      for (int j = 0; j < layer.used; ++j) {
        const int id = layer.selected[j];
        CHECK_REPLAY(unsigned(id) < 512 && !seen[id]);
        seen[id] = true;
        payload += " " + std::to_string(id);
      }
    }
    for (int j = 0; j < kStreamArms; ++j) {
      CHECK_REPLAY(tr.stamps[j+1] > tr.stamps[j]);
      durations += " " + std::to_string(tr.order[j]) + " " +
                   std::to_string(tr.stamps[j+1]-tr.stamps[j]);
    }
    fprintf(stderr, "STREAM_TRIAL %d %d %d %d%s%s\n", p.rank, t->call, p.id, tr.mismatches,
            durations.c_str(), payload.c_str());
  }
#ifdef DGPP_HY41_WIRE
  report_wires(p, cal);
#endif
  CUDA_CHECK(cudaFree(cal.strips));
  schedules.erase(p.id);
  if (schedules.empty()) {
    CUDA_CHECK(cudaFree(live_routes));
    CUDA_CHECK(cudaFree(live_counts));
    CUDA_CHECK(cudaFree(fingerprints));
    CUDA_CHECK(cudaFreeHost(readings));
    readings = nullptr;
  }
}
