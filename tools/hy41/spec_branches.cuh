#if defined(DGPP_HY41_WAVE)
#include "spec_wave.cuh"
#elif defined(DGPP_HY41_CALENDAR)
#include "spec_calendar.cuh"
#elif defined(DGPP_HY41_OCCUPANCY)
#include "occupancy_branches.cuh"
#elif defined(DGPP_HY41_STAGED_OUTPUT)
#include "staged_branches.cuh"
#else
#include "attention_branches.cuh"

// Matched one-request alternatives for the 2, 3 and 4 row graphs.
// Arm zero is the live capture (high query only). Arm one omits that
// read. Arm two adds the router read. Arm three keeps only the router.
// Keep all products, verifier decisions, transfers and DFly proposals.
void variants(Plan& p, GraphHandle g, Graph& a, unsigned long long flags) {
  if (p.slots != 1 || p.rows < 2) return;
  if (std::getenv("DGPP_HY41_REPLAY_ATTENTION")) {
    fprintf(stderr, "SPEC_ATTENTION %d %d\n", p.rank, p.id);
    return attention_variants(p, g, a, flags);
  }
  std::vector<Node> bus, router;
  Node reader = nullptr;
  for (auto n : a.order) {
    if (a.has(n, "bus_allreduce")) bus.push_back(n);
    if (a.has(n, "grouped_router_dots_kernel")) router.push_back(n);
    if (a.has(n, "l2_prefetch_kernel") && params(n).gridDim.x == 16 && !reader) reader = n;
  }
  CHECK_REPLAY(bus.size() == 239 && router.size() == 41 && reader);
  for (int mode = 1; mode <= 3; mode++) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto copy = [&](Node n) {
      Node c;
      CUDA_CHECK(cudaGraphNodeFindInClone(&c, n, t));
      return c;
    };
    auto insert = [&](Node from, Node to, const void* data, size_t bytes) {
      CHECK_REPLAY(data && !((size_t)data & 15) && !(bytes % 16));
      auto h = params(reader);
      size_t v = bytes / 16;
      void* args[] = {&data, &v};
      h.kernelParams = args;
      Node src = copy(from), dst = copy(to), r;
      CUDA_CHECK(cudaGraphAddKernelNode(&r, t, &src, 1, &h));
      CUDA_CHECK(cudaGraphAddDependencies(t, &r, &dst, nullptr, 1));
    };
    int layers = 0;
    for (int i = 0; i < 216; i++) {
      auto n = bus[i];
      int size = argument<unsigned>(params(n), 4);
      if (!a.has(n, "BusTokenGraphView") || !(size == 400 * p.rows || size == 432 * p.rows))
        continue;
      auto out = bus[i + 1];
      CHECK_REPLAY(a.from.at(n).size() == 1 && a.from.at(out).size() == 2);
      Node query = nullptr, projection = nullptr;
      for (Node x : a.from.at(out)) {
        if (a.has(x, "l2_prefetch_kernel"))
          query = x;
        else
          projection = x;
      }
      CHECK_REPLAY(query && projection && a.from.at(query).size() == 1 &&
                   a.from.at(query)[0] == a.from.at(n)[0] && a.to.at(query).size() == 1);
      auto h = params(query);
      const auto vecs = argument<size_t>(h, 1);
      CHECK_REPLAY(h.gridDim.x == 16 && h.blockDim.x == 256 &&
                   (vecs == 3 * (1u << 16) || vecs == 6 * (1u << 16)));
      if (mode & 1) CUDA_CHECK(cudaGraphDestroyNode(copy(query)));
      if (layers && (mode & 2)) {
        auto z = params(router.at(layers - 1));
        CHECK_REPLAY(argument<int>(z, 6) == 3072 && argument<int>(z, 7) == 512);
        insert(projection, bus[i + 2], argument<const void*>(z, 1), 512 * 3072 * 2);
      }
      layers++;
    }
    CHECK_REPLAY(layers == 42);
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[mode], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
}
int choose(const Plan& p, int index) {
  if (p.slots != 1 || p.rows < 2) return 0;
  // Use a deterministic mix of the launch index, independent of clocks,
  // the chosen depth and the token. All four ranks take the same arm.
  unsigned v = (unsigned(index) + 1) * 2654435769u;
  v ^= v >> 16;
  v *= 0x7feb352du;
  v ^= v >> 15;
  return v & 3;
}
#endif
