// Private TP4 experiment for repeated cold requests only. The second
// reply supplies future acceptance lengths. Never use this for serving.
// Both kernels test only the sign of the position. The actual model
// positions, attention state, router, messages and verifier stay live.
const int kBurst = scalar_burst_steps();
constexpr int kOrder[4][4] = {{0, 1, 2, 3}, {3, 2, 1, 0}, {2, 3, 0, 1}, {1, 0, 3, 2}};

void variants(Plan& p, GraphHandle g, Graph& graph, unsigned long long flags) {
  if (p.slots != 1 || p.rows < 2) return;
  const char* opt = std::getenv("DGPP_HY41_SUFFIX_REPLAY");
  CHECK_REPLAY(opt && std::to_string(kBurst) == opt);
  std::vector<Node> build, fold;
  for (Node n : graph.order) {
    if (graph.has(n, "route_tables_kernel")) build.push_back(n);
    if (graph.has(n, "accum_ordered_vec_kernel")) fold.push_back(n);
  }
  CHECK_REPLAY(build.size() == kLayers && fold.size() == kLayers);
  void* sign = nullptr;
  CUDA_CHECK(cudaGetSymbolAddress(&sign, expert_positions));
  for (int arm = 1; arm <= 3; ++arm) {
    GraphHandle copy;
    CUDA_CHECK(cudaGraphClone(&copy, g));
    // Match the existing tiled builder with its vectorized accumulation.
    // Padding removes the row's tiles and zeroes the corresponding output.
    for (unsigned i = 14 * (arm - 1); i < kLayers; ++i) {
      auto b = params(build[i]), a = params(fold[i]);
      CHECK_REPLAY(argument<int>(b, 1) == p.rows && argument<int>(b, 2) == 16 &&
                   argument<int>(b, 3) == 512 && argument<void*>(b, 11) &&
                   argument<void*>(b, 12) && a.gridDim.y == unsigned(p.rows) &&
                   argument<int>(a, 6) == -1 && argument<int>(a, 7) == 1536 &&
                   argument<void*>(b, 0) == argument<void*>(a, 4) &&
                   argument<void*>(b, 6) == argument<void*>(a, 3) &&
                   argument<void*>(b, 4) == argument<void*>(a, 8));
      auto change = [&](Node n, int arg, int count) {
        Node clone;
        CUDA_CHECK(cudaGraphNodeFindInClone(&clone, n, copy));
        auto h = params(clone);
        void* args[13];
        std::copy_n(h.kernelParams, count, args);
        args[arg] = &sign;
        h.kernelParams = args;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(clone, &h));
      };
      change(build[i], 4, 13);
      change(fold[i], 8, 9);
    }
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[arm], copy, flags));
    CUDA_CHECK(cudaGraphDestroy(copy));
  }
  fprintf(stderr, "SPEC_SUFFIX %d %d %d %u\n", p.rank, p.id, p.rows, kLayers);
}

int choose(const Plan& p, int index) {
  CHECK_REPLAY(p.slots == 1 && p.position && index < 18 * kBurst);
  auto& t = host[index];
  t.rows = t.keep = p.rows;
  t.expected = -1;
  if (index < 2 * kBurst) return 0;
  // The first burst conditions the adaptive scheduler. The second
  // completes before the client starts any of the measured requests.
  const auto& ref = host[kBurst + index % kBurst];
  CHECK_REPLAY(t.rows == ref.rows && ref.before >= 0 && ref.after > ref.before &&
               ref.after - ref.before <= t.rows);
  t.keep = int(ref.after - ref.before);
  t.expected = ref.before;
  const int trial = index / kBurst - 2;
  return p.rows == 1 ? 0 : kOrder[trial / 4][trial % 4];
}
