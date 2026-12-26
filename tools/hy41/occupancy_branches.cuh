// Hold the compiled projection, data flow, prefetch and all graph edges
// fixed. Reserve unused dynamic space so the original kernel pays the
// staged kernel's shared-memory footprint without issuing its extra IO.
extern "C" bool hy41_stage_output(cudaKernelNodeParams*, int, const void**);

void variants(Plan& p, GraphHandle g, Graph& graph, unsigned long long flags) {
  if (p.slots != 1) return;
  int device = 0, sms = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  for (int arm = 1; arm <= 3; ++arm) {
    GraphHandle copy;
    CUDA_CHECK(cudaGraphClone(&copy, g));
    unsigned layers = 0;
    for (Node n : graph.order) {
      if (!graph.has(n, "packed_narrow_kernel")) continue;
      auto original = params(n), staged = original;
      const void* weights[2];
      if (!hy41_stage_output(&staged, p.rows, weights)) continue;
      CHECK_REPLAY(graph.from.at(n).size() == 1 && graph.has(graph.from.at(n)[0], "bus_allreduce"));
      cudaFuncAttributes baseline{}, replacement{};
      CUDA_CHECK(cudaFuncGetAttributes(&baseline, original.func));
      CUDA_CHECK(cudaFuncGetAttributes(&replacement, staged.func));
      CHECK_REPLAY(original.sharedMemBytes == 0 && staged.sharedMemBytes == 0 &&
                   baseline.sharedSizeBytes < replacement.sharedSizeBytes / 2);
      auto h = arm == 3 ? staged : original;
      if (arm != 3)
        h.sharedMemBytes = replacement.sharedSizeBytes / (arm == 1 ? 2 : 1) - baseline.sharedSizeBytes;
      Node clone;
      CUDA_CHECK(cudaGraphNodeFindInClone(&clone, n, copy));
      CUDA_CHECK(cudaGraphKernelNodeSetParams(clone, &h));
      const auto check = params(clone);
      CHECK_REPLAY(check.func == h.func && check.sharedMemBytes == h.sharedMemBytes);
      if (!layers) {
        auto record = [&](int mode, const cudaKernelNodeParams& launch) {
          cudaFuncAttributes attr{};
          int limit = 0;
          CUDA_CHECK(cudaFuncGetAttributes(&attr, launch.func));
          CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &limit, launch.func, int(launch.blockDim.x), launch.sharedMemBytes));
          std::fprintf(stderr, "SPEC_RESIDENCE %d %d %d %d %d %u %u %d %zu %u %d\n",
                       p.rank, p.id, p.rows, mode, sms, launch.gridDim.x, launch.blockDim.x,
                       attr.numRegs, attr.sharedSizeBytes, launch.sharedMemBytes, limit);
        };
        if (arm == 1) record(0, original);
        record(arm, h);
      }
      ++layers;
    }
    CHECK_REPLAY(layers == kLayers);
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[arm], copy, flags));
    CUDA_CHECK(cudaGraphDestroy(copy));
  }
  std::fprintf(stderr, "SPEC_STAGED %d %d %d %u %u\n", p.rank, p.id, p.rows, kLayers, 2*kLayers);
}

int choose(const Plan& p, int index) {
  static const int burst = scalar_burst_steps();
  CHECK_REPLAY(p.slots == 1 && p.position && index < 18 * burst);
  constexpr int order[4][4] = {{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
  const int trial = index / burst - 2;
  return trial < 0 ? 0 : order[trial / 4][trial % 4];
}
