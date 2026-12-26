// A second experiment for the adaptive verifier. Arm zero is the shipped
// graph. Remove the early O read, the KV-B read, or both. Retain the
// original O read after rotation/selection when the early one is off.
void attention_variants(Plan& p, GraphHandle g, Graph& a, unsigned long long flags) {
  std::vector<Node> bus, absorb;
  for (auto n : a.order) {
    if (a.has(n, "bus_allreduce")) bus.push_back(n);
    if (a.has(n, "absorb_narrow_kernel") && absorb.size() < 42) absorb.push_back(n);
  }
  CHECK_REPLAY(bus.size() == 239 && absorb.size() == 42);
  for (int mode = 1; mode <= 3; ++mode) {
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    auto copy = [&](Node n) {
      Node c;
      CUDA_CHECK(cudaGraphNodeFindInClone(&c, n, t));
      return c;
    };
    size_t layers = 0;
    for (int i = 0; i < 216; ++i) {
      Node gather = bus[i];
      int size = argument<unsigned>(params(gather), 4);
      if (!a.has(gather, "BusTokenGraphView") || !(size == 400 * p.rows || size == 432 * p.rows))
        continue;
      Node key = nullptr, unpack = nullptr;
      for (Node n : a.to.at(gather)) {
        if (a.has(n, "unpack_low")) unpack = n;
        if (a.has(n, "l2_prefetch_kernel") || a.has(n, "prefetch_kv_b")) key = n;
      }
      Node dot = absorb.at(layers++);
      const auto h = params(dot);
      const int heads = argument<int>(h, 4);
      CHECK_REPLAY(key && unpack && a.from.at(key).size() == 1 && a.to.at(key).size() == 1 &&
                   a.has(a.to.at(key)[0], "packed_narrow_kernel") &&
                   argument<const void*>(h, 1) == argument<const void*>(params(key), 0) &&
                   heads == (size == 400 * p.rows ? 16 : 8) && argument<int>(h, 5) == 512 &&
                   argument<size_t>(params(key), 1) == size_t(heads) * (192 + 256) * 512 * 2 / 16);
      if (mode & 2) CUDA_CHECK(cudaGraphDestroyNode(copy(key)));
      if (mode & 1) {
        // Preserve the side stream's other parent and its successors.
        CHECK_REPLAY(a.to.at(unpack).size() == 1 && a.from.at(dot).size() == 1);
        Node norm = a.to.at(unpack)[0], prior = a.from.at(dot)[0], reader = nullptr;
        for (auto n : a.to.at(norm))
          if (a.has(n, "l2_prefetch_kernel")) reader = n;
        CHECK_REPLAY(reader && a.has(norm, "norm_append_kernel") &&
                     argument<size_t>(params(reader), 1) == (8u << 16) &&
                     (a.has(prior, "rotate_queries_kernel") || a.has(prior, "ordered_groups_kernel") ||
                      a.has(prior, "save_groups_kernel")));
        Node early = copy(norm), late = copy(prior), dest = copy(reader);
        cudaGraphEdgeData e{};
        e.from_port = cudaGraphKernelNodePortProgrammatic;
        e.type = cudaGraphDependencyTypeProgrammatic;
        CUDA_CHECK(cudaGraphRemoveDependencies(t, &early, &dest, &e, 1));
        CUDA_CHECK(cudaGraphAddDependencies(t, &late, &dest, &e, 1));
      }
    }
    CHECK_REPLAY(layers == 42);
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[mode], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
  }
}
