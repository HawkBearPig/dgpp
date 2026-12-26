// Included inside spec_trace.cu's anonymous namespace. Shift immutable
// weight reads only. A window is one fork of WeightPrefetcher::side_, not
// one kernel. Keep every dependency and leave the independent query,
// KV-B, router and mutable expert readers alone.
constexpr unsigned kStripe = 16 * 256;  // 64 KiB in 16-byte vectors

struct CalendarRead {
  const uint4 *matrix[3], *incoming;
  unsigned count, add, skip;
};

template <bool Interleaved>
__global__ __launch_bounds__(256) void calendar_reader(const __grid_constant__ CalendarRead d) {
  dgpp_pdl_wait();
  auto address = [&](unsigned i) {
    if constexpr (Interleaved) {
      // Match prefetch_ffn_input's ten triples followed by seventeen
      // pairs. Only the latent matrix donates a contiguous prefix.
      const unsigned s = i / kStripe;
      const unsigned m = s < 30 ? s % 3 : (s - 30) % 2;
      const unsigned j = (s < 30 ? s / 3 : 10 + (s - 30) / 2) * kStripe + i % kStripe;
      return (!m && j < d.add ? d.incoming : d.matrix[m]) + j;
    } else {
      if (i < d.add) return d.incoming + i;
      return d.matrix[0] + (i - d.add + d.skip);
    }
  };
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x, fold = 0;
#pragma unroll 1
  for (; i + kStripe < d.count; i += 2 * kStripe) {
    const auto a = __ldcg(address(i)), b = __ldcg(address(i + kStripe));
    fold ^= a.x ^ a.w ^ b.x ^ b.w;
  }
  if (i < d.count) {
    const auto a = __ldcg(address(i));
    fold ^= a.x ^ a.w;
  }
  __shared__ volatile unsigned sink[256];
  sink[threadIdx.x] = fold;
}

unsigned calendar_option(const char* name, unsigned fallback, unsigned maximum) {
  const char* value = std::getenv(name);
  if (!value) return fallback;
  char* end = nullptr;
  const long n = std::strtol(value, &end, 10);
  CHECK_REPLAY(value != end && !*end && n > 0 && n <= maximum);
  return unsigned(n);
}

void calendar_protect(Node node, const uint4* ptr, size_t bytes) {
  cudaKernelNodeAttrValue policy{}, observed{};
  auto& window = policy.accessPolicyWindow;
  window.base_ptr = const_cast<uint4*>(ptr);
  window.num_bytes = bytes;
  window.hitRatio = 1.f;
  window.hitProp = cudaAccessPropertyPersisting;
  window.missProp = cudaAccessPropertyNormal;
  constexpr auto attr = cudaKernelNodeAttributeAccessPolicyWindow;
  CUDA_CHECK(cudaGraphKernelNodeSetAttribute(node, attr, &policy));
  CUDA_CHECK(cudaGraphKernelNodeGetAttribute(node, attr, &observed));
  const auto& actual = observed.accessPolicyWindow;
  CHECK_REPLAY(actual.base_ptr == ptr && actual.num_bytes == bytes && actual.hitRatio == 1.f &&
               actual.hitProp == cudaAccessPropertyPersisting);
}

void variants(Plan& p, GraphHandle g, Graph& graph, unsigned long long flags) {
  if (p.slots != 1) return;
  const bool control = calendar_option("DGPP_HY41_CALENDAR_CONTROL", 0, 1);
  const unsigned bytes = calendar_option("DGPP_HY41_CALENDAR_KIB", 1024, 1024) << 10;
  const unsigned lead = bytes / sizeof(uint4);
  const unsigned reserve = calendar_option("DGPP_HY41_CALENDAR_RESERVE_MIB", 4, 18) << 20;
  CHECK_REPLAY(lead % kStripe == 0 && reserve >= bytes);
  // This limit belongs to the context. It is identical in every arm,
  // including Original. Never flush or reset L2 between timed replies.
  static size_t actual = 0;
  if (!actual) {
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, reserve));
    CUDA_CHECK(cudaDeviceGetLimit(&actual, cudaLimitPersistingL2CacheSize));
  }
  fprintf(stderr, "SPEC_L2_LIMIT %d %d %u %zu\n", p.rank, p.id, reserve, actual);
  CHECK_REPLAY(actual >= bytes && actual <= (18u << 20));

  struct Head {
    Node node;
    bool interleaved;
    CalendarRead read;
  };
  std::vector<Head> heads;
  auto candidate = [&](Node n) {
    return graph.has(n, "l2_prefetch_kernel") || graph.has(n, "prefetch_ffn_input");
  };
  Node previous = nullptr;
  unsigned fixed = 0, chain = 0, custom = 0, experts = 0, hybrid = 0;
  size_t payload = 0, head_vectors = 0;
  for (auto n : graph.order) {
    if (!candidate(n) && !graph.has(n, "prefetch_kv_b")) continue;
    ++fixed;
    const auto h = params(n);
    const bool interleaved = graph.has(n, "prefetch_ffn_input");
    const size_t vecs = interleaved ? 64 * kStripe : argument<size_t>(h, 1);
    CHECK_REPLAY(vecs && vecs <= (128u << 20) / sizeof(uint4));
    payload += vecs * sizeof(uint4);
    if (!candidate(n)) continue;
    Node prior = nullptr, source = nullptr;
    for (auto parent : graph.from.at(n)) {
      auto& edge = candidate(parent) ? prior : source;
      CHECK_REPLAY(!edge);
      edge = parent;
    }
    const auto& children = graph.to.at(n);
    if (!prior && std::none_of(children.begin(), children.end(), candidate)) continue;
    // Every later fork waits on both the previous side-stream read
    // and one main-stream producer. Subsequent ranges just wait on
    // the previous read. An independent reader has neither neighbor.
    CHECK_REPLAY(prior == previous && (prior || source));
    previous = n;
    ++chain;
    if (!source) continue;
    if (graph.has(source, "accum_ordered_vec_kernel")) ++experts;
    if (graph.has(source, "hybrid_packed_narrow_kernel")) ++hybrid;
    if (interleaved) ++custom;
    CHECK_REPLAY(h.gridDim.x == 16 && h.blockDim.x == 256 && h.gridDim.y == 1 &&
                 h.gridDim.z == 1 && h.blockDim.y == 1 && h.blockDim.z == 1 &&
                 h.sharedMemBytes == 0 && !h.extra && vecs >= lead);
    CalendarRead d{};
    d.count = unsigned(vecs);
    for (int i = 0; i < (interleaved ? 3 : 1); ++i) {
      d.matrix[i] = argument<const uint4*>(h, i);
      CHECK_REPLAY(d.matrix[i] && !(reinterpret_cast<size_t>(d.matrix[i]) & 15));
    }
    head_vectors += vecs;
    heads.push_back({n, interleaved, d});
  }
  fprintf(stderr, "SPEC_CALENDAR_LAYOUT %d %d %u %u %u %u %u %d\n", p.rank, p.id,
          chain, custom, experts, hybrid, bytes, int(control));
  CHECK_REPLAY(heads.size() == 176 && experts == 41 && hybrid == 37 &&
               chain == (p.rows >= 3 ? 300 : 382) && custom == (p.rows >= 3 ? 41 : 0) &&
               fixed == (p.rows >= 3 ? 384 : p.rows == 2 ? 466 : 465));
  // Move the prefix of windows 1..175 to their predecessor. The first
  // reader gains a prefix, the last loses one. All other lengths stay
  // identical. In the control boot arm 1 replays the new address loop
  // at the original fork and with the original addresses.
  const size_t moved = (heads.size() - 1) * bytes;
  for (int arm = 1; arm <= 3; ++arm) {
    const bool advance = arm >= 2;
    const bool replace = advance || control;
    const bool protect = arm == 3 || (arm == 1 && !control);
    GraphHandle t;
    CUDA_CHECK(cudaGraphClone(&t, g));
    size_t total = 0, shifted = 0, protected_bytes = 0;
    for (size_t i = 0; i < heads.size(); ++i) {
      const auto& head = heads[i];
      Node c;
      CUDA_CHECK(cudaGraphNodeFindInClone(&c, head.node, t));
      CalendarRead d = head.read;
      const size_t donor = i + advance;
      d.skip = i ? lead : 0;
      d.add = donor && donor < heads.size() ? lead : 0;
      if (d.add) d.incoming = heads[donor].read.matrix[0];
      CHECK_REPLAY(!head.interleaved || (d.add == lead && d.skip == lead && lead <= 27 * kStripe));
      d.count = d.count + d.add - d.skip;
      CHECK_REPLAY(d.count > 0);
      total += d.count;
      if (advance && d.add) shifted += bytes;
      if (replace) {
        auto h = params(head.node);
        h.func = head.interleaved ? reinterpret_cast<void*>(calendar_reader<true>)
                                  : reinterpret_cast<void*>(calendar_reader<false>);
        void* args[] = {&d};
        h.kernelParams = args;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(c, &h));
      }
      if (protect && d.add) {
        calendar_protect(c, d.incoming, bytes);
        protected_bytes += bytes;
      }
    }
    CHECK_REPLAY(total == head_vectors && shifted == (advance ? moved : 0) &&
                 protected_bytes == (protect ? moved : 0));
    CUDA_CHECK(__real_cudaGraphInstantiate(&p.arm[arm], t, flags));
    CUDA_CHECK(cudaGraphDestroy(t));
    fprintf(stderr, "SPEC_CALENDAR_ARM %d %d %d %zu %zu %zu\n", p.rank, p.id, arm,
            replace ? heads.size() : 0, shifted, protected_bytes);
  }
  fprintf(stderr, "SPEC_CALENDAR %d %d %d %d %u %zu %zu %zu %zu\n", p.rank, p.id, p.slots,
          p.rows, fixed, payload, heads.size(), moved, actual);
}

int choose(const Plan& p, int index) {
  static const int burst = scalar_burst_steps();
  CHECK_REPLAY(p.slots == 1 && p.position && index < 18 * burst);
  constexpr int order[4][4] = {{0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
  const int trial = index / burst - 2;
  return trial < 0 ? 0 : order[trial / 4][trial % 4];
}
