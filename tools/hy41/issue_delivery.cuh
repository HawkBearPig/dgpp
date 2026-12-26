// Counterfactual. Every real producer still computes its result, every
// bus kernel exchanges that result and every delivery is checked. Only
// the first activation consumer can run without waiting on the bus.
// This file is included in namespace issue by the private issue target.
constexpr int kPayload = 18896;  // all sends and delivered words per row
constexpr int kStride = 4*kSliding*kPayload;
constexpr int kPair = 768*5 + 3072*2;
Word *saved = nullptr, *actual = nullptr, *active = nullptr;
Tick* starts = nullptr;
unsigned* errors = nullptr;

void init() {
  if (!delivery() || saved) return;
  CUDA_CHECK(cudaMalloc(&saved, size_t(kStride)*scalar_burst_steps()*sizeof(Word)));
  CUDA_CHECK(cudaMalloc(&actual, kStride*sizeof(Word)));
  if (residual()) CUDA_CHECK(cudaMalloc(&active, 4*kSliding*kPair*sizeof(Word)));
  CUDA_CHECK(cudaMalloc(&starts, kSliding*5*sizeof(Tick)));
  CUDA_CHECK(cudaMalloc(&errors, sizeof(unsigned)));
}

void shutdown() {
  if (!saved) return;
  if (active) CUDA_CHECK(cudaFree(active));
  for (void* p : std::vector<void*>{saved, actual, starts, errors}) CUDA_CHECK(cudaFree(p));
  saved = actual = active = nullptr;
  starts = nullptr;
  errors = nullptr;
}

struct Message {
  Word *dst, *gold, *sent;
  Tick* begin;
  int first, count, size, n;
};

// All offsets including owner runs are aligned uint4 vectors. The same
// thread saves the current sender and overwrites that position in dst.
enum Action { RecordSender, RecordDelivery, Prepare };
template<Action job>
__global__ void transfer(Message a) {
  dgpp_pdl_wait();
  if constexpr (job == Prepare) {
    if (!threadIdx.x && !blockIdx.x) *a.begin = now();
  } else if (interval_call < a.n) {
    return;
  }
  const int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (8*i >= a.size) return;
  auto* dst = reinterpret_cast<uint4*>(a.dst);
  auto* base = a.gold + (interval_call % a.n)*kStride;
  auto* result = reinterpret_cast<uint4*>(base + a.count);
  int j = i - a.first/8;
  if constexpr (job == RecordDelivery) {
    result[i] = dst[i];
  } else {
    if (j >= 0 && 8*j < a.count)
      reinterpret_cast<uint4*>(job == Prepare ? a.sent : base)[j] = dst[i];
    if constexpr (job == Prepare) dst[i] = result[i];
  }
}

template<class Map>
Node branch(GraphHandle graph, const Graph& dag, Map mapped, Node old, Message data,
            Action action) {
  std::vector<Node> from, to;
  const bool after = action == RecordDelivery;
  for (Node x : after ? dag.to.at(old) : dag.from.at(old))
    (after ? to : from).push_back(mapped(x));
  (after ? from : to).push_back(mapped(old));
  CHECK_REPLAY(!from.empty() && !to.empty());
  void* args[] = {&data};
  Params h{};
  h.func = action == RecordSender ? reinterpret_cast<void*>(transfer<RecordSender>) :
           after ? reinterpret_cast<void*>(transfer<RecordDelivery>) :
                   reinterpret_cast<void*>(transfer<Prepare>);
  h.gridDim = dim3((data.size+1023)/1024);
  h.blockDim = dim3(128);
  h.kernelParams = args;
  Node mark;
  CUDA_CHECK(cudaGraphAddKernelNode(&mark, graph, from.data(), from.size(), &h));
  for (Node v : to) CUDA_CHECK(cudaGraphAddDependencies(graph, &mark, &v, nullptr, 1));
  return mark;
}

template<class Map>
void move_delivery(const Plan& p, GraphHandle t, const Graph& a, Map mapped,
                   const std::vector<Node>& bus, const Interval& w, int site, int arm) {
  const int stride = kPayload*p.rows;
  int offset = site*stride;
  for (int j = 0; j < 5; ++j) {
    Node old = bus[w.m+j];
    auto h = params(old);
    const bool gather = a.has(old, "BusTokenGraphView");
    CHECK_REPLAY((gather ? a.has(old, "bus_allreduce_flag") :
                           a.has(old, "bus_allreduce_write")) && h.kernelParams && !h.extra);
    const int count = argument<unsigned>(h, 4), size = gather ? 4*count : count;
    Word* target = argument<Word*>(h, 3);
    const int first = gather ? p.rank*count : 0;
    CHECK_REPLAY(argument<Word*>(h, 2) == target + first && !(count%8) &&
                 !(reinterpret_cast<uintptr_t>(target) & 15) && offset+count+size <= kStride);
    Message data{target, saved+offset, actual+offset, starts+5*site+j, first,
                 count, size, scalar_burst_steps()};
    offset += count+size;
    if (arm == 4) {
      for (auto action : {RecordSender, RecordDelivery})
        branch(t, a, mapped, old, data, action);
      continue;
    }
    Node prepare = branch(t, a, mapped, old, data, Prepare);
    Node exchange = mapped(old), next = mapped(bus[w.m+j+1]);
    auto* received = data.sent+count;
    void* args[8];
    std::copy_n(h.kernelParams, 8, args);
    args[2] = &data.sent;
    args[3] = &received;
    h.kernelParams = args;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(exchange, &h));
    // Even with the activation already available, collectives cannot
    // overtake each other. Their source and destination slots are private.
    CUDA_CHECK(cudaGraphAddDependencies(t, &exchange, &next, nullptr, 1));
    const int selected = (site + rotation()) % 5;
    if (arm != 3 && !(arm == 2 && j == selected)) continue;
    Node consumer = nullptr;
    for (Node n : a.to.at(old)) {
      // KV prefetch remains behind the real gather. It does not use
      // the delivered activation and is outside this intervention.
      if (a.has(n, "prefetch_kv_b")) continue;
      CHECK_REPLAY(!consumer);
      consumer = n;
    }
    CHECK_REPLAY(consumer &&
                 (j == 0 ? consumer == w.product[0] :
                  j == 1 ? consumer == w.hc[0] :
                  j == 2 ? a.has(consumer, "unpack_low") :
                  j == 3 ? consumer == w.hc[1] : a.has(consumer, "unpack_kernel")));
    change_edge(t, exchange, mapped(consumer), prepare, 0);
  }
  CHECK_REPLAY(offset == (site+1)*stride);
}

// The two exchanges feeding a residual update have a single writer.
// Use private storage directly in that projection and in the exchange.
// This leaves the timed graph free of preparation nodes. The activation
// copy is common to all three arms and precedes the graph timestamp.
void stage(const Plan& p, const Trace* t, cudaStream_t s) {
  if (!residual() || !t->arm) return;
  const Word* src = saved + (t->call%scalar_burst_steps())*kStride;
  CUDA_CHECK(cudaMemcpyAsync(active, src, kSliding*kPair*p.rows*sizeof(Word),
                             cudaMemcpyDeviceToDevice, s));
}

int pair_slot(int site, int j, int rows) {
  CHECK_REPLAY(j == 1 || j == 3);
  return rows*(site*kPair + (j == 3 ? 5*768 : 0));
}

template<class Map>
void residual_pair(const Plan& p, GraphHandle t, const Graph& a, Map mapped,
                   const std::vector<Node>& bus, const Interval& w, int site, int arm) {
  for (int j : {1,3}) {
    Node old = bus[w.m+j], writer = w.product[j == 1 ? 0 : 4], hc = w.hc[j/2];
    auto h = params(old), q = params(writer), c = params(hc);
    auto group = argument<Group>(q, 0);
    const int offset = pair_slot(site, j, p.rows);
    const int count = argument<unsigned>(h, 4), first = j == 1 ? p.rank*count : 0;
    auto* dst = argument<Word*>(h, 3);
    CHECK_REPLAY(a.to.at(old) == std::vector<Node>{hc} &&
                 a.from.at(hc) == std::vector<Node>{old} &&
                 count == (j == 1 ? 768 : 3072)*p.rows && group.count == (j == 1 ? 2 : 1) &&
                 group.p[0].out == dst+first && argument<Word*>(h, 2) == dst+first &&
                 argument<const Word*>(c, 1) == dst && !argument<const Word*>(c, 2) &&
                 argument<bool>(c, 12) == (j == 1));
    if (arm == 4) {
      Message data{dst, saved+offset, nullptr, nullptr, first, count, 3072*p.rows,
                   scalar_burst_steps()};
      for (auto action : {RecordSender, RecordDelivery}) {
        [[maybe_unused]] auto record = branch(t, a, mapped, old, data, action);
#ifdef DGPP_HY41_KERNEL_TRACE
        fprintf(stderr, "ISSUE_SEED %d %d %d %d %llu\n", p.rank, p.id, w.m+j, int(action),
                (unsigned long long)timeline::id(record));
#endif
      }
      continue;
    }
    auto* sent = actual + offset;
    auto* received = sent + count;
    auto* activation = active + offset + count;
    group.p[0].out = sent;
    void* product_args[]{&group, q.kernelParams[1], q.kernelParams[2], q.kernelParams[3]};
    q.kernelParams = product_args;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(writer), &q));
    void* bus_args[8];
    std::copy_n(h.kernelParams, 8, bus_args);
    bus_args[2] = &sent;
    bus_args[3] = &received;
    h.kernelParams = bus_args;
    Node exchange = mapped(old), next = mapped(bus[w.m+j+1]);
    CUDA_CHECK(cudaGraphKernelNodeSetParams(exchange, &h));
    void* hc_args[13];
    std::copy_n(c.kernelParams, 13, hc_args);
    hc_args[1] = &activation;
    c.kernelParams = hc_args;
    CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(hc), &c));
    CUDA_CHECK(cudaGraphAddDependencies(t, &exchange, &next, nullptr, 1));
    if (arm != (j == 3 ? 2 : 3)) continue;
    // Admit the residual grid at exactly the same dependencies as
    // the exchange, including the query reader join for the sum.
    const auto& parents = a.from.at(old);
    CHECK_REPLAY(std::find(parents.begin(), parents.end(), writer) != parents.end());
    change_edge(t, exchange, mapped(hc), mapped(writer), 0);
    for (Node x : parents) if (x != writer) {
      Node from = mapped(x), to = mapped(hc);
      CUDA_CHECK(cudaGraphAddDependencies(t, &from, &to, nullptr, 1));
    }
  }
}

int checked_words(const Plan& p) { return (residual() ? kPair : kPayload)*kSliding*p.rows; }

// Transfer checks are outside the graph timestamps in all three arms.
// Compare both the actual sender and actual receive, including gather
// owner portions. No observer goes between a send and its consumer.
void finish(const Plan& p, Trace* t, cudaStream_t s) {
  if (!delivery() || !t->arm) return;
  auto* ref = saved + (t->call%scalar_burst_steps())*kStride;
  CUDA_CHECK(cudaMemsetAsync(errors, 0, sizeof(unsigned), s));
  compare_words<<<192, 256, 0, s>>>(ref, actual, checked_words(p), errors);
  CUDA_CHECK(cudaMemcpyAsync(&t->wrong, errors, sizeof(unsigned), cudaMemcpyDeviceToHost, s));
  if (residual()) return;
  CUDA_CHECK(cudaMemcpyAsync(t->release, starts, sizeof(t->release), cudaMemcpyDeviceToHost, s));
}

void dump(const Plan& p, const Trace* t) {
  if (!delivery() || !t->arm) return;
  CHECK_REPLAY(!t->wrong && t->call >= 2*scalar_burst_steps());
  std::string values;
  if (!residual()) for (Tick v : t->release) {
    CHECK_REPLAY(t->start <= v && v < t->finish);
    values += " " + std::to_string(v-t->start);
  }
  fprintf(stderr, "ISSUE_MATCH %d %d %d %d %u%s\n", p.rank, t->call, t->arm,
          checked_words(p), t->wrong, values.c_str());
}
