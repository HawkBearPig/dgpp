extern "C" bool hy41_piece(Params*, int part, int rows);

void pipeline(GraphHandle g, Node first, Node last, int rows, int arm) {
  auto gate = params(first), down = params(last);
  CHECK_REPLAY(argument<void*>(gate, 6) == argument<void*>(down, 0) &&
               argument<void*>(down, 7) && !argument<void*>(gate, 7));
  for (int k : {2,3,4})
    CHECK_REPLAY(argument<void*>(gate, k) == argument<void*>(down, k));
  auto piece = [&](int part) {
    auto h = part == 2 || part == 3 ? down : gate;
    CHECK_REPLAY(hy41_piece(&h, part, rows));
    return h;
  };
  auto add = [&](Params h, Node src) {
    Node n;
    CUDA_CHECK(cudaGraphAddKernelNode(&n, g, &src, 1, &h));
    return n;
  };
  auto join = [&](Node n) {
    CUDA_CHECK(cudaGraphAddDependencies(g, &n, &last, nullptr, 1));
  };
  // The last node retains the original join with the reader. Before
  // that join the reader can only read immutable weights and tile IDs.
  if (arm == 3) {
    auto h = piece(4);
    void* args[10];
    std::copy_n(gate.kernelParams, 9, args);
    args[7] = down.kernelParams[7];
    args[9] = down.kernelParams[1];
    h.kernelParams = args;
    join(add(h, first));
  } else {
    Node tail = add(piece(1), first);
    Node head = add(piece(2), arm == 1 ? tail : first);
    if (arm == 2) join(tail);
    join(head);
  }
  // Read the cloned node's argument array before modifying the node.
  auto prefix = piece(0), rest = piece(3);
  CUDA_CHECK(cudaGraphKernelNodeSetParams(first, &prefix));
  CUDA_CHECK(cudaGraphKernelNodeSetParams(last, &rest));
}

template<class Map>
void observe_layer(GraphHandle g, Graph& a, Map mapped, Node transfer, int layer, int rows) {
  auto h = params(transfer);
  const Word* src = argument<const Word*>(h, 2);
  int count = 1536*rows;
  CHECK_REPLAY(src == argument<const Word*>(h, 3) && argument<unsigned>(h, 4) == unsigned(count));
  for (int after : {0,1}) {
    std::vector<Node> prev, next;
    for (auto x : after ? a.to.at(transfer) : a.from.at(transfer))
      (after ? next : prev).push_back(mapped(x));
    (after ? prev : next).push_back(mapped(transfer));
    CHECK_REPLAY(!prev.empty() && !next.empty());
    auto* dest = scratch + (2*layer+after)*count;
    void* args[] = {&src, &dest, &count};
    Params q{};
    q.func = reinterpret_cast<void*>(capture_words);
    q.gridDim = dim3((count+255)/256);
    q.blockDim = dim3(256);
    q.kernelParams = args;
    Node observer;
    CUDA_CHECK(cudaGraphAddKernelNode(&observer, g, prev.data(), prev.size(), &q));
    for (auto x : next) CUDA_CHECK(cudaGraphAddDependencies(g, &observer, &x, nullptr, 1));
  }
}

template<class Map>
void observe_ids(GraphHandle g, Map mapped, Node gate, Node down, Node table, int layer) {
  auto v = params(gate);
  auto* record = &routed->layer[layer];
  auto* seen = differences+layer;
  void* args[] = {&record, v.kernelParams[2], v.kernelParams[3], v.kernelParams[4], &seen};
  Params q{};
  q.func = reinterpret_cast<void*>(note);
  q.gridDim = dim3(1);
  q.blockDim = dim3(128);
  q.kernelParams = args;
  Node builder = mapped(table), end = mapped(down), observer;
  CUDA_CHECK(cudaGraphAddKernelNode(&observer, g, &builder, 1, &q));
  CUDA_CHECK(cudaGraphAddDependencies(g, &observer, &end, nullptr, 1));
}

extern "C" bool hy41_progressive(Params*, bool gate, int policy, int rows);
Progress* progress_data = nullptr;
__global__ void progress_counts(const Progress* layers, Trace* t) {
  for (unsigned j = 0; j < kLayers; ++j) {
    t->tried[j] = layers[j].live;
    t->missed[j] = layers[j].missed;
  }
}

void progressive(Node first, Node last, int layer, int rows, int arm) {
  auto gate = params(first), down = params(last);
  CHECK_REPLAY(argument<void*>(gate, 6) == argument<void*>(down, 0) &&
               argument<void*>(down, 7) && !argument<void*>(gate, 7));
  for (int k : {2,3,4})
    CHECK_REPLAY(argument<void*>(gate, k) == argument<void*>(down, k));
  auto* state = progress_data+layer;
  void *prefix[12], *rest[11];
  std::copy_n(gate.kernelParams, 9, prefix);
  std::copy_n(down.kernelParams, 9, rest);
  prefix[7] = rest[7];
  prefix[9] = rest[1];
  prefix[10] = rest[9] = &state;
  prefix[11] = rest[10] = &arm;
  gate.kernelParams = prefix;
  down.kernelParams = rest;
  CHECK_REPLAY(hy41_progressive(&gate, true, arm, rows) &&
               hy41_progressive(&down, false, arm, rows));
  CUDA_CHECK(cudaGraphKernelNodeSetParams(first, &gate));
  CUDA_CHECK(cudaGraphKernelNodeSetParams(last, &down));
}

extern "C" bool hy41_serial_pair(Params*, Params*, int rows);

template<class Map>
void native_pair(Map mapped, Node first, Node last, int rows, int arm) {
  // GetParams borrows storage from its node. Shrinking the gate signature
  // in place can invalidate that storage before SetParams copies the inputs.
  // Read the immutable source graph and write only to the clone.
  auto gate = params(first), down = params(last);
  CHECK_REPLAY(hy41_serial_pair(&gate, &down, rows));
  CHECK_REPLAY(argument<void*>(gate, 10) == argument<void*>(down, 7) &&
               argument<void*>(gate, 6) == argument<void*>(down, 0) &&
               argument<void*>(gate, 7) == argument<void*>(down, 5));
  if (arm & 1) return;
  void* unused = nullptr;
  void* prefix[9];
  std::copy_n(gate.kernelParams, 9, prefix);
  prefix[7] = &unused;
  gate.kernelParams = prefix;
  void* args[9];
  std::copy_n(down.kernelParams, 5, args);
  args[5] = args[6] = &unused;
  args[7] = down.kernelParams[5];
  args[8] = down.kernelParams[6];
  down.kernelParams = args;
  auto replace = [&](Node src, const Params& h) {
    const Node dst = mapped(src);
    CHECK_REPLAY(dst != src);
    CUDA_CHECK(cudaGraphKernelNodeSetParams(dst, &h));
    const auto installed = params(dst);
    CHECK_REPLAY(installed.func == h.func && installed.gridDim.y == h.gridDim.y);
    for (int i = 0; i < 9; ++i) {
      size_t offset, bytes;
      CUDA_CHECK(cudaFuncGetParamInfo(h.func, i, &offset, &bytes));
      CHECK_REPLAY(!std::memcmp(h.kernelParams[i], installed.kernelParams[i], bytes));
    }
  };
  replace(first, gate);
  replace(last, down);
}
