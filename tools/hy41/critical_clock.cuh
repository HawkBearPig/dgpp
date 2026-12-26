// Copy one compact record per layer and active expert after the graph.
// A separate untimed reply cross-checks these tile IDs against wire replay.
using namespace hy41_probe;
extern "C" bool hy41_timed_product(Params*, int rows, int kind);
Grid* grids = nullptr;
Summary *compact = nullptr, *records = nullptr;

__device__ ExpertSpan summarize(const Stamp* blocks, int count) {
  ExpertSpan out{~0ull, ~0ull, 0};
  for (int j = 0; j < count; ++j) {
    auto x = blocks[j];
    out.first = min(out.first, x.start);
    out.ready = min(out.ready, x.ready);
    out.finish = max(out.finish, x.finish);
  }
  return out;
}
__global__ void collect(const Grid* source, Summary* dest, int arm) {
  const auto& in = source[blockIdx.x];
  auto& out = dest[blockIdx.x];
  int y = threadIdx.x;
  if (!y) {
    out.count = arm & 2 ? in.count : 0;
    if (arm & 1) out.reader = summarize(in.reader, 16);
  }
  if ((arm & 2) && y < in.count) {
    out.id[y] = in.id[y];
    out.gate[y] = summarize(in.tile[y], 24);
    out.down[y] = summarize(in.tile[y]+24, 48);
  }
}

void instrument(Node n, int layer, int rows, int kind) {
  if (!grids) {
    CUDA_CHECK(cudaMalloc(&grids, sizeof(Grid)*kLayers));
    CUDA_CHECK(cudaMalloc(&compact, sizeof(Summary)*kLayers));
    CUDA_CHECK(cudaMallocHost(&records, sizeof(Summary)*kLayers*6*scalar_burst_steps()));
  }
  auto h = params(n);
  CHECK_REPLAY(hy41_timed_product(&h, rows, kind));
  auto* out = grids+layer;
  void* args[10];
  int k = kind == 2 ? 5 : 9;
  std::copy_n(h.kernelParams, k, args);
  args[k] = &out;
  h.kernelParams = args;
  CUDA_CHECK(cudaGraphKernelNodeSetParams(n, &h));
}

void clock_log(const Plan& p, const Trace* t) {
  for (unsigned j = 0; j < kLayers; ++j) {
    const auto& g = records[kLayers*t->call+j];
    CHECK_REPLAY((t->arm & 2) ? (16 <= g.count && g.count <= p.rows*16) : g.count == 0);
    std::string data;
    auto append = [&](ExpertSpan w) {
      CHECK_REPLAY(t->start <= w.first && w.first <= w.ready && w.ready < w.finish &&
                   w.finish <= t->finish);
      for (Tick tick : {w.first, w.ready, w.finish}) data += " " + std::to_string(tick-t->start);
    };
    if (t->arm & 1) append(g.reader);
    for (int k = 0; k < g.count; ++k) {
      data += " " + std::to_string(g.id[k]);
      append(g.gate[k]);
      append(g.down[k]);
    }
    fprintf(stderr, "CRITICAL_TILE %d %d %d %d%s\n", p.rank, t->call, j, g.count, data.c_str());
  }
}
