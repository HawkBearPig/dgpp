// The live transfer keeps its original slot, block count, partition,
// generation and sender. Compact only changes which threads handle
// those chunks. The other axis replaces the five consumers together.
extern "C" void* hy41_wire_gather(unsigned threads);
extern "C" void hy41_interval_tile(Params*, int, bool);
extern "C" void* hy41_slim_gate();
const bool clock_tiles = std::getenv("DGPP_HY41_TILE_CLOCK") != nullptr;
const bool own_reads = std::getenv("DGPP_HY41_TILE_OWN") != nullptr;
const bool gate_control = std::getenv("DGPP_HY41_TILE_GATE") != nullptr;
const bool parts_control = std::getenv("DGPP_HY41_TILE_PARTS") != nullptr;
constexpr int counts[] = {50,128,128,96,48};
struct TileTrace {
  Tick block[5][128][5];
};
TileTrace *tile_device = nullptr, *tile_samples = nullptr;

void tile_init() {
  if (clock_tiles && !tile_device) {
    CUDA_CHECK(cudaMalloc(&tile_device, sizeof(TileTrace)));
    CUDA_CHECK(cudaMallocHost(&tile_samples, 6*scalar_burst_steps()*sizeof(TileTrace)));
  }
}

void tile_release() {
  if (!tile_device) return;
  CUDA_CHECK(cudaFree(tile_device));
  CUDA_CHECK(cudaFreeHost(tile_samples));
  tile_device = tile_samples = nullptr;
}

void tile_collect(const Trace& t, cudaStream_t s) {
  if (clock_tiles && (t.arm & 2)) {
    CHECK_REPLAY(t.call < 6*scalar_burst_steps());
    CUDA_CHECK(cudaMemcpyAsync(tile_samples+t.call, tile_device, sizeof(TileTrace),
                               cudaMemcpyDeviceToHost, s));
  }
}

void tile_dump(const Plan& p, const Trace& t) {
  if (!clock_tiles || !(t.arm & 2)) return;
  for (int k = 0; k < 5; ++k) {
    std::string line;
    for (int i = 0; i < counts[k]; ++i) {
      const auto& values = tile_samples[t.call].block[k][i];
      CHECK_REPLAY(t.start <= values[0] && values[0] <= values[1] &&
                   values[1] <= values[2] && values[2] <= values[3] && values[3] <= t.finish);
      for (int j = 0; j < 5; ++j)
        line += " " + std::to_string(values[j] - (j == 4 ? 0 : t.start));
    }
    fprintf(stderr, "TILE_CLOCK %d %d %d %d%s\n", p.rank, t.call, t.arm, k+1, line.c_str());
  }
}

void tile_resources(const Plan& p, int arm, int k, const Params& h) {
  cudaFuncAttributes info{};
  CUDA_CHECK(cudaFuncGetAttributes(&info, h.func));
  int resident;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident, h.func, h.blockDim.x, h.sharedMemBytes));
  CHECK_REPLAY(resident > 0);
  fprintf(stderr, "TILE_RESOURCE %d %d %d %d %u %u %d %zu %zu %d\n", p.rank, p.id,
          arm, k, h.gridDim.x, h.blockDim.x, info.numRegs, info.sharedSizeBytes+h.sharedMemBytes,
          info.localSizeBytes, resident);
}

template<class Map>
void tile_schedule(const Plan& p, GraphHandle g, Map mapped, const std::vector<Node>& bus,
                   const Interval& w, Node unpack, int arm) {
  const bool probe = w.m == kExample;
  for (int j : {1,2,4}) {
    Node src = bus[w.m+j];
    auto h = params(src);
    CHECK_REPLAY(h.func == hy41_wire_gather(512) && h.blockDim.x == 512);
    if (!gate_control && !parts_control && (arm & 1)) {
      h.func = hy41_wire_gather(256);
      h.blockDim.x = 256;
      CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(src), &h));
    }
    if (j == 2 && probe) tile_resources(p,arm,0,h);
  }
  const Node parents[] = {nullptr,w.hc[0],w.product[1],w.norm,w.value,w.hc[1]};
  // The low gather and gate keep their fork. An activation wait remains
  // on EVERY consumer, even along a chain admitted before data arrives.
  auto admit = [&](Node a, Node b) {
    change_edge(g, mapped(a), mapped(b), mapped(a), cudaGraphKernelNodePortLaunchCompletion);
  };
  // In the cumulative control, start with the two products that the
  // block clocks showed issuing before delivery. Add query and output,
  // then add the gate last. Hold all gather and reader nodes fixed.
  auto tiled = [&](int k) {
    if (!parts_control) return !gate_control && (arm & 2);
    constexpr int first_arm[] = {0, 1, 3, 2, 2, 1};
    return arm >= first_arm[k];
  };
  if (tiled(1)) admit(bus[w.m+1], w.hc[0]);
  if (tiled(3)) {
    admit(bus[w.m+2], unpack);
    admit(unpack, w.norm);
  }
  if (tiled(5)) admit(bus[w.m+3], w.hc[1]);
  for (int k = 1; k <= 5; ++k) {
    auto h = params(w.product[k]);
    if (gate_control) {
      // Change exactly one kernel per interval. Both odd arms reserve
      // 48 KiB, enough to take one of the three block slots away.
      if (k == 2 && arm) {
        CHECK_REPLAY(h.sharedMemBytes == 0 && h.blockDim.x == 128 && h.gridDim.x == 128);
        if (arm & 2) h.func = hy41_slim_gate();
        h.sharedMemBytes = (arm & 1 ? 48 : 32)*1024;
        CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(w.product[k]), &h));
      }
    } else if (tiled(k)) {
      const bool record = probe && clock_tiles;
      Tick* times = record ? &tile_device->block[k-1][0][0] : nullptr;
      void* args[]{h.kernelParams[0], h.kernelParams[1], &times, h.kernelParams[3]};
      h.kernelParams = args;
      hy41_interval_tile(&h, k, record);
      CHECK_REPLAY(h.gridDim.x == unsigned(counts[k-1]));
      CUDA_CHECK(cudaGraphKernelNodeSetParams(mapped(w.product[k]), &h));
      if (k != 2) admit(parents[k], w.product[k]);
    }
    if (probe) tile_resources(p,arm,k,h);
  }
}
