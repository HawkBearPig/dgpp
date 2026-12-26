// Standalone GB10 experiment. Compare an independent CUDA graph branch
// with two streams and with a delayed reader. No model or fabric needed.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

void check(cudaError_t error, const char* call) {
  if (error == cudaSuccess) return;
  std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(error));
  std::exit(1);
}
#define CHECK(call) check((call), #call)

namespace {
using Tick = unsigned long long;
constexpr int kMessages = 217;
constexpr int kBlocks = 192;
constexpr int kTiles = 1 << 18;  // 4 GiB, 16 KiB per tile
constexpr int kChunks = 16;
struct Span { Tick begin, end; };
struct Record {
  Span long_work[kChunks][kBlocks];
  Span small[kMessages];
  unsigned guard[kMessages][512];
};
__device__ __forceinline__ Tick now() {
  Tick value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
  return value;
}

__global__ void worker(const uint4* input, int chunks, int chunk, Record* out, unsigned* sink) {
  auto& times = out->long_work[chunk][blockIdx.x];
  Tick start = now();
  if (!threadIdx.x) times.begin = start;
  if (input) {
    const unsigned stop = (chunk + 1) * kTiles / chunks;
    unsigned checksum = 0;
    for (int tile = chunk * kTiles / chunks + blockIdx.x; tile < stop; tile += gridDim.x) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        auto x = __ldcg(input + tile * 1024 + i * 128 + threadIdx.x);
        checksum ^= x.x ^ x.y ^ x.z ^ x.w;
      }
    }
    sink[128 * blockIdx.x + threadIdx.x] = checksum;
  } else {
    while (now() - start < 18000000u / chunks) __nanosleep(200);
  }
  __syncthreads();
  if (!threadIdx.x) times.end = now();
}

// Keep the scratch values live across the wait. Inspect the printed attributes
// for each build. The size of the register allocation depends on the compiler.
template <int N>
__global__ __launch_bounds__(512) void marker(Record* out, int i, int fence) {
  Tick start = now();
  if (!threadIdx.x) out->small[i].begin = start;
  unsigned scratch[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    unsigned stamp;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(stamp));
    asm volatile("xor.b32 %0, %1, %2;" : "=r"(scratch[j]) : "r"(stamp), "r"(threadIdx.x));
  }
  __syncthreads();
  if (fence) __threadfence_system();
  while (now() - start < 12000) __nanosleep(100);
  unsigned acc = threadIdx.x;
#pragma unroll
  for (int j = 0; j < N; ++j)
    asm volatile("add.u32 %0, %0, %1;" : "+r"(acc) : "r"(scratch[j]));
  out->guard[i][threadIdx.x] = acc;
  __syncthreads();
  if (!threadIdx.x) out->small[i].end = now();
}

enum Strategy { Independent, Staggered, Streams };
struct Arm {
  cudaGraphExec_t exec[2] = {};
  Arm(const uint4* input, int parts, int fence, Strategy how, Record* out, unsigned* sink,
      void* probe, int threads) {
    cudaGraph_t graph[2];
    const int n = how == Streams ? 2 : 1;
    for (int i = 0; i < n; i++) CHECK(cudaGraphCreate(graph + i, 0));
    auto add = [&](int which, void* func, int blocks, void** args, cudaGraphNode_t prev) {
      cudaKernelNodeParams p{};
      p.func = func;
      p.gridDim = dim3(blocks);
      p.blockDim = dim3(func == probe ? threads : 128);
      p.kernelParams = args;
      cudaGraphNode_t next;
      CHECK(cudaGraphAddKernelNode(&next, graph[which], prev ? &prev : nullptr, prev ? 1 : 0, &p));
      return next;
    };
    cudaGraphNode_t m = nullptr;
    auto message = [&](int i) {
      void* args[] = {&out, &i, &fence};
      m = add(n - 1, probe, 1, args, m);
    };
    if (how == Staggered) message(0);
    cudaGraphNode_t w = m;
    for (int j = 0; j < parts; j++) {
      void* args[] = {&input, &parts, &j, &out, &sink};
      w = add(0, (void*)worker, kBlocks, args, w);
    }
    for (int i = how == Staggered; i < kMessages; i++) message(i);
    for (int i = 0; i < n; i++) {
      CHECK(cudaGraphInstantiate(&exec[i], graph[i], 0));
      CHECK(cudaGraphDestroy(graph[i]));
    }
  }
  Arm(const Arm&) = delete;
  Arm& operator=(const Arm&) = delete;
  ~Arm() {
    for (auto x : exec)
      if (x) CHECK(cudaGraphExecDestroy(x));
  }
};

struct Measure {
  double span, begin, reader, first, one, four, eight, last;
  int completed;
};

Measure extract(const Record& record, int chunks) {
  Tick low = ~Tick{}, high = 0;
  for (int i = 0; i < chunks; ++i)
    for (auto v : record.long_work[i]) {
      if (!v.begin || v.end <= v.begin) std::abort();
      low = std::min(low, v.begin);
      high = std::max(high, v.end);
    }
  Tick t0 = std::min(low, record.small[0].begin);
  int completed = 0;
  Tick previous = 0;
  for (auto v : record.small) {
    if (!v.begin || v.end <= v.begin || v.begin < previous) std::abort();
    if (v.end < high) ++completed;
    previous = v.end;
  }
  auto ms = [t0](Tick t) { return (t - t0) * 1.e-6; };
  auto& a = record.small;
  return {ms(std::max(high, previous)), ms(low), ms(high), ms(a[0].begin),
          ms(a[0].end), ms(a[3].end), ms(a[7].end), ms(previous), completed};
}
}  // namespace

int main() {
  uint4* p;
  Record *r, *host;
  unsigned* sink;
  constexpr size_t bytes = size_t{kTiles} * 16384;
  CHECK(cudaMalloc(&p, bytes));
  CHECK(cudaMalloc(&r, sizeof(Record)));
  CHECK(cudaMallocHost(&host, sizeof(Record)));
  CHECK(cudaMalloc(&sink, kBlocks * 128 * sizeof(unsigned)));
  CHECK(cudaMemset(p, 0x3e, bytes));
  cudaStream_t s[2];
  for (auto& stream : s) CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK(cudaDeviceSynchronize());
  int device;
  cudaDeviceProp props;
  CHECK(cudaGetDevice(&device));
  CHECK(cudaGetDeviceProperties(&props, device));
  std::printf("# %s SMs=%d registers_per_SM=%d threads_per_SM=%d\n", props.name,
              props.multiProcessorCount, props.regsPerMultiprocessor,
              props.maxThreadsPerMultiProcessor);
  void* light = (void*)marker<1>;
  void* heavy = (void*)marker<109>;
  for (void* kernel : {(void*)worker, light, heavy}) {
    cudaFuncAttributes attr;
    CHECK(cudaFuncGetAttributes(&attr, kernel));
    std::printf("# %s registers=%d local_bytes=%zu shared_bytes=%zu\n",
                kernel == heavy ? "heavy" : (kernel == light ? "light" : "worker"),
                attr.numRegs, attr.localSizeBytes, attr.sharedSizeBytes);
  }
  std::puts("read fence strategy chunks heavy threads repeat total_ms worker_start "
            "worker_end first_start m1 m4 m8 m217 before_worker_end");
  auto measure = [&](int read, int fence, Strategy mode, int chunks, void* probe, int threads) {
    Arm arm(read ? p : nullptr, chunks, fence, mode, r, sink, probe, threads);
    for (int rep = -1; rep < 5; ++rep) {
      CHECK(cudaMemsetAsync(r, 0, sizeof(Record), s[0]));
      CHECK(cudaStreamSynchronize(s[0]));
      CHECK(cudaGraphLaunch(arm.exec[0], s[0]));
      if (arm.exec[1]) CHECK(cudaGraphLaunch(arm.exec[1], s[1]));
      CHECK(cudaDeviceSynchronize());
      CHECK(cudaMemcpy(host, r, sizeof(Record), cudaMemcpyDeviceToHost));
      auto v = extract(*host, chunks);
      if (rep < 0) continue;
      std::printf("%d %d %d %d %d %d %d %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %d\n",
                  read, fence, int(mode), chunks, int(probe == heavy), threads, rep, v.span,
                  v.begin, v.reader, v.first, v.one, v.four, v.eight, v.last, v.completed);
    }
  };
  for (int read : {0, 1})
    for (int fence : {0, 1})
      for (auto mode : {Independent, Staggered, Streams})
        for (int chunks : {1, kChunks})
          for (auto probe : {light, heavy})
            for (int threads : {512, 256}) measure(read, fence, mode, chunks, probe, threads);
  for (auto q : s) CHECK(cudaStreamDestroy(q));
  CHECK(cudaFree(sink));
  CHECK(cudaFreeHost(host));
  CHECK(cudaFree(r));
  CHECK(cudaFree(p));
}
