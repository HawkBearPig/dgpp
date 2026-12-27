// Time just the Hy4.1 attention stage on one GPU. Use the production
// dispatcher and its private layouts in this diagnostic translation unit,
// without adding a test interface to the serving binary.
#include <array>
#include <cstdio>
#include <string_view>
#include <vector>

#include "models/hy41/attention.cu"

namespace dgpp::hy41 {
namespace {

template <typename T>
struct Buffer {
  DeviceStorage storage;
  T* data;
  explicit Buffer(size_t n)
      : storage(allocate(n * sizeof(T))), data(reinterpret_cast<T*>(storage.get())) {
    DGPP_CUDA_OK(cudaMemset(data, 0, n * sizeof(T)));
  }
  explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
    DGPP_CUDA_OK(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
};

__device__ uint32_t mix_bits(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352d;
  x ^= x >> 15;
  x *= 0x846ca68b;
  return x ^ (x >> 16);
}

// The two caches represent the same keys up to BF16 rounding. The rotary
// suffix and sparse key positions match exactly. Selection is outside the
// timed region, so this probe does not need a populated index plane.
__global__ void fill_cache(B* base, int stride, int pages, bool fp8) {
  const int t = threadIdx.x;
  for (int k = blockIdx.x; k < pages * kBlock; k += gridDim.x) {
    B* page = base + size_t(k / kBlock) * stride;
    B* row = page + k % kBlock * (fp8 ? 320 : 576);
    const float scale = (4 + k % 4) / 1024.f;
    if (fp8 && !t) reinterpret_cast<float*>(page + kBlock * 320)[k % kBlock] = scale;
    for (int i = t; i < 512; i += blockDim.x) {
      const uint32_t x = mix_bits(k * 1024u + i);
      __nv_fp8_e4m3 v;
      v.__x = uint8_t(x % 127 + (x >> 31) * 128);
      if (fp8)
        reinterpret_cast<uint8_t*>(row)[i] = v.__x;
      else
        row[i] = float_to_bf16_bits(float(v) * scale);
    }
    if (t < kRope)
      row[(fp8 ? 256 : 512) + t] =
          float_to_bf16_bits((int(mix_bits(k * 512u + t + 951) % 129) - 64) / 64.f);
  }
}

__global__ void fill_queries(B* q, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    q[i] = float_to_bf16_bits((int(mix_bits(i + 871) % 129) - 64) / 64.f);
}

enum class Kind { Window, Sparse, Draft };

struct Replay {
  cudaGraphExec_t exec = nullptr;
  std::vector<float> samples;
  ~Replay() {
    if (exec) cudaGraphExecDestroy(exec);
  }
  float median() {
    std::sort(samples.begin(), samples.end());
    return 0.5f * (samples[4] + samples[5]);
  }
};

void measure(int world, int context, Kind kind, int rows, bool reuse, cudaStream_t stream) {
  const bool draft = kind == Kind::Draft, indexed = kind != Kind::Window;
  const int heads = (indexed ? 32 : 64) / world;
  constexpr int prior = 511, width = 512 + kRope;
  const int blocks = (context + rows + kBlock - 1) / kBlock;
  // Stream more than 24 MiB even with the smaller FP8 rows. A rolling
  // window can reuse pages older than its earliest visible position.
  const int images = reuse ? 24 : context < 64 ? 1536 : context < 512 ? 640 : indexed ? 48 : 160;
  const int banks = indexed ? blocks : std::min(blocks, 9 + (rows - 1) / kBlock);
  std::vector<int> pages(blocks), ids(size_t(draft ? kBlock : rows) * prior);
  for (int i = 0; i < blocks; ++i) pages[i] = i % banks;
  // Draft selection indexes the retained groups by physical anchor.
  // Put the anchor in page zero so a single page of indices suffices.
  if (draft) std::swap(pages[0], pages[(context - 1) / kBlock]);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = 37 * (i % prior) % (context / kGroup);
  std::vector<int64_t> pos(rows);
  for (int i = 0; i < rows; ++i) pos[i] = context + i;
  Buffer<int> table(pages), req(rows), groups(ids);
  Buffer<int64_t> positions(pos);
  Buffer<float> sinks(heads);
  const Selection selection{groups.data, indexed ? prior : 0, indexed ? 0 : 512, draft ? rows : 0};
  Hy41TextConfig cfg;
  cfg.kv_lora_rank = 512;
  cfg.q_lora_rank = 1024;
  cfg.index_topk = 2048;
  Buffer<uint8_t> scratch(Workspace(cfg, heads, rows, blocks, indexed, nullptr).bytes);
  Workspace w(cfg, heads, rows, blocks, indexed, scratch.data);
  const int step = rows * heads * width, count = step * images;
  Buffer<B> seed(count), queries(count);
  fill_queries<<<512, 256, 0, stream>>>(seed.data, count);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  std::array<DeviceStorage, 2> cache, local;
  std::array<Replay, 2> replay;
  for (int fp8 : {0, 1}) {
    const int stride = kBlock * ((fp8 ? 322 : width) + (indexed ? kIndex : 0));
    const size_t per = size_t(banks) * stride;
    cache[fp8] = allocate(per * images * sizeof(B));
    B* base = reinterpret_cast<B*>(cache[fp8].get());
    fill_cache<<<4096, 128, 0, stream>>>(base, stride, banks * images, fp8);
    B* private_kv = nullptr;
    if (draft) {
      local[fp8] = allocate(rows * width * sizeof(B));
      private_kv = reinterpret_cast<B*>(local[fp8].get());
      const int pitch = fp8 ? 320 : width;
      for (int i = 0; i < rows; ++i) {
        B* dst = private_kv + i * width;
        DGPP_CUDA_OK(cudaMemcpyAsync(dst, base + i * pitch, pitch * sizeof(B),
                                     cudaMemcpyDeviceToDevice, stream));
        if (fp8)
          DGPP_CUDA_OK(cudaMemcpyAsync(dst + pitch, base + kBlock * pitch + 2 * i, sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
      }
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < images; ++i) {
      B* history = base + per * i;
      w.absorbed = queries.data + i * step;
      Batch batch{
          0,       req.data, positions.data, table.data, blocks,  draft ? private_kv : history,
          history, stride,   width,          bool(fp8),  nullptr, 0};
      if (draft)
        attend<512, true>(batch, selection, heads, rows, sinks.data, w, stream);
      else
        attend<512, false>(batch, selection, heads, rows, sinks.data, w, stream);
    }
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&replay[fp8].exec, graph, nullptr, nullptr, 0));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
  }

  cudaEvent_t begin, end;
  DGPP_CUDA_OK(cudaEventCreate(&begin));
  DGPP_CUDA_OK(cudaEventCreate(&end));
  for (int sample = 0; sample < 12; ++sample) {
    for (int order : {0, 1}) {
      auto& run = replay[order ^ (sample & 1)];
      // Wide FP8 attention encodes queries in place. Restore outside the
      // events and use distinct query storage for every graph invocation.
      DGPP_CUDA_OK(cudaMemcpyAsync(queries.data, seed.data, count * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
      DGPP_CUDA_OK(cudaEventRecord(begin, stream));
      DGPP_CUDA_OK(cudaGraphLaunch(run.exec, stream));
      DGPP_CUDA_OK(cudaEventRecord(end, stream));
      DGPP_CUDA_OK(cudaEventSynchronize(end));
      float ms;
      DGPP_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
      if (sample >= 2) run.samples.push_back(ms * 1000.f / images);
    }
  }
  DGPP_CUDA_OK(cudaEventDestroy(begin));
  DGPP_CUDA_OK(cudaEventDestroy(end));
  const char* stage = draft ? "draft" : indexed ? "sparse" : "window";
  std::printf("%d,%s,%d,%s,%d,%.3f,%.3f\n", world, reuse ? "reuse" : "stream", context, stage, rows,
              replay[0].median(), replay[1].median());
  std::fflush(stdout);
}

void sweep(int world, cudaStream_t stream) {
  for (bool reuse : {false, true}) {
    if (reuse && world != 4) continue;
    for (int context : {32768, 128, 41}) {
      if (context == 41 && (world != 4 || reuse)) continue;
      for (auto kind : {Kind::Window, Kind::Sparse})
        for (int n : {1, 2, 3, 4}) measure(world, context, kind, n, reuse, stream);
      if (world == 4 && !reuse && context != 41)
        for (int depth : {1, 2, 3, 7}) measure(world, context, Kind::Draft, depth, false, stream);
    }
  }
  for (int n : {8, 16, 32, 128}) measure(world, 32768, Kind::Window, n, false, stream);
}
}  // namespace
}  // namespace dgpp::hy41

int main(int argc, char** argv) {
  if (argc != 2 || (std::string_view(argv[1]) != "1" && std::string_view(argv[1]) != "2" &&
                    std::string_view(argv[1]) != "4")) {
    std::fprintf(stderr, "Usage: hy41_kv_bench <1|2|4>\n");
    return 2;
  }
  try {
    cudaStream_t stream;
    DGPP_CUDA_OK(cudaStreamCreate(&stream));
    std::puts("world,cache_access,preceding_tokens,attention,rows,bf16_us,fp8_us");
    dgpp::hy41::sweep(argv[1][0] - '0', stream);
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "hy41_kv_bench: %s\n", error.what());
    return 1;
  }
}
