// Isolate the cost of scanning a BF12 escape list in the real TP4
// output projection. Use the same compiled kernel and checkpoint slices
// for all three layouts. There is no collective or stream overlap here.
#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "loaders/safetensors.hpp"
#include "models/hy41/attention.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::hy41;
namespace fs = std::filesystem;
constexpr int n = 768, k = 1536, batch = 32;

std::vector<B> weights(const fs::path& root, const minijson::Value& index, int layer,
                       const std::string& key) {
  const auto name = "model.layers." + std::to_string(layer) + ".mlp." + key + ".weight";
  const std::string path(index.at(name).as_string());
  if (fs::path(path).filename() != path || fs::path(path).extension() != ".safetensors")
    throw std::runtime_error("invalid checkpoint shard");
  auto f = SafetensorsFile::open((root / path).string());
  const auto& t = f->at(name);
  if (t.dtype != DType::BF16 || t.shape != std::vector<int64_t>{4 * n, k} ||
      t.nbytes() != 4 * n * k * sizeof(B))
    throw std::runtime_error("wrong shape or type for " + name);
  auto* data = static_cast<const B*>(t.data);
  return {data, data + 4 * n * k};
}

struct Upload {
  std::vector<DeviceStorage> storage;

  template <class T>
  const T* copy(const std::vector<T>& v) {
    auto& d = storage.emplace_back(allocate(v.size() * sizeof(T)));
    DGPP_CUDA_OK(cudaMemcpy(d.get(), v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return reinterpret_cast<const T*>(d.get());
  }

  Bf12Matrix pack(const Bf12Host& h) {
    if (!h.ok || h.raw_rows) throw std::runtime_error("expected a fully packed matrix");
    return {copy(h.packed), copy(h.rows), copy(h.esc), copy(h.raw), n, k};
  }
};

// The kernel applies the literal at every matching column. Duplicating
// a literal repeats an idempotent assignment. The packed data, active
// lanes and fragments which enter the scan stay exactly the same.
Bf12Matrix twice(Upload& dev, Bf12Matrix w, const Bf12Host& h) {
  std::vector<uint32_t> rows = h.rows, esc;
  for (int i = 0; i <= n; ++i) rows[2 * i] *= 2;
  for (auto v : h.esc) esc.insert(esc.end(), 2, v);
  w.rows = dev.copy(rows);
  w.esc = dev.copy(esc);
  return w;
}

Bf12Matrix raw(Upload& dev, Bf12Matrix w, const B* matrix) {
  std::vector<uint32_t> rows(2 * (n + 1));
  for (int i = 0; i < n; ++i) rows[2 * i + 1] = kBf12RawRow | i;
  w.rows = dev.copy(rows);
  w.raw = dev.copy(std::vector<B>(matrix, matrix + n * k));
  return w;
}

struct Replay {
  cudaGraphExec_t exec = nullptr;
  ~Replay() { if (exec) cudaGraphExecDestroy(exec); }

  void record(const MmaBf12Problem* pair, int width, cudaStream_t stream) {
    cudaGraph_t graph;
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int j = 0; j < batch; ++j) paired_products(pair, 2, width, stream, true);
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
  }
};

struct Timer {
  cudaStream_t stream;
  cudaEvent_t begin, end;
  Timer() {
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DGPP_CUDA_OK(cudaEventCreate(&begin));
    DGPP_CUDA_OK(cudaEventCreate(&end));
  }
  ~Timer() {
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    cudaStreamDestroy(stream);
  }

  double time(const Replay& replay) const {
    DGPP_CUDA_OK(cudaGraphLaunch(replay.exec, stream));
    DGPP_CUDA_OK(cudaEventRecord(begin, stream));
    DGPP_CUDA_OK(cudaGraphLaunch(replay.exec, stream));
    DGPP_CUDA_OK(cudaEventRecord(end, stream));
    DGPP_CUDA_OK(cudaEventSynchronize(end));
    float ms;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    return 1000. * ms / batch;
  }
};

void compare(const Timer& timer, int layer, int rank, const B* up, const B* down) {
  Upload dev;
  const auto a = bf12_encode(up, n, k, 4), b = bf12_encode(down, n, k, 4);
  const Bf12Matrix fixed = dev.pack(a), native = dev.pack(b);
  const Bf12Matrix arms[] = {native, twice(dev, native, b), raw(dev, native, down)};
  std::vector<B> input(8 * k);
  uint32_t seed = 93251;
  for (auto& x : input) {
    seed = seed * 1664525u + 1013904223u;
    x = float_to_bf16_bits((int(seed >> 24) - 127.5f) / 1024.f);
  }
  const B* x = dev.copy(input);
  auto output = allocate(4 * n * sizeof(B));
  for (int width : {2, 3, 4}) {
    Replay runs[3];
    std::vector<B> reference, result(width * n);
    const size_t bytes = result.size() * sizeof(B);
    for (int j = 0; j < 3; ++j) {
      const MmaBf12Problem pair[] = {{x, fixed, output.get()}, {x + 4 * k, arms[j], nullptr}};
      runs[j].record(pair, width, timer.stream);
      DGPP_CUDA_OK(cudaMemsetAsync(output.get(), 0xff, bytes, timer.stream));
      DGPP_CUDA_OK(cudaGraphLaunch(runs[j].exec, timer.stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(timer.stream));
      DGPP_CUDA_OK(cudaMemcpy(result.data(), output.get(), bytes, cudaMemcpyDeviceToHost));
      if (std::find(result.begin(), result.end(), B(0xffff)) != result.end())
        throw std::runtime_error("missing output");
      if (j == 0) reference = result;
      else if (reference != result) throw std::runtime_error("projection changed bits");
    }
    // Every arm visits every position twice in each direction.
    std::array<double, 12> samples[3];
    for (int s = 0; s < 12; ++s) {
      for (int pos = 0; pos < 3; ++pos) {
        const int j = (s + (s / 3 % 2 ? 2 : 1) * pos) % 3;
        samples[j][s] = timer.time(runs[j]);
      }
    }
    std::printf("%d %d %d %zu %zu", layer, rank, width, a.escapes, b.escapes);
    for (auto& v : samples) {
      std::sort(v.begin(), v.end());
      std::printf(" %.3f", (v[5] + v[6]) / 2);
    }
    std::puts("");
  }
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 3) throw std::runtime_error("usage: hy41_paired_escapes SNAPSHOT LAYER...");
  const fs::path root(argv[1]);
  std::ifstream file(root / "model.safetensors.index.json");
  if (!file) throw std::runtime_error("missing safetensors index");
  const std::string json(std::istreambuf_iterator<char>(file), {});
  const auto doc = dgpp::minijson::parse_document(json);
  const auto& index = doc.root.at("weight_map");
  Timer timer;
  std::puts("Layer Rank Width UpEscapes DownEscapes Native_us Twice_us Raw_us");
  for (int i = 2; i < argc; ++i) {
    const int layer = std::stoi(argv[i]);
    auto up = weights(root, index, layer, "routed_expert_up_proj");
    auto down = weights(root, index, layer, "shared_experts.down_proj");
    for (int r = 0; r < 4; ++r)
      compare(timer, layer, r, up.data() + r * n * k, down.data() + r * n * k);
  }
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
