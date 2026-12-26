// TP4 diagnostic for the two projections consuming fresh residuals.
// A released predecessor holds back the activation. Vary the duration
// on the same hot weights to isolate overlap from DRAM traffic.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "loaders/safetensors.hpp"
#include "models/hy41/attention.hpp"

cudaError_t hy41_pressure_init(int sms, int shared);
void hy41_pressure_read(const void*, int bytes, void*, cudaStream_t);
void hy41_pressure_code(int sms, int shared, bool wide, void*, cudaStream_t);
void* hy41_hold_kernel();
void hy41_hold(unsigned ns, cudaStream_t stream, const void* src, void* dst, int bytes);
extern "C" bool hy41_relay_projection(cudaKernelNodeParams*, int, bool, int);

namespace {
using namespace dgpp;
using namespace dgpp::hy41;
namespace fs = std::filesystem;
constexpr int k = 3072, batch = 16;

std::vector<B> weights(const fs::path& root, const minijson::Value& index, int layer,
                       const std::string& key, int n) {
  const auto name = "model.layers." + std::to_string(layer) + "." + key + ".weight";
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
    if (v.empty()) return nullptr;
    const size_t bytes = v.size() * sizeof(T), padded = (bytes + 15) / 16 * 16;
    auto& d = storage.emplace_back(allocate(padded));
    if (padded > bytes) DGPP_CUDA_OK(cudaMemset(d.get() + bytes, 0, padded - bytes));
    DGPP_CUDA_OK(cudaMemcpy(d.get(), v.data(), bytes, cudaMemcpyHostToDevice));
    return reinterpret_cast<const T*>(d.get());
  }

  Bf12Matrix pack(const Bf12Host& h, int n) {
    if (!h.ok) throw std::runtime_error("cannot encode matrix");
    return {copy(h.packed), copy(h.rows), copy(h.esc), copy(h.raw), n, k};
  }
};

struct Replay {
  cudaGraphExec_t exec = nullptr;
  ~Replay() { if (exec) cudaGraphExecDestroy(exec); }

  void record(const MmaBf12Problem* p, int width, bool input, int variant,
              int ns, int count, cudaStream_t stream, const B* src, B* dst) {
    cudaGraph_t graph;
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int j = 0; j < count; ++j) {
      hy41_hold(ns, stream, src, dst, dst ? width * k * sizeof(B) : 0);
      if (input) paired_products(p, 3, width, stream);
      else if (!narrow_products(p, 2, width, stream)) throw std::runtime_error("invalid low");
    }
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    size_t n = 2 * count;
    std::vector<cudaGraphNode_t> nodes(n);
    DGPP_CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &n));
    int pairs = 0;
    for (auto node : nodes) {
      cudaKernelNodeParams h{};
      DGPP_CUDA_OK(cudaGraphKernelNodeGetParams(node, &h));
      if (h.func == hy41_hold_kernel()) continue;
      if (variant) {
        if (!hy41_relay_projection(&h, width, input, variant)) throw std::runtime_error("invalid kernel");
        DGPP_CUDA_OK(cudaGraphKernelNodeSetParams(node, &h));
      }
      cudaGraphNode_t pred;
      cudaGraphEdgeData edge{};
      size_t deps = 1;
      DGPP_CUDA_OK(cudaGraphNodeGetDependencies(node, &pred, &edge, &deps));
      if (deps != 1 || edge.type) throw std::runtime_error("invalid predecessor");
      DGPP_CUDA_OK(cudaGraphKernelNodeGetParams(pred, &h));
      if (h.func != hy41_hold_kernel()) throw std::runtime_error("missing delay");
      DGPP_CUDA_OK(cudaGraphRemoveDependencies(graph, &pred, &node, &edge, 1));
      edge.type = cudaGraphDependencyTypeProgrammatic;
      edge.from_port = cudaGraphKernelNodePortProgrammatic;
      DGPP_CUDA_OK(cudaGraphAddDependencies(graph, &pred, &node, &edge, 1));
      ++pairs;
    }
    if (pairs != count) throw std::runtime_error("incomplete graph");
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
  }
};

struct Region {
  const void* data;
  size_t bytes;
};

struct Conditioning {
  std::vector<Region> packed, other;
  Replay shadow[3];
};

struct Pressure {
  int sms, shared, bytes;
  DeviceStorage data, sink;

  bool produce;

  explicit Pressure(bool writes) : produce(writes) {
    int device, l2;
    DGPP_CUDA_OK(cudaGetDevice(&device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    DGPP_CUDA_OK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
    shared = shared / 2 + 256;
    bytes = 3 * l2;
    DGPP_CUDA_OK(hy41_pressure_init(sms, shared));
    data = allocate(bytes);
    sink = allocate(sms * sizeof(float));
    DGPP_CUDA_OK(cudaMemset(data.get(), 0xa5, bytes));
    std::fprintf(stderr, "%d SMs, %d B shared, %d B scan\n", sms, shared, bytes);
  }

  // Prime the same projection and separate a data scan from a change
  // of instruction footprint. Time only the next delayed pair.
  void condition(const Conditioning& buffers, int arm, int state, cudaStream_t stream) const {
    const int mode = state / 2;
    if (mode) hy41_pressure_read(data.get(), bytes, sink.get(), stream);
    // Prime the identical code using distinct allocations for all inputs,
    // outputs and weights. The probe addresses remain untouched.
    if (mode == 4 || mode == 5) DGPP_CUDA_OK(cudaGraphLaunch(buffers.shadow[arm].exec, stream));
    auto read = [&](const std::vector<Region>& regions) {
      for (auto r : regions)
        if (r.bytes) hy41_pressure_read(r.data, (r.bytes + 15) / 16 * 16, sink.get(), stream);
    };
    if (mode >= 2) read(buffers.packed);
    if (mode == 3 || mode == 5) read(buffers.other);
    if (mode >= 6) {
      // Modes 6, 7 and 8 add row descriptors, escape literals or the
      // activation source. Mode 9 adds only immutable auxiliary data.
      for (size_t i = 0; i < buffers.other.size(); ++i) {
        const bool activation = i + 1 == buffers.other.size();
        const bool use = activation ? mode == 8 : mode == 9 || (mode < 8 && int(i % 3) == mode - 6);
        const auto& r = buffers.other[i];
        if (use && r.bytes) hy41_pressure_read(r.data, (r.bytes + 15) / 16 * 16, sink.get(), stream);
      }
    }
    hy41_pressure_code(sms, shared, state % 2, sink.get(), stream);
    DGPP_CUDA_OK(cudaGetLastError());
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

  double time(const Replay& replay, const Pressure* pressure, const Conditioning& buffers,
              int arm, int state) const {
    DGPP_CUDA_OK(cudaGraphLaunch(replay.exec, stream));
    if (pressure) pressure->condition(buffers, arm, state, stream);
    DGPP_CUDA_OK(cudaEventRecord(begin, stream));
    DGPP_CUDA_OK(cudaGraphLaunch(replay.exec, stream));
    DGPP_CUDA_OK(cudaEventRecord(end, stream));
    DGPP_CUDA_OK(cudaEventSynchronize(end));
    float ms;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    return 1000. * ms / (pressure ? 1 : batch);
  }
};

void compare(const Timer& timer, int layer, int rank, bool input, bool check, const Pressure* pressure,
             const std::array<std::vector<B>, 5>& tensors) {
  Upload dev;
  std::vector<B> activation(4 * k);
  uint32_t seed = 93251 + layer + 41 * rank;
  for (auto& x : activation) {
    seed = seed * 1664525u + 1013904223u;
    x = float_to_bf16_bits((int(seed >> 24) - 127.5f) / 1024.f);
  }
  const B* source = dev.copy(activation);
  auto fresh = allocate(activation.size() * sizeof(B));
  B* update = (check || (pressure && pressure->produce)) ? reinterpret_cast<B*>(fresh.get()) : nullptr;
  const B* x = check ? update : source;
  auto output = allocate(4 * 768 * sizeof(B));
  auto* dst = reinterpret_cast<B*>(output.get());
  MmaBf12Problem p[3]{}, shadow[3]{};
  const B* other_x = pressure ? dev.copy(activation) : nullptr;
  auto shadow_output = allocate(4 * 768 * sizeof(B));
  auto other_dst = reinterpret_cast<B*>(shadow_output.get());
  std::vector<Region> metadata;
  for (int i = 0; i < (input ? 3 : 2); ++i) {
    const auto& t = tensors[(input ? 2 : 0) + i];
    const int n = t.size() / (4 * k);
    const auto weights = bf12_encode(t.data() + rank * n * k, n, k, 4);
    p[i] = {x, dev.pack(weights, n), dst};
    if (pressure) {
      std::fprintf(stderr, "Matrix %d %d %d %d escapes %zu raw %zu\n",
                   layer, rank, int(input), i, weights.esc.size(), size_t(weights.raw_rows));
      metadata.push_back({p[i].w.rows, weights.rows.size() * sizeof(uint32_t)});
      metadata.push_back({p[i].w.esc, weights.esc.size() * sizeof(uint32_t)});
      metadata.push_back({p[i].w.raw, weights.raw.size() * sizeof(B)});
      shadow[i] = {other_x, dev.pack(weights, n), other_dst};
    }
  }
  for (int width = 1; width <= 4; ++width) {
    if (!input) p[1].out = dst + width * 256;
    std::vector<B> reference, result(width * (input ? 768 : 400));
    const size_t bytes = result.size() * sizeof(B);
    for (int ns : {0, 7000, 14000}) {
      if (check && ns != 14000) continue;
      if (pressure && ns != (input ? 7000 : 14000)) continue;
      // Include the original policy in the numerical check. The two
      // timed alternatives are the long and short pressure-test kernels.
      constexpr int variants[] = {0, 2, 3, 1};
      Replay runs[4];
      Conditioning buffers;
      if (pressure) {
        if (!input) shadow[1].out = other_dst + width * 256;
        for (int i = 0; i < (input ? 3 : 2); ++i)
          buffers.packed.push_back({p[i].w.packed, size_t(p[i].w.n) * k * 3 / 2});
        buffers.other = metadata;
        buffers.other.push_back({source, width * k * sizeof(B)});
      }
      for (int j = 0; j < (check ? 4 : 3); ++j) {
        // Poison the live activation before each checked graph. Only the
        // predecessor writes it, after the dependent can already launch.
        if (update)
          DGPP_CUDA_OK(cudaMemsetAsync(update, 0xff, width * k * sizeof(B), timer.stream));
        runs[j].record(p, width, input, variants[j], ns, (check || pressure) ? 1 : batch,
                       timer.stream, source, update);
        if (pressure)
          buffers.shadow[j].record(shadow, width, input, variants[j], ns, 1, timer.stream, other_x, nullptr);
        DGPP_CUDA_OK(cudaMemsetAsync(dst, 0xff, bytes, timer.stream));
        DGPP_CUDA_OK(cudaGraphLaunch(runs[j].exec, timer.stream));
        DGPP_CUDA_OK(cudaStreamSynchronize(timer.stream));
        DGPP_CUDA_OK(cudaMemcpy(result.data(), dst, bytes, cudaMemcpyDeviceToHost));
        if (std::find(result.begin(), result.end(), B(0xffff)) != result.end())
          throw std::runtime_error("missing output");
        if (reference.empty()) reference = result;
        else if (reference != result) throw std::runtime_error("projection changed bits");
      }
      std::array<double, 12> samples[20][3];
      const int states = pressure ? 20 : 1;
      if (!check) {
        for (int s = 0; s < 12; ++s) {
          for (int pos = 0; pos < states; ++pos) {
            const int state = s % 2 ? states - 1 - pos : pos;
            for (int i = 0; i < 3; ++i) {
              const int j = (s + (s / 3 % 2 ? 2 : 1) * i) % 3;
              samples[state][j][s] = timer.time(runs[j], pressure, buffers, j, state);
            }
          }
        }
      }
      for (int state = 0; state < states; ++state) {
        std::printf("%d %d %s %d %d", layer, rank, input ? "Input" : "Low", width, ns);
        if (pressure) std::printf(" %d %d", state / 2, state % 2);
        if (!check) {
          for (auto& v : samples[state]) {
            std::sort(v.begin(), v.end());
            std::printf(" %.3f", (v[5] + v[6]) / 2);
          }
        }
        std::puts("");
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) try {
  const bool check = argc > 1 && std::string(argv[1]) == "--check";
  const bool produce = argc > 1 && std::string(argv[1]) == "--produced";
  const bool pressure = produce || (argc > 1 && std::string(argv[1]) == "--pressure");
  const int pos = 1 + (check || pressure);
  if (argc < pos + 2)
    throw std::runtime_error("usage: hy41_residual_pair_check [--check|--pressure|--produced] SNAPSHOT LAYER...");
  const fs::path root(argv[pos]);
  std::ifstream file(root / "model.safetensors.index.json");
  if (!file) throw std::runtime_error("missing safetensors index");
  const std::string json(std::istreambuf_iterator<char>(file), {});
  const auto doc = dgpp::minijson::parse_document(json);
  const auto& index = doc.root.at("weight_map");
  Timer timer;
  std::optional<Pressure> probe;
  if (pressure) probe.emplace(produce);
  std::printf("Layer Rank Site Width Delay_ns%s%s\n", pressure ? " Data Wide" : "",
              check ? "" : " Native_us Relay_us Compact_us");
  for (int i = pos + 1; i < argc; ++i) {
    const int layer = std::stoi(argv[i]);
    std::array<std::vector<B>, 5> tensors{
        weights(root, index, layer, "self_attn.q_a_proj", 256),
        weights(root, index, layer, "self_attn.kv_a_proj_with_mqa", 144),
        weights(root, index, layer, "mlp.routed_expert_down_proj", 384),
        weights(root, index, layer, "mlp.shared_experts.gate_proj", 384),
        weights(root, index, layer, "mlp.shared_experts.up_proj", 384)};
    for (int rank = 0; rank < 4; ++rank)
      for (bool input : {false, true})
        compare(timer, layer, rank, input, check, pressure ? &*probe : nullptr, tensors);
  }
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
