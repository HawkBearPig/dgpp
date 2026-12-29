// Single-rank GLM TP4 slot kernels. Use the tail of one prefill trace
// chunk and synthetic 4-bit or Xylolabs tiles. Sort each visit once outside the timer.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/moe_launch.hpp"

void glm_loop_read_gate_up(const uint8_t* tiles, const int32_t* experts, int count, uint32_t* sink, int pair_bits);

namespace {
template <class T>
struct Device {
  T* p;
  explicit Device(size_t n) { DGPP_CUDA_OK(cudaMalloc(&p, n * sizeof(T))); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  void upload(const std::vector<T>& data) {
    DGPP_CUDA_OK(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
};

template <class F>
float measure(F launch) {
  cudaEvent_t begin, end;
  DGPP_CUDA_OK(cudaEventCreate(&begin));
  DGPP_CUDA_OK(cudaEventCreate(&end));
  launch();
  std::vector<float> times;
  for (int i = 0; i < 7; ++i) {
    DGPP_CUDA_OK(cudaEventRecord(begin));
    launch();
    DGPP_CUDA_OK(cudaEventRecord(end));
    DGPP_CUDA_OK(cudaEventSynchronize(end));
    float ms;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
    times.push_back(ms);
  }
  DGPP_CUDA_OK(cudaEventDestroy(begin));
  DGPP_CUDA_OK(cudaEventDestroy(end));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}
}  // namespace

int main(int argc, char** argv) try {
  const bool xy = argc == 2 && std::string(argv[1]) == "--xylolabs";
  if (!xy && argc != 1) throw std::runtime_error("usage: glm_loop_expert_check [--xylolabs]");
  using namespace dgpp;
  constexpr int H = 6144, I = 512, E = 256, K = 8, V = 103, bytes = H * I / 2;
  int rows;
  if (!(std::cin >> rows) || rows < 8 || rows > 65536) throw std::runtime_error("invalid chunk length");
  std::vector<int32_t> trace(V * rows * K);
  for (auto& id : trace)
    if (!(std::cin >> id) || id < 0 || id >= E) throw std::runtime_error("bad route");
  for (size_t i = 1; i < trace.size(); ++i)
    if (i % K && trace[i] <= trace[i - 1]) throw std::runtime_error("expected sorted unique experts");
  Device<uint8_t> tiles(E * 3 * bytes);
  Device<uint16_t> scale(H);
  scale.upload(std::vector<uint16_t>(H, 0x3c00));
  std::mt19937 rng(43);
  std::vector<uint32_t> codes(bytes / 4);
  std::vector<MoeExpertView> table(E * 3);
  for (int i = 0; i < E * 3; ++i) {
    std::generate(codes.begin(), codes.end(), [&] { return rng(); });
    auto* dest = tiles.p + i * bytes;
    DGPP_CUDA_OK(cudaMemcpy(dest, codes.data(), bytes, cudaMemcpyHostToDevice));
    auto& v = table[i];
    v.exl3_bits = 4;
    v.payload = dest;
    v.exl3_svh = scale.p;
    v.exl3_cols = i % 3 == 2 ? I : H;
    v.exl3_rows = i % 3 == 2 ? H : I;
  }
  std::vector<MoeExpertView> by_visit;
  int gu[V], down[V];
  for (int j = 0; j < V; ++j) {
    const int layer = j < 51 ? j + 3 : j - 25;
    gu[j] = !xy ? 4 : layer < 14 ? 15 : layer < 26 ? 25 : 35;
    down[j] = xy && layer >= 26 && layer < 54 ? 3 : gu[j];
    for (int i = 0; i < E * 3; ++i) {
      table[i].exl3_bits = i % 3 == 2 ? down[j] : gu[j];
      by_visit.push_back(table[i]);
    }
  }
  Device<MoeExpertView> views(by_visit.size());
  views.upload(by_visit);
  // Force the generic dispatch one row beyond the specialized range.
  // Padded positions sort after every live route, preserving slot order.
  const int padded = xy ? kMoeRunTileRows + 1 : 9, capacity = padded * (K + 1);
  Device<int32_t> ref_ids(padded * K), ref_order(capacity);
  Device<int32_t> ref_runs(capacity + moe_run_groups_max(capacity));
  Device<int64_t> positions(padded);
  for (int width : {1, 2, 4, 6, 8, 9, 12, 16}) {
    if (width > rows || width >= padded) break;
    const int slots = width * (K + 1), stride = slots + moe_run_groups_max(slots);
    Device<int32_t> ids(V * width * K), order(V * slots), runs(V * stride);
    Device<uint16_t> input(capacity * H), up_input(capacity * H), act(capacity * I);
    Device<float> out(capacity * H);
    std::vector<uint16_t> data(capacity * H);
    for (auto& x : data) x = (rng() & 0x83ff) | 0x2400;
    input.upload(data);
    // Each projection has its own input rotation. Distinct data also
    // catches a pipelined up projection reading the gate activation.
    std::reverse(data.begin(), data.end());
    up_input.upload(data);
    std::vector<int32_t> routes;
    for (int j = 1; j <= V; ++j) {
      auto end = trace.begin() + j * rows * K;
      routes.insert(routes.end(), end - width * K, end);
    }
    ids.upload(routes);
    // One read of each routed matrix per visit, even for repeated experts.
    // Use the same sorted expert order as the projection. Exclude sorting
    // from both timers and keep separate scratch for the control.
    std::vector<int32_t> unique;
    std::vector<int> offsets{0};
    for (int j = 0; j < V; ++j) {
      auto begin = routes.begin() + j * width * K;
      auto end = begin + width * K;
      std::sort(begin, end);
      unique.insert(unique.end(), begin, std::unique(begin, end));
      offsets.push_back(static_cast<int>(unique.size()));
    }
    Device<int32_t> experts(unique.size());
    experts.upload(unique);
    // One checksum per 32 lanes, each reading at least one uint4.
    Device<uint32_t> sink(width * K * 2 * bytes / (32 * sizeof(uint4)));
    const float read = measure([&] {
      for (int j = 0; j < V; ++j)
        glm_loop_read_gate_up(tiles.p, experts.p + offsets[j], offsets[j + 1] - offsets[j], sink.p, exl3_pair_bits(gu[j]));
    });
    double payload_mb = 0, down_mb = 0;
    for (int j = 0; j < V; ++j) {
      const double half_bit_mb = (offsets[j+1] - offsets[j]) * (bytes / 8.) / 1e6;
      payload_mb += half_bit_mb * 2 * exl3_pair_bits(gu[j]);
      down_mb += half_bit_mb * exl3_pair_bits(down[j]);
    }
    for (int j = 0; j < V; ++j)
      launch_moe_slot_order(ids.p + j * width * K, order.p + j * slots, slots, K, E, nullptr,
                            false, runs.p + j * stride);
    auto launch = [&](int j, bool gate, bool reference = false) {
      auto* id = reference ? ref_ids.p : ids.p + j * width * K;
      auto* sorted = reference ? ref_order.p : order.p + j * slots;
      auto* lengths = reference ? ref_runs.p : runs.p + j * stride;
      const int count = reference ? capacity : slots;
      if (gate)
        launch_exl3_moe_slot_gate_up_swiglu(input.p, up_input.p, H, id, sorted, lengths, views.p + j*E*3, I, H,
                                            gu[j], gu[j], act.p, I, count, K, 10.f, E * 3, 0, nullptr);
      else
        launch_exl3_moe_slot_down(input.p, I, id, sorted, lengths, views.p + j*E*3, H, down[j], down[j], out.p, H,
                                  count, K, E * 3, 0, nullptr);
    };
    const float g = measure([&] {
      for (int j = 0; j < V; ++j) launch(j, true);
    });
    const float d = measure([&] {
      for (int j = 0; j < V; ++j) launch(j, false);
    });
    std::vector<int64_t> pos(padded, -1);
    std::fill_n(pos.begin(), width, 0);
    positions.upload(pos);
    DGPP_CUDA_OK(cudaMemset(ref_ids.p, 0, padded * K * sizeof(int32_t)));
    std::vector<char> actual(capacity * H * sizeof(float)), expected(actual.size());
    for (int j : {0, 25, 52, 77, 102}) {
      DGPP_CUDA_OK(cudaMemcpy(ref_ids.p, ids.p + j * width * K, width * K * sizeof(int32_t),
                              cudaMemcpyDeviceToDevice));
      launch_moe_slot_order(ref_ids.p, ref_order.p, capacity, K, E, nullptr, false, ref_runs.p,
                            positions.p);
      for (bool gate : {true, false}) {
        void* dst = gate ? static_cast<void*>(act.p) : static_cast<void*>(out.p);
        const size_t size = capacity * (gate ? I * sizeof(uint16_t) : H * sizeof(float));
        auto capture = [&](bool reference, char* data) {
          DGPP_CUDA_OK(cudaMemset(dst, 0xff, size));
          launch(j, gate, reference);
          DGPP_CUDA_OK(cudaMemcpy(data, dst, size, cudaMemcpyDeviceToHost));
        };
        capture(false, actual.data());
        capture(true, expected.data());
        if (std::memcmp(actual.data(), expected.data(), size))
          throw std::runtime_error(gate ? "gate/up mismatch" : "down mismatch");
      }
    }
    std::cout << width << " rows, " << unique.size() << "/" << routes.size()
              << " expert visits, " << payload_mb / 1000 << " GB, gate/up " << g
              << " ms (" << payload_mb / g << " logical GB/s), read " << read << " ms ("
              << payload_mb / read << " logical GB/s), down " << d << " ms (" << down_mb / d << " logical GB/s), exact\n";
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
