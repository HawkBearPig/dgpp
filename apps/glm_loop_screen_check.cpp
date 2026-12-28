// Replay one rank at a time using the same 2-bit screen and seed as DraftHead.
// Input files are raw contiguous BF16 matrices from tools/glm_loop_draft.py.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/head_screen.hpp"

namespace {
template <class T>
struct Device {
  T* p;
  explicit Device(size_t n) { DGPP_CUDA_OK(cudaMalloc(&p, n * sizeof(T))); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
};
}  // namespace

int main(int argc, char** argv) try {
  using namespace dgpp;
  if (argc != 4 && argc != 5)
    throw std::runtime_error("glm_loop_screen_check HEAD HIDDEN CANDIDATES [TOP16]");
  const bool compare = argc == 5;
  constexpr int k = 6144, rows = 7;
  const int cap = compare ? 16 : 64;
  std::ofstream lists;
  if (compare) lists.open(argv[4], std::ios::binary);
  Device<int32_t> best(rows * 16);
  Device<float> scores(rows * 16);
  const size_t bytes = head_screen_topk_ws_bytes(rows, cap);
  Device<uint8_t> workspace(bytes);
  cudaEvent_t start, end;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&end));
  float total = 0;
  int samples = 0;
  const auto hbytes = std::filesystem::file_size(argv[1]), xbytes = std::filesystem::file_size(argv[2]);
  if ((hbytes != 154880ull * k * 2 && hbytes != 65536ull * k * 2) || !xbytes ||
      xbytes % (rows * k * 2) || xbytes > (1ull << 30))
    throw std::runtime_error("invalid GLM head or block file");
  const int n = hbytes / (4 * k * 2);
  std::ifstream head(argv[1], std::ios::binary), activations(argv[2], std::ios::binary);
  std::ofstream out(argv[3], std::ios::binary);
  std::vector<uint16_t> host(n * k), hidden(xbytes / 2);
  if (!activations.read(reinterpret_cast<char*>(hidden.data()), xbytes)) throw std::runtime_error("hidden read");
  Device<uint16_t> w(n * k), x(hidden.size());
  DGPP_CUDA_OK(cudaMemcpy(x.p, hidden.data(), xbytes, cudaMemcpyHostToDevice));
  Device<uint8_t> storage(head_screen_bytes(n, k));
  const auto screen = head_screen_carve(storage.p, n, k);
  Device<uint8_t> scratch(head_screen_scratch_bytes(rows, k, screen.nb, cap));
  const auto sc = head_screen_scratch_carve(scratch.p, rows, k, screen.nb, cap);
  for (int rank = 0; rank < 4; ++rank) {
    if (!head.read(reinterpret_cast<char*>(host.data()), n * k * 2)) throw std::runtime_error("head read");
    DGPP_CUDA_OK(cudaMemcpy(w.p, host.data(), n * k * 2, cudaMemcpyHostToDevice));
    head_screen_build_bf16(screen, w.p, 0x6472616674736372ull, nullptr);
    for (size_t off = 0; off < hidden.size(); off += rows * k) {
      launch_head_screen(screen, sc, x.p + off, k, rows, kHeadScreenDelta, nullptr);
      if (compare) {
        DGPP_CUDA_OK(cudaEventRecord(start));
        if (!launch_head_rescore_topk_bf16(screen, sc, w.p, x.p + off, k, rows, 16, best.p,
                                           scores.p, workspace.p, bytes, nullptr))
          throw std::runtime_error("topk refused GLM shape");
        DGPP_CUDA_OK(cudaEventRecord(end));
        DGPP_CUDA_OK(cudaEventSynchronize(end));
        float ms;
        DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, end));
        total += ms;
        ++samples;
        int32_t result[rows * 16 * 2];
        DGPP_CUDA_OK(cudaMemcpy(result, best.p, sizeof(result) / 2, cudaMemcpyDeviceToHost));
        DGPP_CUDA_OK(cudaMemcpy(result + rows * 16, scores.p, sizeof(result) / 2, cudaMemcpyDeviceToHost));
        lists.write(reinterpret_cast<char*>(result), sizeof(result));
      }
      int32_t ids[rows * 64];
      const size_t count = rows * cap * sizeof(int32_t);
      DGPP_CUDA_OK(cudaMemcpy(ids, sc.cand, count, cudaMemcpyDeviceToHost));
      out.write(reinterpret_cast<char*>(ids), count);
    }
  }
  DGPP_CUDA_OK(cudaEventDestroy(start));
  DGPP_CUDA_OK(cudaEventDestroy(end));
  if (compare) {
    lists.close();
    if (!lists) throw std::runtime_error("topk write");
    std::cout << "Rescore over " << samples << " blocks, mean " << total / samples << " ms\n";
  }
  out.close();
  if (!out) throw std::runtime_error("candidate write");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
