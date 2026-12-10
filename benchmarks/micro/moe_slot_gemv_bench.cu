// Microbenchmark for Phase 4a: expert GEMV bandwidth.
// Compares row_dots (two sequential calls) vs row_dots_pair (combined,
// halving DRAM reads) at Qwen4 gate_up (k=2048) and down (k=512) shapes.
// row_dots is warp-cooperative: one warp (32 threads) splits the k-dimension,
// each lane owns lane*16 bytes, then warp_reduce sums across lanes.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/fp8_gemv.cuh"

using namespace dgpp;
using namespace dgpp::fp8_gemv;

namespace {
template <typename T> struct Buffer {
  T* p = nullptr;
  explicit Buffer(size_t n) { DGPP_CUDA_OK(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { cudaFree(p); }
  void upload(const std::vector<T>& v) {
    DGPP_CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
};

double milliseconds(int iters, const std::function<void()>& launch) {
  for (int i = 0; i < 3; ++i) launch();
  cudaEvent_t begin, end;
  DGPP_CUDA_OK(cudaEventCreate(&begin));
  DGPP_CUDA_OK(cudaEventCreate(&end));
  DGPP_CUDA_OK(cudaEventRecord(begin));
  for (int i = 0; i < iters; ++i) launch();
  DGPP_CUDA_OK(cudaEventRecord(end));
  DGPP_CUDA_OK(cudaEventSynchronize(end));
  float ms;
  DGPP_CUDA_OK(cudaEventElapsedTime(&ms, begin, end));
  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  return ms / iters;
}

__global__ void gate_up_seq_kernel(const uint8_t* __restrict__ w_gate,
                                   const float* __restrict__ s_gate,
                                   const uint8_t* __restrict__ w_up,
                                   const float* __restrict__ s_up,
                                   const uint16_t* __restrict__ sx,
                                   int k, int cs) {
  int lane = threadIdx.x;
  float acc_g[1] = {0.f};
  float acc_u[1] = {0.f};
  row_dots<1>(w_gate, s_gate, sx, k, lane, acc_g, cs);
  row_dots<1>(w_up, s_up, sx, k, lane, acc_u, cs);
  if (lane == 0) {
    volatile float sink = acc_g[0] + acc_u[0];
    (void)sink;
  }
}

__global__ void gate_up_pair_kernel(const uint8_t* __restrict__ w_gate,
                                    const float* __restrict__ s_gate,
                                    const uint8_t* __restrict__ w_up,
                                    const float* __restrict__ s_up,
                                    const uint16_t* __restrict__ sx,
                                    int k, int cs) {
  int lane = threadIdx.x;
  float acc_g[1] = {0.f};
  float acc_u[1] = {0.f};
  row_dots_pair<1>(w_gate, s_gate, w_up, s_up, sx, k, lane, acc_g, acc_u, cs);
  if (lane == 0) {
    volatile float sink = acc_g[0] + acc_u[0];
    (void)sink;
  }
}

void bench_shape(const char* name, int k, int cs, int iters) {
  std::vector<uint8_t> w_gate(k), w_up(k);
  std::vector<float> s_gate(k / (1 << cs)), s_up(k / (1 << cs));
  std::vector<uint16_t> sx(k);
  std::mt19937 rng(12345);
  for (auto& v : w_gate) v = rng() % 256;
  for (auto& v : w_up) v = rng() % 256;
  for (auto& v : s_gate) v = std::ldexp(1.0f, rng() % 8 - 6);
  for (auto& v : s_up) v = std::ldexp(1.0f, rng() % 8 - 6);
  for (auto& v : sx) v = float_to_bf16_bits((rng() % 2001 - 1000) * 0.001f);

  Buffer<uint8_t> d_wg(w_gate.size()), d_wu(w_up.size());
  Buffer<float> d_sg(s_gate.size()), d_su(s_up.size());
  Buffer<uint16_t> d_sx(sx.size());
  d_wg.upload(w_gate); d_wu.upload(w_up);
  d_sg.upload(s_gate); d_su.upload(s_up);
  d_sx.upload(sx);

  dim3 block(32);  // one warp — row_dots is warp-cooperative
  size_t smem = smem_bytes(1, k);

  // Warmup
  gate_up_seq_kernel<<<1, block, smem>>>(d_wg.p, d_sg.p, d_wu.p, d_su.p, d_sx.p, k, cs);
  cudaDeviceSynchronize();

  double ms_seq = milliseconds(iters, [&] {
    gate_up_seq_kernel<<<1, block, smem>>>(d_wg.p, d_sg.p, d_wu.p, d_su.p, d_sx.p, k, cs);
  });
  cudaDeviceSynchronize();

  double ms_pair = milliseconds(iters, [&] {
    gate_up_pair_kernel<<<1, block, smem>>>(d_wg.p, d_sg.p, d_wu.p, d_su.p, d_sx.p, k, cs);
  });
  cudaDeviceSynchronize();

  double flops = 2.0 * k * 2;     // gate + up, 2 FMA per element
  double gb = 2.0 * k;            // gate + up weight bytes read
  std::printf("%s k=%d cs=%d: seq_ms=%.4f pair_ms=%.4f speedup=%.3fx "
              "seq_GB/s=%.1f pair_GB/s=%.1f seq_TF=%.1f pair_TF=%.1f\n",
              name, k, cs, ms_seq, ms_pair, ms_seq / ms_pair,
              gb / (ms_seq * 1e-3) / 1e9, gb / (ms_pair * 1e-3) / 1e9,
              flops / (ms_seq * 1e-3) / 1e12, flops / (ms_pair * 1e-3) / 1e12);
  std::fflush(stdout);
}
}  // namespace

int main(int argc, char** argv) {
  int iters = 100;
  for (int i = 1; i < argc; i += 2) {
    const std::string key = argv[i], value = argv[i + 1];
    if (key == "--iters") iters = std::stoi(value);
    else throw std::invalid_argument("unknown option: " + key);
  }
  bench_shape("gate_up", 2048, 7, iters);
  bench_shape("down", 512, 7, iters);
  return 0;
}
