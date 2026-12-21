// Keep the inputs on a small dyadic grid after the weight rounding. All
// partial sums are exact in FP32, so a change in any output bit is an error.
#include <algorithm>
#include <iostream>
#include <random>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/glimmer.hpp"

namespace {
using namespace dgpp;

template <typename T>
T* upload(const std::vector<T>& data) {
  T* dst = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&dst, data.size() * sizeof(T)));
  DGPP_CUDA_OK(cudaMemcpy(dst, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
  return dst;
}

void check(int k) {
  constexpr int m = 257, n = 192;
  constexpr float e2m1[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  std::mt19937 rng(138);
  std::vector<uint8_t> codes(n * k / 2), scales(n * k / 16);
  std::vector<float> factors{.013167f, .0213f, .01783f};
  std::vector<uint16_t> x(m * k), w(n * k), expected(m * n);
  for (auto& v : codes) v = rng() & 255;
  for (auto& s : scales) s = 56 + rng() % 8;
  for (auto& v : x) v = float_to_bf16_bits(static_cast<int>(rng() % 3) - 1);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < k; ++j) {
      const int offset = ((i / 64 * (k / 128) + j / 128) * 64 + i % 64) * 128 + j % 128;
      const int bits = (codes[offset / 2] >> (4 * (j % 2))) & 15;
      const float v = bits & 8 ? -e2m1[bits & 7] : e2m1[bits & 7];
      const float scale = fp8_e4m3_bits_to_float(scales[offset / 16]);
      w[i * k + j] = float_to_bf16_bits(v * scale * factors[i / 64]);
    }
    for (int r = 0; r < m; ++r) {
      float sum = 0;
      for (int j = 0; j < k; ++j)
        sum += bf16_bits_to_float(x[r * k + j]) * bf16_bits_to_float(w[i * k + j]);
      expected[r * n + i] = float_to_bf16_bits(sum);
    }
  }
  auto* c = upload(codes);
  auto* s = upload(scales);
  auto* f = upload(factors);
  auto* a = upload(x);
  GlimmerW4A16 matrix{c, s, f, n, k};
  std::vector<uint16_t> result(n * std::max(m, k) + 1, 0xffff);
  auto* out = upload(result);
  auto compare = [&](const auto& ref, int count) {
    DGPP_CUDA_OK(cudaMemcpy(result.data(), out, 2 * (count + 1), cudaMemcpyDeviceToHost));
    if (!std::equal(result.begin(), result.begin() + count, ref.begin()) || result[count] != 0xffff)
      throw std::runtime_error("Glimmer projection mismatch or overrun at " + std::to_string(count));
  };
  glimmer_w4a16_expand(matrix, out, nullptr);
  compare(w, n * k);
  for (int rows : {1, 8, 16, 17, 32, 33, 63, 64, 65, 97, 128, m}) {
    DGPP_CUDA_OK(cudaMemset(out, 0xff, result.size() * 2));
    glimmer_w4a16_linear(matrix, a, out, rows, nullptr);
    compare(expected, rows * n);
  }
  for (void* p : {static_cast<void*>(c), static_cast<void*>(s), static_cast<void*>(f),
                  static_cast<void*>(a), static_cast<void*>(out)})
    DGPP_CUDA_OK(cudaFree(p));
}
}  // namespace

int main() {
  try {
    for (int k : {128, 256, 640}) check(k);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
