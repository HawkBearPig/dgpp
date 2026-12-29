#include "kernels/qwen_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/test.hpp"

namespace {
template <class T>
struct Managed {
  T* p = nullptr;
  explicit Managed(size_t n) { DGPP_CUDA_OK(cudaMallocManaged(&p, n * sizeof(T))); }
  ~Managed() { cudaFree(p); }
};

DGPP_TEST(ling33_vision_clip_normalization_and_patch_order) {
  constexpr int width = 64, height = 32;
  Managed<uint8_t> rgb(width * height * 6);
  Managed<uint16_t> patches(width * height * 6);
  for (int i = 0; i < width * height * 6; ++i) rgb.p[i] = (i * 17 + i / width) % 256;
  for (const bool video : {false, true}) {
    dgpp::qwen_vision_patchify(rgb.p, patches.p, width, height, 16, 32, nullptr, true, video);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    constexpr float means[] = {0.48145466f, 0.4578275f, 0.40821073f};
    constexpr float stddev[] = {0.26862954f, 0.26130258f, 0.27577711f};
    int idx = 0;
    for (int block = 0; block < 2; ++block)
      for (int patch = 0; patch < 4; ++patch)
        for (int c = 0; c < 3; ++c)
          for (int frame = 0; frame < 2; ++frame)
            for (int y = 0; y < 16; ++y)
              for (int x = 0; x < 16; ++x) {
                const int pixel = (y + patch / 2 * 16) * width + block * 32 + patch % 2 * 16 + x;
                const int offset = video ? frame * width * height : 0;
                const float v = (rgb.p[(offset + pixel) * 3 + c] / 255.f - means[c]) / stddev[c];
                if (patches.p[idx++] != dgpp::float_to_bf16_bits(v))
                  throw std::runtime_error("Ling patch differs from normalized RGB");
              }
  }
}

DGPP_TEST(qwen_vision_layernorm_gelu_cuda_reference) {
  // PyTorch 2.14 CUDA goldens: F.layer_norm(x, (1152,), w, b, 1e-6),
  // followed separately by F.gelu(..., approximate="tanh") and F.gelu(...),
  // all BF16 tensors.
  constexpr int rows = 16, dim = 1152;
  Managed<uint16_t> x(rows * dim), weight(dim), bias(dim), out(rows * dim), exact(rows * dim);
  uint32_t state = 337;
  const auto value = [&] {
    state = state * 1664525u + 1013904223u;
    const float mantissa = static_cast<float>(int((state >> 8) % 251) - 125) / 128;
    return dgpp::float_to_bf16_bits(std::ldexp(mantissa, int(state % 9) - 4));
  };
  for (int i = 0; i < rows * dim; ++i) x.p[i] = value();
  for (int i = 0; i < dim; ++i) weight.p[i] = value();
  for (int i = 0; i < dim; ++i) bias.p[i] = value();
  const auto digest = [](const uint16_t* data) {
    uint64_t hash = 14695981039346656037ull;
    for (int i = 0; i < rows * dim; ++i) {
      hash = (hash ^ (data[i] & 255)) * 1099511628211ull;
      hash = (hash ^ (data[i] >> 8)) * 1099511628211ull;
    }
    return hash;
  };
  dgpp::qwen_vision_layernorm(x.p, weight.p, bias.p, out.p, rows, dim, 1e-6f, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  if (digest(out.p) != 0x8058bc51f45a4ab7ull)
    throw std::runtime_error("Qwen LayerNorm differs from the CUDA reference");
  DGPP_CUDA_OK(cudaMemcpy(exact.p, out.p, rows * dim * sizeof(uint16_t), cudaMemcpyDeviceToDevice));
  dgpp::qwen_vision_gelu_exact(exact.p, rows * dim, nullptr);
  dgpp::qwen_vision_gelu(out.p, rows * dim, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  if (digest(exact.p) != 0x0057a450751a6f7dull)
    throw std::runtime_error("Qwen merger GELU differs from the CUDA reference");
  if (digest(out.p) != 0xc1b2ea6c08967880ull)
    throw std::runtime_error("Qwen GELU differs from the CUDA reference");
}

DGPP_TEST(qwen_vision_softmax_matches_host_across_patch_counts) {
  // Includes the smallest harness image, the serving floor, low detail and
  // the 1024-token ceiling. Run this test under racecheck as well: numerical
  // agreement alone cannot establish that the shared reductions are safe.
  constexpr int rows = 16;
  const float scale = 1.0f / std::sqrt(72.0f);
  for (int n : {4, 64, 256, 1024, 2048, 2052, 4096}) {
    Managed<float> scores(rows * n);
    Managed<uint16_t> probs(rows * n);
    for (int i = 0; i < rows * n; ++i)
      scores.p[i] = static_cast<float>((i * 17) % 127) * 0.1237f - 8.1234f;
    dgpp::qwen_vision_softmax(scores.p, probs.p, rows, n, scale, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    for (int row = 0; row < rows; ++row) {
      const float* s = scores.p + row * n;
      const double maximum = *std::max_element(s, s + n);
      std::vector<double> expected(n);
      double sum = 0;
      for (int j = 0; j < n; ++j) {
        expected[j] = std::exp((static_cast<double>(s[j]) - maximum) * scale);
        sum += expected[j];
      }
      for (int j = 0; j < n; ++j) {
        const double want = expected[j] / sum;
        const float actual = dgpp::bf16_bits_to_float(probs.p[row * n + j]);
        if (!std::isfinite(actual) || std::abs(actual - want) > want * 0.004)
          throw std::runtime_error("Qwen vision softmax differs from the FP64 host reference");
      }
    }
  }
}
}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 2;
  return dgpp::test::run_all();
}
