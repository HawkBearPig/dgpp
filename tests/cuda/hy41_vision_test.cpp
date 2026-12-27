// Full vision shapes with sparse, exactly representable weights. The host
// oracle evaluates each nonzero projection, attention and both convolutions
// independently, without calling DGPP kernels or the DGPP loader.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/gemm.hpp"
#include "models/hy41/vision.hpp"

namespace {
using namespace dgpp;
using hy41::B;
using Row = std::vector<float>;
constexpr int D = 1152, H = 3072, F = 4304, A = 72;
constexpr size_t workspace = 64u << 20;
const std::string active = "vit.layers.0.";

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
float bf(float x) {
  return bf16_bits_to_float(float_to_bf16_bits(x));
}
float bias(int j) {
  return (j % 11 - 5) / 64.f;
}
float gelu(float x) {
  return bf(0.5f * x * (1.f + std::erf(x / std::sqrt(2.f))));
}
float position(int y, int x, int j) {
  return ((y % 13 - 6) * (j % 3 - 1) + (x % 17 - 8) * (j % 5 - 2)) / 64.f;
}

hy41::Weights weights() {
  std::unordered_map<std::string, size_t> offset;
  size_t total = 0, count = 0;
  // The 26 identity blocks reuse one zero matrix. Their three QKV
  // matrices and three biases must still be readable in a single GEMM.
  hy41::add_vision_bindings([&](const std::string& name, const std::vector<int64_t>& shape) {
    const auto n = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<>());
    count += n;
    if (name.starts_with("vit.layers.") && !name.starts_with(active)) {
      offset.emplace(name, 0);
    } else {
      if (!total) total = size_t(D) * F;
      offset.emplace(name, total);
      total = (total + n + 127) / 128 * 128;
    }
  });
  check(offset.size() == 441 && count == 466629360, "unexpected vision census");
  std::vector<B> data(total);
  const auto put = [&](const std::string& name, int i, float x) {
    data.at(offset.at(name) + i) = float_to_bf16_bits(x);
  };
  auto linear = [&](const std::string& name, int n, int k, float coeff) {
    for (int j = 0; j < n; ++j) {
      put(name + ".weight", j * k + (17 * j + 11) % k, coeff);
      put(name + ".bias", j, bias(j));
    }
  };
  linear("vit.embeddings.patch_embedding", D, 768, 1);
  const size_t table = offset.at("vit.embeddings.position_embedding.weight");
  for (int i = 0; i <= 128 * 128; ++i)
    for (int j = 0; j < D; ++j)
      data[table + i * D + j] =
          float_to_bf16_bits(i ? position((i - 1) / 128, (i - 1) % 128, j) : 4.f);
  for (const auto* norm : {"input_layernorm", "post_attention_layernorm"}) {
    for (int j = 0; j < D; ++j) {
      put(active + norm + ".weight", j, 1);
      put(active + norm + ".bias", j, bias(j));
    }
  }
  linear(active + "self_attn.q_proj", D, D, 0.5f);
  linear(active + "self_attn.k_proj", D, D, -0.25f);
  linear(active + "self_attn.v_proj", D, D, 1);
  linear(active + "self_attn.o_proj", D, D, 0.5f);
  linear(active + "mlp.dense_h_to_4h", F, D, 1);
  linear(active + "mlp.dense_4h_to_h", D, F, 0.5f);
  for (int j = 0; j < D; ++j) put("vit.perceive.norm.weight", j, 1 + bias(j));
  linear("vit.perceive.proj.0", 4 * D, 4 * D, 0.5f);
  linear("vit.perceive.proj.2", H, 4 * D, 1);
  for (int j = 0; j < H; ++j) put("vit.perceive.image_newline", j, 3 + bias(j));
  hy41::Weights w;
  w.data = hy41::allocate(total * sizeof(B));
  DGPP_CUDA_OK(cudaMemcpy(w.data.get(), data.data(), total * sizeof(B), cudaMemcpyHostToDevice));
  for (const auto& [name, start] : offset) w.addresses[name] = w.data.get() + start * sizeof(B);
  return w;
}

Row project(const Row& src, int width, float scale) {
  Row dst(width);
  for (int i = 0; i < width; ++i) dst[i] = bf(scale * src[(17 * i + 11) % src.size()] + bias(i));
  return dst;
}

Row normalize(const Row& row, bool rms) {
  double mean = rms ? 0 : std::accumulate(row.begin(), row.end(), 0.0) / D;
  double var = 0;
  for (auto x : row) var += (x - mean) * (x - mean);
  const double sigma = std::sqrt(var / D + 1e-5);
  Row y(D);
  for (int j = 0; j < D; ++j) {
    const float z = (row[j] - mean) / sigma;
    y[j] = rms ? bf(bf(z) * (1 + bias(j))) : bf(z + bias(j));
  }
  return y;
}

std::vector<Row> reference(const ImageInput& im) {
  const int rows = im.height / 16, cols = im.width / 16, n = rows * cols;
  std::vector<Row> x(n), q(n), k(n), v(n);
  for (int i = 0; i < n; ++i) {
    Row pixels(768);
    for (int t = 0; t < 768; ++t) {
      const int y = 16 * (i / cols) + t % 256 / 16, u = 16 * (i % cols) + t % 16;
      pixels[t] = bf(im.rgb.at((y * im.width + u) * 3 + t / 256) / 127.5f - 1);
    }
    x[i] = project(pixels, D, 1);
    const double y = (i / cols + .5) * 128 / (rows + .1) - .5;
    const double u = (i % cols + .5) * 128 / (cols + .1) - .5;
    for (int j = 0; j < D; ++j) {
      double p = 0;
      for (int a : {int(y), int(y) + 1})
        for (int b : {int(u), int(u) + 1})
          p += (1 - std::abs(y - a)) * (1 - std::abs(u - b)) * position(a, b, j);
      x[i][j] = bf(x[i][j] + bf(p));
    }
    const auto z = normalize(x[i], false);
    q[i] = project(z, D, 0.5f);
    k[i] = project(z, D, -0.25f);
    v[i] = project(z, D, 1);
  }
  for (int i = 0; i < n; ++i) {
    Row attn(D);
    for (int h = 0; h < D; h += A) {
      Row probs(n);
      for (int t = 0; t < n; ++t)
        probs[t] =
            std::inner_product(q[i].begin() + h, q[i].begin() + h + A, k[t].begin() + h, 0.0) /
            std::sqrt(double(A));
      const float largest = *std::max_element(probs.begin(), probs.end());
      for (auto& p : probs) p = std::exp(p - largest);
      const double total = std::accumulate(probs.begin(), probs.end(), 0.0);
      for (int t = 0; t < n; ++t)
        for (int j = h; j < h + A; ++j) attn[j] += bf(probs[t] / total) * v[t][j];
    }
    for (auto& a : attn) a = bf(a);
    const auto out = project(attn, D, 0.5f);
    for (int j = 0; j < D; ++j) x[i][j] = bf(x[i][j] + out[j]);
    auto hidden = project(normalize(x[i], false), F, 1);
    for (auto& f : hidden) f = gelu(f);
    const auto mlp = project(hidden, D, 0.5f);
    for (int j = 0; j < D; ++j) x[i][j] = bf(x[i][j] + mlp[j]);
    x[i] = normalize(x[i], true);
  }
  std::vector<Row> visual;
  for (int y = 0; y < rows; y += 2) {
    for (int u = 0; u < cols; u += 2) {
      Row cell;
      for (int j = 0; j < D; ++j)
        for (int r = y; r <= y + 1; ++r)
          for (int c = u; c <= u + 1; ++c) cell.push_back(x[r * cols + c][j]);
      auto z = project(cell, 4 * D, 0.5f);
      for (auto& e : z) e = gelu(e);
      visual.push_back(project(z, H, 1));
    }
    auto& newline = visual.emplace_back(H);
    for (int j = 0; j < H; ++j) newline[j] = 3 + bias(j);
  }
  return visual;
}

void run() {
  auto w = weights();
  hy41::Vision tower;
  CublasLtGemm gemm;
  auto ws = hy41::allocate(workspace);
  std::vector<ImageInput> images{{2, 8, 96, 64, std::vector<uint8_t>(96 * 64 * 3), kHy41Patch}};
  auto& im = images.front();
  for (size_t i = 0; i < im.rgb.size(); ++i) im.rgb[i] = (i * 13 + i / 11) % 256;
  auto encode = [&](int first, int count) {
    std::vector<B> host(count * 4 * H);
    const size_t bytes = host.size() * sizeof(B);
    auto tmp = hy41::allocate(bytes);
    DGPP_CUDA_OK(cudaMemset(tmp.get(), 0, bytes));
    tower.apply(images, first, count, reinterpret_cast<B*>(tmp.get()), w, gemm, ws.get(), workspace,
                nullptr);
    DGPP_CUDA_OK(cudaMemcpy(host.data(), tmp.get(), bytes, cudaMemcpyDeviceToHost));
    return host;
  };
  for (int pass = 0; pass < 4; ++pass) {
    if (pass == 1) {
      std::swap(im.width, im.height);
      im.tokens = 9;
    }
    if (pass == 2)
      for (auto& p : im.rgb) p ^= 255;
    if (pass == 3) {
      im.width = 384;
      im.height = 256;
      im.tokens = 104;
      im.rgb.resize(384 * 256 * 3);
      for (size_t i = 0; i < im.rgb.size(); ++i) im.rgb[i] = (i * 13 + i / 11) % 256;
    }
    const auto expected = reference(im);
    const auto actual = encode(0, im.tokens + 4);
    const int cut = 2 + im.width / 32;
    const auto part = encode(cut, 3);
    check(std::equal(part.begin(), part.end(), actual.begin() + cut * 4 * H),
          "partial newline chunk");
    double error = 0;
    float worst = 0;
    for (int t = 0; t < im.tokens + 4; ++t) {
      const int i = t - 2;
      const bool text = i < 0 || i >= im.tokens;
      const bool newline = !text && i % (im.width / 32 + 1) == im.width / 32;
      for (int j = 0; j < H; ++j) {
        const B* p = actual.data() + t * 4 * H + j;
        for (int b = 1; b < 4; ++b) check(*p == p[b * H], "branch mismatch");
        const float e = text ? 0 : expected.at(i)[j];
        if (text || newline) check(*p == float_to_bf16_bits(e), "text or newline mismatch");
        const float diff = std::abs(bf16_bits_to_float(*p) - e);
        error += diff * diff;
        worst = std::max(worst, diff);
      }
    }
    const double rms = std::sqrt(error / (im.width / 32 * (im.height / 32) * H));
    std::cout << "Hy4.1 vision " << im.width << "x" << im.height << " RMS " << rms << " max "
              << worst << '\n';
    check(rms < 0.001 && worst < 0.032f, "vision reference mismatch");
  }
  // The smallest video grid has one cell and one newline. A chunk can
  // start at the newline, cross a color change and end within a frame.
  images.clear();
  for (int i = 0; i < 3; ++i) {
    const int offset = 2 + 2 * i;
    images.push_back({offset, 2, 32, 32, std::vector<uint8_t>(32 * 32 * 3, i == 1 ? 255 : 0),
                      kHy41Patch, 1, {offset}});
  }
  const auto clip = encode(2, 6);
  const auto middle = encode(3, 4);
  check(std::equal(middle.begin(), middle.end(), clip.begin() + 4 * H), "video chunk boundary");
  for (int frame = 0; frame < 3; ++frame) {
    const auto expected = reference(images[frame]);
    for (int t = 0; t < 2; ++t)
      for (int b = 0; b < 4; ++b)
        for (int j = 0; j < H; ++j) {
          const auto value = clip[((2 * frame + t) * 4 + b) * H + j];
          check(std::abs(bf16_bits_to_float(value) - expected[t][j]) < 0.032f,
                "independent video frame projection");
        }
  }
}
}  // namespace

int main() {
  try {
    run();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
