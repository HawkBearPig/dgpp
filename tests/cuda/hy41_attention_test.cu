// Host oracle over explicit expanded keys. The fixture projections have
// one nonzero entry per output channel so the reference can check both
// sides of the release's 2,048-token boundary without large host GEMMs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/mma_gemv.hpp"
#include "models/hy41/attention.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::hy41;
constexpr int H = 128;

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

// A correct cache layout alone would still allow a path that expands
// E4M3 on every read. Inspect the actual target and DFly dispatch too.
void check_native_fp8(cudaGraph_t graph, bool fused_query, bool window_values) {
  size_t count = 0;
  DGPP_CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  DGPP_CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
  bool native = false, encoded = false, values = false;
  for (auto node : nodes) {
    cudaGraphNodeType type;
    DGPP_CUDA_OK(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams params{};
    DGPP_CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
    const char* name = nullptr;
    DGPP_CUDA_OK(cudaFuncGetName(&name, params.func));
    if (std::strstr(name, "encode_queries")) encoded = true;
    if (std::strstr(name, "fp8_window_values_kernel")) values = true;
    if (std::strstr(name, "fp8_mla_kernel")) {
      native = true;
    } else {
      check(!std::strstr(name, "mla_kernel") && !std::strstr(name, "window_qk_kernel") &&
                !std::strstr(name, "window_pv_kernel"),
            "BF16 attention on an FP8 cache");
    }
  }
  check(native, "missing native FP8 attention");
  check(encoded == !fused_query, "unexpected FP8 query conversion dispatch");
  check(values == window_values, "unexpected FP8 window value dispatch");
}

template <class T>
struct Device {
  DeviceStorage storage;
  T* p;
  explicit Device(size_t n)
      : storage(allocate(std::max<size_t>(n * sizeof(T), 16))),
        p(reinterpret_cast<T*>(storage.get())) {}
  void copy(const std::vector<T>& x) {
    DGPP_CUDA_OK(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read(size_t n) const {
    std::vector<T> x(n);
    DGPP_CUDA_OK(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return x;
  }
};

float bf(float x) {
  return bf16_bits_to_float(float_to_bf16_bits(x));
}
using Position = std::array<int32_t, 4>;
using Vec = std::array<float, H>;
using Latent = std::array<float, 512>;

// Independent E4M3FN oracle. Search the finite positive values, break
// exact halfway cases toward the even code and restore the sign bit.
float quantize(Latent& row, int width, uint8_t* codes = nullptr) {
  static const auto values = [] {
    std::array<float, 127> v{};
    for (int i = 0; i <= 126; ++i)
      v[i] = i < 8 ? std::ldexp(float(i), -9) : std::ldexp(float(8 + i % 8), i / 8 - 10);
    return v;
  }();
  float peak = 0;
  for (int d = 0; d < width; ++d) peak = std::max(peak, std::abs(row[d]));
  const float scale = peak ? peak / 448.f : 1.f;
  const float gain = peak ? 448.f / peak : 1.f;
  for (int d = 0; d < width; ++d) {
    const float x = std::abs(row[d]) * gain;
    int code = int(std::lower_bound(values.begin(), values.end(), x) - values.begin());
    if (code > 126) {
      code = 126;
    } else if (code) {
      const float left = x - values[code - 1], right = values[code] - x;
      if (left < right || (left == right && (code & 1))) --code;
    }
    if (codes) codes[d] = uint8_t(code | (std::signbit(row[d]) ? 128 : 0));
    row[d] = std::copysign(values[code] * scale, row[d]);
  }
  return scale;
}

struct Snapshot {
  std::vector<uint8_t> cache;
  std::vector<int32_t> ids;
};

// Check exact agreement with the row-independent chain used by decode.
// Both the 64-column tails and inactive stride columns are covered.
template <typename T>
void verify_prefill(int m, int k, cudaStream_t stream) {
  constexpr int n = 734, stride = 742, offset = 4;
  constexpr GemmOut type = sizeof(T) == 4 ? GemmOut::F32 : GemmOut::BF16;
  std::mt19937 rng(916);
  std::vector<B> x(m * k), w(n * k);
  auto fill = [&](auto& values) {
    for (auto& v : values) v = float_to_bf16_bits((int(rng() % 4096) - 2048) * 0.000011f);
  };
  fill(x);
  fill(w);
  Device<B> input(x.size()), weight(w.size());
  Device<T> y(m * stride), ref(m * stride);
  input.copy(x);
  weight.copy(w);
  DGPP_CUDA_OK(cudaMemsetAsync(y.p, 1, m * stride * sizeof(T), stream));
  DGPP_CUDA_OK(cudaMemsetAsync(ref.p, 1, m * stride * sizeof(T), stream));
  check(!prefill_linear(input.p, weight.p, y.p, 64, n, k, stride, type, stream),
        "tiled product below threshold");
  check(!prefill_linear(input.p, weight.p, y.p + 1, m, n, k, stride, type, stream),
        "misaligned tile output");
  check(!prefill_linear(input.p, weight.p, y.p, m, n - 1, k, stride, type, stream),
        "odd tile columns");
  check(prefill_linear(input.p, weight.p, y.p + offset, m, n, k, stride, type, stream),
        "tiled product declined");
  if constexpr (sizeof(T) == 4)
    launch_mma_gemv_bf16_f32(input.p, k, weight.p, ref.p + offset, m, n, k, stride, stream);
  else
    launch_mma_gemv_bf16_bf16(input.p, k, weight.p, ref.p + offset, m, n, k, stride, stream);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  check(y.read(m * stride) == ref.read(m * stride),
        "prefill product changed MMA accumulation or stride padding");
}

struct Fixture {
  Hy41TextConfig cfg;
  int layer, heads, latent, prior, blocks;
  bool indexed, images, ties;
  std::vector<DeviceStorage> backing;
  Weights weights;
  std::vector<int32_t> reqs, tables;
  std::vector<int64_t> pos;
  std::vector<Position> coords;
  std::vector<B> input;

  template <class T>
  void add(const std::string& name, const std::vector<T>& values) {
    const size_t bytes = values.size() * sizeof(T);
    auto& data = backing.emplace_back(allocate(bytes));
    DGPP_CUDA_OK(cudaMemcpy(data.get(), values.data(), bytes, cudaMemcpyHostToDevice));
    weights.addresses.emplace("self_attn." + name, data.get());
  }

  Fixture(bool sparse, bool big, bool image, bool equal, bool fp8, int window_heads)
      : layer(sparse ? 0 : 2),
        heads(big ? (sparse ? 8 : window_heads) : 4),
        latent(big ? 512 : 128),
        prior(big ? 511 : 3),
        blocks(big ? 36 : 4),
        indexed(sparse),
        images(image),
        ties(equal) {
    cfg.fp8_kv = fp8;
    cfg.hidden_size = cfg.q_lora_rank = H;
    cfg.kv_lora_rank = latent;
    cfg.num_attention_heads = cfg.swa_num_attention_heads = heads;
    cfg.sliding_window = big ? 512 : 19;
    cfg.index_topk = (prior + 1) * 4;
    auto matrix = [&](const std::string& name, int n, int k, auto pick, float gain = 1.f) {
      std::vector<B> values(n * k);
      for (int i = 0; i < n; ++i) values[i * k + pick(i)] = float_to_bf16_bits(gain);
      add(name + ".weight", values);
    };
    auto norm = [&](const std::string& name, int n) {
      add(name + ".weight", std::vector<B>(n, float_to_bf16_bits(1.f)));
    };
    auto identity = [](int i) { return i % H; };
    matrix("q_a_proj", H, H, identity);
    norm("q_a_layernorm", H);
    matrix("kv_a_proj_with_mqa", latent + 64, H, identity);
    // Put the maximum in the last quarter of the 512-wide row. Repeated
    // identity projections alone would hide a partial-row scale reduction.
    std::vector<B> gamma(latent);
    for (int i = 0; i < latent; ++i) gamma[i] = float_to_bf16_bits(kv_gain(i));
    add("kv_a_layernorm.weight", gamma);
    matrix("q_b_proj", heads * 256, H, [](int i) { return (i * 7 + i / 256) % H; }, 0.5f);
    matrix("kv_b_proj", heads * 448, latent,
           [&](int i) { return (i % 448 * 13 + i / 448 * 5) % latent; });
    matrix("linear_gate", heads * 256, H, [](int i) { return (i % 256 * 3 + i / 256 * 17) % H; });
    matrix("o_proj", H, 256 * heads, [&](int i) { return i % heads * 256 + i * 31 % 256; });
    std::vector<float> sink(heads);
    for (int i = 0; i < heads; ++i) sink[i] = 0.5f * (i - heads / 2);
    add("learnable_sink_param", sink);
    if (indexed) {
      const std::string root = "compressed_indexer.";
      matrix(root + "query_projection", 16 * H, H, [](int i) { return (i + i / H * 19) % H; });
      matrix(root + "head_weight_projection", 16, H, identity, ties ? 0.f : 1.f);
      matrix(root + "token_key_projection", H, H, identity);
      norm(root + "token_key_norm", H);
      std::vector<float> v(H * H), g(H * H), ape(4 * H), scale(H);
      for (int d = 0; d < H; ++d) {
        v[d * H + (d + 1) % H] = 1.125f;
        g[d * H + (d + 23) % H] = -0.625f;
        scale[d] = 1.f + (d % 7) / 17.f;
      }
      for (int i = 0; i < 4 * H; ++i) ape[i] = (i % 9 - 4) * 0.175f;
      add(root + "key_value_projection.weight", v);
      add(root + "key_gate_projection.weight", g);
      add(root + "key_norm.weight", scale);
      add(root + "intra_group_ape", ape);
    }

    std::mt19937 rng(418);
    tables.resize(3 * blocks);
    std::vector<int32_t> order(blocks);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    tables[0] = order.back();
    std::copy(order.begin(), order.end() - 1, tables.begin() + 2 * blocks);
    coords.resize(blocks * kBlock);
    auto add_rows = [&](int request, int n) {
      for (int t = 0; t < n; ++t) {
        reqs.push_back(request);
        pos.push_back(t);
        auto& p = coords[tables[request * blocks + t / 64] * 64 + t % 64];
        if (images && t >= 2 && t < 22) {
          p = {2, 2 + (t - 2) / 5, 2 + (t - 2) % 5, 7};
        } else {
          const int v = t >= 22 && images ? t - 15 : t;
          p = {v, v, v, v + 1};
        }
      }
    };
    add_rows(0, 15);
    reqs.push_back(-1);
    pos.push_back(-1);
    add_rows(2, big ? (sparse ? 2056 : 520) : 73);
    input.resize(pos.size() * H);
    for (auto& x : input) x = float_to_bf16_bits((int(rng() % 17) - 8) / 8.f);
    // A real zero row needs scale one. An unused cache slot stays untouched.
    std::fill_n(input.begin(), H, B(0));
    input[H] = float_to_bf16_bits(8.f);
    input[H + 1] = float_to_bf16_bits(-0x1p-15f);
  }

  float kv_gain(int d) const { return 1.f - float((latent - 1 - d) / H) * 0.125f; }

  void prepare_kv(const Vec& z, Latent& kv) const {
    for (int d = 0; d < latent; ++d) kv[d] = bf(z[d % H] * kv_gain(d));
    if (cfg.fp8_kv) quantize(kv, latent);
  }

  size_t latent_bytes() const {
    return (cfg.fp8_kv ? latent + sizeof(float) : latent * sizeof(B)) + 64 * sizeof(B);
  }

  // Use BF16 output bytes for the pre-quantization value and the exact
  // rotation (GPU sincosf). The expanded attention oracle below computes
  // its own normalized latents, rotations and visible groups from inputs.
  void verify_pages(const Snapshot& reference, const std::vector<uint8_t>& actual) const {
    const size_t index_bytes = indexed ? kBlock * H * sizeof(B) : 0;
    const size_t src_row = (latent + 64) * sizeof(B), dst_row = latent + 64 * sizeof(B);
    const size_t src_page = kBlock * src_row + index_bytes;
    const size_t dst_page = kBlock * (dst_row + sizeof(float)) + index_bytes;
    check(reference.cache.size() == blocks * src_page && actual.size() == blocks * dst_page,
          "FP8 page layout");
    std::vector<uint8_t> expected(actual.size());
    if (indexed)
      for (int page = 0; page < blocks; ++page)
        std::memcpy(expected.data() + (page + 1) * dst_page - index_bytes,
                    reference.cache.data() + (page + 1) * src_page - index_bytes, index_bytes);
    for (int row = 0; row < int(pos.size()); ++row) {
      if (pos[row] < 0) continue;
      const int page = tables[reqs[row] * blocks + pos[row] / kBlock];
      const int slot = int(pos[row] % kBlock);
      const auto* src = reference.cache.data() + page * src_page + slot * src_row;
      auto* dst = expected.data() + page * dst_page;
      auto* codes = dst + slot * dst_row;
      std::array<B, 512> raw;
      std::memcpy(raw.data(), src, latent * sizeof(B));
      Latent values;
      for (int i = 0; i < latent; ++i) values[i] = bf16_bits_to_float(raw[i]);
      const float scale = quantize(values, latent, codes);
      std::memcpy(codes + latent, src + latent * sizeof(B), 64 * sizeof(B));
      std::memcpy(dst + kBlock * dst_row + slot * sizeof(float), &scale, sizeof(float));
    }
    const auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (diff.first != expected.end()) {
      const size_t off = diff.first - expected.begin();
      throw std::runtime_error(
          "FP8 page " + std::to_string(off / dst_page) + " byte " + std::to_string(off % dst_page) +
          " expected " + std::to_string(*diff.first) + " got " + std::to_string(*diff.second));
    }
  }

  Position position(int row) const {
    const int t = int(pos[row]);
    return coords[tables[reqs[row] * blocks + t / 64] * 64 + t % 64];
  }

  void rotate(float* tail, int row) const { rotate(tail, position(row)); }

  void rotate(float* tail, const Position& p) const {
    for (int i = 0; i < 32; ++i) {
      const double base = indexed ? cfg.rope_theta : cfg.swa_rope_theta;
      const double a = p[i < 30 ? i % 3 : 0] * std::pow(base, -i / 32.);
      const double x = tail[2 * i], y = tail[2 * i + 1];
      tail[2 * i] = bf(float(x * std::cos(a) - y * std::sin(a)));
      tail[2 * i + 1] = bf(float(x * std::sin(a) + y * std::cos(a)));
    }
  }

  float inverse(const Vec& a) const {
    return float(1. / std::sqrt(std::inner_product(a.begin(), a.end(), a.begin(), 0.) / H +
                                cfg.rms_norm_eps));
  }

  void compare_expanded(int row, const Position& coords, const std::vector<Vec>& x,
                        const std::vector<Vec>& z, const std::vector<Latent>& kv,
                        const std::vector<std::array<float, 64>>& key_tail,
                        const std::vector<int>& visible, const B* out, double& err,
                        double& norm) const {
    const double before = err, energy = norm;
    // Keep the BF16 expanded-key calculation. FP8 quantizes Q after
    // absorption, so form that product independently before the dot.
    // Both references use exact probabilities over dequantized values,
    // including the sink's mass in the denominator.
    for (int h = 0; h < heads; ++h) {
      std::array<float, 256> q;
      for (int i = 0; i < 256; ++i) q[i] = 0.5f * z[row][(i * 7 + h) % H];
      rotate(q.data() + 192, coords);
      Latent absorbed{};
      if (cfg.fp8_kv) {
        for (int i = 0; i < 192; ++i) absorbed[(i * 13 + h * 5) % latent] += q[i];
        for (int i = 0; i < latent; ++i) absorbed[i] = bf(absorbed[i]);
        quantize(absorbed, latent);
      }
      double sum = std::exp(0.5 * (h - heads / 2));
      std::vector<double> odds;
      for (int t : visible) {
        double dot = 0;
        if (cfg.fp8_kv)
          dot = std::inner_product(absorbed.begin(), absorbed.begin() + latent, kv[t].begin(), 0.f);
        else
          for (int i = 0; i < 192; ++i) dot += q[i] * kv[t][(i * 13 + h * 5) % latent];
        for (int i = 0; i < 64; ++i) dot += q[i + 192] * key_tail[t][i];
        odds.push_back(std::exp(dot / 16));
        sum += odds.back();
      }
      for (int i = h; i < H; i += heads) {
        const int d = i * 31 % 256;
        double value = 0;
        for (size_t t = 0; t < visible.size(); ++t)
          value += odds[t] * kv[visible[t]][((d + 192) * 13 + h * 5) % latent];
        const float gate = x[row][(d * 3 + h * 17) % H];
        const double expected = bf(bf(float(value / sum)) * bf(1.f / (1.f + std::exp(-gate))));
        const double delta = bf16_bits_to_float(out[i]) - expected;
        err += delta * delta;
        norm += expected * expected;
      }
    }
    // The PV product rounds its probabilities to E4M3. Check individual
    // rows too, so long-context errors cannot hide in a short-prefix norm.
    if (cfg.fp8_kv)
      check(err - before <= 0.15 * 0.15 * (norm - energy) + 1e-12,
            "FP8 attention error at row " + std::to_string(row));
  }

  void verify(const std::vector<B>& out, const std::vector<int32_t>& ids) const {
    std::vector<Vec> x(pos.size()), z(pos.size()), pooled(pos.size());
    std::vector<Latent> kv(pos.size());
    std::vector<std::array<float, 64>> key_tail(pos.size());
    double err = 0, norm = 0;
    for (int row = 0; row < int(pos.size()); ++row) {
      const int p = int(pos[row]), base = row - p;
      if (p < 0) {
        for (int i = 0; i < H; ++i) check(!out[row * H + i], "nonzero graph padding");
        continue;
      }
      for (int i = 0; i < H; ++i) x[row][i] = bf16_bits_to_float(input[row * H + i]);
      const float inv = inverse(x[row]);
      for (int i = 0; i < H; ++i) z[row][i] = bf(x[row][i] * inv);
      prepare_kv(z[row], kv[row]);
      std::copy_n(x[row].begin(), 64, key_tail[row].begin());
      rotate(key_tail[row].data(), row);
      if (indexed && p % 4 == 3) {
        auto& group = pooled[row - 3];
        for (int d = 0; d < H; ++d) {
          double sum = 0, weight = 0;
          for (int j = 0; j < 4; ++j) {
            const Vec& t = z[row - 3 + j];
            const float ape = ((j * H + d) % 9 - 4) * 0.175f;
            const double g = std::exp(-0.625 * t[(d + 23) % H] + ape);
            weight += g;
            sum += 1.125 * t[(d + 1) % H] * g;
          }
          group[d] = float(sum / weight);
        }
        const float rms = inverse(group);
        for (int d = 0; d < H; ++d) group[d] = bf(group[d] * rms * (1.f + (d % 7) / 17.f));
        rotate(group.data() + 64, row - 3);
      }

      std::vector<int> visible;
      if (indexed) {
        std::vector<std::pair<double, int>> groups;
        if (p / 4 > prior && !ties) {
          std::array<Vec, 16> queries;
          for (int h = 0; h < 16; ++h) {
            for (int i = 0; i < H; ++i) queries[h][i] = z[row][(i + h * 19) % H];
            rotate(queries[h].data() + 64, row);
          }
          for (int i = 0; i < p / 4; ++i) {
            const Vec& key = pooled[base + i * 4];
            double score = 0;
            for (int h = 0; h < 16; ++h) {
              const auto& q = queries[h];
              const double dot = std::inner_product(q.begin(), q.end(), key.begin(), 0.);
              score += x[row][h] * std::max(0., dot);
            }
            groups.emplace_back(-score, i);
          }
          std::sort(groups.begin(), groups.end());
          groups.resize(prior);
          std::sort(groups.begin(), groups.end(),
                    [](auto a, auto b) { return a.second < b.second; });
        }
        for (int i = 0; i < prior; ++i) {
          const int expected = i >= p / 4 ? -1 : groups.empty() ? i : groups[i].second;
          if (ids[row * prior + i] != expected)
            throw std::runtime_error("group mismatch at position " + std::to_string(p) + " slot " +
                                     std::to_string(i) + " expected " + std::to_string(expected) +
                                     " actual " + std::to_string(ids[row * prior + i]));
          if (expected >= 0)
            for (int j = 0; j < 4; ++j) visible.push_back(base + expected * 4 + j);
        }
        for (int i = row - p % 4; i <= row; ++i) visible.push_back(i);
      } else {
        for (int i = std::max(base, row - cfg.sliding_window + 1); i <= row; ++i)
          visible.push_back(i);
      }
      if (p > 80 && p % 128 != 0 && p < (indexed ? 2046 : 510)) continue;

      compare_expanded(row, position(row), x, z, kv, key_tail, visible, out.data() + row * H, err,
                       norm);
    }
    const double rel = std::sqrt(err / norm);
    std::printf("%s %s latent %d heads %d rows %zu mrope %d ties %d relative L2 %.7f\n",
                cfg.fp8_kv ? "FP8" : "BF16", indexed ? "sparse" : "window", latent, heads,
                pos.size(), images, ties, rel);
    check(rel < (cfg.fp8_kv ? 0.06 : 0.012), "MLA vs expanded output");
  }

  // Two positive keys straddle the 8,192-group selector tiles. All other
  // keys score exactly zero. Later equal groups cannot displace an early
  // tie even when a prefix spans multiple tiles.
  void verify_large_ties(CublasLtGemm& gemm, uint8_t* gemm_ws, cudaStream_t stream) const {
    constexpr int pages = 1026;
    const size_t page = cache_bytes(cfg, layer) * kBlock;
    Device<uint8_t> cache(pages * page), scratch(attention_bytes(cfg, 1, 1, pages * kBlock));
    Device<B> x(H), y(H);
    Device<int32_t> map(pages), ids(prior);
    Device<int64_t> position(1);
    std::vector<int32_t> order(pages);
    std::iota(order.begin(), order.end(), 0);
    std::reverse(order.begin(), order.end());
    map.copy(order);
    x.copy(std::vector<B>(H, float_to_bf16_bits(1.f)));
    DGPP_CUDA_OK(cudaMemsetAsync(cache.p, 0, pages * page, stream));
    std::vector<float> scales;
    if (cfg.fp8_kv) {
      scales.assign(pages * kBlock, 1.f);
      const size_t bytes = kBlock * sizeof(float);
      DGPP_CUDA_OK(cudaMemcpy2DAsync(cache.p + kBlock * latent_bytes() - bytes, page, scales.data(),
                                     bytes, bytes, pages, cudaMemcpyHostToDevice, stream));
    }
    const B positive = float_to_bf16_bits(1.f);
    for (int group : {8192, 16398}) {
      const size_t offset =
          order[group / 16] * page + kBlock * latent_bytes() + sizeof(B) * (group % 16 * 128);
      DGPP_CUDA_OK(
          cudaMemcpyAsync(cache.p + offset, &positive, sizeof(B), cudaMemcpyHostToDevice, stream));
    }
    for (int groups : {8192, 8193, 16400}) {
      position.copy({int64_t(groups) * 4});
      attention(cfg, 1, layer, weights, 1, 0, nullptr, position.p, map.p, pages, cache.p, scratch.p,
                x.p, y.p, gemm, gemm_ws, 4u << 20, stream, ids.p);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      const std::vector<int32_t> expected{0, groups > 16398 ? 8192 : 1,
                                          groups > 16398  ? 16398
                                          : groups > 8192 ? 8192
                                                          : 2};
      check(ids.read(prior) == expected, "ordered boundary tie at " + std::to_string(groups));
    }
  }

  void verify_draft(const int32_t* pages, const uint8_t* cache, const int32_t* paged,
                    const std::vector<int32_t>& ids, const int32_t* mrope, CublasLtGemm& gemm,
                    uint8_t* gemm_ws, cudaStream_t stream) const {
    constexpr int batch = 4, max_depth = 7;
    // Two anchors for request 2 exercise rollback with later target keys
    // still present. Request 0 ends in the middle of a group. The padding
    // row has no valid page, so it must never dereference its request ID.
    const std::vector<int32_t> slots{2, 0, -1, 2};
    const std::vector<int64_t> anchors{latent == 512 ? 2056 : 68, 13, -1,
                                       latent == 512 ? 2049 : 22};
    Device<int32_t> req(batch);
    Device<int64_t> positions(batch);
    req.copy(slots);
    positions.copy(anchors);
    Device<uint8_t> scratch(dfly_attention_bytes(cfg, 1, batch * max_depth));
    Device<B> draft_x(batch * max_depth * H), draft_y(batch * max_depth * H), sink(heads);
    std::vector<B> sinks(heads);
    for (int h = 0; h < heads; ++h) sinks[h] = float_to_bf16_bits(0.5f * (h - heads / 2));
    sink.copy(sinks);
    Weights draft;
    for (const auto& [name, ptr] : weights.addresses)
      if (name.find("compressed_indexer") == std::string::npos) draft.addresses[name] = ptr;
    draft.addresses["self_attn.learnable_sink_param"] = sink.storage.get();

    const int base = int(pos.size());
    std::vector<Vec> x(base + batch * max_depth), z(x.size());
    std::vector<Latent> kv(x.size());
    std::vector<std::array<float, 64>> key_tail(x.size());
    auto prepare = [&](int i, const B* values, const Position& coords) {
      for (int d = 0; d < H; ++d) x[i][d] = bf16_bits_to_float(values[d]);
      const float scale = inverse(x[i]);
      for (int d = 0; d < H; ++d) z[i][d] = bf(x[i][d] * scale);
      prepare_kv(z[i], kv[i]);
      std::copy_n(x[i].begin(), 64, key_tail[i].begin());
      rotate(key_tail[i].data(), coords);
    };
    for (int i = 0; i < base; ++i)
      if (pos[i] >= 0) prepare(i, input.data() + i * H, position(i));

    std::mt19937 rng(211);
    std::vector<B> all(batch * max_depth * H);
    for (auto& b : all) b = float_to_bf16_bits((int(rng() % 17) - 8) / 8.f);
    std::vector<B> previous;
    double err = 0, norm = 0;
    for (int depth = 1; depth <= max_depth; ++depth) {
      std::vector<B> flat(batch * depth * H);
      for (int b = 0; b < batch; ++b)
        std::copy_n(all.data() + b * max_depth * H, depth * H, flat.data() + b * depth * H);
      draft_x.copy(flat);
      auto run = [&] {
        dfly_attention(cfg, 1, draft, batch, depth, req.p, positions.p, pages, blocks, cache, paged,
                       mrope, scratch.p, draft_x.p, draft_y.p, gemm, gemm_ws, 4u << 20, stream);
      };
      auto compare = [&](const std::vector<int64_t>& current, const std::vector<B>& actual) {
        for (int b = 0; b < batch; ++b) {
          const int p = int(current[b]) - 1, first = slots[b] == 2 ? 16 : 0;
          std::vector<int> visible;
          if (p >= 0) {
            const int history_row = first + p;
            for (int j = 0; j < prior; ++j) {
              const int g = ids[history_row * prior + j];
              if (g >= 0)
                for (int t = 0; t < 4; ++t) visible.push_back(first + g * 4 + t);
            }
            for (int t = p - p % 4; t <= p; ++t) visible.push_back(first + t);
          }
          const int next = p >= 0 ? position(first + p)[3] : 0;
          for (int t = 0; t < depth; ++t) {
            const int r = b * depth + t;
            if (current[b] < 0) {
              for (int i = 0; i < H; ++i) check(!actual[r * H + i], "draft padding");
              continue;
            }
            const int rp = next + t;
            const Position text{rp, rp, rp, rp + 1};
            prepare(base + r, flat.data() + r * H, text);
            visible.push_back(base + r);
            compare_expanded(base + r, text, x, z, kv, key_tail, visible, actual.data() + r * H,
                             err, norm);
          }
        }
      };
      run();
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      auto output = draft_y.read(flat.size());
      compare(anchors, output);
      for (int b = 0; depth > 1 && b < batch; ++b)
        check(
            std::equal(previous.data() + b * (depth - 1) * H,
                       previous.data() + (b + 1) * (depth - 1) * H, output.data() + b * depth * H),
            "future draft key changed a causal query");
      previous = output;
      if (depth != max_depth) continue;
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      run();
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
      if (cfg.fp8_kv) check_native_fp8(graph, latent == 512 && batch * depth <= 16, false);
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
      DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      check(output == draft_y.read(flat.size()), "draft graph replay");
      auto rolled_back = anchors;
      rolled_back[0] -= 3;
      rolled_back[1] = -1;
      rolled_back[3] = 0;
      positions.copy(rolled_back);
      DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      compare(rolled_back, draft_y.read(flat.size()));
      DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
      DGPP_CUDA_OK(cudaGraphDestroy(graph));
    }
    const double rel = std::sqrt(err / norm);
    std::printf("DFly %s latent %d depths 1..7 mrope %d relative L2 %.7f\n",
                cfg.fp8_kv ? "FP8" : "BF16", latent, images, rel);
    check(rel < (cfg.fp8_kv ? 0.06 : 0.012), "draft vs expanded history and scratch");
  }

  Snapshot run(const Snapshot* reference = nullptr) {
    check(cache_bytes(cfg, layer) == latent_bytes() + (indexed ? H * sizeof(B) : 0),
          "cache bytes per token");
    const int rows = int(pos.size()), groups = indexed ? prior : 0;
    const size_t bytes = cache_bytes(cfg, layer) * blocks * kBlock;
    Device<uint8_t> cache(bytes), scratch(attention_bytes(cfg, 1, rows, blocks * kBlock));
    Device<int32_t> requests(rows), pages(tables.size()), selected(size_t(rows) * groups);
    Device<int64_t> positions(rows);
    std::vector<int32_t> paged(size_t(blocks) * kBlock * groups, 0x55555555);
    Device<int32_t> retained(paged.size());
    if (groups) retained.copy(paged);
    Device<Position> rope(coords.size());
    Device<B> x(input.size()), y(input.size());
    x.copy(input);
    requests.copy(reqs);
    pages.copy(tables);
    positions.copy(pos);
    rope.copy(coords);
    cudaStream_t stream;
    DGPP_CUDA_OK(cudaStreamCreate(&stream));
    Device<uint8_t> gemm_ws(4u << 20);
    CublasLtGemm gemm;
    gemm.set_decode_mma(true, 1, 0);
    auto launch = [&](int start, int n) {
      attention(cfg, 1, layer, weights, n, 0, requests.p + start, positions.p + start, pages.p,
                blocks, cache.p, scratch.p, x.p + start * H, y.p + start * H, gemm, gemm_ws.p,
                4u << 20, stream, selected.p + start * groups,
                images ? reinterpret_cast<const int32_t*>(rope.p) : nullptr,
                groups ? retained.p : nullptr);
    };
    DGPP_CUDA_OK(cudaMemsetAsync(cache.p, 0, bytes, stream));
    launch(0, rows);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    const auto cold = y.read(input.size());
    auto ids = selected.read(size_t(rows) * groups);
    auto states = cache.read(bytes);
    if (reference) {
      check(ids == reference->ids, "FP8 changed sparse selection");
      verify_pages(*reference, states);
      // Cover scalar decode, speculative verification and both sides
      // of the query conversion and window prefill dispatch boundary.
      for (int n : {1, 2, 3, 4, 16, 17, 65}) {
        cudaGraph_t graph;
        DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(0, n);
        DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
        check_native_fp8(graph, latent == 512 && n <= 16, !indexed && latent == 512 && n > 16);
        DGPP_CUDA_OK(cudaGraphDestroy(graph));
      }
    }
    verify(cold, ids);
    if (groups) {
      for (int row = 0; row < rows; ++row) {
        const int p = int(pos[row]);
        if (p < 0) continue;
        const int physical = tables[reqs[row] * blocks + p / kBlock] * kBlock + p % kBlock;
        std::copy_n(ids.data() + row * groups, groups, paged.data() + physical * groups);
      }
      check(paged == retained.read(paged.size()), "invalid paged group scatter");
      if (!ties) {
        if (prior == 3) verify_large_ties(gemm, gemm_ws.p, stream);
        verify_draft(pages.p, cache.p, retained.p, ids,
                     images ? reinterpret_cast<const int32_t*>(rope.p) : nullptr, gemm, gemm_ws.p,
                     stream);
        check(states == cache.read(bytes), "draft modified target cache");
        check(paged == retained.read(paged.size()), "draft modified target group selection");
        check(coords == rope.read(coords.size()), "draft modified target positions");
      }
    }
    // Remove the raw address for a matrix with many zero values and one
    // exponent escape per row. Every chunk and graph must match the BF16
    // control, including rows too wide for the packed decode kernel.
    Bf12Companions companions;
    const std::string output = "self_attn.o_proj.weight";
    auto packed = companions.pack_single(weights[output], H, 256 * heads, stream);
    check(packed.packed != nullptr, "cannot pack o_proj");
    weights.packed.emplace(output, packed);
    weights.addresses.erase(output);
    DGPP_CUDA_OK(cudaMemsetAsync(cache.p, 0, bytes, stream));
    DGPP_CUDA_OK(cudaMemsetAsync(y.p, 0x55, input.size() * sizeof(B), stream));
    if (groups)
      DGPP_CUDA_OK(cudaMemsetAsync(selected.p, 0x55, rows * groups * sizeof(int), stream));

    // An end-of-page split, a group fork and a length on each side of
    // the projection threshold. Compare the full cache, including tails.
    int start = 0;
    for (int end : {2, 5, 16, 17, 19, 34, 50, 77, 79, 80, 81, rows - 1, rows}) {
      launch(start, end - start);
      start = end;
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    check(cold == y.read(input.size()), "chunk-dependent attention output");
    check(ids == selected.read(size_t(rows) * groups), "chunk-dependent selection");
    check(states == cache.read(bytes), "chunk-dependent cache");
    if (groups) check(paged == retained.read(paged.size()), "chunk-dependent paged selection");
    if (latent == 512) {
      // Interleave both requests over the long prefill while retaining
      // causal order within each slot. Move padding inside a later tile.
      // Straddle both the 17-row window path and the 65-row dense tile.
      std::vector<int> order;
      int next = 0;
      for (int r = 16; r < rows; ++r) {
        if (next < 16 && (r - 16) % ((rows - 16) / 16) == 0) order.push_back(next++);
        order.push_back(r);
      }
      check(int(order.size()) == rows, "missing mixed rows");
      auto reorder = [&]<typename T>(const std::vector<T>& src, int width) {
        std::vector<T> dst(src.size());
        if (width)
          for (int i = 0; i < rows; ++i)
            std::copy_n(src.data() + order[i] * width, width, dst.data() + i * width);
        return dst;
      };
      requests.copy(reorder(reqs, 1));
      positions.copy(reorder(pos, 1));
      x.copy(reorder(input, H));
      DGPP_CUDA_OK(cudaMemsetAsync(cache.p, 0, bytes, stream));
      if (groups)
        DGPP_CUDA_OK(cudaMemsetAsync(retained.p, 0x55, paged.size() * sizeof(int), stream));
      start = 0;
      for (int end : {16, 33, 51, 114, 178, 243, 370, 499, rows}) {
        launch(start, end - start);
        start = end;
      }
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      check(reorder(cold, H) == y.read(input.size()), "interleaved prefill changed output");
      check(reorder(ids, groups) == selected.read(ids.size()),
            "interleaved prefill changed selection");
      check(states == cache.read(bytes), "interleaved prefill changed cache");
      if (groups)
        check(paged == retained.read(paged.size()), "interleaved prefill changed paged IDs");
    }
    if (latent == 128) {
      // Same graph, first a decoder in slot zero, then padding, then a
      // distinct slot across a page transition. Reuse the original pages
      // for a fresh suffix that starts in an already compressed group.
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      launch(0, 1);
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
      size_t count = 0;
      DGPP_CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
      std::vector<cudaGraphNode_t> nodes(count);
      DGPP_CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
      for (auto node : nodes) {
        cudaGraphNodeType type;
        DGPP_CUDA_OK(cudaGraphNodeGetType(node, &type));
        check(type == cudaGraphNodeTypeKernel, "non-kernel graph node");
      }
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
      DGPP_CUDA_OK(cudaMemsetAsync(cache.p, 0, bytes, stream));
      for (int row = 0; row < rows; ++row) {
        if (row > 0) {
          DGPP_CUDA_OK(
              cudaMemcpyAsync(x.p, x.p + row * H, H * sizeof(B), cudaMemcpyDeviceToDevice, stream));
          DGPP_CUDA_OK(cudaMemcpyAsync(requests.p, requests.p + row, sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, stream));
          DGPP_CUDA_OK(cudaMemcpyAsync(positions.p, positions.p + row, sizeof(int64_t),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        const auto result = y.read(H);
        check(std::equal(result.begin(), result.end(), cold.begin() + row * H),
              "graph replay row " + std::to_string(row));
      }
      DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
      DGPP_CUDA_OK(cudaGraphDestroy(graph));
      check(states == cache.read(bytes), "replay changed cache");
      input[18 * H + 3] = float_to_bf16_bits(4.f);
      x.copy(input);
      requests.copy(reqs);
      positions.copy(pos);
      launch(18, rows - 18);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      const auto fork = cache.read(bytes);
      const auto fork_out = y.read(input.size());
      DGPP_CUDA_OK(cudaMemsetAsync(cache.p, 0, bytes, stream));
      launch(0, rows);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      check(fork == cache.read(bytes), "reused stale incomplete group");
      const auto fresh = y.read(input.size());
      check(std::equal(fork_out.begin() + 18 * H, fork_out.end(), fresh.begin() + 18 * H),
            "fork output vs cold");
    }
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
    return {std::move(states), std::move(ids)};
  }
};

void compare_formats(bool sparse, bool big, bool image, bool equal, int window_heads = 16) {
  const auto reference = Fixture(sparse, big, image, equal, false, window_heads).run();
  Fixture(sparse, big, image, equal, true, window_heads).run(&reference);
}
}  // namespace

int main() {
  try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 2;
    verify_prefill<B>(65, 1536, nullptr);
    verify_prefill<B>(257, 3072, nullptr);
    verify_prefill<float>(129, 3456, nullptr);
    compare_formats(true, false, true, false);
    compare_formats(false, false, true, false);
    compare_formats(true, false, false, true);
    compare_formats(true, true, false, false);
    compare_formats(false, true, false, false);
    // Distinct weights and sinks across groups catch an incorrect record stride.
    compare_formats(false, true, false, false, 32);
    compare_formats(false, true, false, false, 64);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "hy41_attention_test: %s\n", e.what());
    return 1;
  }
}
