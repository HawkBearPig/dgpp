// CPU-only rank placement checks, kernel agreement and an optional GB10
// microbenchmark. Pass --bench <gate-up> <down> with a TP4 rank's real
// contiguous BF16 expert slices to replace the deterministic weights.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/cuda_check.hpp"
#include "engine/graph_pdl.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/moe_w4a4.hpp"
#include "kernels/pdl.cuh"
#include "models/hy41/attention.hpp"
#include "models/hy41/kernels.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/projections.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::hy41;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

B bf(float x) {
  return float_to_bf16_bits(x);
}
float f(B x) {
  return bf16_bits_to_float(x);
}
float q(float x) {
  return f(bf(x));
}

Hy41TextConfig fixtures() {
  Hy41TextConfig c;
  c.num_hidden_layers = 3;
  c.hidden_size = c.routed_expert_hidden_size = c.moe_intermediate_size = 128;
  c.intermediate_size = c.vocab_size = 256;
  c.num_attention_heads = 4;
  c.swa_num_attention_heads = 8;
  c.n_routed_experts = 16;
  c.num_experts_per_tok = 4;
  c.q_lora_rank = c.kv_lora_rank = 128;
  c.engram_vocab.resize(3);
  c.engram_vocab[1] = {17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79};
  return c;
}

void test_placement() {
  auto c = fixtures();
  const auto plain = bindings(c, 0, 1);
  for (const auto& b : plain) require(!b.name.starts_with("model.dfly_layers."), "draft disabled");
  c.dfly_depth = 7;
  c.dfly_layers = {1};
  c.dfly_intermediate_size = 256;
  c.dfly_correction_size = 128;
  const auto& v = c.engram_vocab[1];
  for (int world : {1, 2, 4}) {
    size_t head_row = 0;
    for (int rank = 0; rank < world; ++rank) {
      const auto table = bindings(c, rank, world);
      require(table.size() == plain.size() + 31, "DFly binding count");
      const auto draft = std::string("model.dfly_layers.");
      for (const auto& b : table)
        if (b.name.starts_with(draft))
          require(b.layer == c.num_hidden_layers && b.dtype == DType::BF16, "DFly global type");
      const auto check = [&](const std::string& name, size_t length, auto index) {
        const auto it =
            std::find_if(table.begin(), table.end(), [&](auto& b) { return b.name == name; });
        require(it != table.end() && it->bytes == length * 2 && it->offset % 256 == 0,
                name + " extent");
        const size_t elements =
            std::accumulate(it->shape.begin(), it->shape.end(), size_t{1}, std::multiplies<>());
        std::vector<B> src(elements), dst(length);
        std::mt19937 random(1218);
        for (auto& x : src) x = B(random());
        // Odd-byte cuts cross both a BF16 element and a shard stride.
        for (size_t i = 0; i < length * 2; i += 997)
          it->copy_range(src.data(), i, std::min<size_t>(997, length * 2 - i),
                         reinterpret_cast<uint8_t*>(dst.data()) + i);
        for (size_t i = 0; i < length; ++i)
          require(dst[i] == src.at(index(i)), name + " slice mismatch");
      };
      const int k = 128 / world;
      check("model.layers.1.mlp.experts.gate_up_proj", 16 * 2 * k * 128,
            [&](size_t i) { return ((i / (k * 128)) * 128 + rank * k) * 128 + i % (k * 128); });
      check("model.layers.1.mlp.experts.down_proj", 16 * 128 * k,
            [&](size_t i) { return (i / k) * 128 + rank * k + i % k; });
      const size_t count =
          std::accumulate(v.begin() + 16 * rank / world, v.begin() + 16 * (rank + 1) / world, 0);
      check("model.layers.1.engram_layer.multi_head_embedding.embedding.weight", count * 96,
            [&](size_t i) { return head_row * 96 + i; });
      head_row += count;
      check("model.layers.1.self_attn.q_b_proj.weight", 4 * 256 * k,
            [&](size_t i) { return 4 * 256 * k * rank + i; });
      check("model.layers.2.self_attn.o_proj.weight", 8 * 256 * k, [&](size_t i) {
        const size_t cols = 8 * 256 / world;
        return (i / cols) * (8 * 256) + rank * cols + i % cols;
      });
      check(draft + "0.self_attn.q_b_proj.weight", 4 * 256 * k,
            [&](size_t i) { return 4 * 256 * k * rank + i; });
      check(draft + "0.mlp.down_proj.weight", 128 * 2 * k,
            [&](size_t i) { return (i / (2 * k)) * 256 + rank * 2 * k + i % (2 * k); });
      check(draft + "logit_correction.gate_proj.weight", 128 * 256, [](size_t i) { return i; });
      check(draft + "logit_correction.slot_scale", 7, [](size_t i) { return i; });
      check(draft + "logit_correction.out_proj.weight", 256 * k,
            [&](size_t i) { return 256 * k * rank + i; });
      check("lm_head.weight", 256 * k, [&](size_t i) { return 256 * k * rank + i; });
    }
    require(head_row == std::accumulate(v.begin(), v.end(), size_t{0}), "missing Engram head");
  }
}

void test_nvfp4_placement() {
  // Unequal dimensions expose transpositions. Retain the trained down K
  // so the TP4 boundary is exactly 192 code bytes and 24 scale bytes.
  auto c = fixtures();
  constexpr int R = 128, I = 1536, E = 4, matrices = 3 * E;
  c.nvfp4_experts = true;
  c.n_routed_experts = E;
  c.moe_intermediate_size = I;
  c.dfly_depth = 3;
  c.dfly_layers = {1};
  c.dfly_intermediate_size = 256;
  c.dfly_correction_size = 128;
  auto plain = c;
  plain.nvfp4_experts = false;
  const auto align = [](size_t n) { return (n + 255) & ~size_t(255); };
  for (int world : {1, 2, 4}) {
    const int local = I / world;
    const auto bf16 = [&](int n, int k) {
      size_t bytes = Bf12Companions::packed_only() ? 0 : align(size_t(n) * k * 2);
      if (Bf12Companions::enabled()) bytes += align(Bf12Companions::planned_bytes(n, k));
      return bytes;
    };
    const size_t original = bf16(2 * E * local, R) + bf16(E * R, local);
    const size_t quantized =
        size_t(matrices) * R * local * 9 / 16 + 2 * align(matrices * sizeof(float)) +
        align(matrices * sizeof(MoeExpertView)) + align((matrices + 2) * sizeof(float));
    for (int rank = 0; rank < world; ++rank) {
      const auto table = bindings(c, rank, world);
      const auto baseline = bindings(plain, rank, world);
      const auto get = [&](const std::string& name) -> const Binding& {
        const auto it =
            std::find_if(table.begin(), table.end(), [&](const auto& b) { return b.name == name; });
        require(it != table.end(), "missing " + name);
        return *it;
      };
      require(table.size() == baseline.size() + 2 * (4 * matrices - 2), "NVFP4 binding count");
      for (const auto& before : baseline) {
        if (before.name.find(".mlp.experts.") != std::string::npos) continue;
        const auto& b = get(before.name);
        require(b.dtype == before.dtype && b.shape == before.shape && b.layer == before.layer &&
                    b.bytes == before.bytes && b.source_begin == before.source_begin &&
                    b.run_bytes == before.run_bytes && b.source_stride == before.source_stride,
                "nonexpert placement changed for " + b.name);
      }
      require(resident_bytes(c, rank, world) + 2 * original ==
                  resident_bytes(plain, rank, world) + 2 * quantized,
              "NVFP4 device plan must include scales and descriptor tables once");
      for (int layer : {1, 2}) {
        for (int e = 0; e < E; ++e) {
          for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
            const auto p = "model.layers." + std::to_string(layer) + ".mlp.experts." +
                           std::to_string(e) + "." + proj + ".";
            for (auto suffix : {"weight_scale_2", "input_scale"}) {
              const auto& b = get(p + suffix);
              require(b.layer == layer && b.shape.empty() && b.dtype == DType::F32 &&
                          b.bytes == 4 && b.run_bytes == 4 && b.source_begin == 0,
                      "replicated scalar " + b.name);
            }
            const bool down = proj == "down_proj";
            for (int group : {2, 16}) {
              const auto& b = get(p + (group == 2 ? "weight" : "weight_scale"));
              const int n = down ? R : I, width = (down ? I : R) / group;
              const int rows = down ? R : local, cols = down ? local / group : width;
              require(b.layer == layer && b.shape == std::vector<int64_t>{n, width} &&
                          b.dtype == (group == 2 ? DType::U8 : DType::F8_E4M3) &&
                          b.bytes == size_t(rows) * cols,
                      "packed geometry " + b.name);
              if (layer != 1 || e != E - 1) continue;
              std::vector<uint8_t> src(size_t(n) * width), dst(b.bytes);
              std::mt19937 random(1753);
              for (auto& x : src) x = uint8_t(random());
              for (size_t i = 0; i < dst.size(); i += 257)
                b.copy_range(src.data(), i, std::min<size_t>(257, dst.size() - i), dst.data() + i);
              for (int row = 0; row < rows; ++row) {
                const int src_row = down ? row : row + rank * local;
                const int src_col = down ? rank * cols : 0;
                require(!std::memcmp(dst.data() + row * cols,
                                     src.data() + src_row * width + src_col, cols),
                        "packed TP slice " + b.name);
              }
            }
          }
        }
      }
    }
  }

  c.mmap_engram = true;
  const size_t resident = resident_bytes(c, 0, 1), staging = staging_bytes(c, 0, 1);
  const size_t encoding = encoding_bytes(c, 0, 1);
  c.engram_vocab[1].fill(100003);
  const auto mapped = bindings(c, 0, 1);
  const auto it = std::find_if(mapped.begin(), mapped.end(), [](const auto& b) {
    return b.name.ends_with("engram_layer.multi_head_embedding.embedding.weight");
  });
  require(it != mapped.end() && it->storage == Binding::Storage::Mapped &&
              it->bytes == 16u * 100003 * 96 * 2 && it->run_bytes == it->bytes &&
              it->source_begin == 0 && it->dtype == DType::BF16,
          "mapped TP1 table must retain the entire source binding");
  require(resident_bytes(c, 0, 1) == resident && staging_bytes(c, 0, 1) == staging &&
              encoding_bytes(c, 0, 1) == encoding,
          "file-backed Engram table entered the device or encoder plan");
  auto rejects = [](const Hy41TextConfig& cfg, int world) {
    try {
      bindings(cfg, 0, world);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  plain.mmap_engram = true;
  require(rejects(c, 2) && rejects(c, 4) && rejects(plain, 1), "unsupported mapped table");
  c.mmap_engram = false;
  c.moe_intermediate_size -= 16;
  require(rejects(c, 4), "misaligned down scale partition");
  c.moe_intermediate_size = 1280;
  require(rejects(c, 4), "partial NVFP4 K tile");
}

template <class T>
struct Device {
  DeviceStorage storage;
  T* p;
  size_t size;
  explicit Device(size_t count)
      : storage(allocate(count * sizeof(T))), p(reinterpret_cast<T*>(storage.get())), size(count) {}
  void put(const std::vector<T>& v) {
    require(v.size() == size, "unexpected vector size");
    DGPP_CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> v(size);
    DGPP_CUDA_OK(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

template <class Op>
double timing(int repeat, Op operation) {
  cudaEvent_t a, b;
  DGPP_CUDA_OK(cudaEventCreate(&a));
  DGPP_CUDA_OK(cudaEventCreate(&b));
  operation();
  operation();
  DGPP_CUDA_OK(cudaEventRecord(a));
  for (int i = 0; i < repeat; ++i) operation();
  DGPP_CUDA_OK(cudaEventRecord(b));
  DGPP_CUDA_OK(cudaEventSynchronize(b));
  float ms = 0;
  DGPP_CUDA_OK(cudaEventElapsedTime(&ms, a, b));
  DGPP_CUDA_OK(cudaEventDestroy(a));
  DGPP_CUDA_OK(cudaEventDestroy(b));
  return ms * 1000.0 / repeat;
}

std::vector<B> pattern(size_t count, int seed) {
  std::vector<B> x(count);
  uint32_t s = seed;
  for (auto& z : x) {
    s = s * 1664525u + 1013904223u;
    z = bf((int(s >> 24) - 128 + .5f) / 1024.f);
  }
  return x;
}

void weights(Device<B>& dst, int k, const char* file) {
  if (file) {
    std::ifstream in(file, std::ios::binary);
    std::vector<B> x(dst.size);
    require(in.read(reinterpret_cast<char*>(x.data()), x.size() * 2).good() && in.peek() == EOF,
            "expected a raw BF16 TP4 slice: " + std::string(file));
    dst.put(x);
    return;
  }
  auto x = pattern(dst.size, k);
  // Make one raw row and sparse escapes in other rows, including tails.
  for (int i = 0; i < k; ++i) x[i] = bf(std::ldexp(1.f, -2 - i % 110));
  for (size_t i = k * 2 - 1; i < x.size(); i += 7901) x[i] = bf(0x1p-32f);
  dst.put(x);
}

struct Experts {
  int E, K, R, I, T;
  Device<int64_t> pos;
  Device<int32_t> ids, gather, slot, count;
  Device<float> probability, partial;
  Device<MoeSegment> segments;
  Device<MoeTile> tiles;
  Device<B> x, gu, down, act, out;
  Bf12Companions packer;
  Bf12Matrix g, d;
  MoeConfig cfg;

  Experts(int e, int top, int r, int i, int t, const char* gate, const char* proj)
      : E(e),
        K(top),
        R(r),
        I(i),
        T(t),
        pos(T),
        ids(T * K),
        gather(T * (K + 1)),
        slot(T * K),
        count(1),
        probability(T * K),
        partial(size_t(T) * K * R),
        segments(E + 1),
        tiles(tile_capacity(T, E, K)),
        x(T * R),
        gu(size_t(E) * I * R * 2),
        down(size_t(E) * R * I),
        act(size_t(T) * K * I),
        out(T * R) {
    cfg.inter = I;
    cfg.n_experts = E;
    cfg.top_k = K;
    cfg.swiglu_limit = 0.25f;
    x.put(pattern(T * R, 301));
    weights(gu, R, gate);
    weights(down, I, proj);
    g = packer.pack_single(gu.p, E * 2 * I, R, nullptr);
    d = packer.pack_single(down.p, E * R, I, nullptr);
    require(g.packed && d.packed, "BF12 encode failed");
  }

  void routes(bool skew, bool pad) {
    std::vector<int64_t> positions(T);
    std::vector<int32_t> selections(T * K);
    std::vector<float> coeff(T * K);
    for (int row = 0; row < T; ++row) {
      positions[row] = pad && row % 19 == 3 ? -1 : row;
      for (int j = 0; j < K; ++j) {
        const int v = (row * 23 + j * 17 + row / 7) & (E - 1);
        selections[row * K + j] = skew && row % 3 ? K - 1 - j : v;
        coeff[row * K + j] = float(K - j) * 2.f / (K * K);
      }
    }
    pos.put(positions);
    ids.put(selections);
    probability.put(coeff);
  }

  void run(int rows, bool packed, int tile) {
    routed(cfg, R, pos.p, ids.p, probability.p, packed ? nullptr : gu.p, packed ? nullptr : down.p,
           x.p, out.p, {gather.p, slot.p, segments.p, tiles.p, count.p}, act.p, partial.p, rows,
           nullptr, packed ? g : Bf12Matrix{}, packed ? d : Bf12Matrix{}, tile);
  }

  std::vector<B> reference() {
    auto input = x.get(), a = gu.get(), b = down.get();
    auto coeff = probability.get();
    auto routes = ids.get();
    auto positions = pos.get();
    std::vector<B> result(T * R);
    for (int row = 0; row < T; ++row) {
      if (positions[row] < 0) continue;
      std::vector<int> order(K);
      std::iota(order.begin(), order.end(), row * K);
      std::sort(order.begin(), order.end(), [&](int x, int y) { return routes[x] < routes[y]; });
      std::vector<float> sum(R);
      for (int index : order) {
        int expert = routes[index];
        std::vector<float> h(I);
        for (int col = 0; col < I; ++col) {
          float gate = 0, up = 0;
          for (int i = 0; i < R; ++i) {
            const int z = (2 * expert * I + col) * R + i;
            float value = f(input[row * R + i]);
            gate += value * f(a[z]);
            up += value * f(a[z + I * R]);
          }
          gate = std::min(q(gate), cfg.swiglu_limit);
          up = std::clamp(q(up), -cfg.swiglu_limit, cfg.swiglu_limit);
          h[col] = q(q(gate / (1.f + std::exp(-gate))) * up);
        }
        for (int i = 0; i < R; ++i) {
          float acc = 0;
          for (int col = 0; col < I; ++col) acc += h[col] * f(b[(expert * R + i) * I + col]);
          sum[i] = std::fma(acc, coeff[index], sum[i]);
        }
      }
      for (int i = 0; i < R; ++i) result[row * R + i] = bf(sum[i]);
    }
    return result;
  }
};

// The TP4 latent has sixteen weights per token. Check the full
// ascending-id FMA chain even when slots arrive out of order or tie.
void test_ordered_sum() {
  constexpr int tokens = 5, K = 16, hidden = 1536, slots = tokens * K;
  Device<int32_t> ids(slots), rows(slots);
  Device<int64_t> positions(tokens);
  Device<float> partial(slots * hidden), weight(slots);
  Device<B> output(tokens * hidden);
  std::vector<int32_t> index(slots), slot_row(slots);
  std::vector<int64_t> pos{0, 1, -1, 3, 4};
  std::vector<float> values(slots * hidden), scale(slots);
  std::vector<B> expected(tokens * hidden);
  std::mt19937 random(4141);
  for (auto& v : values) v = float(int(random() % 65537) - 32768) / 97.f;
  for (int i = 0; i < slots; ++i) {
    slot_row[i] = (i * 13 + 3) % slots;
    index[i] = i < K ? (K - i) : int(random() % 12);
    scale[i] = float(random() % 1024) / 2039.f;
  }
  for (int t = 0; t < tokens; ++t) {
    if (pos[t] < 0) continue;
    std::vector<int> order(K);
    std::iota(order.begin(), order.end(), t * K);
    std::stable_sort(order.begin(), order.end(),
                     [&](int lhs, int rhs) { return index[lhs] < index[rhs]; });
    for (int h = 0; h < hidden; ++h) {
      float total = 0;
      for (int slot : order)
        total = std::fma(scale[slot], values[slot_row[slot] * hidden + h], total);
      expected[t * hidden + h] = bf(total);
    }
  }
  ids.put(index);
  rows.put(slot_row);
  positions.put(pos);
  partial.put(values);
  weight.put(scale);
  launch_moe_accum_ordered(output.p, partial.p, hidden, rows.p, ids.p, weight.p, -1, tokens, K,
                           hidden, nullptr, positions.p);
  require(expected == output.get(), "16-slot ordered sum changed bits");
}

void test_prefill_routes() {
  // A narrow matrix keeps the 512-expert placement test small.
  Experts e(512, 16, 128, 32, 8192, nullptr, nullptr);
  for (bool pad : {false, true}) {
    e.routes(pad, pad);
    for (int rows :
         {16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513, 2048, 6144, 8191, 8192}) {
      const int height = rows < 512 ? 16 : 64;
      e.run(rows, true, height);
      const auto gather = e.gather.get();
      const auto slot = e.slot.get();
      const auto segments = e.segments.get();
      const auto tiles = e.tiles.get();
      const int count = e.count.get().front();
      const auto control = e.out.get();
      e.run(rows, true, 0);
      require(e.count.get().front() == count, "expert tile count mismatch");
      require(!std::memcmp(gather.data(), e.gather.get().data(), rows * 17 * sizeof(int32_t)),
              "expert gather mismatch");
      require(!std::memcmp(slot.data(), e.slot.get().data(), rows * 16 * sizeof(int32_t)),
              "expert slot mismatch");
      require(!std::memcmp(segments.data(), e.segments.get().data(), 513 * sizeof(MoeSegment)),
              "expert segments mismatch");
      require(!std::memcmp(tiles.data(), e.tiles.get().data(), count * sizeof(MoeTile)),
              "expert tiles mismatch");
      require(std::equal(control.begin(), control.begin() + rows * e.R, e.out.get().begin()),
              "expert prefill routing changed bits");
    }
  }
}

// A weight-only reader cannot change the answer even if it starts too
// early or finishes too late. Check the captured edges as well as bits.
void check_route_reader(cudaGraph_t graph, bool enabled, int max_tiles) {
  size_t count = 0;
  DGPP_CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  DGPP_CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &count));
  cudaGraphNode_t reader = nullptr, table = nullptr, gate = nullptr, down = nullptr;
  for (auto n : nodes) {
    cudaGraphNodeType type;
    DGPP_CUDA_OK(cudaGraphNodeGetType(n, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    cudaKernelNodeParams p{};
    const char* name = nullptr;
    DGPP_CUDA_OK(cudaGraphKernelNodeGetParams(n, &p));
    DGPP_CUDA_OK(cudaFuncGetName(&name, p.func));
    if (std::strstr(name, "route_tables_kernel")) table = n;
    if (std::strstr(name, "short_expert")) {
      const auto& w = *static_cast<const Bf12Matrix*>(p.kernelParams[1]);
      (w.k == 1536 ? gate : down) = n;
    }
    if (std::strstr(name, "prefetch_routed_pair")) {
      require(!reader && p.gridDim.x == 16 && p.blockDim.x == 256, "wrong reader grid");
      require(*static_cast<const int*>(p.kernelParams[3]) == max_tiles, "wrong reader tile limit");
      reader = n;
    }
  }
  require(bool(reader) == enabled, "wrong routed reader dispatch");
  if (!enabled) return;
  size_t edges = 0;
  DGPP_CUDA_OK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edges));
  std::vector<cudaGraphNode_t> from(edges), to(edges);
  DGPP_CUDA_OK(cudaGraphGetEdges(graph, from.data(), to.data(), nullptr, &edges));
  auto edge = [&](cudaGraphNode_t a, cudaGraphNode_t b) {
    for (size_t i = 0; i < edges; ++i)
      if (from[i] == a && to[i] == b) return true;
    return false;
  };
  require(edge(table, reader) && edge(reader, down), "unprotected reader tile lifetime");
  require(edge(table, gate) && edge(gate, down) && !edge(reader, gate) && !edge(gate, reader),
          "reader serialized with gate/up");
}

// Model two overlapping reads with the joins one projection apart.
// PDL can still convert all three edges on the original four-node path.
void test_boundary_reads() {
  constexpr size_t bytes = 256 * 1024;
  Device<B> weights(bytes / sizeof(B));
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaMemsetAsync(weights.p, 0, bytes, stream));
  std::vector<cudaGraphNode_t> completion;
  BoundaryRead q{completion}, r{completion};
  auto step = [&] {
    launch_l2_prefetch(weights.p, bytes, PrefetchRate::Light, stream);
    return BoundaryRead::current(stream);
  };
  DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  auto a = step();
  q.fork(stream, weights.p, bytes);
  auto b = step();
  r.fork(stream, weights.p, bytes);
  q.join(stream);
  auto c = step();
  r.join(stream);
  auto d = step();
  DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
  require(completion.size() == 2, "boundary read count");
  auto stats = pdl::programmatic_edges(graph, completion);
  require(stats.kernel_nodes == 6 && stats.edges == 7 && stats.converted == 3,
          "boundary edge counts");
  size_t n = 7;
  cudaGraphNode_t from[7], to[7];
  cudaGraphEdgeData data[7];
  DGPP_CUDA_OK(cudaGraphGetEdges(graph, from, to, data, &n));
  auto link = [&](cudaGraphNode_t src, cudaGraphNode_t dst, bool early) {
    for (size_t i = 0; i < n; ++i)
      if (from[i] == src && to[i] == dst)
        return data[i].type ==
               (early ? cudaGraphDependencyTypeProgrammatic : cudaGraphDependencyTypeDefault);
    return false;
  };
  require(link(a, b, true) && link(b, c, true) && link(c, d, true), "boundary main path");
  require(link(a, completion[0], false) && link(completion[0], c, false), "query branch");
  require(link(b, completion[1], false) && link(completion[1], d, false), "router branch");
  DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
  DGPP_CUDA_OK(cudaGraphDestroy(graph));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
}

void test_experts() {
  test_prefill_routes();
  test_ordered_sum();
  {
    // Concentrate all slots on four experts. Exercise every live
    // activation row in each short tile, then the second MMA group,
    // another tile and the 4-to-8 warp boundary.
    Experts e(8, 4, 1536, 384, 81, nullptr, nullptr);
    e.routes(true, false);
    auto selected = e.ids.get();
    for (int i = 0; i < e.T * e.K; ++i) selected[i] = e.K - 1 - i % e.K;
    e.ids.put(selected);
    for (int rows :
         {1, 2, 4, 5, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81}) {
      e.run(rows, true, 16);
      const auto control = e.out.get();
      const auto gate = e.act.get();
      const auto down = e.partial.get();
      for (int tile : {0, 8}) {
        if (tile == 8 && rows >= 16) continue;
        e.run(rows, true, tile);
        require(std::equal(control.begin(), control.begin() + rows * e.R, e.out.get().begin()),
                "expert prefill changed bits");
        require(!std::memcmp(gate.data(), e.act.get().data(), rows * e.K * e.I * sizeof(B)),
                "expert prefill gate/up changed bits");
        require(!std::memcmp(down.data(), e.partial.get().data(), rows * e.K * e.R * sizeof(float)),
                "expert prefill down changed bits");
      }
    }
  }
  for (int top : {4, 16}) {
    // Keep the TP4 projection shape with a smaller expert pool.
    Experts e(2 * top, top, 1536, 384, 4, nullptr, nullptr);
    // The first expert reads both the gathered latent input and the
    // router's tile list. Write them on independent captured streams.
    // A missing join must not leave an orphaned branch or stale tiles.
    DecodeOverlap overlap;
    overlap.init();
    cudaStream_t stream;
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Device<int32_t> ids(e.ids.size);
    Device<ExpertHandoff> state(1);
    // Retain the serial fixture. Then exercise the native handoff and
    // force all early blocks to defer by starting above the ready count.
    for (int trial = 0; trial < (top == 16 ? 12 : 4); ++trial) {
      const int n = trial % 4 + 1;
      const bool pipeline = trial >= 4, defer = trial >= 8;
      // The reduced pool would select M32 at 32 assignments. Exercise
      // the production M4 path with two through four rows.
      const int tile = top == 16 && n > 1 ? 8 : 0;
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      DGPP_CUDA_OK(cudaMemsetAsync(ids.p, 0, ids.size * sizeof(int32_t), stream));
      DGPP_CUDA_OK(cudaMemsetAsync(e.tiles.p, 0xff, e.tiles.size * sizeof(MoeTile), stream));
      DGPP_CUDA_OK(cudaMemsetAsync(e.count.p, 0xff, sizeof(int32_t), stream));
      overlap.fork(stream);
      DGPP_CUDA_OK(cudaMemcpyAsync(ids.p, e.ids.p, n * e.K * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, overlap.router));
      DGPP_CUDA_OK(cudaMemsetAsync(e.out.p, 0xff, n * e.R * sizeof(B), stream));
      if (pipeline) {
        DGPP_CUDA_OK(cudaMemsetAsync(state.p, 0xff, sizeof(ExpertHandoff), stream));
        DGPP_CUDA_OK(cudaMemsetAsync(state.p->ready, defer ? 1 : 0, sizeof(state.p->ready), stream));
      }
      routed(e.cfg, e.R, e.pos.p, ids.p, e.probability.p, nullptr, nullptr, e.x.p, e.out.p,
             {e.gather.p, e.slot.p, e.segments.p, e.tiles.p, e.count.p,
              pipeline ? state.p : nullptr},
             e.act.p, e.partial.p, n, stream, e.g, e.d, tile, &overlap);
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
      const bool reader = top == 16;
      check_route_reader(graph, reader, std::min(e.E, n * top));
      pdl::programmatic_edges(graph);
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
      // Replay distinct and shared selections, all padding and a mix
      // of live and padded rows on the same graph.
      const int passes = reader ? (n > 1 ? 4 : 3) : 1;
      for (int pass = 0; pass < passes; ++pass) {
        e.routes(false, false);
        if (pass == 1) e.pos.put(std::vector<int64_t>(e.T, -1));
        if (pass == 3) e.pos.put({-1, 1, 2, -1});
        if (reader) {
          auto selections = e.ids.get();
          for (int row = 0; row < n; ++row) {
            const int base = (pass == 2 || row % 2) ? top : 0;
            for (int i = 0; i < top; ++i) selections[row * top + i] = base + top - 1 - i;
          }
          e.ids.put(selections);
        }
        e.run(n, true, tile);
        const auto expected = e.out.get();
        DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
        DGPP_CUDA_OK(cudaStreamSynchronize(stream));
        if (reader || n == 1) {
          const bool upper_only = pass == 2 || (pass == 3 && n == 2);
          const int live = pass == 1 ? 0 : (n == 1 || upper_only) ? top : 2 * top;
          require(e.count.get().front() == live, "unexpected live tile count");
          if (pipeline) {
            auto handoff = state.get().front();
            const unsigned initial = defer ? 0x01010101u : 0;
            for (auto nready : handoff.ready)
              require(nready == initial + (live ? 24u : 0u), "missing gate publication");
            for (auto& tile : handoff.consumed)
              for (auto value : tile)
                require(live ? (defer ? value == 0 : value <= 1) : value == 255,
                        "stale early down decision");
          }
          const auto tiles = e.tiles.get();
          for (int i = 0; i < live; ++i)
            require(tiles[i].seg == (upper_only ? top : 0) + i && !tiles[i].m0,
                    "stale or unordered expert tile");
          if (!live)
            require(tiles[0].seg == -1 && tiles[1].seg == -1, "padding published expert tiles");
        }
        require(std::equal(expected.begin(), expected.begin() + n * e.R, e.out.get().begin()),
                "overlapped route table changed bits");
      }
      DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
      DGPP_CUDA_OK(cudaGraphDestroy(graph));
    }
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
  }
  {
    // The second half of a large tile gathers independently. Exercise
    // partial and full tiles, repeated experts and negative positions.
    Experts e(8, 4, 128, 32, 353, nullptr, nullptr);
    for (bool skew : {false, true}) {
      e.routes(skew, true);
      for (int rows : {63, 64, 65, 127, 128, 129, 257, 353}) {
        e.run(rows, true, 64);
        const auto expected = e.out.get();
        e.run(rows, true, 128);
        const auto result = e.out.get();
        require(std::equal(expected.begin(), expected.begin() + rows * e.R, result.begin()),
                "expert large tile changed bits");
      }
    }
  }
  for (bool wide : {false, true}) {
    Experts e(8, 4, wide ? 1536 : 128, wide ? 384 : 32, wide ? 17 : 71, nullptr, nullptr);
    e.routes(true, true);
    e.run(e.T, false, 16);
    auto raw = e.out.get();
    auto ref = e.reference();
    double sq = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      if (i / e.R % 19 == 3) continue;
      auto x = f(raw[i]), y = f(ref[i]);
      sq += (x - y) * (x - y);
      norm += y * y;
    }
    const double error = std::sqrt(sq / norm);
    std::printf("expert K=%d I=%d reference relative L2 %.6g\n", e.R, e.I, error);
    require(error < .006, "expert reference mismatch");
    if (wide) {
      // Force each of the three short launch shapes. The slot at
      // position three is padding. All valid
      // assignments form a contiguous prefix of the gather.
      for (int rows : {1, 2, 3, 4, 5, 8, 9, 15, 16, 17}) {
        const size_t valid = (rows - (rows > 3)) * e.K;
        e.run(rows, true, 16);
        const auto control = e.out.get();
        const auto activation = e.act.get();
        const auto partial = e.partial.get();
        for (int tile : {0, 8, 64, 128}) {
          if (tile == 8 && rows >= 16) continue;
          if (tile >= 64 && rows != e.T) continue;
          e.run(rows, true, tile);
          const auto chosen = e.out.get();
          require(std::equal(control.begin(), control.begin() + rows * e.R, chosen.begin()),
                  "expert output changed bits");
          require(!std::memcmp(activation.data(), e.act.get().data(), valid * e.I * sizeof(B)),
                  "expert gate/up changed bits");
          require(!std::memcmp(partial.data(), e.partial.get().data(), valid * e.R * sizeof(float)),
                  "expert down changed bits");
        }
      }
    }
    for (bool packed : {true, false}) {
      for (int tile : {16, 64, 0}) {
        e.run(e.T, packed, tile);
        require(raw == e.out.get(), "expert tile or BF12 bits changed");
      }
    }
  }
}

void bench_keys() {
  constexpr int k = kEngramWidth, n = 3072, replicas = 4;
  CublasLtGemm gemm;
  gemm.set_decode_mma(true);
  Device<B> a(33 * k), b(size_t(n) * k * 4), scratch(size_t(n) * k);
  Device<float> out(4 * n * 33);
  a.put(pattern(a.size, 293));
  b.put(pattern(b.size, 412));
  Bf12Companions packer;
  Weights layers[replicas];
  std::string name[4];
  for (int j = 0; j < 4; ++j) name[j] = "engram_layer.key_projs." + std::to_string(j) + ".weight";
  for (auto& w : layers)
    for (int j = 0; j < 4; ++j)
      w.packed[name[j]] = packer.pack_single(b.p + j * n * k, n, k, nullptr);
  for (int m : {1, 4, 8, 16, 24, 32, 33}) {
    int i = 0;
    auto control = [&] {
      const auto& layer = layers[i++ % replicas];
      for (int j = 0; j < 4; ++j)
        linear(layer, name[j], a.p, out.p + j * m * n, m, n, k, GemmOut::F32, gemm, scratch.p,
               scratch.size * 2, nullptr);
    };
    auto grouped = [&] {
      const auto& layer = layers[i++ % replicas];
      engram_keys(layer, a.p, out.p, m, n, gemm, scratch.p, scratch.size * 2, nullptr);
    };
    const auto t0 = timing(32, control);
    const auto original = out.get();
    DGPP_CUDA_OK(cudaMemset(out.p, 0, out.size * sizeof(float)));
    const auto t1 = timing(32, grouped);
    const auto fused = out.get();
    require(std::equal(original.begin(), original.begin() + 4 * m * n, fused.begin()),
            "Engram keys changed bits");
    std::printf("Engram keys m=%d single=%.2fus grouped=%.2fus\n", m, t0, t1);
  }
}

void bench_gate_up() {
  CublasLtGemm gemm;
  gemm.set_decode_mma(true);
  constexpr int k = 3072;
  for (int n : {1536, 3456}) {
    // Cycle through enough pairs to take both arms out of L2.
    constexpr int pairs = 8;
    Device<B> a(33 * k), b(size_t(n) * k * 2), out(2 * n * 33);
    a.put(pattern(a.size, 293));
    b.put(pattern(b.size, 123));
    Bf12Companions packer;
    Weights layers[pairs];
    for (auto& w : layers) {
      w.packed["gate"] = packer.pack_single(b.p, n, k, nullptr);
      w.packed["up"] = packer.pack_single(b.p + n * k, n, k, nullptr);
    }
    Device<B> scratch(size_t(n) * k);
    for (int m : {1, 2, 4, 8, 16, 24, 32, 33}) {
      int i = 0;
      auto control = [&] {
        const auto& layer = layers[i++ % pairs];
        linear(layer, "gate", a.p, out.p, m, n, k, GemmOut::BF16, gemm, scratch.p, scratch.size * 2,
               nullptr);
        linear(layer, "up", a.p, out.p + m * n, m, n, k, GemmOut::BF16, gemm, scratch.p,
               scratch.size * 2, nullptr);
      };
      auto grouped = [&] {
        const auto& layer = layers[i++ % pairs];
        linear_pair(layer, "gate", "up", a.p, out.p, out.p + m * n, m, n, k, gemm, scratch.p,
                    scratch.size * 2, nullptr);
      };
      auto t0 = timing(80, control);
      const auto original = out.get();
      DGPP_CUDA_OK(cudaMemset(out.p, 0, out.size * 2));
      auto t1 = timing(80, grouped);
      const auto fused = out.get();
      require(std::equal(original.begin(), original.begin() + 2 * m * n, fused.begin()),
              "paired gates changed bits");
      std::printf("gate/up n=%d m=%d single=%.2fus grouped=%.2fus\n", n, m, t0, t1);
    }
  }
}

void bench_experts(const char* gate, const char* down) {
  Experts e(512, 16, 1536, 384, 2048, gate, down);
  e.cfg.swiglu_limit = 10.f;
  std::printf("expert TP4 bytes BF16=%zu BF12=%zu\n", e.packer.bf16_bytes(),
              e.packer.packed_bytes());
  const bool packed = bf16_residency() != Bf16Residency::Checkpoint;
  for (bool skew : {false, true}) {
    e.routes(skew, false);
    for (int rows : {1,  2,   3,   4,   5,   8,   9,   16,  17,   31,   32,   33,
                     64, 128, 255, 256, 512, 767, 768, 769, 1024, 1279, 1280, 2048}) {
      if (skew && rows < 3) continue;
      e.run(rows, packed, 16);
      auto raw = e.out.get();
      std::printf("rows=%4d skew=%d", rows, int(skew));
      {
        for (int tile : {16, 64, 128, 0}) {
          if (tile == 128 && (!packed || rows < 512)) continue;
          if (tile == 0 && !packed && rows > 17) continue;
          auto op = [&] { e.run(rows, packed, tile); };
          const auto us = timing(rows < 32 ? 18 : 6, op);
          auto dst = e.out.get();
          require(std::equal(dst.begin(), dst.begin() + rows * e.R, raw.begin()),
                  "benchmark bits changed");
          auto n = e.count.get().front();
          const size_t bytes = packed ? e.packer.packed_bytes() : e.packer.bf16_bytes();
          std::printf("  %s_m%d=%8.1fus tiles=%d %.1fGB/s", packed ? "bf12" : "bf16", tile, us, n,
                      double(bytes / e.E) * n / (us * 1e3));
        }
      }
      std::printf("\n");
      std::fflush(stdout);
    }
  }
}

// Model a graph transport that releases its consumer while the message
// still contains poison. Only immutable weights may be read at that point.
__global__ void late_delivery(const B* src, B* dst, int count) {
  dgpp_pdl_wait();
  dgpp_pdl_release();
  if (!threadIdx.x) {
    const auto start = clock64();
    while (clock64() - start < 200000) {
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < count; i += blockDim.x) dst[i] = src[i];
}

template <typename Consumer>
void delayed_input(const B* src, int count, Consumer consume) {
  Device<B> pending(count);
  cudaStream_t stream;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  late_delivery<<<1, 256, 0, stream>>>(src, pending.p, count);
  consume(pending.p, stream);
  DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
  require(pdl::programmatic_edges(graph).converted == 1, "missing early-launch edge");
  DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  DGPP_CUDA_OK(cudaMemsetAsync(pending.p, 0xff, count * sizeof(B), stream));
  DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
  DGPP_CUDA_OK(cudaGraphDestroy(graph));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
}

void test_delayed_products() {
  for (int count : {2, 3}) {
    const int n = count == 3 ? 384 : 768, k = count == 3 ? 3072 : 1536;
    Device<B> x(8 * k), w(n * k);
    x.put(pattern(x.size, 721));
    w.put(pattern(w.size, 214));
    Bf12Companions packer;
    const auto weights = packer.pack_single(w.p, n, k, nullptr);
    for (int rows : {1, 2, 3, 4, 8}) {
      Device<B> out(rows * 768);
      const auto run = [&](B* input, cudaStream_t stream, bool predecode) {
        MmaBf12Problem group[] = {
            {input, weights, out.p}, {input, weights, nullptr}, {input, weights, nullptr}};
        paired_products(group, count, rows, stream, predecode);
      };
      run(x.p, nullptr, false);
      const auto expected = out.get();
      // Both output activations point at the poisoned message. Even the
      // shared expert must wait while the immutable weights are decoded.
      for (bool predecode : {false, true}) {
        if (predecode && (count != 2 || rows > 4)) continue;
        DGPP_CUDA_OK(cudaMemset(out.p, 0xff, out.size * sizeof(B)));
        delayed_input(x.p, rows * k, [&](B* input, cudaStream_t stream) {
          run(input, stream, predecode);
        });
        require(out.get() == expected, "paired projection read an unfinished message");
      }
    }
  }
}

void test_full_hyper(bool decode, bool bench = false) {
  constexpr int H = 3072;
  const int N = decode ? 33 : 1025;
  Device<B> state(4 * N * H), x(N * H), shared(N * H), norm(H), next_norm(H), output(N * H);
  Device<float> fn(H * 32), base(8), scale(2), mixes(N * 8), post(N * 4);
  auto values = pattern(fn.size, 25);
  std::vector<float> weights(fn.size);
  std::transform(values.begin(), values.end(), weights.begin(), [](B v) { return f(v) / 16.f; });
  fn.put(weights);
  base.put({-.8f, -.02f, .4f, .6f, .3f, -.1f, .2f, .05f});
  scale.put({.9f, 1.1f});
  const auto activation = pattern(x.size, 6728);
  x.put(activation);
  Device<B> message(32 * H);
  const auto pack = [&](int n) {
    std::vector<B> owners(message.size);
    for (int r = 0; r < 4; ++r)
      for (int row = 0; row < n; ++row)
        std::copy_n(activation.data() + row * H + r * 768, 768,
                    owners.data() + (r * n + row) * 768);
    message.put(owners);
  };
  shared.put(pattern(shared.size, 4976));
  norm.put(pattern(H, 1654));
  next_norm.put(pattern(H, 8123));
  const Hyper hc{fn.p, base.p, scale.p};
  const auto initial = pattern(state.size, 5448);
  std::vector<float> gates(post.size);
  for (size_t i = 0; i < gates.size(); ++i) gates[i] = 0.2f + (i % 23) * .05f;
  const auto restore = [&] {
    state.put(initial);
    post.put(gates);
    DGPP_CUDA_OK(cudaMemset(output.p, 0, output.size * sizeof(B)));
    DGPP_CUDA_OK(cudaMemset(mixes.p, 0, mixes.size * sizeof(float)));
  };
  const auto snapshot = [&] {
    return
        [&, states = state.get(), outputs = output.get(), after = post.get(), mixed = mixes.get()] {
          require(states == state.get() && outputs == output.get(), "fused iHC BF16 mismatch");
          require(!std::memcmp(after.data(), post.get().data(), after.size() * sizeof(float)) &&
                      !std::memcmp(mixed.data(), mixes.get().data(), mixed.size() * sizeof(float)),
                  "fused iHC coefficient mismatch");
        };
  };
  std::vector<int> widths = {63, 64, 65, N};
  if (decode) {
    widths.resize(N);
    std::iota(widths.begin(), widths.end(), 1);
  }
  for (bool with_shared : {false, true}) {
    const B* input = with_shared ? shared.p : nullptr;
    for (int n : widths) {
      restore();
      const bool fused = expand_collapse(hc, x.p, input, norm.p, next_norm.p, state.p, output.p,
                                         mixes.p, post.p, n, H, 1e-5f, 1e-6f, 2.f, nullptr);
      require(fused == (n <= 32 || n >= 64), "iHC fusion boundary");
      if (input || n > 32)
        require(!expand_collapse(hc, x.p, input, norm.p, next_norm.p, state.p, output.p, mixes.p,
                                 post.p, n, H, 1e-5f, 1e-6f, 2.f, nullptr, true),
                "iHC accepted unsupported gathered input");
      if (!fused) continue;
      const auto compare = snapshot();
      restore();
      expand(x.p, input, norm.p, post.p, state.p, n, H, 1e-5f, nullptr);
      collapse(hc, state.p, next_norm.p, output.p, mixes.p, post.p, n, H, 1e-5f, 1e-6f, 2.f,
               nullptr);
      compare();
      if (decode && !with_shared) {
        pack(n);
        restore();
        require(expand_collapse(hc, message.p, nullptr, norm.p, next_norm.p, state.p, output.p,
                                mixes.p, post.p, n, H, 1e-5f, 1e-6f, 2.f, nullptr, true),
                "missing direct iHC path");
        compare();
        if (n == 1 || n == 8 || n == 32) {
          for (bool direct : {false, true}) {
            restore();
            delayed_input(direct ? message.p : x.p, n * H, [&](B* src, cudaStream_t stream) {
              require(expand_collapse(hc, src, nullptr, norm.p, next_norm.p, state.p, output.p,
                                      mixes.p, post.p, n, H, 1e-5f, 1e-6f, 2.f, stream, direct),
                      "missing iHC consumer");
            });
            compare();
          }
        }
      }
    }
  }
  if (!bench) return;

  // Compare PDL graphs on a hot coefficient tensor, then cycle through
  // 36 MiB of identical weights. The state and post gates carry across
  // all 96 updates in each replay, as they do across decode layers.
  constexpr int steps = 96;
  Device<float> copies(steps * fn.size);
  for (int i = 0; i < steps; ++i)
    DGPP_CUDA_OK(cudaMemcpy(copies.p + i * fn.size, fn.p, fn.size * sizeof(float),
                            cudaMemcpyDeviceToDevice));
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int n : {1, 2, 4, 8, 12, 16, 24, 32}) {
    pack(n);
    const Projections columns(Weights{}, 0, n, stream);
    for (bool rotate : {false, true}) {
      auto run = [&](bool fused, bool direct) {
        restore();
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < steps; ++i) {
          Hyper next = hc;
          if (rotate) next.fn = copies.p + i * fn.size;
          if (!direct) columns.unpack_output(message.p, x.p);
          if (fused) {
            require(expand_collapse(next, direct ? message.p : x.p, nullptr, norm.p, next_norm.p,
                                    state.p, output.p, mixes.p, post.p, n, H, 1e-5f, 1e-6f, 2.f,
                                    stream, direct),
                    "missing iHC decode path");
          } else {
            expand(x.p, nullptr, norm.p, post.p, state.p, n, H, 1e-5f, stream);
            collapse(next, state.p, next_norm.p, output.p, mixes.p, post.p, n, H, 1e-5f, 1e-6f, 2.f,
                     stream);
          }
        }
        DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
        pdl::programmatic_edges(graph);
        DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
        const double us = timing(6, [&] { DGPP_CUDA_OK(cudaGraphLaunch(exec, nullptr)); });
        DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
        DGPP_CUDA_OK(cudaGraphDestroy(graph));
        return us / steps;
      };
      const double control = run(false, false);
      const auto compare = snapshot();
      const double fused = run(true, false);
      compare();
      const double direct = run(true, true);
      compare();
      std::printf("iHC rows=%d rotate=%d separate=%.2fus fused=%.2fus direct=%.2fus\n", n,
                  int(rotate), control, fused, direct);
    }
  }
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
}

void test_residual(bool bench) {
  auto cfg = fixtures();
  const int n = bench ? 2048 : 137;
  const int hidden = cfg.hidden_size = bench ? 3072 : 128;
  const int blocks = (n + kBlock - 1) / kBlock;
  Device<int32_t> ids(blocks * kBlock), table(blocks), req(n), remap(kLookupSize);
  Device<int64_t> pos(n);
  std::vector<int32_t> history(blocks * kBlock), order(blocks), frozen(kLookupSize);
  std::vector<int64_t> coordinates(n);
  for (int i = 0; i < blocks; ++i) order[i] = blocks - 1 - i;
  for (int i = 0; i < n; ++i) {
    int token = i % 73 == 0   ? cfg.engram_pad_id
                : i % 37 == 0 ? kLookupSize + 2
                              : (i * 97 + 101) % kLookupSize;
    history[order[i / kBlock] * kBlock + i % kBlock] = token;
    coordinates[i] = i;
  }
  for (int i = 0; i < kLookupSize; ++i) frozen[i] = (i * 13 + 3) % kLookupSize;
  req.put(std::vector<int32_t>(n, 0));
  table.put(order);
  pos.put(coordinates);
  ids.put(history);
  remap.put(frozen);
  const TokenPages pages{ids.p, table.p, blocks, req.p, pos.p};
  const auto& v = cfg.engram_vocab[1];
  const int vocab = std::accumulate(v.begin(), v.end(), 0);
  Device<B> embeddings(vocab * 96), ones(hidden), zeros(hidden), result(n * kEngramWidth);
  std::vector<B> values(embeddings.size);
  for (int i = 0; i < vocab; ++i)
    for (int j = 0; j < 96; ++j) values[i * 96 + j] = bf(i & (1 << (j % 12)) ? -1.f : 1.f);
  embeddings.put(values);
  ones.put(std::vector<B>(hidden, bf(1.f)));
  zeros.put(std::vector<B>(hidden));
  Weights w;
  auto add = [&](const std::string& name, const void* p) {
    w.addresses["engram_layer." + name] = static_cast<const uint8_t*>(p);
  };
  add("lookup_table", remap.p);
  for (int i = 0; i < 16; ++i)
    add("lookup_per_head_norms." + std::to_string(i) + ".weight", ones.p);
  const std::string name = "multi_head_embedding.embedding.weight";
  // Two and three token hashes, including two page crossings and
  // the checkpoint's fallback for IDs past the frozen remap.
  const int64_t mult[] = {62749575316035, 30426722171175, 18574837598557};
  for (int rank = 0; !bench && rank < 4; ++rank) {
    const int base = std::accumulate(v.begin(), v.begin() + 4 * rank, 0);
    const int limit = std::accumulate(v.begin(), v.begin() + 4 * rank + 4, 0);
    add(name, embeddings.p + base * 96);
    lookup(cfg, w, 1, rank, 4, pages, result.p, n, nullptr);
    auto out = result.get();
    for (int row = 0; row < std::min(137, n); ++row) {
      int offset = 0;
      for (int h = 0; h < 16; ++h) {
        int64_t hash = 0;
        for (int d = 0; d < 2 + (h >= 8); ++d) {
          int i = row - d;
          int token = i < 0 ? cfg.engram_pad_id : history[order[i / kBlock] * kBlock + i % kBlock];
          hash ^= mult[d] * frozen[token >= kLookupSize ? cfg.engram_pad_id : token];
        }
        for (int j = 0; j < 96; ++j) {
          B wanted = h / 4 == rank ? values[(offset + hash % v[h]) * 96 + j] : 0;
          require(out[(row * 16 + h) * 96 + j] == wanted, "Engram hash, norm or TP heads");
        }
        offset += v[h];
      }
    }
    Bf12Companions packer;
    auto key = "engram_layer." + name;
    w.packed[key] = packer.pack_single(embeddings.p + base * 96, limit - base, 96, nullptr);
    w.addresses.erase(key);
    lookup(cfg, w, 1, rank, 4, pages, result.p, n, nullptr);
    require(out == result.get(), "BF12 Engram changed bits");
    w.packed.erase(key);
  }
  Device<B> residual(size_t(n) * hidden * 4), mixed(n * hidden);
  Device<float> fn(hidden * 32), base(8), scale(2), mixes(n * 8), post(n * 4),
      projected(size_t(n) * hidden * 5);
  fn.put(std::vector<float>(fn.size));
  base.put(std::vector<float>(8));
  scale.put(std::vector<float>(2, 1.f));
  const Hyper hc{fn.p, base.p, scale.p};
  residual.put(std::vector<B>(residual.size, bf(1)));
  const auto hyper = [&](int rows) {
    collapse(hc, residual.p, ones.p, mixed.p, mixes.p, post.p, rows, hidden, 1e-5f, 1e-6f, 2.f,
             nullptr);
    expand(mixed.p, nullptr, ones.p, post.p, residual.p, rows, hidden, 1e-5f, nullptr);
  };
  hyper(n);
  for (auto x : residual.get()) require(x == bf(2), "iHC collapse/expand");
  add("value_proj.bias", zeros.p);
  add("unified_pre_gamma", ones.p);
  for (int k = 0; k < 4; ++k) {
    const auto j = std::to_string(k);
    add("key_projs." + j + ".bias", zeros.p);
    add("norm_key." + j + ".weight", ones.p);
    add("norm_query." + j + ".weight", ones.p);
    add("unified_per_hc_scales." + j, zeros.p);
  }
  projected.put(std::vector<float>(projected.size, 1.f));
  inject(cfg, w, pages, projected.p, residual.p, n, nullptr);
  auto states = residual.get();
  const float gate = q(1.f / (1.f + std::exp(-q(std::sqrt(q(std::sqrt(float(hidden))))))));
  for (int i = 0; i < n; ++i) {
    const B expected = bf(i % 73 == 0 ? 2.f : 2.f + gate);
    for (int j = 0; j < 4 * hidden; ++j)
      require(states[i * 4 * hidden + j] == expected, "Engram inject gate or pad mask");
  }
  // Compare the fused eight-output prefill gate with the single-row
  // parallel output grid, using nonzero weights and distinct streams.
  auto nonzero = pattern(fn.size, 167);
  std::vector<float> weights(fn.size);
  std::transform(nonzero.begin(), nonzero.end(), weights.begin(), [](B v) { return f(v); });
  fn.put(weights);
  residual.put(pattern(residual.size, 781));
  auto read = [&](int rows) {
    collapse(hc, residual.p, ones.p, mixed.p, mixes.p, post.p, rows, hidden, 1e-5f, 1e-6f, 2.f,
             nullptr);
  };
  read(n);
  auto wide = mixes.get();
  auto output = mixed.get();
  read(1);
  auto narrow = mixes.get();
  require(std::equal(wide.begin(), wide.begin() + 8, narrow.begin()),
          "batched iHC gates changed bits");
  auto alone = mixed.get();
  require(std::equal(output.begin(), output.begin() + hidden, alone.begin()),
          "batched iHC residual changed bits");
  if (!bench) return;
  add(name, embeddings.p);
  Bf12Companions packer;
  const auto packed = packer.pack_single(embeddings.p, vocab, 96, nullptr);
  for (int rows : {1, 8, 16, 32, 63, 64, 95, 96, 128, 512, 2048}) {
    const auto hc_us = timing(20, [&] { hyper(rows); });
    const auto inject_us =
        timing(20, [&] { inject(cfg, w, pages, projected.p, residual.p, rows, nullptr); });
    const auto read = [&] { lookup(cfg, w, 1, 0, 4, pages, result.p, rows, nullptr); };
    if (bf16_residency() != Bf16Residency::Checkpoint) w.packed["engram_layer." + name] = packed;
    const auto packed_us = timing(20, read);
    w.packed.clear();
    std::printf("rows=%d iHC=%.1fus inject=%.1fus lookup=%.1fus\n", rows, hc_us, inject_us,
                packed_us);
  }
}

void test_images() {
  namespace fs = std::filesystem;
  char path[] = "/tmp/dgpp-hy41-loader-XXXXXX";
  require(::mkdtemp(path) != nullptr, "unable to create a temporary checkpoint");
  struct Scratch {
    fs::path root;
    ~Scratch() {
      std::error_code ec;
      fs::remove_all(root, ec);
    }
  } scratch{path};
  auto c = fixtures();
  c.dfly_layers = {1};
  c.dfly_intermediate_size = 256;
  c.dfly_correction_size = 128;
  c.dfly_depth = 7;
  // A rank-local table slightly longer than one 32 MiB input chunk.
  // Only its short final chunk has a high fraction of raw rows. The
  // complete matrix fits comfortably, as in the first routed layer.
  const bool check_tail = bf16_residency() != Bf16Residency::Checkpoint;
  if (check_tail) c.engram_vocab[1].back() += (32u << 20) / 192;
  size_t table_end = 0;
  // The source contains both sets irrespective of the runtime depth.
  std::string header = "{";
  size_t bytes = 0;
  for (const auto& b : bindings(c, 0, 1)) {
    if (bytes) header += ",";
    header +=
        "\"" + b.name + "\":{\"dtype\":\"" + std::string(dtype_name(b.dtype)) + "\",\"shape\":[";
    for (size_t i = 0; i < b.shape.size(); ++i)
      header += (i ? "," : "") + std::to_string(b.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(bytes) + "," +
              std::to_string(bytes + b.bytes) + "]}";
    bytes += b.bytes;
    if (b.name.ends_with("multi_head_embedding.embedding.weight")) table_end = bytes / sizeof(B);
  }
  header += "}";
  header.append((8 - header.size() % 8) % 8, ' ');
  const uint64_t length = header.size();
  const auto source = scratch.root / "model.safetensors";
  {
    std::ofstream out(source, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&length), sizeof(length));
    out << header;
    std::vector<B> payload(bytes / 2, bf(1.f));
    if (check_tail) {
      require(table_end >= 200 * 96, "missing chunked table");
      for (size_t i = 0; i < 200 * 96; ++i)
        payload[table_end - 200 * 96 + i] = B((1 + i % 96) << 7);
    }
    out.write(reinterpret_cast<const char*>(payload.data()), bytes);
    out.close();
    require(out.good(), "unable to write image-test fixture");
  }
  const auto cache = scratch.root / "images";
  Hy41LayerStream::set_resident_image_dir(cache.string());
  auto load = [&](int depth, bool target_hit, bool draft_hit) {
    Hy41LayerStream::LoadReport stats;
    c.dfly_depth = depth;
    auto layers = Hy41LayerStream::load(c, path, 3, 4, &stats);
    require(
        stats.target_chunks > 0 && stats.target_restored == (target_hit ? stats.target_chunks : 0),
        "target restore count on DFly toggle");
    require((stats.draft_chunks > 0) == (depth > 0) &&
                stats.draft_restored == (draft_hit ? stats.draft_chunks : 0),
            "draft restore count");
    require(stats.bytes <= resident_bytes(c, 3, 4), "resident weight plan");
    if (check_tail) {
      auto table = layers[1].companion("engram_layer.multi_head_embedding.embedding.weight");
      require(table.packed && table.n > 200, "missing packed table");
      uint32_t last = 0;
      DGPP_CUDA_OK(cudaMemcpy(&last, table.rows + 2 * (table.n - 1) + 1, sizeof(last),
                              cudaMemcpyDeviceToHost));
      require(last == (kBf12RawRow | 199u), "incorrect final-chunk row offset");
    }
    require(layers.front().raw("mlp.down_proj.weight") &&
                !layers.front().companion("mlp.down_proj.weight").packed,
            "dense first-layer outliers must have a single native copy");
    require(bool(layers.back().raw("model.dfly_layers.logit_correction.slot_scale")) == (depth > 0),
            "unexpected draft globals");
    for (auto tensor :
         {"model.norm.weight", "model.dfly_layers.0.self_attn.learnable_sink_param"}) {
      if (!depth && std::string(tensor).starts_with("model.dfly_layers.")) continue;
      B value = 0;
      DGPP_CUDA_OK(
          cudaMemcpy(&value, layers.back()[tensor], sizeof(value), cudaMemcpyDeviceToHost));
      require(value == bf(1.f), "cache contents after DFly toggle");
    }
    std::printf("depth=%d target=%d/%d draft=%d/%d\n", depth, stats.target_restored,
                stats.target_chunks, stats.draft_restored, stats.draft_chunks);
  };
  load(0, false, false);
  load(2, true, false);
  load(7, true, true);
  load(0, true, false);
  int images = 0;
  for (const auto& entry : fs::directory_iterator(cache))
    images += entry.path().extension() == ".img";
  require(images == 2, "DFly depth created an extra target image");
  // Reusing a shape with a revised source must invalidate both images.
  {
    std::fstream revise(source, std::ios::binary | std::ios::in | std::ios::out);
    revise.seekp(8 + length);
    const auto value = bf(2.f);
    revise.write(reinterpret_cast<const char*>(&value), sizeof(value));
    require(revise.good(), "cannot revise fixture payload");
  }
  load(1, false, false);
  Hy41LayerStream::set_resident_image_dir("");
}

// Replay both tile shapes with a skewed route distribution, inactive
// requests, a second tile for one expert, and independent NumPy products.
// The tiny checkpoint has K=128, for which the tile permutation is
// identity. Exercise every real shard shape against the raw grouped path.
void test_expert_pack(int inter) {
  constexpr int latent = 1536, rows = 7;
  const int elements = latent * inter;
  std::mt19937 rng(1024);
  auto fill = [&](Device<uint8_t>& buffer, int mask) {
    std::vector<uint8_t> bytes(buffer.size);
    for (auto& b : bytes) b = rng() & mask;
    buffer.put(bytes);
  };
  Device<uint8_t> codes(6 * elements / 2), scales(6 * elements / 16);
  Device<uint8_t> x(rows * latent / 2), xs(rows * latent / 16);
  fill(codes, 255);
  fill(scales, 63);
  fill(x, 255);
  fill(xs, 63);
  Device<float> gs(rows);
  gs.put({1.f, .5f, .25f, .125f, 2.f, 4.f, 8.f});
  std::vector<MoeExpertView> host;
  for (int j = 0; j < 6; ++j)
    host.push_back({codes.p + j * elements / 2, nullptr, scales.p + j * elements / 16, gs.p + j});
  Device<MoeExpertView> views(6);
  views.put(host);
  Device<MoeSegment> segments(2);
  segments.put({{0, 3, 1}, {3, 4, 0}});
  Device<MoeTile> tiles(2);
  tiles.put({{0, 0}, {1, 0}});
  Device<int32_t> count(1), gather(rows);
  count.put({2});
  gather.put({4, 1, 0, 2, 6, 5, 3});
  Device<B> reference(rows * 2 * inter), pair(reference.size);
  Device<float> expected(rows * latent), down(expected.size);
  for (int j = 0; j < 2; ++j)
    launch_moe_grouped_w4a4_bf16(x.p, xs.p, gs.p, gather.p, segments.p, 2, 4, views.p, j,
                                  reference.p + j * inter, 2 * inter, inter, latent, nullptr);
  launch_moe_grouped_w4a4_f32(x.p, xs.p, gs.p, nullptr, segments.p, 2, 4, views.p, 2, expected.p,
                              latent, latent, inter, nullptr);
  pack_tiled_w4a4_experts(codes.p, scales.p, 2, inter, latent, nullptr);
  for (int height : {16, 128}) {
    const MoeW4a4Tiles list{segments.p, tiles.p, count.p, 2, height};
    DGPP_CUDA_OK(cudaMemset(pair.p, 0, pair.size * sizeof(B)));
    DGPP_CUDA_OK(cudaMemset(down.p, 0, down.size * sizeof(float)));
    launch_moe_tiled_w4a4_gate_up(x.p, xs.p, gs.p, gather.p, list, views.p, pair.p, inter, latent,
                                  nullptr);
    launch_moe_tiled_w4a4_down(x.p, xs.p, gs.p, list, views.p, down.p, latent, inter, nullptr);
    require(reference.get() == pair.get(), "packed gate/up disagrees with raw weights");
    require(expected.get() == down.get(), "packed down disagrees with raw weights");
  }
}

void test_nvfp4_routes(const std::string& dir, bool expanded) {
  const auto c = Hy41TextConfig::from_json_file(dir + "/config.json");
  const auto layers = Hy41LayerStream::load(c, dir, 0, 1);
  const auto& w = layers.at(1);
  constexpr int N = 155, R = 128, I = 128;
  const int T = expanded ? 8192 : N, E = expanded ? 512 : 16, K = expanded ? 16 : 4;
  // Replicate the fixture experts in 32 banks. Four nonzero coefficients
  // reproduce NumPy's answer, with the remaining 12 routes exercising the
  // production mask builder across all 512 expert IDs.
  Device<MoeExpertView> views(3 * E);
  for (int e = 0; e < E; e += 16)
    DGPP_CUDA_OK(cudaMemcpy(views.p + 3 * e, w.expert_views, 48 * sizeof(MoeExpertView),
                            cudaMemcpyDeviceToDevice));
  MoeConfig cfg;
  cfg.inter = I;
  cfg.n_experts = E;
  cfg.top_k = K;
  cfg.swiglu_limit = c.swiglu_limit;
  Device<int64_t> pos(T);
  Device<int32_t> ids(T * K), gather(T * (K + 1)), slot(T * K), count(1);
  Device<float> weights(T * K), partial(T * K * R);
  Device<MoeSegment> segments(E + 1);
  Device<MoeTile> tiles(tile_capacity(T, E, K));
  Device<B> x(T * R), act(T * K * I), out(T * R);
  std::vector<int64_t> positions(T);
  std::vector<int32_t> experts(T * K);
  std::vector<float> coeff(T * K), expected(N * R);
  std::vector<B> input(T * R);
  for (int row = 0; row < T; ++row) {
    const int sample = row % N, bank = expanded ? (row % 3 ? 31 : row % 32) : 0;
    positions[row] = sample % 19 == 3 ? -1 : row;
    for (int i = 0; i < R; ++i)
      input[row * R + i] = bf(float((sample * 5 + i * 13 + sample * i) % 67 - 33) / 8);
    for (int j = 0; j < K; ++j) {
      if (j < 4) {
        experts[row * K + j] = bank * 16 + (sample % 11 ? 3 - j : (sample * 7 + j * 3) % 16);
        coeff[row * K + j] = float(4 - j) / 8;
      } else {
        experts[row * K + j] = (bank + j - 3) % 32 * 16 + (j * 7 + row * 13) % 16;
      }
    }
  }
  pos.put(positions);
  ids.put(experts);
  weights.put(coeff);
  x.put(input);
  std::ifstream reference(dir + "/routes.bin", std::ios::binary);
  reference.read(reinterpret_cast<char*>(expected.data()), expected.size() * sizeof(float));
  require(reference.good(), "missing NVFP4 route reference");
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int rows : {1, 4, 13, 16, 17, 63, 64, N, 511, 512, 8192}) {
    if (rows > T) continue;
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    routed_nvfp4(cfg, R, pos.p, ids.p, weights.p, views.p, w.moe.act_scales_dev, x.p, out.p,
                 {gather.p, slot.p, segments.p, tiles.p, count.p}, act.p, partial.p, rows, stream);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    std::vector<B> got(rows * R);
    DGPP_CUDA_OK(cudaMemcpy(got.data(), out.p, got.size() * sizeof(B), cudaMemcpyDeviceToHost));
    double delta = 0, norm = 0;
    for (int i = 0; i < rows * R; ++i) {
      const double want = expected[i % (N * R)];
      delta += std::pow(double(bf16_bits_to_float(got[i])) - want, 2);
      norm += want * want;
    }
    std::printf("NVFP4 %d rows, routed relative L2 %.8g\n", rows, std::sqrt(delta / norm));
    require(delta == 0 && norm > 0, "routed NVFP4 mismatch");
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
  }
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
}

void load_only(int argc, char** argv) {
  require(argc == 6 || argc == 7, "use --load checkpoint resident_dir rank world [draft_depth]");
  auto cfg = Hy41TextConfig::from_json_file(std::string(argv[2]) + "/config.json");
  const int rank = std::stoi(argv[4]), world = std::stoi(argv[5]);
  const int depth = argc == 7 ? std::stoi(argv[6]) : 0;
  if (depth) cfg.enable_dfly(depth);
  Hy41LayerStream::set_resident_image_dir(argv[3]);
  Hy41LayerStream::LoadReport stats;
  const auto start = std::chrono::steady_clock::now();
  const auto model = Hy41LayerStream::load(cfg, argv[2], rank, world, &stats);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::printf(
      "rank=%d world=%d depth=%d layers=%zu resident=%zu target_hits=%d/%d draft_hits=%d/%d "
      "seconds=%.3f\n",
      rank, world, depth, model.size() - 1, stats.bytes, stats.target_restored, stats.target_chunks,
      stats.draft_restored, stats.draft_chunks, seconds);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--nvfp4") {
      for (int inter : {384, 768, 1536}) test_expert_pack(inter);
      test_nvfp4_routes(argv[2], false);
      test_nvfp4_routes(argv[2], true);
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--load") {
      load_only(argc, argv);
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--gate-up") {
      bench_gate_up();
      bench_keys();
      return 0;
    }
    test_placement();
    test_nvfp4_placement();
    if (argc == 1 || std::string(argv[1]) == "--images") {
      test_images();
      if (argc > 1) return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--host") return 0;
    if (argc == 2 && std::string(argv[1]) == "--ihc-decode") {
      test_full_hyper(true, true);
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--ihc") {
      test_residual(true);
      return 0;
    }
    require(argc == 1 || std::string(argv[1]) == "--bench",
            "use --host, --images, --load, --ihc, --ihc-decode, --gate-up or --bench");
    test_residual(argc > 1 && std::string(argv[1]) == "--bench");
    if (argc > 1 && std::string(argv[1]) == "--bench") {
      require(argc == 2 || argc == 4, "use --bench [gate_slice down_slice]");
      bench_experts(argc > 2 ? argv[2] : nullptr, argc > 2 ? argv[3] : nullptr);
    } else
      test_experts();
    test_boundary_reads();
    test_delayed_products();
    test_full_hyper(true);
    test_full_hyper(false);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Hy4.1 kernel test failed: %s\n", e.what());
    return 1;
  }
}
