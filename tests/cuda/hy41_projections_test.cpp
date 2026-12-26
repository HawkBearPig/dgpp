#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_launch.hpp"
#include "models/hy41/attention.hpp"
#include "models/hy41/kernels.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/projections.hpp"

#ifdef DGPP_HY41_STAGED_OUTPUT
extern "C" bool hy41_stage_output(cudaKernelNodeParams*, int, const void**);
extern "C" void hy41_hybrid_output(cudaKernelNodeParams*, bool);
#endif

namespace {
using namespace dgpp;
using namespace dgpp::hy41;

constexpr int H = 3072, R = 1536;

struct Buffer {
  DeviceStorage storage;
  B* data;
  explicit Buffer(int count)
      : storage(allocate(count * sizeof(B))), data(reinterpret_cast<B*>(storage.get())) {}

  std::vector<B> read(int count) const {
    std::vector<B> result(count);
    DGPP_CUDA_OK(cudaMemcpy(result.data(), data, count * sizeof(B), cudaMemcpyDeviceToHost));
    return result;
  }

  void fill(int n, int k, uint32_t seed, bool matrix) {
    std::vector<B> host(n * k);
    for (B& x : host) {
      seed = seed * 1664525u + 1013904223u;
      x = float_to_bf16_bits((int(seed >> 24) - 127.5f) / 1024.f);
    }
    if (matrix) {
      // Force a raw row at the start of every rank slice, and sparse
      // escapes on both sides of its boundary.
      for (int row = 0; row < n; row += n / 4)
        for (int j = 0; j < k; ++j)
          host[row * k + j] = float_to_bf16_bits(std::ldexp(1.f, -2 - j % 110));
      for (int i = 2 * k - 1; i < n * k; i += 7901) host[i] = float_to_bf16_bits(0x1p-32f);
      // Several large sparse escapes in one vector, in both halves
      // of words, on each side of the register/tail boundary.
      if (n == H && k == R)
        for (int row = 2; row < n; row += n / 4)
          for (int col : {0, 1, 3, 7, 1022, 1023, 1024, 1025, 1027, 1534, 1535})
            host[row * k + col] = float_to_bf16_bits(col & 1 ? -0x1.1p16f : 0x1.3p16f);
    }
    DGPP_CUDA_OK(cudaMemcpy(data, host.data(), n * k * sizeof(B), cudaMemcpyHostToDevice));
  }
};

#ifdef DGPP_HY41_TILES
extern "C" void hy41_tile_fixture(const MmaBf12Problem*, int, int, int, bool);

void check_tiles() {
  // Low Q/KV, gate, high query, output and the three feed-forward
  // matrices. The reference uses the original uncompressed weights.
  const int widths[][3] = {{256, 144}, {4096}, {4096}, {3072}, {384, 384, 384}};
  for (int kind = 1; kind <= 5; ++kind) {
    const int k = kind == 3 ? 1024 : kind == 4 ? 4096 : 3072;
    Buffer x(4 * k), result(4 * 4096), gold(4 * 4096), gate(4 * 384), up(4 * 384);
    x.fill(4, k, 1327, false);
    Bf12Companions packer;
    std::vector<Buffer> raw;
    std::vector<MmaBf12Problem> products;
    for (int n : widths[kind - 1]) {
      if (!n) break;
      auto& w = raw.emplace_back(n * k);
      w.fill(n, k, 133 + int(raw.size()), true);
      products.push_back({x.data, packer.pack_single(w.data, n, k, nullptr), result.data});
    }
    for (int rows = 1; rows <= 4; ++rows) {
      int count = 0;
      for (size_t j = 0; j < raw.size(); ++j) {
        int n = widths[kind - 1][j];
        B* out = gold.data + count;
        if (kind == 5 && j) out = j == 1 ? gate.data : up.data;
        if (kind == 1 && j) products[j].out = result.data + count;
        launch_mma_gemv_bf16_bf16(x.data, k, raw[j].data, out, rows, n, k, n, nullptr);
        if (kind != 5 || j != 2) count += rows * n;
      }
      if (kind == 5)
        launch_moe_swiglu_clamp(gate.data, up.data, gold.data + rows * 384, rows * 384,
                                std::numeric_limits<float>::infinity(), nullptr);
      const auto expected = gold.read(count);
      for (int slim = 0; slim <= int(kind == 2); ++slim) {
        DGPP_CUDA_OK(cudaMemset(result.data, 0xff, count * sizeof(B)));
        hy41_tile_fixture(products.data(), int(products.size()), rows, kind, slim != 0);
        if (result.read(count) != expected)
          throw std::runtime_error("wrong bits for tiled product " + std::to_string(kind));
      }
    }
  }
}
#endif

struct Gather : BoundaryReducer {
  int calls = 0;
  B* message;
  int width;
  void reduce(B*, int, int) override { throw std::runtime_error("unexpected reduction"); }
  bool can_gather_quarters() const override { return true; }
  bool token_partition(B* p, int ranks, int n, bool gather) override {
    ++calls;
    return gather && ranks == 4 && n == width && p == message;
  }
};

// DFly uses a pair of whole output quarters on the concatenated
// embedding/hidden input. Its dense layer has a wider local output.
void check_draft_products(int n, int k, int count) {
  constexpr int rows = 8;
  Buffer x(9 * k), a(n * k), b(n * k), y(9 * n), z(9 * n);
  x.fill(9, k, 733, false);
  a.fill(n, k, 421, true);
  b.fill(n, k, 125, true);
  Bf12Companions packer;
  const MmaBf12Problem pair[] = {{x.data, packer.pack_single(a.data, n, k, nullptr), y.data},
                                 {x.data, packer.pack_single(b.data, n, k, nullptr), z.data}};
  launch_mma_gemv_bf16_bf16(x.data, k, a.data, y.data, rows, n, k, n, nullptr);
  launch_mma_gemv_bf16_bf16(x.data, k, b.data, z.data, rows, n, k, n, nullptr);
  const auto first = y.read(rows * n), second = z.read(rows * n);
  for (int m : {1, 3, 7, 8}) {
    DGPP_CUDA_OK(cudaMemset(y.data, 0xff, rows * n * sizeof(B)));
    DGPP_CUDA_OK(cudaMemset(z.data, 0xff, rows * n * sizeof(B)));
    if (!narrow_products(pair, count, m, nullptr))
      throw std::runtime_error("Hy4.1: packed draft projection refused");
    const auto u = y.read(m * n), v = z.read(m * n);
    if (!std::equal(u.begin(), u.end(), first.begin()) ||
        (count == 2 && !std::equal(v.begin(), v.end(), second.begin())))
      throw std::runtime_error("Hy4.1: draft projection changed bits");
  }
  if (narrow_products(pair, 2, 9, nullptr))
    throw std::runtime_error("Hy4.1: accepted wide draft projection");
}

void check_engram() {
  constexpr int cap = 32;
  Hy41TextConfig cfg;
  cfg.hidden_size = H;
  Buffer x(cap * R), base(4 * cap * H), res(4 * cap * H), message(H * cap), raw(5 * H * R),
      side(18 * H);
  auto storage = allocate(5 * cap * H * sizeof(float));
  auto* products = reinterpret_cast<float*>(storage.get());
  x.fill(cap, R, 763, false);
  base.fill(4 * cap, H, 126, false);
  side.fill(18, H, 888, false);
  Weights w;
  Bf12Companions packer;
  for (int j = 0; j < 5; ++j) {
    const auto name = j ? "key_projs." + std::to_string(j - 1) + ".weight" : "value_proj.weight";
    Buffer weight(H * R);
    weight.fill(H, R, 314 + j, true);
    w.packed["engram_layer." + name] = packer.pack_single(weight.data, H, R, nullptr);
    DGPP_CUDA_OK(
        cudaMemcpy(raw.data + j * H * R, weight.data, H * R * sizeof(B), cudaMemcpyDeviceToDevice));
  }
  int offset = 0;
  auto bind = [&](const std::string& name) {
    w.addresses["engram_layer." + name] = reinterpret_cast<const uint8_t*>(side.data + offset);
    offset += H;
  };
  bind("value_proj.bias");
  bind("unified_pre_gamma");
  for (int i = 0; i < 4; i++) {
    auto j = std::to_string(i);
    bind("key_projs." + j + ".bias");
    bind("norm_key." + j + ".weight");
    bind("norm_query." + j + ".weight");
    bind("unified_per_hc_scales." + j);
  }
  int32_t ids[kBlock] = {11, 17, cfg.engram_pad_id, 33, cfg.image_token_id, cfg.video_token_id};
  int64_t positions[cap];
  for (int i = 0; i < cap; ++i) positions[i] = i == 6 ? -1 : i;
  auto tokens = allocate(sizeof(ids)), pos = allocate(sizeof(positions)),
       zero = allocate(cap * sizeof(int32_t));
  DGPP_CUDA_OK(cudaMemcpy(tokens.get(), ids, sizeof(ids), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(pos.get(), positions, sizeof(positions), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemset(zero.get(), 0, cap * sizeof(int32_t)));
  auto* zeros = reinterpret_cast<int32_t*>(zero.get());
  TokenPages pages{reinterpret_cast<int32_t*>(tokens.get()), zeros, 1, zeros,
                   reinterpret_cast<int64_t*>(pos.get())};
  Gather bus;
  bus.message = message.data;
  for (int m : {1, 4, 8, 9, 16, 32, 33}) {
    bus.width = m * H / 4;
    auto run = [&](int rank) {
      return split_engram(cfg, w, pages, x.data, products, res.data, message.data, bus, m, rank,
                          nullptr);
    };
    if (m > cap) {
      if (run(0)) throw std::runtime_error("oversized Engram gather accepted");
      continue;
    }
    auto reset = [&] {
      DGPP_CUDA_OK(
          cudaMemcpy(res.data, base.data, 4 * m * H * sizeof(B), cudaMemcpyDeviceToDevice));
    };
    reset();
    for (int j = 0; j < 5; ++j)
      launch_mma_gemv_bf16_f32(x.data, R, raw.data + j * H * R, products + j * m * H, m, H, R, H,
                               nullptr);
    inject(cfg, w, pages, products, res.data, m, nullptr);
    const auto want = res.read(4 * m * H);
    // Fill each owner's part in turn. Once all four are present, verify
    // the exact residual on every owner, including the replicated tail.
    DGPP_CUDA_OK(cudaMemset(message.data, 0, m * H * sizeof(B)));
    for (int i = 0; i < 7; ++i) {
      reset();
      const int rank = i % 4;
      DGPP_CUDA_OK(cudaMemset(message.data + rank * bus.width, 0xff, bus.width * sizeof(B)));
      if (!run(rank)) throw std::runtime_error("packed Engram projection refused");
      if (i >= 3 && res.read(4 * m * H) != want)
        throw std::runtime_error("sharded Engram changed bits");
    }
  }
  if (bus.calls != 42) throw std::runtime_error("missing Engram gather");
}

void check_attention(bool indexed) {
  constexpr int cap = 32;
  const int gw = indexed ? 2048 : 4096;
  Buffer x(H * cap), q(1024 * cap), kv(576 * cap), keys(128 * cap), scores(16 * cap),
      gate(gw * cap);
  Buffer message(1728 * cap);
  x.fill(cap, H, 419, false);
  Bf12Companions packer;
  Weights layer;
  auto matrix = [&](const char* name, Buffer& output, int n) {
    Buffer w(n * H);
    w.fill(n, H, n + 127, n >= 32);
    layer.packed[name] = packer.pack_single(w.data, n, H, nullptr);
    launch_mma_gemv_bf16_bf16(x.data, H, w.data, output.data, cap, n, H, n, nullptr);
    return output.read(n * cap);
  };
  const auto want_q = matrix("self_attn.q_a_proj.weight", q, 1024);
  const auto want_kv = matrix("self_attn.kv_a_proj_with_mqa.weight", kv, 576);
  const auto want_gate = matrix("self_attn.linear_gate.weight", gate, gw);
  const int kv_elements = (gw / 256) * (192 + 256) * 512;
  Buffer kv_b(kv_elements);
  DGPP_CUDA_OK(cudaMemset(kv_b.data, 0x42, kv_elements * sizeof(B)));
  layer.addresses["self_attn.kv_b_proj.weight"] = reinterpret_cast<const uint8_t*>(kv_b.data);
  std::vector<B> want_keys, want_scores;
  if (indexed) {
    want_keys = matrix("self_attn.compressed_indexer.token_key_projection.weight", keys, 128);
    want_scores = matrix("self_attn.compressed_indexer.head_weight_projection.weight", scores, 16);
  }
  cudaStream_t stream, side;
  cudaEvent_t ready, done;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  Gather bus;
  bus.message = message.data;
  for (int m : {1, 4, 8, 9, 16, 17, 24, 32}) {
    bus.width = m * (indexed ? 432 : 400);
    // Supply the peer parts before every call and poison the owner's
    // segment. The gather stub checks the message geometry.
    std::vector<B> peer;
    for (int rank = 0; rank < 4; ++rank) {
      auto append = [&](const auto& values, int count) {
        for (int row = 0; row < m; ++row) {
          const B* p = values.data() + (4 * row + rank) * count;
          peer.insert(peer.end(), p, p + count);
        }
      };
      append(want_q, 256);
      append(want_kv, 144);
      if (indexed) append(want_keys, 32);
    }
    for (int rank = 0; rank < 4; ++rank) {
      std::vector<cudaGraphNode_t> completion;
      BoundaryRead reader{completion};
      const bool capture = m == 4;
      const AttentionGather a{bus, message.data, rank, side, ready, done, nullptr, nullptr,
                              capture ? &reader : nullptr};
      DGPP_CUDA_OK(cudaMemcpyAsync(message.data, peer.data(), peer.size() * sizeof(B),
                                   cudaMemcpyHostToDevice, stream));
      DGPP_CUDA_OK(
          cudaMemsetAsync(message.data + rank * bus.width, 0xff, bus.width * sizeof(B), stream));
      auto clear = [&](Buffer& d, int width) {
        DGPP_CUDA_OK(cudaMemsetAsync(d.data, 0xff, width * m * sizeof(B), stream));
      };
      clear(q, 1024);
      clear(kv, 576);
      clear(keys, 128);
      clear(scores, 16);
      clear(gate, gw);
      if (capture) DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      const bool active = a.begin(layer, x.data, m, gw, q.data, kv.data,
                                  indexed ? keys.data : nullptr, scores.data, gate.data, stream,
                                  kv_elements * sizeof(B));
      if (active) a.join(stream);
      if (capture) {
        reader.join(stream);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
        if (completion.size() != 1) throw std::runtime_error("missing KV-B read");
        DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
        DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
        DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
        DGPP_CUDA_OK(cudaGraphDestroy(graph));
      }
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      if (!active) throw std::runtime_error("attention quarter dispatch");
      auto compare = [&](const Buffer& d, const auto& expected) {
        const auto actual = d.read(int(expected.size() / cap) * m);
        if (!std::equal(actual.begin(), actual.end(), expected.begin()))
          throw std::runtime_error("attention quarter mismatch");
      };
      compare(q, want_q);
      compare(kv, want_kv);
      compare(gate, want_gate);
      if (indexed) {
        compare(keys, want_keys);
        compare(scores, want_scores);
      }
    }
  }
  if (bus.calls != 32) throw std::runtime_error("missing attention gather");
  DGPP_CUDA_OK(cudaEventDestroy(ready));
  DGPP_CUDA_OK(cudaEventDestroy(done));
  DGPP_CUDA_OK(cudaStreamDestroy(side));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
}
}  // namespace

int main() {
#ifdef DGPP_HY41_TILES
  check_tiles();
#endif
  check_draft_products(768, 2 * H, 2);
  check_draft_products(2304, H, 2);
  check_draft_products(128, H, 1);
  check_engram();
  check_attention(false);
  check_attention(true);
  constexpr const char* names[] = {
      "mlp.routed_expert_down_proj.weight", "mlp.shared_experts.gate_proj.weight",
      "mlp.shared_experts.up_proj.weight", "mlp.routed_expert_up_proj.weight",
      "mlp.shared_experts.down_proj.weight"};
  Buffer raw(5 * H * R);
  Weights layer;
  Bf12Companions packer;
  for (int j = 0; j < 5; ++j) {
    int n = j < 3 ? R : H, k = j < 3 ? H : R;
    Buffer weight(n * k);
    weight.fill(n, k, 985 + j, true);
    layer.packed[names[j]] = packer.pack_single(weight.data, n, k, nullptr);
    DGPP_CUDA_OK(
        cudaMemcpy(raw.data + j * H * R, weight.data, n * k * sizeof(B), cudaMemcpyDeviceToDevice));
  }
  constexpr int capacity = 32;
  Buffer x(H * capacity), latent(R * capacity), activation(R * capacity), gate(R * capacity),
      up(R * capacity), y(H * capacity), shared(H * capacity), message(H * capacity);
  x.fill(capacity, H, 33, false);
  if (Projections(layer, 0, capacity + 1, nullptr).supported(x.data) ||
      Projections(Weights{}, 0, 1, nullptr).supported(x.data))
    throw std::runtime_error("Hy4.1: unsupported projection accepted");
  {
    WeightPrefetcher reads;
    cudaStream_t stream;
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    reads.set_light_rates(PrefetchRate::Light8, PrefetchRate::Light);
    if (Projections(layer, 0, 4, stream).prefetch_input(reads))
      throw std::runtime_error("Hy4.1: changed explicit prefetch rate");
    reads.set_light_rates(PrefetchRate::Light, PrefetchRate::Light);
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int r = 0; r < 4; ++r) {
      for (int m : {2, 3, 4, 5}) {
        const bool issued = Projections(layer, r, m, stream).prefetch_input(reads);
        if (issued != (m == 3 || m == 4))
          throw std::runtime_error("Hy4.1: incorrect input read dispatch");
      }
    }
    if (reads.launches() != 8 || Projections(Weights{}, 0, 4, stream).prefetch_input(reads))
      throw std::runtime_error("Hy4.1: expected one grouped read per eligible input");
    reads.join(stream);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
  }
  for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 32}) {
    auto project = [&](int j, const Buffer& input, Buffer& output) {
      int n = j < 3 ? R : H, k = j < 3 ? H : R;
      launch_mma_gemv_bf16_bf16(input.data, k, raw.data + j * H * R, output.data, m, n, k, n,
                                nullptr);
    };
    project(0, x, latent);
    project(1, x, gate);
    project(2, x, up);
    launch_moe_swiglu_clamp(gate.data, up.data, activation.data, m * R,
                            std::numeric_limits<float>::infinity(), nullptr);
    project(3, latent, y);
    project(4, activation, shared);
    auto want = y.read(m * H);
    const auto add = shared.read(m * H);
    for (int i = 0; i < m * H; ++i)
      want[i] = float_to_bf16_bits(bf16_bits_to_float(want[i]) + bf16_bits_to_float(add[i]));
    const auto want_latent = latent.read(m * R), want_activation = activation.read(m * R);

    // The transport concatenates four disjoint runs. Let the four
    // owners write directly to the same buffer on this device.
    const Projections p(layer, 0, m, nullptr);
    if (!p.supported(x.data)) throw std::runtime_error("Hy4.1: packed projection refused");
    // Reducers without overlap support must see the same four quarters.
    Gather bus;
    bus.message = message.data;
    bus.width = m * H / 4;
    p.gather(bus, message.data);
    p.gather(bus, message.data, /*preload=*/true);
    if (bus.calls != 2) throw std::runtime_error("Hy4.1: missing projection gather");
    DGPP_CUDA_OK(cudaMemset(message.data, 0xff, m * H * sizeof(B)));
    // Fused groups write only the message. Passing no temporary storage
    // catches any remaining dependency on the separate product buffers.
    for (int r = 3; r >= 0; --r)
      Projections(layer, r, m, nullptr)
          .input(x.data, m <= 8 ? nullptr : gate.data, m <= 8 ? nullptr : up.data, message.data);
    DGPP_CUDA_OK(cudaMemset(latent.data, 0xff, m * R * sizeof(B)));
    DGPP_CUDA_OK(cudaMemset(activation.data, 0xff, m * R * sizeof(B)));
    Buffer ready(8);
    DGPP_CUDA_OK(cudaMemset(ready.data, 0xff, 4 * sizeof(unsigned)));
    p.unpack_input(message.data, latent.data, activation.data,
                   m <= 4 ? reinterpret_cast<unsigned*>(ready.data) : nullptr);
    if (m <= 4 && ready.read(8) != std::vector<B>(8, 0))
      throw std::runtime_error("Hy4.1: stale expert readiness after unpack");
    if (latent.read(m * R) != want_latent || activation.read(m * R) != want_activation)
      throw std::runtime_error("Hy4.1: sharded input projections changed bits");
    DGPP_CUDA_OK(cudaMemset(message.data, 0xff, m * H * sizeof(B)));
    for (int r = 0; r < 4; ++r)
      Projections(layer, r, m, nullptr)
          .output(latent.data, activation.data, m <= 8 ? nullptr : shared.data, message.data);
    DGPP_CUDA_OK(cudaMemset(y.data, 0xff, m * H * sizeof(B)));
    p.unpack_output(message.data, y.data);
    if (y.read(m * H) != want)
      throw std::runtime_error("Hy4.1: sharded output projections changed bits");
    auto check_staging = [&](bool hybrid) {
      // Check actual graph dispatch and all four output quarters against
      // the unsplit reference. Poison outputs so a skipped owner fails.
      DGPP_CUDA_OK(cudaMemset(message.data, 0xff, m * H * sizeof(B)));
      DGPP_CUDA_OK(cudaMemset(y.data, 0xff, m * H * sizeof(B)));
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      cudaStream_t stream;
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      for (int r = 0; r < 4; ++r)
        Projections(layer, r, m, stream)
            .output(latent.data, activation.data, nullptr, message.data, hybrid);
      DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
      size_t count = 0;
      DGPP_CUDA_OK(cudaGraphGetNodes(graph, nullptr, &count));
      if (count != 4) throw std::runtime_error("Hy4.1: expected four output products");
      cudaGraphNode_t nodes[4];
      DGPP_CUDA_OK(cudaGraphGetNodes(graph, nodes, &count));
      for (auto n : nodes) {
        cudaKernelNodeParams h{};
        DGPP_CUDA_OK(cudaGraphKernelNodeGetParams(n, &h));
#ifdef DGPP_HY41_STAGED_OUTPUT
        // This target starts from the old node even when predecode was
        // requested. Apply the same substitutions as the live replay.
        const void* weights[2];
        if (hy41_stage_output(&h, m + 1, weights) || !hy41_stage_output(&h, m, weights) ||
            !weights[0] || !weights[1] || weights[0] == weights[1])
          throw std::runtime_error("Hy4.1: staged output substitution failed");
        if (hybrid) hy41_hybrid_output(&h, false);
        DGPP_CUDA_OK(cudaGraphKernelNodeSetParams(n, &h));
#else
        const char* name = nullptr;
        DGPP_CUDA_OK(cudaFuncGetName(&name, h.func));
        if (!name || !std::strstr(name, "packed_narrow_kernel") ||
            bool(std::strstr(name, "hybrid_packed_narrow_kernel")) != (hybrid && m <= 4))
          throw std::runtime_error("Hy4.1: wrong output projection in captured graph");
#endif
      }
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
      DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
      DGPP_CUDA_OK(cudaGraphDestroy(graph));
      DGPP_CUDA_OK(cudaStreamDestroy(stream));
      p.unpack_output(message.data, y.data);
      if (y.read(m * H) != want)
        throw std::runtime_error("Hy4.1: captured output projection changed bits");
    };
    if (m <= 4) {
      check_staging(false);
      check_staging(true);
    }
#ifndef DGPP_HY41_STAGED_OUTPUT
    if (m > 4 && m <= 8) check_staging(true);
#endif
  }
}
