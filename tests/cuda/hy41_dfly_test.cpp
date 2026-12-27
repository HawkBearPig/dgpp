// The small target config with a two-layer draft and nonzero target history.
// Sparse weights admit an independent host calculation of every winner and
// confidence. Paged inputs remain immutable through capture and replay.
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/bf16_residency.hpp"
#include "common/cuda_check.hpp"
#include "kernels/dflash2.hpp"
#include "kernels/moe_launch.hpp"
#include "models/hy41/attention.hpp"
#include "models/hy41/dfly.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/verify.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::hy41;
constexpr int H = 128, N = 3, blocks = 6, mask = 7;
constexpr float gates[] = {.75f, .5f, -.25f};
constexpr float scales[] = {0, .25f, .375f, .5f, .25f, .125f, .5f};
const std::string root = "model.dfly_layers.";
const std::string lc = root + "logit_correction.";
const std::string mtp = root + "mtp_fusion.";

void check(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

template <class T>
struct Buffer {
  std::vector<T> host;
  DeviceStorage data;
  explicit Buffer(size_t n) : host(n), data(allocate(n * sizeof(T))) {}
  T* ptr() const { return reinterpret_cast<T*>(data.get()); }
  void upload() {
    DGPP_CUDA_OK(cudaMemcpy(ptr(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read() const {
    std::vector<T> result(host.size());
    DGPP_CUDA_OK(cudaMemcpy(result.data(), ptr(), host.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
  }
};

float bf(float x) {
  return bf16_bits_to_float(float_to_bf16_bits(x));
}
float conf_weight(int j) {
  return (j % 13 - 6) / 64.f;
}
int hidden_index(int physical) {
  return 10 + (physical * 13 + 17) % 51;
}

Bf12Matrix upload(Weights& w, const Bf12Host& packed, int n, int k) {
  const auto copy = [&](const auto& v) {
    const size_t bytes = v.size() * sizeof(v[0]);
    auto* dst = w.allocations.emplace_back(allocate(std::max<size_t>(bytes, 16))).get();
    if (bytes) DGPP_CUDA_OK(cudaMemcpy(dst, v.data(), bytes, cudaMemcpyHostToDevice));
    return dst;
  };
  return {copy(packed.packed), reinterpret_cast<uint32_t*>(copy(packed.rows)),
          reinterpret_cast<uint32_t*>(copy(packed.esc)), reinterpret_cast<B*>(copy(packed.raw)),
          n, k};
}

Weights globals(const Hy41TextConfig& cfg, int owner) {
  const auto spec = bindings(cfg, 0, 1);
  std::unordered_map<std::string, size_t> offsets;
  std::vector<B> host;
  for (const auto& b : spec) {
    if (b.layer != cfg.num_hidden_layers) continue;
    offsets.emplace(b.name, b.offset / 2);
    host.resize((b.offset + b.bytes) / 2);
  }
  const auto put = [&](const std::string& name, int i, float value) {
    host.at(offsets.at(name) + i) = float_to_bf16_bits(value);
  };
  for (int j = 0; j < cfg.vocab_size; ++j) {
    // Repeated rows force the low-ID tie break. The last page has a
    // stronger correction, forcing winners from the end of the shard.
    put("model.embed_tokens.weight", j * H + j % H, 1);
    put("lm_head.weight", j * H + j % H, 1);
    put(lc + "out_proj.weight", j * H + (j + H - 1) % H, j >= cfg.vocab_size - H ? 8 : 4);
  }
  for (int j = 0; j < H; ++j) {
    for (const auto& name : {mtp + "hnorm.weight", mtp + "enorm.weight", lc + "hidden_norm.weight",
                             lc + "embed_norm.weight", root + "final_norm.weight"})
      put(name, j, 1);
    if (owner < 0 || j / (H / 4) == owner) {
      put(mtp + "eh_proj.weight", j * 2 * H + j, .0625f);
      put(mtp + "eh_proj.weight", j * 2 * H + H + j, .25f);
      put(lc + "gate_proj.weight", j * 2 * H + H + j, .5f);
      put(lc + "up_proj.weight", j * 2 * H + j, .125f);
      put(lc + "up_proj.weight", j * 2 * H + H + j, .5f);
    }
    put(mtp + "gate", j, gates[0]);
    put(mtp + "gate1", j, gates[1]);
    put(mtp + "gate2", j, gates[2]);
    put(lc + "down_proj.weight", j * H + j, 1);
    put(root + "confidence_head.proj.weight", j, conf_weight(j));
    put(root + "confidence_head.proj.weight", H + j, conf_weight(H + j));
    for (int i = 0; i < 2; ++i) {
      const auto p = root + std::to_string(i) + ".";
      put(p + "input_layernorm.weight", j, 1);
      put(p + "post_attention_layernorm.weight", j, 1);
      put(p + "self_attn.post_proj_norm.weight", j, .0625f);
      put(p + "mlp.gate_proj.weight", j * H + j, .0625f);
      put(p + "mlp.up_proj.weight", j * H + j, .0625f);
      put(p + "mlp.down_proj.weight", j * H + j, .25f);
    }
  }
  for (int i = 0; i < 2; ++i) {
    const auto p = root + std::to_string(i) + ".self_attn.";
    put(p + "kv_b_proj.weight", cfg.qk_nope_head_dim * H, 1);
    put(p + "o_proj.weight", (80 + i) * cfg.num_attention_heads * cfg.v_head_dim, 1);
  }
  for (int step = 0; step < 7; ++step) put(lc + "slot_scale", step, scales[step]);
  put(root + "confidence_head.proj.bias", 0, -.125f);
  Weights w;
  w.data = allocate(host.size() * 2);
  DGPP_CUDA_OK(cudaMemcpy(w.data.get(), host.data(), host.size() * 2, cudaMemcpyHostToDevice));
  for (const auto& [name, offset] : offsets) w.addresses[name] = w.data.get() + offset * 2;
  if (owner < 0 && cfg.dfly_depth == 3) {
    // This sparse matrix exercises the shared expansion across slots
    // and graph replays against the same independent correction oracle.
    const auto name = lc + "out_proj.weight";
    auto packed = bf12_encode(host.data() + offsets.at(name), cfg.vocab_size, H, 1);
    check(packed.ok, "correction fixture could not be packed");
    w.packed[name] = upload(w, packed, cfg.vocab_size, H);
    w.addresses.erase(name);
  }
  return w;
}

using Row = std::vector<float>;
Row normalize(Row x) {
  const double sq = std::inner_product(x.begin(), x.end(), x.begin(), 0.0);
  for (auto& v : x) v = bf(v / std::sqrt(sq / x.size() + 1e-5));
  return x;
}
float swiglu(float gate, float up) {
  return bf(bf(gate / (1.f + std::exp(-gate))) * up);
}

void oracle(int physical, int anchor, int input, int depth, int vocab, const int32_t* got,
            const float* conf) {
  int prev = input;
  for (int step = 0; step < depth; ++step) {
    if (anchor <= 0) {
      check(got[step] == -1 && conf[step] == 0, "inactive proposal escaped graph padding");
      continue;
    }
    Row x(H), embedding(H), target(H);
    x[step ? mask : input % H] = 1;
    embedding[input % H] = 1;
    target[hidden_index(physical)] = 1;
    embedding = normalize(embedding);
    target = normalize(target);
    if (step < 3)
      for (int j = 0; j < H; ++j) {
        const float fused = bf(.0625f * embedding[j] + .25f * target[j]);
        x[j] = bf(x[j] + bf(gates[step] * fused));
      }
    // All keys and the sink have zero score. Every selected target
    // latent contributes 1 to the first value, every draft latent 0.
    const int count = std::min(3, (anchor - 1) / 4) * 4 + (anchor - 1) % 4 + 1;
    for (int i = 0; i < 2; ++i) {
      Row attn(H);
      attn[80 + i] = bf(.5f * bf(float(count) / (count + step + 2)));
      x[80 + i] = bf(x[80 + i] + bf(.0625f * normalize(attn)[80 + i]));
      const auto z = normalize(x);
      for (int j = 0; j < H; ++j) {
        const float u = bf(.0625f * z[j]);
        x[j] = bf(x[j] + bf(.25f * swiglu(u, u)));
      }
    }
    x = normalize(x);
    Row previous(H), low(H);
    previous[prev % H] = 1;
    const auto e = normalize(previous), h = normalize(x);
    float dot = -.125f;
    for (int j = 0; j < H; ++j) {
      low[j] = bf(scales[step] * swiglu(bf(.5f * e[j]), bf(.125f * h[j] + .5f * e[j])));
      dot += x[j] * conf_weight(j) + low[j] * conf_weight(j + H);
    }
    // The shared verification policy consumes logits. Publishing a
    // probability here would apply the sigmoid twice.
    const float expected = bf(dot);
    Row logits(vocab);
    for (int j = 0; j < vocab; ++j) {
      const float gain = j >= vocab - H ? 8 : 4;
      logits[j] = bf(x[j % H] + bf(gain * low[(j + H - 1) % H]));
    }
    prev = std::max_element(logits.begin(), logits.end()) - logits.begin();
    const auto slot = " at draft slot " + std::to_string(step);
    check(got[step] == prev,
          "expected " + std::to_string(prev) + " got " + std::to_string(got[step]) + slot);
    check(std::abs(conf[step] - expected) < 2e-6f, "confidence " + std::to_string(conf[step]) +
                                                       " expected " + std::to_string(expected) +
                                                       slot);
  }
}

// Only one quarter has nonzero rows in the three replicated projections.
// Holding peer contributions at zero lets a single device compare the
// full eager product with each graph owner, including every winner record.
struct OneOwner : BoundaryReducer {
  int live = N;
  int words = int(dflash2_topk_table_elems(N, 1, 4));
  Buffer<B> staged{N * H * 7}, records{size_t(words * 3)};
  int slot = 0, columns = 0, owner = 0;
  cudaStream_t stream{};
  bool can_gather_quarters() const override { return true; }
  bool token_partition(B* parts, int rows, int width, bool gather) override {
    check(gather && rows == 4 && width == live * H / 4, "unexpected column partition");
    for (int r = 0; r < 4; ++r)
      if (r != owner)
        DGPP_CUDA_OK(cudaMemsetAsync(parts + r * width, 0, width * sizeof(B), stream));
    ++columns;
    return true;
  }
  bool stream_ordered() const override { return true; }
  B* stage(int rows, int width) override {
    check(size_t(rows) * width <= staged.host.size(), "unexpected staged shape");
    return staged.ptr();
  }
  void reduce(B* row, int rows, int width) override {
    if (rows != 1) return;
    check(width == words && slot < 3, "unexpected winner table");
    DGPP_CUDA_OK(cudaMemcpyAsync(records.ptr() + slot++ * words, row, words * sizeof(B),
                                 cudaMemcpyDeviceToDevice, stream));
  }
};

void run(int depth, int owner = -1, bool tied = false) {
  auto c = Hy41TextConfig::from_json_file(DGPP_SOURCE_DIR "/tests/data/hy41_tiny_config.json");
  if (depth == 7) c.vocab_size = 30208;  // Exercise the full 4-way shard scan and tie reduction.
  if (tied) c.vocab_size = 4 * 30208;
  c.dfly_layers = {0, 1};
  c.dfly_intermediate_size = c.dfly_correction_size = H;
  c.dfly_mask_token_id = mask;
  c.enable_dfly(depth);
  auto w = globals(c, owner);
  if (owner >= 0) c.nvfp4_experts = true;
  if (tied) {
    for (const auto& name : {std::string("lm_head.weight"), lc + "out_proj.weight"})
      DGPP_CUDA_OK(cudaMemset(const_cast<B*>(w[name]), 0, c.vocab_size * H * sizeof(B)));
  }
  const int tokens = blocks * kBlock;
  Buffer<int32_t> tables(N * blocks), groups(tokens * 3);
  Buffer<B> hidden(tokens * H), cache(tokens * cache_bytes(c, 0) / 2);
  tables.host = {4, 1, 0, 0, 0, 0, 2, 5, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0};
  for (int t = 0; t < tokens; ++t) {
    hidden.host[t * H + hidden_index(t)] = float_to_bf16_bits(1);
    cache.host[t / kBlock * kBlock * cache_bytes(c, 0) / 2 + t % kBlock * (H + 64)] =
        float_to_bf16_bits(1);
    for (int i = 0; i < 3; ++i) groups.host[3 * t + i] = i;
  }
  tables.upload();
  groups.upload();
  hidden.upload();
  cache.upload();
  const auto* history = reinterpret_cast<const uint8_t*>(cache.ptr());
  DFlyContext ctx{tables.ptr(),
                  blocks,
                  nullptr,
                  hidden.ptr(),
                  {history, history},
                  {groups.ptr(), groups.ptr()}};
  DFly draft(c, std::max(owner, 0), owner < 0 ? 1 : 4, N, w, ctx);
  Buffer<int32_t> req(N), out(N * depth);
  Buffer<int64_t> anchors(N), bonus(N);
  Buffer<float> confidence(N * depth), gaps(N * depth);
  CublasLtGemm gemm;
  gemm.set_decode_mma(true);
  constexpr size_t workspace = 64u << 20;
  auto ws = allocate(workspace);
  cudaStream_t stream;
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  OneOwner reducer;
  reducer.stream = stream;
  reducer.owner = owner;
  auto launch = [&](bool capture) {
    reducer.slot = reducer.columns = 0;
    draft.run(N, req.ptr(), anchors.ptr(), bonus.ptr(), out.ptr(), confidence.ptr(),
              owner < 0 ? nullptr : &reducer, capture, gemm, ws.get(), workspace, stream, nullptr,
              gaps.ptr());
    if (owner >= 0)
      check(reducer.columns == (capture ? depth + 1 : 0) && reducer.slot == depth,
            "unexpected number of column or winner folds");
  };
  auto inputs = [&](bool second) {
    req.host = second ? std::vector<int32_t>{2, 1, 0} : std::vector<int32_t>{1, 0, 2};
    anchors.host = second ? std::vector<int64_t>{2, 64, 66} : std::vector<int64_t>{65, 4, -1};
    bonus.host = second ? std::vector<int64_t>{197, 35, 66} : std::vector<int64_t>{104, 71, -1};
    if (owner >= 0) bonus.host[0] = owner * (H / 4) + (second ? 6 : 2);
    req.upload();
    anchors.upload();
    bonus.upload();
  };
  auto verify = [&] {
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    const auto ids = out.read();
    const auto conf = confidence.read();
    check(gaps.read() == std::vector<float>(N * depth, -1.f), "stale gap on batch or eager path");
    for (int i = 0; owner < 0 && i < N; ++i) {
      const int p = std::max(0, int(anchors.host[i]) - 1);
      const int physical = tables.host[req.host[i] * blocks + p / kBlock] * kBlock + p % kBlock;
      oracle(physical, anchors.host[i], bonus.host[i], depth, c.vocab_size, ids.data() + i * depth,
             conf.data() + req.host[i] * depth);
    }
    check(hidden.read() == hidden.host && groups.read() == groups.host &&
              cache.read() == cache.host && tables.read() == tables.host,
          "draft modified accepted target history");
    return std::tuple{ids, conf, owner < 0 ? std::vector<B>{} : reducer.records.read()};
  };
  inputs(false);
  launch(false);
  const auto eager = verify();
  cudaGraph_t graph;
  cudaGraphExec_t executable;
  DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch(true);
  DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
  DGPP_CUDA_OK(cudaGraphInstantiate(&executable, graph, 0));
  for (bool changed : {false, true, false}) {
    inputs(changed);
    DGPP_CUDA_OK(cudaGraphLaunch(executable, stream));
    const auto replay = verify();
    if (!changed) check(replay == eager, "DFly graph replay differs from eager");
    if (changed && owner >= 0) {
      launch(false);
      check(verify() == replay, "owner graph differs after slot reuse");
    }
  }
  if (owner >= 0) {
    // A scalar decode in a nonzero slot. The other three shards in
    // this test contribute zero. Decode the recorded owner independently.
    reducer.live = 1;
    reducer.words = int(dflash2_topk_table_elems(1, 1, 4));
    reducer.slot = reducer.columns = 0;
    draft.run(1, req.ptr(), anchors.ptr(), bonus.ptr(), out.ptr(), confidence.ptr(), &reducer,
              true, gemm, ws.get(), workspace, stream, nullptr, gaps.ptr());
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    const auto wire = reducer.records.read();
    std::vector<float> expected(N * depth, -1.f);
    for (int step = 0; step < depth; ++step) {
      const auto* digits = wire.data() + step * reducer.words + owner * kDflash2TopkDigits;
      uint32_t bits = 0;
      for (int j = 5; j >= 0; --j)
        bits = bits * 64 + uint32_t(bf16_bits_to_float(digits[j]));
      expected[req.host[0] * depth + step] = std::max(0.f, std::bit_cast<float>(bits));
    }
    check(gaps.read() == expected, "scalar gaps by physical slot");
    const auto original_ids = out.read();
    const auto original_conf = confidence.read();
    Buffer<DraftEvidence> evidence(N * depth);
    reducer.words = 4 * 8;
    reducer.slot = reducer.columns = 0;
    draft.run(1, req.ptr(), anchors.ptr(), bonus.ptr(), out.ptr(), confidence.ptr(), &reducer,
              true, gemm, ws.get(), workspace, stream, nullptr, gaps.ptr(), evidence.ptr());
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    check(out.read() == original_ids && confidence.read() == original_conf && gaps.read() == expected,
          "vocabulary statistics changed a winner, confidence or shard gap");
    const auto observed = evidence.read();
    for (int step = 0; step < depth; ++step) {
      const auto s = observed[req.host[0] * depth + step];
      check(std::isfinite(s.margin) && std::isfinite(s.log_odds) && std::isfinite(s.base_margin) &&
                s.margin >= 0 && s.log_odds <= s.margin + .005f,
            "invalid scalar distribution");
      if (tied) {
        // All entries on this shard tie with the three zero-valued peer
        // winners. Only the winning token is excluded from the tail.
        check(original_ids[step] == 0 && s.margin == 0 && s.base_margin == 0 &&
                  std::abs(s.log_odds + std::log(bf(30207.f) + 3.f)) < 1e-5f,
              "full-shard tie order or probability mass");
      }
    }
    reducer.live = N;
    reducer.words = int(dflash2_topk_table_elems(N, 1, 4));
    DGPP_CUDA_OK(cudaGraphLaunch(executable, stream));
    check(verify() == eager, "batch did not clear a previous scalar gap");
  }
  DGPP_CUDA_OK(cudaGraphExecDestroy(executable));
  DGPP_CUDA_OK(cudaGraphDestroy(graph));
  DGPP_CUDA_OK(cudaStreamDestroy(stream));
  std::cout << "DFly depth " << depth << " eager and graph passed\n";
}

// Compare every local SwiGLU value with three complete packed products.
// A nonzero row offset retains the original raw and escape array bases.
void continuation() {
  constexpr int width = 3072, prefix = 8;
  uint32_t seed = 37;
  auto bits = [&] {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  Weights storage;
  auto matrix = [&](int n, int k) {
    std::vector<B> data((n + prefix) * k);
    for (int row = 0; row < n + prefix; ++row) {
      B* x = data.data() + row * k;
      for (int j = 0; j < k; ++j) {
        const auto v = bits();
        x[j] = B((v & 0x807fu) | ((117 + (v >> 16) % 6) << 7));
      }
      x[k / 2 - 1] = x[k / 2] = 0;  // Escapes on either side of the continuation.
      if (!row || row == prefix + 7) std::fill_n(x, kBf12MaxRowEscapes + 1, B(0));
    }
    const auto packed = bf12_encode(data.data(), n + prefix, k, 1);
    check(packed.ok && packed.raw_rows == 2 && packed.escapes == 2 * size_t(n + prefix - 2),
          "missing raw or escape rows in DFly continuation test");
    auto w = upload(storage, packed, n + prefix, k);
    w.packed += bf12_packed_bytes(prefix, k);
    w.rows += 2 * prefix;
    w.n = n;
    return w;
  };
  constexpr int k = 2 * width, n = width / 4, rank = 128;
  const auto gate = matrix(n, k), up = matrix(n, k), down = matrix(rank, width);
  Buffer<B> embed(8 * width), hnorm(width), enorm(width);
  for (auto& v : embed.host) v = B(0x3f80 | (bits() & 0x8000));
  for (auto* norm : {&hnorm, &enorm}) {
    for (auto& v : norm->host) v = B(0x3f00 | (bits() & 0x807f));
    norm->upload();
  }
  embed.upload();
  for (int batch : {1, 2}) {
    const int rows = 3 * batch;
    Buffer<B> x(rows * width), h(rows * width), e(batch * width), pairs(rows * k);
    Buffer<B> got(rows * n), expected(rows * n), g(batch * n), u(batch * n);
    Buffer<B> expanded(rank * width), input(rows * width), low(rows * rank), reference(rows * rank);
    DecodeOverlap overlap;
    overlap.init();
    Buffer<float> carry(batch * width);
    Buffer<int64_t> anchors(batch), bonus(batch);
    Buffer<int32_t> winners(2 * batch);
    const DFlyCorrection correction{gate, up, embed.ptr(), hnorm.ptr(), enorm.ptr(), 1e-5f,
                                    h.ptr(), e.ptr(), carry.ptr()};
    cudaStream_t stream;
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&](int count, int slot) {
      const auto* prev = slot ? winners.ptr() + (slot - 1) * batch : nullptr;
      return correction.run(x.ptr(), anchors.ptr(), bonus.ptr(), prev, count, slot,
                            got.ptr() + slot * batch * n, stream);
    };
    check(!launch(3, 0), "DFly continuation accepted nine hidden rows");
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int slot = 0; slot < 3; ++slot) {
      check(launch(batch, slot), "missing DFly continuation");
      // Gathering can overwrite the normalized hidden workspace after step zero.
      DGPP_CUDA_OK(cudaMemsetAsync(h.ptr(), 0xff, h.host.size() * sizeof(B), stream));
      const B* pair = pairs.ptr() + slot * batch * k;
      const MmaBf12Problem p[] = {{pair, gate, g.ptr()}, {pair, up, u.ptr()}};
      check(narrow_products(p, 2, batch, stream), "missing full DFly reference product");
      launch_moe_swiglu_clamp(g.ptr(), u.ptr(), expected.ptr() + slot * batch * n, batch * n,
                              std::numeric_limits<float>::infinity(), stream);
      // The reference consumes the packed weights while the side stream
      // expands them. Use one expansion across all slots, as in the graph.
      if (!slot) {
        overlap.fork(stream);
        launch_bf12_expand(down, 0, rank, expanded.ptr(), overlap.router);
      }
      const B* values = input.ptr() + slot * batch * width;
      const MmaBf12Problem projection{values, down, reference.ptr() + slot * batch * rank};
      check(narrow_products(&projection, 1, batch, stream), "missing packed DFly down product");
      if (!slot) overlap.join(stream);
      launch_mma_gemv_bf16_bf16(values, width, expanded.ptr(), low.ptr() + slot * batch * rank,
                                batch, rank, width, rank, stream);
    }
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&executable, graph, 0));
    for (int pass = 0; pass < 3; ++pass) {
      for (auto& value : input.host) {
        const auto v = bits();
        value = B((v & 0x807fu) | ((115 + (v >> 16) % 17) << 7));
      }
      input.upload();
      // All input magnitudes are one, so the first BF16 norm rounding
      // returns the same signed one. The second simply applies the scale.
      for (auto& v : x.host) v = B(0x3f80 | (bits() & 0x8000));
      std::fill(pairs.host.begin(), pairs.host.end(), B(0));
      for (int i = 0; i < batch; ++i) {
        const bool pad = pass == 1 && i == batch - 1;
        anchors.host[i] = pad ? -1 : 17;
        bonus.host[i] = pad ? -1 : i + pass;
        for (int slot = 0; slot < 3; ++slot) {
          const int token = i + pass + slot * 2;
          if (slot) winners.host[(slot - 1) * batch + i] = pad ? -1 : token;
          if (pad) continue;
          B* dst = pairs.host.data() + (slot * batch + i) * k;
          for (int j = 0; j < width; ++j) {
            dst[j] = hnorm.host[j] ^ (x.host[(i * 3 + slot) * width + j] & 0x8000u);
            dst[width + j] = enorm.host[j] ^ (embed.host[token * width + j] & 0x8000u);
          }
        }
      }
      anchors.upload();
      bonus.upload();
      winners.upload();
      x.upload();
      pairs.upload();
      DGPP_CUDA_OK(cudaGraphLaunch(executable, stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      check(got.read() == expected.read(), "DFly continuation changed a BF16 activation");
      check(low.read() == reference.read(), "expanded DFly down product changed a BF16 value");
    }
    DGPP_CUDA_OK(cudaGraphExecDestroy(executable));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
  }
}

void gather() {
  constexpr int world = 4;
  Buffer<int32_t> ids(N);
  Buffer<float> scores(N);
  Buffer<B> table(dflash2_topk_table_elems(N, 1, world));
  for (int rank = 0; rank < world; ++rank) {
    ids.host = {3, 4, 5};
    scores.host = {-1.5f, 1.125f * rank, rank == 2 ? 2.375f : -.125f};
    ids.upload();
    scores.upload();
    dflash2_topk_stage(ids.ptr(), scores.ptr(), N, 1, rank * 30208, rank, world, table.ptr(),
                       nullptr);
    const auto digits = table.read();
    for (size_t i = 0; i < digits.size(); ++i)
      table.host[i] =
          float_to_bf16_bits(bf16_bits_to_float(table.host[i]) + bf16_bits_to_float(digits[i]));
  }
  table.upload();
  dflash2_topk_merge(table.ptr(), N, 1, world, ids.ptr(), scores.ptr(), nullptr);
  check(ids.read() == std::vector<int32_t>{3, 90628, 60421}, "cross-rank winner and tie order");
  check(scores.read() == std::vector<float>{-1.5f, 3.375f, 2.375f}, "cross-rank winner scores");
}
}  // namespace

int main() {
  try {
    set_bf16_residency(Bf16Residency::Bf12);
    continuation();
    gather();
    for (int depth : {1, 3, 7}) run(depth);
    for (int rank = 0; rank < 4; ++rank) run(3, rank);
    run(3, 0, true);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
