// The Ergo DSpark draft on the tiny fixture (models/ergo/dspark.hpp): one
// draft as three checkpoints that hold the same function, and the proposals
// each gives at worlds 1 and 2.
//   bf16      the published layout, its matrices the EXL3 pack's decoded
//             weights rounded to bf16
//   exl3      a quantized pack: the layers' matrices and the projection as
//             EXL3, the q, k and v rows as one matrix
//   exl3 head the same pack with its own output head over half of the
//             vocabulary: two whole 128-row blocks of the target's head, so
//             its rows are the target's rows for those ids
// A draft's first proposal is the argmax of a head row and every later one
// follows the proposal before it, so two drafts of one function give the
// same block until a near tie breaks the other way, and two different
// functions agree on a proposal one time in the vocabulary size. The rounding
// differs between the three (bf16 weights against the decoded ones, the
// folds of a world), which is what the budget below allows for.
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/log.hpp"
#include "common/test.hpp"
#include "engine/eager_engine.hpp"
#include "engine/tp_bus.hpp"
#include "engine_test_ties.hpp"
#include "ergo_fixture.hpp"
#include "models/ergo/dspark.hpp"
#include "models/ergo/forward.hpp"
#include "models/exl3_matrix.hpp"
#include "net/collective_bus.hpp"

namespace {

using dgpp::BusBoundaryReducer;
using dgpp::net::BusOptions;
using dgpp::net::CollectiveBus;
using dgpp::DType;
using dgpp::EagerEngineAdapter;
using dgpp::ErgoConfig;
using dgpp::ErgoModel;
using dgpp::ErgoResidency;
using dgpp::Exl3HostMatrix;
using dgpp::kExl3Tile;
namespace fs = std::filesystem;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

// ---- the fixture -------------------------------------------------------------

constexpr int kH = 2048, kVocab = 512, kLayers = 2, kHeads = 16, kKvHeads = 4, kInter = 4096, kRank = 256;
constexpr int kQ = kHeads * 128, kKv = kKvHeads * 128;
const int kTaps[] = {0, 2, 4};
constexpr int kTapCount = 3;

struct Tensor {
  std::string name;
  DType dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors(const fs::path& path, const std::vector<Tensor>& tensors) {
  std::string header = "{";
  size_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const Tensor& t = tensors[i];
    std::string shape = "[";
    for (size_t d = 0; d < t.shape.size(); ++d) shape += (d ? "," : "") + std::to_string(t.shape[d]);
    shape += "]";
    header += std::string(i ? "," : "") + "\"" + t.name + "\":{\"dtype\":\"" + std::string(dgpp::dtype_name(t.dtype)) +
              "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(off) + "," +
              std::to_string(off + t.bytes.size()) + "]}";
    off += t.bytes.size();
  }
  header += "}";
  while ((header.size() + 8) % 8 != 0) header += " ";
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path.string());
  const uint64_t hlen = header.size();
  std::fwrite(&hlen, 8, 1, f);
  std::fwrite(header.data(), 1, hlen, f);
  for (const Tensor& t : tensors) std::fwrite(t.bytes.data(), 1, t.bytes.size(), f);
  std::fclose(f);
}

Tensor bf16_tensor(const std::string& name, std::vector<int64_t> shape, const std::function<float(size_t)>& value) {
  size_t n = 1;
  for (auto d : shape) n *= static_cast<size_t>(d);
  Tensor t{name, DType::BF16, std::move(shape), std::vector<uint8_t>(n * 2)};
  for (size_t i = 0; i < n; ++i) {
    const uint16_t bits = dgpp::float_to_bf16_bits(value(i));
    std::memcpy(&t.bytes[i * 2], &bits, 2);
  }
  return t;
}

// A host matrix as the pack's quadruple: the trellis k-tile major, as a
// checkpoint stores it.
void push_exl3(std::vector<Tensor>* out, const std::string& base, const Exl3HostMatrix& m) {
  const int64_t kt_n = m.cols / kExl3Tile, nt_n = m.rows / kExl3Tile;
  const size_t tb = dgpp::exl3_tile_bytes(m.bits);
  Tensor trellis{base + ".trellis", DType::I16, {kt_n, nt_n, int64_t{kExl3Tile} * m.bits},
                 std::vector<uint8_t>(static_cast<size_t>(kt_n * nt_n) * tb)};
  for (int64_t kt = 0; kt < kt_n; ++kt)
    for (int64_t nt = 0; nt < nt_n; ++nt)
      std::memcpy(&trellis.bytes[static_cast<size_t>(kt * nt_n + nt) * tb], m.tile(nt, kt), tb);
  out->push_back(std::move(trellis));
  const auto halves = [&](const std::string& name, const std::vector<uint16_t>& v) {
    Tensor t{name, DType::F16, {static_cast<int64_t>(v.size())}, std::vector<uint8_t>(v.size() * 2)};
    std::memcpy(t.bytes.data(), v.data(), v.size() * 2);
    out->push_back(std::move(t));
  };
  halves(base + ".suh", m.suh);
  halves(base + ".svh", m.svh);
  Tensor marker{base + ".mul1", DType::I32, {}, std::vector<uint8_t>(4)};
  const int32_t value = dgpp::kExl3Mul1Marker;
  std::memcpy(marker.bytes.data(), &value, 4);
  out->push_back(std::move(marker));
}

// Rows [row0, row0 + rows) of a matrix's decoded weight ([N, K] doubles) as a
// bf16 tensor.
Tensor decoded_rows(const std::string& name, const std::vector<double>& w, int64_t cols, int64_t row0, int64_t rows) {
  return bf16_tensor(name, {rows, cols},
                     [&](size_t i) { return static_cast<float>(w[static_cast<size_t>(row0) * cols + i]); });
}

std::string draft_config_json(int vocab, const std::string& extra) {
  return R"json({
  "architectures": ["DSparkDraftModel"], "model_type": "qwen3", "hidden_act": "silu",
  "block_size": 8, "head_dim": 128, "hidden_size": 2048, "intermediate_size": 4096,
  "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 2,
  "layer_types": ["sliding_attention", "sliding_attention"],
  "max_position_embeddings": 4096, "sliding_window": 64, "rms_norm_eps": 1e-12, "rope_theta": 1000000,
  "vocab_size": )json" + std::to_string(vocab) + R"json(,
  "dflash_config": {"attention_mode": "gqa", "markov_head_type": "vanilla", "markov_rank": 256, "mask_token_id": 4,
                    "projector_type": "dspark", "target_layer_ids": [0, 2, 4]})json" +
         extra + "\n}\n";
}

void write_dir(const std::string& dir, const std::string& config, const std::vector<Tensor>& tensors) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  std::FILE* f = std::fopen((fs::path(dir) / "config.json").c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write the draft's config.json");
  std::fwrite(config.data(), 1, config.size(), f);
  std::fclose(f);
  write_safetensors(fs::path(dir) / "model.safetensors", tensors);
}

struct DraftDirs {
  std::string bf16 = "ergo_draft_fixture_bf16", exl3 = "ergo_draft_fixture_exl3", head = "ergo_draft_fixture_exl3_head";
};

// The three checkpoints of one draft, beside the tiny target in `target_dir`.
DraftDirs write_drafts(const ErgoConfig& target, int head_rows = 256) {
  // Keep block 0, skip block 1 and take the remaining blocks in order.
  const auto head_id = [](int row) { return row < 128 ? row : 128 + row; };
  using glmrng::Rng;
  using glmrng::seed_for;
  const auto random = [](const std::string& name, int64_t rows, int64_t cols, int bits) {
    Rng rng(seed_for("draft." + name));
    return dgpp::exl3_random_matrix(rng, rows, cols, bits, 1.5f / std::sqrt(static_cast<float>(cols)), 1.0f);
  };
  std::vector<Tensor> shared, dense, packed;
  const auto norm = [&](const std::string& name, int64_t n) {
    Rng rng(seed_for("draft." + name));
    shared.push_back(bf16_tensor(name, {n}, [&](size_t) { return 0.9f + 0.1f * (rng.unit() + 1.0f); }));
  };
  for (int l = 0; l < kLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    norm(p + "input_layernorm.weight", kH);
    norm(p + "post_attention_layernorm.weight", kH);
    norm(p + "self_attn.q_norm.weight", 128);
    norm(p + "self_attn.k_norm.weight", 128);
    // A width a class, so every compiled product runs.
    const Exl3HostMatrix qkv = random(p + "qkv", kQ + 2 * kKv, kH, 5);
    const Exl3HostMatrix o = random(p + "o", kH, kQ, 4);
    const Exl3HostMatrix gate = random(p + "gate", kInter, kH, 4);
    const Exl3HostMatrix up = random(p + "up", kInter, kH, 3);
    const Exl3HostMatrix down = random(p + "down", kH, kInter, 6);
    push_exl3(&packed, p + "self_attn.qkv_proj", qkv);
    push_exl3(&packed, p + "self_attn.o_proj", o);
    push_exl3(&packed, p + "mlp.gate_proj", gate);
    push_exl3(&packed, p + "mlp.up_proj", up);
    push_exl3(&packed, p + "mlp.down_proj", down);
    const std::vector<double> wqkv = dgpp::exl3_reconstruct(qkv);
    dense.push_back(decoded_rows(p + "self_attn.q_proj.weight", wqkv, kH, 0, kQ));
    dense.push_back(decoded_rows(p + "self_attn.k_proj.weight", wqkv, kH, kQ, kKv));
    dense.push_back(decoded_rows(p + "self_attn.v_proj.weight", wqkv, kH, kQ + kKv, kKv));
    dense.push_back(decoded_rows(p + "self_attn.o_proj.weight", dgpp::exl3_reconstruct(o), kQ, 0, kH));
    dense.push_back(decoded_rows(p + "mlp.gate_proj.weight", dgpp::exl3_reconstruct(gate), kH, 0, kInter));
    dense.push_back(decoded_rows(p + "mlp.up_proj.weight", dgpp::exl3_reconstruct(up), kH, 0, kInter));
    dense.push_back(decoded_rows(p + "mlp.down_proj.weight", dgpp::exl3_reconstruct(down), kInter, 0, kH));
  }
  const Exl3HostMatrix fc = random("fc", kH, int64_t{kTapCount} * kH, 4);
  push_exl3(&packed, "fc", fc);
  dense.push_back(decoded_rows("fc.weight", dgpp::exl3_reconstruct(fc), int64_t{kTapCount} * kH, 0, kH));
  norm("hidden_norm.weight", kH);
  norm("norm.weight", kH);
  {
    Rng rng(seed_for("draft.heads"));
    shared.push_back(bf16_tensor("markov_head.markov_w1.weight", {target.vocab_size, kRank}, [&](size_t) { return 0.08f * rng.unit(); }));
    shared.push_back(bf16_tensor("confidence_head.proj.weight", {1, kH + kRank}, [&](size_t) { return 0.02f * rng.unit(); }));
    shared.push_back(bf16_tensor("confidence_head.proj.bias", {1}, [&](size_t) { return 0.1f; }));
  }
  std::vector<float> w2(static_cast<size_t>(target.vocab_size) * kRank);
  {
    Rng rng(seed_for("draft.w2"));
    for (auto& v : w2) v = 0.08f * rng.unit();
  }
  const Tensor w2_full = bf16_tensor("markov_head.markov_w2.weight", {target.vocab_size, kRank}, [&](size_t i) { return w2[i]; });
  const Tensor w2_head = bf16_tensor("markov_head.markov_w2.weight", {head_rows, kRank}, [&](size_t i) {
    return w2[static_cast<size_t>(head_id(static_cast<int>(i / kRank))) * kRank + i % kRank];
  });

  // The head pack's head: the kept blocks of the target's own head, tile for
  // tile, so a head row is the target's row for its id.
  std::vector<Tensor> head_tensors;
  {
    const auto table = dgpp::ergo_expected_global_tensors(target);
    const auto find = [&](const std::string& name) -> const dgpp::ErgoExpectedTensor& {
      for (const auto& e : table)
        if (e.name == name) return e;
      throw std::runtime_error("the target fixture has no " + name);
    };
    const auto& et = find("output.trellis");
    const std::vector<uint8_t> trellis = ergofx::tensor_bytes(et), suh = ergofx::tensor_bytes(find("output.suh")),
                               svh = ergofx::tensor_bytes(find("output.svh"));
    const int64_t kt_n = et.shape[0], nt_n = et.shape[1];
    const int bits = static_cast<int>(et.shape[2] / kExl3Tile);
    require(kt_n == kH / kExl3Tile && nt_n == target.vocab_size / kExl3Tile, "the target head's geometry");
    const size_t tb = dgpp::exl3_tile_bytes(bits);
    const int64_t nd = head_rows / kExl3Tile;
    Tensor t{"draft_head.trellis", DType::I16, {kt_n, nd, et.shape[2]}, std::vector<uint8_t>(static_cast<size_t>(kt_n * nd) * tb)};
    for (int64_t kt = 0; kt < kt_n; ++kt)
      for (int64_t n = 0; n < nd; ++n)
        std::memcpy(&t.bytes[static_cast<size_t>(kt * nd + n) * tb],
                    &trellis[static_cast<size_t>(kt * nt_n + head_id(static_cast<int>(n) * kExl3Tile) / kExl3Tile) * tb], tb);
    head_tensors.push_back(std::move(t));
    head_tensors.push_back(Tensor{"draft_head.suh", DType::F16, {kH}, suh});
    Tensor v{"draft_head.svh", DType::F16, {head_rows}, std::vector<uint8_t>(static_cast<size_t>(head_rows) * 2)};
    for (int r = 0; r < head_rows; ++r) std::memcpy(&v.bytes[static_cast<size_t>(r) * 2], &svh[static_cast<size_t>(head_id(r)) * 2], 2);
    head_tensors.push_back(std::move(v));
    Tensor marker{"draft_head.mul1", DType::I32, {}, std::vector<uint8_t>(4)};
    const int32_t value = dgpp::kExl3Mul1Marker;
    std::memcpy(marker.bytes.data(), &value, 4);
    head_tensors.push_back(std::move(marker));
    Tensor d2t{"d2t", DType::I32, {head_rows}, std::vector<uint8_t>(static_cast<size_t>(head_rows) * 4)};
    for (int r = 0; r < head_rows; ++r) {
      const int32_t id = head_id(r);
      std::memcpy(&d2t.bytes[static_cast<size_t>(r) * 4], &id, 4);
    }
    head_tensors.push_back(std::move(d2t));
    require(bits == 6, "the fixture's head width");
  }

  DraftDirs dirs;
  const auto with = [&](std::vector<Tensor> a, const std::vector<Tensor>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  const std::string widths = "\"exl3\": {\"qkv\": 5, \"o\": 4, \"gate\": 4, \"up\": 3, \"down\": 6, \"fc\": 4";
  write_dir(dirs.bf16, draft_config_json(target.vocab_size, ""), with(with(shared, dense), {w2_full}));
  write_dir(dirs.exl3, draft_config_json(target.vocab_size, ",\n  " + widths + "}"), with(with(shared, packed), {w2_full}));
  write_dir(dirs.head, draft_config_json(target.vocab_size, ",\n  \"draft_vocab_size\": " + std::to_string(head_rows) + ",\n  " + widths + ", \"head\": 6}"),
            with(with(with(shared, packed), {w2_head}), head_tensors));
  return dirs;
}

// ---- the worlds --------------------------------------------------------------

int wait_timeout_ms() {
  const char* v = std::getenv("DGPP_TEST_WAIT_TIMEOUT_MS");
  return v ? std::atoi(v) : 60000;
}

BusOptions loop_options(int rank, int world, uint16_t port) {
  BusOptions o;
  o.world_size = world;
  o.my_rank = rank;
  o.rendezvous_port = port;
  o.rendezvous_host = rank == 0 ? "" : "127.0.0.1";
  o.rendezvous_timeout_ms = 20000;
  o.lat_slots = 8;
  o.lat_slot_bytes = 262144;
  o.bulk_slots = 8;
  o.bulk_slot_bytes = 262144;
  o.qp_depth = 1024;
  o.completion_timeout_ms = [] {
    const char* ms = std::getenv("DGPP_TEST_BUS_TIMEOUT_MS");
    return ms ? std::atoi(ms) : 5000;
  }();
  o.consumer_deadline_s = [] {
    const char* s = std::getenv("DGPP_TEST_CONSUMER_DEADLINE_S");
    return s ? std::atof(s) : 20.0;
  }();
  o.launch_consumers = false;
  return o;
}

std::vector<std::unique_ptr<CollectiveBus>> start_world(int world, uint16_t port) {
  std::vector<std::unique_ptr<CollectiveBus>> out;
  for (int r = 0; r < world; ++r) out.push_back(std::make_unique<CollectiveBus>(loop_options(r, world, port)));
  std::vector<std::string> errors(static_cast<size_t>(world));
  std::thread listener([&] {
    if (!out[0]->start(&errors[0])) DGPP_LOG_ERROR("ergo draft world rank 0: {}", errors[0]);
  });
  std::vector<std::thread> connectors;
  for (int r = 1; r < world; ++r)
    connectors.emplace_back([&, r] {
      if (!out[static_cast<size_t>(r)]->start(&errors[static_cast<size_t>(r)]))
        DGPP_LOG_ERROR("ergo draft world rank {}: {}", r, errors[static_cast<size_t>(r)]);
    });
  listener.join();
  for (auto& t : connectors) t.join();
  for (int r = 0; r < world; ++r)
    if (!errors[static_cast<size_t>(r)].empty()) return {};
  return out;
}

struct ConstructBarrier {
  std::mutex mu;
  std::condition_variable cv;
  int left;
  explicit ConstructBarrier(int world) : left(world) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lock(mu);
    if (--left == 0) cv.notify_all();
    else cv.wait(lock, [this] { return left == 0; });
  }
};

constexpr int kPrompts = 12;
constexpr int kMaxTokens = 64;
constexpr int64_t kCache = 512;
constexpr int kWorld = 2;
constexpr uint16_t kPort = 29981;

std::vector<int64_t> prompt_tokens(int i) {
  const int n = 12 + (i * 5) % 19;
  std::vector<int64_t> t(static_cast<size_t>(n));
  uint64_t s = 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1);
  for (auto& v : t) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    v = static_cast<int64_t>(s % kVocab);
  }
  return t;
}

// A block a prompt: the proposals behind the prefill's own pick.
using Blocks = std::vector<std::vector<int32_t>>;

template <class Engine>
Blocks blocks_of(ErgoModel& model, Engine& engine) {
  Blocks out;
  for (int i = 0; i < kPrompts; ++i) {
    const std::vector<int64_t> prompt = prompt_tokens(i);
    const int32_t first = engine.prefill(0, prompt);
    engine.reserve(0, static_cast<int64_t>(prompt.size()) + 16);
    std::vector<int32_t> drafts;
    require(model.dflash2_draft(0, first, &drafts), "the draft declined a block");
    require(static_cast<int>(drafts.size()) == model.dflash2_drafts(), "a block's proposal count");
    out.push_back(std::move(drafts));
    engine.close(0);
  }
  return out;
}

Blocks world1_blocks(const ErgoConfig& cfg, const std::string& dir, const std::string& draft) {
  ErgoModel m(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, nullptr, 0, 1, 1, false, 0, false, draft);
  std::vector<float> margins;
  EagerEngineAdapter<ErgoModel> eng(&m, 1, engine_ties::margin_pick(cfg.vocab_size, &margins));
  return blocks_of(m, eng);
}

struct RankOutcome {
  std::string error;
  Blocks blocks;
};

struct CountingReducer final : dgpp::BoundaryReducer {
  BusBoundaryReducer inner;
  int conf_elems = 0;
  int conf_broadcasts = 0;
  CountingReducer(CollectiveBus& bus, int timeout_ms, int conf_elems_in)
      : inner(bus, timeout_ms), conf_elems(conf_elems_in) {}
  uint16_t* stage(int rows, int hidden) override { return inner.stage(rows, hidden); }
  void reduce(uint16_t* partial, int rows, int hidden) override {
    if (rows == 1 && hidden == conf_elems) ++conf_broadcasts;
    inner.reduce(partial, rows, hidden);
  }
  bool can_partition_tokens(int extra_graph_nodes) const override {
    return inner.can_partition_tokens(extra_graph_nodes);
  }
  bool token_partition(uint16_t* p, int r, int h, bool scatter) override {
    return inner.token_partition(p, r, h, scatter);
  }
  bool gather_dealt(int units, size_t unit_elems) const override {
    return inner.gather_dealt(units, unit_elems);
  }
  int gather_owner(int unit, int units, size_t unit_elems, int world) const override {
    return inner.gather_owner(unit, units, unit_elems, world);
  }
  bool all_gather(uint16_t* buf, int units, size_t unit_elems) override {
    return inner.all_gather(buf, units, unit_elems);
  }
};

void rank_work(int r, int world, const ErgoConfig& cfg, const std::string& dir,
               const std::string& draft, CollectiveBus* bus, ConstructBarrier* barrier,
               RankOutcome* out) {
  bool arrived = false;
  const auto arrive_once = [&] {
    if (arrived) return;
    arrived = true;
    barrier->arrive_and_wait();
  };
  uint16_t* scratch = nullptr;
  try {
    CountingReducer reducer(*bus, wait_timeout_ms(), /*conf_elems=*/7 * 6);
    ErgoModel m(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, world, 1, false, 0, false, draft);
    DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&scratch), sizeof(uint16_t) * dgpp::kPickScratchElems(world),
                               cudaHostAllocDefault));
    arrive_once();
    EagerEngineAdapter<ErgoModel> eng(
        &m, 1, dgpp::make_fabric_pick(bus, r, world, scratch, cfg.vocab_size, wait_timeout_ms()));
    out->blocks = blocks_of(m, eng);
    require(reducer.conf_broadcasts == 0,
            "ordinary TP world=2 should not issue hybrid confidence broadcasts");
    cudaFreeHost(scratch);
  } catch (const std::exception& e) {
    if (scratch) cudaFreeHost(scratch);
    out->error = "rank " + std::to_string(r) + ": " + e.what();
    arrive_once();
  }
}

Blocks world_blocks(int world, const ErgoConfig& cfg, const std::string& dir,
                    const std::string& draft, uint16_t port) {
  std::vector<std::unique_ptr<CollectiveBus>> buses = start_world(world, port);
  require(!buses.empty(), "the loopback bus world failed to start");
  std::vector<RankOutcome> outs(static_cast<size_t>(world));
  ConstructBarrier barrier(world);
  std::vector<std::thread> workers;
  for (int r = 0; r < world; ++r)
    workers.emplace_back(rank_work, r, world, std::cref(cfg), std::cref(dir), std::cref(draft),
                         buses[static_cast<size_t>(r)].get(), &barrier,
                         &outs[static_cast<size_t>(r)]);
  for (auto& t : workers) t.join();
  for (const auto& o : outs) require(o.error.empty(), o.error);
  for (int r = 1; r < world; ++r)
    require(outs[static_cast<size_t>(r)].blocks == outs[0].blocks,
            "the ranks of a world propose different blocks");
  return outs[0].blocks;
}

Blocks world2_blocks(const ErgoConfig& cfg, const std::string& dir, const std::string& draft,
                     uint16_t port) {
  return world_blocks(kWorld, cfg, dir, draft, port);
}

// The proposals two drafts of one function share: a block counts up to its
// first difference.
struct Agreement {
  int blocks_first3 = 0;  // blocks whose first three proposals agree
  int leading = 0;        // proposals before a block's first difference
  int total = 0;
};
Agreement agreement(const Blocks& a, const Blocks& b) {
  Agreement g;
  require(a.size() == b.size(), "block counts");
  for (size_t i = 0; i < a.size(); ++i) {
    size_t n = 0;
    while (n < a[i].size() && n < b[i].size() && a[i][n] == b[i][n]) ++n;
    g.leading += static_cast<int>(n);
    g.total += static_cast<int>(a[i].size());
    if (n >= 3) ++g.blocks_first3;
  }
  return g;
}
void same_function(const Blocks& a, const Blocks& b, const std::string& what) {
  const Agreement g = agreement(a, b);
  std::printf("%s: %d of %d blocks agree on three proposals, %d of %d proposals before a first difference\n",
              what.c_str(), g.blocks_first3, static_cast<int>(a.size()), g.leading, g.total);
  // Half the blocks: a near tie ends a block's agreement early, and a draft
  // of another function agrees on three proposals about never.
  require(g.blocks_first3 * 2 >= static_cast<int>(a.size()), what + ": the drafts are not one function");
}

// The head pack against the pack through the target's head. Its head rows
// are the target's for the kept ids, so where the whole-vocabulary proposal
// is a kept id and the blocks agree so far, the head pack proposes it too.
void head_follows(const Blocks& head, const Blocks& full, const std::string& what) {
  int comparable = 0, same = 0;
  for (size_t i = 0; i < head.size(); ++i) {
    for (const int32_t id : head[i])
      require(id >= 0 && id < kVocab && (id / 128) % 2 == 0, what + ": a proposal outside the head's ids");
    for (size_t n = 0; n < head[i].size(); ++n) {
      if ((full[i][n] / 128) % 2 != 0) break;  // the whole-vocabulary winner is not a head row
      ++comparable;
      if (head[i][n] != full[i][n]) break;
      ++same;
    }
  }
  std::printf("%s: %d of %d comparable proposals equal the whole-vocabulary draft's\n", what.c_str(), same, comparable);
  require(comparable >= 6, what + ": too few comparable proposals for a verdict");
  require(same * 10 >= comparable * 8, what + ": the head pack's rows are not the target's rows for their ids");
}

}  // namespace

DGPP_TEST(ergo_draft_packs_are_one_function_at_worlds_1_and_2) {
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_draft_target_fixture";
  ergofx::write_fixture(dir);
  const DraftDirs drafts = write_drafts(cfg);

  const Blocks bf16_1 = world1_blocks(cfg, dir, drafts.bf16);
  const Blocks exl3_1 = world1_blocks(cfg, dir, drafts.exl3);
  const Blocks head_1 = world1_blocks(cfg, dir, drafts.head);
  same_function(exl3_1, bf16_1, "world 1, the EXL3 pack against the bf16 checkpoint");
  head_follows(head_1, exl3_1, "world 1, the head pack");

  const Blocks bf16_2 = world2_blocks(cfg, dir, drafts.bf16, kPort);
  const Blocks exl3_2 = world2_blocks(cfg, dir, drafts.exl3, kPort + 1);
  const Blocks head_2 = world2_blocks(cfg, dir, drafts.head, kPort + 2);
  same_function(bf16_2, bf16_1, "the bf16 checkpoint, world 2 against world 1");
  same_function(exl3_2, exl3_1, "the EXL3 pack, world 2 against world 1");
  same_function(head_2, head_1, "the head pack, world 2 against world 1");
  head_follows(head_2, exl3_2, "world 2, the head pack");
}

DGPP_TEST(ergo_draft_uneven_head_uses_whole_rotation_blocks) {
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_draft_target_fixture";
  ergofx::write_fixture(dir);
  const DraftDirs drafts = write_drafts(cfg, 384);
  const Blocks reference = world1_blocks(cfg, dir, drafts.head);
  const Blocks split = world2_blocks(cfg, dir, drafts.head, kPort + 8);
  same_function(split, reference, "the head pack, 256 and 128 rows against one rank");
}

// An uneven world: three ranks hold the draft's 4 key/value
// heads as 2/1/1 and its 32 MLP blocks as 10/11/11, and the projection's
// rows stay whole on every rank (2048 is not three whole 128-row shares).
// The small head pack has only two blocks for these three ranks.
DGPP_TEST(ergo_draft_is_one_function_at_an_uneven_world_of_3) {
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_draft_target_fixture";
  ergofx::write_fixture(dir);
  const DraftDirs drafts = write_drafts(cfg);
  const Blocks bf16_1 = world1_blocks(cfg, dir, drafts.bf16);
  const Blocks exl3_1 = world1_blocks(cfg, dir, drafts.exl3);
  const Blocks bf16_3 = world_blocks(3, cfg, dir, drafts.bf16, kPort + 6);
  const Blocks exl3_3 = world_blocks(3, cfg, dir, drafts.exl3, kPort + 7);
  same_function(bf16_3, bf16_1, "the bf16 checkpoint, world 3 against world 1");
  same_function(exl3_3, exl3_1, "the EXL3 pack, world 3 against world 1");
}

// A snapshot behind a multi-row step carries the draft's context too. The
// draft reads planes that ride the pool's blocks, written for every row a
// target run feeds, so the state a few rows behind the position holds the
// planes before it. A slot opened from such a snapshot proposes the block a
// slot that reached the position by single steps proposes, and its target
// rows are the same rows.
DGPP_TEST(ergo_draft_context_survives_a_snapshot_behind_a_step) {
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_draft_target_fixture";
  ergofx::write_fixture(dir);
  const DraftDirs drafts = write_drafts(cfg);
  ErgoModel m(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, nullptr, 0, 1, /*max_requests=*/2, false, 0, false,
              drafts.exl3);
  require(m.dflash2_enabled() && m.snapshots_behind(), "the draft is on and the family snapshots behind its position");
  const int V = cfg.vocab_size, T = dgpp::kSpecRows;
  const auto argmax = [&](const std::vector<float>& row) {
    return static_cast<int64_t>(std::max_element(row.end() - V, row.end()) - (row.end() - V));
  };
  uint8_t* blob = nullptr;
  DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&blob), m.session_snapshot_bytes()));
  int checked = 0;
  for (int i = 0; i < 3; ++i) {
    const std::vector<int64_t> prompt = prompt_tokens(i);
    const int64_t n = static_cast<int64_t>(prompt.size());
    // The scalar chain: the tokens, and at every position the block the
    // draft proposes for the pending token and the row the target computes.
    std::vector<int64_t> tokens;
    std::vector<std::vector<int32_t>> blocks;
    std::vector<std::vector<float>> rows;
    {
      ErgoModel::Outputs o = m.session_prefill(0, prompt);
      tokens.push_back(argmax(o.logits));
      for (int s = 0; s <= T; ++s) {
        std::vector<int32_t> block;
        require(m.dflash2_draft(0, tokens.back(), &block), "the draft declined a block on the chain");
        blocks.push_back(std::move(block));
        o = m.session_step(0, tokens.back());
        rows.push_back(o.logits);
        tokens.push_back(argmax(o.logits));
      }
      m.session_close(0);
    }
    // One verify of T rows, then the state after its first j rows from behind.
    for (int j = 1; j < T; ++j) {
      (void)m.session_prefill(0, prompt);
      (void)m.session_verify(0, std::vector<int64_t>(tokens.begin(), tokens.begin() + T));
      const ErgoModel::SessionSnapshotMeta meta = m.session_snapshot_behind(0, blob, T - j);
      require(meta.position == n + j, "the snapshot stands j rows into the step");
      m.session_attach(1, blob, meta);
      std::vector<int32_t> block;
      require(m.dflash2_draft(1, tokens[static_cast<size_t>(j)], &block), "the draft declined a block after the attach");
      require(block == blocks[static_cast<size_t>(j)],
              "prompt " + std::to_string(i) + ", " + std::to_string(T - j) +
                  " rows behind: the attached slot's draft proposes another block than the scalar chain's");
      const ErgoModel::Outputs hot = m.session_step(1, tokens[static_cast<size_t>(j)]);
      require(hot.logits.size() == rows[static_cast<size_t>(j)].size() &&
                  std::memcmp(hot.logits.data(), rows[static_cast<size_t>(j)].data(), hot.logits.size() * sizeof(float)) == 0,
              "prompt " + std::to_string(i) + ", " + std::to_string(T - j) +
                  " rows behind: the attached slot's row is not the scalar chain's");
      m.session_close(0);
      m.session_close(1);
      m.session_release_snapshot(meta);
      require(m.kv_blocks_in_use() == 0, "every block released with the entry");
      ++checked;
    }
  }
  cudaFree(blob);
  std::printf("[ OK ] %d snapshots behind a %d-row step with the draft on: the same block proposed, the same row computed\n",
              checked, T);
}

DGPP_TEST(ergo_draft_pack_refuses_the_fp8_conversion) {
  const ErgoConfig cfg = ergofx::tiny_config();
  const std::string dir = "ergo_draft_target_fixture";
  ergofx::write_fixture(dir);
  const DraftDirs drafts = write_drafts(cfg);
  bool refused = false;
  try {
    ErgoModel m(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, nullptr, 0, 1, 1, false, 0, false, drafts.exl3,
                dgpp::LatentFormat::kBf16, /*draft_fp8=*/true);
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("EXL3") != std::string::npos;
  }
  require(refused, "an EXL3 draft pack took the load-time fp8 conversion");
}

DGPP_TEST(ergo_draft_ep_loopback_world_5_4plus1) {
  struct EpGuard {
    bool prev;
    explicit EpGuard(bool on) : prev(ErgoModel::expert_parallel()) { ErgoModel::set_expert_parallel(on); }
    ~EpGuard() { ErgoModel::set_expert_parallel(prev); }
  };
  // The reduced vocabulary needs a whole rotation block for each of
  // the four tensor-parallel ranks and a mapping on the fifth rank.
  std::string json = ergofx::tiny_config_json();
  const std::string vocab = "\"vocab_size\": 512";
  json.replace(json.find(vocab), vocab.size(), "\"vocab_size\": 1024");
  const ErgoConfig cfg = ErgoConfig::parse(dgpp::minijson::parse(json).root);
  const std::string dir = "ergo_draft_target_fixture";
  ergofx::write_fixture(cfg, dir, json);
  const DraftDirs drafts = write_drafts(cfg, 512);

  const Blocks bf16_1 = world1_blocks(cfg, dir, drafts.bf16);
  const Blocks exl3_1 = world1_blocks(cfg, dir, drafts.exl3);

  const Blocks head_1 = world1_blocks(cfg, dir, drafts.head);
  EpGuard ep(true);
  constexpr int kEpWorld = 5;
  auto run_world5 = [&](const std::string& draft, uint16_t port) -> Blocks {
    const auto plan0 = ErgoModel::plan_memory(cfg, kMaxTokens, kCache, 0, kEpWorld, ErgoResidency::Resident, 1, false,
                                              0, false, draft);
    const auto plan4 = ErgoModel::plan_memory(cfg, kMaxTokens, kCache, 4, kEpWorld, ErgoResidency::Resident, 1, false,
                                              0, false, draft);
    require(plan4.total_bytes() < plan0.total_bytes(),
            "ep_only rank 4 memory plan with DSpark should be smaller than KV rank 0");
    std::vector<std::unique_ptr<CollectiveBus>> buses = start_world(kEpWorld, port);
    require(!buses.empty(), "the EP=5 draft loopback bus world failed to start");
    std::vector<RankOutcome> outs(kEpWorld);
    std::vector<std::vector<float>> confs(kEpWorld);
    ConstructBarrier barrier(kEpWorld);
    std::vector<std::thread> workers;
    for (int r = 0; r < kEpWorld; ++r) {
      workers.emplace_back([&, r] {
        bool arrived = false;
        const auto arrive_once = [&] {
          if (arrived) return;
          arrived = true;
          barrier.arrive_and_wait();
        };
        uint16_t* scratch = nullptr;
        try {
          CountingReducer reducer(*buses[static_cast<size_t>(r)], wait_timeout_ms(), /*conf_elems=*/7 * 6);
          ErgoModel m(cfg, dir, kMaxTokens, kCache, ErgoResidency::Resident, &reducer, r, kEpWorld, 1, false, 0, false,
                      draft);
          DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&scratch),
                                     sizeof(uint16_t) * dgpp::kPickScratchElems(kEpWorld), cudaHostAllocDefault));
          arrive_once();
          EagerEngineAdapter<ErgoModel> eng(
              &m, 1,
              dgpp::make_fabric_pick(buses[static_cast<size_t>(r)].get(), r, kEpWorld, scratch, cfg.vocab_size,
                                     wait_timeout_ms()));
          outs[static_cast<size_t>(r)].blocks = blocks_of(m, eng);
          require(reducer.conf_broadcasts == static_cast<int>(outs[static_cast<size_t>(r)].blocks.size()),
                  "EP=5 hybrid world should issue one confidence broadcast per proposal pass");
          confs[static_cast<size_t>(r)].resize(outs[static_cast<size_t>(r)].blocks.back().size());
          DGPP_CUDA_OK(cudaMemcpy(confs[static_cast<size_t>(r)].data(), m.dflash2_confidence(),
                                  confs[static_cast<size_t>(r)].size() * sizeof(float), cudaMemcpyDeviceToHost));
          cudaFreeHost(scratch);
        } catch (const std::exception& e) {
          if (scratch) cudaFreeHost(scratch);
          outs[static_cast<size_t>(r)].error = "rank " + std::to_string(r) + ": " + e.what();
          arrive_once();
        }
      });
    }
    for (auto& t : workers) t.join();
    for (const auto& o : outs) require(o.error.empty(), o.error);
    bool any_nonzero_conf = false;
    for (float c : confs[0])
      if (c != 0.0f) any_nonzero_conf = true;
    require(any_nonzero_conf, "EP=5 draft rank 0 confidence should be non-zero");
    for (int r = 1; r < kEpWorld; ++r) {
      require(outs[static_cast<size_t>(r)].blocks == outs[0].blocks,
              "EP=5 draft ranks propose different blocks (rank " + std::to_string(r) + ")");
      require(confs[static_cast<size_t>(r)] == confs[0],
              "EP=5 draft ranks disagree on confidence scores (rank " + std::to_string(r) + ")");
    }
    return outs[0].blocks;
  };

  const Blocks bf16_5 = run_world5(drafts.bf16, kPort + 10);
  const Blocks exl3_5 = run_world5(drafts.exl3, kPort + 11);
  const Blocks head_5 = run_world5(drafts.head, kPort + 12);
  same_function(head_5, head_1, "the independent draft head, EP=5 (4+1) against world 1");
  same_function(bf16_5, bf16_1, "the bf16 draft, EP=5 (4+1) against world 1");
  same_function(exl3_5, exl3_1, "the EXL3 draft, EP=5 (4+1) against world 1");
}

int main() {
  ::setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
  return dgpp::test::run_all();
}
