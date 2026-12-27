#include "models/hy41/forward.hpp"

#include <algorithm>
#ifdef DGPP_HY41_SERIAL_EXPERTS
#include <cstdlib>
#endif
#include <limits>
#include <optional>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "kernels/l2_prefetch.hpp"
#include "models/hy41/attention.hpp"
#include "models/hy41/dfly_session.hpp"
#include "models/hy41/engram.hpp"
#include "models/hy41/kernels.hpp"
#include "models/hy41/overlap.hpp"
#include "models/hy41/projections.hpp"
#include "models/hy41/vision.hpp"

namespace dgpp {
namespace hy41 {
namespace {

int64_t pool_tokens(int rows, int64_t tokens) {
  if (rows < 1 || rows > 65535 || tokens <= 0 || tokens > std::numeric_limits<int>::max() - kBlock)
    throw std::invalid_argument("Hy4.1: invalid row or pool capacity");
  return (std::max<int64_t>(tokens, rows) + kBlock - 1) / kBlock * kBlock;
}

// Size and lay out the same allocation. The large temporaries for
// attention, Engram and expert products have disjoint lifetimes.
struct Work {
  uint8_t* data;
  size_t bytes = 0;
  template <class T>
  T* take(size_t count) {
    T* p = data ? reinterpret_cast<T*>(data + bytes) : nullptr;
    bytes = (bytes + sizeof(T) * count + 255) & ~size_t(255);
    return p;
  }
  B *residual, *x, *boundary, *shared, *y, *gate, *up, *swiglu, *latent, *activation;
  float *mixes, *post, *projections, *scores, *biased, *weights, *partial;
  int32_t* ids;
  Routes routes;
  ExpertHandoff* handoff;
  uint8_t* attention;
  Work(const Hy41TextConfig& c, int world, size_t rows, int64_t tokens, uint8_t* base = nullptr)
      : data(base) {
    const int H = c.hidden_size, R = c.routed_expert_hidden_size, E = c.n_routed_experts;
    const int K = c.num_experts_per_tok, I = c.moe_intermediate_size;
    const int dense_width = std::max(c.intermediate_size / world, I);
    residual = take<B>(rows * 4 * H);
    x = take<B>(rows * H);
    boundary = take<B>(rows * std::max({kEngramWidth, H, R}));
    mixes = take<float>(rows * 8);
    post = take<float>(rows * 4);
    const size_t overlay = bytes;
    projections = take<float>(rows * 5 * H);
    const size_t engram_end = bytes;
    bytes = overlay;
    attention = take<uint8_t>(attention_bytes(c, world, int(rows), tokens));
    const size_t attention_end = bytes;
    bytes = overlay;
    shared = take<B>(rows * H);
    y = take<B>(rows * H);
    gate = take<B>(rows * dense_width);
    up = take<B>(rows * dense_width);
    swiglu = take<B>(rows * dense_width);
    scores = take<float>(rows * E);
    biased = take<float>(rows * E);
    weights = take<float>(rows * K);
    ids = take<int32_t>(rows * K);
    latent = take<B>(rows * R);
    routes.gather = take<int32_t>(rows * (K + 1));
    routes.slot_row = take<int32_t>(rows * K);
    routes.segments = take<MoeSegment>(E + 1);
    routes.tiles = take<MoeTile>(tile_capacity(int(rows), E, K));
    routes.tile_count = take<int32_t>(1);
    // Work is sized for max_tokens_, even for a one-row capture. Reserve
    // one reusable slot and select the pipeline using the live row count.
    handoff = take<ExpertHandoff>(1);
    activation = take<B>(rows * K * (I / world));
    partial = take<float>(rows * K * R);
    bytes = std::max({bytes, engram_end, attention_end});
  }
};

Hyper hyper(const Weights& w, const std::string& prefix) {
  return {w.f(prefix + "fn"), w.f(prefix + "base"), w.f(prefix + "scale")};
}
}  // namespace

void Pool::allocate_planes(const Hy41TextConfig& c, int slots, int64_t tokens) {
  init(slots, kBlock, tokens / kBlock);
  auto make = [&](size_t bytes) {
    storage_.push_back(allocate(bytes * tokens));
    auto* ptr = storage_.back().get();
    planes_.push_back({ptr, bytes * kBlock});
    return ptr;
  };
  for (int i = 0; i < c.num_hidden_layers; ++i) make(cache_bytes(c, i));
  ids_ = reinterpret_cast<int32_t*>(make(sizeof(int32_t)));
  if (c.dfly_depth) {
    hidden_ = reinterpret_cast<B*>(make(c.hidden_size * sizeof(B)));
    // The current four-token group is implicit. With no earlier
    // groups the attention kernel never consults an index plane.
    const int prior = c.index_topk / 4 - 1;
    if (prior > 0) {
      groups_.resize(c.num_hidden_layers);
      for (int l : c.dfly_layers)
        groups_[l] = reinterpret_cast<int32_t*>(make(prior * sizeof(int32_t)));
    }
  }
  if (c.vision) mrope_ = reinterpret_cast<int32_t*>(make(4 * sizeof(int32_t)));
}

void Pool::copy_block_contents(int32_t src, int32_t dst, cudaStream_t stream) {
  for (const auto& p : planes_)
    DGPP_CUDA_OK(cudaMemcpyAsync(p.base + dst * p.block_bytes, p.base + src * p.block_bytes,
                                 p.block_bytes, cudaMemcpyDeviceToDevice, stream));
}
}  // namespace hy41

static Hy41TextConfig cache_layout(Hy41TextConfig layout, LatentFormat format) {
  if (format != LatentFormat::kBf16 && format != LatentFormat::kFp8)
    throw std::invalid_argument("Hy4.1: expected BF16 or FP8 KV");
  layout.fp8_kv = format == LatentFormat::kFp8;
  return layout;
}

size_t Hy41Model::kv_block_bytes_static(const Hy41TextConfig& c, int, int, LatentFormat format) {
  const auto layout = cache_layout(c, format);
  size_t bytes = sizeof(int32_t) * (c.vision ? 5 : 1);
  for (int i = 0; i < c.num_hidden_layers; ++i) bytes += hy41::cache_bytes(layout, i);
  if (c.dfly_depth)
    bytes += c.hidden_size * sizeof(hy41::B) +
             c.dfly_layers.size() * (c.index_topk / 4 - 1) * sizeof(int32_t);
  return bytes * hy41::kBlock;
}

MemoryPlan Hy41Model::plan_memory(const Hy41TextConfig& c, int rows, int64_t cache_tokens, int rank,
                                  int world, Hy41Residency, int slots, bool mtp, int decode_rows,
                                  LatentFormat format, bool serving_logits) {
  if (mtp != (c.dfly_depth > 0) || (mtp && (c.dfly_layers.empty() || c.dfly_depth > 7)))
    throw std::invalid_argument("Hy4.1: draft configuration must match engine.mtp");
  if (slots < 1 || slots > kPickMaxRequests || slots > decode_rows_cap() || decode_rows < 0 ||
      decode_rows > decode_rows_cap())
    throw std::invalid_argument("Hy4.1: invalid request or decode row capacity");
  if (c.eos_token_ids.empty()) throw std::invalid_argument("Hy4.1: missing EOS token");
  const int64_t tokens = hy41::pool_tokens(rows, cache_tokens);
  MemoryPlan plan;
  plan.context_tokens = std::min<int64_t>(tokens, c.max_position_embeddings);
  plan.add(c.mmap_engram ? "Hy4.1 resident weights excluding mapped Engram tables"
                         : "Hy4.1 resident weights including Engram heads",
           hy41::resident_bytes(c, rank, world));
  plan.add("bounded pinned loader staging (released before serving)", 0,
           hy41::staging_bytes(c, rank, world));
  if (size_t peak = hy41::encoding_bytes(c, rank, world))
    plan.add("BF12 host encoding workspace (released before serving)", 0, peak);
  if (c.mmap_engram)
    plan.add("file-backed Engram indices and gathered rows", 0, hy41::EngramGather::bytes(rows));
  plan.add(format == LatentFormat::kFp8 ? "paged FP8 latents, BF16 index keys and token history"
                                        : "paged BF16 latents, index keys and token history",
           kv_block_bytes_static(c, rank, world, format) * (tokens / hy41::kBlock) +
               PagedBlockTable::table_bytes(slots, tokens / hy41::kBlock));
  size_t device, pinned;
  session_core_plan_bytes(rows, slots, c.hidden_size, c.vocab_size / world, false, c.hidden_size,
                          &device, &pinned, decode_rows, serving_logits);
  plan.add("session rows and logits", device, pinned);
  plan.add("sublayer workspace and iHC streams", hy41::Work(c, world, rows, tokens).bytes);
  plan.add("dense GEMM workspace", gemm_ws_bytes_);
  if (mtp) {
    if (c.dfly_depth * slots > decode_rows_cap() || (decode_rows && decode_rows < c.dfly_depth + 1))
      throw std::invalid_argument("Hy4.1: DFly block exceeds decode row capacity");
    plan.add("DFly proposal workspace and feeds", hy41::DFlySession::device_bytes(c, world, slots),
             hy41::DFlySession::pinned_bytes(c, slots));
  }
  if (c.vision) plan.add("vision workspace", hy41::Vision::scratch_bytes());
  return plan;
}

Hy41Model::Hy41Model(const Hy41TextConfig& c, const std::string& checkpoint, int rows,
                     int64_t cache_tokens, Hy41Residency residency, BoundaryReducer* boundary,
                     int rank, int world, int slots, bool mtp, int decode_rows, LatentFormat format,
                     bool serving_logits)
    : cfg_(cache_layout(c, format)) {
  plan_memory(c, rows, cache_tokens, rank, world, residency, slots, mtp, decode_rows, format,
              serving_logits);
  if ((world > 1) != (boundary != nullptr))
    throw std::invalid_argument("Hy4.1: a boundary reducer is required exactly when world > 1");
  weights_ = Hy41LayerStream::load(c, checkpoint, rank, world);
  if (c.mmap_engram) mapped_engram_ = std::make_unique<hy41::EngramGather>(rows, weights_);
  SessionParams params;
  params.max_tokens = rows;
  params.max_cache_tokens = hy41::pool_tokens(rows, cache_tokens);
  params.rank = rank;
  params.world = world;
  params.boundary = boundary;
  params.max_requests = slots;
  params.decode_rows = decode_rows;
  params.logits_rows = compact_logits_rows(serving_logits, decode_rows, slots);
  params.vocab_size = c.vocab_size;
  params.hidden = c.hidden_size;
  params.lm_vocab_count = c.vocab_size / world;
  params.lm_vocab_begin = rank * params.lm_vocab_count;
  params.max_position_embeddings = c.max_position_embeddings;
  params.block_tokens = hy41::kBlock;
  params.eos = static_cast<int32_t>(c.eos_token_ids.front());
  init_session(params);
  if (boundary) boundary->bind_stream(stream_);
  pool_.allocate_planes(cfg_, slots, max_cache_tokens_);
  scratch_ = hy41::allocate(gemm_ws_bytes_ + hy41::Work(c, world, rows, max_cache_tokens_).bytes);
  gemm_ws_ = scratch_.get();
  streams_ = reinterpret_cast<uint16_t*>(scratch_.get() + gemm_ws_bytes_);
  // Every row uses the same reduction sequence, including a decoder
  // sharing a walk with a long reader and a short suffix after a cut.
  gemm_.set_decode_mma(true);
  if (mtp)
    dfly_ = std::make_unique<hy41::DFlySession>(cfg_, rank, world, slots, weights_.back(), pool_);
  if (c.vision) vision_ = std::make_unique<hy41::Vision>();
  if (world == 4 && !weights_.back().packed.empty()) {
    overlap_ = std::make_unique<hy41::DecodeOverlap>();
    overlap_->init();
  }
  if (boundary) DGPP_CUDA_OK(cudaEventCreateWithFlags(&routed_ready_, cudaEventDisableTiming));
}

Hy41Model::~Hy41Model() {
  if (routed_ready_) cudaEventDestroy(routed_ready_);
}

void Hy41Model::write_state_snapshot(int, uint8_t* dst, int) {
  DGPP_CUDA_OK(cudaMemsetAsync(dst, 0, snapshot_state_bytes(), stream_));
}

Hy41Model::Outputs Hy41Model::run_rows(const RowRun& run) {
  using namespace hy41;
  const auto in = begin_run(run);
  const int rows = run.T, H = cfg_.hidden_size, R = cfg_.routed_expert_hidden_size;
  const int K = cfg_.num_experts_per_tok;
  const auto stream = stream_;
  const Work w(cfg_, world_, max_tokens_, max_cache_tokens_, scratch_.get() + gemm_ws_bytes_);
  const TokenPages pages{pool_.token_ids(), pool_.device_tables(), int(pool_.total_blocks()),
                         in.req_ids, in.pos};
  const auto& g = weights_.back();
  embed(pages, in.tokens, g["model.embed_tokens.weight"], streams_, rows, H, stream);
  if (cfg_.vision) apply_images(run, in);
  const auto stage = [&](int width) {
    if (!boundary_) return w.boundary;
    auto* p = boundary_->stage(rows, width);
    if (!p && run.capture) throw std::runtime_error("Hy4.1: graph fold exceeds staging capacity");
    return p ? p : w.boundary;
  };
  const bool fuse_decode = run.decode && rows >= 1 && rows <= kDecodeHyperRows;
  // The high query can use up to 6 MiB. Verification at two through
  // four rows also overlaps the 7 MiB KV-B and 8 MiB output reads.
  const auto& settings = l2_prefetch_settings();
  const size_t budget = settings.boundary_window_bytes ? settings.boundary_window_bytes
                                                       : settings.window_bytes;
  const bool read_ahead = run.capture && fuse_decode && rows <= 4 && overlap_ && H == 3072 &&
                          cfg_.n_routed_experts == 512 && overlap_->reads.enabled() &&
                          settings.form == L2PrefetchForm::Load &&
                          overlap_->reads.boundary_rate() == PrefetchRate::Light &&
                          settings.ffn_rate.value_or(PrefetchRate::Light) == PrefetchRate::Light &&
                          budget >= (6u << 20);
  const bool read_kv = read_ahead && rows >= 2 && budget >= (7u << 20) &&
                       overlap_->reads.layer_rate() == PrefetchRate::Light &&
                       overlap_->reads.default_window_bytes() >= (8u << 20);
  // The scalar capture uses zero here and a one-slot batch uses one.
  // A short verifier can also contain several clients. Keep their old
  // product, and use the new schedule only with the measured light reads.
  const bool predecode_output = read_ahead && world_ == 4 && dfly_ && run.batch_requests <= 1;
  int handoffs = 0;
  const auto fold = [&](B* value, int width, bool preload = false) {
    if (!boundary_) return;
    if (!run.capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    if (preload && run.capture && fuse_decode && overlap_)
      boundary_->reduce_with_preload(value, rows, width);
    else
      boundary_->reduce(value, rows, width);
  };
  const auto read = [&](Hyper hc, const B* norm, B* dst, float* post) {
    collapse(hc, w.residual, norm, dst, w.mixes, post, rows, H, cfg_.rms_norm_eps, cfg_.hc_eps,
             cfg_.hc_magnitude, stream);
  };
  MoeConfig moe;
  moe.hidden = H;
  moe.inter = cfg_.moe_intermediate_size / world_;
  moe.n_experts = cfg_.n_routed_experts;
  moe.top_k = K;
  moe.n_shared_experts = 0;
  moe.routed_scaling_factor = cfg_.routed_scaling_factor;
  moe.swiglu_limit = cfg_.swiglu_limit;
  Outputs out;
  // Produce the following normalized input while the four residual
  // streams are still in the block. Only the TP4 projections below
  // leave their combined MoE output in owner order on the bus.
  const auto update = [&](const B* src, const B* shared, const B* norm, const Weights* next,
                          bool attention_next, const Projections* columns = nullptr) {
    if (next && (fuse_decode || rows >= 64)) {
      const auto hc =
          hyper(*next, attention_next ? "hc_attn_layer.hc_pre.hc_" : "hc_mlp_layer.hc_pre.hc_");
      const B* next_norm =
          (*next)[attention_next ? "input_layernorm.weight" : "post_attention_layernorm.weight"];
      if (expand_collapse(hc, columns ? w.boundary : src, shared, norm, next_norm, w.residual, w.x,
                          w.mixes, w.post, rows, H, cfg_.rms_norm_eps, cfg_.hc_eps,
                          cfg_.hc_magnitude, stream, columns != nullptr))
        return true;
    }
    // Engram, final readout and unsupported widths still need the
    // standalone expansion with a token-major input.
    if (columns) columns->unpack_output(w.boundary, w.y);
    expand(src, shared, norm, w.post, w.residual, rows, H, cfg_.rms_norm_eps, stream);
    return false;
  };
  bool input_ready = false;
  for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& layer = weights_[l];
    const auto matmul = [&](const B* a, const std::string& name, void* out, int n, int k,
                            GemmOut type = GemmOut::BF16) {
      linear(layer, name, a, out, rows, n, k, type, gemm_, gemm_ws_, gemm_ws_bytes_, stream);
    };
    if (cfg_.engram_vocab[l][0]) {
      auto* embeddings = stage(kEngramWidth);
      lookup(cfg_, layer, l, rank_, world_, pages, embeddings, rows, stream,
             mapped_engram_ ? mapped_engram_->layer(l) : nullptr);
      fold(embeddings, kEngramWidth);
      const bool split = run.capture && world_ == 4 && embeddings != w.boundary &&
                         split_engram(cfg_, layer, pages, embeddings, w.projections, w.residual,
                                      w.boundary, *boundary_, rows, rank_, stream);
      if (!split) {
        matmul(embeddings, "engram_layer.value_proj.weight", w.projections, H, kEngramWidth,
               GemmOut::F32);
        engram_keys(layer, embeddings, w.projections + size_t(rows) * H, rows, H, gemm_, gemm_ws_,
                    gemm_ws_bytes_, stream);
        inject(cfg_, layer, pages, w.projections, w.residual, rows, stream);
      }
    }
    if (!input_ready)
      read(hyper(layer, "hc_attn_layer.hc_pre.hc_"), layer["input_layernorm.weight"], w.x, w.post);
    B* attention_out = stage(H);
    BoundaryRead query{completion_nodes_}, key_value{completion_nodes_}, router{completion_nodes_};
    std::optional<AttentionGather> gather;
    // The attention result uses the reducer's stable slot. The local
    // message buffer is free until the first MoE projection.
    if (run.capture && overlap_ && rows <= 32 && attention_out != w.boundary)
      gather.emplace(*boundary_, w.boundary, rank_, overlap_->router, overlap_->ready,
                     overlap_->done, &overlap_->reads, read_ahead ? &query : nullptr,
                     read_kv ? &key_value : nullptr);
    attention(cfg_, world_, l, layer, rows, run.req, in.req_ids, in.pos, pages.tables, pages.blocks,
              pool_.layer(l), w.attention, w.x, attention_out, gemm_, gemm_ws_, gemm_ws_bytes_,
              stream, nullptr, pool_.mrope(), pool_.groups(l), gather ? &*gather : nullptr);
    // The packed graph computes complete dot products on the owner
    // of each output channel. The shared expert's activation travels
    // with the latent input. Keep both separate from the staged sum.
    std::optional<Projections> columns;
    if (cfg_.is_moe_layer(l) && run.capture && overlap_ && boundary_->can_gather_quarters() &&
        rows <= 32 && H == 3072 && R == 1536 && cfg_.moe_intermediate_size == 1536) {
      columns.emplace(layer, rank_, rows, stream);
      if (!columns->supported(w.x)) columns.reset();
    }
    if (columns && !(read_ahead && columns->prefetch_input(overlap_->reads)))
      overlap_->prefetch(stream, {columns->latent_down, columns->gate, columns->up}, rank_);
    if (columns && rows == 1 && read_ahead)
      router.fork(stream, layer["mlp.gate.weight"], size_t(cfg_.n_routed_experts) * H * sizeof(B));
    query.join(stream);
    fold(attention_out, H, /*preload=*/true);
    if (!update(attention_out, nullptr, layer["self_attn.post_proj_norm.weight"], &layer, false))
      read(hyper(layer, "hc_mlp_layer.hc_pre.hc_"), layer["post_attention_layernorm.weight"], w.x,
           w.post);
    const Weights* next =
        l + 1 < cfg_.num_hidden_layers && !cfg_.engram_vocab[l + 1][0] ? &weights_[l + 1] : nullptr;
    auto dense = [&](const std::string& name, B* dst, int width) {
      linear_pair(layer, name + "gate_proj.weight", name + "up_proj.weight", w.x, w.gate, w.up,
                  rows, width, H, gemm_, gemm_ws_, gemm_ws_bytes_, stream);
      launch_moe_swiglu_clamp(w.gate, w.up, w.swiglu, int64_t(rows) * width,
                              std::numeric_limits<float>::infinity(), stream);
      matmul(w.swiglu, name + "down_proj.weight", dst, H, width);
    };
    if (cfg_.is_moe_layer(l)) {
      auto route = [&](cudaStream_t routing_stream) {
        launch_moe_router(w.x, layer["mlp.gate.weight"],
                          layer.f("mlp.gate.e_score_correction_bias"), w.ids, w.weights, w.scores,
                          w.biased, moe, rows, routing_stream);
      };
      if (!columns) route(stream);
      if (run.capture_layers && !run.capture) {
        auto& ids = out.route_ids.emplace_back(size_t(rows) * K);
        auto& weights = out.route_weights.emplace_back(size_t(rows) * K);
        DGPP_CUDA_OK(cudaMemcpyAsync(ids.data(), w.ids, ids.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
        DGPP_CUDA_OK(cudaMemcpyAsync(weights.data(), w.weights, weights.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
      }
      // At small widths the projections and the router can read w.x
      // concurrently. Build the tile list while the latent values arrive.
      // Wider projections use the bandwidth until the gather starts.
      const auto* early = columns && rows <= 4 ? overlap_.get() : nullptr;
      auto routes = w.routes;
      if (columns) {
        if (early) early->fork(stream);
        columns->input(w.x, w.gate, w.up, w.boundary);
        if (!early) overlap_->fork(stream);
        route(overlap_->router);
        router.join(stream);
        columns->gather(*boundary_, w.boundary);
        // Only the BF12 kernel writes the early-down handoff flags.
        bool pipeline = predecode_output && K == 16 && !cfg_.nvfp4_experts;
#ifdef DGPP_HY41_SERIAL_EXPERTS
        // Replays of the original graph use the two serial kernel signatures.
        pipeline = pipeline && std::getenv("DGPP_HY41_CRITICAL_NATIVE");
#endif
        if (pipeline) {
          if (!w.handoff) throw std::logic_error("missing Hy4.1 expert handoff workspace");
          routes.handoff = w.handoff;
          ++handoffs;
        }
        columns->unpack_input(w.boundary, w.latent, w.swiglu,
                              routes.handoff ? routes.handoff->ready : nullptr);
        if (!early) overlap_->join(stream);
      } else {
        matmul(w.x, "mlp.routed_expert_down_proj.weight", w.latent, R, H);
      }
      auto* sum = stage(R);
      if (cfg_.nvfp4_experts) {
        routed_nvfp4(moe, R, in.pos, w.ids, w.weights, layer.expert_views, layer.moe.act_scales_dev,
                     w.latent, sum, routes, w.activation, w.partial, rows, stream, early);
      } else {
        constexpr auto gate = "mlp.experts.gate_up_proj", down = "mlp.experts.down_proj";
        routed(moe, R, in.pos, w.ids, w.weights, layer.raw(gate), layer.raw(down), w.latent, sum,
               routes, w.activation, w.partial, rows, stream, layer.companion(gate),
               layer.companion(down), 0, early);
      }
      if (columns) {
        overlap_->prefetch(stream, {columns->latent_up, columns->down}, rank_);
        // Only the paired projection loads weights before its wait.
        fold(sum, R, /*preload=*/rows <= 8);
        columns->output(sum, w.swiglu, w.shared, w.boundary, predecode_output);
        if (gather && next) {
          overlap_->prefetch(
              stream,
              {next->companion("self_attn.q_a_proj.weight"),
               next->companion("self_attn.kv_a_proj_with_mqa.weight"),
               next->companion("self_attn.compressed_indexer.token_key_projection.weight")},
              rank_, next->companion("self_attn.linear_gate.weight"));
        }
        columns->gather(*boundary_, w.boundary, /*preload=*/fuse_decode && next);
      } else {
        // The shared expert sees the original full-width input. Its
        // projections can proceed while the rank-local latent sums travel.
        const bool overlap = boundary_ && !run.capture && !run.decode;
        if (overlap) DGPP_CUDA_OK(cudaEventRecord(routed_ready_, stream));
        dense("mlp.shared_experts.", w.shared, cfg_.moe_intermediate_size);
        if (overlap && boundary_->begin_async_after(sum, rows, R, routed_ready_))
          boundary_->end_async();
        else
          fold(sum, R);
        matmul(sum, "mlp.routed_expert_up_proj.weight", w.y, H, R);
      }
      input_ready =
          update(w.y, columns ? nullptr : w.shared, layer["mlp.combine_output_norm.weight"], next,
                 true, columns ? &*columns : nullptr);
    } else {
      auto* sum = stage(H);
      dense("mlp.", sum, cfg_.intermediate_size / world_);
      fold(sum, H, /*preload=*/next != nullptr);
      input_ready = update(sum, nullptr, layer["mlp.post_fc2_norm.weight"], next, true);
    }
    if (run.capture_layers && !run.capture) {
      auto& state = out.layer_states.emplace_back(size_t(rows) * H * 4);
      DGPP_CUDA_OK(cudaMemcpyAsync(state.data(), w.residual, state.size() * sizeof(B),
                                   cudaMemcpyDeviceToHost, stream));
    }
  }
  if (predecode_output)
    DGPP_LOG_INFO("Hy4.1 rank {}: scalar DFly graph, {} rows, {} early down projections",
                  rank_, rows, handoffs);
  read(hyper(g, "model.hc_head.hc_head_"), g["model.norm.weight"], h_, nullptr);
  if (dfly_)
    save_hidden(h_, pool_.hidden(), in.req_ids, in.pos, pages.tables, pages.blocks, rows, H,
                stream);
  const bool packed = project_head_rows(run, [&](int from, int to, int count) {
    linear(g, "lm_head.weight", h_ + size_t(from) * H, logits_ + size_t(to) * lm_vocab_count_,
           count, lm_vocab_count_, H, GemmOut::F32, gemm_, gemm_ws_, gemm_ws_bytes_, stream);
  });
  if (run.capture && overlap_) overlap_->reads.join(stream);
  if (!run.capture && boundary_) boundary_->settle();
  return finish_run(run, std::move(out), packed);
}

Hy41Model::Outputs Hy41Model::forward(const std::vector<int64_t>& token_ids, bool capture_layers) {
  if (token_ids.empty() || token_ids.size() > size_t(std::min<int64_t>(max_tokens_, max_context_)))
    throw std::invalid_argument("Hy4.1: forward outside row or context bounds");
  for (auto t : token_ids)
    if (t < 0 || t >= cfg_.vocab_size) throw std::invalid_argument("Hy4.1: invalid token");
  if (session_pos_[0]) throw std::logic_error("Hy4.1: forward requires an idle slot zero");
  open_slot(0);
  RowRun run;
  run.T = int(token_ids.size());
  run.ids = token_ids.data();
  run.all_rows = true;
  run.capture_layers = capture_layers;
  try {
    if (!pool_.ensure_request_blocks(0, run.T, stream_))
      throw std::runtime_error("Hy4.1: cache pool exhausted");
    auto out = run_rows(run);
    session_close(0);
    return out;
  } catch (...) {
    session_close(0);
    throw;
  }
}

}  // namespace dgpp
