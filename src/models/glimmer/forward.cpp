#include "models/glimmer/forward.hpp"

#include <cmath>

#include "kernels/add_rmsnorm.hpp"
#include "kernels/glimmer.hpp"
#include "kernels/kernels.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_w4a4.hpp"
#include "kernels/sink_attn.hpp"

namespace dgpp {
namespace {
constexpr size_t gemm_bytes = 64u << 20;
constexpr int matrices = 5;  // QKVG, O, gate, up, down
constexpr auto sharding = LoaderHeadSharding::VocabSharded;

int64_t pool_capacity(int64_t requested, int rows) {
  constexpr int b = GlimmerModel::kv_block_tokens_static();
  return (std::max<int64_t>(requested, rows) + b - 1) / b * b;
}

KvPoolShape shape(const GlimmerConfig& c, const GlimmerGeometry& g, int slots, int64_t capacity) {
  KvPoolShape p;
  p.k_dim = p.v_dim = 128;
  p.block_tokens = GlimmerModel::kv_block_tokens_static();
  p.max_requests = slots;
  p.token_slots = capacity;
  p.kv_heads.assign(c.num_hidden_layers, g.kv_heads);
  if (!c.draft_dir.empty())
    p.kv_heads.insert(p.kv_heads.end(), c.draft.num_hidden_layers, c.draft.local_kv_heads(g.world));
  return p;
}

void check_rows(const GlimmerConfig& c, int rows, int slots, int decode) {
  if (slots < 1 || slots > kPickMaxRequests || decode > GlimmerModel::decode_rows_cap() ||
      rows < std::max({kDecodeRows, slots, decode}) ||
      (!c.draft_dir.empty() && rows < c.draft.query_rows()))
    throw std::invalid_argument("Muse Glimmer: invalid row or request limits");
}
}  // namespace

size_t GlimmerModel::Workspace::layout(LayerBump& b, const GlimmerConfig& c,
                                       const GlimmerGeometry& g, int rows, int decode) {
  const size_t H = c.hidden_size, Q = g.heads * 128, K = g.kv_heads * 128, I = g.inter;
  auto bf = [&](size_t n) { return static_cast<uint16_t*>(b.alloc(n * 2)); };
  auto fp = [&](size_t n) { return static_cast<float*>(b.alloc(n * 4)); };
  resid = bf(rows * H);
  x = bf(rows * H);
  y = bf(rows * H);
  qkvg = bf(rows * (2 * Q + 2 * K));
  q = bf(rows * Q);
  attention = bf(rows * Q);
  gate = bf(rows * I);
  up = bf(rows * I);
  freq = fp(64);
  const size_t parts = static_cast<size_t>(decode) * splits * g.heads;
  m = fp(parts);
  l = fp(parts);
  partials = fp(parts * 128);
  if (c.native && !c.w4a16) {
    const size_t max_k = std::max(H, I);
    codes = static_cast<uint8_t*>(b.alloc(rows * max_k / 2));
    scales = static_cast<uint8_t*>(b.alloc(rows * nvfp4_act_scale_stride(static_cast<int>(max_k))));
    gs = fp(rows);
  }
  views = static_cast<MoeExpertView*>(
      b.alloc((matrices * c.num_hidden_layers + 1) * sizeof(MoeExpertView)));
  segments = static_cast<MoeSegment*>(b.alloc(rows * sizeof(MoeSegment)));
  if (c.w4a16 || !c.draft_dir.empty()) gemm = b.alloc(gemm_bytes);
  if (c.w4a16) {
    expanded = bf(H * std::max(I, 2 * (Q + K)));
  } else if (!c.draft_dir.empty() && draft_head_settings().blocks > 0) {
    draft_head = bf(H * g.lm_vocab_count);
  }
  return b.cursor;
}

size_t GlimmerModel::kv_block_bytes_static(const GlimmerConfig& c, int world) {
  const auto g = GlimmerGeometry::from_config(c, 0, world, sharding);
  size_t bytes = 0;
  for (int heads : shape(c, g, 1, kv_block_tokens_static()).kv_heads)
    bytes += static_cast<size_t>(heads) * 128 * 4 * kv_block_tokens_static();
  return bytes;
}

MemoryPlan GlimmerModel::plan_memory(const GlimmerConfig& c, int rows, int64_t capacity, int rank,
                                     int world, int slots, int decode, bool serving) {
  check_rows(c, rows, slots, decode);
  const auto g = GlimmerGeometry::from_config(c, rank, world, sharding);
  const int limit = std::max({kDecodeRows, slots, decode});
  capacity = pool_capacity(capacity, rows);
  MemoryPlan plan;
  plan.context_tokens = std::min<int64_t>(capacity, c.max_position_embeddings);
  if (c.vision) plan.add("Glimmer vision (replicated BF16 and workspace)", GlimmerVision::bytes());
  size_t weights = GlimmerStream::resident_bytes(c, rank, world, sharding);
  if (c.bf12_vocabulary() && Bf12Companions::enabled()) {
    if (Bf12Companions::packed_only())
      weights -= GlimmerLoaderFamily::globals_side_bytes(c, rank, world, sharding);
    plan.add("lossless BF12 embedding and head",
             Bf12Companions::planned_bytes(c.vocab_size, c.hidden_size) +
                 Bf12Companions::planned_bytes(g.lm_vocab_count, c.hidden_size));
  }
  plan.add("Glimmer NVFP4 weights", weights);
  plan.add("loader staging", 0, GlimmerStream::staging_plan_bytes(c, rank, world, sharding, false));
  plan.add("paged BF16 K/V", KvPool::cache_bytes(shape(c, g, slots, capacity)));
  size_t device = 0, host = 0;
  session_core_plan_bytes(rows, slots, c.hidden_size, g.lm_vocab_count, false, c.hidden_size,
                          &device, &host, limit, serving);
  plan.add("session core", device, host);
  LayerBump b;
  b.counting = true;
  b.capacity = SIZE_MAX;
  plan.add("Glimmer workspace", Workspace{}.layout(b, c, g, rows, limit));
  if (!c.draft_dir.empty()) {
    plan.add("2-bit draft screen", DraftHead::plan_bytes(g.lm_vocab_count, c.hidden_size, limit));
    std::vector<std::pair<std::string, size_t>> entries;
    DFlash2Drafter::plan_entries(c.draft, world, decode, rows, slots, g.lm_vocab_count, false,
                                 &entries, GlimmerLoaderFamily::draft_bytes(c, g));
    for (const auto& [name, bytes] : entries) plan.add(name, bytes);
  }
  return plan;
}

GlimmerModel::GlimmerModel(const GlimmerConfig& c, const std::string& dir, int rows,
                           int64_t capacity, BoundaryReducer* reducer, int rank, int world,
                           int slots, int decode, bool serving)
    : cfg_(c), loader_(c, dir, rank, world) {
  check_rows(c, rows, slots, decode);
  if ((world > 1) != (reducer != nullptr))
    throw std::invalid_argument("Muse Glimmer: TP reducer mismatch");
  init_stream();
  loader_.set_reader_stream(stream_);
  const auto& g = loader_.geometry();
  SessionParams sp;
  sp.max_tokens = rows;
  sp.max_cache_tokens = pool_capacity(capacity, rows);
  sp.rank = rank;
  sp.world = world;
  sp.boundary = reducer;
  sp.max_requests = slots;
  sp.decode_rows = decode;
  sp.logits_rows = compact_logits_rows(serving, decode, slots);
  sp.vocab_size = c.vocab_size;
  sp.hidden = sp.draft_width = c.hidden_size;
  sp.lm_vocab_begin = g.lm_vocab_begin;
  sp.lm_vocab_count = g.lm_vocab_count;
  sp.max_position_embeddings = c.max_position_embeddings;
  sp.block_tokens = kv_block_tokens_static();
  sp.eos = static_cast<int32_t>(c.eos_token_ids.front());
  init_session(sp);
  globals_ = loader_.load_globals();
  if (cfg_.w4a16) init_vocabulary();
  loader_.preload_if_requested(loader_preload_threads());
  std::vector<MoeExpertView> views;
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    const auto& w = layers_.emplace_back(loader_.load_layer(i));
    if (!c.w4a16)
      for (const auto& m : {w.qkvg, w.o, w.gate, w.up, w.down})
        views.push_back(MoeExpertView::of(m));
  }
  if (!c.w4a16) views.push_back(MoeExpertView::of(globals_.head));
  request_images_.resize(slots, nullptr);
  if (c.vision) vision_ = std::make_unique<GlimmerVision>(loader_.sources(), stream_);
  loader_.release_sources();
  pool_.init(shape(c, g, slots, sp.max_cache_tokens));
  LayerBump count;
  count.counting = true;
  count.capacity = SIZE_MAX;
  arena_.init(Workspace{}.layout(count, c, g, rows, max_decode_rows_));
  ws_.layout(arena_, c, g, rows, max_decode_rows_);
  DGPP_CUDA_OK(cudaMemset(arena_.base, 0, arena_.capacity));
  std::vector<MoeSegment> segments;
  for (int i = 1; i <= rows; ++i) segments.push_back({0, i, 0});
  float freq[64];
  for (int j = 0; j < 64; ++j) freq[j] = static_cast<float>(std::pow(c.theta, -j / 64.));
  DGPP_CUDA_OK(cudaMemcpy(ws_.freq, freq, sizeof(freq), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(
      cudaMemcpy(ws_.segments, segments.data(), rows * sizeof(MoeSegment), cudaMemcpyHostToDevice));
  if (!views.empty())
    DGPP_CUDA_OK(cudaMemcpy(ws_.views, views.data(), views.size() * sizeof(MoeExpertView),
                            cudaMemcpyHostToDevice));
  if (c.native && !c.w4a16) {
    input_map_ = nvfp4_code_tma_map(ws_.codes, rows, c.hidden_size, 128);
    intermediate_map_ = nvfp4_code_tma_map(ws_.codes, rows, g.inter, 128);
    const auto map = [](const Fp4Matrix& w) {
      return nvfp4_packed_weight_map(w.payload, w.rows, w.cols);
    };
    for (const auto& w : layers_) mlp_maps_.push_back({map(w.gate), map(w.up), map(w.down)});
  }
  if (!c.draft_dir.empty()) init_drafter();
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
}

void GlimmerModel::init_vocabulary() {
  // Build the screen while the original device head is live. The screen
  // builder needs complete BF12 super-blocks, but candidate rescoring
  // and the tensor-core head both support Glimmer's 512-column tail.
  const int h = cfg_.hidden_size;
  if (!cfg_.draft_dir.empty() && draft_head_settings().blocks > 0) {
    HeadMatrix head;
    head.bf16 = globals_.bf16_head;
    head.n = lm_vocab_count_;
    head.k = h;
    screen_.init(head, max_decode_rows_, loader_.geometry().rank, stream_);
  }
  if (!Bf12Companions::enabled() || !cfg_.bf12_vocabulary()) return;
  size_t released = 0;
  auto pack = [&](const uint16_t*& src, int rows) {
    auto w = packed_.pack_single(src, rows, h, stream_);
    if (w.packed) {
      if (const auto bytes = loader_.release_packed(-1, src)) {
        released += bytes;
        src = nullptr;
      }
    }
    return w;
  };
  packed_embed_ = pack(globals_.bf16_embed, cfg_.vocab_size);
  packed_head_ = pack(globals_.bf16_head, lm_vocab_count_);
  DGPP_LOG_INFO("Glimmer rank {} BF12: {} vocabulary matrices, {} packed bytes, {} BF16 bytes released",
                loader_.geometry().rank, packed_.matrices(), packed_.packed_bytes(), released);
}

void GlimmerModel::embed(const int64_t* ids, uint16_t* out, int rows) {
  if (packed_embed_.packed)
    launch_bf12_gather(packed_embed_, ids, rows, out, stream_);
  else if (globals_.bf16_embed)
    embed_gather_bf16(globals_.bf16_embed, ids, out, rows, cfg_.hidden_size, stream_);
  else
    glimmer_embed(globals_.embed, ids, out, rows, stream_);
}

void GlimmerModel::init_drafter() {
  const auto& g = loader_.geometry();
  DFlash2Host host;
  host.hidden = cfg_.hidden_size;
  host.num_target_layers = cfg_.num_hidden_layers;
  host.target_vocab = cfg_.vocab_size;
  host.vocab_count = lm_vocab_count_;
  host.vocab_begin = lm_vocab_begin_;
  host.rank = g.rank;
  host.world = g.world;
  host.stream = stream_;
  host.max_requests = max_requests_;
  host.max_tokens = max_tokens_;
  host.max_decode_rows = max_decode_rows_;
  host.max_context = static_cast<int>(max_context_);
  host.position_limit = cfg_.max_position_embeddings;
  host.session_pos = d_session_pos_;
  host.decode_tokens = d_tokens_;
  const auto first = pool_.view(cfg_.num_hidden_layers);
  host.device_tables = first.block_tables;
  host.total_blocks = first.blocks_per_request;
  host.block_tokens = first.block_tokens;
  host.ensure_request_blocks = [this](int req, int64_t pos, cudaStream_t stream) {
    return pool_.ensure_request_blocks(req, pos, stream);
  };
  host.plane = [this](int l) {
    auto p = pool_.view(cfg_.num_hidden_layers + l);
    return DFlash2Host::Plane{p.k_cache, p.v_cache};
  };
  host.session_position = [this](int req) { return session_position(req); };
  host.embed_rows = [this](const int64_t* ids, uint16_t* out, int rows, bool) {
    embed(ids, out, rows);
  };
  host.gemm = &gemm_;
  host.gemm_ws = ws_.gemm;
  host.gemm_ws_bytes = gemm_bytes;
  host.gemm_rows = [this](int, bool decode) { gemm_.set_decode_mma(decode); };
  host.boundary = [this] { return boundary_; };
  HeadMatrix hm;
  hm.bf16 = cfg_.w4a16 ? globals_.bf16_head : ws_.draft_head;
  if (packed_head_.packed) hm.bf12 = &packed_head_;
  hm.n = lm_vocab_count_;
  hm.k = cfg_.hidden_size;
  if (!cfg_.w4a16 && hm.bf16) {
    glimmer_expand(globals_.head, ws_.draft_head, stream_);
    screen_.init(hm, max_decode_rows_, g.rank, stream_);
  }
  host.head = [this, hm](const uint16_t* x, float* out, int rows) {
    if (!screen_.logits(hm, x, hm.k, rows, out, hm.n, stream_)) head(x, out, rows);
  };
  host.head_topk = [this, hm](const uint16_t* x, int rows, int k, int32_t* ids, float* scores) {
    return screen_.topk(hm, x, hm.k, rows, k, ids, scores, stream_);
  };
  host.nvfp4.segments = ws_.segments;
  auto weights = GlimmerLoaderFamily::load_draft(cfg_, g, host.nvfp4.views);
  df_.init(host, cfg_.draft, std::move(weights));
}

DFlash2CaptureCtx GlimmerModel::df_capture_ctx() const {
  return {step_tokens_,
          decode_rows_,
          graph_feed_rows_,
          graph_batch_requests_,
          graph_rows_per_request_,
          graph_batch_map_source_,
          graph_device_positions_,
          graph_device_tokens_};
}

uint16_t* GlimmerModel::stage(int rows, bool capture) {
  if (boundary_) {
    if (auto* p = boundary_->stage(rows, cfg_.hidden_size)) return p;
    if (capture) throw std::runtime_error("Muse Glimmer: insufficient staged reduction space");
  }
  return ws_.y;
}

void GlimmerModel::fold(uint16_t* buffer, int rows, bool capture) {
  if (!boundary_) return;
  if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  boundary_->reduce(buffer, rows, cfg_.hidden_size);
}

void GlimmerModel::linear(GlimmerW4A16 w, const uint16_t* in, uint16_t* out, int rows) {
  // On GB10 the fused path wins through short prefills. Beyond this
  // point the higher throughput of a full BF16 GEMM pays for expansion.
  if (rows <= 768) {
    glimmer_w4a16_linear(w, in, out, rows, stream_);
    return;
  }
  glimmer_w4a16_expand(w, ws_.expanded, stream_);
  gemm_.matmul_linear_bf16(in, ws_.expanded, nullptr, out, rows, w.n, w.k, ws_.gemm,
                           gemm_bytes, stream_);
}

void GlimmerModel::attention(int layer, const RowInputs& in, int offset, int rows, bool decode,
                             uint16_t* out) {
  const auto& g = loader_.geometry();
  const int H = cfg_.hidden_size, Q = g.heads * 128, K = g.kv_heads * 128, S = 2 * (Q + K);
  const auto* seg = ws_.segments + rows - 1;
  const auto* views = ws_.views + matrices * layer;
  const auto cache = pool_.view(layer);
  const bool local = cfg_.local(layer);
  const int window = local ? cfg_.sliding_window : 0;
  const auto* pos = in.pos + offset;
  const auto* req = in.req_ids + offset;
  const float scale = 1.f / std::sqrt(128.f);
  if (cfg_.w4a16)
    linear(layers_[layer].w4.qkvg, ws_.x + offset * H, ws_.qkvg, rows);
  else
    launch_dense_mma_fp4_prod_bf16(ws_.x + offset * H, H, seg, views, 0, ws_.qkvg, rows, S, H,
                                   stream_);
  glimmer_qkv({ws_.qkvg, ws_.q, cache.k_cache, cache.v_cache, local ? ws_.freq : nullptr, req,
               cache.block_tables, pos, g.heads, g.kv_heads, cache.blocks_per_request,
               cache.block_tokens, cfg_.eps, cfg_.q_scale},
              rows, stream_);
  if (decode) {
    if (rows > max_decode_rows_) throw std::logic_error("Glimmer decode workspace overflow");
    sink_attn_partial(128, ws_.q, Q, cache.k_cache, cache.v_cache, req, pos, rows, splits, g.heads,
                      g.kv_heads, cache.block_tokens, cache.block_tables, cache.blocks_per_request,
                      window, scale, nullptr, ws_.m, ws_.l, ws_.partials, stream_);
    sink_attn_combine(ws_.m, ws_.l, ws_.partials, rows, splits, g.heads, ws_.attention, stream_);
  } else {
    SinkAttnPrefillArgs a;
    a.q = ws_.q;
    a.q_stride = Q;
    a.k_cache = cache.k_cache;
    a.v_cache = cache.v_cache;
    a.req_ids = req;
    a.pos = pos;
    a.rows = rows;
    a.local_heads = g.heads;
    a.kv_heads = g.kv_heads;
    a.block_tokens = cache.block_tokens;
    a.block_tables = cache.block_tables;
    a.blocks_per_request = cache.blocks_per_request;
    a.window = window;
    a.scale = scale;
    a.out = ws_.attention;
    sink_attn_prefill(128, a, stream_);
  }
  glimmer_gate(ws_.attention, ws_.qkvg + Q + 2 * K, rows, Q, S, stream_);
  if (cfg_.w4a16)
    linear(layers_[layer].w4.o, ws_.attention, out + offset * H, rows);
  else
    launch_dense_mma_fp4_prod_bf16(ws_.attention, Q, seg, views, 1, out + offset * H, rows, H, Q,
                                   stream_);
}

void GlimmerModel::mlp(int layer, int rows, uint16_t* out) {
  const auto& w = layers_[layer];
  const int H = cfg_.hidden_size, I = loader_.geometry().inter;
  const auto* seg = ws_.segments + rows - 1;
  const auto* v = ws_.views + matrices * layer + 2;
  if (cfg_.native && !cfg_.w4a16) {
    const auto& maps = mlp_maps_[layer];
    const auto product = [&](int which, uint16_t* dst, const Fp4Matrix& weight,
                             const CUtensorMap& map) {
      const int n = weight.rows, k = weight.cols;
      const auto& input = which == 2 ? intermediate_map_ : input_map_;
      launch_dense_w4a4_tma_bf16(input, map, ws_.scales, nvfp4_act_scale_stride(k), ws_.gs,
                                 weight.scales, weight.global_scale, dst, n, rows, n, k, stream_,
                                 true);
    };
    launch_quantize_rows_nvfp4(ws_.x, H, rows, H, ws_.codes, ws_.scales, ws_.gs, stream_, 0,
                               w.input_scale);
    if (rows <= 64) {
      launch_dense_w4a4_decode(ws_.codes, ws_.scales, ws_.gs, v, ws_.gate, ws_.up, rows, I, H,
                               stream_);
    } else {
      product(0, ws_.gate, w.gate, maps.gate);
      product(1, ws_.up, w.up, maps.up);
    }
    launch_swiglu_quantize_rows_nvfp4(ws_.gate, ws_.up, I, rows, I, 0.f, ws_.codes, ws_.scales,
                                      ws_.gs, stream_, 0.f, w.down_scale, true);
    if (rows <= 64)
      launch_dense_w4a4_decode(ws_.codes, ws_.scales, ws_.gs, v + 2, out, nullptr, rows, H, I,
                               stream_);
    else
      product(2, out, w.down, maps.down);
  } else {
    if (cfg_.w4a16) {
      linear(w.w4.gate, ws_.x, ws_.gate, rows);
      linear(w.w4.up, ws_.x, ws_.up, rows);
    } else {
      launch_dense_mma_fp4_gate_up_bf16(ws_.x, H, seg, v, ws_.gate, ws_.up, rows, I, H, stream_);
    }
    launch_moe_swiglu_clamp(ws_.gate, ws_.up, ws_.gate, static_cast<int64_t>(rows) * I, INFINITY,
                            stream_);
    if (cfg_.w4a16)
      linear(w.w4.down, ws_.gate, out, rows);
    else
      launch_dense_mma_fp4_prod_bf16(ws_.gate, I, seg, v, 2, out, rows, H, I, stream_);
  }
}

void GlimmerModel::head(const uint16_t* hidden, float* out, int rows) {
  if (cfg_.w4a16) {
    const int k = cfg_.hidden_size, n = lm_vocab_count_;
    if (packed_head_.packed)
      launch_mma_gemv_bf12_head(hidden, packed_head_, out, rows, stream_);
    else
      launch_mma_gemv_bf16_f32(hidden, k, globals_.bf16_head, out, rows, n, k, n, stream_);
    return;
  }
  const auto* view = ws_.views + matrices * cfg_.num_hidden_layers;
  launch_moe_grouped_mma_fp4_f32(hidden, cfg_.hidden_size, ws_.segments + rows - 1, 1, rows, 0,
                                 view, 0, out, lm_vocab_count_, lm_vocab_count_, cfg_.hidden_size,
                                 stream_);
}

GlimmerModel::Outputs GlimmerModel::run_rows(const RowRun& run) {
  const int T = run.T, H = cfg_.hidden_size;
  const auto in = begin_run(run);
  Outputs out;
  embed(in.tokens, ws_.resid, T);
  if (vision_ && !run.decode) apply_image_embeddings(ws_.resid, run);
  auto finish = [&](const uint16_t* branch, const uint16_t* post, const uint16_t* next) {
    glimmer_norm(ws_.resid, branch, post, next, ws_.x, T, H, cfg_.eps, cfg_.post_eps, stream_);
  };
  finish(nullptr, nullptr, layers_.front().pre_attn);
  for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& w = layers_[l];
    auto* attn = stage(T, run.capture);
    run.for_each_kernel_group(
        [](int, int) { return true; },
        [&](int off, int n, bool decode, int) { attention(l, in, off, n, decode, attn); });
    fold(attn, T, run.capture);
    finish(attn, w.post_attn, w.pre_ffn);
    auto* ffn = stage(T, run.capture);
    mlp(l, T, ffn);
    fold(ffn, T, run.capture);
    finish(ffn, w.post_ffn, l + 1 < cfg_.num_hidden_layers ? layers_[l + 1].pre_attn : nullptr);
    if (df_.on() && df_.tap(l) >= 0) df_.project_tap(df_.tap(l), ws_.resid, T, run.capture);
    if (run.capture_layers) {
      auto& snap = out.layer_states.emplace_back(static_cast<size_t>(T) * H);
      DGPP_CUDA_OK(cudaMemcpyAsync(snap.data(), ws_.resid, snap.size() * 2, cudaMemcpyDeviceToHost,
                                   stream_));
    }
  }
  add_rmsnorm_bf16_one(ws_.resid, nullptr, globals_.norm, h_, T, H, cfg_.eps, stream_);
  const bool packed = project_head_rows(run, [&](int first, int dst, int n) {
    auto* logits = logits_ + static_cast<size_t>(dst) * lm_vocab_count_;
    head(h_ + static_cast<size_t>(first) * H, logits, n);
    glimmer_logits(logits, static_cast<int64_t>(n) * lm_vocab_count_, cfg_.multiplier, cfg_.cap,
                   stream_);
  });
  if (df_.on()) df_.store_features(T, in.req_ids, in.pos);
  return finish_run(run, std::move(out), packed);
}

GlimmerModel::Outputs GlimmerModel::forward(const std::vector<int64_t>& token_ids,
                                            bool capture_layers) {
  const int T = static_cast<int>(token_ids.size());
  if (T <= 0) throw std::invalid_argument("forward: empty token batch");
  if (T > max_tokens_) throw std::invalid_argument("forward: tokens exceed max_tokens");
  if (T > max_context_) throw std::invalid_argument("forward: tokens exceed the context bound");
  for (int64_t id : token_ids)
    if (id < 0 || id >= cfg_.vocab_size)
      throw std::invalid_argument("forward: token id out of range");
  if (session_pos_[0] != 0)
    throw std::logic_error("forward: slot 0 holds an open session (close it first)");
  open_slot(0);
  if (!pool_.ensure_request_blocks(0, T, stream_))
    throw std::runtime_error("forward: the cache pool cannot cover the batch");
  RowRun run;
  run.req = 0;
  run.ids = token_ids.data();
  run.T = T;
  run.pos0 = 0;
  run.decode = false;
  run.all_rows = true;
  run.capture_layers = capture_layers;
  Outputs out = run_rows(run);
  session_close(0);
  return out;
}
}  // namespace dgpp
