#include "models/glm_dsa/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#include "adapters/runtime.hpp"
#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/device_copy.hpp"
#include "kernels/dsa.hpp"
#include "kernels/glm_norm.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/kernels.hpp"
#include "kernels/packq_gemm.hpp"
#include "kernels/scale_gemm.hpp"
#include "loaders/packq_quant.hpp"
#include "models/glm_dsa/modification_targets.hpp"
#include "models/staged_prefill_record.hpp"

namespace dgpp {
namespace {

template <class T>
T* dev_alloc(size_t n) {
  T* p = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}

template <class T>
T* pinned_alloc(size_t n) {
  T* p = nullptr;
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&p), std::max<size_t>(n, 1) * sizeof(T),
                             cudaHostAllocMapped));
  return p;
}

size_t align256(size_t b) { return (b + 255) / 256 * 256; }

}  // namespace

// ---------------------------------------------------------------------------
// Shared by all rotated matrices on the walk stream. The output
// projection is widest at TP4; QKV-A dominates at larger world sizes.
static size_t loop_expansion_elements(const GlmDsaTextConfig& cfg, int world) {
  if (cfg.xy_exl3) {
    size_t bytes = 0;
    for (int n : {128, 512, 640, 768, 2048, 4096, 6144, 8192, 16384})
      bytes = std::max(bytes, exl3_gemm_ws_bytes_for(n, 16384));
    return (bytes + 1) / 2;
  }
  return size_t(cfg.hidden_size) *
         std::max({cfg.q_lora_rank + cfg.kv_lora_rank + cfg.qk_rope_head_dim,
                   cfg.num_attention_heads * cfg.v_head_dim / world, cfg.intermediate_size / world});
}

// The DSA configuration and the pool's index-cache map.
// ---------------------------------------------------------------------------

DsaConfig GlmDsaModel::dsa_config(const GlmDsaTextConfig& cfg, int tp_world, bool mtp,
                                  LatentFormat format) {
  DsaConfig d;
  d.hidden = cfg.hidden_size;
  d.num_heads = cfg.num_attention_heads;
  d.q_lora_rank = cfg.q_lora_rank;
  d.kv_lora_rank = cfg.kv_lora_rank;
  d.qk_nope_head_dim = cfg.qk_nope_head_dim;
  d.qk_rope_head_dim = cfg.qk_rope_head_dim;
  d.v_head_dim = cfg.v_head_dim;
  d.index_n_heads = cfg.index_n_heads;
  d.index_head_dim = cfg.index_head_dim;
  d.index_topk = cfg.index_topk;
  d.index_kpool = 1;  // per-token selection (plan D8)
  d.always_select_tail = 1;
  d.index_relu = 1;   // relu(q_h . k) per indexer head (plan §1.3)
  d.num_dsa_layers = cfg.visits() + (mtp ? 1 : 0);
  d.num_index_layers = cfg.num_indexer_layers() + (mtp ? 1 : 0);
  d.block_tokens = kBlockTokens;
  d.tp_size = tp_world;
  d.rms_norm_eps = cfg.rms_norm_eps;
  d.latent_format = format;
  d.gemm_mma_from_rows = dense_gemv_rows() + 1;
  DsaConfig::validate_config(d);
  return d;
}

std::vector<int> GlmDsaModel::index_ordinals(const GlmDsaTextConfig& cfg, bool mtp) {
  std::vector<int> ord;
  int next = 0;
  ord.resize(cfg.visits(), -1);
  for (int step = 0; step < cfg.visits(); ++step)
    if (!cfg.second(step) && cfg.owns_indexer(cfg.physical(step))) ord[cfg.cache_layer(step)] = next++;
  if (mtp) ord.push_back(next++);  // the draft layer's own indexer
  return ord;
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

GlmDsaModel::GlmDsaModel(const GlmDsaTextConfig& cfg, const std::string& checkpoint_dir,
                         int max_tokens, int64_t max_cache_tokens, GlmDsaResidency residency,
                         BoundaryReducer* boundary, int tp_rank, int tp_world, int max_requests,
                         bool mtp, int decode_rows, LatentFormat latent_format, bool serving_logits)
    : cfg_(cfg),
      loader_(cfg, checkpoint_dir, tp_rank, tp_world, residency,
              tp_world > 1 ? GlmDsaHeadSharding::VocabSharded : GlmDsaHeadSharding::Full,
              mtp && residency == GlmDsaResidency::Resident),
      latent_format_(latent_format) {
  if (max_tokens <= 0) throw std::invalid_argument("GlmDsaModel: max_tokens must be positive");
  if (mtp && cfg_.mtp_layer() < 0) throw std::invalid_argument("GlmDsaModel: the config has no draft layer (mtp)");
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument("GlmDsaModel: max_requests must be in [1, kPickMaxRequests]");
  // Plan D9: the fixed batch (slots x verify rows) is capped at
  // decode_rows_cap() rows (the select's row groups and the pick kernels'
  // request slots are sized there).
  if (max_requests > decode_rows_cap() || decode_rows > decode_rows_cap())
    throw std::invalid_argument("GlmDsaModel: the decode batch is bounded at " +
                                std::to_string(decode_rows_cap()) +
                                " rows (plan D9): max_requests and decode_rows must not exceed it");
  if ((tp_world > 1) != (boundary != nullptr))
    throw std::invalid_argument(
        "GlmDsaModel: a boundary reducer is required exactly when tp_world > 1 — without one the "
        "block-boundary partials would be returned silently as results");
  if (cfg_.eos_token_ids.empty()) throw std::invalid_argument("GlmDsaModel: the config names no EOS token");
  init_stream();
  loader_.set_reader_stream(stream_);
  log_memory_ledger("glm_dsa: loader opened");
  const int H = cfg_.hidden_size;
  globals_ = loader_.load_globals();
  log_memory_ledger("glm_dsa: globals resident");
  embed_sharded_ = globals_.embed_vocab_count < cfg_.vocab_size;
  if (embed_sharded_ && boundary == nullptr)
    throw std::invalid_argument("GlmDsaModel: a vocab-sharded embedding needs the boundary reducer (world > 1)");
  // A resident stack materializes every layer here, before any cache or
  // scratch exists, and releases the checkpoint mappings, their page cache
  // and the loader's pinned staging mirror at once — before the bus has a
  // collective in flight (a release mid-forward would wait on its
  // persistent kernels) — so the caches below take the memory the load
  // used rather than sit beside it (the plan counts the staging only
  // beyond what the caches replace).
  // In bf12-only mode, finish packing and release each batch's raw weights
  // before materializing the next batch.
  if (residency == GlmDsaResidency::Resident) {
    const int layers = cfg_.num_hidden_layers + (mtp && cfg_.mtp_layer() >= 0 ? 1 : 0);
    const int workers = preload_worker_count(loader_preload_threads(), layers);
    const bool pack = Bf12Companions::enabled();
    const int batch = Bf12Companions::packed_only() ? workers : layers;
    for (int first = 0; first < layers; first += batch) {
      const int end = std::min(first + batch, layers);
      loader_.load_layers_parallel(first, end, workers);
      if (pack)
        for (int l = first; l < end; ++l) pack_layer_companions(l, loader_.load_layer(l));
    }
    if (pack) finish_companions();
    loader_.release_sources();
  }
  log_memory_ledger("glm_dsa: layers resident, sources released");
  {
    SessionParams sp;
    sp.max_tokens = max_tokens;
    sp.max_cache_tokens =
        ((std::max<int64_t>(max_cache_tokens, max_tokens) + kBlockTokens - 1) / kBlockTokens) * kBlockTokens;
    sp.rank = tp_rank;
    sp.world = tp_world;
    sp.boundary = boundary;
    sp.max_requests = max_requests;
    sp.decode_rows = decode_rows;
    sp.logits_rows = compact_logits_rows(serving_logits, decode_rows, max_requests);
    sp.mtp = mtp;
    sp.vocab_size = cfg_.vocab_size;
    sp.hidden = H;
    sp.lm_vocab_begin = globals_.lm_vocab_begin;
    sp.lm_vocab_count = globals_.lm_vocab_count > 0 ? globals_.lm_vocab_count : cfg_.vocab_size;
    sp.max_position_embeddings = cfg_.max_position_embeddings;
    sp.block_tokens = kBlockTokens;
    sp.snapshot_align = 1;  // per-token selection: any position snapshots
    sp.draft_width = H;
    sp.eos = static_cast<int32_t>(cfg_.eos_token_ids[0]);
    prefill_tails_.resize(sp.max_requests);
    init_session(sp);
  }
  if (max_decode_rows_ > decode_rows_cap())
    throw std::logic_error("GlmDsaModel: the session core widened the decode batch past the family's cap");
  gemm_ws_bytes_ = std::max<size_t>(64u << 20, gemm_.query_workspace_bytes(max_tokens_, lm_vocab_count_, H, DType::BF16));
  gemm_ws_ = dev_alloc<char>(gemm_ws_bytes_);
  // The dense sites' lowering (kernels/gemm.hpp dense_gemv_rows): the GEMV
  // chunks to the bound, cuBLASLt's algorithm (bf16) or the streaming
  // tensor-core GEMM (the DSA layer's fp8 projections) above it.
  gemm_.set_decode_rows(std::min(max_decode_rows_, dense_gemv_rows()));
  // Expanded GLM-5.4 projections need the same reduction order when
  // prefill packs several prompts into one matrix. The cuBLASLt plan
  // can otherwise change its split-K reduction with the batch shape.
  if (cfg_.loop && !cfg_.xy_exl3) gemm_.set_decode_mma(true);
  const GlmDsaLocalGeometry& geo = loader_.geometry();
  moe_cfg_ = cfg_.moe_config(static_cast<int>(geo.local_inter));
  dsa_cfg_ = dsa_config(cfg_, tp_world, mtp_, latent_format_);

  // The DSA pool and the layer's scratch from one arena.
  const int64_t slots = max_cache_tokens_;
  dsa_scratch_bytes_ = DsaLayer::scratch_bytes(dsa_cfg_, max_tokens_, slots, max_decode_rows_,
                                               kDsaDecodeSplit, kDotBudget);
  {
    Arena::Config ac;
    ac.persistent_hot = DsaStatePool::cache_bytes(dsa_cfg_, max_requests_, slots) + align256(dsa_scratch_bytes_) + 4096;
    arena_.init(ac);
    pool_.init(arena_, dsa_cfg_, max_requests_, slots, index_ordinals(cfg_, mtp_));
    dsa_scratch_ = arena_.alloc_persistent(MemClass::DeviceHot, dsa_scratch_bytes_, 256);
    log_memory_ledger("glm_dsa: arena, pool and scratch");
  }
  // The rotary table over the pool's positions (the layer requires it to
  // cover max_cache_tokens).
  if (cfg_.qk_rope_head_dim > 0) {
    rope_positions_ = slots;
    const size_t n = static_cast<size_t>(rope_positions_) * 2 * static_cast<size_t>(cfg_.qk_rope_head_dim / 2);
    std::vector<uint16_t> host(n);
    dsa_rope_table_host(cfg_.rope_theta, cfg_.qk_rope_head_dim, rope_positions_, host.data());
    rope_table_ = dev_alloc<uint16_t>(n);
    DGPP_CUDA_OK(cudaMemcpyAsync(rope_table_, host.data(), n * 2, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  }

  const size_t M = static_cast<size_t>(max_tokens_);
  if (cfg_.loop) {
    rotated_workspace_ = dev_alloc<uint16_t>(loop_expansion_elements(cfg_, tp_world));
    if (cfg_.xy_exl3) {
      if (cfg_.output_bits < 6) throw std::invalid_argument("Xylolabs requires native 6-bit output");
      xy_ws_bytes_ = 2 * loop_expansion_elements(cfg_, tp_world);
      DGPP_CUDA_OK(cudaMemsetAsync(rotated_workspace_, 0, xy_ws_bytes_, stream_));
      xy_head_rows_ = dev_alloc<float>(128 * globals_.head_exl.rows);
    } else if (cfg_.output_bits != 8) {
      if (residency != GlmDsaResidency::Resident) throw std::invalid_argument("compact O needs resident layers");
      for (int i = 0; i < cfg_.num_hidden_layers; ++i)
        glm_pack_output(loader_.load_layer(i).attn.out_rot, cfg_.output_bits, rotated_workspace_, stream_);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    }
    if (const char* opt = std::getenv("DGPP_GLM_EXPERT_PREFETCH"); opt && *opt && std::string(opt) != "off") {
      const std::string mode(opt);
      if (mode != "attention2" && mode != "attention4" && mode != "fold2" && mode != "fold4")
        throw std::invalid_argument("DGPP_GLM_EXPERT_PREFETCH expects off, attention2/4 or fold2/4");
      const auto& l2 = l2_prefetch_settings();
      const size_t budget = l2.boundary_window_bytes ? l2.boundary_window_bytes : prefetch_.default_window_bytes();
      const int count = mode.back() - '0';
      if (tp_world == 4 && residency == GlmDsaResidency::Resident && prefetch_.enabled() &&
          prefetch_.boundary_rate() == PrefetchRate::Light && l2.form == L2PrefetchForm::Load &&
          budget >= (size_t(count) * 3 << 20)) {
        expert_prefetch_count_ = count;
        expert_prefetch_early_ = mode.starts_with("attention");
        loop_hints_ = dev_alloc<GlmExpertHints>(28);
        DGPP_LOG_INFO("GLM loop expert prefetch {} on captured decode up to eight rows", mode);
      }
    }
    loop_start_ = dev_alloc<uint16_t>(M * H);
    routed_out_ = dev_alloc<float>(M * H);
    loop_beta_ = dev_alloc<float>(M);
    loop_lists_ = dev_alloc<int32_t>(7 * M * (cfg_.index_topk + 129));
    loop_tables_ = dev_alloc<int32_t>(2 * size_t(max_requests_) * pool_.total_blocks());
  }
  resid_ = dev_alloc<uint16_t>(M * H);
  x_ = dev_alloc<uint16_t>(M * H);
  y_ = dev_alloc<uint16_t>(M * H);
  if (cfg_.first_k_dense_replace > 0) {
    const size_t I = static_cast<size_t>(geo.local_dense_inter);
    dense_g_ = dev_alloc<uint16_t>(M * I);
    dense_u_ = dev_alloc<uint16_t>(M * I);
    dense_act_ = dev_alloc<uint16_t>(M * I);
  }
  {
    const size_t layers = static_cast<size_t>(cfg_.visits() - cfg_.first_k_dense_replace) + (mtp_ ? 1 : 0);
    const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
    h_route_ids_ = pinned_alloc<int32_t>(layers * M * K);
    h_route_weights_ = pinned_alloc<float>(layers * M * K);
    prefetch_window_bytes_ = l2_prefetch_settings().boundary_window_bytes;
  }
  if (mtp_) {
    mtp_h_ = dev_alloc<uint16_t>(M * H);
    mtp_in_ = dev_alloc<uint16_t>(M * 2 * H);
    if (embed_sharded_) {
      mtp_embed_rows_ = dev_alloc<uint16_t>(M * H);
      d_iota_ = dev_alloc<int64_t>(M);
      std::vector<int64_t> iota(M);
      for (size_t i = 0; i < M; ++i) iota[i] = static_cast<int64_t>(i);
      DGPP_CUDA_OK(cudaMemcpy(d_iota_, iota.data(), M * sizeof(int64_t), cudaMemcpyHostToDevice));
    }
    mtp_r_ = dev_alloc<uint16_t>(M * H);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  // The draft head's screen (engine.draft_head): from the served head, for
  // the decode drafts only; off (with a logged reason) when the setting or
  // the head's form says so.
  if (cfg_.xy_exl3 && !cfg_.dflash_dir.empty() &&
      DraftHead::plan_bytes(lm_vocab_count_, cfg_.hidden_size, max_decode_rows_)) {
    xy_draft_table_ = dev_alloc<uint16_t>(size_t(lm_vocab_count_) * cfg_.hidden_size);
    glm_exl_draft_rows(globals_.head_exl, lm_vocab_begin_ % 128, lm_vocab_count_, xy_draft_table_, stream_);
  }
  if (!cfg_.dflash_dir.empty()) init_dflash();
  if (mtp_ || dflash2_) draft_head_.init(draft_head_matrix(), max_decode_rows_, loader_.rank(), stream_, /*quiet=*/true);
}

void GlmDsaModel::xy_logits(const uint16_t* x, float* y, int rows) {
  const auto& w = globals_.head_exl;
  const int offset = lm_vocab_begin_ % 128;
  for (int i = 0; i < rows; i += 128) {
    const int m = std::min(128, rows - i);
    auto* dst = y + size_t(i) * lm_vocab_count_;
    const bool aligned = w.rows == lm_vocab_count_;
    launch_exl3_gemm_f32(x + size_t(i) * w.cols, w.cols, w, aligned ? dst : xy_head_rows_,
                         m, w.rows, w.cols, 0, stream_, rotated_workspace_, xy_ws_bytes_);
    if (!aligned)
      glm_exl_logits_slice(xy_head_rows_ + offset, w.rows, dst, lm_vocab_count_, m, stream_);
  }
}

void GlmDsaModel::init_dflash() {
  if (!cfg_.loop || tp_world() != 4 || mtp_)
    throw std::invalid_argument("GLM DFlash2 requires loop TP4 without MTP");
  // Five layers, K and V, three local 64-wide heads. The target's
  // position controls visibility, including after a partial acceptance.
  const size_t plane = size_t(max_cache_tokens_) * 192;
  df_cache_ = dev_alloc<uint16_t>(10 * plane);
  for (int i = 0; i < 10; ++i)
    pool_.add_draft_plane({reinterpret_cast<uint8_t*>(df_cache_ + i * plane), kBlockTokens * 192 * 2});
  DFlash2Host host;
  host.hidden = cfg_.hidden_size;
  host.num_target_layers = cfg_.visits();
  host.target_vocab = cfg_.vocab_size;
  host.vocab_count = lm_vocab_count_;
  host.vocab_begin = lm_vocab_begin_;
  host.rank = tp_rank();
  host.world = tp_world();
  host.stream = stream_;
  host.max_requests = max_requests_;
  host.max_tokens = max_tokens_;
  host.max_decode_rows = max_decode_rows_;
  host.max_context = max_context();
  host.position_limit = cfg_.max_position_embeddings;
  host.weights_fp8 = cfg_.dflash_fp8;
  host.device_tables = pool_.block_tables();
  host.total_blocks = static_cast<int>(pool_.total_blocks());
  host.block_tokens = kv_block_tokens_static();
  host.ensure_request_blocks =
      [this](int req, int64_t pos, cudaStream_t st) { return pool_.ensure_request_blocks(req, pos, st); };
  host.plane = [this, plane](int l) {
    return DFlash2Host::Plane{df_cache_ + 2 * l * plane, df_cache_ + (2 * l + 1) * plane};
  };
  host.session_position = [this](int req) { return session_position(req); };
  host.session_pos = d_session_pos_;
  host.decode_tokens = d_tokens_;
  host.gemm = &gemm_;
  host.gemm_ws = gemm_ws_;
  host.gemm_ws_bytes = gemm_ws_bytes_;
  host.boundary = [this] { return boundary_; };
  host.embed_rows = [this](const int64_t* tokens, uint16_t* out, int rows, bool capture) {
    gather_embedding(tokens, out, rows, capture);
  };
  host.gemm_rows = [this](int, bool decode) { gemm_.set_bf12_wide(decode); };
  host.head_topk = [this](const uint16_t* hidden, int rows, int k, int32_t* ids, float* scores) {
    return draft_head_.topk(draft_head_matrix(), hidden, cfg_.hidden_size, rows, k, ids, scores, stream_);
  };
  host.head = [this](const uint16_t* hidden, float* out, int rows) {
    if (draft_head_.logits(draft_head_matrix(), hidden, cfg_.hidden_size, rows, out, lm_vocab_count_, stream_)) return;
    if (cfg_.xy_exl3) return xy_logits(hidden, out, rows);
    gemm_.matmul(hidden, globals_.lm_head, out, rows, lm_vocab_count_, cfg_.hidden_size,
                 DType::BF16, GemmOut::F32, cfg_.hidden_size, gemm_ws_, gemm_ws_bytes_, stream_);
  };
  df_.init(host, cfg_.dflash_dir);
  if (cfg_.loop && tp_rank() == 0 && max_requests_ == 1 && df_.drafts() == 7) {
    if (const auto* path = std::getenv("DGPP_GLM_VERIFY_ROUTES"); path && *path) {
      verify_trace_path_ = path;
      h_verify_conf_ = pinned_alloc<float>(7);
    }
  }
  dflash2_ = true;
}

bool GlmDsaModel::dflash2_draft(int req, int64_t bonus, std::vector<int32_t>* drafts) {
  if (!dflash2_) throw std::logic_error("dflash2_draft: no drafter loaded");
  return df_.draft(req, bonus, drafts);
}

void GlmDsaModel::dflash2_draft_batch(const std::vector<int>& reqs, const std::vector<int64_t>& bonuses,
                                    std::vector<std::vector<int32_t>>* drafts) {
  if (!dflash2_) throw std::logic_error("dflash2_draft_batch: no drafter loaded");
  df_.draft_batch(reqs, bonuses, drafts);
}

// The verdict fences the forward walk. Dump before the next scalar graph
// reuses the pinned staging. These copies invalidate performance timings.
void GlmDsaModel::session_graph_settle(int req, int accepted, int rows) {
  Base::session_graph_settle(req, accepted, rows);
  if (!h_verify_conf_ || rows < 2 || rows > 8) return;
  const int64_t pos = session_position(req) - accepted;
  const int visits = cfg_.visits() - cfg_.first_k_dense_replace;
  const size_t k = cfg_.num_experts_per_tok;
  auto* file = std::fopen(verify_trace_path_.c_str(), "ab");
  if (!file) throw std::runtime_error("cannot open GLM verify trace");
  const int32_t header[] = {rows, accepted, visits, static_cast<int32_t>(k)};
  bool ok = std::fwrite(header, sizeof(header), 1, file) == 1 &&
            std::fwrite(&pos, sizeof(pos), 1, file) == 1 &&
            std::fwrite(h_verify_conf_, sizeof(float), 7, file) == 7;
  for (int i = 0; i < visits && ok; ++i) {
    const size_t off = static_cast<size_t>(i) * max_tokens_ * k;
    ok = std::fwrite(h_route_ids_ + off, sizeof(int32_t), rows * k, file) == rows * k &&
         std::fwrite(h_route_weights_ + off, sizeof(float), rows * k, file) == rows * k;
  }
  if (std::fclose(file) || !ok) throw std::runtime_error("GLM verify trace write failed");
}

void GlmDsaModel::session_graph_capture_block_draft(int req, const PickVerdict* verdict) {
  if (!dflash2_) throw std::logic_error("session_graph_capture_block_draft: no drafter loaded");
  df_.capture_block_draft(req, verdict, df_capture_ctx());
}

void GlmDsaModel::session_graph_capture_block_draft_batch(const PickVerdict* verdicts, int requests) {
  if (!dflash2_) throw std::logic_error("session_graph_capture_block_draft_batch: no drafter loaded");
  df_.capture_block_draft_batch(verdicts, requests, df_capture_ctx());
}

DFlash2CaptureCtx GlmDsaModel::df_capture_ctx() const {
  DFlash2CaptureCtx c;
  c.step_tokens = step_tokens_;
  c.decode_rows = decode_rows_;
  c.graph_feed_rows = graph_feed_rows_;
  c.graph_batch_requests = graph_batch_requests_;
  c.graph_rows_per_request = graph_rows_per_request_;
  c.graph_batch_map_source = graph_batch_map_source_;
  c.graph_device_positions = graph_device_positions_;
  c.graph_device_tokens = graph_device_tokens_;
  return c;
}

HeadMatrix GlmDsaModel::draft_head_matrix() const {
  HeadMatrix m;
  if (cfg_.xy_exl3) m.bf16 = xy_draft_table_;
  else if (globals_.lm_head_fp8.payload) m.fp8 = &globals_.lm_head_fp8;  // engine.mtp_head fp8: the draft's served form
  else {
    m.bf16 = globals_.lm_head;
    m.bf12 = gemm_.bf12_lookup(globals_.lm_head);
  }
  m.n = lm_vocab_count_;
  m.k = cfg_.hidden_size;
  return m;
}


// The lossless 12-bit companions of the decode GEMV's bf16 weights
// (engine.bf16_weights = "bf12"; kernels/bf12_companions.hpp): what this
// checkpoint leaves bf16 on the matmul seam — the dense layers' and the
// draft's attention projections and MLPs, every indexer, the head and
// eh_proj (2.25 of the 3.65 GB of bf16 a step reads per rank at world 4;
// kv_b and the routers ride their own kernels), packed as each layer lands.
// Prefill and the batches past eight rows keep the bf16 bytes — or, under
// bf12-only residency (the bytes returned here, layer by layer), expand
// them and take the packed launches (kernels/gemm.hpp).
void GlmDsaModel::pack_layer_companions(int layer, const GlmDsaLayerResident& r) {
  const auto t0 = std::chrono::steady_clock::now();
  const int64_t H = cfg_.hidden_size;
  const auto release = [&](const void* w) { return loader_.release_packed(layer, w); };
  const auto pack = [&](const uint16_t* w, int64_t n, int64_t k) {
    bf12_.pack_and_release(w, n, k, gemm_, stream_, release);
  };
  const GlmDsaAttnResident& a = r.attn;
  const int64_t lh = a.local_heads;
  if (!a.packed() && !a.qkv_rot.codes) {
    pack(a.qkv_a, cfg_.q_lora_rank + cfg_.kv_lora_rank + cfg_.qk_rope_head_dim, H);
    pack(a.q_b, lh * cfg_.qk_head_dim(), cfg_.q_lora_rank);
  }
  if (a.o_proj != nullptr && a.o_proj_packed.packed == nullptr) pack(a.o_proj, H, lh * cfg_.v_head_dim);
  if (a.owns_indexer()) {
    pack(a.wq_b, static_cast<int64_t>(cfg_.index_n_heads) * cfg_.index_head_dim, cfg_.q_lora_rank);
    pack(a.wk, cfg_.index_head_dim, H);
    pack(a.wp, cfg_.index_n_heads, H);
  }
  if (!r.moe && r.dense.gate != nullptr) {
    pack(r.dense.gate, r.dense.local_inter, H);
    pack(r.dense.up, r.dense.local_inter, H);
    pack(r.dense.down, H, r.dense.local_inter);
  }
  if (r.eh_proj != nullptr) pack(r.eh_proj, H, 2 * H);
  bf12_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The lm head's, the expansion scratch (one slot: no walk of this family
// calls a matrix twice), and the summary.
void GlmDsaModel::finish_companions() {
  const auto t0 = std::chrono::steady_clock::now();
  // (The session core learns the head's rows after the load: the globals' here.)
  const int head_rows = globals_.lm_vocab_count > 0 ? globals_.lm_vocab_count : cfg_.vocab_size;
  bf12_.pack_and_release(globals_.lm_head, head_rows, cfg_.hidden_size, gemm_, stream_,
                         [&](const void* w) { return loader_.release_packed(-1, w); });
  bf12_.finish(gemm_, kBf12ExpandSlots);
  bf12_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  bf12_.log_summary(loader_.rank(), bf12_s_);
  // The draft head's screen from the companion when the bf16 bytes were
  // never device-resident (the 12-bit-only residency); a no-op once built.
  if (mtp_) draft_head_.init(draft_head_matrix(), max_decode_rows_, loader_.rank(), stream_);
}

// bf12-only residency's expansion slot: the largest packed matrix under the
// cap, by formula (pack_layer_companions' matrices).
size_t GlmDsaModel::bf12_slot_bytes(const GlmDsaTextConfig& cfg, int tp_rank, int tp_world,
                                    GlmDsaHeadSharding head, bool mtp) {
  const GlmDsaLocalGeometry geo = GlmDsaLocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const size_t H = static_cast<size_t>(cfg.hidden_size), lh = static_cast<size_t>(geo.local_heads);
  const auto ok = [](size_t n, size_t k) {
    return bf12_shape_ok(static_cast<int>(n), static_cast<int>(k)) ? n * k * 2 : size_t{0};
  };
  const size_t q_lora = static_cast<size_t>(cfg.q_lora_rank);
  bool bf16_attn = mtp && cfg.mtp_layer() >= 0, dense = false, indexer = false;
  for (int l = 0; l < cfg.num_hidden_layers; ++l) {
    bf16_attn = bf16_attn || (!cfg.loop && !cfg.packed_layer(l));
    dense = dense || (!cfg.loop && !cfg.is_moe_layer(l));
    indexer = indexer || cfg.owns_indexer(l);
  }
  const size_t I = static_cast<size_t>(geo.local_dense_inter);
  return Bf12Companions::planned_slot_bytes(
      {bf16_attn ? ok(static_cast<size_t>(cfg.q_lora_rank + cfg.kv_lora_rank + cfg.qk_rope_head_dim), H) : 0,
       bf16_attn ? ok(lh * static_cast<size_t>(cfg.qk_head_dim()), q_lora) : 0,
       bf16_attn ? ok(H, lh * static_cast<size_t>(cfg.v_head_dim)) : 0,
       indexer ? ok(static_cast<size_t>(cfg.index_n_heads) * static_cast<size_t>(cfg.index_head_dim), q_lora) : 0,
       indexer ? ok(static_cast<size_t>(cfg.index_head_dim), H) : 0,
       indexer ? ok(static_cast<size_t>(cfg.index_n_heads), H) : 0, dense ? ok(I, H) : 0, dense ? ok(H, I) : 0,
       mtp && cfg.mtp_layer() >= 0 ? ok(H, 2 * H) : 0, ok(static_cast<size_t>(geo.lm_vocab_count), H)});
}

// The companions' planned bytes: build_bf12_companions' matrices by formula.
size_t GlmDsaModel::bf12_plan_bytes(const GlmDsaTextConfig& cfg, int tp_rank, int tp_world,
                                    GlmDsaHeadSharding head, bool mtp) {
  const GlmDsaLocalGeometry geo = GlmDsaLocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const int64_t H = cfg.hidden_size, lh = geo.local_heads;
  const size_t attn = Bf12Companions::planned_bytes(cfg.q_lora_rank + cfg.kv_lora_rank + cfg.qk_rope_head_dim, H) +
                      Bf12Companions::planned_bytes(lh * cfg.qk_head_dim(), cfg.q_lora_rank) +
                      Bf12Companions::planned_bytes(H, lh * cfg.v_head_dim);
  const size_t indexer =
      Bf12Companions::planned_bytes(static_cast<int64_t>(cfg.index_n_heads) * cfg.index_head_dim, cfg.q_lora_rank) +
      Bf12Companions::planned_bytes(cfg.index_head_dim, H) + Bf12Companions::planned_bytes(cfg.index_n_heads, H);
  const size_t dense = 2 * Bf12Companions::planned_bytes(geo.local_dense_inter, H) +
                       Bf12Companions::planned_bytes(H, geo.local_dense_inter);
  size_t bytes = Bf12Companions::planned_bytes(geo.lm_vocab_count, H);
  const int layers = cfg.num_hidden_layers + (mtp && cfg.mtp_layer() >= 0 ? 1 : 0);
  for (int l = 0; l < layers; ++l) {
    const bool draft = l == cfg.mtp_layer();
    if (draft || (!cfg.loop && !cfg.packed_layer(l))) bytes += attn;
    if (cfg.owns_indexer(l)) bytes += indexer;
    if (!cfg.loop && !draft && !cfg.is_moe_layer(l)) bytes += dense;
    if (draft) bytes += Bf12Companions::planned_bytes(H, 2 * H);
  }
  return bytes;
}

std::vector<float> GlmDsaModel::research_projection_rows(const std::string& target_id,
                                                         int row_begin, int row_count,
                                                         bool enabled) {
  if (cfg_.loop) throw std::invalid_argument("GLM loop projection editing is unavailable");
  if (!enabled) throw std::invalid_argument("weight reads require engine.research_tools=true");
  const auto targets = glm_dsa_modification_targets(cfg_, tp_rank(), tp_world());
  const auto found = std::find_if(targets.begin(), targets.end(),
                                  [&](const auto& t) { return t.id == target_id; });
  if (found == targets.end())
    throw std::invalid_argument("unknown projection target: " + target_id);
  const auto& target = *found;
  if (row_begin < 0 || row_count <= 0 || row_begin > target.output_features - row_count ||
      static_cast<size_t>(row_count) * target.input_features >
          (32u * 1024u * 1024u) / sizeof(float))
    throw std::invalid_argument("projection row slice exceeds bounds or 32 MiB budget");
  const auto& layer = loader_.load_layer(target.layer);
  const uint16_t* bf16 = nullptr;
  PackedMatrix packed;
  if (target.component == "attn.o_proj") {
    bf16 = layer.attn.o_proj;
    packed = layer.attn.o_proj_packed;
  } else if (layer.moe) {
    packed = layer.moe_w.shared[2];
  } else {
    bf16 = layer.dense.down;
  }
  const int64_t cols = target.input_end - target.input_begin;
  std::vector<float> result(static_cast<size_t>(row_count) * cols);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  if (packed.packed) {
    if (packed.rows != target.output_features || packed.cols != cols ||
        packed.bits != target.weight_bits || packed.scale_fmt != kPackedScaleBf16G64)
      throw std::runtime_error("resident projection does not match the checkpoint catalog");
    const size_t words_per_row = cols * packed.bits / 32;
    const size_t scales_per_row = cols / packed_scale_group(packed.scale_fmt);
    std::vector<uint32_t> words(row_count * words_per_row);
    std::vector<uint16_t> scales(row_count * scales_per_row);
    DGPP_CUDA_OK(cudaMemcpy(words.data(), packed.packed + row_begin * words_per_row,
                            words.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemcpy(scales.data(), packed.scales + row_begin * scales_per_row,
                            scales.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (int r = 0; r < row_count; ++r)
      for (int64_t c = 0; c < cols; ++c)
        result[static_cast<size_t>(r) * cols + c] =
            packq_decode(words.data(), scales.data(), cols, packed.bits, r, c, packed.scale_fmt);
  } else {
    if (!bf16 || target.weight_bits != 0)
      throw std::runtime_error("resident projection has no checkpoint BF16 weight");
    std::vector<uint16_t> bits(result.size());
    DGPP_CUDA_OK(cudaMemcpy(bits.data(), bf16 + static_cast<size_t>(row_begin) * cols,
                            bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    std::transform(bits.begin(), bits.end(), result.begin(), bf16_bits_to_float);
  }
  return result;
}

void GlmDsaModel::set_runtime_adapter(std::unique_ptr<adapters::Runtime> adapter, bool enabled) {
  if (!enabled)
    throw std::invalid_argument("runtime adapters require engine.runtime_adapters=true");
  if (kv_blocks_in_use() != 0 ||
      std::any_of(session_pos_.begin(), session_pos_.end(), [](int64_t pos) { return pos != 0; }))
    throw std::invalid_argument("runtime adapter installation requires all sessions idle");
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  for (int req = 0; req < max_session_requests(); ++req) session_close(req);
  runtime_adapter_ = std::move(adapter);
}

GlmDsaModel::~GlmDsaModel() {
  log_staged_prefill_tiles("glm_dsa", stream_);
  if (runtime_adapter_) {
    cudaStreamSynchronize(stream_);
    runtime_adapter_.reset();
  }
  cudaFree(resid_);
  cudaFree(x_);
  cudaFree(y_);
  cudaFree(df_cache_);
  cudaFree(xy_draft_table_);
  cudaFree(xy_head_rows_);
  cudaFree(rotated_workspace_);
  cudaFree(loop_hints_);
  cudaFree(loop_start_);
  cudaFree(loop_beta_);
  cudaFree(loop_lists_);
  cudaFree(loop_tables_);
  cudaFree(routed_out_);
  cudaFree(dense_g_);
  cudaFree(dense_u_);
  cudaFree(dense_act_);
  cudaFreeHost(h_verify_conf_);
  cudaFreeHost(h_route_ids_);
  cudaFreeHost(h_route_weights_);
  cudaFree(gemm_ws_);
  cudaFree(rope_table_);
  cudaFree(mtp_h_);
  cudaFree(mtp_in_);
  cudaFree(mtp_r_);
  cudaFree(mtp_embed_rows_);
  cudaFree(d_iota_);
}

int GlmDsaModel::table_slots() const {
  return loader_.residency() == GlmDsaResidency::Resident ? cfg_.num_moe_layers() + (mtp_ ? 1 : 0) : 0;
}

size_t GlmDsaModel::kv_block_bytes_static(const GlmDsaTextConfig& cfg, int tp_world, bool mtp,
                                          LatentFormat format) {
  const DsaConfig dsa = dsa_config(cfg, tp_world, mtp, format);
  const DsaGeometry g = DsaGeometry::from_config(dsa);
  const size_t layers = static_cast<size_t>(dsa.num_dsa_layers);
  const size_t ilayers = static_cast<size_t>(g.index_layers);
  const size_t pools = static_cast<size_t>(g.pools_per_block);
  return (cfg.dflash_dir.empty() ? 0 : kBlockTokens * 10 * 192 * 2) +
         layers * static_cast<size_t>(dsa.block_tokens) * (g.latent_bytes_per_token + g.latent_scale_bytes_per_token) +
         ilayers * pools * (g.index_k_bytes_per_pool + sizeof(float));
}

GlmDsaModel::MemoryPlan GlmDsaModel::plan_memory(const GlmDsaTextConfig& cfg, int max_tokens,
                                                 int64_t max_cache_tokens, int tp_rank,
                                                 int tp_world, GlmDsaResidency residency,
                                                 int max_requests, bool mtp, int decode_rows,
                                                 LatentFormat latent_format, bool serving_logits) {
  if (max_tokens <= 0) throw std::invalid_argument("plan_memory: max_tokens must be positive");
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument("plan_memory: max_requests must be in [1, kPickMaxRequests]");
  if (max_requests > decode_rows_cap() || decode_rows > decode_rows_cap())
    throw std::invalid_argument("plan_memory: the decode batch is bounded at " +
                                std::to_string(decode_rows_cap()) + " rows (plan D9)");
  const int rows = std::max({kDecodeRows, decode_rows, max_requests});
  if (mtp && cfg.mtp_layer() < 0) throw std::invalid_argument("plan_memory: the config has no draft layer");
  const GlmDsaHeadSharding head = tp_world > 1 ? GlmDsaHeadSharding::VocabSharded : GlmDsaHeadSharding::Full;
  const GlmDsaLocalGeometry geo = GlmDsaLocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const int64_t cache_tokens =
      ((std::max<int64_t>(max_cache_tokens, max_tokens) + kBlockTokens - 1) / kBlockTokens) * kBlockTokens;
  MemoryPlan plan;
  plan.context_tokens = std::min<int64_t>(cache_tokens, cfg.max_position_embeddings);
  const size_t M = static_cast<size_t>(max_tokens);
  const size_t R = static_cast<size_t>(max_requests);
  const size_t H = static_cast<size_t>(cfg.hidden_size);
  const size_t V = static_cast<size_t>(GlmDsaLayerStream::lm_vocab_count(cfg, tp_rank, tp_world, head));
  const DsaConfig dsa = dsa_config(cfg, tp_world, mtp, latent_format);

  if (cfg.xy_exl3) plan.add("GLM EXL3 head rows", 128 * size_t(cfg.vocab_size / tp_world + 256) * 4);
  if (cfg.loop) plan.add("GLM projection expansion", loop_expansion_elements(cfg, tp_world) * 2);
  if (cfg.loop)
    plan.add("GLM loop gates, routed outputs, selections and dual tables",
             M * (6 * H + 4 + 7 * (cfg.index_topk + 129) * 4) + 8 * R * (cache_tokens / kBlockTokens)
             + 28 * sizeof(GlmExpertHints));
  size_t staging = 0, raw_batch = 0;
  // bf12-only residency: the packable bf16 matrices load aside and give
  // their bytes back as each layer is packed (the companions and the
  // prefill scratch are their own lines; all of it precedes the caches).
  const bool bf12_only = Bf12Companions::packed_only() && residency == GlmDsaResidency::Resident;
  if (residency == GlmDsaResidency::Resident) {
    size_t resident = GlmDsaLayerStream::resident_bytes(cfg, tp_rank, tp_world, head, mtp);
    if (bf12_only) resident -= GlmDsaLayerStream::side_bytes(cfg, tp_rank, tp_world, head, mtp);
    plan.add(bf12_only ? "model weights (resident, packed bf16 matrices released)" : "model weights (resident)",
             resident);
    const int layers = cfg.num_hidden_layers + (mtp && cfg.mtp_layer() >= 0 ? 1 : 0);
    const int workers = preload_worker_count(loader_preload_threads(), layers);
    staging = GlmDsaLayerStream::staging_plan_bytes(cfg, tp_rank, tp_world, head, mtp, workers);
    if (bf12_only && workers > 1) {
      for (int first = 0; first < layers; first += workers) {
        size_t raw = 0;
        for (int l = first; l < std::min(first + workers, layers); ++l)
          raw += GlmDsaLayerStream::layer_side_bytes(cfg, l, tp_rank, tp_world);
        raw_batch = std::max(raw_batch, raw);
      }
      raw_batch += GlmDsaLayerStream::globals_side_bytes(cfg, tp_rank, tp_world, head);
    }
  } else {
    size_t largest = 0;
    const int layers_total = cfg.num_hidden_layers + (cfg.mtp_layer() >= 0 ? 1 : 0);
    for (int l = 0; l < layers_total; ++l)
      largest = std::max(largest, GlmDsaLayerStream::layer_bytes(cfg, l, tp_rank, tp_world));
    plan.add("model weights (one streamed layer + globals)",
             largest + GlmDsaLayerStream::globals_bytes(cfg, tp_rank, tp_world, head));
  }
  if (Bf12Companions::enabled() && residency == GlmDsaResidency::Resident)
    plan.add("bf16 decode packing (12-bit companions)", bf12_plan_bytes(cfg, tp_rank, tp_world, head, mtp));
  if (bf12_only)
    plan.add("bf16 prefill expansion scratch",
             static_cast<size_t>(kBf12ExpandSlots) * bf12_slot_bytes(cfg, tp_rank, tp_world, head, mtp));
  const size_t after_weights = plan.total_bytes();
  plan.add("gemm workspace (at least)", size_t{64} << 20);
  plan.add(std::string("dsa cache pool (latent ") + latent_format_name(latent_format) +
               " + rope keys on every layer, fp8 index caches on the indexed layers)",
           DsaStatePool::cache_bytes(dsa, max_requests, cache_tokens));
  plan.add("dsa scratch (projections, selection, attention, the prefill dot tiles)",
           DsaLayer::scratch_bytes(dsa, max_tokens, cache_tokens, rows, kDsaDecodeSplit, kDotBudget));
  if (cfg.qk_rope_head_dim > 0)
    plan.add("rotary table (bf16 cos/sin per position)",
             static_cast<size_t>(cache_tokens) * static_cast<size_t>(cfg.qk_rope_head_dim) * 2);
  {
    size_t core_dev = 0, core_pin = 0;
    session_core_plan_bytes(max_tokens, max_requests, cfg.hidden_size, static_cast<int>(V), mtp,
                            cfg.hidden_size, &core_dev, &core_pin, rows, serving_logits);
    const size_t moe_layers = static_cast<size_t>(cfg.visits() - cfg.first_k_dense_replace) + (mtp ? 1 : 0);
    const size_t K = static_cast<size_t>(cfg.num_experts_per_tok);
    size_t act = core_dev + 3 * M * H * 2;
    if (cfg.first_k_dense_replace > 0) act += 3 * M * static_cast<size_t>(geo.local_dense_inter) * 2;
    plan.add("activations (session core, residual, block io, dense scratch, route staging)", act,
             core_pin + moe_layers * M * K * 8);
  }
  {
    const MoeConfig moe_cfg = cfg.moe_config(static_cast<int>(geo.local_inter));
    const int slots = residency == GlmDsaResidency::Resident ? cfg.num_moe_layers() + (mtp ? 1 : 0) : 0;
    size_t moe_pinned = 0;
    const size_t moe_dev = MoeLayer::scratch_bytes(moe_cfg, max_tokens, rows, slots, &moe_pinned);
    plan.add("moe scratch (routed slots, shared expert, graph tables)", moe_dev, moe_pinned);
  }
  if (!cfg.dflash_dir.empty()) {
    const auto draft = DFlash2Config::from_json_file(cfg.dflash_dir + "/config.json");
    std::vector<std::pair<std::string, size_t>> entries;
    DFlash2Drafter::plan_entries(draft, tp_world, decode_rows, max_tokens, max_requests, V,
                                cfg.dflash_fp8, &entries);
    for (const auto& e : entries) plan.add(e.first, e.second);
    plan.add("GLM DFlash2 cache", size_t(cache_tokens) * 10 * 192 * 2);
  }
  if (cfg.xy_exl3 && !cfg.dflash_dir.empty() && DraftHead::plan_bytes(static_cast<int>(V), cfg.hidden_size, rows))
    plan.add("EXL3 draft rescore table", size_t(V) * cfg.hidden_size * 2);
  if (mtp || !cfg.dflash_dir.empty()) plan.add("draft head screen (2-bit rotated head copy, scratch)", DraftHead::plan_bytes(static_cast<int>(V), cfg.hidden_size, rows));
  if (mtp) plan.add("draft block (gathered hidden, the fused input, its residual, the sharded embedding's rows)",
                    M * H * 2 + M * 2 * H * 2 + M * H * 2 + M * H * 2 + M * 8);
  (void)R;
  if (staging > 0) {
    // The constructor materializes the stack before the caches, so the
    // staging mirror is gone when they are allocated: only the part the
    // caches do not replace stacks with the weights at the boot's peak.
    size_t later = plan.total_bytes() - after_weights;
    if (raw_batch > 0) {
      plan.add("unpacked bf16 batch beyond the caches that replace it", raw_batch > later ? raw_batch - later : 0);
      later -= std::min(later, raw_batch);
    }
    plan.add("loader staging beyond the caches that replace it (pinned host, transient)", 0,
             staging > later ? staging - later : 0);
  }
  return plan;
}

size_t GlmDsaModel::session_snapshot_bytes(const GlmDsaTextConfig& cfg, int, bool mtp) {
  size_t bytes = kSnapshotStamp;
  if (mtp) bytes += static_cast<size_t>(cfg.hidden_size) * 2;  // the draft's hidden row
  return bytes;
}

// ---------------------------------------------------------------------------
// The weight views.
// ---------------------------------------------------------------------------

DsaLayerWeights GlmDsaModel::dsa_view(const GlmDsaAttnResident& a) const {
  DsaLayerWeights w;
  // The indexer (null on a shared-selection layer: DsaLayer then reuses).
  w.wq_b = a.wq_b;
  w.wk = a.wk;
  w.wp = a.wp;
  w.k_norm_w = a.k_norm_w;
  w.k_norm_b = a.k_norm_b;
  w.gate = nullptr;  // kpool 1: no compression gate, no APE
  w.ape = nullptr;
  // The projections: the packed triples on the packed layers, bf16 else.
  if (a.q_a_exl.tiles) {
    w.q_a_exl = a.q_a_exl;
    w.kv_a_exl = a.kv_a_exl;
    w.qb_exl = a.qb_exl;
    w.out_exl = a.out_exl;
    w.index_exl = a.index_exl;
    w.rotated_workspace = rotated_workspace_;
    w.exl_ws_bytes = xy_ws_bytes_;
  } else if (a.qkv_rot.codes) {
    w.rotated_workspace = rotated_workspace_;
    w.qkv_rot = a.qkv_rot;
    w.qb_rot = a.qb_rot;
    w.out_rot = a.out_rot;
    w.out_rot.storage = cfg_.output_bits;
  } else if (a.packed()) {
    w.qkv_a_p = a.qkv_a_packed;
    w.q_b_p = a.q_b_packed;
    w.o_proj_p = a.o_proj_packed;
  } else {
    w.qkv_a = a.qkv_a;
    w.q_b = a.q_b;
    w.o_proj = a.o_proj;
  }
  w.q_aln = a.q_aln;
  w.kv_aln = a.kv_aln;
  w.kv_b = a.kv_b;
  w.rope_table = rope_table_;
  w.rope_table_positions = rope_positions_;
  return w;
}

MoeWeights GlmDsaModel::moe_view(const GlmDsaMoeResident& m, bool hadamard32, bool int8_activations) {
  MoeWeights w;
  w.router_gate = m.router;
  w.router_bias = m.router_bias;
  for (int i = 0; i < 3; ++i) w.shared_packed[i] = m.shared[i];
  w.experts = nullptr;
  w.experts_fp4 = nullptr;
  if (!m.exl3.empty()) w.experts_exl3 = m.exl3.data();
  else w.experts_packed = m.experts.data();
  // The routed experts' input form: plain, H32-rotated (NF4I8), or
  // H32-rotated int8 codes (Mixed346; the layer's existing experts read
  // the plain rows by their view's format).
  w.routed_input_transform = int8_activations ? kMoeInputHadamard32Int8 : hadamard32 ? kMoeInputHadamard32 : kMoeInputPlain;
  return w;
}

void GlmDsaModel::build_layer_objects(const GlmDsaLayerResident& r) {
  if (!dsa_) {
    dsa_ = std::make_unique<DsaLayer>(gemm_, dsa_view(r.attn), dsa_cfg_, max_tokens_, pool_.max_token_slots(),
                                      dsa_scratch_, dsa_scratch_bytes_, gemm_ws_, gemm_ws_bytes_,
                                      max_decode_rows_, kDsaDecodeSplit, kDotBudget);
  } else {
    dsa_->rebind(dsa_view(r.attn));
  }
  if (r.moe) {
    const MoeWeights w = moe_view(r.moe_w, cfg_.expert_input_hadamard32_of(r.layer), cfg_.expert_activation_bits_of(r.layer) == 8);
    if (!moe_) {
      moe_ = std::make_unique<MoeLayer>(w, moe_cfg_, max_tokens_, max_decode_rows_, table_slots());
    } else {
      moe_->rebind(w);
    }
  }
}

// The state every row walk starts from on a fresh request: no blocks (the
// cache rows are written before any row reads them), zeroed rings.
void GlmDsaModel::reset_slot_state(int req) {
  prefill_tail(req) = {};
  pool_.reset_request(req, stream_);
}

SpecSegments GlmDsaModel::spec_segments(int, int) const { return SpecSegments{}; }

void GlmDsaModel::write_state_snapshot(int, uint8_t* d, int) {
  DGPP_CUDA_OK(cudaMemsetAsync(d, 0, kSnapshotStamp, stream_));
}

// ---------------------------------------------------------------------------
// The boundary prefetch windows (bit-identical on or off).
// ---------------------------------------------------------------------------
void GlmDsaModel::prefetch_packed(const PackedMatrix& m) {
  if (m.packed) prefetch_.add(m.packed, m.packed_bytes());
  if (m.scales) prefetch_.add(m.scales, m.scale_bytes());
}

// Before the attention fold: this layer's post norm, the router (and its
// bias) and the shared expert — or the dense MLP — one image.
void GlmDsaModel::prefetch_ffn_side(const GlmDsaLayerResident& r) {
  if (!prefetch_.enabled()) return;
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_.open_window(stream_, prefetch_window_bytes_, prefetch_.boundary_rate());
  if (r.post_norm) prefetch_.add(r.post_norm, H * 2);
  if (r.dense.gate_exl.tiles)
    for (const auto& m : {r.dense.gate_exl, r.dense.up_exl, r.dense.down_exl})
      prefetch_.add(m.tiles, m.tiles_bytes());
  if (!r.moe && r.dense.gate_rot.codes) {
    prefetch_.add(r.dense.gate_rot.codes, r.dense.gate_rot.code_bytes());
    prefetch_.add(r.dense.gate_rot.scales, r.dense.gate_rot.scale_bytes());
  }
  if (r.moe) {
    if (r.moe_w.router) prefetch_.add(r.moe_w.router, static_cast<size_t>(cfg_.n_routed_experts) * H * 2);
    if (r.moe_w.router_bias) prefetch_.add(r.moe_w.router_bias, static_cast<size_t>(cfg_.n_routed_experts) * 4);
    for (int i = 0; i < 3; ++i) prefetch_packed(r.moe_w.shared[i]);
  } else {
    const size_t I = static_cast<size_t>(r.dense.local_inter);
    if (r.dense.gate) prefetch_bf16(r.dense.gate, I * H * 2);
    if (r.dense.up) prefetch_bf16(r.dense.up, I * H * 2);
    if (r.dense.down) prefetch_bf16(r.dense.down, I * H * 2);
  }
}

// Before the MLP fold: the next layer's input norm and its first
// projections (or the head). Resident stacks only (load_layer is a lookup
// there).
static Exl3Matrix xy_quarter(const GlmDsaAttnResident& a, int rank) {
  return rank == 3 ? a.kv_a_exl : exl3_rows_view(a.q_a_exl, rank * 768, rank == 2 ? 512 : 768);
}

static GlmProjection quarter(GlmProjection w, int rank) {
  w.rows /= 4;
  w.codes += rank * w.code_bytes();
  w.scales += rank * w.scale_bytes() / 2;
  return w;
}

void GlmDsaModel::prefetch_attention_side(int layer, bool split, const int64_t* positions, bool reuse) {
  if (!prefetch_.enabled()) return;
  if (layer >= cfg_.num_hidden_layers) {
    prefetch_head();
    return;
  }
  if (loader_.residency() != GlmDsaResidency::Resident) return;
  const GlmDsaLayerResident& r = loader_.load_layer(layer);
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_.open_window(stream_, prefetch_window_bytes_, prefetch_.boundary_rate());
  if (r.input_norm) prefetch_.add(r.input_norm, H * 2);
  const GlmDsaAttnResident& a = r.attn;
  const size_t qkv_rows = static_cast<size_t>(cfg_.q_lora_rank + cfg_.kv_lora_rank + cfg_.qk_rope_head_dim);
  if (a.q_a_exl.tiles) {
    const auto q = split ? xy_quarter(a, tp_rank()) : a.q_a_exl;
    prefetch_.add(q.tiles, q.tiles_bytes());
    if (!split) prefetch_.add(a.kv_a_exl.tiles, a.kv_a_exl.tiles_bytes());
    if (!split) prefetch_.add(a.qb_exl.tiles, a.qb_exl.tiles_bytes());
  } else if (a.qkv_rot.codes) {
    for (const auto& m : {split ? quarter(a.qkv_rot, tp_rank()) : a.qkv_rot, a.qb_rot}) {
      prefetch_.add(m.codes, m.code_bytes());
      prefetch_.add(m.scales, m.scale_bytes());
    }
  } else if (a.packed()) {
    prefetch_packed(a.qkv_a_packed);
    prefetch_packed(a.q_b_packed);
  } else {
    if (a.qkv_a) prefetch_bf16(a.qkv_a, qkv_rows * H * 2);
    if (a.q_b)
      prefetch_bf16(a.q_b, static_cast<size_t>(a.local_heads) * static_cast<size_t>(cfg_.qk_head_dim()) *
                               static_cast<size_t>(cfg_.q_lora_rank) * 2);
  }
  if (a.owns_indexer() && !reuse) {
    if (a.index_exl.tiles && split && dsa_cfg_.index_kpool == 1 && walk_rows_ <= 8)
      prefetch_.add_guarded(a.index_exl.tiles, a.index_exl.tiles_bytes(),
                            {positions, walk_rows_, cfg_.index_topk});
    else if (a.index_exl.tiles) prefetch_.add(a.index_exl.tiles, a.index_exl.tiles_bytes());
    else prefetch_bf16(a.wq_b, static_cast<size_t>(cfg_.index_n_heads) * cfg_.index_head_dim *
                              static_cast<size_t>(cfg_.q_lora_rank) * 2);
    prefetch_bf16(a.wk, static_cast<size_t>(cfg_.index_head_dim) * H * 2);
    prefetch_bf16(a.wp, static_cast<size_t>(cfg_.index_n_heads) * H * 2);
  }
}

// A bf16 matmul weight into the open window: the bytes the walk's launch
// streams — its packed companion's when the GEMM holds one.
void GlmDsaModel::prefetch_bf16(const uint16_t* w, size_t bytes) {
  const void* view = nullptr;
  size_t view_bytes = 0;
  gemm_.resident_view(w, bytes, walk_rows_, &view, &view_bytes);
  prefetch_.add_view(w, view, view_bytes);  // a companion is its own allocation
}

void GlmDsaModel::prefetch_head() {
  if (!prefetch_.enabled()) return;
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_.open_window(stream_, prefetch_window_bytes_, prefetch_.boundary_rate());
  if (globals_.final_norm) prefetch_.add(globals_.final_norm, H * 2);
  if (globals_.head_exl.tiles) prefetch_.add(globals_.head_exl.tiles, globals_.head_exl.tiles_bytes());
  if (globals_.lm_head) prefetch_bf16(globals_.lm_head, static_cast<size_t>(lm_vocab_count_) * H * 2);
}

// ---------------------------------------------------------------------------
// The row walk.
// ---------------------------------------------------------------------------
// The embedding rows of `tokens` into `dst` (device): the whole table's
// gather, or — vocab-sharded — this rank's rows with zeros elsewhere, the
// ranks' partials summed by one fold (a row plus zeros is exact in bf16,
// so the result is bitwise the replicated lookup). The fold's staged
// buffer, when the recorder hands one out, is pinned host memory: the rows
// are copied back to the device residual afterwards.
void GlmDsaModel::gather_embedding(const int64_t* tokens, uint16_t* dst, int T, bool capture) {
  const int H = cfg_.hidden_size;
  if (!embed_sharded_) {
    embed_gather_bf16(globals_.embed, tokens, dst, T, H, stream_);
    return;
  }
  uint16_t* e = stage(dst, T, H, capture);
  embed_gather_sliced_bf16(globals_.embed, tokens, e, T, H, globals_.embed_vocab_begin, globals_.embed_vocab_count,
                           stream_);
  fold(e, T, H, capture);
  if (e != dst) copy_rows_bf16(dst, e, T, H, stream_);
}

uint16_t* GlmDsaModel::stage(uint16_t* fallback, int T, int width, bool capture) {
  if (!boundary_) return fallback;
  uint16_t* s = boundary_->stage(T, width);
  if (s == nullptr && capture) throw std::runtime_error("run_rows: a capture fold does not fit the recorder's staged buffer");
  return s ? s : fallback;
}

void GlmDsaModel::fold(uint16_t* buf, int T, int width, bool capture) {
  if (!boundary_) return;
  if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  boundary_->reduce(buf, T, width);
}

// A boundary with the runtime adapter's correction. The adapter's rank-space
// rows must reach every rank before Bz is added. On a transport that can
// carry a rider (the decode graph's recorded collective) they travel as byte
// digits behind the boundary partial, in its own collective: adapter_rider
// names their place before the sublayer runs, the projections write them
// there, and one kernel behind the collective sums them and adds Bz.
// Otherwise (a null rider) the adapter folds them in a collective of its
// own after the boundary's.
uint16_t* GlmDsaModel::adapter_rider(int layer, bool attention, uint16_t* buf, int T, int width, bool capture) {
  const size_t elems = (boundary_ && capture) ? runtime_adapter_->rider_elems(layer, attention, T) : 0;
  return elems ? boundary_->rider(buf, T, width, elems) : nullptr;
}

void GlmDsaModel::fold_adapted(int layer, bool attention, uint16_t* buf, int T, int width, bool capture,
                               uint16_t* rider) {
  if (rider == nullptr) {
    fold(buf, T, width, capture);
    runtime_adapter_->add(layer, attention, buf, T, stream_, capture);
    return;
  }
  boundary_->reduce_with_rider(buf, T, width, runtime_adapter_->rider_elems(layer, attention, T));
  runtime_adapter_->add_from_rider(layer, attention, rider, buf, T, stream_);
}

// The BF16 dense MLP of the first layers: out = down(silu(gate(x)) * up(x)),
// this rank's intermediate slice, no clamps (the swiglu kernel at an
// infinite limit).
void GlmDsaModel::enqueue_dense(const GlmDsaDenseMlpResident& d, const uint16_t* x, int T, uint16_t* out) {
  const int H = cfg_.hidden_size;
  const int I = static_cast<int>(d.local_inter);
  if (d.gate_exl.tiles) {
    auto project = [&](const Exl3Matrix& w, const uint16_t* input, uint16_t* output) {
      launch_exl3_gemm_bf16(input, w.cols, w, output, T, w.rows, w.cols, 0, stream_,
                            rotated_workspace_, xy_ws_bytes_);
    };
    if (!launch_exl3_pair_bf16(x, d.gate_exl, d.up_exl, dense_g_, dense_u_, T, stream_,
                               rotated_workspace_, xy_ws_bytes_)) {
      project(d.gate_exl, x, dense_g_);
      project(d.up_exl, x, dense_u_);
    }
    swiglu_limit_bf16(dense_g_, dense_u_, dense_act_, static_cast<int64_t>(T) * I,
                      std::numeric_limits<float>::infinity(), stream_);
    project(d.down_exl, dense_act_, out);
    return;
  }
  if (d.gate_rot.codes) {
    if (T <= kGlmProjectionRows) {
      glm_project(d.gate_rot, x, dense_act_, T, rotated_workspace_, stream_, &d.up_rot);
    } else {
      glm_matmul(gemm_, d.gate_rot, x, dense_g_, T, rotated_workspace_, gemm_ws_, gemm_ws_bytes_, stream_);
      glm_matmul(gemm_, d.up_rot, x, dense_u_, T, rotated_workspace_, gemm_ws_, gemm_ws_bytes_, stream_);
      swiglu_limit_bf16(dense_g_, dense_u_, dense_act_, static_cast<int64_t>(T) * I,
                        std::numeric_limits<float>::infinity(), stream_);
    }
    glm_matmul(gemm_, d.down_rot, dense_act_, out, T, rotated_workspace_, gemm_ws_, gemm_ws_bytes_, stream_);
    return;
  }
  if (!d.gate || !d.up || !d.down || I <= 0) throw std::runtime_error("run_rows: the dense MLP is unbound");
  gemm_.matmul(x, d.gate, dense_g_, T, I, H, DType::BF16, GemmOut::BF16, static_cast<size_t>(H), gemm_ws_,
               gemm_ws_bytes_, stream_);
  gemm_.matmul(x, d.up, dense_u_, T, I, H, DType::BF16, GemmOut::BF16, static_cast<size_t>(H), gemm_ws_,
               gemm_ws_bytes_, stream_);
  swiglu_limit_bf16(dense_g_, dense_u_, dense_act_, static_cast<int64_t>(T) * I,
                    std::numeric_limits<float>::infinity(), stream_);
  gemm_.matmul(dense_act_, d.down, out, T, H, I, DType::BF16, GemmOut::BF16, static_cast<size_t>(I), gemm_ws_,
               gemm_ws_bytes_, stream_);
}

template <bool Research, bool Adapted>
void GlmDsaModel::enqueue_layer(const GlmDsaLayerResident& r, int pool_layer, uint16_t* resid,
                                int T, const WalkRows& rows, ResearchOutputs* research) {
  const int H = cfg_.hidden_size;
  const float eps = cfg_.rms_norm_eps;
  build_layer_objects(r);
  GlmExpertHints* first_hints = nullptr;
  GlmExpertPrefetch predicted;
  const bool repeated = cfg_.loop && r.layer >= 26 && r.layer < 54;
  const bool second = repeated && (pool_layer & 1);
  if (cfg_.loop) {
    const size_t bank = repeated ? size_t((r.layer - 26) / 4) * max_tokens_ * (cfg_.index_topk + 129) : 0;
    dsa_->loop_visit(repeated ? loop_lists_ + bank : nullptr, loop_tables_, second);
    if (loop_hints_ && repeated && rows.decode && rows.capture && T <= 8) {
      auto* hints = loop_hints_ + (r.layer - 26);
      if (second)
        predicted = {hints, moe_->graph_expert_table(rows.moe_table_slot), expert_prefetch_count_};
      else
        first_hints = hints;
    }
  }
  // ---- the attention block --------------------------------------------------
  // The previous layer's closing residual add rides the input norm's first
  // pass (one kernel for the pair; bitwise the add then the norm).
  if (pending_add_ != nullptr) {
    glm_residual_add_rmsnorm_bf16(resid, pending_add_, r.input_norm, x_, T, H, eps, stream_);
    pending_add_ = nullptr;
  } else {
    glm_rmsnorm_bf16(resid, r.input_norm, x_, T, H, eps, stream_);
  }
  uint16_t* attn_out = stage(y_, T, H, rows.capture);
  const bool split = cfg_.split_qkv && rows.decode && rows.capture && T <= kGlmProjectionRows;
  // Let the small norms fetch their immutable scales during the exchange.
  // All activation reads remain behind the programmatic wait.
  const bool preload = split && cfg_.xy_exl3 && T <= 8;
  if (cfg_.loop) {
    // Reuse the output stage before O writes it. No zero-padded fold:
    // each rank publishes only its own contiguous quarter of the row.
    dsa_->gathered_qkv(split ? attn_out : nullptr);
    if (split && cfg_.xy_exl3) {
      const auto w = xy_quarter(r.attn, tp_rank());
      launch_exl3_gemm_bf16(x_, H, w, attn_out + tp_rank() * T * 768, T, w.rows, H, 768, stream_,
                            rotated_workspace_, xy_ws_bytes_);
      // Q-B follows the quarter gather. Stage it on the side stream
      // during that exchange, leaving the earlier window for QKV-A
      // and the indexer. No extra collective or main-stream wait.
      if (prefetch_.enabled()) {
        prefetch_.open_window(stream_, prefetch_window_bytes_, prefetch_.boundary_rate());
        prefetch_.add(r.attn.qb_exl.tiles, r.attn.qb_exl.tiles_bytes());
      }
      const bool gathered = boundary_->can_gather_quarters() &&
                            (preload ? boundary_->gather_with_preload(attn_out, 4, T * 768)
                                     : boundary_->token_partition(attn_out, 4, T * 768, true));
      if (!gathered)
        throw std::runtime_error("GLM EXL3 QKV gather unavailable");
    } else if (split) {
      auto w = quarter(r.attn.qkv_rot, tp_rank());
      glm_project(w, x_, attn_out + tp_rank() * T * w.rows, T, rotated_workspace_, stream_);
      if (!boundary_->can_gather_quarters() || !boundary_->token_partition(attn_out, 4, T * w.rows, true))
        throw std::runtime_error("GLM QKV gather unavailable");
    }
  }
  uint16_t* attn_rider = nullptr;
  if constexpr (Adapted) attn_rider = adapter_rider(r.layer, true, attn_out, T, H, rows.capture);
  const auto project_attention = [&](int row0, int count) {
    if constexpr (Adapted) {
      // DSA reuses its projection input scratch for each span. Consume it
      // before the next call, retaining rank-space rows in the walk's order.
      const int width = cfg_.num_attention_heads / tp_world() * cfg_.v_head_dim;
      runtime_adapter_->project(r.layer, true, static_cast<const uint16_t*>(dsa_->debug_attn_out()),
                                width, row0, count, stream_, attn_rider, T);
    }
  };
  if (!dsa_->prepare(T)) throw std::runtime_error("run_rows: DSA GEMM plans unavailable");
  if (rows.decode) {
    dsa_->enqueue_decode(x_, pool_, pool_layer, rows.req_ids, rows.pos, rows.spans, rows.num_requests, T,
                         attn_out, stream_, &prefetch_, /*tail_snapshots=*/nullptr,
                         predicted.hints && expert_prefetch_early_ ? &predicted : nullptr);
    project_attention(0, T);
  } else if (rows.num_spans > 0) {
    // The group's spans one by one: each span's rows attend to their own
    // request's cache and publish to it (the DSA layer's scratch is
    // per call; the pointers step by the span's rows).
    int64_t row0 = 0;
    if (rows.decode_spans) {
      for (int s = 0; s < rows.decode_spans; ++s) row0 += rows.span_lens[s];
      if (!dsa_->prepare(static_cast<int>(row0))) throw std::runtime_error("mixed DSA plans unavailable");
      gemm_.set_bf12_wide(true);
      dsa_->enqueue_decode(x_, pool_, pool_layer, rows.req_ids, rows.pos, rows.spans,
                           rows.decode_spans, static_cast<int>(row0), attn_out, stream_, nullptr, nullptr);
      project_attention(0, static_cast<int>(row0));
      gemm_.set_bf12_wide(false);
    }
    for (int s = rows.decode_spans; s < rows.num_spans; ++s) {
      const int len = rows.span_lens[s];
      if (!dsa_->prepare(len)) throw std::runtime_error("run_rows: DSA GEMM plans unavailable");
      dsa_->enqueue_prefill(x_ + static_cast<size_t>(row0) * H, pool_, pool_layer, rows.span_reqs[s], rows.span_pos0[s],
                            len, attn_out + static_cast<size_t>(row0) * H, stream_, static_cast<int>(row0),
                            false, prefill_tail(rows.span_reqs[s]).rows);
      project_attention(static_cast<int>(row0), len);
      row0 += len;
    }
  } else {
    dsa_->enqueue_prefill(x_, pool_, pool_layer, rows.req, rows.pos0, T, attn_out, stream_, 0, false,
                          prefill_tail(rows.req).rows);
    project_attention(0, T);
  }
  if (rows.decode) prefetch_ffn_side(r);
  if (predicted.hints && !expert_prefetch_early_) predicted.issue(prefetch_, stream_);
  // block boundary 1: o_proj's partial
  if constexpr (Adapted) fold_adapted(r.layer, true, attn_out, T, H, rows.capture, attn_rider);
  else if (preload) boundary_->reduce_with_preload(attn_out, T, H);
  else fold(attn_out, T, H, rows.capture);
  if constexpr (Research) {
    const size_t width =
        static_cast<size_t>(cfg_.num_attention_heads / tp_world()) * cfg_.v_head_dim;
    ProjectionCapture capture;
    capture.id = std::to_string(r.layer) + "/attn.o_proj/0";
    capture.input.resize(width);
    std::vector<uint16_t> output(H);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_CUDA_OK(cudaMemcpy(capture.input.data(),
                            static_cast<const uint16_t*>(dsa_->debug_attn_out()) + (T - 1) * width,
                            width * 2, cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemcpy(output.data(), attn_out + static_cast<size_t>(T - 1) * H, H * 2,
                            cudaMemcpyDeviceToHost));
    for (auto v : output) capture.output.push_back(bf16_bits_to_float(v));
    research->projections.push_back(std::move(capture));
  }
  // ---- the MLP / MoE block ----------------------------------------------------
  // The attention residual add rides the post norm's first pass.
  if (r.moe && moe_->hidden_codes()) {
    // The Mixed346 layer's expert-input codes from the norm's own pass
    // (one kernel instead of the norm and the quantizer; the MoE layer's
    // decode and tensor-core prefill chains read them as given).
    glm_residual_add_rmsnorm_bf16_quant_int8(resid, attn_out, r.post_norm, x_, moe_->hidden_codes(),
                                             static_cast<size_t>(H), moe_->hidden_code_scales(),
                                             static_cast<size_t>(H / 128), T, H, eps, stream_);
    moe_->mark_hidden_codes_ready(true);
  } else {
    glm_residual_add_rmsnorm_bf16(resid, attn_out, r.post_norm, x_, T, H, eps, stream_);
  }
  uint16_t* ffn_out = stage(y_, T, H, rows.capture);
  uint16_t* ffn_rider = nullptr;
  if constexpr (Adapted) ffn_rider = adapter_rider(r.layer, false, ffn_out, T, H, rows.capture);
  const auto enqueue = [&](int row0, int count, bool decode, int) {
    const size_t offset = static_cast<size_t>(row0) * H;
    if (r.moe) {
      MoeTraceStaging trace;
      if (rows.trace) {
        trace.ids = rows.trace->ids + static_cast<size_t>(row0) * cfg_.num_experts_per_tok;
        trace.weights = rows.trace->weights + static_cast<size_t>(row0) * cfg_.num_experts_per_tok;
        trace.biased = rows.trace->biased
            ? rows.trace->biased + static_cast<size_t>(row0) * cfg_.n_routed_experts : nullptr;
      }
      if (cfg_.loop) {
        // The shared expert uses a different codec. Keep the routed sum
        // unrounded until the shared projection has been added.
        // The attention fold prefetches the shared expert. A routed
        // verification batch can stream more than the entire L2 before
        // the shared MLP gets to use it. Both read x_ and have separate
        // destinations. Keep the final weighted sum in the original order.
        const bool shared_first = cfg_.xy_exl3 && rows.decode && rows.capture &&
                                  count <= 8 && prefetch_.enabled() && !predicted.hints;
        if (shared_first) enqueue_dense(r.dense, x_ + offset, count, ffn_out + offset);
        if (rows.decode) {
          moe_->enqueue_decode_f32(x_ + offset, routed_out_, count, nullptr, stream_,
                                   rows.moe_table_slot, false, rows.pos + row0, predicted.hints);
          if (first_hints)
            glm_rank_experts(moe_->decode_ids(), moe_->decode_weights(), rows.pos + row0,
                             count, expert_prefetch_count_, first_hints, stream_);
          if (rows.trace) {
            // Kernel copies to mapped staging preserve the graph contract.
            const size_t n = static_cast<size_t>(count) * cfg_.num_experts_per_tok;
            device_copy(trace.ids, moe_->decode_ids(), n * sizeof(int32_t), stream_);
            device_copy(trace.weights, moe_->decode_weights(), n * sizeof(float), stream_);
          }
        } else
          moe_->enqueue_prefill_f32(x_ + offset, routed_out_, count, rows.trace ? &trace : nullptr,
                                    stream_, MoeExpertKernel::kMma, decode ? count : 0,
                                    decode ? rows.pos + row0 : nullptr);
        if (!shared_first) enqueue_dense(r.dense, x_ + offset, count, ffn_out + offset);
        if (rows.decode)
          glm_loop_fold_slots(ffn_out + offset, moe_->decode_slot_down(), moe_->decode_weights(),
                              rows.pos + row0, count, stream_);
        else
          glm_loop_add_routed(ffn_out + offset, routed_out_, count, stream_);
      } else if (rows.decode)
        moe_->enqueue_decode(x_ + offset, ffn_out + offset, count, nullptr, stream_, rows.moe_table_slot, rows.pos + row0);
      else
        moe_->enqueue_prefill(x_ + offset, ffn_out + offset, count,
                              rows.trace ? &trace : nullptr, stream_, decode ? count : 0, decode ? rows.pos + row0 : nullptr);
    } else {
      gemm_.set_bf12_wide(decode);
      enqueue_dense(r.dense, x_ + offset, count, ffn_out + offset);
    }
    if constexpr (Adapted) {
      if (runtime_adapter_->has(r.layer, false)) {
        if (r.moe) {
          const auto shared = moe_->shared_projection_input(count, rows.decode || decode);
          runtime_adapter_->project(r.layer, false, shared.data, shared.stride, row0, count,
                                    stream_, ffn_rider, T);
        } else {
          runtime_adapter_->project(r.layer, false, dense_act_, cfg_.intermediate_size / tp_world(),
                                    row0, count, stream_, ffn_rider, T);
        }
      }
    }
    if constexpr (Research) {
      if (row0 + count == T) {
        ProjectionCapture capture;
        capture.id = std::to_string(r.layer) + "/mlp.down_proj/0";
        DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
        if (r.moe) {
          const auto shared = moe_->research_shared_prefill_last_row(count);
          capture.input.resize(shared.input_features);
          capture.output.resize(H);
          DGPP_CUDA_OK(cudaMemcpy(capture.input.data(), shared.input, capture.input.size() * 2,
                                  cudaMemcpyDeviceToHost));
          DGPP_CUDA_OK(
              cudaMemcpy(capture.output.data(), shared.output, H * 4, cudaMemcpyDeviceToHost));
        } else {
          const size_t width = cfg_.intermediate_size / tp_world();
          capture.input.resize(width);
          std::vector<uint16_t> output(H);
          DGPP_CUDA_OK(cudaMemcpy(capture.input.data(), dense_act_ + (count - 1) * width, width * 2,
                                  cudaMemcpyDeviceToHost));
          DGPP_CUDA_OK(cudaMemcpy(output.data(), ffn_out + static_cast<size_t>(T - 1) * H, H * 2,
                                  cudaMemcpyDeviceToHost));
          for (auto v : output) capture.output.push_back(bf16_bits_to_float(v));
        }
        research->projections.push_back(std::move(capture));
      }
    }
  };
  if (rows.run) {
    const int combined_from = r.moe ? kPackqMmaFromRows
                                    : std::min(max_decode_rows_, dense_gemv_rows()) + 1;
    rows.run->for_each_kernel_group([&](int count, int next) {
      // Combining short prompts can move the dense MLP from native
      // rotated weights to rounded BF16 expansion. Preserve the kernel
      // each prompt uses alone. Decode rows stay in one group.
      if (r.dense.gate_rot.codes && (count <= kGlmProjectionRows || next <= kGlmProjectionRows))
        return false;
      return count >= combined_from && next >= combined_from;
    }, enqueue);
  } else {
    enqueue(0, T, rows.decode, 0);
  }
  gemm_.set_bf12_wide(rows.decode);
  if (rows.decode) {
    // Second visits reuse the first pass's lists in place of the indexer.
    const bool loop_back = cfg_.loop && r.layer == 53 && !second;
    const bool reuse = loop_back || (second && r.layer < 53);
    prefetch_attention_side(loop_back ? 26 : r.layer + 1, split, rows.pos, preload && reuse);
  }
  // block boundary 2: the sliced down projections
  if constexpr (Adapted) fold_adapted(r.layer, false, ffn_out, T, H, rows.capture, ffn_rider);
  else if (preload) boundary_->reduce_with_preload(ffn_out, T, H);
  else fold(ffn_out, T, H, rows.capture);
  if constexpr (Research) {
    // Dense outputs have the same replicated BF16 boundary as attention.
    // Shared-expert outputs stay separate FP32 partials for the coordinator.
    if constexpr (Adapted) {
      if (r.moe)
        runtime_adapter_->shared_capture(r.layer, research->projections.back().output, T, stream_);
    }
    if (!r.moe && (tp_world() > 1 || Adapted)) {
      std::vector<uint16_t> output(H);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      DGPP_CUDA_OK(cudaMemcpy(output.data(), ffn_out + static_cast<size_t>(T - 1) * H,
                              H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      for (int i = 0; i < H; ++i)
        research->projections.back().output[i] = bf16_bits_to_float(output[i]);
    }
  }
  // The closing add is deferred into the next norm's first pass (the next
  // layer's input norm, the final norm or the draft head's); nothing reads
  // the residual before that, and the next stage() handout is taken after it.
  pending_add_ = ffn_out;
}

void GlmDsaModel::flush_pending_add(uint16_t* resid, int T) {
  if (pending_add_ == nullptr) return;
  glm_residual_add_bf16(resid, pending_add_, static_cast<int64_t>(T) * cfg_.hidden_size, stream_);
  pending_add_ = nullptr;
}

template <bool Research, bool Adapted>
GlmDsaModel::Outputs GlmDsaModel::run_rows_impl(const RowRun& run, ResearchOutputs* research) {
  if constexpr (Research || Adapted) {
    if (cfg_.loop) throw std::invalid_argument("GLM loop projection capture and adapters are unavailable");
  }
  const int T = run.T, req = run.req;
  if (pending_add_ != nullptr) throw std::logic_error("run_rows: a residual add is pending from an earlier walk");
  // The packed companions' wide launches are the decode batch's alone (a
  // short prefill chunk keeps its Lt algorithm: kernels/gemm.hpp).
  gemm_.set_bf12_wide(run.decode);
  walk_rows_ = T;
  if (run.capture && loader_.residency() != GlmDsaResidency::Resident)
    throw std::logic_error("run_rows: a capture needs a resident stack");
  const int H = cfg_.hidden_size;
  const RowInputs in = begin_run(run);
  gather_embedding(in.tokens, resid_, T, run.capture);
  const auto capture_residual = [&](const uint16_t* values) {
    if constexpr (Research) {
      const size_t offset = research->residuals.size();
      research->residuals.resize(offset + H);
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      DGPP_CUDA_OK(cudaMemcpy(research->residuals.data() + offset,
                              values + static_cast<size_t>(T - 1) * H, H * 2,
                              cudaMemcpyDeviceToHost));
    }
  };
  if constexpr (Research) capture_residual(resid_);
  Outputs out;
  const char* route_file = cfg_.loop && !run.decode && !run.capture && tp_rank() == 0
      ? std::getenv("DGPP_GLM_LOOP_ROUTES") : nullptr;
  const bool traces = !run.decode && (route_traces_ || route_file);
  const bool verify_trace = run.capture && run.decode && h_verify_conf_ && T >= 2 && T <= 8;
  if (verify_trace)
    device_copy(h_verify_conf_, df_.confidence(), 7 * sizeof(float), stream_);
  // Offline, single-sequence replay only. These records contain prompt IDs.
  const char* features = cfg_.loop && !run.decode && !run.capture && tp_rank() == 0
      ? std::getenv("DGPP_GLM_LOOP_FEATURES") : nullptr;
  std::vector<uint16_t> taps;
  if (features) taps.resize(size_t(5) * T * H);
  const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
  WalkRows rows;
  rows.run = &run;
  rows.decode_spans = run.decode_spans;
  rows.req_ids = in.req_ids;
  rows.pos = in.pos;
  rows.spans = in.spans;
  rows.num_requests = in.num_requests;
  rows.req = req;
  rows.pos0 = run.pos0;
  rows.decode = run.decode;
  rows.capture = run.capture;
  rows.span_reqs = run.span_reqs;
  rows.span_pos0 = run.span_pos0;
  rows.span_lens = run.span_lens;
  rows.num_spans = run.num_spans;
  if (cfg_.xy_exl3 && !run.decode && !run.capture) {
    if (!rows.num_spans) prefill_tail(req).record(rows.pos0, T);
    for (int s = rows.decode_spans; s < rows.num_spans; ++s)
      prefill_tail(rows.span_reqs[s]).record(rows.span_pos0[s], rows.span_lens[s]);
  }
  // DGPP_GLM_DSA_CAPTURE_DECODE=1: an eager decode walk keeps every layer's
  // rows too (the decode-vs-prefill localizer in glm_dsa_decode_test).
  static const bool capture_decode_env = std::getenv("DGPP_GLM_DSA_CAPTURE_DECODE") != nullptr;
  const bool capture_layers = run.capture_layers || (session_capture_layers_ && !run.capture) ||
                              (run.decode && !run.capture && capture_decode_env);
  for (int step = 0; step < cfg_.visits(); ++step) {
    const int layer = cfg_.physical(step);
    if (cfg_.loop && layer == 26) {
      flush_pending_add(resid_, T);
      const int cycle = cfg_.second(step);
      glm_loop_gate(resid_, globals_.gates[cycle], globals_.biases[cycle], loop_start_, loop_beta_, T, stream_);
      if (cycle) glm_loop_tables(pool_.block_tables(), loop_tables_, max_requests_, pool_.total_blocks(), stream_);
    }
    const GlmDsaLayerResident& r = loader_.load_layer(layer);
    MoeTraceStaging trace;
    rows.trace = nullptr;
    rows.moe_table_slot = -1;
    if (r.moe) {
      const int ordinal = moe_ordinal(layer);
      rows.moe_table_slot = run.capture ? ordinal : -1;
      if (traces || verify_trace) {
        const size_t slot = static_cast<size_t>(step - cfg_.first_k_dense_replace) * static_cast<size_t>(max_tokens_) * K;
        trace.ids = h_route_ids_ + slot;
        trace.weights = h_route_weights_ + slot;
        trace.biased = nullptr;
        rows.trace = &trace;
        out.route_ids.emplace_back();  // filled after the sync
        out.route_weights.emplace_back();
      }
    }
    enqueue_layer<Research, Adapted>(r, cfg_.cache_layer(step), resid_, T, rows, research);
    if (cfg_.loop && layer == 53) {
      flush_pending_add(resid_, T);
      glm_loop_blend(resid_, loop_start_, loop_beta_, T, stream_);
    }
    if (dflash2_) {
      const int tap = df_.tap(step);
      if (tap >= 0) {
        flush_pending_add(resid_, T);
        df_.project_tap(tap, resid_, T, run.capture);
      }
    }
    if (features && step >= 81 && (step - 81) % 6 == 0) {
      flush_pending_add(resid_, T);
      DGPP_CUDA_OK(cudaMemcpyAsync(taps.data() + size_t((step - 81) / 6) * T * H, resid_,
                                   size_t(T) * H * 2, cudaMemcpyDeviceToHost, stream_));
    }
    if constexpr (Research) {
      if (layer + 1 < cfg_.num_hidden_layers) {
        flush_pending_add(resid_, T);
        capture_residual(resid_);
      }
    }
    if (capture_layers) {
      flush_pending_add(resid_, T);  // the snapshot reads the residual itself
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      std::vector<uint16_t> snap(static_cast<size_t>(T) * H);
      DGPP_CUDA_OK(cudaMemcpy(snap.data(), resid_, snap.size() * 2, cudaMemcpyDeviceToHost));
      out.layer_states.push_back(std::move(snap));
      if (r.attn.owns_indexer()) {  // the layer's selection (its dependants reuse it)
        const size_t ms = static_cast<size_t>(dsa_->geometry().max_selected);
        std::vector<int32_t> sel(static_cast<size_t>(T) * ms);
        DGPP_CUDA_OK(cudaMemcpy(sel.data(), dsa_->debug_topk(), sel.size() * 4, cudaMemcpyDeviceToHost));
        out.dsa_selections.push_back(std::move(sel));
      }
    }
  }
  // Keep hidden rows for MTP; serving projects only each request's last
  // prefill row. All-row diagnostics and decode keep their full head.
  if (pending_add_ != nullptr) {
    glm_residual_add_rmsnorm_bf16(resid_, pending_add_, globals_.final_norm, h_, T, H, cfg_.rms_norm_eps, stream_);
    pending_add_ = nullptr;
  } else {
    glm_rmsnorm_bf16(resid_, globals_.final_norm, h_, T, H, cfg_.rms_norm_eps, stream_);
  }
  if (dflash2_) df_.store_features(T, in.req_ids, in.pos);
  if (features) {
    std::vector<int64_t> ids(T);
    DGPP_CUDA_OK(cudaMemcpyAsync(ids.data(), in.tokens, T * sizeof(int64_t), cudaMemcpyDeviceToHost, stream_));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    if (auto* f = std::fopen(features, "ab")) {
      const bool ok = std::fwrite(&T, sizeof(T), 1, f) == 1 &&
                      std::fwrite(ids.data(), sizeof(int64_t), T, f) == ids.size() &&
                      std::fwrite(taps.data(), sizeof(uint16_t), taps.size(), f) == taps.size();
      if (std::fclose(f) || !ok) DGPP_LOG_ERROR("GLM feature trace write failed");
    } else {
      DGPP_LOG_ERROR("GLM feature trace open failed");
    }
  }
  if constexpr (Research) capture_residual(h_);
  const bool packed_logits = project_head_rows(run, [&](int input_row, int output_row, int rows) {
    if (cfg_.xy_exl3)
      return xy_logits(h_ + size_t(input_row) * H, logits_ + size_t(output_row) * lm_vocab_count_, rows);
    gemm_.set_bf12_wide(run.decode || input_row < run.decode_rows());
    gemm_.matmul(h_ + static_cast<size_t>(input_row) * H, globals_.lm_head,
                 logits_ + static_cast<size_t>(output_row) * lm_vocab_count_, rows, lm_vocab_count_,
                 H, DType::BF16, GemmOut::F32, static_cast<size_t>(H), gemm_ws_, gemm_ws_bytes_,
                 stream_);
  });
  // The draft block's input: the last rows' POST-final-norm hidden into
  // the slots' windows by position.
  // A group prefill stores every row: each span's last window rows land
  // in its own slot (2026-09-14).
  store_run_draft_hidden(run, in, h_);
  if (run.decode) prefetch_.join(stream_);
  out = finish_run(run, std::move(out), packed_logits);
  if (!run.capture && traces) {
    if (route_file) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    for (size_t l = 0; l < out.route_ids.size(); ++l) {
      const size_t slot = l * static_cast<size_t>(max_tokens_) * K;
      out.route_ids[l].assign(h_route_ids_ + slot, h_route_ids_ + slot + static_cast<size_t>(T) * K);
      out.route_weights[l].assign(h_route_weights_ + slot, h_route_weights_ + slot + static_cast<size_t>(T) * K);
    }
    if (route_file) {
      // One line per prefill chunk, visit-major. Each row contains K IDs.
      // Offline diagnostic only. Do not expose request text or token IDs.
      if (auto* file = std::fopen(route_file, "a")) {
        std::fprintf(file, "%d", T);
        for (size_t l = 0; l < out.route_ids.size(); ++l) {
          const auto* ids = h_route_ids_ + l * static_cast<size_t>(max_tokens_) * K;
          for (size_t i = 0; i < T * K; ++i) std::fprintf(file, " %d", ids[i]);
        }
        std::fputc('\n', file);
        std::fclose(file);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// The cold diagnostic forward: slot 0, fresh state, every row.
// ---------------------------------------------------------------------------
GlmDsaModel::Outputs GlmDsaModel::forward(const std::vector<int64_t>& token_ids, bool capture_layers) {
  const int T = static_cast<int>(token_ids.size());
  if (T <= 0) throw std::invalid_argument("forward: empty token batch");
  if (T > max_tokens_) throw std::invalid_argument("forward: tokens exceed max_tokens");
  if (T > max_context_) throw std::invalid_argument("forward: tokens exceed the context bound");
  for (int64_t id : token_ids)
    if (id < 0 || id >= cfg_.vocab_size) throw std::invalid_argument("forward: token id out of range");
  if (session_pos_[0] != 0) throw std::logic_error("forward: slot 0 holds an open session (close it first)");
  open_slot(0);
  if (!pool_.ensure_request_blocks(0, T, stream_)) throw std::runtime_error("forward: the cache pool cannot cover the batch");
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

GlmDsaModel::Outputs GlmDsaModel::run_rows(const RowRun& run) {
  if (runtime_adapter_) return run_rows_impl<false, true>(run, nullptr);
  return run_rows_impl<false>(run, nullptr);
}

GlmDsaModel::ResearchOutputs GlmDsaModel::research_forward(const std::vector<int64_t>& ids,
                                                           bool enabled) {
  if (!enabled)
    throw std::invalid_argument("research capture requires engine.research_tools=true");
  if (mtp_) throw std::invalid_argument("research capture requires MTP off");
  if (ids.empty() || ids.size() > static_cast<size_t>(max_tokens_) ||
      ids.size() > static_cast<size_t>(max_context_))
    throw std::invalid_argument("research capture: prompt exceeds bounds or is empty");
  for (auto id : ids)
    if (id < 0 || id >= cfg_.vocab_size)
      throw std::invalid_argument("research capture: invalid token ID");
  if (session_pos_[0] != 0) throw std::logic_error("research capture: slot 0 is in use");
  open_slot(0);
  try {
    if (!pool_.ensure_request_blocks(0, ids.size(), stream_))
      throw std::runtime_error("research capture: insufficient KV capacity");
    RowRun run;
    run.req = 0;
    run.ids = ids.data();
    run.T = static_cast<int>(ids.size());
    run.pos0 = 0;
    ResearchOutputs result;
    result.prediction = runtime_adapter_ ? run_rows_impl<true, true>(run, &result)
                                         : run_rows_impl<true>(run, &result);
    session_close(0);
    return result;
  } catch (...) {
    session_close(0);
    throw;
  }
}

// ---------------------------------------------------------------------------
// The graph era.
// ---------------------------------------------------------------------------
void GlmDsaModel::graph_prepare() {
  if (loader_.residency() != GlmDsaResidency::Resident)
    throw std::logic_error("session_graph_prepare: the decode graph needs a resident stack");
  for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
    const GlmDsaLayerResident& r = loader_.load_layer(layer);
    build_layer_objects(r);
    for (int rows = 1; rows <= max_decode_rows_; ++rows)
      if (!dsa_->prepare(rows)) throw std::runtime_error("session_graph_prepare: DSA GEMM plans unavailable");
    if (r.moe) moe_->prepare_graph_table(moe_ordinal(layer), stream_);
  }
  if (mtp_) {
    const GlmDsaLayerResident& r = loader_.load_layer(cfg_.mtp_layer());
    build_layer_objects(r);
    for (int rows = 1; rows <= max_decode_rows_; ++rows)
      if (!dsa_->prepare(rows)) throw std::runtime_error("session_graph_prepare: DSA GEMM plans unavailable");
    moe_->prepare_graph_table(cfg_.num_moe_layers(), stream_);
  }
}

// ---------------------------------------------------------------------------
// The MTP draft block: eh_proj over [enorm(embed(tok_{q+1})) | hnorm(h_q)],
// one full layer (its own pool layer and indexer), shared_head.norm, the
// shared head.
// ---------------------------------------------------------------------------
void GlmDsaModel::mtp_run_rows(int req, const int64_t* tokens, int64_t first_pos, int T, bool decode_row,
                               bool capture, int head_rows, int batch_requests, int hidden_row) {
  if (head_rows > logits_capacity_rows_)
    throw std::invalid_argument("draft head exceeds logits capacity");
  if (!mtp_) throw std::logic_error("mtp_run_rows: MTP is not enabled");
  if (T <= 0 || T > max_tokens_) throw std::invalid_argument("mtp_run_rows: rows");
  if (head_rows < 0 || head_rows > T) throw std::invalid_argument("mtp_run_rows: head_rows");
  gemm_.set_bf12_wide(decode_row);  // the decode batch's alone (kernels/gemm.hpp)
  if (pending_add_ != nullptr) throw std::logic_error("mtp_run_rows: a residual add is pending from an earlier walk");
  walk_rows_ = T;
  const int H = cfg_.hidden_size;
  const float eps = cfg_.rms_norm_eps;
  const int64_t* d_pos = decode_row ? d_step_pos_ : d_prefill_pos_;
  const int32_t* d_req = decode_row ? d_req_ids_ : d_prefill_req_;
  const int32_t* d_spans = decode_row ? d_req_spans_ : d_prefill_spans_;
  if (!decode_row) stage_prefill_meta(req, first_pos, T);
  const GlmDsaLayerResident& r = loader_.load_layer(cfg_.mtp_layer());
  if (!r.enorm || !r.hnorm || !r.eh_proj || !r.shared_head_norm)
    throw std::runtime_error("mtp_run_rows: the draft layer's head tensors are unbound");
  // ---- the input fusion --------------------------------------------------
  const uint16_t* hin = prefill_hidden_span(h_, H, hidden_row, T);
  if (decode_row) {
    gather_draft_hidden(d_req, d_pos, mtp_h_, T);
    hin = mtp_h_;
  }
  const uint16_t* embed_table = globals_.embed;
  const int64_t* embed_ids = tokens;
  if (embed_sharded_) {
    // The draft's rows gathered and folded into the scratch; the fused
    // input kernel then indexes that scratch by row.
    gather_embedding(tokens, mtp_embed_rows_, T, capture);
    embed_table = mtp_embed_rows_;
    embed_ids = d_iota_;
  }
  glm_mtp_input_bf16(embed_table, embed_ids, hin, nullptr, 0, r.enorm, r.hnorm, mtp_in_, T, H, eps, stream_);
  gemm_.matmul(mtp_in_, r.eh_proj, mtp_r_, T, H, 2 * H, DType::BF16, GemmOut::BF16, static_cast<size_t>(2 * H),
               gemm_ws_, gemm_ws_bytes_, stream_);
  // ---- the draft layer (the stack's objects rebound to its weights) ------
  WalkRows rows;
  rows.req_ids = d_req;
  rows.pos = d_pos;
  rows.spans = d_spans;
  rows.num_requests = batch_requests > 0 ? batch_requests : 1;
  rows.req = req;
  rows.pos0 = first_pos;
  rows.decode = decode_row;
  rows.capture = capture;
  rows.moe_table_slot = capture ? cfg_.num_moe_layers() : -1;
  rows.trace = nullptr;
  enqueue_layer<false>(r, cfg_.num_hidden_layers, mtp_r_, T, rows);
  flush_pending_add(mtp_r_, T);  // every draft row's residual (the chain reads them), not only the head's
  if (head_rows == 0) {  // prefill rows fill the cache; no head
    if (decode_row) prefetch_.join(stream_);
    return;
  }
  // ---- head: the draft distribution over the last head_rows rows --------
  const uint16_t* head_in = mtp_r_ + static_cast<size_t>(T - head_rows) * H;
  glm_rmsnorm_bf16(head_in, r.shared_head_norm, h_, head_rows, H, eps, stream_);
  if (decode_row && draft_head_.logits(draft_head_matrix(), h_, static_cast<size_t>(H), head_rows, logits_,
                                       static_cast<size_t>(lm_vocab_count_), stream_)) {
    // the draft head's screen (kernels/draft_head.hpp): the masked row
  } else if (globals_.lm_head_fp8.payload) {
    // engine.mtp_head = fp8: the draft's distribution from the head's
    // block-FP8 copy (the fp8 scale-GEMM core, f32 logits as below); the
    // verifier's head (run_rows) is untouched.
    static const bool logged = [&] {
      DGPP_LOG_INFO("glm_dsa: the draft head reads the block-FP8 copy ({} rows a call here)", head_rows);
      return true;
    }();
    (void)logged;
    launch_scale_gemm_f32(h_, static_cast<size_t>(H), globals_.lm_head_fp8.payload, globals_.lm_head_fp8.scales,
                          logits_, head_rows, lm_vocab_count_, H, stream_);
  } else {
    gemm_.matmul(h_, globals_.lm_head, logits_, head_rows, lm_vocab_count_, H, DType::BF16, GemmOut::F32,
                 static_cast<size_t>(H), gemm_ws_, gemm_ws_bytes_, stream_);
  }
  if (decode_row) prefetch_.join(stream_);
  if (decode_row && (!capture || decode_tail_mirrors_) && head_rows <= max_decode_rows_)
    DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits_, static_cast<size_t>(head_rows) * lm_vocab_count_ * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
}

GlmDsaModel::Outputs GlmDsaModel::mtp_forward(const std::vector<int64_t>& token_ids) {
  if (!mtp_) refuse_mtp("mtp_forward");
  const int T = static_cast<int>(token_ids.size());
  if (T < 2) throw std::invalid_argument("mtp_forward: at least two tokens");
  if (T > max_tokens_) throw std::invalid_argument("mtp_forward: tokens exceed max_tokens");
  for (int64_t id : token_ids)
    if (id < 0 || id >= cfg_.vocab_size) throw std::invalid_argument("mtp_forward: token id out of range");
  if (session_pos_[0] != 0) throw std::logic_error("mtp_forward: slot 0 holds an open session");
  open_slot(0);
  if (!pool_.ensure_request_blocks(0, T, stream_)) throw std::runtime_error("mtp_forward: the cache pool cannot cover the batch");
  RowRun run;
  run.req = 0;
  run.ids = token_ids.data();
  run.T = T;
  run.decode = false;
  run.all_rows = true;
  (void)run_rows(run);
  const int rows = T - 1;
  DGPP_CUDA_OK(cudaMemcpyAsync(d_tokens_, token_ids.data() + 1, static_cast<size_t>(rows) * 8, cudaMemcpyHostToDevice,
                               stream_));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  mtp_run_rows(0, d_tokens_, 0, rows, /*decode_row=*/false, /*capture=*/false, /*head_rows=*/rows, 0);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  const int H = cfg_.hidden_size;
  Outputs out;
  out.lm_vocab_begin = lm_vocab_begin_;
  out.lm_vocab_count = lm_vocab_count_;
  out.final_hidden_bits.resize(static_cast<size_t>(rows) * H);
  out.logits.resize(static_cast<size_t>(rows) * lm_vocab_count_);
  DGPP_CUDA_OK(cudaMemcpy(out.final_hidden_bits.data(), h_, out.final_hidden_bits.size() * 2, cudaMemcpyDeviceToHost));
  DGPP_CUDA_OK(cudaMemcpy(out.logits.data(), logits_, out.logits.size() * 4, cudaMemcpyDeviceToHost));
  session_close(0);
  return out;
}

}  // namespace dgpp
