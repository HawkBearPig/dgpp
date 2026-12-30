#include "models/dsv41/model.hpp"
#include "models/dsv41/prefill_shards.hpp"
#include "models/staged_prefill_record.hpp"

#include "kernels/dsv41_dspark.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/scale_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "kernels/glm_norm.hpp"
#include "kernels/kernels.hpp"

namespace dgpp {
using session_detail::dev_alloc;
using session_detail::pinned_alloc;

// ---------------------------------------------------------------------------
// The shapes.
// ---------------------------------------------------------------------------
Csa2Config Dsv41Model::csa2_config(const Dsv41TextConfig& cfg, int tp_world) {
  Csa2Config c;
  c.hidden = cfg.hidden_size;
  c.q_lora = cfg.q_lora_rank;
  c.o_lora = cfg.o_lora_rank;
  c.num_heads = cfg.num_attention_heads;
  c.o_groups = cfg.o_groups;
  c.index_heads = cfg.index_n_heads;
  c.index_topk = cfg.index_topk;
  c.candidate_block = cfg.candidate_block_size > 0 ? cfg.candidate_block_size : 8;
  c.candidate_blocks = cfg.candidate_topk_blocks > 0 ? cfg.candidate_topk_blocks : 2048;
  c.window = cfg.sliding_window;
  c.ring_slots = live_slots(cfg);
  c.block_tokens = kBlockTokens;
  c.eps = cfg.rms_norm_eps;
  c.tp = tp_world;
  c.exl3 = cfg.weights_exl3;
  c.compensated_prefill = cfg.rank_blocked_exl3() && tp_world == 2;
  Csa2Config::validate(c);
  return c;
}

Csa2PoolShape Dsv41Model::pool_shape(const Dsv41TextConfig& cfg, int max_requests, int64_t cache_tokens) {
  Csa2PoolShape s;
  s.layers = cfg.max_layer();
  int tails = 0;
  for (const int l : cfg.kv_source_layer_ids) {
    s.cache_ratio.push_back(cfg.compress_ratio(l));
    if (cfg.compress_ratio(l) == 2) ++tails;
  }
  s.tail_ordinals = tails;
  s.max_requests = max_requests;
  s.token_slots = cache_tokens;
  s.block_tokens = kBlockTokens;
  s.ring_slots = live_slots(cfg);
  return s;
}

size_t Dsv41Model::kv_block_bytes_static(const Dsv41TextConfig& cfg) {
  const auto bytes = [&](int64_t tokens) {
    const Csa2PoolShape s = pool_shape(cfg, 1, tokens);
    size_t total = 0;
    for (const int r : s.cache_ratio) {
      const size_t slots = static_cast<size_t>(tokens / s.block_tokens) * static_cast<size_t>(s.block_tokens / r);
      total += slots * latent_row_bytes(Csa2StatePool::kMainFormat, kCsa2Latent) + slots * kCsa2IndexDim +
               slots * sizeof(float);
    }
    return total;
  };
  return bytes(2 * kBlockTokens) - bytes(kBlockTokens);
}

int Dsv41Model::cache_ordinal(int layer) const { return cache_ord_[static_cast<size_t>(layer)]; }
int Dsv41Model::tail_ordinal(int layer) const { return tail_ord_[static_cast<size_t>(layer)]; }

namespace {
// The Engram fold of the second block can overlap the first block's
// attention. Keep their buffers disjoint. Both have finished by the time
// the expert chain starts gathering rows or writing down projections.
// Neither the next layer nor the other block uses these bytes again until
// both accumulations have written their results to y_ on the same stream.
struct LayerStorage {
  size_t kv, down, attention, offset;

  LayerStorage(const Dsv41TextConfig& cfg, const Csa2Config& c, int tokens,
               int64_t cache_tokens, int decode_rows, int splits, size_t dot_budget) {
    const size_t elements = static_cast<size_t>(tokens) * cfg.hidden_size;
    kv = cfg.engram_layer_ids.empty() ? 0 : elements * (cfg.hc_mult + 1) * sizeof(uint16_t);
    down = elements * (cfg.num_experts_per_tok + 1) * sizeof(float);
    size_t projections;
    attention = Csa2Layer::scratch_bytes(c, tokens, cache_tokens, decode_rows, splits, dot_budget, &projections);
    // Only the leading projection buffers are transient. In particular,
    // selections survive the FFN and can be read by the next layer.
    const size_t head = std::max(kv, down - std::min(down, projections));
    offset = (head + 255) / 256 * 256;
  }
  size_t bytes() const { return offset + attention; }
  // Only use space recovered by sharing the transient projection buffers.
  // Short-chunk deployments keep reading scales directly from the weights.
  size_t scale_bytes(const Dsv41TextConfig& cfg, int world, Dsv41Residency residency, bool native) const {
    if (!native || world != 4 || residency != Dsv41Residency::Resident || cfg.weights_exl3 ||
        cfg.hidden_size != 5120 || cfg.moe_intermediate_size != 4 * 576 ||
        cfg.n_routed_experts != kFlashExpertCount || cfg.num_experts_per_tok != kFlashExpertRoutes)
      return 0;
    const size_t cache = cfg.num_hidden_layers * kFlashScaleBytesPerLayer;
    return cache + offset <= kv + down ? cache : 0;
  }
};
}  // namespace

// ---------------------------------------------------------------------------
// Construction.
// ---------------------------------------------------------------------------
Dsv41Model::Dsv41Model(const Dsv41TextConfig& cfg, const std::string& checkpoint_dir,
                       int max_tokens, int64_t max_cache_tokens, Dsv41Residency residency,
                       BoundaryReducer* boundary, int tp_rank, int tp_world, int max_requests,
                       bool mtp, int decode_rows, bool serving_logits)
    : cfg_(cfg),
      loader_(cfg, checkpoint_dir, tp_rank, tp_world, residency,
              tp_world > 1 ? Dsv41HeadSharding::VocabSharded : Dsv41HeadSharding::Full,
              mtp && residency == Dsv41Residency::Resident),
      world_(tp_world) {
  if (max_tokens <= 0) throw std::invalid_argument("Dsv41Model: max_tokens must be positive");
  if (mtp) {
    if (cfg_.num_nextn_predict_layers < 1 || cfg_.dspark_target_layer_ids.empty())
      throw std::invalid_argument("Dsv41Model: mtp needs the DSpark draft stages and target layers");
    if (cfg_.dspark_block_size < 1 || cfg_.dspark_block_size > Csa2Layer::kMaxDraftBlock ||
        cfg_.dspark_block_size > kSpecRows - 1)
      throw std::invalid_argument("Dsv41Model: dspark_block_size must be in [1, min(kMaxDraftBlock, kSpecRows - 1)]");
    if (cfg_.dspark_markov_rank < 1 || cfg_.dspark_markov_rank > 512 || cfg_.dspark_noise_token_id < 0 ||
        cfg_.dspark_noise_token_id >= cfg_.vocab_size)
      throw std::invalid_argument("Dsv41Model: the DSpark Markov rank or noise token is out of range");
    for (const int l : cfg_.dspark_target_layer_ids)
      if (l < 0 || l >= cfg_.num_hidden_layers) throw std::invalid_argument("Dsv41Model: a DSpark target layer is out of range");
    targets_ = static_cast<int>(cfg_.dspark_target_layer_ids.size());
  }
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument("Dsv41Model: max_requests must be in [1, kPickMaxRequests]");
  if (max_requests > decode_rows_cap() || decode_rows > decode_rows_cap())
    throw std::invalid_argument("Dsv41Model: the decode batch is bounded at " + std::to_string(decode_rows_cap()) +
                                " rows: max_requests and decode_rows must not exceed it");
  if ((tp_world > 1) != (boundary != nullptr))
    throw std::invalid_argument("Dsv41Model: a boundary reducer is required exactly when tp_world > 1");
  init_stream();
  loader_.set_reader_stream(stream_);
  log_memory_ledger("dsv41: loader opened");
  const int H = cfg_.hidden_size;
  globals_ = loader_.load_globals();
  if (cfg_.vision.enabled) {
    vision_ = std::make_unique<Dsv41VisionEncoder>(cfg_, globals_.vision, stream_);
    image_mask_ = dev_alloc<uint8_t>(max_tokens);
  }
  embed_sharded_ = globals_.embed_vocab_count < cfg_.vocab_size;
  if (embed_sharded_ && boundary == nullptr)
    throw std::invalid_argument("Dsv41Model: a vocab-sharded embedding needs the boundary reducer (world > 1)");
  // The Engram tables and their constants: mapped before the sources go.
  const bool has_engram = !cfg_.engram_layer_ids.empty();
  if (has_engram) {
    sidecar_ = dsv41_load_engram_sidecar_for(checkpoint_dir, cfg_, Dsv41LayerStream::engram_source_dir());
    (void)loader_.load_engram_tables(&sidecar_);
  }
  if (residency == Dsv41Residency::Resident) {
    // Eager load, parallel when DGPP_PRELOAD_THREADS asks (unset keeps the
    // serial loop); release_sources() still runs once everything is up.
    loader_.load_layers_parallel(0, (mtp ? cfg_.max_layer() : cfg_.num_hidden_layers),
                                 loader_preload_threads());
    loader_.release_sources();
  }
  log_memory_ledger("dsv41: layers resident, sources released");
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
    sp.snapshot_align = kBlockTokens;  // a whole block of the ratio-1 cache (two of the ratio-2 caches')
    // A sub-block cut (align 2, to cache prompts shorter than a block) is
    // deferred: the partial-block copy lands on the CSA2 state pool, a
    // second paged pool the scheduler's block reservation does not size,
    // so a sub-block snapshot under real load acquires a block the pool
    // still needs and a later kernel writes out of range (surfaced at
    // reset_request's ring memset on the four-slot plain world, 2026-09-14).
    // The fix is to size the CSA2 pool's snapshot headroom; the plan §8.
    sp.draft_width = mtp ? targets_ * H : H;  // the draft window holds [h_t1 | h_t2 | h_t3] per row
    sp.eos = static_cast<int32_t>(cfg_.eos_token_id);
    init_session(sp);
  }
  if (max_decode_rows_ > decode_rows_cap())
    throw std::logic_error("Dsv41Model: the session core widened the decode batch past the family's cap");
  gemm_ws_bytes_ = std::max<size_t>(64u << 20, gemm_.query_workspace_bytes(max_tokens_, lm_vocab_count_, H, DType::BF16));
  gemm_ws_ = dev_alloc<char>(gemm_ws_bytes_);
  if (cfg_.weights_exl3) {
    // The EXL3 GEMV's own workspace for the head and the DSpark main
    // projection (its arrival counters must start at zero and stay the
    // launcher's: the cuBLASLt workspace above is written by cuBLASLt).
    exl3_ws_bytes_ = std::max(exl3_gemm_ws_bytes_for(lm_vocab_count_, H),
                              exl3_gemm_ws_bytes_for(H, std::max(1, targets_) * H));
    exl3_ws_ = dev_alloc<char>(exl3_ws_bytes_);
    DGPP_CUDA_OK(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_));
    if (cfg_.rank_blocked_exl3() && world_ == 2 && H == 5120 && max_tokens_ >= 8192)
      exl3_preload_flash_wide_kernels();
  }
  gemm_.set_decode_rows(max_decode_rows_);
  const Dsv41LocalGeometry& geo = loader_.geometry();
  moe_cfg_ = cfg_.moe_config(static_cast<int>(geo.local_inter), /*draft=*/false);
  if (mtp) draft_moe_cfg_ = cfg_.moe_config(static_cast<int>(geo.local_inter), /*draft=*/true);
  mhc_cfg_.hc_mult = cfg_.hc_mult;
  mhc_cfg_.hidden = H;
  mhc_cfg_.sinkhorn_iters = cfg_.hc_sinkhorn_iters;
  mhc_cfg_.hc_eps = cfg_.hc_eps;
  mhc_cfg_.norm_eps = cfg_.rms_norm_eps;
  GlmMhcConfig::validate_config(mhc_cfg_);
  csa2_cfg_ = csa2_config(cfg_, tp_world);
  // The decode form of every dense bf16/fp8 site (the csa2 projections, the
  // engram wkv, the draft's main_proj, the lm head): the streaming
  // tensor-core GEMM unless the environment asks for the GEMV chunks (an
  // A/B switch: the two forms are tolerance-equal, not bitwise, and a
  // request's rows must meet the same form batched and alone).
  dense_mma_ = std::getenv("DGPP_DSV41_DENSE_GEMV") == nullptr;
  if (boundary_) boundary_->bind_stream(stream_);  // the stream-ordered reducer's stream (plan D9)
  csa2_cfg_.dense_mma = dense_mma_;
  gemm_.set_decode_mma(dense_mma_);
  csa2_cfg_.index_weight_mma = dense_mma_;  // unsplit, no companion for idx_wp
  // The mHC dots take the tiled form at every prefill row count: a row's
  // collapse coefficients are then one chain whatever rows share the
  // launch, and a prompt prefilled in a group (session_prefill_group) is
  // bitwise the prompt alone (the vector form under 16 rows was not).
  mhc_set_tile_min_tokens(1);
  // The layer -> cache / tail ordinals.
  cache_ord_.assign(static_cast<size_t>(cfg_.max_layer()), -1);
  tail_ord_.assign(static_cast<size_t>(cfg_.max_layer()), -1);
  {
    std::vector<int> tail_of_source(cfg_.kv_source_layer_ids.size(), -1);
    int t = 0;
    for (size_t i = 0; i < cfg_.kv_source_layer_ids.size(); ++i)
      if (cfg_.compress_ratio(cfg_.kv_source_layer_ids[i]) == 2) tail_of_source[i] = t++;
    tails_ = t;
    for (int l = 0; l < cfg_.max_layer(); ++l) {
      const int kv = cfg_.kv_source_of(l);
      if (kv < 0) continue;
      for (size_t i = 0; i < cfg_.kv_source_layer_ids.size(); ++i)
        if (cfg_.kv_source_layer_ids[i] == kv) {
          cache_ord_[static_cast<size_t>(l)] = static_cast<int>(i);
          if (cfg_.is_kv_source(l)) tail_ord_[static_cast<size_t>(l)] = tail_of_source[i];
        }
    }
  }
  // The pool and the CSA2 scratch.
  const int64_t slots = max_cache_tokens_;
  pool_.init(pool_shape(cfg_, max_requests_, slots));
  const LayerStorage storage(cfg_, csa2_cfg_, max_tokens_, slots, max_decode_rows_, kDecodeSplit,
                             score_budget(csa2_cfg_, max_tokens_));
  const size_t scale_bytes = storage.scale_bytes(cfg_, tp_world, residency, prefill_act_native_);
  const size_t head_bytes = s_default_prefill_replicate_attention && prefill_bounded_ && prefill_act_native_ &&
                                    !cfg_.weights_exl3 && residency == Dsv41Residency::Resident
                                ? Dsv41PrefillHeads::bytes(csa2_cfg_, cfg_.decoder_first_layer(), max_tokens_)
                                : 0;
  auto* workspace = dev_alloc<char>(storage.bytes() + scale_bytes + head_bytes);
  expert_scale_cache_ = {reinterpret_cast<uint8_t*>(workspace + storage.bytes()), scale_bytes};
  prefill_head_storage_ = {reinterpret_cast<uint8_t*>(workspace + storage.bytes() + scale_bytes), head_bytes};
  down_storage_ = {reinterpret_cast<float*>(workspace), storage.down / sizeof(float)};
  csa2_scratch_bytes_ = storage.attention;
  csa2_scratch_ = workspace + storage.offset;
  log_memory_ledger("dsv41: pool and scratch");
  // The rotary tables: the window's (theta, no YaRN) and the compressed
  // layers' (compress theta with YaRN).
  {
    std::vector<float> win(32), comp(32);
    csa2_rope_inv_freq_host(cfg_.qk_rope_head_dim, cfg_.rope_theta, 0, cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow,
                            win.data());
    csa2_rope_inv_freq_host(cfg_.qk_rope_head_dim, cfg_.compress_rope_theta, cfg_.original_max_position_embeddings,
                            cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow, comp.data());
    inv_freq_window_ = dev_alloc<float>(32);
    inv_freq_compressed_ = dev_alloc<float>(32);
    DGPP_CUDA_OK(cudaMemcpy(inv_freq_window_, win.data(), 32 * 4, cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(cudaMemcpy(inv_freq_compressed_, comp.data(), 32 * 4, cudaMemcpyHostToDevice));
  }
  const size_t M = static_cast<size_t>(max_tokens_);
  const size_t R = static_cast<size_t>(max_requests_);
  const size_t rows = static_cast<size_t>(std::max(max_decode_rows_, max_tokens_));
  streams_a_ = dev_alloc<uint16_t>(M * 4 * H);
  streams_b_ = dev_alloc<uint16_t>(M * 4 * H);
  x_ = dev_alloc<uint16_t>((mtp ? rows : M) * H);
  y_ = dev_alloc<uint16_t>(M * H);
  collapsed_ = dev_alloc<uint16_t>(M * H);
  post_bf16_ = dev_alloc<uint16_t>(M * 4);
  comb_bf16_ = dev_alloc<uint16_t>(M * 16);
  post_f32_ = dev_alloc<float>(M * 4);
  comb_f32_ = dev_alloc<float>(M * 16);
  pre_a_ = dev_alloc<float>(M * 4);
  pre_b_ = dev_alloc<float>(M * 4);
  one_hot_ = dev_alloc<float>(M * 4);
  mhc_logits_ = dev_alloc<float>(M * static_cast<size_t>(mhc_cfg_.coeff_rows()));
  mhc_counters_ = dev_alloc<int>(M);
  DGPP_CUDA_OK(cudaMemset(mhc_counters_, 0, M * sizeof(int)));
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&mhc_side_, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&mhc_fork_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&mhc_join_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaStreamCreateWithFlags(&attn_side_, cudaStreamNonBlocking));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&attn_fork_, cudaEventDisableTiming));
  DGPP_CUDA_OK(cudaEventCreateWithFlags(&attn_join_, cudaEventDisableTiming));
  {
    std::vector<float> oh(M * 4, 0.0f);
    for (size_t t = 0; t < M; ++t) oh[t * 4] = 1.0f;
    DGPP_CUDA_OK(cudaMemcpy(one_hot_, oh.data(), oh.size() * 4, cudaMemcpyHostToDevice));
  }
  if (has_engram) {
    std::span<uint16_t> kv(reinterpret_cast<uint16_t*>(workspace), storage.kv / sizeof(uint16_t));
    engram_ = std::make_unique<Dsv41EngramLayer>(cfg_, loader_.load_engram_tables(), sidecar_, max_tokens_, max_requests_, kv);
    engram_->set_dense_mma(dense_mma_);
    d_ctx_ = dev_alloc<int32_t>(R * 4);
    spec_ctx_ = dev_alloc<int32_t>(rows * 4);
    std::vector<int32_t> pad(R * 4, sidecar_.pad_class);
    DGPP_CUDA_OK(cudaMemcpy(d_ctx_, pad.data(), pad.size() * 4, cudaMemcpyHostToDevice));
  }
  if (tails_ > 0) spec_tails_ = dev_alloc<float>(static_cast<size_t>(tails_) * static_cast<size_t>(max_decode_rows_) * 2 * kCsa2Latent);
  {
    // The bounded prefill's tail and segment coefficients (window rows).
    const size_t win = static_cast<size_t>(cfg_.sliding_window);
    tail_streams_ = dev_alloc<uint16_t>(R * win * 4 * H);
    tail_move_ = dev_alloc<uint16_t>(win * 4 * H);
    tail_pre_ = dev_alloc<float>(R * win * 4);
    prefill_tails_.resize(R);
    seg_pre_ = dev_alloc<float>(win * 4);
    if (cfg_.sliding_window > max_tokens_)
      throw std::invalid_argument("Dsv41Model: max_tokens must cover the sliding window (the bounded prefill's segment)");
    const int dec0 = cfg_.decoder_first_layer();
    for (int l = dec0; l < cfg_.num_hidden_layers; ++l)
      if (cfg_.compress_ratio(l) > 1 || (cfg_.is_kv_source(l) && l != dec0))
        throw std::invalid_argument("Dsv41Model: the decoder (from the last kv source on) must read that source at ratio 1");
  }
  if (mtp) {
    const size_t W = static_cast<size_t>(targets_) * H;
    const size_t D = static_cast<size_t>(max_decode_rows_);
    const size_t block = static_cast<size_t>(cfg_.dspark_block_size);
    main_hidden_ = dev_alloc<uint16_t>(M * W);
    main_gather_ = dev_alloc<uint16_t>(D * W);
    blk_pos_ = dev_alloc<int64_t>(D);
    blk_tok_ = dev_alloc<int64_t>(D);
    blk_req_ = dev_alloc<int32_t>(D);
    blk_spans_ = dev_alloc<int32_t>(D + 1);
    base_logits_ = dev_alloc<float>(D * static_cast<size_t>(lm_vocab_count_));
    conf_ = dev_alloc<float>(R * block);
    d_draft_pos_ = dev_alloc<int64_t>(M);
    d_draft_req_ = dev_alloc<int32_t>(M);
    DGPP_CUDA_OK(cudaMemsetAsync(conf_, 0, R * block * 4, stream_));
  }
  {
    const size_t layers = static_cast<size_t>(cfg_.num_hidden_layers);
    const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
    h_route_ids_ = pinned_alloc<int32_t>(layers * M * K);
    h_route_weights_ = pinned_alloc<float>(layers * M * K);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  // The lm head's 12-bit companion (engine.bf16_weights; bitwise the bf16
  // values): the tensor-core decode form reads 12 bits per weight through
  // it (mma_gemv.hpp's bf12 form, 2026-10-20; before that the companion
  // was packed and never read: the form took every width from the bf16
  // bytes) — the head is read twice per pass, the draft's base logits and
  // the verify's. The bf16 bytes stay resident for the prefill forms (the
  // tensor-core instance refuses the release). Before the draft head's
  // screen, which takes the companion when the bf16 bytes are gone.
  if (Bf12Companions::enabled() && globals_.lm_head != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    bf12_.pack_and_release(globals_.lm_head, lm_vocab_count_, cfg_.hidden_size, gemm_, stream_,
                           [&](const void* w) { return loader_.release_packed(-1, w); });
    bf12_.finish(gemm_, kBf12ExpandSlots);
    bf12_.log_summary(loader_.rank(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  log_memory_ledger("dsv41: model ready");
  // The draft head's screen (engine.draft_head): from the served head, for
  // the decode drafts only; off (with a logged reason) when the setting or
  // the head's form says so.
  // (The EXL3 head has no bf16 bytes: the screen reads the bf16 / bf12
  // head alone and stays off — the draft takes the EXL3 head's logits.)
  if (mtp_ && globals_.lm_head != nullptr)
    draft_head_.init(draft_head_matrix(), max_decode_rows_, loader_.rank(), stream_, /*quiet=*/true);
}

void Dsv41Model::head_logits(const uint16_t* h, int rows, float* out, cudaStream_t stream) {
  const int H = cfg_.hidden_size;
  if (globals_.lm_head_x.tiles != nullptr) {
    launch_exl3_gemm_f32(h, static_cast<size_t>(H), globals_.lm_head_x, out, rows, lm_vocab_count_, H, 0, stream,
                         exl3_ws_, exl3_ws_bytes_);
    return;
  }
  gemm_.matmul(h, globals_.lm_head, out, rows, lm_vocab_count_, H, DType::BF16, GemmOut::F32, static_cast<size_t>(H),
               gemm_ws_, gemm_ws_bytes_, stream);
}

HeadMatrix Dsv41Model::draft_head_matrix() const {
  HeadMatrix m;
  m.bf16 = globals_.lm_head;
  m.bf12 = gemm_.bf12_lookup(globals_.lm_head);
  m.n = lm_vocab_count_;
  m.k = cfg_.hidden_size;
  return m;
}


Dsv41Model::~Dsv41Model() {
  cudaStreamSynchronize(stream_);
  log_staged_prefill_tiles("dsv41", stream_);
  for (cudaEvent_t e : ov_ev_)
    if (e) cudaEventDestroy(e);
  csa2_.reset();
  vision_.reset();
  cudaFree(image_mask_);
  moe_.reset();
  engram_.reset();
  cudaFree(gemm_ws_);
  cudaFree(exl3_ws_);
  cudaFree(down_storage_.data());
  cudaFree(inv_freq_window_);
  cudaFree(inv_freq_compressed_);
  cudaFree(streams_a_);
  cudaFree(streams_b_);
  cudaFree(x_);
  cudaFree(y_);
  cudaFree(collapsed_);
  cudaFree(post_bf16_);
  cudaFree(comb_bf16_);
  cudaFree(post_f32_);
  cudaFree(comb_f32_);
  cudaFree(pre_a_);
  cudaFree(pre_b_);
  cudaFree(one_hot_);
  cudaFree(mhc_logits_);
  cudaFree(mhc_counters_);
  if (mhc_join_) cudaEventDestroy(mhc_join_);
  if (mhc_fork_) cudaEventDestroy(mhc_fork_);
  if (mhc_side_) {
    cudaStreamSynchronize(mhc_side_);
    cudaStreamDestroy(mhc_side_);
  }
  if (attn_join_) cudaEventDestroy(attn_join_);
  if (attn_fork_) cudaEventDestroy(attn_fork_);
  if (attn_side_) {
    cudaStreamSynchronize(attn_side_);
    cudaStreamDestroy(attn_side_);
  }
  cudaFree(d_ctx_);
  cudaFree(spec_ctx_);
  cudaFree(spec_tails_);
  cudaFree(tail_streams_);
  cudaFree(tail_move_);
  cudaFree(tail_pre_);
  cudaFree(seg_pre_);
  cudaFree(main_hidden_);
  cudaFree(main_gather_);
  cudaFree(blk_pos_);
  cudaFree(blk_tok_);
  cudaFree(blk_req_);
  cudaFree(blk_spans_);
  cudaFree(base_logits_);
  cudaFree(conf_);
  cudaFree(d_draft_pos_);
  cudaFree(d_draft_req_);
  draft_moe_.reset();
  cudaFreeHost(h_route_ids_);
  cudaFreeHost(h_route_weights_);
}

// ---------------------------------------------------------------------------
// The memory plan.
// ---------------------------------------------------------------------------
Dsv41Model::MemoryPlan Dsv41Model::plan_memory(const Dsv41TextConfig& cfg, int max_tokens,
                                               int64_t max_cache_tokens, int tp_rank, int tp_world,
                                               Dsv41Residency residency, int max_requests, bool mtp,
                                               int decode_rows, bool serving_logits) {
  if (max_tokens <= 0) throw std::invalid_argument("plan_memory: max_tokens must be positive");
  if (mtp && (cfg.num_nextn_predict_layers < 1 || cfg.dspark_target_layer_ids.empty()))
    throw std::invalid_argument("plan_memory: mtp needs the DSpark draft stages and target layers");
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument("plan_memory: max_requests must be in [1, kPickMaxRequests]");
  if (max_requests > decode_rows_cap() || decode_rows > decode_rows_cap())
    throw std::invalid_argument("plan_memory: the decode batch is bounded at " + std::to_string(decode_rows_cap()) + " rows");
  const int rows = std::max({kDecodeRows, decode_rows, max_requests});
  const Dsv41HeadSharding head = tp_world > 1 ? Dsv41HeadSharding::VocabSharded : Dsv41HeadSharding::Full;
  const Dsv41LocalGeometry geo = Dsv41LocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const int64_t cache_tokens =
      ((std::max<int64_t>(max_cache_tokens, max_tokens) + kBlockTokens - 1) / kBlockTokens) * kBlockTokens;
  MemoryPlan plan;
  plan.context_tokens = std::min<int64_t>(cache_tokens, cfg.max_position_embeddings);
  const size_t M = static_cast<size_t>(max_tokens);
  const size_t R = static_cast<size_t>(max_requests);
  const size_t H = static_cast<size_t>(cfg.hidden_size);
  const size_t V = static_cast<size_t>(Dsv41LayerStream::lm_vocab_count(cfg, tp_rank, tp_world, head));
  if (!cfg.weights_exl3 && Bf12Companions::enabled()) {
    plan.add("bf16 decode packing (the lm head's 12-bit companion)",
             Bf12Companions::planned_bytes(static_cast<int64_t>(V), static_cast<int64_t>(H)));
    if (Bf12Companions::packed_only())
      plan.add("bf16 prefill expansion scratch",
               static_cast<size_t>(kBf12ExpandSlots) * Bf12Companions::planned_slot_bytes({V * H * 2}));
  }
  size_t staging = 0;
  if (residency == Dsv41Residency::Resident) {
    plan.add("model weights (resident)", Dsv41LayerStream::resident_bytes(cfg, tp_rank, tp_world, head, mtp));
    staging = Dsv41LayerStream::staging_plan_bytes(cfg, tp_rank, tp_world, head, mtp, loader_preload_threads());
  } else {
    size_t largest = 0;
    for (int l = 0; l < (mtp ? cfg.max_layer() : cfg.num_hidden_layers); ++l)
      largest = std::max(largest, Dsv41LayerStream::layer_bytes(cfg, l, tp_rank, tp_world));
    plan.add("model weights (one streamed layer + globals)",
             largest + Dsv41LayerStream::globals_bytes(cfg, tp_rank, tp_world, head));
  }
  const size_t after_weights = plan.total_bytes();
  if (cfg.vision.enabled)
    plan.add("vision workspace (patches, tiled attention, aligner and image mask)",
             Dsv41VisionEncoder::workspace_bytes(cfg) + M);
  plan.add("gemm workspace (at least)", size_t{64} << 20);
  if (cfg.weights_exl3) {
    const int targets = mtp ? static_cast<int>(cfg.dspark_target_layer_ids.size()) : 1;
    plan.add("EXL3 vocabulary head and draft projection workspace",
             std::max(exl3_gemm_ws_bytes_for(static_cast<int>(V), cfg.hidden_size),
                      exl3_gemm_ws_bytes_for(cfg.hidden_size, targets * cfg.hidden_size)));
  }
  const Csa2Config c2 = csa2_config(cfg, tp_world);
  const Csa2PoolShape shape = pool_shape(cfg, max_requests, cache_tokens);
  plan.add("csa2 cache pool (fp4_block main KV + index keys on the kv sources, the window rings, the compressor tails)",
           Csa2StatePool::cache_bytes(shape));
  const LayerStorage storage(cfg, c2, max_tokens, cache_tokens, rows, kDecodeSplit, score_budget(c2, max_tokens));
  plan.add("csa2 scratch, Engram KV and expert down projections (shared)", storage.bytes());
  if (const size_t bytes = storage.scale_bytes(cfg, tp_world, residency, s_default_prefill_act_native))
    plan.add("routed expert decode scale cache", bytes);
  if (s_default_prefill_replicate_attention && s_default_prefill_bounded && s_default_prefill_act_native &&
      !cfg.weights_exl3 && residency == Dsv41Residency::Resident)
    if (const size_t bytes = Dsv41PrefillHeads::bytes(c2, cfg.decoder_first_layer(), max_tokens))
      plan.add("replicated encoder attention projections", bytes);
  {
    size_t core_dev = 0, core_pin = 0;
    const size_t targets = cfg.dspark_target_layer_ids.size();
    const int draft_width = mtp ? static_cast<int>(targets) * cfg.hidden_size : cfg.hidden_size;
    session_core_plan_bytes(max_tokens, max_requests, cfg.hidden_size, static_cast<int>(V), mtp,
                            draft_width, &core_dev, &core_pin, rows, serving_logits);
    const size_t K = static_cast<size_t>(cfg.num_experts_per_tok);
    size_t act = core_dev + 2 * M * 4 * H * 2 + 3 * M * H * 2 + M * (4 + 16) * 2 + M * (4 + 16 + 4 + 4 + 4) * 4 +
                 M * 24 * 4;
    if (mtp) {
      const size_t D = static_cast<size_t>(rows);
      if (D > M) act += (D - M) * H * 2;  // x_ also holds the draft projection
      act += M * targets * H * 2 + D * targets * H * 2 + D * (8 + 8 + 4 + 4) + 4 + D * V * 4 +
             R * static_cast<size_t>(cfg.dspark_block_size) * 4 + M * 12;
    }
    if (!cfg.engram_layer_ids.empty()) act += R * 16 + std::max(M, static_cast<size_t>(rows)) * 16;
    act += static_cast<size_t>(shape.tail_ordinals) * static_cast<size_t>(rows) * 2 * kCsa2Latent * 4;
    // The bounded prefill's tail streams and the tail/segment coefficients.
    act += (R + 1) * static_cast<size_t>(cfg.sliding_window) * 4 * H * 2 +
           (R + 1) * static_cast<size_t>(cfg.sliding_window) * 4 * 4;
    plan.add("activations (session core, the four residual streams, block io, mHC coefficients, route staging)", act,
             core_pin + static_cast<size_t>(cfg.num_hidden_layers) * M * K * 8);
  }
  {
    const MoeConfig moe_cfg = cfg.moe_config(static_cast<int>(geo.local_inter), false);
    const int slots = residency == Dsv41Residency::Resident ? cfg.num_hidden_layers : 0;
    size_t moe_pinned = 0;
    const size_t moe_dev = MoeLayer::scratch_bytes(moe_cfg, max_tokens, rows, slots, &moe_pinned);
    plan.add("moe scratch (routed slots, shared expert, graph tables)", moe_dev - storage.down, moe_pinned);
    if (s_default_prefill_act_native)
      // engine.prefill_activations native: the attention's codes of its
      // projections' inputs (or the dequantized copy of the prompt rows
      // where a matrix keeps the BF16-activation GEMM; the codes are the
      // smaller) and the expert chain's workspace, each allocated at the
      // first prompt walk.
      plan.add("prefill activation recipe (the prompt rows' FP8 codes and their dequantized copies)",
               M * H * sizeof(uint16_t) + MoeLayer::act_recipe_bytes(moe_cfg, max_tokens));
    if (mtp) {
      const MoeConfig draft_cfg = cfg.moe_config(static_cast<int>(geo.local_inter), true);
      const int draft_slots = residency == Dsv41Residency::Resident ? cfg.num_nextn_predict_layers : 0;
      size_t draft_pinned = 0;
      const size_t draft_dev = MoeLayer::scratch_bytes(draft_cfg, rows, rows, draft_slots, &draft_pinned);
      plan.add("dspark moe scratch (the draft stages' routed chain)", draft_dev, draft_pinned);
      if (!cfg.weights_exl3)
        plan.add("draft head screen (2-bit rotated head copy, scratch)", DraftHead::plan_bytes(static_cast<int>(V), cfg.hidden_size, rows));
    }
  }
  if (!cfg.engram_layer_ids.empty())
    plan.add("engram (the mmap'ed tables' staging, the hash ids, the embedded rows)",
             Dsv41EngramLayer::device_bytes(cfg, tp_world, max_tokens, max_requests) - storage.kv,
             Dsv41EngramLayer::staging_bytes(cfg, tp_world, max_tokens, max_requests));
  if (staging > 0) {
    const size_t later = plan.total_bytes() - after_weights;
    plan.add("loader staging beyond the caches that replace it (pinned host, transient)", 0,
             staging > later ? staging - later : 0);
  }
  return plan;
}

size_t Dsv41Model::session_snapshot_bytes(const Dsv41TextConfig& cfg, int, bool mtp) {
  const size_t ring = static_cast<size_t>(snapshot_slots(cfg)) *
                      latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent);
  size_t tails = 0;
  for (const int l : cfg.kv_source_layer_ids)
    if (cfg.compress_ratio(l) == 2) ++tails;
  size_t b = static_cast<size_t>(cfg.max_layer()) * ring + tails * 2 * kCsa2Latent * sizeof(float) + 16;
  // Under MTP the snapshot carries the draft window's row too ([h_t1 | h_t2
  // | h_t3]: targets x H bf16 — SessionModel::session_snapshot_bytes adds
  // draft_width * 2), which the estimate left out: the arena came out one
  // page per slot above the plan (2026-10-27).
  if (mtp) b += cfg.dspark_target_layer_ids.size() * static_cast<size_t>(cfg.hidden_size) * 2;
  return b;
}

size_t Dsv41Model::snapshot_state_bytes() const { return session_snapshot_bytes(cfg_, world_, false); }

// ---------------------------------------------------------------------------
// Views and layer objects.
// ---------------------------------------------------------------------------
Csa2LayerWeights Dsv41Model::csa2_view(const Dsv41LayerResident& r, int layer) const {
  const Dsv41AttnResident& a = r.attn;
  Csa2LayerWeights w;
  w.wq_a = a.wq_a;
  w.wkv = a.wkv;
  w.wq_b = a.wq_b;
  w.wo_a = a.wo_a;
  w.wo_b = a.wo_b;
  w.wq_a_x = a.wq_a_x;
  w.wkv_x = a.wkv_x;
  w.wq_b_x = a.wq_b_x;
  w.wo_a_x = a.wo_a_x;
  w.wo_b_x = a.wo_b_x;
  w.idx_wq_b_x = a.idx_wq_b_x;
  w.idx_wk_x = a.idx_wk_x;
  w.comp_wkv_x = a.comp_wkv_x;
  w.comp_wgate_x = a.comp_wgate_x;
  w.q_norm = a.q_norm;
  w.kv_norm = a.kv_norm;
  w.attn_sink = a.attn_sink;
  w.idx_wq_b = a.idx_wq_b;
  w.idx_wp = a.idx_wp;
  w.idx_wk = a.idx_wk;
  w.idx_k_norm = a.idx_k_norm;
  w.comp_wkv = a.comp_wkv;
  w.comp_wgate = a.comp_wgate;
  w.comp_norm = a.comp_norm;
  w.ratio = cfg_.compress_ratio(layer);
  w.inv_freq = w.ratio > 0 ? inv_freq_compressed_ : inv_freq_window_;
  w.cache_ord = cache_ordinal(layer);
  w.tail_ord = tail_ordinal(layer);
  w.kv_source = cfg_.is_kv_source(layer);
  w.index_source = cfg_.is_index_source(layer);
  w.candidate_source = layer == cfg_.candidate_source_layer_id;
  w.uses_candidates = cfg_.uses_candidates(layer);
  return w;
}

MoeWeights Dsv41Model::moe_view(const Dsv41MoeResident& m) {
  MoeWeights w;
  w.router_gate = m.router;
  w.router_bias = m.router_bias;
  if (m.exl3()) {
    w.experts_exl3 = m.experts_x.data();
    for (int i = 0; i < 3; ++i) w.shared_exl3[i] = m.shared_x[i];
    return w;
  }
  for (int i = 0; i < 3; ++i) w.shared[i] = m.shared[i];
  w.experts_fp4 = m.experts.data();
  return w;
}

Dsv41EngramLayerWeights Dsv41Model::engram_view(const Dsv41EngramResident& e) const {
  Dsv41EngramLayerWeights w;
  w.wkv = e.wkv;
  w.wkv_x = e.wkv_x;
  w.q_weight = e.q_weight;
  w.k_weight = e.k_weight;
  w.table_index = e.table_index;
  return w;
}

void Dsv41Model::build_layer_objects(const Dsv41LayerResident& r) {
  if (!csa2_) {
    csa2_ = std::make_unique<Csa2Layer>(gemm_, csa2_cfg_, max_tokens_, max_cache_tokens_, csa2_scratch_, csa2_scratch_bytes_,
                                        gemm_ws_, gemm_ws_bytes_, max_decode_rows_, kDecodeSplit,
                                        score_budget(csa2_cfg_, max_tokens_));
  }
  csa2_->rebind(csa2_view(r, r.layer), r.layer);
  // The in-layer windows read the layer's resident image; a streamed
  // layer's staging is recycled under them.
  csa2_->set_prefetcher(loader_.residency() == Dsv41Residency::Resident ? &prefetch_ : nullptr);
  csa2_->set_prefill_dense_tile(prefill_dense_tile_);
  csa2_->set_prefill_act_qdq(prefill_act_native_);
  csa2_->set_prefill_window_flash(prefill_window_flash_);
  csa2_->set_decode_window_flash(decode_window_flash_);
  if (decode_window_beside_) csa2_->set_decode_side(attn_side_, attn_fork_, attn_join_);
  else csa2_->set_decode_side(nullptr, nullptr, nullptr);
  if (cfg_.is_draft(r.layer)) {
    if (!draft_moe_) {
      const int slots = loader_.residency() == Dsv41Residency::Resident ? cfg_.num_nextn_predict_layers : 0;
      // DSpark always enters the decode path, including the first draft
      // after prefill. It never routes an entire prompt through its MoE.
      draft_moe_ = std::make_unique<MoeLayer>(moe_view(r.moe), draft_moe_cfg_, max_decode_rows_, max_decode_rows_, slots);
    } else {
      draft_moe_->rebind(moe_view(r.moe));
    }
    return;
  }
  if (!moe_) {
    const int slots = loader_.residency() == Dsv41Residency::Resident ? cfg_.num_hidden_layers : 0;
    moe_ = std::make_unique<MoeLayer>(moe_view(r.moe), moe_cfg_, max_tokens_, max_decode_rows_, slots, down_storage_);
    moe_->set_act_qdq_fp8_block(prefill_act_native_);
    moe_->set_packed_prefill_gemm(gemm_);
  } else {
    moe_->rebind(moe_view(r.moe));
  }
  moe_->set_image_routing(active_images_ ? image_mask_ : nullptr,
                          active_images_ ? globals_.vision.router_bias.at(r.layer) : nullptr);
}

int Dsv41Model::target_ordinal(int layer) const {
  for (int i = 0; i < targets_; ++i)
    if (cfg_.dspark_target_layer_ids[static_cast<size_t>(i)] == layer) return i;
  return -1;
}

const Dsv41DraftResident& Dsv41Model::draft_stage(int stage) {
  return loader_.load_layer(cfg_.num_hidden_layers + stage).draft;
}

// ---------------------------------------------------------------------------
// The session core's state hooks.
// ---------------------------------------------------------------------------
void Dsv41Model::reset_slot_state(int req) {
  pool_.reset_request(req, stream_);
  if (engram_) {
    std::vector<int32_t> pad(4, sidecar_.pad_class);
    DGPP_CUDA_OK(cudaMemcpyAsync(ctx(req), pad.data(), 16, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  }
}

SpecSegments Dsv41Model::spec_segments(int req, int snapshot_row0) const {
  SpecSegments segs;
  const auto add = [&](void* dst, const void* snapshots, size_t row_stride, size_t bytes) {
    if (segs.count >= kSpecMaxSegments)
      throw std::logic_error("spec_segments: too many state families");
    segs.seg[segs.count++] = SpecSegment{dst, snapshots, row_stride, bytes};
  };
  const size_t tail_bytes = 2 * kCsa2Latent * sizeof(float);
  for (int t = 0; t < tails_; ++t)
    add(pool_.tails(t) + static_cast<size_t>(req) * 2 * kCsa2Latent, spec_tails(t, snapshot_row0),
        tail_bytes, tail_bytes);
  if (engram_) add(ctx(req), spec_ctx_ + static_cast<size_t>(snapshot_row0) * 4, 16, 16);
  return segs;
}

namespace {
// The same logical interval can wrap at different points in the live
// and serialized rings. Copy only the prefix window when a later row
// shares the walk, including for the draft layers.
void copy_window(uint8_t* dst, int dst_slots, const uint8_t* src, int src_slots, int64_t position,
                 int window, cudaStream_t stream) {
  const size_t bytes = latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent);
  for (int64_t p = std::max<int64_t>(0, position - window); p < position;) {
    const int i = p % dst_slots, j = p % src_slots;
    const auto count = std::min<int64_t>(position - p, std::min(dst_slots - i, src_slots - j));
    DGPP_CUDA_OK(cudaMemcpyAsync(dst + i * bytes, src + j * bytes, count * bytes,
                                 cudaMemcpyDeviceToDevice, stream));
    p += count;
  }
}
}  // namespace

void Dsv41Model::save_rings(int req, uint8_t*& d, int64_t position, bool prefix) {
  const auto& shape = pool_.shape();
  const size_t rb = pool_.ring_bytes_per_request();
  const int slots = snapshot_slots(cfg_);
  const size_t stride = slots * latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent);
  const bool compact = prefix || slots != shape.ring_slots;
  if (compact) DGPP_CUDA_OK(cudaMemsetAsync(d, 0, stride * shape.layers, stream_));
  for (int l = 0; l < shape.layers; ++l) {
    const auto* ring = pool_.ring(l) + static_cast<size_t>(req) * rb;
    if (compact)
      copy_window(d, slots, ring, shape.ring_slots, position, cfg_.sliding_window, stream_);
    else
      DGPP_CUDA_OK(cudaMemcpyAsync(d, ring, rb, cudaMemcpyDeviceToDevice, stream_));
    d += stride;
  }
}

void Dsv41Model::write_state_snapshot(int req, uint8_t* d, int spec_row) {
  const bool live = spec_row < 0;
  const size_t row = live ? 0 : static_cast<size_t>(spec_row);
  save_rings(req, d, session_pos_[req] - (live ? 0 : rows_after_for_snapshot_), false);
  const size_t tail_bytes = 2 * kCsa2Latent * sizeof(float);
  for (int t = 0; t < tails_; ++t) {
    DGPP_CUDA_OK(cudaMemcpyAsync(d,
                                 live ? pool_.tails(t) + static_cast<size_t>(req) * 2 * kCsa2Latent
                                      : spec_tails(t, static_cast<int>(row)),
                                 tail_bytes, cudaMemcpyDeviceToDevice, stream_));
    d += tail_bytes;
  }
  if (engram_)
    DGPP_CUDA_OK(cudaMemcpyAsync(d, live ? ctx(req) : spec_ctx_ + row * 4, 16,
                                 cudaMemcpyDeviceToDevice, stream_));
  else
    DGPP_CUDA_OK(cudaMemsetAsync(d, 0, 16, stream_));
}

void Dsv41Model::write_prefill_snapshot(int req, const SnapshotRequest& snap, int suffix,
                                        int last_prefix_row) {
  if (!snap.dst || !snap.meta || snap.position % kBlockTokens != 0 || suffix < 1 ||
      snap.position + suffix != session_pos_[req] || last_prefix_row < 0 ||
      last_prefix_row >= max_tokens_)
    throw std::logic_error("invalid prefill snapshot boundary");
  auto* d = static_cast<uint8_t*>(snap.dst);
  save_rings(req, d, snap.position, true);
  // A block ends on a complete compressor pair. The next even position
  // starts a fresh pair. No pending row or later context belongs here.
  const size_t tail_bytes = tails_ * 2 * kCsa2Latent * sizeof(float);
  DGPP_CUDA_OK(cudaMemsetAsync(d, 0, tail_bytes + 16, stream_));
  d += tail_bytes;
  if (engram_)
    DGPP_CUDA_OK(cudaMemcpyAsync(d, spec_ctx_ + size_t(last_prefix_row) * 4, 16,
                                 cudaMemcpyDeviceToDevice, stream_));
  if (mtp_) {
    // The ordinary draft history is circular and a long suffix can
    // already have displaced this row. Take it from the retained segment.
    const auto seg = segment_of(req);
    const size_t width = size_t(targets_) * cfg_.hidden_size;
    if (seg.rows <= suffix || seg.pos0 + seg.rows != session_pos_[req])
      throw std::logic_error("prefill snapshot outside retained segment");
    const size_t row = seg.row0 + seg.rows - suffix - 1;
    DGPP_CUDA_OK(cudaMemcpyAsync(d + 16, main_hidden_ + row * width, width * 2,
                                 cudaMemcpyDeviceToDevice, stream_));
  }
}

void Dsv41Model::read_state_snapshot(int req, const uint8_t* s, int64_t position) {
  const auto& shape = pool_.shape();
  const size_t rb = pool_.ring_bytes_per_request();
  const int slots = snapshot_slots(cfg_);
  const size_t stride = slots * latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent);
  for (int l = 0; l < shape.layers; ++l) {
    auto* ring = pool_.ring(l) + static_cast<size_t>(req) * rb;
    if (slots == shape.ring_slots)
      DGPP_CUDA_OK(cudaMemcpyAsync(ring, s, rb, cudaMemcpyDeviceToDevice, stream_));
    else
      copy_window(ring, shape.ring_slots, s, slots, position, cfg_.sliding_window, stream_);
    s += stride;
  }
  const size_t tail_bytes = 2 * kCsa2Latent * sizeof(float);
  for (int t = 0; t < tails_; ++t) {
    DGPP_CUDA_OK(cudaMemcpyAsync(pool_.tails(t) + static_cast<size_t>(req) * 2 * kCsa2Latent, s,
                                 tail_bytes, cudaMemcpyDeviceToDevice, stream_));
    s += tail_bytes;
  }
  if (engram_) DGPP_CUDA_OK(cudaMemcpyAsync(ctx(req), s, 16, cudaMemcpyDeviceToDevice, stream_));
}

void Dsv41Model::graph_prepare() {
  if (loader_.residency() != Dsv41Residency::Resident)
    throw std::logic_error("session_graph_prepare: the decode graph needs a resident stack");
  // Do the exchange once, on the quiet bus before capture. The layer
  // scratch is idle and large enough for all four temporary wire images.
  const int encoder = cfg_.decoder_first_layer();
  auto* bulk = boundary_ && !prefill_head_storage_.empty() ? boundary_->prefill_shards() : nullptr;
  const bool replicate = bulk && !prefill_heads_.indices() &&
                         prefill_heads_.init(*bulk, loader_.rank(), encoder, prefill_head_storage_);
  for (int layer = 0; layer < (mtp_ ? cfg_.max_layer() : cfg_.num_hidden_layers); ++layer) {
    const Dsv41LayerResident& r = loader_.load_layer(layer);
    build_layer_objects(r);
    if (replicate && layer < encoder) prefill_heads_.gather(layer, csa2_view(r, layer), down_storage_, stream_);
    for (int rows = 1; rows <= max_decode_rows_; ++rows)
      if (!csa2_->prepare(rows)) throw std::runtime_error("session_graph_prepare: CSA2 GEMM plans unavailable");
    if (cfg_.is_draft(layer)) draft_moe_->prepare_graph_table(cfg_.draft_stage(layer), stream_);
    else moe_->prepare_graph_table(layer, stream_);
  }
  // The disk image is complete before graph preparation. Only the
  // private device allocations change, once, on the model stream.
  if (prefill_act_native_ && loader_.world() == 4) {
    if (moe_) moe_->set_tiled_mxfp4(true, stream_, expert_scale_cache_);
    if (draft_moe_) draft_moe_->set_tiled_mxfp4(true, stream_);
  }
}

// ---------------------------------------------------------------------------
// The DSpark draft (plan D8).
// ---------------------------------------------------------------------------
void Dsv41Model::mtp_run_rows(int req, const int64_t* tokens, int64_t first_pos, int T, bool decode_row, bool capture,
                              int head_rows, int batch_requests) {
  if (head_rows > logits_capacity_rows_)
    throw std::invalid_argument("draft head exceeds logits capacity");
  if (!mtp_) throw std::logic_error("mtp_run_rows: MTP is not enabled");
  if (T <= 0 || T > max_tokens_) throw std::invalid_argument("mtp_run_rows: rows");
  if (!decode_row && head_rows == 0) {
    // The prefill's draft rows: the rows the last walk carried target
    // hidden for — the chunk in exact mode, the replay segment in bounded
    // mode (its tail rows included: the draft rings hold the last window
    // positions) — up to the caller's end (the prompt's last row drafts
    // nothing; the session names its chunk's rows, which start before the
    // segment or, after a tail, inside it). A skipped bounded chunk has no
    // rows.
    const auto [seg_pos0, seg_rows, row0] = segment_of(req);
    const int64_t hi = std::min<int64_t>(first_pos + T, seg_pos0 + seg_rows);
    if (hi <= seg_pos0) return;
    first_pos = seg_pos0;
    T = static_cast<int>(hi - seg_pos0);
  }
  if (head_rows < 0 || head_rows > T) throw std::invalid_argument("mtp_run_rows: head_rows");
  const int groups = batch_requests > 0 ? batch_requests : 1;
  if (T % groups != 0 || (head_rows > 0 && head_rows % groups != 0))
    throw std::invalid_argument("mtp_run_rows: rows must divide into the batch's groups");
  // A chain row: every call after the step's first draft until the next
  // walk (the capture sequence is host-ordered; the eager path names the
  // row by its position past the session's).
  const bool chain = decode_row && head_rows > 0 && draft_row_ > 0 &&
                     (capture ? T == groups : first_pos >= session_pos_[static_cast<size_t>(req)]);
  if (chain) {
    draft_chain_row(req, tokens, capture, head_rows, batch_requests);
    return;
  }
  const int64_t* d_pos = d_step_pos_;
  const int32_t* d_req = d_req_ids_;
  if (!decode_row) {
    std::vector<int64_t> pos(static_cast<size_t>(T));
    std::vector<int32_t> ids(static_cast<size_t>(T), req);
    for (int i = 0; i < T; ++i) pos[static_cast<size_t>(i)] = first_pos + i;
    DGPP_CUDA_OK(cudaMemcpyAsync(d_draft_pos_, pos.data(), static_cast<size_t>(T) * 8, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaMemcpyAsync(d_draft_req_, ids.data(), static_cast<size_t>(T) * 4, cudaMemcpyHostToDevice, stream_));
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    d_pos = d_draft_pos_;
    d_req = d_draft_req_;
  }
  draft_first(req, tokens, d_pos, d_req, T, decode_row, capture, head_rows, batch_requests,
               decode_row ? 0 : segment_of(req).row0);
}

int Dsv41Model::scalar_draft_width(int verify_rows) const {
  if (cfg_.dspark_block_size != 7) return cfg_.dspark_block_size;
  // Include the pending token and leave one more position for growth.
  // Consecutive successful steps can widen the window back to the full block.
  return std::min(verify_rows + 1, cfg_.dspark_block_size);
}

int Dsv41Model::batch_draft_width(int depth, int requests, int total) const {
  // One width per graph. As in scalar replay, leave room to grow after
  // a short pass. Round up so a partly filled row can still be proposed.
  if (depth != 7 || world_ != 4 || requests < 4) return depth;
  return scalar_draft_width((total + requests - 1) / requests);
}

void Dsv41Model::draft_first(int req, const int64_t* tokens, const int64_t* d_pos, const int32_t* d_req, int T,
                             bool decode_row, bool capture, int head_rows, int batch_requests, int source_row) {
  const int H = cfg_.hidden_size;
  const int W = targets_ * H;
  const int width = std::exchange(next_draft_width_, 0);
  if (width && (!decode_row || !capture || width < 1 || width > cfg_.dspark_block_size))
    throw std::logic_error("DSpark: invalid capture width");
  const int block = width ? width : cfg_.dspark_block_size;
  const int stages = cfg_.num_nextn_predict_layers;
  const float eps = cfg_.rms_norm_eps;
  // The target walk has finished with x_. Append the normalized
  // projection to every draft window on stream_ before the first
  // draft layer can overwrite x_ with its own normalized input.
  uint16_t* const main_x = x_;
  // ---- the accepted rows' main hidden -> main_x --------------------------------
  // Decode rows gather from the slots' windows by position (a padding row,
  // pos -1, gathers zeros and appends nothing); prefill rows read the
  // last walk's rows in place (row 0 at seg_pos0_; mtp_run_rows clamped
  // them to the walk's segment). (A streamed stack holds
  // one layer at a time: every stage's tensors are used right after its
  // load.)
  const uint16_t* src = main_hidden_ + static_cast<size_t>(source_row) * W;
  if (decode_row) {
    gather_draft_hidden(d_req, d_pos, main_gather_, T);
    src = main_gather_;
  }
  {
    const Dsv41DraftResident& d0 = draft_stage(0);
    if ((!d0.main_proj.payload && !d0.main_proj_x.tiles) || !d0.main_norm)
      throw std::runtime_error("mtp_run_rows: the DSpark main projection is unbound");
    const auto columns = capture && decode_row ? decode_columns(T) : Dsv41DecodeColumns{};
    if (columns.reducer && !d0.main_proj_x.tiles) {
      // The first draft layer consumes the normalized projection of all
      // target taps. Reuse its idle output buffer for four contiguous runs.
      const int width = H / 4;
      const size_t offset = static_cast<size_t>(columns.rank) * width * W;
      launch_scale_gemm_grid_bf16(src, W, d0.main_proj.payload + offset, d0.main_proj.scales + offset / 1024,
                                  y_ + columns.rank * T * width, T, width, W, stream_, 0, 5, 5, dense_mma_, nullptr, 0);
      columns.gather(y_, T * width);
      csa2_norm_draft_columns(y_, d0.main_norm, main_x, T, eps, stream_);
    } else {
      if (d0.main_proj_x.tiles)
        launch_exl3_gemm_bf16(src, static_cast<size_t>(W), d0.main_proj_x, main_x, T, H, W, 0, stream_, exl3_ws_,
                              exl3_ws_bytes_);
      else
        launch_scale_gemm_grid_bf16(src, static_cast<size_t>(W), d0.main_proj.payload, d0.main_proj.scales, main_x, T, H, W,
                                    stream_, 0, 5, 5, dense_mma_, nullptr, 0, /*prefill_tile=*/!decode_row && prefill_dense_tile_);
      csa2_rmsnorm_bf16(main_x, H, d0.main_norm, main_x, H, T, H, eps, stream_);
    }
  }
  // ---- the draft rings: each stage's window latent of the real rows ------------
  // A prefill chunk appends its last min(T, ring) rows (one ring slot per
  // row; the older rows are past every window).
  const int n = decode_row ? T : std::min(T, csa2_cfg_.ring_slots);
  for (int s = 0; s < stages; ++s) {
    const Dsv41LayerResident& r = loader_.load_layer(cfg_.num_hidden_layers + s);
    build_layer_objects(r);
    csa2_->append_window_rows(main_x + static_cast<size_t>(T - n) * H, pool_, d_req + (T - n), d_pos + (T - n), n,
                              stream_);
  }
  if (head_rows == 0) return;  // the prefill fills the rings; no block
  // ---- the block: [next, noise x (block - 1)] at the next block positions ---------
  const int rpg = T / (batch_requests > 0 ? batch_requests : 1);
  const int groups = T / rpg;
  const int rows = groups * block;
  if (rows > max_decode_rows_) throw std::invalid_argument("mtp_run_rows: the draft blocks exceed the decode batch");
  dsv41_dspark_block_rows(d_pos, tokens, d_req, groups, rpg, block, cfg_.dspark_noise_token_id, blk_pos_, blk_tok_,
                          blk_req_, blk_spans_, stream_);
  // Start the next step's first Engram reads while the draft runs.
  // The normal gather still resolves every row against the live batch,
  // including when a request retires or a slot changes hands.
  cudaEvent_t requested = nullptr;
  if (capture && decode_row && rows <= max_tokens_ && prefetch_pending())
    requested = engram_->prefetch_next(blk_tok_, groups, block, blk_req_, d_ctx_, stream_);
  cur_ = streams_a_;
  nxt_ = streams_b_;
  pre_cur_ = one_hot_;
  pre_nxt_ = pre_a_;
  // DGPP_DSV41_CAPTURE_DRAFT=1: the eager block walk keeps its sites (the
  // parity localizer in dsv41_forward_test).
  if (!capture && std::getenv("DGPP_DSV41_CAPTURE_DRAFT")) {
    debug_capture_ = true;
    debug_sites_.clear();
  }
  gather_embedding(blk_tok_, rows, capture);
  if (prefetching(true)) prefetch_attention_side(cfg_.num_hidden_layers, rows);
  WalkRows wr;
  wr.tokens = blk_tok_;
  wr.req_ids = blk_req_;
  wr.pos = blk_pos_;
  wr.spans = blk_spans_;
  wr.num_requests = groups;
  wr.req = req;
  wr.decode = true;
  wr.capture = capture;
  for (int s = 0; s < stages; ++s) {
    const Dsv41LayerResident& r = loader_.load_layer(cfg_.num_hidden_layers + s);
    wr.moe_table_slot = capture ? s : -1;
    if (!csa2_->prepare(rows)) throw std::runtime_error("mtp_run_rows: CSA2 GEMM plans unavailable");
    enqueue_layer(r, cfg_.num_hidden_layers + s, rows, wr);
  }
  if (requested) DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, requested, 0));
  debug_capture_ = false;
  // ---- the head over the block: hc_pre with the last stage's pre, the draft's
  // norm, the shared lm head -> base_logits_ [rows, vocab slice] --------------
  const Dsv41DraftResident& dl = draft_stage(stages - 1);
  if (!dl.norm || !dl.markov_embed || !dl.markov_head || !dl.confidence)
    throw std::runtime_error("mtp_run_rows: the DSpark head tensors are unbound");
  launch_mhc_collapse_normed(cur_, pre_cur_, nullptr, eps, collapsed_, nullptr, mhc_cfg_, rows, stream_);
  csa2_rmsnorm_bf16(collapsed_, H, dl.norm, h_, H, rows, H, eps, stream_);
  if (!(decode_row && draft_head_.logits(draft_head_matrix(), h_, static_cast<size_t>(H), rows, base_logits_,
                                         static_cast<size_t>(lm_vocab_count_), stream_)))
    head_logits(h_, rows, base_logits_, stream_);
  // ---- block row 0, biased by the Markov head of `next`, into the head rows ----
  draft_head_row(dl, req, batch_requests, blk_tok_, block, 0, head_rows / groups);
  draft_block_stride_ = block;
  draft_row_ = 1;
  prefetch_.join(stream_);
  if (decode_row && (!capture || decode_tail_mirrors_) && head_rows <= max_decode_rows_)
    DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits_, static_cast<size_t>(head_rows) * lm_vocab_count_ * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
}

void Dsv41Model::draft_head_row(const Dsv41DraftResident& dl, int req, int batch_requests, const int64_t* tokens,
                               int block, int row, int rows_out) {
  const int H = cfg_.hidden_size;
  const int groups = batch_requests > 0 ? batch_requests : 1;
  const int token_stride = row == 0 ? block : 1;
  const int capacity = cfg_.dspark_block_size;
  float* const conf = conf_ + static_cast<size_t>(batch_requests > 0 ? 0 : req) * capacity + row;
  // The mHC update has joined at the end of the draft walk. Its side stream
  // can evaluate confidence while the main stream biases the vocabulary.
  // Both read the current token, which the next pick may overwrite.
  DGPP_CUDA_OK(cudaEventRecord(mhc_fork_, stream_));
  DGPP_CUDA_OK(cudaStreamWaitEvent(mhc_side_, mhc_fork_, 0));
  dsv41_dspark_confidence(collapsed_, static_cast<int64_t>(block) * H, row, H, dl.markov_embed, cfg_.dspark_markov_rank,
                          tokens, token_stride, dl.confidence, groups, conf, capacity, mhc_side_);
  DGPP_CUDA_OK(cudaEventRecord(mhc_join_, mhc_side_));
  dsv41_dspark_markov_bias(base_logits_, static_cast<int64_t>(block) * lm_vocab_count_, row, dl.markov_embed, dl.markov_head,
                           cfg_.dspark_markov_rank, lm_vocab_begin_, lm_vocab_count_, tokens, token_stride, groups, logits_,
                           static_cast<int64_t>(rows_out) * lm_vocab_count_, rows_out, stream_);
  DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, mhc_join_, 0));
}

void Dsv41Model::draft_chain_row(int req, const int64_t* tokens, bool capture, int head_rows, int batch_requests) {
  const int block = draft_block_stride_;
  const int groups = batch_requests > 0 ? batch_requests : 1;
  if (draft_row_ >= block) throw std::logic_error("mtp_run_rows: more chain rows than the block holds");
  if (head_rows != groups) throw std::invalid_argument("mtp_run_rows: a chain call heads one row per request");
  const Dsv41DraftResident& dl = draft_stage(cfg_.num_nextn_predict_layers - 1);
  draft_head_row(dl, req, batch_requests, tokens, block, draft_row_++, 1);
  if (!capture || decode_tail_mirrors_)
    DGPP_CUDA_OK(cudaMemcpyAsync(h_tail_logits_, logits_, static_cast<size_t>(head_rows) * lm_vocab_count_ * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_));
}

// ---------------------------------------------------------------------------
// The decode walk's boundary prefetch windows (bit-identical on or off).
// ---------------------------------------------------------------------------
void Dsv41Model::prefetch_fp8(const QuantMatrix& m) {
  if (m.payload) prefetch_.add(m.payload, static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols));
  if (m.scales) prefetch_.add(m.scales, m.scale_bytes());
}
void Dsv41Model::prefetch_exl3(const Exl3Matrix& m) {
  if (m.tiles) prefetch_.add(m.tiles, m.tiles_bytes());
}

// A bf16 weight into the open window through the GEMM's resident view —
// the bytes a launch streams: the weight itself (this family packs no
// companions), a packed companion where one is registered.
void Dsv41Model::prefetch_bf16(const uint16_t* w, size_t bytes, int rows) {
  if (!w) return;
  const void* view = nullptr;
  size_t view_bytes = 0;
  gemm_.resident_view(w, bytes, rows, &view, &view_bytes);
  prefetch_.add_view(w, view, view_bytes);  // a companion is its own allocation
}

// An mHC site's coefficient matrix (bf16 [24, 4H]) and the sublayer's norm.
void Dsv41Model::prefetch_mhc(const uint16_t* fn, const uint16_t* norm, int rows) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_bf16(fn, static_cast<size_t>(cfg_.hc_coeff_rows()) * 4 * H * 2, rows);
  prefetch_bf16(norm, H * 2, rows);
}

Dsv41DecodeColumns Dsv41Model::decode_columns(int rows) const {
  // Only the short Flash decode graphs have been budgeted for an extra
  // gather at each input projection. Eager and bulk reducers stay local.
  if (rows > Dsv41DecodeColumns::kMaxRows || world_ != 4 || cfg_.hidden_size != 5120 ||
      cfg_.q_lora_rank != 1280 || cfg_.num_hidden_layers != 40 ||
      !dense_mma_ || cfg_.weights_exl3 || !boundary_ || !boundary_->can_gather_quarters())
    return {};
  return {boundary_, loader_.rank()};
}

// A layer's attention side in consumption order — its mHC coefficients,
// the norm, wq_a, the q norm, wkv and wq_b — clamped to the open window.
// The compressor and indexer projections behind wq_b are past the budget.
void Dsv41Model::prefetch_attention_weights(const Dsv41LayerResident& r, int rows) {
  prefetch_mhc(r.mhc.attn_fn, r.attn_norm, rows);
  if (r.attn.exl3()) {
    prefetch_exl3(r.attn.wq_a_x);
    prefetch_bf16(r.attn.q_norm, static_cast<size_t>(cfg_.q_lora_rank) * 2, rows);
    prefetch_exl3(r.attn.wkv_x);
    prefetch_exl3(r.attn.wq_b_x);
    return;
  }
  const auto columns = decode_columns(rows);
  const auto input = [&](const QuantMatrix& m) {
    if (!columns.reducer || !m.payload) return prefetch_fp8(m);
    const size_t bytes = static_cast<size_t>(m.rows) * m.cols / 4;
    const size_t offset = columns.rank * bytes;
    prefetch_.add(m.payload + offset, bytes);
    if (m.scales) prefetch_.add(m.scales + offset / 1024, m.scale_bytes() / 4);
  };
  input(r.attn.wq_a);
  prefetch_bf16(r.attn.q_norm, static_cast<size_t>(cfg_.q_lora_rank) * 2, rows);
  input(r.attn.wkv);
  // wq_b, not wo_a, takes the window's last 10 MB (measured 2026-10-20 with
  // the per-layer instrument): with wo_a here instead, wq_b read cold at 144
  // GB/s (+33 us a layer) and wo_a's lines did not survive the q/kv
  // projections' streaming to the output projections (182 GB/s, -8 us);
  // wo_b takes its own window behind the projections (csa2_layer.cu).
  prefetch_fp8(r.attn.wq_b);
}

// Before the attention fold: this layer's MoE site — the mHC coefficients,
// the norm, the router and the shared expert's slices. The routed experts
// are known only behind the router.
void Dsv41Model::prefetch_ffn_side(const Dsv41LayerResident& r, int rows) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());  // the budget: engine.l2_prefetch_window_mib
  prefetch_mhc(r.mhc.ffn_fn, r.ffn_norm, rows);
  prefetch_bf16(r.moe.router, static_cast<size_t>(r.moe.n_experts) * H * 2, rows);
  if (r.moe.router_bias) prefetch_.add(r.moe.router_bias, static_cast<size_t>(r.moe.n_experts) * 4);
  if (r.moe.exl3()) {
    for (const Exl3Matrix& m : r.moe.shared_x) prefetch_exl3(m);
    return;
  }
  for (const QuantMatrix& m : r.moe.shared) prefetch_fp8(m);
}

// Before the MoE fold (and at a walk's start for its first layer): the
// next layer's attention side — or, on an Engram layer, the Engram
// projection that runs first (that layer's own fold then carries its
// attention side).
void Dsv41Model::prefetch_attention_side(int layer, int rows) {
  const Dsv41LayerResident& r = loader_.load_layer(layer);
  prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());  // the budget: engine.l2_prefetch_window_mib
  if (r.engram.present) {
    if (r.engram.wkv_x.tiles) prefetch_exl3(r.engram.wkv_x);
    else prefetch_fp8(r.engram.wkv);
    return;
  }
  prefetch_attention_weights(r, rows);
}

// The head behind the last layer: the norm and the lm head's first rows
// (the draft's head screen, when it is on, reads its own copy instead).
void Dsv41Model::prefetch_head(const uint16_t* norm, bool draft, int rows) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());  // the budget: engine.l2_prefetch_window_mib
  prefetch_bf16(norm, H * 2, rows);
  if (draft && draft_head_.enabled()) return;
  if (globals_.lm_head_x.tiles) {
    prefetch_exl3(globals_.lm_head_x);
    return;
  }
  prefetch_bf16(globals_.lm_head, static_cast<size_t>(lm_vocab_count_) * H * 2, rows);
}

// ---------------------------------------------------------------------------
// The walk.
// ---------------------------------------------------------------------------
uint16_t* Dsv41Model::stage(uint16_t* fallback, int T, int width, bool capture) {
  if (!boundary_) return fallback;
  uint16_t* s = boundary_->stage(T, width);
  if (s == nullptr && capture) throw std::runtime_error("run_rows: a capture fold does not fit the recorder's staged buffer");
  return s ? s : fallback;
}

void Dsv41Model::fold(uint16_t* buf, int T, int width, bool capture) {
  if (!boundary_) return;
  // The host-driven reducer folds after the producing kernels have
  // quiesced; the stream-ordered one (plan D9) launches the fold on this
  // stream behind them and needs no drain.
  if (!capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  boundary_->reduce(buf, T, width);
}

// The embedding on all four streams: the whole table's gather straight
// into the streams, or — vocab-sharded — this rank's rows, one fold, and
// the rows broadcast to the streams.
void Dsv41Model::gather_embedding(const int64_t* tokens, int T, bool capture) {
  const int H = cfg_.hidden_size;
  if (!embed_sharded_) {
    glm_embed_bcast_streams(globals_.embed, tokens, cur_, T, H, stream_);
    return;
  }
  uint16_t* e = stage(x_, T, H, capture);
  embed_gather_sliced_bf16(globals_.embed, tokens, e, T, H, globals_.embed_vocab_begin, globals_.embed_vocab_count, stream_);
  fold(e, T, H, capture);
  for (int s = 0; s < 4; ++s)
    DGPP_CUDA_OK(cudaMemcpy2DAsync(cur_ + static_cast<size_t>(s) * H, static_cast<size_t>(4) * H * 2, e,
                                   static_cast<size_t>(H) * 2, static_cast<size_t>(H) * 2, static_cast<size_t>(T),
                                   cudaMemcpyDefault, stream_));
}

// One mHC site: the coefficients of this site (pre_nxt_, post, comb) from
// the streams, the collapse with the coefficients in use (pre_cur_), the
// sublayer's one-rounding norm into x_.
void Dsv41Model::mhc_site(const uint16_t* streams, const GlmMhcWeights& w, const uint16_t* ln, int T, bool decode,
                          int decode_prefix) {
  mhc_site_rows(streams, w, ln, 0, T, decode ? T : decode_prefix);
  swap_pre();
}

void Dsv41Model::stream_update(const uint16_t* sublayer_out, int T) {
  join_comb();
  launch_mhc_stream_update_f32(post_f32_, comb_f32_, sublayer_out, cur_, nxt_, mhc_cfg_, T, stream_);
  std::swap(cur_, nxt_);
}

void Dsv41Model::update_decode_site(const uint16_t* sublayer, const GlmMhcWeights& w, const uint16_t* ln, int T) {
  if (!decode_mhc_fused_ || cfg_.hidden_size != 5120 || T > 16) {
    stream_update(sublayer, T);
    mhc_site(cur_, w, ln, T, true);
    return;
  }
  join_comb();
  const MhcDecodeUpdate update{post_f32_, comb_f32_, sublayer, nxt_};
  MhcSinglePass sp{pre_cur_, pre_nxt_, post_f32_};
  sp.decode_update = &update;
  mhc_site_fused(cur_, w, ln, 0, T, sp);
  std::swap(cur_, nxt_);
  swap_pre();
}

// The fused decode site (model.hpp). DeepSeek-V4's decode form, 2026-10-19:
// the site's three launches (dots, finish, norm) become one plus a comb off
// the critical path — at C1 the two sites per layer were 52 us of a 921 us
// layer for their launches alone.
void Dsv41Model::mhc_site_fused(const uint16_t* streams, const GlmMhcWeights& w, const uint16_t* ln, size_t r,
                                int count, MhcSinglePass sp) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  sp.comb_f32 = nullptr;  // the deferred comb exports it
  sp.one_round_norm = true;
  // The fused decode finish writes x_ directly. Its unused collapse
  // buffer can hold the projection partials, including on mixed batches.
  if (H == 5120) sp.decode_partials = reinterpret_cast<float*>(collapsed_ + r * H);
  float* logits = mhc_logits_ + r * mhc_cfg_.coeff_rows();
  const bool deferred = launch_mhc_compute_normed(streams + r * 4 * H, w, mhc_cfg_, nullptr, post_bf16_ + r * 4,
                                                  comb_bf16_ + r * 16, logits, ln, x_ + r * H, cfg_.rms_norm_eps,
                                                  count, stream_, mhc_counters_ + r, true, &sp, true);
  if (!deferred) throw std::logic_error("mhc_site: the fused decode form must defer its comb");
  DGPP_CUDA_OK(cudaEventRecord(mhc_fork_, stream_));
  DGPP_CUDA_OK(cudaStreamWaitEvent(mhc_side_, mhc_fork_, 0));
  launch_mhc_comb(logits, w, mhc_cfg_, comb_bf16_ + r * 16, count, mhc_side_, comb_f32_ + r * 16);
  DGPP_CUDA_OK(cudaEventRecord(mhc_join_, mhc_side_));
  comb_pending_ = true;
}

void Dsv41Model::join_comb() {
  if (!comb_pending_) return;
  DGPP_CUDA_OK(cudaStreamWaitEvent(stream_, mhc_join_, 0));
  comb_pending_ = false;
}

// ---- the prefill's fold overlap (model.hpp) -------------------------------------
void Dsv41Model::set_prefill_fold_overlap(bool on, int min_rows, bool without_reducer) {
  if (min_rows < 2 * kBlockTokens)
    throw std::invalid_argument("set_prefill_fold_overlap: min_rows under two blocks");
  fold_overlap_ = on;
  fold_overlap_min_rows_ = min_rows;
  fold_overlap_without_reducer_ = without_reducer;
}

// mhc_site over the rows [r0, r0 + rows) alone: the coefficients of every
// row read pre_cur_ and write pre_nxt_ at the row; the caller swaps the
// pair once both blocks of a site ran (swap_pre).
void Dsv41Model::mhc_site_rows(const uint16_t* streams, const GlmMhcWeights& w, const uint16_t* ln, int r0, int rows,
                               int decode_prefix) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const auto compute = [&](int first, int count, bool decoder) {
    if (!count) return;
    const size_t r = static_cast<size_t>(first);
    MhcSinglePass sp;
    sp.pre_in = pre_cur_ + r * 4;
    sp.pre_out = pre_nxt_ + r * 4;
    sp.post_f32 = post_f32_ + r * 4;
    sp.comb_f32 = comb_f32_ + r * 16;
    if (decoder && decode_mhc_fused_) {
      mhc_site_fused(streams, w, ln, r, count, sp);
      return;
    }
    const bool projected = !decoder && prefill_act_native_ &&
        launch_mhc_prefill_update_site(streams + r * 4 * H, nullptr, nullptr, w, mhc_cfg_, collapsed_ + r * H,
                                       post_bf16_ + r * 4, comb_bf16_ + r * 16,
                                       mhc_logits_ + r * mhc_cfg_.coeff_rows(), sp, count, stream_);
    if (!projected)
      (void)launch_mhc_compute_normed(streams + r * 4 * H, w, mhc_cfg_, collapsed_ + r * H,
                                      post_bf16_ + r * 4, comb_bf16_ + r * 16,
                                      mhc_logits_ + r * mhc_cfg_.coeff_rows(), nullptr, nullptr,
                                      cfg_.rms_norm_eps, count, stream_, nullptr, false, &sp, false);
    csa2_rmsnorm_bf16(collapsed_ + r * H, cfg_.hidden_size, ln, x_ + r * H, cfg_.hidden_size, count,
                      cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
  };
  const int dec = std::clamp(decode_prefix - r0, 0, rows);
  compute(r0, dec, true);
  compute(r0 + dec, rows - dec, false);
}

void Dsv41Model::swap_pre() {
  pre_cur_ = pre_nxt_;
  pre_nxt_ = pre_cur_ == pre_a_ ? pre_b_ : pre_a_;
}

// The reduced output and the next site's weights are both available
// here. Decoder rows at the start of a mixed batch keep the same arithmetic
// as isolated decode. The caller swaps streams and pre after both blocks.
void Dsv41Model::update_site_rows(const uint16_t* sublayer_out, const GlmMhcWeights& w, const uint16_t* ln,
                                   int first, int rows, int decode_prefix) {
  const int H = cfg_.hidden_size;
  const int dec = std::clamp(decode_prefix - first, 0, rows);
  const int count = rows - dec;
  const size_t r = static_cast<size_t>(first + dec);
  if (prefill_act_native_ && count > 0) {
    join_comb();
    MhcSinglePass sp{pre_cur_ + r * 4, pre_nxt_ + r * 4, post_f32_ + r * 4, comb_f32_ + r * 16};
    if (launch_mhc_prefill_update_site(cur_ + r * 4 * H, sublayer_out + r * H, nxt_ + r * 4 * H,
                                       w, mhc_cfg_, collapsed_ + r * H, post_bf16_ + r * 4, comb_bf16_ + r * 16,
                                       mhc_logits_ + r * mhc_cfg_.coeff_rows(), sp, count, stream_)) {
      csa2_rmsnorm_bf16(collapsed_ + r * H, H, ln, x_ + r * H, H, count, H, cfg_.rms_norm_eps, stream_);
      rows = dec;
    }
  }
  if (rows > 0) {
    update_rows(sublayer_out, first, rows);
    mhc_site_rows(nxt_, w, ln, first, rows, decode_prefix);
  }
}

void Dsv41Model::update_rows(const uint16_t* sublayer_out, int r0, int rows) {
  join_comb();
  const size_t H = static_cast<size_t>(cfg_.hidden_size), R = static_cast<size_t>(r0);
  launch_mhc_stream_update_f32(post_f32_ + R * 4, comb_f32_ + R * 16, sublayer_out + R * H, cur_ + R * 4 * H,
                               nxt_ + R * 4 * H, mhc_cfg_, rows, stream_);
}

// A fold of rows [r0, r0 + n) of `buf` behind `ready`, the rows' producers'
// event — the caller has enqueued the other block's work behind them, so
// the GPU keeps it while the host waits for the event and submits the
// fold (2026-10-18: the drain this replaces left the GPU idle at every
// fold until the host enqueued the next kernels, 0.7 s of a 32K prefill).
// True: begun on the bus (end_fold waits). False: folded in place.
bool Dsv41Model::begin_fold_after(uint16_t* buf, int r0, int n, cudaEvent_t ready, int width) {
  if (!boundary_) return false;
  if (width <= 0) width = cfg_.hidden_size;
  uint16_t* at = buf + static_cast<size_t>(r0) * static_cast<size_t>(width);
  if (boundary_->begin_async_after(at, n, width, ready)) {
    ++overlap_async_folds_;
    return true;
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));  // a reducer without the event form: the old drain
  if (boundary_->begin_async(at, n, width)) {
    ++overlap_async_folds_;
    return true;
  }
  boundary_->reduce(at, n, width);
  return false;
}

// A consumer needs the updated streams before the next attention site.
// Update A first so that B's deferred fold can overlap that work.
void Dsv41Model::begin_pending_fold() {
  if (!ffn_b_pending_ || ffn_b_begun_) return;
  update_rows(y_, 0, overlap_ta_);
  ffn_b_begun_ = begin_fold_after(y_, overlap_ta_, overlap_rows_ - overlap_ta_, ov_ev_[3]);
  if (!ffn_b_begun_) {  // folded in place: landed now
    update_rows(y_, overlap_ta_, overlap_rows_ - overlap_ta_);
    std::swap(cur_, nxt_);
    ffn_b_pending_ = false;
  }
}

// After the last Engram table's embed of a walk: the next chunk's rows
// staged ahead (run_rows named them), behind the conversion that read the
// channel — a chunk is never gathered over rows another still reads.
void Dsv41Model::prestage_after_embed(int table_index) {
  if (!engram_ || table_index + 1 != static_cast<int>(cfg_.engram_layer_ids.size())) return;
  const PrestageDue d = prestage_due_;
  prestage_due_ = {};
  if (!d.group.empty()) engram_->prestage(d.group, stream_);
  else if (d.ids) engram_->prestage(d.ids, d.rows, d.pos0, d.req, d.prefix, d.n_prefix, stream_);
}

// Block B's outstanding MoE fold lands: its stream update, the swap.
void Dsv41Model::flush_overlap() {
  if (!ffn_b_pending_) return;
  begin_pending_fold();
  if (!ffn_b_pending_) return;
  if (boundary_) boundary_->end_async();
  update_rows(y_, overlap_ta_, overlap_rows_ - overlap_ta_);
  std::swap(cur_, nxt_);
  ffn_b_pending_ = false;
  ffn_b_begun_ = false;
}

int Dsv41Model::overlap_boundary(int T, const WalkRows& rows) const {
  int best = 0;
  const auto consider = [&](int c) {
    if (c < kBlockTokens || T - c < kBlockTokens) return;
    if (best == 0 || std::abs(c - T / 2) < std::abs(best - T / 2)) best = c;
  };
  if (rows.num_spans == 0) {
    if (rows.publish && rows.pos0 % kBlockTokens == 0) consider((T / 2 / kBlockTokens) * kBlockTokens);
    return best;
  }
  int row0 = 0;
  for (int s = 0; s < rows.num_spans; ++s) {
    const int len = rows.span_lens[s];
    if (s >= rows.decode_spans) {  // the decode prefix stays whole at block A's start
      consider(row0);
      if (rows.publish && rows.span_pos0[s] % kBlockTokens == 0)
        for (int off = kBlockTokens; off < len; off += kBlockTokens) consider(row0 + off);
    }
    row0 += len;
  }
  return best;
}

void Dsv41Model::enqueue_attention_rows(const WalkRows& rows, int r0, int n, int decode_prefix, int tail,
                                        size_t packet_words, const Csa2PrefillBlock* owned) {
  const int H = cfg_.hidden_size;
  const auto* input = x_ + static_cast<size_t>(r0) * H;
  const size_t stride = packet_words ? packet_words : H;
  if (rows.num_spans == 0) {
    if (!csa2_->prepare(n)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
    csa2_->enqueue_prefill(input, pool_, rows.req, rows.pos0 + r0, n, y_ + static_cast<size_t>(r0) * H,
                           stream_, rows.window_floor, rows.publish, r0, packet_words, owned);
    return;
  }
  int span0 = 0;
  if (rows.decode_spans) {
    // The decode prefix, whole, at block A's start (overlap_boundary keeps it there).
    if (r0 == 0) {
      if (!csa2_->prepare(decode_prefix)) throw std::runtime_error("mixed CSA2 plans unavailable");
      csa2_->enqueue_decode(x_, pool_, rows.req_ids, rows.pos, rows.spans, rows.decode_spans, decode_prefix, y_,
                            stream_, (rows.snapshots && tail >= 0) ? spec_tails(tail, 0) : nullptr);
    }
    span0 = decode_prefix;
  }
  for (int s = rows.decode_spans; s < rows.num_spans; ++s) {
    const int len = rows.span_lens[s];
    const int lo = std::max(span0, r0), hi = std::min(span0 + len, r0 + n);
    if (hi > lo) {
      if (!csa2_->prepare(hi - lo)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
      const int64_t floor = rows.span_floor ? rows.span_floor[s] : rows.window_floor;
      csa2_->enqueue_prefill(input + static_cast<size_t>(lo - r0) * stride, pool_, rows.span_reqs[s],
                             rows.span_pos0[s] + (lo - span0), hi - lo, y_ + static_cast<size_t>(lo) * H, stream_,
                             floor, rows.publish, lo, packet_words, owned);
    }
    span0 += len;
  }
}

void Dsv41Model::enqueue_layer_sharded(const Dsv41LayerResident& r, int layer, int T, const WalkRows& rows,
                                       const Dsv41PrefillShards& plan, bool flush) {
  build_layer_objects(r);
  const int H = cfg_.hidden_size;
  for (cudaEvent_t& e : ov_ev_)
    if (e == nullptr) DGPP_CUDA_OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));

  // Submit the second block's work before waiting for the first. The
  // synchronous bulk reducer has no stream of its own and only touches
  // the block whose production event we have waited for.
  const auto record = [&](int event) { DGPP_CUDA_OK(cudaEventRecord(ov_ev_[event], stream_)); };
  const auto wait = [&](int event) {
    boundary_->settle();
    DGPP_CUDA_OK(cudaEventSynchronize(ov_ev_[event]));
  };
  const auto scatter = [&](int block) {
    const auto& b = plan.blocks[block];
    wait(2 + block);
    if (!plan.bulk->reduce_scatter(y_ + static_cast<size_t>(b.first) * H, b.count, H))
      throw std::logic_error("prefill: planned reduce-scatter unavailable");
  };
  const auto gather = [&](int block, uint16_t* input, size_t width) {
    const int n = plan.blocks[block].count;
    wait(block);
    const bool ok = width ? plan.bulk->all_gather_packed(input, n, H, width) : plan.bulk->all_gather(input, n, H);
    if (!ok) throw std::logic_error("prefill: planned all-gather unavailable");
  };
  const auto site = [&](int block, const GlmMhcWeights& w, const uint16_t* ln, bool update) {
    for (auto [first, count] : plan.blocks[block].owned) {
      if (update)
        update_site_rows(y_, w, ln, first, count, 0);
      else
        mhc_site_rows(cur_, w, ln, first, count, 0);
    }
  };

  // The gate consumes the previous streams, so its predecessor already
  // applied the pending FFN update. The projection is tensor parallel.
  if (r.engram.present) {
    engram_->embed(r.engram.table_index, T, stream_);
    prestage_after_embed(r.engram.table_index);
    const auto ew = engram_view(r.engram);
    auto* kv = engram_->kv_partial();
    // The stripe owner depends on the row width. Projecting one
    // H-wide plane at a time gives every key and the value the same
    // owner as its residual row. Start the next projection before
    // waiting for the current one, then reuse its event two planes later.
    const bool planar = prefill_dense_tile_ && !ew.wkv_x.tiles && H % 32 == 0 && engram_->width_local() % 32 == 0;
    if (planar) {
      const auto scatter_plane = [&](int plane) {
        wait(plane % 2);
        auto* base = kv + static_cast<size_t>(plane) * T * H;
        for (const auto& b : plan.blocks)
          if (!plan.bulk->reduce_scatter(base + static_cast<size_t>(b.first) * H, b.count, H))
            throw std::logic_error("prefill: planned Engram reduce-scatter unavailable");
      };
      for (int i = 0; i <= cfg_.hc_mult; ++i) {
        engram_->project_plane(ew, T, i, stream_, prefill_act_native_);
        record(i % 2);
        if (i) scatter_plane(i - 1);
      }
      scatter_plane(cfg_.hc_mult);
    } else {
      engram_->project(ew, T, kv, stream_, prefill_dense_tile_, 0, prefill_act_native_);
      fold(kv, T, (cfg_.hc_mult + 1) * H, false);
    }
    for (const auto& b : plan.blocks) {
      for (auto [first, count] : b.owned) {
        const size_t off = static_cast<size_t>(first) * H;
        const auto* sub = kv + (planar ? off : (cfg_.hc_mult + 1) * off);
        engram_->gate(ew, cur_ + 4 * off, sub, count, stream_, planar ? T : 0, first);
      }
    }
  }

  GlmMhcWeights aw;
  aw.fn = r.mhc.attn_fn;
  aw.base = r.mhc.attn_base;
  aw.scale = r.mhc.attn_scale;
  const bool pending = layer > 0 && !r.engram.present;
  // Each block keeps its original base. The owner visits ranges in
  // increasing order, so a shorter record can only overwrite rows
  // whose normalized hidden states have already been consumed.
  const bool local = plan.local_queries;
  const size_t words = csa2_->projection_words(rows.publish, local);
  const size_t width = words < static_cast<size_t>(H) ? words : 0;
  if (local && !width) throw std::logic_error("prefill: unavailable key projection format");
  int query = 0;
  for (int i = 0; i < 2; ++i) {
    // The previous MoE's second block can reduce while this block's
    // predecessor computes its residual and attention projections.
    if (i == 1 && pending) scatter(1);
    site(i, aw, r.attn_norm, pending);
    if (width) {
      const auto& b = plan.blocks[i];
      auto* base = x_ + static_cast<size_t>(b.first) * H;
      for (auto [first, count] : b.owned) {
        if (!csa2_->prepare(count)) throw std::runtime_error("prefill: CSA2 projection plans unavailable");
        csa2_->project_prefill(x_ + static_cast<size_t>(first) * H, count, base + (first - b.first) * width,
                               rows.publish, stream_, local ? query : -1);
        query += count;
      }
    }
    record(i);
  }
  swap_pre();
  if (pending) std::swap(cur_, nxt_);
  for (int i = 0; i < 2; ++i) {
    const auto& b = plan.blocks[i];
    gather(i, x_ + static_cast<size_t>(b.first) * H, width);
    if (local) {
      const int begin = i ? plan.second_query : 0;
      const int end = i ? query : plan.second_query;
      const Csa2PrefillBlock block{prefill_heads_.at(layer), std::span(plan.queries).subspan(begin, end - begin),
                                   prefill_heads_.indices() + begin, begin};
      csa2_->project_owned_queries(block, stream_);
      enqueue_attention_rows(rows, b.first, b.count, 0, -1, width, &block);
      csa2_->project_owned_outputs(block, y_, stream_);
    } else {
      enqueue_attention_rows(rows, b.first, b.count, 0, -1, width);
      record(2 + i);
    }
  }

  GlmMhcWeights fw;
  fw.fn = r.mhc.ffn_fn;
  fw.base = r.mhc.ffn_base;
  fw.scale = r.mhc.ffn_scale;
  // The first packed block occupies less space than its consumed
  // attention output. The second follows it on the same stream, so it
  // can reuse the rest of y_ once both blocks have finished reading it.
  static_assert(sizeof(FlashMoeRow) <= FlashMoeRow::hidden * sizeof(uint16_t));
  auto* packed = moe_->can_pack_prefill() ? reinterpret_cast<FlashMoeRow*>(y_) : nullptr;
  for (int i = 0; i < 2; ++i) {
    if (!local) scatter(i);
    site(i, fw, r.ffn_norm, true);
    if (packed) {
      for (auto [first, count] : plan.blocks[i].owned)
        moe_->pack_prefill_rows(x_, packed, first, count, stream_);
    }
    record(i);
  }
  swap_pre();
  std::swap(cur_, nxt_);
  for (int i = 0; i < 2; ++i) {
    const auto& b = plan.blocks[i];
    if (packed) {
      constexpr size_t expert_words = sizeof(FlashMoeRow) / sizeof(uint16_t);
      gather(i, y_ + b.first * expert_words, expert_words);
    } else {
      gather(i, x_ + static_cast<size_t>(b.first) * H, 0);
      moe_->route_prefill_rows(x_, b.first, b.count, stream_);
    }
  }
  // Run the experts just once for both blocks to preserve weight reuse.
  if (packed)
    moe_->enqueue_packed_prefill(packed, T, stream_);
  else
    moe_->enqueue_prefill_phased(x_, T, stream_, 0, y_, rows.pos);
  // Both input gathers have consumed events 0 and 1. Reuse them
  // alongside event 2 to send the first block as its rows become ready.
  const Dsv41PrefillShards::Range whole{0, plan.blocks[0].count};
  std::span<const Dsv41PrefillShards::Range> transfers{&whole, 1};
  if (local && packed && !plan.first_transfers.empty()) transfers = plan.first_transfers;
  int event = 0;
  for (auto [first, count] : transfers) {
    moe_->accumulate_prefill_rows(y_, T, first, count, stream_, 0);
    record(event++);
  }
  const auto& last = plan.blocks[1];
  moe_->accumulate_prefill_rows(y_, T, last.first, last.count, stream_, 0);
  record(3);
  event = 0;
  for (auto [first, count] : transfers) {
    wait(event++);
    if (!plan.bulk->reduce_scatter(y_ + static_cast<size_t>(first) * H, count, H))
      throw std::logic_error("prefill: planned expert reduce-scatter unavailable");
  }
  const auto& gates = cfg_.engram_layer_ids;
  if (flush || std::find(gates.begin(), gates.end(), layer + 1) != gates.end()) {
    scatter(1);
    for (const auto& b : plan.blocks)
      for (auto [first, count] : b.owned) update_rows(y_, first, count);
    std::swap(cur_, nxt_);
  }
}

void Dsv41Model::gather_decoder_inputs(const Dsv41PrefillShards& plan, const GlmMhcWeights& aw, const uint16_t* ln) {
  const size_t H = cfg_.hidden_size;
  // The published KV needs every normalized row. The decoder itself
  // only uses the retained windows, including their original FP32
  // coefficients. Exchange those bytes without a numeric reduction.
  for (const auto& b : plan.blocks)
    for (auto [first, count] : b.owned) mhc_site_rows(cur_, aw, ln, first, count, 0);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  for (const auto& b : plan.blocks) {
    if (!plan.bulk->all_gather(x_ + static_cast<size_t>(b.first) * H, b.count, H))
      throw std::logic_error("prefill: cannot gather encoder rows");
  }
  const size_t pitch = plan.stride * sizeof(uint16_t);
  DGPP_CUDA_OK(cudaMemsetAsync(y_, 0, plan.records * pitch, stream_));
  const auto copy = [&](bool unpack) {
    for (const auto& t : plan.tails) {
      if (!unpack && !t.local) continue;
      auto* buf = y_ + t.packed * plan.stride;
      const auto move = [&](void* packed, void* rows, size_t width) {
        DGPP_CUDA_OK(cudaMemcpy2DAsync(unpack ? rows : packed, unpack ? width : pitch,
                                      unpack ? packed : rows, unpack ? pitch : width,
                                      width, t.count, cudaMemcpyDeviceToDevice, stream_));
      };
      move(buf, cur_ + t.first * 4 * H, 4 * H * sizeof(uint16_t));
      move(buf + 4 * H, pre_cur_ + t.first * 4, 4 * sizeof(float));
    }
  };
  copy(false);
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  if (!plan.bulk->all_gather(y_, plan.records, plan.stride))
    throw std::logic_error("prefill: cannot gather decoder windows");
  copy(true);
}

void Dsv41Model::enqueue_layer_overlap(const Dsv41LayerResident& r, int layer, int T, int TA, const WalkRows& rows,
                                       bool flush) {
  const int H = cfg_.hidden_size;
  const int TB = T - TA;
  const int decode_prefix = rows.decode_spans
      ? std::accumulate(rows.span_lens, rows.span_lens + rows.decode_spans, 0) : 0;
  if (rows.decode || rows.capture || rows.trace != nullptr || debug_capture_ || cfg_.is_draft(layer) || TA <= 0 ||
      TB <= 0 || TA < decode_prefix)
    throw std::logic_error("enqueue_layer_overlap: not a two-block prefill walk");
  build_layer_objects(r);
  for (cudaEvent_t& e : ov_ev_)
    if (e == nullptr) DGPP_CUDA_OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  // A begun fold lands: the host waits for the collective while the GPU
  // runs whatever the caller enqueued behind the fold's producers.
  const auto end_fold = [&](bool begun) {
    if (begun) boundary_->end_async();
  };
  // Engram, by row block (2026-10-19): the projection per block, block
  // A's fold under B's projection, block B's fold under A's gate and
  // attention. Finish both residual updates from the previous layer
  // before either gate reads the streams.
  bool engram_split = false, engram_fold_b = false;
  Dsv41EngramLayerWeights ew;
  uint16_t* engram_kv = nullptr;
  if (r.engram.present) {
    engram_kv = engram_->kv_partial();
    engram_->embed(r.engram.table_index, T, stream_);
    prestage_after_embed(r.engram.table_index);
    ew = engram_view(r.engram);
    const int W = (cfg_.hc_mult + 1) * H;
    engram_->project(ew, TA, engram_kv, stream_, /*prefill_tile=*/prefill_dense_tile_, 0, prefill_act_native_);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[4], stream_));
    // The previous layer's block-B MoE fold, if pending, runs under the two
    // projections and lands before the Engram folds begin (the reducer
    // holds one fold at a time); then every row's streams stand in cur_.
    if (ffn_b_pending_) begin_pending_fold();
    engram_->project(ew, TB, engram_kv, stream_, /*prefill_tile=*/prefill_dense_tile_, TA, prefill_act_native_);
    DGPP_CUDA_OK(cudaEventRecord(ov_ev_[5], stream_));
    flush_overlap();
    const bool fold_ka = begin_fold_after(engram_kv, 0, TA, ov_ev_[4], W);  // under B's projection
    if (fold_ka) boundary_->end_async();
    engram_->gate(ew, cur_, engram_kv, TA, stream_);
    engram_fold_b = begin_fold_after(engram_kv, TA, TB, ov_ev_[5], W);  // under A's gate, site and attention
    engram_split = true;
  }
  // DSpark: a target layer's attention input over every row (as in enqueue_layer).
  if (mtp_) {
    const int ord = target_ordinal(layer);
    if (ord >= 0) {
      flush_overlap();
      dsv41_stream_mean_bf16(cur_, 4, H, T, main_hidden_ + static_cast<size_t>(ord) * H,
                             static_cast<int64_t>(targets_) * H, stream_);
    }
  }
  // ---- the attention site ----------------------------------------------------
  GlmMhcWeights aw;
  aw.fn = r.mhc.attn_fn;
  aw.base = r.mhc.attn_base;
  aw.scale = r.mhc.attn_scale;
  // A's MoE output has already been reduced. Both updates were deferred
  // so each can project the next attention site as it writes the streams.
  // Engram gates and DSpark taps above require the streams first, so
  // they have already flushed the pending pair.
  if (ffn_b_pending_)
    update_site_rows(y_, aw, r.attn_norm, 0, TA, decode_prefix);
  else if (engram_split)
    mhc_site_rows(cur_, aw, r.attn_norm, 0, TA, decode_prefix);
  else
    mhc_site_rows(cur_, aw, r.attn_norm, 0, T, decode_prefix);
  if (!csa2_->prepare(T)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
  const int tail = tail_ordinal(layer);
  uint16_t* attn_out = y_;  // rows [TA, T) may still hold the previous MoE's block B: A writes [0, TA) only
  // The attention of walk rows [r0, r0 + n): one request's rows from
  // pos0 + r0, or the part of every span of a group inside them (a span
  // the block boundary cuts runs in two calls, the second from a row of
  // its request's block grid — as at any chunk cut; its selection state
  // lives at its own row base, as a span's does).
  enqueue_attention_rows(rows, 0, TA, decode_prefix, tail);
  DGPP_CUDA_OK(cudaEventRecord(ov_ev_[0], stream_));  // A's attention
  if (ffn_b_pending_) {
    end_fold(begin_fold_after(y_, TA, TB, ov_ev_[3]));
    update_site_rows(y_, aw, r.attn_norm, TA, TB, decode_prefix);
    std::swap(cur_, nxt_);
    ffn_b_pending_ = false;
  }
  if (engram_split) {
    if (engram_fold_b) boundary_->end_async();
    engram_->gate(ew, cur_ + static_cast<size_t>(TA) * 4 * H, engram_kv + static_cast<size_t>(TA) * (cfg_.hc_mult + 1) * H,
                  TB, stream_, 0, TA);
    mhc_site_rows(cur_, aw, r.attn_norm, TA, TB, decode_prefix);
  }
  swap_pre();  // the attention site's coefficients stand for every row
  enqueue_attention_rows(rows, TA, TB, decode_prefix, tail);
  DGPP_CUDA_OK(cudaEventRecord(ov_ev_[1], stream_));  // B's attention
  const bool fold_a = begin_fold_after(attn_out, 0, TA, ov_ev_[0]);  // under B's attention
  end_fold(fold_a);
  // ---- the MoE site: A's update, site and router under B's attention fold ----
  GlmMhcWeights fw;
  fw.fn = r.mhc.ffn_fn;
  fw.base = r.mhc.ffn_base;
  fw.scale = r.mhc.ffn_scale;
  update_site_rows(attn_out, fw, r.ffn_norm, 0, TA, decode_prefix);
  moe_->route_prefill_rows(x_, 0, TA, stream_);
  const bool fold_b = begin_fold_after(attn_out, TA, TB, ov_ev_[1]);  // under A's site and router
  end_fold(fold_b);
  update_site_rows(attn_out, fw, r.ffn_norm, TA, TB, decode_prefix);
  std::swap(cur_, nxt_);
  moe_->route_prefill_rows(x_, TA, TB, stream_);
  swap_pre();
  // The expert chain over every row (its cost is the weights it decodes);
  // then the accumulation per block, so block B's runs under A's fold.
  uint16_t* ffn_out = y_;
  moe_->enqueue_prefill_phased(x_, T, stream_, decode_prefix, ffn_out, rows.pos);
  moe_->accumulate_prefill_rows(ffn_out, T, 0, TA, stream_, decode_prefix);
  DGPP_CUDA_OK(cudaEventRecord(ov_ev_[2], stream_));  // A's accumulation
  moe_->accumulate_prefill_rows(ffn_out, T, TA, TB, stream_, decode_prefix);
  DGPP_CUDA_OK(cudaEventRecord(ov_ev_[3], stream_));  // B's accumulation
  const bool ffn_a = begin_fold_after(ffn_out, 0, TA, ov_ev_[2]);  // under B's accumulation
  end_fold(ffn_a);
  // Keep the reduced A rows and B's pending fold until the next site
  // or a consumer of the streams. Both blocks still read from cur_.
  ffn_b_pending_ = true;
  ffn_b_begun_ = false;
  overlap_rows_ = T;
  overlap_ta_ = TA;
  if (flush) flush_overlap();
}

void Dsv41Model::enqueue_layer(const Dsv41LayerResident& r, int layer, int T, const WalkRows& rows,
                              const uint16_t** pending_ffn) {
  const int H = cfg_.hidden_size;
  const int decode_prefix = rows.decode_spans
      ? std::accumulate(rows.span_lens, rows.span_lens + rows.decode_spans, 0) : 0;
  build_layer_objects(r);
  const bool pf = prefetching(rows.decode);
  const int tap = mtp_ ? target_ordinal(layer) : -1;
  // Engram and draft taps consume the updated residual before attention.
  const uint16_t* previous = pending_ffn ? *pending_ffn : nullptr;
  if (previous && (r.engram.present || tap >= 0)) {
    stream_update(previous, T);
    previous = nullptr;
  }
  // Engram: the hashed rows (staged at the walk's start) gate the streams
  // before this layer's coefficients read them.
  if (r.engram.present) {
    engram_->embed(r.engram.table_index, T, stream_);
    prestage_after_embed(r.engram.table_index);
    const Dsv41EngramLayerWeights ew = engram_view(r.engram);
    uint16_t* kv = stage(engram_->kv_partial(), T, 5 * H, rows.capture);
    engram_->project(ew, T, kv, stream_, /*prefill_tile=*/!rows.decode && prefill_dense_tile_, 0,
                     !rows.decode && prefill_act_native_);
    if (pf) {  // this layer's attention side under the Engram fold
      prefetch_.open_window(stream_, 0, prefetch_.boundary_rate());  // the budget: engine.l2_prefetch_window_mib
      prefetch_attention_weights(r, T);
    }
    fold(kv, T, 5 * H, rows.capture);
    engram_->gate(ew, cur_, kv, T, stream_);
  }
  // DSpark: the target layers' attention INPUT, its stream mean, per row
  // into [h_t1 | h_t2 | h_t3] (the reference reads it before the layer).
  if (tap >= 0)
    dsv41_stream_mean_bf16(cur_, 4, H, T, main_hidden_ + static_cast<size_t>(tap) * H,
                           static_cast<int64_t>(targets_) * H, stream_);
  const bool draft = cfg_.is_draft(layer);
  // ---- the attention site ----------------------------------------------------
  GlmMhcWeights aw;
  aw.fn = r.mhc.attn_fn;
  aw.base = r.mhc.attn_base;
  aw.scale = r.mhc.attn_scale;
  if (previous)
    update_decode_site(previous, aw, r.attn_norm, T);
  else
    mhc_site(cur_, aw, r.attn_norm, T, rows.decode, decode_prefix);
  const auto grab = [&](const uint16_t* p, size_t n) {
    std::vector<uint16_t> v(n);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_CUDA_OK(cudaMemcpy(v.data(), p, n * 2, cudaMemcpyDeviceToHost));
    return v;
  };
  SiteCapture cap;
  if (debug_capture_) cap.x_attn = grab(x_, static_cast<size_t>(T) * H);
  uint16_t* attn_out = stage(y_, T, H, rows.capture);
  if (!csa2_->prepare(T)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
  const int tail = tail_ordinal(layer);
  const auto columns = rows.capture && rows.decode ? decode_columns(T) : Dsv41DecodeColumns{};
  if (draft) {
    csa2_->enqueue_draft_block(x_, pool_, rows.req_ids, rows.pos, T, T / rows.num_requests, attn_out, stream_, columns);
  } else if (rows.decode) {
    csa2_->enqueue_decode(x_, pool_, rows.req_ids, rows.pos, rows.spans, rows.num_requests, T, attn_out, stream_,
                          (rows.snapshots && tail >= 0) ? spec_tails(tail, 0) : nullptr, pf, columns);
  } else if (rows.num_spans > 0) {
    int row0 = 0;
    if (rows.decode_spans) {
      for (int s = 0; s < rows.decode_spans; ++s) row0 += rows.span_lens[s];
      if (!csa2_->prepare(row0)) throw std::runtime_error("mixed CSA2 plans unavailable");
      csa2_->enqueue_decode(x_, pool_, rows.req_ids, rows.pos, rows.spans, rows.decode_spans,
                            row0, attn_out, stream_, (rows.snapshots && tail >= 0) ? spec_tails(tail, 0) : nullptr);
    }
    for (int s = rows.decode_spans; s < rows.num_spans; ++s) {
      const int len = rows.span_lens[s];
      if (!len) continue;
      if (!csa2_->prepare(len)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
      const int64_t floor = rows.span_floor ? rows.span_floor[s] : rows.window_floor;
      csa2_->enqueue_prefill(x_ + static_cast<size_t>(row0) * H, pool_, rows.span_reqs[s], rows.span_pos0[s], len,
                             attn_out + static_cast<size_t>(row0) * H, stream_, floor, rows.publish, row0);
      row0 += len;
    }
  } else {
    csa2_->enqueue_prefill(x_, pool_, rows.req, rows.pos0, T, attn_out, stream_, rows.window_floor, rows.publish);
  }
  if (pf) prefetch_ffn_side(r, T);
  fold(attn_out, T, H, rows.capture);  // block boundary 1: wo_b's partial
  if (debug_capture_) cap.attn_out = grab(attn_out, static_cast<size_t>(T) * H);
  // ---- the MoE site ------------------------------------------------------------
  GlmMhcWeights fw;
  fw.fn = r.mhc.ffn_fn;
  fw.base = r.mhc.ffn_base;
  fw.scale = r.mhc.ffn_scale;
  if (rows.decode) {
    update_decode_site(attn_out, fw, r.ffn_norm, T);
  } else {
    update_site_rows(attn_out, fw, r.ffn_norm, 0, T, decode_prefix);
    std::swap(cur_, nxt_);
    swap_pre();
  }
  if (debug_capture_) cap.streams_after_attn = grab(cur_, static_cast<size_t>(T) * 4 * H);
  if (debug_capture_) cap.x_ffn = grab(x_, static_cast<size_t>(T) * H);
  uint16_t* ffn_out = stage(y_, T, H, rows.capture);
  if (draft)
    draft_moe_->enqueue_decode(x_, ffn_out, T, nullptr, stream_, rows.moe_table_slot, rows.pos);
  else if (rows.decode)
    moe_->enqueue_decode(x_, ffn_out, T, nullptr, stream_, rows.moe_table_slot, rows.pos);
  else
    moe_->enqueue_prefill(x_, ffn_out, T, rows.trace, stream_, decode_prefix, rows.pos);
  if (pf) {
    // The next layer of the walk: a backbone layer's successor, a draft
    // stage's next stage, or the head behind the last of either.
    const int last = draft ? cfg_.max_layer() - 1 : cfg_.num_hidden_layers - 1;
    if (layer < last)
      prefetch_attention_side(layer + 1, T);
    else
      prefetch_head(draft ? r.draft.norm : globals_.final_norm, draft, T);
  }
  fold(ffn_out, T, H, rows.capture);  // block boundary 2: the sliced experts
  if (debug_capture_) cap.ffn_out = grab(ffn_out, static_cast<size_t>(T) * H);
  if (pending_ffn)
    *pending_ffn = ffn_out;
  else
    stream_update(ffn_out, T);
  if (debug_capture_) debug_sites_.push_back(std::move(cap));
}

int Dsv41Model::prefill_snapshot_suffix(const Base::PrefillCursor& cursor, int64_t begin, int64_t rows,
                                        int64_t budget) const {
  const bool can_combine = cfg_.weights_exl3 ? cfg_.rank_blocked_exl3() : prefill_act_native_;
  if (active_images_ || !prefill_bounded_ || !can_combine || cursor.cuts.empty() || cursor.cuts.back() != begin + rows)
    return 0;
  const int64_t cut = cursor.cuts.back(), tail = cursor.end - cut;
  if (tail <= 0 || tail >= kBlockTokens || cut % kBlockTokens ||
      rows < cfg_.sliding_window || rows + tail > budget || rows + tail > max_tokens_ ||
      cfg_.sliding_window + tail > csa2_cfg_.ring_slots || !cursor.closes_span(cut))
    return 0;
  return static_cast<int>(tail);
}

bool Dsv41Model::prefill_batch_fits(const RowRun& run) const {
  if (!prefill_bounded_ || !run.num_spans) return true;
  int rows = run.decode_rows();
  for (int sp = run.decode_spans; sp < run.num_spans; ++sp) {
    if (run.span_last_chunk && !run.span_last_chunk[sp]) continue;
    const int carried = !run.span_first_chunk || run.span_first_chunk[sp]
                            ? 0
                            : prefill_tails_.at(static_cast<size_t>(run.span_reqs[sp])).rows;
    const int suffix = run.span_suffix ? run.span_suffix[sp] : 0;
    rows += std::min(cfg_.sliding_window + suffix, carried + run.span_lens[sp]);
  }
  return rows <= max_tokens_;
}

Dsv41Model::Outputs Dsv41Model::run_prefill_group(const RowRun& run, const std::vector<PrefillCursor*>& cursors,
                                                   const std::vector<int64_t>& budgets) {
  if (!engram_ || !Dsv41EngramLayer::prestage_enabled()) return run_rows(run);
  const int history = cfg_.engram_max_ngram_size - 1;
  std::vector<Dsv41EngramChunk> current, next;
  for (size_t i = 0; i < cursors.size(); ++i) {
    const auto& c = *cursors[i];
    const auto chunk = [&](int64_t begin, int rows) {
      const auto* ids = c.ids + (begin - c.start);
      return Dsv41EngramChunk{ids, rows, begin, c.req, begin - c.start >= history ? ids - history : nullptr};
    };
    current.push_back(chunk(c.next, run.span_lens[i]));
    const int64_t begin = c.next + run.span_lens[i];
    if (begin >= c.end) continue;
    // Predict one more tick at today's budgets. A different budget,
    // a new reader or a changed cut falls back to the regular gather.
    const int64_t budget = budgets[i] ? budgets[i] : c.budget_tokens;
    const int64_t end = c.predict_end(*this, begin, budget);
    next.push_back(chunk(begin, static_cast<int>(end - begin)));
  }
  if (next.size() < 2) next.clear();
  return run_rows(run, current, next);
}

Dsv41Model::Outputs Dsv41Model::run_rows(const RowRun& run, std::span<const Dsv41EngramChunk> current,
                                         std::span<const Dsv41EngramChunk> next) {
  const int T = run.T, req = run.req;
  if (run.capture && loader_.residency() != Dsv41Residency::Resident)
    throw std::logic_error("run_rows: a capture needs a resident stack");
  const int H = cfg_.hidden_size;
  const RowInputs in = begin_run(run);
  if (ffn_b_pending_) {  // a walk that threw past a pending fold
    if (boundary_ && ffn_b_begun_) boundary_->end_async();
    ffn_b_pending_ = false;
    ffn_b_begun_ = false;
  }
  cur_ = streams_a_;
  nxt_ = streams_b_;
  // Layer 0's collapse reads the constant one-hot (1, 0, 0, 0) directly:
  // the sites rotate through pre_a_ / pre_b_ from there (no copy node —
  // the decode graph is kernels-only by contract).
  pre_cur_ = one_hot_;
  pre_nxt_ = pre_a_;
  // Hash all the rows against the incoming context. Wide verify passes
  // can leave the disk idle for over 100 ms before the next draft. Move
  // the second gather closer to its consumer to shorten the idle gap.
  const bool stagger = run.capture && run.decode && stagger_engram(T);
  if (active_images_) {
    if (run.decode || run.capture || run.num_spans)
      throw std::logic_error("DeepSeek image rows reached a non-scalar prefill walk");
    stage_image_mask(run.pos0, T);
  }
  if (engram_) {
    // A scalar prefill chunk names itself (its host ids, first position and
    // slot) so the stage can take the rows a prestage gathered ahead.
    // (one request's rows: the plain chunk, or the scheduler's one-span walk
    // without decoders — prefill_batch names both by the prompt's pointer).
    // Text-only prestage has no image mask or boundary history.
    const bool scalar_chunk = !active_images_ && !run.decode && !run.capture && run.decode_spans == 0 && run.num_spans <= 1 &&
                              run.ids != nullptr;
    engram_->stage(in.tokens, T, in.req_ids, in.pos, in.spans, in.num_requests, d_ctx_, stream_,
                   scalar_chunk ? run.ids : nullptr, run.pos0, req, stagger, current,
                   active_images_ ? image_mask_ : nullptr);
    engram_->context_rows(in.tokens, T, in.req_ids, in.pos, in.spans, in.num_requests, d_ctx_, spec_ctx_, stream_);
    // The next chunk's rows, gathered while this one runs (engine.ngram_prestage):
    // issued by the last Engram layer once its embed consumed the rows a
    // prestage may have staged for THIS chunk (the channel holds one chunk).
    const int n_prefix = cfg_.engram_max_ngram_size - 1;
    prestage_due_ = {};
    prestage_due_.group = next;
    if (scalar_chunk && run.next_ids != nullptr && run.next_T > 0 && T >= n_prefix)
      prestage_due_ = {run.next_ids, run.next_T, run.next_pos0, req, run.ids + T - n_prefix, n_prefix};
  }
  gather_embedding(in.tokens, T, run.capture);
  if (active_images_) apply_image_embeddings(run.pos0, T);
  if (prefetching(run.decode)) {
    // Choose the Light grid once for the target and its draft replay.
    // Wider projection tiles leave less bandwidth for the side stream.
    // The attention projections reach that point before the collectives.
    if (world_ == 4 && cfg_.hidden_size == 5120 && prefill_act_native_ && !cfg_.weights_exl3) {
      using Rate = PrefetchRate;
      const auto boundary = T <= 8 ? Rate::Light24 : T <= 32 ? Rate::Light : Rate::Light8;
      prefetch_.set_light_rates(boundary, T >= 20 ? Rate::Light8 : boundary);
    }
    prefetch_attention_side(0, T);
  }
  Outputs out;
  const bool traces = !run.decode && route_traces_;
  const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
  WalkRows rows;
  rows.decode_spans = run.decode_spans;
  rows.tokens = in.tokens;
  rows.req_ids = in.req_ids;
  rows.pos = in.pos;
  rows.spans = in.spans;
  rows.num_requests = in.num_requests;
  rows.req = req;
  rows.pos0 = run.pos0;
  rows.decode = run.decode;
  rows.capture = run.capture;
  rows.snapshots = (run.decode || run.decode_spans > 0) && run.snapshots;
  rows.span_reqs = run.span_reqs;
  rows.span_pos0 = run.span_pos0;
  rows.span_lens = run.span_lens;
  rows.num_spans = run.num_spans;
  // The group prefill: several requests' cold prompts as the spans of one
  // walk. The dense sites, the MoE, the norms, the Engram and the head are
  // per row; the CSA2 attention and the kv publication run per span; each
  // reader retains its own tail and draft segment across yields. Under
  // the bounded prefill the decoder walks each span's last window rows
  // (its replay segment), packed span after span; a span within one
  // window is whole and floors at 0.
  const bool group = run.num_spans > 0;
  std::vector<int> span_row0;
  std::vector<int64_t> span_floor(static_cast<size_t>(std::max(run.num_spans, 0)), 0);
  std::vector<int32_t> dec_lens;   // the decoder phase's span tables (bounded group)
  std::vector<int64_t> dec_pos0;
  std::vector<int> dec_row0;
  if (group) {
    if (run.decode || run.capture) throw std::logic_error("run_rows: a group prefill is neither a decode nor a capture");
    if (!prefill_batch_fits(run)) throw std::invalid_argument("bounded decoder rows exceed workspace");
    int at = 0;
    for (int s = 0; s < run.num_spans; ++s) {
      const int len = run.span_lens[s];
      if (len <= 0 || len > prefill_group_span_limit())
        throw std::invalid_argument("run_rows: a group prefill span of " + std::to_string(len) +
                                    " rows exceeds the span limit " + std::to_string(prefill_group_span_limit()));
      if (s >= run.decode_spans && run.span_pos0[s] < 0) throw std::invalid_argument("negative prefill position");
      span_row0.push_back(at);
      at += len;
    }
    if (at != T) throw std::invalid_argument("run_rows: the group's spans do not cover the walk's rows");
    rows.span_floor = span_floor.data();
  }
  // DGPP_DSV41_CAPTURE_DECODE=1: an eager decode walk keeps every layer's
  // rows too (the decode-vs-prefill localizer in dsv41_model_test).
  // DGPP_DSV41_CAPTURE_PREFILL=1 likewise keeps a session prefill's
  // chunks' rows (the chunked-prefill gate's selection comparison).
  const bool capture_decode_env = std::getenv("DGPP_DSV41_CAPTURE_DECODE") != nullptr;
  const bool capture_prefill_env = std::getenv("DGPP_DSV41_CAPTURE_PREFILL") != nullptr;
  const bool capture_layers = run.capture_layers || (run.decode && !run.capture && capture_decode_env) ||
                              (!run.decode && !run.capture && capture_prefill_env);
  debug_capture_ = capture_layers;
  debug_sites_.clear();
  debug_index_logits_.clear();
  debug_layer_pre_.clear();
  // The teacher's streams replace the live ones before a layer (the
  // diagnostic forward only; the walk is synchronized per layer there).
  // The bounded prefill (plan §1.8, D8): the encoder layers over the chunk's
  // rows, the decoder's global KV published for every row at its first
  // layer, then the decoder over the replay segment only — the call's last
  // `sliding_window` rows (a chunk's tail carries over to the call's last
  // chunk, where the segment is assembled). `walk_rows` is the row count
  // the current layers walk; the head's rows land at `row_off` within the
  // chunk so finish_run's last row is the segment's.
  const bool bounded = prefill_bounded_ && !run.decode;
  const int dec0 = cfg_.decoder_first_layer();
  const int win = cfg_.sliding_window;
  auto& tail = prefill_tails_.at(static_cast<size_t>(req));
  auto* tail_streams = tail_streams_ + static_cast<size_t>(req) * win * 4 * H;
  auto* tail_pre = tail_pre_ + static_cast<size_t>(req) * win * 4;
  int walk_rows = T;
  int row_off = 0;
  if (bounded) {
    if (run.capture) throw std::logic_error("run_rows: the bounded prefill is never captured");
    for (int e : cfg_.engram_layer_ids)
      if (e >= dec0) throw std::logic_error("run_rows: the bounded prefill needs the Engram layers inside the encoder");
    if (!group && run.first_chunk) {
      tail.rows = 0;
      tail.end = run.pos0;
      tail.start = run.pos0;
    } else if (!group && tail.end != run.pos0) {
      throw std::logic_error("run_rows: a bounded chunk must follow its call's previous chunk");
    }
  }
  // The teacher's streams replace the live ones before a layer (the
  // diagnostic forward only; the walk is synchronized per layer there).
  const auto teach = [&](int i) {
    const std::vector<uint16_t>& src = (*debug_teacher_)[static_cast<size_t>(i)];
    if (src.size() != static_cast<size_t>(walk_rows) * 4 * H) throw std::invalid_argument("forward: teacher streams shape");
    DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    DGPP_CUDA_OK(cudaMemcpy(cur_, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
    if (debug_teacher_pre_) {
      const std::vector<float>& pre = (*debug_teacher_pre_)[static_cast<size_t>(i)];
      if (pre.size() != static_cast<size_t>(walk_rows) * 4) throw std::invalid_argument("forward: teacher pre shape");
      if (pre_cur_ == one_hot_ || pre_cur_ == seg_pre_) pre_cur_ = pre_nxt_ == pre_a_ ? pre_b_ : pre_a_;
      DGPP_CUDA_OK(cudaMemcpy(pre_cur_, pre.data(), pre.size() * 4, cudaMemcpyHostToDevice));
    }
  };
  const auto rows_d2d = [&](void* dst, const void* src, size_t rows, size_t row_bytes) {
    if (rows > 0)
      DGPP_CUDA_OK(cudaMemcpyAsync(dst, src, rows * row_bytes, cudaMemcpyDeviceToDevice, stream_));
  };
  const size_t sb = static_cast<size_t>(4) * H * 2;  // a streams row's bytes
  const size_t pb = 4 * sizeof(float);               // a pre row's bytes
  std::vector<int> trace_rows;
  bool head = true;
  const int last_layer = (debug_layer_limit_ > 0 && debug_layer_limit_ < cfg_.num_hidden_layers && !run.decode)
                             ? debug_layer_limit_
                             : cfg_.num_hidden_layers;
  if (last_layer < cfg_.num_hidden_layers) head = false;  // the limited diagnostic walk: no head
  // The fold overlap: a prefill walk (one request's chunk or a group's
  // spans) on a multi-rank world, never a capture, a traced or a
  // diagnostic walk; the boundary per walk shape (the bounded decoder
  // re-packs the rows at dec0: its own, if any — the segments are short).
  const bool overlap_walk = fold_overlap_ && !run.decode && !run.capture && !capture_layers &&
                            debug_teacher_ == nullptr && !traces &&
                            (boundary_ != nullptr || fold_overlap_without_reducer_);
  // A draft tap reads all four streams. Stay replicated if the
  // encoder has such a tap, or if this is a mixed or diagnostic walk.
  Dsv41PrefillShards shards;
  const auto& taps = cfg_.dspark_target_layer_ids;
  const int max_suffix =
      run.span_suffix ? *std::max_element(run.span_suffix, run.span_suffix + run.num_spans) : 0;
  const bool sharded =
      overlap_walk && boundary_ && bounded && dec0 > 0 && last_layer > dec0 &&
      prefill_act_native_ && !run.decode_spans && world_ == 4 && H == 5120 &&
      T >= std::max(2048, fold_overlap_min_rows_) &&
      (!mtp_ || std::none_of(taps.begin(), taps.end(), [dec0](int t) { return t < dec0; })) &&
      shards.plan(boundary_->prefill_shards(), T, overlap_boundary(T, rows), H, win + max_suffix,
                  rows.span_lens, rows.num_spans, max_tokens_);
  if (sharded && prefill_dense_tile_ && prefill_heads_.indices() && shards.plan_queries(H, max_tokens_ / world_) &&
      !shards.queries.empty())
    DGPP_CUDA_OK(cudaMemcpyAsync(prefill_heads_.indices(), shards.queries.data(),
                                 shards.queries.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
  // A decode fold's output is live until the next stage() reuses the
  // boundary buffer. Consume it in the next projection, or before any
  // earlier stream reader. Diagnostic walks need complete layer states.
  const bool carry = run.decode && decode_mhc_fused_ && H == 5120 && T <= 16 &&
                     !capture_layers && !debug_teacher_ && !debug_capture_ && !traces;
  const uint16_t* pending_ffn = nullptr;
  for (int layer = 0; layer < last_layer; ++layer) {
    const Dsv41LayerResident& r = loader_.load_layer(layer);
    if (debug_teacher_ && layer > 0) teach(layer - 1);
    if (stagger && layer == cfg_.engram_layer_ids[1] - 2) engram_->stage_tail(stream_);
    if (bounded && layer == dec0) {
      flush_overlap();  // the prologue reads every row's streams
      // The decoder's global KV: this layer's attention-site input over the
      // chunk's rows (the site's coefficients are recomputed by the segment
      // walk below: the pointers stand). The compressor and index keys of
      // every row go to the pool now; the segment walk reads, never publishes.
      build_layer_objects(r);
      {
        float* const pc = pre_cur_;
        float* const pn = pre_nxt_;
        GlmMhcWeights aw;
        aw.fn = r.mhc.attn_fn;
        aw.base = r.mhc.attn_base;
        aw.scale = r.mhc.attn_scale;
        if (sharded)
          gather_decoder_inputs(shards, aw, r.attn_norm);
        else
          mhc_site(cur_, aw, r.attn_norm, T, rows.decode, run.decode_rows());
        pre_cur_ = pc;
        pre_nxt_ = pn;
      }
      if (!csa2_->prepare(T)) throw std::runtime_error("run_rows: CSA2 GEMM plans unavailable");
      if (group) {
        float* const packed_pre = pre_cur_ == pre_a_ ? pre_b_ : pre_a_;
        int packed = 0;
        for (int sp = 0; sp < run.num_spans; ++sp) {
          const int original = span_row0[sp], len = run.span_lens[sp], request = run.span_reqs[sp];
          dec_row0.push_back(packed);
          if (sp < run.decode_spans) {
            rows_d2d(nxt_ + static_cast<size_t>(packed) * 4 * H,
                     cur_ + static_cast<size_t>(original) * 4 * H, len, sb);
            rows_d2d(packed_pre + static_cast<size_t>(packed) * 4,
                     pre_cur_ + static_cast<size_t>(original) * 4, len, pb);
            dec_lens.push_back(len); dec_pos0.push_back(run.span_pos0[sp]);
            packed += len;
            continue;
          }
          auto& carry = prefill_tails_[request];
          auto* saved = tail_streams_ + static_cast<size_t>(request) * win * 4 * H;
          auto* coefficients = tail_pre_ + static_cast<size_t>(request) * win * 4;
          if (!run.span_first_chunk || run.span_first_chunk[sp]) {
            carry.rows = 0; carry.start = carry.end = run.span_pos0[sp];
          } else if (carry.end != run.span_pos0[sp]) {
            throw std::logic_error("bounded continuation is not contiguous");
          }
          if (!csa2_->prepare(len)) throw std::runtime_error("bounded publish plans unavailable");
          csa2_->publish_prefill(x_ + static_cast<size_t>(original) * H, pool_, request, run.span_pos0[sp], len, stream_);
          // Replay the full window preceding the cut and its causal
          // continuation. This retains the same floor as two walks.
          const int suffix = run.span_suffix ? run.span_suffix[sp] : 0;
          const int take = std::min(len, win + suffix);
          const int keep = std::min(carry.rows, std::max(0, win - take));
          const int previous = carry.rows - keep;
          const bool last = !run.span_last_chunk || run.span_last_chunk[sp];
          if (!last) {
            // The source and destination can overlap. Shared temporary
            // scratch holds the retained prefix until the move completes.
            rows_d2d(tail_move_, saved + static_cast<size_t>(previous) * 4 * H, keep, sb);
            rows_d2d(saved, tail_move_, keep, sb);
            rows_d2d(seg_pre_, coefficients + static_cast<size_t>(previous) * 4, keep, pb);
            rows_d2d(coefficients, seg_pre_, keep, pb);
            rows_d2d(saved + static_cast<size_t>(keep) * 4 * H,
                     cur_ + static_cast<size_t>(original + len - take) * 4 * H, take, sb);
            rows_d2d(coefficients + static_cast<size_t>(keep) * 4,
                     pre_cur_ + static_cast<size_t>(original + len - take) * 4, take, pb);
            carry.rows = keep + take; carry.end = run.span_pos0[sp] + len;
            dec_lens.push_back(0); dec_pos0.push_back(run.span_pos0[sp]);
            segment_of(request) = {run.span_pos0[sp], 0, 0};
            continue;
          }
          rows_d2d(nxt_ + static_cast<size_t>(packed) * 4 * H,
                   saved + static_cast<size_t>(previous) * 4 * H, keep, sb);
          rows_d2d(packed_pre + static_cast<size_t>(packed) * 4,
                   coefficients + static_cast<size_t>(previous) * 4, keep, pb);
          rows_d2d(nxt_ + static_cast<size_t>(packed + keep) * 4 * H,
                   cur_ + static_cast<size_t>(original + len - take) * 4 * H, take, sb);
          rows_d2d(packed_pre + static_cast<size_t>(packed + keep) * 4,
                   pre_cur_ + static_cast<size_t>(original + len - take) * 4, take, pb);
          dec_lens.push_back(keep + take);
          dec_pos0.push_back(run.span_pos0[sp] + len - keep - take);
          span_floor[sp] = dec_pos0.back() > carry.start ? dec_pos0.back() : 0;
          packed += keep + take;
          carry.rows = 0;
        }
        if (packed == 0) { head = false; break; }
        std::swap(cur_, nxt_);
        pre_cur_ = packed_pre;
        pre_nxt_ = packed_pre == pre_a_ ? pre_b_ : pre_a_;
        walk_rows = packed;
        row_off = 0;
        rows.span_lens = dec_lens.data();
        rows.span_pos0 = dec_pos0.data();
        rows.window_floor = 0;
        rows.publish = false;
      } else {
      csa2_->publish_prefill(x_, pool_, req, run.pos0, T, stream_);
      const int take = std::min(T, win);
      if (!run.last_chunk) {
        // The tail: the last `window` rows of (old tail, this chunk) — the
        // encoder output and its collapse coefficients — for the call's last
        // chunk. No decoder, no head: this chunk's logits are unspecified.
        const int keep = std::min(tail.rows, win - take);
        const int from = tail.rows - keep;
        if (keep > 0 && from > 0) {
          rows_d2d(nxt_, tail_streams + static_cast<size_t>(from) * 4 * H, static_cast<size_t>(keep), sb);
          rows_d2d(tail_streams, nxt_, static_cast<size_t>(keep), sb);
          rows_d2d(seg_pre_, tail_pre + static_cast<size_t>(from) * 4, static_cast<size_t>(keep), pb);
          rows_d2d(tail_pre, seg_pre_, static_cast<size_t>(keep), pb);
        }
        rows_d2d(tail_streams + static_cast<size_t>(keep) * 4 * H, cur_ + static_cast<size_t>(T - take) * 4 * H,
                 static_cast<size_t>(take), sb);
        rows_d2d(tail_pre + static_cast<size_t>(keep) * 4, pre_cur_ + static_cast<size_t>(T - take) * 4,
                 static_cast<size_t>(take), pb);
        tail.rows = keep + take;
        tail.end = run.pos0 + T;
        seg_rows_ = 0;
        segment_of(req) = {run.pos0, 0};
        head = false;
        break;
      }
      // The segment: the tail's last rows before this chunk's last rows,
      // `window` at most, into the free streams buffer; its coefficients
      // into seg_pre_. The window floors at the segment's start unless the
      // segment holds every row of the call (then the rows before it stand
      // in the ring: the previous call's segment or decode wrote them).
      const int from_tail = std::min(tail.rows, win - take);
      const int R = from_tail + take;
      rows_d2d(nxt_, tail_streams + static_cast<size_t>(tail.rows - from_tail) * 4 * H, static_cast<size_t>(from_tail), sb);
      rows_d2d(seg_pre_, tail_pre + static_cast<size_t>(tail.rows - from_tail) * 4, static_cast<size_t>(from_tail), pb);
      rows_d2d(nxt_ + static_cast<size_t>(from_tail) * 4 * H, cur_ + static_cast<size_t>(T - take) * 4 * H,
               static_cast<size_t>(take), sb);
      rows_d2d(seg_pre_ + static_cast<size_t>(from_tail) * 4, pre_cur_ + static_cast<size_t>(T - take) * 4,
               static_cast<size_t>(take), pb);
      std::swap(cur_, nxt_);
      pre_cur_ = seg_pre_;
      pre_nxt_ = pre_a_;
      walk_rows = R;
      // A short final chunk can replay more rows than it contributes.
      // Keep that segment inside the scratch allocation; publish its tail
      // at the original prompt-row offset after the head has consumed it.
      row_off = std::max(0, T - R);
      rows.pos0 = run.pos0 + T - R;
      // The bounded decoder can include visual rows retained from an
      // earlier chunk. Its row zero is the start of the replay window.
      if (active_images_) stage_image_mask(rows.pos0, R);
      rows.window_floor = rows.pos0 > tail.start ? rows.pos0 : 0;
      rows.publish = false;
      tail.rows = 0;
      }  // !group
    }
    MoeTraceStaging trace;
    rows.trace = nullptr;
    rows.moe_table_slot = run.capture ? layer : -1;
    if (traces) {
      const size_t slot = static_cast<size_t>(layer) * static_cast<size_t>(max_tokens_) * K;
      trace.ids = h_route_ids_ + slot;
      trace.weights = h_route_weights_ + slot;
      trace.biased = nullptr;
      rows.trace = &trace;
      out.route_ids.emplace_back();
      out.route_weights.emplace_back();
    }
    const int overlap_ta = (overlap_walk && walk_rows >= fold_overlap_min_rows_) ? overlap_boundary(walk_rows, rows) : 0;
    if (sharded && layer < dec0) {
      enqueue_layer_sharded(r, layer, T, rows, shards, layer + 1 == dec0);
    } else if (overlap_ta > 0) {
      enqueue_layer_overlap(r, layer, walk_rows, overlap_ta, rows,
                            /*flush=*/layer + 1 == last_layer || (bounded && layer + 1 == dec0));
    } else {
      flush_overlap();
      enqueue_layer(r, layer, walk_rows, rows, carry ? &pending_ffn : nullptr);
    }
    trace_rows.push_back(walk_rows);
    if (capture_layers) {
      DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
      std::vector<uint16_t> snap(static_cast<size_t>(walk_rows) * 4 * H);
      DGPP_CUDA_OK(cudaMemcpy(snap.data(), cur_, snap.size() * 2, cudaMemcpyDeviceToHost));
      out.layer_states.push_back(std::move(snap));
      std::vector<float> pre(static_cast<size_t>(walk_rows) * 4);
      DGPP_CUDA_OK(cudaMemcpy(pre.data(), pre_cur_, pre.size() * 4, cudaMemcpyDeviceToHost));
      debug_layer_pre_.push_back(std::move(pre));
      if (cfg_.is_index_source(layer)) {
        std::vector<int32_t> sel(static_cast<size_t>(walk_rows) * static_cast<size_t>(cfg_.index_topk));
        DGPP_CUDA_OK(cudaMemcpy(sel.data(), csa2_->debug_topk(), sel.size() * 4, cudaMemcpyDeviceToHost));
        out.dsa_selections.push_back(std::move(sel));
        IndexLogits lg;
        lg.rows = run.decode ? 0 : csa2_->debug_logits_rows();
        lg.stride = csa2_->debug_logits_stride();
        lg.entries = csa2_->debug_logits_entries();
        if (lg.rows > 0) {
          lg.values.resize(static_cast<size_t>(lg.rows) * static_cast<size_t>(lg.stride));
          DGPP_CUDA_OK(cudaMemcpy(lg.values.data(), csa2_->debug_logits(), lg.values.size() * 4, cudaMemcpyDeviceToHost));
        }
        lg.q_rows = walk_rows;
        lg.q_heads = csa2_cfg_.index_heads;
        lg.q_codes.resize(static_cast<size_t>(walk_rows) * static_cast<size_t>(lg.q_heads) * kCsa2IndexDim);
        lg.q_scales.resize(static_cast<size_t>(walk_rows) * static_cast<size_t>(lg.q_heads));
        DGPP_CUDA_OK(cudaMemcpy(lg.q_codes.data(), csa2_->debug_index_q_codes(), lg.q_codes.size(), cudaMemcpyDeviceToHost));
        DGPP_CUDA_OK(cudaMemcpy(lg.q_scales.data(), csa2_->debug_index_q_scales(), lg.q_scales.size() * 4, cudaMemcpyDeviceToHost));
        if (layer == cfg_.candidate_source_layer_id || cfg_.uses_candidates(layer)) {
          lg.cand.resize(static_cast<size_t>(walk_rows) * static_cast<size_t>(csa2_cfg_.candidate_blocks));
          lg.cand_counts.resize(static_cast<size_t>(walk_rows));
          DGPP_CUDA_OK(cudaMemcpy(lg.cand.data(), csa2_->debug_cand(), lg.cand.size() * 4, cudaMemcpyDeviceToHost));
          DGPP_CUDA_OK(cudaMemcpy(lg.cand_counts.data(), csa2_->debug_cand_counts(), lg.cand_counts.size() * 4, cudaMemcpyDeviceToHost));
        }
        debug_index_logits_.push_back(std::move(lg));
      }
    }
  }
  if (pending_ffn) stream_update(pending_ffn, T);
  flush_overlap();  // the head reads every row's streams
  const bool packed_logits = packed_prefill_logits(run) || (bounded && group);
  std::vector<int> output_hidden_rows;
  if (bounded && group) {
    for (int sp = 0; sp < run.num_spans; ++sp) {
      if (sp < run.decode_spans) {
        if (!run.device_decode_outputs)
          for (int row = 0; row < run.span_lens[sp]; ++row) output_hidden_rows.push_back(span_row0[sp] + row);
      } else {
        output_hidden_rows.push_back(dec_lens[sp] ? dec_row0[sp] + dec_lens[sp] - 1 : -1);
      }
    }
  }
  if (head) {
    // The head: the weighted collapse with the last site's pre, the final
    // norm, the lm head on every walked row (bounded: the segment's rows,
    // at the chunk's last rows; the rows before them read as NaN).
    if (debug_teacher_ && debug_teacher_->size() >= static_cast<size_t>(cfg_.num_hidden_layers))
      teach(cfg_.num_hidden_layers - 1);
    if (row_off > 0 && run.all_rows) {
      DGPP_CUDA_OK(cudaMemsetAsync(logits_, 0xFF, static_cast<size_t>(row_off) * lm_vocab_count_ * sizeof(float), stream_));
      DGPP_CUDA_OK(cudaMemsetAsync(h_, 0xFF, static_cast<size_t>(row_off) * H * 2, stream_));
    }
    launch_mhc_collapse_normed(cur_, pre_cur_, nullptr, cfg_.rms_norm_eps, collapsed_ + static_cast<size_t>(row_off) * H,
                               nullptr, mhc_cfg_, walk_rows, stream_);
    csa2_rmsnorm_bf16(collapsed_ + static_cast<size_t>(row_off) * H, H, globals_.final_norm,
                      h_ + static_cast<size_t>(row_off) * H, H, walk_rows, H, cfg_.rms_norm_eps, stream_);
    if (packed_logits) {
      auto selected = run;
      std::vector<uint8_t> keep;
      if (bounded && group) {
        keep.assign(run.num_spans, 1);
        for (int sp = run.decode_spans; sp < run.num_spans; ++sp)
          keep[sp] = dec_lens[sp] > 0 && (!run.output_spans || run.output_spans[sp]);
        selected.output_spans = keep.data();
      }
      project_head_rows(selected, [&](int input_row, int output_row, int count) {
        const int sp = run.decode_spans + output_row - run.decode_rows();
        const int source = input_row < run.decode_rows() ? input_row
                           : group && !dec_row0.empty() ? dec_row0[sp] + dec_lens[sp] - 1
                           : bounded ? row_off + walk_rows - 1 : input_row;
        head_logits(h_ + static_cast<size_t>(source) * H, count, logits_ + static_cast<size_t>(output_row) * lm_vocab_count_,
                    stream_);
      });
    } else {
      head_logits(h_ + static_cast<size_t>(row_off) * H, walk_rows, logits_ + static_cast<size_t>(row_off) * lm_vocab_count_,
                  stream_);
    }
    if (!group && walk_rows > T) {
      const size_t src = static_cast<size_t>(walk_rows - 1);
      const size_t dst = static_cast<size_t>(T - 1);
      if (!packed_logits)
        rows_d2d(logits_ + dst * lm_vocab_count_, logits_ + src * lm_vocab_count_, 1,
                 static_cast<size_t>(lm_vocab_count_) * sizeof(float));
      rows_d2d(h_ + dst * H, h_ + src * H, 1, static_cast<size_t>(H) * 2);
    }
    // DSpark: the last rows' target hidden into the slots' windows by
    // position (the draft gathers its accepted rows' from there); a
    // prefill's walked rows are the draft's rows (mtp_run_rows).
    if (mtp_) {
      const size_t W = static_cast<size_t>(targets_) * H;
      if (group) {
        // Per span: its last n walked rows — in the packed decoder space
        // under the bounded prefill (their positions are the span's last),
        // in place otherwise.
        for (int s = 0; s < run.num_spans; ++s) {
          const int len = run.span_lens[s], n = std::min(len, max_decode_rows_);
          const int walked = dec_row0.empty() ? span_row0[static_cast<size_t>(s)] : dec_row0[static_cast<size_t>(s)];
          const int wlen = dec_row0.empty() ? len : dec_lens[static_cast<size_t>(s)];
          const int nn = std::min(n, wlen);
          if (!nn) continue;
          const int last_walked = walked + wlen - nn;
          const int last_orig = span_row0[static_cast<size_t>(s)] + run.span_lens[s] - nn;
          store_draft_hidden(main_hidden_ + static_cast<size_t>(last_walked) * W, in.req_ids + last_orig,
                             in.pos + last_orig, nn);
        }
      } else {
        const int n = std::min(walk_rows, max_decode_rows_);
        // Retained rows precede this chunk's metadata. Restage the replay
        // segment before publishing its MTP hidden window.
        const int metadata_rows = std::max(T, walk_rows);
        if (walk_rows > T) stage_prefill_meta(req, rows.pos0, walk_rows);
        store_draft_hidden(main_hidden_ + static_cast<size_t>(walk_rows - n) * W,
                           in.req_ids + (metadata_rows - n), in.pos + (metadata_rows - n), n);
      }
      draft_row_ = 0;
    }
    if (!run.decode) {
      seg_pos0_ = rows.pos0;
      seg_rows_ = walk_rows;
      if (group) {
        for (int s = run.decode_spans; s < run.num_spans; ++s)
          segment_of(run.span_reqs[s]) = dec_row0.empty()
                                             ? WalkSegment{run.span_pos0[s], run.span_lens[s], span_row0[static_cast<size_t>(s)]}
                                             : WalkSegment{dec_pos0[static_cast<size_t>(s)], dec_lens[static_cast<size_t>(s)], dec_row0[static_cast<size_t>(s)]};
      } else {
        segment_of(req) = {rows.pos0, walk_rows};
      }
    }
  }
  // The prefetch side stream rejoins the walk (a capture ends on one stream).
  if (run.decode) prefetch_.join(stream_);
  // The stream-ordered reducer's verdict for this pass's folds (a failed
  // collective is an error here, not a wrong number read later).
  if (!run.capture && boundary_) boundary_->settle();
  out = finish_run(run, std::move(out), packed_logits, -1,
                   output_hidden_rows.empty() ? nullptr : &output_hidden_rows);
  if (!run.capture && traces) {
    for (size_t l = 0; l < out.route_ids.size(); ++l) {
      const size_t slot = l * static_cast<size_t>(max_tokens_) * K;
      const size_t n = static_cast<size_t>(trace_rows[l]) * K;
      out.route_ids[l].assign(h_route_ids_ + slot, h_route_ids_ + slot + n);
      out.route_weights[l].assign(h_route_weights_ + slot, h_route_weights_ + slot + n);
    }
  }
  join_comb();  // never pending here (every site precedes its update); a capture must not end forked
  return out;
}

Dsv41Model::Outputs Dsv41Model::forward(const std::vector<int64_t>& token_ids, bool capture_layers,
                                        const std::vector<std::vector<uint16_t>>* teacher,
                                        const std::vector<std::vector<float>>* teacher_pre) {
  const int T = static_cast<int>(token_ids.size());
  if (T <= 0) throw std::invalid_argument("forward: empty token batch");
  if (teacher && !capture_layers) throw std::invalid_argument("forward: a teacher-forced walk captures its layers");
  if (teacher && teacher->size() + 1 < static_cast<size_t>(cfg_.num_hidden_layers))
    throw std::invalid_argument("forward: the teacher covers fewer layers than the model");
  if (teacher_pre && (!teacher || teacher_pre->size() < teacher->size()))
    throw std::invalid_argument("forward: the teacher's pre coefficients must match its streams");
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
  debug_teacher_ = teacher;
  debug_teacher_pre_ = teacher_pre;
  Outputs out;
  try {
    out = run_rows(run);
  } catch (...) {
    debug_teacher_ = nullptr;
    debug_teacher_pre_ = nullptr;
    throw;
  }
  debug_teacher_ = nullptr;
  debug_teacher_pre_ = nullptr;
  session_close(0);
  return out;
}

}  // namespace dgpp
