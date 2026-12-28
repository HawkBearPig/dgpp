#include "models/ergo/forward.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/log.hpp"
#include "kernels/ergo.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_moe_rows.hpp"
#include "kernels/dflash2.hpp"
#include "kernels/kernels.hpp"
#include "kernels/mma_gemv.hpp"
#include "models/ergo/dspark.hpp"

namespace dgpp {
namespace {

bool pack_head(const ErgoConfig& cfg) {
  return cfg.exact_top && Bf12Companions::enabled() && cfg.hidden_size % kBf12Super == 0;
}

// DSpark can reuse the target head. Keep the same logits path for
// drafts, ordinary decode and packed verification rows.
void project_ergo_logits(const ErgoGlobalsResident& globals, const Bf12Matrix& packed, const ErgoGemmWorkspace& gw,
                         const uint16_t* hidden, float* logits, int rows, int hidden_size, cudaStream_t stream) {
  const int vocab = globals.lm_vocab_count;
  if (packed.packed) {
    // The pipelined form preserves the unsplit BF16 accumulation chain.
    // Diagnostic forwards can ask for more than a decode batch of logits.
    for (int i = 0; i < rows; i += kMmaGemvMaxRows) {
      const MmaBf12Problem p{hidden + static_cast<size_t>(i) * hidden_size, packed,
                             logits + static_cast<size_t>(i) * vocab};
      launch_mma_gemv_bf12_multi(&p, 1, true, hidden_size, std::min(rows - i, kMmaGemvMaxRows), hidden_size, stream);
    }
  } else if (globals.bf16_head) {
    launch_mma_gemv_bf16_f32(hidden, hidden_size, globals.bf16_head, logits, rows, vocab, hidden_size, vocab, stream);
  } else {
    launch_exl3_gemm_f32(hidden, hidden_size, globals.lm_head, logits, rows, vocab, hidden_size, vocab,
                         stream, gw.ws, gw.bytes);
  }
}

template <class T>
T* dev_alloc(size_t n) {
  T* p = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}

template <class T>
T* pinned_alloc(size_t n) {
  T* p = nullptr;
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&p), std::max<size_t>(n, 1) * sizeof(T), cudaHostAllocMapped));
  return p;
}

int64_t round_to_blocks(int64_t tokens, int block) { return (tokens + block - 1) / block * block; }

// draft: the DSpark draft's config, or null. Its layers' planes follow the
// full layers' and ride the same block table, so sharing, copying and the
// cold tier cover them with the target's.
KvPoolShape pool_shape(const ErgoConfig& cfg, int local_kv_heads, int max_requests, int64_t cache_tokens,
                           const DFlash2Config* draft, int world, LatentFormat format) {
  if (format != LatentFormat::kBf16 && format != LatentFormat::kFp8)
    throw std::invalid_argument(std::string("ErgoModel: the K/V format ") + latent_format_name(format) +
                                " is not implemented (bf16 or fp8)");
  KvPoolShape shape;
  shape.kv_heads.assign(static_cast<size_t>(cfg.num_full_layers()), local_kv_heads);
  if (draft) {
    if (draft->head_dim != kErgoHeadDim)
      throw std::invalid_argument("ErgoModel: the draft's head width differs from the pool's");
    // The draft's key/value heads follow the target's split: the same count
    // goes out by the same rule, so a rank's share of one is its share of
    // the other (also when the world does not divide them).
    if (draft->num_key_value_heads % world != 0 &&
        draft->num_key_value_heads != cfg.num_key_value_heads)
      throw std::invalid_argument(
          "ErgoModel: an uneven world needs a draft with the target's key/value head count");
    shape.kv_heads.insert(
        shape.kv_heads.end(), static_cast<size_t>(draft->num_hidden_layers),
        local_kv_heads > 0 && draft->num_key_value_heads % world == 0 ? draft->local_kv_heads(world) : local_kv_heads);
    // The drafter's kernels read and write bf16 rows.
    shape.bf16_tail_layers = draft->num_hidden_layers;
  }
  shape.k_dim = kErgoHeadDim;
  shape.v_dim = kErgoHeadDim;
  shape.block_tokens = 64;
  shape.max_requests = max_requests;
  shape.token_slots = cache_tokens;
  shape.format = format;
  return shape;
}

// The draft's config when a directory names one.
std::unique_ptr<DFlash2Config> draft_config(const std::string& draft_dir) {
  if (draft_dir.empty()) return nullptr;
  return std::make_unique<DFlash2Config>(ergo_dspark_config_file(draft_dir + "/config.json"));
}

void check_shape(const ErgoConfig& cfg, int max_tokens, int max_requests, bool mtp, int decode_rows, const char* who) {
  const std::string w(who);
  if (mtp)
    throw std::invalid_argument(w + ": the family has no MTP block (engine.mtp must be off; the draft is "
                                    "engine.dflash_model)");
  if (max_tokens <= 0) throw std::invalid_argument(w + ": max_tokens must be positive");
  if (max_requests <= 0 || max_requests > kPickMaxRequests)
    throw std::invalid_argument(w + ": max_requests must be in [1, kPickMaxRequests]");
  if (decode_rows > ErgoModel::decode_rows_cap())
    throw std::invalid_argument(w + ": decode_rows exceeds the family's limit of " +
                                std::to_string(ErgoModel::decode_rows_cap()));
  if (cfg.num_full_layers() < 1)
    throw std::invalid_argument(w + ": a stack with no full-attention layer is not implemented (the paged pool is "
                                    "the full layers')");
  if (cfg.eos_token_ids.empty()) throw std::invalid_argument(w + ": the config names no EOS token");
}

}  // namespace

KvWindowShape ErgoModel::window_shape(const ErgoConfig& cfg, int local_kv_heads, int max_requests, int64_t context,
                                        int max_tokens) {
  KvWindowShape s;
  s.layers = cfg.num_sliding_layers();
  s.kv_heads = local_kv_heads;
  s.head_dim = cfg.head_dim;
  s.block_tokens = kBlockTokens;
  s.max_requests = max_requests;
  s.max_context = context;
  s.window = cfg.local_attention_window;
  s.max_rows = ErgoAttentionLayer::walk_rows(max_tokens);  // an attention walk's part
  return s;
}

// The streaming GEMM's workspace for the widest dense site.
size_t ErgoModel::gemm_ws_bytes(const ErgoConfig& cfg, const ErgoLocalGeometry& geo) {
  if (geo.ep_only) return 0;
  const int H = cfg.hidden_size;
  const int Q = geo.local_heads * cfg.head_dim;
  const int qkv = (geo.local_heads + 2 * geo.local_kv_heads) * cfg.head_dim;
  size_t bytes = std::max({exl3_gemm_ws_bytes_for(qkv, H), exl3_gemm_ws_bytes_for(H, Q),
                           exl3_gemm_ws_bytes_for(geo.lm_vocab_count, H)});
  if (cfg.num_dense_blocks > 0) {
    const int I = static_cast<int>(geo.local_dense_inter);
    bytes = std::max({bytes, exl3_gemm_ws_bytes_for(I, H), exl3_gemm_ws_bytes_for(H, I)});
  }
  return bytes;
}

void ErgoModel::set_prefill_chunk_tokens(int tokens) {
  if (tokens < kPrefillChunkTokens || tokens > max_prefill_chunk_tokens() || tokens % kPrefillChunkTokens != 0)
    throw std::invalid_argument("ErgoModel: the prefill chunk is a multiple of " + std::to_string(kPrefillChunkTokens) +
                                " tokens up to " + std::to_string(max_prefill_chunk_tokens()) + ", got " +
                                std::to_string(tokens));
  prefill_chunk_tokens_ = tokens;
}

ErgoModel::ErgoModel(const ErgoConfig& cfg, const std::string& checkpoint_dir, int max_tokens,
                     int64_t max_cache_tokens, ErgoResidency residency, BoundaryReducer* boundary, int tp_rank,
                     int tp_world, int max_requests, bool mtp, int decode_rows, bool serving_logits,
                     const std::string& draft_dir, LatentFormat kv_format, bool draft_fp8)
    : cfg_(cfg),
      loader_(cfg, checkpoint_dir, tp_rank, tp_world, residency,
              tp_world > 1 ? ErgoHeadSharding::VocabSharded : ErgoHeadSharding::Full) {
  check_shape(cfg_, max_tokens, max_requests, mtp, decode_rows, "ErgoModel");
  if ((tp_world > 1) != (boundary != nullptr))
    throw std::invalid_argument("ErgoModel: a boundary reducer is required exactly when tp_world > 1");
  init_stream();
  if (boundary) boundary->bind_stream(stream_);  // the stream-ordered reducer's stream
  loader_.set_reader_stream(stream_);
  const int H = cfg_.hidden_size;
  globals_ = loader_.load_globals();
  // Pack before loading the layers, while there is room for the host
  // encoder. Keep the original grant if the matrix doesn't compress.
  if (globals_.bf16_head && pack_head(cfg_)) {
    packed_head_ = head_storage_.pack_single(globals_.bf16_head, globals_.lm_vocab_count, H, stream_);
    if (packed_head_.packed) {
      const size_t released = loader_.release_packed(-1, globals_.bf16_head);
      if (released) globals_.bf16_head = nullptr;
      DGPP_LOG_INFO("ergo rank {}: lossless bf12 head, {} packed bytes, {} bf16 bytes released", tp_rank,
                    head_storage_.packed_bytes(), released);
    }
  }
  // A resident stack is whole before any cache exists: the loader's
  // staging mirror and the shard mappings go back first, so the caches
  // take their place instead of standing beside them.
  if (residency == ErgoResidency::Resident) {
    for (int l = 0; l < cfg_.num_hidden_layers; ++l) (void)loader_.load_layer(l);
    loader_.release_sources();
  }
  log_memory_ledger(std::format("ergo rank {} with its weights", rank_));
  {
    SessionParams sp;
    sp.max_tokens = max_tokens;
    sp.max_cache_tokens = round_to_blocks(std::max<int64_t>(max_cache_tokens, max_tokens), kBlockTokens);
    sp.rank = tp_rank;
    sp.world = tp_world;
    sp.boundary = boundary;
    sp.max_requests = max_requests;
    sp.decode_rows = decode_rows;
    sp.logits_rows = compact_logits_rows(serving_logits, decode_rows, max_requests);
    sp.mtp = false;
    sp.vocab_size = cfg_.vocab_size;
    sp.hidden = H;
    sp.lm_vocab_begin = globals_.lm_vocab_begin;
    sp.lm_vocab_count = globals_.lm_vocab_count;
    sp.max_position_embeddings = cfg_.max_position_embeddings;
    sp.block_tokens = kBlockTokens;
    sp.snapshot_align = 1;
    sp.draft_width = H;
    sp.eos = static_cast<int32_t>(cfg_.eos_token_ids[0]);
    init_session(sp);
  }
  const ErgoLocalGeometry& geo = loader_.geometry();
  tp_world_ = geo.tp_world;
  ep_only_ = geo.ep_only;
  gw_.bytes = gemm_ws_bytes(cfg_, geo);
  if (gw_.bytes > 0) {
    gw_.ws = dev_alloc<char>(gw_.bytes);
    DGPP_CUDA_OK(cudaMemset(gw_.ws, 0, gw_.bytes));
  }

  const std::unique_ptr<DFlash2Config> draft = draft_config(draft_dir);
  draft_planes_ = draft ? draft->num_hidden_layers : 0;
  pool_.init(pool_shape(cfg_, geo.local_kv_heads, max_requests_, max_cache_tokens_, draft.get(), tp_world_, kv_format));
  if (!ep_only_ && cfg_.num_sliding_layers() > 0) {
    const KvWindowShape ws = window_shape(cfg_, geo.local_kv_heads, max_requests_, max_context_, max_tokens_);
    window_.init(ws);
    snapshot_bytes_ = KvWindowCache::snapshot_bytes(ws);
  }
  log_memory_ledger(std::format("ergo rank {} with its key/value pool and windows", rank_));
  const size_t M = static_cast<size_t>(max_tokens_);
  const size_t R = static_cast<size_t>(cfg_.num_experts_per_tok) + 1;
  resid_ = dev_alloc<float>(M * H);
  x_ = dev_alloc<uint16_t>(M * H);
  y_ = dev_alloc<uint16_t>(M * H);
  if (cfg_.num_moe_layers() > 0) {
    if (geo.down_by_rows) {
      // The activation exchange: this rank's columns of the route rows, and
      // the three gathers' units with room for a dealt layout's spare ones.
      const size_t W = static_cast<size_t>(world_), cols = static_cast<size_t>(geo.local_out);
      const ErgoExchangeLayout xl = ErgoExchangeLayout::from_config(cfg_, world_);
      const size_t act_unit = static_cast<size_t>(xl.act_unit),
                   out_unit = static_cast<size_t>(xl.out_unit);
      const size_t sq_unit = static_cast<size_t>(ergo_square_unit_elems(cfg_.num_experts_per_tok));
      routes_ = dev_alloc<uint16_t>(M * R * cols);
      act_map_.cap = static_cast<int>(gather_units_cap(W, M, act_unit));
      out_map_.cap = static_cast<int>(gather_units_cap(W, M, out_unit));
      packet_map_.cap = static_cast<int>(gather_units_cap(W, M, kErgoPacketElems));
      const ExchangeWire wire = exchange_wire(M, W, H, act_unit, out_unit);
      act_wire_ = dev_alloc<uint16_t>(wire.act_elems);
      // A layer's activation pieces are spent once its down projections have
      // their rows, before its combine writes a column: the columns' units
      // take the pieces' place.
      out_wire_ = wire.out_shares ? act_wire_ : dev_alloc<uint16_t>(wire.out_elems);
      squares_ = dev_alloc<uint16_t>(W * M * sq_unit);
      DGPP_CUDA_OK(cudaMemset(act_wire_, 0, wire.act_elems * 2));
      if (!wire.out_shares) DGPP_CUDA_OK(cudaMemset(out_wire_, 0, wire.out_elems * 2));
      DGPP_CUDA_OK(cudaMemset(squares_, 0, W * M * sq_unit * 2));
      // The embedding's terms are folded before the first layer runs.
      if (wire.terms_share) terms_ = act_wire_;
      for (GatherMap* m : {&act_map_, &out_map_, &packet_map_}) {
        m->d = dev_alloc<int32_t>(W * M);
        m->h = pinned_alloc<int32_t>(W * M);
      }
    } else if (geo.expert_parallel) {
      const size_t route_rows = std::max(M * static_cast<size_t>(cfg_.num_experts_per_tok),
                                         std::min<size_t>(M, ErgoMoeLayer::kGroupTokens) * R);
      routes_ = dev_alloc<uint16_t>(route_rows * H);
      ep_buf_ = dev_alloc<uint16_t>(2 * M * H);
    } else {
      routes_ = dev_alloc<uint16_t>(M * R * H);
    }
  }
  // The boundary windows' budget (engine.l2_prefetch_boundary_window_mib).
  const auto& windows = l2_prefetch_settings();
  set_prefetch_windows(prefetch_.boundary_rate(), windows.ffn_rate.value_or(prefetch_.boundary_rate()),
                       prefetch_.layer_rate(), windows.boundary_window_bytes);
  {
    int device = 0;
    cudaDeviceProp prop{};
    DGPP_CUDA_OK(cudaGetDevice(&device));
    DGPP_CUDA_OK(cudaGetDeviceProperties(&prop, device));
    l2_bytes_ = static_cast<size_t>(prop.l2CacheSize);
  }
  if (world_ > 1 && terms_ == nullptr) terms_ = dev_alloc<uint16_t>(M * 3 * H);
  if (world_ > 1 && cfg_.num_moe_layers() > 0 && !geo.expert_parallel) {
    d_owned_ = dev_alloc<int32_t>(M);
    DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_owned_), M * sizeof(int32_t), cudaHostAllocDefault));
  }
  rope_ = dev_alloc<float>(M * kErgoHeadDim);
  {
    float inv[kErgoHeadDim / 2];
    ergo_rope_inv_freq(cfg_.rope_theta, inv);
    d_inv_freq_ = dev_alloc<float>(kErgoHeadDim / 2);
    DGPP_CUDA_OK(cudaMemcpy(d_inv_freq_, inv, sizeof(inv), cudaMemcpyHostToDevice));
  }
  if (cfg_.num_moe_layers() > 0) {
    const size_t tables = residency == ErgoResidency::Resident ? static_cast<size_t>(cfg_.num_moe_layers()) : 1;
    const size_t entries = ErgoMoeLayer::view_entries(cfg_.num_experts);
    d_views_ = dev_alloc<MoeExpertView>(tables * entries);
    h_views_ = pinned_alloc<MoeExpertView>(tables * entries);
    views_ready_.assign(tables, 0);
    const size_t layers = static_cast<size_t>(cfg_.num_moe_layers());
    const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
    h_route_ids_ = pinned_alloc<int32_t>(layers * M * K);
    h_route_weights_ = pinned_alloc<float>(layers * M * K);
  }
  build_layer_objects();
  if (geo.expert_parallel && geo.tp_world < geo.world)
    DGPP_LOG_INFO("ergo rank {}: hybrid EP={} ({} TP+EP + {} ep_only, role={}, experts [{}, {}))",
                  rank_, geo.world, geo.tp_world, geo.world - geo.tp_world,
                  geo.ep_only ? "ep_only" : "tp+ep",
                  geo.expert_begin, geo.expert_begin + geo.expert_count);
  log_memory_ledger(std::format("ergo rank {} with its activations and layer objects", rank_));
  if (draft) {
    DFlash2Host host;
    host.hidden = H;
    host.num_target_layers = cfg_.num_hidden_layers;
    host.target_vocab = cfg_.vocab_size;
    host.rank = tp_rank;
    host.world = tp_world;
    host.tp_world = tp_world_;
    host.zero_contributor = ep_only_;
    host.stream = stream_;
    host.max_requests = max_requests_;
    host.max_tokens = max_tokens_;
    host.max_decode_rows = max_decode_rows_;
    host.max_context = static_cast<int>(max_context_);
    host.position_limit = cfg_.max_position_embeddings;
    host.session_pos = d_session_pos_;
    host.decode_tokens = d_tokens_;
    const KvCache first = pool_.view(0);
    host.device_tables = first.block_tables;
    host.total_blocks = first.blocks_per_request;
    host.block_tokens = kBlockTokens;
    host.ensure_request_blocks = [this](int req, int64_t pos, cudaStream_t st) {
      return pool_.ensure_request_blocks(req, pos, st);
    };
    host.session_position = [this](int req) { return session_position(req); };
    host.embed_rows = [this](const int64_t* tokens, uint16_t* out, int rows, bool capture) {
      draft_embed(tokens, out, rows, capture);
    };
    host.gemm_rows = [](int, bool) {};
    host.boundary = [this] { return boundary_; };
    if (ep_only_) {
      host.vocab_count = 0;
      host.vocab_begin = 0;
      host.plane = [](int) { return DFlash2Host::Plane{}; };
      host.head = [](const uint16_t*, float*, int) {};
      df_.init(host, *draft, load_ergo_dspark_ep_only(*draft, draft_dir, stream_));
      DGPP_LOG_INFO("ergo rank {}: DSpark draft {} (ep-only zero-contributor, {} layers, {} proposals a pass)", rank_,
                    draft_dir, draft->num_hidden_layers, draft->drafts());
    } else {
      const auto [draft_row0, draft_rows] = draft->head_slice(tp_rank, tp_world_);
      host.vocab_count = draft_rows;
      host.vocab_begin = draft_row0;
      host.plane = [this](int l) {
        const KvCache v = pool_.view(cfg_.num_full_layers() + l);
        return DFlash2Host::Plane{v.k_cache, v.v_cache};
      };
      draft_ws_ = dev_alloc<char>(kDraftWorkspaceBytes);
      DGPP_CUDA_OK(cudaMemset(draft_ws_, 0, kDraftWorkspaceBytes));
      host.gemm_ws = draft_ws_;
      host.gemm_ws_bytes = kDraftWorkspaceBytes;
      if (draft->exl3_pack()) {
        // An EXL3 pack's products are the workspace's only writers: no other
        // product of the draft runs beside them.
        const int W = tp_world_;
        const DFlash2Config::TpSlice sl = draft->tp_slice(tp_rank, W);
        const int Q = sl.heads * draft->head_dim, KV = sl.kv_heads * draft->head_dim, I = sl.inter;
        size_t need = std::max({exl3_gemm_ws_bytes_for(Q + 2 * KV, H), exl3_gemm_ws_bytes_for(2 * KV, H),
                                exl3_gemm_ws_bytes_for(H, Q), exl3_gemm_ws_bytes_for(I, H), exl3_gemm_ws_bytes_for(H, I),
                                exl3_gemm_ws_bytes_for(W > 1 && H % (W * kExl3Block) == 0 ? H / W : H, H)});
        if (draft->own_head()) need = std::max(need, exl3_gemm_ws_bytes_for(draft_rows, H));
        if (need > kDraftWorkspaceBytes)
          throw std::invalid_argument("ErgoModel: the draft pack's products need a larger draft workspace");
        host.exl3_ws = draft_ws_;
        host.exl3_ws_bytes = kDraftWorkspaceBytes;
      }
      host.head = [this](const uint16_t* hidden, float* out, int rows) {
        project_ergo_logits(globals_, packed_head_, gw_, hidden, out, rows, cfg_.hidden_size, stream_);
      };
      df_.init(host, *draft,
               load_ergo_dspark(*draft, draft_dir, stream_, tp_rank, tp_world_, draft_fp8, draft_row0,
                                tp_world_ > 1 ? draft_rows : 0));
      DGPP_LOG_INFO(
          "ergo rank {}: DSpark draft {} ({} layers, {} proposals a pass, taps after {} target layers, {} weights)",
          rank_, draft_dir, draft->num_hidden_layers, draft->drafts(), draft->target_layer_ids.size(),
          draft->exl3_pack() ? (draft->own_head() ? "exl3 weights and head" : "exl3") : draft_fp8 ? "fp8" : "bf16");
    }
    log_memory_ledger(std::format("ergo rank {} with its draft", rank_));
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
}

ErgoModel::~ErgoModel() {
  cudaFree(gw_.ws);
  cudaFree(draft_ws_);
  cudaFree(resid_);
  cudaFree(x_);
  cudaFree(y_);
  cudaFree(routes_);
  cudaFree(ep_buf_);
  if (out_wire_ != act_wire_) cudaFree(out_wire_);
  if (terms_ != act_wire_) cudaFree(terms_);
  cudaFree(act_wire_);
  cudaFree(squares_);
  for (GatherMap* m : {&act_map_, &out_map_, &packet_map_}) {
    cudaFree(m->d);
    cudaFreeHost(m->h);
  }
  cudaFree(d_owned_);
  cudaFreeHost(h_owned_);
  cudaFree(rope_);
  cudaFree(d_inv_freq_);
  cudaFree(d_views_);
  cudaFreeHost(h_views_);
  cudaFreeHost(h_route_ids_);
  cudaFreeHost(h_route_weights_);
}

void ErgoModel::build_layer_objects() {
  const ErgoLocalGeometry& geo = loader_.geometry();
  if (geo.local_heads > 0) {
    attn_ = std::make_unique<ErgoAttentionLayer>(cfg_, geo.local_heads, geo.local_kv_heads, gw_, max_tokens_,
                                                 max_decode_rows_, n_split_);
    attn_->set_prefetcher(&prefetch_);
  }
  if (cfg_.num_dense_blocks > 0 && geo.local_dense_inter > 0)
    dense_ = std::make_unique<ErgoDenseMlp>(cfg_, geo.local_dense_inter, gw_, max_tokens_);
  if (cfg_.num_moe_layers() > 0) moe_ = std::make_unique<ErgoMoeLayer>(cfg_, geo, max_tokens_);
}

// The exchange's wire buffers: the activation pieces' units are the
// largest and idle outside a layer's up projections, their gather and the
// rotation behind it.
ErgoModel::ExchangeWire ErgoModel::exchange_wire(size_t M, size_t W, size_t H, size_t act_unit, size_t cols) {
  ExchangeWire wire;
  wire.act_elems = gather_units_cap(W, M, act_unit) * act_unit;
  wire.out_elems = gather_units_cap(W, M, cols) * cols;
  wire.out_shares = wire.out_elems <= wire.act_elems;
  wire.terms_share = W > 1 && M * 3 * H <= wire.act_elems;
  return wire;
}

size_t ErgoModel::session_snapshot_bytes(const ErgoConfig& cfg, int tp_world, bool) {
  if (cfg.num_sliding_layers() == 0) return kSnapshotStamp;
  const int tw = ergo_tp_world(cfg, std::max(tp_world, 1), expert_parallel());
  return KvWindowCache::snapshot_bytes(window_shape(
      cfg, (cfg.num_key_value_heads + tw - 1) / tw, 1,
      kBlockTokens, 1));
}

size_t ErgoModel::kv_block_bytes_static(const ErgoConfig& cfg, int tp_rank, int tp_world,
                                        const std::string& draft_dir, LatentFormat kv_format) {
  const ErgoHeadSharding head = tp_world > 1 ? ErgoHeadSharding::VocabSharded : ErgoHeadSharding::Full;
  const ErgoLocalGeometry geo = ErgoLocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const std::unique_ptr<DFlash2Config> draft = draft_config(draft_dir);
  const auto bytes = [&](int64_t tokens) {
    const KvPoolShape shape = pool_shape(cfg, geo.local_kv_heads, 1, tokens, draft.get(), geo.tp_world, kv_format);
    return KvPool::cache_bytes(shape) - PagedBlockTable::table_bytes(1, tokens / kBlockTokens);
  };
  return bytes(2 * kBlockTokens) - bytes(kBlockTokens);
}

ErgoModel::MemoryPlan ErgoModel::plan_memory(const ErgoConfig& cfg, int max_tokens, int64_t max_cache_tokens,
                                             int tp_rank, int tp_world, ErgoResidency residency, int max_requests,
                                             bool mtp, int decode_rows, bool serving_logits,
                                             const std::string& draft_dir, LatentFormat kv_format, bool draft_fp8) {
  check_shape(cfg, max_tokens, max_requests, mtp, decode_rows, "plan_memory");
  const std::unique_ptr<DFlash2Config> draft = draft_config(draft_dir);
  const int rows = std::max({kDecodeRows, decode_rows, max_requests});
  const ErgoHeadSharding head = tp_world > 1 ? ErgoHeadSharding::VocabSharded : ErgoHeadSharding::Full;
  const ErgoLocalGeometry geo = ErgoLocalGeometry::from_config(cfg, tp_rank, tp_world, head);
  const int64_t cache_tokens = round_to_blocks(std::max<int64_t>(max_cache_tokens, max_tokens), kBlockTokens);
  MemoryPlan plan;
  plan.context_tokens = std::min<int64_t>(cache_tokens, cfg.max_position_embeddings);
  const size_t M = static_cast<size_t>(max_tokens);
  const size_t H = static_cast<size_t>(cfg.hidden_size);
  const size_t V = static_cast<size_t>(geo.lm_vocab_count);
  const size_t R = static_cast<size_t>(cfg.num_experts_per_tok) + 1;
  const int n_split = ErgoAttentionLayer::default_decode_splits();

  size_t staging = 0;
  if (residency == ErgoResidency::Resident) {
    plan.add("model weights (resident)", ErgoLayerStream::resident_bytes(cfg, tp_rank, tp_world, head, false));
    staging = ErgoLayerStream::staging_plan_bytes(cfg, tp_rank, tp_world, head, false);
  } else {
    size_t largest = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l)
      largest = std::max(largest, ErgoLayerStream::layer_bytes(cfg, l, tp_rank, tp_world));
    plan.add("model weights (one streamed layer + globals)",
             largest + ErgoLayerStream::globals_bytes(cfg, tp_rank, tp_world, head));
  }
  // In bf12-only residency the original grant covers either the packed
  // head or a matrix kept raw. Streaming loaders retain the raw grant.
  if (pack_head(cfg) && (residency != ErgoResidency::Resident || !Bf12Companions::packed_only()))
    plan.add("lossless bf12 output head", Bf12Companions::planned_bytes(V, H));
  const size_t before_caches = plan.total_bytes();
  plan.add("streaming GEMM workspace", gemm_ws_bytes(cfg, geo));
  plan.add(kv_format == LatentFormat::kFp8 ? "kv cache pool (K/V fp8 rows, the full layers)"
                                           : "kv cache pool (K/V bf16, the full layers)",
           KvPool::cache_bytes(pool_shape(cfg, geo.local_kv_heads, max_requests, cache_tokens, draft.get(),
                                          geo.tp_world, kv_format)));
  if (!geo.ep_only && cfg.num_sliding_layers() > 0)
    plan.add("window caches (K/V bf16, the sliding layers)",
             KvWindowCache::cache_bytes(
                 window_shape(cfg, geo.local_kv_heads, max_requests, plan.context_tokens, max_tokens)));
  {
    size_t core_dev = 0, core_pin = 0;
    session_core_plan_bytes(max_tokens, max_requests, cfg.hidden_size, static_cast<int>(V), false, cfg.hidden_size,
                            &core_dev, &core_pin, rows, serving_logits);
    const size_t moe_layers = static_cast<size_t>(cfg.num_moe_layers());
    const size_t K = static_cast<size_t>(cfg.num_experts_per_tok);
    size_t dev = core_dev + M * H * 4 + 2 * M * H * 2 + M * kErgoHeadDim * 4 + (kErgoHeadDim / 2) * 4;
    bool terms_own = true;
    if (moe_layers > 0 && geo.down_by_rows) {
      // The activation exchange: the route rows' columns here, and the gathers' units and tables.
      const size_t W = static_cast<size_t>(tp_world), cols = static_cast<size_t>(geo.local_out);
      const ErgoExchangeLayout xl = ErgoExchangeLayout::from_config(cfg, tp_world);
      const size_t act_unit = static_cast<size_t>(xl.act_unit);
      const size_t sq_unit = static_cast<size_t>(ergo_square_unit_elems(cfg.num_experts_per_tok));
      const ExchangeWire wire = exchange_wire(M, W, H, act_unit, static_cast<size_t>(xl.out_unit));
      dev += M * R * cols * 2 + wire.act_elems * 2 + (wire.out_shares ? 0 : wire.out_elems * 2) + W * M * sq_unit * 2 +
             3 * W * M * 4;
      core_pin += 3 * W * M * 4;
      terms_own = !wire.terms_share;
    } else if (moe_layers > 0 && geo.expert_parallel) {
      const size_t route_rows = std::max(M * K, std::min<size_t>(M, ErgoMoeLayer::kGroupTokens) * R);
      dev += route_rows * H * 2 + 2 * M * H * 2;
    } else if (moe_layers > 0) {
      dev += M * R * H * 2;
    }
    if (tp_world > 1 && terms_own) dev += M * 3 * H * 2;
    plan.add("activations (session core, residual, branch io, route rows)", dev, core_pin + moe_layers * M * K * 8);
  }
  {
    size_t layers = ErgoAttentionLayer::scratch_bytes(cfg, geo.local_heads, geo.local_kv_heads, max_tokens, rows,
                                                      n_split);
    if (cfg.num_dense_blocks > 0) layers += ErgoDenseMlp::scratch_bytes(geo.local_dense_inter, max_tokens);
    plan.add("layer objects (attention, dense MLP)", layers);
    if (cfg.num_moe_layers() > 0) {
      const size_t tables = residency == ErgoResidency::Resident ? static_cast<size_t>(cfg.num_moe_layers()) : 1;
      const size_t views = tables * ErgoMoeLayer::view_entries(cfg.num_experts) * sizeof(MoeExpertView);
      plan.add("moe scratch (routes, slot rows, expert tables)",
               ErgoMoeLayer::scratch_bytes(cfg, geo, max_tokens) + views, views);
    }
  }
  if (draft) {
    std::vector<std::pair<std::string, size_t>> entries;
    if (geo.ep_only) {
      DFlash2Drafter::plan_entries(*draft, geo.tp_world, decode_rows, max_tokens, max_requests, 0, false, &entries,
                                   ergo_dspark_ep_only_weights_bytes(*draft), false, tp_world,
                                   /*zero_contributor=*/true);
      for (const auto& [name, bytes] : entries) plan.add(name, bytes);
    } else {
      DFlash2Drafter::plan_entries(
          *draft, geo.tp_world, decode_rows, max_tokens, max_requests,
          draft->head_slice(tp_rank, geo.tp_world).second, false, &entries,
          ergo_dspark_weights_bytes(*draft, geo.tp_world, draft_fp8, tp_rank), false, tp_world, /*zero_contributor=*/false);
      for (const auto& [name, bytes] : entries) plan.add(name, bytes);
      plan.add("draft product workspace", kDraftWorkspaceBytes);
    }
  }
  // The staging mirror is released before the caches are allocated (the
  // constructor): only what it holds beyond them is a peak of its own.
  if (staging > 0) {
    const size_t later = plan.total_bytes() - before_caches;
    plan.add("loader staging beyond the caches that replace it (pinned host, transient)", 0,
             staging > later ? staging - later : 0);
  }
  return plan;
}

// The state every row walk starts from on a fresh request: no blocks (the
// K/V rows are written before any row reads them, in the pool and in the
// rings alike).
void ErgoModel::reset_slot_state(int req) { pool_.release_request_blocks(req, stream_); }

void ErgoModel::write_state_snapshot(int req, uint8_t* dst, int spec_row) {
  if (ep_only_ || cfg_.num_sliding_layers() == 0) {
    DGPP_CUDA_OK(cudaMemsetAsync(dst, 0, kSnapshotStamp, stream_));
    return;
  }
  const int64_t pos = spec_row < 0 ? session_pos_[static_cast<size_t>(req)]
                                   : session_pos_[static_cast<size_t>(req)] - rows_after_for_snapshot_;
  window_.write_snapshot(req, pos, dst, stream_);
}

void ErgoModel::read_state_snapshot(int req, const uint8_t* src) {
  if (ep_only_ || cfg_.num_sliding_layers() == 0) return;
  window_.read_snapshot(req, src, stream_);
}

KvCache ErgoModel::cache_view(int layer) const {
  if (cfg_.is_sliding_layer(layer)) return window_.view(cfg_.sliding_ordinal(layer));
  return pool_.view(cfg_.full_ordinal(layer));
}

// A resident stack's table is written once per layer and read by every
// later walk and capture; a streaming stack rewrites its one table for the
// layer in hand (the loader's next load waits for this stream).
const MoeExpertView* ErgoModel::views_of(const ErgoLayerResident& r, bool capture) {
  const bool resident = loader_.residency() == ErgoResidency::Resident;
  const size_t slot = resident ? static_cast<size_t>(cfg_.moe_ordinal(r.layer)) : 0;
  const size_t entries = ErgoMoeLayer::view_entries(cfg_.num_experts);
  MoeExpertView* d = d_views_ + slot * entries;
  if (resident && views_ready_[slot]) return d;
  if (capture) throw std::logic_error("run_rows: a capture needs the layers' expert tables (graph_prepare)");
  MoeExpertView* h = h_views_ + slot * entries;
  ErgoMoeLayer::fill_views(r.moe_w, cfg_.num_experts, h);
  DGPP_CUDA_OK(cudaMemcpyAsync(d, h, entries * sizeof(MoeExpertView), cudaMemcpyHostToDevice, stream_));
  views_ready_[slot] = resident ? 1 : 0;
  return d;
}

// ---------------------------------------------------------------------------
// The row walk.
// ---------------------------------------------------------------------------
uint16_t* ErgoModel::stage(uint16_t* fallback, int rows, int width, bool capture) {
  if (!boundary_) return fallback;
  uint16_t* s = boundary_->stage(rows, width);
  if (s == nullptr && capture)
    throw std::runtime_error("run_rows: a capture fold does not fit the recorder's staged buffer");
  return s ? s : fallback;
}

void ErgoModel::fold(uint16_t* buf, int rows, int width, bool capture) {
  if (!boundary_) return;
  // The host-driven reducer folds after the producing kernels have
  // quiesced; the stream-ordered one launches the fold behind them.
  if (!capture && !boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  boundary_->reduce(buf, rows, width);
}

bool ErgoModel::fold_routes_owned(const ErgoMoeResident& w, uint16_t* routes, int T, bool capture, const int64_t* positions) {
  // The host-driven reducer's prefill folds only: a decode step's fold is
  // one latency collective, and a recorded pass stages its rows.
  if (!boundary_ || capture || boundary_->stream_ordered() || d_owned_ == nullptr || routes != routes_) return false;
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const size_t unit = static_cast<size_t>(moe_->routes_per_token()) * H;  // a token's rows
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  if (!boundary_->reduce_scatter(routes, T, unit)) return false;
  if (owned_for_ != T) {
    owned_count_ = 0;
    for (int t = 0; t < T; ++t)
      if (boundary_->owns_unit(t, T, unit)) h_owned_[owned_count_++] = t;
    owned_for_ = T;
    DGPP_LOG_INFO("ergo rank {}: MoE folds of {} tokens as a reduce-scatter, {} tokens combined here, then one row a token",
                  rank_, T, owned_count_);
    if (owned_count_ > 0)
      DGPP_CUDA_OK(cudaMemcpyAsync(d_owned_, h_owned_, static_cast<size_t>(owned_count_) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_));
  }
  // The other ranks' tokens stay zero here, so the fold of y_ adds zeros to
  // the owner's row: every rank ends with every token's row.
  DGPP_CUDA_OK(cudaMemsetAsync(y_, 0, static_cast<size_t>(T) * H * sizeof(uint16_t), stream_));
  moe_->enqueue_combine(w, routes, owned_count_, y_, stream_, d_owned_, positions);
  fold(y_, T, static_cast<int>(H), false);
  return true;
}

// ---------------------------------------------------------------------------
// The activation exchange (ErgoPlacement::down_by_rows).
// ---------------------------------------------------------------------------
// A dealt layout's spare units: the bus deals a segment's stripes among the
// ranks to within one stripe, so a rank reaches its T units a few stripes
// past world x T. Two megabytes of units cover eight stripes of a bulk slot.
int ErgoModel::gather_slack_units(size_t unit_elems) {
  return static_cast<int>((size_t{2} << 20) / (unit_elems * 2)) + 8;
}

// The bus splits each segment's stripes among the ranks in contiguous runs
// and gives the remainder to the lowest ranks. Where the world divides a
// segment's stripes every rank owns the same share and W x M units (and the
// slack) seat M a rank. Where it does not, the highest ranks own
// floor(S / W) of a segment's S stripes: the buffer holds the units that
// give such a rank M at the smallest pool the bus runs (16 stripes a
// segment; a larger pool needs fewer), and one more segment of the largest.
size_t ErgoModel::gather_units_cap(size_t W, size_t M, size_t unit_elems) {
  constexpr size_t kSegStripes = 16, kSegBytesMax = size_t{8} << 20;
  size_t units = W * M;
  size_t slack = static_cast<size_t>(gather_slack_units(unit_elems));
  const bool uneven = W > 1 && kSegStripes % W != 0;
  if (uneven) {
    const size_t share = std::max<size_t>(kSegStripes / W, 1);
    units = (M * kSegStripes + share - 1) / share;
  }
  // A last, short segment gives its few stripes to the lowest ranks: past
  // four ranks the slack above no longer covers the ranks it leaves out.
  if (uneven || W > 4) slack += kSegBytesMax / (unit_elems * 2);
  return units + slack;
}

const int32_t* ErgoModel::gather_layout(GatherMap& map, size_t unit_elems, int T, bool capture) {
  map.units = world_ * T;
  map.dealt = !capture && boundary_ && map.d && boundary_->gather_dealt(world_ * T, unit_elems);
  if (!map.dealt) return nullptr;
  if (map.built_for != T) {
    // Enough units that every rank owns T of them, each rank's tokens in
    // the order of its units.
    int units = world_ * T;
    std::vector<int> have(static_cast<size_t>(world_));
    for (int round = 0;; ++round) {
      if (units > map.cap || round > 64 || !boundary_->gather_dealt(units, unit_elems))
        throw std::runtime_error("ErgoModel: no gather layout gives every rank " + std::to_string(T) + " units");
      std::fill(have.begin(), have.end(), 0);
      for (int u = 0; u < units; ++u) {
        const int owner = boundary_->gather_owner(u, units, unit_elems, world_);
        if (owner < 0 || owner >= world_) throw std::logic_error("ErgoModel: a gather unit has no owner");
        int& n = have[static_cast<size_t>(owner)];
        if (n < T) map.h[static_cast<size_t>(owner) * max_tokens_ + n] = u;
        ++n;
      }
      const int least = *std::min_element(have.begin(), have.end());
      if (least >= T) break;
      units += (T - least) * world_;
    }
    DGPP_CUDA_OK(cudaMemcpyAsync(map.d, map.h, static_cast<size_t>(world_) * max_tokens_ * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream_));
    map.built_for = T;
    map.built_units = units;
    DGPP_LOG_INFO("ergo rank {}: a gather of {} tokens' units of {} bf16 as {} dealt units", rank_, T, unit_elems,
                  units);
  }
  map.units = map.built_units;
  return map.d;
}

void ErgoModel::gather(uint16_t* buf, const GatherMap& map, size_t unit_elems, int T, bool capture) {
  if (!boundary_) return;
  const size_t run = static_cast<size_t>(T) * unit_elems;
  if (capture) {
    // A recorded gather of the ranks' runs. A bus without one folds the
    // runs with zeros in the other ranks' places through the recorder's
    // staged buffer.
    if (boundary_->token_partition(buf, world_, static_cast<int>(run), /*gather=*/true)) return;
    uint16_t* staged = boundary_->stage(world_ * T, static_cast<int>(unit_elems));
    if (staged == nullptr) throw std::runtime_error("run_rows: a capture gather does not fit the recorder's staged buffer");
    ergo_gather_stage(buf, staged, run, world_, rank_, stream_);
    boundary_->reduce(staged, world_ * T, static_cast<int>(unit_elems));
    copy_rows_bf16(buf, staged, world_ * T, static_cast<int>(unit_elems), stream_);
    return;
  }
  if (map.dealt) {
    if (!boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
    if (!boundary_->all_gather(buf, map.units, unit_elems))
      throw std::logic_error("ErgoModel: the reducer dealt a gather's units and has no gather for them");
    return;
  }
  ergo_gather_stage(buf, buf, run, world_, rank_, stream_);
  fold(buf, world_ * T, static_cast<int>(unit_elems), false);
}

// A four-way prefill has 10240 squared ReLU values per rank and token.
// Reuse the upcoming down projection's route buffer for a smaller
// copy-only gather. All ranks agree on overflow before choosing either
// collective. The original activation pieces are intact for fallback.
bool ErgoModel::gather_sparse_activations(const int32_t* act_units, int tokens) {
  if (!act_units || world_ != 4 || tokens < 384 || cfg_.hidden_size != 8192 ||
      cfg_.num_experts_per_tok != 8 || moe_->act_unit_elems() != kErgoActWidth ||
      moe_->out_unit_elems() != 2048)
    return false;
  const int groups = (tokens + kErgoPacketRows - 1) / kErgoPacketRows;
  const int32_t* packet_units = gather_layout(packet_map_, kErgoPacketElems, groups, false);
  const size_t capacity = static_cast<size_t>(tokens) * moe_->routes_per_token() * moe_->out_unit_elems();
  if (!packet_units || static_cast<size_t>(packet_map_.units) * kErgoPacketElems > capacity) return false;
  // Keep the original stripe ownership. Only shorten the bytes sent
  // for each packet. Reuse the overflow vote for the global bound.
  ergo_packet_size(act_wire_, act_units, squares_, max_tokens_, tokens, rank_, stream_);
  fold(squares_, 1, 8, false);
  uint16_t votes[8];
  DGPP_CUDA_OK(cudaMemcpyAsync(votes, squares_, sizeof(votes), cudaMemcpyDeviceToHost, stream_));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  int width = 0;
  for (int r = 0; r < world_; ++r)
    width = std::max(width, static_cast<int>(bf16_bits_to_float(votes[2 * r])));
  if (width > kErgoPacketElems) return false;
  ergo_sparse_pack(act_wire_, act_units, routes_, packet_units, packet_map_.units, squares_, max_tokens_,
                   tokens, rank_, stream_, width);
  if (!boundary_->stream_ordered()) DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  if (!boundary_->all_gather_packed(routes_, packet_map_.units, kErgoPacketElems, width)) return false;
  ergo_sparse_unpack(routes_, packet_units, act_wire_, act_units, max_tokens_, tokens, rank_, stream_, width);
  return true;
}

// A MoE layer's branch: the ranks' activation pieces gathered, each rank's
// columns of the route rows, those rows' sums of squares gathered, the
// combine over the rank's columns, and the gathered columns merged into the residual.
void ErgoModel::enqueue_moe_exchange(const ErgoLayerResident& r, int T, const WalkRows& rows) {
  const int64_t* positions = rows.decode || (rows.run && rows.run->decode_spans) ? rows.pos : nullptr;
  const size_t act_unit = static_cast<size_t>(moe_->act_unit_elems());
  const size_t cols = static_cast<size_t>(moe_->out_unit_elems());  // a unit of the columns' gather
  const ErgoExchangeLayout& xl = moe_->exchange_layout();
  const MoeExpertView* views = views_of(r, rows.capture);
  const int32_t* act_units = gather_layout(act_map_, act_unit, T, rows.capture);
  moe_->enqueue_up_pieces(r.moe_w, views, x_, T, act_wire_, act_units, routes_, stream_, positions);
  if (rows.decode && prefetch_.enabled() && loader_.residency() == ErgoResidency::Resident) {
    // The first down run is the shared expert. Read it while the ranks
    // exchange their up projections, before the down kernel needs it.
    prefetch_.open_window(stream_, prefetch_window_bytes_, ffn_rate_);
    prefetch_matrix(r.moe_w.shared_down);
  }
  if (rows.capture || rows.decode || !gather_sparse_activations(act_units, T))
    gather(act_wire_, act_map_, act_unit, T, rows.capture);
  moe_->enqueue_down_cols(r.moe_w, views, T, act_wire_, act_units, routes_, squares_, stream_, positions);
  if (rows.decode) prefetch_attention_side(r.layer + 1);
  gather_layout(squares_map_, static_cast<size_t>(moe_->square_unit_elems()), T, rows.capture);
  gather(squares_, squares_map_, static_cast<size_t>(moe_->square_unit_elems()), T, rows.capture);
  const int32_t* out_units = gather_layout(out_map_, cols, T, rows.capture);
  moe_->enqueue_combine_cols(r.moe_w, routes_, squares_, T, out_wire_, out_units, stream_, positions);
  gather(out_wire_, out_map_, cols, T, rows.capture);
  if (world_ == 4 && cfg_.hidden_size == 8192 && cols == 2048 && xl.out_piece == 2048 && !xl.out_heavy_until) {
    ergo_branch_merge_cols4(out_wire_, out_units, max_tokens_, r.post_ffn_norm, r.ffn_gate.branch,
                            r.ffn_gate.residual, resid_, T, cfg_.rms_norm_eps, stream_);
    return;
  }
  ergo_place_cols(out_wire_, xl.out_unit, xl.out_piece, xl.out_heavy_until, cfg_.hidden_size,
                  out_units, max_tokens_, T, y_, stream_);
  ergo_branch_merge(y_, cfg_.hidden_size, r.post_ffn_norm, r.ffn_gate.branch, r.ffn_gate.residual, resid_, T,
                    cfg_.hidden_size, cfg_.rms_norm_eps, stream_);
}

// ---------------------------------------------------------------------------
// The boundary prefetch windows (bit-identical on or off).
// ---------------------------------------------------------------------------
void ErgoModel::set_layer_windows(bool on) { layer_windows_ = on; }

void ErgoModel::set_exl3_policy(Exl3MoePolicy policy) {
  if (!moe_) throw std::invalid_argument("EXL3 expert tuning requires MoE layers");
  moe_->set_exl3_policy(policy);
}

// The windows inside the attention layer. Beside the fused projection: the
// output projection. Beside the output projection: what prefetch_ffn_side
// names, which then has that projection's time and the fold's.
void ErgoModel::fill_layer_windows(const ErgoLayerResident& r, ErgoAttnWindows& w) {
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  const auto matrix = [](ErgoWindow& win, const Exl3Matrix& m) {
    win.add(m.tiles, m.tiles_bytes());
    win.add(m.suh, m.suh_bytes());
    win.add(m.svh, m.svh_bytes());
    win.budget += m.tiles_bytes() + m.suh_bytes() + m.svh_bytes();
  };
  // The output projection in two parts. While the fused projection runs,
  // its own matrix occupies the cache, so the first window takes what fits
  // beside it. The second follows that projection.
  const Exl3Matrix& o = r.attn.o_proj;
  const size_t qkv_bytes = 8 * H * 4 + r.attn.qkv.tiles_bytes() + r.attn.qkv.suh_bytes() + r.attn.qkv.svh_bytes();
  const size_t slack = size_t{1} << 20;
  const size_t room = l2_bytes_ > qkv_bytes + slack ? l2_bytes_ - qkv_bytes - slack : 0;
  const size_t first = std::min(o.tiles_bytes(), room) & ~size_t{4095};
  w.beside_qkv.rate = layer_rate_;
  w.beside_qkv.add(o.tiles, first);
  w.beside_qkv.budget = first;
  w.beside_attention.rate = layer_rate_;
  w.beside_attention.add(o.tiles + first, o.tiles_bytes() - first);
  w.beside_attention.add(o.suh, o.suh_bytes());
  w.beside_attention.add(o.svh, o.svh_bytes());
  w.beside_attention.budget = o.tiles_bytes() - first + o.suh_bytes() + o.svh_bytes();
  w.beside_output.rate = ffn_rate_;
  if (r.moe) {
    const size_t router_bytes = static_cast<size_t>(cfg_.num_experts) * H * 2;
    const size_t bias_bytes = static_cast<size_t>(cfg_.num_experts) * 4;
    w.beside_output.add(r.moe_w.router, router_bytes);
    w.beside_output.add(r.moe_w.router_bias, bias_bytes);
    w.beside_output.budget = router_bytes + bias_bytes;
    matrix(w.beside_output, r.moe_w.shared_up);
  } else {
    matrix(w.beside_output, r.dense.up);
  }
  w.beside_output.budget = std::min(w.beside_output.budget, prefetch_window_bytes_);
}

// The ranges go in the order the loader laid them in the layer's image, so
// neighbours merge into one launch.
void ErgoModel::prefetch_matrix(const Exl3Matrix& m) {
  if (m.tiles == nullptr) return;
  prefetch_.add(m.tiles, m.tiles_bytes());
  prefetch_.add(m.suh, m.suh_bytes());
  prefetch_.add(m.svh, m.svh_bytes());
}

// Beside the attention fold: what the chain reads behind it and can name
// ahead. The router, then the shared expert's up matrix, which a single
// row runs before its routed experts (they are not known before the router
// runs), or the dense layer's up matrix.
void ErgoModel::prefetch_ffn_side(const ErgoLayerResident& r) {
  if (!prefetch_.enabled()) return;
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  if (r.moe) {
    const ErgoMoeResident& m = r.moe_w;
    const size_t router_bytes = static_cast<size_t>(cfg_.num_experts) * H * 2;
    const size_t want = router_bytes + m.shared_up.tiles_bytes() + m.shared_up.suh_bytes() + m.shared_up.svh_bytes() +
                        static_cast<size_t>(cfg_.num_experts) * 4;
    prefetch_.open_window(stream_, std::min(prefetch_window_bytes_, want), ffn_rate_);
    prefetch_.add(m.router, router_bytes);
    prefetch_.add(m.router_bias, static_cast<size_t>(cfg_.num_experts) * 4);
    prefetch_matrix(m.shared_up);
  } else {
    if (r.dense.up.tiles == nullptr) return;
    prefetch_.open_window(stream_, prefetch_window_bytes_, ffn_rate_);
    prefetch_matrix(r.dense.up);
  }
}

// Beside the feed-forward fold (and the embedding's): the next layer's
// norms, gates and attention matrices, or the final norm and the head.
// Resident stacks only (load_layer is a lookup).
void ErgoModel::prefetch_attention_side(int layer) {
  if (!prefetch_.enabled()) return;
  const size_t H = static_cast<size_t>(cfg_.hidden_size);
  if (layer >= cfg_.num_hidden_layers) {
    prefetch_.open_window(stream_, prefetch_window_bytes_, attention_rate_);
    prefetch_.add(globals_.final_norm, H * 4);
    if (packed_head_.packed)
      prefetch_.add_isolated(packed_head_.packed, bf12_packed_bytes(packed_head_.n, packed_head_.k));
    else if (globals_.bf16_head)
      prefetch_.add(globals_.bf16_head, static_cast<size_t>(globals_.lm_vocab_count) * H * 2);
    else
      prefetch_matrix(globals_.lm_head);
    return;
  }
  if (loader_.residency() != ErgoResidency::Resident) return;
  const ErgoLayerResident& r = loader_.load_layer(layer);
  // With the layer's own windows on, this one stops at the fused projection:
  // the output projection has a window beside that projection.
  const size_t through_qkv = 8 * H * 4 + r.attn.qkv.tiles_bytes() + r.attn.qkv.suh_bytes() + r.attn.qkv.svh_bytes();
  prefetch_.open_window(stream_, layer_windows_ ? std::min(prefetch_window_bytes_, through_qkv) : prefetch_window_bytes_,
                        attention_rate_);
  prefetch_.add(r.attention_norm, H * 4);
  prefetch_.add(r.post_attention_norm, H * 4);
  prefetch_.add(r.ffn_norm, H * 4);
  prefetch_.add(r.post_ffn_norm, H * 4);
  prefetch_.add(r.attention_gate.branch, H * 4);
  prefetch_.add(r.attention_gate.residual, H * 4);
  prefetch_.add(r.ffn_gate.branch, H * 4);
  prefetch_.add(r.ffn_gate.residual, H * 4);
  prefetch_matrix(r.attn.qkv);
  prefetch_matrix(r.attn.o_proj);
}

void ErgoModel::gather_embedding(const int64_t* tokens, int T, bool capture, bool decode) {
  const int H = cfg_.hidden_size;
  if (world_ == 1) {
    ergo_embed_gather(globals_.embed, tokens, 0, resid_, T, H, stream_);
    return;
  }
  uint16_t* terms = stage(terms_, T, 3 * H, capture);
  if (ep_only_) {
    ergo_zero_bf16(terms, static_cast<int64_t>(T) * 3 * H, stream_);
  } else {
    ergo_embed_gather_terms(globals_.embed, tokens, globals_.embed_vocab_begin, globals_.embed_vocab_count, terms, T, H,
                            stream_);
  }
  if (decode) prefetch_attention_side(0);
  fold(terms, T, 3 * H, capture);
  ergo_embed_merge(terms, resid_, T, H, stream_);
}

// The draft reads the target's states after its tapped layers. The
// projection is one matrix over the taps side by side, so each tap adds its
// slice's product into the accumulator. The reference rounds a state to bf16
// before the projection, and x_ is free between two layers.
void ErgoModel::accumulate_draft_tap(int completed_layer, int rows, bool capture) {
  if (!df_.on()) return;
  const int tap = df_.tap(completed_layer);
  if (tap < 0) return;
  const int H = cfg_.hidden_size;
  const int64_t elems = static_cast<int64_t>(rows) * H;
  if (ep_only_) {
    const auto& taps = df_.cfg().target_layer_ids;
    if (tp_world_ <= 1 || H % (tp_world_ * 128) != 0 ||
        completed_layer != *std::max_element(taps.begin(), taps.end()))
      return;
    uint16_t* staged = stage(x_, rows, H, capture);
    ergo_zero_bf16(staged, elems, stream_);
    fold(staged, rows, H, capture);
    return;
  }
  ergo_round_bf16(resid_, x_, elems, stream_);
  const DFlash2Weights& dw = df_.weights();
  // In a world a rank holds FR of the projection's H output rows and sums
  // its own columns of the taps: [rows, FR] fp32 at the head of the
  // accumulator.
  const int FR = dw.fc_rows > 0 ? dw.fc_rows : H;
  const size_t fc_elems = static_cast<size_t>(FR) * H;
  if (!dw.x.fc.empty()) {
    launch_exl3_gemm_f32(x_, static_cast<size_t>(H), dw.x.fc[static_cast<size_t>(tap)], df_.tap_gemm_out(), rows, FR, H,
                         static_cast<size_t>(FR), stream_, draft_ws_, kDraftWorkspaceBytes);
  } else if (dw.fc_fp8 != nullptr) {
    const size_t block_scales = static_cast<size_t>(FR / 128) * (H / 128);
    launch_mma_gemv_fp8_f32(x_, static_cast<size_t>(H), dw.fc_fp8 + static_cast<size_t>(tap) * fc_elems,
                            dw.fc_scales + static_cast<size_t>(tap) * block_scales, df_.tap_gemm_out(), rows, FR, H,
                            static_cast<size_t>(FR), 7, 7, stream_, draft_ws_, kDraftWorkspaceBytes);
  } else {
    launch_mma_gemv_bf16_f32(x_, static_cast<size_t>(H), dw.fc + static_cast<size_t>(tap) * fc_elems, df_.tap_gemm_out(),
                             rows, FR, H, static_cast<size_t>(FR), stream_, draft_ws_, kDraftWorkspaceBytes);
  }
  const auto& taps = df_.cfg().target_layer_ids;
  dflash2_acc_f32(df_.acc(), df_.tap_gemm_out(), static_cast<int64_t>(rows) * FR,
                  completed_layer == *std::min_element(taps.begin(), taps.end()) ? 0 : 1, stream_);
  if (FR == H || completed_layer != *std::max_element(taps.begin(), taps.end())) return;
  // Behind the last tap the ranks' columns become whole rows: each rank
  // writes its sums as bf16 into its columns of a zero row set, and the fold
  // of those buffers holds every column once. The projection's output is
  // bf16 there, as the reference's linear layer gives it to the norm. The
  // rounded residual in x_ has been read, so x_ carries the rows.
  uint16_t* staged = stage(x_, rows, H, capture);
  ergo_place_cols_bf16(df_.acc(), rows, FR, dw.fc_row0, staged, H, stream_);
  fold(staged, rows, H, capture);
  ergo_widen_f32(staged, df_.acc(), elems, stream_);
}

// A draft block's input rows. The table is fp32 and, in a world, split by
// vocabulary: each rank writes the rows of its own tokens and zeros for the
// rest, and the fold of those buffers holds every row once.
void ErgoModel::draft_embed(const int64_t* tokens, uint16_t* out, int rows, bool capture) {
  const int H = cfg_.hidden_size;
  if (world_ == 1) {
    ergo_embed_gather_bf16(globals_.embed, tokens, 0, globals_.embed_vocab_count, out, rows, H, stream_);
    return;
  }
  uint16_t* staged = stage(out ? out : y_, rows, H, capture);
  if (ep_only_) {
    ergo_zero_bf16(staged, static_cast<int64_t>(rows) * H, stream_);
  } else {
    ergo_embed_gather_bf16(globals_.embed, tokens, globals_.embed_vocab_begin, globals_.embed_vocab_count, staged, rows,
                           H, stream_);
  }
  fold(staged, rows, H, capture);
  if (out && staged != out) copy_rows_bf16(out, staged, rows, H, stream_);
}

DFlash2CaptureCtx ErgoModel::df_capture_ctx() const {
  return {step_tokens_,
          decode_rows_,
          graph_feed_rows_,
          graph_batch_requests_,
          graph_rows_per_request_,
          graph_batch_map_source_,
          graph_device_positions_,
          graph_device_tokens_};
}

void ErgoModel::enqueue_layer(const ErgoLayerResident& r, int T, const WalkRows& rows) {
  const int H = cfg_.hidden_size;
  const float eps = cfg_.rms_norm_eps;
  // ---- the attention branch ---------------------------------------------------
  uint16_t* attn_out = stage(y_, T, H, rows.capture);
  if (ep_only_) {
    ergo_zero_bf16(attn_out, static_cast<int64_t>(T) * H, stream_);
    if (rows.decode) prefetch_ffn_side(r);
  } else {
    ergo_norm_bf16(resid_, r.attention_norm, x_, T, H, eps, stream_);
    const KvCache cache = cache_view(r.layer);
    // A decode walk's windows inside the layer (issued once, by the first
    // group of rows that reaches each point).
    ErgoAttnWindows windows;
    const bool windowed = rows.decode && layer_windows_ && prefetch_.enabled();
    if (windowed) fill_layer_windows(r, windows);
    const auto enqueue_attention = [&](int row0, int count, bool decode, int) {
      ErgoAttnRows arows;
      arows.req_ids = rows.req_ids + row0;
      arows.pos = rows.pos + row0;
      arows.decode = decode;
      const size_t offset = static_cast<size_t>(row0) * H;
      attn_->enqueue(r.attn, x_ + offset, count, arows, cache, rope_ + static_cast<size_t>(row0) * kErgoHeadDim,
                     attn_out + offset, stream_, windowed ? &windows : nullptr);
    };
    if (rows.run)
      rows.run->for_each_kernel_group([](int count, int next) { return count > 128 && next > 128; }, enqueue_attention);
    else
      enqueue_attention(0, T, rows.decode, 0);
    if (rows.decode && !windows.beside_output.issued) prefetch_ffn_side(r);
  }
  fold(attn_out, T, H, rows.capture);  // wo's partial
  const bool need_ffn = r.moe || !ep_only_;
  ergo_branch_merge(attn_out, static_cast<size_t>(H), r.post_attention_norm, r.attention_gate.branch,
                    r.attention_gate.residual, resid_, T, H, eps, stream_, need_ffn ? r.ffn_norm : nullptr,
                    need_ffn ? x_ : nullptr);
  if (capturing_states_) capture_state(captured_mid_states_, T);
  // ---- the MLP / MoE branch ---------------------------------------------------
  const uint16_t* branch = nullptr;
  if (!r.moe) {
    uint16_t* ffn_out = stage(y_, T, H, rows.capture);
    if (ep_only_) {
      ergo_zero_bf16(ffn_out, static_cast<int64_t>(T) * H, stream_);
    } else {
      dense_->enqueue(r.dense, x_, T, ffn_out, stream_);
    }
    if (rows.decode) prefetch_attention_side(r.layer + 1);
    fold(ffn_out, T, H, rows.capture);  // the down projection's partial
    branch = ffn_out;
  } else if (moe_->exchanges_activations()) {
    enqueue_moe_exchange(r, T, rows);
    return;
  } else if (r.moe_w.expert_parallel) {
    uint16_t* ep_buf = stage(ep_buf_, 2 * T, H, rows.capture);
    const int64_t* positions = rows.decode || (rows.run && rows.run->decode_spans) ? rows.pos : nullptr;
    moe_->enqueue_ep_partials(r.moe_w, views_of(r, rows.capture), x_, T, routes_, ep_buf, stream_, positions);
    if (rows.decode) prefetch_attention_side(r.layer + 1);
    fold(ep_buf, 2 * T, H, rows.capture);  // [y_routed | shared_partial]
    moe_->enqueue_ep_finish(r.moe_w, ep_buf, T, y_, stream_, positions);
    branch = y_;
  } else {
    const int R = moe_->routes_per_token();
    uint16_t* routes = stage(routes_, T * R, H, rows.capture);
    const int64_t* positions = rows.decode || (rows.run && rows.run->decode_spans) ? rows.pos : nullptr;
    moe_->enqueue_routes(r.moe_w, views_of(r, rows.capture), x_, T, routes, stream_, positions);
    if (rows.decode) prefetch_attention_side(r.layer + 1);
    if (rows.owned_routes &&
        boundary_->token_partition(routes, T, R * H, /*gather=*/false)) {
      const int per = (T + world_ - 1) / world_;
      const int first = std::min(T, per * rank_);
      const int count = std::min(T - first, per);
      moe_->enqueue_combine(r.moe_w, routes, count, y_, stream_, nullptr, positions, first);
      if (!boundary_->token_partition(y_, T, H, /*gather=*/true))
        throw std::logic_error("Ergo: token dissemination exceeds the route slot");
    } else if (!fold_routes_owned(r.moe_w, routes, T, rows.capture, positions)) {
      fold(routes, T * R, H, rows.capture);  // every route's partial row
      moe_->enqueue_combine(r.moe_w, routes, T, y_, stream_, nullptr, positions);
    }
    branch = y_;
  }
  ergo_branch_merge(branch, static_cast<size_t>(H), r.post_ffn_norm, r.ffn_gate.branch, r.ffn_gate.residual, resid_,
                    T, H, eps, stream_);
}

void ErgoModel::capture_state(std::vector<std::vector<float>>& into, int T) {
  // On the walk's own stream: a copy on the default stream waits for every
  // stream of the process, a peer rank's among them in a loopback world,
  // and that rank may be waiting in a fold for this one.
  std::vector<float> snap(static_cast<size_t>(T) * cfg_.hidden_size);
  DGPP_CUDA_OK(cudaMemcpyAsync(snap.data(), resid_, snap.size() * 4, cudaMemcpyDeviceToHost, stream_));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
  into.push_back(std::move(snap));
}

ErgoModel::Outputs ErgoModel::run_rows(const RowRun& run) {
  const int T = run.T;
  if (run.capture && loader_.residency() != ErgoResidency::Resident)
    throw std::logic_error("run_rows: a capture needs a resident stack");
  const int H = cfg_.hidden_size;
  const RowInputs in = begin_run(run);
  gather_embedding(in.tokens, T, run.capture, run.decode);
  if (!ep_only_ && cfg_.num_sliding_layers() > 0) ergo_rope_table(in.pos, d_inv_freq_, rope_, T, stream_);
  Outputs out;
  WalkRows rows;
  rows.run = &run;
  rows.req_ids = in.req_ids;
  rows.pos = in.pos;
  rows.decode = run.decode;
  rows.capture = run.capture;
  // A single speculative request can fill several rows. Only a batch graph
  // that the engine reserves for concurrent requests can shard its routes.
  rows.owned_routes = run.capture && run.decode && multi_request_graphs_only_ &&
                      run.batch_requests > 1 && T >= 3 && boundary_ &&
                      boundary_->can_partition_tokens(cfg_.num_moe_layers());
  const size_t K = static_cast<size_t>(cfg_.num_experts_per_tok);
  capturing_states_ = run.capture_layers;
  if (run.capture_layers) {
    captured_states_.clear();
    captured_mid_states_.clear();
    std::vector<std::vector<float>> embedded;
    capture_state(embedded, T);
    captured_embedding_ = std::move(embedded[0]);
  }
  for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
    const ErgoLayerResident& r = loader_.load_layer(layer);
    enqueue_layer(r, T, rows);
    accumulate_draft_tap(layer, T, rows.capture);
    const bool traced = r.moe && !run.capture && (run.capture_layers || trace_routes_);
    const size_t slot = r.moe ? static_cast<size_t>(cfg_.moe_ordinal(layer)) * static_cast<size_t>(max_tokens_) * K : 0;
    if (traced) {
      DGPP_CUDA_OK(cudaMemcpyAsync(h_route_ids_ + slot, moe_->ids(), static_cast<size_t>(T) * K * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_));
      DGPP_CUDA_OK(cudaMemcpyAsync(h_route_weights_ + slot, moe_->weights(), static_cast<size_t>(T) * K * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
    }
    if (run.capture_layers) capture_state(captured_states_, T);
  }
  capturing_states_ = false;
  // The final norm over every row (the head reads bf16), then the head's
  // fp32 logits for the rows the run wants.
  ergo_norm_bf16(resid_, globals_.final_norm, h_, T, H, cfg_.rms_norm_eps, stream_);
  const int V = lm_vocab_count_;
  const bool packed_logits = project_head_rows(run, [&](int input_row, int output_row, int n) {
    if (V == 0) return;
    project_ergo_logits(globals_, packed_head_, gw_, h_ + static_cast<size_t>(input_row) * H,
                         logits_ + static_cast<size_t>(output_row) * V, n, H, stream_);
  });
  if (df_.on()) df_.store_features(T, in.req_ids, in.pos);
  if (run.decode) prefetch_.join(stream_);
  if (!run.capture && boundary_) boundary_->settle();
  out = finish_run(run, std::move(out), packed_logits);
  // The traced routes, materialized behind the walk's final sync.
  if (!run.capture && (run.capture_layers || trace_routes_))
    for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
      if (!cfg_.is_moe_layer(layer)) continue;
      const size_t slot = static_cast<size_t>(cfg_.moe_ordinal(layer)) * static_cast<size_t>(max_tokens_) * K;
      out.route_ids.emplace_back(h_route_ids_ + slot, h_route_ids_ + slot + static_cast<size_t>(T) * K);
      out.route_weights.emplace_back(h_route_weights_ + slot, h_route_weights_ + slot + static_cast<size_t>(T) * K);
    }
  return out;
}

// ---------------------------------------------------------------------------
// The cold diagnostic forward: slot 0, fresh state, every row.
// ---------------------------------------------------------------------------
ErgoModel::Outputs ErgoModel::forward(const std::vector<int64_t>& token_ids, bool capture_layers) {
  const int T = static_cast<int>(token_ids.size());
  if (T <= 0) throw std::invalid_argument("forward: empty token batch");
  if (T > max_tokens_) throw std::invalid_argument("forward: tokens exceed max_tokens");
  if (T > max_context_) throw std::invalid_argument("forward: tokens exceed the context bound");
  for (int64_t id : token_ids)
    if (id < 0 || id >= cfg_.vocab_size) throw std::invalid_argument("forward: token id out of range");
  if (session_pos_[0] != 0) throw std::logic_error("forward: slot 0 holds an open session (close it first)");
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

// ---------------------------------------------------------------------------
// The graph era.
// ---------------------------------------------------------------------------
void ErgoModel::graph_prepare() {
  if (loader_.residency() != ErgoResidency::Resident)
    throw std::logic_error("session_graph_prepare: the decode graph needs a resident stack");
  for (int layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
    const ErgoLayerResident& r = loader_.load_layer(layer);
    if (r.moe) views_of(r, /*capture=*/false);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream_));
}

}  // namespace dgpp
