#include "models/ergo/layers.hpp"
#include "kernels/padding.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/ergo.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_moe_rows.hpp"
#include "kernels/sink_attn.hpp"

namespace dgpp {
namespace {

constexpr int kQk = kErgoHeadDim;

// A single row on four ranks has only nine expert slots. A shorter
// asynchronous copy pipeline costs less to fill and drain here. Keep the
// configured depth for batches, which have more runs to overlap.
int exchange_stages(int cap, int tokens, int world) {
  return tokens == 1 && world == 4 ? std::min(cap, 4) : cap;
}

template <class T>
T* dev_alloc(size_t n) {
  T* p = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  return p;
}

int group_slots(int top_k) { return ErgoMoeLayer::kGroupTokens * (top_k + 1); }

// A buffer that holds the rows from `row0` on, addressed by a kernel that
// numbers rows from zero: only rows row0 and later are touched.
uint16_t* rows_from(uint16_t* buf, int row0, size_t stride) {
  return reinterpret_cast<uint16_t*>(reinterpret_cast<uintptr_t>(buf) -
                                     static_cast<size_t>(row0) * stride * sizeof(uint16_t));
}

}  // namespace

// ---- ErgoAttentionLayer -------------------------------------------------------

void ErgoAttentionLayer::set_walk_rows(int rows) {
  if (rows < 1) throw std::invalid_argument("ErgoAttentionLayer: a walk's part holds at least one row");
  walk_rows_setting_ = rows;
}

int ErgoAttentionLayer::decode_splits(bool sliding) const {
  if (!sliding) return n_split_;
  // A sliding row sees at most `window` tokens: ceil(window / tile) tiles.
  return std::max(1, std::min(n_split_, (window_ + kSinkAttnTile - 1) / kSinkAttnTile));
}

ErgoAttentionLayer::ErgoAttentionLayer(const ErgoConfig& cfg, int local_heads, int local_kv_heads,
                                       const ErgoGemmWorkspace& gemm, int max_tokens, int decode_rows,
                                       int n_split_decode)
    : hidden_(cfg.hidden_size), lh_(local_heads), lkv_(local_kv_heads), max_tokens_(max_tokens),
      decode_rows_(decode_rows), n_split_(n_split_decode), window_(cfg.local_attention_window),
      eps_(cfg.rms_norm_eps), g_(gemm) {
  if (!g_.ws) throw std::invalid_argument("ErgoAttentionLayer: GEMM workspace required");
  if (max_tokens_ <= 0 || decode_rows_ < 0 || n_split_ <= 0)
    throw std::invalid_argument("ErgoAttentionLayer: max_tokens, decode_rows and n_split_decode");
  if (lh_ <= 0 || lkv_ <= 0 || lh_ % lkv_ != 0)
    throw std::invalid_argument("ErgoAttentionLayer: query heads must be a multiple of key/value heads");
  if (cfg.head_dim != kQk || !sink_attn_supported(kQk))
    throw std::invalid_argument("ErgoAttentionLayer: 128-wide heads (the kernels' shape)");
  // The reference's scale: head_dim ** -0.5 in double, narrowed to fp32.
  scale_ = static_cast<float>(std::pow(static_cast<double>(kQk), -0.5));
  const size_t M = static_cast<size_t>(walk_rows(max_tokens_));
  const size_t Q = static_cast<size_t>(lh_) * kQk;
  qkv_cols_ = static_cast<int64_t>(lh_ + 2 * lkv_) * kQk;
  qkv_ = dev_alloc<float>(M * static_cast<size_t>(qkv_cols_));
  q_ = dev_alloc<uint16_t>(M * Q);
  o_ = dev_alloc<uint16_t>(M * Q);
  part_rows_ = std::max(M, static_cast<size_t>(decode_rows_) * static_cast<size_t>(n_split_));
  const size_t part = part_rows_ * static_cast<size_t>(lh_);
  m_ws_ = dev_alloc<float>(part);
  l_ws_ = dev_alloc<float>(part);
  c_ws_ = dev_alloc<float>(part * kSinkAttnVDim);
}

ErgoAttentionLayer::~ErgoAttentionLayer() {
  cudaFree(qkv_);
  cudaFree(q_);
  cudaFree(o_);
  cudaFree(m_ws_);
  cudaFree(l_ws_);
  cudaFree(c_ws_);
}

size_t ErgoAttentionLayer::scratch_bytes(const ErgoConfig& cfg, int local_heads, int local_kv_heads, int max_tokens,
                                         int decode_rows, int n_split_decode) {
  const size_t M = static_cast<size_t>(walk_rows(std::max(max_tokens, 0)));
  const size_t Q = static_cast<size_t>(local_heads) * kQk;
  const size_t cols = static_cast<size_t>(local_heads + 2 * local_kv_heads) * cfg.head_dim;
  const size_t part_rows =
      std::max(M, static_cast<size_t>(std::max(decode_rows, 0)) * static_cast<size_t>(n_split_decode));
  const size_t part = part_rows * static_cast<size_t>(local_heads);
  return M * cols * 4 + 2 * M * Q * 2 + part * 4 * 2 + part * kSinkAttnVDim * 4;
}

void ErgoAttentionLayer::issue(ErgoWindow& w, cudaStream_t stream) {
  if (w.issued || w.count == 0 || prefetch_ == nullptr || !prefetch_->enabled()) return;
  w.issued = true;
  prefetch_->open_window(stream, w.budget, w.rate);
  for (int i = 0; i < w.count; ++i) prefetch_->add(w.ptr[i], w.bytes[i]);
}

void ErgoAttentionLayer::enqueue(const ErgoAttnResident& w, const uint16_t* x, int tokens, const ErgoAttnRows& rows,
                                 const KvCache& cache, const float* rope, uint16_t* out, cudaStream_t stream,
                                 ErgoAttnWindows* windows) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_) throw std::invalid_argument("ErgoAttentionLayer: tokens exceed max_tokens");
  if (!x || !out || !rows.req_ids || !rows.pos || !cache.k_cache || !cache.v_cache || !cache.block_tables)
    throw std::invalid_argument("ErgoAttentionLayer: null pointer");
  if ((cache.k_scale == nullptr) != (cache.v_scale == nullptr))
    throw std::invalid_argument("ErgoAttentionLayer: an fp8 cache brings both scale planes");
  if (w.local_heads != lh_ || w.local_kv_heads != lkv_ || cache.kv_heads != lkv_)
    throw std::invalid_argument("ErgoAttentionLayer: the weights' or the cache's head geometry differs");
  if (w.sliding && !rope) throw std::invalid_argument("ErgoAttentionLayer: a sliding layer needs the rotary table");
  if (rows.split(x, tokens, hidden_, out, [&](const uint16_t* input, int n, const ErgoAttnRows& part, uint16_t* output) {
        const float* part_rope = rope ? rope + static_cast<size_t>(input - x) / hidden_ * kQk : nullptr;
        enqueue(w, input, n, part, cache, part_rope, output, stream, windows);
      }))
    return;
  const int H = hidden_;
  const int Q = lh_ * kQk;
  if (!rows.decode && tokens > walk_rows(max_tokens_)) {
    const int part = walk_rows(max_tokens_);
    for (int t0 = 0; t0 < tokens; t0 += part) {
      ErgoAttnRows sub = rows;
      sub.req_ids += t0;
      sub.pos += t0;
      const size_t at = static_cast<size_t>(t0) * H;
      enqueue(w, x + at, std::min(part, tokens - t0), sub, cache, rope ? rope + static_cast<size_t>(t0) * kQk : nullptr,
              out + at, stream, windows);
    }
    return;
  }
  // A decode walk's window beside the fused projection: the walk read that
  // matrix ahead under the previous fold, so the projection computes out of
  // the cache and the memory system is free for the next matrix.
  if (windows) issue(windows->beside_qkv, stream);
  launch_exl3_gemm_f32(x, static_cast<size_t>(H), w.qkv, qkv_, tokens, static_cast<int>(qkv_cols_), H,
                       static_cast<size_t>(qkv_cols_), stream, g_.ws, g_.bytes);
  if (windows) issue(windows->beside_attention, stream);
  ErgoQkvFinish fin;
  fin.qkv = qkv_;
  fin.qkv_stride = qkv_cols_;
  fin.q_norm = w.q_norm;
  fin.k_norm = w.k_norm;
  fin.rope = w.sliding ? rope : nullptr;
  fin.eps = eps_;
  fin.req_ids = rows.req_ids;
  fin.pos = rows.pos;
  fin.rows = tokens;
  fin.local_heads = lh_;
  fin.kv_heads = lkv_;
  fin.block_tables = cache.block_tables;
  fin.blocks_per_request = cache.blocks_per_request;
  fin.block_tokens = cache.block_tokens;
  fin.q_out = q_;
  fin.q_stride = Q;
  fin.k_cache = cache.k_cache;
  fin.v_cache = cache.v_cache;
  fin.k_scale = cache.k_scale;
  fin.v_scale = cache.v_scale;
  ergo_qkv_finish(fin, stream);
  if (rows.cache_only) return;
  const int window = w.sliding ? window_ : 0;
  const int hpk = lh_ / lkv_;
  if (!rows.decode && kSinkAttnPrefillQueryVecs % hpk == 0) {
    SinkAttnPrefillArgs a;
    a.q = q_;
    a.q_stride = Q;
    a.k_cache = cache.k_cache;
    a.v_cache = cache.v_cache;
    a.k_scale = cache.k_scale;
    a.v_scale = cache.v_scale;
    a.fp8_direct = cache.k_scale != nullptr;
    a.req_ids = rows.req_ids;
    a.pos = rows.pos;
    a.rows = tokens;
    a.local_heads = lh_;
    a.kv_heads = lkv_;
    a.block_tokens = cache.block_tokens;
    a.block_tables = cache.block_tables;
    a.blocks_per_request = cache.blocks_per_request;
    a.window = window;
    a.scale = scale_;
    a.sink = nullptr;
    a.out = o_;
    sink_attn_prefill(kQk, a, stream);
  } else {
    // A full-attention layer's decode rows: a request's rows through its
    // keys together (engine.decode_attention_runs). A sliding layer's rows
    // see a window the per-row kernel covers in a launch's floor.
    const bool runs = rows.decode && !w.sliding && decode_runs_ && kSinkAttnRowsQueryVecs % hpk == 0;
    const int n_split = !rows.decode ? 1 : runs ? sink_attn_rows_splits(lkv_, n_split_) : decode_splits(w.sliding);
    if (static_cast<size_t>(tokens) * static_cast<size_t>(n_split) > part_rows_)
      throw std::invalid_argument("ErgoAttentionLayer: decode rows exceed the layer's decode_rows");
    if (runs) {
      SinkAttnRowsArgs a;
      a.q = q_;
      a.q_stride = Q;
      a.k_cache = cache.k_cache;
      a.v_cache = cache.v_cache;
      a.k_scale = cache.k_scale;
      a.v_scale = cache.v_scale;
      a.fp8_direct = cache.k_scale != nullptr;
      a.req_ids = rows.req_ids;
      a.pos = rows.pos;
      a.rows = tokens;
      a.n_split = n_split;
      a.local_heads = lh_;
      a.kv_heads = lkv_;
      a.block_tokens = cache.block_tokens;
      a.block_tables = cache.block_tables;
      a.blocks_per_request = cache.blocks_per_request;
      a.window = window;
      a.scale = scale_;
      a.m_ws = m_ws_;
      a.l_ws = l_ws_;
      a.c_ws = c_ws_;
      sink_attn_partial_rows(kQk, a, stream);
    } else {
      sink_attn_partial(kQk, q_, Q, cache.k_cache, cache.v_cache, rows.req_ids, rows.pos, tokens, n_split, lh_, lkv_,
                        cache.block_tokens, cache.block_tables, cache.blocks_per_request, window, scale_, nullptr,
                        m_ws_, l_ws_, c_ws_, stream, cache.k_scale, cache.v_scale,
                        /*fp8_direct=*/cache.k_scale != nullptr);
    }
    sink_attn_combine(m_ws_, l_ws_, c_ws_, tokens, n_split, lh_, o_, stream);
  }
  if (windows) issue(windows->beside_output, stream);
  launch_exl3_gemm_bf16(o_, static_cast<size_t>(Q), w.o_proj, out, tokens, H, Q, static_cast<size_t>(H), stream,
                        g_.ws, g_.bytes);
}

// ---- ErgoDenseMlp ---------------------------------------------------------------

ErgoDenseMlp::ErgoDenseMlp(const ErgoConfig& cfg, int64_t local_inter, const ErgoGemmWorkspace& gemm, int max_tokens)
    : hidden_(cfg.hidden_size), max_tokens_(max_tokens), inter_(local_inter), g_(gemm) {
  if (!g_.ws) throw std::invalid_argument("ErgoDenseMlp: GEMM workspace required");
  if (max_tokens_ <= 0 || inter_ <= 0) throw std::invalid_argument("ErgoDenseMlp: max_tokens and the inter slice");
  const size_t M = static_cast<size_t>(max_tokens_), I = static_cast<size_t>(inter_);
  up_ = dev_alloc<uint16_t>(M * I);
  act_ = dev_alloc<uint16_t>(M * I);
}

ErgoDenseMlp::~ErgoDenseMlp() {
  cudaFree(up_);
  cudaFree(act_);
}

size_t ErgoDenseMlp::scratch_bytes(int64_t local_inter, int max_tokens) {
  return 2 * static_cast<size_t>(std::max(max_tokens, 0)) * static_cast<size_t>(std::max<int64_t>(local_inter, 0)) * 2;
}

void ErgoDenseMlp::enqueue(const ErgoDenseResident& w, const uint16_t* x, int tokens, uint16_t* out,
                           cudaStream_t stream) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_) throw std::invalid_argument("ErgoDenseMlp: tokens exceed max_tokens");
  if (!x || !out) throw std::invalid_argument("ErgoDenseMlp: null pointer");
  if (w.local_inter != inter_) throw std::invalid_argument("ErgoDenseMlp: the weights' inter slice differs");
  const int H = hidden_, I = static_cast<int>(inter_);
  launch_exl3_gemm_bf16(x, static_cast<size_t>(H), w.up, up_, tokens, I, H, static_cast<size_t>(I), stream, g_.ws,
                        g_.bytes);
  ergo_relu2_bf16(up_, act_, static_cast<int64_t>(tokens) * I, stream);
  launch_exl3_gemm_bf16(act_, static_cast<size_t>(I), w.down, out, tokens, H, I, static_cast<size_t>(H), stream,
                        g_.ws, g_.bytes);
}

// ---- ErgoMoeLayer ---------------------------------------------------------------

ErgoMoeLayer::ErgoMoeLayer(const ErgoConfig& cfg, const ErgoLocalGeometry& geo, int max_tokens)
    : router_(cfg.router_config(static_cast<int>(geo.local_inter))),
      hidden_(cfg.hidden_size),
      max_tokens_(max_tokens),
      inter_max_(static_cast<int>(std::max(geo.local_inter, geo.local_shared_inter))),
      eps_(cfg.rms_norm_eps),
      gather_(geo.down_by_rows),
      world_(geo.world),
      rank_(geo.rank),
      inter_loc_(static_cast<int>(geo.local_inter)),
      shared_loc_(static_cast<int>(geo.local_shared_inter)),
      inter_full_(cfg.moe_intermediate_size),
      shared_full_(cfg.shared_intermediate_size),
      out_loc_(static_cast<int>(geo.local_out)),
      out_begin_(static_cast<int>(geo.out_begin)) {
  exl3_.wide_min_rows = wide_min_setting_;
  if (max_tokens_ <= 0) throw std::invalid_argument("ErgoMoeLayer: max_tokens must be positive");
  // The exchange's units put a token's shared piece behind its routed
  // pieces, and the grouped products write both through row maps: the
  // layout's strides divide the unit at any world.
  if (gather_) {
    xl_ = ErgoExchangeLayout::from_config(cfg, world_);
    if (inter_loc_ > xl_.routed_stride || shared_loc_ > xl_.shared_stride ||
        out_loc_ > xl_.out_unit || xl_.act_unit % xl_.routed_stride != 0 ||
        xl_.act_unit % xl_.shared_stride != 0 || xl_.shared_off % xl_.shared_stride != 0 ||
        out_loc_ != xl_.out_cols(rank_) || out_begin_ != xl_.out_begin(rank_))
      throw std::invalid_argument(
          "ErgoMoeLayer: the geometry does not fit the activation exchange's layout");
  }
  const size_t M = static_cast<size_t>(max_tokens_), K = static_cast<size_t>(router_.top_k);
  const size_t E = static_cast<size_t>(router_.n_experts);
  const size_t S = static_cast<size_t>(group_slots(router_.top_k));
  d_ids_ = dev_alloc<int32_t>(M * K);
  d_weights_ = dev_alloc<float>(M * K);
  d_scores_ = dev_alloc<float>(M * E);
  d_biased_ = dev_alloc<float>(M * E);
  d_rnorm_ = dev_alloc<float>(M * (K + 1));
  d_counters_ = dev_alloc<int>(M);
  DGPP_CUDA_OK(cudaMemset(d_counters_, 0, M * sizeof(int)));
  {
    std::vector<int32_t> order(K + 1);
    order[0] = static_cast<int32_t>(K);
    for (size_t j = 0; j < K; ++j) order[j + 1] = static_cast<int32_t>(j);
    d_order1_ = dev_alloc<int32_t>(K + 1);
    DGPP_CUDA_OK(cudaMemcpy(d_order1_, order.data(), order.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  }
  d_order_ = dev_alloc<int32_t>(S);
  d_runs_ = dev_alloc<int32_t>(S + static_cast<size_t>(moe_run_groups_max(static_cast<int>(S))));
  d_xh_up_ = dev_alloc<uint16_t>(S * static_cast<size_t>(hidden_));
  d_act_ = dev_alloc<uint16_t>(S * static_cast<size_t>(inter_max_));
  d_xh_down_ = dev_alloc<uint16_t>(S * static_cast<size_t>(gather_ ? shared_full_ : inter_max_));
  if (max_tokens_ > kGroupTokens) {
    exl3_preload_grouped_bf16_kernels();
    const size_t rows = M * (K + 1);
    d_rows_ = dev_alloc<int32_t>(rows);
    d_slot_row_ = dev_alloc<int32_t>(M * K);
    d_out_row_ = dev_alloc<int32_t>(rows);
    d_segs_ = dev_alloc<MoeSegment>(E + 1);
    DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_segs_), (E + 1) * sizeof(MoeSegment), cudaHostAllocDefault));
    const size_t subs = E + M * K / static_cast<size_t>(kExl3MoeGroupRows) + 1 +
                        (gather_ ? M / static_cast<size_t>(exchange_batch_rows(max_tokens_, router_.top_k)) + 1 : 0);
    d_sub_ = dev_alloc<MoeSegment>(subs);
    DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_sub_), subs * sizeof(MoeSegment), cudaHostAllocDefault));
    if (gather_) {
      // The exchange's grouped form rotates a batch of sub-segments' rows
      // and multiplies them before it rotates the next batch, on both
      // sides of the activations' gather: the rotated rows are one batch's.
      batch_rows_ = exchange_batch_rows(max_tokens_, router_.top_k);
      d_gather_ = dev_alloc<uint16_t>(static_cast<size_t>(batch_rows_) * exchange_row_elems(cfg));
      d_act_row_ = dev_alloc<int32_t>(rows);
    } else {
      d_gather_ = dev_alloc<uint16_t>(rows * static_cast<size_t>(hidden_));
      d_gact_ = dev_alloc<uint16_t>(rows * static_cast<size_t>(inter_max_));
    }
  }
}

int ErgoMoeLayer::square_unit_elems() const { return ergo_square_unit_elems(router_.top_k); }

static_assert(Exl3MoePolicy::kWideRows == kExl3MoeWideGroupRows);
void ErgoMoeLayer::set_wide_min_rows(int rows) {
  Exl3MoePolicy{.wide_min_rows = rows}.validate();
  wide_min_setting_ = rows;
}

void ErgoMoeLayer::set_exl3_policy(Exl3MoePolicy policy) {
  policy.validate();
  exl3_ = policy;
}

int ErgoMoeLayer::shared_block_rows(int rows) const {
  return exl3_.use_wide(rows) ? kExl3MoeWideGroupRows : kExl3MoeGroupRows;
}
void ErgoMoeLayer::set_exchange_batch_rows(int rows) {
  if (rows < kExl3MoeWideGroupRows)
    throw std::invalid_argument("ErgoMoeLayer: an exchange batch holds at least a wide block's rows");
  exchange_batch_rows_setting_ = rows;
}

ErgoMoeLayer::~ErgoMoeLayer() {
  cudaFree(d_ids_);
  cudaFree(d_weights_);
  cudaFree(d_scores_);
  cudaFree(d_biased_);
  cudaFree(d_rnorm_);
  cudaFree(d_counters_);
  cudaFree(d_order1_);
  cudaFree(d_order_);
  cudaFree(d_runs_);
  cudaFree(d_xh_up_);
  cudaFree(d_act_);
  cudaFree(d_xh_down_);
  cudaFree(d_rows_);
  cudaFree(d_slot_row_);
  cudaFree(d_out_row_);
  cudaFree(d_segs_);
  cudaFreeHost(h_segs_);
  cudaFree(d_sub_);
  cudaFreeHost(h_sub_);
  cudaFree(d_gather_);
  cudaFree(d_gact_);
  cudaFree(d_act_row_);
}

// A batch of the exchange's grouped form: the setting's rows, and no more
// than a full chunk's routed rows.
int ErgoMoeLayer::exchange_batch_rows(int max_tokens, int top_k) {
  return std::max(std::min(exchange_batch_rows_setting_, max_tokens * top_k), kExl3MoeWideGroupRows);
}
size_t ErgoMoeLayer::exchange_row_elems(const ErgoConfig& cfg) {
  return static_cast<size_t>(std::max({cfg.hidden_size, cfg.moe_intermediate_size, cfg.shared_intermediate_size}));
}

size_t ErgoMoeLayer::scratch_bytes(const ErgoConfig& cfg, const ErgoLocalGeometry& geo, int max_tokens) {
  const size_t M = static_cast<size_t>(std::max(max_tokens, 0)), K = static_cast<size_t>(cfg.num_experts_per_tok);
  const size_t E = static_cast<size_t>(cfg.num_experts);
  const size_t S = static_cast<size_t>(group_slots(cfg.num_experts_per_tok));
  const size_t I = static_cast<size_t>(std::max(geo.local_inter, geo.local_shared_inter));
  const size_t Sf = static_cast<size_t>(cfg.shared_intermediate_size);
  // The grouped form's rows: every row rotated and every activation row,
  // or, with the activation exchange, one batch's rows and a row map.
  const size_t acts = geo.down_by_rows
                          ? static_cast<size_t>(exchange_batch_rows(max_tokens, cfg.num_experts_per_tok)) *
                                    exchange_row_elems(cfg) * 2 + M * (K + 1) * 4
                          : M * (K + 1) * static_cast<size_t>(cfg.hidden_size) * 2 + M * (K + 1) * I * 2;
  const size_t grouped =
      max_tokens > kGroupTokens ? M * (K + 1) * 4 + M * K * 4 + (E + 1) * sizeof(MoeSegment) + acts : 0;
  return M * K * 8 + M * (K + 1) * 4 + M * E * 8 + M * 4 + S * 4 + (S + static_cast<size_t>(moe_run_groups_max(static_cast<int>(S)))) * 4 +
         S * static_cast<size_t>(cfg.hidden_size) * 2 + S * I * 2 + S * (geo.down_by_rows ? Sf : I) * 2 + grouped;
}

void ErgoMoeLayer::fill_views(const ErgoMoeResident& w, int experts, MoeExpertView* table) {
  if (static_cast<int>(w.experts.size()) != experts * 2)
    throw std::invalid_argument("ErgoMoeLayer: the layer's expert table is not bound");
  for (int e = 0; e < experts; ++e) {
    table[static_cast<size_t>(e) * 3] = MoeExpertView{};
    table[static_cast<size_t>(e) * 3 + 1] = MoeExpertView::of(w.experts[static_cast<size_t>(e) * 2]);
    table[static_cast<size_t>(e) * 3 + 2] = MoeExpertView::of(w.experts[static_cast<size_t>(e) * 2 + 1]);
  }
  const size_t s = static_cast<size_t>(experts) * 3;
  table[s] = MoeExpertView{};
  if (w.local_shared_inter > 0) {
    table[s + 1] = MoeExpertView::of(w.shared_up);
    table[s + 2] = MoeExpertView::of(w.shared_down);
  } else {
    table[s + 1] = MoeExpertView{};
    table[s + 2] = MoeExpertView{};
  }
}

void ErgoMoeLayer::enqueue_routes(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x, int tokens,
                                  uint16_t* routes, cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_) throw std::invalid_argument("ErgoMoeLayer: tokens exceed max_tokens");
  if (!x || !routes || !views || !w.router || !w.router_bias) throw std::invalid_argument("ErgoMoeLayer: null pointer");
  if (!exl3_moe_rows_widths_ok(w.up_bits, w.shared_bits) || !exl3_moe_rows_widths_ok(w.down_bits, w.shared_bits))
    throw std::invalid_argument("ErgoMoeLayer: the layer's EXL3 widths are not compiled (routed 2 to 6, shared 5 or 6)");
  const int H = hidden_, K = router_.top_k, E = router_.n_experts;
  const int I_s = static_cast<int>(w.local_shared_inter);
  launch_moe_router(x, w.router, w.router_bias, d_ids_, d_weights_, d_scores_, d_biased_, router_, tokens, stream,
                    d_counters_);
  grouped_ = tokens > kGroupTokens;
  // The TP fold consumes the entire fixed-size route buffer before combine.
  // Initialize skipped routes, including the shared slot, before that read.
  if (positions && tokens > 1) zero_padding_rows_bf16(routes, positions, tokens, (K + 1) * H, stream);
  if (grouped_) return enqueue_routes_grouped(w, views, x, tokens, routes, stream, positions);
  for (int t0 = 0; t0 < tokens; t0 += kGroupTokens) {
    const int n = std::min(kGroupTokens, tokens - t0);
    const int slots = n * (K + 1);
    const int32_t* ids = d_ids_ + static_cast<size_t>(t0) * K;
    const uint16_t* xg = x + static_cast<size_t>(t0) * H;
    // A batch of several rows runs its slots in expert order with the
    // equal-expert runs, so an expert the rows share is streamed once. A
    // single row runs its shared expert first: the walk's prefetch window
    // read that matrix ahead, and the routed experts' streams would push
    // it out of the cache before a last slot reached it.
    const int32_t* order = d_order1_;
    const int32_t* runs = nullptr;
    if (n == 1 && positions) {
      ergo_prepare_single_routes(positions + t0, d_order_, routes, K, H, stream);
      order = d_order_;
    } else if (n > 1) {
      launch_moe_slot_order(ids, d_order_, slots, K, E, stream, /*shared_early=*/false, d_runs_,
                            positions ? positions + t0 : nullptr);
      order = d_order_;
      runs = d_runs_;
    }
    launch_exl3_moe_rotate_slots(xg, static_cast<size_t>(H), ids, order, views, slots, K, H, E * 3, I_s, 1, d_xh_up_,
                                 nullptr, static_cast<size_t>(H), stream);
    launch_exl3_moe_slot_up_relu2(d_xh_up_, static_cast<size_t>(H), ids, order, runs, views, inter_max_, H, w.up_bits,
                                  w.shared_bits, d_act_, inter_max_, slots, K, E * 3, I_s, stream, exl3_.up_stages);
    launch_exl3_moe_rotate_slots(d_act_, static_cast<size_t>(inter_max_), ids, order, views, slots, K, inter_max_,
                                 E * 3, I_s, 2, d_xh_down_, nullptr, static_cast<size_t>(inter_max_), stream);
    launch_exl3_moe_slot_down_rows(d_xh_down_, static_cast<size_t>(inter_max_), ids, order, runs, views, H,
                                   w.down_bits, w.shared_bits, routes + static_cast<size_t>(t0) * (K + 1) * H, H,
                                   slots, K, E * 3, I_s, stream, exl3_.down_stages);
  }
}

// The grouped form: the routes segmented by expert on the device, the token
// rows gathered in segment order (the tokens once more behind them for the
// shared expert), and per projection one rotation and one grouped launch
// for the routed segments at the layer's width and one for the shared
// segment at its own. The row arithmetic is the slot form's, so a row's
// result is the same in either layout.
void ErgoMoeLayer::enqueue_routes_grouped(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x,
                                          int tokens, uint16_t* routes, cudaStream_t stream, const int64_t* positions) {
  const int H = hidden_, K = router_.top_k, E = router_.n_experts;
  const int I = static_cast<int>(w.local_inter), I_s = static_cast<int>(w.local_shared_inter);
  const size_t Hs = static_cast<size_t>(H), Is = static_cast<size_t>(inter_max_);
  const int routed_rows = tokens * K;
  launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream, positions, true);
  ergo_route_out_rows(d_slot_row_, d_out_row_, tokens, K, stream, d_rows_ + routed_rows);
  // The routed launches run on the segments cut into the grouped product's
  // 64-row groups. A launch on the experts' own segments sizes its grid by
  // the longest one, 400 to 650 rows of a 1,024-token chunk's 8,192, and
  // nine blocks in ten of the up rotation's million then had no rows. The
  // groups are the ones the product forms inside a longer segment, so every
  // row's arithmetic is the same.
  DGPP_CUDA_OK(cudaMemcpyAsync(h_segs_, d_segs_, static_cast<size_t>(E) * sizeof(MoeSegment), cudaMemcpyDeviceToHost,
                               stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  int n_sub = 0;
  for (int e = 0; e < E; ++e) {
    const MoeSegment seg = h_segs_[e];
    for (int r = 0; r < seg.rows; r += kExl3MoeGroupRows) {
      MoeSegment sub = seg;
      sub.row0 = seg.row0 + r;
      sub.rows = std::min(kExl3MoeGroupRows, seg.rows - r);
      h_sub_[n_sub++] = sub;
    }
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(d_sub_, h_sub_, static_cast<size_t>(n_sub) * sizeof(MoeSegment), cudaMemcpyHostToDevice,
                               stream));
  const int group = kExl3MoeGroupRows;
  const MoeSegment* shared = d_segs_ + E;
  // Up: each segment's rows rotated by its up matrix, read from the token
  // rows through the segment order's row map. A pass that gathered the rows
  // first moved 151 MB a layer for the rotation to read again.
  launch_exl3_moe_rotate_segments(x, Hs, d_sub_, n_sub, group, views, 1, H, d_gather_, nullptr, Hs, stream, d_rows_);
  launch_exl3_moe_rotate_segments(x, Hs, shared, 1, tokens, views, 1, H, d_gather_, nullptr, Hs, stream, d_rows_);
  launch_exl3_moe_grouped_bf16(d_gather_, Hs, d_sub_, n_sub, group, views, 1, w.up_bits, d_gact_, Is, I, H, stream);
  launch_exl3_moe_grouped_bf16(d_gather_, Hs, shared, 1, tokens, views, 1, w.shared_bits, d_gact_, Is, I_s, H, stream);
  ergo_relu2_rows_bf16(d_gact_, Is, routed_rows, I, stream);
  ergo_relu2_rows_bf16(d_gact_ + static_cast<size_t>(routed_rows) * Is, Is, tokens, I_s, stream);
  // Down: the activation rows rotated in place by each segment's down matrix.
  launch_exl3_moe_rotate_segments(d_gact_, Is, d_sub_, n_sub, group, views, 2, I, d_gact_, nullptr, Is, stream);
  launch_exl3_moe_rotate_segments(d_gact_, Is, shared, 1, tokens, views, 2, I_s, d_gact_, nullptr, Is, stream);
  // The down products write the slot layout, a token's routes and its shared
  // row together, as the decode form does: a fold can then give a rank whole
  // tokens.
  launch_exl3_moe_grouped_bf16(d_gact_, Is, d_sub_, n_sub, group, views, 2, w.down_bits, routes, Hs, H, I, stream,
                               d_out_row_);
  launch_exl3_moe_grouped_bf16(d_gact_, Is, shared, 1, tokens, views, 2, w.shared_bits, routes, Hs, H, I_s, stream,
                               d_out_row_);
}

// ---- the activation exchange ----------------------------------------------------

void ErgoMoeLayer::enqueue_up_pieces(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x,
                                     int tokens, uint16_t* act_wire, const int32_t* act_units, uint16_t* routes,
                                     cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (!gather_ || !w.down_by_rows) throw std::logic_error("ErgoMoeLayer: the stack does not exchange activations");
  if (tokens > max_tokens_) throw std::invalid_argument("ErgoMoeLayer: tokens exceed max_tokens");
  if (!x || !act_wire || !routes || !views || !w.router || !w.router_bias)
    throw std::invalid_argument("ErgoMoeLayer: null pointer");
  if (!exl3_moe_rows_widths_ok(w.up_bits, w.shared_bits) || !exl3_moe_rows_widths_ok(w.down_bits, w.shared_bits))
    throw std::invalid_argument("ErgoMoeLayer: the layer's EXL3 widths are not compiled (routed 2 to 6, shared 5 or 6)");
  const int H = hidden_, K = router_.top_k, E = router_.n_experts;
  const int I = inter_loc_, I_s = shared_loc_, unit = act_unit_elems();
  launch_moe_router(x, w.router, w.router_bias, d_ids_, d_weights_, d_scores_, d_biased_, router_, tokens, stream,
                    d_counters_);
  grouped_ = tokens > kGroupTokens;
  if (!grouped_) {
    // The slot form can write a rank's contiguous TP4 units directly.
    const int slots = tokens * (K + 1);
    step_order_ = d_order1_;
    step_runs_ = nullptr;
    if (tokens == 1 && positions) {
      ergo_prepare_single_routes(positions, d_order_, routes, K, out_loc_, stream);
      step_order_ = d_order_;
    } else if (tokens > 1) {
      // Consume the prefetched shared up matrix before routed experts evict
      // it. Keep the shared rows together so the run reads it only once.
      launch_moe_slot_order(d_ids_, d_order_, slots, K, E, stream, /*shared_early=*/true, d_runs_, positions);
      step_order_ = d_order_;
      step_runs_ = d_runs_;
    }
    launch_exl3_moe_rotate_slots(x, static_cast<size_t>(H), d_ids_, step_order_, views, slots, K, H, E * 3, I_s, 1,
                                 d_xh_up_, nullptr, static_cast<size_t>(H), stream);
    const bool direct = contiguous_tp4(act_units);
    uint16_t* dst = direct ? act_wire + static_cast<size_t>(rank_) * tokens * unit : d_act_;
    launch_exl3_moe_slot_up_relu2(d_xh_up_, static_cast<size_t>(H), d_ids_, step_order_, step_runs_, views,
                                  inter_max_, H, w.up_bits, w.shared_bits, dst, inter_max_, slots, K, E * 3, I_s,
                                  stream, exchange_stages(exl3_.up_stages, tokens, world_), direct);
    if (!direct)
      ergo_act_pack(d_act_, static_cast<size_t>(inter_max_), step_order_, slots, K, I, I_s, xl_.routed_stride,
                    xl_.shared_off, unit, act_wire, act_units, max_tokens_, tokens, rank_, stream);
    return;
  }
  // The grouped form of enqueue_routes_grouped. The up products write this
  // rank's pieces, their squared ReLU taken in the store, through a row
  // map: a routed row at its slot of the token's unit, counted in routed
  // pieces, the shared row behind them, counted in shared pieces.
  const size_t Hs = static_cast<size_t>(H);
  const int routed_rows = tokens * K;
  launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream, positions, true);
  ergo_route_out_rows(d_slot_row_, d_out_row_, tokens, K, stream, d_rows_ + routed_rows);
  ergo_act_out_rows(d_out_row_, d_act_row_, tokens, K, unit / xl_.routed_stride,
                    unit / xl_.shared_stride, xl_.shared_off / xl_.shared_stride, act_units,
                    max_tokens_, rank_, stream);
  const size_t routed_stride = static_cast<size_t>(xl_.routed_stride),
               shared_stride = static_cast<size_t>(xl_.shared_stride);
  DGPP_CUDA_OK(cudaMemcpyAsync(h_segs_, d_segs_, static_cast<size_t>(E) * sizeof(MoeSegment), cudaMemcpyDeviceToHost,
                               stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  // The routed sub-segments in batches of rows that stand together and fit
  // the rotated rows' buffer, then the shared segment's pieces.
  n_sub_ = 0;
  batches_.clear();
  narrow_.clear();
  wide_.clear();
  int lo = 0, hi = 0;
  const auto close_batch = [&] {
    if (narrow_.empty() && wide_.empty()) return;
    ExchangeBatch batch{n_sub_, static_cast<int>(narrow_.size()), static_cast<int>(wide_.size()), lo};
    for (const MoeSegment& sub : narrow_) h_sub_[n_sub_++] = sub;
    for (const MoeSegment& sub : wide_) h_sub_[n_sub_++] = sub;
    batches_.push_back(batch);
    narrow_.clear();
    wide_.clear();
  };
  for (int e = 0; e < E; ++e) {
    const MoeSegment seg = h_segs_[e];
    for (int r = 0; r < seg.rows;) {
      // A block of the wide form where the segment still holds the rows for it.
      const int left = seg.rows - r;
      const bool wide = exl3_.use_wide(left);
      MoeSegment sub = seg;
      sub.row0 = seg.row0 + r;
      sub.rows = std::min(wide ? kExl3MoeWideGroupRows : kExl3MoeGroupRows, left);
      r += sub.rows;
      const bool open = !narrow_.empty() || !wide_.empty();
      if (open && std::max(hi, sub.row0 + sub.rows) - std::min(lo, sub.row0) > batch_rows_) close_batch();
      if (narrow_.empty() && wide_.empty()) {
        lo = sub.row0;
        hi = sub.row0 + sub.rows;
      } else {
        lo = std::min(lo, sub.row0);
        hi = std::max(hi, sub.row0 + sub.rows);
      }
      (wide ? wide_ : narrow_).push_back(sub);
    }
  }
  close_batch();
  n_shared_sub_ = 0;
  for (int r = 0; r < tokens; r += batch_rows_)
    h_sub_[n_sub_ + n_shared_sub_++] = MoeSegment{routed_rows + r, std::min(batch_rows_, tokens - r), E};
  DGPP_CUDA_OK(cudaMemcpyAsync(d_sub_, h_sub_, static_cast<size_t>(n_sub_ + n_shared_sub_) * sizeof(MoeSegment),
                               cudaMemcpyHostToDevice, stream));
  const int G = kExl3MoeGroupRows, GW = kExl3MoeWideGroupRows;
  for (const ExchangeBatch& b : batches_) {
    uint16_t* xh = rows_from(d_gather_, b.row0, Hs);
    const MoeSegment* narrow = d_sub_ + b.first;
    const MoeSegment* wide = narrow + b.narrow;
    launch_exl3_moe_rotate_segments(x, Hs, narrow, b.narrow, G, views, 1, H, xh, nullptr, Hs, stream, d_rows_);
    launch_exl3_moe_rotate_segments(x, Hs, wide, b.wide, GW, views, 1, H, xh, nullptr, Hs, stream, d_rows_);
    launch_exl3_moe_grouped_bf16(xh, Hs, narrow, b.narrow, G, views, 1, w.up_bits, act_wire,
                                 routed_stride, I, H, stream, d_act_row_, G, /*relu2=*/true);
    launch_exl3_moe_grouped_bf16(xh, Hs, wide, b.wide, GW, views, 1, w.up_bits, act_wire,
                                 routed_stride, I, H, stream, d_act_row_, GW, /*relu2=*/true);
  }
  for (int j = 0; j < n_shared_sub_; ++j) {
    const MoeSegment piece = h_sub_[n_sub_ + j];
    uint16_t* xh = rows_from(d_gather_, piece.row0, Hs);
    const MoeSegment* seg = d_sub_ + n_sub_ + j;
    launch_exl3_moe_rotate_segments(x, Hs, seg, 1, piece.rows, views, 1, H, xh, nullptr, Hs, stream, d_rows_);
    launch_exl3_moe_grouped_bf16(xh, Hs, seg, 1, piece.rows, views, 1, w.shared_bits, act_wire,
                                 shared_stride, I_s, H, stream, d_act_row_,
                                 shared_block_rows(piece.rows), /*relu2=*/true);
  }
}

void ErgoMoeLayer::enqueue_down_cols(const ErgoMoeResident& w, const MoeExpertView* views, int tokens,
                                     const uint16_t* act_wire, const int32_t* act_units, uint16_t* routes,
                                     uint16_t* squares, cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (!gather_ || !act_wire || !routes || !squares || !views) throw std::invalid_argument("ErgoMoeLayer: null pointer");
  const int K = router_.top_k, E = router_.n_experts;
  MoeGatheredRows g;
  g.base = act_wire;
  g.units = act_units;
  g.unit_stride = max_tokens_;
  g.tokens = tokens;
  g.unit_elems = act_unit_elems();
  g.routed_piece = xl_.routed_piece;
  g.shared_piece = xl_.shared_piece;
  g.routed_heavy_from = xl_.routed_heavy_from;
  g.shared_heavy_from = xl_.shared_heavy_from;
  g.routed_stride = xl_.routed_stride;
  g.shared_off = xl_.shared_off;
  if (!grouped_) {
    const int slots = tokens * (K + 1);
    const size_t stride = static_cast<size_t>(shared_full_);
    // Both the singleton order and the shared-first runs in enqueue_up_pieces
    // put exactly one shared position per token at the front, even with padding.
    if (contiguous_tp4(act_units)) {
      ergo_rotate_down_tp4(act_wire, d_ids_, step_order_, views, E * 3, tokens, d_xh_down_, stream);
    } else {
      launch_exl3_moe_rotate_slots(nullptr, 0, d_ids_, step_order_, views, slots, K, shared_full_, E * 3, shared_full_,
                                   2, d_xh_down_, nullptr, stride, stream, g);
    }
    launch_exl3_moe_slot_down_rows(d_xh_down_, stride, d_ids_, step_order_, step_runs_, views, out_loc_, w.down_bits,
                                   w.shared_bits, routes, out_loc_, slots, K, E * 3, shared_full_, stream,
                                   exchange_stages(exl3_.down_stages, tokens, world_));
  } else {
    // Whole rows a batch at a time, the routed batches at the routed width
    // and the shared pieces at the shared width, each rotated into the
    // batch buffer and multiplied before the next.
    const int G = kExl3MoeGroupRows, GW = kExl3MoeWideGroupRows;
    const size_t If = static_cast<size_t>(inter_full_), Sf = static_cast<size_t>(shared_full_);
    const size_t cols = static_cast<size_t>(out_loc_);
    for (const ExchangeBatch& b : batches_) {
      uint16_t* full = rows_from(d_gather_, b.row0, If);
      const MoeSegment* narrow = d_sub_ + b.first;
      const MoeSegment* wide = narrow + b.narrow;
      launch_exl3_moe_rotate_segments(nullptr, 0, narrow, b.narrow, G, views, 2, inter_full_, full, nullptr, If, stream,
                                      d_out_row_, g, K);
      launch_exl3_moe_rotate_segments(nullptr, 0, wide, b.wide, GW, views, 2, inter_full_, full, nullptr, If, stream,
                                      d_out_row_, g, K);
      launch_exl3_moe_grouped_bf16(full, If, narrow, b.narrow, G, views, 2, w.down_bits, routes, cols, out_loc_,
                                   inter_full_, stream, d_out_row_, G);
      launch_exl3_moe_grouped_bf16(full, If, wide, b.wide, GW, views, 2, w.down_bits, routes, cols, out_loc_,
                                   inter_full_, stream, d_out_row_, GW);
    }
    for (int j = 0; j < n_shared_sub_; ++j) {
      const MoeSegment piece = h_sub_[n_sub_ + j];
      uint16_t* full = rows_from(d_gather_, piece.row0, Sf);
      const MoeSegment* seg = d_sub_ + n_sub_ + j;
      launch_exl3_moe_rotate_segments(nullptr, 0, seg, 1, piece.rows, views, 2, shared_full_, full, nullptr, Sf, stream,
                                      d_out_row_, g, K);
      launch_exl3_moe_grouped_bf16(full, Sf, seg, 1, piece.rows, views, 2, w.shared_bits, routes, cols, out_loc_,
                                   shared_full_, stream, d_out_row_, shared_block_rows(piece.rows));
    }
  }
  ergo_route_squares(routes, tokens, out_loc_, K, squares, rank_, stream, positions);
}

void ErgoMoeLayer::enqueue_combine_cols(const ErgoMoeResident& w, const uint16_t* routes, const uint16_t* squares,
                                        int tokens, uint16_t* out_wire, const int32_t* out_units, cudaStream_t stream,
                                        const int64_t* positions) {
  if (tokens <= 0) return;
  ergo_moe_combine_cols(routes, squares, world_, d_ids_, d_weights_, w.expert_scale, w.shared_scale,
                        out_wire, out_units, max_tokens_, rank_, tokens, hidden_, out_begin_,
                        out_loc_, xl_.out_unit, router_.top_k, eps_, stream, positions);
}

void ErgoMoeLayer::enqueue_combine(const ErgoMoeResident& w, const uint16_t* routes, int tokens, uint16_t* out,
                                   cudaStream_t stream, const int32_t* listed, const int64_t* positions, int first) {
  if (tokens <= 0) return;
  const size_t k = router_.top_k;
  ergo_moe_combine(routes + first * (k + 1) * hidden_, d_ids_ + first * k, d_weights_ + first * k,
                   w.expert_scale, w.shared_scale, out + static_cast<size_t>(first) * hidden_, d_rnorm_, tokens,
                   hidden_, router_.top_k, eps_, stream, nullptr, 0, listed, positions ? positions + first : nullptr);
}

void ErgoMoeLayer::enqueue_ep_partials(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x,
                                       int tokens, uint16_t* routes, uint16_t* ep_buf, cudaStream_t stream,
                                       const int64_t* positions) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_) throw std::invalid_argument("ErgoMoeLayer: tokens exceed max_tokens");
  if (!x || !routes || !ep_buf || !views || !w.router || !w.router_bias || !w.expert_scale)
    throw std::invalid_argument("ErgoMoeLayer: null pointer");
  if (!exl3_moe_rows_widths_ok(w.up_bits, w.shared_bits) || !exl3_moe_rows_widths_ok(w.down_bits, w.shared_bits))
    throw std::invalid_argument("ErgoMoeLayer: the layer's EXL3 widths are not compiled (routed 2 to 6, shared 5 or 6)");
  const int H = hidden_, K = router_.top_k, E = router_.n_experts;
  const int I_s = static_cast<int>(w.local_shared_inter);
  const int e_begin = w.expert_begin, e_end = w.expert_begin + w.expert_count;
  launch_moe_router(x, w.router, w.router_bias, d_ids_, d_weights_, d_scores_, d_biased_, router_, tokens, stream,
                    d_counters_);
  grouped_ = tokens > kGroupTokens;
  if (grouped_) return enqueue_ep_partials_grouped(w, views, x, tokens, routes, ep_buf, stream, positions);
  const int slots = tokens * (K + 1);
  const bool include_shared = I_s > 0;
  const int32_t* order = d_order_;
  const int32_t* runs = nullptr;
  if (tokens == 1) {
    ergo_prepare_single_routes_ep(d_ids_, positions, d_order_, K, e_begin, e_end, stream, include_shared);
  } else {
    launch_moe_slot_order(d_ids_, d_order_, slots, K, E, stream, /*shared_early=*/false, d_runs_, positions, e_begin,
                          e_end, include_shared);
    runs = d_runs_;
  }
  launch_exl3_moe_rotate_slots(x, static_cast<size_t>(H), d_ids_, order, views, slots, K, H, E * 3, I_s, 1, d_xh_up_,
                               nullptr, static_cast<size_t>(H), stream);
  launch_exl3_moe_slot_up_relu2(d_xh_up_, static_cast<size_t>(H), d_ids_, order, runs, views, inter_max_, H, w.up_bits,
                                w.shared_bits, d_act_, inter_max_, slots, K, E * 3, I_s, stream, exl3_.up_stages);
  launch_exl3_moe_rotate_slots(d_act_, static_cast<size_t>(inter_max_), d_ids_, order, views, slots, K, inter_max_,
                               E * 3, I_s, 2, d_xh_down_, nullptr, static_cast<size_t>(inter_max_), stream);
  launch_exl3_moe_slot_down_rows(d_xh_down_, static_cast<size_t>(inter_max_), d_ids_, order, runs, views, H,
                                 w.down_bits, w.shared_bits, routes, H, slots, K, E * 3, I_s, stream, exl3_.down_stages);
  uint16_t* ep_routed = ep_buf;
  uint16_t* ep_shared = ep_buf + static_cast<size_t>(tokens) * static_cast<size_t>(H);
  ergo_moe_ep_combine_routed(routes, d_ids_, d_weights_, w.expert_scale, ep_routed,
                             include_shared ? ep_shared : nullptr, d_rnorm_, tokens, H, K, e_begin, e_end, eps_,
                             stream, /*slot_row=*/nullptr, 0, 0, positions);
  if (!include_shared) ergo_zero_bf16(ep_shared, static_cast<int64_t>(tokens) * static_cast<int64_t>(H), stream);
}

void ErgoMoeLayer::enqueue_ep_partials_grouped(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x,
                                               int tokens, uint16_t* routes, uint16_t* ep_buf, cudaStream_t stream,
                                               const int64_t* positions) {
  const int H = hidden_, K = router_.top_k, E = router_.n_experts;
  const int I = static_cast<int>(w.local_inter), I_s = static_cast<int>(w.local_shared_inter);
  const int e_begin = w.expert_begin, e_end = w.expert_begin + w.expert_count;
  const size_t Hs = static_cast<size_t>(H), Is = static_cast<size_t>(inter_max_);
  const int routed_rows = tokens * K;
  launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream, positions, /*compact_shared=*/true);
  DGPP_CUDA_OK(cudaMemcpyAsync(h_segs_, d_segs_, static_cast<size_t>(E + 1) * sizeof(MoeSegment), cudaMemcpyDeviceToHost,
                               stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  const int G = kExl3MoeGroupRows, GW = kExl3MoeWideGroupRows;
  std::vector<MoeSegment> narrow_segs, wide_segs;
  for (int e = e_begin; e < e_end; ++e) {
    const MoeSegment seg = h_segs_[e];
    for (int r = 0; r < seg.rows;) {
      const int rem = seg.rows - r;
      const bool wide = exl3_.use_wide(rem);
      MoeSegment sub = seg;
      sub.row0 = seg.row0 + r;
      sub.rows = std::min(wide ? GW : G, rem);
      (wide ? wide_segs : narrow_segs).push_back(sub);
      r += sub.rows;
    }
  }
  const int n_narrow = static_cast<int>(narrow_segs.size());
  const int n_wide = static_cast<int>(wide_segs.size());
  const int n_sub = n_narrow + n_wide;
  for (int i = 0; i < n_narrow; ++i) h_sub_[i] = narrow_segs[static_cast<size_t>(i)];
  for (int i = 0; i < n_wide; ++i) h_sub_[n_narrow + i] = wide_segs[static_cast<size_t>(i)];
  const int local_row0 = w.expert_count > 0 ? h_segs_[e_begin].row0 : 0;
  const int local_end = w.expert_count > 0 ? h_segs_[e_end - 1].row0 + h_segs_[e_end - 1].rows : 0;
  const int local_rows = local_end - local_row0;
  const int shared_rows = h_segs_[E].rows;
  const MoeSegment* shared = d_segs_ + E;
  uint16_t* ep_routed = ep_buf;
  uint16_t* ep_shared = ep_buf + static_cast<size_t>(tokens) * Hs;
  if (n_sub > 0) {
    DGPP_CUDA_OK(cudaMemcpyAsync(d_sub_, h_sub_, static_cast<size_t>(n_sub) * sizeof(MoeSegment), cudaMemcpyHostToDevice,
                                 stream));
    const MoeSegment* narrow = d_sub_;
    const MoeSegment* wide = d_sub_ + n_narrow;
    if (n_narrow > 0) {
      launch_exl3_moe_rotate_segments(x, Hs, narrow, n_narrow, G, views, 1, H, d_gather_, nullptr, Hs, stream, d_rows_);
      launch_exl3_moe_grouped_bf16(d_gather_, Hs, narrow, n_narrow, G, views, 1, w.up_bits, d_gact_, Is, I, H, stream,
                                   nullptr, G);
    }
    if (n_wide > 0) {
      launch_exl3_moe_rotate_segments(x, Hs, wide, n_wide, GW, views, 1, H, d_gather_, nullptr, Hs, stream, d_rows_);
      launch_exl3_moe_grouped_bf16(d_gather_, Hs, wide, n_wide, GW, views, 1, w.up_bits, d_gact_, Is, I, H, stream,
                                   nullptr, GW);
    }
    ergo_relu2_rows_bf16(d_gact_ + static_cast<size_t>(local_row0) * Is, Is, local_rows, I, stream);
    if (n_narrow > 0) {
      launch_exl3_moe_rotate_segments(d_gact_, Is, narrow, n_narrow, G, views, 2, I, d_gact_, nullptr, Is, stream);
      launch_exl3_moe_grouped_bf16(d_gact_, Is, narrow, n_narrow, G, views, 2, w.down_bits, routes, Hs, H, I, stream,
                                   nullptr, G);
    }
    if (n_wide > 0) {
      launch_exl3_moe_rotate_segments(d_gact_, Is, wide, n_wide, GW, views, 2, I, d_gact_, nullptr, Is, stream);
      launch_exl3_moe_grouped_bf16(d_gact_, Is, wide, n_wide, GW, views, 2, w.down_bits, routes, Hs, H, I, stream,
                                   nullptr, GW);
    }
  }
  if (I_s > 0 && shared_rows > 0) {
    const int sblock = shared_block_rows(shared_rows);
    if (positions) zero_padding_rows_bf16(ep_shared, positions, tokens, H, stream);
    launch_exl3_moe_rotate_segments(x, Hs, shared, 1, shared_rows, views, 1, H, d_gather_, nullptr, Hs, stream, d_rows_);
    launch_exl3_moe_grouped_bf16(d_gather_, Hs, shared, 1, shared_rows, views, 1, w.shared_bits, d_gact_, Is, I_s, H,
                                 stream, nullptr, sblock);
    ergo_relu2_rows_bf16(d_gact_ + static_cast<size_t>(routed_rows) * Is, Is, shared_rows, I_s, stream);
    launch_exl3_moe_rotate_segments(d_gact_, Is, shared, 1, shared_rows, views, 2, I_s, d_gact_, nullptr, Is, stream);
    launch_exl3_moe_grouped_bf16(d_gact_, Is, shared, 1, shared_rows, views, 2, w.shared_bits, ep_shared, Hs, H, I_s,
                                 stream, d_rows_, sblock);
  } else {
    ergo_zero_bf16(ep_shared, static_cast<int64_t>(tokens) * static_cast<int64_t>(H), stream);
  }
  ergo_moe_ep_combine_routed(routes, d_ids_, d_weights_, w.expert_scale, ep_routed, /*out_shared=*/nullptr, d_rnorm_,
                             tokens, H, K, e_begin, e_end, eps_, stream, d_slot_row_, local_row0, local_rows, positions);
}

void ErgoMoeLayer::enqueue_ep_finish(const ErgoMoeResident& w, const uint16_t* ep_buf, int tokens, uint16_t* out,
                                     cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  const uint16_t* ep_routed = ep_buf;
  const uint16_t* ep_shared = ep_buf + static_cast<size_t>(tokens) * static_cast<size_t>(hidden_);
  ergo_moe_ep_finish(ep_routed, ep_shared, w.shared_scale, out, d_rnorm_, tokens, hidden_, eps_, stream, positions);
}

}  // namespace dgpp
