#include "models/dsv41/csa2_layer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "engine/boundary_reducer.hpp"
#include "kernels/act_quant.hpp"
#include "kernels/dsa.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_a8w4.hpp"
#include "kernels/pdl.cuh"
#include "kernels/scale_gemm.hpp"

namespace dgpp {
namespace {
size_t align256(size_t b) { return (b + 255) / 256 * 256; }
int64_t round_up_to(int64_t v, int64_t g) { return (v + g - 1) / g * g; }
}  // namespace

void Csa2Config::validate(const Csa2Config& c) {
  auto fail = [](const char* what) { throw std::invalid_argument(std::string("csa2 layer: ") + what); };
  if (c.hidden <= 0 || c.hidden % 32 != 0) fail("hidden must be a positive multiple of 32");
  if (c.q_lora <= 0 || c.q_lora % 32 != 0) fail("q_lora must be a positive multiple of 32");
  if (c.o_lora <= 0 || c.o_lora % 32 != 0) fail("o_lora must be a positive multiple of 32");
  if (c.tp <= 0 || c.num_heads % c.tp != 0 || c.o_groups % c.tp != 0 || c.num_heads % c.o_groups != 0)
    fail("heads and groups must divide by tp, heads by groups");
  if (c.local_heads() < 4 || (c.local_heads() & (c.local_heads() - 1)) != 0)
    fail("local heads must be a power of two >= 4 (the attention head-group tiling)");
  if (c.index_heads != 32) fail("the selection kernels pin 32 index heads");
  // The select networks' bound (kernels/topk_select.cuh): the release's 512,
  // or the 2048 a deployment widens the index budget to (engine.index_topk).
  if (c.index_topk <= 0 || (c.index_topk & (c.index_topk - 1)) != 0 || c.index_topk > kDsaSelectMaxK)
    fail("index_topk must be a power of two <= 2048 (the select networks)");
  if (c.candidate_block <= 0 || c.candidate_blocks <= 0 || c.candidate_blocks > kCsa2CandidateMaxBlocks ||
      (c.candidate_blocks & (c.candidate_blocks - 1)) != 0)
    fail("candidate_blocks must be a power of two <= 2048");
  if (c.window <= 0 || c.ring_slots < c.window + 16) fail("the ring must hold the window plus the spec rows");
  if (c.block_tokens <= 0 || c.block_tokens % 2 != 0) fail("block_tokens must be a positive even number");
  if (!(c.eps >= 0.f)) fail("eps");
}

Csa2Layer::Layout Csa2Layer::layout(const Csa2Config& cfg, int max_tokens, int64_t max_cache_tokens,
                                    int max_decode_rows, int decode_n_split, size_t dot_budget) {
  Csa2Config::validate(cfg);
  if (max_tokens <= 0 || max_cache_tokens <= 0) throw std::invalid_argument("csa2 layer: max_tokens / max_cache_tokens");
  // The decode batch's bound mirrors the engine's (dgpp::kDecodeRowsMax, 96
  // — sixteen DSpark slots at the five-row block since 2026-10-23, twelve
  // at 64 earlier that day; the header stays out of this CUDA unit); the
  // select workspace scales with it.
  constexpr int kCsa2MaxDecodeRows = 96;
  if (max_decode_rows <= 0 || max_decode_rows > kCsa2MaxDecodeRows || max_decode_rows > max_tokens)
    throw std::invalid_argument("csa2 layer: max_decode_rows must be in [1, min(96, max_tokens)]");
  if (decode_n_split <= 0 || dot_budget == 0) throw std::invalid_argument("csa2 layer: decode_n_split / dot_budget");
  const int lh = cfg.local_heads(), lg = cfg.local_groups();
  const size_t T = static_cast<size_t>(max_tokens);
  Layout L;
  size_t off = 0;
  const auto alloc = [&](size_t bytes) {
    off = align256(off);
    const size_t at = off;
    off += std::max<size_t>(bytes, 16);
    return at;
  };
  L.max_entries = round_up_to(max_cache_tokens, kEntryPad);
  // The prefill scorer's logits tile: `dot_budget` bytes of fp32 rows (the
  // fused scorer writes per-row logits only; the per-head dot buffer is
  // gone), at least one row at the pool's full width.
  int tile_cap = static_cast<int>(dot_budget / (size_t(L.max_entries) * 4));
  tile_cap = std::max(1, std::min(tile_cap, max_tokens));
  L.tile_cap = tile_cap;
  L.ws_slots = std::max(std::max(max_decode_rows, 8) * std::max(decode_n_split, 8), kPrefillAttnRows * kPrefillSplit);
  L.ws_win_rows = std::max(std::max(max_decode_rows, 8), kPrefillAttnRows);
  L.qr = alloc(T * cfg.q_lora * 2);
  L.kv = alloc(T * kCsa2Latent * 2);
  L.q = alloc(T * lh * kCsa2Latent * 2);
  L.o = alloc(T * lh * kCsa2Latent * 2);
  L.oa = alloc(T * lg * cfg.o_lora * 2);
  L.idx_q = alloc(T * cfg.index_heads * kCsa2IndexDim * 2);
  // Only the chosen indices cross the FFN. The expert down projection
  // can reuse the prefill scores along with the projection buffers.
  L.logits = alloc(size_t(tile_cap) * size_t(L.max_entries) * 4);
  L.q_fp8 = alloc(T * cfg.index_heads * kCsa2IndexDim);
  L.q_scale = alloc(T * cfg.index_heads * 4);
  L.w = alloc(T * cfg.index_heads * 2);
  L.w_folded = alloc(T * cfg.index_heads * 4);
  L.comp_kv = alloc(T * kCsa2Latent * 4);
  L.comp_score = alloc(T * kCsa2Latent * 4);
  L.latent = alloc(T * kCsa2Latent * 2);
  L.ik = alloc(T * kCsa2IndexDim * 2);
  L.pos = alloc(T * 8);
  L.req_ids = alloc(T * 4);
  L.req_zero = alloc(T * 4);
  L.slots = alloc(T * 8);
  L.pos_sel = alloc(T * 8);
  L.entries = alloc(T * 8);
  L.ent_pos = alloc(T * 8);
  L.scratch_pos = alloc(T * 8);
  L.iota = alloc(T * 8);
  L.one_block = alloc(16);
  L.wlist = alloc(T * cfg.window * 4);
  L.wcounts = alloc(T * 4);
  L.dlist = alloc(size_t(max_decode_rows) * size_t(cfg.window + kMaxDraftBlock) * 4);
  L.dcounts = alloc(size_t(max_decode_rows) * 4);
  L.wscratch = alloc((size_t(cfg.window) - 1 + T) * latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent));
  L.topk = alloc(T * cfg.index_topk * 4);
  L.counts = alloc(T * 4);
  L.cand = alloc(T * cfg.candidate_blocks * 4);
  L.cand_counts = alloc(T * 4);
  L.m_main = alloc(size_t(L.ws_slots) * lh * 4);
  L.l_main = alloc(size_t(L.ws_slots) * lh * 4);
  L.c_main = alloc(size_t(L.ws_slots) * lh * kCsa2Latent * 4);
  // The window partials carry a split dimension too (the decode fix below):
  // sized like the main source so a small-row window can fill the GPU.
  L.m_win = alloc(size_t(L.ws_slots) * lh * 4);
  L.l_win = alloc(size_t(L.ws_slots) * lh * 4);
  L.c_win = alloc(size_t(L.ws_slots) * lh * kCsa2Latent * 4);
  // The split groups' partials (one per kAttnSplitGroup splits) and the
  // groups' tickets per row pair (the listed kernel's 32 M-rows), both
  // sources (2026-10-23).
  const size_t grp_slots = size_t(L.ws_slots) / kAttnSplitGroup + 1;
  L.m_grp_main = alloc(grp_slots * lh * 4);
  L.l_grp_main = alloc(grp_slots * lh * 4);
  L.c_grp_main = alloc(grp_slots * lh * kCsa2Latent * 4);
  L.m_grp_win = alloc(grp_slots * lh * 4);
  L.l_grp_win = alloc(grp_slots * lh * 4);
  L.c_grp_win = alloc(grp_slots * lh * kCsa2Latent * 4);
  const size_t row_pairs = (size_t(std::max(max_decode_rows, 8)) * lh + 31) / 32;
  L.tickets_per_source = row_pairs * (size_t(std::max(decode_n_split, 8)) / kAttnSplitGroup + 1);
  L.tickets = alloc(2 * L.tickets_per_source * 4);
  L.gather_k = alloc(size_t(L.max_entries) * kCsa2IndexDim);
  L.gather_scale = alloc(size_t(L.max_entries) * 4);
  L.select_ws = alloc(dsa_select_workspace_bytes(max_decode_rows, L.max_entries));
  L.counter = alloc(16);
  L.violations = alloc(16);
  // The prefill tiles' staged copy (the listed tensor-core kernel's head
  // tiling): its lists name main entries or rows of the window scratch.
  if (lh >= 16 && lh % 16 == 0) {
    L.stage_tokens = std::max<int64_t>(L.max_entries, int64_t(cfg.window) - 1 + max_tokens);
    L.stage_slots = dsa_attn_stage_slots(kCsa2Latent, L.stage_tokens);
    L.stage = alloc(dsa_attn_stage_bytes(L.stage_tokens, L.stage_slots, kCsa2Latent));
  }
  if (cfg.exl3) {
    // The EXL3 launchers' workspace: the widest of the layer's sites (the
    // rotated rows at 64 x k fp16 and the split partials the narrow shapes
    // take; kernels/exl3_gemv.hpp exl3_gemm_ws_bytes_for).
    const int hpg = cfg.heads_per_group();
    const std::pair<int, int> sites[] = {
        {cfg.q_lora, cfg.hidden},          {kCsa2Latent, cfg.hidden},           {lh * kCsa2Latent, cfg.q_lora},
        {cfg.index_heads * kCsa2IndexDim, cfg.q_lora}, {cfg.o_lora, hpg * kCsa2Latent}, {cfg.hidden, lg * cfg.o_lora},
        {kCsa2IndexDim, kCsa2Latent}};
    size_t bytes = 0;
    for (const auto& nk : sites) bytes = std::max(bytes, exl3_gemm_ws_bytes_for(nk.first, nk.second));
    // Reuse the split workspace for up to 2,048 rotated prompt rows.
    // The narrowest TP2 projection needs that many to fill the GPU.
    if (cfg.hidden == 5120 && lh == 32 && max_tokens >= 512)
      bytes = std::max(bytes, exl3_gemm_ws_bytes(cfg.hidden, cfg.hidden, 1) +
                               size_t(std::min(max_tokens, 2048)) * cfg.hidden * sizeof(uint16_t));
    L.exl3_ws_bytes = bytes;
    L.exl3_ws = alloc(bytes);
  }
  L.total = align256(off);
  return L;
}

size_t Csa2Layer::scratch_bytes(const Csa2Config& cfg, int max_tokens, int64_t max_cache_tokens, int max_decode_rows,
                                int decode_n_split, size_t dot_budget, size_t* projection_bytes) {
  const Layout l = layout(cfg, max_tokens, max_cache_tokens, max_decode_rows, decode_n_split, dot_budget);
  // The projection buffers and the score tile are transient. Keep the
  // index query codes and scales readable in a layer trace.
  if (projection_bytes) *projection_bytes = l.q_fp8;
  return l.total;
}

Csa2Layer::Csa2Layer(IGemm& gemm, const Csa2Config& cfg, int max_tokens, int64_t max_cache_tokens, void* scratch,
                     size_t scratch_capacity, void* gemm_workspace, size_t gemm_ws_bytes, int max_decode_rows,
                     int decode_n_split, size_t dot_budget)
    : gemm_(gemm), cfg_(cfg), max_tokens_(max_tokens), max_cache_tokens_(max_cache_tokens),
      max_decode_rows_(max_decode_rows), decode_n_split_(decode_n_split), gemm_ws_(gemm_workspace),
      gemm_ws_bytes_(gemm_ws_bytes) {
  const Layout L = layout(cfg, max_tokens, max_cache_tokens, max_decode_rows, decode_n_split, dot_budget);
  if (scratch == nullptr || scratch_capacity < L.total) throw std::invalid_argument("csa2 layer: scratch too small");
  scratch_ = static_cast<uint8_t*>(scratch);
  tile_cap_ = L.tile_cap;
  max_entries_ = L.max_entries;
  ws_slots_ = L.ws_slots;
  ws_win_rows_ = L.ws_win_rows;
  attn_scale_ = static_cast<float>(std::pow(static_cast<double>(kCsa2Latent), -0.5));
  const auto at = [&](size_t off) { return scratch_ + off; };
  qr_ = reinterpret_cast<uint16_t*>(at(L.qr));
  kv_ = reinterpret_cast<uint16_t*>(at(L.kv));
  q_ = reinterpret_cast<uint16_t*>(at(L.q));
  o_ = reinterpret_cast<uint16_t*>(at(L.o));
  oa_ = reinterpret_cast<uint16_t*>(at(L.oa));
  idx_q_ = reinterpret_cast<uint16_t*>(at(L.idx_q));
  q_fp8_ = at(L.q_fp8);
  q_scale_ = reinterpret_cast<float*>(at(L.q_scale));
  iw_ = reinterpret_cast<uint16_t*>(at(L.w));
  w_folded_ = reinterpret_cast<float*>(at(L.w_folded));
  comp_kv_ = reinterpret_cast<float*>(at(L.comp_kv));
  comp_score_ = reinterpret_cast<float*>(at(L.comp_score));
  latent_ = reinterpret_cast<uint16_t*>(at(L.latent));
  ik_ = reinterpret_cast<uint16_t*>(at(L.ik));
  pos_ = reinterpret_cast<int64_t*>(at(L.pos));
  req_ids_ = reinterpret_cast<int32_t*>(at(L.req_ids));
  req_zero_ = reinterpret_cast<int32_t*>(at(L.req_zero));
  slots_ = reinterpret_cast<int64_t*>(at(L.slots));
  pos_sel_ = reinterpret_cast<int64_t*>(at(L.pos_sel));
  entries_ = reinterpret_cast<int64_t*>(at(L.entries));
  ent_pos_ = reinterpret_cast<int64_t*>(at(L.ent_pos));
  scratch_pos_ = reinterpret_cast<int64_t*>(at(L.scratch_pos));
  iota_ = reinterpret_cast<int64_t*>(at(L.iota));
  one_block_ = reinterpret_cast<int32_t*>(at(L.one_block));
  wlist_ = reinterpret_cast<int32_t*>(at(L.wlist));
  wcounts_ = reinterpret_cast<int32_t*>(at(L.wcounts));
  dlist_ = reinterpret_cast<int32_t*>(at(L.dlist));
  dcounts_ = reinterpret_cast<int32_t*>(at(L.dcounts));
  wscratch_ = at(L.wscratch);
  topk_ = reinterpret_cast<int32_t*>(at(L.topk));
  counts_ = reinterpret_cast<int32_t*>(at(L.counts));
  cand_ = reinterpret_cast<int32_t*>(at(L.cand));
  cand_counts_ = reinterpret_cast<int32_t*>(at(L.cand_counts));
  m_main_ = reinterpret_cast<float*>(at(L.m_main));
  l_main_ = reinterpret_cast<float*>(at(L.l_main));
  c_main_ = reinterpret_cast<float*>(at(L.c_main));
  m_win_ = reinterpret_cast<float*>(at(L.m_win));
  l_win_ = reinterpret_cast<float*>(at(L.l_win));
  c_win_ = reinterpret_cast<float*>(at(L.c_win));
  m_grp_main_ = reinterpret_cast<float*>(at(L.m_grp_main));
  l_grp_main_ = reinterpret_cast<float*>(at(L.l_grp_main));
  c_grp_main_ = reinterpret_cast<float*>(at(L.c_grp_main));
  m_grp_win_ = reinterpret_cast<float*>(at(L.m_grp_win));
  l_grp_win_ = reinterpret_cast<float*>(at(L.l_grp_win));
  c_grp_win_ = reinterpret_cast<float*>(at(L.c_grp_win));
  tickets_main_ = reinterpret_cast<int32_t*>(at(L.tickets));
  tickets_win_ = tickets_main_ + L.tickets_per_source;
  gather_k_ = at(L.gather_k);
  gather_scale_ = reinterpret_cast<float*>(at(L.gather_scale));
  logits_ = reinterpret_cast<float*>(at(L.logits));
  select_ws_ = at(L.select_ws);
  counter_ws_ = reinterpret_cast<int32_t*>(at(L.counter));
  violations_ = reinterpret_cast<unsigned*>(at(L.violations));
  stage_slots_ = L.stage_slots;
  stage_tokens_ = L.stage_tokens;
  stage_ws_ = L.stage_slots > 0 ? at(L.stage) : nullptr;
  if (cfg.exl3) {
    exl3_ws_ = at(L.exl3_ws);
    exl3_ws_bytes_ = L.exl3_ws_bytes;
  }
  // The constants: the iota, the zero request ids, the one-block table,
  // the select workspace and counters (zeroed once).
  std::vector<int64_t> iota(static_cast<size_t>(max_tokens));
  for (int i = 0; i < max_tokens; ++i) iota[static_cast<size_t>(i)] = i;
  DGPP_CUDA_OK(cudaMemcpy(iota_, iota.data(), iota.size() * 8, cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemset(req_zero_, 0, static_cast<size_t>(max_tokens) * 4));
  DGPP_CUDA_OK(cudaMemset(one_block_, 0, 16));
  DGPP_CUDA_OK(cudaMemset(select_ws_, 0, dsa_select_workspace_bytes(max_decode_rows, max_entries_)));
  DGPP_CUDA_OK(cudaMemset(counter_ws_, 0, 16));
  DGPP_CUDA_OK(cudaMemset(tickets_main_, 0, 2 * L.tickets_per_source * 4));  // the group tickets start at zero
  DGPP_CUDA_OK(cudaMemset(violations_, 0, 16));
  if (stage_ws_ != nullptr)  // the staged copy's bitmap is zero at rest
    DGPP_CUDA_OK(cudaMemset(stage_ws_, 0, static_cast<size_t>((stage_tokens_ + 31) / 32) * 4));
  if (cfg.exl3) DGPP_CUDA_OK(cudaMemset(exl3_ws_, 0, exl3_ws_bytes_));  // the GEMV's arrival counters start at zero
  DGPP_CUDA_OK(cudaMemset(wscratch_, 0, (size_t(cfg.window) - 1 + size_t(max_tokens)) * latent_row_bytes(Csa2StatePool::kRingFormat, kCsa2Latent)));
}

void Csa2Layer::rebind(const Csa2LayerWeights& w, int layer) {
  const bool exl3 = w.exl3();
  if (exl3 != cfg_.exl3)
    throw std::invalid_argument("csa2 layer: the weights' format (EXL3 / fp8) disagrees with the layer's config");
  if (w.q_norm == nullptr || w.kv_norm == nullptr || w.attn_sink == nullptr || w.inv_freq == nullptr)
    throw std::invalid_argument("csa2 layer: a null norm, sink or rotary table");
  const bool index_exl3 = w.idx_wq_b_x.tiles != nullptr;
  if (exl3) {
    if (w.wkv_x.tiles == nullptr || w.wq_b_x.tiles == nullptr || w.wo_b_x.tiles == nullptr ||
        (!w.wo_a_x.empty() && w.wo_a_x.size() != size_t(cfg_.local_groups())))
      throw std::invalid_argument("csa2 layer: a null EXL3 projection (or the wo_a groups are not the rank's)");
    for (const Exl3Matrix& g : w.wo_a_x)
      if (g.tiles == nullptr || g.rows != cfg_.o_lora || g.cols != int64_t(cfg_.heads_per_group()) * kCsa2Latent)
        throw std::invalid_argument("csa2 layer: an EXL3 wo_a group is null or off the config's geometry");
    if (w.wq_a_x.rows != cfg_.q_lora || w.wq_a_x.cols != cfg_.hidden || w.wkv_x.rows != kCsa2Latent ||
        w.wkv_x.cols != cfg_.hidden || w.wq_b_x.rows != int64_t(cfg_.local_heads()) * kCsa2Latent ||
        w.wq_b_x.cols != cfg_.q_lora || w.wo_b_x.rows != cfg_.hidden ||
        w.wo_b_x.cols != int64_t(cfg_.local_groups()) * cfg_.o_lora)
      throw std::invalid_argument("csa2 layer: EXL3 projection geometry disagrees with the config");
    if (index_exl3 && w.kv_source && (w.comp_wkv_x.tiles == nullptr || w.comp_wkv_x.rows != kCsa2Latent ||
                        w.comp_wkv_x.cols != cfg_.hidden || w.idx_wk_x.tiles == nullptr ||
                        w.idx_wk_x.rows != kCsa2IndexDim || w.idx_wk_x.cols != kCsa2Latent ||
                        (w.ratio == 2 && (w.comp_wgate_x.tiles == nullptr || w.comp_wgate_x.rows != kCsa2Latent ||
                                          w.comp_wgate_x.cols != cfg_.hidden))))
      throw std::invalid_argument("csa2 layer: a kv source needs its EXL3 compressor and index-key matrices");
    if (index_exl3 && (w.idx_wq_b_x.rows != int64_t(cfg_.index_heads) * kCsa2IndexDim ||
                       w.idx_wq_b_x.cols != cfg_.q_lora))
      throw std::invalid_argument("csa2 layer: an index source needs its EXL3 indexer query matrix");
  } else if (w.wq_a.payload == nullptr || w.wkv.payload == nullptr || w.wq_b.payload == nullptr ||
             w.wo_b.payload == nullptr || !w.wo_a_x.empty() || index_exl3) {
    throw std::invalid_argument("csa2 layer: a null projection");
  }
  if (w.wo_a_x.empty() && (w.wo_a.payload == nullptr || w.wo_a.rows != int64_t(cfg_.local_groups()) * cfg_.o_lora ||
                           w.wo_a.cols != int64_t(cfg_.heads_per_group()) * kCsa2Latent))
    throw std::invalid_argument("csa2 layer: missing or incorrectly shaped fp8 wo_a projection");
  if (w.kv_source && (index_exl3 != bool(w.idx_wk_x.tiles) || index_exl3 != bool(w.comp_wkv_x.tiles)))
    throw std::invalid_argument("csa2 layer: mixed compressor and indexer formats");
  if (w.ratio != 0 && w.ratio != 1 && w.ratio != 2) throw std::invalid_argument("csa2 layer: ratio must be 0, 1 or 2");
  if (w.ratio > 0 && w.cache_ord < 0) throw std::invalid_argument("csa2 layer: a compressing layer needs its cache");
  if (w.ratio == 0 && (w.kv_source || w.index_source || w.candidate_source || w.uses_candidates))
    throw std::invalid_argument("csa2 layer: a window-only layer owns no compressor, indexer or candidates");
  if (w.kv_source && ((!index_exl3 && (w.comp_wkv == nullptr || w.idx_wk == nullptr)) || w.comp_norm == nullptr ||
                      w.idx_k_norm == nullptr || (w.ratio == 2 && ((!index_exl3 && w.comp_wgate == nullptr) || w.tail_ord < 0))))
    throw std::invalid_argument("csa2 layer: a kv source needs its compressor and index-key weights");
  if (w.index_source && ((!index_exl3 && w.idx_wq_b.payload == nullptr) || w.idx_wp == nullptr))
    throw std::invalid_argument("csa2 layer: an index source needs its indexer weights");
  if ((w.candidate_source || w.uses_candidates) && !w.index_source)
    throw std::invalid_argument("csa2 layer: the candidate stages belong to index sources");
  if (w.candidate_source && w.uses_candidates) throw std::invalid_argument("csa2 layer: a candidate source uses no pool");
  if (!exl3 && (w.wq_a.rows != cfg_.q_lora || w.wq_a.cols != cfg_.hidden || w.wkv.rows != kCsa2Latent ||
                w.wkv.cols != cfg_.hidden || w.wq_b.rows != int64_t(cfg_.local_heads()) * kCsa2Latent ||
                w.wq_b.cols != cfg_.q_lora || w.wo_b.rows != cfg_.hidden ||
                w.wo_b.cols != int64_t(cfg_.local_groups()) * cfg_.o_lora))
    throw std::invalid_argument("csa2 layer: projection geometry disagrees with the config");
  if (!index_exl3 && w.index_source &&
      (w.idx_wq_b.rows != int64_t(cfg_.index_heads) * kCsa2IndexDim || w.idx_wq_b.cols != cfg_.q_lora))
    throw std::invalid_argument("csa2 layer: indexer geometry disagrees with the config");
  w_ = w;
  layer_ = layer;
}

bool Csa2Layer::prepare(int tokens) {
  if (tokens <= 0 || tokens > max_tokens_) throw std::invalid_argument("csa2 layer: prepare rows out of range");
  dsa_prepare_kernel_smem();
  csa2_prepare_kernel_smem();
  bool ok = true;
  ok &= gemm_.ensure_plan(tokens, kCsa2Latent, cfg_.hidden, DType::BF16, GemmOut::F32, size_t(cfg_.hidden));
  ok &= gemm_.ensure_plan(tokens, kCsa2Latent, cfg_.hidden, DType::BF16, GemmOut::BF16, size_t(cfg_.hidden));
  ok &= gemm_.ensure_plan(tokens, kCsa2IndexDim, kCsa2Latent, DType::BF16, GemmOut::BF16, size_t(kCsa2Latent));
  ok &= gemm_.ensure_plan(tokens, cfg_.index_heads, cfg_.hidden, DType::BF16, GemmOut::BF16, size_t(cfg_.hidden));
  return ok;
}

unsigned Csa2Layer::index_violations() const {
  unsigned v = 0;
  DGPP_CUDA_OK(cudaMemcpy(&v, violations_, 4, cudaMemcpyDeviceToHost));
  return v;
}

void Csa2Layer::require_shape(const SelShape& have, const SelShape& want, const char* what) const {
  if (have.kind != want.kind || have.rows != want.rows || have.start != want.start || have.req != want.req ||
      have.pos != want.pos)
    throw std::logic_error(std::string("csa2 layer: ") + what +
                           " reused by a call of another shape (the producing layer's enqueue must precede it "
                           "with the same rows, chunk and request)");
}

void Csa2Layer::validate_pool(const Csa2StatePool& pool) const {
  if (!pool.initialized()) throw std::invalid_argument("csa2 layer: the pool is not initialized");
  if (pool.shape().ring_slots != cfg_.ring_slots || pool.shape().block_tokens != cfg_.block_tokens)
    throw std::invalid_argument("csa2 layer: the pool's ring / block geometry disagrees with the config");
  if (layer_ < 0 || layer_ >= pool.shape().layers) throw std::invalid_argument("csa2 layer: rebind a layer first");
  if (w_.ratio > 0 && (w_.cache_ord >= pool.caches() || pool.cache_ratio(w_.cache_ord) != w_.ratio))
    throw std::invalid_argument("csa2 layer: the layer's cache ordinal / ratio disagrees with the pool");
  if (w_.ratio == 2 && w_.kv_source && w_.tail_ord >= pool.shape().tail_ordinals)
    throw std::invalid_argument("csa2 layer: tail ordinal out of the pool's range");
}

// ---- the projections -------------------------------------------------------------------------

// The decode projections' split-K (2026-10-19): the narrow matrices (wkv's
// 512 rows, wq_a's 1,280, a wo_a group's 1,024) under-fill the grid unsplit
// — in isolation 86, 161 and 136 GB/s at four rows against the 233.6 GB/s
// ceiling — and take the workspace so the k range splits across blocks
// (157, 168, 180 GB/s); wq_b, the indexer's wq_b and wo_b fill the grid
// already and lose 2–15 % to the split's reduce, so they stay unsplit
// (micro_mma_gemv_shapes -d). A row's chain is the split form's, the same
// whatever rows ride in the launch.
// The hidden rows as the release's fp8 projections read them: under the
// activation recipe one quantize-dequantized copy (the indexer's
// weights_proj and the compressors read the rows themselves).
const uint16_t* Csa2Layer::act_hidden(const uint16_t* h, int tokens, cudaStream_t stream) {
  if (!act_qdq_) return h;
  if (w_.exl3()) throw std::logic_error("csa2 layer: the fp8 block activation recipe takes the release's weights");
  if (tokens > max_tokens_) throw std::invalid_argument("csa2 layer: activation rows out of range");
  if (act_h_ == nullptr)
    DGPP_CUDA_OK(cudaMalloc(&act_h_, size_t(max_tokens_) * size_t(cfg_.hidden) * sizeof(uint16_t)));
  launch_act_qdq_fp8_block(h, size_t(cfg_.hidden), act_h_, size_t(cfg_.hidden), tokens, cfg_.hidden, stream);
  return act_h_;
}

namespace {
// A matrix the dense block-scaled form takes: F32 scales on the 32 x 32
// grid and a 16-byte aligned payload (absent matrices pass).
bool a8w8_matrix(const QuantMatrix& m) {
  return m.payload == nullptr || (m.scales != nullptr && m.scale_block_rows == 32 && m.scale_block_cols == 32 &&
                                  reinterpret_cast<uintptr_t>(m.payload) % 16 == 0);
}
}  // namespace

bool Csa2Layer::native_dense_shape() const {
  if (!act_native_dense_ || w_.exl3()) return false;
  const int lg = cfg_.local_groups(), K = cfg_.heads_per_group() * kCsa2Latent;
  return cfg_.hidden % 64 == 0 && cfg_.q_lora % 64 == 0 && K % 64 == 0 && (lg * cfg_.o_lora) % 64 == 0;
}

bool Csa2Layer::native_dense(int tokens) {
  return act_qdq_ && prefill_tile_ && native_dense_shape() && prepare_native_dense(tokens);
}

bool Csa2Layer::prepare_native_dense(int tokens) {
  if (!a8w8_matrix(w_.wq_a) || !a8w8_matrix(w_.wkv) || !a8w8_matrix(w_.wq_b) || !a8w8_matrix(w_.wo_a) ||
      !a8w8_matrix(w_.wo_b) || !a8w8_matrix(w_.idx_wq_b))
    return false;
  if (tokens > max_tokens_) throw std::invalid_argument("csa2 layer: activation rows out of range");
  if (act_codes_ == nullptr) {
    const size_t T = size_t(max_tokens_);
    const int wide = std::max({cfg_.hidden, cfg_.local_heads() * kCsa2Latent, cfg_.local_groups() * cfg_.o_lora});
    DGPP_CUDA_OK(cudaMalloc(&act_codes_, T * size_t(wide)));
    DGPP_CUDA_OK(cudaMalloc(&act_scales_, T * act_fp8_block_scale_stride(wide)));
    DGPP_CUDA_OK(cudaMalloc(&qr_codes_, T * size_t(cfg_.q_lora)));
    DGPP_CUDA_OK(cudaMalloc(&qr_scales_, T * act_fp8_block_scale_stride(cfg_.q_lora)));
  }
  return true;
}

// Repacking the two scale grids pays off on the large projections.
// Short prefills retain the kernel that consumes them in place.
void Csa2Layer::dense_prefill(const uint8_t* act, size_t act_stride, const uint8_t* scales, size_t scale_stride,
                              const uint8_t* weight, const float* weight_scales, uint16_t* out, size_t out_stride,
                              int m, int n, int k, cudaStream_t stream) {
  if (m >= 1024 && gemm_.try_mxfp8_bf16(act, act_stride, scales, scale_stride, weight, weight_scales,
                                        out, out_stride, m, n, k, gemm_ws_, gemm_ws_bytes_, stream))
    return;
  launch_dense_a8w8_bf16(act, act_stride, scales, scale_stride, weight, weight_scales, out, out_stride, m, n, k, stream);
}

// The hidden rows as wq_a's and wkv's codes.
void Csa2Layer::quant_hidden(const uint16_t* h, int tokens, cudaStream_t stream) {
  launch_act_quant_fp8_block(h, size_t(cfg_.hidden), act_codes_, size_t(cfg_.hidden), act_scales_,
                             act_fp8_block_scale_stride(cfg_.hidden), tokens, cfg_.hidden, stream);
}

void Csa2Layer::project_kv(const void* hidden_in, int tokens, const int64_t* pos, cudaStream_t stream) {
  if (native_dense(tokens)) {
    quant_hidden(static_cast<const uint16_t*>(hidden_in), tokens, stream);
    project_kv_rows(nullptr, tokens, pos, stream, /*from_codes=*/true);
    return;
  }
  project_kv_rows(act_hidden(static_cast<const uint16_t*>(hidden_in), tokens, stream), tokens, pos, stream);
}

void Csa2Layer::project_kv_rows(const uint16_t* h, int tokens, const int64_t* pos, cudaStream_t stream,
                                bool from_codes) {
  if (from_codes)
    dense_prefill(act_codes_, size_t(cfg_.hidden), act_scales_, act_fp8_block_scale_stride(cfg_.hidden),
                  w_.wkv.payload, w_.wkv.scales, kv_, size_t(kCsa2Latent), tokens, kCsa2Latent, cfg_.hidden,
                  stream);
  else if (w_.exl3())
    launch_exl3_gemm_bf16(h, size_t(cfg_.hidden), w_.wkv_x, kv_, tokens, kCsa2Latent, cfg_.hidden, 0, stream, exl3_ws_,
                          exl3_ws_bytes_);
  else
    launch_scale_gemm_grid_bf16(h, size_t(cfg_.hidden), w_.wkv.payload, w_.wkv.scales, kv_, tokens, kCsa2Latent,
                                cfg_.hidden, stream, 0, 5, 5, cfg_.dense_mma, gemm_ws_, gemm_ws_bytes_, prefill_tile_);
  csa2_rmsnorm_bf16(kv_, kCsa2Latent, w_.kv_norm, kv_, kCsa2Latent, tokens, kCsa2Latent, cfg_.eps, stream);
  if (pos) {
    csa2_rope_apply(kv_ + (kCsa2Latent - kCsa2Rope), kCsa2Latent, kCsa2Latent, 1, kCsa2Rope, pos, w_.inv_freq, false,
                    tokens, stream);
  }
}

// Wire records keep the activation codes and the original BF16 and
// FP32 projections. Only the query scale row has padding, zeroed up
// to the next 64-byte boundary.
namespace {
struct ProjectionLayout {
  int query;
  int scales;
  int ratio;
  bool index;

  __host__ __device__ int scale_bytes() const { return (scales + 63) / 64 * 64; }
  int bytes() const {
    const int comp = ratio == 2 ? 2 * kCsa2Latent * 4 : ratio == 1 ? kCsa2Latent * 2 : 0;
    return query + kCsa2Latent * 2 + scale_bytes() + (index ? 64 : 0) + comp;
  }
};

ProjectionLayout projection_layout(int query, const Csa2LayerWeights& w, bool publish, bool local_queries) {
  const int ratio = publish && w.kv_source ? w.ratio : 0;
  if (local_queries) return {0, 0, ratio, false};
  return {query, int(act_fp8_block_scale_stride(query)), ratio, w.index_source};
}

template <bool Pack>
__global__ void transfer_projections_kernel(uint8_t* packets, int bytes, ProjectionLayout layout,
                                              uint8_t* codes, uint8_t* scales, uint16_t* kv, uint16_t* iw,
                                              float* comp_kv, float* comp_score, uint16_t* latent) {
  dgpp_pdl_wait();
  const size_t r = blockIdx.x;
  const int t = threadIdx.x;
  uint8_t* record = packets + r * bytes;
  auto move = [&](void* field, int length) {
    for (int i = t; i < length / 16; i += blockDim.x) {
      auto& wire = reinterpret_cast<uint4*>(record)[i];
      auto& local = static_cast<uint4*>(field)[i];
      if constexpr (Pack) wire = local;
      else local = wire;
    }
    record += length;
  };
  move(codes + r * layout.query, layout.query);
  move(kv + r * kCsa2Latent, kCsa2Latent * 2);
  auto* local = scales + r * layout.scales;
  for (int i = t; i < layout.scale_bytes(); i += blockDim.x) {
    if constexpr (Pack) record[i] = i < layout.query / 32 ? local[i] : 0;
    else if (i < layout.query / 32) local[i] = record[i];
  }
  record += layout.scale_bytes();
  if (layout.index) move(iw + r * 32, 64);
  if (layout.ratio == 2) {
    move(comp_kv + r * kCsa2Latent, kCsa2Latent * 4);
    move(comp_score + r * kCsa2Latent, kCsa2Latent * 4);
  } else if (layout.ratio == 1) {
    move(latent + r * kCsa2Latent, kCsa2Latent * 2);
  }
}
}  // namespace

size_t Csa2Layer::projection_words(bool publish, bool local_queries) const {
  // Only rank-invariant inputs can choose an exchange format. In
  // particular, never pick it by inspecting local pointer alignment.
  if (!prefill_act_qdq_ || !prefill_dense_tile_ || !native_dense_shape()) return 0;
  return projection_layout(cfg_.q_lora, w_, publish, local_queries).bytes() / sizeof(uint16_t);
}

template <bool Pack>
void Csa2Layer::transfer_projections(void* packets, int tokens, bool publish, cudaStream_t stream, bool local_queries) {
  const auto layout = projection_layout(cfg_.q_lora, w_, publish, local_queries);
  transfer_projections_kernel<Pack><<<tokens, 128, 0, stream>>>(
      static_cast<uint8_t*>(packets), layout.bytes(), layout, qr_codes_, qr_scales_, kv_, iw_,
      comp_kv_, comp_score_, latent_);
  DGPP_CUDA_OK(cudaGetLastError());
}

void Csa2Layer::project_prefill(const uint16_t* hidden, int tokens, uint16_t* packets, bool publish,
                                cudaStream_t stream, int first_query) {
  const bool local = first_query >= 0;
  const int offset = std::max(0, first_query);
  if (!hidden || !packets || tokens <= 0 || offset > max_tokens_ - tokens ||
      !projection_words(publish, local) || !prepare_native_dense(tokens))
    throw std::invalid_argument("csa2 layer: invalid shared projection inputs");
  native_q_kv_rows(hidden, tokens, stream, offset);
  if (w_.kv_source && publish) {
    if (w_.ratio == 2) compress_project(hidden, tokens, comp_kv_, comp_score_, stream);
    if (w_.ratio == 1) compress_latent(hidden, tokens, stream);
  }
  if (w_.index_source) project_index_weights(hidden, tokens, stream, offset);
  transfer_projections<true>(packets, tokens, publish, stream, local);
}

// A span can contribute very few queries. Project all the owner's rows
// in this block at once, then apply rotary positions inside each span.
void Csa2Layer::project_owned_queries(const Csa2PrefillBlock& block, cudaStream_t stream) {
  const int rows = static_cast<int>(block.rows.size());
  if (!rows) return;
  if (cfg_.tp != 4 || rows > max_tokens_ / 4 || block.first_query < 0 || block.first_query > max_tokens_ - rows ||
      !block.heads.sink || !block.device_rows || !projection_words(true, true) || !prepare_native_dense(rows))
    throw std::invalid_argument("CSA2: invalid full-head query block");
  const int k = cfg_.q_lora, n = cfg_.local_heads() * kCsa2Latent;
  const size_t stride = act_fp8_block_scale_stride(k);
  for (int rank = 0; rank < cfg_.tp; ++rank) {
    const auto& w = block.heads.query[rank];
    dense_prefill(qr_codes_ + size_t(block.first_query) * k, k, qr_scales_ + block.first_query * stride,
                  stride, w.payload, w.scales, q_ + rank * n, cfg_.tp * n, rows, n, k, stream);
  }
}

namespace {
// The transport reduces the four BF16 partials in rank order in FP32.
// Reproduce the same fold locally and scatter only the owner's rows.
__global__ void fold_owned_outputs(const int32_t* indices, const uint16_t* partial, size_t stride,
                                   int hidden, uint16_t* out) {
  dgpp_pdl_wait();
  const int r = blockIdx.x;
  const int dst = indices[r];
  for (int col = threadIdx.x * 8; col < hidden; col += blockDim.x * 8) {
    float sum[8]{};
#pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
      const uint4 row = *reinterpret_cast<const uint4*>(partial + rank * stride + size_t(r) * hidden + col);
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[i] += bf16_bits_to_float(reinterpret_cast<const uint16_t*>(&row)[i]);
    }
    uint4 packed;
#pragma unroll
    for (int i = 0; i < 8; ++i) reinterpret_cast<uint16_t*>(&packed)[i] = float_to_bf16_bits(sum[i]);
    *reinterpret_cast<uint4*>(out + size_t(dst) * hidden + col) = packed;
  }
}
}  // namespace

void Csa2Layer::project_owned_outputs(const Csa2PrefillBlock& block, uint16_t* out, cudaStream_t stream) {
  const int rows = static_cast<int>(block.rows.size());
  if (!rows) return;
  const int h = cfg_.hidden, groups = cfg_.local_groups(), k = cfg_.heads_per_group() * kCsa2Latent;
  const int n = cfg_.o_lora, width = cfg_.o_groups * k, projected = cfg_.o_groups * n;
  // q_, oa_ and the activation codes now hold all heads on at most a
  // quarter of the usual row count. Reuse the idle BF16 o_ for the four
  // output partials, which together fit inside the full head width.
  if (!out || !block.device_rows || cfg_.tp != 4 || rows > max_tokens_ / 4 ||
      4 * h > width || h % 8 || k % 32 || n % 32)
    throw std::invalid_argument("CSA2: invalid full-head output block");
  for (int g = 0; g < cfg_.o_groups; ++g) {
    const auto& w = block.heads.output_a[g / groups];
    const size_t first = (g % groups) * n;
    dense_prefill(act_codes_ + g * k, width, act_scales_ + g * (k / 32), width / 32,
                  w.payload + first * k, w.scales + (first / 32) * (k / 32), oa_ + g * n,
                  projected, rows, n, k, stream);
  }
  launch_act_quant_fp8_block(oa_, projected, act_codes_, projected, act_scales_, projected / 32,
                             rows, projected, stream);
  const size_t stride = size_t(rows) * h;
  const int local = groups * n;
  for (int rank = 0; rank < cfg_.tp; ++rank) {
    const auto& w = block.heads.output_b[rank];
    dense_prefill(act_codes_ + rank * local, projected, act_scales_ + rank * (local / 32), projected / 32,
                  w.payload, w.scales, o_ + rank * stride, h, rows, h, local, stream);
  }
  fold_owned_outputs<<<rows, 128, 0, stream>>>(block.device_rows, o_, stride, h, out);
  DGPP_CUDA_OK(cudaGetLastError());
}

// Before positions are known the owner's rows can span several requests.
// Keep the normalized KV and the low-rank query in the native recipe.
void Csa2Layer::native_q_kv_rows(const uint16_t* hidden, int tokens, cudaStream_t stream, int offset) {
  quant_hidden(hidden, tokens, stream);
  dense_prefill(act_codes_, size_t(cfg_.hidden), act_scales_, act_fp8_block_scale_stride(cfg_.hidden),
                w_.wq_a.payload, w_.wq_a.scales, qr_, size_t(cfg_.q_lora), tokens, cfg_.q_lora, cfg_.hidden,
                stream);
  csa2_rmsnorm_bf16(qr_, cfg_.q_lora, w_.q_norm, qr_, cfg_.q_lora, tokens, cfg_.q_lora, cfg_.eps, stream);
  project_kv_rows(nullptr, tokens, nullptr, stream, /*from_codes=*/true);
  const size_t stride = act_fp8_block_scale_stride(cfg_.q_lora);
  launch_act_quant_fp8_block(qr_, cfg_.q_lora, qr_codes_ + size_t(offset) * cfg_.q_lora, cfg_.q_lora,
                             qr_scales_ + offset * stride, stride, tokens, cfg_.q_lora, stream);
}

void Csa2Layer::native_heads(int tokens, const int64_t* pos, bool rope_q, cudaStream_t stream) {
  const int lh = cfg_.local_heads();
  csa2_rope_apply(kv_ + (kCsa2Latent - kCsa2Rope), kCsa2Latent, kCsa2Latent, 1, kCsa2Rope, pos, w_.inv_freq, false,
                  tokens, stream);
  dense_prefill(qr_codes_, size_t(cfg_.q_lora), qr_scales_, act_fp8_block_scale_stride(cfg_.q_lora),
                w_.wq_b.payload, w_.wq_b.scales, q_, size_t(lh) * kCsa2Latent, tokens, lh * kCsa2Latent,
                cfg_.q_lora, stream);
  if (rope_q)
    csa2_rope_apply(q_ + (kCsa2Latent - kCsa2Rope), int64_t(lh) * kCsa2Latent, kCsa2Latent, lh, kCsa2Rope, pos,
                    w_.inv_freq, false, tokens, stream);
}

void Dsv41DecodeColumns::gather(uint16_t* buffer, int per_rank) const {
  if (!reducer->token_partition(buffer, 4, per_rank, /*gather=*/true))
    throw std::logic_error("decode: cannot gather projection columns");
}

void Csa2Layer::project_q_kv(const void* hidden_in, int tokens, const int64_t* pos, cudaStream_t stream, bool rope_q,
                             Dsv41DecodeColumns columns) {
  const int lh = cfg_.local_heads();
  if (native_dense(tokens)) {
    native_q_kv_rows(static_cast<const uint16_t*>(hidden_in), tokens, stream);
    native_heads(tokens, pos, rope_q, stream);
    return;
  }
  const uint16_t* h = act_hidden(static_cast<const uint16_t*>(hidden_in), tokens, stream);
  // wq_a and wkv read the same hidden: one decode launch for both when the
  // pair form holds (mma_gemv_pair_ok: the same split alone, whole blocks),
  // each row's chain its own launch's — one ramp and drain instead of two
  // (2026-10-20); otherwise the two launches.
  const bool paired = !w_.exl3() && cfg_.dense_mma && !prefill_tile_ &&
                      mma_gemv_pair_ok(w_.wq_a.payload, w_.wkv.payload, h, h, size_t(cfg_.hidden), tokens, cfg_.q_lora,
                                       kCsa2Latent, cfg_.hidden, gemm_ws_, gemm_ws_bytes_);
  if (w_.exl3()) {
    // The EXL3 launchers: wq_a, its norm, then wkv's chain (project_kv).
    launch_exl3_gemm_bf16(h, size_t(cfg_.hidden), w_.wq_a_x, qr_, tokens, cfg_.q_lora, cfg_.hidden, 0, stream, exl3_ws_,
                          exl3_ws_bytes_);
    csa2_rmsnorm_bf16(qr_, cfg_.q_lora, w_.q_norm, qr_, cfg_.q_lora, tokens, cfg_.q_lora, cfg_.eps, stream);
    project_kv_rows(h, tokens, pos, stream);
  } else if (paired) {
    const bool shard = columns.reducer && tokens <= Dsv41DecodeColumns::kMaxRows && cfg_.tp == 4 &&
                       cfg_.q_lora == 1280 && cfg_.hidden == 5120 && lh * kCsa2Latent >= 1792;
    if (shard) {
      // The attention output buffer is still idle. Each rank writes a
      // contiguous run of [tokens, 320 query + 128 latent] BF16 values.
      if (columns.rank < 0 || columns.rank >= 4) throw std::logic_error("CSA2: invalid column owner");
      const size_t q = size_t(columns.rank) * 320 * cfg_.hidden;
      const size_t kv = size_t(columns.rank) * 128 * cfg_.hidden;
      uint16_t* local = o_ + columns.rank * tokens * 448;
      launch_mma_gemv_fp8_bf16_pair(h, w_.wq_a.payload + q, w_.wq_a.scales + q / 1024, local, 320, 448,
                                    h, w_.wkv.payload + kv, w_.wkv.scales + kv / 1024, local + 320, 128, 448,
                                    cfg_.hidden, tokens, cfg_.hidden, 5, 5, stream, gemm_ws_, gemm_ws_bytes_,
                                    /*quarter=*/true);
      columns.gather(o_, tokens * 448);
    } else {
      launch_mma_gemv_fp8_bf16_pair(h, w_.wq_a.payload, w_.wq_a.scales, qr_, cfg_.q_lora, size_t(cfg_.q_lora), h,
                                    w_.wkv.payload, w_.wkv.scales, kv_, kCsa2Latent, size_t(kCsa2Latent), size_t(cfg_.hidden),
                                    tokens, cfg_.hidden, 5, 5, stream, gemm_ws_, gemm_ws_bytes_);
    }
    // The two norms and the kv rope in one launch (csa2_norms_rope, 2026-10-20).
    csa2_norms_rope(qr_, cfg_.q_lora, w_.q_norm, cfg_.q_lora, kv_, kCsa2Latent, w_.kv_norm, kCsa2Latent, cfg_.eps,
                    kCsa2Latent - kCsa2Rope, kCsa2Rope, pos, w_.inv_freq, tokens, stream, shard ? o_ : nullptr);
  } else {
    launch_scale_gemm_grid_bf16(h, size_t(cfg_.hidden), w_.wq_a.payload, w_.wq_a.scales, qr_, tokens, cfg_.q_lora,
                                cfg_.hidden, stream, 0, 5, 5, cfg_.dense_mma, gemm_ws_, gemm_ws_bytes_, prefill_tile_);
    csa2_rmsnorm_bf16(qr_, cfg_.q_lora, w_.q_norm, qr_, cfg_.q_lora, tokens, cfg_.q_lora, cfg_.eps, stream);
    project_kv_rows(h, tokens, pos, stream);
  }
  // wq_b and the indexer's wq_b read the normed low-rank query: one
  // quantize-dequantize in place serves both.
  if (act_qdq_)
    launch_act_qdq_fp8_block(qr_, size_t(cfg_.q_lora), qr_, size_t(cfg_.q_lora), tokens, cfg_.q_lora, stream);
  if (w_.exl3())
    launch_exl3_gemm_bf16(qr_, size_t(cfg_.q_lora), w_.wq_b_x, q_, tokens, lh * kCsa2Latent, cfg_.q_lora, 0, stream,
                          exl3_ws_, exl3_ws_bytes_);
  else
    launch_scale_gemm_grid_bf16(qr_, size_t(cfg_.q_lora), w_.wq_b.payload, w_.wq_b.scales, q_, tokens,
                                lh * kCsa2Latent, cfg_.q_lora, stream, 0, 5, 5, cfg_.dense_mma, nullptr, 0, prefill_tile_);
  if (rope_q)
    csa2_rope_apply(q_ + (kCsa2Latent - kCsa2Rope), int64_t(lh) * kCsa2Latent, kCsa2Latent, lh, kCsa2Rope, pos,
                    w_.inv_freq, false, tokens, stream);
}

void Csa2Layer::project_index_weights(const void* hidden_in, int tokens, cudaStream_t stream, int offset) {
  const int heads = cfg_.index_heads;
  gemm_.matmul(hidden_in, w_.idx_wp, iw_ + size_t(offset) * heads, tokens, heads, cfg_.hidden, DType::BF16, GemmOut::BF16,
               size_t(cfg_.hidden), gemm_ws_, gemm_ws_bytes_, stream);
}

namespace {
// Entry positions are inclusive and already account for compression.
// A replay can mix requests. Keep the full projection if any row ranks
// entries, and re-evaluate on device as a request crosses the threshold.
__global__ void index_query_gate_kernel(const int64_t* entries, int tokens, int keep, int32_t* skip,
                                        uint16_t* q, int width, uint16_t* weights) {
  dgpp_pdl_wait();
  bool all_fit = true;
  for (int i = 0; i < tokens; ++i) all_fit &= entries[i] < keep;
  if (blockIdx.x == 0 && threadIdx.x == 0) *skip = all_fit;
  if (!all_fit) return;
  // The fixed graph still rotates and quantizes these rows. Give both
  // kernels defined inputs even when the selector reads no scores.
  auto* row = reinterpret_cast<uint4*>(q + blockIdx.x * width);
  for (int i = threadIdx.x; i < width / 8; i += blockDim.x) row[i] = uint4{};
  const int heads = width / kCsa2IndexDim;
  if (weights)
    for (int i = threadIdx.x; i < heads; i += blockDim.x) weights[blockIdx.x * heads + i] = 0;
}
}  // namespace

void Csa2Layer::indexer_query(const void* hidden_in, int tokens, const int64_t* pos, cudaStream_t stream, int offset,
                              const int64_t* decode_entries) {
  const int heads = cfg_.index_heads;
  const size_t stride = act_fp8_block_scale_stride(cfg_.q_lora);
  const int32_t* weight_gate = nullptr;
  if (decode_entries && tokens <= 16 && !w_.idx_wq_b_x.tiles && !prefill_tile_ && cfg_.dense_mma &&
      mma_gemv_shape_ok(w_.idx_wq_b.payload, qr_, cfg_.q_lora, tokens, cfg_.q_lora)) {
    // Both selectors emit IDs directly when all visible entries fit.
    // Also bound the candidate producer by its own complete-block budget.
    int keep = cfg_.index_topk;
    if (w_.candidate_source)
      keep = int(std::min<int64_t>(keep, int64_t(cfg_.candidate_blocks) * cfg_.candidate_block));
    // The first key is scratch until selection overwrites it. Leave the
    // histogram and counters, which persist between launches, untouched.
    auto* skip = static_cast<int32_t*>(select_ws_);
    const int width = heads * kCsa2IndexDim;
    if (cfg_.index_weight_mma && hidden_in && offset == 0 && cfg_.hidden % 64 == 0 &&
        mma_gemv_shape_ok(w_.idx_wp, static_cast<const uint16_t*>(hidden_in), cfg_.hidden, tokens, cfg_.hidden))
      weight_gate = skip;
    index_query_gate_kernel<<<tokens, 128, 0, stream>>>(decode_entries, tokens, keep, skip, idx_q_, width,
                                                       weight_gate ? iw_ : nullptr);
    launch_mma_gemv_fp8_bf16_gated(qr_, cfg_.q_lora, w_.idx_wq_b.payload, w_.idx_wq_b.scales,
                                   idx_q_, tokens, width, cfg_.q_lora, width, 5, 5, skip, stream);
  } else if (native_dense(tokens))
    // The low-rank query's codes, written by this enqueue's project_q_kv.
    dense_prefill(qr_codes_ + size_t(offset) * cfg_.q_lora, cfg_.q_lora, qr_scales_ + offset * stride, stride,
                  w_.idx_wq_b.payload, w_.idx_wq_b.scales, idx_q_, size_t(heads) * kCsa2IndexDim, tokens,
                  heads * kCsa2IndexDim, cfg_.q_lora, stream);
  else if (w_.idx_wq_b_x.tiles)
    launch_exl3_gemm_bf16(qr_, size_t(cfg_.q_lora), w_.idx_wq_b_x, idx_q_, tokens, heads * kCsa2IndexDim, cfg_.q_lora, 0,
                          stream, exl3_ws_, exl3_ws_bytes_);
  else
    launch_scale_gemm_grid_bf16(qr_, size_t(cfg_.q_lora), w_.idx_wq_b.payload, w_.idx_wq_b.scales, idx_q_, tokens,
                                heads * kCsa2IndexDim, cfg_.q_lora, stream, 0, 5, 5, cfg_.dense_mma, nullptr, 0, prefill_tile_);
  csa2_rope_apply(idx_q_ + (kCsa2IndexDim - kCsa2Rope), int64_t(heads) * kCsa2IndexDim, kCsa2IndexDim, heads,
                  kCsa2Rope, pos, w_.inv_freq, false, tokens, stream);
  csa2_index_q_quant(idx_q_, tokens, heads, q_fp8_, q_scale_, violations_, stream);
  if (weight_gate)
    launch_mma_gemv_bf16_bf16_gated(static_cast<const uint16_t*>(hidden_in), cfg_.hidden, w_.idx_wp, iw_, tokens,
                                     heads, cfg_.hidden, heads, weight_gate, stream);
  else if (hidden_in)
    project_index_weights(hidden_in, tokens, stream);
  csa2_fold_weights(iw_ + size_t(offset) * heads, q_scale_, w_folded_, int64_t(tokens) * heads, stream);
}

// The compressor's projections: the kv and score rows (fp32, ratio 2) or
// the latent rows (bf16, ratio 1) of `tokens` hidden rows — the bf16
// matmul of the release weights or the EXL3 launchers.
void Csa2Layer::compress_project(const void* hidden_in, int tokens, float* kv, float* score, cudaStream_t stream) {
  if (w_.comp_wkv_x.tiles) {
    const uint16_t* h = static_cast<const uint16_t*>(hidden_in);
    launch_exl3_gemm_f32(h, size_t(cfg_.hidden), w_.comp_wkv_x, kv, tokens, kCsa2Latent, cfg_.hidden, 0, stream, exl3_ws_,
                         exl3_ws_bytes_);
    launch_exl3_gemm_f32(h, size_t(cfg_.hidden), w_.comp_wgate_x, score, tokens, kCsa2Latent, cfg_.hidden, 0, stream,
                         exl3_ws_, exl3_ws_bytes_);
    return;
  }
  gemm_.matmul(hidden_in, w_.comp_wkv, kv, tokens, kCsa2Latent, cfg_.hidden, DType::BF16, GemmOut::F32,
               size_t(cfg_.hidden), gemm_ws_, gemm_ws_bytes_, stream);
  gemm_.matmul(hidden_in, w_.comp_wgate, score, tokens, kCsa2Latent, cfg_.hidden, DType::BF16, GemmOut::F32,
               size_t(cfg_.hidden), gemm_ws_, gemm_ws_bytes_, stream);
}

void Csa2Layer::compress_latent(const void* hidden_in, int tokens, cudaStream_t stream) {
  if (w_.comp_wkv_x.tiles) {
    launch_exl3_gemm_bf16(static_cast<const uint16_t*>(hidden_in), size_t(cfg_.hidden), w_.comp_wkv_x, latent_, tokens,
                          kCsa2Latent, cfg_.hidden, 0, stream, exl3_ws_, exl3_ws_bytes_);
    return;
  }
  gemm_.matmul(hidden_in, w_.comp_wkv, latent_, tokens, kCsa2Latent, cfg_.hidden, DType::BF16, GemmOut::BF16,
               size_t(cfg_.hidden), gemm_ws_, gemm_ws_bytes_, stream);
}

void Csa2Layer::publish_entries(Csa2StatePool& pool, const int32_t* req_ids, int n, cudaStream_t stream) {
  if (n <= 0) return;
  const int ord = w_.cache_ord;
  const int epb = pool.entries_per_block(ord);
  // The index keys from the unrotated latents: wk -> RMSNorm -> the tail
  // rotated at the entry's position -> the planar form.
  if (w_.idx_wk_x.tiles)
    launch_exl3_gemm_bf16(latent_, size_t(kCsa2Latent), w_.idx_wk_x, ik_, n, kCsa2IndexDim, kCsa2Latent, 0, stream,
                          exl3_ws_, exl3_ws_bytes_);
  else
    gemm_.matmul(latent_, w_.idx_wk, ik_, n, kCsa2IndexDim, kCsa2Latent, DType::BF16, GemmOut::BF16,
                 size_t(kCsa2Latent), gemm_ws_, gemm_ws_bytes_, stream);
  csa2_rmsnorm_bf16(ik_, kCsa2IndexDim, w_.idx_k_norm, ik_, kCsa2IndexDim, n, kCsa2IndexDim, cfg_.eps, stream);
  csa2_rope_apply(ik_ + (kCsa2IndexDim - kCsa2Rope), kCsa2IndexDim, kCsa2IndexDim, 1, kCsa2Rope, ent_pos_, w_.inv_freq,
                  false, n, stream);
  csa2_index_k_append(ik_, req_ids, entries_, n, pool.block_tables(), int(pool.total_blocks()), epb, pool.index_k(ord),
                      pool.index_scale(ord), violations_, stream);
  // The main rows: the latent's tail rotated, then the fp4_block append.
  csa2_rope_apply(latent_ + (kCsa2Latent - kCsa2Rope), kCsa2Latent, kCsa2Latent, 1, kCsa2Rope, ent_pos_, w_.inv_freq,
                  false, n, stream);
  dsa_latent_append(latent_, req_ids, entries_, n, pool.block_tables(), int(pool.total_blocks()), epb, pool.main(ord),
                    kCsa2Latent, stream, Csa2StatePool::kMainFormat);
}

int Csa2Layer::attend_rows(Csa2StatePool& pool, const int32_t* req_ids_win, const uint8_t* win_cache,
                            int win_block_tokens, const int32_t* win_table, const int32_t* req_ids_main,
                            const int64_t* pos, int row0, int rows, int n_split_main, cudaStream_t stream,
                            const int32_t* list, int list_stride, const int32_t* counts, bool split_window,
                            int sel_base, bool flash_window, int one_req, bool quantize, const float* all_sinks,
                            int query_base, int owned_rows) {
  const int lh = all_sinks ? cfg_.num_heads : cfg_.local_heads();
  const int partials = all_sinks ? ws_slots_ / cfg_.tp : ws_slots_;
  // A prefill tile (one request's rows): each source from the staged copy
  // of the tile's distinct rows, one source after the other on the stream.
  const bool staged = one_req >= 0 && !split_window && staged_prefill_ && stage_ws_ != nullptr;
  if (rows > ws_win_rows_ || rows * n_split_main > partials) throw std::logic_error("csa2 layer: attention tile too wide");
  const uint16_t* q = q_ + size_t(query_base + row0) * lh * kCsa2Latent;
  // The window source. At decode (one or a few rows) an unsplit window is a
  // single thread block per head group — latency-bound at ~4 warps while the
  // rest of the GPU idles (the 2026-09-14 profile: 140 us for 128 keys). The
  // decode caller (`split_window`) splits it across the key dimension the way
  // the compressed source is, sized to fill the SMs. Prefill's row tile
  // already fills the GPU, so it stays one split and is byte-identical to
  // before (the reference-parity gates unchanged); decode's window is then no
  // longer bit-identical to the forward's single block — a different fp32
  // combine order, the rounding class the decode audit certifies.
  // n_split_win <= n_split_main, so it fits ws_slots.
  // The prefill's window on the flash listed kernel (2026-10-18,
  // engine.prefill_window flash): the window scratch is a one-block cache
  // and the slot lists are per-row selections, the listed kernel's inputs;
  // it reads a tile's keys once into shared memory per slab instead of
  // once per thread of the scalar kernel (287 us per 128-row tile in the
  // 32K prefill's ledger, 12 % of the walk). Its S sums in the mma's
  // fragment order — the rounding class the forward-parity gates certify
  // for the main source; the model test gates it against the scalar form.
  // The decode window on the same kernel unsplit (2026-10-19,
  // engine.decode_window flash): the 128-key window is latency, not bytes
  // — the scalar kernel at eight splits took 27-29 us a layer at C1
  // where the flash kernel's one block per row and head group takes ~7 —
  // and it runs on the side stream beside the main source's kernel when
  // the layer has one (the two read disjoint caches and write disjoint
  // partials; the finish joins them). The draft block's rows take the same
  // form (2026-10-20; they kept the scalar kernel before: 131-170 us a
  // draft layer).
  const bool flash_try = lh >= 16 && lh % 16 == 0 && (split_window ? decode_window_flash_ : flash_window);
  const bool beside = split_window && side_stream_ != nullptr && w_.ratio > 0;
  cudaStream_t wstream = stream;
  if (beside) {
    DGPP_CUDA_OK(cudaEventRecord(side_fork_, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(side_stream_, side_fork_, 0));
    wstream = side_stream_;
  }
  // Decode's window is split like the scalar form's (eight splits of a
  // 128-key window: one 16-token tile per block — the unsplit flash
  // kernel walked the eight tiles in one block at 36 µs a layer, the
  // scalar kernel's 29; prefill keeps one split, its row tile fills the
  // GPU).
  const int n_split_win = split_window ? std::min(n_split_main, kWinDecodeSplit) : 1;
  // The decode splits in groups (2026-10-23, kernels/dsa.hpp
  // kAttnSplitGroup): each group of eight consecutive splits publishes one
  // merged partial (the last block of the group folds the eight from L2
  // and discards them), so the finish reads n_split / 8 per source and the
  // per-split partials — fifty megabytes a layer at forty rows — never
  // write back. The scalar fallback keeps one per split.
  const int group = split_window && n_split_win % kAttnSplitGroup == 0 && n_split_main % kAttnSplitGroup == 0
                        ? kAttnSplitGroup : 1;
  // The window table has one entry per request (the ring: request r's
  // region r; the prefill scratch: block 0): the physical bound is the
  // ring's region count, not the row width.
  const int win_blocks_total = split_window ? pool.shape().max_requests : 1;
  int n_win_pub = n_split_win;
  const float *m_win_pub = m_win_, *l_win_pub = l_win_, *c_win_pub = c_win_;
  // Prefill uses only the first split of c_win_. The rest can hold
  // the window's decoded keys so both sources survive across query
  // tiles. Keep the per-tile path when either source could overflow.
  const int span_rows = win_block_tokens - cfg_.window + 1;
  const int chunk_rows = all_sinks ? owned_rows : span_rows;
  const size_t slot_bytes = size_t(lh) * kCsa2Latent * sizeof(float);
  const int64_t entries = staged && w_.ratio > 0 ? (sel_at(sel_base).start + span_rows) / w_.ratio : 0;
  void* main_ws = stage_ws_;
  int main_slots = stage_slots_;
  // The full-head path writes the attention result directly into FP8.
  // Until project_owned_outputs starts, its BF16 output buffer is idle.
  // A long prefix can therefore stage the whole selection once too.
  if (all_sinks && quantize && n_split_main == 1 && entries > main_slots && entries <= stage_tokens_ &&
      dsa_attn_stage_bytes(stage_tokens_, int(entries), kCsa2Latent) <=
          size_t(max_tokens_) * cfg_.local_heads() * kCsa2Latent * sizeof(*o_)) {
    main_ws = o_;
    main_slots = int(entries);
  }
  const bool share = staged && flash_try && group == 1 && chunk_rows > (all_sinks ? 96 / cfg_.tp : kPrefillAttnRows) &&
                     partials > kPrefillAttnRows && entries <= main_slots &&
                     dsa_attn_stage_bytes(win_block_tokens, win_block_tokens, kCsa2Latent) <=
                         size_t(partials - kPrefillAttnRows) * slot_bytes;
  const DsaStageChunk chunk = share ? DsaStageChunk{chunk_rows, row0} : DsaStageChunk{};
  void* win_ws = stage_ws_;
  if (share) {
    win_ws = c_win_ + size_t(kPrefillAttnRows) * lh * kCsa2Latent;
    if (row0 == 0)
      DGPP_CUDA_OK(cudaMemsetAsync(win_ws, 0, size_t((win_block_tokens + 31) / 32) * 4, wstream));
  }
  // (The prefill scratch is request 0's one block, whatever the request.)
  if (row0 == 0 && share && (quantize || cfg_.compensated_prefill) && n_split_main == 1) {
    const DsaPrefillSource window{win_cache, 0, req_ids_win, list + size_t(row0) * list_stride, list_stride,
                                   counts + row0, win_block_tokens, win_table, 1, win_ws,
                                   win_block_tokens, win_block_tokens};
    DsaPrefillSource main{};
    if (w_.ratio > 0) {
      const int ord = w_.cache_ord;
      if (main_ws != stage_ws_)
        DGPP_CUDA_OK(cudaMemsetAsync(main_ws, 0, size_t((stage_tokens_ + 31) / 32) * 4, stream));
      main = {pool.main(ord), one_req, req_ids_main, topk_ + size_t(sel_base + row0) * cfg_.index_topk,
              cfg_.index_topk, counts_ + sel_base + row0, pool.entries_per_block(ord), pool.block_tables(),
              int(pool.total_blocks()), main_ws, stage_tokens_, main_slots};
    }
    const size_t offset = size_t(query_base + row0) * lh * kCsa2Latent;
    if (!quantize) {
      dsa_attn_prefill_bf16(q, w_.ratio > 0 ? &main : nullptr, window, chunk_rows, lh, attn_scale_, chunk,
                            w_.attn_sink, pos, w_.inv_freq, o_ + offset, stream);
      return chunk_rows;
    }
    dsa_attn_prefill_fp8(q, w_.ratio > 0 ? &main : nullptr, window, chunk_rows, lh, attn_scale_, chunk,
                         all_sinks ? all_sinks : w_.attn_sink, pos, w_.inv_freq, act_codes_ + offset,
                         act_scales_ + offset / 32, stream);
    return chunk_rows;
  }
  const bool win_staged =
      flash_try && staged && group == 1 &&
      dsa_attn_listed_staged(q, win_cache, 0, req_ids_win, list + size_t(row0) * list_stride, list_stride, counts + row0,
                             rows, n_split_win, lh, kCsa2Latent, win_block_tokens, win_table, 1, attn_scale_, m_win_,
                             l_win_, c_win_, wstream, Csa2StatePool::kRingFormat, nullptr, 0, win_blocks_total, win_ws,
                             share ? win_block_tokens : stage_tokens_, share ? win_block_tokens : stage_slots_, chunk);
  if (win_staged ||
      (flash_try &&
       dsa_attn_listed(q, win_cache, req_ids_win, list + size_t(row0) * list_stride, list_stride, counts + row0, rows,
                       n_split_win, lh, kCsa2Latent, win_block_tokens, win_table, 1, attn_scale_, m_win_, l_win_, c_win_,
                       wstream, Csa2StatePool::kRingFormat, nullptr, 0, win_blocks_total, group, tickets_win_, m_grp_win_,
                       l_grp_win_, c_grp_win_))) {
    n_win_pub = n_split_win / group;
    if (group > 1) {
      m_win_pub = m_grp_win_;
      l_win_pub = l_grp_win_;
      c_win_pub = c_grp_win_;
    }
  } else {
    dsa_attn_partial(q, win_cache, req_ids_win, list + size_t(row0) * list_stride, list_stride, counts + row0, rows,
                     n_split_win, lh, kCsa2Latent, win_block_tokens, win_table, 1, attn_scale_, m_win_, l_win_, c_win_,
                     wstream, Csa2StatePool::kRingFormat, nullptr, 0);
  }
  int n_main_pub = 0;
  const float *m_main_pub = m_main_, *l_main_pub = l_main_, *c_main_pub = c_main_;
  if (w_.ratio > 0) {
    const int ord = w_.cache_ord;
    const int epb = pool.entries_per_block(ord);
    const int32_t* topk = topk_ + size_t(sel_base + row0) * cfg_.index_topk;
    const int32_t* counts = counts_ + sel_base + row0;
    const int n_main = n_split_main;
    const bool main_staged =
        staged && group == 1 &&
        dsa_attn_listed_staged(q, pool.main(ord), one_req, req_ids_main, topk, cfg_.index_topk, counts, rows, n_main, lh,
                               kCsa2Latent, epb, pool.block_tables(), int(pool.total_blocks()), attn_scale_, m_main_,
                               l_main_, c_main_, stream, Csa2StatePool::kMainFormat, nullptr, 0, -1, stage_ws_,
                               stage_tokens_, stage_slots_, chunk, /*compensate_probs=*/n_main == 1);
    if (main_staged ||
        (lh >= 16 && lh % 16 == 0 &&
         dsa_attn_listed(q, pool.main(ord), req_ids_main, topk, cfg_.index_topk, counts, rows, n_main, lh, kCsa2Latent,
                         epb, pool.block_tables(), int(pool.total_blocks()), attn_scale_, m_main_, l_main_, c_main_,
                         stream, Csa2StatePool::kMainFormat, nullptr, 0, -1, group, tickets_main_, m_grp_main_,
                         l_grp_main_, c_grp_main_))) {
      n_main_pub = n_main / group;
      if (group > 1) {
        m_main_pub = m_grp_main_;
        l_main_pub = l_grp_main_;
        c_main_pub = c_grp_main_;
      }
    } else {
      dsa_attn_partial(q, pool.main(ord), req_ids_main, topk, cfg_.index_topk, counts, rows, n_main, lh, kCsa2Latent,
                       epb, pool.block_tables(), int(pool.total_blocks()), attn_scale_, m_main_, l_main_, c_main_,
                       stream, Csa2StatePool::kMainFormat, nullptr, 0);
      n_main_pub = n_main;
    }
  }
  if (beside) {
    DGPP_CUDA_OK(cudaEventRecord(side_join_, side_stream_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(stream, side_join_, 0));
  }
  if (quantize) {
    if (n_win_pub != 1 || n_main_pub > 1) throw std::logic_error("CSA2 fused output requires unsplit attention");
    const size_t offset = size_t(query_base + row0) * lh * kCsa2Latent;
    csa2_attn_finish_fp8(n_main_pub ? m_main_pub : nullptr, n_main_pub ? l_main_pub : nullptr,
                         n_main_pub ? c_main_pub : nullptr, m_win_pub, l_win_pub, c_win_pub,
                         all_sinks ? all_sinks : w_.attn_sink,
                         rows, lh, pos, w_.inv_freq, act_codes_ + offset, act_scales_ + offset / 32, stream);
    return rows;
  }
  csa2_attn_finish(n_main_pub ? m_main_pub : nullptr, n_main_pub ? l_main_pub : nullptr,
                   n_main_pub ? c_main_pub : nullptr, n_main_pub, m_win_pub, l_win_pub, c_win_pub, n_win_pub,
                   w_.attn_sink, rows, lh, pos, w_.inv_freq, o_ + size_t(row0) * lh * kCsa2Latent, stream);
  return rows;
}

void Csa2Layer::project_out(int tokens, void* out, cudaStream_t stream, bool quantized) {
  const int lh = cfg_.local_heads(), lg = cfg_.local_groups(), hpg = cfg_.heads_per_group();
  const int K = hpg * kCsa2Latent;
  // wo_a is block-diagonal over the groups: group g projects its own heads.
  // Two groups take one decode launch (the pair form, 2026-10-20: the same
  // k, each group's chain its own launch's); otherwise one launch per group.
  const size_t act_stride = size_t(lh) * kCsa2Latent;
  auto exl3_output = [&] {
    launch_exl3_gemm_bf16(oa_, size_t(lg) * cfg_.o_lora, w_.wo_b_x, static_cast<uint16_t*>(out), tokens, cfg_.hidden,
                          lg * cfg_.o_lora, 0, stream, exl3_ws_, exl3_ws_bytes_);
  };
  if (!w_.wo_a_x.empty()) {
    if (lg == 4 && K == 4096 && cfg_.o_lora == 1024 &&
        launch_exl3_four_groups_bf16(o_, act_stride, w_.wo_a_x.data(), oa_, tokens, size_t(lg) * cfg_.o_lora,
                                     stream, exl3_ws_, exl3_ws_bytes_))
      return exl3_output();
    // Otherwise one EXL3 launch per group, then wo_b.
    for (int g = 0; g < lg; ++g)
      launch_exl3_gemm_bf16(o_ + size_t(g) * K, act_stride, w_.wo_a_x[size_t(g)], oa_ + size_t(g) * cfg_.o_lora, tokens,
                            cfg_.o_lora, K, size_t(lg) * cfg_.o_lora, stream, exl3_ws_, exl3_ws_bytes_);
    return exl3_output();
  }
  if (native_dense(tokens)) {
    // The recipe on the block-scaled tensor cores: the attention output's
    // codes for wo_a (a group's columns are its own 32-wide scale groups),
    // then the wo_a rows' codes for wo_b.
    const size_t ss_o = act_fp8_block_scale_stride(lg * K), oa_stride = size_t(lg) * cfg_.o_lora;
    if (!quantized)
      launch_act_quant_fp8_block(o_, act_stride, act_codes_, act_stride, act_scales_, ss_o, tokens, lg * K, stream);
    for (int g = 0; g < lg; ++g) {
      const size_t row_off = size_t(g) * cfg_.o_lora;
      dense_prefill(act_codes_ + size_t(g) * K, act_stride, act_scales_ + size_t(g) * (K / 32), ss_o,
                    w_.wo_a.payload + row_off * K, w_.wo_a.scales + (row_off / 32) * (size_t(K) / 32),
                    oa_ + row_off, oa_stride, tokens, cfg_.o_lora, K, stream);
    }
    launch_act_quant_fp8_block(oa_, oa_stride, act_codes_, oa_stride, act_scales_,
                               act_fp8_block_scale_stride(lg * cfg_.o_lora), tokens, lg * cfg_.o_lora, stream);
    dense_prefill(act_codes_, oa_stride, act_scales_, act_fp8_block_scale_stride(lg * cfg_.o_lora),
                  w_.wo_b.payload, w_.wo_b.scales, static_cast<uint16_t*>(out), size_t(cfg_.hidden), tokens,
                  cfg_.hidden, lg * cfg_.o_lora, stream);
    return;
  }
  // The release quantizes the attention output in place before wo_a
  // (Attention.forward) and wo_a's rows as wo_b's input (linear()).
  if (act_qdq_) launch_act_qdq_fp8_block(o_, act_stride, o_, act_stride, tokens, lg * K, stream);
  const size_t row_off1 = size_t(cfg_.o_lora), scale_off1 = (row_off1 / 32) * (size_t(K) / 32);
  const bool paired = lg == 2 && cfg_.dense_mma && !prefill_tile_ &&
                      mma_gemv_pair_ok(w_.wo_a.payload, w_.wo_a.payload + row_off1 * K, o_, o_ + K, act_stride, tokens,
                                       cfg_.o_lora, cfg_.o_lora, K, gemm_ws_, gemm_ws_bytes_);
  if (paired) {
    launch_mma_gemv_fp8_bf16_pair(o_, w_.wo_a.payload, w_.wo_a.scales, oa_, cfg_.o_lora, size_t(lg) * cfg_.o_lora,
                                  o_ + K, w_.wo_a.payload + row_off1 * K, w_.wo_a.scales + scale_off1, oa_ + row_off1,
                                  cfg_.o_lora, size_t(lg) * cfg_.o_lora, act_stride, tokens, K, 5, 5, stream, gemm_ws_,
                                  gemm_ws_bytes_);
  } else {
    for (int g = 0; g < lg; ++g) {
      const size_t row_off = size_t(g) * cfg_.o_lora;
      launch_scale_gemm_grid_bf16(o_ + size_t(g) * K, act_stride, w_.wo_a.payload + row_off * K,
                                  w_.wo_a.scales + (row_off / 32) * (size_t(K) / 32), oa_ + row_off, tokens, cfg_.o_lora, K,
                                  stream, size_t(lg) * cfg_.o_lora, 5, 5, cfg_.dense_mma, gemm_ws_, gemm_ws_bytes_, prefill_tile_);
    }
  }
  // The 1214 draft retains the release wo_a with an EXL3 wo_b.
  if (w_.wo_b_x.tiles) return exl3_output();
  if (act_qdq_)
    launch_act_qdq_fp8_block(oa_, size_t(lg) * cfg_.o_lora, oa_, size_t(lg) * cfg_.o_lora, tokens, lg * cfg_.o_lora,
                             stream);
  launch_scale_gemm_grid_bf16(oa_, size_t(lg) * cfg_.o_lora, w_.wo_b.payload, w_.wo_b.scales,
                              static_cast<uint16_t*>(out), tokens, cfg_.hidden, lg * cfg_.o_lora, stream, 0, 5, 5, cfg_.dense_mma, nullptr, 0, prefill_tile_);
}

// ---- the decode walk's prefetch windows --------------------------------------------------------
// A window forks from the main stream where it is opened: its bytes start
// streaming once the chain reaches that point, behind whatever the side
// stream still carries. The output projections are the layer's last
// weights and the selection and the attention before them are the chain's
// latency-bound phase, so the window opens behind the last projection the
// chain reads before them: the q/kv projections on a window-only layer,
// the compressor's on a reusing kv source, the indexer's on an index
// source (the compressor and indexer projections take no window of their
// own: they are DRAM-bound launches right behind the q projection, and a
// window a few microseconds ahead of its consumer reads the same lines
// beside it — measured level on DeepSeek-V4, 2026-10-01).

void Csa2Layer::window_fp8(const QuantMatrix& m) {
  if (m.payload) prefetch_->add(m.payload, size_t(m.rows) * size_t(m.cols));
  if (m.scales) prefetch_->add(m.scales, m.scale_bytes());
}

void Csa2Layer::window_exl3(const Exl3Matrix& m) {
  if (m.tiles) prefetch_->add(m.tiles, m.tiles_bytes());
}

void Csa2Layer::open_output_window(cudaStream_t stream) {
  if (!windows()) return;
  prefetch_->open_window(stream, kWindowBudget, prefetch_->layer_rate());
  if (w_.exl3()) {
    if (w_.wo_a_x.empty()) window_fp8(w_.wo_a);
    for (const Exl3Matrix& g : w_.wo_a_x) window_exl3(g);
    window_exl3(w_.wo_b_x);
    return;
  }
  window_fp8(w_.wo_a);
  window_fp8(w_.wo_b);
}

// ---- decode ---------------------------------------------------------------------------------------

void Csa2Layer::enqueue_decode(const void* hidden_in, Csa2StatePool& pool, const int32_t* req_ids, const int64_t* pos,
                               const int32_t* req_spans, int num_requests, int tokens, void* out, cudaStream_t stream,
                               float* tail_snapshots, bool prefetch, Dsv41DecodeColumns columns) {
  validate_pool(pool);
  if (tokens <= 0 || tokens > max_decode_rows_) throw std::invalid_argument("csa2 layer: decode rows out of range");
  if (num_requests <= 0 || num_requests > pool.shape().max_requests)
    throw std::invalid_argument("csa2 layer: request count out of range");
  if (!hidden_in || !req_ids || !pos || !req_spans || !out) throw std::invalid_argument("csa2 layer: null buffer");
  const SelShape shape{SelKind::kDecode, tokens, -1, -1, pos};
  prefetch_windows_ = prefetch;
  struct WindowScope {
    bool& windows;
    ~WindowScope() { windows = false; }
  } window_scope{prefetch_windows_};

  const int lh = cfg_.local_heads();
  project_q_kv(hidden_in, tokens, pos, stream, /*rope_q=*/false, columns);  // the q rope rides the decode tail below
  // The output window of a layer without an index source (2026-10-20):
  // wo_b alone, opened behind the q/kv projections at the layer rate — it
  // streams under the appends, the selection, the attention and the first
  // output GEMV (whose lines it does not share) and lands for wo_b. At the
  // full rate it landed too (wo_b 372 GB/s) but stretched the small kernels
  // behind the projections by 43 us a layer, the level pass again. Opened at the layer's start it shared
  // L2 with the attention-side window's wq_b and displaced it (the
  // per-layer instrument: wq_b 295 -> 148 GB/s, wo_b 162 -> 368, the layer
  // level); behind the projections wq_b's lines are consumed. wo_a stays
  // out: it is the first output GEMV and a window still streaming its
  // lines when it starts reads them beside it (measured 2026-10-19).
  if (windows() && !(w_.ratio > 0 && w_.index_source)) {
    prefetch_->open_window(stream, kWindowBudget, prefetch_->layer_rate());
    if (w_.exl3()) window_exl3(w_.wo_b_x);
    else window_fp8(w_.wo_b);
  }
  // A window-only layer opens no output window (2026-10-19): with the
  // decode window beside the main source its attention is 12-20 us, and
  // the 1.5 MB of wo_a and wo_b have no cover there — at the light rate
  // they were still streaming when the first output GEMV read the same
  // lines (150 us GEMVs), at the full rate they slowed the attention's
  // own cache reads, and at the layer's start they slowed the q and kv
  // projections. The GEMVs read them from DRAM; an index-source layer's
  // window keeps its cover under the selection and the attention.
  // The decode tail in one launch per row (dsa_decode_tail_fp8block,
  // 2026-10-20): the q rope, the ring slot, the window slot list, the entry
  // position on a layer with a ratio, and the window row's append into the
  // ring (this batch's rows are visible to its own queries: the ring is
  // read after the append) — the five launches it replaces, bitwise.
  static_assert(Csa2StatePool::kRingFormat == LatentFormat::kFp8Block, "the decode tail appends the ring's fp8-block rows");
  dsa_decode_tail_fp8block(q_ + (kCsa2Latent - kCsa2Rope), int64_t(lh) * kCsa2Latent, kCsa2Latent, lh, kCsa2Rope, pos,
                           w_.inv_freq, slots_, cfg_.ring_slots, cfg_.window, wlist_, wcounts_,
                           w_.ratio > 0 ? pos_sel_ : nullptr, w_.ratio, kv_, req_ids, pool.ring_table(), pool.ring(layer_),
                           kCsa2Latent, tokens, stream);

  if (w_.ratio > 0) {
    const int ord = w_.cache_ord;
    if (w_.kv_source) {
      if (w_.ratio == 2) {
        compress_project(hidden_in, tokens, comp_kv_, comp_score_, stream);
        csa2_compress_decode_update(comp_kv_, comp_score_, req_ids, pos, req_spans, num_requests, w_.comp_norm, cfg_.eps,
                                    pool.tails(w_.tail_ord), latent_, entries_, tokens, tail_snapshots, stream);
        csa2_scaled_positions(entries_, ent_pos_, tokens, 2, 0, stream);
      } else {
        compress_latent(hidden_in, tokens, stream);
        csa2_rmsnorm_bf16(latent_, kCsa2Latent, w_.comp_norm, latent_, kCsa2Latent, tokens, kCsa2Latent, cfg_.eps, stream);
        csa2_scaled_positions(pos, entries_, tokens, 1, 0, stream);
        csa2_scaled_positions(pos, ent_pos_, tokens, 1, 0, stream);
      }
      publish_entries(pool, req_ids, tokens, stream);
    }
    // (the entry positions came with the decode tail above)
    if (w_.index_source) {
      indexer_query(hidden_in, tokens, pos, stream, 0, pos_sel_);
      open_output_window(stream);  // behind the indexer's projection, under the selection and the attention
      const int epb = pool.entries_per_block(ord);
      if (w_.candidate_source) {
        csa2_select_candidates_decode(
            q_fp8_, w_folded_, req_ids, pos_sel_, tokens, pool.block_tables(),
            int(pool.total_blocks()), pool.index_k(ord), pool.index_scale(ord), epb,
            cfg_.index_heads, cfg_.candidate_block, cfg_.candidate_blocks,
            static_cast<uint64_t*>(select_ws_), max_entries_, cand_, cand_counts_, stream);
        cand_at(0) = shape;
      } else if (w_.uses_candidates) {
        require_shape(cand_at(0), shape, "the candidate pool");
      }
      if (w_.candidate_source || w_.uses_candidates)
        csa2_select_listed_decode(q_fp8_, w_folded_, req_ids, pos_sel_, tokens, pool.block_tables(),
                                  int(pool.total_blocks()), pool.index_k(ord),
                                  pool.index_scale(ord), epb, cfg_.index_heads, cand_,
                                  cfg_.candidate_blocks, cand_counts_, cfg_.candidate_block,
                                  cfg_.index_topk, static_cast<uint64_t*>(select_ws_), max_entries_,
                                  topk_, counts_, stream);
      else
        dsa_select_decode(q_fp8_, w_folded_, req_ids, pos_sel_, tokens, pool.block_tables(), int(pool.total_blocks()),
                          pool.index_k(ord), pool.index_scale(ord), epb, cfg_.index_heads, kCsa2IndexDim,
                          cfg_.index_topk, 1, cfg_.index_topk, topk_, counts_, select_ws_, max_entries_, counter_ws_, 0,
                          stream, true);
      sel_at(0) = shape;
    } else {
      require_shape(sel_at(0), shape, "the selection");
    }
  }
  attend_rows(pool, req_ids, pool.ring(layer_), cfg_.ring_slots, pool.ring_table(), req_ids, pos, 0, tokens,
              decode_n_split_, stream, wlist_, cfg_.window, wcounts_, /*split_window=*/true);
  project_out(tokens, out, stream);
}

// ---- the DSpark draft --------------------------------------------------------------------------------

void Csa2Layer::append_window_rows(const void* x, Csa2StatePool& pool, const int32_t* req_ids, const int64_t* pos, int n,
                                   cudaStream_t stream) {
  validate_pool(pool);
  if (n <= 0 || n > max_tokens_ || n > cfg_.ring_slots) throw std::invalid_argument("csa2 layer: window rows out of range");
  if (!x || !req_ids || !pos) throw std::invalid_argument("csa2 layer: null buffer");
  project_kv(x, n, pos, stream);
  csa2_ring_slot_positions(pos, slots_, n, cfg_.ring_slots, stream);
  dsa_latent_append(kv_, req_ids, slots_, n, pool.ring_table(), 1, cfg_.ring_slots, pool.ring(layer_), kCsa2Latent,
                    stream, Csa2StatePool::kRingFormat);
}

void Csa2Layer::enqueue_draft_block(const void* hidden_in, Csa2StatePool& pool, const int32_t* req_ids, const int64_t* pos,
                                    int rows, int block, void* out, cudaStream_t stream, Dsv41DecodeColumns columns) {
  validate_pool(pool);
  if (w_.ratio != 0) throw std::logic_error("csa2 layer: the draft block runs on a window-only layer");
  if (block <= 0 || block > kMaxDraftBlock || rows <= 0 || rows % block != 0 || rows > max_decode_rows_)
    throw std::invalid_argument("csa2 layer: draft block rows out of range");
  if (cfg_.ring_slots < cfg_.window + block) throw std::invalid_argument("csa2 layer: the ring must hold window + block");
  if (!hidden_in || !req_ids || !pos || !out) throw std::invalid_argument("csa2 layer: null buffer");
  prefetch_windows_ = true;
  struct WindowScope {
    bool& windows;
    ~WindowScope() { windows = false; }
  } window_scope{prefetch_windows_};
  project_q_kv(hidden_in, rows, pos, stream, /*rope_q=*/true, columns);
  open_output_window(stream);  // the draft stage is window-only: nothing between q and the attention
  csa2_ring_slot_positions(pos, slots_, rows, cfg_.ring_slots, stream);
  dsa_latent_append(kv_, req_ids, slots_, rows, pool.ring_table(), 1, cfg_.ring_slots, pool.ring(layer_), kCsa2Latent,
                    stream, Csa2StatePool::kRingFormat);
  csa2_dspark_window_slots(pos, rows, block, cfg_.window, cfg_.ring_slots, dlist_, dcounts_, stream);
  // The block's rows attend like the decode rows (2026-10-20): the listed
  // flash kernel split like the scalar form under engine.decode_window —
  // the scalar kernel took 131-170 us a draft layer at C1 (five rows, one
  // block per row) against the decode rows' ~20; the lists are the
  // builder's (its stride window + block).
  attend_rows(pool, req_ids, pool.ring(layer_), cfg_.ring_slots, pool.ring_table(), req_ids, pos, 0, rows,
              decode_n_split_, stream, dlist_, cfg_.window + block, dcounts_, /*split_window=*/true);
  project_out(rows, out, stream);
}

// ---- prefill --------------------------------------------------------------------------------------

void Csa2Layer::stage_prefill_rows(int req, int64_t pos0, int tokens, cudaStream_t stream) {
  // Host staging (prefill is never captured): positions and request ids.
  host_i64_.assign(static_cast<size_t>(tokens), 0);
  host_i32_.assign(static_cast<size_t>(tokens), req);
  for (int i = 0; i < tokens; ++i) host_i64_[static_cast<size_t>(i)] = pos0 + i;
  DGPP_CUDA_OK(cudaMemcpyAsync(pos_, host_i64_.data(), static_cast<size_t>(tokens) * 8, cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(req_ids_, host_i32_.data(), static_cast<size_t>(tokens) * 4, cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));  // the staging vectors are reused by the callers
}

void Csa2Layer::publish_rows(const void* hidden_in, Csa2StatePool& pool, int req, int64_t pos0, int tokens,
                             cudaStream_t stream) {
  int n_entries = 0;
  if (w_.ratio == 2) {
    if (hidden_in) compress_project(hidden_in, tokens, comp_kv_, comp_score_, stream);
    csa2_compress_pairs_prefill(comp_kv_, comp_score_, tokens, w_.comp_norm, cfg_.eps, latent_,
                                pool.tails(w_.tail_ord) + size_t(req) * 2 * kCsa2Latent, stream);
    n_entries = tokens / 2;
    csa2_scaled_positions(iota_, entries_, n_entries, 1, pos0 / 2, stream);
    csa2_scaled_positions(entries_, ent_pos_, n_entries, 2, 0, stream);
  } else {
    if (hidden_in) compress_latent(hidden_in, tokens, stream);
    csa2_rmsnorm_bf16(latent_, kCsa2Latent, w_.comp_norm, latent_, kCsa2Latent, tokens, kCsa2Latent, cfg_.eps, stream);
    n_entries = tokens;
    csa2_scaled_positions(pos_, entries_, tokens, 1, 0, stream);
    csa2_scaled_positions(pos_, ent_pos_, tokens, 1, 0, stream);
  }
  publish_entries(pool, req_ids_, n_entries, stream);
}

void Csa2Layer::publish_prefill(const void* hidden_in, Csa2StatePool& pool, int req, int64_t pos0, int tokens,
                                cudaStream_t stream) {
  validate_pool(pool);
  prefill_tile_ = prefill_dense_tile_;
  struct TileScope {
    bool& tile;
    ~TileScope() { tile = false; }
  } tile_scope{prefill_tile_};
  act_qdq_ = prefill_act_qdq_;
  struct ActScope {
    bool& on;
    ~ActScope() { on = false; }
  } act_scope{act_qdq_};
  if (!w_.kv_source || w_.ratio <= 0) throw std::logic_error("csa2 layer: publish_prefill on a layer that is not a kv source");
  if (tokens <= 0 || tokens > max_tokens_) throw std::invalid_argument("csa2 layer: prefill rows out of range");
  if (req < 0 || req >= pool.shape().max_requests) throw std::invalid_argument("csa2 layer: request out of range");
  if (pos0 < 0 || pos0 % cfg_.block_tokens != 0)
    throw std::invalid_argument("csa2 layer: a prefill chunk starts on a block boundary");
  if (pool.request_blocks(req) * cfg_.block_tokens < pos0 + tokens)
    throw std::invalid_argument("csa2 layer: the request's blocks do not cover the chunk");
  if (!hidden_in) throw std::invalid_argument("csa2 layer: null buffer");
  stage_prefill_rows(req, pos0, tokens, stream);
  publish_rows(hidden_in, pool, req, pos0, tokens, stream);
}

void Csa2Layer::enqueue_prefill(const void* hidden_in, Csa2StatePool& pool, int req, int64_t pos0, int tokens,
                                void* out, cudaStream_t stream, int64_t floor, bool publish, int row_base,
                                size_t packet_words, const Csa2PrefillBlock* owned) {
  validate_pool(pool);
  prefill_tile_ = prefill_dense_tile_;
  struct TileScope {
    bool& tile;
    ~TileScope() { tile = false; }
  } tile_scope{prefill_tile_};
  act_qdq_ = prefill_act_qdq_;
  struct ActScope {
    bool& on;
    ~ActScope() { on = false; }
  } act_scope{act_qdq_};
  if (tokens <= 0 || tokens > max_tokens_) throw std::invalid_argument("csa2 layer: prefill rows out of range");
  if (row_base < 0 || row_base + tokens > max_tokens_)
    throw std::invalid_argument("csa2 layer: the chunk's row base and rows exceed max_tokens");
  if (req < 0 || req >= pool.shape().max_requests) throw std::invalid_argument("csa2 layer: request out of range");
  if (pos0 < 0 || (publish && pos0 % cfg_.block_tokens != 0))
    throw std::invalid_argument("csa2 layer: a prefill chunk starts on a block boundary");
  if (floor < 0 || floor > pos0) throw std::invalid_argument("csa2 layer: the replay floor lies at or before the chunk");
  if (pool.request_blocks(req) * cfg_.block_tokens < pos0 + tokens)
    throw std::invalid_argument("csa2 layer: the request's blocks do not cover the chunk");
  if (!hidden_in || !out) throw std::invalid_argument("csa2 layer: null buffer");
  const SelShape shape{SelKind::kPrefill, tokens, pos0, req, nullptr};
  stage_prefill_rows(req, pos0, tokens, stream);

  if (packet_words) {
    if (packet_words != projection_words(publish, owned != nullptr) || !native_dense(tokens))
      throw std::invalid_argument("csa2 layer: incompatible prefill projections");
    transfer_projections<false>(const_cast<void*>(hidden_in), tokens, publish, stream, owned != nullptr);
    if (owned)
      csa2_rope_apply(kv_ + kCsa2Latent - kCsa2Rope, kCsa2Latent, kCsa2Latent, 1, kCsa2Rope, pos_,
                      w_.inv_freq, false, tokens, stream);
    else
      native_heads(tokens, pos_, true, stream);
    // The compressor and index weights are already in this span's
    // scratch. The remaining operations only read those projections.
    hidden_in = nullptr;
  } else {
    project_q_kv(hidden_in, tokens, pos_, stream);
  }
  // The window scratch: the ring's last window - 1 rows (those at or past
  // the floor), then the chunk's rows as a one-block cache (scratch row
  // window - 1 + i).
  uint8_t* ring = pool.ring(layer_) + size_t(req) * pool.ring_bytes_per_request();
  const size_t rb = pool.ring_row_bytes();
  const int win_rows = cfg_.window - 1 + tokens;
  csa2_window_scratch_prologue(ring, cfg_.ring_slots, pos0, cfg_.window, rb, wscratch_, stream, floor);
  csa2_scaled_positions(iota_, scratch_pos_, tokens, 1, cfg_.window - 1, stream);
  dsa_latent_append(kv_, req_zero_, scratch_pos_, tokens, one_block_, 1, win_rows, wscratch_, kCsa2Latent, stream,
                    Csa2StatePool::kRingFormat);
  // Publish every key before restricting the queries. A rank with no
  // queries in this span still advances its ring and compression state.
  const int span_rows = tokens;
  if (w_.ratio > 0 && w_.kv_source && publish) publish_rows(hidden_in, pool, req, pos0, tokens, stream);
  int query_base = 0, first_query = 0;
  if (owned) {
    const auto first = std::lower_bound(owned->rows.begin(), owned->rows.end(), row_base);
    const auto end = std::lower_bound(first, owned->rows.end(), row_base + tokens);
    query_base = static_cast<int>(first - owned->rows.begin());
    first_query = owned->first_query + query_base;
    tokens = static_cast<int>(end - first);
    if (!tokens) {
      csa2_window_ring_writeback(wscratch_, cfg_.window, pos0, span_rows, cfg_.ring_slots, rb, ring, stream);
      return;
    }
    csa2_window_slots_prefill(pos0, tokens, cfg_.window, wlist_, wcounts_, stream, floor,
                              owned->device_rows + query_base, row_base, pos_);
    const int width = cfg_.num_heads * kCsa2Latent;
    csa2_rope_apply(q_ + size_t(query_base) * width + kCsa2Latent - kCsa2Rope, width, kCsa2Latent,
                    cfg_.num_heads, kCsa2Rope, pos_, w_.inv_freq, false, tokens, stream);
  } else {
    csa2_window_slots_prefill(pos0, tokens, cfg_.window, wlist_, wcounts_, stream, floor);
  }

  if (w_.ratio > 0) {
    const int ord = w_.cache_ord;
    const int epb = pool.entries_per_block(ord);
    csa2_entry_positions(pos_, pos_sel_, tokens, w_.ratio, stream);
    if (w_.index_source) {
      indexer_query(hidden_in, tokens, pos_, stream, first_query);
      // The visible entries of the chunk's last row, gathered contiguous
      // for the dot GEMM (the padded tail zeroed once for the sanitizer).
      const int64_t n_gather = (pos0 + span_rows) / w_.ratio;
      const int64_t padded_n = n_gather > 0 ? round_up_to(n_gather, kEntryPad) : 0;
      if (padded_n > max_entries_) throw std::invalid_argument("csa2 layer: the context exceeds max_cache_tokens");
      if (padded_n > gather_zeroed_) {
        DGPP_CUDA_OK(cudaMemsetAsync(gather_k_ + gather_zeroed_ * kCsa2IndexDim, 0,
                                     size_t(padded_n - gather_zeroed_) * kCsa2IndexDim, stream));
        DGPP_CUDA_OK(cudaMemsetAsync(gather_scale_ + gather_zeroed_, 0, size_t(padded_n - gather_zeroed_) * 4, stream));
        gather_zeroed_ = padded_n;
      }
      if (n_gather > 0)
        dsa_gather_index_pools(pool.block_tables() + size_t(req) * pool.total_blocks(), epb, pool.index_k(ord),
                               pool.index_scale(ord), n_gather, gather_k_, gather_scale_, kCsa2IndexDim, stream);
      // The logits tile holds tile_cap_ rows at max_entries_; at this
      // context's padded_n it holds proportionally more rows, so a row
      // tile reads the gathered keys once for as many queries as the
      // budget allows (the fused scorer, csa2_score_prefill: no per-head
      // dot buffer, the keys from L2 across the tile's rows).
      // For a long unrestricted search, reserve one extra word per
      // warp's 32 scores within the same budget. A single row may
      // already fill a small workspace, in which case scan it directly.
      const bool restricted = w_.candidate_source || w_.uses_candidates;
      const size_t capacity = size_t(tile_cap_) * size_t(max_entries_);
      const size_t grouped_width = size_t(padded_n) + size_t(padded_n) / 32;
      const bool grouped = !restricted && n_gather >= 65536 && grouped_width <= capacity;
      const size_t width = grouped ? grouped_width : size_t(padded_n);
      const int tile_rows = width ? int(std::min<size_t>(size_t(tokens), capacity / width)) : tokens;
      for (int row0 = 0; row0 < tokens; row0 += tile_rows) {
        const int rows = std::min(tile_rows, tokens - row0);
        auto* maxima = grouped ? reinterpret_cast<uint32_t*>(logits_ + size_t(rows) * padded_n) : nullptr;
        if (padded_n > 0)
          csa2_score_prefill(q_fp8_ + size_t(row0) * cfg_.index_heads * kCsa2IndexDim, gather_k_,
                             w_folded_ + size_t(row0) * cfg_.index_heads, gather_scale_, pos_sel_ + row0, rows, n_gather,
                             cfg_.index_heads, logits_, padded_n, stream, maxima);
        const int64_t stride = std::max<int64_t>(padded_n, 1);
        dbg_logits_rows_ = padded_n > 0 ? rows : 0;
        dbg_logits_stride_ = stride;
        dbg_logits_entries_ = n_gather;
        const size_t srow = size_t(row_base + row0);  // the selection state's row
        if (w_.candidate_source)
          csa2_select_candidates_prefill(logits_, stride, pos_sel_ + row0, rows, cfg_.candidate_block, cfg_.candidate_blocks,
                                         cand_ + srow * cfg_.candidate_blocks, cand_counts_ + srow, stream);
        csa2_select_rows_prefill(logits_, stride, pos_sel_ + row0, rows, cfg_.index_topk,
                                 restricted ? cand_ + srow * cfg_.candidate_blocks : nullptr, cfg_.candidate_blocks,
                                 restricted ? cand_counts_ + srow : nullptr, cfg_.candidate_block,
                                 topk_ + srow * cfg_.index_topk, counts_ + srow, stream, maxima);
      }
      if (w_.candidate_source) cand_at(row_base) = shape;
      else if (w_.uses_candidates) require_shape(cand_at(row_base), shape, "the candidate pool");
      sel_at(row_base) = shape;
    } else {
      require_shape(sel_at(row_base), shape, "the selection");
    }
  }
  // The unsplit path can process all staged rows in one launch.
  // When staging needs more space, keep the materialized partials
  // for only 96 groups of sixteen heads at a time.
  // A single pass with the BF16 probability residual keeps the four
  // main-cache partials off the memory bus. The EXL3 output projection
  // consumes the original BF16 heads, including the inverse RoPE.
  const bool single = staged_prefill_ && stage_ws_ && cfg_.index_topk == 512 && cfg_.hidden == 5120 &&
                      ((prefill_act_qdq_ && cfg_.local_heads() == 16) ||
                       (cfg_.compensated_prefill && cfg_.local_heads() == 32 && prefill_window_flash_));
  // At 32 local heads the four main partials and the window cost
  // 320 KiB per row. Keep 24 rows (7.5 MiB) in L2 until the finish.
  // Only the row tile changes. The split count and order stay fixed.
  const bool small_tile = cfg_.exl3 && cfg_.local_heads() == 32 && tokens > kPrefillAttnRows &&
                          staged_prefill_ && stage_ws_ && prefill_window_flash_;
  const int tile = single ? 96 / (owned ? cfg_.tp : 1) : (small_tile ? 24 : kPrefillAttnRows);
  // With no split merge, the finish can produce wo_a's input directly,
  // keeping the intermediate BF16 rounding in registers.
  const bool quantize = single && native_dense(tokens);
  if (owned && !quantize) throw std::logic_error("CSA2 local queries require native FP8 output");
  for (int row0 = 0; row0 < tokens;) {
    const int rows = std::min(tile, tokens - row0);
    row0 += attend_rows(pool, req_zero_, wscratch_, win_rows, one_block_, req_ids_, pos_ + row0, row0, rows,
                        single ? 1 : kPrefillSplit, stream, wlist_, cfg_.window, wcounts_, false, row_base,
                        prefill_window_flash_, req, quantize, owned ? owned->heads.sink : nullptr, query_base, tokens);
  }
  csa2_window_ring_writeback(wscratch_, cfg_.window, pos0, span_rows, cfg_.ring_slots, rb, ring, stream);
  if (!owned) project_out(tokens, out, stream, quantize);
}

}  // namespace dgpp
