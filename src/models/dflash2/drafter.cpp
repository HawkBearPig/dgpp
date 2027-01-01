// The DFlash2 block drafter's shared execution: the feature store, the
// block forward and the mask-row select, the eager (re)drafts — scalar and
// stacked-batch — and the recorded block proposal the decode graph
// captures. One implementation for every host family (the Qwen35 and the
// Qwen3.8-Flash-Next models host it, models/qwen): the family supplies
// DFlash2Host (the pool's block table and draft planes, the session and
// graph state, the embeddings, the head dispatch and the block GEMMs) and
// taps its own layer outputs into the feature accumulator (acc /
// tap_gemm_out) at its forward's tap sites.
#include "models/dflash2/drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "engine/decode_outputs.hpp"
#include "kernels/add_rmsnorm.hpp"
#include "kernels/dflash2.hpp"
#include "kernels/dsv41_dspark.hpp"
#include "kernels/ergo.hpp"
#include "kernels/gemm.hpp"
#include "kernels/kernels.hpp"
#include "kernels/minimax.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/paged_kv_append.hpp"
#include "kernels/qwen_norm.hpp"
#include "kernels/rope_scaling.hpp"
#include "kernels/scale_gemm.hpp"
#include "kernels/sink_attn.hpp"

namespace dgpp {

namespace {
// The stacked draft batch's width: one verify batch's slots at the row
// ceiling (max_decode_rows = max(kDecodeRows, decode_rows, max_requests)).
size_t batch_width(const DFlash2Config& cfg, int decode_rows, int max_requests) {
  return std::max<size_t>(1,
                          static_cast<size_t>(std::max({kDecodeRows, decode_rows, max_requests})) /
                              static_cast<size_t>(cfg.drafts() + 1));
}
void validate_host(const DFlash2Config& cfg, const DFlash2Host& h) {
  cfg.validate_against(
      DFlash2TargetShape{h.hidden, h.target_vocab, h.num_target_layers,
                         h.position_limit > 0 ? h.position_limit : int64_t{h.max_context}});
  if (cfg.backbone == DFlash2Config::Backbone::LingMLA && !h.mla_layers)
    throw std::invalid_argument("Ling DSpark requires an MLA draft stack");
  if (h.tp_world < 0 || h.tp_world > h.world)
    throw std::invalid_argument("DFlash2: tp_world must be in [0, world]");
  const int tw = h.tp_world > 0 ? h.tp_world : h.world;
  if (!cfg.tp_splittable(tw) || h.rank < 0 || h.rank >= h.world)
    throw std::invalid_argument(
        "DFlash2: the drafter's heads / kv heads / MLP rows do not split across the world");
  if (h.world > 1 && (!h.boundary || h.boundary() == nullptr))
    throw std::invalid_argument("DFlash2: a TP world needs the host's current boundary reducer");
  if (h.zero_contributor) {
    if (h.world <= 1 || h.rank < tw || h.vocab_count != 0 ||
        cfg.backbone != DFlash2Config::Backbone::DSparkQwen3)
      throw std::invalid_argument(
          "DFlash2: zero_contributor requires DSparkQwen3 with world > tp_world and vocab_count == 0");
    return;
  }
  if (cfg.exl3_pack() && (h.exl3_ws == nullptr || cfg.backbone != DFlash2Config::Backbone::DSparkQwen3))
    throw std::invalid_argument("DFlash2: an EXL3 draft pack needs the DSpark layers and the host's EXL3 workspace");
  if (cfg.own_head()) {
    const auto [first, count] = cfg.head_slice(h.rank, tw);
    if (h.vocab_begin != first || h.vocab_count != count)
      throw std::invalid_argument("DFlash2: the host's walk rows are not this rank's rows of the draft pack's head");
  }
  if (cfg.backbone == DFlash2Config::Backbone::Inkling2) {
    if (!h.store_step_feature || !h.load_step_feature)
      throw std::invalid_argument("DFlash2: the Inkling 2 draft needs the host's per-position feature store");
    if (cfg.target_layer_ids.empty() || static_cast<int>(cfg.target_layer_ids.size()) > kInk2DraftMaxTaps ||
        cfg.selector_rank > kInk2DraftMaxRank || cfg.head_dim != 128 || cfg.conv_taps != 0)
      throw std::invalid_argument("DFlash2: the Inkling 2 draft's taps, rank or head width are past the kernels'");
  }
}
}  // namespace

void DFlash2Drafter::init(const DFlash2Host& h, const std::string& dir) {
  if (on_) throw std::logic_error("DFlash2Drafter: init called twice");
  // The drafter's own architecture string decides (never a guess): the
  // block drafter takes the DFlash2 v2 draft only.
  const std::string arch = drafter_architecture(dir);
  if (arch != "DFlash2DraftModel")
    throw std::invalid_argument("DFlash2: the block drafter needs the DFlash2DraftModel architecture (got '" +
                                arch + "')");
  auto cfg = DFlash2Config::from_json_file(dir + "/config.json");
  validate_host(cfg, h);
  init(h, cfg, load_dflash2_weights(cfg, dir, h.stream, h.rank, h.world, h.weights_fp8));
}

void DFlash2Drafter::init(const DFlash2Host& h, const DFlash2Config& cfg, DFlash2Weights weights) {
  if (on_) throw std::logic_error("DFlash2Drafter: init called twice");
  cfg_ = cfg;
  validate_host(cfg_, h);
  h_ = h;
  const int tw = h.tp_world > 0 ? h.tp_world : h.world;
  h_.tp_world = tw;
  // The selector's confidence is its own logit until a host calibrates it.
  // Inkling 2's bundled draft starts from its measured fit.
  if (cfg_.backbone != DFlash2Config::Backbone::Inkling2) conf_fit_ = Ink2DraftConfidenceFit{0.0f, 1.0f};
  tap_.assign(h.num_target_layers + 1, -1);
  for (size_t t = 0; t < cfg_.target_layer_ids.size(); ++t)
    tap_[cfg_.target_layer_ids[t]] = static_cast<int>(t);
  w_ = std::move(weights);
  if (h.zero_contributor) {
    df_nh_ = df_kvh_ = df_qw_ = df_kvr_ = df_i_ = 0;
    const int QR = cfg_.query_rows();
    const int D = cfg_.drafts();
    df_batch_ = std::max(1, h.max_decode_rows / (D + 1));
    const int BR = df_batch_ * QR, BD = df_batch_ * D;
    const int H = h.hidden;
    DGPP_CUDA_OK(cudaMalloc(&df_o_, static_cast<size_t>(BR) * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&df_markov_ids_, static_cast<size_t>(df_batch_) * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_markov_scores_, static_cast<size_t>(df_batch_) * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_markov_prev_, static_cast<size_t>(df_batch_) * 8));
    DGPP_CUDA_OK(cudaMalloc(&df_ids_, static_cast<size_t>(BR) * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_sc_, static_cast<size_t>(BR) * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_tok_, static_cast<size_t>(BD) * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_pos_, static_cast<size_t>(BR) * 8));
    DGPP_CUDA_OK(cudaMalloc(&df_tokens_, static_cast<size_t>(BR) * 8));
    DGPP_CUDA_OK(cudaMallocHost(&df_tok_h_, static_cast<size_t>(BD) * 4));
    DGPP_CUDA_OK(cudaMallocHost(&df_io64_h_, static_cast<size_t>(2) * BR * 8));
    DGPP_CUDA_OK(cudaMalloc(&df_table_, dflash2_topk_table_elems(BR, cfg_.selector_top_k, h.world) * 2));
    DGPP_CUDA_OK(cudaMallocHost(&df_mirror_h_, static_cast<size_t>(h.max_requests) * D * 4));
    DGPP_CUDA_OK(cudaMallocHost(&df_cands_h_, static_cast<size_t>(h.max_requests) * D * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_conf_, static_cast<size_t>(h.max_requests) * D * 4));
    DGPP_CUDA_OK(cudaMemset(df_conf_, 0, static_cast<size_t>(h.max_requests) * D * 4));
    DGPP_CUDA_OK(cudaStreamSynchronize(h.stream));
    on_ = true;
    return;
  }
  const DFlash2Config::TpSlice slice = cfg_.tp_slice(h.rank, tw);
  df_nh_ = slice.heads;
  df_kvh_ = slice.kv_heads;
  df_qw_ = slice.heads * cfg_.head_dim;
  df_kvr_ = slice.kv_heads * cfg_.head_dim;
  df_i_ = slice.inter;
  // The draft's rope table: plain at the draft's own theta, or riding the
  // target's YaRN ramp (the same wavelengths at the draft's band — the
  // drafter rotates its full 128-dim head, so its band sits at lanes
  // 33..48 where a rotary-64 target's sits at 16..24). The draft kernel
  // takes no mscale (the ramp's attention factor rides the target's
  // rotation only).
  {
    std::vector<float> host(static_cast<size_t>(cfg_.head_dim) / 2);
    if (h.rope != nullptr) {
      h.rope->validate("rope_scaling");
      yarn_rope_inv_freq_host(cfg_.head_dim, cfg_.rope_theta, h.rope->correction_max_position(),
                              h.rope->factor, h.rope->beta_fast, h.rope->beta_slow, host.data());
    } else {
      const double theta = cfg_.rope_theta;
      for (size_t i = 0; i < host.size(); ++i)
        host[i] = static_cast<float>(
            std::pow(theta, -static_cast<double>(2 * i) / static_cast<double>(cfg_.rotary_dim)));
    }
    DGPP_CUDA_OK(cudaMalloc(&df_inv_freq_, host.size() * 4));
    if (cfg_.backbone == DFlash2Config::Backbone::MiniMaxM3)
      minimax_rope_inv_freq(df_inv_freq_, host.size(), cfg_.rotary_dim, cfg_.rope_theta, h.stream);
    else
      DGPP_CUDA_OK(cudaMemcpy(df_inv_freq_, host.data(), host.size() * 4, cudaMemcpyHostToDevice));
  }
  // Feature path at rows_cap rows; the block forward at BR = df_batch_ *
  // query_rows stacked rows (the stacked draft batch widens the row-wise
  // scratch to one verify batch's worth at the row ceiling; the per-slot
  // calls — attention, head, top-K, walk — run at row offsets inside the
  // same buffers).
  const int CR = rows_cap();
  const int QR = cfg_.query_rows();
  const int D = cfg_.drafts();
  df_batch_ = std::max(1, h.max_decode_rows / (D + 1));
  const int BR = df_batch_ * QR, BD = df_batch_ * D;
  const size_t MT = static_cast<size_t>(h.max_tokens);
  const int H = h.hidden;
  if (cfg_.backbone == DFlash2Config::Backbone::MiniMaxM3 && h.native_activations) {
    const size_t elements = std::max(static_cast<size_t>(CR) * H,
                                    static_cast<size_t>(BR) * std::max({H, df_qw_, df_i_}));
    DGPP_CUDA_OK(cudaMalloc(&df_native_codes_, elements));
    DGPP_CUDA_OK(cudaMalloc(&df_native_scales_, elements / 32));
  }
  const bool ink = cfg_.backbone == DFlash2Config::Backbone::Inkling2;
  if (ink) {
    // The tapped states themselves: each draft layer mixes them on its own.
    DGPP_CUDA_OK(cudaMalloc(&df_taps_, cfg_.target_layer_ids.size() * MT * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&df_frnn_, static_cast<size_t>(df_batch_) * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&df_ctx_, static_cast<size_t>(BD) * 3 * cfg_.selector_rank * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_state_, static_cast<size_t>(df_batch_) * cfg_.selector_rank * 2));
    DGPP_CUDA_OK(cudaMalloc(&df_latent_, static_cast<size_t>(df_batch_) * cfg_.selector_rank * 2));
    DGPP_CUDA_OK(cudaMalloc(&df_raw_, static_cast<size_t>(df_batch_) * 3 * cfg_.selector_rank * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_stop_, 16));
    DGPP_CUDA_OK(cudaMemset(df_stop_, 0, 16));
    DGPP_CUDA_OK(cudaMalloc(&df_surv_, static_cast<size_t>(std::max(df_batch_, 32)) * 4));
    DGPP_CUDA_OK(cudaMallocHost(&df_floor_h_, static_cast<size_t>(h.max_requests + 1) * 4));
    std::fill(df_floor_h_, df_floor_h_ + h.max_requests + 1, 0.0f);
  } else {
    DGPP_CUDA_OK(cudaMalloc(&df_acc_, MT * H * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_t32_, MT * H * 4));
  }
  DGPP_CUDA_OK(cudaMalloc(&df_norm_, static_cast<size_t>(CR) * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_kv_, static_cast<size_t>(CR) * 2 * df_kvr_ * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_resid_, static_cast<size_t>(BR) * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_x_, static_cast<size_t>(BR) * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_xc_, static_cast<size_t>(BR) * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_qkv_, static_cast<size_t>(BR) * (df_qw_ + 2 * df_kvr_) * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_q_, static_cast<size_t>(BR) * df_qw_ * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_attn_, static_cast<size_t>(BR) * df_qw_ * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_attn_part_, dflash2_block_attn_partials_bytes(BR, df_nh_)));
  DGPP_CUDA_OK(cudaMalloc(&df_o_, static_cast<size_t>(BR) * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_mlp_, static_cast<size_t>(BR) * df_i_ * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_gate_, static_cast<size_t>(BR) * df_i_ * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_up_, static_cast<size_t>(BR) * df_i_ * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_zero_, QR * 4));
  DGPP_CUDA_OK(cudaMemsetAsync(df_zero_, 0, QR * 4, h.stream));
  if (cfg_.conv_taps)
    DGPP_CUDA_OK(cudaMalloc(&df_delta_,
                            static_cast<size_t>(BR) * 2 * cfg_.conv_taps * cfg_.conv_groups() * 2));
  DGPP_CUDA_OK(cudaMalloc(&df_h_, static_cast<size_t>(BR) * H * 2));
  // The head rows, top-K and hidden projection run once over every
  // stacked row (the anchor rows' entries unused): one head stream a
  // step instead of one per slot.
  DGPP_CUDA_OK(cudaMalloc(&df_logits_, static_cast<size_t>(BR) * h.vocab_count * 4));
  df_topk_ws_bytes_ = dflash2_topk_ws_bytes(h.vocab_count, BR, cfg_.selector_top_k);
  DGPP_CUDA_OK(cudaMalloc(&df_topk_ws_, df_topk_ws_bytes_));
  DGPP_CUDA_OK(cudaMalloc(&df_hidden32_, static_cast<size_t>(BR) * cfg_.selector_rank * 4));
  DGPP_CUDA_OK(cudaMalloc(&df_sel_ws_, dflash2_selector_ws_elems(df_batch_, D, cfg_.selector_top_k) * 4));
  if (cfg_.markov_head() ||
      ink) {
    DGPP_CUDA_OK(
        cudaMalloc(&df_markov_logits_, static_cast<size_t>(df_batch_) * h.vocab_count * 4));
    DGPP_CUDA_OK(
        cudaMalloc(&df_markov_ids_, static_cast<size_t>(df_batch_) * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(
        cudaMalloc(&df_markov_scores_, static_cast<size_t>(df_batch_) * cfg_.selector_top_k * 4));
    DGPP_CUDA_OK(cudaMalloc(&df_markov_prev_, static_cast<size_t>(df_batch_) * 8));
  }
  DGPP_CUDA_OK(cudaMalloc(&df_ids_, static_cast<size_t>(BR) * cfg_.selector_top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&df_sc_, static_cast<size_t>(BR) * cfg_.selector_top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&df_tok_, static_cast<size_t>(BD) * 4));
  DGPP_CUDA_OK(cudaMalloc(&df_pos_, static_cast<size_t>(BR) * 8));
  DGPP_CUDA_OK(cudaMalloc(&df_tokens_, static_cast<size_t>(BR) * 8));
  DGPP_CUDA_OK(cudaMallocHost(&df_tok_h_, static_cast<size_t>(BD) * 4));
  DGPP_CUDA_OK(cudaMallocHost(&df_io64_h_, static_cast<size_t>(2) * BR * 8));
  // World > 1: the ranks' slice top-K lists meet in one boundary fold
  // (the eager fold runs in place on df_table_; a capture folds the
  // recorder's staged buffer). The recorded drafts' pinned mirror, one
  // row per request slot.
  if (h.world > 1)
    DGPP_CUDA_OK(cudaMalloc(&df_table_, dflash2_topk_table_elems(BR, cfg_.selector_top_k, h.world) * 2));
  DGPP_CUDA_OK(cudaMallocHost(&df_mirror_h_, static_cast<size_t>(h.max_requests) * D * 4));
  DGPP_CUDA_OK(cudaMallocHost(&df_cands_h_, static_cast<size_t>(h.max_requests) * D * cfg_.selector_top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&df_conf_, static_cast<size_t>(h.max_requests) * D * 4));
  DGPP_CUDA_OK(cudaMemset(df_conf_, 0, static_cast<size_t>(h.max_requests) * D * 4));
  DGPP_CUDA_OK(cudaStreamSynchronize(h.stream));
  on_ = true;
}

void DFlash2Drafter::free() {
  cudaFree(df_native_codes_);
  cudaFree(df_native_scales_);
  df_native_codes_ = nullptr;
  df_native_scales_ = nullptr;
  cudaFree(df_taps_);
  cudaFree(df_frnn_);
  cudaFree(df_ctx_);
  cudaFree(df_state_);
  cudaFree(df_latent_);
  cudaFree(df_raw_);
  cudaFree(df_stop_);
  cudaFree(df_surv_);
  cudaFreeHost(df_floor_h_);
  df_raw_ = nullptr;
  df_stop_ = nullptr;
  df_surv_ = nullptr;
  df_floor_h_ = nullptr;
  df_taps_ = nullptr;
  df_frnn_ = nullptr;
  df_ctx_ = nullptr;
  df_state_ = nullptr;
  df_latent_ = nullptr;
  cudaFree(df_inv_freq_);
  cudaFree(df_acc_);
  cudaFree(df_t32_);
  cudaFree(df_norm_);
  cudaFree(df_kv_);
  cudaFree(df_resid_);
  cudaFree(df_x_);
  cudaFree(df_xc_);
  cudaFree(df_qkv_);
  cudaFree(df_q_);
  cudaFree(df_attn_);
  cudaFree(df_attn_part_);
  cudaFree(df_o_);
  cudaFree(df_mlp_);
  cudaFree(df_gate_);
  cudaFree(df_up_);
  cudaFree(df_zero_);
  cudaFree(df_delta_);
  cudaFree(df_h_);
  cudaFree(df_logits_);
  cudaFree(df_topk_ws_);
  cudaFree(df_hidden32_);
  cudaFree(df_sel_ws_);
  cudaFree(df_markov_logits_);
  cudaFree(df_markov_ids_);
  cudaFree(df_markov_scores_);
  cudaFree(df_markov_prev_);
  cudaFree(df_ids_);
  cudaFree(df_sc_);
  cudaFree(df_tok_);
  cudaFree(df_pos_);
  cudaFree(df_tokens_);
  cudaFree(df_table_);
  cudaFree(df_conf_);
  cudaFreeHost(df_tok_h_);
  cudaFreeHost(df_io64_h_);
  cudaFreeHost(df_mirror_h_);
  cudaFreeHost(df_cands_h_);
  df_inv_freq_ = nullptr;
  df_acc_ = nullptr;
  df_t32_ = nullptr;
  df_norm_ = nullptr;
  df_kv_ = nullptr;
  df_resid_ = nullptr;
  df_x_ = nullptr;
  df_xc_ = nullptr;
  df_qkv_ = nullptr;
  df_q_ = nullptr;
  df_attn_ = nullptr;
  df_attn_part_ = nullptr;
  df_o_ = nullptr;
  df_mlp_ = nullptr;
  df_gate_ = nullptr;
  df_up_ = nullptr;
  df_zero_ = nullptr;
  df_delta_ = nullptr;
  df_h_ = nullptr;
  df_logits_ = nullptr;
  df_topk_ws_ = nullptr;
  df_topk_ws_bytes_ = 0;
  df_hidden32_ = nullptr;
  df_sel_ws_ = nullptr;
  df_markov_logits_ = nullptr;
  df_markov_ids_ = nullptr;
  df_markov_scores_ = nullptr;
  df_markov_prev_ = nullptr;
  df_ids_ = nullptr;
  df_sc_ = nullptr;
  df_tok_ = nullptr;
  df_pos_ = nullptr;
  df_tokens_ = nullptr;
  df_table_ = nullptr;
  df_conf_ = nullptr;
  df_tok_h_ = nullptr;
  df_io64_h_ = nullptr;
  df_mirror_h_ = nullptr;
  df_cands_h_ = nullptr;
  w_ = DFlash2Weights();
  on_ = false;
  df_specs_ = nullptr;
  df_props_ = nullptr;
  df_props_h_ = nullptr;
  df_props_stride_ = 0;
}

int DFlash2Drafter::tap(int layer) const {
  if (layer < 0 || layer >= static_cast<int>(tap_.size())) return -1;
  return tap_[layer];
}

void DFlash2Drafter::project_tap(int tap, const uint16_t* features, int rows, bool capture) {
  const int H = h_.hidden;
  if (!capture && observer_) observer_(cfg_.target_layer_ids.at(tap), "tap", features, rows, H, h_.stream);
  if (h_.nvfp4.views) {
    const auto* view = h_.nvfp4.views + cfg_.num_hidden_layers * DFlash2Nvfp4::Count + tap;
    launch_moe_grouped_mma_fp4_f32(features, H, h_.nvfp4.segments + (rows - 1), 1, rows, 0, view, 0,
                                    df_t32_, H, H, H, h_.stream);
  } else {
    const uint16_t* slice = w_.fc + static_cast<size_t>(tap) * H * H;
    // The wide GLM tap GEMM can select a split-K plan with a copy-engine
    // accumulator reset. Keep all five projections on compute during capture.
    if (capture && cfg_.head_dim == 64 && rows > 16 && rows <= h_.max_decode_rows)
      launch_mma_gemv_bf16_f32(features, H, slice, df_t32_, rows, H, H, H, h_.stream,
                               h_.gemm_ws, h_.gemm_ws_bytes);
    else
      h_.gemm->matmul(features, slice, df_t32_, rows, H, H, DType::BF16, GemmOut::F32, static_cast<size_t>(H),
                      h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
  }
  dflash2_acc_f32(df_acc_, df_t32_, static_cast<int64_t>(rows) * H, tap == 0 ? 0 : 1, h_.stream);
}

uint16_t* DFlash2Drafter::tap_rows(int tap) const {
  if (df_taps_ == nullptr || tap < 0 || tap >= static_cast<int>(cfg_.target_layer_ids.size()))
    throw std::out_of_range("DFlash2Drafter: tap rows");
  return df_taps_ + static_cast<size_t>(tap) * static_cast<size_t>(h_.max_tokens) * static_cast<size_t>(h_.hidden);
}

const int32_t* DFlash2Drafter::drafts_host(int req) const {
  return df_mirror_h_ + static_cast<size_t>(req) * static_cast<size_t>(cfg_.drafts());
}

const int32_t* DFlash2Drafter::candidates_host(int req) const {
  return df_cands_h_ + static_cast<size_t>(req) * static_cast<size_t>(cfg_.drafts()) *
                           static_cast<size_t>(cfg_.selector_top_k);
}

void DFlash2Drafter::arm_proposals(const SampleSpec* specs, DraftProposal* proposals,
                                   DraftProposal* proposals_host, int stride) {
  if (specs != nullptr && (proposals == nullptr || stride < cfg_.drafts()))
    throw std::invalid_argument("arm_proposals: proposals / stride");
  df_specs_ = specs;
  df_props_ = proposals;
  df_props_h_ = proposals_host;
  df_props_stride_ = stride;
}

void DFlash2Drafter::plan_entries(const DFlash2Config& cfg, int world, int decode_rows,
                                  int max_tokens, int max_requests, int64_t vocab_count,
                                  bool weights_fp8,
                                  std::vector<std::pair<std::string, size_t>>* out,
                                  size_t native_weight_bytes, bool native_activations,
                                  int comm_world, bool zero_contributor) {
  const int cw = comm_world > 0 ? comm_world : world;
  if (!cfg.tp_splittable(world))
    throw std::invalid_argument(
        "DFlash2 plan: the drafter's heads / kv heads / MLP rows do not split across the world");
  // The widest rank's slice: equal shares when the world divides them.
  const DFlash2Config::TpSlice wide = cfg.tp_slice_widest(world);
  const size_t H = cfg.hidden_size, I = static_cast<size_t>(wide.inter);
  const size_t QR = static_cast<size_t>(cfg.query_rows()), D = cfg.drafts();
  const size_t BW = batch_width(cfg, decode_rows, max_requests);
  const size_t BR = BW * QR, BD = BW * D, CR = rows_cap();
  const size_t QW = static_cast<size_t>(wide.heads) * cfg.head_dim,
               KV = static_cast<size_t>(wide.kv_heads) * cfg.head_dim,
               NH = static_cast<size_t>(wide.heads);
  const size_t K = cfg.selector_top_k;
  if (zero_contributor) {
    if (native_weight_bytes > 0) out->push_back({"dflash2 drafter weights (d2t)", native_weight_bytes});
    out->push_back({"dflash2 zero-contributor scratch",
                    BR * (H * 2 + 2 * K * 4 + 16) + BW * (K * 8 + 8) + BD * 8 + 2 * BR * 8 +
                        dflash2_topk_table_elems(BR, K, cw) * 2 +
                        static_cast<size_t>(max_requests) * D * (8 + K * 4)});
    return;
  }
  const size_t M = static_cast<size_t>(max_tokens), V = static_cast<size_t>(vocab_count);
  if (cfg.backbone == DFlash2Config::Backbone::MiniMaxM3 && native_activations)
    out->push_back({"MiniMax DSpark MXFP8 activation scratch",
                    std::max(CR * H, BR * std::max({H, QW, I})) * 33 / 32});
  const size_t G = cfg.conv_groups(), TAPS = cfg.conv_taps, RANK = cfg.selector_rank;
  out->push_back(
      {weights_fp8 ? "dflash2 drafter weights (this rank's slices; the block matrices as fp8, the "
                     "rest bf16)"
                   : "dflash2 drafter weights (this rank's slices)",
       native_weight_bytes ? native_weight_bytes : dflash2_weights_bytes(cfg, world, weights_fp8)});
  // acc + tap F32 (Inkling 2: the tapped states themselves), norm/kv
  // scratch, rope table.
  const bool ink = cfg.backbone == DFlash2Config::Backbone::Inkling2;
  out->push_back({"dflash2 feature path",
                  (ink ? cfg.target_layer_ids.size() * M * H * 2 : 2 * M * H * 4) + CR * H * 2 + CR * 2 * KV * 2 +
                      static_cast<size_t>(cfg.head_dim) / 2 * 4});
  // resid, x, xc, o, h; mlp, gate, up; qkv; q, attn; the conv deltas; the
  // block's positions and tokens; the zero requests; the split-key partials.
  out->push_back({"dflash2 block scratch",
                  BR * (5 * H * 2 + 3 * I * 2 + (QW + 2 * KV) * 2 + 2 * QW * 2 + 2 * TAPS * G * 2 + 16) +
                      QR * 4 + dflash2_block_attn_partials_bytes(static_cast<int>(BR), NH)});
  // The draft rows' head logits.
  out->push_back({"dflash2 head logits", BR * V * 4});
  // The top-K partials, the hidden projection, the ids/scores and the
  // proposals.
  out->push_back({"dflash2 candidate buffers",
                  dflash2_topk_ws_bytes(V, BR, K) + BR * (RANK * 4 + 2 * K * 4) + BD * 4});
  if (cfg.backbone == DFlash2Config::Backbone::MiniMaxM3)
    out->push_back({"MiniMax full-vocabulary Markov step", BW * (V * 4 + K * 8 + 8)});
  if (cfg.backbone == DFlash2Config::Backbone::DSparkQwen3 || cfg.backbone == DFlash2Config::Backbone::LingMLA)
    out->push_back({"DSpark full-vocabulary Markov step", BW * (V * 4 + K * 8 + 8)});
  if (ink)
    out->push_back({"Inkling 2 recurrent head (a step's logits, the context terms, the states)",
                    BW * (V * 4 + K * 8 + 8) + BW * H * 2 + BD * 3 * RANK * 4 + 2 * BW * RANK * 2 +
                        BW * 3 * RANK * 4});
  // The pinned readbacks and staging (the recorded drafts' mirrors, the
  // walked candidates) and the fold table at world > 1.
  out->push_back({"dflash2 pinned staging",
                  BD * 4 + 2 * BR * 8 +
                      (cw > 1 ? dflash2_topk_table_elems(BR, K, cw) * 2 : 0) +
                      static_cast<size_t>(max_requests) * D * 4 +
                      static_cast<size_t>(max_requests) * D * K * 4});
  // The selector's confidence per draft, [max_requests][drafts].
  out->push_back({"dflash2 confidence", static_cast<size_t>(max_requests) * D * 4});
}

// ---- the feature path ----------------------------------------------------------

void DFlash2Drafter::store_features(int T, const int32_t* d_req, const int64_t* d_pos) {
  if (h_.zero_contributor) return;
  if (cfg_.backbone == DFlash2Config::Backbone::Inkling2) {
    inkling2_store_features(T, d_req, d_pos);
    return;
  }
  const int H = h_.hidden;
  const int L = cfg_.num_hidden_layers, KV = df_kvr_;
  const int KVH = df_kvh_, HD = cfg_.head_dim;
  const int32_t* tables = h_.device_tables;
  const int bpr = h_.total_blocks;
  const int bt = h_.block_tokens;
  for (int off = 0; off < T; off += rows_cap()) {
    const int rows = std::min(rows_cap(), T - off);
    const bool native = cfg_.backbone == DFlash2Config::Backbone::MiniMaxM3;
    if (native)
      minimax_context_norm(df_acc_ + static_cast<size_t>(off) * H, w_.hidden_norm, df_norm_, rows,
                           H, cfg_.rms_norm_eps, h_.stream);
    else
      dflash2_norm_f32_bf16(df_acc_ + static_cast<size_t>(off) * H, w_.hidden_norm, df_norm_, rows,
                            H, cfg_.rms_norm_eps, h_.stream);
    if (df_native_codes_)
      launch_mxfp8_quantize_rows(df_norm_, H, rows, H, df_native_codes_, df_native_scales_,
                                 h_.stream);
    for (int l = 0; l < L; ++l) {
      const auto& w = w_.layers[l];
      if (native) {
        if (df_native_codes_)
          launch_mxfp8_gemm_bf16(df_native_codes_, df_native_scales_,
                                  w.qkv_fp8 + static_cast<size_t>(df_qw_) * H,
                                  w.qkv_e8m0 + static_cast<size_t>(df_qw_) * H / 32, df_kv_,
                                  rows, 2 * KV, H, h_.stream);
        else
          launch_scale_gemm_grid_e8m0_bf16(df_norm_, H, w.qkv_fp8 + static_cast<size_t>(df_qw_) * H,
                                         w.qkv_e8m0 + static_cast<size_t>(df_qw_) * H / 32, df_kv_,
                                         rows, 2 * KV, H, h_.stream, 2 * KV, 0, 5, nullptr, 0,
                                         false);
        minimax_norm_rope(df_kv_, w.k_norm, df_kv_, d_pos + off, df_inv_freq_, rows, KVH,
                          cfg_.rotary_dim, cfg_.rms_norm_eps, h_.stream, 2 * KV, 2 * KV);
      } else {
        if (h_.nvfp4.views)
          launch_dense_mma_fp4_prod_bf16(df_norm_, H, h_.nvfp4.segments + (rows - 1),
                                         h_.nvfp4.views + l * DFlash2Nvfp4::Count + DFlash2Nvfp4::Kv, 0,
                                         df_kv_, rows, 2 * KV, H, h_.stream);
        else if (w.exl3())
          // An EXL3 pack: the context's keys and values through the k | v
          // rows the block's own product reads.
          launch_exl3_gemm_bf16(df_norm_, static_cast<size_t>(H), w.x_kv(df_qw_), df_kv_, rows, 2 * KV, H,
                                static_cast<size_t>(2 * KV), h_.stream, h_.exl3_ws, h_.exl3_ws_bytes);
        else if (cfg_.backbone == DFlash2Config::Backbone::DSparkQwen3)
          launch_mma_gemv_bf16_bf16(df_norm_, static_cast<size_t>(H), w.kv_rows, df_kv_, rows, 2 * KV, H,
                                    static_cast<size_t>(2 * KV), h_.stream, h_.gemm_ws, h_.gemm_ws_bytes);
        else
          h_.gemm->matmul(df_norm_, w.kv_rows, df_kv_, rows, 2 * KV, H, DType::BF16, GemmOut::BF16,
                          static_cast<size_t>(H), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
        dflash2_norm_rope_bf16(df_kv_, 2 * KV, w.k_norm, d_pos + off, df_inv_freq_, df_kv_, 2 * KV,
                               rows, KVH, HD, cfg_.rms_norm_eps, h_.stream);
      }
      const auto plane = h_.plane(l);
      paged_kv_append(df_kv_, 2 * KV, df_kv_ + KV, 2 * KV, d_req + off, d_pos + off, rows, tables, bpr,
                    bt, KVH, HD, plane.k, plane.v, nullptr, nullptr, h_.stream);
    }
  }
}

// Inkling 2: every draft layer mixes the run's tapped states with its own
// row of weights, normalizes the mix and projects it to that layer's context
// keys and values. One more mix is the recurrent head's feature, which the
// host keeps per position.
void DFlash2Drafter::inkling2_store_features(int T, const int32_t* d_req, const int64_t* d_pos) {
  const int H = h_.hidden, L = cfg_.num_hidden_layers, KV = df_kvr_, KVH = df_kvh_, HD = cfg_.head_dim;
  const int taps = static_cast<int>(cfg_.target_layer_ids.size());
  const size_t MT = static_cast<size_t>(h_.max_tokens);
  for (int off = 0; off < T; off += rows_cap()) {
    const int rows = std::min(rows_cap(), T - off);
    Ink2DraftMixArgs mix;
    for (int t = 0; t < taps; ++t) mix.tap[t] = df_taps_ + (static_cast<size_t>(t) * MT + off) * H;
    mix.taps = taps;
    mix.out = df_norm_;
    mix.rows = rows;
    mix.hidden = H;
    mix.eps = cfg_.rms_norm_eps;
    for (int l = 0; l < L; ++l) {
      const auto& w = w_.layers[l];
      mix.alpha = w_.ink.fuse_alpha + static_cast<size_t>(l) * taps;
      mix.w = w.dflare_norm;
      ink2_draft_mix_norm(mix, h_.stream);
      h_.gemm->matmul(df_norm_, w.kv_ctx, df_kv_, rows, 2 * KV, H, DType::BF16, GemmOut::BF16,
                      static_cast<size_t>(H), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
      ink2_draft_norm_rope(df_kv_, 2 * KV, w.k_norm_ctx, d_pos + off, df_inv_freq_, df_kv_, 2 * KV, rows, KVH,
                           cfg_.rms_norm_eps, h_.stream);
      const auto plane = h_.plane(l);
      paged_kv_append(df_kv_, 2 * KV, df_kv_ + KV, 2 * KV, d_req + off, d_pos + off, rows, h_.device_tables,
                    h_.total_blocks, h_.block_tokens, KVH, HD, plane.k, plane.v, nullptr, nullptr, h_.stream);
    }
    mix.alpha = w_.ink.fuse_alpha + static_cast<size_t>(L) * taps;
    mix.w = w_.ink.feature_norm;
    ink2_draft_mix_norm(mix, h_.stream);
    h_.store_step_feature(df_norm_, rows, d_req + off, d_pos + off);
  }
}

// ---- the block forward ----------------------------------------------------------

// The stacked blocks' input rows: the target's input rows of the block's
// tokens, through the target's embedding norm where it has one. Inkling 2's
// bundled draft has no mask token: its anchor row is the target's normed
// embedding and every other row a learned row.
void DFlash2Drafter::embed_block(int rows, bool capture) {
  const int H = h_.hidden;
  if (h_.embed_rows) {
    h_.embed_rows(df_tokens_, df_resid_, rows, capture);
    return;
  }
  if (cfg_.backbone != DFlash2Config::Backbone::Inkling2) {
    if (h_.embed_norm == nullptr) {
      embed_gather_bf16(h_.embed, df_tokens_, df_resid_, rows, H, h_.stream);
      return;
    }
    embed_gather_bf16(h_.embed, df_tokens_, df_xc_, rows, H, h_.stream);
    add_rmsnorm_bf16_one(df_xc_, nullptr, h_.embed_norm, df_resid_, rows, H, h_.embed_norm_eps, h_.stream);
    return;
  }
  embed_gather_bf16(h_.embed, df_tokens_, df_xc_, rows, H, h_.stream);
  add_rmsnorm_bf16_one(df_xc_, nullptr, w_.ink.embed_norm, df_resid_, rows, H, cfg_.rms_norm_eps, h_.stream);
  ink2_draft_mask_rows(w_.ink.mask_embed, df_resid_, rows, cfg_.query_rows(), H, h_.stream);
}

// Inkling 2's layers: pre-norm, each residual add fused with the norm that
// follows it (the norm reads the sum before it is rounded), per-head norms
// on q and k ahead of the rotation, and a window that ends at the block's
// last row.
void DFlash2Drafter::inkling2_block_layers(int slots, const int* reqs, bool capture) {
  const int H = h_.hidden, QR = cfg_.query_rows(), R = slots * QR;
  const int L = cfg_.num_hidden_layers, QW = df_qw_, KV = df_kvr_, I = df_i_;
  const int KVH = df_kvh_, HD = cfg_.head_dim, NH = df_nh_;
  const float eps = cfg_.rms_norm_eps;
  const size_t S = static_cast<size_t>(QW) + 2 * KV;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  BoundaryReducer* boundary = h_.boundary ? h_.boundary() : nullptr;
  const auto stage = [&]() -> uint16_t* {
    uint16_t* s = boundary ? boundary->stage(R, H) : nullptr;
    if (boundary && s == nullptr && capture)
      throw std::runtime_error("inkling2 draft: a capture fold does not fit the recorder's staged buffer");
    return s ? s : df_o_;
  };
  const auto fold = [&](uint16_t* buf) {
    if (!boundary) return;
    if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));  // the host-driven fold's contract
    boundary->reduce(buf, R, H);
  };
  const auto gemm = [&](const uint16_t* x, const uint16_t* w, uint16_t* y, int n, int k) {
    h_.gemm->matmul(x, w, y, R, n, k, DType::BF16, GemmOut::BF16, static_cast<size_t>(k), h_.gemm_ws,
                    h_.gemm_ws_bytes, h_.stream);
  };
  const uint16_t* pending = nullptr;
  for (int l = 0; l < L; ++l) {
    const DFlash2LayerWeights& w = w_.layers[l];
    if (pending)
      ink2_draft_add_norm(df_resid_, pending, w.input_norm, df_x_, R, H, eps, h_.stream);
    else
      add_rmsnorm_bf16_one(df_resid_, nullptr, w.input_norm, df_x_, R, H, eps, h_.stream);
    gemm(df_x_, w.qkv, df_qkv_, static_cast<int>(S), H);
    ink2_draft_norm_rope(df_qkv_, static_cast<int64_t>(S), w.q_norm, df_pos_, df_inv_freq_, df_q_, QW, R, NH, eps,
                         h_.stream);
    ink2_draft_norm_rope(df_qkv_ + QW, static_cast<int64_t>(S), w.k_norm, df_pos_, df_inv_freq_, df_qkv_ + QW,
                         static_cast<int64_t>(S), R, KVH, eps, h_.stream);
    const auto plane = h_.plane(l);
    for (int k = 0; k < slots; ++k) {
      const size_t ro = static_cast<size_t>(k) * QR;
      const int32_t* table = h_.device_tables + static_cast<size_t>(reqs[k]) * h_.total_blocks;
      const uint16_t* krow = df_qkv_ + ro * S + QW;
      paged_kv_append(krow, S, krow + KV, S, df_zero_, df_pos_ + ro, QR, table, 1, h_.block_tokens, KVH, HD,
                    plane.k, plane.v, nullptr, nullptr, h_.stream);
      dflash2_block_attn_split(df_q_ + ro * QW, QW, plane.k, plane.v, table, h_.block_tokens, h_.total_blocks, QR,
                               cfg_.layer_window(l), df_pos_ + ro, QR, NH, KVH, HD, scale,
                               df_attn_part_ + ro * static_cast<size_t>(NH) * dflash2_block_attn_splits() * 130,
                               df_attn_ + ro * QW, h_.stream, /*fp32_p=*/false, /*block_window=*/true);
    }
    uint16_t* ao = stage();
    gemm(df_attn_, w.o, ao, H, QW);
    fold(ao);
    ink2_draft_add_norm(df_resid_, ao, w.post_norm, df_x_, R, H, eps, h_.stream);
    gemm(df_x_, w.gate, df_gate_, I, H);
    gemm(df_x_, w.up, df_up_, I, H);
    swiglu_limit_bf16(df_gate_, df_up_, df_mlp_, static_cast<int64_t>(R) * I, INFINITY, h_.stream);
    uint16_t* mo = stage();
    gemm(df_mlp_, w.down, mo, H, I);
    fold(mo);
    pending = mo;
  }
  ink2_draft_add_norm(df_resid_, pending, w_.norm, df_h_, R, H, eps, h_.stream);
}

void DFlash2Drafter::block_layers(int slots, const int* reqs, bool capture) {
  if (cfg_.backbone == DFlash2Config::Backbone::LingMLA) {
    h_.mla_layers(slots, reqs, capture, df_pos_, df_resid_, df_h_);
    return;
  }
  if (cfg_.backbone == DFlash2Config::Backbone::MiniMaxM3) {
    minimax_block_layers(slots, reqs, capture);
    return;
  }
  if (cfg_.backbone == DFlash2Config::Backbone::Inkling2) {
    inkling2_block_layers(slots, reqs, capture);
    return;
  }
  if (cfg_.backbone == DFlash2Config::Backbone::DSparkQwen3) {
    dspark_qwen3_block_layers(slots, reqs, capture);
    return;
  }
  const int H = h_.hidden;
  const int QR = cfg_.query_rows();
  const int L = cfg_.num_hidden_layers, QW = df_qw_, KV = df_kvr_;
  const int KVH = df_kvh_, HD = cfg_.head_dim, NH = df_nh_;
  const int G = cfg_.conv_groups(), TAPS = cfg_.conv_taps;
  const int I = df_i_;
  const float eps = cfg_.rms_norm_eps;
  const int R = slots * QR;
  BoundaryReducer* boundary = h_.boundary ? h_.boundary() : nullptr;
  // The sharded drafter's boundary folds (the host run's pattern): the o
  // and down projections' partial [R, H] outputs summed across the ranks
  // before the output-side convs read them.
  const auto stage = [&](uint16_t* fallback, int width) -> uint16_t* {
    if (!boundary) return fallback;
    uint16_t* s = boundary->stage(R, width);
    if (s == nullptr && capture)
      throw std::runtime_error("dflash2 draft: a capture fold does not fit the recorder's staged buffer");
    return s ? s : fallback;
  };
  const auto fold = [&](uint16_t* buf, int width) {
    if (!boundary) return;
    if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));  // the host-driven fold's contract
    boundary->reduce(buf, R, width);
  };
  const int32_t* tables = h_.device_tables;
  const int bpr = h_.total_blocks;
  const int bt = h_.block_tokens;
  const size_t qkv_stride = static_cast<size_t>(QW) + 2 * KV;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  // The two delta projections per layer can also pick a split-K plan
  // with a memset at 48 and 64 stacked draft rows.
  const auto project_delta = [&](const uint16_t* weight) {
    const int width = 2 * TAPS * G;
    if (capture && HD == 64 && R > 32)
      launch_mma_gemv_bf16_bf16(df_x_, H, weight, df_delta_, R, width, H, width, h_.stream,
                                 h_.gemm_ws, h_.gemm_ws_bytes);
    else
      h_.gemm->matmul(df_x_, weight, df_delta_, R, width, H, DType::BF16, GemmOut::BF16,
                      static_cast<size_t>(H), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
  };
  for (int l = 0; l < L; ++l) {
    const DFlash2LayerWeights& w = w_.layers[l];
    dflash2_rmsnorm_bf16(df_resid_, w.input_norm, df_x_, R, H, eps, h_.stream);
    // The attention conv: deltas from the normed input, one GEMM; side 0
    // conditions the qkv input, side 1 the attention output.
    project_delta(w.attn_conv_kp);
    dflash2_grouped_conv_bf16(df_x_, df_delta_, w.attn_conv_base, df_xc_, R, QR, H, TAPS,
                              cfg_.conv_group_size, 2 * TAPS * G, h_.stream);
    const auto* packed = h_.nvfp4.views ? h_.nvfp4.views + l * DFlash2Nvfp4::Count : nullptr;
    const auto* seg = packed ? h_.nvfp4.segments + (R - 1) : nullptr;
    if (packed)
      launch_dense_mma_fp4_prod_bf16(df_xc_, H, seg, packed, 0, df_qkv_, R, static_cast<int>(qkv_stride), H, h_.stream);
    else if (w.qkv_fp8 != nullptr)
      launch_mma_gemv_fp8_bf16(df_xc_, static_cast<size_t>(H), w.qkv_fp8, w.qkv_scales, df_qkv_, R,
                               static_cast<int>(qkv_stride), H, qkv_stride, 7, 7, h_.stream, h_.gemm_ws,
                               h_.gemm_ws_bytes);
    else
      h_.gemm->matmul(df_xc_, w.qkv, df_qkv_, R, static_cast<int>(qkv_stride), H, DType::BF16,
                      GemmOut::BF16, static_cast<size_t>(H), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
    dflash2_norm_rope_bf16(df_qkv_, qkv_stride, w.q_norm, df_pos_, df_inv_freq_, df_q_, QW, R, NH, HD,
                           eps, h_.stream);
    dflash2_norm_rope_bf16(df_qkv_ + QW, qkv_stride, w.k_norm, df_pos_, df_inv_freq_, df_qkv_ + QW,
                           qkv_stride, R, KVH, HD, eps, h_.stream);
    const auto plane = h_.plane(l);
    for (int k = 0; k < slots; ++k) {
      const size_t ro = static_cast<size_t>(k) * QR;
      const int32_t* table = tables + static_cast<size_t>(reqs[k]) * h_.total_blocks;
      const uint16_t* krow = df_qkv_ + ro * qkv_stride + QW;
      paged_kv_append(krow, qkv_stride, krow + KV, qkv_stride, df_zero_, df_pos_ + ro, QR, table, 1, bt,
                    KVH, HD, plane.k, plane.v, nullptr, nullptr, h_.stream);
      // The split-key form: the row's 2K window in parallel ranges. A
      // causal drafter's rows read the block's rows up to their own.
      dflash2_block_attn_split(df_q_ + ro * QW, QW, plane.k, plane.v, table, bt, bpr, QR,
                               cfg_.sliding_window, df_pos_ + ro, QR, NH, KVH, HD, scale,
                               df_attn_part_ + ro * static_cast<size_t>(NH) * dflash2_block_attn_splits() * 130,
                               df_attn_ + ro * QW, h_.stream, /*fp32_p=*/false,
                               /*block_window=*/false, cfg_.block_causal);
    }
    uint16_t* ao = stage(df_o_, H);
    if (packed)
      launch_dense_mma_fp4_prod_bf16(df_attn_, QW, seg, packed + DFlash2Nvfp4::Output, 0, ao, R, H, QW, h_.stream);
    else if (w.o_fp8 != nullptr)
      launch_mma_gemv_fp8_bf16(df_attn_, static_cast<size_t>(QW), w.o_fp8, w.o_scales, ao, R, H, QW,
                               static_cast<size_t>(H), 7, 7, h_.stream, h_.gemm_ws, h_.gemm_ws_bytes);
    else
      h_.gemm->matmul(df_attn_, w.o, ao, R, H, QW, DType::BF16, GemmOut::BF16, QW, h_.gemm_ws,
                      h_.gemm_ws_bytes, h_.stream);
    fold(ao, H);
    dflash2_grouped_conv_bf16(ao, df_delta_ + TAPS * G,
                              w.attn_conv_base + static_cast<size_t>(TAPS) * H, df_xc_, R, QR, H, TAPS,
                              cfg_.conv_group_size, 2 * TAPS * G, h_.stream);
    dflash2_add_rmsnorm_bf16(df_resid_, df_xc_, w.post_norm, df_x_, R, H, eps, h_.stream);
    // The MLP conv: same shape around the SwiGLU.
    project_delta(w.mlp_conv_kp);
    dflash2_grouped_conv_bf16(df_x_, df_delta_, w.mlp_conv_base, df_xc_, R, QR, H, TAPS,
                              cfg_.conv_group_size, 2 * TAPS * G, h_.stream);
    if (packed) {
      launch_dense_mma_fp4_gate_up_bf16(df_xc_, H, seg, packed + DFlash2Nvfp4::Gate, df_gate_, df_up_,
                                         R, I, H, h_.stream);
    } else if (w.gate_fp8 != nullptr) {
      launch_mma_gemv_fp8_bf16(df_xc_, static_cast<size_t>(H), w.gate_fp8, w.gate_scales, df_gate_, R, I,
                               H, static_cast<size_t>(I), 7, 7, h_.stream, h_.gemm_ws, h_.gemm_ws_bytes);
      launch_mma_gemv_fp8_bf16(df_xc_, static_cast<size_t>(H), w.up_fp8, w.up_scales, df_up_, R, I, H,
                               static_cast<size_t>(I), 7, 7, h_.stream, h_.gemm_ws, h_.gemm_ws_bytes);
    } else {
      h_.gemm->matmul(df_xc_, w.gate, df_gate_, R, I, H, DType::BF16, GemmOut::BF16,
                      static_cast<size_t>(H), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
      h_.gemm->matmul(df_xc_, w.up, df_up_, R, I, H, DType::BF16, GemmOut::BF16, static_cast<size_t>(H),
                      h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
    }
    swiglu_limit_bf16(df_gate_, df_up_, df_mlp_, static_cast<int64_t>(R) * I, INFINITY, h_.stream);
    uint16_t* mo = stage(df_o_, H);
    if (packed)
      launch_dense_mma_fp4_prod_bf16(df_mlp_, I, seg, packed + DFlash2Nvfp4::Down, 0, mo, R, H, I, h_.stream);
    else if (w.down_fp8 != nullptr)
      launch_mma_gemv_fp8_bf16(df_mlp_, static_cast<size_t>(I), w.down_fp8, w.down_scales, mo, R, H, I,
                               static_cast<size_t>(H), 7, 7, h_.stream, h_.gemm_ws, h_.gemm_ws_bytes);
    else
      h_.gemm->matmul(df_mlp_, w.down, mo, R, H, I, DType::BF16, GemmOut::BF16,
                      static_cast<size_t>(I), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
    fold(mo, H);
    dflash2_grouped_conv_bf16(mo, df_delta_ + TAPS * G,
                              w.mlp_conv_base + static_cast<size_t>(TAPS) * H, df_xc_, R, QR, H, TAPS,
                              cfg_.conv_group_size, 2 * TAPS * G, h_.stream);
    add_inplace_bf16(df_resid_, df_xc_, static_cast<int64_t>(R) * H, h_.stream);
  }
  dflash2_rmsnorm_bf16(df_resid_, w_.norm, df_h_, R, H, eps, h_.stream);
}

// A DSpark draft on plain Qwen3 layers (Amazon's Ergo draft): the Qwen3
// block above without its convolutions, every product a kernel launch (the
// host has no cuBLAS object, and a recorded pass stays kernels only).
void DFlash2Drafter::dspark_qwen3_block_layers(int slots, const int* reqs, bool capture) {
  const int H = h_.hidden, QR = cfg_.query_rows(), R = slots * QR;
  const int L = cfg_.num_hidden_layers, QW = df_qw_, KV = df_kvr_, I = df_i_;
  const int KVH = df_kvh_, HD = cfg_.head_dim, NH = df_nh_;
  const float eps = cfg_.rms_norm_eps;
  const size_t S = static_cast<size_t>(QW) + 2 * KV;
  const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
  BoundaryReducer* boundary = h_.boundary ? h_.boundary() : nullptr;
  const auto stage = [&]() -> uint16_t* {
    uint16_t* s = boundary ? boundary->stage(R, H) : nullptr;
    if (boundary && s == nullptr && capture)
      throw std::runtime_error("DSpark draft: a capture fold does not fit the recorder's staged buffer");
    return s ? s : df_o_;
  };
  const auto fold = [&](uint16_t* buf) {
    if (!boundary) return;
    if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));  // the host-driven fold's contract
    boundary->reduce(buf, R, H);
  };
  if (h_.zero_contributor) {
    for (int l = 0; l < L; ++l) {
      uint16_t* ao = stage();
      ergo_zero_bf16(ao, static_cast<int64_t>(R) * H, h_.stream);
      fold(ao);
      uint16_t* mo = stage();
      ergo_zero_bf16(mo, static_cast<int64_t>(R) * H, h_.stream);
      fold(mo);
    }
    return;
  }
  // A matrix is bf16, e4m3 codes with block-128 scales (a loader's fp8 form),
  // or EXL3 (a quantized pack's).
  const auto product = [&](const uint16_t* x, const uint16_t* w, const uint8_t* w8, const float* scales,
                           const Exl3Matrix& wx, uint16_t* y, int n, int k) {
    if (wx.tiles != nullptr)
      launch_exl3_gemm_bf16(x, static_cast<size_t>(k), wx, y, R, n, k, static_cast<size_t>(n), h_.stream, h_.exl3_ws,
                            h_.exl3_ws_bytes);
    else if (w8 != nullptr)
      launch_mma_gemv_fp8_bf16(x, static_cast<size_t>(k), w8, scales, y, R, n, k, static_cast<size_t>(n), 7, 7, h_.stream,
                               h_.gemm_ws, h_.gemm_ws_bytes);
    else
      launch_mma_gemv_bf16_bf16(x, static_cast<size_t>(k), w, y, R, n, k, static_cast<size_t>(n), h_.stream, h_.gemm_ws,
                                h_.gemm_ws_bytes);
  };
  for (int l = 0; l < L; ++l) {
    const DFlash2LayerWeights& w = w_.layers[static_cast<size_t>(l)];
    dflash2_rmsnorm_bf16(df_resid_, w.input_norm, df_x_, R, H, eps, h_.stream);
    product(df_x_, w.qkv, w.qkv_fp8, w.qkv_scales, w.x_qkv, df_qkv_, static_cast<int>(S), H);
    dflash2_norm_rope_bf16(df_qkv_, S, w.q_norm, df_pos_, df_inv_freq_, df_q_, QW, R, NH, HD, eps, h_.stream);
    dflash2_norm_rope_bf16(df_qkv_ + QW, S, w.k_norm, df_pos_, df_inv_freq_, df_qkv_ + QW, S, R, KVH, HD, eps,
                           h_.stream);
    const auto plane = h_.plane(l);
    for (int k = 0; k < slots; ++k) {
      const size_t ro = static_cast<size_t>(k) * QR;
      const int32_t* table = h_.device_tables + static_cast<size_t>(reqs[k]) * h_.total_blocks;
      const uint16_t* krow = df_qkv_ + ro * S + QW;
      paged_kv_append(krow, S, krow + KV, S, df_zero_, df_pos_ + ro, QR, table, 1, h_.block_tokens, KVH, HD, plane.k,
                    plane.v, nullptr, nullptr, h_.stream);
      float* part = df_attn_part_ + ro * static_cast<size_t>(NH) * dflash2_block_attn_splits() * 130;
      // A causal block's rows are a decoder's: row r reads its window's
      // keys up to itself, the block's rows among them once appended. The
      // decode attention's runs take the block through its keys together on
      // the tensor cores (kernels/sink_attn_rows.cu), their partials in
      // this layer's workspace.
      const bool runs = causal_runs_ && cfg_.block_causal && HD == kSinkAttnVDim && sink_attn_supported(HD) &&
                        kSinkAttnRowsQueryVecs % (NH / KVH) == 0 && cfg_.sliding_window > 0 &&
                        cfg_.sliding_window <= INT32_MAX;
      if (runs) {
        const int ns = sink_attn_rows_splits(KVH, dflash2_block_attn_splits());
        const size_t heads = static_cast<size_t>(QR) * ns * NH;
        SinkAttnRowsArgs a;
        a.q = df_q_ + ro * QW;
        a.q_stride = QW;
        a.k_cache = plane.k;
        a.v_cache = plane.v;
        a.union_runs = true;
        a.req_ids = df_zero_;
        a.pos = df_pos_ + ro;
        a.rows = QR;
        a.n_split = ns;
        a.local_heads = NH;
        a.kv_heads = KVH;
        a.block_tokens = h_.block_tokens;
        a.block_tables = table;
        a.blocks_per_request = h_.total_blocks;
        a.window = static_cast<int>(cfg_.sliding_window);
        a.scale = scale;
        a.m_ws = part;
        a.l_ws = part + heads;
        a.c_ws = part + 2 * heads;
        sink_attn_partial_rows(HD, a, h_.stream);
        sink_attn_combine(a.m_ws, a.l_ws, a.c_ws, QR, ns, NH, df_attn_ + ro * QW, h_.stream);
      } else {
        dflash2_block_attn_split(df_q_ + ro * QW, QW, plane.k, plane.v, table, h_.block_tokens, h_.total_blocks, QR,
                                 cfg_.sliding_window, df_pos_ + ro, QR, NH, KVH, HD, scale, part, df_attn_ + ro * QW,
                                 h_.stream, /*fp32_p=*/false, /*block_window=*/false, cfg_.block_causal);
      }
    }
    uint16_t* ao = stage();
    product(df_attn_, w.o, w.o_fp8, w.o_scales, w.x_o, ao, H, QW);
    fold(ao);
    dflash2_add_rmsnorm_bf16(df_resid_, ao, w.post_norm, df_x_, R, H, eps, h_.stream);
    product(df_x_, w.gate, w.gate_fp8, w.gate_scales, w.x_gate, df_gate_, I, H);
    product(df_x_, w.up, w.up_fp8, w.up_scales, w.x_up, df_up_, I, H);
    swiglu_limit_bf16(df_gate_, df_up_, df_mlp_, static_cast<int64_t>(R) * I, INFINITY, h_.stream);
    uint16_t* mo = stage();
    product(df_mlp_, w.down, w.down_fp8, w.down_scales, w.x_down, mo, H, I);
    fold(mo);
    add_inplace_bf16(df_resid_, mo, static_cast<int64_t>(R) * H, h_.stream);
  }
  dflash2_rmsnorm_bf16(df_resid_, w_.norm, df_h_, R, H, eps, h_.stream);
}

// MiniMax defers each MLP residual fold until the next fused Gemma norm.
// Materializing that sum before normalization loses the FP32 pre-rounding value.
void DFlash2Drafter::minimax_block_layers(int slots, const int* reqs, bool capture) {
  const int H = h_.hidden, QR = cfg_.query_rows(), R = slots * QR;
  const int Q = df_qw_, K = df_kvr_, I = df_i_, S = Q + 2 * K;
  const auto observe = [&](int layer, const char* name, const uint16_t* data, int width) {
    if (!capture && observer_) observer_(layer, name, data, R, width, h_.stream);
  };
  auto* boundary = h_.boundary ? h_.boundary() : nullptr;
  const auto stage = [&]() {
    auto* p = boundary ? boundary->stage(R, H) : nullptr;
    if (boundary && !p && capture) throw std::runtime_error("DSpark: capture boundary capacity");
    return p ? p : df_o_;
  };
  const auto fold = [&](uint16_t* p) {
    if (!boundary) return;
    if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));
    boundary->reduce(p, R, H);
  };
  const auto linear = [&](const uint16_t* x, const uint8_t* w, const uint8_t* scale, uint16_t* y,
                          int n, int k, bool quantize = true) {
    if (df_native_codes_) {
      if (quantize)
        launch_mxfp8_quantize_rows(x, k, R, k, df_native_codes_, df_native_scales_, h_.stream);
      launch_mxfp8_gemm_bf16(df_native_codes_, df_native_scales_, w, scale, y, R, n, k, h_.stream);
    } else {
      launch_scale_gemm_grid_e8m0_bf16(x, k, w, scale, y, R, n, k, h_.stream, n, 0, 5, nullptr, 0,
                                       false);
    }
  };
  const uint16_t* pending = nullptr;
  for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& w = w_.layers[l];
    if (pending)
      minimax_add_norm(df_resid_, pending, w.input_norm, df_x_, R, H, cfg_.rms_norm_eps, h_.stream);
    else
      qwen_rmsnorm_bf16(df_resid_, w.input_norm, df_x_, R, H, cfg_.rms_norm_eps, h_.stream);
    observe(l, "input_norm", df_x_, H);
    linear(df_x_, w.qkv_fp8, w.qkv_e8m0, df_qkv_, S, H);
    observe(l, "qkv", df_qkv_, S);
    minimax_norm_rope(df_qkv_, w.q_norm, df_q_, df_pos_, df_inv_freq_, R, df_nh_, cfg_.rotary_dim,
                      cfg_.rms_norm_eps, h_.stream, S, Q);
    minimax_norm_rope(df_qkv_ + Q, w.k_norm, df_qkv_ + Q, df_pos_, df_inv_freq_, R, df_kvh_,
                      cfg_.rotary_dim, cfg_.rms_norm_eps, h_.stream, S, S);
    observe(l, "q", df_q_, Q);
    const auto plane = h_.plane(l);
    for (int b = 0; b < slots; ++b) {
      const size_t row = static_cast<size_t>(b) * QR;
      const auto* table = h_.device_tables + static_cast<size_t>(reqs[b]) * h_.total_blocks;
      const auto* k = df_qkv_ + row * S + Q;
      paged_kv_append(k, S, k + K, S, df_zero_, df_pos_ + row, QR, table, 1, h_.block_tokens, df_kvh_,
                    cfg_.head_dim, plane.k, plane.v, nullptr, nullptr, h_.stream);
      dflash2_block_attn_split(df_q_ + row * Q, Q, plane.k, plane.v, table, h_.block_tokens,
                               h_.total_blocks, QR, cfg_.sliding_window, df_pos_ + row, QR, df_nh_,
                               df_kvh_, cfg_.head_dim, 1.0f / std::sqrt(float(cfg_.head_dim)),
                               df_attn_part_ + row * df_nh_ * dflash2_block_attn_splits() * 130,
                               df_attn_ + row * Q, h_.stream, true);
    }
    observe(l, "attention", df_attn_, Q);
    auto* output = stage();
    linear(df_attn_, w.o_fp8, w.o_e8m0, output, H, Q);
    observe(l, "o_local", output, H);
    fold(output);
    observe(l, "o", output, H);
    minimax_add_norm(df_resid_, output, w.post_norm, df_x_, R, H, cfg_.rms_norm_eps, h_.stream);
    observe(l, "ffn_norm", df_x_, H);
    linear(df_x_, w.gate_fp8, w.gate_e8m0, df_gate_, I, H);
    linear(df_x_, w.up_fp8, w.up_e8m0, df_up_, I, H, false);
    observe(l, "gate", df_gate_, I);
    observe(l, "up", df_up_, I);
    if (df_native_codes_)
      launch_minimax_swiglu_mxfp8_rows(df_gate_, df_up_, I, R, I, cfg_.swiglu_alpha,
                                       cfg_.swiglu_limit, df_native_codes_, df_native_scales_,
                                       h_.stream);
    else
      minimax_swiglu(df_gate_, df_up_, df_mlp_, static_cast<int64_t>(R) * I, cfg_.swiglu_alpha,
                     cfg_.swiglu_limit, h_.stream);
    output = stage();
    linear(df_mlp_, w.down_fp8, w.down_e8m0, output, H, I, false);
    observe(l, "down_local", output, H);
    fold(output);
    observe(l, "down", output, H);
    pending = output;
  }
  minimax_add_norm(df_resid_, pending, w_.norm, df_h_, R, H, cfg_.rms_norm_eps, h_.stream);
}

// The mask rows through the host head and their top-K, per slot at row
// offsets; at world > 1 each rank's slice lists meet in one boundary fold
// and every rank merges the same global top-K (the walk then proposes the
// same tokens on every rank). The proposal: the reference chained selector
// walk (vLLM's _selector_walk_kernel at temperature 0) over each mask
// row's top-K — scores[l][p][c] = unary[l][c] + <pred[id(l-1,p)] *
// hidden[l], succ[id(l,c)]>. The recorded walk draws for a stochastic
// request (the armed proposals); the eager walk is the argmax. Every walk
// with a slot list writes the slots' confidence (the scheduled verify
// depth's input).
void DFlash2Drafter::block_select(int slots, const int* reqs, bool capture) {
  const int H = h_.hidden;
  const int QR = cfg_.query_rows(), D = cfg_.drafts();
  const bool sampled = capture && df_specs_ != nullptr && reqs != nullptr;
  const int64_t V = h_.vocab_count;
  const int topk = cfg_.selector_top_k, rank = cfg_.selector_rank;
  // One head stream for every slot's rows (the mask rows of slot k are
  // rows k*QR + 1 .. k*QR + D; the anchor rows' logits and top-K go
  // unread).
  const int R = slots * QR;
  if (cfg_.markov_head()) {
    // A pack with its own head proposes through it: this rank's rows of the
    // head, vocab_count of them. The walk then runs over head rows, and the
    // candidates leave it as target ids (gather_candidates).
    if (!h_.zero_contributor) {
      if (w_.x.head.tiles != nullptr)
        launch_exl3_gemm_f32(df_h_, static_cast<size_t>(H), w_.x.head, df_logits_, R, static_cast<int>(V), H,
                             static_cast<size_t>(V), h_.stream, h_.exl3_ws, h_.exl3_ws_bytes);
      else
        h_.head(df_h_, df_logits_, R);
    }
    markov_select(slots, reqs, capture);
    return;
  }
  if (cfg_.backbone == DFlash2Config::Backbone::Inkling2) {
    h_.head(df_h_, df_logits_, R);
    inkling2_select(slots, reqs, capture);
    return;
  }
  // The selector reads each row's top-K and nothing else of the head rows:
  // a host whose head goes straight to that top-K writes it here, and the
  // head rows and their scan are not launched.
  // The GLM selector consumes only the seven mask rows. Keep the
  // original indices for the walk and exclude the anchor from the gather.
  const int first = cfg_.head_dim == 64 && slots == 1 ? 1 : 0;
  const int count = R - first;
  const auto* x = df_h_ + first * H;
  auto* ids = df_ids_ + first * topk;
  auto* scores = df_sc_ + first * topk;
  if (!(h_.head_topk && h_.head_topk(x, count, topk, ids, scores))) {
    h_.head(x, df_logits_, count);
    dflash2_topk_f32(df_logits_, ids, scores, V, count, topk, h_.stream, df_topk_ws_, df_topk_ws_bytes_);
  }
  gather_candidates(count, ids, scores, capture);
  h_.gemm->matmul(df_h_, w_.hidden_projection, df_hidden32_, R, rank, H, DType::BF16, GemmOut::F32,
                  static_cast<size_t>(H), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
  const float unary_cap = cfg_.softcap_after_correction ? 0.0f : cfg_.logit_softcap;
  const float score_cap = cfg_.softcap_after_correction ? cfg_.logit_softcap : 0.0f;
  // A slot's walk arguments: its mask rows' candidates, scores and hidden
  // projections, its anchor, and its request's spec, proposals and
  // confidence row.
  const auto slot_of = [&](int k) {
    const size_t ro = static_cast<size_t>(k) * QR, co = static_cast<size_t>(k) * D, mo = ro + 1;
    const size_t po =
        sampled ? static_cast<size_t>(reqs[k]) * static_cast<size_t>(df_props_stride_) : 0;
    Dflash2SelectorSlot s;
    s.ids = df_ids_ + mo * topk;
    s.unary = df_sc_ + mo * topk;
    s.hidden = df_hidden32_ + mo * rank;
    s.anchor = df_tokens_ + ro;
    s.tokens = df_tok_ + co;
    s.pos = sampled ? df_pos_ + ro : nullptr;
    s.spec = sampled ? df_specs_ + reqs[k] : nullptr;
    s.proposal = sampled ? df_props_ + po : nullptr;
    s.proposal_host = sampled && df_props_h_ != nullptr ? df_props_h_ + po : nullptr;
    s.conf = reqs != nullptr ? df_conf_ + static_cast<size_t>(reqs[k]) * D : nullptr;
    return s;
  };
  if (slots <= kDflash2SelectorMaxSlots && dflash2_selector_walk_slots_fits(D, topk, rank)) {
    // Every slot's step tables side by side, then a walk a slot: two
    // launches whatever the slot count.
    Dflash2SelectorSlots all;
    for (int k = 0; k < slots; ++k) all.s[k] = slot_of(k);
    dflash2_selector_walk_slots(all, slots, w_.pred_codebook, w_.succ_codebook, D, topk, rank, df_sel_ws_, h_.stream,
                                unary_cap, score_cap, conf_fit_.bias, conf_fit_.slope);
    return;
  }
  for (int k = 0; k < slots; ++k) {
    const Dflash2SelectorSlot s = slot_of(k);
    dflash2_selector_walk(s.ids, s.unary, s.hidden, w_.pred_codebook, w_.succ_codebook, s.anchor, s.tokens, D, topk,
                          rank, h_.stream, s.pos, s.spec, s.proposal, s.proposal_host, s.conf, unary_cap, score_cap,
                          conf_fit_.bias, conf_fit_.slope);
  }
}

void DFlash2Drafter::gather_candidates(int rows, int32_t* ids, float* scores, bool capture) {
  const int topk = cfg_.selector_top_k;
  if (h_.world > 1) {
    BoundaryReducer* boundary = h_.boundary();
    const size_t elems = dflash2_topk_table_elems(rows, topk, h_.world);
    uint16_t* table = boundary->stage(1, static_cast<int>(elems));
    if (table == nullptr) {
      if (capture)
        throw std::runtime_error("dflash2 draft: the top-K gather does not fit the recorder's staged buffer");
      table = df_table_;
    }
    dflash2_topk_stage(h_.zero_contributor ? nullptr : ids, h_.zero_contributor ? nullptr : scores, rows, topk,
                       h_.vocab_begin, h_.rank, h_.world, table, h_.stream);
    if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));  // the host-driven fold's contract
    boundary->reduce(table, 1, static_cast<int>(elems));
    dflash2_topk_merge(table, rows, topk, h_.world, ids, scores, h_.stream, w_.x.d2t);
  } else if (w_.x.d2t != nullptr) {
    dflash2_map_ids(ids, rows * topk, w_.x.d2t, h_.stream);
  }
}

void DFlash2Drafter::markov_select(int slots, const int* reqs, bool capture) {
  const int H = h_.hidden, QR = cfg_.query_rows(), D = cfg_.drafts();
  const int offset = cfg_.proposal_row_offset();
  const int K = cfg_.selector_top_k, rank = cfg_.selector_rank, V = h_.vocab_count;
  const bool sampled = capture && df_specs_ != nullptr && reqs != nullptr;
  for (int step = 0; step < D; ++step) {
    // The vanilla Markov bias is defined over the whole vocabulary.
    // Shortlisting the base logits first can remove its winning token.
    // Reuse the full-vocabulary FP32 projection and exchange the corrected
    // top-K once per step; all ranks then choose the same predecessor.
    // The kernel indexes the successor table by vocabulary id from
    // vocab_begin on: a table that starts at succ_row0 is addressed from
    // where its row 0 would be.
    if (!h_.zero_contributor) {
      const auto* tokens = step == 0 ? df_tokens_ : df_markov_prev_;
      const int stride = step == 0 ? QR : 1;
      if (w_.x.succ_pairs) {
        dspark_markov_bias_256(df_logits_ + static_cast<size_t>(step + offset) * V, static_cast<int64_t>(QR) * V,
                               w_.pred_codebook, w_.x.succ_pairs, V, tokens, stride, slots, df_markov_logits_, h_.stream);
      } else {
        dsv41_dspark_markov_bias(df_logits_, static_cast<int64_t>(QR) * V, step + offset, w_.pred_codebook,
                                 w_.succ_codebook - static_cast<ptrdiff_t>(w_.succ_row0) * rank, rank, h_.vocab_begin, V,
                                 tokens, stride, slots, df_markov_logits_, V, 1, h_.stream);
      }
      dflash2_topk_f32(df_markov_logits_, df_markov_ids_, df_markov_scores_, V, slots, K, h_.stream,
                       df_topk_ws_, df_topk_ws_bytes_);
    }
    gather_candidates(slots, df_markov_ids_, df_markov_scores_, capture);
    for (int k = 0; k < slots; ++k) {
      const size_t ro = static_cast<size_t>(k) * QR;
      const size_t po = sampled ? static_cast<size_t>(reqs[k]) * df_props_stride_ + step : 0;
      dflash2_sample_candidates(
          df_markov_ids_ + k * K, df_markov_scores_ + k * K, K, step, df_tok_ + k * D + step,
          df_markov_prev_ + k, df_ids_ + (ro + step + offset) * K, h_.stream,
          sampled ? df_pos_ + ro + step + offset : nullptr, sampled ? df_specs_ + reqs[k] : nullptr,
          sampled ? df_props_ + po : nullptr,
          sampled && df_props_h_ != nullptr ? df_props_h_ + po : nullptr, 1 - offset);
    }
  }
  if (!h_.zero_contributor) {
    for (int k = 0; k < slots; ++k) {
      const size_t ro = static_cast<size_t>(k) * QR, co = static_cast<size_t>(k) * D, mo = ro + offset;
      if (reqs != nullptr)
        minimax_dspark_confidence(df_h_ + mo * H, w_.pred_codebook, df_tokens_ + ro, df_tok_ + co,
                                  w_.confidence_weight, w_.confidence_bias,
                                  df_conf_ + static_cast<size_t>(reqs[k]) * D, D, H, rank,
                                  cfg_.vocab_size, h_.stream);
    }
  }
  // Hybrid worlds (0 < tp_world < world, e.g. 4+1 EP=5): zero-contributor ep_only
  // ranks skip the confidence head, so broadcast rank 0's confidence floats
  // bit-exactly across the bus so mtp_schedule picks identical verify depths
  // and CUDA graph variants on every rank.
  if (reqs != nullptr && h_.tp_world > 0 && h_.tp_world < h_.world) {
    if (BoundaryReducer* boundary = h_.boundary ? h_.boundary() : nullptr) {
      const int n_elems = slots * D * 6;
      uint16_t* staged = boundary->stage(1, n_elems);
      if (staged == nullptr && capture)
        throw std::runtime_error("DSpark: confidence broadcast does not fit the recorder's staged buffer");
      uint16_t* buf = staged ? staged : df_table_;
      if (h_.rank == 0) {
        for (int k = 0; k < slots; ++k)
          dflash2_pack_f32_digits(df_conf_ + static_cast<size_t>(reqs[k]) * D,
                                  buf + static_cast<size_t>(k) * D * 6, D, h_.stream);
      } else {
        ergo_zero_bf16(buf, n_elems, h_.stream);
      }
      if (!capture) DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));
      boundary->reduce(buf, 1, n_elems);
      for (int k = 0; k < slots; ++k)
        dflash2_unpack_f32_digits(buf + static_cast<size_t>(k) * D * 6,
                                  df_conf_ + static_cast<size_t>(reqs[k]) * D, D, h_.stream);
    }
  }
}

// Inkling 2's recurrent head: the mask rows' base logits are corrected one
// proposal after another. A step's state comes from the previous proposal
// and from terms fixed for the block (its hidden rows and the feature of
// the last committed position), and its latent biases the whole vocabulary
// through the folded head. The corrected top-K meets across the ranks once
// per step, as MiniMax's does, so every rank takes the same predecessor.
void DFlash2Drafter::inkling2_select(int slots, const int* reqs, bool capture) {
  if (reqs == nullptr) throw std::invalid_argument("inkling2 draft: the select needs its slots' requests");
  const int H = h_.hidden, QR = cfg_.query_rows(), D = cfg_.drafts();
  const int offset = cfg_.proposal_row_offset();
  const int K = cfg_.selector_top_k, rank = cfg_.selector_rank;
  const int64_t V = h_.vocab_count;
  const bool sampled = capture && df_specs_ != nullptr;
  const DFlash2Inkling2Weights& ink = w_.ink;
  for (int k = 0; k < slots; ++k)
    h_.load_step_feature(reqs[k], df_pos_ + static_cast<size_t>(k) * QR, df_frnn_ + static_cast<size_t>(k) * H);
  ink2_draft_markov_context(df_h_, QR, offset, df_frnn_, ink.rnn_w, ink.rnn_bias, df_ctx_, slots, D, H, rank,
                            h_.stream);
  // The head stops once no later proposal can be verified: the pass's floor
  // (the first slot's cell, written by the engine before the pass) against
  // the slots' mean survival. A stopped step launches and returns at once.
  ink2_draft_stop_reset(df_stop_, df_surv_, slots, h_.stream);
  // An eager draft (a slot's first block, a host re-draft) is verified
  // whole, so it reads the cell past the requests', zero in serving.
  const float* floor = df_floor_h_ + (capture ? reqs[0] : h_.max_requests);
  const bool gated = slots <= 16 && mma_gemv_shape_ok(ink.fold_w, df_latent_, static_cast<size_t>(rank), slots, rank);
  for (int step = 0; step < D; ++step) {
    ink2_draft_markov_step(df_ctx_, D, step, ink.rnn_w, H, ink.markov_w1, step == 0 ? df_tokens_ : df_markov_prev_,
                           step == 0 ? QR : 1, df_state_, df_latent_, df_raw_, df_stop_, slots, rank, h_.stream);
    // The latent through the folded head: one read of the folded matrix
    // for every slot, then the released add and cap in place.
    if (gated)
      launch_mma_gemv_bf16_f32_gated(df_latent_, static_cast<size_t>(rank), ink.fold_w, df_markov_logits_, slots,
                                     static_cast<int>(V), rank, static_cast<size_t>(V), df_stop_, h_.stream);
    else
      h_.gemm->matmul(df_latent_, ink.fold_w, df_markov_logits_, slots, static_cast<int>(V), rank, DType::BF16,
                      GemmOut::F32, static_cast<size_t>(rank), h_.gemm_ws, h_.gemm_ws_bytes, h_.stream);
    ink2_draft_markov_logits(df_logits_ + static_cast<size_t>(offset + step) * V, static_cast<int64_t>(QR) * V, V,
                             ink.fold_b, cfg_.logit_softcap, df_markov_logits_, df_stop_, slots, h_.stream);
    dflash2_topk_f32(df_markov_logits_, df_markov_ids_, df_markov_scores_, V, slots, K, h_.stream, df_topk_ws_,
                     df_topk_ws_bytes_, df_stop_);
    gather_candidates(slots, df_markov_ids_, df_markov_scores_, capture);
    for (int k = 0; k < slots; ++k) {
      const size_t ro = static_cast<size_t>(k) * QR;
      const size_t po = sampled ? static_cast<size_t>(reqs[k]) * df_props_stride_ + step : 0;
      dflash2_sample_candidates(
          df_markov_ids_ + k * K, df_markov_scores_ + k * K, K, step, df_tok_ + k * D + step, df_markov_prev_ + k,
          df_ids_ + (ro + step + offset) * K, h_.stream, sampled ? df_pos_ + ro + step + offset : nullptr,
          sampled ? df_specs_ + reqs[k] : nullptr, sampled ? df_props_ + po : nullptr,
          sampled && df_props_h_ != nullptr ? df_props_h_ + po : nullptr, 1 - offset);
      // The draft has no confidence head: a proposal's own mass among the
      // step's candidates is its acceptance estimate.
      ink2_draft_confidence(df_markov_scores_ + k * K, df_markov_ids_ + k * K, df_tok_ + k * D + step, K,
                            conf_fit_, df_conf_ + static_cast<size_t>(reqs[k]) * D + step, df_stop_, df_surv_ + k,
                            sampled ? df_specs_ + reqs[k] : nullptr, h_.stream);
    }
    if (step + 1 < D) ink2_draft_stop(df_surv_, slots, floor, df_stop_, h_.stream);
  }
}

// ---- the eager (re)drafts ---------------------------------------------------------

bool DFlash2Drafter::draft(int req, int64_t bonus, std::vector<int32_t>* drafts) {
  if (!on_) throw std::logic_error("dflash2_draft: no drafter loaded");
  const int QR = cfg_.query_rows(), D = cfg_.drafts();
  const int64_t pos = h_.session_position(req);
  if (pos < 0 || pos + D + 1 > h_.max_context) return false;
  // The block writes K/V at [pos, pos + QR): grow the table now (the next
  // verify's rows live in the same span). Pool exhausted -> plain step.
  if (!h_.ensure_request_blocks(req, pos + D + 1, h_.stream)) return false;

  // Row inputs: [bonus, mask x D] at positions pos..pos+QR-1.
  for (int j = 0; j < QR; ++j) {
    df_io64_h_[j] = pos + j;
    df_io64_h_[QR + j] = j == 0 ? bonus : cfg_.mask_token_id;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(df_pos_, df_io64_h_, QR * 8, cudaMemcpyHostToDevice, h_.stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(df_tokens_, df_io64_h_ + QR, QR * 8, cudaMemcpyHostToDevice, h_.stream));
  embed_block(QR, false);
  h_.gemm_rows(QR, true);
  const int reqs[1] = {req};
  block_layers(1, reqs, /*capture=*/false);
  block_select(1, reqs, /*capture=*/false);
  DGPP_CUDA_OK(cudaMemcpyAsync(df_tok_h_, df_tok_, D * 4, cudaMemcpyDeviceToHost, h_.stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));
  drafts->assign(df_tok_h_, df_tok_h_ + D);
  return true;
}

// The batched redraft: the S slots' [bonus, mask x D] blocks stacked into
// one R = S*QR forward. Every row-wise op (embed, norms, GEMMs, the 2-tap
// convs — whose kernel is block-boundary aware via r % block_rows — RoPE
// with the stacked positions) runs over all R rows at once, so the draft
// weights are read once, not S times; the KV appends, the sliding-window
// attention, the head, top-K and selector walk stay per-slot at row
// offsets (the same calls as the scalar path, bitwise identical). A slot
// that fails admission (context bound / pool exhausted) gets empty drafts,
// the scalar failure rule.
void DFlash2Drafter::draft_batch(const std::vector<int>& reqs, const std::vector<int64_t>& bonuses,
                                 std::vector<std::vector<int32_t>>* drafts) {
  if (!on_) throw std::logic_error("dflash2_draft_batch: no drafter loaded");
  if (reqs.empty()) throw std::invalid_argument("dflash2_draft_batch: no requests");
  if (reqs.size() != bonuses.size() || drafts == nullptr)
    throw std::invalid_argument("dflash2_draft_batch: reqs/bonuses/drafts shape");
  const int S = static_cast<int>(reqs.size());
  if (S > df_batch_)
    throw std::invalid_argument("dflash2_draft_batch: batch exceeds the stacked scratch");
  const int QR = cfg_.query_rows(), D = cfg_.drafts();
  drafts->assign(static_cast<size_t>(S), {});
  // Admission first (no shared state touched): positions and block growth
  // per slot, compacting out the failures.
  std::vector<int> idx, creqs;
  idx.reserve(static_cast<size_t>(S));
  std::vector<int64_t> poss(static_cast<size_t>(S), -1);
  for (int s = 0; s < S; ++s) {
    const int req = reqs[static_cast<size_t>(s)];
    const int64_t pos = h_.session_position(req);
    if (pos < 0 || pos + D + 1 > h_.max_context) continue;
    if (!h_.ensure_request_blocks(req, pos + D + 1, h_.stream)) continue;
    poss[static_cast<size_t>(s)] = pos;
    idx.push_back(s);
    creqs.push_back(req);
  }
  const int NS = static_cast<int>(idx.size());
  if (NS == 0) return;
  const int R = NS * QR;
  // Row inputs: each stacked block [bonus, mask x D] at its slot's positions.
  for (int k = 0; k < NS; ++k) {
    const int s = idx[static_cast<size_t>(k)];
    const int64_t pos = poss[static_cast<size_t>(s)];
    for (int j = 0; j < QR; ++j) {
      df_io64_h_[static_cast<size_t>(k) * QR + j] = pos + j;
      df_io64_h_[static_cast<size_t>(df_batch_) * QR + static_cast<size_t>(k) * QR + j] =
          j == 0 ? bonuses[static_cast<size_t>(s)] : cfg_.mask_token_id;
    }
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(df_pos_, df_io64_h_, static_cast<size_t>(R) * 8, cudaMemcpyHostToDevice,
                               h_.stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(df_tokens_, df_io64_h_ + static_cast<size_t>(df_batch_) * QR,
                               static_cast<size_t>(R) * 8, cudaMemcpyHostToDevice, h_.stream));
  embed_block(R, false);
  h_.gemm_rows(R, true);
  block_layers(NS, creqs.data(), /*capture=*/false);
  block_select(NS, creqs.data(), /*capture=*/false);
  DGPP_CUDA_OK(cudaMemcpyAsync(df_tok_h_, df_tok_, static_cast<size_t>(NS) * D * 4,
                               cudaMemcpyDeviceToHost, h_.stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(h_.stream));
  for (int k = 0; k < NS; ++k)
    (*drafts)[static_cast<size_t>(idx[static_cast<size_t>(k)])].assign(
        df_tok_h_ + static_cast<size_t>(k) * D, df_tok_h_ + static_cast<size_t>(k + 1) * D);
}

// ---- the recorded block proposal ----------------------------------------------------

void DFlash2Drafter::capture_block_draft(int req, const PickVerdict* verdict, const DFlash2CaptureCtx& cap) {
  if (!on_) throw std::logic_error("session_graph_capture_block_draft: no drafter loaded");
  if (req < 0 || req >= h_.max_requests)
    throw std::invalid_argument("session_graph_capture_block_draft: request");
  if (verdict == nullptr) throw std::invalid_argument("session_graph_capture_block_draft: null verdict");
  if (!cap.graph_device_positions || !cap.graph_device_tokens)
    throw std::logic_error("session_graph_capture_block_draft: the step must be captured with device positions and tokens");
  const int QR = cfg_.query_rows(), D = cfg_.drafts();
  if ((cap.graph_feed_rows > 0 ? cap.graph_feed_rows : cap.decode_rows) != D + 1)
    throw std::logic_error("session_graph_capture_block_draft: the token feed is [next, drafts] (T = query rows)");
  // The block's rows off the verdict: the anchor is the verify's next
  // token at the position the recorded commit advanced to; mask rows
  // follow (positions past the context -1: no state write).
  dflash2_stage_block(verdict, h_.session_pos + req, cfg_.mask_token_id, QR, h_.max_context, df_pos_,
                      df_tokens_, h_.stream);
  embed_block(QR, true);
  h_.gemm_rows(QR, true);
  const int reqs[1] = {req};
  block_layers(1, reqs, /*capture=*/true);
  block_select(1, reqs, /*capture=*/true);
  // The next replay's feed and the host's copy of the drafts.
  dflash2_block_feed(verdict, df_tok_, D, cap.step_tokens, h_.stream);
  dflash2_publish_drafts(df_tok_, df_mirror_h_ + static_cast<size_t>(req) * D, D, h_.stream);
  const int K = cfg_.selector_top_k;
  dflash2_publish_words(df_ids_ + cfg_.proposal_row_offset() * K,
                         df_cands_h_ + static_cast<size_t>(req) * D * K, D * K, h_.stream);
}

void DFlash2Drafter::capture_block_draft_batch(const PickVerdict* verdicts, int requests,
                                               const DFlash2CaptureCtx& cap) {
  if (!on_) throw std::logic_error("session_graph_capture_block_draft_batch: no drafter loaded");
  if (verdicts == nullptr)
    throw std::invalid_argument("session_graph_capture_block_draft_batch: null verdicts");
  if (requests < 1 || requests > h_.max_requests || requests > df_batch_)
    throw std::invalid_argument("session_graph_capture_block_draft_batch: requests exceed the slots or the stacked scratch");
  if (cap.graph_batch_requests != requests || !cap.graph_device_positions || !cap.graph_device_tokens)
    throw std::logic_error("session_graph_capture_block_draft_batch: requires the device-driven fixed batch of these slots");
  if (cap.graph_batch_map_source != nullptr)
    throw std::logic_error("session_graph_capture_block_draft_batch: the block draft takes slot q as request q (no compaction)");
  const int QR = cfg_.query_rows(), D = cfg_.drafts();
  // The persistent feed is the whole block per slot ([next, drafts] at
  // query rows); a reduced-row verify (engine.dflash_batch_rows) reads it
  // compacted and the block draft still writes the whole of it.
  const int feed_rows = cap.graph_feed_rows > 0 ? cap.graph_feed_rows : cap.graph_rows_per_request;
  if (feed_rows != D + 1 || cap.graph_rows_per_request > D + 1)
    throw std::logic_error("session_graph_capture_block_draft_batch: the feed is [next, drafts] per slot (T = query rows)");
  const int R = requests * QR;
  dflash2_stage_block_batched(verdicts, h_.session_pos, cfg_.mask_token_id, QR, requests, h_.max_context,
                              df_pos_, df_tokens_, h_.stream);
  embed_block(R, true);
  h_.gemm_rows(R, true);
  std::vector<int> reqs(static_cast<size_t>(requests));
  for (int q = 0; q < requests; ++q) reqs[static_cast<size_t>(q)] = q;
  block_layers(requests, reqs.data(), /*capture=*/true);
  block_select(requests, reqs.data(), /*capture=*/true);
  // The fixed batch's feeds sit behind the decode rows at QR rows per slot
  // (the step capture's step_tokens_).
  int64_t* feeds = h_.decode_tokens + static_cast<size_t>(h_.max_decode_rows);
  dflash2_block_feed_batched(verdicts, df_tok_, D, requests, D + 1, feeds, h_.stream);
  dflash2_publish_drafts_batched(df_tok_, df_mirror_h_, D, requests, h_.stream);
  const int K = cfg_.selector_top_k;
  for (int q = 0; q < requests; ++q)  // slot q == request q: its mask rows' lists
    dflash2_publish_words(df_ids_ + (static_cast<size_t>(q) * QR + cfg_.proposal_row_offset()) * K,
                          df_cands_h_ + static_cast<size_t>(q) * D * K, D * K, h_.stream);
}

}  // namespace dgpp
