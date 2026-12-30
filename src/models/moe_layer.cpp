#include "models/moe_layer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/log.hpp"
#include "kernels/act_quant.hpp"
#include "kernels/gemm.hpp"
#include "kernels/glm_expert_prefetch.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/moe_route_tables.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_nvfp4.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_moe_fused.hpp"
#include "kernels/hadamard32.hpp"
#include "kernels/moe_a8w4.hpp"
#include "kernels/moe_w4a4.hpp"
#include "kernels/packq_gemm.hpp"
#include "kernels/scale_gemm.hpp"
#include "models/glm/step_timing.hpp"

namespace dgpp {

namespace {
// The routed tables' per-matrix view (the per-projection form reads each
// projection from its own table; the uniform forms from the one bound).
MoeExpertView routed_view(const MoeWeights& w, size_t i) {
  if (w.exl3()) return MoeExpertView::of(w.experts_exl3[i]);
  if (w.fp4_of(static_cast<int>(i % 3))) return MoeExpertView::of(w.experts_fp4[i]);
  if (w.packq()) return MoeExpertView::of(w.experts_packed[i]);
  return MoeExpertView::of(w.experts[i]);
}
// The same view for the decode tables. A matrix the loader re-encoded onto
// a 32 x 32 grid (engine.prefill_fp8_experts) also keeps the 128 x 128 grid
// it came from, with the same values, and the decode GEMV reads that one:
// a sixteenth of the cells, bitwise the same dots. The prefill table keeps
// the 32 x 32 grid, which is what the block-scaled tensor-core kernel takes.
MoeExpertView routed_view_decode(const MoeWeights& w, size_t i) {
  MoeExpertView v = routed_view(w, i);
  if (w.experts != nullptr && !w.exl3() && !w.packq() && !w.fp4_of(static_cast<int>(i % 3)) &&
      w.experts[i].scales_compact != nullptr) {
    v.scales = w.experts[i].scales_compact;
    v.scale_shift_rows = 7;
    v.scale_shift_cols = 7;
  }
  return v;
}
// The routed inter slice: expert 0's gate rows in whichever table holds it
// — under EXL3 the widest expert's (the slices alternate by parity:
// exl3_expert_block_split), the buffers' width.
int routed_inter_of(const MoeWeights& w, int E, int* exl3_bits = nullptr) {
  if (w.exl3()) {
    int64_t widest = 0;
    // Integer mixed layers use the block-dispatch kernel. Fractional
    // layers have a uniform gate/up width and a separately bound down.
    int bits = w.experts_exl3[0].bits;
    for (int e = 0; e < E; ++e) {
      const auto* m = w.experts_exl3 + static_cast<size_t>(e) * 3;
      widest = std::max(widest, m[0].rows);
      if (exl3_bits && (m[0].bits != bits || (!exl3_fractional(bits) && m[2].bits != bits))) bits = 0;
    }
    if (exl3_bits) *exl3_bits = bits;
    return static_cast<int>(widest);
  }
  if (w.packq()) return static_cast<int>(w.experts_packed[0].rows);
  if (w.fp4_of(0)) return static_cast<int>(w.experts_fp4[0].rows);
  return static_cast<int>(w.experts[0].rows);
}
// The fp4 scale group of the layer's NVFP4 / MXFP4 matrices (kFp4Group
// when there are none).
int fp4_group_of(const MoeWeights& w) {
  for (int i = 0; i < 3; ++i)
    if (w.fp4_of(i)) return w.experts_fp4[static_cast<size_t>(i)].scale_group;
  return kFp4Group;
}
}  // namespace

namespace {
bool g_prefill_bf16_partials = false;
bool g_prefill_fold_scales = false;
bool g_expert_tile_list = true;
bool g_expert_gemm_pair = false;
}  // namespace

void MoeLayer::set_prefill_options(bool bf16_partials, bool fold_scales, bool tile_list, bool pair) {
  g_prefill_bf16_partials = bf16_partials;
  g_prefill_fold_scales = fold_scales;
  g_expert_tile_list = tile_list;
  g_expert_gemm_pair = pair;
}
bool MoeLayer::prefill_bf16_partials() { return g_prefill_bf16_partials; }
bool MoeLayer::prefill_fold_scales() { return g_prefill_fold_scales; }

// Ling uses short gate/up tiles and a separate shared expert. Reserve
// the list behind the untouched segments, just as for EXL3 rotations.
static bool ling_tiles(const MoeConfig& c) {
  return c.hidden == 4096 && c.inter == 320 && c.n_experts == 512 && c.top_k == 8 &&
         c.route_groups == 8 && !c.n_shared_experts && !c.exl3_experts;
}
static constexpr int kLingTileRows = 32;
static size_t segment_storage(const MoeConfig& cfg, size_t routed_rows) {
  const int rows = cfg.exl3_experts ? kExl3MoeGroupRows : ling_tiles(cfg) ? kLingTileRows : 0;
  const size_t tiles = rows ? moe_tile_list_capacity(cfg.n_experts, static_cast<int>(routed_rows), rows) : 0;
  return (cfg.n_experts + 1 + tiles) * sizeof(MoeSegment);
}

size_t MoeLayer::scratch_bytes(const MoeConfig& cfg, int max_tokens,
                                  int decode_slots, int graph_table_slots,
                                  size_t* pinned_bytes) {
  const size_t M = static_cast<size_t>(std::max(max_tokens, 0));
  const size_t H = static_cast<size_t>(cfg.hidden);
  const size_t I = static_cast<size_t>(cfg.inter);
  const size_t K = static_cast<size_t>(cfg.top_k);
  const size_t E = static_cast<size_t>(cfg.n_experts);
  const size_t rows_total = M * (K + 1);
  const size_t tk_max = M * K;
  const size_t segs_max = E + 1;
  size_t dev = 0, pin = 0;
  dev += M * K * 4 * 2;              // d_ids_, d_weights_
  dev += M * E * 4 * 2;              // d_biased_, d_scores_
  dev += rows_total * 4;             // d_rows_
  dev += tk_max * 4 * 2;             // d_row_w_, d_slot_row_
  dev += segment_storage(cfg, tk_max);
  dev += segs_max * 3 * sizeof(MoeExpertView);
  dev += static_cast<size_t>(moe_tile_list_capacity(static_cast<int>(segs_max), static_cast<int>(tk_max),
                                                    kPackqGemmWideRows)) * sizeof(MoeTile) + 4;
  pin += tk_max * 4 * 2;             // h_ids_pinned_, h_weights_pinned_
  pin += M * E * 4;                  // h_biased_pinned_
  pin += rows_total * 4;             // h_seg_rows_
  pin += tk_max * 4;                 // h_slot_row_
  pin += segs_max * sizeof(MoeSegment);
  pin += static_cast<size_t>(kViewRing) * segs_max * 3 * sizeof(MoeExpertView);
  if (std::getenv("DGPP_MOE_CHAIN_DUMP")) dev += rows_total * H * 2;  // d_debug_gather_
  dev += rows_total * I * 2 * 3;     // d_gate_, d_up_, d_act_
  dev += rows_total * H * 4;         // d_down_
  if (cfg.routed_int8_activations) {
    const size_t rows_h = std::max(rows_total, static_cast<size_t>(std::max(decode_slots, 0)));
    const size_t rows_a = std::max(rows_total, static_cast<size_t>(std::max(decode_slots, 0)) * (K + 1));
    dev += rows_h * H + rows_h * (H / 128) * 4;  // d_hidden_q_, d_hidden_qs_
    dev += rows_a * I + rows_a * (I / 128) * 4;  // d_act_q_, d_act_qs_
  }
  if (cfg.exl3_experts) {
    // d_xh_g_, d_xh_u_ [rows_x, H] and d_xh_d_ [rows_x, I] fp16: the
    // decode slots' rows and the grouped chain's gathered rows share them.
    const size_t rows_x = std::max(rows_total, static_cast<size_t>(std::max(decode_slots, 0)) * (K + 1));
    dev += rows_x * H * 2 * 2 + rows_x * I * 2;
  }
  if (decode_slots > 0) {
    const size_t rows = static_cast<size_t>(decode_slots) * (K + 1);
    dev += rows * I * 2 + rows * H * 4 + rows * 4;
    dev += static_cast<size_t>(decode_slots) * H * 2;  // d_hidden_rot_
    dev += static_cast<size_t>(decode_slots) * sizeof(int);
    if (cfg.shared_mma_aside) dev += static_cast<size_t>(decode_slots) * I * 2 * 3;
    dev += sizeof(MoeExpertView) * (E + 1) * 3;
    if (graph_table_slots > 0) {
      const size_t table = sizeof(MoeExpertView) * (E + 1) * 3 * static_cast<size_t>(graph_table_slots);
      pin += table;
      dev += table;
    }
  }
  if (pinned_bytes) *pinned_bytes = pin;
  return dev;
}

MoeLayer::MoeLayer(const MoeWeights& weights, const MoeConfig& cfg, int max_tokens,
                   int decode_slots, int graph_table_slots, std::span<float> down_storage)
    : w_(weights), cfg_(cfg), max_tokens_(max_tokens),
      decode_slots_(decode_slots), graph_table_slots_(graph_table_slots) {
  MoeConfig::validate_config(cfg_);
  if (max_tokens_ <= 0)
    throw std::invalid_argument("MoeLayer: max_tokens must be positive");
  if (decode_slots_ < 0)
    throw std::invalid_argument("MoeLayer: decode_slots must be >= 0");
  if (graph_table_slots_ < 0)
    throw std::invalid_argument(
        "MoeLayer: graph_table_slots must be >= 0");
  const bool bias_required = cfg_.router_mode == MoeRouterMode::SigmoidBias;
  if (!w_.router_gate || (bias_required && !w_.router_bias) ||
      (!w_.experts && !w_.experts_fp4 && !w_.experts_packed && !w_.experts_exl3) ||
      (has_shared() && !w_.shared[0].payload && !w_.shared_fp4[0].payload &&
       !w_.shared_packed[0].packed && !w_.shared_exl3[0].tiles))
    throw std::invalid_argument("MoeLayer: null weight pointer");
  if (w_.shared_nvfp4() && !w_.nvfp4())
    throw std::invalid_argument(
        "MoeLayer: an NVFP4 shared expert needs NVFP4 routed experts (one table)");
  if (w_.shared_packq() && !w_.packq())
    throw std::invalid_argument(
        "MoeLayer: a packed shared expert needs packed routed experts (one table)");
  if (w_.packq() && has_shared() && !w_.shared_packq())
    throw std::invalid_argument(
        "MoeLayer: packed routed experts need a packed shared expert (the slot kernels' table)");
  if (w_.shared_exl3_set() && !w_.exl3())
    throw std::invalid_argument("MoeLayer: an EXL3 shared expert needs EXL3 routed experts (one table)");
  if (w_.exl3() && has_shared() && !w_.shared_exl3_set())
    throw std::invalid_argument("MoeLayer: EXL3 routed experts need an EXL3 shared expert (the slot kernels' table)");
  {
    const int forms = (w_.experts != nullptr) + (w_.experts_fp4 != nullptr) + (w_.experts_packed != nullptr) +
                      (w_.experts_exl3 != nullptr);
    // One format, or the per-projection form (docs/flint_plan.md D2): the
    // fp8 and NVFP4 tables both bound with a mask naming a true mix.
    const bool mixed_ok = forms == 2 && w_.mixed() && w_.routed_fp4_mask != 0 && w_.routed_fp4_mask < 7;
    if (forms != 1 && !mixed_ok)
      throw std::invalid_argument(
          "MoeLayer: routed experts must be bound in exactly one format (or the fp8 and NVFP4 "
          "tables with a per-projection mask)");
  }

  const int M = max_tokens_;
  const size_t H = static_cast<size_t>(cfg_.hidden);
  const size_t I = static_cast<size_t>(cfg_.inter);
  const size_t rows_total = static_cast<size_t>(M) * (cfg_.top_k + 1);
  if (!down_storage.empty() &&
      (down_storage.size() < rows_total * H || reinterpret_cast<uintptr_t>(down_storage.data()) % 16))
    throw std::invalid_argument("MoeLayer: invalid down projection storage");
  // Plain device memory, not managed: nothing on the host
  // ever dereferences these (the traces and the diagnostic path leave via
  // cudaMemcpyAsync), and on the GB10 managed pages are the slow
  // translation path for every kernel that touches them — the decode
  // slot chain touches them ~700 times per token.
  DGPP_CUDA_OK(cudaMalloc(&d_ids_, static_cast<size_t>(M) * cfg_.top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_weights_, static_cast<size_t>(M) * cfg_.top_k * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_biased_,
                                  static_cast<size_t>(M) * cfg_.n_experts * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_scores_,
                                  static_cast<size_t>(M) * cfg_.n_experts * 4));
  // The grouped prefill path's rows: every routed (token, slot) plus the
  // tokens once more for the shared expert.
  const size_t tk_max = static_cast<size_t>(M) * cfg_.top_k;
  const size_t segs_max = static_cast<size_t>(cfg_.n_experts) + 1;
  DGPP_CUDA_OK(cudaMalloc(&d_rows_, rows_total * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_row_w_, tk_max * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_slot_row_, tk_max * 4));
  DGPP_CUDA_OK(cudaMalloc(&d_segs_, segment_storage(cfg_, tk_max)));
  DGPP_CUDA_OK(cudaMalloc(&d_views_prefill_, segs_max * 3 * sizeof(MoeExpertView)));
  tiles_cap_ = moe_tile_list_capacity(static_cast<int>(segs_max), static_cast<int>(tk_max), kPackqGemmWideRows);
  DGPP_CUDA_OK(cudaMalloc(&d_tiles_, static_cast<size_t>(tiles_cap_) * sizeof(MoeTile)));
  DGPP_CUDA_OK(cudaMalloc(&d_tile_count_, sizeof(int32_t)));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_pinned_), tk_max * 4,
                             cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_weights_pinned_),
                             tk_max * 4, cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_biased_pinned_),
                             static_cast<size_t>(M) * cfg_.n_experts * 4,
                             cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_seg_rows_),
                             rows_total * 4, cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_slot_row_), tk_max * 4,
                             cudaHostAllocDefault));
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_segs_),
                             segs_max * sizeof(MoeSegment), cudaHostAllocDefault));
  // The expert-view upload ring (see the member's comment).
  view_table_entries_ = segs_max * 3;
  DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_view_ring_),
                             static_cast<size_t>(kViewRing) * view_table_entries_ *
                                 sizeof(MoeExpertView),
                             cudaHostAllocDefault));
  for (int i = 0; i < kViewRing; ++i)
    DGPP_CUDA_OK(cudaEventCreateWithFlags(&view_ring_event_[i],
                                          cudaEventDisableTiming));
  if (std::getenv("DGPP_MOE_CHAIN_DUMP"))
    DGPP_CUDA_OK(cudaMalloc(&d_debug_gather_, rows_total * H * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_gate_, rows_total * I * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_up_, rows_total * I * 2));
  DGPP_CUDA_OK(cudaMalloc(&d_act_, rows_total * I * 2));
  if (down_storage.empty()) {
    DGPP_CUDA_OK(cudaMalloc(&d_down_, rows_total * H * sizeof(float)));
    owns_down_ = true;
  } else {
    d_down_ = down_storage.data();
  }
  if (cfg_.routed_int8_activations) {
    if (H % 128 != 0 || I % 128 != 0)
      throw std::invalid_argument("MoeLayer: the int8 activation codes need hidden and inter multiples of 128");
    const size_t rows_h = std::max(rows_total, static_cast<size_t>(std::max(decode_slots_, 0)));
    const size_t rows_a = std::max(rows_total, static_cast<size_t>(std::max(decode_slots_, 0)) * (cfg_.top_k + 1));
    DGPP_CUDA_OK(cudaMalloc(&d_hidden_q_, rows_h * H));
    DGPP_CUDA_OK(cudaMalloc(&d_hidden_qs_, rows_h * (H / 128) * sizeof(float)));
    DGPP_CUDA_OK(cudaMalloc(&d_act_q_, rows_a * I));
    DGPP_CUDA_OK(cudaMalloc(&d_act_qs_, rows_a * (I / 128) * sizeof(float)));
  }
  if (cfg_.exl3_experts) {
    if (H % kExl3Block != 0 || I % kExl3Block != 0)
      throw std::invalid_argument("MoeLayer: the EXL3 experts need hidden and inter multiples of 128");
    const size_t rows_x =
        std::max(rows_total, static_cast<size_t>(std::max(decode_slots_, 0)) * (cfg_.top_k + 1));
    DGPP_CUDA_OK(cudaMalloc(&d_xh_g_, rows_x * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_xh_u_, rows_x * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_xh_d_, rows_x * I * 2));
  }
  h_counts_.assign(cfg_.n_experts, 0);

  // Decode-slot scratch: tokens*(top_k+1) rows — routed slots plus the
  // shared expert's, per token. Sized by the decode-row bound, not
  // max_tokens: a short-prompt model still decodes full slots.
  if (decode_slots_ > 0) {
    const size_t rows =
        static_cast<size_t>(decode_slots_) * (cfg_.top_k + 1);
    DGPP_CUDA_OK(cudaMalloc(&d_slot_act_, rows * I * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_hidden_rot_, static_cast<size_t>(decode_slots_) * H * 2));
    DGPP_CUDA_OK(cudaMalloc(&d_slot_down_, rows * H * sizeof(float)));
    DGPP_CUDA_OK(cudaMalloc(&d_slot_order_, rows * sizeof(int32_t)));
    DGPP_CUDA_OK(cudaMalloc(&d_slot_runs_, (rows + moe_run_groups_max(static_cast<int>(rows))) * sizeof(int32_t)));
    DGPP_CUDA_OK(cudaMalloc(&d_tile_counter_, 2 * sizeof(int)));
    DGPP_CUDA_OK(cudaMemset(d_tile_counter_, 0, 2 * sizeof(int)));
    if (cfg_.shared_mma_aside) {
      const size_t sh = static_cast<size_t>(decode_slots_) * I * 2;
      DGPP_CUDA_OK(cudaMalloc(&d_sh_gate_, sh));
      DGPP_CUDA_OK(cudaMalloc(&d_sh_up_, sh));
      DGPP_CUDA_OK(cudaMalloc(&d_sh_act_, sh));
      for (cudaStream_t& st : sh_side_) DGPP_CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_up_done_, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming));
    }
    if (cfg_.shared_run_lane && cfg_.n_shared_experts > 0) {
      DGPP_CUDA_OK(cudaStreamCreateWithFlags(&sh_lane_, cudaStreamNonBlocking));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_lane_fork_, cudaEventDisableTiming));
      DGPP_CUDA_OK(cudaEventCreateWithFlags(&sh_lane_join_, cudaEventDisableTiming));
      int dev = 0, sms = 0;
      DGPP_CUDA_OK(cudaGetDevice(&dev));
      DGPP_CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
      sh_lane_blocks_ = sms;  // one block an SM (the kernels' comment)
    }
    // The fused router selection's tickets: one per decode row, zero at
    // rest (the last block of each launch resets its own).
    DGPP_CUDA_OK(cudaMalloc(&d_router_counters_,
                            static_cast<size_t>(decode_slots_) * sizeof(int)));
    DGPP_CUDA_OK(cudaMemset(d_router_counters_, 0,
                            static_cast<size_t>(decode_slots_) * sizeof(int)));
    // One table of every expert's three views (plus the NVFP4 shared
    // expert's three, entry n_experts — the (E+1)-entry table, sized so
    // whatever the shared format), re-uploaded per eager enqueue_decode
    // from the upload ring (see h_view_ring_'s comment).
    DGPP_CUDA_OK(cudaMalloc(
        &d_expert_views_,
        sizeof(MoeExpertView) * static_cast<size_t>(cfg_.n_experts + 1) * 3));
    // Per-slot capture sources: each recorded upload node bakes its
    // slot's address, whose contents freeze at capture time (resident
    // bindings). The eager path never touches these.
    if (graph_table_slots_ > 0) {
      const size_t table_bytes =
          sizeof(MoeExpertView) * static_cast<size_t>(cfg_.n_experts + 1) * 3 *
          static_cast<size_t>(graph_table_slots_);
      DGPP_CUDA_OK(cudaHostAlloc(
          reinterpret_cast<void**>(&h_expert_views_graph_), table_bytes,
          cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaMalloc(&d_expert_views_graph_, table_bytes));
      graph_table_ready_.assign(static_cast<size_t>(graph_table_slots_),
                                false);
    }
  }
}

MoeLayer::~MoeLayer() {
  cudaFree(d_ids_);
  cudaFree(d_slot_row_);
  cudaFree(d_segs_);
  cudaFree(d_views_prefill_);
  cudaFree(d_tiles_);
  cudaFree(d_tile_count_);
  if (h_ids_pinned_) cudaFreeHost(h_ids_pinned_);
  if (h_weights_pinned_) cudaFreeHost(h_weights_pinned_);
  if (h_biased_pinned_) cudaFreeHost(h_biased_pinned_);
  if (h_seg_rows_) cudaFreeHost(h_seg_rows_);
  if (h_slot_row_) cudaFreeHost(h_slot_row_);
  if (h_segs_) cudaFreeHost(h_segs_);
  if (h_view_ring_) cudaFreeHost(h_view_ring_);
  for (int i = 0; i < kViewRing; ++i)
    if (view_ring_event_[i]) cudaEventDestroy(view_ring_event_[i]);
  cudaFree(d_weights_);
  cudaFree(d_biased_);
  cudaFree(d_scores_);
  cudaFree(d_rows_);
  cudaFree(d_row_w_);
  cudaFree(d_debug_gather_);
  cudaFree(d_gate_);
  cudaFree(d_up_);
  cudaFree(d_act_);
  cudaFree(d_q_codes_);
  cudaFree(d_q_scales_);
  cudaFree(d_q_gs_);
  cudaFree(d_hidden_qdq_);
  cudaFree(d_a8_hidden_codes_);
  cudaFree(d_a8_hidden_scales_);
  cudaFree(d_a8_act_codes_);
  cudaFree(d_a8_act_scales_);
  cudaFree(d_a8_tiles_);
  cudaFree(d_a8_tile_count_);
  cudaFree(d_act_row_w_);
  cudaFree(d_unit_w_);
  if (owns_down_) cudaFree(d_down_);
  cudaFree(d_slot_act_);
  cudaFree(d_xh_g_);
  cudaFree(d_xh_u_);
  cudaFree(d_xh_d_);
  cudaFree(d_hidden_rot_);
  cudaFree(d_hidden_q_);
  cudaFree(d_hidden_qs_);
  cudaFree(d_act_q_);
  cudaFree(d_act_qs_);
  cudaFree(d_slot_down_);
  cudaFree(d_slot_order_);
  cudaFree(d_slot_runs_);
  cudaFree(d_tile_counter_);
  cudaFree(d_sh_gate_);
  cudaFree(d_sh_up_);
  cudaFree(d_sh_act_);
  if (sh_fork_) cudaEventDestroy(sh_fork_);
  if (sh_up_done_) cudaEventDestroy(sh_up_done_);
  if (sh_join_) cudaEventDestroy(sh_join_);
  if (sh_lane_fork_) cudaEventDestroy(sh_lane_fork_);
  if (sh_lane_join_) cudaEventDestroy(sh_lane_join_);
  if (sh_lane_) cudaStreamDestroy(sh_lane_);
  for (cudaStream_t st : sh_side_)
    if (st) {
      cudaStreamSynchronize(st);
      cudaStreamDestroy(st);
    }
  cudaFree(d_router_counters_);
  cudaFree(d_expert_views_);
  cudaFree(d_expert_views_graph_);
  cudaFreeHost(h_expert_views_graph_);
}

void MoeLayer::set_tiled_mxfp4(bool enable, cudaStream_t stream, std::span<uint8_t> scale_cache) {
  if (enable == tiled_mxfp4_) return;
  // Both readers must understand the new order, including one-row
  // decode, the decoder prefix of a mixed walk and FP32 prefill outputs.
  // d_hidden_rot_ is unused by MXFP4. Borrow it for the route plan.
  // DSpark uses the decode path for every routed row, including rows
  // that seed its draft history. Only the target runs native A8W4 prefill.
  const bool draft = cfg_.top_k == kFlashDraftRoutes && cfg_.n_experts == kFlashDraftCount &&
                     max_tokens_ == decode_slots_;
  const bool target = cfg_.top_k == kFlashExpertRoutes && cfg_.n_experts == kFlashExpertCount &&
                      act_qdq_ && act_native_mma_ && mma_takes_grid();
  if (enable && (cfg_.hidden != 5120 || !(draft || target) ||
                 !w_.experts_fp4 || w_.exl3() || fp4_group_of(w_) != kMxfp4Group ||
                 routed_inter_of(w_, cfg_.n_experts) != 576 || !has_shared() || !shared_lane_takes(true, 2) ||
                 decode_slots_ > kFlashExpertRows || !d_hidden_rot_ ||
                 static_cast<size_t>(decode_slots_) * cfg_.hidden * sizeof(uint16_t) < kFlashExpertPlanBytes ||
                 !d_expert_views_graph_ || !graph_table_slots_ ||
                 !std::all_of(graph_table_ready_.begin(), graph_table_ready_.end(), [](bool x) { return x; })))
    return;
  const size_t stride = (cfg_.n_experts + 1) * 3;
  const bool cache = enable && target && scale_cache.size() >= graph_table_slots_ * kFlashScaleBytesPerLayer;
  for (int i = 0; i < graph_table_slots_; ++i) {
    const auto* views = d_expert_views_graph_ + i * stride;
    launch_mxfp4_retile(views, cfg_.n_experts, !enable, stream);
    if (cache)
      launch_mxfp4_pack_scales(views, cfg_.n_experts, scale_cache.data() + i * kFlashScaleBytesPerLayer, stream);
  }
  tiled_scales_ = cache ? scale_cache.data() : nullptr;
  tiled_mxfp4_ = enable;
}

void MoeLayer::prepare_graph_table(int table_slot, cudaStream_t stream) {
  if (table_slot < 0 || table_slot >= graph_table_slots_ ||
      h_expert_views_graph_ == nullptr)
    throw std::invalid_argument(
        "MoeLayer: graph table slot out of range (construct with "
        "graph_table_slots)");
  const size_t E3 = static_cast<size_t>(cfg_.n_experts) * 3;
  const size_t stride = E3 + 3;  // the (E+1)-entry table
  const size_t off = static_cast<size_t>(table_slot) * stride;
  MoeExpertView* src = h_expert_views_graph_ + off;
  for (size_t i = 0; i < E3; ++i)
    src[i] = routed_view_decode(w_, i);
  // The shared triple is entry E of the table in the view-table forms
  // (NVFP4, packed-int and EXL3): the same branches as upload_expert_views,
  // the eager table — the decode graph read a stale shared view on an
  // EXL3 layer before this branch existed (2026-10-23: right first token,
  // then degrading output on the real pack; eager decode was right).
  size_t n = E3;
  if (w_.shared_exl3_set()) {
    for (int m = 0; m < 3; ++m) src[E3 + static_cast<size_t>(m)] = MoeExpertView::of(w_.shared_exl3[m]);
    n += 3;
  } else if (w_.shared_nvfp4()) {
    for (int m = 0; m < 3; ++m) src[E3 + static_cast<size_t>(m)] = MoeExpertView::of(w_.shared_fp4[m]);
    n += 3;
  } else if (w_.shared_packq()) {
    for (int m = 0; m < 3; ++m) src[E3 + static_cast<size_t>(m)] = MoeExpertView::of(w_.shared_packed[m]);
    n += 3;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(d_expert_views_graph_ + off, src,
                               sizeof(MoeExpertView) * n,
                               cudaMemcpyHostToDevice, stream));
  graph_table_ready_[static_cast<size_t>(table_slot)] = true;
}


// Every expert triple must share the routed geometry (the loader's
// contract: one slice width per rank); the shared triple has its own inter
// but the same hidden. Checked once per enqueue — the views can rebind.
void MoeLayer::route(const uint16_t* hidden, int tokens, cudaStream_t stream, int* counters, int token_row) {
  launch_moe_router(hidden, w_.router_gate, w_.router_bias, d_ids_, d_weights_, d_scores_, d_biased_, cfg_,
                    tokens, stream, counters, /*allow_tiled=*/true,
                    /*native_prefill=*/!counters && act_qdq_ && act_native_mma_);
  if (image_mask_)
    launch_moe_image_routes(image_mask_ + token_row, image_bias_, d_scores_, d_biased_, d_ids_, d_weights_, cfg_,
                            tokens, stream);
  if (hash_tid2eid_ != nullptr)
    launch_moe_hash_routes(hash_tokens_ + token_row, hash_tid2eid_, d_scores_, d_ids_, d_weights_, cfg_, hash_vocab_, tokens,
                           stream);
}

void MoeLayer::copy_route_trace(MoeTraceStaging* trace, int tokens, cudaStream_t stream, int output_row) {
  if (!trace) return;
  if (!trace->ids || !trace->weights)
    throw std::invalid_argument("MoeLayer: incomplete trace staging");
  const size_t tk = static_cast<size_t>(tokens) * cfg_.top_k;
  const size_t offset = static_cast<size_t>(output_row) * cfg_.top_k;
  DGPP_CUDA_OK(cudaMemcpyAsync(trace->ids + offset, d_ids_, tk * sizeof(int32_t),
                              cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(trace->weights + offset, d_weights_, tk * sizeof(float),
                              cudaMemcpyDeviceToHost, stream));
  if (trace->biased)
    DGPP_CUDA_OK(cudaMemcpyAsync(trace->biased + static_cast<size_t>(output_row) * cfg_.n_experts, d_biased_,
        static_cast<size_t>(tokens) * cfg_.n_experts * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
}

void MoeLayer::check_expert_geometry() const {
  const int H = cfg_.hidden, E = cfg_.n_experts;
  if (w_.routed_input_transform != kMoeInputPlain && w_.routed_input_transform != kMoeInputHadamard32 &&
      w_.routed_input_transform != kMoeInputHadamard32Int8)
    throw std::runtime_error("MoeLayer: unknown routed input transform");
  if (w_.routed_hadamard32() && (H % 32 != 0))
    throw std::runtime_error("MoeLayer: the H32 input rotation needs hidden a multiple of 32");
  const bool a8 = w_.routed_activation_int8();
  if (a8 && (!w_.packq() || !cfg_.routed_int8_activations || d_hidden_q_ == nullptr))
    throw std::runtime_error("MoeLayer: int8 activation codes need packed experts and a layer built with routed_int8_activations");
  if (w_.exl3()) {
    if (!cfg_.exl3_experts || d_xh_g_ == nullptr)
      throw std::runtime_error("MoeLayer: EXL3 experts need a layer built with exl3_experts");
    if (w_.experts || w_.experts_fp4 || w_.experts_packed)
      throw std::runtime_error("MoeLayer: EXL3 experts bound beside another routed table");
    // Each expert's slice is its own (the TP slices alternate by parity,
    // exl3_expert_block_split): gate rows == up rows == down cols, whole
    // 128-blocks within cfg.inter (the widest). The 5-bit shared form
    // permits mixed routed widths, with a separate width for down.
    const Exl3Matrix& g0 = w_.experts_exl3[0];
    const bool mixed = has_shared() && w_.shared_exl3[0].bits == 5;
    const bool tied = !has_shared() && g0.suh == w_.experts_exl3[1].suh;
    const auto valid_bits = [&](int bits) { return mixed ? bits >= 2 && bits <= 5 : bits == g0.bits; };
    const auto valid_down = [&](int bits) {
      if (!has_shared() && g0.bits == 35)
        return bits == w_.experts_exl3[2].bits && (bits == 3 || bits == 35);
      return valid_bits(bits);
    };
    if (H % kExl3Block != 0) throw std::runtime_error("MoeLayer: the EXL3 hidden size must be a multiple of 128");
    for (int e = 0; e < E; ++e) {
      const Exl3Matrix* m = w_.experts_exl3 + static_cast<size_t>(e) * 3;
      if ((tied && m[0].suh != m[1].suh) || m[0].rows <= 0 || m[0].rows % kExl3Block != 0 || m[0].rows > cfg_.inter || m[0].cols != H ||
          m[1].cols != H || m[1].rows != m[0].rows || m[2].rows != H || m[2].cols != m[0].rows || !m[0].tiles ||
          !m[1].tiles || !m[2].tiles || !m[0].suh || !m[1].suh || !m[2].suh || !m[0].svh || !m[1].svh ||
          !m[2].svh || m[0].bits != m[1].bits || !valid_bits(m[0].bits) || !valid_down(m[2].bits))
        throw std::runtime_error("MoeLayer: inconsistent EXL3 routed expert matrices (expert " +
                                 std::to_string(e) + ")");
    }
    if (has_shared()) {
      if (!w_.shared_exl3_set())
        throw std::runtime_error("MoeLayer: an EXL3 routed table needs an EXL3 shared expert");
      const Exl3Matrix* sh = w_.shared_exl3;
      if (sh[0].cols != H || sh[1].cols != H || sh[0].rows != sh[1].rows || sh[2].rows != H ||
          sh[2].cols != sh[0].rows || sh[0].rows % kExl3Block != 0 || sh[0].rows > cfg_.inter ||
          sh[0].bits != sh[1].bits || sh[2].bits != sh[0].bits)
        throw std::runtime_error("MoeLayer: inconsistent EXL3 shared expert matrices");
    }
    return;
  }
  if (w_.packq()) {
    const PackedMatrix& g0 = w_.experts_packed[0];
    if (w_.routed_hadamard32() && g0.rows % 32 != 0)
      throw std::runtime_error("MoeLayer: the H32 input rotation needs the routed inter slice a multiple of 32");
    if (a8 && (g0.rows % 128 != 0 || H % 128 != 0))
      throw std::runtime_error("MoeLayer: the int8 activation codes need hidden and the routed inter slice multiples of 128");
    if (!a8 && g0.bits != 4 && g0.bits != 8)
      throw std::runtime_error("MoeLayer: the packed routed width must be 4 or 8");
    for (int e = 0; e < E; ++e) {
      const PackedMatrix* m = w_.experts_packed + static_cast<size_t>(e) * 3;
      if (m[0].cols != H || m[1].cols != H || m[0].rows != g0.rows ||
          m[1].rows != g0.rows || m[2].rows != H || m[2].cols != g0.rows ||
          !m[0].packed || !m[1].packed || !m[2].packed || !m[0].scales || !m[1].scales ||
          !m[2].scales)
        throw std::runtime_error(
            "MoeLayer: inconsistent packed routed expert matrices (expert " +
            std::to_string(e) + ")");
      if (a8) {
        // The Mixed346 layer: an expert is a converted triple (format 3,
        // gate and up at one width of 3 / 4 / 6, down at its own) or the
        // baseline int4 g64 triple — the slot kernels' two paths.
        const int f = m[0].scale_fmt;
        if ((f != kPackedScaleBf16G128Mixed346 && f != kPackedScaleBf16G64) || m[1].scale_fmt != f ||
            m[2].scale_fmt != f || !packed_bits_allowed(f, m[0].bits) || !packed_bits_allowed(f, m[2].bits) ||
            m[0].bits != m[1].bits || (f == kPackedScaleBf16G64 && m[0].bits != 4) ||
            (f == kPackedScaleBf16G64 && m[2].bits != 4))
          throw std::runtime_error("MoeLayer: a Mixed346 layer's expert " + std::to_string(e) +
                                   " is neither a converted triple nor the baseline int4 one");
      } else if (m[0].bits != g0.bits || m[1].bits != g0.bits || m[2].bits != g0.bits ||
                 m[0].scale_fmt != g0.scale_fmt || m[1].scale_fmt != g0.scale_fmt ||
                 m[2].scale_fmt != g0.scale_fmt) {
        throw std::runtime_error(
            "MoeLayer: inconsistent packed routed expert matrices (expert " +
            std::to_string(e) + ")");
      }
    }
    if (!packed_scale_fmt_known(g0.scale_fmt))
      throw std::runtime_error("MoeLayer: unknown packed routed scale format");
    if (!a8 && packed_codebook(g0.scale_fmt) && g0.bits != 4)
      throw std::runtime_error("MoeLayer: the NF4I8 codebook routed experts are 4-bit");
    if (!a8 && packed_mixed346(g0.scale_fmt))
      throw std::runtime_error("MoeLayer: Mixed346 triples need the int8 activation transform");
    if (has_shared()) {
      const PackedMatrix* sh = w_.shared_packed;
      if (sh[0].rows != sh[1].rows || sh[2].cols != sh[0].rows || sh[2].rows != H ||
          sh[0].cols != H || sh[1].cols != H || !sh[0].packed || !sh[1].packed ||
          !sh[2].packed || !sh[0].scales || !sh[1].scales || !sh[2].scales)
        throw std::runtime_error("MoeLayer: inconsistent packed shared matrices");
      if (sh[0].bits != 8 || sh[1].bits != 8 || sh[2].bits != 8)
        throw std::runtime_error("MoeLayer: the packed shared expert is int8 (the slot kernels' width)");
      if (sh[0].scale_fmt != kPackedScaleBf16G64 || sh[1].scale_fmt != kPackedScaleBf16G64 ||
          sh[2].scale_fmt != kPackedScaleBf16G64)
        throw std::runtime_error("MoeLayer: the packed shared expert carries bf16 scales per 64");
      // The slot kernels run the shared slot at the routed K.
      if (sh[2].cols != g0.rows)
        throw std::runtime_error(
            "MoeLayer: the packed shared expert's inter must equal the routed experts' (the "
            "slot kernels' K)");
    }
    return;
  }
  // The fp8 / NVFP4 tables, per projection (the uniform layers are the
  // all-fp8 and all-fp4 masks of the same walk).
  const bool any_fp4 = w_.experts_fp4 != nullptr;
  const int fp4_group = fp4_group_of(w_);
  if (any_fp4 && fp4_group != kFp4Group && fp4_group != kMxfp4Group)
    throw std::runtime_error("MoeLayer: the fp4 scale group must be 16 (NVFP4) or 32 (MXFP4)");
  // NVFP4 matrices carry a global; MXFP4 ones (2026-09-13, DeepSeek-V4.1)
  // carry none — one group across the table.
  const bool needs_global = any_fp4 && fp4_group == kFp4Group;
  const int64_t I_r = routed_inter_of(w_, E);
  auto grid_ok = [](int b) { return b >= 16 && (b & (b - 1)) == 0 && b <= 128; };
  for (int e = 0; e < E; ++e) {
    for (int i = 0; i < 3; ++i) {
      const int64_t want_rows = i == 2 ? H : I_r, want_cols = i == 2 ? I_r : H;
      const size_t at = static_cast<size_t>(e) * 3 + static_cast<size_t>(i);
      if (w_.fp4_of(i)) {
        const Fp4Matrix& m = w_.experts_fp4[at];
        if (!m.payload || !m.scales || m.rows != want_rows || m.cols != want_cols || m.scale_group != fp4_group ||
            (needs_global && !m.global_scale))
          throw std::runtime_error("MoeLayer: inconsistent fp4 routed expert matrices (expert " +
                                   std::to_string(e) + ")");
      } else {
        const QuantMatrix& m = w_.experts[at];
        if (!m.payload || !m.scales || m.rows != want_rows || m.cols != want_cols)
          throw std::runtime_error("MoeLayer: inconsistent routed expert matrices (expert " +
                                   std::to_string(e) + ")");
        // One scale grid per matrix index across the experts (the sliced
        // axis re-blocked at a power of two >= 16: gate/up rows, down
        // columns; the other axis stays the checkpoint's 128).
        const QuantMatrix& gi = w_.experts[static_cast<size_t>(i)];
        if (m.scale_block_rows != gi.scale_block_rows || m.scale_block_cols != gi.scale_block_cols ||
            !grid_ok(m.scale_block_rows) || !grid_ok(m.scale_block_cols))
          throw std::runtime_error("MoeLayer: inconsistent or unsupported expert scale grid (expert " +
                                   std::to_string(e) + ")");
      }
    }
  }
  if (has_shared() && w_.shared_nvfp4()) {
    const Fp4Matrix* sh = w_.shared_fp4;
    if (sh[0].rows != sh[1].rows || sh[2].cols != sh[0].rows || sh[2].rows != H ||
        sh[0].cols != H || sh[1].cols != H ||
        sh[0].scale_group != fp4_group || sh[1].scale_group != fp4_group ||
        sh[2].scale_group != fp4_group ||
        (needs_global && (!sh[0].global_scale || !sh[1].global_scale || !sh[2].global_scale)))
      throw std::runtime_error("MoeLayer: inconsistent NVFP4 shared matrices");
    // The slot kernels run the shared slot at the routed K (D3): the
    // shared down's K is the shared inter, which must be the routed's.
    if (sh[2].cols != I_r)
      throw std::runtime_error(
          "MoeLayer: the NVFP4 shared expert's inter must equal the routed experts' (the "
          "slot kernels' K)");
  } else if (has_shared() &&
             (w_.shared[0].rows != w_.shared[1].rows ||
              w_.shared[2].cols != w_.shared[0].rows || w_.shared[2].rows != H ||
              w_.shared[0].cols != H || w_.shared[1].cols != H)) {
    throw std::runtime_error("MoeLayer: inconsistent shared matrices");
  }
}

void MoeLayer::enqueue(const uint16_t* hidden, uint16_t* out, int tokens,
                          cudaStream_t stream, MoeExpertKernel kernel) {
  enqueue_host(hidden, out, nullptr, tokens, stream, kernel);
}

void MoeLayer::enqueue_f32(const uint16_t* hidden, float* out, int tokens,
                              cudaStream_t stream, MoeExpertKernel kernel) {
  enqueue_host(hidden, nullptr, out, tokens, stream, kernel);
}

void MoeLayer::enqueue_host(const uint16_t* hidden, uint16_t* out_bf16,
                               float* out_f32, int tokens, cudaStream_t stream,
                               MoeExpertKernel kernel) {
  step_timing::Scope tick(step_timing::kMoe);
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
  if (!hidden || (!out_bf16 && !out_f32))
    throw std::invalid_argument("MoeLayer: null pointer");
  const int E = cfg_.n_experts, K = cfg_.top_k;
  const bool shared = has_shared();
  check_expert_geometry();

  // 1. Router + one sync: the ids/weights round-trip is the diagnostic
  //    mode's cost; the production path keeps segmentation device-side.
  route(hidden, tokens, stream);
  const size_t tk = static_cast<size_t>(tokens) * K;
  DGPP_CUDA_OK(cudaMemcpyAsync(h_ids_pinned_, d_ids_, tk * 4,
                               cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(h_weights_pinned_, d_weights_, tk * 4,
                               cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(h_biased_pinned_, d_biased_,
                               static_cast<size_t>(tokens) * E * 4,
                               cudaMemcpyDeviceToHost, stream));
  {
    step_timing::Scope sync_tick(step_timing::kMoeSync);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  }
  h_ids_.assign(h_ids_pinned_, h_ids_pinned_ + tk);
  h_weights_.assign(h_weights_pinned_, h_weights_pinned_ + tk);
  h_biased_.assign(h_biased_pinned_,
                   h_biased_pinned_ + static_cast<size_t>(tokens) * E);

  // 2. Segment by expert (ascending expert id — the accumulation order)
  //    straight into the pinned staging: the routed rows in segment order,
  //    then every token once more for the shared expert; per (token, slot)
  //    its gathered row; the segment table; the expert views (the shared
  //    triple last). one upload of each per layer.
  std::fill(h_counts_.begin(), h_counts_.end(), 0);
  for (size_t i = 0; i < tk; ++i) ++h_counts_[h_ids_[i]];
  std::vector<int> seg_begin(E, 0);
  for (int e = 1; e < E; ++e) seg_begin[e] = seg_begin[e - 1] + h_counts_[e - 1];
  std::vector<int> fill(seg_begin.begin(), seg_begin.end());
  for (int t = 0; t < tokens; ++t)
    for (int i = 0; i < K; ++i) {
      const int e = h_ids_[static_cast<size_t>(t) * K + i];
      h_seg_rows_[fill[e]] = t;
      h_slot_row_[static_cast<size_t>(t) * K + i] = fill[e];
      ++fill[e];
    }
  // The shared segment (when the chain has one): every token once more,
  // after the routed rows; shared_row0 = -1 tells the accumulation to end
  // the chain after the routed slots.
  const int shared_row0 = shared ? static_cast<int>(tk) : -1;
  if (shared)
    for (int t = 0; t < tokens; ++t) h_seg_rows_[tk + t] = t;
  int n_segs = 0, max_rows = 1;
  for (int e = 0; e < E; ++e) {
    if (h_counts_[e] == 0) continue;
    h_segs_[n_segs++] = MoeSegment{seg_begin[e], h_counts_[e], e};
    max_rows = std::max(max_rows, h_counts_[e]);
  }
  if (shared) h_segs_[n_segs] = MoeSegment{shared_row0, tokens, E};
  const size_t rows_total = tk + (shared ? static_cast<size_t>(tokens) : 0);
  DGPP_CUDA_OK(cudaMemcpyAsync(d_rows_, h_seg_rows_, rows_total * 4,
                               cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(d_slot_row_, h_slot_row_, tk * 4,
                               cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaMemcpyAsync(d_segs_, h_segs_,
                               static_cast<size_t>(n_segs + (shared ? 1 : 0)) *
                                   sizeof(MoeSegment),
                               cudaMemcpyHostToDevice, stream));
  upload_expert_views(d_views_prefill_, /*with_shared=*/shared, stream);
  const int tile_cap = tile_list_for(kernel, n_segs, static_cast<int>(tk), stream);

  // 3. The grouped chain: gather every row once; gate and up over the
  //    routed segments in one launch each and the shared segment in one
  //    more (its inter may differ); swiglu over every row; the down
  //    projection in the selected chain's FP32 or BF16 format.
  //    The inter dims come from the matrix views (the rank's slices).
  grouped_expert_chain(kernel, hidden, d_segs_, n_segs, max_rows,
                       shared ? d_segs_ + n_segs : nullptr, tokens, rows_total,
                       stream, tile_cap ? d_tiles_ : nullptr, d_tile_count_, tile_cap);

  // 4. The ordered accumulation: per token its K slots in ascending expert
  //    id, then the shared row (weight 1), the fmaf chain from zero, one
  //    rounding onto the wire buffer — or the chain unrounded, for a
  //    caller that continues it.
  accumulate_grouped(out_bf16, out_f32, shared_row0, tokens, stream);
}

void MoeLayer::accumulate_grouped(uint16_t* out_bf16, float* out_f32, int shared_row0,
                                     int tokens, cudaStream_t stream, const int64_t* positions) {
  const int H = cfg_.hidden, K = cfg_.top_k;
  if (down_bf16_) {
    const auto* down = reinterpret_cast<const uint16_t*>(d_down_);
    if (out_bf16)
      launch_moe_accum_ordered_bf16down(out_bf16, down, H, d_slot_row_, d_ids_, accum_weights(), tokens,
                                        K, H, stream, shared_row0, positions);
    else
      launch_moe_accum_ordered_f32_bf16down(out_f32, down, H, d_slot_row_, d_ids_, accum_weights(),
                                            tokens, K, H, stream, shared_row0, positions);
  } else if (out_bf16)
    launch_moe_accum_ordered(out_bf16, d_down_, H, d_slot_row_, d_ids_,
                             accum_weights(), shared_row0, tokens, K,
                             static_cast<int>(H), stream, positions);
  else
    launch_moe_accum_ordered_f32(out_f32, d_down_, H, d_slot_row_, d_ids_,
                                 accum_weights(), shared_row0, tokens, K,
                                 static_cast<int>(H), stream, positions);
}

void MoeLayer::upload_expert_views(MoeExpertView* d_dst, bool with_shared,
                                      cudaStream_t stream) {
  // The eager decode table reads the decode view, the prefill table the
  // plain one (routed_view_decode).
  const bool decode_table = d_dst == d_expert_views_;
  const int E = cfg_.n_experts;
  const int slot = view_ring_next_;
  view_ring_next_ = (view_ring_next_ + 1) % kViewRing;
  // The entry's previous upload must have executed before the fill
  // overwrites its source; the host is only ever made to wait here when
  // it is kViewRing uploads ahead of the stream.
  if (view_ring_armed_[slot])
    DGPP_CUDA_OK(cudaEventSynchronize(view_ring_event_[slot]));
  MoeExpertView* h = h_view_ring_ + static_cast<size_t>(slot) * view_table_entries_;
  for (size_t i = 0; i < static_cast<size_t>(E) * 3; ++i)
    h[i] = decode_table ? routed_view_decode(w_, i) : routed_view(w_, i);
  size_t n = static_cast<size_t>(E) * 3;
  if (with_shared) {
    for (int w = 0; w < 3; ++w)
      h[n + static_cast<size_t>(w)] = w_.shared_exl3_set()  ? MoeExpertView::of(w_.shared_exl3[w])
                                      : w_.shared_nvfp4()   ? MoeExpertView::of(w_.shared_fp4[w])
                                      : w_.shared_packq()   ? MoeExpertView::of(w_.shared_packed[w])
                                                            : MoeExpertView::of(w_.shared[w]);
    n += 3;
  }
  DGPP_CUDA_OK(cudaMemcpyAsync(d_dst, h, n * sizeof(MoeExpertView),
                               cudaMemcpyHostToDevice, stream));
  DGPP_CUDA_OK(cudaEventRecord(view_ring_event_[slot], stream));
  view_ring_armed_[slot] = true;
}

bool MoeLayer::packq_tile_list() const {
  // engine.expert_tile_list (default on; off keeps the max_rows grid).
  // Every wide form (variants 1-5) takes the tile list; the narrow kernel (0) keeps the max_rows grid.
  // The int4 rows and the Mixed346 form (whose views carry each expert's
  // width; the table's first expert may be any of them).
  return g_expert_tile_list && w_.packq() &&
         (w_.experts_packed[0].bits == 4 || w_.experts_packed[0].scale_fmt == kPackedScaleBf16G128Mixed346) &&
         (packq_gemm_variant_default() != 0 || g_prefill_fold_scales);
}

// Builds the routed segments' tile list on the stream when the chain's
// tensor-core launches take it and returns its capacity (0: not built).
int MoeLayer::tile_list_for(MoeExpertKernel kernel, int n_segs, int routed_rows,
                               cudaStream_t stream) {
  if (kernel != MoeExpertKernel::kMma || !packq_tile_list() || n_segs <= 0) return 0;
  const int cap = moe_tile_list_capacity(n_segs, routed_rows, kPackqGemmWideRows);
  if (cap > tiles_cap_) throw std::logic_error("MoeLayer: the tile list outgrew its buffer");
  launch_moe_tile_list(d_segs_, n_segs, kPackqGemmWideRows, d_tiles_, d_tile_count_, stream);
  return cap;
}

// At 8K tokens the mixed TP2 pack averages 128 routed rows per expert.
// A wide tile saves a second weight pass over full segments. Shorter
// chunks benefit from the smaller tile. Storage covers the 64-row case.
static int exl3_group_rows(const MoeConfig& cfg, const MoeWeights& w, int tokens) {
  if (tokens >= 8192 && cfg.hidden == 5120 && cfg.inter == 1152 && cfg.n_experts == 384 &&
      cfg.top_k == 6 && w.shared_exl3_set() && w.shared_exl3[0].bits == 5)
    return kExl3MoeWideGroupRows;
  return kExl3MoeGroupRows;
}

// Both the shared and routed-only EXL3 paths allocate room after the
// original E+1 entries. Preserve the slot map and split only the routed
// segments, so one hot expert cannot size every other expert's grid.
// No host readback is needed when every piece spans at most one tile.
MoeLayer::RoutedGrid MoeLayer::routed_grid(int tokens, int tile_cap, cudaStream_t stream) {
  const int E = cfg_.n_experts;
  if (w_.exl3() && g_expert_tile_list) {
    const int routes = tokens * cfg_.top_k;
    const int rows = exl3_group_rows(cfg_, w_, tokens);
    const int cap = std::min(routes, moe_tile_list_capacity(E, routes, rows));
    if (cap > 0 && cap <= 65535) {
      auto* pieces = d_segs_ + E + 1;
      tile_moe_segments(d_segs_, E, rows, pieces, cap, stream);
      return {pieces, cap, std::min(tokens, rows)};
    }
  }
  // The packed kernel has its own tile list and ignores the row bound.
  const int bound = std::max(tokens, 1);
  return {d_segs_, E, tile_cap ? bound : routed_seg_max_rows(d_segs_, E, bound, stream)};
}

int MoeLayer::routed_seg_max_rows(const MoeSegment* d_segs, int n_segs,
                                     int fallback, cudaStream_t stream) {
  static const bool enabled = [] {
    const char* e = std::getenv("DGPP_MOE_SEG_MAX");
    return e == nullptr || e[0] != '0';  // default on; =0 keeps tokens-wide
  }();
  if (!enabled || d_segs == nullptr || n_segs <= 0) return fallback;
  // h_segs_ is pinned staging sized to n_experts + 1 (the host path uploads
  // from it; here it is download scratch — the uses never interleave).
  DGPP_CUDA_OK(cudaMemcpyAsync(h_segs_, d_segs,
                               static_cast<size_t>(n_segs) * sizeof(MoeSegment),
                               cudaMemcpyDeviceToHost, stream));
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  int longest = 1;
  for (int e = 0; e < n_segs; ++e) longest = std::max(longest, h_segs_[e].rows);
  return longest;
}

void MoeLayer::enqueue_prefill(const uint16_t* hidden, uint16_t* out,
                                  int tokens, MoeTraceStaging* trace,
                                  cudaStream_t stream, int decode_prefix, const int64_t* positions) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens) || decode_prefix > decode_slots_)
    throw std::invalid_argument("MoeLayer: mixed decoder prefix exceeds row capacity");
  if (decode_prefix == tokens && decode_prefix) {
    if (tokens > max_tokens_) throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
    enqueue_decode(hidden, out, decode_prefix, nullptr, stream, -1, positions);
    // Prefill staging permits omitted biased scores. Update the prefix
    // after native routing without changing the decode staging contract.
    copy_route_trace(trace, decode_prefix, stream);
    return;
  }
  if (tokens <= 0) return;
  if (!has_shared())
    throw std::logic_error(
        "MoeLayer: the prefill path without the shared expert is not wired "
        "(the Qwen engine milestone)");
  if (tokens > max_tokens_)
    throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
  if (!hidden || !out)
    throw std::invalid_argument("MoeLayer: null pointer");
  const int K = cfg_.top_k, readers = tokens - decode_prefix;
  check_expert_geometry();
  const size_t offset = static_cast<size_t>(decode_prefix) * cfg_.hidden;
  const auto* reader_hidden = hidden + offset;
  const size_t tk = static_cast<size_t>(readers) * K;

  {
    step_timing::Scope tick(step_timing::kMoe);
    route(reader_hidden, readers, stream, nullptr, decode_prefix);
    copy_route_trace(trace, readers, stream, decode_prefix);
    // Fused codes, when supplied, start at the original decoder prefix.
    // Rebuild for the shifted reader input instead of reading those codes.
    if (decode_prefix) hidden_codes_ready_ = false;
    prefill_chain(reader_hidden, readers, stream);
    accumulate_grouped(out + offset, nullptr, static_cast<int>(tk), readers, stream);
  }
  if (decode_prefix) {
    enqueue_decode(hidden, out, decode_prefix, nullptr, stream, -1, positions);
    copy_route_trace(trace, decode_prefix, stream);
  }
}

MoeLayer::SharedPrefillRow MoeLayer::research_shared_prefill_last_row(int tokens) const {
  if (tokens <= 0 || tokens > max_tokens_ || !has_shared() || !w_.shared_packq() || down_bf16_)
    throw std::logic_error("research shared capture requires packed GLM unmixed prefill");
  const int width = static_cast<int>(w_.shared_packed[0].rows);
  const int stride = std::max(routed_inter_of(w_, cfg_.n_experts), width);
  const size_t row = static_cast<size_t>(tokens) * (cfg_.top_k + 1) - 1;
  return {d_act_ + row * stride, d_down_ + row * cfg_.hidden, width};
}

MoeLayer::SharedProjectionInput MoeLayer::shared_projection_input(int tokens,
                                                                        bool decode) const {
  if (tokens <= 0 || tokens > max_tokens_ || !has_shared() || !w_.shared_packq())
    throw std::logic_error("runtime adapters require packed GLM shared-expert inputs");
  const int width = static_cast<int>(w_.shared_packed[0].rows);
  const int routed = routed_inter_of(w_, cfg_.n_experts);
  if (decode) {
    if (width > routed) throw std::logic_error("shared projection exceeds decode slot stride");
    return {d_slot_act_ + static_cast<size_t>(cfg_.top_k) * routed, (cfg_.top_k + 1) * routed,
            width};
  }
  const int stride = std::max(routed, width);
  return {d_act_ + static_cast<size_t>(tokens) * cfg_.top_k * stride, stride, width};
}

void MoeLayer::route_prefill_rows(const uint16_t* hidden, int r0, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  if (r0 < 0 || r0 + rows > max_tokens_) throw std::invalid_argument("MoeLayer: router rows exceed max_tokens");
  const size_t E = static_cast<size_t>(cfg_.n_experts), K = static_cast<size_t>(cfg_.top_k), R = static_cast<size_t>(r0);
  launch_moe_router(hidden + R * cfg_.hidden, w_.router_gate, w_.router_bias, d_ids_ + R * K, d_weights_ + R * K,
                    d_scores_ + R * E, d_biased_ + R * E, cfg_, rows, stream, nullptr,
                    /*allow_tiled=*/true, /*native_prefill=*/act_qdq_ && act_native_mma_);
  if (image_mask_)
    launch_moe_image_routes(image_mask_ + R, image_bias_, d_scores_ + R * E, d_biased_ + R * E,
                            d_ids_ + R * K, d_weights_ + R * K, cfg_, rows, stream);
  if (hash_tid2eid_ != nullptr)
    launch_moe_hash_routes(hash_tokens_ + R, hash_tid2eid_, d_scores_ + R * E, d_ids_ + R * K, d_weights_ + R * K, cfg_,
                           hash_vocab_, rows, stream);
}

void MoeLayer::enqueue_prefill_phased(const uint16_t* hidden, int tokens, cudaStream_t stream,
                                       int decode_prefix, uint16_t* out, const int64_t* positions) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens) ||
      decode_prefix > decode_slots_ || (decode_prefix && !out))
    throw std::invalid_argument("MoeLayer: phased mixed decoder prefix");
  if (decode_prefix) {
    if (tokens > max_tokens_) throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
    if (decode_prefix < tokens) {
      step_timing::Scope tick(step_timing::kMoe);
      if (!hidden) throw std::invalid_argument("MoeLayer: null pointer");
      if (!has_shared()) throw std::logic_error("MoeLayer: the phased prefill takes a shared expert");
      check_expert_geometry();
      hidden_codes_ready_ = false;
      prefill_chain(hidden + static_cast<size_t>(decode_prefix) * cfg_.hidden,
                    tokens - decode_prefix, stream, decode_prefix);
    }
    // Slot down rows and grouped down rows have separate storage. Native
    // routing changes only the prefix; reader maps and weights stay valid
    // for the later per-block accumulations.
    enqueue_decode(hidden, out, decode_prefix, nullptr, stream, -1, positions);
    return;
  }
  step_timing::Scope tick(step_timing::kMoe);
  if (tokens <= 0) return;
  if (!has_shared()) throw std::logic_error("MoeLayer: the phased prefill takes a shared expert");
  if (tokens > max_tokens_) throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
  if (!hidden) throw std::invalid_argument("MoeLayer: null pointer");
  check_expert_geometry();
  prefill_chain(hidden, tokens, stream);
}

void MoeLayer::accumulate_prefill_rows(uint16_t* out, int tokens, int r0, int rows, cudaStream_t stream,
                                         int decode_prefix) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens))
    throw std::invalid_argument("MoeLayer: accumulation decoder prefix");
  if (rows <= 0) return;
  if (!out || r0 < 0 || r0 + rows > tokens) throw std::invalid_argument("MoeLayer: accumulation rows");
  const int skip = std::min(rows, std::max(0, decode_prefix - r0));
  r0 += skip;
  rows -= skip;
  if (rows <= 0) return;
  const size_t H = cfg_.hidden, K = static_cast<size_t>(cfg_.top_k), R = static_cast<size_t>(r0);
  const int shared_row0 = static_cast<int>(static_cast<size_t>(tokens - decode_prefix) * K) + r0 - decode_prefix;
  // The chain's rows: fp32, or bf16 with the shared rows behind the routed
  // ones (the activation recipe's block-scaled chain).
  if (combine_shared_down_) {
    // The shared segment is in token order. Routed indices still refer
    // to the full chain, even if the caller sends the later range first.
    const auto& w = w_.shared[2];
    launch_flash_moe_finish(d_a8_act_codes_ + size_t(shared_row0) * a8_act_stride_,
                            d_a8_act_scales_ + size_t(shared_row0) * act_fp8_block_scale_stride(576),
                            w.payload, w.scales, reinterpret_cast<const uint16_t*>(d_down_),
                            d_slot_row_ + R * K, out + R * H, rows, stream);
  } else if (down_bf16_)
    launch_moe_accum_ordered_bf16down(out + R * H, reinterpret_cast<const uint16_t*>(d_down_), H, d_slot_row_ + R * K,
                                      d_ids_ + R * K, accum_weights() + R * K, rows, static_cast<int>(K),
                                      static_cast<int>(H), stream, shared_row0);
  else
    launch_moe_accum_ordered(out + R * H, d_down_, H, d_slot_row_ + R * K, d_ids_ + R * K, accum_weights() + R * K,
                             shared_row0, rows, static_cast<int>(K), static_cast<int>(H), stream);
}

bool MoeLayer::can_pack_prefill() const {
  // The layout decision depends only on the shared model geometry and
  // activation recipe. A rank-local FP8 scale check on the shared expert
  // may require a dequantized copy, but must never change the exchange.
  return act_qdq_ && act_native_mma_ && cfg_.hidden == FlashMoeRow::hidden &&
         cfg_.top_k == FlashMoeRow::routed && cfg_.n_experts == 384 && has_shared() &&
         w_.nvfp4() && !w_.packq() && !w_.exl3() && fp4_group_of(w_) == kMxfp4Group &&
         w_.fp4_of(0) && w_.fp4_of(1) && w_.fp4_of(2) && mma_takes_grid() &&
         moe_grouped_a8w4_supported(routed_inter_of(w_, cfg_.n_experts));
}

void MoeLayer::pack_prefill_rows(const uint16_t* hidden, FlashMoeRow* packed, int first, int rows, cudaStream_t stream) {
  if (!can_pack_prefill() || !packed || !hidden) throw std::invalid_argument("MoeLayer: invalid packed prefill");
  route_prefill_rows(hidden, first, rows, stream);
  const size_t offset = static_cast<size_t>(first) * FlashMoeRow::routed;
  launch_pack_flash_moe_rows(hidden + static_cast<size_t>(first) * FlashMoeRow::hidden,
                             d_ids_ + offset, d_weights_ + offset, packed + first, rows, stream);
}

void MoeLayer::enqueue_packed_prefill(const FlashMoeRow* packed, int tokens, cudaStream_t stream) {
  step_timing::Scope tick(step_timing::kMoe);
  if (!can_pack_prefill() || !packed || tokens <= 0 || tokens > max_tokens_)
    throw std::invalid_argument("MoeLayer: invalid packed rows");
  check_expert_geometry();
  launch_unpack_flash_routes(packed, d_ids_, d_weights_, tokens, stream);
  prefill_chain(nullptr, tokens, stream, 0, packed);
}

// The chain behind the router: the segmentation, the expert views, the
// grouped kernels over every segment (the down rows left for the caller's
// accumulation).
void MoeLayer::prefill_chain(const uint16_t* hidden, int tokens, cudaStream_t stream, int route_row,
                              const FlashMoeRow* packed) {
  const int E = cfg_.n_experts, K = cfg_.top_k;
  const size_t tk = static_cast<size_t>(tokens) * K;
  // 2. Segmentation on the device: rows, slot map, segment table (every
  //    expert, empty ones included; the shared segment last).
  const size_t route_offset = static_cast<size_t>(route_row) * K;
  launch_moe_segment(d_ids_ + route_offset, tokens, K, E, d_rows_, d_slot_row_ + route_offset, d_segs_,
                     stream);
  // The expert views: the same table the host path uploads, from the
  // upload ring (the host runs ahead of the stream here — no per-layer
  // sync — so the source must not be a single table; see h_view_ring_).
  upload_expert_views(d_views_prefill_, /*with_shared=*/true, stream);

  // 3. The grouped chain over every expert's segment (an empty one's
  //    blocks exit at once) and the shared segment.
  const size_t rows_total = tk + static_cast<size_t>(tokens);
  // Packed tensor-core partials are scaled per group without rounding
  // the weights; the smallest batches retain the GEMV launchers.
  const bool mma = mma_takes_grid() && (!w_.packq() || tokens >= kPackqMmaFromRows);
  const MoeExpertKernel kernel = mma ? MoeExpertKernel::kMma : MoeExpertKernel::kGemv;
  const int tile_cap = tile_list_for(kernel, E, static_cast<int>(tk), stream);
  const auto [segments, count, max_rows] = routed_grid(tokens, tile_cap, stream);
  chain_route_offset_ = route_offset;
  grouped_expert_chain(kernel, hidden, segments, count, max_rows,
                       d_segs_ + E, tokens, rows_total, stream, tile_cap ? d_tiles_ : nullptr,
                       d_tile_count_, tile_cap, /*device_routes=*/true, packed);
  chain_route_offset_ = 0;
}

bool MoeLayer::mma_takes_grid() const {
  // The fp4 tile kernel reads NVFP4 and (2026-09-14) MXFP4 tables; a
  // per-projection mix takes the grid its fp8 matrices take.
  if (w_.nvfp4() || w_.exl3()) return true;
  if (w_.experts_packed)
    return cfg_.hidden % kPackedGroup == 0 && w_.experts_packed[0].rows % kPackedGroup == 0;
  const int H = cfg_.hidden;
  const int I_r = routed_inter_of(w_, cfg_.n_experts);
  for (int i = 0; i < 3; ++i) {
    if (w_.fp4_of(i)) continue;
    const int br = w_.experts[static_cast<size_t>(i)].scale_block_rows;
    const int bc = w_.experts[static_cast<size_t>(i)].scale_block_cols;
    if (br == 128 && bc == 128) continue;
    if (!((H % 32) == 0 && (I_r % 32) == 0 && br >= 32 && bc >= 32)) return false;
  }
  return true;
}

void MoeLayer::routed_prefill_chain(const uint16_t* hidden, int tokens, MoeTraceStaging* trace,
                                     cudaStream_t stream, MoeExpertKernel kernel, int offset,
                                     const int64_t* positions) {
  const int E = cfg_.n_experts, K = cfg_.top_k;
  const size_t tk = static_cast<size_t>(tokens) * K;
  check_expert_geometry();
  route(hidden, tokens, stream, nullptr, offset);
  copy_route_trace(trace, tokens, stream, offset);
  if (offset) hidden_codes_ready_ = false;
  launch_moe_segment(d_ids_, tokens, K, E, d_rows_, d_slot_row_, d_segs_, stream, positions);
  upload_expert_views(d_views_prefill_, /*with_shared=*/false, stream);
  const int tile_cap = tile_list_for(kernel, E, static_cast<int>(tk), stream);
  // Split only the routed rows. A long segment must not size the grid
  // for every other expert. The existing 32-row allocation also fits
  // the smaller list of 64-row tiles. Neither path reads counts on host.
  if (tokens >= 128 && g_expert_tile_list && ling_tiles(cfg_) && kernel == MoeExpertKernel::kMma &&
      w_.weight_only_fp4 && w_.nvfp4() && !w_.packq() && !w_.exl3() && !act_qdq_ &&
      fp4_group_of(w_) == kFp4Group && routed_inter_of(w_, E) == 320 && !d_debug_gather_ &&
      reinterpret_cast<uintptr_t>(hidden) % 16 == 0) {
    const int width = tokens <= 512 ? kLingTileRows : 64;
    const int cap = moe_tile_list_capacity(E, static_cast<int>(tk), width);
    if (cap <= 65535) {
      auto* pieces = d_segs_ + E + 1;
      tile_moe_segments(d_segs_, E, width, pieces, cap, stream);
      if (width == 64) {
        down_bf16_ = combine_shared_down_ = false;
        launch_ling_nvfp4_prefill(hidden, d_rows_, pieces, cap, d_views_prefill_, d_act_,
                                  d_down_, cfg_.swiglu_limit, stream);
      } else {
        grouped_expert_chain(kernel, hidden, pieces, cap, width, nullptr, tokens, tk, stream);
      }
      return;
    }
  }
  const auto [segments, count, max_rows] = routed_grid(tokens, tile_cap, stream);
  grouped_expert_chain(kernel, hidden, segments, count, max_rows, /*shared_seg=*/nullptr, tokens,
                       tk, stream, tile_cap ? d_tiles_ : nullptr, d_tile_count_, tile_cap,
                       /*device_routes=*/positions == nullptr);
}

void MoeLayer::enqueue_prefill_add_bf16(const uint16_t* hidden, uint16_t* shared, int tokens,
                                         cudaStream_t stream, const int64_t* positions) {
  if (tokens <= 0) return;
  if (tokens > max_tokens_ || !hidden || !shared || cfg_.top_k != 8)
    throw std::invalid_argument("MoeLayer: invalid routed prefill add");
  step_timing::Scope tick(step_timing::kMoe);
  routed_prefill_chain(hidden, tokens, nullptr, stream, MoeExpertKernel::kMma, 0, positions);
  launch_moe_add_routed8(shared, d_down_, down_bf16_, d_slot_row_, d_ids_, accum_weights(),
                         tokens, cfg_.hidden, stream, positions);
}

void MoeLayer::enqueue_prefill_f32(const uint16_t* hidden, float* out, int tokens,
                                      MoeTraceStaging* trace, cudaStream_t stream,
                                      MoeExpertKernel kernel, int decode_prefix, const int64_t* positions) {
  if (decode_prefix < 0 || decode_prefix > std::max(0, tokens) ||
      decode_prefix > decode_slots_)
    throw std::invalid_argument("MoeLayer: mixed decoder prefix exceeds row capacity");
  if (decode_prefix == tokens && decode_prefix) {
    if (tokens > max_tokens_) throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
    enqueue_decode_f32(hidden, out, decode_prefix, nullptr, stream, -1, true, positions);
    copy_route_trace(trace, decode_prefix, stream);
    return;
  }
  if (tokens <= 0) return;
  if (tokens > max_tokens_)
    throw std::invalid_argument("MoeLayer: tokens exceed max_tokens");
  if (!hidden || !out)
    throw std::invalid_argument("MoeLayer: null pointer");
  const int readers = tokens - decode_prefix;
  const size_t offset = static_cast<size_t>(decode_prefix) * cfg_.hidden;
  {
    step_timing::Scope tick(step_timing::kMoe);
    const auto* grouped_positions = decode_prefix ? nullptr : positions;
    routed_prefill_chain(hidden + offset, readers, trace, stream, kernel, decode_prefix,
                          grouped_positions);
    accumulate_grouped(nullptr, out + offset, /*shared_row0=*/-1, readers, stream, grouped_positions);
  }
  if (decode_prefix) {
    enqueue_decode_f32(hidden, out, decode_prefix, nullptr, stream, -1, true, positions);
    copy_route_trace(trace, decode_prefix, stream);
  }
}

void MoeLayer::ensure_act_qdq(cudaStream_t stream) {
  if (d_hidden_qdq_ != nullptr) return;
  const size_t T = static_cast<size_t>(max_tokens_), K = static_cast<size_t>(cfg_.top_k);
  DGPP_CUDA_OK(cudaMalloc(&d_hidden_qdq_, T * static_cast<size_t>(cfg_.hidden) * sizeof(uint16_t)));
  DGPP_CUDA_OK(cudaMalloc(&d_act_row_w_, T * (K + 1) * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&d_unit_w_, T * K * sizeof(float)));
  launch_fill_f32(d_unit_w_, static_cast<int>(T * K), 1.0f, stream);
}

size_t MoeLayer::act_recipe_bytes(const MoeConfig& cfg, int max_tokens) {
  const size_t T = static_cast<size_t>(max_tokens), K = static_cast<size_t>(cfg.top_k);
  const size_t H = static_cast<size_t>(cfg.hidden);
  const size_t act_stride = (static_cast<size_t>(cfg.inter) + 15) / 16 * 16;
  const size_t tiles = static_cast<size_t>(
      moe_tile_list_capacity(cfg.n_experts, static_cast<int>(T * K), kMoeA8w4TileRows));
  return T * H * sizeof(uint16_t) + T * (K + 1) * sizeof(float) + T * K * sizeof(float) +
         T * H + T * act_fp8_block_scale_stride(cfg.hidden) + T * (K + 1) * act_stride +
         T * (K + 1) * act_fp8_block_scale_stride(cfg.inter) + tiles * sizeof(MoeTile) + sizeof(int32_t);
}

void MoeLayer::ensure_a8w4(int routed_inter) {
  if (d_a8_hidden_codes_ != nullptr) return;
  const size_t T = static_cast<size_t>(max_tokens_), K = static_cast<size_t>(cfg_.top_k);
  const int H = static_cast<int>(cfg_.hidden);
  a8_act_stride_ = (static_cast<size_t>(routed_inter) + 15) / 16 * 16;
  DGPP_CUDA_OK(cudaMalloc(&d_a8_hidden_codes_, T * static_cast<size_t>(H)));
  DGPP_CUDA_OK(cudaMalloc(&d_a8_hidden_scales_, T * act_fp8_block_scale_stride(H)));
  DGPP_CUDA_OK(cudaMalloc(&d_a8_act_codes_, T * (K + 1) * a8_act_stride_));
  DGPP_CUDA_OK(cudaMalloc(&d_a8_act_scales_, T * (K + 1) * act_fp8_block_scale_stride(routed_inter)));
  a8_tiles_cap_ = moe_tile_list_capacity(cfg_.n_experts, static_cast<int>(T * K), kMoeA8w4TileRows);
  DGPP_CUDA_OK(cudaMalloc(&d_a8_tiles_, static_cast<size_t>(a8_tiles_cap_) * sizeof(MoeTile)));
  DGPP_CUDA_OK(cudaMalloc(&d_a8_tile_count_, sizeof(int32_t)));
}

bool MoeLayer::shared_a8w8_ok(int inter) {
  if (!has_shared() || w_.shared_nvfp4() || w_.shared_packq() || w_.exl3()) return false;
  if (!moe_grouped_a8w4_supported(cfg_.hidden) || !moe_grouped_a8w4_supported(inter)) return false;
  for (const QuantMatrix& m : w_.shared)
    if (m.payload == nullptr || m.scales == nullptr || m.scale_block_rows != 32 || m.scale_block_cols != 32 ||
        reinterpret_cast<uintptr_t>(m.payload) % 16 != 0)
      return false;
  if (!a8w8_checked_) {
    // Once, on the first layer that comes by: every scale of the three
    // matrices a power of two (the loader converts the checkpoint's E8M0
    // bytes; this guards a grid that was ever rescaled).
    a8w8_checked_ = true;
    a8w8_pow2_ = true;
    for (const QuantMatrix& m : w_.shared) {
      const size_t n = static_cast<size_t>((m.rows + 31) / 32) * static_cast<size_t>((m.cols + 31) / 32);
      std::vector<uint32_t> bits(n);
      DGPP_CUDA_OK(cudaMemcpy(bits.data(), m.scales, n * sizeof(float), cudaMemcpyDefault));
      for (uint32_t b : bits) {
        const uint32_t e = (b >> 23) & 0xFFu;
        if ((b >> 31) != 0 || (b & 0x7FFFFFu) != 0 || e == 0 || e == 255) a8w8_pow2_ = false;
      }
    }
    if (!a8w8_pow2_)
      DGPP_LOG_INFO("moe: the shared expert's FP8 scales are not all powers of two; it keeps the BF16-activation kernel");
  }
  return a8w8_pow2_;
}

// The routed experts' block-scaled form (engine.prefill_fp8_experts): the
// loader's UE8M0 re-encode (loaders/fp8_ue8m0.hpp) puts every triple on the
// 32 x 32 power-of-two F32 grid kernels/moe_a8w4's W8 instruction reads.
// Checked once per layer instance on the first expert's three matrices (the
// grids are small; the scan is the dsv41 shared expert's guard's twin).
bool MoeLayer::routed_a8w8_form() {
  if (routed_a8w8_checked_) return routed_a8w8_pow2_;
  routed_a8w8_checked_ = true;
  routed_a8w8_pow2_ = false;
  if (w_.experts == nullptr || w_.nvfp4() || w_.mixed() || w_.packq() || w_.exl3()) return false;
  for (int i = 0; i < 3; ++i) {
    const QuantMatrix& m = w_.experts[i];
    if (m.payload == nullptr || m.scales == nullptr || m.scales_e8m0 != nullptr ||
        m.scale_block_rows != 32 || m.scale_block_cols != 32 ||
        reinterpret_cast<uintptr_t>(m.payload) % 16 != 0)
      return false;
  }
  routed_a8w8_pow2_ = true;
  for (int i = 0; i < 3; ++i) {
    const QuantMatrix& m = w_.experts[i];
    const size_t n = static_cast<size_t>((m.rows + 31) / 32) * static_cast<size_t>((m.cols + 31) / 32);
    std::vector<uint32_t> bits(n);
    DGPP_CUDA_OK(cudaMemcpy(bits.data(), m.scales, n * sizeof(float), cudaMemcpyDefault));
    for (uint32_t b : bits) {
      const uint32_t e = (b >> 23) & 0xFFu;
      if ((b >> 31) != 0 || (b & 0x7FFFFFu) != 0 || e == 0 || e == 255) routed_a8w8_pow2_ = false;
    }
  }
  if (!routed_a8w8_pow2_)
    DGPP_LOG_INFO("moe: the routed experts' FP8 scales are not the power-of-two 32x32 grid; they keep the default chain");
  return routed_a8w8_pow2_;
}

void MoeLayer::ensure_w4a4(size_t rows, int k) {
  if (rows <= q_rows_cap_ && static_cast<size_t>(k) <= q_k_cap_) return;
  const size_t r = std::max(rows, q_rows_cap_), kk = std::max(static_cast<size_t>(k), q_k_cap_);
  cudaFree(d_q_codes_);
  cudaFree(d_q_scales_);
  cudaFree(d_q_gs_);
  DGPP_CUDA_OK(cudaMalloc(&d_q_codes_, r * kk / 2));
  DGPP_CUDA_OK(cudaMalloc(&d_q_scales_, r * nvfp4_act_scale_stride(static_cast<int>(kk))));
  DGPP_CUDA_OK(cudaMalloc(&d_q_gs_, r * sizeof(float)));
  q_rows_cap_ = r;
  q_k_cap_ = kk;
}

// The routed NVFP4 experts' prefill GEMMs on the native block-scaled FP4
// tensor cores (src/kernels/moe_w4a4.cu), activations quantized to NVFP4 per
// row. This changes activations and the prefill state consumed by decode;
// it requires explicit opt-in while issue #68's paired quality gate remains
// outstanding. DGPP_MOE_W4A4=1 takes it for
// chains of at least DGPP_MOE_W4A4_MIN_ROWS routed rows (default 256), eager
// only, with the checkpoint's static input_scale where the loader provides
// one and a dynamic per-row scale otherwise. Unset or anything else: W4A16
// everywhere. A calibrated scale never turns the path on by itself.
static bool moe_w4a4_opt_in() {
  static const bool v = [] {
    const char* e = std::getenv("DGPP_MOE_W4A4");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}
bool MoeLayer::warp_packed_nvfp4() const {
  return !packed_nvfp4_tables_.empty() && w_.experts_fp4 &&
         std::find(packed_nvfp4_tables_.begin(), packed_nvfp4_tables_.end(),
                   w_.experts_fp4[0].payload) != packed_nvfp4_tables_.end();
}

void MoeLayer::pack_nvfp4_graph_table(int table_slot, cudaStream_t stream) {
  // Leave raw consumers (including the optional W4A4 prefill) alone.
  if (!w_.nvfp4() || w_.mixed() || w_.weight_only_fp4 || has_shared() || moe_w4a4_opt_in() ||
      fp4_group_of(w_) != kFp4Group || !nvfp4_warp_supported(cfg_.hidden, cfg_.inter, cfg_.top_k))
    return;
  if (table_slot < 0 || table_slot >= graph_table_slots_ || !graph_table_ready_[table_slot])
    throw std::logic_error("MoeLayer: prepare the NVFP4 expert table before packing");
  const size_t offset = size_t(table_slot) * (cfg_.n_experts + 1) * 3;
  const auto* payload = w_.experts_fp4[0].payload;
  if (h_expert_views_graph_[offset].payload != payload)
    throw std::logic_error("MoeLayer: NVFP4 graph table does not match the current binding");
  if (warp_packed_nvfp4()) return;
  check_expert_geometry();
  const int inter = routed_inter_of(w_, cfg_.n_experts);
  if (inter != cfg_.inter) throw std::logic_error("MoeLayer: NVFP4 warp packing needs the local width");
  launch_nvfp4_warp_pack(d_expert_views_graph_ + offset, cfg_.n_experts, cfg_.hidden, inter, stream);
  packed_nvfp4_tables_.push_back(payload);
}

// DGPP_MOE_W4A4_DYNAMIC=1: a per-row dynamic activation global instead of
// the checkpoint's static input_scale (the default, SGLang's form).
static bool moe_w4a4_static() {
  static const bool v = std::getenv("DGPP_MOE_W4A4_DYNAMIC") == nullptr;
  return v;
}
static size_t moe_w4a4_min_rows() {
  static const size_t v = [] {
    const char* e = std::getenv("DGPP_MOE_W4A4_MIN_ROWS");
    return e != nullptr ? static_cast<size_t>(std::atoll(e)) : size_t{256};
  }();
  return v;
}

static bool moe_w4a4_eligible(int hidden, int inter, size_t rows) {
  return moe_w4a4_opt_in() && rows >= moe_w4a4_min_rows() && hidden > 0 && inter > 0 &&
         hidden % 64 == 0 && inter % 64 == 0 && hidden <= 16384 && inter <= 16384;
}

size_t MoeLayer::w4a4_scratch_bytes(const MoeConfig& cfg, int max_tokens,
                                       bool /*calibrated*/) {
  const size_t rows =
      static_cast<size_t>(std::max(max_tokens, 0)) * (cfg.top_k + cfg.n_shared_experts);
  if (!moe_w4a4_eligible(cfg.hidden, cfg.inter, rows)) return 0;
  const int k = std::max(cfg.hidden, cfg.inter);
  return rows * (static_cast<size_t>(k) / 2 + nvfp4_act_scale_stride(k) + sizeof(float));
}

void MoeLayer::grouped_expert_chain(MoeExpertKernel kernel,
                                       const uint16_t* hidden,
                                       const MoeSegment* segs, int n_segs,
                                       int max_rows, const MoeSegment* shared_seg,
                                       int tokens, size_t rows_total,
                                       cudaStream_t stream, const MoeTile* tiles,
                                       const int32_t* tile_count, int tile_cap, bool device_routes,
                                       const FlashMoeRow* packed) {
  const int H = static_cast<int>(cfg_.hidden);
  const bool fp4 = w_.nvfp4();
  const bool packq = w_.packq();
  const bool exl3 = w_.exl3();
  const bool shared_fp4 = w_.shared_nvfp4();
  int exl3_bits = 0;
  const int I_r = routed_inter_of(w_, cfg_.n_experts, &exl3_bits);
  // shared_seg == nullptr: the chain has no shared expert (n_shared_experts 0).
  const int I_s = shared_seg ? static_cast<int>(shared_fp4 ? w_.shared_fp4[0].rows
                                                : packq   ? w_.shared_packed[0].rows
                                                : exl3    ? w_.shared_exl3[0].rows
                                                          : w_.shared[0].rows)
                             : 0;
  const int routed_bits = packq ? w_.experts_packed[0].bits : exl3_bits;
  const int down_bits = exl3_fractional(exl3_bits) ? w_.experts_exl3[2].bits : routed_bits;
  const int shared_bits = (packq && shared_seg) ? w_.shared_packed[0].bits
                          : (exl3 && shared_seg) ? w_.shared_exl3[0].bits
                                                 : 0;
  const int routed_sf = packq ? w_.experts_packed[0].scale_fmt : 0;  // the shared triple: format 0
  // The NF4I8 checkpoint's H32 rotation, once per row (kernels/hadamard32.cu):
  // the tensor-core chain's routed gate / up read the token rows rotated
  // into the gather buffer (unused by that chain otherwise; the row map is
  // the same) while the shared segment reads the plain rows; the GEMV
  // chain's gathered routed rows [0, tokens * top_k) are rotated in place
  // after the gather (the shared segment's rows sit past them); the
  // routed rows of the SwiGLU output are rotated in place before the down
  // projection on both chains.
  const bool rotate = packq && w_.routed_hadamard32();
  const bool a8 = packq && w_.routed_activation_int8();
  const bool rotate_mma = rotate && !a8 && kernel == MoeExpertKernel::kMma;
  // All gate and up reads of the gathered (or rotated) rows precede
  // the down projections on this stream. Reuse their larger FP32
  // destination. The diagnostic dump reads both stages at the end.
  uint16_t* const gather = d_debug_gather_ ? d_debug_gather_ : reinterpret_cast<uint16_t*>(d_down_);
  const uint16_t* routed_hidden = hidden;
  if (rotate_mma) {
    launch_hadamard32_rows(hidden, static_cast<size_t>(H), gather, static_cast<size_t>(H), tokens, H,
                           stream);
    routed_hidden = gather;
  }
  const int fp4_group = fp4_group_of(w_);
  // The recipe's routed multiplies on the block-scaled tensor cores
  // (kernels/moe_a8w4.hpp): E4M3 activation codes against the MXFP4 weights
  // as stored, where the three routed projections are MXFP4 and both widths
  // are whole 64-wide stages. Other shapes keep the BF16-activation kernels
  // on the dequantized rows: the same sums in another order.
  const bool a8w4 = act_qdq_ && act_native_mma_ && fp4 && fp4_group == kMxfp4Group &&
                    kernel == MoeExpertKernel::kMma && w_.fp4_of(0) && w_.fp4_of(1) && w_.fp4_of(2) &&
                    moe_grouped_a8w4_supported(H) && moe_grouped_a8w4_supported(I_r);
  if (tiled_mxfp4_ && !a8w4) throw std::logic_error("MoeLayer: tiled MXFP4 needs native prefill");
  // The block-scaled launches' grid: the routed segments' real tiles.
  int a8_tile_cap = 0;
  // The shared expert on the same instruction (E4M3 x E4M3, the release's
  // fp8_gemm): its gate, up and down read the codes the routed ones read.
  const bool a8w8 = a8w4 && shared_seg != nullptr && I_r == I_s && shared_a8w8_ok(I_s);
  // The dequantized copy of the token rows then has no reader but the
  // chain dump below.
  const bool a8_rows_copy = a8w4 && (!a8w8 || d_debug_gather_ != nullptr);
  if (packed && !a8w4) throw std::logic_error("MoeLayer: packed rows require native FP8 activations");
  const bool w4a4 = fp4 && !packq && !w_.weight_only_fp4 && fp4_group == kFp4Group &&
                    kernel == MoeExpertKernel::kMma && moe_w4a4_eligible(H, I_r, rows_total);
  const bool warp_nvfp4 = warp_packed_nvfp4();
  if (warp_nvfp4 && (kernel != MoeExpertKernel::kMma || shared_seg || w4a4))
    throw std::logic_error("MoeLayer: incompatible prefill reader for warp-packed NVFP4");
  // The routed experts' own block-scaled prefill chain (engine.prefill_fp8_experts;
  // NOT bitwise the default chain): the loader re-encoded the block-FP8 triples
  // to power-of-two 32x32 scales (loaders/fp8_ue8m0.hpp), the token rows
  // quantize to E4M3 codes with one E8M0 scale per 32 (kernels/act_quant), and
  // the three projections run on launch_moe_grouped_a8w8_* — the instruction
  // the reference stack's DeepGEMM sm120 backend emits on this platform. The
  // shared segment (when a chain has one) keeps its kernel over the BF16 rows.
  const bool a8r8 = !act_qdq_ && !fp4 && !packq && !exl3 && kernel == MoeExpertKernel::kMma &&
                    w_.experts != nullptr && routed_a8w8_form() &&
                    moe_grouped_a8w4_supported(H) && moe_grouped_a8w4_supported(I_r);
  if (act_qdq_) {
    // The release's linear() quantizes the input of its fp4 and fp8
    // projections alike: one quantize-dequantized copy of the token rows
    // serves the routed and the shared gate / up.
    if (!device_routes || packq || exl3 || rotate || shared_seg == nullptr || I_r != I_s)
      throw std::logic_error("MoeLayer: the fp8 block activation recipe takes the device-segmented prefill chain "
                             "over the release's routed and shared experts of one width");
    ensure_act_qdq(stream);
    if (a8w4) {
      // The routed multiplies read the codes; the shared expert's (FP8
      // weights, the BF16-activation kernel) the dequantized rows. One
      // pass writes both.
      ensure_a8w4(I_r);
      if (packed) {
        if (a8_rows_copy) launch_expand_flash_moe_rows(packed, d_hidden_qdq_, tokens, stream);
      } else {
        launch_act_quant_fp8_block(hidden, H, d_a8_hidden_codes_, H, d_a8_hidden_scales_, act_fp8_block_scale_stride(H),
                                   tokens, H, stream, a8_rows_copy ? d_hidden_qdq_ : nullptr, H);
      }
      a8_tile_cap = moe_tile_list_capacity(n_segs, static_cast<int>(rows_total - static_cast<size_t>(tokens)),
                                           kMoeA8w4TileRows);
      if (a8_tile_cap > a8_tiles_cap_) throw std::logic_error("MoeLayer: the recipe's tile list outgrew its buffer");
      launch_moe_tile_list(segs, n_segs, kMoeA8w4TileRows, d_a8_tiles_, d_a8_tile_count_, stream);
    } else {
      launch_act_qdq_fp8_block(hidden, static_cast<size_t>(H), d_hidden_qdq_, static_cast<size_t>(H), tokens, H,
                               stream);
    }
    // Without the copy no launch of this chain reads BF16 token rows: a
    // null pointer makes any that tried refuse.
    hidden = (a8w4 && !a8_rows_copy) ? nullptr : d_hidden_qdq_;
    routed_hidden = hidden;
  }
  if (a8r8) {
    // The token rows' codes for the routed gate / up (the gather folded into
    // the kernel's row map, as the recipe's) and the tile list the launches
    // take (64-row tiles: the grid is the real tiles alone).
    static const bool logged = [] {
      DGPP_LOG_INFO("moe: routed FP8 experts on the block-scaled tensor cores (engine.prefill_fp8_experts: "
                    "UE8M0 re-encoded weights, E4M3 activations per 32; not bitwise the BF16-decode chain)");
      return true;
    }();
    (void)logged;
    ensure_a8w4(I_r);
    launch_act_quant_fp8_block(hidden, static_cast<size_t>(H), d_a8_hidden_codes_, static_cast<size_t>(H),
                               d_a8_hidden_scales_, act_fp8_block_scale_stride(H), tokens, H, stream);
    const size_t a8_rows = shared_seg ? rows_total - static_cast<size_t>(tokens) : rows_total;
    a8_tile_cap = moe_tile_list_capacity(n_segs, static_cast<int>(a8_rows), kMoeA8w4TileRows);
    if (a8_tile_cap > a8_tiles_cap_) throw std::logic_error("MoeLayer: the a8w8 tile list outgrew its buffer");
    launch_moe_tile_list(segs, n_segs, kMoeA8w4TileRows, d_a8_tiles_, d_a8_tile_count_, stream);
  }
  if (a8 && kernel == MoeExpertKernel::kMma && !hidden_codes_ready_)
    // The Mixed346 tile kernel reads the token rows' int8 codes through
    // the row map (and the plain rows for an existing expert's tiles) —
    // quantized here unless the caller's fused norm already did.
    launch_hadamard32_quant_int8_rows(hidden, static_cast<size_t>(H), d_hidden_q_, static_cast<size_t>(H),
                                      d_hidden_qs_, static_cast<size_t>(H / 128), tokens, H, 0, stream);
  hidden_codes_ready_ = false;
  const size_t I_max = static_cast<size_t>(std::max(I_r, I_s));
  // The W4A4 chain's down rows in bf16 (half the write and the ordered
  // accumulation's read; SGLang's CUTLASS MoE keeps a bf16 intermediate too)
  // unless DGPP_MOE_W4A4_F32_DOWN=1; only without a shared segment, whose
  // rows would share the buffer in fp32.
  static const bool f32_down = std::getenv("DGPP_MOE_W4A4_F32_DOWN") != nullptr;
  // OPT-IN, NOT BITWISE (2026-09-30, engine.prefill_bf16_partials): the
  // packed chain's down projection written in bf16 and accumulated from
  // bf16 partials (the reference stack's form: half the 419 MB a
  // 4,096-token chunk writes and reads back); the fp32 partials' ordered
  // chain is the default and the served transcripts' contract.
  const bool packq_mma_bf16_down = packq && kernel == MoeExpertKernel::kMma && g_prefill_bf16_partials;
  // OPT-IN, NOT BITWISE (engine.prefill_fold_scales): the wide kernel's
  // folded-scale form (variant 3) for every packed tensor-core launch of
  // this chain; -1 is the default variant (engine.expert_gemm).
  const int packq_variant = g_prefill_fold_scales && routed_bits == 4 && !a8 ? 3 : -1;
  // The recipe's block-scaled chain under the same key: every down row in
  // bf16, the routed ones and the shared expert's. The release rounds each
  // projection's output to bf16 (its fp4_gemm and fp8_gemm return bf16) and
  // sums the experts' rows in fp32; a rank's rows here are its slice's
  // partials, rounded the same way. Half the 2 GB a 16,384-token pass
  // writes and reads back per layer; not bitwise the fp32 rows' chain.
  const bool a8w4_bf16_down = a8w4 && g_prefill_bf16_partials && !shared_fp4;
  // The routed experts' own block-scaled chain under the same key: the down
  // rows in bf16, half the write and the ordered accumulation's read — only
  // without a shared segment, whose rows would share the buffer in fp32.
  const bool a8r8_bf16_down = a8r8 && g_prefill_bf16_partials && shared_seg == nullptr;
  down_bf16_ = ((w4a4 || packq_mma_bf16_down) && shared_seg == nullptr && !f32_down) || a8w4_bf16_down ||
               a8r8_bf16_down;
  if (act_qdq_ && w4a4)
    throw std::logic_error("MoeLayer: the fp8 block activation recipe does not take the NVFP4 activation chain");
  if (w4a4) {
    static const bool logged = [&] {
      DGPP_LOG_INFO(
          "moe: W4A4 NVFP4 prefill experts on ({} activation scale; opted in by "
          "DGPP_MOE_W4A4=1; paired quality validation pending in issue #68)",
          moe_w4a4_static() && w_.act_scales_dev != nullptr ? "the checkpoint's static"
                                                            : "a dynamic per-row");
      return true;
    }();
    (void)logged;
    ensure_w4a4(std::max(static_cast<size_t>(tokens), rows_total), std::max(H, I_r));
    launch_quantize_rows_nvfp4(hidden, static_cast<size_t>(H), tokens, H, d_q_codes_, d_q_scales_, d_q_gs_,
                               stream, 0.f, moe_w4a4_static() ? w_.act_scales_dev : nullptr);
  }
  // The shared segment is every token: split across blocks along z (the
  // GEMV core in 16-row pieces, the tensor-core kernel in whole m-tiles).
  const bool mma = kernel == MoeExpertKernel::kMma;
  // The tensor-core kernels read 128 x 128 block scales; a re-blocked TP
  // slice (a sub-128 grid on the sliced axis) takes the GEMV core.
  // A re-blocked grid (a TP slice at gcd(128, I/W), plan D2) runs on the
  // ldmatrix fp8 tile kernel, which reads per-row scales and one scale
  // column per 32-deep stage — every k a multiple of 32; the
  // older tile kernel (other widths) knows the 128 grid only.
  if (mma && !mma_takes_grid())
    throw std::invalid_argument(
        "MoeLayer: the tensor-core expert kernel needs the 128x128 scale grid, or a "
        "32/64 grid with hidden and the slice both multiples of 32; use "
        "MoeExpertKernel::kGemv");
  const int shared_split = mma ? 128 : 16;
  // The GEMV core reads a gathered copy of the rows; the tensor-core kernel
  // reads the hidden rows through the row map directly (2026-09-05: the
  // gather was 1.26 ms per layer at 2048 tokens).
  if (!mma && !exl3) {
    launch_moe_gather_rows(hidden, d_rows_, gather, static_cast<int>(rows_total),
                           H, stream);
    if (a8 && rows_total > static_cast<size_t>(tokens))
      // The Mixed346 layer: the routed rows' int8 codes and scales beside
      // the plain gathered rows (an existing expert's and the shared
      // segment's input), kernels/hadamard32.cu.
      launch_hadamard32_quant_int8_rows(gather, static_cast<size_t>(H), d_hidden_q_, static_cast<size_t>(H),
                                        d_hidden_qs_, static_cast<size_t>(H / 128),
                                        static_cast<int>(rows_total - tokens), H, 0, stream);
    else if (rotate && rows_total > static_cast<size_t>(tokens))
      launch_hadamard32_rows(gather, static_cast<size_t>(H), gather, static_cast<size_t>(H),
                             static_cast<int>(rows_total - tokens), H, stream);
  }
  // `routed` selects the routed experts' kernel family: the fp4 kernels
  // (tensor-core or GEMV) for NVFP4 tables, the fp8 ones otherwise; the
  // shared segment (FP8 under both formats) always takes the fp8 kernels.
  // The fp4 tile kernel is the ldmatrix kernel on both shapes (2026-09-08
  // evening, moe_tile_bench: gate 2.37 vs the reference tile's 3.70 ms per
  // launch at 2,048 tokens, 5.0 vs 9.9 at 8,192; down 3.21 vs the two-stage
  // kernel's 3.84, 7.89 vs 9.58) — launch_moe_grouped_mma_fp4_{bf16,f32}.
  // `routed` selects the segment class; an NVFP4 shared expert (GLM-4.7,
  // view-table entry E) takes the fp4 kernels like the routed segments.
  // Gather in the EXL3 input rotation. Every routed row and every shared
  // row has its original token in d_rows_, even after splitting segments.
  // Only the device segmenter produces the complete inverse slot map.
  // A phased prefill can start at a nonzero route offset. The rows in
  // the projection buffers still start at zero.
  const bool flash_exl3 = exl3 && shared_seg && device_routes && !d_debug_gather_ && !act_qdq_ &&
                          H == 5120 && I_max == 1152 && cfg_.top_k == 6 && cfg_.n_experts == 384 &&
                          shared_bits == 5 && tokens >= 128;
  const int group_rows = exl3 ? exl3_group_rows(cfg_, w_, tokens) : 0;
  const bool tied_rotation = exl3 && !has_shared() && w_.experts_exl3[0].suh == w_.experts_exl3[1].suh;
  // The unmasked routed-only chain has a complete inverse map from
  // each token's top-k slots to the grouped rows. The fused path skips
  // the BF16 scratch buffers, so keep chain dumps on the staged path.
  if (exl3 && !has_shared() && !tied_rotation && !shared_seg && device_routes && !d_debug_gather_ &&
      H == 6144 && I_r == 512 && I_max == 512 && cfg_.top_k == 8 && exl3_fractional(routed_bits)) {
    launch_exl3_rotate_routes(hidden, d_ids_, d_slot_row_, d_views_prefill_, tokens, d_xh_g_, d_xh_u_, stream);
    launch_exl3_fused_grouped(d_xh_g_, d_xh_u_, segs, n_segs, max_rows, d_views_prefill_, routed_bits,
                              cfg_.swiglu_limit, d_xh_d_, stream);
    launch_exl3_moe_grouped_f32(d_xh_d_, I_max, segs, n_segs, max_rows, d_views_prefill_, 2, down_bits,
                                d_down_, H, H, I_r, stream);
    combine_shared_down_ = false;
    return;
  }
  if (exl3) {
    if (flash_exl3)
      launch_exl3_flash_rotate_routes(hidden, d_ids_ + chain_route_offset_, d_slot_row_ + chain_route_offset_,
                                      d_views_prefill_, tokens, d_xh_g_, d_xh_u_, stream);
    else
      launch_exl3_moe_rotate_segments(hidden, static_cast<size_t>(H), segs, n_segs, max_rows, d_views_prefill_, 0, H,
                                      d_xh_g_, tied_rotation ? nullptr : d_xh_u_, static_cast<size_t>(H), stream, d_rows_);
    if (shared_seg)
      launch_exl3_moe_rotate_segments(hidden, static_cast<size_t>(H), shared_seg, 1, tokens, d_views_prefill_, 0, H,
                                      d_xh_g_, d_xh_u_, static_cast<size_t>(H), stream, d_rows_);
  }
  const uint8_t* codes = packed ? packed->codes : d_a8_hidden_codes_;
  const uint8_t* scales = packed ? packed->scales : d_a8_hidden_scales_;
  const size_t code_stride = packed ? sizeof(FlashMoeRow) : static_cast<size_t>(H);
  const size_t scale_stride = packed ? sizeof(FlashMoeRow) : act_fp8_block_scale_stride(H);
  auto gemm_bf16 = [&](const MoeSegment* sg, int ns, int mr, int split, int which,
                       uint16_t* out, int n, bool routed_arg) {
    // The launch's format: a routed projection's own (the per-projection
    // mask), the shared segment's the NVFP4 shared expert's.
    const bool fp4_w = routed_arg ? w_.fp4_of(which) : shared_fp4;
    if (exl3)
      launch_exl3_moe_grouped_bf16(which == 0 || tied_rotation ? d_xh_g_ : d_xh_u_, static_cast<size_t>(H), sg, ns, mr,
                                   d_views_prefill_, which, routed_arg ? routed_bits : shared_bits, out, I_max, n, H,
                                   stream, nullptr, group_rows);
    else if (packq && mma && a8 && routed_arg)
      launch_moe_grouped_mma_packq_bf16(hidden, H, sg, ns, mr, d_views_prefill_, which, out, I_max, n, H, 0, stream,
                                        d_rows_, kPackedScaleBf16G128Mixed346, packq_variant, tiles, tile_count,
                                        tile_cap, nullptr, -1, d_hidden_q_, static_cast<size_t>(H), d_hidden_qs_,
                                        static_cast<size_t>(H / 128));
    else if (packq && mma)
      launch_moe_grouped_mma_packq_bf16(routed_arg ? routed_hidden : hidden, H, sg, ns, mr, d_views_prefill_,
                                        which, out, I_max, n, H, routed_arg ? routed_bits : shared_bits,
                                        stream, d_rows_, routed_arg ? routed_sf : 0, packq_variant,
                                        routed_arg ? tiles : nullptr, tile_count, tile_cap);
    else if (a8 && routed_arg)
      launch_moe_grouped_gemv_m346_bf16(gather, H, d_hidden_q_, static_cast<size_t>(H), d_hidden_qs_,
                                        static_cast<size_t>(H / 128), sg, ns, mr, split, d_views_prefill_, which,
                                        out, I_max, n, H, stream);
    else if (packq)
      launch_moe_grouped_gemv_packq_bf16(gather, H, sg, ns, mr, split, d_views_prefill_,
                                         which, out, I_max, n, H,
                                         routed_arg ? routed_bits : shared_bits, stream,
                                         routed_arg ? routed_sf : 0);
    else if (w4a4 && routed_arg)
      launch_moe_grouped_w4a4_bf16(d_q_codes_, d_q_scales_, d_q_gs_, d_rows_, sg, ns, mr, d_views_prefill_, which, out,
                                   I_max, n, H, stream);
    else if (a8w4 && routed_arg)
      launch_moe_grouped_a8w4_bf16(codes, code_stride, scales, scale_stride, d_rows_, sg, ns, mr, d_views_prefill_,
                                   which, out, I_max, n, H, stream, d_a8_tiles_, d_a8_tile_count_, a8_tile_cap, tiled_mxfp4_);
    else if (a8r8 && routed_arg)
      launch_moe_grouped_a8w8_bf16(codes, code_stride, scales, scale_stride, d_rows_, sg, ns, mr, d_views_prefill_,
                                   which, out, I_max, n, H, stream, d_a8_tiles_, d_a8_tile_count_, a8_tile_cap);
    else if (a8w8 && !routed_arg) {
      // Packed prefill has no padding rows. The shared segment follows
      // the routed rows in token order, so its gate and up can consume
      // the strided input directly. Their BF16 activation buffer is idle
      // until both have completed on this stream.
      const size_t first = rows_total - tokens;
      if (packed && tokens >= 1024 && packed_prefill_gemm_ &&
          packed_prefill_gemm_->try_mxfp8_bf16(codes, code_stride, scales, scale_stride,
                                                w_.shared[which].payload, w_.shared[which].scales,
                                                out + first * I_max, I_max, tokens, n, H,
                                                d_act_, rows_total * I_max * sizeof(*d_act_), stream))
        return;
      launch_moe_grouped_a8w8_bf16(codes, code_stride, scales, scale_stride, d_rows_, sg, ns, mr, d_views_prefill_,
                                   which, out, I_max, n, H, stream);
    } else if (warp_nvfp4)
      launch_nvfp4_warp_mma(hidden, H, d_rows_, sg, ns, mr, split, d_views_prefill_, which, out, I_max, n, H, stream);
    else if (mma && fp4_w)
      launch_moe_grouped_mma_fp4_bf16(hidden, H, sg, ns, mr, split, d_views_prefill_,
                                      which, out, I_max, n, H, stream, d_rows_, fp4_group);
    else if (mma)
      launch_moe_grouped_mma_bf16(hidden, H, sg, ns, mr, split, d_views_prefill_,
                                  which, out, I_max, n, H, stream, d_rows_);
    else if (fp4_w)
      launch_moe_grouped_gemv_fp4_bf16(gather, H, sg, ns, mr, split, d_views_prefill_,
                                       which, out, I_max, n, H, stream, fp4_group);
    else
      launch_moe_grouped_gemv_bf16(gather, H, sg, ns, mr, split, d_views_prefill_,
                                   which, out, I_max, n, H, stream);
  };
  auto gemm_f32 = [&](const MoeSegment* sg, int ns, int mr, int split, int k,
                      bool routed_arg) {
    const bool fp4_w = routed_arg ? w_.fp4_of(2) : shared_fp4;
    if (exl3) {
      if (flash_exl3)
        launch_exl3_flash_swiglu_rotate(d_gate_, d_up_, sg, ns, mr, d_views_prefill_, cfg_.swiglu_limit,
                                        d_xh_d_, stream);
      else
        launch_exl3_moe_rotate_segments(d_act_, I_max, sg, ns, mr, d_views_prefill_, 2, k, d_xh_d_, nullptr, I_max,
                                        stream);
      launch_exl3_moe_grouped_f32(d_xh_d_, I_max, sg, ns, mr, d_views_prefill_, 2,
                                  routed_arg ? down_bits : shared_bits, d_down_, H, H, k, stream, group_rows);
    } else if (packq && mma && a8 && routed_arg && down_bf16_)
      launch_moe_grouped_mma_packq_bf16(d_act_, I_max, sg, ns, mr, d_views_prefill_, 2,
                                        reinterpret_cast<uint16_t*>(d_down_), H, H, k, 0, stream, nullptr,
                                        kPackedScaleBf16G128Mixed346, packq_variant, tiles, tile_count, tile_cap,
                                        nullptr, -1, d_act_q_, I_max, d_act_qs_, I_max / 128);
    else if (packq && mma && a8 && routed_arg)
      launch_moe_grouped_mma_packq_f32(d_act_, I_max, sg, ns, mr, d_views_prefill_, 2, d_down_, H, H, k, 0, stream,
                                       nullptr, kPackedScaleBf16G128Mixed346, packq_variant, tiles, tile_count,
                                       tile_cap, d_act_q_, I_max, d_act_qs_, I_max / 128);
    else if (packq && mma && down_bf16_)
      launch_moe_grouped_mma_packq_bf16(d_act_, I_max, sg, ns, mr, d_views_prefill_, 2,
                                        reinterpret_cast<uint16_t*>(d_down_), H, H, k,
                                        routed_arg ? routed_bits : shared_bits, stream, nullptr,
                                        routed_arg ? routed_sf : 0, packq_variant, routed_arg ? tiles : nullptr,
                                        tile_count, tile_cap);
    else if (packq && mma)
      launch_moe_grouped_mma_packq_f32(d_act_, I_max, sg, ns, mr, d_views_prefill_, 2, d_down_, H,
                                       H, k, routed_arg ? routed_bits : shared_bits, stream,
                                       nullptr, routed_arg ? routed_sf : 0, packq_variant,
                                       routed_arg ? tiles : nullptr, tile_count, tile_cap);
    else if (a8 && routed_arg)
      launch_moe_grouped_gemv_m346_f32(d_act_, I_max, d_act_q_, I_max, d_act_qs_, I_max / 128, sg, ns, mr, split,
                                       d_views_prefill_, 2, d_down_, H, H, k, stream);
    else if (packq)
      launch_moe_grouped_gemv_packq_f32(d_act_, I_max, sg, ns, mr, split, d_views_prefill_,
                                        2, d_down_, H, H, k,
                                        routed_arg ? routed_bits : shared_bits, stream,
                                        routed_arg ? routed_sf : 0);
    else if (w4a4 && routed_arg && down_bf16_)
      launch_moe_grouped_w4a4_bf16(d_q_codes_, d_q_scales_, d_q_gs_, nullptr, sg, ns, mr, d_views_prefill_, 2,
                                   reinterpret_cast<uint16_t*>(d_down_), H, H, k, stream);
    else if (w4a4 && routed_arg)
      launch_moe_grouped_w4a4_f32(d_q_codes_, d_q_scales_, d_q_gs_, nullptr, sg, ns, mr, d_views_prefill_, 2, d_down_, H, H,
                                  k, stream);
    else if (a8w4 && routed_arg && a8w4_bf16_down)
      launch_moe_grouped_a8w4_bf16(d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_, act_fp8_block_scale_stride(k),
                                   nullptr, sg, ns, mr, d_views_prefill_, 2, reinterpret_cast<uint16_t*>(d_down_), H,
                                   H, k, stream, d_a8_tiles_, d_a8_tile_count_, a8_tile_cap, tiled_mxfp4_);
    else if (a8w4 && routed_arg)
      launch_moe_grouped_a8w4_f32(d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_, act_fp8_block_scale_stride(k),
                                  nullptr, sg, ns, mr, d_views_prefill_, 2, d_down_, H, H, k, stream, d_a8_tiles_,
                                  d_a8_tile_count_, a8_tile_cap, tiled_mxfp4_);
    else if (a8w8 && !routed_arg && a8w4_bf16_down)
      launch_moe_grouped_a8w8_bf16(d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_, act_fp8_block_scale_stride(k),
                                   nullptr, sg, ns, mr, d_views_prefill_, 2, reinterpret_cast<uint16_t*>(d_down_), H,
                                   H, k, stream);
    else if (a8w8 && !routed_arg)
      launch_moe_grouped_a8w8_f32(d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_, act_fp8_block_scale_stride(k),
                                  nullptr, sg, ns, mr, d_views_prefill_, 2, d_down_, H, H, k, stream);
    else if (a8r8 && routed_arg && down_bf16_)
      launch_moe_grouped_a8w8_bf16(d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_, act_fp8_block_scale_stride(k),
                                   nullptr, sg, ns, mr, d_views_prefill_, 2, reinterpret_cast<uint16_t*>(d_down_), H,
                                   H, k, stream, d_a8_tiles_, d_a8_tile_count_, a8_tile_cap);
    else if (a8r8 && routed_arg)
      // The routed rows' own codes (the SwiGLU rows in grouped order, no row
      // map): the down multiply on the same instruction as gate / up.
      launch_moe_grouped_a8w8_f32(d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_, act_fp8_block_scale_stride(k),
                                  nullptr, sg, ns, mr, d_views_prefill_, 2, d_down_, H, H, k, stream, d_a8_tiles_,
                                  d_a8_tile_count_, a8_tile_cap);
    else if (a8w4_bf16_down && mma && !fp4_w)
      // The shared expert's rows behind the routed ones, bf16 like them.
      launch_moe_grouped_mma_bf16(d_act_, I_max, sg, ns, mr, split, d_views_prefill_, 2,
                                  reinterpret_cast<uint16_t*>(d_down_), H, H, k, stream);
    else if (warp_nvfp4)
      launch_nvfp4_warp_mma(d_act_, I_max, nullptr, sg, ns, mr, split, d_views_prefill_, 2, d_down_, H, H, k, stream);
    else if (mma && fp4_w)
      launch_moe_grouped_mma_fp4_f32(d_act_, I_max, sg, ns, mr, split, d_views_prefill_,
                                     2, d_down_, H, H, k, stream, nullptr, fp4_group);
    else if (mma)
      launch_moe_grouped_mma_f32(d_act_, I_max, sg, ns, mr, split, d_views_prefill_,
                                 2, d_down_, H, H, k, stream);
    else if (fp4_w)
      launch_moe_grouped_gemv_fp4_f32(d_act_, I_max, sg, ns, mr, split, d_views_prefill_,
                                      2, d_down_, H, H, k, stream, fp4_group);
    else
      launch_moe_grouped_gemv_f32(d_act_, I_max, sg, ns, mr, split, d_views_prefill_,
                                  2, d_down_, H, H, k, stream);
  };
  // The packed tensor-core chain can run gate and up as one launch (each
  // token row gathered once for both): engine.expert_gemm_pair. Off by
  // default (2026-09-30, session P: level to +1 % on the fabric against
  // two launches — the activation re-gather is not what bounds the kernel).
  const bool paired = packq && mma && g_expert_gemm_pair && routed_bits == 4 && !a8;
  const bool direct_act = tiled_mxfp4_ && a8w8 && !a8_rows_copy && H == 5120 && I_r == 576 && a8_act_stride_ == 576;
  if (direct_act) {
    const size_t tk = rows_total - static_cast<size_t>(tokens);
    launch_scatter_row_weights(d_slot_row_ + chain_route_offset_, d_weights_ + chain_route_offset_,
                               static_cast<int>(tk), d_act_row_w_, stream);
    launch_flash_moe_swiglu(codes, code_stride, scales, scale_stride, d_rows_, segs, d_views_prefill_,
                            d_a8_tiles_, d_a8_tile_count_, a8_tile_cap, d_a8_act_codes_, d_a8_act_scales_,
                            d_act_row_w_, cfg_.swiglu_limit, stream);
  } else if (paired)
    launch_moe_grouped_mma_packq_bf16(routed_hidden, H, segs, n_segs, max_rows, d_views_prefill_, 0, d_gate_,
                                      I_max, I_r, H, routed_bits, stream, d_rows_, routed_sf, packq_variant,
                                      tiles, tile_count, tile_cap, d_up_, 1);
  else
    gemm_bf16(segs, n_segs, max_rows, 0, 0, d_gate_, I_r, true);
  if (shared_seg) gemm_bf16(shared_seg, 1, tokens, shared_split, 0, d_gate_, I_s, false);
  if (!paired && !direct_act) gemm_bf16(segs, n_segs, max_rows, 0, 1, d_up_, I_r, true);
  if (shared_seg) gemm_bf16(shared_seg, 1, tokens, shared_split, 1, d_up_, I_s, false);
  // The down projection's activations to NVFP4 (routed rows; the shared
  // expert's rows, when present, sit past them and keep the bf16 path).
  // Without a shared segment the bf16 act buffer feeds nothing but that
  // quantizer, so the activation runs inside it (bitwise the two-kernel chain;
  // DGPP_MOE_SWIGLU_QUANT=0 keeps the two launches).
  static const bool fused_act = [] {
    const char* e = std::getenv("DGPP_MOE_SWIGLU_QUANT");
    return e == nullptr || e[0] != '0';
  }();
  const bool fused_swiglu =
      w4a4 && shared_seg == nullptr && fused_act && I_max == static_cast<size_t>(I_r);
  if (fused_swiglu) {
    launch_swiglu_quantize_rows_nvfp4(d_gate_, d_up_, I_max, static_cast<int>(rows_total), I_r, cfg_.swiglu_limit,
                                      d_q_codes_, d_q_scales_, d_q_gs_, stream,
                                      0.f, moe_w4a4_static() && w_.act_scales_dev ? w_.act_scales_dev + 1 : nullptr);
  } else if (direct_act) {
    // The routed rows already contain their codes. The shared FP8
    // expert has separate projections and a unit route weight.
    const size_t tk = rows_total - static_cast<size_t>(tokens);
    const size_t stride = act_fp8_block_scale_stride(I_r);
    launch_swiglu_weight_act_quant_fp8_block(d_gate_ + tk * I_max, d_up_ + tk * I_max, I_max,
                                             d_a8_act_codes_ + tk * a8_act_stride_, a8_act_stride_,
                                             d_a8_act_scales_ + tk * stride, stride, tokens, I_r,
                                             cfg_.swiglu_limit, nullptr, stream);
  } else if (act_qdq_) {
    // Expert.forward: silu(gate) * up in fp32, times the route's weight,
    // one BF16 rounding, then the down projection's own act_quant. The
    // shared rows (past the routed ones) weigh 1.
    const size_t tk = rows_total - static_cast<size_t>(tokens);
    launch_scatter_row_weights(d_slot_row_ + chain_route_offset_, d_weights_ + chain_route_offset_,
                               static_cast<int>(tk), d_act_row_w_, stream);
    launch_fill_f32(d_act_row_w_ + tk, tokens, 1.0f, stream);
    if (a8w8) {
      // Every row as its down multiply's codes: the routed rows, then the
      // shared ones (weight 1).
      launch_swiglu_weight_act_quant_fp8_block(d_gate_, d_up_, I_max, d_a8_act_codes_, a8_act_stride_,
                                               d_a8_act_scales_, act_fp8_block_scale_stride(I_r),
                                               static_cast<int>(rows_total), I_r, cfg_.swiglu_limit, d_act_row_w_,
                                               stream);
    } else if (a8w4) {
      // The routed rows as the down multiply's codes; the shared rows
      // (the BF16-activation kernel) dequantized.
      launch_swiglu_weight_act_quant_fp8_block(d_gate_, d_up_, I_max, d_a8_act_codes_, a8_act_stride_,
                                               d_a8_act_scales_, act_fp8_block_scale_stride(I_r),
                                               static_cast<int>(tk), I_r, cfg_.swiglu_limit, d_act_row_w_, stream);
      launch_swiglu_weight_act_qdq_fp8_block(d_gate_ + tk * I_max, d_up_ + tk * I_max, I_max, d_act_ + tk * I_max,
                                             tokens, I_r, cfg_.swiglu_limit, d_act_row_w_ + tk, stream);
    } else {
      launch_swiglu_weight_act_qdq_fp8_block(d_gate_, d_up_, I_max, d_act_, static_cast<int>(rows_total), I_r,
                                             cfg_.swiglu_limit, d_act_row_w_, stream);
    }
  } else if (!flash_exl3) {
    launch_moe_swiglu_clamp(d_gate_, d_up_, d_act_,
                            static_cast<int64_t>(rows_total) * I_max,
                            cfg_.swiglu_limit, stream);
    if (a8r8) {
      // The routed rows as the down multiply's codes (the SwiGLU rows in
      // grouped order); the shared rows past them, when a chain has one,
      // keep their BF16 rows for their kernel.
      const size_t a8_rows = shared_seg ? rows_total - static_cast<size_t>(tokens) : rows_total;
      launch_act_quant_fp8_block(d_act_, I_max, d_a8_act_codes_, a8_act_stride_, d_a8_act_scales_,
                                 act_fp8_block_scale_stride(I_r), static_cast<int>(a8_rows), I_r, stream);
    }
    // The routed rows [0, tokens * top_k) of the SwiGLU output rotated in
    // place for the down projection; the shared rows past them stay. The
    // Mixed346 layer quantizes them into the code / scale copies instead
    // (the bf16 rows stay plain for an existing expert).
    if (a8 && rows_total > static_cast<size_t>(tokens))
      launch_hadamard32_quant_int8_rows(d_act_, I_max, d_act_q_, I_max, d_act_qs_, I_max / 128,
                                        static_cast<int>(rows_total - tokens), I_r, 0, stream);
    else if (rotate && rows_total > static_cast<size_t>(tokens))
      launch_hadamard32_rows(d_act_, I_max, d_act_, I_max, static_cast<int>(rows_total - tokens), I_r,
                             stream);
    if (w4a4)
      launch_quantize_rows_nvfp4(d_act_, I_max, static_cast<int>(rows_total), I_r, d_q_codes_, d_q_scales_, d_q_gs_,
                                 stream, 0.f, moe_w4a4_static() && w_.act_scales_dev ? w_.act_scales_dev + 1 : nullptr);
  }
  gemm_f32(segs, n_segs, max_rows, 0, I_r, true);
  // Only the packed chain defers all of its accumulation. Its route
  // weights are already applied before quantizing the down inputs.
  combine_shared_down_ = packed && direct_act && a8w4_bf16_down && tokens >= 1024;
  if (shared_seg && !combine_shared_down_) gemm_f32(shared_seg, 1, tokens, shared_split, I_s, false);
  if (d_debug_gather_) {
    // Hunt instrument: per-stage checksums of the chain's buffers.
    // Materialize stages bypassed by the optimized chain before reading them.
    if (mma || exl3)
      launch_moe_gather_rows(hidden, d_rows_, gather, static_cast<int>(rows_total), H, stream);
    if (fused_swiglu)
      launch_moe_swiglu_clamp(d_gate_, d_up_, d_act_, static_cast<int64_t>(rows_total) * I_max,
                              cfg_.swiglu_limit, stream);
    DGPP_CUDA_OK(cudaStreamSynchronize(stream));
    auto sum_bf16 = [&](const uint16_t* d, size_t n) {
      std::vector<uint16_t> h(n);
      DGPP_CUDA_OK(cudaMemcpy(h.data(), d, n * 2, cudaMemcpyDeviceToHost));
      double acc = 0;
      for (uint16_t v : h) acc += std::fabs(bf16_bits_to_float(v));
      return acc;
    };
    auto sum_f32 = [&](const float* d, size_t n) {
      std::vector<float> h(n);
      DGPP_CUDA_OK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
      double acc = 0;
      for (float v : h) acc += std::fabs(v);
      return acc;
    };
    std::vector<MoeSegment> hs(static_cast<size_t>(n_segs) + (shared_seg ? 1 : 0));
    DGPP_CUDA_OK(cudaMemcpy(hs.data(), segs, n_segs * sizeof(MoeSegment),
                            cudaMemcpyDeviceToHost));
    if (shared_seg)
      DGPP_CUDA_OK(cudaMemcpy(&hs[n_segs], shared_seg, sizeof(MoeSegment),
                              cudaMemcpyDeviceToHost));
    std::string segtxt;
    for (const MoeSegment& sg : hs)
      if (sg.rows > 0)
        segtxt += " (" + std::to_string(sg.row0) + "," + std::to_string(sg.rows) + ",e" +
                  std::to_string(sg.expert) + ")";
    DGPP_LOG_INFO(
        "[chain {}] rows_total={} I_r={} I_s={} segs:{} | gather {:.6g} gate {:.6g} "
        "up {:.6g} act {:.6g} down {:.6g}",
        mma ? "mma" : "gemv", rows_total, I_r, I_s, segtxt, sum_bf16(gather, rows_total * H),
        sum_bf16(d_gate_, rows_total * I_max), sum_bf16(d_up_, rows_total * I_max),
        sum_bf16(d_act_, rows_total * I_max),
        down_bf16_ ? sum_bf16(reinterpret_cast<const uint16_t*>(d_down_), rows_total * H)
                   : sum_f32(d_down_, rows_total * H));
  }
}

void MoeLayer::enqueue_decode(const uint16_t* hidden, uint16_t* out,
                                 int tokens, MoeTraceStaging* trace,
                                 cudaStream_t stream, int table_slot, const int64_t* positions) {
  if (!has_shared())
    throw std::logic_error(
        "MoeLayer: enqueue_decode needs the shared expert in the chain "
        "(enqueue_decode_f32 runs the routed chain alone)");
  enqueue_decode_impl(hidden, out, nullptr, tokens, trace, stream, table_slot, true, positions);
}

void MoeLayer::enqueue_decode_f32(const uint16_t* hidden, float* out,
                                     int tokens, MoeTraceStaging* trace,
                                     cudaStream_t stream, int table_slot, bool accumulate, const int64_t* positions,
                                     const GlmExpertHints* hints) {
  enqueue_decode_impl(hidden, nullptr, out, tokens, trace, stream, table_slot, accumulate, positions, hints);
}

// A one-row decode launch with the shared expert in its slots reads the
// routed gate/up weights as streaming lines (the fp4 slot kernel's
// `streaming`, bitwise): the ffn-side prefetch window's shared expert then
// stays in L2 under the routed traffic. Rows that share experts want plain
// loads (the kernel's comment has the measurement), so one row only.
constexpr bool kSlotStreamingAtOneRow = true;

// Whether this decode launch runs the shared expert aside: the family's
// opt-in, an FP8 shared expert on launch arguments, and shapes the
// tensor-core GEMV takes (else the slots keep it).
bool MoeLayer::shared_aside_takes(bool with_shared, int tokens) const {
  if (!cfg_.shared_mma_aside || !with_shared || d_sh_gate_ == nullptr) return false;
  if (w_.shared_nvfp4() || w_.packq() || w_.shared[0].payload == nullptr) return false;
  const QuantMatrix& g = w_.shared[0];
  const QuantMatrix& d = w_.shared[2];
  const auto pow2 = [](int b) { return b > 0 && (b & (b - 1)) == 0; };
  if (!pow2(g.scale_block_rows) || !pow2(g.scale_block_cols) || !pow2(d.scale_block_rows) || !pow2(d.scale_block_cols) ||
      g.scale_block_cols < 16 || d.scale_block_cols < 16)
    return false;
  if (g.rows != w_.shared[1].rows || g.rows > cfg_.inter || tokens > kMmaGemvMaxRows) return false;
  return (cfg_.hidden % 64) == 0 && (g.rows % 64) == 0 && (reinterpret_cast<uintptr_t>(g.payload) & 15u) == 0 &&
         (reinterpret_cast<uintptr_t>(w_.shared[1].payload) & 15u) == 0 &&
         (reinterpret_cast<uintptr_t>(d.payload) & 15u) == 0;
}

// Whether this decode launch runs the shared expert in its own launches
// (MoeConfig::shared_run_lane): two rows or more, an FP8 shared expert
// on launch arguments, and shapes the fp8 core takes.
bool MoeLayer::shared_lane_takes(bool with_shared, int tokens) const {
  if (!cfg_.shared_run_lane || !with_shared || sh_lane_ == nullptr || (tokens < 2 && !tiled_mxfp4_)) return false;
  if (w_.shared_nvfp4() || w_.packq() || w_.exl3() || w_.shared[0].payload == nullptr) return false;
  const auto pow2 = [](int b) { return b > 0 && (b & (b - 1)) == 0; };
  for (int m = 0; m < 3; ++m) {
    const QuantMatrix& q = w_.shared[m];
    if (q.payload == nullptr || q.scales == nullptr || (reinterpret_cast<uintptr_t>(q.payload) & 15u) != 0 ||
        !pow2(q.scale_block_rows) || !pow2(q.scale_block_cols) || q.scale_block_cols < 16)
      return false;
  }
  const int I_s = static_cast<int>(w_.shared[0].rows);
  if (w_.shared[1].rows != I_s || I_s <= 0 || I_s > routed_inter_of(w_, cfg_.n_experts)) return false;
  if (w_.shared[0].scale_block_rows != w_.shared[1].scale_block_rows ||
      w_.shared[0].scale_block_cols != w_.shared[1].scale_block_cols)
    return false;
  // One staged row within the default shared memory, k a multiple of 16.
  return (cfg_.hidden % 16) == 0 && (I_s % 16) == 0 &&
         static_cast<size_t>(cfg_.hidden) * 2 <= size_t{48} * 1024;
}

const MoeExpertView* MoeLayer::graph_expert_table(int slot) const {
  if (slot < 0 || slot >= graph_table_slots_ || !d_expert_views_graph_ || !graph_table_ready_[slot])
    throw std::logic_error("MoE graph expert table is not ready");
  return d_expert_views_graph_ + static_cast<size_t>(slot) * (cfg_.n_experts + 1) * 3;
}

void MoeLayer::enqueue_decode_impl(const uint16_t* hidden, uint16_t* out_bf16,
                                      float* out_f32, int tokens,
                                      MoeTraceStaging* trace, cudaStream_t stream,
                                      int table_slot, bool accumulate, const int64_t* positions,
                                      const GlmExpertHints* hints) {
  step_timing::Scope tick(step_timing::kMoe);
  if (tokens <= 0) return;
  const bool with_shared = out_bf16 != nullptr;
  if (with_shared == (out_f32 != nullptr))
    throw std::invalid_argument("MoeLayer: exactly one decode output");
  if (with_shared && !has_shared())
    throw std::logic_error("MoeLayer: no shared expert for the full chain");
  if (decode_slots_ <= 0)
    throw std::runtime_error(
        "MoeLayer: decode path not provisioned (construct with "
        "decode_slots > 0)");
  if (tokens > decode_slots_)
    throw std::invalid_argument(
        "MoeLayer: decode rows exceed decode_slots");
  if (!hidden)
    throw std::invalid_argument("MoeLayer: null pointer");
  const int H = cfg_.hidden, E = cfg_.n_experts, K = cfg_.top_k;
  check_expert_geometry();

  // 0. The shared expert aside (MoeConfig::shared_mma_aside): gate and up
  //    on the two side streams, forked HERE — before the router, so both
  //    start at once — then the activation and the down GEMV behind them,
  //    their rows into the shared slots of d_slot_down_; joined before the
  //    accumulation.
  const bool shared_aside = shared_aside_takes(with_shared, tokens);
  if (shared_aside) {
    const QuantMatrix& g = w_.shared[0];
    const QuantMatrix& u = w_.shared[1];
    const QuantMatrix& d = w_.shared[2];
    const int I_sh = static_cast<int>(g.rows);
    const auto log2_of = [](int b) {
      int sft = 0;
      while ((1 << sft) < b) ++sft;
      return sft;
    };
    DGPP_CUDA_OK(cudaEventRecord(sh_fork_, stream));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_side_[0], sh_fork_));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_side_[1], sh_fork_));
    launch_mma_gemv_fp8_bf16(hidden, static_cast<size_t>(H), g.payload, g.scales, d_sh_gate_, tokens, I_sh, H,
                             static_cast<size_t>(I_sh), log2_of(g.scale_block_rows), log2_of(g.scale_block_cols),
                             sh_side_[0]);
    launch_mma_gemv_fp8_bf16(hidden, static_cast<size_t>(H), u.payload, u.scales, d_sh_up_, tokens, I_sh, H,
                             static_cast<size_t>(I_sh), log2_of(u.scale_block_rows), log2_of(u.scale_block_cols),
                             sh_side_[1]);
    DGPP_CUDA_OK(cudaEventRecord(sh_up_done_, sh_side_[1]));
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_side_[0], sh_up_done_));
    // The activation inside the down GEMV's staging: no launch between the
    // two that would become ready behind the gate/up slot kernel's queue.
    launch_mma_gemv_fp8_swiglu_f32(d_sh_gate_, d_sh_up_, cfg_.swiglu_limit, static_cast<size_t>(I_sh), d.payload,
                                   d.scales, d_slot_down_ + static_cast<size_t>(K) * H, tokens, H, I_sh,
                                   static_cast<size_t>(K + 1) * H, log2_of(d.scale_block_rows),
                                   log2_of(d.scale_block_cols), sh_side_[0]);
    DGPP_CUDA_OK(cudaEventRecord(sh_join_, sh_side_[0]));
  }

  // 0b. The shared expert's lane (MoeConfig::shared_run_lane): forked
  //     here, at the layer's input, and launched behind the router's own
  //     launches so the router's blocks are placed first; its rows go into
  //     the shared slots of d_slot_act_ and d_slot_down_.
  const bool shared_lane = !shared_aside && shared_lane_takes(with_shared, tokens);
  if (shared_lane) DGPP_CUDA_OK(cudaEventRecord(sh_lane_fork_, stream));

  // 1. Router, dots and selection in one launch — ids ASCENDING per row,
  //    on device.
  route(hidden, tokens, stream, d_router_counters_);
  if (shared_lane) {
    const QuantMatrix& g = w_.shared[0];
    const QuantMatrix& u = w_.shared[1];
    const QuantMatrix& d = w_.shared[2];
    const int I_sh = static_cast<int>(g.rows);
    const int I_row = routed_inter_of(w_, cfg_.n_experts);  // the slot launches' act stride
    const auto log2_of = [](int b) {
      int sft = 0;
      while ((1 << sft) < b) ++sft;
      return sft;
    };
    uint16_t* sh_act = d_slot_act_ + static_cast<size_t>(K) * I_row;
    const size_t act_step = static_cast<size_t>(K + 1) * I_row;
    float* sh_out = d_slot_down_ + static_cast<size_t>(K) * H;
    DGPP_CUDA_OK(cudaStreamWaitEvent(sh_lane_, sh_lane_fork_));
    if (tiled_mxfp4_ && I_sh == 576 && I_row == 576 && H == 5120 &&
        g.scale_block_rows == 32 && g.scale_block_cols == 32 && d.scale_block_rows == 32 && d.scale_block_cols == 32) {
      launch_flash_shared(hidden, g.payload, g.scales, u.payload, u.scales, d.payload, d.scales,
                          sh_act, sh_out, tokens, K, cfg_.swiglu_limit, sh_lane_);
    } else {
      const int run = moe_shared_run_rows(tokens, H);
      launch_moe_shared_run_gate_up_swiglu(hidden, static_cast<size_t>(H), g.payload, g.scales, u.payload, u.scales, sh_act,
                                           act_step, tokens, I_sh, H, cfg_.swiglu_limit, run, sh_lane_blocks_, sh_lane_,
                                           log2_of(g.scale_block_rows), log2_of(g.scale_block_cols));
      launch_moe_shared_run_down(sh_act, act_step, d.payload, d.scales, sh_out, static_cast<size_t>(K + 1) * H, tokens,
                                 H, I_sh, run, sh_lane_blocks_, sh_lane_, log2_of(d.scale_block_rows),
                                 log2_of(d.scale_block_cols));
    }
    DGPP_CUDA_OK(cudaEventRecord(sh_lane_join_, sh_lane_));
  }
  // 2. Route traces ride ASYNC copies into the caller's pinned staging;
  //    the caller materializes them after its next stream sync (the
  //    decode step's final sync). No round-trip on the hot path.
  copy_route_trace(trace, tokens, stream);

  // 3. The slot chain. Slot layout: tokens*(K+1); slot t*(K+1)+j is row
  //    t's routed expert j (ascending id — the router's contract) and
  //    slot ..+K is the shared expert. EAGER: the expert-view table is
  //    RE-UPLOADED EVERY CALL (see the member's comment: the streaming
  //    loader makes binding-keyed caching a wrong-weights factory; one
  //    small async upload per layer per step is the honest price).
  //    CAPTURE (table_slot >= 0): the kernels read the slot's OWN device
  //    table, prepared before the capture — no upload node at all. A
  //    slot never prepared is refused (the wrong-weights class the 4c
  //    cache bug taught, caught at capture time instead of in the
  //    transcript).
  const MoeExpertView* table = d_expert_views_;
  if (table_slot >= 0) {
    if (table_slot >= graph_table_slots_ || d_expert_views_graph_ == nullptr)
      throw std::invalid_argument(
          "MoeLayer: graph table slot out of range (construct with "
          "graph_table_slots)");
    if (!graph_table_ready_[static_cast<size_t>(table_slot)])
      throw std::logic_error(
          "MoeLayer: graph table slot " + std::to_string(table_slot) +
          " was not prepared (call prepare_graph_table before capturing)");
    table = d_expert_views_graph_ +
            static_cast<size_t>(table_slot) * static_cast<size_t>(E + 1) * 3;
  } else {
    upload_expert_views(d_expert_views_,
                        /*with_shared=*/w_.shared_nvfp4() || w_.shared_packq() || w_.shared_exl3_set(), stream);
  }

  const int slots = tokens * (K + 1);
  const bool fp4 = w_.nvfp4();
  const bool mixed = w_.mixed();
  const bool packq = w_.packq();
  int exl3_bits = 0;
  const int I_r = routed_inter_of(w_, cfg_.n_experts, &exl3_bits);  // routed inter slice
  // The shared inter slice; 0 = no shared slot (the routed chain alone).
  // An NVFP4 shared expert (GLM-4.7) is view-table entry E, read through
  // the fp4 core; the FP8 one rides the launch arguments.
  const bool shared_fp4 = with_shared && w_.shared_nvfp4();
  const int shared_view_base = shared_fp4 ? E * 3 : -1;
  // (Aside: the slot kernels see no shared slot — its blocks find n == 0.)
  const bool slot_shared = with_shared && !shared_aside && !shared_lane;
  const bool exl3 = w_.exl3();
  const int I_s = slot_shared ? static_cast<int>(shared_fp4 ? w_.shared_fp4[0].rows
                                                 : packq   ? w_.shared_packed[0].rows
                                                 : exl3    ? w_.shared_exl3[0].rows
                                                           : w_.shared[0].rows)
                              : 0;
  const bool sh_args = slot_shared && !shared_fp4 && !packq && !exl3;
  // The fp8 shared expert's own scale grid (the checkpoint's 128 x 128,
  // or the DeepSeek-V4.1 release's 32 x 32).
  const auto log2_of = [](int b) {
    int s = 0;
    while ((1 << s) < b) ++s;
    return s;
  };
  const int sh_rs = sh_args ? log2_of(w_.shared[0].scale_block_rows) : 7;
  const int sh_cs = sh_args ? log2_of(w_.shared[0].scale_block_cols) : 7;
  const uint8_t* sh_gate_p = sh_args ? w_.shared[0].payload : nullptr;
  const float* sh_gate_s = sh_args ? w_.shared[0].scales : nullptr;
  const uint8_t* sh_up_p = sh_args ? w_.shared[1].payload : nullptr;
  const float* sh_up_s = sh_args ? w_.shared[1].scales : nullptr;
  const uint8_t* sh_down_p = sh_args ? w_.shared[2].payload : nullptr;
  const float* sh_down_s = sh_args ? w_.shared[2].scales : nullptr;
  // Multi-token batches (a speculative verify) run their slots in
  // expert order so an expert two rows share is read from DRAM once (see
  // launch_moe_slot_order). EXL3 tiles whole runs. Pair kernels share the
  // weight loads and expansion across two consecutive slots of a run.
  // The three-route draft needs a longer batch to amortize pairing.
  MoePairKernel pair_kernel = nullptr;
  const bool warp_nvfp4 = warp_packed_nvfp4();
  if (fp4 && !tiled_mxfp4_ && !slot_shared && tokens >= 2) {
    const int group = fp4_group_of(w_);
    if (warp_nvfp4)
      pair_kernel = select_nvfp4_warp_pairs(H, I_r, K);
    else if (group == kFp4Group || (K == 6 && E == 384) || (K == 3 && E == 128 && tokens >= 20))
      pair_kernel = select_moe_fp4_pairs(tokens, K, H, I_r, group);
  } else if (packq && !slot_shared && !w_.routed_hadamard32()) {
    const auto& gate = w_.experts_packed[0];
    pair_kernel = select_moe_int4_pairs(tokens, K, H, I_r, gate.bits, gate.scale_fmt);
  }
  const int32_t* order = nullptr;
  const int32_t* runs = nullptr;
  // ... and the shared expert's slots run beside the first routed ones
  // (one token included: its shared slot would be the launch's tail too),
  // except in the EXL3 chain, whose run form wants them adjacent.
  const bool shared_early = cfg_.shared_slots_early && slot_shared && !exl3;
  // Mixed346 keeps the same pairs across the intervening quantization.
  const bool m346_pairs = shared_early && packq && w_.routed_activation_int8() && tokens >= 4 &&
                          Mixed346Pairs::supports(H, I_r, I_s, K);
  if (tiled_mxfp4_) {
    if (slot_shared) throw std::logic_error("MoeLayer: tiled MXFP4 needs a separate shared expert");
  } else if (pair_kernel || m346_pairs) {
    launch_moe_pair_order(d_ids_, d_slot_order_, d_slot_runs_, tokens, K, E, positions, stream, m346_pairs);
    order = d_slot_runs_;
  } else if (hints) {
    if (!exl3 || slot_shared || K != 8 || E != 256 || tokens > 8)
      throw std::invalid_argument("GLM priority order needs routed-only EXL3 slots");
    glm_priority_order(d_ids_, d_slot_order_, d_slot_runs_, tokens, positions, hints, stream);
    order = d_slot_order_;
    runs = d_slot_runs_;
  } else if (tokens > 1 || shared_early || positions) {
    launch_moe_slot_order(d_ids_, d_slot_order_, slots, K, E, stream, shared_early,
                          exl3 ? d_slot_runs_ : nullptr, positions);
    order = d_slot_order_;
    if (exl3) runs = d_slot_runs_;
  }
  // Expert order keeps shared slots last, including in the identity
  // order for one token. When the shared expert runs separately, FP4
  // and FP8 only need blocks for the routed prefix.
  const int live_slots = slot_shared ? slots : tokens * K;
  // Gate + up + swiglu in one launch (bit-identical to the three-launch
  // chain — see the launcher). Per-slot bounds are consumed downstream
  // (the down GEMV reads only k=I_s of the shared slot).
  // The shared slot's gate/up k and down n (0: no shared slot — its blocks
  // find n == 0 and return).
  const int K_s = slot_shared ? H : 0;
  const int N_s = slot_shared ? H : 0;
  if (tiled_mxfp4_) {
    const auto* packed = tiled_scales_ && table_slot >= 0 ? tiled_scales_ + table_slot * kFlashScaleBytesPerLayer : nullptr;
    launch_mxfp4_tiled(hidden, d_ids_, positions, table, d_slot_act_, d_slot_down_, d_hidden_rot_, tokens,
                        K, cfg_.swiglu_limit, stream, packed);
  } else if (pair_kernel) {
    pair_kernel(hidden, d_ids_, order, table, d_slot_act_, d_slot_down_, d_tile_counter_,
                tokens, cfg_.swiglu_limit, stream);
  } else if (warp_nvfp4) {
    launch_nvfp4_warp_slots(hidden, d_ids_, order, table, d_slot_act_, d_slot_down_, d_tile_counter_,
                            tokens, I_r, cfg_.swiglu_limit, stream);
  } else if (exl3) {
    // The EXL3 chain (kernels/exl3_gemv.hpp): the token rows rotated once
    // per slot by its expert's gate and up suh, gate + up + SwiGLU per
    // slot, the SwiGLU rows rotated by the down suh, the down projection;
    // the shared expert is view-table entry E (an EXL3 triple) at its own
    // widths. The rotation copies are the layer's (d_xh_*), sized for the
    // decode slots. (Rotating inside the slot kernels' stages instead was
    // measured 2026-10-23: 30-50 % slower kernels; the plan's §7.)
    const int rb = exl3_bits;
    const int sb = has_shared() ? w_.shared_exl3[0].bits : rb;
    const int I_x = std::max(I_r, I_s);
    // A fused gate_up file has a single input rotation. Geometry
    // validation checks every expert before the two views can alias.
    const bool tied = !has_shared() && w_.experts_exl3[0].suh == w_.experts_exl3[1].suh;
    launch_exl3_moe_rotate_slots(hidden, static_cast<size_t>(H), d_ids_, order, table, slots, K, H, E * 3, I_s, 0,
                                 d_xh_g_, tied ? nullptr : d_xh_u_, static_cast<size_t>(H), stream);
    launch_exl3_moe_slot_gate_up_swiglu(d_xh_g_, tied ? d_xh_g_ : d_xh_u_, static_cast<size_t>(H), d_ids_, order, runs, table, I_x, H,
                                        rb, sb, d_slot_act_, static_cast<int>(cfg_.inter), slots, K,
                                        cfg_.swiglu_limit, E * 3, I_s, stream);
    launch_exl3_moe_rotate_slots(d_slot_act_, static_cast<size_t>(cfg_.inter), d_ids_, order, table, slots, K, I_x,
                                 E * 3, I_s, 2, d_xh_d_, nullptr, static_cast<size_t>(cfg_.inter), stream);
    const int db = exl3_fractional(rb) ? w_.experts_exl3[2].bits : rb;
    launch_exl3_moe_slot_down(d_xh_d_, static_cast<size_t>(cfg_.inter), d_ids_, order, runs, table, H, db, has_shared() ? sb : db,
                              d_slot_down_, H, slots, K, E * 3, I_s, stream);
  } else if (packq) {
    // The packed table: the shared expert (int8) is view-table entry E,
    // read at the routed K; no launch-argument matrices.
    const int rb = w_.experts_packed[0].bits;
    const int rsf = w_.experts_packed[0].scale_fmt;
    const int sb = slot_shared ? w_.shared_packed[0].bits : 0;
    const int sbase = slot_shared ? E * 3 : -1;
    // The NF4I8 checkpoint's H32 rotation (kernels/hadamard32.cu), once
    // per token row: the routed slots stage the rotated rows (the shared
    // slot the plain ones), and the routed slots' SwiGLU rows are rotated
    // in place before the down projection (slot t * (K + 1) + K, the
    // shared one, skipped) — not per block inside the slot kernels, whose
    // 64 blocks a slot would each repeat the row's rotation.
    const bool rot = w_.routed_hadamard32();
    if (w_.routed_activation_int8()) {
      // The Mixed346 layer (kernels/hadamard32.cu): the token rows rotated
      // and quantized once per step into the code / scale copies the
      // converted experts' slots read (the shared slot and an existing
      // expert's slots read `hidden`); the SwiGLU rows likewise before the
      // down projection, the shared slot's row (t * (K + 1) + K) skipped
      // and every bf16 row kept as written.
      if (!hidden_codes_ready_)
        launch_hadamard32_quant_int8_rows(hidden, static_cast<size_t>(H), d_hidden_q_, static_cast<size_t>(H),
                                          d_hidden_qs_, static_cast<size_t>(H / 128), tokens, H, 0, stream);
      hidden_codes_ready_ = false;
      launch_moe_slot_gate_up_swiglu_m346(hidden, H, d_hidden_q_, static_cast<size_t>(H), d_hidden_qs_,
                                          static_cast<size_t>(H / 128), d_ids_, order, table, I_r, H, I_s,
                                          d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream, sbase, m346_pairs);
      launch_hadamard32_quant_int8_rows(d_slot_act_, static_cast<size_t>(I_r), d_act_q_, static_cast<size_t>(I_r),
                                        d_act_qs_, static_cast<size_t>(I_r / 128), slots, I_r, K + 1, stream);
      launch_moe_slot_down_m346(d_slot_act_, I_r, d_act_q_, static_cast<size_t>(I_r), d_act_qs_,
                                static_cast<size_t>(I_r / 128), d_ids_, order, table, H, I_r, N_s, d_slot_down_, H,
                                slots, K, stream, sbase, m346_pairs);
    } else {
    if (rot)
      launch_hadamard32_rows(hidden, static_cast<size_t>(H), d_hidden_rot_, static_cast<size_t>(H),
                             tokens, H, stream);
    launch_moe_slot_gate_up_swiglu_packq(hidden, H, d_ids_, order, table, I_r, H, rb, I_s, sb,
                                         d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream,
                                         sbase, rsf, rot ? d_hidden_rot_ : nullptr);
    if (rot)
      launch_hadamard32_rows_skip(d_slot_act_, static_cast<size_t>(I_r), d_slot_act_,
                                  static_cast<size_t>(I_r), slots, I_r, K + 1, stream);
    launch_moe_slot_down_packq(d_slot_act_, I_r, d_ids_, order, table, H, I_r, rb, N_s, sb,
                               d_slot_down_, H, slots, K, stream, sbase, rsf);
    }
  } else if (fp4 || mixed) {
    // Each phase on its projections' format (the per-projection form,
    // docs/flint_plan.md D2): a uniform gate/up pair on its kernel, a
    // mixed pair on the mixed kernel; the down projection on its own.
    const int fp4_group = fp4_group_of(w_);
    const bool gate_fp4 = w_.fp4_of(0), up_fp4 = w_.fp4_of(1), down_fp4 = w_.fp4_of(2);
    if (gate_fp4 && up_fp4) {
      launch_moe_slot_gate_up_swiglu_fp4(
          hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
          sh_up_p, sh_up_s, d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, stream,
          shared_view_base, fp4_group, sh_rs, sh_cs, /*streaming=*/kSlotStreamingAtOneRow && tokens == 1 && slot_shared,
          live_slots);
    } else if (!gate_fp4 && !up_fp4) {
      launch_moe_slot_gate_up_swiglu(
          hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
          sh_up_p, sh_up_s, d_slot_act_, I_r, live_slots, K, cfg_.swiglu_limit, stream, sh_rs,
          sh_cs);
    } else {
      launch_moe_slot_gate_up_swiglu_mixed(hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
                                           sh_up_p, sh_up_s, d_slot_act_, I_r, slots, K, cfg_.swiglu_limit, gate_fp4,
                                           fp4_group, stream, sh_rs, sh_cs);
    }
    if (down_fp4)
      launch_moe_slot_down_fp4(d_slot_act_, I_r, d_ids_, order, table, H, I_r, N_s,
                               I_s, sh_down_p, sh_down_s, d_slot_down_, H, slots, K,
                               stream, shared_view_base, fp4_group, sh_rs, sh_cs, d_tile_counter_, live_slots);
    else
      launch_moe_slot_down(d_slot_act_, I_r, d_ids_, order, table, H, I_r, N_s,
                           I_s, sh_down_p, sh_down_s, d_slot_down_, H, live_slots, K,
                           stream, sh_rs, sh_cs);
  } else {
    launch_moe_slot_gate_up_swiglu(
        hidden, H, d_ids_, order, table, I_r, H, I_s, K_s, sh_gate_p, sh_gate_s,
        sh_up_p, sh_up_s, d_slot_act_, I_r, live_slots, K, cfg_.swiglu_limit, stream, sh_rs,
        sh_cs);
    launch_moe_slot_down(d_slot_act_, I_r, d_ids_, order, table, H, I_r, N_s,
                         I_s, sh_down_p, sh_down_s, d_slot_down_, H, live_slots, K,
                         stream, sh_rs, sh_cs);
  }
  if (shared_aside) DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_join_));
  if (shared_lane) DGPP_CUDA_OK(cudaStreamWaitEvent(stream, sh_lane_join_));
  if (with_shared)
    launch_moe_slot_accum(out_bf16, d_slot_down_, d_weights_, tokens, H, K, stream, positions);
  else if (accumulate)
    launch_moe_slot_accum_routed_f32(out_f32, d_slot_down_, d_weights_, tokens, H,
                                     K, stream, positions);
  // else: the consumer folds the accumulation from decode_slot_down() /
  // decode_weights() (the Qwen shared tail, 2026-09-29).
}

}  // namespace dgpp
