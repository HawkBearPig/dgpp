#pragma once
// Amazon Ergo's layer pieces (docs/ergo_plan.md §4): shape-specific
// scratch, the weights passed per call, fixed decode grids (capturable).
// Every projection is an EXL3 matrix on the streaming GEMM
// (kernels/exl3_gemv.hpp); a rank computes its slice and the model folds
// the partial across ranks.
//
//   ErgoAttentionLayer  the fused [Q | K | V] projection with fp32 output,
//                       the finish (kernels/ergo.hpp: the Linear's
//                       rounding, the per-head q / k RMSNorm, the rotary
//                       embedding on the sliding layers, the cache
//                       append), the grouped-query attention over the
//                       row's visible range (kernels/sink_attn.hpp at 128
//                       wide heads with no sink: split-KV partials and a
//                       combine on decode rows, the query-tiled tensor-core
//                       form on prefill rows), the output projection
//   ErgoDenseMlp        the dense layers' down(relu(up(x))^2)
//   ErgoMoeLayer        the sigmoid router, then per route its expert's
//                       down(relu(up(x))^2) as ONE ROW PER ROUTE (the
//                       shared expert a ninth route): the model folds the
//                       rows across ranks, and the combine normalizes each
//                       with its expert's scale before the weighted sum
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "common/paged_attention_rows.hpp"
#include "kernels/exl3_moe_policy.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/l2_prefetch.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/loader.hpp"
#include "models/window_cache.hpp"

namespace dgpp {

// The EXL3 streaming GEMM's workspace (kernels/exl3_gemv.hpp): zeroed once
// at allocation, one stream at a time, shared by every dense site of a
// model.
struct ErgoGemmWorkspace {
  void* ws = nullptr;
  size_t bytes = 0;
};

using ErgoAttnRows = PagedAttentionRows;

// A decode walk's prefetch windows inside the attention layer: ranges the
// chain reads later, issued where a kernel that no longer waits on memory
// is about to run. Each is issued once per layer, whatever parts the rows
// split into.
struct ErgoWindow {
  static constexpr int kRanges = 6;
  const void* ptr[kRanges] = {};
  size_t bytes[kRanges] = {};
  int count = 0;
  size_t budget = 0;
  PrefetchRate rate = PrefetchRate::Light;
  bool issued = false;
  void add(const void* p, size_t n) {
    if (p == nullptr || n == 0 || count >= kRanges) return;
    ptr[count] = p;
    bytes[count++] = n;
  }
};
struct ErgoAttnWindows {
  ErgoWindow beside_qkv;        // opened before the fused projection: as much of the output projection as the
                                // cache holds beside that projection's own matrix
  ErgoWindow beside_attention;  // opened behind the fused projection: the rest of the output projection
  ErgoWindow beside_output;     // opened before the output projection: what follows the layer's fold
};

class ErgoAttentionLayer {
 public:
  // decode_rows: the most rows a decode enqueue carries; n_split_decode:
  // the split-KV geometry of a full layer's decode rows (a sliding layer's
  // rows split at most per 32-token tile of the window).
  ErgoAttentionLayer(const ErgoConfig& cfg, int local_heads, int local_kv_heads, const ErgoGemmWorkspace& gemm,
                     int max_tokens, int decode_rows, int n_split_decode);
  ~ErgoAttentionLayer();
  ErgoAttentionLayer(const ErgoAttentionLayer&) = delete;
  ErgoAttentionLayer& operator=(const ErgoAttentionLayer&) = delete;

  // out[T, hidden] = wo(attention(x[T, hidden])), a partial at world > 1.
  // The K/V of every row is appended to `cache` at its position. rope: the
  // walk's rotary table [T, 128] (read on the sliding layers).
  // windows: a decode walk's prefetch windows (null: none).
  // A prefill walk of more than kWalkRows rows goes through in parts of
  // that many: a part's rows are in the caches before the next part reads
  // them, so the layer's scratch and a sliding layer's ring hold a part,
  // whatever the chunk.
  static constexpr int kWalkRows = 1024;
  static int walk_rows(int max_tokens) { return max_tokens < walk_rows_setting_ ? max_tokens : walk_rows_setting_; }
  static void set_walk_rows(int rows);  // a test's part; set before a model is built
  void enqueue(const ErgoAttnResident& w, const uint16_t* x, int tokens, const ErgoAttnRows& rows,
               const KvCache& cache, const float* rope, uint16_t* out, cudaStream_t stream,
               ErgoAttnWindows* windows = nullptr);
  // The walk's prefetcher (null: none), for the windows.
  void set_prefetcher(WeightPrefetcher* prefetch) { prefetch_ = prefetch; }

  static size_t scratch_bytes(const ErgoConfig& cfg, int local_heads, int local_kv_heads, int max_tokens,
                              int decode_rows, int n_split_decode);
  static constexpr int default_decode_splits() { return 32; }
  int decode_splits(bool sliding) const;
  // engine.decode_attention_runs: a full-attention layer takes a request's
  // decode rows through its keys together (kernels/sink_attn_rows.cu). Off:
  // every row walks them alone.
  static void set_decode_runs(bool on) { decode_runs_ = on; }
  static bool decode_runs() { return decode_runs_; }

 private:
  inline static bool decode_runs_ = true;
  WeightPrefetcher* prefetch_ = nullptr;
  void issue(ErgoWindow& w, cudaStream_t stream);
  int hidden_, lh_, lkv_, max_tokens_, decode_rows_, n_split_, window_;
  float eps_, scale_;
  ErgoGemmWorkspace g_;
  int64_t qkv_cols_ = 0;
  size_t part_rows_ = 0;
  inline static int walk_rows_setting_ = kWalkRows;
  float* qkv_ = nullptr;   // [M, qkv_cols] fp32
  uint16_t* q_ = nullptr;  // [M, lh * 128] bf16
  uint16_t* o_ = nullptr;  // [M, lh * 128] bf16
  float* m_ws_ = nullptr;  // [part_rows, lh]
  float* l_ws_ = nullptr;
  float* c_ws_ = nullptr;  // [part_rows, lh, 128]
};

class ErgoDenseMlp {
 public:
  ErgoDenseMlp(const ErgoConfig& cfg, int64_t local_inter, const ErgoGemmWorkspace& gemm, int max_tokens);
  ~ErgoDenseMlp();
  ErgoDenseMlp(const ErgoDenseMlp&) = delete;
  ErgoDenseMlp& operator=(const ErgoDenseMlp&) = delete;
  // out[T, hidden] = down(bf16(max(bf16(up(x)), 0)^2)), a partial at world > 1.
  void enqueue(const ErgoDenseResident& w, const uint16_t* x, int tokens, uint16_t* out, cudaStream_t stream);
  static size_t scratch_bytes(int64_t local_inter, int max_tokens);

 private:
  int hidden_, max_tokens_;
  int64_t inter_;
  ErgoGemmWorkspace g_;
  uint16_t* up_ = nullptr;   // [M, I]
  uint16_t* act_ = nullptr;  // [M, I]
};

class ErgoMoeLayer {
 public:
  // The slot launches take up to kGroupTokens token rows each (the run
  // tiles' bound); a longer batch runs group after group.
  static constexpr int kGroupTokens = 64;
  // The exchange's grouped form gives a block of the wide form
  // (kExl3MoeWideGroupRows rows against one pass over the expert's matrix)
  // to a segment that still holds at least this many rows, and blocks of
  // kExl3MoeGroupRows to the rest. 0: no wide blocks. Set before a model is built.
  static constexpr int kWideMinRows = Exl3MoePolicy::kDefaultWideMinRows;  // one more than a 64-row block holds
  static void set_wide_min_rows(int rows);
  // Between drained graph captures. Leaves slot, batch and workspace sizes fixed.
  void set_exl3_policy(Exl3MoePolicy policy);
  // The rows that form rotates and multiplies at a time: a chunk of 1,024
  // tokens in one batch, a longer one in several through the same buffer.
  static constexpr int kExchangeBatchRows = 8192;
  static void set_exchange_batch_rows(int rows);
  ErgoMoeLayer(const ErgoConfig& cfg, const ErgoLocalGeometry& geo, int max_tokens);
  ~ErgoMoeLayer();
  ErgoMoeLayer(const ErgoMoeLayer&) = delete;
  ErgoMoeLayer& operator=(const ErgoMoeLayer&) = delete;

  // A layer's expert-view table: three entries per expert (the second the
  // up matrix, the third the down matrix), the shared expert's triple last.
  static size_t view_entries(int experts) { return (static_cast<size_t>(experts) + 1) * 3; }
  static void fill_views(const ErgoMoeResident& w, int experts, MoeExpertView* table);

  // routes[T * (top_k + 1), hidden] bf16, every route's row (partials at
  // world > 1). Up to kGroupTokens rows take the slot layout: row t's routed
  // experts' outputs in ascending expert order, then its shared expert's. A
  // longer batch (a prefill chunk) takes the grouped layout: the routes
  // sorted by expert so each expert's matrices stream once for all of its
  // rows, then the shared expert's rows in token order. Every rank orders
  // the rows alike (the routes are a function of the same input), so a fold
  // sums like with like, and enqueue_combine reads either layout. The
  // grouped form waits on the stream once (the longest segment sizes its
  // launches). The routes are left in ids() / weights().
  void enqueue_routes(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x, int tokens,
                      uint16_t* routes, cudaStream_t stream, const int64_t* positions = nullptr);
  // out[T, hidden] bf16 from the folded rows (kernels/ergo.hpp's combine).
  // `listed` (nullable): only the `tokens` token rows it names are combined,
  // each at its own row of routes and out.
  void enqueue_combine(const ErgoMoeResident& w, const uint16_t* routes, int tokens, uint16_t* out,
                       cudaStream_t stream, const int32_t* listed = nullptr, const int64_t* positions = nullptr, int first = 0);

  // Expert-parallel form: compute only locally-owned routed experts (whole
  // intermediate) and the TP-sliced shared expert, apply local per-expert
  // RMSNorm + weighted accumulate into ep_buf[0 .. tokens), and place the
  // shared partial in ep_buf[tokens .. 2 * tokens). `routes` is scratch of
  // at least max(tokens * top_k, min(tokens, kGroupTokens) * (top_k + 1))
  // rows of `hidden` bf16s. CUDA-graph capturable for tokens <= kGroupTokens.
  void enqueue_ep_partials(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x, int tokens,
                           uint16_t* routes, uint16_t* ep_buf, cudaStream_t stream,
                           const int64_t* positions = nullptr);
  // Post-fold finish for EP: normalize folded shared rows with shared_scale
  // and add to folded routed rows into out[tokens, hidden].
  void enqueue_ep_finish(const ErgoMoeResident& w, const uint16_t* ep_buf, int tokens, uint16_t* out,
                         cudaStream_t stream, const int64_t* positions = nullptr);
  const int32_t* ids() const { return d_ids_; }
  const float* weights() const { return d_weights_; }
  int routes_per_token() const { return router_.top_k + 1; }

  // ---- the activation exchange (ErgoPlacement::down_by_rows, world > 1) -------
  // The down projections are the rank's output rows, so a route's row needs
  // the whole activation: the ranks gather their activation pieces, each
  // computes its columns of every route row, they gather those rows' sums
  // of squares, each normalizes and combines its own columns, and the model
  // gathers the columns. Three steps around the model's three gathers. A
  // gather's buffer holds per-rank units, a token's at unit(r, t) = units ?
  // units[r * max_tokens + t] : r * tokens + t (kernels/ergo.hpp).
  bool exchanges_activations() const { return gather_; }
  // The gathers' units are one size on every rank (ErgoExchangeLayout); a
  // rank's own pieces and columns may be smaller.
  int act_unit_elems() const { return xl_.act_unit; }
  int square_unit_elems() const;
  int out_cols() const { return out_loc_; }
  int out_unit_elems() const { return xl_.out_unit; }
  const ErgoExchangeLayout& exchange_layout() const { return xl_; }
  // The grouped form of the exchange rotates and multiplies its rows a
  // batch at a time.
  static int exchange_batch_rows(int max_tokens, int top_k);
  static size_t exchange_row_elems(const ErgoConfig& cfg);
  // 1. The router, the up projections and the squared ReLU: this rank's
  //    activation pieces into its units of act_wire. routes: the route
  //    rows' buffer of step 2 (a closed single row's rows are zeroed here).
  void enqueue_up_pieces(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x, int tokens,
                         uint16_t* act_wire, const int32_t* act_units, uint16_t* routes, cudaStream_t stream,
                         const int64_t* positions = nullptr);
  // 2. Behind the activations' gather: the down projections over the whole
  //    rows into routes [T * (top_k + 1), out_cols] (the slot layout), and
  //    each row's sum of squares into this rank's run of `squares`.
  void enqueue_down_cols(const ErgoMoeResident& w, const MoeExpertView* views, int tokens, const uint16_t* act_wire,
                         const int32_t* act_units, uint16_t* routes, uint16_t* squares, cudaStream_t stream,
                         const int64_t* positions = nullptr);
  // 3. Behind the squares' gather: the combine over this rank's columns
  //    into its units of out_wire (out_cols values a token).
  void enqueue_combine_cols(const ErgoMoeResident& w, const uint16_t* routes, const uint16_t* squares, int tokens,
                            uint16_t* out_wire, const int32_t* out_units, cudaStream_t stream,
                            const int64_t* positions = nullptr);

  static size_t scratch_bytes(const ErgoConfig& cfg, const ErgoLocalGeometry& geo, int max_tokens);

 private:
  bool contiguous_tp4(const int32_t* units) const {
    return world_ == 4 && !units && router_.top_k == 8 && inter_full_ == 4096 && shared_full_ == 8192 &&
           inter_loc_ == 1024 && shared_loc_ == 2048;
  }
  MoeConfig router_;
  int hidden_, max_tokens_;
  int inter_max_;  // the widest intermediate slice: the act rows' stride
  float eps_;
  int32_t* d_ids_ = nullptr;       // [M, top_k]
  float* d_weights_ = nullptr;     // [M, top_k]
  float* d_scores_ = nullptr;      // [M, experts]
  float* d_biased_ = nullptr;      // [M, experts]
  float* d_rnorm_ = nullptr;       // [M, top_k + 1]: the combine's row normalizers
  int* d_counters_ = nullptr;      // [M], zero at rest
  int32_t* d_order1_ = nullptr;    // [top_k + 1]: a single row's order, its shared expert first
  int32_t* d_order_ = nullptr;     // [group slots]
  int32_t* d_runs_ = nullptr;      // [group slots + run groups]
  uint16_t* d_xh_up_ = nullptr;    // [group slots, hidden] fp16
  uint16_t* d_act_ = nullptr;      // [group slots, inter_max] bf16
  uint16_t* d_xh_down_ = nullptr;  // [group slots, inter_max] fp16
  // The grouped form's state (allocated when max_tokens exceeds a group).
  void enqueue_routes_grouped(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x, int tokens,
                              uint16_t* routes, cudaStream_t stream, const int64_t* positions = nullptr);
  void enqueue_ep_partials_grouped(const ErgoMoeResident& w, const MoeExpertView* views, const uint16_t* x, int tokens,
                                   uint16_t* routes, uint16_t* ep_buf, cudaStream_t stream,
                                   const int64_t* positions = nullptr);
  bool grouped_ = false;           // the layout the last enqueue_routes left in `routes`
  int32_t* d_rows_ = nullptr;      // [M * (top_k + 1)]: gathered row -> token
  int32_t* d_slot_row_ = nullptr;  // [M * top_k]: slot -> gathered row
  int32_t* d_out_row_ = nullptr;   // [M * (top_k + 1)]: gathered row -> its row in the slot layout
  MoeSegment* d_segs_ = nullptr;   // [experts + 1]
  MoeSegment* h_segs_ = nullptr;   // pinned: the segment table read back
  // The routed segments cut into the grouped product's 64-row groups, built
  // on the host from h_segs_: the routed launches' table.
  MoeSegment* d_sub_ = nullptr;    // [experts + M * top_k / 64 + 1]
  MoeSegment* h_sub_ = nullptr;    // pinned
  inline static int wide_min_setting_ = kWideMinRows;
  inline static int exchange_batch_rows_setting_ = kExchangeBatchRows;
  Exl3MoePolicy exl3_;
  int shared_block_rows(int rows) const;
  uint16_t* d_gather_ = nullptr;   // [M * (top_k + 1), hidden]: the gathered rows, rotated in place
  uint16_t* d_gact_ = nullptr;     // [M * (top_k + 1), inter_max]: the activations, rotated in place
  // The activation exchange's state. The pieces are the rank's slices of
  // the intermediate widths (inter_loc_, shared_loc_); the down matrices
  // take the whole widths (inter_full_, shared_full_) and write out_loc_
  // columns.
  bool gather_ = false;
  int world_ = 1, rank_ = 0;
  int inter_loc_ = 0, shared_loc_ = 0, inter_full_ = 0, shared_full_ = 0, out_loc_ = 0,
      out_begin_ = 0;
  ErgoExchangeLayout xl_;
  const int32_t* step_order_ = nullptr;  // the slot form's order and runs of the step in hand
  const int32_t* step_runs_ = nullptr;
  int n_sub_ = 0;                        // the grouped form's routed sub-segments of the step in hand
  int32_t* d_act_row_ = nullptr;   // [M * (top_k + 1)]: gathered row -> its piece's row in this rank's units
  // The exchange's grouped form: d_gather_ is one batch's rotated rows
  // [batch_rows_, the widest of hidden, inter_full and shared_full], on the
  // up side and then on the down side.
  struct ExchangeBatch {
    int first = 0;             // sub-segments d_sub_[first, first + narrow + wide):
    int narrow = 0, wide = 0;  // the 64-row blocks' then the wide blocks'
    int row0 = 0;              // their first row
  };
  int batch_rows_ = 0;
  std::vector<ExchangeBatch> batches_;  // the step in hand's routed batches
  std::vector<MoeSegment> narrow_, wide_;  // a batch being built
  int n_shared_sub_ = 0;                // and its shared pieces, d_sub_[n_sub_, n_sub_ + n_shared_sub_)
};

}  // namespace dgpp
