#pragma once
// Amazon Ergo's row kernels (docs/ergo_plan.md §4): the pieces of
// ErgoDecoderLayer between the projections, in the reference's arithmetic
// (transformers 5.25 models/ergo/modeling_ergo.py). The residual stream is
// fp32 and the branches are bf16:
//
//   norm        x = bf16(h * rsqrt(mean(h^2) + eps) * w)             (ErgoRMSNorm into a branch)
//   merge       h = gb * (b * rsqrt(mean(b^2) + eps) * w) + gr * h   (the post-branch norm of the
//               bf16 branch output b, then ErgoResidualGate with its two multipliers)
//   qkv finish  per head: bf16 of the fused projection's fp32 dot (the Linear's rounding), the
//               per-head RMSNorm on q and k with fp32 weights and one rounding, the rotary
//               embedding on adjacent pairs (2i, 2i + 1) in fp32 with one rounding, q to a bf16
//               buffer and k / v appended to the layer's paged cache
//   rotary      cos / sin of pos * inv_freq with float64 angles, narrowed to fp32
//   relu2       bf16(relu(x)^2), a NaN kept                           (the dense MLP's activation)
//   combine     per token: each route's row y_j normalized with its expert's scale,
//               z_j = bf16(y_j * rsqrt(mean(y_j^2) + eps) * scale[e_j]); the weighted sum in fp32
//               in ascending expert order with bf16-rounded weights, rounded to bf16; the shared
//               expert's row normalized with its own scale; out = bf16(routed + shared)
//   embedding   the fp32 rows of the fed tokens, or (a vocabulary-sharded table) the rank's rows
//               as three bf16 terms whose fp32 sum is the value, and their merge after the fold
//
// Every mean's sum has a fixed order (a thread's elements in ascending
// order, the threads of a warp in a shuffle tree, the warps in ascending
// order), so a row's result does not depend on the rows beside it. Every
// kernel is capturable and waits on its programmatic dependency first.
// Rows with pos < 0 are padding where a position is taken: they write no
// cache row.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {

struct MoeExpertView;

constexpr int kErgoHeadDim = 128;
// At width 8192 keep the row in registers. For small batches, launching
// the next norm separately is faster than a second reduction in the merge.
constexpr int kErgoFusedNormMinRows = 128;

void ergo_norm_bf16(const float* h, const float* weight, uint16_t* x, int rows, int hidden, float eps,
                    cudaStream_t stream);

// branch: bf16 rows of `hidden` at branch_stride elements.
// Passing next_weight and next also computes the following input norm.
void ergo_branch_merge(const uint16_t* branch, size_t branch_stride, const float* weight, const float* gate_branch,
                       const float* gate_residual, float* h, int rows, int hidden, float eps, cudaStream_t stream,
                       const float* next_weight = nullptr, uint16_t* next = nullptr);

// The four equal 2048-column runs of an 8192-wide branch, read directly
// from the all-gather. Units are rank-major or indexed as in ergo_place_cols.
void ergo_branch_merge_cols4(const uint16_t* wire, const int32_t* units, int unit_stride, const float* weight,
                             const float* gate_branch, const float* gate_residual, float* h, int rows, float eps,
                             cudaStream_t stream);

// inv_freq: fp32 [64], the reference's table (ergo_rope_inv_freq). out:
// fp32 [rows, 128], pair i of a row at [2 i] (cos) and [2 i + 1] (sin).
void ergo_rope_inv_freq(double theta, float* inv_freq);
void ergo_rope_table(const int64_t* pos, const float* inv_freq, float* out, int rows, cudaStream_t stream);

// The fused projection's fp32 rows qkv [rows, qkv_stride], heads in [Q
// (local_heads) | K (kv_heads) | V (kv_heads)] order, 128 wide each.
// q_norm / k_norm: fp32 [128]. rope: the rows' table (null: no rotary
// embedding). q_out: bf16 rows of local_heads x 128 at q_stride. The k and
// v heads go to the cache rows of (req_ids[r], pos[r]) through the block
// table: k_cache / v_cache bf16 [slots, kv_heads * 128], or with the scale
// planes k_scale / v_scale (fp32 [slots, kv_heads], both or neither) the fp8
// row form of kernels/latent_format.hpp: a head row's e4m3 codes at the same
// address, one byte an element, and its scale absmax / 448. The codes are
// those of the row the bf16 cache would hold.
struct ErgoQkvFinish {
  const float* qkv = nullptr;
  int64_t qkv_stride = 0;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* rope = nullptr;
  float eps = 1e-12f;
  const int32_t* req_ids = nullptr;
  const int64_t* pos = nullptr;
  int rows = 0;
  int local_heads = 0;
  int kv_heads = 0;
  const int32_t* block_tables = nullptr;
  int blocks_per_request = 0;
  int block_tokens = 0;
  uint16_t* q_out = nullptr;
  int64_t q_stride = 0;
  uint16_t* k_cache = nullptr;
  uint16_t* v_cache = nullptr;
  float* k_scale = nullptr;
  float* v_scale = nullptr;
};
void ergo_qkv_finish(const ErgoQkvFinish& a, cudaStream_t stream);

void ergo_relu2_bf16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t stream);
// The same in place over the first `width` elements of `rows` rows at
// `stride` (a buffer whose rows are wider than the matrix that wrote them).
void ergo_relu2_rows_bf16(uint16_t* buf, size_t stride, int rows, int width, cudaStream_t stream);

// y: bf16 [rows * (top_k + 1), hidden] in the slot layout (row t's routes
// j < top_k, then its shared expert). ids int32 [rows, top_k] ascending,
// weights fp32 [rows, top_k] (rounded to bf16 here, as the reference rounds
// them). expert_scale fp32 [experts, hidden], shared_scale fp32 [hidden].
// out: bf16 [rows, hidden].
// slot_row (nullable): the grouped layout. Row t's route j is row
// slot_row[t * top_k + j] of y and its shared expert's row is row
// shared_row0 + t, in place of the slot layout's rows.
// rnorm: scratch, fp32 [rows * (top_k + 1)] (every route row's normalizer).
// tokens (nullable): the launch combines only the `rows` token rows it
// lists, each at its own row of y, ids, weights and out. The rows it does
// not list are left alone.
void ergo_moe_combine(const uint16_t* y, const int32_t* ids, const float* weights, const float* expert_scale,
                      const float* shared_scale, uint16_t* out, float* rnorm, int rows, int hidden, int top_k,
                      float eps, cudaStream_t stream, const int32_t* slot_row = nullptr, int shared_row0 = 0,
                      const int32_t* tokens = nullptr, const int64_t* positions = nullptr);

// ---- the activation exchange (models/ergo/loader.hpp, ErgoPlacement) --------
// With the down projections sliced by output rows a rank computes its
// columns of every route's row from the whole activation, so the ranks
// exchange three things a layer, each as an all-gather of per-rank units: a
// token's activation pieces, the sums of squares of its route rows over a
// rank's columns, and its combined output columns. A token's unit of rank
// r is unit(r, t) = units ? units[r * unit_stride + t] : r * tokens + t
// (the contiguous layout: world runs of `tokens` units).
//
// An activation unit holds a token's routed pieces, routed_piece values
// each, then its shared piece (shared_piece values).
inline int ergo_act_unit_elems(int top_k, int routed_piece, int shared_piece) {
  return top_k * routed_piece + shared_piece;
}
// A token's sums of squares: four bf16 a route row, the bytes of the fp32
// sum as the integers 0 to 255, low byte first. A byte is exact as a bf16
// through a gather and through a fold in which the other ranks hold zeros.
inline int ergo_square_unit_elems(int top_k) { return ((top_k + 1) * 4 + 7) / 8 * 8; }

// Lossless four-rank bulk gather of squared ReLU outputs. Eight local
// tokens share a packet. Masks and offsets are opaque bytes, so only
// a copy-only all-gather may transport them. A nonzero overflow flag
// on any rank requires the original dense gather on every rank.
constexpr int kErgoActWidth = 10240;
constexpr int kErgoPacketRows = 8;
constexpr int kErgoPacketElems = 32768;
// Eight BF16 scratch words. Rank r writes its largest required packet
// width at 2*r, rounded up to 128 words, or a value above the limit.
// All ranks must use the same width and leave the source intact between
// this count and pack. Wire and votes need 16 and 4 byte alignment.
void ergo_packet_size(const uint16_t* wire, const int32_t* units, uint16_t* votes, int stride, int rows,
                      int rank, cudaStream_t stream);
// Scratch holds 8 BF16 flags followed by one uint32 counter per packet.
// Pack leaves source intact. Unpack writes only other ranks' pieces.
void ergo_sparse_pack(const uint16_t* wire, const int32_t* units, uint16_t* packets, const int32_t* packet_units,
                      int packet_count, uint16_t* scratch, int stride, int rows, int rank, cudaStream_t stream,
                      int packet_elems = kErgoPacketElems);
void ergo_sparse_unpack(const uint16_t* packets, const int32_t* packet_units, uint16_t* wire, const int32_t* units,
                        int stride, int rows, int rank, cudaStream_t stream, int packet_elems = kErgoPacketElems);

// Rotate the gathered down inputs for TP4's contiguous rank runs. Each
// token has eight 4096-wide routed slots and one 8192-wide shared slot.
// The first tokens positions of order hold the shared slots, including
// padding (-1). Output rows have stride 8192 and follow order.
void ergo_rotate_down_tp4(const uint16_t* wire, const int32_t* ids, const int32_t* order,
                          const MoeExpertView* views, int shared_view_base, int tokens,
                          uint16_t* xh, cudaStream_t stream);

// The slot form's activation rows, by position of `order` (null: the slot
// index) as the up kernel writes them, into rank `rank`'s units of wire.
// A unit of unit_elems values holds the routed pieces routed_stride apart
// and the shared piece at shared_off (ErgoExchangeLayout).
void ergo_act_pack(const uint16_t* act, size_t act_stride, const int32_t* order, int slots,
                   int top_k, int routed_piece, int shared_piece, int routed_stride, int shared_off,
                   int unit_elems, uint16_t* wire, const int32_t* units, int unit_stride,
                   int tokens, int rank, cudaStream_t stream);
// The grouped form's piece rows. Gathered row i stands at slot
// slot_of_row[i] = t * (top_k + 1) + j. A routed row goes to row
// unit(rank, t) * routed_per_unit + j of the units counted in routed pieces,
// a shared row to row unit(rank, t) * shared_per_unit + shared_offset of the
// units counted in shared pieces: the rows the up products write.
void ergo_act_out_rows(const int32_t* slot_of_row, int32_t* act_rows, int tokens, int top_k, int routed_per_unit,
                       int shared_per_unit, int shared_offset, const int32_t* units, int unit_stride, int rank,
                       cudaStream_t stream);
// max(x, 0)^2 in place over rank `rank`'s activation units (the grouped
// form, whose up products write their rows into the units).
void ergo_relu2_units(uint16_t* wire, int unit_elems, const int32_t* units, int unit_stride, int tokens, int rank,
                      cudaStream_t stream);
// y: bf16 [rows * (top_k + 1), cols] in the slot layout, a rank's columns of
// every route row. Each row's sum of squares, in the fixed order of the
// whole row's sum, into rank `rank`'s run of squares (contiguous layout,
// ergo_square_unit_elems a token).
void ergo_route_squares(const uint16_t* y, int rows, int cols, int top_k, uint16_t* squares, int rank,
                        cudaStream_t stream, const int64_t* positions = nullptr);
// The combine over a rank's columns [col0, col0 + cols) of `hidden`: each
// route row's normalizer from the ranks' sums of squares, added in rank
// order, then ergo_moe_combine's chain element for element. out is the
// rank's units of the combined rows' gather: unit_elems values each, the
// first cols of them this rank's columns.
void ergo_moe_combine_cols(const uint16_t* y, const uint16_t* squares, int world,
                           const int32_t* ids, const float* weights, const float* expert_scale,
                           const float* shared_scale, uint16_t* out, const int32_t* units,
                           int unit_stride, int rank, int rows, int hidden, int col0, int cols,
                           int unit_elems, int top_k, float eps, cudaStream_t stream,
                           const int64_t* positions = nullptr);
// y bf16 [rows, hidden] from the ranks' units of unit_elems values: the
// ranks below heavy_until hold piece + 128 columns each, the others piece,
// in rank order.
void ergo_place_cols(const uint16_t* wire, int unit_elems, int piece, int heavy_until, int hidden,
                     const int32_t* units, int unit_stride, int rows, uint16_t* y,
                     cudaStream_t stream);

// dst = src over rank `rank`'s run of run_elems bf16 and zero over the other
// world - 1 runs (dst may be src): a gather's buffer as the summand of a
// fold that stands in for the gather.
void ergo_gather_stage(const uint16_t* src, uint16_t* dst, size_t run_elems, int world, int rank,
                       cudaStream_t stream);

// A single decode row uses the prefetched shared expert first. Mask this
// fixed order and initialize the TP route buffer if the row is closed.
void ergo_prepare_single_routes(const int64_t* position, int32_t* order, uint16_t* routes,
                                int top_k, int hidden, cudaStream_t stream);

// Zero a bf16 buffer on stream as a PDL-wired kernel (CUDA-graph-safe with no
// memset node; used by expert-only ranks on non-MoE folds).
void ergo_zero_bf16(uint16_t* dst, int64_t elems, cudaStream_t stream);

// Single-row EP order: shared expert first (prefetched) when include_shared is
// true, then routed slots owned by [expert_begin, expert_end), masking out
// unowned experts and padding rows (position != nullptr && *position < 0) to -1.
void ergo_prepare_single_routes_ep(const int32_t* ids, const int64_t* position, int32_t* order,
                                   int top_k, int expert_begin, int expert_end, cudaStream_t stream,
                                   bool include_shared = true);

// EP local routed combine: normalize each locally-owned routed expert output
// (id in [expert_begin, expert_end)) with its expert_scale, accumulate in
// fp32 in ascending expert order, and write bf16 out_routed[rows, hidden].
// Slot mode (slot_row == nullptr): routes has [rows * (top_k + 1), hidden],
// and out_shared (non-null) receives each row's shared partial (zeroed on
// padding). Grouped mode (slot_row != nullptr, out_shared == nullptr):
// locally-owned routed rows live contiguously at routes[local_row0 ..
// local_row0 + local_rows) and slot_row[t * top_k + j] maps to them.
void ergo_moe_ep_combine_routed(const uint16_t* routes, const int32_t* ids, const float* weights,
                                const float* expert_scale, uint16_t* out_routed, uint16_t* out_shared,
                                float* rnorm, int rows, int hidden, int top_k, int expert_begin,
                                int expert_end, float eps, cudaStream_t stream,
                                const int32_t* slot_row = nullptr, int local_row0 = 0, int local_rows = 0,
                                const int64_t* positions = nullptr);

// EP post-fold finish: normalize the folded shared expert rows with
// shared_scale and add them to the folded routed rows in bf16.
void ergo_moe_ep_finish(const uint16_t* routed, const uint16_t* shared, const float* shared_scale,
                        uint16_t* out, float* rnorm, int rows, int hidden, float eps, cudaStream_t stream,
                        const int64_t* positions = nullptr);

// Map grouped rows back to token/slot order. The shared segment's token map
// is supplied when its live rows have been compacted.
void ergo_route_out_rows(const int32_t* slot_row, int32_t* out_rows, int tokens, int top_k, cudaStream_t stream, const int32_t* shared_rows = nullptr);

// h[r, :] = embed[tokens[r] - vocab_begin, :] (the whole table: vocab_begin 0).
void ergo_embed_gather(const float* embed, const int64_t* tokens, int vocab_begin, float* h, int rows, int hidden,
                       cudaStream_t stream);
// The sharded form: terms bf16 [rows, 3 * hidden] = (a | b | c) with
// a = bf16(x), b = bf16(x - a), c = bf16(x - a - b) for a token of this
// rank's range [vocab_begin, + vocab_count), zeros for any other token. The
// ranks' buffers summed element by element hold each row's terms once;
// ergo_embed_merge then writes h = (a + b) + c, the fp32 value exactly.
void ergo_embed_gather_terms(const float* embed, const int64_t* tokens, int vocab_begin, int vocab_count,
                             uint16_t* terms, int rows, int hidden, cudaStream_t stream);
void ergo_embed_merge(const uint16_t* terms, float* h, int rows, int hidden, cudaStream_t stream);
// A draft model's input rows: out bf16 [rows, hidden] = bf16(embed row) for a
// token of this rank's range [vocab_begin, + vocab_count), zeros for any
// other token. The ranks' buffers summed hold each row once.
void ergo_embed_gather_bf16(const float* embed, const int64_t* tokens, int vocab_begin, int vocab_count, uint16_t* out,
                            int rows, int hidden, cudaStream_t stream);
// out = bf16(x), element by element (round to nearest even).
void ergo_round_bf16(const float* x, uint16_t* out, int64_t elems, cudaStream_t stream);
// A rank's columns of a row set: out bf16 [rows, width] = bf16(x) in columns
// [col0, col0 + cols) from x fp32 [rows, cols], zeros in every other column.
// The ranks' buffers summed hold each column once.
void ergo_place_cols_bf16(const float* x, int rows, int cols, int col0, uint16_t* out, int width, cudaStream_t stream);
// out = f32(x), element by element.
void ergo_widen_f32(const uint16_t* x, float* out, int64_t elems, cudaStream_t stream);

// The sliding layers' window caches (models/window_cache.hpp): each
// layer's K and V plane is bf16 [requests * ring_tokens, width], a
// request's positions at slot req * ring_tokens + pos % ring_tokens. A
// snapshot blob holds a 16-byte head (the position, int64) and per layer
// the K rows then the V rows of the `rows` positions before it, oldest
// first (positions below zero are zeros). The restore reads the position
// from the blob.
void ergo_window_snapshot(const uint16_t* k_planes, const uint16_t* v_planes, size_t plane_elems, int layers,
                          int width, int req, int ring_tokens, int64_t pos, int rows, uint8_t* blob,
                          cudaStream_t stream);
void ergo_window_restore(const uint8_t* blob, uint16_t* k_planes, uint16_t* v_planes, size_t plane_elems, int layers,
                         int width, int req, int ring_tokens, int rows, cudaStream_t stream);
constexpr size_t kErgoWindowBlobHead = 16;
inline size_t ergo_window_blob_bytes(int layers, int width, int rows) {
  return kErgoWindowBlobHead + static_cast<size_t>(layers) * 2 * static_cast<size_t>(rows) * static_cast<size_t>(width) * 2;
}

}  // namespace dgpp
