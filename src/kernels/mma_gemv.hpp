#pragma once
// The streaming tensor-core decode GEMM (2026-09-14, the batched decode's
// dense projections and the lm head): out[m, n] = act[m, k] x W[n, k]^T for
// m <= 32 activation rows, the weights read ONCE whatever m.
//
// WHY: the decode GEMV cores (fp8_gemv.cuh, bf16_gemv.cu) chunk the rows by
// four and pay kRows FMAs per weight element on the CUDA cores, so past a
// few rows a projection is issue-bound (the six-slot DeepSeek-V4.1 batch:
// 30 rows = eight chunks, 56 ms of a 249 ms step in dense fp8 projections
// and 18 ms in the 331 MB head). This kernel keeps the GEMV's memory shape
// — one warp per eight weight rows, a quad of lanes per row, 16-byte chunks,
// eight in flight per lane, no barrier in the k loop — and applies every
// chunk to all m rows with mma.sync m16n8k16 (bf16 in, fp32 accumulate):
// the per-weight cost is a dequant, a fixed in-quad shuffle and a quarter
// of an mma, whatever m.
//
// NUMERICS: the weight VALUES are the dequant bridge's (bf16(e4m3 x scale),
// exact for the e8m0 scales); the activations are the bf16 rows as given;
// the fp32 accumulation is the mma's over the k16 slices in ascending k
// order — deterministic, and without split-K the SAME chain whatever m
// (a padded row never touches another row's accumulators), so a batched row is
// bitwise the row alone at m = 1 through this kernel. It is not bitwise
// the GEMV cores' chain (a different fp32 order, inside the oracle budgets).
// With workspace, launches of at most kMmaGemvSplitRows (128, one launch
// group — the decode batch bound is 96 since 2026-10-23) may use split-K:
// the split count is a function of the shape, the split ranges are 256-k
// units (a window boundary of every tile form), and the 33..64-row and
// 65..128-row forms split like the 1..32-row forms — so a row's chain is
// the same at every decode row count 1..128, split or not (2026-10-05: a
// request's rows in an eight-slot batch are bitwise its rows alone;
// 2026-10-23: the 65..128-row form had run unsplit, and sixteen DSpark
// slots' transcripts diverged at near-ties where twelve matched).
//
// CONTRACT: m >= 1 (rows 1..128 in one launch — 1/2/4/8 sixteen-row tiles
// by the count — and wider m in 128-row groups, each group its own launch
// re-reading the weights); k % 64 == 0 (a quad of lanes loads 4 x 16 k; a chunk lies inside one scale block:
// cs >= 4); 16-byte-aligned weight rows; act rows 16-byte aligned with an
// even-16-byte stride; out row stride >= n. fp8: w [n, k] e4m3 with block
// scales f32 [ceil(n / 2^rs), ceil(k / 2^cs)]. bf16: w [n, k] bf16.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/bf12_gemv.hpp"

namespace dgpp {

constexpr int kMmaGemvMaxRows = 32;
// The decode batch bound: launches of up to this many rows share one chain
// (split-K by the shape, the same ranges in every tile form).
constexpr int kMmaGemvSplitRows = 128;
// Rows per launch: the widest single form (8 tiles); m above it runs in
// groups of this many rows, the weights read once per group.
constexpr int kMmaGemvMaxRowsPerLaunch = 128;

// fp8 weights with block scales; out bf16 or f32 (the epilogue store is the
// only difference: bf16(out_f32) == out_bf16 bit for bit).
// ws / ws_bytes (2026-09-21): a device workspace lets the decode forms (m <=
// kMmaGemvSplitRows) split the k range across blocks when a small n leaves
// the grid under-filled (fp32 partials in ws, one reduce launch; the split
// count a function of the shape only and the ranges the same in every tile
// form, so a row's chain is still the same whatever m rides in the launch,
// 1..128). nullptr: the unsplit form, as before.
void launch_mma_gemv_fp8_bf16(const uint16_t* act, size_t act_stride, const uint8_t* w,
                              const float* scales, uint16_t* out, int m, int n, int k,
                              size_t out_stride, int rs, int cs, cudaStream_t stream,
                              void* ws = nullptr, size_t ws_bytes = 0);
void launch_mma_gemv_fp8_f32(const uint16_t* act, size_t act_stride, const uint8_t* w,
                             const float* scales, float* out, int m, int n, int k,
                             size_t out_stride, int rs, int cs, cudaStream_t stream,
                             void* ws = nullptr, size_t ws_bytes = 0);
// The same with the scale grid as e8m0 bytes (2^(b - 127) each; the QAD
// export's MXFP8 dense stack on its 1 x 32 grid, rs = 0, cs = 5): the
// dequant bridge's bf16(e4m3 x 2^k) is exact, so the chain is the F32
// grid's bit for bit at the same values; the bytes are a quarter of the
// F32 grid's traffic.
void launch_mma_gemv_fp8e8m0_bf16(const uint16_t* act, size_t act_stride, const uint8_t* w,
                                  const uint8_t* scales, uint16_t* out, int m, int n, int k,
                                  size_t out_stride, int rs, int cs, cudaStream_t stream,
                                  void* ws = nullptr, size_t ws_bytes = 0);
void launch_mma_gemv_fp8e8m0_f32(const uint16_t* act, size_t act_stride, const uint8_t* w,
                                 const uint8_t* scales, float* out, int m, int n, int k,
                                 size_t out_stride, int rs, int cs, cudaStream_t stream,
                                 void* ws = nullptr, size_t ws_bytes = 0);
// The swiglu form (2026-10-02, the DeepSeek-V4-Flash shared expert's down
// projection): out = swiglu(gate, up) x W^T, the activation
//   g = min(gate, limit), u = clamp(up, -limit, limit), bf16(bf16(g * sigmoid(g)) * u)
// computed as the rows are staged — bitwise launch_moe_swiglu_clamp followed
// by launch_mma_gemv_fp8_f32 on its output, without the launch between (a
// kernel that becomes ready behind a queued one waits for it). gate / up:
// bf16 [m, act_stride], both 16-byte aligned. The unsplit chain.
void launch_mma_gemv_fp8_swiglu_f32(const uint16_t* gate, const uint16_t* up, float limit, size_t act_stride,
                                    const uint8_t* w, const float* scales, float* out, int m, int n, int k,
                                    size_t out_stride, int rs, int cs, cudaStream_t stream);
// bf16 weights (the lm head); out bf16 or f32.
void launch_mma_gemv_bf16_bf16(const uint16_t* act, size_t act_stride, const uint16_t* w,
                               uint16_t* out, int m, int n, int k, size_t out_stride,
                               cudaStream_t stream, void* ws = nullptr, size_t ws_bytes = 0);
void launch_mma_gemv_bf16_f32(const uint16_t* act, size_t act_stride, const uint16_t* w,
                              float* out, int m, int n, int k, size_t out_stride,
                              cudaStream_t stream, void* ws = nullptr, size_t ws_bytes = 0);
// Two contiguous BF16 matrices with one input, separate FP32 and BF16
// outputs, and the single-launch accumulation order. Up to 32 input rows.
void launch_mma_gemv_bf16_mixed_pair(const uint16_t* x, const uint16_t* w0, float* out0, int n0,
                                      const uint16_t* w1, uint16_t* out1, int n1, int m, int k,
                                      cudaStream_t stream);
// The same launch for m <= 32 rows behind a gate: when *gate is nonzero at
// execution every block returns at once and `out` keeps what it held. A
// recorded pass uses it for a step whose result an earlier step of the same
// pass has made unreadable (the Inkling 2 draft's recurrent head once its
// later proposals cannot be verified). Unsplit: with a zero gate the rows are
// bitwise launch_mma_gemv_bf16_f32's without a workspace.
void launch_mma_gemv_bf16_f32_gated(const uint16_t* act, size_t act_stride, const uint16_t* w, float* out, int m,
                                    int n, int k, size_t out_stride, const int32_t* gate, cudaStream_t stream);
// Same gate and two-tile bound for unsplit projections with BF16 output.
void launch_mma_gemv_bf16_bf16_gated(const uint16_t* act, size_t act_stride, const uint16_t* w, uint16_t* out,
                                      int m, int n, int k, size_t out_stride, const int32_t* gate, cudaStream_t stream);
void launch_mma_gemv_fp8_bf16_gated(const uint16_t* act, size_t act_stride, const uint8_t* w, const float* scales,
                                    uint16_t* out, int m, int n, int k, size_t out_stride, int rs, int cs,
                                    const int32_t* gate, cudaStream_t stream);
// The shape the kernel takes (k a multiple of 16, aligned pointers, m in range).
bool mma_gemv_shape_ok(const void* w, const void* act, size_t act_stride, int m, int k);
// The bf16 form over a weight's 12-bit companion (bf12_gemv.hpp; 2026-10-20,
// the DeepSeek-V4.1 lm head): the decode forms (m <= kMmaGemvMaxRows) read
// the packed super-blocks into registers and decode their fragments, so each
// row's chain is the bf16 launch's bit for bit at three quarters of the
// bytes. The launches take a companion whose k is whole super-blocks (1024)
// and then at most a tail of whole 256-column steps (2304, 2560). A partial
// last step and a shape the bf16 form would split keep the bf16 launch.
// Returns false when the form does not apply (the caller runs the bf16
// launch): nothing was launched.
//
// The form pays on a matrix whose stream dominates the launch, a vocabulary
// head: measured on Inkling 2's (201,024 x 2304) it is 2.9 ms against 4.0
// at up to 16 rows, while its mid-size projections run about a sixth slower
// than their bf16 launches. mma_gemv_bf12_accepts is the rule the GEMM
// interface applies to every companion on its own: whole super-blocks only.
// A caller that wants the form for a tailed matrix launches it itself.
bool mma_gemv_bf12_accepts(const Bf12Matrix& w, int m);
bool launch_mma_gemv_bf12_f32(const uint16_t* act, size_t act_stride, const Bf12Matrix& w, float* out, int m, int n,
                              int k, size_t out_stride, cudaStream_t stream, void* ws = nullptr, size_t ws_bytes = 0);
bool launch_mma_gemv_bf12_bf16(const uint16_t* act, size_t act_stride, const Bf12Matrix& w, uint16_t* out, int m,
                               int n, int k, size_t out_stride, cudaStream_t stream, void* ws = nullptr,
                               size_t ws_bytes = 0);
// The packed tensor-core form for mid-size matrices at 9 to 32 rows, up to
// four products of the same m and k in one launch (the query side, the keys
// and the values of an attention visit): the next window's activations
// travel by cp.async while a window is multiplied, four warps a block,
// blocks [B_i, B_{i+1}) running product i. Every output is bitwise the BF16
// tensor-core launch's without a workspace (and so launch_mma_gemv_bf12_*'s).
// out is dense [m][n] (bf16 or f32 by out_f32). k: whole 1,024 super-blocks,
// then zero to three complete 256-column steps, or the 128-column
// endings of K=896, 2432 and 7552. The latter keep the same MMA order.
// _accepts is the contract; _pays is where the form is faster than the BF16
// launch: 8 MB of packed bytes a launch (a launch of a few blocks is not: a
// lone block needs about 2.2 us a window for its decode).
struct MmaBf12Problem {
  const uint16_t* act = nullptr;
  Bf12Matrix w;
  void* out = nullptr;
};
constexpr int kMmaBf12MaxProblems = 4;
bool mma_gemv_bf12_multi_accepts(const Bf12Matrix& w, const void* act, size_t act_stride, int m);
bool mma_gemv_bf12_multi_pays(size_t packed_bytes);
// The 5632 by 896 projection fills the grid despite its short rows.
inline bool mma_gemv_bf12_single_pays(int n, int k) {
  return (n == 5632 && k == 896) || mma_gemv_bf12_multi_pays(bf12_packed_bytes(n, k));
}
void launch_mma_gemv_bf12_multi(const MmaBf12Problem* problems, int count, bool out_f32, size_t act_stride, int m,
                                int k, cudaStream_t stream);
// Vocabulary head with contiguous BF16 activations and F32 output. A
// verification batch of up to 64 rows streams the packed head once.
// Larger batches are chunked into independent row groups.
void launch_mma_gemv_bf12_head(const uint16_t* act, const Bf12Matrix& w, float* out, int rows,
                               cudaStream_t stream);
// Two fp8 projections in one decode launch (2026-10-20): the same k, the
// first segment's width and split for both (pair_ok checks the second
// would take the same split alone and that each n fills whole blocks), each
// row's chain its single launch's — two dependent-free GEMVs sharing one
// ramp and drain. act_stride is both activations'; ws holds both segments'
// split partials.
bool mma_gemv_pair_ok(const void* w0, const void* w1, const uint16_t* a0, const uint16_t* a1, size_t act_stride, int m,
                      int n0, int n1, int k, void* ws, size_t ws_bytes);
// For a quarter of the Flash input projection, pass the local weights,
// widths and output strides after checking pair_ok on the full matrices.
// Keep the full projection's K split so the rounding points are unchanged.
void launch_mma_gemv_fp8_bf16_pair(const uint16_t* a0, const uint8_t* w0, const float* s0, uint16_t* o0, int n0,
                                   size_t stride0, const uint16_t* a1, const uint8_t* w1, const float* s1, uint16_t* o1,
                                   int n1, size_t stride1, size_t act_stride, int m, int k, int rs, int cs,
                                   cudaStream_t stream, void* ws, size_t ws_bytes, bool quarter = false);

// The decode forms' block width override (warps of 8 weight rows: 1, 2, 4,
// 8; 0 restores the rule by n) — the timing sweep's knob, not a serving
// setting: the rows' chains do not depend on it.
void mma_gemv_set_decode_width(int warps);
// The bf12 form's block width (warps: 2, 4, 8) — the sweep's knob; the
// rows' chains do not depend on it.
void mma_gemv_set_bf12_width(int warps);

}  // namespace dgpp
