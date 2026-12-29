#pragma once
// GLM decoder-path elementwise kernels (M4 chunk 6, DESIGN §7.5): the
// two-rounding RMSNorm and the mHC stream initialization.
//
// The norm reproduces the transformers Glm5NextTextRMSNorm choreography
// bit-for-bit: fp32 interior, then
//     u  = bf16(x * rsqrt(mean(x^2) + eps))     (round 1)
//     y  = bf16(w * u)                          (round 2 — bf16 multiply)
// The generic rmsnorm_bf16 (kernels.hpp) rounds ONCE and serves the toy
// doll; the GLM path must not mix the two.
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {

void glm_loop_fold_slots(uint16_t* shared, const float* slots, const float* weights, const int64_t* pos,
                         int rows, cudaStream_t stream);
void glm_loop_add_routed(uint16_t* shared, const float* routed, int rows, cudaStream_t stream);
void glm_loop_gate(const uint16_t* x, const uint16_t* w, const uint16_t* bias, uint16_t* saved,
                   float* beta, int rows, cudaStream_t stream);
void glm_loop_blend(uint16_t* y, const uint16_t* saved, const float* beta, int rows, cudaStream_t stream);
void glm_loop_tables(const int32_t* src, int32_t* dst, int requests, int blocks, cudaStream_t stream);


// y[rows, dim] = two-rounding RMSNorm of x[rows, dim] with weight[dim].
// bf16 io, fp32 accumulation, deterministic (fixed reduction order).
void glm_rmsnorm_bf16(const void* x, const void* weight, void* y, int rows,
                      int dim, float eps, cudaStream_t stream);

// The norm above and, from the same y, the Mixed346 layers' expert-input
// codes (2026-10-10): each row's y rotated by H32 and quantized per 128
// values to int8 codes with one fp32 scale — bitwise
// launch_hadamard32_quant_int8_rows(y) (kernels/hadamard32.cu) fused into
// the norm's second pass, so a decode step records one kernel per MoE
// layer here instead of two. codes: int8 [rows, code_stride >= dim];
// scales: fp32 [rows, scale_stride >= dim / 128]. dim a multiple of 128.
void glm_rmsnorm_bf16_quant_int8(const void* x, const void* weight, void* y, int8_t* codes, size_t code_stride,
                                 float* scales, size_t scale_stride, int rows, int dim, float eps,
                                 cudaStream_t stream);

// Initializes the mHC residual streams: streams[t, s, h] = embed[tokens[t],
// h] for all s < hc_mult (the reference's expand of the embedding). hc_mult
// is pinned to 4 by the config parser (kernel smem layouts assume it).
// streams: bf16 [num_tokens, 4, hidden]; embed_table: bf16 [vocab, hidden].
void glm_embed_bcast_streams(const void* embed_table, const int64_t* tokens,
                             void* streams, int num_tokens, int hidden,
                             cudaStream_t stream);

// ---- MTP draft block (DESIGN §9) -------------------------------------------
// out[t] = [rmsnorm(embed[tokens[t]]) * enorm | rmsnorm(hidden_cache[pos_t])
// * hnorm], bf16 [rows, 2*hidden] — the eh_proj input. pos_t = positions[t]
// (device) or first_pos + t when positions is null; a negative position is
// a padding row and reads position 0. Both norms are the two-rounding GLM
// norm above.
void glm_mtp_input_bf16(const void* embed_table, const int64_t* tokens,
                        const void* hidden_cache, const int64_t* positions,
                        int64_t first_pos, const void* enorm, const void* hnorm,
                        void* out, int rows, int hidden, float eps,
                        cudaStream_t stream);

// Request-indexed fixed-batch form. hidden_cache starts at slot 0 and
// request_cache_stride is its bf16-element distance between slots;
// request_ids[t] chooses the cache for row t. Negative positions are
// deterministic zero padding rows (both halves are zero).
void glm_mtp_input_bf16_batched(
    const void* embed_table, const int64_t* tokens, const void* hidden_cache,
    int64_t request_cache_stride, const int32_t* request_ids,
    const int64_t* positions, const void* enorm, const void* hnorm, void* out,
    int rows, int hidden, float eps, cudaStream_t stream);

// x[n] += y[n] in bf16 (fp32 add, one rounding): the plain pre-norm
// residual the draft block uses (the main stack's residual is mHC's).
void glm_residual_add_bf16(void* x, const void* y, int64_t n,
                           cudaStream_t stream);

// x[rows, dim] += add[rows, dim] in bf16 (the add above), then y = the
// two-rounding norm of the updated x (the norm above) — one launch,
// bitwise the pair (2026-10-13: the full GLM-5.3's two residual sites a
// layer, GLM-4.7's and the draft blocks').
void glm_residual_add_rmsnorm_bf16(void* x, const void* add, const void* weight, void* y, int rows, int dim,
                                   float eps, cudaStream_t stream);
// The 4096-wide register path can preload immutable weights beside
// a recorded TP reduction. Residual and add are read after the wait.
void glm_residual_add_rmsnorm_4096_bf16(uint16_t* x, const uint16_t* add, const uint16_t* weight,
                                        uint16_t* y, int rows, float eps, cudaStream_t stream);
// The same add fused into the quantizing norm (glm_rmsnorm_bf16_quant_int8).
void glm_residual_add_rmsnorm_bf16_quant_int8(void* x, const void* add, const void* weight, void* y, int8_t* codes,
                                              size_t code_stride, float* scales, size_t scale_stride, int rows,
                                              int dim, float eps, cudaStream_t stream);

// cache[positions[t], :] = rows[t, :] for t < num_rows (bf16 rows of
// `hidden`): the per-position hidden cache the draft block reads from.
void glm_rows_scatter_bf16(const void* rows, const int64_t* positions,
                           void* cache, int num_rows, int hidden,
                           cudaStream_t stream);

// Request-indexed scatter into cache[request_ids[t], positions[t], :].
// Padding rows (negative positions) do not touch the cache.
void glm_rows_scatter_bf16_batched(
    const void* rows, const int32_t* request_ids, const int64_t* positions,
    void* cache, int64_t request_cache_stride, int num_rows, int hidden,
    cudaStream_t stream);

// Crop the overlapping TP head rotations inside a kernel-only decode graph.
void glm_exl_logits_slice(const float* src, int stride, float* dst, int width, int rows, cudaStream_t stream);

}  // namespace dgpp
