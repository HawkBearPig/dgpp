#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/gemm.hpp"
#include "kernels/mma_gemv.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {

struct AttentionGather;

// Reuse the attention projection kernel for dense BF16 outputs at
// up to eight rows. False leaves unsupported shapes to the caller.
bool narrow_products(const MmaBf12Problem* products, int count, int rows, cudaStream_t stream);

// Validated TP4 owner slices at 1–8 rows. The input group is latent,
// gate and up [384, 3072]. The output group is latent up and shared
// down [768, 1536]. The first destination holds the complete message.
// Only the 1–4 row output pair can predecode all weights before the wait.
void paired_products(const MmaBf12Problem* products, int count, int rows, cudaStream_t stream,
                     bool predecode = false);

// Per token of one 64-token block. Sparse blocks also contain sixteen
// compressed group keys and three raw keys per group for prefix forks.
size_t cache_bytes(const Hy41TextConfig& cfg, int layer);

// Shared across all layers. tokens is the pool size, rounded up to whole blocks.
size_t attention_bytes(const Hy41TextConfig& cfg, int world, int rows, int64_t tokens);

// From normalized input to this rank's partial o_proj, before reduction.
// positions < 0 mark graph padding. A null req_ids means all rows belong
// to req. Optional group_ids receives the selected *prior* logical groups
// of a sparse layer, [rows, index_topk / 4 - 1], in ascending order with
// -1 padding. The query's own group is always implicit. The optional
// M-RoPE plane stores [T, H, W, next] for each physical token, including
// the group start when compression straddles prefill or decode calls.
// Optional paged_groups retains prior logical groups on the physical
// page for each live target row. A rejected suffix never owns the group
// list of an earlier accepted token.
void attention(const Hy41TextConfig& cfg, int world, int layer, const Weights& weights, int rows,
               int req, const int32_t* req_ids, const int64_t* pos, const int32_t* tables,
               int total_blocks, uint8_t* cache, uint8_t* workspace, const B* x, B* y,
               CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes, cudaStream_t stream,
               int32_t* group_ids = nullptr, const int32_t* mrope = nullptr,
               int32_t* paged_groups = nullptr, const AttentionGather* gather = nullptr);

// Draft inputs and rank-local outputs have batch * depth rows. The
// request IDs and anchors have batch rows. An anchor is the position
// immediately after the last accepted target token, negative for padding.
// Only workspace holds the causal draft keys. All history is read-only.
size_t dfly_attention_bytes(const Hy41TextConfig& cfg, int world, int rows);
void dfly_attention(const Hy41TextConfig& cfg, int world, const Weights& weights, int batch,
                    int depth, const int32_t* req_ids, const int64_t* anchors,
                    const int32_t* tables, int total_blocks, const uint8_t* cache,
                    const int32_t* groups, const int32_t* mrope, uint8_t* workspace, const B* x,
                    B* y, CublasLtGemm& gemm, void* gemm_ws, size_t gemm_ws_bytes,
                    cudaStream_t stream, const AttentionGather* gather = nullptr);

}  // namespace dgpp::hy41
