#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "kernels/moe_launch.hpp"
#include "models/hy41/loader.hpp"

namespace dgpp::hy41 {

// Token IDs use the same physical blocks as each attention layer. The
// previous two positions of each request remain valid after a prefix cut.
struct TokenPages {
  int32_t* ids;
  const int32_t* tables;
  int blocks;
  const int32_t* requests;
  const int64_t* positions;
};

void embed(TokenPages pages, const int64_t* tokens, const B* embedding, B* streams, int rows,
           int hidden, cudaStream_t stream);

struct Hyper {
  const float *fn, *base, *scale;
};
// Mix four BF16 streams in FP32 then apply the pre-sublayer RMS norm.
// The final readout has four mixes and omits the post gate.
void collapse(Hyper hc, const B* residual, const B* norm, B* output, float* mixes, float* post,
              int rows, int hidden, float eps, float hc_eps, float magnitude, cudaStream_t stream);
void expand(const B* x, const B* shared, const B* norm, const float* post, B* residual, int rows,
            int hidden, float eps, cudaStream_t stream);

// Decode and wide prefill each use one block per row to replace
// an expansion followed by the next eight-gate read. Return false
// without launching for unsupported shapes. Gathered input is an
// already combined TP4 result in [4, rows, 768] owner order.
// Eight requests with up to three draft tokens each can occupy 32
// verification rows. Each row owns its own reduction and four streams.
inline constexpr int kDecodeHyperRows = 32;
bool expand_collapse(Hyper next, const B* x, const B* shared, const B* norm, const B* next_norm,
                     B* residual, B* output, float* mixes, float* post, int rows, int hidden,
                     float eps, float hc_eps, float magnitude, cudaStream_t stream,
                     bool gathered = false);

struct EngramStage;
void lookup(const Hy41TextConfig& cfg, const Weights& w, int layer, int rank, int world,
            TokenPages pages, B* rows, int n, cudaStream_t stream, EngramStage* stage = nullptr);
// projections [5, rows, hidden] are the value and four key products,
// before adding the BF16 biases.
void inject(const Hy41TextConfig& cfg, const Weights& w, TokenPages pages, const float* projections,
            B* residual, int n, cudaStream_t stream);

// One slot per early expert. Input unpack clears ready before each
// invocation. Every active down block overwrites its own consumed byte.
struct ExpertHandoff {
  unsigned ready[4];
  unsigned char consumed[4][48];
};

// The router produces distinct expert IDs per row. The mapping from
// expert-major rows back to (token, route) survives both products.
struct Routes {
  int32_t *gather, *slot_row;
  MoeSegment* segments;
  MoeTile* tiles;
  int32_t* tile_count;
  ExpertHandoff* handoff = nullptr;
};
int tile_capacity(int rows, int experts, int top_k);
struct DecodeOverlap;
// When the router is still running, build its tile list on the same
// branch and join it immediately before the first expert product.
void routed(const MoeConfig& cfg, int latent, const int64_t* positions, const int32_t* ids,
            const float* weights, const B* gate_up, const B* down, const B* x, B* output,
            Routes routes, B* activation, float* partial, int rows, cudaStream_t stream,
            Bf12Matrix packed_gate = {}, Bf12Matrix packed_down = {}, int tile_rows = 0,
            const DecodeOverlap* pending_router = nullptr);

// Quantize the latent once per token. Gate/up and down use the same
// occupied tiles and preserve the original, per-token route order.
void routed_nvfp4(const MoeConfig& cfg, int latent, const int64_t* positions, const int32_t* ids,
                  const float* weights, const MoeExpertView* views, const float* input_scales,
                  const B* x, B* output, Routes routes, B* activation, float* partial, int rows,
                  cudaStream_t stream, const DecodeOverlap* pending_router = nullptr);

}  // namespace dgpp::hy41
