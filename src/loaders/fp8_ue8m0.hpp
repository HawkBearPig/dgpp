#pragma once
// The UE8M0 (power-of-two) re-encode of a block-FP8 matrix (2026-12-08,
// engine.prefill_fp8_experts; the reference stack's recipe on this platform):
// the checkpoint's e4m3 codes + 128x128 F32 scales re-encoded so every block
// scale is a power of two — the form GB10's block-scaled tensor-core
// instruction takes (kernels/moe_a8w4: one E8M0 scale per k32 block per
// operand, kind::mxf8f6f4 ... ue8m0) and the form vLLM's vendored DeepGEMM
// requires on SM120/121 (its requant_weight_ue8m0_inplace at load).
//
// Per 128x128 block, the reference's arithmetic op for op:
//
//   w_dq  = e4m3(code) * s_old              (fp32, round to nearest)
//   amax  = max |w_dq| over the block, clamped at 1e-4
//   sf    = 2^ceil(log2(amax / 448))        (its _ceil_to_ue8m0)
//   code' = e4m3(w_dq * (1 / sf))           (nearest-even, saturating)
//
// amax over the dequantized block is computed as max|code| * s_old: the
// product's rounding is monotone in the code, so the largest dequantized
// value is the largest code's — one multiply instead of a pass per element.
//
// The re-encoded codes differ from the checkpoint's by at most one e4m3
// rounding per element (the block scale's mantissa is dropped); the
// dequantized matrix stays within the recipe's tolerance, and the served
// transcripts may differ from the exact chain's (the other prefill levers'
// class — eval-gated, never bitwise).
//
// The output scales live on a 32 x 32 grid (the instruction's granularity),
// each 128x128 block's sf replicated over its sixteen cells, as F32 powers
// of two — kernels/moe_a8w4's W8 contract (read as their E8M0 exponents).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "common/dtypes.hpp"

namespace dgpp::fp8_ue8m0 {

constexpr float kE4M3Max = 448.0f;
constexpr float kAmaxFloor = 1e-4f;  // the reference's clamp
constexpr int kBlock = 128;          // the checkpoint's scale grid
constexpr int kOutBlock = 32;        // the instruction's grid

// 2^ceil(log2(x)) for x > 0, from the fp32 bit fields: the reference's
// torch.pow(2, torch.ceil(torch.log2(x))) for every value this recipe
// produces (x = amax / 448 of a dequantized block, normal and positive).
inline float ceil_pow2(float x) {
  const uint32_t b = std::bit_cast<uint32_t>(x);
  const uint32_t e = (b >> 23) & 0xFFu;
  const uint32_t m = b & 0x7FFFFFu;
  uint32_t e2 = (m != 0u) ? (e + 1u) : e;
  if (e2 > 254u) e2 = 254u;  // below the inf/NaN codes (unreachable for weights)
  return std::bit_cast<float>(e2 << 23);
}

// One matrix. `src` the e4m3 codes [rows, cols] at row stride `src_stride`
// (bytes == elements), `s128` the block's F32 scales at row stride
// `s128_stride` (the source grid's, already sliced and widened), both as the
// loader holds them. Writes the re-encoded codes to `dst` (may be `src`:
// each block is read before it is written and blocks are independent) and
// the 32x32 F32 power-of-two grid [ceil(rows/32), ceil(cols/32)] to
// `dst_scales`. rows and cols positive; the block iteration handles partial
// edge blocks (the experts' geometry is whole at every world). Block rows
// spread over `threads` threads (0: the machine's, at most 8).
//
// `dst_compact` (2026-12-09, qwen4 plan 4e): also write the per-128-block sf
// itself to a compact [ceil(rows/128)][compact_stride] grid — the cells the
// 32x32 grid replicates, which the decode GEMV reads instead. Null skips it.
//
// The arithmetic runs through two tables so the 32 GB pass stays host-fast:
// every e4m3 byte decodes once to its exact fp32 value (`dec`), and each
// block builds its own 256-entry re-encode table — every source byte through
// the reference's two multiplies and the saturating nearest-even codec — so
// the payload pass is a table lookup per byte. The tables make it bitwise
// the per-element chain above (the same products in the same order), and a
// NaN code keeps the scalar chain's behaviour: fabs of it is NaN, and
// std::max carries it past, so amax never sees it.
inline void requant_matrix(const uint8_t* src, size_t src_stride, const float* s128, size_t s128_stride,
                           int64_t rows, int64_t cols, uint8_t* dst, float* dst_scales, int threads = 0,
                           float* dst_compact = nullptr, int64_t compact_stride = 0) {
  if (rows <= 0 || cols <= 0) return;
  const int64_t brs = (rows + kBlock - 1) / kBlock, bcs = (cols + kBlock - 1) / kBlock;
  const int64_t ors = (rows + kOutBlock - 1) / kOutBlock, ocs = (cols + kOutBlock - 1) / kOutBlock;
  if (threads <= 0)
    threads = static_cast<int>(std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())));
  threads = static_cast<int>(std::min<int64_t>(threads, brs));
  float dec[256];
  for (int b = 0; b < 256; ++b) dec[b] = fp8_e4m3_bits_to_float(static_cast<uint8_t>(b));
  auto work = [&](int64_t t) {
    uint8_t lut[256];
    for (int64_t br = t; br < brs; br += threads) {
      const int64_t r0 = br * kBlock, r1 = std::min(rows, r0 + kBlock);
      for (int64_t bc = 0; bc < bcs; ++bc) {
        const int64_t c0 = bc * kBlock, c1 = std::min(cols, c0 + kBlock);
        const float s_old = s128[br * s128_stride + bc];
        // amax over the dequantized block: the largest code's product.
        float amax = 0.0f;
        for (int64_t r = r0; r < r1; ++r) {
          const uint8_t* row = src + static_cast<size_t>(r) * src_stride;
          for (int64_t c = c0; c < c1; ++c) amax = std::max(amax, std::fabs(dec[row[c]]));
        }
        amax = std::max(amax * s_old, kAmaxFloor);
        const float sf = ceil_pow2(amax / kE4M3Max);
        const float inv = 1.0f / sf;  // exact: sf is a power of two
        // This block's re-encode table, the reference's two multiplies per
        // byte in the reference's order.
        for (int b = 0; b < 256; ++b) lut[b] = float_to_fp8_e4m3_bits((dec[b] * s_old) * inv);
        for (int64_t r = r0; r < r1; ++r) {
          const uint8_t* srow = src + static_cast<size_t>(r) * src_stride;
          uint8_t* drow = dst + static_cast<size_t>(r) * static_cast<int64_t>(cols);
          for (int64_t c = c0; c < c1; ++c) drow[c] = lut[srow[c]];
        }
        // The block's scale over its 32x32 cells, and once on the compact grid.
        const int64_t orow0 = br * (kBlock / kOutBlock), ocol0 = bc * (kBlock / kOutBlock);
        const int64_t rn = std::min<int64_t>(kBlock / kOutBlock, ors - orow0);
        const int64_t cn = std::min<int64_t>(kBlock / kOutBlock, ocs - ocol0);
        for (int64_t i = 0; i < rn; ++i)
          for (int64_t j = 0; j < cn; ++j) dst_scales[(orow0 + i) * ocs + ocol0 + j] = sf;
        if (dst_compact != nullptr) dst_compact[br * compact_stride + bc] = sf;
      }
    }
  };
  if (threads <= 1) {
    work(0);
    return;
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back(work, t);
  for (auto& th : pool) th.join();
}

// The resident scale-grid sizes of the re-encoded form (the memory plan and
// the layer's byte formula read them).
inline int64_t out_scale_rows(int64_t rows) { return (rows + kOutBlock - 1) / kOutBlock; }
inline int64_t out_scale_cols(int64_t cols) { return (cols + kOutBlock - 1) / kOutBlock; }

}  // namespace dgpp::fp8_ue8m0
