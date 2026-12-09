// The UE8M0 re-encode (loaders/fp8_ue8m0.hpp; engine.prefill_fp8_experts):
// the reference recipe's arithmetic (vLLM's requant_weight_ue8m0_inplace /
// per_block_cast_to_fp8 on this platform) checked code for code against an
// independent scalar implementation, the power-of-two output grid, the
// 32x32 replication, and the in-place payload form the loader uses.
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/dtypes.hpp"
#include "common/test.hpp"
#include "loaders/fp8_ue8m0.hpp"

namespace {

using dgpp::fp8_e4m3_bits_to_float;
using dgpp::float_to_fp8_e4m3_bits;
using dgpp::fp8_ue8m0::ceil_pow2;
using dgpp::fp8_ue8m0::requant_matrix;

// The reference's arithmetic, written independently of the implementation
// (dequantize the whole block first, then amax, then re-encode).
void reference_block(const std::vector<uint8_t>& codes, int64_t rows, int64_t cols, int64_t r0, int64_t r1,
                     int64_t c0, int64_t c1, float s_old, std::vector<uint8_t>& out, float& sf_out) {
  float amax = 0.0f;
  std::vector<float> dq;
  dq.reserve(static_cast<size_t>((r1 - r0) * (c1 - c0)));
  for (int64_t r = r0; r < r1; ++r)
    for (int64_t c = c0; c < c1; ++c) {
      const float w = fp8_e4m3_bits_to_float(codes[static_cast<size_t>(r) * cols + c]) * s_old;
      dq.push_back(w);
      amax = std::max(amax, std::fabs(w));
    }
  amax = std::max(amax, 1e-4f);
  const float sf = ceil_pow2(amax / 448.0f);
  const float inv = 1.0f / sf;
  sf_out = sf;
  out.assign(dq.begin(), dq.end());
  for (size_t i = 0; i < out.size(); ++i) out[i] = float_to_fp8_e4m3_bits(dq[i] * inv);
}

bool is_pow2_f32(float v) {
  const uint32_t b = __builtin_bit_cast(uint32_t, v);
  return v > 0.0f && (b & 0x7FFFFFu) == 0u && ((b >> 23) & 0xFFu) != 0u && ((b >> 23) & 0xFFu) != 255u;
}

std::vector<uint8_t> make_codes(int64_t n, uint64_t seed) {
  std::vector<uint8_t> v(static_cast<size_t>(n));
  uint64_t s = seed;
  for (int64_t i = 0; i < n; ++i) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    // Magnitudes spread over the e4m3 range incl. subnormals; the 0x7E mask
    // keeps the NaN code (0x7F) out.
    v[static_cast<size_t>(i)] = static_cast<uint8_t>(((s >> 33) & 0x7Eu) | (((s >> 63) & 1u) << 7));
  }
  return v;
}

}  // namespace

DGPP_TEST(fp8_ue8m0_ceil_pow2) {
  const float cases[] = {1.0f, 2.0f, 0.5f, 1.5f, 3.0f, 1e-4f, 448.0f, 0.001f, 1023.0f, 1024.0f};
  const float want[] = {1.0f, 2.0f, 0.5f, 2.0f, 4.0f, 0.0001220703125f, 512.0f, 0.001953125f, 1024.0f, 1024.0f};
  for (int i = 0; i < 10; ++i) {
    const float g = ceil_pow2(cases[i]);
    if (g != want[i] || !is_pow2_f32(g))
      throw std::runtime_error("ceil_pow2(" + std::to_string(cases[i]) + ") = " + std::to_string(g) + ", want " +
                               std::to_string(want[i]));
  }
}

DGPP_TEST(fp8_ue8m0_matches_the_reference) {
  // 256x256: four 128x128 blocks, each with its own source scale.
  const int64_t R = 256, C = 256;
  std::vector<uint8_t> codes = make_codes(R * C, 12345);
  std::vector<float> s128 = {1.0f, 0.0137f, 3.14159f, 0.00091f};
  std::vector<uint8_t> got(static_cast<size_t>(R) * C);
  std::vector<float> scales(64);  // 8x8 output grid
  requant_matrix(codes.data(), static_cast<size_t>(C), s128.data(), 2, R, C, got.data(), scales.data(), 1);

  std::vector<uint8_t> want_codes;
  for (int br = 0; br < 2; ++br) {
    for (int bc = 0; bc < 2; ++bc) {
      std::vector<uint8_t> blk;
      float sf = 0.0f;
      reference_block(codes, R, C, br * 128, br * 128 + 128, bc * 128, bc * 128 + 128, s128[br * 2 + bc], blk, sf);
      for (int64_t r = 0; r < 128; ++r)
        for (int64_t c = 0; c < 128; ++c) {
          const size_t gi = static_cast<size_t>((br * 128 + r) * C + bc * 128 + c);
          if (got[gi] != blk[static_cast<size_t>(r * 128 + c)])
            throw std::runtime_error("code mismatch at (" + std::to_string(gi) + ")");
          // The block's scale over its 32x32 cells, replicated.
          for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
              const size_t si = static_cast<size_t>((br * 4 + i) * 8 + bc * 4 + j);
              if (scales[si] != sf || !is_pow2_f32(scales[si]))
                throw std::runtime_error("scale mismatch at cell " + std::to_string(si));
            }
        }
    }
  }
}

DGPP_TEST(fp8_ue8m0_compact_grid_is_the_expanded_grid_subsampled) {
  // qwen4 plan 4e: the compact 128 x 128 grid the decode GEMV reads must hold
  // exactly the cells the 32x32 grid replicates — partial edge blocks too
  // (192 x 200: two block rows, the second half height; two block cols, the
  // second 72 wide).
  const int64_t R = 192, C = 200;
  const std::vector<uint8_t> codes = make_codes(R * C, 9090);
  const std::vector<float> s128 = {1.0f, 0.0137f, 3.14159f, 0.00091f};  // 2 x 2 source blocks
  for (int threads : {1, 3}) {
    std::vector<uint8_t> got(static_cast<size_t>(R) * C);
    const int64_t ors = (R + 31) / 32, ocs = (C + 31) / 32;
    std::vector<float> scales(static_cast<size_t>(ors * ocs), -1.0f);
    const int64_t crs = (R + 127) / 128, ccs = (C + 127) / 128;  // 2 x 2
    std::vector<float> compact(static_cast<size_t>(crs * ccs), -1.0f);
    requant_matrix(codes.data(), static_cast<size_t>(C), s128.data(), 2, R, C, got.data(), scales.data(), threads,
                   compact.data(), ccs);
    for (int64_t br = 0; br < crs; ++br)
      for (int64_t bc = 0; bc < ccs; ++bc) {
        const float want = scales[static_cast<size_t>((br * 4) * ocs + bc * 4)];
        if (compact[static_cast<size_t>(br * ccs + bc)] != want || !is_pow2_f32(want))
          throw std::runtime_error("compact cell (" + std::to_string(br) + ", " + std::to_string(bc) +
                                   ") is not the expanded grid's corner cell");
        // ... and that corner is the whole (existing) 32x32 cell block's value.
        for (int64_t i = 0; i < std::min<int64_t>(4, ors - br * 4); ++i)
          for (int64_t j = 0; j < std::min<int64_t>(4, ocs - bc * 4); ++j)
            if (scales[static_cast<size_t>((br * 4 + i) * ocs + bc * 4 + j)] != want)
              throw std::runtime_error("expanded cell block is not constant");
      }
  }
}

DGPP_TEST(fp8_ue8m0_error_within_one_e4m3_rounding) {
  // The dequantized matrix stays within the recipe's tolerance: the
  // re-encoding's error is at most half a quantum of the e4m3 grid at the
  // new (power-of-two) scale — relative (|orig|/16) for normal-zone values,
  // an absolute floor (2^-10 x sf) for the subnormal zone, whose smallest
  // nonzero codes round away entirely.
  const int64_t R = 128, C = 128;
  std::vector<uint8_t> codes = make_codes(R * C, 777);
  std::vector<float> s128 = {0.021f};
  std::vector<uint8_t> got(static_cast<size_t>(R) * C);
  std::vector<float> scales(16);
  requant_matrix(codes.data(), static_cast<size_t>(C), s128.data(), 1, R, C, got.data(), scales.data(), 1);
  const float sf = scales[0];
  const float floor_err = std::ldexp(1.0f, -10) * sf;
  for (int64_t i = 0; i < R * C; ++i) {
    const float orig = fp8_e4m3_bits_to_float(codes[static_cast<size_t>(i)]) * s128[0];
    const float now = fp8_e4m3_bits_to_float(got[static_cast<size_t>(i)]) * sf;
    const float err = std::fabs(now - orig);
    const float tol = std::fabs(orig) * 0.0625f + floor_err;
    if (err > tol)
      throw std::runtime_error("element " + std::to_string(i) + ": |" + std::to_string(now) + " - " +
                               std::to_string(orig) + "| = " + std::to_string(err));
  }
}

DGPP_TEST(fp8_ue8m0_in_place_equals_out_of_place) {
  // The loader re-encodes the payload in place (each block read before it
  // is written): the result must equal the out-of-place one exactly.
  const int64_t R = 128, C = 256;
  const std::vector<uint8_t> codes = make_codes(R * C, 4242);
  const std::vector<float> s128 = {0.5f, 0.0031f};
  std::vector<uint8_t> inplace(codes), oop(codes);
  std::vector<float> sc_i(4 * 8), sc_o(4 * 8);
  requant_matrix(inplace.data(), static_cast<size_t>(C), s128.data(), 2, R, C, inplace.data(), sc_i.data(), 1);
  requant_matrix(oop.data(), static_cast<size_t>(C), s128.data(), 2, R, C, oop.data(), sc_o.data(), 1);
  if (inplace != oop || sc_i != sc_o) throw std::runtime_error("in-place re-encode diverged");
}

DGPP_TEST(fp8_ue8m0_zero_block_gets_unit_scale) {
  // An all-zero block: amax clamps at 1e-4, the scale is that clamped
  // value's power-of-two ceiling, and every code stays zero.
  const int64_t R = 128, C = 128;
  std::vector<uint8_t> codes(static_cast<size_t>(R) * C, 0);
  std::vector<float> s128 = {0.25f};
  std::vector<uint8_t> got(static_cast<size_t>(R) * C, 0xFF);
  std::vector<float> scales(16, -1.0f);
  requant_matrix(codes.data(), static_cast<size_t>(C), s128.data(), 1, R, C, got.data(), scales.data(), 1);
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i] != 0) throw std::runtime_error("zero block code perturbed");
  for (float s : scales)
    if (s != ceil_pow2(1e-4f / 448.0f)) throw std::runtime_error("zero block scale wrong");
}