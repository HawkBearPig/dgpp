// The grouped MoE GEMM with E4M3 activations and MXFP4 weights
// (src/kernels/moe_a8w4.cu) and the quantizers that feed it
// (src/kernels/act_quant.cu):
//  1. the quantizer's codes and scale bytes against the host helpers, and
//     its BF16 rows against launch_act_qdq_fp8_block (bitwise);
//  2. layouts: against an fp64 host dot of the same quantized operands, so
//     only the fp32 summation may differ, on a ragged shape and on the
//     DeepSeek-V4.1 shapes;
//  3. the BF16 output form against the FP32 one rounded (bitwise);
//  4. against the BF16-activation kernel on the dequantized rows (the same
//     real sums in another order);
//  5. the SwiGLU producer's codes against its quantize-dequantize form;
//  6. the tile-list grid against the segment grid (bitwise), on even
//     routing and with one expert in every token's routes (the shape of a
//     DeepSeek-V4.1 layer, where the segment grid is mostly empty blocks);
//  7. speed at prefill shapes against launch_moe_grouped_mma_fp4_*, both
//     grids, both routings;
//  8. the FP8-weight form (the shared expert's shapes, one segment of every
//     token) against the fp64 dot, the BF16-activation fp8 kernel and its
//     own BF16 output, with speed;
//  9. the dense launcher (the attention projections' shapes) against the
//     grouped launch of the same product (bitwise) and, with speed, the
//     fp8-weight tile GEMM the BF16 rows take.
//   moe_a8w4_test [--tokens T] [--experts E] [--topk K] [--no-speed]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/act_quant.hpp"
#include "kernels/gemm.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/moe_a8w4.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/scale_gemm.hpp"

using namespace dgpp;

namespace {

double e2m1(uint8_t nib) {
  static const double mag[8] = {0., 0.5, 1., 1.5, 2., 3., 4., 6.};
  return (nib & 8) ? -mag[nib & 7] : mag[nib & 7];
}
double e4m3(uint8_t b) {
  __nv_fp8_e4m3 v;
  v.__x = b;
  return static_cast<double>(static_cast<float>(v));
}
double e8m0(uint8_t b) { return std::ldexp(1.0, static_cast<int>(b) - 127); }
uint16_t bf16(float f) {
  const __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}
template <typename T>
T* dev(const std::vector<T>& h) {
  T* d = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
  DGPP_CUDA_OK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
template <typename T>
T* dev_alloc(size_t n) {
  T* d = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&d, std::max<size_t>(1, n) * sizeof(T)));
  DGPP_CUDA_OK(cudaMemset(d, 0xA5, std::max<size_t>(1, n) * sizeof(T)));
  return d;
}
template <typename T>
std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  DGPP_CUDA_OK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

struct Matrix {  // one expert's MXFP4 matrix [n, k]
  std::vector<uint8_t> codes, scales;
};

struct Case {
  int tokens, experts, topk, n, k;
  std::vector<uint16_t> act;      // [tokens, k] bf16
  std::vector<Matrix> w;          // per expert
  std::vector<MoeSegment> segs;
  std::vector<int32_t> act_rows;  // [routed rows] -> token
  int max_rows = 0;
};

// hot: expert 0 is one of every token's routes.
Case make_case(int tokens, int experts, int topk, int n, int k, uint32_t seed, bool hot) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> scale(112, 124);  // 2^-15 .. 2^-3
  Case c{tokens, experts, topk, n, k, {}, {}, {}, {}, 0};
  c.act.resize(static_cast<size_t>(tokens) * k);
  for (size_t i = 0; i < c.act.size(); ++i) {
    float x = nd(rng);
    const int roll = byte(rng);
    if (roll == 0) x *= 20.f;  // outliers, as real hidden states have
    if (roll == 1) x = 0.f;
    c.act[i] = bf16(x);
  }
  // A silent group and a silent row: the 1e-4 floor on the absmax.
  for (int j = 0; j < 32 && j < k; ++j) c.act[j] = 0;
  if (tokens > 1)
    for (int j = 0; j < k; ++j) c.act[static_cast<size_t>(k) + j] = bf16(1e-7f * static_cast<float>(j % 3));
  for (int e = 0; e < experts; ++e) {
    Matrix m;
    m.codes.resize(static_cast<size_t>(n) * k / 2);
    for (auto& b : m.codes) b = static_cast<uint8_t>(byte(rng));
    m.scales.resize(static_cast<size_t>(n) * k / 32);
    for (auto& s : m.scales) s = static_cast<uint8_t>(scale(rng));
    c.w.push_back(std::move(m));
  }
  // Routing: each token picks topk distinct experts; segments by expert.
  std::vector<std::vector<int>> by_expert(static_cast<size_t>(experts));
  std::uniform_int_distribution<int> pick(0, experts - 1);
  for (int t = 0; t < tokens; ++t) {
    std::vector<int> chosen;
    if (hot) chosen.push_back(0);
    while (static_cast<int>(chosen.size()) < std::min(topk, experts)) {
      const int e = pick(rng);
      bool dup = false;
      for (int x : chosen) dup |= x == e;
      if (!dup) chosen.push_back(e);
    }
    for (int e : chosen) by_expert[static_cast<size_t>(e)].push_back(t);
  }
  int row = 0;
  for (int e = 0; e < experts; ++e) {
    const auto& toks = by_expert[static_cast<size_t>(e)];
    if (toks.empty()) continue;
    c.segs.push_back(MoeSegment{row, static_cast<int32_t>(toks.size()), e});
    for (int t : toks) c.act_rows.push_back(t);
    row += static_cast<int>(toks.size());
    c.max_rows = std::max(c.max_rows, static_cast<int>(toks.size()));
  }
  return c;
}

struct Device {
  std::vector<void*> bufs;
  MoeExpertView* views = nullptr;
};

Device upload(const Case& c) {
  Device d;
  std::vector<MoeExpertView> views(static_cast<size_t>(c.experts) * 3);
  for (int e = 0; e < c.experts; ++e) {
    uint8_t* codes = dev(c.w[static_cast<size_t>(e)].codes);
    uint8_t* scales = dev(c.w[static_cast<size_t>(e)].scales);
    d.bufs.push_back(codes);
    d.bufs.push_back(scales);
    MoeExpertView v{codes, nullptr, scales, nullptr, 7, 7};
    v.fp4_group = kMxfp4Group;
    views[static_cast<size_t>(e) * 3] = v;
  }
  d.views = dev(views);
  return d;
}

int run(int tokens, int experts, int topk, int n, int k, bool check_all, bool speed, const char* label,
        bool hot = false) {
  const Case c = make_case(tokens, experts, topk, n, k, 4321u + static_cast<uint32_t>(n + k), hot);
  const Device d = upload(c);
  const int rows = static_cast<int>(c.act_rows.size());
  const int ns = static_cast<int>(c.segs.size());
  uint16_t* act = dev(c.act);
  MoeSegment* segs = dev(c.segs);
  int32_t* act_rows = dev(c.act_rows);
  const size_t ss = act_fp8_block_scale_stride(k);
  const size_t out_stride = static_cast<size_t>(n);
  auto* codes = dev_alloc<uint8_t>(static_cast<size_t>(tokens) * k);
  auto* scales = dev_alloc<uint8_t>(static_cast<size_t>(tokens) * ss);
  auto* qdq = dev_alloc<uint16_t>(static_cast<size_t>(tokens) * k);
  auto* qdq_ref = dev_alloc<uint16_t>(static_cast<size_t>(tokens) * k);
  auto* out8 = dev_alloc<float>(static_cast<size_t>(rows) * out_stride);
  auto* out8b = dev_alloc<uint16_t>(static_cast<size_t>(rows) * out_stride);
  auto* out16 = dev_alloc<float>(static_cast<size_t>(rows) * out_stride);
  auto* out8t = dev_alloc<float>(static_cast<size_t>(rows) * out_stride);
  auto* out8bt = dev_alloc<uint16_t>(static_cast<size_t>(rows) * out_stride);
  const int tile_cap = moe_tile_list_capacity(ns, rows, kMoeA8w4TileRows);
  auto* tiles = dev_alloc<MoeTile>(static_cast<size_t>(tile_cap));
  auto* tile_count = dev_alloc<int32_t>(1);
  int fails = 0;

  auto quant = [&] { launch_act_quant_fp8_block(act, k, codes, k, scales, ss, tokens, k, nullptr, qdq, k); };
  auto gemm8 = [&] {
    launch_moe_grouped_a8w4_f32(codes, k, scales, ss, act_rows, segs, ns, c.max_rows, d.views, 0, out8, out_stride, n,
                                k, nullptr);
  };
  auto gemm8b = [&] {
    launch_moe_grouped_a8w4_bf16(codes, k, scales, ss, act_rows, segs, ns, c.max_rows, d.views, 0, out8b, out_stride,
                                 n, k, nullptr);
  };
  auto gemm16 = [&] {
    launch_moe_grouped_mma_fp4_f32(qdq, k, segs, ns, c.max_rows, 0, d.views, 0, out16, out_stride, n, k, nullptr,
                                   act_rows, kMxfp4Group);
  };
  // The tile-list grid (max_rows is not read).
  auto gemm8t = [&] {
    launch_moe_grouped_a8w4_f32(codes, k, scales, ss, act_rows, segs, ns, 0, d.views, 0, out8t, out_stride, n, k,
                                nullptr, tiles, tile_count, tile_cap);
  };
  auto gemm8bt = [&] {
    launch_moe_grouped_a8w4_bf16(codes, k, scales, ss, act_rows, segs, ns, 0, d.views, 0, out8bt, out_stride, n, k,
                                 nullptr, tiles, tile_count, tile_cap);
  };
  quant();
  launch_act_qdq_fp8_block(act, k, qdq_ref, k, tokens, k, nullptr);
  launch_moe_tile_list(segs, ns, kMoeA8w4TileRows, tiles, tile_count, nullptr);
  gemm8();
  gemm8b();
  gemm16();
  gemm8t();
  gemm8bt();
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  const auto qc = host(codes, static_cast<size_t>(tokens) * k);
  const auto qs = host(scales, static_cast<size_t>(tokens) * ss);
  const auto qy = host(qdq, static_cast<size_t>(tokens) * k);
  const auto qr = host(qdq_ref, static_cast<size_t>(tokens) * k);
  const auto o8 = host(out8, static_cast<size_t>(rows) * out_stride);
  const auto o8b = host(out8b, static_cast<size_t>(rows) * out_stride);
  const auto o16 = host(out16, static_cast<size_t>(rows) * out_stride);
  const auto o8t = host(out8t, static_cast<size_t>(rows) * out_stride);
  const auto o8bt = host(out8bt, static_cast<size_t>(rows) * out_stride);

  // The specialized tiles copy scale pairs in aligned words. Give the
  // busiest expert a byte-offset scale table in both K geometries.
  if (hot && ((n == 576 && k == 5120) || (n == 5120 && k == 576))) {
    auto shifted = c.w.front().scales;
    shifted.insert(shifted.begin(), 0);
    auto* bytes = dev(shifted);
    auto views = host(d.views, static_cast<size_t>(experts) * 3);
    views.front().fp4_scales = bytes + 1;
    auto* alternate = dev(views);
    DGPP_CUDA_OK(cudaMemset(out8bt, 0, o8bt.size() * sizeof(uint16_t)));
    launch_moe_grouped_a8w4_bf16(codes, k, scales, ss, act_rows, segs, ns, 0, alternate, 0, out8bt,
                                 out_stride, n, k, nullptr, tiles, tile_count, tile_cap);
    if (host(out8bt, o8bt.size()) != o8b) {
      std::printf("[FAIL] %s byte-offset scales changed the tiled result\n", label);
      ++fails;
    }
    DGPP_CUDA_OK(cudaFree(alternate));
    DGPP_CUDA_OK(cudaFree(bytes));
  }

  // 1. the quantizer against the host helpers; its BF16 rows against the qdq launch.
  {
    size_t bad_codes = 0, bad_scales = 0, bad_y = 0;
    const int row_step = check_all ? 1 : std::max(1, tokens / 64);
    for (int r = 0; r < tokens; r += row_step) {
      for (int g = 0; g < k / 32; ++g) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j)
          amax = std::max(amax, std::fabs(bf16_bits_to_float(c.act[static_cast<size_t>(r) * k + g * 32 + j])));
        const uint8_t sb = latent_fp8_block_scale_byte(amax);
        const float s = e8m0_byte_to_float(sb);
        bad_scales += qs[static_cast<size_t>(r) * ss + g] != sb;
        for (int j = 0; j < 32; ++j) {
          const size_t at = static_cast<size_t>(r) * k + g * 32 + j;
          const uint8_t code = latent_fp8_block_encode(bf16_bits_to_float(c.act[at]), s);
          bad_codes += qc[at] != code;
          bad_y += qy[at] != latent_fp8_block_decode_bf16(code, s);
        }
      }
    }
    const bool same = std::memcmp(qy.data(), qr.data(), qy.size() * 2) == 0;
    std::printf("[ .. ] %s quantizer: %zu codes, %zu scales, %zu rows' values off the host's; qdq launch %s\n", label,
                bad_codes, bad_scales, bad_y, same ? "bitwise" : "DIFFERS");
    if (bad_codes || bad_scales || bad_y || !same) {
      std::printf("[FAIL] %s: the quantizer's codes are not the reference's\n", label);
      ++fails;
    }
  }

  // 2. layouts: the fp64 dot of the quantized operands.
  {
    double worst = 0;
    size_t checked = 0;
    for (const MoeSegment& s : c.segs) {
      const Matrix& m = c.w[static_cast<size_t>(s.expert)];
      const int row_step = check_all ? 1 : std::max(1, s.rows / 3);
      const int col_step = check_all ? 1 : 37;
      for (int r = 0; r < s.rows; r += row_step) {
        const int tok = c.act_rows[static_cast<size_t>(s.row0 + r)];
        for (int col = 0; col < n; col += col_step) {
          double dot = 0, mag = 0;
          for (int kk = 0; kk < k; ++kk) {
            const double a = e4m3(qc[static_cast<size_t>(tok) * k + kk]) * e8m0(qs[static_cast<size_t>(tok) * ss + kk / 32]);
            const uint8_t wb = m.codes[static_cast<size_t>(col) * k / 2 + kk / 2];
            const double w = e2m1(kk % 2 ? wb >> 4 : wb & 15) * e8m0(m.scales[static_cast<size_t>(col) * (k / 32) + kk / 32]);
            dot += a * w;
            mag += std::fabs(a * w);
          }
          const double got = o8[static_cast<size_t>(s.row0 + r) * out_stride + col];
          worst = std::max(worst, std::fabs(got - dot) / (mag + 1e-30));
          ++checked;
        }
      }
    }
    std::printf("[ .. ] %s layouts: worst |got - fp64| / sum|terms| = %.3g over %zu outputs\n", label, worst, checked);
    if (!(worst < 1e-5)) {
      std::printf("[FAIL] %s: the kernel does not compute the quantized dot\n", label);
      ++fails;
    }
  }

  // 3. the BF16 output form: the FP32 form rounded.
  {
    size_t bad = 0;
    for (size_t i = 0; i < o8.size(); ++i) bad += o8b[i] != bf16(o8[i]);
    std::printf("[ .. ] %s bf16 output: %zu of %zu differ from the rounded fp32 form\n", label, bad, o8.size());
    if (bad) {
      std::printf("[FAIL] %s: the two output forms disagree\n", label);
      ++fails;
    }
  }

  // 4. the same sums on the BF16-activation kernel (the dequantized rows).
  {
    double num = 0, den = 0;
    for (size_t i = 0; i < o8.size(); ++i) {
      num += (static_cast<double>(o8[i]) - o16[i]) * (static_cast<double>(o8[i]) - o16[i]);
      den += static_cast<double>(o16[i]) * o16[i];
    }
    const double rel = std::sqrt(num / (den + 1e-300));
    std::printf("[ .. ] %s against the BF16-activation kernel: relative l2 %.3g\n", label, rel);
    if (!(rel < 1e-5)) {
      std::printf("[FAIL] %s: the two kernels' sums differ beyond summation order\n", label);
      ++fails;
    }
  }

  // 5. the SwiGLU producer's codes against its quantize-dequantize form
  // (the first rows as gate and up, a weight per row).
  if (tokens >= 2) {
    const int pr = std::min(tokens / 2, 64);
    std::vector<float> weights(static_cast<size_t>(pr));
    for (int r = 0; r < pr; ++r) weights[static_cast<size_t>(r)] = 0.05f + 0.013f * static_cast<float>(r % 17);
    float* w_dev = dev(weights);
    auto* pc = dev_alloc<uint8_t>(static_cast<size_t>(pr) * k);
    auto* ps = dev_alloc<uint8_t>(static_cast<size_t>(pr) * ss);
    auto* py = dev_alloc<uint16_t>(static_cast<size_t>(pr) * k);
    const uint16_t* gate = act;
    const uint16_t* up = act + static_cast<size_t>(pr) * k;
    launch_swiglu_weight_act_quant_fp8_block(gate, up, k, pc, k, ps, ss, pr, k, 10.0f, w_dev, nullptr);
    launch_swiglu_weight_act_qdq_fp8_block(gate, up, k, py, pr, k, 10.0f, w_dev, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const auto hc = host(pc, static_cast<size_t>(pr) * k);
    const auto hs = host(ps, static_cast<size_t>(pr) * ss);
    const auto hy = host(py, static_cast<size_t>(pr) * k);
    size_t bad = 0;
    for (int r = 0; r < pr; ++r)
      for (int j = 0; j < k; ++j) {
        const size_t at = static_cast<size_t>(r) * k + j;
        const float s = e8m0_byte_to_float(hs[static_cast<size_t>(r) * ss + j / 32]);
        bad += latent_fp8_block_decode_bf16(hc[at], s) != hy[at];
      }
    std::printf("[ .. ] %s swiglu producer: %zu of %d values differ from the qdq form\n", label, bad, pr * k);
    if (bad) {
      std::printf("[FAIL] %s: the SwiGLU producer's codes are not its qdq form's\n", label);
      ++fails;
    }
    cudaFree(w_dev);
    cudaFree(pc);
    cudaFree(ps);
    cudaFree(py);
  }

  // 6. the tile-list grid: the segment grid's outputs, every one.
  {
    const int count = host(tile_count, 1)[0];
    int want = 0;
    for (const MoeSegment& sg : c.segs) want += (sg.rows + kMoeA8w4TileRows - 1) / kMoeA8w4TileRows;
    const bool f32_same = std::memcmp(o8t.data(), o8.data(), o8.size() * sizeof(float)) == 0;
    const bool bf16_same = std::memcmp(o8bt.data(), o8b.data(), o8b.size() * sizeof(uint16_t)) == 0;
    std::printf("[ .. ] %s tile list: %d tiles (%d expected, capacity %d); fp32 rows %s, bf16 rows %s\n", label, count,
                want, tile_cap, f32_same ? "bitwise" : "DIFFER", bf16_same ? "bitwise" : "DIFFER");
    if (count != want || count > tile_cap || !f32_same || !bf16_same) {
      std::printf("[FAIL] %s: the tile-list grid is not the segment grid's result\n", label);
      ++fails;
    }
  }

  // 7. speed.
  if (speed) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto time = [&](auto f) {
      for (int i = 0; i < 3; ++i) f();
      cudaEventRecord(e0);
      for (int i = 0; i < 20; ++i) f();
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms = 0;
      cudaEventElapsedTime(&ms, e0, e1);
      return ms / 20;
    };
    auto qdq_only = [&] { launch_act_qdq_fp8_block(act, k, qdq_ref, k, tokens, k, nullptr); };
    auto quant_only = [&] { launch_act_quant_fp8_block(act, k, codes, k, scales, ss, tokens, k, nullptr); };
    auto gemm16b = [&] {
      launch_moe_grouped_mma_fp4_bf16(qdq, k, segs, ns, c.max_rows, 0, d.views, 0,
                                      reinterpret_cast<uint16_t*>(out16), out_stride, n, k, nullptr, act_rows,
                                      kMxfp4Group);
    };
    const float t16 = time(gemm16), t16b = time(gemm16b), t8 = time(gemm8), t8b = time(gemm8b);
    const float t8t = time(gemm8t), t8bt = time(gemm8bt);
    const float tq = time(quant_only), tqdq = time(qdq_only);
    const double flop = 2.0 * rows * n * k;
    std::printf("[ .. ] %s %d rows (%d segments, longest %d) x n %d x k %d:\n", label, rows, ns, c.max_rows, n, k);
    std::printf("[ .. ]   BF16 activations: f32 out %.3f ms (%.1f TF), bf16 out %.3f ms (%.1f TF); qdq %.3f ms\n", t16,
                flop / t16 / 1e9, t16b, flop / t16b / 1e9, tqdq);
    std::printf("[ .. ]   E4M3 activations: f32 out %.3f ms (%.1f TF), bf16 out %.3f ms (%.1f TF); quantize %.3f ms\n",
                t8, flop / t8 / 1e9, t8b, flop / t8b / 1e9, tq);
    std::printf("[ .. ]   E4M3 activations, tile list: f32 out %.3f ms (%.1f TF), bf16 out %.3f ms (%.1f TF)\n", t8t,
                flop / t8t / 1e9, t8bt, flop / t8bt / 1e9);
    std::printf("[ .. ]   speedup f32 %.2fx, bf16 %.2fx; tile list over the BF16 kernel f32 %.2fx, bf16 %.2fx\n",
                t16 / t8, t16b / t8b, t16 / t8t, t16b / t8bt);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  }
  for (auto* p : d.bufs) cudaFree(p);
  cudaFree(d.views);
  cudaFree(act);
  cudaFree(segs);
  cudaFree(act_rows);
  cudaFree(codes);
  cudaFree(scales);
  cudaFree(qdq);
  cudaFree(qdq_ref);
  cudaFree(out8);
  cudaFree(out8b);
  cudaFree(out16);
  cudaFree(out8t);
  cudaFree(out8bt);
  cudaFree(tiles);
  cudaFree(tile_count);
  return fails;
}

// The owner projects slices of the same rows. Exercise both leading
// dimensions, a partial scale tile and a cache hit with new scale buffers.
int check_mxfp8_projections() {
  CublasLtGemm gemm;
  constexpr int m = 1057;
  struct Shape { int n, k, sa, so; };
  std::mt19937 rng(41214);
  int failures = 0;
  for (auto [n, k, sa, so] : {Shape{8192, 1280, 1280, 32768}, Shape{1024, 4096, 32768, 8192},
                               Shape{5120, 2048, 8192, 5120}, Shape{1280, 5120, 5120, 1280},
                               Shape{576, 5120, sizeof(FlashMoeRow), 576}}) {
    // The shared gate and up read both inputs at the packed row stride.
    const int ss = n == 576 ? sa : sa / 32;
    std::vector<uint8_t> acts(m * sa), weights(n * k), scales(m * ss);
    std::vector<float> wscales(n / 32 * (k / 32));
    for (auto* v : {&acts, &weights})
      for (auto& x : *v) x = (rng() % 127) | (rng() & 128);
    for (auto& x : scales) x = 112 + rng() % 13;
    for (auto& x : wscales) x = std::ldexp(1.f, int(rng() % 13) - 15);
    auto* a = dev(acts);
    auto* w = dev(weights);
    auto* as = dev(scales);
    auto* ws = dev(wscales);
    const size_t count = size_t(m) * so;
    auto* expected = dev_alloc<uint16_t>(count);
    auto* out = dev_alloc<uint16_t>(count);
    const size_t bytes = size_t((m + 127) / 128 + (n + 127) / 128) * 128 * (k / 32);
    auto* scratch = dev_alloc<uint8_t>(bytes * 2);
    DGPP_CUDA_OK(cudaMemset(expected, 0xcd, count * 2));
    launch_dense_a8w8_bf16(a, sa, as, ss, w, ws, expected, so, m, n, k, nullptr);
    const auto reference = host(expected, count);
    auto run = [&](uint8_t* buf, size_t cap) {
      return gemm.try_mxfp8_bf16(a, sa, as, ss, w, ws, out, so, m, n, k, buf, cap, nullptr);
    };
    if (run(scratch, bytes - 1)) ++failures;
    for (auto* buf : {scratch, scratch + bytes}) {
      DGPP_CUDA_OK(cudaMemset(scratch, 0xcd, 2 * bytes));
      DGPP_CUDA_OK(cudaMemset(out, 0xcd, count * 2));
      if (!run(buf, bytes) || host(out, count) != reference) {
        std::printf("[FAIL] MXFP8 projection %d x %d x %d\n", m, n, k);
        ++failures;
      }
    }
    for (void* p : std::vector<void*>{a, w, as, ws, expected, out, scratch}) cudaFree(p);
  }
  return failures;
}

// Use the original two launches as the bitwise reference. The shared
// segment is contiguous, but each output needs six scattered routed rows.
// Include repeated IDs, partial tiles and a later range processed first.
int check_flash_finish() {
  constexpr int rows = 137, h = 5120, k = 576, routes = 6, split = 66;
  constexpr int tk = rows * routes;
  std::mt19937 rng(5120576);
  std::vector<uint8_t> x(rows * k), s(rows * 20), w(h * k);
  std::vector<float> ws((h / 32) * (k / 32));
  for (auto* v : {&x, &w})
    for (auto& e : *v) e = (rng() % 127) | (rng() & 128);
  for (auto& e : s) e = 112 + rng() % 13;
  for (auto& e : ws) e = std::ldexp(1.f, int(rng() % 13) - 15);
  std::vector<int32_t> ids(tk);
  for (auto& id : ids) id = rng() % 19;
  std::vector<uint16_t> down((tk + rows) * h);
  for (auto& v : down) v = bf16(std::ldexp(int(rng() % 511) - 255.f, int(rng() % 35) - 18));
  auto* codes = dev(x);
  auto* scales = dev(s);
  auto* weight = dev(w);
  auto* weight_scale = dev(ws);
  auto* id = dev(ids);
  auto* coeff = dev(std::vector<float>(tk, 1.f));
  auto* all = dev(down);
  auto* row = dev_alloc<int32_t>(tk + rows);
  auto* slot = dev_alloc<int32_t>(tk);
  auto* seg = dev_alloc<MoeSegment>(20);
  auto* expected = dev_alloc<uint16_t>(rows * h);
  auto* result = dev_alloc<uint16_t>(rows * h);
  launch_moe_segment(id, rows, routes, 19, row, slot, seg, nullptr);
  launch_dense_a8w8_bf16(codes, k, scales, 20, weight, weight_scale, all + tk * h, h, rows, h, k, nullptr, 1);
  launch_moe_accum_ordered_bf16down(expected, all, h, slot, id, coeff, rows, routes, h, nullptr, tk);
  // Poison the shared rows to catch any dependence on a materialized projection.
  DGPP_CUDA_OK(cudaMemset(all + tk * h, 0xff, rows * h * sizeof(uint16_t)));
  for (int start : {split, 0})
    launch_flash_moe_finish(codes + start * k, scales + start * 20, weight, weight_scale, all, slot + start * routes,
                            result + start * h, start ? rows - split : split, nullptr);
  const bool ok = host(result, rows * h) == host(expected, rows * h);
  if (!ok) std::printf("[FAIL] fused Flash shared projection and ordered sum\n");
  for (void* p : std::vector<void*>{codes, scales, weight, weight_scale, id, coeff, all, row, slot, seg, expected, result})
    DGPP_CUDA_OK(cudaFree(p));
  return ok ? 0 : 1;
}

// The FP8-weight form: one segment of `tokens` rows against an [n, k] E4M3
// matrix with power-of-two F32 scales on the 32 x 32 grid.
// grouped_ref: also against the BF16-activation grouped kernel (the shared
// expert's shapes). The dense launcher is checked on every shape.
int run_w8(int tokens, int n, int k, bool check_all, bool speed, const char* label, bool grouped_ref = true) {
  std::mt19937 rng(977u + static_cast<uint32_t>(n + k));
  std::normal_distribution<float> nd(0.f, 1.f);
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_int_distribution<int> expo(-15, -3);
  std::vector<uint16_t> act_h(static_cast<size_t>(tokens) * k);
  for (auto& v : act_h) {
    float x = nd(rng);
    const int roll = byte(rng);
    if (roll == 0) x *= 20.f;
    if (roll == 1) x = 0.f;
    v = bf16(x);
  }
  std::vector<uint8_t> w_h(static_cast<size_t>(n) * k);
  for (auto& b : w_h) {
    int c = byte(rng);
    if ((c & 0x7F) == 0x7F) c ^= 1;  // no NaN codes
    b = static_cast<uint8_t>(c);
  }
  const int sr = (n + 31) / 32, sc = k / 32;
  std::vector<float> ws_h(static_cast<size_t>(sr) * sc);
  for (auto& v : ws_h) v = std::ldexp(1.0f, expo(rng));
  const std::vector<MoeSegment> segs_h{MoeSegment{0, tokens, 0}};
  uint16_t* act = dev(act_h);
  uint8_t* w = dev(w_h);
  float* ws = dev(ws_h);
  MoeSegment* segs = dev(segs_h);
  std::vector<MoeExpertView> views_h(3);
  views_h[0] = MoeExpertView{w, ws, nullptr, nullptr, 5, 5};
  MoeExpertView* views = dev(views_h);
  const size_t ss = act_fp8_block_scale_stride(k);
  const size_t os = static_cast<size_t>(n);
  auto* codes = dev_alloc<uint8_t>(static_cast<size_t>(tokens) * k);
  auto* scales = dev_alloc<uint8_t>(static_cast<size_t>(tokens) * ss);
  auto* qdq = dev_alloc<uint16_t>(static_cast<size_t>(tokens) * k);
  auto* out8 = dev_alloc<float>(static_cast<size_t>(tokens) * os);
  auto* out8b = dev_alloc<uint16_t>(static_cast<size_t>(tokens) * os);
  auto* out16 = dev_alloc<float>(static_cast<size_t>(tokens) * os);
  auto* outd = dev_alloc<uint16_t>(static_cast<size_t>(tokens) * os);
  auto* outt = dev_alloc<uint16_t>(static_cast<size_t>(tokens) * os);
  int fails = 0;
  auto dense = [&](int group) {
    launch_dense_a8w8_bf16(codes, k, scales, ss, w, ws, outd, os, tokens, n, k, nullptr, group);
  };
  auto tile16 = [&] {
    launch_scale_gemm_grid_bf16(qdq, k, w, ws, outt, tokens, n, k, nullptr, os, 5, 5, false, nullptr, 0, true);
  };
  auto gemm8 = [&] {
    launch_moe_grouped_a8w8_f32(codes, k, scales, ss, nullptr, segs, 1, tokens, views, 0, out8, os, n, k, nullptr);
  };
  auto gemm8b = [&] {
    launch_moe_grouped_a8w8_bf16(codes, k, scales, ss, nullptr, segs, 1, tokens, views, 0, out8b, os, n, k, nullptr);
  };
  auto gemm16 = [&] {
    launch_moe_grouped_mma_f32(qdq, k, segs, 1, tokens, 128, views, 0, out16, os, n, k, nullptr);
  };
  launch_act_quant_fp8_block(act, k, codes, k, scales, ss, tokens, k, nullptr, qdq, k);
  gemm8();
  gemm8b();
  if (grouped_ref) gemm16();
  dense(kDenseA8w8Group);
  // The tile GEMM on the shapes the attention runs through it.
  const bool tile_ref = !grouped_ref;
  if (tile_ref) tile16();
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  const auto qc = host(codes, static_cast<size_t>(tokens) * k);
  const auto qs = host(scales, static_cast<size_t>(tokens) * ss);
  const auto o8 = host(out8, static_cast<size_t>(tokens) * os);
  const auto o8b = host(out8b, static_cast<size_t>(tokens) * os);
  const auto o16 = grouped_ref ? host(out16, static_cast<size_t>(tokens) * os) : o8;
  const auto od = host(outd, static_cast<size_t>(tokens) * os);
  const auto ot = tile_ref ? host(outt, static_cast<size_t>(tokens) * os) : od;
  if (check_all) {
    // A caller can supply tightly packed scale rows, with the first
    // activation scale at any byte and the first weight scale at any
    // float. Include the last stage of a K with an odd number of pairs.
    auto* packed = dev_alloc<uint8_t>(static_cast<size_t>(tokens) * sc + 1);
    auto* offset = dev_alloc<float>(ws_h.size() + 1);
    DGPP_CUDA_OK(cudaMemcpy2D(packed + 1, sc, scales, ss, sc, tokens, cudaMemcpyDeviceToDevice));
    DGPP_CUDA_OK(cudaMemcpy(offset + 1, ws, ws_h.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    DGPP_CUDA_OK(cudaMemset(outd, 0, od.size() * sizeof(uint16_t)));
    launch_dense_a8w8_bf16(codes, k, packed + 1, sc, w, offset + 1, outd, os, tokens, n, k, nullptr);
    if (host(outd, od.size()) != od) {
      std::printf("[FAIL] %s: scale alignment changed the dense product\n", label);
      ++fails;
    }
    cudaFree(packed);
    cudaFree(offset);
  }
  {
    // The dense launcher: the grouped launch's BF16 rows, bit for bit; and
    // the tile GEMM over the rounded rows, the same sums in another order
    // (both rounded to BF16: a last-place difference is 2^-8 of a value).
    const bool same = std::memcmp(od.data(), o8b.data(), od.size() * sizeof(uint16_t)) == 0;
    double num = 0, den = 0;
    for (size_t i = 0; i < od.size(); ++i) {
      const double a = bf16_bits_to_float(od[i]), b = bf16_bits_to_float(ot[i]);
      num += (a - b) * (a - b);
      den += b * b;
    }
    const double rel = std::sqrt(num / (den + 1e-300));
    std::printf("[ .. ] %s dense launcher: %s the grouped launch; against the tile GEMM: relative l2 %.3g\n", label,
                same ? "bitwise" : "DIFFERS FROM", rel);
    if (!same || !(rel < 2e-3)) {
      std::printf("[FAIL] %s: the dense launcher is not the grouped product\n", label);
      ++fails;
    }
  }
  {
    double worst = 0;
    size_t checked = 0;
    const int row_step = check_all ? 1 : std::max(1, tokens / 5);
    const int col_step = check_all ? 1 : 37;
    for (int r = 0; r < tokens; r += row_step)
      for (int col = 0; col < n; col += col_step) {
        double dot = 0, mag = 0;
        for (int kk = 0; kk < k; ++kk) {
          const double a = e4m3(qc[static_cast<size_t>(r) * k + kk]) * e8m0(qs[static_cast<size_t>(r) * ss + kk / 32]);
          const double wv = e4m3(w_h[static_cast<size_t>(col) * k + kk]) *
                            static_cast<double>(ws_h[static_cast<size_t>(col / 32) * sc + kk / 32]);
          dot += a * wv;
          mag += std::fabs(a * wv);
        }
        worst = std::max(worst, std::fabs(o8[static_cast<size_t>(r) * os + col] - dot) / (mag + 1e-30));
        ++checked;
      }
    std::printf("[ .. ] %s layouts: worst |got - fp64| / sum|terms| = %.3g over %zu outputs\n", label, worst, checked);
    if (!(worst < 1e-5)) {
      std::printf("[FAIL] %s: the fp8-weight kernel does not compute the quantized dot\n", label);
      ++fails;
    }
  }
  {
    size_t bad = 0;
    double num = 0, den = 0;
    for (size_t i = 0; i < o8.size(); ++i) {
      bad += o8b[i] != bf16(o8[i]);
      num += (static_cast<double>(o8[i]) - o16[i]) * (static_cast<double>(o8[i]) - o16[i]);
      den += static_cast<double>(o16[i]) * o16[i];
    }
    const double rel = std::sqrt(num / (den + 1e-300));
    std::printf("[ .. ] %s bf16 output: %zu of %zu differ from the rounded fp32 form; against the BF16-activation "
                "kernel: relative l2 %.3g\n", label, bad, o8.size(), rel);
    if (bad || !(rel < 1e-5)) {
      std::printf("[FAIL] %s: the fp8-weight kernel's forms disagree\n", label);
      ++fails;
    }
  }
  if (speed) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    auto time = [&](auto f) {
      for (int i = 0; i < 3; ++i) f();
      cudaEventRecord(e0);
      for (int i = 0; i < 20; ++i) f();
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms = 0;
      cudaEventElapsedTime(&ms, e0, e1);
      return ms / 20;
    };
    auto gemm16b = [&] {
      launch_moe_grouped_mma_bf16(qdq, k, segs, 1, tokens, 128, views, 0, reinterpret_cast<uint16_t*>(out16), os, n, k,
                                  nullptr);
    };
    const double flop = 2.0 * tokens * n * k;
    if (grouped_ref) {
      const float t16 = time(gemm16), t16b = time(gemm16b), t8 = time(gemm8), t8b = time(gemm8b);
      std::printf("[ .. ] %s %d rows x n %d x k %d: BF16 activations f32 out %.3f ms (%.1f TF), bf16 out %.3f ms (%.1f TF); "
                  "E4M3 activations f32 out %.3f ms (%.1f TF), bf16 out %.3f ms (%.1f TF); speedup f32 %.2fx, bf16 %.2fx\n",
                  label, tokens, n, k, t16, flop / t16 / 1e9, t16b, flop / t16b / 1e9, t8, flop / t8 / 1e9, t8b,
                  flop / t8b / 1e9, t16 / t8, t16b / t8b);
    }
    // The dense launcher by its raster (m-tiles a pass over the weights; 0: all of them) and the tile GEMM.
    const float tt = tile_ref ? time(tile16) : 0.f;
    const float d1 = time([&] { dense(1); }), d8 = time([&] { dense(8); }), d32 = time([&] { dense(32); });
    const float d0 = time([&] { dense(0); });
    std::printf("[ .. ] %s dense %d rows x n %d x k %d: tile GEMM (BF16 rows) %.3f ms (%.1f TF); E4M3 codes group 1 "
                "%.3f ms, 8 %.3f ms (%.1f TF), 32 %.3f ms, all %.3f ms; speedup at 8 %.2fx\n",
                label, tokens, n, k, tt, flop / tt / 1e9, d1, d8, flop / d8 / 1e9, d32, d0, tt / d8);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  }
  for (void* q : std::initializer_list<void*>{act, w, ws, segs, views, codes, scales, qdq, out8, out8b, out16, outd, outt})
    cudaFree(q);
  return fails;
}

int check_flash_shared() {
  constexpr int H = 5120, I = 576, size = H * I, scales = size / (32 * 32);
  constexpr float limit = 4.f;
  std::mt19937 rng(9845);
  std::vector<uint8_t> codes(3 * size);
  std::vector<float> sf(3 * scales);
  std::vector<uint16_t> x(kFlashExpertRows * H);
  for (auto& c : codes) c = (rng() % 127) | ((rng() & 1) << 7);
  for (auto& s : sf) s = std::ldexp(1.f, -7 - int(rng() % 9));
  for (auto& v : x) v = float_to_bf16_bits(float(int(rng() % 1025) - 512) / 257.f);
  auto* w = dev(codes);
  auto* s = dev(sf);
  auto* input = dev(x);
  int failed = 0;
  for (int routes : {kFlashExpertRoutes, kFlashDraftRoutes}) {
    const int stride = routes + 1;
    for (int rows : {1, 2, 3, 4, 5, 7, 8, 9, 12, 26, 33, 56, 64, kFlashExpertRows}) {
      const int na = rows * stride * I, no = rows * stride * H;
      auto* act = dev_alloc<uint16_t>(na);
      auto* out = dev_alloc<float>(no);
      auto* a = act + routes * I;
      auto* z = out + routes * H;
      const int run = moe_shared_run_rows(rows, H);
      launch_moe_shared_run_gate_up_swiglu(input, H, w, s, w + size, s + scales, a, stride * I, rows,
                                           I, H, limit, run, 48, nullptr, 5, 5);
      launch_moe_shared_run_down(a, stride * I, w + 2 * size, s + 2 * scales, z, stride * H, rows, H, I,
                                 run, 48, nullptr, 5, 5);
      const auto ref_act = host(act, na);
      const auto ref_out = host(out, no);
      DGPP_CUDA_OK(cudaMemset(act, 0xA5, na * sizeof(uint16_t)));
      DGPP_CUDA_OK(cudaMemset(out, 0xA5, no * sizeof(float)));
      launch_flash_shared(input, w, s, w + size, s + scales, w + 2 * size, s + 2 * scales, a, z,
                          rows, routes, limit, nullptr);
      if (ref_act != host(act, na) || std::memcmp(ref_out.data(), host(out, no).data(), no * sizeof(float))) {
        std::printf("[FAIL] shared FP8 mismatch at %d rows, %d routes\n", rows, routes);
        ++failed;
      }
      cudaFree(act);
      cudaFree(out);
    }
  }
  cudaFree(w);
  cudaFree(s);
  cudaFree(input);
  return failed;
}

int check_flash_moe_rows() {
  constexpr int rows = 37, H = FlashMoeRow::hidden, K = FlashMoeRow::routed;
  std::vector<uint16_t> x(rows * H);
  std::vector<int32_t> ids(rows * K);
  std::vector<float> weights(rows * K);
  std::mt19937 rng(3929);
  for (int i = 0; i < rows * H; ++i) {
    const float v = i < 32 ? 0.f : std::ldexp(float(int(rng() % 513) - 256), (i / 32) % 24 - 17);
    x[i] = float_to_bf16_bits(v);
  }
  for (int i = 0; i < rows * K; ++i) {
    ids[i] = static_cast<int32_t>(rng() % 384);
    weights[i] = i == 0 ? -0.f : static_cast<float>(rng()) / 4294967296.f;
  }
  auto* dx = dev(x);
  auto* di = dev(ids);
  auto* dw = dev(weights);
  auto* packed = dev_alloc<FlashMoeRow>(rows);
  auto* codes = dev_alloc<uint8_t>(rows * H);
  auto* scales = dev_alloc<uint8_t>(rows * H / 32);
  auto* expanded = dev_alloc<uint16_t>(rows * H);
  launch_act_quant_fp8_block(dx, H, codes, H, scales, H / 32, rows, H, 0, expanded, H);
  // Write two disjoint ranges in reverse order, including a partial last warp.
  constexpr int cut = 19;
  launch_pack_flash_moe_rows(dx + cut * H, di + cut * K, dw + cut * K, packed + cut, rows - cut, 0);
  launch_pack_flash_moe_rows(dx, di, dw, packed, cut, 0);
  DGPP_CUDA_OK(cudaMemset(di, 0xff, ids.size() * sizeof(int32_t)));
  DGPP_CUDA_OK(cudaMemset(dw, 0xff, weights.size() * sizeof(float)));
  launch_unpack_flash_routes(packed, di, dw, rows, 0);
  launch_expand_flash_moe_rows(packed, dx, rows, 0);
  const auto stored = host(packed, rows);
  const auto want_codes = host(codes, rows * H);
  const auto want_scales = host(scales, rows * H / 32);
  const auto got_weights = host(dw, rows * K);
  bool ok = host(di, rows * K) == ids && host(dx, rows * H) == host(expanded, rows * H) &&
            std::memcmp(weights.data(), got_weights.data(), weights.size() * sizeof(float)) == 0;
  for (int i = 0; i < rows; ++i) {
    ok &= std::memcmp(stored[i].codes, want_codes.data() + i * H, H) == 0;
    ok &= std::memcmp(stored[i].scales, want_scales.data() + i * (H / 32), H / 32) == 0;
    for (auto word : stored[i].padding) ok &= word == 0;
  }
  cudaFree(dx);
  cudaFree(di);
  cudaFree(dw);
  cudaFree(packed);
  cudaFree(codes);
  cudaFree(scales);
  cudaFree(expanded);
  std::printf("[%s] packed Flash expert inputs and expanded rows match the native path\n", ok ? " OK " : "FAIL");
  return ok ? 0 : 1;
}

// Exercise both consumers of the resident strip layout on the very same
// allocation. A single nonzero input makes the gate and up dots exact.
// Holes and shared slots retain their poison. Compare changed down dots
// to FP64, since the activation feeds a different addition tree there.
int check_flash_expert_layout(int routes_per_token) {
  const int slots = routes_per_token + 1;
  constexpr int H = 5120, I = 576, E = 11, T = kFlashExpertRows;
  constexpr int matrix = H * I / 2, count = matrix * 3 * E;
  std::vector<uint8_t> payload(count), scales(count / 16);
  std::mt19937 rng(186);
  for (auto& v : payload) v = rng();
  for (auto& v : scales) v = 117 + rng() % 5;
  std::vector<uint16_t> x(T * H);
  std::vector<int32_t> ids(T * routes_per_token);
  std::vector<int64_t> positions(T);
  for (int t = 0; t < T; ++t) {
    positions[t] = t % 13 == 1 ? -1 : t;
    x[t * H + (t * 307 + 31) % H] = bf16(t % 2 ? -1.f : 1.f);
    for (int j = 0; j < routes_per_token; ++j)
      ids[t * routes_per_token + j] = j == 0 ? 0 : 1 + (t + j) % (E - 1);
  }
  auto* w = dev(payload);
  auto* s = dev(scales);
  std::vector<MoeExpertView> table(3 * E);
  for (int i = 0; i < 3 * E; ++i) {
    table[i].payload = w + i * matrix;
    table[i].fp4_scales = s + i * (matrix / 16);
  }
  auto* views = dev(table);
  auto* hidden = dev(x);
  auto* routes = dev(ids);
  auto* pos = dev(positions);
  auto* act = dev_alloc<uint16_t>(T * slots * I);
  auto* out = dev_alloc<float>(T * slots * H);
  auto* scratch = dev_alloc<uint8_t>(kFlashExpertPlanBytes);
  auto* pairs = dev_alloc<int32_t>(T * slots);
  auto* order = dev_alloc<int32_t>(T * slots);
  auto* counter = dev(std::vector<int>(2));
  std::vector<uint8_t> codes(T * H), exponents(T * H / 32);
  for (auto& v : codes) v = 0x28 + rng() % 32;
  for (auto& v : exponents) v = 121 + rng() % 5;
  auto* ac = dev(codes);
  auto* as = dev(exponents);
  auto* segs = dev(std::vector<MoeSegment>{{0, 65, 0}, {65, T - 65, E - 1}});
  auto* tiles = dev_alloc<MoeTile>(4);
  auto* size = dev_alloc<int32_t>(1);
  launch_moe_tile_list(segs, 2, 64, tiles, size, nullptr);
  auto project = [&](int which, bool tiled) {
    int n = which == 2 ? H : I, k = which == 2 ? I : H;
    launch_moe_grouped_a8w4_bf16(ac, k, as, (k / 32 + 3) & ~3, nullptr, segs, 2, 65, views, which,
                                 reinterpret_cast<uint16_t*>(out), n, n, k, nullptr, tiles, size, 4,
                                 tiled);
    auto rounded = host(reinterpret_cast<uint16_t*>(out), T * n);
    launch_moe_grouped_a8w4_f32(ac, k, as, (k / 32 + 3) & ~3, nullptr, segs, 2, 65, views, which,
                                out, n, n, k, nullptr, tiles, size, 4, tiled);
    return std::make_pair(std::move(rounded), host(out, T * n));
  };
  int failures = 0;
  auto run = [&](int tokens, bool tiled, const uint8_t* packed = nullptr) {
    DGPP_CUDA_OK(cudaMemset(act, 0xA5, T * slots * I * sizeof(uint16_t)));
    DGPP_CUDA_OK(cudaMemset(out, 0xA5, T * slots * H * sizeof(float)));
    if (tiled) {
      launch_mxfp4_tiled(hidden, routes, pos, views, act, out, scratch, tokens, routes_per_token,
                         10.f, nullptr, packed);
    } else {
      launch_moe_pair_order(routes, order, pairs, tokens, routes_per_token, E, pos, nullptr);
      const auto pairs_kernel = select_moe_fp4_pairs(tokens, routes_per_token, H, I, kMxfp4Group);
      if (!pairs_kernel) throw std::logic_error("missing Flash expert kernel");
      pairs_kernel(hidden, routes, pairs, views, act, out, counter, tokens, 10.f, nullptr);
    }
    return std::make_pair(host(act, T * slots * I), host(out, T * slots * H));
  };
  const auto single = run(1, false), short_batch = run(8, false), full = run(T, false);
  const auto gate = project(0, false), up = project(1, false), down = project(2, false);
  launch_mxfp4_retile(views, E, false, nullptr);
  failures += gate != project(0, true);
  failures += up != project(1, true);
  failures += down != project(2, true);
  // An odd row stride and a shifted base exercise both vector and
  // scalar stores. Include the segment boundary and check the padding.
  {
    constexpr int stride = H + 3;
    std::vector<uint16_t> padded(T * stride + 1, 0xdead);
    auto* dest = dev(padded);
    launch_moe_grouped_a8w4_bf16(ac, I, as, 20, nullptr, segs, 2, 65, views, 2, dest + 1,
                                 stride, H, I, nullptr, tiles, size, 4, true);
    for (int row = 0; row < T; ++row)
      std::copy_n(down.first.data() + row * H, H, padded.data() + 1 + stride * row);
    failures += host(dest, int(padded.size())) != padded;
    DGPP_CUDA_OK(cudaFree(dest));
  }
  if (routes_per_token == kFlashExpertRoutes) {
    // A partially occupied second tile and a different expert. Check
    // both the rounded activation codes and their individual scales.
    auto* g = dev(gate.first);
    auto* u = dev(up.first);
    std::vector<float> weight(T);
    for (int i = 0; i < T; ++i) weight[i] = float(i % 29) / 37.f;
    auto* weights = dev(weight);
    const int stride = static_cast<int>(act_fp8_block_scale_stride(I));
    auto* y = dev_alloc<uint8_t>(T * I);
    auto* ys = dev_alloc<uint8_t>(T * stride);
    DGPP_CUDA_OK(cudaMemset(ys, 0, T * stride));
    launch_swiglu_weight_act_quant_fp8_block(g, u, I, y, I, ys, stride, T, I, 10.f, weights,
                                             nullptr);
    const auto expected = host(y, T * I), expected_scales = host(ys, T * stride);
    DGPP_CUDA_OK(cudaMemset(y, 0xa5, T * I));
    DGPP_CUDA_OK(cudaMemset(ys, 0, T * stride));
    launch_flash_moe_swiglu(ac, H, as, H / 32, nullptr, segs, views, tiles, size, 4, y, ys, weights,
                            10.f, nullptr);
    failures += host(y, T * I) != expected;
    failures += host(ys, T * stride) != expected_scales;
    for (void* p : std::initializer_list<void*>{g, u, weights, y, ys}) DGPP_CUDA_OK(cudaFree(p));
  }
  auto* packed = dev_alloc<uint8_t>(3 * E * kFlashScaleBytesPerMatrix);
  launch_mxfp4_pack_scales(views, E, packed, nullptr);
  auto check_decode = [&](const auto& paired, int tokens) {
    const auto grouped = run(tokens, true);
    const auto cached = run(tokens, true, packed);
    if (grouped.first != cached.first ||
        std::memcmp(grouped.second.data(), cached.second.data(), grouped.second.size() * sizeof(float)))
      return 1;
    if (grouped.first != paired.first) return 1;
    double old_error = 0, new_error = 0, norm = 0;
    for (int slot = 0; slot < T * slots; ++slot) {
      const int t = slot / slots;
      const bool live = t < tokens && positions[t] >= 0 && slot % slots < routes_per_token;
      for (int j = 0; j < H; ++j) {
        const int index = slot * H + j;
        const double before = paired.second[index], after = grouped.second[index];
        if (before == after) continue;
        if (!live || !std::isfinite(after)) return 1;
        const int expert = ids[t * routes_per_token + slot % slots];
        const int start = (3 * expert + 2) * H * I + j * I;
        double exact = 0;
        for (int k = 0; k < I; ++k) {
          const int offset = start + k;
          const uint8_t code = payload[offset / 2] >> (4 * (offset % 2));
          exact += e2m1(code) * e8m0(scales[offset / 32]) *
                   bf16_bits_to_float(paired.first[slot * I + k]);
        }
        old_error += (before - exact) * (before - exact);
        new_error += (after - exact) * (after - exact);
        norm += exact * exact;
      }
    }
    std::printf("MXFP4 down K=%d T=%d relative L2 on changed dots, paired %.3g grouped %.3g\n",
                routes_per_token, tokens, norm ? std::sqrt(old_error / norm) : 0.,
                norm ? std::sqrt(new_error / norm) : 0.);
    return int(new_error > old_error || new_error > norm * 1e-12);
  };
  failures += check_decode(single, 1);
  failures += check_decode(short_batch, 8);
  failures += check_decode(full, T);
  DGPP_CUDA_OK(cudaFree(packed));
  launch_mxfp4_retile(views, E, true, nullptr);
  failures += host(w, payload.size()) != payload;
  failures += host(s, scales.size()) != scales;
  for (void* p : std::initializer_list<void*>{w, s, views, hidden, routes, pos, act, out, scratch,
                                              pairs, order, counter, ac, as, segs, tiles, size})
    DGPP_CUDA_OK(cudaFree(p));
  std::printf("Flash expert layout: %d failures\n", failures);
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("[SKIP] moe_a8w4_test: no CUDA device\n");
    return 2;
  }
  int tokens = 4096, experts = 384, topk = 6;
  bool speed = true;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--tokens" && i + 1 < argc) tokens = std::atoi(argv[++i]);
    else if (a == "--experts" && i + 1 < argc) experts = std::atoi(argv[++i]);
    else if (a == "--topk" && i + 1 < argc) topk = std::atoi(argv[++i]);
    else if (a == "--no-speed") speed = false;
  }
  int fails = check_flash_moe_rows() + check_flash_shared() + check_mxfp8_projections() + check_flash_finish();
  fails += check_flash_expert_layout(kFlashExpertRoutes);
  fails += check_flash_expert_layout(kFlashDraftRoutes);
  // A ragged shape, every output checked: segments of 1 to a few hundred
  // rows, a last n-tile of 72 columns, five stages.
  fails += run(301, 7, 3, 200, 320, true, false, "ragged");
  // One stage, one short segment.
  fails += run(5, 2, 1, 128, 64, true, false, "one stage");
  // One expert in every token's routes: a segment of several m-tiles beside short ones.
  fails += run(301, 7, 3, 200, 320, true, false, "ragged hot", true);
  // The DeepSeek-V4.1 shapes at four ranks: gate and up, then down, on even
  // routing and with the hot expert a served layer has.
  fails += run(tokens, experts, topk, 576, 5120, false, speed, "gate/up");
  fails += run(tokens, experts, topk, 5120, 576, false, speed, "down");
  fails += run(tokens, experts, topk, 576, 5120, false, speed, "gate/up hot", true);
  fails += run(tokens, experts, topk, 5120, 576, false, speed, "down hot", true);
  // The FP8-weight form: a ragged shape with every output checked, then
  // the shared expert's shapes at four ranks.
  fails += run_w8(150, 192, 320, true, false, "fp8 ragged");
  // Include partial tiles on both axes of the 128-row dense launch and
  // an odd number of scale pairs. Compare all BF16 bits to the grouped path.
  fails += run_w8(1539, 1056, 1088, false, false, "fp8 dense ragged", false);
  fails += run_w8(tokens, 576, 5120, false, speed, "fp8 gate/up");
  fails += run_w8(tokens, 5120, 576, false, speed, "fp8 down");
  // The attention's dense projections at four ranks: wq_a, wkv, wq_b, a wo_a group, wo_b.
  fails += run_w8(tokens, 1280, 5120, false, speed, "fp8 wq_a", false);
  fails += run_w8(tokens, 512, 5120, false, speed, "fp8 wkv", false);
  fails += run_w8(tokens, 8192, 1280, false, speed, "fp8 wq_b", false);
  fails += run_w8(tokens, 1024, 4096, false, speed, "fp8 wo_a", false);
  fails += run_w8(tokens, 5120, 2048, false, speed, "fp8 wo_b", false);
  if (fails) {
    std::printf("[FAIL] moe_a8w4_test: %d check(s) failed\n", fails);
    return 1;
  }
  std::printf("[PASS] moe_a8w4_test\n");
  return 0;
}
