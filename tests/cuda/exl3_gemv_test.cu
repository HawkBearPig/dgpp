// Parity tests for the EXL3 streaming decode GEMM (kernels/exl3_gemv.hpp,
// docs/deepseek_v41_flash_exl3_plan.md §5): the launcher against the host
// oracle (models/exl3_matrix.hpp exl3_oracle_row: the kernel's A rounding,
// exact products in double, the rotations in double) at the pack's shapes
// and bit widths, m = 1..64, split and unsplit; the row-count invariance
// bitwise; the f32 epilogue as the unrounded bf16; the shape contract.
//
// Budget: the kernel differs from the oracle by its fp32 accumulation
// order (up to 8,192 terms) and the fp32 rotation — the strict suite's 2
// bf16 ulps with a 1e-3 cancellation floor, zero mismatches.
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_moe_fused.hpp"
#include "kernels/glm_projection.hpp"
#include "models/exl3_matrix.hpp"
#include "models/moe.hpp"
#include "scale_gemm_test_helpers.hpp"

namespace {

using namespace scale_gemm_test;
using dgpp::Exl3HostMatrix;
using dgpp::Exl3Matrix;

struct Shape {
  int n, k, bits;
  const char* what;
};
const Shape kShapes[] = {
    {1280, 5120, 6, "wq_a"},          {512, 5120, 6, "wkv"},          {8192, 1280, 6, "wq_b slice"},
    {5120, 2048, 6, "wo_b slice"},    {1024, 4096, 6, "wo_a group"},   {4096, 1280, 6, "indexer wq_b"},
    {640, 5120, 4, "expert gate 640"}, {5120, 640, 4, "expert down 640"}, {512, 5120, 3, "expert gate 512 (3b)"},
    {5120, 512, 3, "expert down 512 (3b)"}, {128, 512, 8, "indexer wk"}, {256, 128, 3, "tiny"},
    {1024, 256, 4, "small"},
    // Amazon Ergo's widths and its hidden-8192 slices at four ranks
    // (docs/ergo_plan.md): 2-bit experts, a 5-bit dense pack.
    {1024, 8192, 2, "ergo expert up (2b)"}, {8192, 1024, 3, "ergo expert down (3b)"},
    {2560, 8192, 5, "ergo wqkv slice (5b)"}, {8192, 2048, 5, "ergo wo slice (5b)"},
    {256, 512, 2, "tiny (2b)"}, {512, 256, 5, "tiny (5b)"},
};

struct Device {
  uint8_t* tiles = nullptr;
  uint16_t* suh = nullptr;
  uint16_t* svh = nullptr;
  uint16_t* act = nullptr;
  uint16_t* out_bf16 = nullptr;
  float* out_f32 = nullptr;
  void* ws = nullptr;  // the parity test's shapes share one (owns_ws false): a layer's sites share theirs
  size_t ws_bytes = 0;
  bool owns_ws = true;
  ~Device() {
    cudaFree(tiles);
    cudaFree(suh);
    cudaFree(svh);
    cudaFree(act);
    cudaFree(out_bf16);
    cudaFree(out_f32);
    if (owns_ws) cudaFree(ws);
  }
};

template <typename T>
T* upload(const std::vector<T>& v) {
  T* d = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&d, v.size() * sizeof(T) + 16));
  DGPP_CUDA_OK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

Exl3Matrix view_of(const Exl3HostMatrix& h, const Device& d) {
  Exl3Matrix m = h.view();
  m.tiles = d.tiles;
  m.suh = d.suh;
  m.svh = d.svh;
  return m;
}

// Activations: rows of N(0, 1)-ish bf16 values scaled by `scale`, a few
// rows with large magnitudes (the fp16 range of the rotated row).
std::vector<uint16_t> make_act(Rng& rng, int m, int k, size_t stride, float scale) {
  std::vector<uint16_t> a(static_cast<size_t>(m) * stride, 0);
  for (int r = 0; r < m; ++r) {
    const float s = (r % 7 == 3) ? scale * 50.0f : scale;
    for (int c = 0; c < k; ++c)
      a[static_cast<size_t>(r) * stride + c] =
          dgpp::float_to_bf16_bits(static_cast<float>(rng.unit() + rng.unit() + rng.unit()) * s);
  }
  return a;
}

std::vector<double> oracle(const Exl3HostMatrix& h, const std::vector<double>& inner, const std::vector<uint16_t>& act,
                           size_t stride, int m) {
  std::vector<double> y;
  std::vector<double> all(static_cast<size_t>(m) * h.rows);
  for (int r = 0; r < m; ++r) {
    dgpp::exl3_oracle_row(h, inner, act.data() + static_cast<size_t>(r) * stride, y);
    std::copy(y.begin(), y.end(), all.begin() + static_cast<size_t>(r) * h.rows);
  }
  return all;
}

void test_fractional_slots() {
  using namespace dgpp;
  Rng rng(0x54);
  constexpr int m = 8, n = 256, k = 512;
  for (int bits : {3, 15, 25, 35}) {
    const auto h = exl3_random_matrix(rng, n, k, bits, 0.03f, 1.f);
    const auto act = make_act(rng, m, k, k, 1.f);
    auto ref = oracle(h, exl3_inner_weights(h), act, k, m);
    std::vector<uint16_t> xh(m * k);
    for (int r = 0; r < m; ++r)
      exl3_rotate_row_in(act.data() + r*k, h.suh.data(), k, xh.data() + r*k);
    Device d;
    d.act = upload(xh);
    d.suh = upload(h.suh);
    d.svh = upload(h.svh);
    d.tiles = upload(h.tiles);
    std::vector<float> got(m*n);
    d.out_f32 = upload(got);
    auto* views = upload(std::vector<MoeExpertView>(3, MoeExpertView::of(view_of(h, d))));
    auto* ids = upload(std::vector<int32_t>(m, 0));
    launch_exl3_moe_slot_down(d.act, k, ids, nullptr, nullptr, views, n, bits, bits,
                              d.out_f32, n, m, m, 3, 0, nullptr);
    DGPP_CUDA_OK(cudaMemcpy(got.data(), d.out_f32, got.size()*4, cudaMemcpyDeviceToHost));
    auto* seg = upload(std::vector<MoeSegment>{{0, m, 0}});
    launch_exl3_moe_grouped_f32(d.act, k, seg, 1, m, views, 2, bits, d.out_f32, n, n, k, nullptr);
    std::vector<float> prefill(got.size());
    DGPP_CUDA_OK(cudaMemcpy(prefill.data(), d.out_f32, prefill.size()*4, cudaMemcpyDeviceToHost));
    cudaFree(seg);
    cudaFree(ids);
    cudaFree(views);
    if (prefill != got) throw std::runtime_error("grouped EXL3 differs from slots");
    for (size_t i = 0; i < got.size(); ++i)
      if (!std::isfinite(got[i]) || std::abs(got[i] - ref[i]) > 0.001 + 0.0001 * std::abs(ref[i]))
        throw std::runtime_error("fractional EXL3 mismatch at width tag " + std::to_string(bits) + " i " + std::to_string(i) + " got " + std::to_string(got[i]) + " ref " + std::to_string(ref[i]));
  }
}

// The reference walks the expert segments to find each input. The
// candidate walks the tokens and scatters to the same two destinations.
template <int h, int k>
void check_rotate_routes() {
  using namespace dgpp;
  constexpr int experts = 13, tokens = 65;
  Rng rng(2026);
  Device input, scales, outputs;
  input.act = upload(make_act(rng, tokens, h, h, 1.f));
  std::vector<uint16_t> factors(2 * experts * h);
  for (auto& v : factors) v = (rng.next() & 0x83ff) | 0x3800;
  scales.suh = upload(factors);
  std::vector<MoeExpertView> table(3 * experts);
  for (int e = 0; e < experts; ++e) {
    for (int i = 0; i < 2; ++i) {
      auto& v = table[3 * e + i];
      v.exl3_cols = h;
      v.exl3_suh = scales.suh + (2 * e + i) * h;
    }
  }
  auto* views = upload(table);
  std::vector<int32_t> route(tokens * k);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < k; ++j) route[t * k + j] = (t * 3 + j) % (experts - 1);
  auto* ids = upload(route);
  auto* rows = upload(std::vector<int32_t>(tokens * (k + 1)));
  auto* slot_row = upload(std::vector<int32_t>(tokens * k));
  auto* segs = upload(std::vector<MoeSegment>(experts + 1));
  std::vector<uint16_t> expected(2 * tokens * k * h), actual(expected.size());
  outputs.act = upload(expected);
  const auto bytes = expected.size() * sizeof(uint16_t);
  auto* up = outputs.act + tokens * k * h;
  for (int n : {1, 31, 32, 33, 64, 65}) {
    launch_moe_segment(ids, n, k, experts, rows, slot_row, segs, nullptr);
    DGPP_CUDA_OK(cudaMemset(outputs.act, 0x55, bytes));
    launch_exl3_moe_rotate_segments(input.act, h, segs, experts, n, views, 0, h, outputs.act, up, h, nullptr, rows);
    DGPP_CUDA_OK(cudaMemcpy(expected.data(), outputs.act, bytes, cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemset(outputs.act, 0x55, bytes));
    if constexpr (h == 5120)
      launch_exl3_flash_rotate_routes(input.act, ids, slot_row, views, n, outputs.act, up, nullptr);
    else
      launch_exl3_rotate_routes(input.act, ids, slot_row, views, n, outputs.act, up, nullptr);
    DGPP_CUDA_OK(cudaMemcpy(actual.data(), outputs.act, bytes, cudaMemcpyDeviceToHost));
    require(expected == actual, "EXL3 route rotation differs from segment order");
  }
  cudaFree(segs);
  cudaFree(slot_row);
  cudaFree(rows);
  cudaFree(ids);
  cudaFree(views);
}

void test_rotate_routes() {
  check_rotate_routes<6144, 8>();
  check_rotate_routes<5120, 6>();
}

void test_flash_down_input() {
  using namespace dgpp;
  constexpr int n = 1152, rows = 200;
  Rng rng(0x1214);
  Device gate, up, tmp, result;
  gate.act = upload(make_act(rng, rows, n, n, 3.f));
  up.act = upload(make_act(rng, rows, n, n, 3.f));
  std::vector<uint16_t> factors(2 * n);
  for (auto& v : factors) v = (rng.next() & 0x83ff) | 0x3800;
  tmp.suh = upload(factors);
  std::vector<MoeExpertView> table(6);
  for (int e = 0; e < 2; ++e) {
    table[3 * e + 2].exl3_suh = tmp.suh + e * n;
    table[3 * e + 2].exl3_cols = e == 0 ? n : n - 128;
  }
  auto* views = upload(table);
  auto* segments = upload(std::vector<MoeSegment>{{0, 0, 0}, {0, 1, 1}, {1, 64, 0}, {65, 128, 1}, {193, 5, 0}});
  std::vector<uint16_t> expected(rows * n), actual(rows * n);
  tmp.act = upload(expected);
  result.act = upload(expected);
  const size_t bytes = expected.size() * sizeof(uint16_t);
  for (float limit : {0.5f, 10.f}) {
    DGPP_CUDA_OK(cudaMemset(result.act, 0x55, bytes));
    launch_moe_swiglu_clamp(gate.act, up.act, tmp.act, rows * n, limit, nullptr);
    launch_exl3_moe_rotate_segments(tmp.act, n, segments, 5, 128, views, 2, n, result.act, nullptr, n, nullptr);
    DGPP_CUDA_OK(cudaMemcpy(expected.data(), result.act, bytes, cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemset(result.act, 0x55, bytes));
    launch_exl3_flash_swiglu_rotate(gate.act, up.act, segments, 5, 128, views, limit, result.act, nullptr);
    DGPP_CUDA_OK(cudaMemcpy(actual.data(), result.act, bytes, cudaMemcpyDeviceToHost));
    require(expected == actual, "Flash EXL3 fused SwiGLU rotation differs from two passes");
  }
  DGPP_CUDA_OK(cudaFree(segments));
  DGPP_CUDA_OK(cudaFree(views));
}

// Compare the rotated down input byte for byte with the original chain.
// Alternate full and narrow experts, empty segments, tails and unused rows.
void test_fused_experts() {
  using namespace dgpp;
  constexpr int h = 6144, n = 512, k = 8, rows = 215;
  constexpr float limit = 0.0625f;
  Rng rng(1701);
  for (int bits : {15, 25, 35}) {
    Device matrices[2], inputs, rotated_up, tmp, result;
    std::vector<MoeExpertView> table(3 * k);
    for (int i = 0; i < 2; ++i) {
      auto m = exl3_random_matrix(rng, n, h, bits, 0.03f, 1.f);
      auto& d = matrices[i];
      d.suh = upload(m.suh);
      d.svh = upload(m.svh);
      d.tiles = upload(m.tiles);
      for (int e = 0; e < k; ++e) {
        auto& v = table[3 * e + i];
        v = MoeExpertView::of(view_of(m, d));
        if (e % 2) v.exl3_rows = n - 128;
      }
    }
    for (int e = 0; e < k; ++e) {
      auto& down = table[3 * e + 2];
      down.exl3_cols = table[3 * e].exl3_rows;
      down.exl3_suh = matrices[e % 2].svh;
    }
    auto* views = upload(table);
    auto* segments = upload(std::vector<MoeSegment>{{0, 1, 1}, {1, 0, 0}, {1, 32, 0}, {33, 33, 1},
                                                    {66, 65, 0}, {131, 64, 1}, {195, 17, 0}});
    std::vector<uint16_t> x(rows * h);
    for (auto& v : x) v = (rng.next() & 0x83ff) | 0x3000;  // signed fp16
    inputs.act = upload(x);
    std::reverse(x.begin(), x.end());
    rotated_up.act = upload(x);
    std::vector<uint16_t> want(rows * n), got(rows * n);
    tmp.act = upload(want);
    tmp.out_bf16 = upload(want);
    inputs.out_bf16 = upload(want);
    result.act = upload(want);
    const auto bytes = want.size() * sizeof(uint16_t);
    auto compare = [&](auto reference, auto candidate) {
      DGPP_CUDA_OK(cudaMemset(result.act, 0x55, bytes));
      reference();
      DGPP_CUDA_OK(cudaMemcpy(want.data(), result.act, bytes, cudaMemcpyDeviceToHost));
      DGPP_CUDA_OK(cudaMemset(result.act, 0x55, bytes));
      candidate();
      DGPP_CUDA_OK(cudaMemcpy(got.data(), result.act, bytes, cudaMemcpyDeviceToHost));
      if (got != want) throw std::runtime_error("fused EXL3 rotated input mismatch, width " + std::to_string(bits));
    };
    compare([&] {
      launch_exl3_moe_grouped_bf16(inputs.act, h, segments, 7, 65, views, 0, bits, tmp.act, n, n, h, nullptr);
      launch_exl3_moe_grouped_bf16(rotated_up.act, h, segments, 7, 65, views, 1, bits, tmp.out_bf16, n, n, h, nullptr);
      launch_moe_swiglu_clamp(tmp.act, tmp.out_bf16, inputs.out_bf16, rows * n, limit, nullptr);
      launch_exl3_moe_rotate_segments(inputs.out_bf16, n, segments, 7, 65, views, 2, n, result.act, nullptr, n, nullptr);
    }, [&] {
      launch_exl3_fused_grouped(inputs.act, rotated_up.act, segments, 7, 65, views, bits, limit, result.act, nullptr);
    });

    cudaFree(segments);
    cudaFree(views);
  }
}

void test_draft_expansion() {
  using namespace dgpp;
  Rng rng(54);
  const auto h = exl3_random_matrix(rng, 384, 256, 8, 0.03f, 1.f);
  const auto weights = exl3_reconstruct(h);
  Device d;
  d.suh = upload(h.suh);
  d.svh = upload(h.svh);
  d.tiles = upload(h.tiles);
  std::vector<uint16_t> rows(256 * 256);
  d.out_bf16 = upload(rows);
  glm_exl_draft_rows(view_of(h, d), 64, 256, d.out_bf16, nullptr);
  DGPP_CUDA_OK(cudaMemcpy(rows.data(), d.out_bf16, rows.size()*2, cudaMemcpyDeviceToHost));
  for (int n = 0; n < 256; ++n)
    for (int k = 0; k < 256; ++k) {
      const double ref = weights[(n + 64) * 256 + k];
      const double got = bf16_bits_to_float(rows[n*256+k]);
      if (!(std::abs(got-ref) < 0.000001 + 0.004*std::abs(ref)))
        throw std::runtime_error("EXL3 draft row reconstruction mismatch");
    }
}

// The same padded mixed segments must agree for both tile widths.
void test_mixed_tiles() {
  using namespace dgpp;
  Rng rng(0x1214);
  constexpr int k = 512, n = 256, stride = n + 8;
  Device weights[4], a;
  std::vector<MoeExpertView> table;
  std::vector<MoeSegment> segments;
  int rows = 0;
  for (int e = 0; e < 4; ++e) {
    auto& d = weights[e];
    const auto h = exl3_random_matrix(rng, n, k, e + 2, 0.03f, 1.f);
    d.tiles = upload(h.tiles);
    d.suh = upload(h.suh);
    d.svh = upload(h.svh);
    table.insert(table.end(), 3, MoeExpertView::of(view_of(h, d)));
    for (int len : {0, 1, 63, 64, 65, 127, 128, 129}) {
      segments.push_back({rows, len, e});
      rows += len;
    }
  }
  auto* views = upload(table);
  auto* segs = upload(segments);
  std::vector<uint16_t> xh(rows * k);
  for (auto& x : xh) x = dgpp::float_to_fp16_bits(rng.unit());
  a.act = upload(xh);
  const size_t count = rows * stride;
  a.out_bf16 = upload(std::vector<uint16_t>(count));
  a.out_f32 = upload(std::vector<float>(count));
  auto run = [&](int tile) {
    std::vector<uint8_t> bytes(count * 6);
    DGPP_CUDA_OK(cudaMemset(a.out_bf16, 0xa5, count * 2));
    DGPP_CUDA_OK(cudaMemset(a.out_f32, 0xa5, count * 4));
    launch_exl3_moe_grouped_bf16(a.act, k, segs, segments.size(), 129, views, 0, 0, a.out_bf16,
                                 stride, n, k, nullptr, nullptr, tile);
    launch_exl3_moe_grouped_f32(a.act, k, segs, segments.size(), 129, views, 2, 0, a.out_f32,
                                stride, n, k, nullptr, tile);
    DGPP_CUDA_OK(cudaMemcpy(bytes.data(), a.out_bf16, count * 2, cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemcpy(bytes.data() + count * 2, a.out_f32, count * 4, cudaMemcpyDeviceToHost));
    return bytes;
  };
  const auto ref = run(kExl3MoeGroupRows);
  const auto got = run(kExl3MoeWideGroupRows);
  cudaFree(segs);
  cudaFree(views);
  if (ref != got) throw std::runtime_error("mixed EXL3 tile width changed projection results");
}

void test_four_groups() {
  Rng rng(0xd352);
  constexpr int n = 1024, k = 4096, stride = 4 * n + 32, as = 4 * k + 8;
  Device d[4];
  Exl3Matrix w[4];
  for (int g = 0; g < 4; ++g) {
    const auto h = dgpp::exl3_random_matrix(rng, n, k, 6, 0.03f, 1.0f);
    d[g].tiles = upload(h.tiles);
    d[g].suh = upload(h.suh);
    d[g].svh = upload(h.svh);
    w[g] = view_of(h, d[g]);
  }
  Device a;
  a.act = upload(make_act(rng, 33, 4 * k, as, 1.f));
  a.ws_bytes = dgpp::exl3_gemm_ws_bytes_for(n, k);
  DGPP_CUDA_OK(cudaMalloc(&a.ws, a.ws_bytes));
  DGPP_CUDA_OK(cudaMemset(a.ws, 0, a.ws_bytes));
  std::vector<uint16_t> ref(33 * stride), got(33 * stride);
  a.out_bf16 = upload(ref);
  for (int rows : {1, 3, 6, 8, 16}) {
    for (int g = 0; g < 2; ++g)
      dgpp::launch_exl3_gemm_bf16(a.act, k, w[g], a.out_bf16 + g * rows*n, rows, n, k, n,
                                  nullptr, a.ws, a.ws_bytes);
    const auto pair_bytes = 2 * rows * n * sizeof(uint16_t);
    DGPP_CUDA_OK(cudaMemcpy(ref.data(), a.out_bf16, pair_bytes, cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemset(a.out_bf16, 0, pair_bytes));
    if (!dgpp::launch_exl3_pair_bf16(a.act, w[0], w[1], a.out_bf16, a.out_bf16 + rows*n,
                                     rows, nullptr, a.ws, a.ws_bytes))
      throw std::runtime_error("pair rejected valid shape");
    DGPP_CUDA_OK(cudaMemcpy(got.data(), a.out_bf16, pair_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(ref.data(), got.data(), pair_bytes)) throw std::runtime_error("paired rotation mismatch");
    // Replay the same graph across the dense/sparse boundary in both
    // directions. One long proposal must retain the entire second matrix.
    std::vector<int64_t> positions(rows, -1);
    auto* pos = upload(positions);
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    DGPP_CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DGPP_CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (!dgpp::launch_exl3_pair_bf16(a.act, w[0], w[1], a.out_bf16, a.out_bf16 + rows * n,
                                     rows, stream, a.ws, a.ws_bytes, {pos, rows, 2048}))
      throw std::runtime_error("guarded projection rejected");
    DGPP_CUDA_OK(cudaStreamEndCapture(stream, &graph));
    DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    for (int last : {2047, 2048, -1, 8189, 1, 2048}) {
      positions[0] = 0;
      positions[rows - 1] = last;
      DGPP_CUDA_OK(cudaMemcpyAsync(pos, positions.data(), rows * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
      DGPP_CUDA_OK(cudaMemsetAsync(a.out_bf16, 0xa5, pair_bytes, stream));
      DGPP_CUDA_OK(cudaGraphLaunch(exec, stream));
      DGPP_CUDA_OK(cudaStreamSynchronize(stream));
      DGPP_CUDA_OK(cudaMemcpy(got.data(), a.out_bf16, pair_bytes, cudaMemcpyDeviceToHost));
      for (int i = 0; i < 2 * rows * n; ++i)
        if (got[i] != (i < rows * n || last >= 2048 ? ref[i] : 0))
          throw std::runtime_error("guarded pair replay mismatch");
    }
    DGPP_CUDA_OK(cudaGraphExecDestroy(exec));
    DGPP_CUDA_OK(cudaGraphDestroy(graph));
    DGPP_CUDA_OK(cudaStreamDestroy(stream));
    DGPP_CUDA_OK(cudaFree(pos));
  }
  if (dgpp::launch_exl3_four_groups_bf16(a.act, as, w, a.out_bf16, 33, stride, nullptr, a.ws, a.ws_bytes))
    throw std::runtime_error("four groups exceeded the split workspace");
  for (int rows : {1, 3, 6, 8, 16, 17, 21, 28, 32}) {
    const auto bytes = ref.size() * sizeof(uint16_t);
    DGPP_CUDA_OK(cudaMemset(a.out_bf16, 0xa5, bytes));
    for (int g = 0; g < 4; ++g)
      dgpp::launch_exl3_gemm_bf16(a.act + g * k, as, w[g], a.out_bf16 + g * n, rows, n, k, stride,
                                  nullptr, a.ws, a.ws_bytes);
    DGPP_CUDA_OK(cudaMemcpy(ref.data(), a.out_bf16, bytes, cudaMemcpyDeviceToHost));
    DGPP_CUDA_OK(cudaMemset(a.out_bf16, 0xa5, bytes));
    if (!dgpp::launch_exl3_four_groups_bf16(a.act, as, w, a.out_bf16, rows, stride, nullptr, a.ws, a.ws_bytes))
      throw std::runtime_error("four-group launch rejected");
    DGPP_CUDA_OK(cudaMemcpy(got.data(), a.out_bf16, bytes, cudaMemcpyDeviceToHost));
    if (got != ref) throw std::runtime_error("four-group output differs from individual launches");
  }
}

template <typename T, typename Launch>
void test_prefill_shape(Rng& rng, const Shape& s, Launch launch) {
  constexpr int m = 2048 + 37;
  const auto h = dgpp::exl3_random_matrix(rng, s.n, s.k, s.bits, 0.03f, 1.0f);
  Device d;
  d.tiles = upload(h.tiles);
  d.suh = upload(h.suh);
  d.svh = upload(h.svh);
  const auto w = view_of(h, d);
  const size_t a_stride = s.k + 8, stride = s.n + 32;
  d.act = upload(make_act(rng, m, s.k, a_stride, 1.0f));
  // Exercise the production QKV workspace (640 rotated rows), the
  // split-only fallback and an odd tail. Poison the stride padding too.
  constexpr bool fp32 = std::is_same_v<T, float>;
  d.ws_bytes = fp32 ? dgpp::exl3_gemm_ws_bytes(8192, 8192, 2)
                    : dgpp::exl3_gemm_ws_bytes_for(s.n, s.k) + size_t(m) * s.k * 2;
  DGPP_CUDA_OK(cudaMalloc(&d.ws, d.ws_bytes));
  DGPP_CUDA_OK(cudaMemset(d.ws, 0, d.ws_bytes));
  std::vector<T> ref(m * stride), got(m * stride);
  T* out = upload(ref);
  if constexpr (fp32)
    d.out_f32 = out;
  else
    d.out_bf16 = out;
  const size_t bytes = ref.size() * sizeof(T);
  auto evaluate = [&](int limit, std::vector<T>& values) {
    DGPP_CUDA_OK(cudaMemset(out, 0xa5, bytes));
    for (int r = 0; r < m; r += limit)
      launch(d.act + r * a_stride, a_stride, w, out + r * stride, std::min(m - r, limit),
             s.n, s.k, stride, nullptr, d.ws, d.ws_bytes);
    DGPP_CUDA_OK(cudaMemcpy(values.data(), out, bytes, cudaMemcpyDeviceToHost));
  };
  auto check = [&] {
    evaluate(128, ref);
    for (int rows : {16, 17, 32, m}) {
      evaluate(rows, got);
      if (std::memcmp(ref.data(), got.data(), bytes) != 0)
        throw std::runtime_error(std::string(s.what) + " disagrees with 128 rows at " + std::to_string(rows));
    }
  };
  check();
  if constexpr (fp32) {
    d.ws_bytes = dgpp::exl3_gemm_ws_bytes(s.n, s.k, 1);
    check();
  }
}

void test_prefill() {
  Rng rng(0xd351);
  const Shape shapes[] = {{1024, 4096, 6, "wo_a"}, {1280, 5120, 5, "wq_a"}, {512, 5120, 5, "wkv"},
                          {5120, 4096, 5, "wo_b"}, {16384, 1280, 5, "wq_b"},
                          {8192, 2048, 5, "Ergo O5"}, {8192, 2048, 6, "Ergo O6"}};
  for (const Shape& s : shapes) test_prefill_shape<uint16_t>(rng, s, dgpp::launch_exl3_gemm_bf16);
  for (int bits : {5, 6})
    test_prefill_shape<float>(rng, {2560, 8192, bits, "Ergo QKV"}, dgpp::launch_exl3_gemm_f32);
}

void test_parity() {
  Rng rng(0x5eed);
  // One workspace for every shape, zeroed once (the contract): a layer's
  // sites of different widths share theirs the same way, so a shape's
  // launch must leave the counters as it found them for the next shape.
  size_t shared_ws_bytes = 0;
  for (const Shape& s : kShapes) shared_ws_bytes = std::max(shared_ws_bytes, dgpp::exl3_gemm_ws_bytes(s.n, s.k, 16));
  void* shared_ws = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&shared_ws, shared_ws_bytes));
  DGPP_CUDA_OK(cudaMemset(shared_ws, 0, shared_ws_bytes));
  for (const Shape& s : kShapes) {
    Exl3HostMatrix h = dgpp::exl3_random_matrix(rng, s.n, s.k, s.bits, 0.03f, 1.0f);
    const std::vector<double> inner = dgpp::exl3_inner_weights(h);
    Device d;
    d.tiles = upload(h.tiles);
    d.suh = upload(h.suh);
    d.svh = upload(h.svh);
    d.ws = shared_ws;
    d.ws_bytes = shared_ws_bytes;
    d.owns_ws = false;
    const Exl3Matrix w = view_of(h, d);
    const int splits = dgpp::exl3_gemm_splits(s.n, s.k, d.ws, d.ws_bytes);
    const size_t stride = static_cast<size_t>(s.k) + 8;  // a padded stride (16-byte multiple)
    for (int m : {1, 3, 16, 17, 32, 33, 64, 65, 70, 100, 128, 129, 200, 260}) {  // 65-128: the 128-row tile; past 128: the groups
      const std::vector<uint16_t> act = make_act(rng, m, s.k, stride, 1.0f);
      const std::vector<double> ref = oracle(h, inner, act, stride, m);
      uint16_t* dact = upload(act);
      std::vector<uint16_t> got(static_cast<size_t>(m) * s.n);
      std::vector<float> got32(got.size());
      uint16_t* dout = upload(got);
      float* dout32 = upload(got32);
      for (int pass = 0; pass < 2; ++pass) {  // split (the full workspace) and unsplit (room for xh alone)
        const size_t wsb = pass == 0 ? d.ws_bytes : dgpp::exl3_gemm_ws_bytes(s.n, s.k, 1);
        dgpp::launch_exl3_gemm_bf16(dact, stride, w, dout, m, s.n, s.k, 0, nullptr, d.ws, wsb);
        dgpp::launch_exl3_gemm_f32(dact, stride, w, dout32, m, s.n, s.k, 0, nullptr, d.ws, wsb);
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        DGPP_CUDA_OK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
        DGPP_CUDA_OK(cudaMemcpy(got32.data(), dout32, got32.size() * 4, cudaMemcpyDeviceToHost));
        const CompareReport rep = compare_bf16_vs_oracle(got.data(), ref, 2.0, 1e-3);
        if (rep.mismatches != 0 || rep.nan_pattern_errors != 0)
          throw std::runtime_error(std::string("parity ") + s.what + " m=" + std::to_string(m) +
                                   (pass == 0 ? " split" : " unsplit") + ": " + std::to_string(rep.mismatches) +
                                   " mismatches, l2 " + std::to_string(rep.l2_rel));
        for (size_t i = 0; i < got.size(); ++i)
          if (dgpp::float_to_bf16_bits(got32[i]) != got[i])
            throw std::runtime_error(std::string("f32 epilogue ") + s.what + ": bf16(out_f32) != out_bf16 at " +
                                     std::to_string(i));
        if (pass == 0 && m == 1)
          std::printf("  %-24s n=%5d k=%5d bits=%d splits=%2d  l2_rel %.3e\n", s.what, s.n, s.k, s.bits, splits,
                      rep.l2_rel);
        // The same launch again is bitwise the first (the split form's
        // arrival counters left at zero; nothing in the chain is racy).
        std::vector<uint16_t> again(got.size());
        dgpp::launch_exl3_gemm_bf16(dact, stride, w, dout, m, s.n, s.k, 0, nullptr, d.ws, wsb);
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        DGPP_CUDA_OK(cudaMemcpy(again.data(), dout, again.size() * 2, cudaMemcpyDeviceToHost));
        if (std::memcmp(again.data(), got.data(), got.size() * 2) != 0)
          throw std::runtime_error(std::string("repeat ") + s.what + " m=" + std::to_string(m) +
                                   (pass == 0 ? " split" : " unsplit") + ": the second launch is not bitwise the first");
      }
      // Row-count invariance (the split form): every row of the m-row
      // launch bitwise the row alone.
      {
        std::vector<uint16_t> one(static_cast<size_t>(s.n));
        uint16_t* done = upload(one);
        dgpp::launch_exl3_gemm_bf16(dact, stride, w, dout, m, s.n, s.k, 0, nullptr, d.ws, d.ws_bytes);
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        DGPP_CUDA_OK(cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost));
        for (int r = 0; r < m; r += (m > 8 ? 7 : 1)) {
          dgpp::launch_exl3_gemm_bf16(dact + static_cast<size_t>(r) * stride, stride, w, done, 1, s.n, s.k, 0, nullptr,
                                      d.ws, d.ws_bytes);
          DGPP_CUDA_OK(cudaDeviceSynchronize());
          DGPP_CUDA_OK(cudaMemcpy(one.data(), done, one.size() * 2, cudaMemcpyDeviceToHost));
          if (std::memcmp(one.data(), got.data() + static_cast<size_t>(r) * s.n, one.size() * 2) != 0)
            throw std::runtime_error(std::string("row invariance ") + s.what + " m=" + std::to_string(m) + " row " +
                                     std::to_string(r));
        }
        cudaFree(done);
      }
      cudaFree(dact);
      cudaFree(dout);
      cudaFree(dout32);
    }
  }
  cudaFree(shared_ws);
}

void test_contract() {
  Rng rng(9);
  Exl3HostMatrix h = dgpp::exl3_random_matrix(rng, 256, 256, 4, 0.03f, 1.0f);
  Device d;
  d.tiles = upload(h.tiles);
  d.suh = upload(h.suh);
  d.svh = upload(h.svh);
  std::vector<uint16_t> act(256 + 8, 0);
  uint16_t* dact = upload(act);
  const Exl3Matrix w = view_of(h, d);
  require(dgpp::exl3_gemm_shape_ok(w, dact, 264, 1, 256, 256), "the contract shape is accepted");
  require(!dgpp::exl3_gemm_shape_ok(w, dact, 264, 1, 128, 256), "n != rows is refused");
  require(!dgpp::exl3_gemm_shape_ok(w, dact, 263, 1, 256, 256), "an odd-16-byte stride is refused");
  Exl3Matrix bad = w;
  bad.bits = 7;
  require(!dgpp::exl3_gemm_shape_ok(bad, dact, 264, 1, 256, 256), "an uncompiled width is refused");
  void* ws = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&ws, dgpp::exl3_gemm_ws_bytes(256, 256, 16)));
  DGPP_CUDA_OK(cudaMemset(ws, 0, dgpp::exl3_gemm_ws_bytes(256, 256, 16)));
  bool threw = false;
  try {
    dgpp::launch_exl3_gemm_bf16(dact, 264, bad, nullptr, 1, 256, 256, 0, nullptr, ws, dgpp::exl3_gemm_ws_bytes(256, 256, 16));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "the launcher throws on the contract");
  threw = false;
  try {
    dgpp::launch_exl3_gemm_bf16(dact, 264, w, nullptr, 1, 256, 256, 0, nullptr, nullptr, 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "no workspace is refused");
  require(dgpp::exl3_gemm_splits(1280, 5120, d.tiles, 1 << 30) > 1, "a narrow matrix splits with a workspace");
  require(dgpp::exl3_gemm_splits(1280, 5120, d.tiles, dgpp::exl3_gemm_ws_bytes(1280, 5120, 1)) == 1,
          "a workspace without room for partials does not split");
  require(dgpp::exl3_gemm_splits(32768, 1280, d.tiles, 1 << 30) == 1, "a wide matrix does not split");
  cudaFree(ws);
  cudaFree(dact);
}

}  // namespace

int main() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    std::printf("SKIP: no CUDA device\n");
    return 2;
  }
  struct Case {
    const char* name;
    void (*fn)();
  };
  const Case cases[] = {
      {"route rotation", test_rotate_routes}, {"Flash down input", test_flash_down_input},
      {"fused experts", test_fused_experts}, {"draft head", test_draft_expansion},
      {"fractional slots", test_fractional_slots}, {"contract", test_contract}, {"dense prefill", test_prefill},
      {"mixed tiles", test_mixed_tiles}, {"four groups", test_four_groups}, {"parity + row invariance", test_parity}};
  int failed = 0;
  for (const Case& c : cases) {
    try {
      c.fn();
      std::printf("[ OK ] %s\n", c.name);
    } catch (const std::exception& e) {
      std::printf("[FAIL] %s: %s\n", c.name, e.what());
      ++failed;
    }
  }
  return failed ? 1 : 0;
}
