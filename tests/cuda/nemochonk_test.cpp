// Arithmetic and state ownership for the Flash Preview. No checkpoint needed.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "common/cuda_check.hpp"
#include "kernels/dsa.hpp"
#include "kernels/mma_gemv.hpp"
#include "kernels/moe_a8w4.hpp"
#include "kernels/moe_mxfp4.hpp"
#include "kernels/moe_route_tables.hpp"
#include "kernels/mxfp8_gemm.hpp"
#include "kernels/nemochonk.hpp"
#include "kernels/qsa.hpp"
#include "models/nemochonk/attention.hpp"
#include "models/nemochonk/vision.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::nemo;
template <class T>
struct Buffer {
  T* ptr;
  explicit Buffer(size_t count) {
    DGPP_CUDA_OK(cudaMallocManaged(&ptr, sizeof(T) * count));
    std::uninitialized_value_construct_n(ptr, count);
  }
  ~Buffer() { cudaFree(ptr); }
  operator T*() const { return ptr; }
};

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void sync() { DGPP_CUDA_OK(cudaDeviceSynchronize()); }
float f(B x) { return bf16_bits_to_float(x); }
B bf(float x) { return float_to_bf16_bits(x); }

void test_pixtral_merge() {
  constexpr int h = 2, w = 3, channels = 2048;
  Buffer<B> in(h * w * 4 * channels), out(h * w * 4 * channels);
  for (int i = 0; i < h * w * 4 * channels; ++i) in[i] = i;
  pixtral_merge(in, out, 2 * w, h * w, nullptr);
  sync();
  for (int y = 0; y < 2 * h; ++y)
    for (int x = 0; x < 2 * w; ++x)
      for (int c = 0; c < channels; ++c) {
        const int token = (y / 2) * w + x / 2;
        check(out[4 * (token * channels + c) + 2 * (y % 2) + x % 2] == in[(y * 2 * w + x) * channels + c],
              "Pixtral patch order differs from channel-major unfold");
      }
}

void test_router_pair() {
  constexpr int g = experts / ranks, l = latent / ranks, max_rows = 32;
  Buffer<B> gate(g * hidden), down(l * hidden), x(max_rows * hidden), wire(max_rows * (2 * g + l));
  Buffer<float> logits(max_rows * g);
  Buffer<B> projected(max_rows * l);
  std::mt19937 rng(129);
  auto fill = [&](B* p, int count) {
    for (int i = 0; i < count; ++i) p[i] = bf(std::uniform_real_distribution<float>(-.5f, .5f)(rng));
  };
  fill(gate, g * hidden);
  fill(down, l * hidden);
  fill(x, max_rows * hidden);
  for (int n : {1, 4, 16, 17, 30, 32}) {
    launch_mma_gemv_bf16_f32(x, hidden, gate, logits, n, g, hidden, g, nullptr);
    launch_mma_gemv_bf16_bf16(x, hidden, down, projected, n, l, hidden, l, nullptr);
    auto* offset = wire.ptr + n * 2 * g;
    launch_mma_gemv_bf16_mixed_pair(x, gate, reinterpret_cast<float*>(wire.ptr), g, down, offset, l, n, hidden, nullptr);
    sync();
    check(!std::memcmp(logits.ptr, wire.ptr, n * g * sizeof(float)), "joint router logits");
    check(!std::memcmp(projected.ptr, offset, n * l * sizeof(B)), "joint latent input");
  }
}

void test_columns() {
  constexpr int rows = 7, n = rows * hidden, m = rows * latent, picks = rows * routes;
  constexpr int g = experts / ranks, l = latent / ranks, up = hidden / ranks;
  std::mt19937 rng(123);
  const auto draw = [&] { return std::uniform_real_distribution<float>(-5.f, 5.f)(rng); };
  Buffer<B> wire(n), down(m);
  Buffer<float> gate(rows * experts), bias(experts), weight(picks), ref_weight(picks);
  Buffer<int32_t> ids(picks), ref_ids(picks);
  Buffer<uint8_t> codes(m), ref_codes(m), scales(m / 32), ref_scales(m / 32);
  for (int i = 0; i < rows * experts; ++i) gate[i] = draw();
  for (int i = 0; i < experts; ++i) bias[i] = draw();
  for (int i = 0; i < m; ++i) down[i] = i < 32 ? 0 : bf(draw());
  for (int r = 0; r < ranks; ++r) {
    B* slice = wire.ptr + r * rows * (2 * g + l);
    for (int t = 0; t < rows; ++t) {
      std::memcpy(slice + t * 2 * g, gate.ptr + t * experts + r * g, g * sizeof(float));
      std::copy_n(down.ptr + t * latent + r * l, l, slice + rows * 2 * g + t * l);
    }
  }
  route(gate, bias, ref_ids, ref_weight, rows, nullptr);
  launch_mxfp8_quantize_rows(down, latent, rows, latent, ref_codes, ref_scales, nullptr);
  route_columns(wire, bias, ids, weight, codes, scales, rows, nullptr);
  sync();
  check(!std::memcmp(ref_ids.ptr, ids.ptr, picks * sizeof(int32_t)), "gathered router ids");
  check(!std::memcmp(ref_weight.ptr, weight.ptr, picks * sizeof(float)), "gathered router weights");
  check(!std::memcmp(ref_codes.ptr, codes.ptr, m), "gathered latent codes");
  check(!std::memcmp(ref_scales.ptr, scales.ptr, m / 32), "gathered latent scales");

  Buffer<B> extra(n), shared(n), out(n), x(3 * n), ref(3 * n), params(6);
  for (int i = 0; i < n; ++i) {
    extra[i] = bf(draw());
    shared[i] = bf(draw());
  }
  for (int i = 0; i < 6; ++i) params[i] = bf(draw());
  for (int i = 0; i < 3 * n; ++i) x[i] = ref[i] = bf(draw());
  for (int r = 0; r < ranks; ++r)
    for (int t = 0; t < rows; ++t)
      std::copy_n(extra.ptr + t * hidden + r * up, up, wire.ptr + (r * rows + t) * up);
  wide_write(ref, shared, extra, params, params + 3, rows, nullptr);
  wide_write(x, shared, wire, params, params + 3, rows, nullptr, true);
  add_columns(wire, shared, out, rows, nullptr);
  sync();
  check(!std::memcmp(ref.ptr, x.ptr, 3 * n * sizeof(B)), "gathered expert residual");
  for (int i = 0; i < n; ++i) check(out[i] == bf(f(extra[i]) + f(shared[i])), "gathered draft residual");
}

void test_route_tiles() {
  for (int n : {1, 4, 19, 32, 33, 65}) {
    const int count = n * routes;
    Buffer<int64_t> pos(n);
    Buffer<int32_t> ids(count), order(count), ref_order(count), rows(count + n), ref_rows(count + n);
    Buffer<MoeSegment> segs(experts + 1), ref_segs(experts + 1);
    constexpr int width = kMoeA8w4LatentRows;
    const int cap = moe_tile_list_capacity(experts, count, width);
    Buffer<MoeTile> tiles(cap), ref_tiles(cap);
    Buffer<int32_t> used(1), ref_used(1);
    Buffer<RouteCounts> totals(1);
    uint64_t expected = 0;
    for (int t = 0; t < n; ++t) {
      pos[t] = t % 4 == 1 ? -1 : t;
      // Two shared choices and eight distinct rotating experts, including
      // the last expert. The large cases exercise the multi-tile fallback.
      for (int j = 0; j < routes; ++j)
        ids[t * routes + j] = j < 2 ? j : experts - 1 - (t * 19 + j - 2) % (experts - 2);
    }
    for (int pass = 0; pass < 2; ++pass) {
      if (pass) std::fill_n(pos.ptr, n, -1);
      launch_moe_segment(ids, n, routes, experts, ref_rows, ref_order, ref_segs, nullptr, pos);
      launch_moe_tile_list(ref_segs, experts, width, ref_tiles, ref_used, nullptr);
      build_moe_route_tiles(ids, n, routes, experts, pos, rows, order, segs, width, tiles, used, nullptr);
      sync();
      check(used[0] == ref_used[0] && !std::memcmp(tiles, ref_tiles, used[0] * sizeof(MoeTile)), "expert tiles");
      check(!std::memcmp(segs, ref_segs, (experts + 1) * sizeof(MoeSegment)), "expert segments");
      if (n <= width) {
        Buffer<float> outputs(count * latent), weights(count);
        Buffer<B> sum(n * latent);
        combine(outputs, weights, order, pos, sum, n, nullptr, totals, used);
        sync();
        expected += ref_used[0];
        check(totals[0].calls == uint64_t(pass + 1) && totals[0].experts == expected, "distinct expert counts");
      }
      check(!std::memcmp(order, ref_order, count * sizeof(int32_t)), "expert inverse map");
      check(!std::memcmp(rows, ref_rows, (count + n) * sizeof(int32_t)), "expert row map");
    }
  }
}

void test_relu2_mxfp8() {
  constexpr int n = 41, size = n * inner;
  Buffer<B> x(size);
  Buffer<uint8_t> codes(size), ref_codes(size), scales(size / 32), ref_scales(size / 32);
  std::mt19937 rng(941);
  std::normal_distribution<float> value(0.f, 11.f);
  for (int i = 0; i < size; ++i) x[i] = bf(i < 32 ? -2.f : value(rng));
  launch_nemochonk_relu2_mxfp8_rows(x, n, inner, codes, scales, nullptr);
  activate(x, size, nullptr);
  launch_mxfp8_quantize_rows(x, inner, n, inner, ref_codes, ref_scales, nullptr);
  sync();
  check(!std::memcmp(scales, ref_scales, size / 32), "activation scales");
  check(!std::memcmp(codes, ref_codes, size), "activation codes");
}

void test_route() {
  Buffer<float> logits(experts), bias(experts), weights(routes);
  Buffer<int32_t> ids(routes);
  logits[0] = -2;
  bias[0] = 8;
  for (int i = 1; i < routes; ++i) logits[i] = 2.f / i;
  route(logits, bias, ids, weights, 1, nullptr);
  sync();
  float sum = 0;
  for (int i = 0; i < routes; ++i) sum += 1.f / (1.f + std::exp(-logits[i]));
  for (int i = 0; i < routes; ++i) {
    check(ids[i] == i, "biased top-10 membership");
    check(std::abs(weights[i] - 3.16f / (sum * (1.f + std::exp(-logits[i])))) < 1.e-6f,
          "unbiased route weights");
  }
}

void test_wide() {
  Buffer<B> x(3 * hidden), y(hidden), z(hidden), delta(hidden), other(hidden), weight(hidden), read(3), write(3), keep(3);
  std::fill_n(weight.ptr, hidden, bf(1));
  std::fill_n(delta.ptr, hidden, bf(1));
  std::fill_n(other.ptr, hidden, bf(.25f));
  for (int i = 0; i < 3 * hidden; ++i) x[i] = bf(i % 2 ? 1.f : -1.f);
  for (int i = 0; i < 3; ++i) read[i] = bf(1.f * i);
  Buffer<B> shortcut(hidden), single(hidden);
  wide_read(x, read, weight, y, 1, nullptr, keep, other, shortcut);
  wide_read(x, keep, other, single, 1, nullptr);
  wide_write(x, delta, other, write, keep, 1, nullptr);
  wide_read(x, read, weight, z, 1, nullptr);
  sync();
  check(!std::memcmp(shortcut.ptr, single.ptr, hidden * sizeof(B)), "paired shortcut read");
  check(y[0] == bf(-1.f) && y[1] == bf(1.f) && f(z[0]) > 0, "pre-attention shortcut and post-attention read");
  for (int i = 0; i < 3 * hidden; ++i)
    check(x[i] == bf(1.25f + (i % 2 ? .95f : -.95f)), "stream retention and write");
}

void test_transition(int rows) {
  const int n = hidden * rows;
  Buffer<B> x(3 * n), ref(3 * n), delta(n), extra(n), params(12), w(2 * hidden), y(2 * n), out(2 * n);
  std::mt19937 rng(33);
  const auto fill = [&](B* dst, int len) {
    for (int i = 0; i < len; ++i) dst[i] = bf(std::uniform_real_distribution<float>(-3.f, 3.f)(rng));
  };
  fill(delta, n);
  fill(extra, n);
  fill(params, 12);
  fill(w, 2 * hidden);
  for (int count : {1, 2}) {
    for (bool add : {false, true}) {
      fill(x, 3 * n);
      std::copy_n(x.ptr, 3 * n, ref.ptr);
      const B* other = add ? extra.ptr : nullptr;
      const WideRead a{params + 6, w, out}, b{params + 9, w + hidden, count == 2 ? out + n : nullptr};
      wide_write(ref, delta, other, params, params + 3, rows, nullptr);
      wide_read(ref, a.read, a.weight, y, rows, nullptr, b.read, b.weight, count == 2 ? y + n : nullptr);
      wide_transition(x, delta, other, params, params + 3, rows, nullptr, a, b);
      sync();
      check(!std::memcmp(x.ptr, ref.ptr, 3 * n * sizeof(B)), "fused residual update");
      check(!std::memcmp(out.ptr, y.ptr, count * n * sizeof(B)), "fused residual readers");
    }
  }
}

void test_gdp() {
  constexpr int n = 67, q = heads * 128, k = 3 * q, v = heads * 192;
  Buffer<int32_t> ids(n), spans(4);
  Buffer<int64_t> pos(n);
  Buffer<State> state(2), serial(2), saved(2);
  Buffer<B> qs(n * q), ks(n * k), vs(n * v), gate(n * heads * 64), beta_decay(n * heads * 4);
  Buffer<B> filter(k * 4), a(heads), bias(heads), norm(heads * 64), out(n * heads * 64), step(n * heads * 64);
  Buffer<float> qk(n * (q + k));
  Buffer<float4> factors(n * heads);
  Buffer<B> tmp(n * v);
  std::mt19937 rng(17);
  auto fill = [&](B* p, int count) {
    for (int i = 0; i < count; ++i) p[i] = bf(std::uniform_real_distribution<float>(-.7f, .7f)(rng));
  };
  fill(qs, n * q);
  fill(ks, n * k);
  fill(vs, n * v);
  fill(gate, n * heads * 64);
  fill(beta_decay, n * heads * 4);
  Buffer<B> packed(n * heads * 68);
  for (int i = 0; i < n; ++i) {
    auto* row = packed.ptr + i * heads * 68;
    std::copy_n(gate.ptr + i * heads * 64, heads * 64, row);
    std::copy_n(beta_decay.ptr + i * heads * 3, heads * 3, row + heads * 64);
    std::copy_n(beta_decay.ptr + n * heads * 3 + i * heads, heads, row + heads * 67);
  }
  fill(filter, k * 4);
  std::fill_n(norm.ptr, heads * 64, bf(1));
  for (int i = 0; i < n; ++i) {
    ids[i] = i < n - 2 ? 1 : 0;
    pos[i] = i < n - 2 ? i : i - n + 2;
  }
  spans[1] = spans[2] = n - 2;
  spans[3] = 2;
  Gdp g{qs, ks, vs, gate, beta_decay, filter, filter, filter, a, bias, norm, qk,
        state.ptr->layer, saved.ptr->layer, tmp, factors};
  gdp({ids, pos, spans, 2, n, 0}, g, out, nullptr);
  sync();
  // Include multiple tokens in a packed call to check all three strides.
  Buffer<State> grouped(2);
  Gdp joined = g;
  joined.gate = packed;
  joined.beta_decay = nullptr;
  joined.state = grouped.ptr->layer;
  gdp({ids, pos, spans, 2, n, 0}, joined, step, nullptr);
  sync();
  check(!std::memcmp(step.ptr, out.ptr, n * heads * 64 * sizeof(B)), "GDP joint coefficient layout");
  for (int i : {0, 1})
    check(!std::memcmp(state[i].layer, grouped[i].layer, sizeof(GdpState)), "GDP joint state");
  // An independent first-row oracle for all three Householder updates
  // of head zero. State starts at zero, so the first decay cancels.
  const auto conv = [&](B value, int c) {
    const float z = f(value) * f(filter[c * 4 + 3]);
    return f(bf(z / (1.f + std::exp(-z))));
  };
  for (int d = 0; d < 64; ++d) {
    float ref[128]{};
    for (int j = 0; j < 3; ++j) {
      float key[128], length = 1.e-6f, dot = 0.f;
      for (int c = 0; c < 128; ++c) {
        key[c] = conv(ks[j * 128 + c], j * 128 + c);
        length += key[c] * key[c];
      }
      for (int c = 0; c < 128; ++c) dot += ref[c] * (key[c] /= std::sqrt(length));
      const float dd = (conv(vs[j * 64 + d], j * 64 + d) - dot) / (1 + std::exp(-f(beta_decay[j])));
      for (int c = 0; c < 128; ++c) ref[c] += key[c] * dd;
    }
    // Compare to the saved single-row state below.
    std::copy_n(ref, 128, serial[0].layer[1].matrix[0][d]);
  }
  spans[1] = 1;
  for (int i = 0; i < n; ++i) {
    Gdp one{qs.ptr + i * q, ks.ptr + i * k, vs.ptr + i * v, packed.ptr + i * heads * 68,
            nullptr, filter, filter, filter, a, bias, norm, qk, serial.ptr->layer,
            saved.ptr->layer, tmp, factors};
    gdp({ids.ptr + i, pos.ptr + i, spans, 1, 1, i == 0}, one, step.ptr + i * heads * 64, nullptr);
  }
  sync();
  for (int d = 0; d < 64; ++d)
    for (int c = 0; c < 128; ++c)
      check(std::abs(saved[0].layer[0].matrix[0][d][c] - serial[0].layer[1].matrix[0][d][c]) < 1.e-5f,
            "Householder update");
  check(!std::memcmp(step.ptr, out.ptr, n * heads * 64 * sizeof(B)), "GDP chunk output differs from stepping");
  for (int i : {0, 1})
    check(!std::memcmp(state[i].layer, serial[i].layer, sizeof(GdpState)), "GDP history or state drift");
}

void test_experts() {
  // Include an incompletely filled second tile and check different
  // per-block scales. Neither matrix is square.
  constexpr int n = 37, bytes = inner * latent / 2;
  Buffer<uint8_t> payload(2 * bytes), scales(bytes / 8), act(n * inner), as(n * inner / 32);
  std::mt19937 rng(64);
  for (int i = 0; i < bytes * 2; ++i) payload[i] = rng();
  for (int i = 0; i < bytes / 8; ++i) scales[i] = 119 + rng() % 6;
  for (int i = 0; i < n * inner; ++i) act[i] = rng() % 96;
  for (int i = 0; i < n * inner / 32; ++i) as[i] = 120 + rng() % 6;
  Buffer<MoeExpertView> views(3);
  for (int i : {0, 1}) {
    views[i].payload = payload.ptr + i * bytes;
    views[i].fp4_scales = scales.ptr + i * bytes / 16;
  }
  Buffer<MoeSegment> seg(1);
  seg[0] = {0, n, 0};
  Buffer<B> fc1(2 * n * inner);
  Buffer<float> fc2(2 * n * latent);
  for (int i : {0, 1}) {
    if (i) launch_mxfp4_retile_latent(views, 1, nullptr);
    launch_moe_grouped_a8w4_bf16(act, latent, as, latent / 32, nullptr, seg, 1, n, views, 0,
                                 fc1.ptr + i * n * inner, inner, inner, latent, nullptr, nullptr, nullptr, 0, i);
    launch_moe_grouped_a8w4_f32(act, inner, as, inner / 32, nullptr, seg, 1, n, views, 1,
                                fc2.ptr + i * n * latent, latent, latent, inner, nullptr, nullptr, nullptr, 0, i);
  }
  sync();
  check(!std::memcmp(fc1.ptr, fc1.ptr + n * inner, n * inner * sizeof(B)), "MXFP4 up projection");
  check(!std::memcmp(fc2.ptr, fc2.ptr + n * latent, n * latent * sizeof(float)), "MXFP4 down projection");
  Buffer<MoeTile> tiles(321);
  Buffer<int32_t> count(1), rows(n);
  tiles[0] = {0, 0};
  tiles[1] = {0, kMoeA8w4LatentRows};
  count[0] = 2;
  for (int i = 0; i < n; ++i) rows[i] = n - i - 1;
  std::fill_n(act.ptr, latent, 0);  // a zero group in the partial tile
  Buffer<uint8_t> codes(n * inner), ref(n * inner), exp(n * inner / 32), ref_exp(n * inner / 32);
  launch_moe_grouped_a8w4_bf16(act, latent, as, latent / 32, rows, seg, 1, n, views, 0,
                               fc1, inner, inner, latent, nullptr, tiles, count, 2, true);
  launch_nemochonk_relu2_mxfp8_rows(fc1, n, inner, ref, ref_exp, nullptr);
  // The host sees a bound on the number of tiles. Vary that bound
  // across the pipeline cutoff while keeping the same two live tiles.
  for (int cap : {320, 321}) {
    launch_nemochonk_moe_relu2(act, as, rows, seg, views, tiles, count, cap, codes, exp, nullptr);
    launch_moe_grouped_a8w4_f32(codes, inner, exp, inner / 32, nullptr, seg, 1, n, views, 1,
                                fc2, latent, latent, inner, nullptr, tiles, count, cap, true);
    launch_moe_grouped_a8w4_f32(ref, inner, ref_exp, inner / 32, nullptr, seg, 1, n, views, 1,
                                fc2.ptr + n * latent, latent, latent, inner, nullptr, nullptr, nullptr, 0, true);
    sync();
    check(!std::memcmp(exp.ptr, ref_exp.ptr, n * inner / 32), "fused expert E8M0 scales");
    check(!std::memcmp(codes.ptr, ref.ptr, n * inner), "fused expert E4M3 codes");
    check(!std::memcmp(fc2.ptr, fc2.ptr + n * latent, n * latent * sizeof(float)), "expert pipeline depth");
  }
}

void test_index_gate() {
  constexpr int rows = 32;
  Buffer<int64_t> pos(rows);
  Buffer<int32_t> gate(1);
  Buffer<B> src(rows * hidden), dst(rows * hidden), ref(rows * hidden), weight(hidden), bias(hidden);
  for (int i = 0; i < rows * hidden; ++i) src[i] = bf(float(i % 53));
  for (int i = 0; i < hidden; ++i) weight[i] = bf(1.f);
  pos[0] = -1;
  for (int last : {topk - 1, topk, 0}) {
    pos[rows - 1] = last;
    gate[0] = -1;
    DGPP_CUDA_OK(cudaMemset(dst, 0xa5, rows * hidden * sizeof(B)));
    normalize_index(src, weight, bias, dst, rows, pos, gate, nullptr);
    normalize(src, weight, bias, ref, rows, hidden, nullptr);
    sync();
    check(gate[0] == int(last < topk), "index gate across mixed slots");
    for (int i = 0; i < rows * hidden; ++i)
      check(dst[i] == (last < topk ? 0xa5a5 : ref[i]), "conditional index normalization");
  }
}

void test_index_exchange() {
  constexpr int rows = 3;
  Buffer<int32_t> ids(rows * topk), out(rows * topk), counts(rows);
  Buffer<uint16_t> wire(rows * topk);
  for (int i = 0; i < rows * topk; ++i) ids[i] = 65536 - rows * topk + i;
  ids[0] = 0;
  pack_selected(ids, wire, rows, nullptr);
  finish_selected(wire, out, counts, rows, nullptr);
  sync();
  check(!std::memcmp(ids.ptr, out.ptr, rows * topk * sizeof(int32_t)), "unsigned index round trip");
  for (int i = 0; i < rows; ++i) {
    check(counts[i] == topk, "unsigned index count");
    counts[i] = -1;
  }
  out[0] = 1048575;
  finish_selected(nullptr, out, counts, rows, nullptr);
  sync();
  check(out[0] == 1048575, "wide index preservation");
  for (int i = 0; i < rows; ++i) check(counts[i] == topk, "wide index count");
}

void test_index_selection(int rows, int pages) {
  const int tokens = pages * block;
  Buffer<int32_t> ids(rows), table(pages * 2), counts(rows), selected(rows * topk), counter(2);
  Buffer<int64_t> pos(rows);
  Buffer<uint8_t> index(tokens * 128), q(rows * 1024), padded(rows * 4096);
  Buffer<float> scales(tokens), w(rows * 8), padded_w(rows * 32);
  const size_t compact_bytes = dsa_select_workspace_bytes(rows, tokens, 8);
  Buffer<uint8_t> scratch(dsa_select_workspace_bytes(rows, tokens)), compact(compact_bytes);
  check(dsa_select_workspace_bytes(rows, tokens) - compact_bytes == 96ull * tokens * 4, "index scratch size");
  std::mt19937 rng(412);
  auto code = [&] { return uint8_t((rng() & 128) | (rng() % 113)); };
  for (int i = 0; i < 2 * pages; ++i) table[i] = (i * 17 + i / pages) % pages;
  for (int i = 0; i < tokens; ++i) scales[i] = std::ldexp(1.f, int(rng() % 9) - 8);
  for (int i = 0; i < tokens * 128; ++i) index[i] = code();
  for (int r = 0; r < rows; ++r) {
    ids[r] = (r / 3) % 2;
    pos[r] = r % 9 == 3 ? -1 : r % 9 == 4 ? topk - 1 : r % 9 == 5 ? topk : tokens - 1 - 11 * r;
    for (int i = 0; i < 1024; ++i) padded[r * 4096 + i] = q[r * 1024 + i] = code();
    for (int i = 0; i < 8; ++i)
      padded_w[r * 32 + i] = w[r * 8 + i] = r % 7 == 1 ? 0.f : float(int(rng() % 100) - 50) / 81;
  }
  for (int n : {1, 7, 8, 9, 15, 16, 32, 33, 96, 4}) {
    if (n > rows) continue;
    auto run = [&](int h) {
      dsa_select_decode(h == 8 ? q.ptr : padded.ptr, h == 8 ? w.ptr : padded_w.ptr, ids, pos, n,
                        table, pages, index, scales, block, h, 128, topk, 1, topk, selected, counts,
                        h == 8 ? compact.ptr : scratch.ptr, tokens, counter, 0, nullptr, true);
      sync();
    };
    run(32);
    std::vector<int> expected(selected.ptr, selected.ptr + n * topk);
    DGPP_CUDA_OK(cudaMemset(compact, 0xa5, compact_bytes));
    run(8);
    for (int r = 0; r < n; ++r) {
      check(counts[r] == std::min(int(pos[r] + 1), topk), "eight-head count");
      if (pos[r] >= topk) {
        const auto* keys = reinterpret_cast<const uint64_t*>(scratch.ptr) + r * tokens;
        const auto* scores = reinterpret_cast<const uint32_t*>(compact.ptr) + r * tokens;
        for (int p = 0; p <= pos[r]; ++p)
          check(keys[p] == ((uint64_t(scores[p]) << 21) | uint64_t(p)), "eight-head composite scores");
      }
      check(!std::memcmp(selected.ptr + r * topk, expected.data() + r * topk, counts[r] * sizeof(int)),
            "eight-head selection");
    }
  }
}

void test_draft_selection() {
  constexpr int requests = 5, stride = 4, width = vocab / ranks;
  constexpr int accepted[requests] = {4, 1, 0, 3, 2};
  constexpr int cols = hidden, rows = requests * stride;
  Buffer<int64_t> pos(rows), chosen(requests);
  Buffer<int32_t> ids(rows), chosen_ids(requests);
  Buffer<B> states(rows * hidden), normalized(rows * cols), compact(requests * hidden), context(requests * cols);
  Buffer<B> hidden_out(rows * hidden);
  Buffer<float> logits(requests * width), out(rows * width);
  for (int q = 0; q < requests; ++q) {
    for (int r = 0; r < stride; ++r) {
      const int row = q * stride + r;
      ids[row] = requests - 1 - q;
      pos[row] = r < accepted[q] ? topk + 42 + row : -1;
      for (int d = 0; d < hidden; ++d) states[row * hidden + d] = B(row * hidden + d);
      for (int d = 0; d < cols; ++d) normalized[row * cols + d] = B(row * cols + d);
    }
    for (int d = 0; d < width; ++d) logits[q * width + d] = float(q * width + d + 1);
  }
  const Batch b{ids, pos, nullptr, 0, rows, 0};
  gather_draft_inputs(b, states, normalized, chosen_ids, chosen, compact, context, requests, nullptr);
  scatter_draft_outputs(pos, compact, logits, hidden_out, out, requests, stride, nullptr);
  // Compare the compact index queries with the full append. Every
  // accepted key must still be written even when its query is skipped.
  constexpr int pages = topk / block + 1;
  Buffer<int32_t> table(requests * pages);
  for (int q = 0; q < requests; ++q) table[q * pages + pages - 1] = q;
  Buffer<B> k(rows * 256), idx(rows * 128), query(rows * 1024), weights(rows * 8);
  for (int i = 0; i < rows * 256; ++i) k[i] = bf(float(i + 1));
  for (int i = 0; i < rows * 1024; ++i) query[i] = bf(float(i % 173 - 86));
  for (int i = 0; i < rows * 8; ++i) weights[i] = bf(float(i + 1));
  constexpr int slots = requests * block;
  Buffer<uint8_t> kc(slots * 256), vc(slots * 256), index(slots * 128);
  Buffer<float> ks(slots * 2), vs(slots * 2), scales(slots);
  Buffer<uint8_t> full(rows * 1024), packed(requests * 1024);
  Buffer<float> fw(rows * 8), pw(requests * 8);
  SparseCache cache{kc, vc, index, ks, vs, scales, table, pages};
  Buffer<B> last_query(requests * 1024), last_weights(requests * 8);
  for (int q = 0; q < requests; ++q) {
    const int last = q * stride + std::max(0, accepted[q] - 1);
    std::copy_n(query.ptr + last * 1024, 1024, last_query.ptr + q * 1024);
    std::copy_n(weights.ptr + last * 8, 8, last_weights.ptr + q * 8);
  }
  append(b, cache, {k, k, idx, last_query, last_weights, packed, pw, stride}, true, nullptr);
  sync();
  for (int row = 0; row < rows; ++row)
    check((ks[2 * (ids[row] * block + 42 + row)] > 0) == (pos[row] >= 0), "draft cache prefix");
  append(b, cache, {k, k, idx, query, weights, full, fw}, true, nullptr);
  sync();
  for (int q = 0; q < requests; ++q) {
    const int last = q * stride + std::max(0, accepted[q] - 1);
    check(chosen[q] == pos[last] && chosen_ids[q] == ids[last], "wrong draft position");
    check(!std::memcmp(packed.ptr + q * 1024, full.ptr + last * 1024, 1024), "draft index query");
    check(!std::memcmp(pw.ptr + q * 8, fw.ptr + last * 8, 8 * sizeof(float)), "draft index weights");
    check(!std::memcmp(context.ptr + q * cols, normalized.ptr + last * cols, cols * sizeof(B)), "draft normalized input");
    check(!std::memcmp(hidden_out.ptr + last * hidden, states.ptr + last * hidden, hidden * sizeof(B)), "draft hidden");
    for (int d = 0; d < width; ++d)
      check(out[last * width + d] == float(q * width + d + 1), "draft picker source");
    for (int r = q * stride; r < (q + 1) * stride; ++r)
      if (r != last) check(!out[r * width] && !hidden_out[r * hidden + 1], "overwrote a different draft row");
  }
}

void test_projection_groups() {
  const int32_t lengths[]{3, 33, 35, 32, 33, 32, 33};
  const RowRun grouped{.T = 201, .span_lens = lengths, .num_spans = 7, .decode_spans = 1};
  std::vector<int> groups;
  grouped.for_each_kernel_group(merge_projection_spans, [&](int, int rows, bool, int) {
    groups.push_back(rows);
  });
  check(groups == std::vector<int>({3, 68, 32, 33, 32, 33}), "short prompts changed projection path");
}

void test_attention_groups() {
  // A speculative prefix, two short prompts whose sum exceeds 128, two
  // long prompts and a short tail. Each must keep its solo arithmetic.
  const int32_t lengths[] = {4, 67, 65, 128, 240, 17};
  const RowRun grouped{.T = 521, .span_lens = lengths, .num_spans = 6, .decode_spans = 1};
  std::vector<int> modes;
  int launches = 0;
  attention_groups(grouped, [&](int first, int rows, bool warp) {
    check(first == int(modes.size()), "noncontiguous attention groups");
    modes.insert(modes.end(), rows, warp);
    ++launches;
  });
  check(launches == 3 && modes.size() == 521, "attention groups failed to coalesce");
  int offset = 0;
  for (int n : lengths) {
    attention_groups(RowRun{.T = n, .decode = offset == 0}, [&](int first, int rows, bool warp) {
      check(first == 0 && rows == n && warp == (n >= 128), "solo attention path");
      for (int j = 0; j < rows; ++j) check(modes[offset + j] == warp, "batch changed attention path");
    });
    offset += n;
  }
}

void test_attention() {
  constexpr int n = 2, splits = 2, width = sparse_heads * 256;
  Buffer<int32_t> ids(n), table(1), selected(n * topk), counts(n);
  Buffer<int64_t> pos(n);
  pos[1] = 1;
  Batch b{ids, pos, nullptr, 0, n, 0};
  Buffer<B> q(n * width), k(n * 256), v(n * 256), index(n * 128);
  for (int i = 0; i < n * 256; ++i) v[i] = bf((i % 256 < 128 ? .125f : 16.f) * (i < 256 ? 1 : 2));
  Buffer<uint8_t> kc(256 * block), vc(256 * block), ic(128 * block);
  Buffer<float> ks(2 * block), vs(2 * block), is(block), m(n * splits * sparse_heads), l(n * splits * sparse_heads);
  Buffer<float> c(n * splits * width), output(n * width);
  append(b, {kc, vc, ic, ks, vs, is, table, 1}, {k, v, index, nullptr, nullptr, nullptr, nullptr}, false, nullptr);
  causal_list(b, selected, counts, nullptr);
  qsa_attn_partial_gather(q, width, reinterpret_cast<B*>(kc.ptr), reinterpret_cast<B*>(vc.ptr),
                          ids, selected, topk, counts, n, splits, sparse_heads, 1, 256, block, table, 1, 1.f / 16.f,
                          m, l, c, nullptr, 0, 8, 1, ks, vs, true);
  dsa_attn_combine(m, l, c, n, splits, sparse_heads, 256, output, nullptr);
  Buffer<float> warp_out(n * width);
  qsa_attn_prefill_warp(q, width, reinterpret_cast<B*>(kc.ptr), reinterpret_cast<B*>(vc.ptr), ids,
                        selected, topk, counts, n, sparse_heads, 1, block, table, 1, 1.f / 16.f, warp_out,
                        nullptr, ks, vs, true);
  sync();
  check(!std::memcmp(warp_out.ptr, output.ptr, n * width * sizeof(float)), "warp FP8 scale indexing");
  for (int i = 0; i < n * width; ++i)
    check(output[i] == (i % 256 < 128 ? .125f : 16.f) * (i < width ? 1.f : 1.5f), "FP8 per-128 attention scales");
}
}  // namespace

int main() try {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 2;
  test_pixtral_merge();
  test_router_pair();
  test_columns();
  test_route();
  test_route_tiles();
  test_relu2_mxfp8();
  test_wide();
  test_transition(7);
  test_transition(513);
  test_gdp();
  test_experts();
  test_index_gate();
  test_index_exchange();
  test_index_selection(96, 145);
  test_index_selection(9, 2048);
  test_draft_selection();
  test_projection_groups();
  test_attention_groups();
  test_attention();
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
