#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "common/test.hpp"
#include "kda_test_helpers.hpp"
#include "kernels/dsa.hpp"
#include "kernels/glm_norm.hpp"
#include "kernels/kda.hpp"
#include "kernels/kernels.hpp"
#include "kernels/moe_launch.hpp"
#include "models/ling/attention.hpp"
#include "models/ling/dspark_kernels.hpp"
#include "models/ling/loader.hpp"

namespace {
using namespace dgpp;
using namespace dgpp::ling;
using kda_test::DevBuf;

template <class T>
DevBuf upload(const std::vector<T>& values) {
  DevBuf d(values.size() * sizeof(T));
  d.upload(values.data(), d.bytes);
  return d;
}

template <class T>
std::vector<T> read(const DevBuf& d) {
  std::vector<T> values(d.bytes / sizeof(T));
  d.download(values.data(), d.bytes);
  return values;
}

void check(bool test, const char* message) {
  if (!test) throw std::runtime_error(message);
}

DGPP_TEST(ling33_boundary_norm) {
  constexpr int width = 4096;
  std::mt19937 rng(122);
  auto random = [&](int n) {
    std::vector<B> data(n);
    for (auto& x : data)
      x = float_to_bf16_bits(std::ldexp(float(int(rng() % 513) - 256), int(rng() % 35) - 24));
    return data;
  };
  auto weight = upload(random(width));
  for (int rows : {1, 5, 8, 9, 32, 127, 512, 2048}) {
    auto input = random(rows * width);
    std::fill_n(input.begin(), width, B(0));
    auto add = random(rows * width);
    std::fill_n(add.begin(), width, B(0));
    if (rows == 1) input[17] = float_to_bf16_bits(0.03f);
    auto x = upload(input), ref = upload(input), delta = upload(add);
    DevBuf y(x.bytes), expected(x.bytes);
    glm_residual_add_rmsnorm_bf16(ref.as<B>(), delta.as<B>(), weight.as<B>(), expected.as<B>(),
                                   rows, width, eps, nullptr);
    glm_residual_add_rmsnorm_4096_bf16(x.as<B>(), delta.as<B>(), weight.as<B>(), y.as<B>(),
                                       rows, eps, nullptr);
    check(read<B>(x) == read<B>(ref), "Ling boundary residual");
    check(read<B>(y) == read<B>(expected), "Ling boundary norm");
  }
}

DGPP_TEST(ling33_dspark_paged_window) {
  namespace d = dgpp::ling::dspark;
  // A non-contiguous, shared prefix followed by a partial query block at
  // the context limit. Check the five-row scratch page for a second slot.
  constexpr int blocks = 18, capacity = blocks * d::Page, start = capacity - 3;
  constexpr int stride = d::L + d::Rot, rows = d::Block * 2;
  const B one = float_to_bf16_bits(1.f);
  std::vector<int> table(2 * blocks);
  std::iota(table.begin(), table.begin() + blocks, 0);
  std::reverse_copy(table.begin(), table.begin() + blocks, table.begin() + blocks);
  auto physical = [&](int pos) { return table[blocks + pos / d::Page] * d::Page + pos % d::Page; };
  std::vector<int4> coords(capacity);
  coords[physical(start - 1)] = {16, -1, 3, 0};
  std::vector<B> rope(capacity * d::Rot);
  for (int i = 0; i < capacity; ++i)
    for (int j = 0; j < d::Rot / 2; ++j)
      rope[i * d::Rot + j + (i == 17 || i == 1 ? d::Rot / 2 : 0)] = one;
  std::vector<int64_t> pos(rows, -1);
  pos[0] = start - 1;
  for (int i = 0; i < 3; ++i) pos[d::Block + i] = start + i;
  auto map = upload(table), xy = upload(coords), angles = upload(rope), positions = upload(pos);
  d::Pages pages{map.as<int>(), blocks, xy.as<int4>(), angles.as<B>()};
  auto kv = upload(std::vector<B>(rows * stride, one)), scale = upload(std::vector<B>(d::L, one));
  auto cache = upload(std::vector<B>((capacity + d::Page) * stride, 0));
  auto requests = upload(std::vector<int>(rows, 1));
  d::append(pages, requests.as<int>(), positions.as<int64_t>(), d::Block, kv.as<B>(), scale.as<B>(),
            cache.as<B>(), nullptr);
  const auto prefix = read<B>(cache);
  const int last = physical(start - 1) * stride;
  check(prefix[last] == one && prefix[last + d::L] == one &&
            prefix[last + d::L + 1] == float_to_bf16_bits(-1.f), "DSpark mRoPE append");
  auto q = upload(std::vector<B>(rows * d::A * query_dim, one));
  auto list = upload(std::vector<int>(rows * d::List, -1));
  auto counts = upload(std::vector<int>(rows, -1));
  d::stage(pages, 1, positions.as<int64_t>(), d::Block, kv.as<B>(), scale.as<B>(), cache.as<B>(),
           q.as<B>(), list.as<int>(), counts.as<int>(), nullptr);
  const auto result = read<B>(cache), queries = read<B>(q);
  const auto selected = read<int>(list), size = read<int>(counts);
  check(std::equal(prefix.begin(), prefix.begin() + (capacity + d::Block) * stride,
                   result.begin()), "DSpark query overwrote context or adjacent slot");
  for (int row = d::Block; row < rows; ++row) {
    const int n = row < d::Block + 3 ? d::Window + 3 : 0;
    check(size[row] == n, "DSpark ragged query count");
    for (int j = 0; j < n; ++j) {
      int id = j < d::Window ? physical(start - d::Window + j) : capacity + d::Block + j - d::Window;
      check(selected[row * d::List + j] == id, "DSpark context and bidirectional block");
    }
    const B expected = row == d::Block ? float_to_bf16_bits(-1.f) : one;
    check(result[(capacity + row) * stride + d::L] == (n ? expected : B(0)), "DSpark KV scratch");
    for (int h = 0; h < d::A; ++h)
      check(queries[(row * d::A + h) * query_dim + head_dim] == expected, "DSpark query RoPE");
  }
}

DGPP_TEST(ling33_kda_shared_prefill) {
  constexpr int heads = 16, dim = 128, width = heads * dim, stride = 3 * width + heads;
  constexpr int rows = 513;
  std::mt19937 rng(314);
  std::uniform_real_distribution<float> sample(-2.f, 2.f);
  std::vector<B> qkv(rows * width * 3), g(rows * width), beta(rows * stride);
  std::vector<float> a(heads), bias(width), state(width * dim);
  for (auto* v : {&qkv, &g, &beta})
    for (auto& x : *v) x = float_to_bf16_bits(sample(rng));
  for (auto* v : {&a, &bias, &state})
    for (auto& x : *v) x = sample(rng);
  auto x = upload(qkv), f = upload(g), b = upload(beta), log = upload(a), dt = upload(bias);
  auto expected = upload(state), actual = upload(state);
  DevBuf scratch(8 << 20);
  for (int n : {1, 15, 16, 255, 256, 257, rows}) {
    DevBuf ref(n * width * sizeof(B)), out(ref.bytes);
    // Start each chunk with the preceding chunk's entire live FP32 state.
    const auto run = [&](DevBuf& st, DevBuf& y, void* work) {
      kda_recurrent_fwd(x.p, f.p, b.as<B>() + 3 * width, stride, log.as<float>(), dt.as<float>(),
                        st.as<float>(), y.p, n, heads, dim, dim, -5.f, float(1. / std::sqrt(dim)),
                        nullptr, {}, work, scratch.bytes);
    };
    run(expected, ref, nullptr);
    run(actual, out, scratch.p);
    check(read<B>(ref) == read<B>(out), "prefill BF16 result");
    check(read<uint32_t>(expected) == read<uint32_t>(actual), "prefill FP32 state bits");
  }
}

DGPP_TEST(ling33_fused_ffn) {
  constexpr int h = 4096, inner = 320, k = 8;
  std::mt19937 rng(31415);
  std::uniform_real_distribution<float> sample(-7.f, 7.f);
  for (int n : {1, 8, 32}) {
    std::vector<B> pair(2 * n * inner), gate(n * inner), up(n * inner), shared(n * h);
    for (int i = 0; i < n * inner; ++i) {
      const int a = i + (i / inner) * inner;
      pair[a] = gate[i] = float_to_bf16_bits(sample(rng));
      pair[a + inner] = up[i] = float_to_bf16_bits(sample(rng));
    }
    auto g = upload(gate), u = upload(up), both = upload(pair);
    DevBuf ref(g.bytes), act(g.bytes);
    for (float limit : {0.f, 4.f}) {
      launch_moe_swiglu_clamp(g.as<B>(), u.as<B>(), ref.as<B>(), n * inner, limit, nullptr);
      paired_swiglu(both.as<B>(), act.as<B>(), n, inner, limit, nullptr);
      check(read<B>(ref) == read<B>(act), "paired gate and up");
    }

    std::vector<float> weights(n * k), slots(n * (k + 1) * h);
    std::vector<int64_t> pos(n, 42);
    if (n > 1) pos[n / 2] = -1;
    for (auto& v : shared) v = float_to_bf16_bits(sample(rng));
    for (auto* vec : {&weights, &slots})
      for (auto& v : *vec) v = sample(rng);
    auto w = upload(weights), down = upload(slots), p = upload(pos);
    DevBuf acc(n * h * sizeof(float)), rounded(n * h * sizeof(B));
    launch_moe_slot_accum_routed_f32(acc.as<float>(), down.as<float>(), w.as<float>(), n, h, k,
                                      nullptr, p.as<int64_t>());
    auto expected = upload(shared), decode = upload(shared), prefill = upload(shared);
    launch_moe_round_bf16(rounded.as<B>(), acc.as<float>(), n * h, nullptr);
    add_inplace_bf16(expected.p, rounded.p, n * h, nullptr);
    add_routed(decode.as<B>(), down.as<float>(), n, h, nullptr, w.as<float>(), p.as<int64_t>());
    add_routed(prefill.as<B>(), acc.as<float>(), n, h, nullptr);
    check(read<B>(expected) == read<B>(decode), "routed decode");
    check(read<B>(expected) == read<B>(prefill), "routed prefill");
  }
}

DGPP_TEST(ling33_routed_prefill_add) {
  constexpr int rows = 19, k = 8;
  std::mt19937 rng(491);
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  for (int h : {256, 4096}) {
    const int count = rows * h;
    std::vector<B> shared(count), rounded(k * count);
    std::vector<float> weights(rows * k), slots(k * count);
    std::vector<int> ids(rows * k), map(rows * k);
    std::vector<int64_t> pos(rows, 1);
    pos[5] = -1;
    for (auto& v : shared) v = float_to_bf16_bits(sample(rng));
    for (auto& v : weights) v = sample(rng);
    for (auto& v : ids) v = int(rng() % 12);  // Include ties in the expert IDs.
    std::iota(map.begin(), map.end(), 0);
    std::shuffle(map.begin(), map.end(), rng);
    for (int i = 0; i < k * count; ++i) {
      slots[i] = sample(rng);
      rounded[i] = float_to_bf16_bits(slots[i]);
    }
    auto w = upload(weights), key = upload(ids), idx = upload(map), p = upload(pos);
    auto f32 = upload(slots), bf16 = upload(rounded);
    for (bool narrow : {false, true}) {
      auto ref = upload(shared), out = upload(shared);
      DevBuf acc(count * sizeof(B));
      if (narrow)
        launch_moe_accum_ordered_bf16down(acc.as<B>(), bf16.as<B>(), h, idx.as<int>(),
                                          key.as<int>(), w.as<float>(), rows, k, h, nullptr, -1,
                                          p.as<int64_t>());
      else
        launch_moe_accum_ordered(acc.as<B>(), f32.as<float>(), h, idx.as<int>(), key.as<int>(),
                                 w.as<float>(), -1, rows, k, h, nullptr, p.as<int64_t>());
      add_inplace_bf16(ref.p, acc.p, count, nullptr);
      launch_moe_add_routed8(out.as<B>(), narrow ? bf16.p : f32.p, narrow, idx.as<int>(),
                             key.as<int>(), w.as<float>(), rows, h, nullptr, p.as<int64_t>());
      check(read<B>(ref) == read<B>(out), "ordered prefill add");
    }
  }
}

DGPP_TEST(ling33_router_tiles) {
  const auto cfg = Config{}.moe();
  constexpr int rows = 2048;
  const int h = cfg.hidden, e = cfg.n_experts;
  std::mt19937 rng(2893);
  std::uniform_real_distribution<float> sample(-0.2f, 0.2f);
  std::vector<B> gate(h * e), hidden(rows * h);
  std::vector<float> bias(e);
  for (auto* vec : {&gate, &hidden})
    for (auto& x : *vec) x = float_to_bf16_bits(sample(rng));
  for (auto& x : bias) x = sample(rng);
  auto x = upload(hidden), w = upload(gate), b = upload(bias);
  for (int n : {7, 8, 15, 16, 17, 63, 64, 65, 129, rows}) {
    DevBuf scores(n * e * sizeof(float)), corrected(scores.bytes);
    DevBuf ids(n * cfg.top_k * sizeof(int)), weights(ids.bytes);
    const auto run = [&](bool tiled) {
      launch_moe_router(x.as<B>(), w.as<B>(), b.as<float>(), ids.as<int>(), weights.as<float>(),
                        scores.as<float>(), corrected.as<float>(), cfg, n, nullptr, nullptr, tiled);
    };
    run(false);
    const auto dots = read<uint32_t>(scores), keys = read<uint32_t>(corrected);
    const auto order = read<int>(ids);
    const auto values = read<uint32_t>(weights);
    run(true);
    check(dots == read<uint32_t>(scores), "router score bits");
    check(keys == read<uint32_t>(corrected), "router bias bits");
    check(order == read<int>(ids), "router membership and order");
    check(values == read<uint32_t>(weights), "router weight bits");
  }
}

DGPP_TEST(ling33_grouped_router) {
  auto cfg = Config{}.moe();
  const int h = cfg.hidden, experts = cfg.n_experts;
  std::vector<B> gate(h * experts), hidden(19 * h);
  std::vector<float> bias(experts, -2.f);
  // One large outlier fails to carry its otherwise weak group. Every
  // retained pair straddles the two halves of a warp's group.
  bias[0] = 1.5f;
  std::vector<int> expected;
  for (int g = 1; g <= 5; ++g) {
    const int i = g * 64 + 3;
    bias[i] = 0.6f;
    bias[i + 32] = 0.55f;
    gate[h * i] = float_to_bf16_bits(1);
    if (g < 5) {
      expected.push_back(i);
      expected.push_back(i + 32);
    }
  }
  for (int r = 0; r < 19; ++r) hidden[h * r] = float_to_bf16_bits(r % 2);
  auto x = upload(hidden), w = upload(gate), b = upload(bias);
  for (int n : {1, 15, 16, 19}) {
    DevBuf scores(n * experts * sizeof(float)), corrected(scores.bytes);
    DevBuf ids(n * cfg.top_k * sizeof(int)), weights(ids.bytes);
    launch_moe_router(x.as<B>(), w.as<B>(), b.as<float>(), ids.as<int>(), weights.as<float>(),
                      scores.as<float>(), corrected.as<float>(), cfg, n, nullptr);
    auto indices = read<int>(ids);
    auto values = read<float>(weights);
    for (int row = 0; row < n; ++row) {
      const float p = 1.f / (1.f + std::exp(-float(row % 2)));
      for (int j = 0; j < cfg.top_k; ++j) {
        const auto i = row * cfg.top_k + j;
        check(indices[i] == expected[j], "biased group membership or tie");
        const float ref = 2.5f * (j % 2 ? 0.5f : p) / (4 * (p + 0.5f));
        check(std::abs(values[i] - ref) < 1.e-6f, "grouped router normalized weight");
      }
    }
  }
}

DGPP_TEST(ling33_index_guard) {
  constexpr int rows = 8, topk = 2048, first_sparse = topk + pool_size - 1;
  constexpr int blocks = first_sparse / kv_block + 1;
  std::vector<int> pages(rows * blocks), spans, requests(rows);
  std::iota(pages.begin(), pages.end(), 0);
  std::iota(requests.begin(), requests.end(), 0);
  for (int i = 0; i < rows; ++i) spans.insert(spans.end(), {i, 1});
  std::vector<B> table(blocks * kv_block * rope_dim);
  dsa_rope_table_host(theta, rope_dim, blocks * kv_block, table.data());
  auto dr = upload(requests), ds = upload(spans), dt = upload(pages), rope = upload(table);
  auto cache = upload(std::vector<int4>(rows * blocks * kv_block));
  DevBuf angles(rows * rope_dim * sizeof(B)), ids(rows * sizeof(int64_t)), flag(sizeof(int));
  // Every replay must update the flag, including a switch back to short requests.
  for (int last : {first_sparse - 1, first_sparse, -1}) {
    std::vector<int64_t> pos{3, 0, 7, -1, 64, 18, last, 42};
    auto dp = upload(pos);
    IndexBatch b{dr.as<int>(), dp.as<int64_t>(), ds.as<int>(), dt.as<int>(), blocks, rows,
                 rows, 0, cache.as<int4>()};
    place_positions(b, nullptr, rope.as<B>(), angles.as<B>(), ids.as<int64_t>(), nullptr,
                    flag.as<int>(), topk);
    check(read<int>(flag)[0] == int(last < first_sparse), "mixed index projection guard");
  }
}

DGPP_TEST(ling33_sparse_index) {
  constexpr int blocks = 160, pools = blocks * (kv_block / pool_size);
  constexpr int topk = 2048, width = topk + pool_size - 1;
  std::vector<int64_t> pos{-1, 0, 2, 2047, 2050, 2051, 4180, pools * pool_size - 2};
  const int rows = int(pos.size());
  std::vector<int> pages(blocks);
  std::iota(pages.rbegin(), pages.rend(), 0);
  // Exact integer products exercise all 32 heads and negative head
  // weights. Deliberate ties at the cutoff select the lower pool ID.
  std::mt19937 rng(121);
  std::vector<B> q(rows * index_heads * head_dim), w(rows * index_heads), k(pools * head_dim);
  for (auto* v : {&q, &k, &w})
    for (auto& x : *v) x = float_to_bf16_bits(int(rng() % 5) - 2);
  auto dp = upload(pos), dt = upload(pages), dq = upload(q), dw = upload(w), dk = upload(k);
  auto dr = upload(std::vector<int>(rows));
  IndexBatch batch{dr.as<int>(), dp.as<int64_t>(), nullptr, dt.as<int>(), blocks, rows, rows, 0,
                   nullptr};
  DevBuf scratch(dsa_select_prefill_workspace_bytes(rows, pools, topk / pool_size));
  DevBuf selected(rows * width * sizeof(int)), counts(rows * sizeof(int));
  select_index(batch, dq.as<B>(), dw.as<B>(), dk.as<B>(), topk, pools, scratch.as<uint64_t>(),
               selected.as<int>(), counts.as<int>(), nullptr);
  const auto ids = read<int>(selected), sizes = read<int>(counts);
  for (int i = 0; i < rows; ++i) {
    const int full = int((pos[i] + 1) / pool_size);
    std::vector<int> score(full), order(full);
    std::iota(order.begin(), order.end(), 0);
    if (full > topk / pool_size) {
      for (int j = 0; j < full; ++j) {
        const int at = pages[j / 32] * 32 + j % 32;
        for (int h = 0; h < index_heads; ++h) {
          const int a = i * index_heads + h;
          int dot = 0;
          for (int d = 0; d < head_dim; ++d)
            dot += int(bf16_bits_to_float(q[a * head_dim + d])) *
                   int(bf16_bits_to_float(k[at * head_dim + d]));
          score[j] += std::max(0, dot) * int(bf16_bits_to_float(w[a]));
        }
      }
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return score[a] > score[b]; });
      order.resize(topk / pool_size);
      std::sort(order.begin(), order.end());
    }
    std::vector<int> ref;
    for (int j : order)
      for (int d = 0; d < pool_size; ++d) ref.push_back(j * pool_size + d);
    for (int j = full * pool_size; j <= pos[i]; ++j) ref.push_back(j);
    check(int(ref.size()) == sizes[i], "sparse index count");
    ref.resize(width, -1);
    check(std::equal(ref.begin(), ref.end(), ids.begin() + i * width), "sparse index membership");
  }
}

DGPP_TEST(ling33_multimodal_rope) {
  // First chunk contains the beginning of a 3x7 image. The second
  // starts inside it. The next text token resumes the temporal axis.
  constexpr int rows = 24, first = 5;
  std::vector<int64_t> pos(rows);
  std::iota(pos.begin(), pos.end(), 0);
  std::vector<B> table(kv_block * rope_dim);
  dsa_rope_table_host(theta, rope_dim, kv_block, table.data());
  auto dp = upload(pos), dt = upload(table), dr = upload(std::vector<int>(rows)),
       page = upload(std::vector<int>{0});
  DevBuf cached(kv_block * sizeof(int4)), row_ids(rows * sizeof(int64_t)),
      rope(rows * rope_dim * sizeof(B));
  for (int start : {0, first, 22}) {
    const int n = (start == 0 ? first : start == first ? 22 : rows) - start;
    auto spans = upload(std::vector<int>{0, n});
    IndexBatch batch{
        dr.as<int>(),     dp.as<int64_t>() + start, spans.as<int>(), page.as<int>(), 1, n, 1, 0,
        cached.as<int4>()};
    std::vector<int4> map(n);
    for (int j = 0; j < n; ++j) {
      const int i = start + j - 1;
      if (i >= 0 && i < 21) map[j] = {start ? j + 1 : i, i / 7 - 1, i % 7 - 3, 0};
    }
    auto offsets = upload(map);
    place_positions(batch, start == 22 ? nullptr : offsets.as<int4>(), dt.as<B>(), rope.as<B>(),
                    row_ids.as<int64_t>(), nullptr);
    auto angles = read<B>(rope);
    for (int j = 0; j < n; ++j) {
      const int p = start + j;
      for (int d = 0; d < rope_dim / 2; ++d) {
        const int t = p == 0 ? 0 : std::max(1, p - 20);
        const int a = (!p || p > 21 || d >= 24) ? t : d % 2 ? (p - 1) % 7 - 2 : (p - 1) / 7;
        const int at = std::abs(a) * rope_dim + d;
        check(angles[j * rope_dim + d] == table[at], "mRoPE cosine");
        check(angles[j * rope_dim + d + 32] == (table[at + 32] ^ (a < 0 ? 0x8000 : 0)),
              "mRoPE sine");
      }
    }
  }
}
}  // namespace

int main() {
  return dgpp::test::run_all();
}
