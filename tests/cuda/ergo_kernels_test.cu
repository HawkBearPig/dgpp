// Amazon Ergo's row kernels against their host statements, bitwise
// (kernels/ergo.hpp), and the EXL3 row-form MoE kernels against the strict
// host oracle (kernels/exl3_moe_rows.hpp, models/exl3_matrix.hpp).
//
// A host statement repeats a kernel's arithmetic in the kernel's order: one
// rounding per operation, a row's sum of squares as the per-thread sums in
// ascending element order, a warp's 32 sums in its shuffle tree, the eight
// warps in ascending order. The reciprocal square root is the device's
// instruction, read through a probe kernel on the statement's own inputs,
// so a statement and its kernel agree to the bit.
//
// The grouped form (a prefill chunk's: the routes sorted by expert, one
// launch per projection) must write the slot form's rows to the bit.
//
// The MoE kernels are judged a stage at a time: the up projection with its
// squared ReLU against the oracle of the token row, the down projection
// against the oracle of the DEVICE's activation row, each within the
// streaming core's budget (2 bf16 ulps over a 1e-3 cancellation floor; the
// activation, a square of a rounded dot, within 6).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/ergo.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_moe_rows.hpp"
#include "kernels/moe_launch.hpp"
#include "models/exl3_matrix.hpp"
#include "models/moe.hpp"
#include "scale_gemm_test_helpers.hpp"

namespace {

using namespace scale_gemm_test;
using dgpp::bf16_bits_to_float;
using dgpp::float_to_bf16_bits;

constexpr int kThreads = 256;

__global__ void rsqrt_probe_kernel(const float* in, float* out, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) out[i] = rsqrtf(in[i]);
}

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  Dev() = default;
  explicit Dev(size_t count) : n(count) {
    DGPP_CUDA_OK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T) + 64));
    DGPP_CUDA_OK(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T) + 64));
  }
  explicit Dev(const std::vector<T>& v) : Dev(v.size()) { put(v); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  Dev(Dev&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; }
  ~Dev() { cudaFree(p); }
  void put(const std::vector<T>& v) {
    DGPP_CUDA_OK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> v(n);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    DGPP_CUDA_OK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};

std::vector<float> device_rsqrt(const std::vector<float>& x) {
  Dev<float> in(x), out(x.size());
  const int n = static_cast<int>(x.size());
  rsqrt_probe_kernel<<<(n + 255) / 256, 256>>>(in.p, out.p, n);
  DGPP_CUDA_OK(cudaGetLastError());
  return out.get();
}

// A row's sum of squares in the kernels' order.
template <class Load>
float row_squares(int hidden, Load&& load) {
  float t[kThreads];
  for (int th = 0; th < kThreads; ++th) {
    float s = 0.0f;
    for (int c = th; c < hidden; c += kThreads) {
      const float v = load(c);
      s = s + v * v;
    }
    t[th] = s;
  }
  float total = 0.0f;
  for (int w = 0; w < kThreads / 32; ++w) {
    float v[32], n[32];
    std::copy(t + w * 32, t + w * 32 + 32, v);
    for (int o = 16; o > 0; o >>= 1) {
      for (int l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ o];
      std::copy(n, n + 32, v);
    }
    total = w == 0 ? v[0] : total + v[0];
  }
  return total;
}

float mean_plus_eps(float ss, int n, float eps) { return ss / static_cast<float>(n) + eps; }

std::vector<float> random_floats(Rng& rng, size_t n, float scale) {
  std::vector<float> v(n);
  for (auto& x : v) x = static_cast<float>(rng.unit() + rng.unit()) * scale;
  return v;
}

std::vector<uint16_t> random_bf16(Rng& rng, size_t n, float scale) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = float_to_bf16_bits(static_cast<float>(rng.unit() + rng.unit()) * scale);
  return v;
}

template <typename T>
void require_same(const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
  if (got.size() != want.size()) throw std::runtime_error(what + ": sizes differ");
  for (size_t i = 0; i < got.size(); ++i)
    if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0)
      throw std::runtime_error(what + ": first difference at element " + std::to_string(i) + " of " +
                               std::to_string(got.size()));
}

constexpr float kEps = 1e-12f;

// Row scales that take the sums through their range: ordinary, large, tiny.
float row_scale(int r) { return r % 5 == 2 ? 3.0e4f : r % 5 == 3 ? 2.0e-7f : 1.0f; }

void test_norm() {
  Rng rng(0xE460);
  for (const int hidden : {8192, 2048, 1000}) {
    const int rows = hidden == 8192 ? dgpp::kErgoFusedNormMinRows + 1 : 7;
    std::vector<float> h(static_cast<size_t>(rows) * hidden);
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < hidden; ++c)
        h[static_cast<size_t>(r) * hidden + c] = static_cast<float>(rng.unit() + rng.unit()) * row_scale(r);
    const std::vector<float> w = random_floats(rng, static_cast<size_t>(hidden), 1.5f);
    std::vector<float> x(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      const float* row = h.data() + static_cast<size_t>(r) * hidden;
      x[static_cast<size_t>(r)] = mean_plus_eps(row_squares(hidden, [&](int c) { return row[c]; }), hidden, kEps);
    }
    const std::vector<float> rs = device_rsqrt(x);
    std::vector<uint16_t> want(h.size());
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < hidden; ++c) {
        const size_t i = static_cast<size_t>(r) * hidden + c;
        want[i] = float_to_bf16_bits(h[i] * rs[static_cast<size_t>(r)] * w[static_cast<size_t>(c)]);
      }
    Dev<float> dh(h), dw(w);
    Dev<uint16_t> dx(h.size());
    dgpp::ergo_norm_bf16(dh.p, dw.p, dx.p, rows, hidden, kEps, 0);
    require_same(dx.get(), want, "norm at hidden " + std::to_string(hidden));
    // A row alone is the row of the batch.
    Dev<uint16_t> one(static_cast<size_t>(hidden));
    dgpp::ergo_norm_bf16(dh.p + static_cast<size_t>(3) * hidden, dw.p, one.p, 1, hidden, kEps, 0);
    require_same(one.get(), std::vector<uint16_t>(want.begin() + 3 * hidden, want.begin() + 4 * hidden),
                 "norm of one row at hidden " + std::to_string(hidden));
  }
}

void test_merge() {
  Rng rng(0xE461);
  for (const auto& [hidden, rows] : {std::pair{8192, 1}, {8192, 3}, {8192, 16}, {8192, 25},
                                     {8192, dgpp::kErgoFusedNormMinRows}, {2048, 6}}) {
    const size_t stride = static_cast<size_t>(hidden) + 24;
    std::vector<uint16_t> b(static_cast<size_t>(rows) * stride, 0x7FC0);  // the padding is never read
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < hidden; ++c)
        b[static_cast<size_t>(r) * stride + c] =
            float_to_bf16_bits(static_cast<float>(rng.unit() + rng.unit()) * row_scale(r));
    const std::vector<float> w = random_floats(rng, static_cast<size_t>(hidden), 1.5f);
    const std::vector<float> gb = random_floats(rng, static_cast<size_t>(hidden), 0.5f);
    const std::vector<float> gr = random_floats(rng, static_cast<size_t>(hidden), 1.0f);
    const std::vector<float> h = random_floats(rng, static_cast<size_t>(rows) * hidden, 4.0f);
    std::vector<float> x(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      const uint16_t* row = b.data() + static_cast<size_t>(r) * stride;
      x[static_cast<size_t>(r)] =
          mean_plus_eps(row_squares(hidden, [&](int c) { return bf16_bits_to_float(row[c]); }), hidden, kEps);
    }
    const std::vector<float> rs = device_rsqrt(x);
    std::vector<float> want(h.size());
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < hidden; ++c) {
        const size_t i = static_cast<size_t>(r) * hidden + c;
        const float n = bf16_bits_to_float(b[static_cast<size_t>(r) * stride + c]) * rs[static_cast<size_t>(r)] *
                        w[static_cast<size_t>(c)];
        const float left = gb[static_cast<size_t>(c)] * n;
        const float right = gr[static_cast<size_t>(c)] * h[i];
        want[i] = left + right;
      }
    Dev<uint16_t> db(b);
    Dev<float> dw(w), dgb(gb), dgr(gr), dh(h);
    dgpp::ergo_branch_merge(db.p, stride, dw.p, dgb.p, dgr.p, dh.p, rows, hidden, kEps, 0);
    require_same(dh.get(), want, "merge at hidden " + std::to_string(hidden));
    Dev<float> fused(h);
    Dev<uint16_t> next(h.size()), reference(h.size());
    dgpp::ergo_norm_bf16(dh.p, dgb.p, reference.p, rows, hidden, kEps, 0);
    dgpp::ergo_branch_merge(db.p, stride, dw.p, dgb.p, dgr.p, fused.p, rows, hidden, kEps, 0, dgb.p, next.p);
    require_same(fused.get(), want, "fused merge residual");
    require_same(next.get(), reference.get(), "fused merge norm");
    if (hidden == 8192) {
      for (bool mapped : {false, true}) {
        const int pitch = rows + 3;
        std::vector<int32_t> map(4 * pitch, -1);
        std::vector<uint16_t> wire(h.size());
        for (int rank = 0; rank < 4; ++rank) {
          for (int r = 0; r < rows; ++r) {
            const int unit = mapped ? 4 * (rows - 1 - r) + rank : rank * rows + r;
            map[rank * pitch + r] = unit;
            std::copy_n(b.data() + r * stride + rank * 2048, 2048, wire.data() + unit * 2048);
          }
        }
        Dev<uint16_t> gathered(wire);
        Dev<int32_t> units(map);
        Dev<float> residual(h);
        dgpp::ergo_branch_merge_cols4(gathered.p, mapped ? units.p : nullptr, pitch, dw.p, dgb.p, dgr.p,
                                      residual.p, rows, kEps, 0);
        require_same(residual.get(), want, "merge from activation exchange");
      }
    }
  }
}

// Four local packet builders and a byte-copy gather. Exercise the last
// partial group, unaligned bit masks, signed zero and arbitrary BF16 bits.
void test_packet_limit() {
  // Header has one bit per value and one offset per 128 values.
  constexpr int rows = dgpp::kErgoPacketRows, cells = rows * dgpp::kErgoActWidth;
  constexpr int capacity = dgpp::kErgoPacketElems - cells / 16 - cells / 128;
  std::vector<uint16_t> data(cells);
  Dev<uint16_t> wire(data), votes(8);
  for (int n : {capacity, capacity + 1}) {
    std::fill_n(data.begin(), n, uint16_t{0x8000});
    wire.put(data);
    dgpp::ergo_packet_size(wire.p, nullptr, votes.p, rows, rows, 0, 0);
    const float size = bf16_bits_to_float(votes.get()[0]);
    if (n == capacity ? size != dgpp::kErgoPacketElems : size <= dgpp::kErgoPacketElems)
      throw std::runtime_error("incorrect capacity vote at the packet limit");
  }
}

void test_sparse_exchange() {
  constexpr int width = dgpp::kErgoActWidth;
  constexpr int packet = dgpp::kErgoPacketElems;
  constexpr int group = dgpp::kErgoPacketRows;
  for (const int rows : {1, 16, 19}) {
    const int groups = (rows + group - 1) / group, stride = rows + 1;
    const bool mapped = rows > 1;
    std::vector<int32_t> map(4 * stride, -1), packed_map(4 * stride, -1);
    std::vector<uint16_t> expected(4 * rows * width), gathered(4 * groups * packet);
    for (int rank = 0; rank < 4; ++rank) {
      for (int t = 0; t < rows; ++t) {
        const int u = mapped ? 4 * (rows - 1 - t) + rank : rank * rows + t;
        map[rank * stride + t] = u;
        for (int j = 0; j < width; ++j) {
          if ((j + 7 * u) % 5 == 0) expected[u * width + j] = static_cast<uint16_t>(u * width + j);
        }
        expected[u * width + 31] = 0x8000;
        expected[u * width + 32] = 0x7fc1;
      }
      for (int g = 0; g < groups; ++g)
        packed_map[rank * stride + g] = mapped ? 4 * g + rank : rank * groups + g;
    }
    Dev<int32_t> raw(map), small(packed_map);
    const int32_t* units = mapped ? raw.p : nullptr;
    const int32_t* packet_units = mapped ? small.p : nullptr;
    Dev<uint16_t> wire(expected), packets(gathered.size()), flags(8 + groups * 2);
    int bound = 0;
    for (int rank = 0; rank < 4; ++rank) {
      dgpp::ergo_packet_size(wire.p, units, flags.p, stride, rows, rank, 0);
      const auto votes = flags.get();
      for (int j = 0; j < 8; ++j)
        if (j != rank * 2 && votes[j]) throw std::runtime_error("bad packet vote");
      int longest = 0;
      for (int g = 0; g < groups; ++g) {
        int words = width * group / 16 + width * group / 128;
        for (int t = g * group; t < std::min(rows, (g + 1) * group); ++t) {
          const auto* src = expected.data() + map[rank * stride + t] * width;
          words += static_cast<int>(std::count_if(src, src + width, [](uint16_t x) { return x != 0; }));
        }
        longest = std::max(longest, (words + 127) / 128 * 128);
      }
      if (bf16_bits_to_float(votes[rank * 2]) != longest) throw std::runtime_error("bad packet bound");
      bound = std::max(bound, longest);
    }
    for (int size : {packet, bound}) {
      for (int rank = 0; rank < 4; ++rank) {
        dgpp::ergo_sparse_pack(wire.p, units, packets.p, packet_units, groups * 4, flags.p, stride, rows, rank, 0, size);
        if (flags.get()[0]) throw std::runtime_error("unexpected overflow packing sparse rows");
        const auto data = packets.get();
        for (int g = 0; g < groups; ++g) {
          const int start = packed_map[rank * stride + g] * size;
          std::copy_n(data.data() + start, size, gathered.data() + start);
        }
      }
      packets.put(gathered);
      for (int rank = 0; rank < 4; ++rank) {
        std::vector<uint16_t> local(expected.size(), 0xffff);
        for (int t = 0; t < rows; ++t) {
          const int start = map[rank * stride + t] * width;
          std::copy_n(expected.data() + start, width, local.data() + start);
        }
        wire.put(local);
        dgpp::ergo_sparse_unpack(packets.p, packet_units, wire.p, units, stride, rows, rank, 0, size);
        require_same(wire.get(), expected, "remote activation pieces");
      }
    }
    if (rows >= group) {
      for (int t = 0; t < group; ++t)
        std::fill_n(expected.data() + map[stride + t] * width, width, 0x3f80);
      wire.put(expected);
      dgpp::ergo_sparse_pack(wire.p, units, packets.p, packet_units, groups * 4, flags.p, stride, rows, 1, 0);
      if (flags.get()[0] != 0x3f80) throw std::runtime_error("missing dense fallback flag");
      require_same(wire.get(), expected, "input preserved for dense fallback");
    }
  }
}

uint32_t float_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}

void test_rope() {
  float inv_freq[64];
  dgpp::ergo_rope_inv_freq(1e6, inv_freq);
  // The reference's table: 1 / theta^(2 i / 128) in fp32.
  require(inv_freq[0] == 1.0f, "inv_freq[0] is one");
  for (int i = 1; i < 64; ++i) {
    require(inv_freq[i] < inv_freq[i - 1], "inv_freq falls");
    const double exact = std::pow(1e6, -2.0 * i / 128.0);
    require(std::fabs(inv_freq[i] - exact) <= 4e-7 * exact, "inv_freq within fp32 rounding of the formula");
  }
  const std::vector<int64_t> pos = {0, 1, -1, 511, 512, 4095, 262143, 1048575};
  const int rows = static_cast<int>(pos.size());
  Dev<int64_t> dpos(pos);
  Dev<float> dfreq(std::vector<float>(inv_freq, inv_freq + 64));
  const float sentinel = -7.0f;
  Dev<float> dout(std::vector<float>(static_cast<size_t>(rows) * 128, sentinel));
  dgpp::ergo_rope_table(dpos.p, dfreq.p, dout.p, rows, 0);
  const std::vector<float> got = dout.get();
  // Float64 angles narrowed to fp32. The device's cosine and sine are not
  // the host library's to the last bit of a double, so the narrowed values
  // may differ by one fp32 step where the double sits on a rounding edge.
  long off_by_one = 0;
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < 64; ++i) {
      const float c = got[static_cast<size_t>(r) * 128 + 2 * i], s = got[static_cast<size_t>(r) * 128 + 2 * i + 1];
      if (pos[static_cast<size_t>(r)] < 0) {
        require(c == sentinel && s == sentinel, "a padding row is not written");
        continue;
      }
      const double angle = static_cast<double>(pos[static_cast<size_t>(r)]) * static_cast<double>(inv_freq[i]);
      const float wc = static_cast<float>(std::cos(angle)), ws = static_cast<float>(std::sin(angle));
      const std::pair<float, float> both[] = {{c, wc}, {s, ws}};
      for (const auto& gw : both) {
        const float g = gw.first, w = gw.second;
        if (float_bits(g) == float_bits(w)) continue;
        require(g == std::nextafterf(w, 2.0f) || g == std::nextafterf(w, -2.0f) || g == w,
                "a rotary value is within one fp32 step of the host's");
        ++off_by_one;
      }
    }
  require(off_by_one <= 8, "rotary values off by one step are rare");
  require(got[0] == 1.0f && got[1] == 0.0f, "position zero is the identity");
  std::printf("  rotary table: %ld of %d values one fp32 step from the host library\n", off_by_one, (rows - 1) * 128);
}

void test_qkv_finish() {
  Rng rng(0xE462);
  const int local_heads = 4, kv_heads = 2, heads = local_heads + 2 * kv_heads;
  const int block_tokens = 16, blocks_per_request = 4, requests = 2, blocks = 8;
  const std::vector<int32_t> req_ids = {0, 1, 0, 1, 0, 1, 0};
  const std::vector<int64_t> pos = {0, 5, 17, -1, 63, 16, 31};
  const int rows = static_cast<int>(pos.size());
  const int64_t qkv_stride = static_cast<int64_t>(heads) * 128 + 4, q_stride = static_cast<int64_t>(local_heads) * 128 + 8;
  // The requests' blocks interleaved through the pool.
  const std::vector<int32_t> tables = {6, 1, 4, 3, 0, 7, 2, 5};
  std::vector<float> qkv(static_cast<size_t>(rows) * qkv_stride);
  for (int r = 0; r < rows; ++r)
    for (int64_t c = 0; c < qkv_stride; ++c)
      qkv[static_cast<size_t>(r) * qkv_stride + c] = static_cast<float>(rng.unit() + rng.unit()) * row_scale(r) * 3.0f;
  const std::vector<float> qn = random_floats(rng, 128, 2.0f), kn = random_floats(rng, 128, 2.0f);
  float inv_freq[64];
  dgpp::ergo_rope_inv_freq(1e6, inv_freq);
  Dev<int64_t> dpos(pos);
  Dev<int32_t> dreq(req_ids), dtab(tables);
  Dev<float> dfreq(std::vector<float>(inv_freq, inv_freq + 64));
  Dev<float> drope(static_cast<size_t>(rows) * 128);
  dgpp::ergo_rope_table(dpos.p, dfreq.p, drope.p, rows, 0);
  const std::vector<float> rope = drope.get();
  Dev<float> dqkv(qkv), dqn(qn), dkn(kn);
  const size_t kv_width = static_cast<size_t>(kv_heads) * 128, cache_elems = static_cast<size_t>(blocks) * block_tokens * kv_width;
  const uint16_t sentinel = 0x7FC1;
  for (const bool rotary : {true, false}) {
    // The statement: the rounded dot, the head's sum of squares (a lane's
    // four elements in order, the lanes in the shuffle tree), the norm with
    // one rounding, the rotation with one rounding.
    std::vector<float> x;
    std::vector<float> v(static_cast<size_t>(rows) * heads * 128);
    for (int r = 0; r < rows; ++r)
      for (int hd = 0; hd < heads; ++hd) {
        float lane[32], n[32];
        for (int l = 0; l < 32; ++l) {
          float ss = 0.0f;
          for (int i = 0; i < 4; ++i) {
            const size_t e = (static_cast<size_t>(r) * heads + hd) * 128 + 4 * l + i;
            v[e] = bf16_bits_to_float(float_to_bf16_bits(qkv[static_cast<size_t>(r) * qkv_stride + hd * 128 + 4 * l + i]));
            ss = ss + v[e] * v[e];
          }
          lane[l] = ss;
        }
        for (int o = 16; o > 0; o >>= 1) {
          for (int l = 0; l < 32; ++l) n[l] = lane[l] + lane[l ^ o];
          std::copy(n, n + 32, lane);
        }
        x.push_back(mean_plus_eps(lane[0], 128, kEps));
      }
    const std::vector<float> rs = device_rsqrt(x);
    std::vector<uint16_t> want_q(static_cast<size_t>(rows) * q_stride, sentinel);
    std::vector<uint16_t> want_k(cache_elems, sentinel), want_v(cache_elems, sentinel);
    for (int r = 0; r < rows; ++r) {
      const int64_t p = pos[static_cast<size_t>(r)];
      if (p < 0) continue;
      const int32_t block = tables[static_cast<size_t>(req_ids[static_cast<size_t>(r)]) * blocks_per_request + p / block_tokens];
      const size_t slot = static_cast<size_t>(block) * block_tokens + static_cast<size_t>(p % block_tokens);
      for (int hd = 0; hd < heads; ++hd) {
        const bool is_q = hd < local_heads, is_k = !is_q && hd < local_heads + kv_heads;
        float e[128];
        for (int i = 0; i < 128; ++i) e[i] = v[(static_cast<size_t>(r) * heads + hd) * 128 + i];
        if (is_q || is_k) {
          const float rr = rs[static_cast<size_t>(r) * heads + hd];
          const std::vector<float>& w = is_q ? qn : kn;
          for (int i = 0; i < 128; ++i) e[i] = bf16_bits_to_float(float_to_bf16_bits(e[i] * rr * w[static_cast<size_t>(i)]));
          if (rotary)
            for (int i = 0; i < 64; ++i) {
              const float c = rope[static_cast<size_t>(r) * 128 + 2 * i], s = rope[static_cast<size_t>(r) * 128 + 2 * i + 1];
              const float a = e[2 * i], b = e[2 * i + 1];
              const float ac = a * c, nbs = (-b) * s, bc = b * c, as = a * s;
              e[2 * i] = ac + nbs;
              e[2 * i + 1] = bc + as;
            }
        }
        uint16_t* dst = is_q ? want_q.data() + static_cast<size_t>(r) * q_stride + static_cast<size_t>(hd) * 128
                             : (is_k ? want_k.data() : want_v.data()) + slot * kv_width +
                                   static_cast<size_t>(is_k ? hd - local_heads : hd - local_heads - kv_heads) * 128;
        for (int i = 0; i < 128; ++i) dst[i] = float_to_bf16_bits(e[i]);
      }
    }
    Dev<uint16_t> dq(std::vector<uint16_t>(want_q.size(), sentinel));
    Dev<uint16_t> dk(std::vector<uint16_t>(cache_elems, sentinel)), dv(std::vector<uint16_t>(cache_elems, sentinel));
    dgpp::ErgoQkvFinish a;
    a.qkv = dqkv.p;
    a.qkv_stride = qkv_stride;
    a.q_norm = dqn.p;
    a.k_norm = dkn.p;
    a.rope = rotary ? drope.p : nullptr;
    a.eps = kEps;
    a.req_ids = dreq.p;
    a.pos = dpos.p;
    a.rows = rows;
    a.local_heads = local_heads;
    a.kv_heads = kv_heads;
    a.block_tables = dtab.p;
    a.blocks_per_request = blocks_per_request;
    a.block_tokens = block_tokens;
    a.q_out = dq.p;
    a.q_stride = q_stride;
    a.k_cache = dk.p;
    a.v_cache = dv.p;
    dgpp::ergo_qkv_finish(a, 0);
    const std::string kind = rotary ? " (rotary)" : " (no positions)";
    require_same(dq.get(), want_q, "qkv finish: the query rows" + kind);
    require_same(dk.get(), want_k, "qkv finish: the key cache" + kind);
    require_same(dv.get(), want_v, "qkv finish: the value cache" + kind);

    // The fp8 row form: each head row's codes are the host codec of the row
    // the bf16 cache holds, under the scale absmax / 448. A slot no row
    // wrote keeps its bytes.
    const size_t cache_rows = static_cast<size_t>(blocks) * block_tokens * kv_heads;
    const uint8_t code_sentinel = 0xA5;
    const float scale_sentinel = -7.5f;
    std::vector<uint8_t> want_kc(cache_elems, code_sentinel), want_vc(cache_elems, code_sentinel);
    std::vector<float> want_ks(cache_rows, scale_sentinel), want_vs(cache_rows, scale_sentinel);
    for (size_t row = 0; row < cache_rows; ++row)
      for (const bool key : {true, false}) {
        const uint16_t* src = (key ? want_k.data() : want_v.data()) + row * 128;
        if (src[0] == sentinel && src[127] == sentinel) continue;
        float absmax = 0.0f;
        for (int i = 0; i < 128; ++i) absmax = std::max(absmax, std::fabs(bf16_bits_to_float(src[i])));
        const dgpp::LatentFp8Scale sc = dgpp::latent_fp8_row_scale(absmax);
        (key ? want_ks : want_vs)[row] = sc.scale;
        for (int i = 0; i < 128; ++i)
          (key ? want_kc : want_vc)[row * 128 + static_cast<size_t>(i)] =
              dgpp::latent_fp8_encode(bf16_bits_to_float(src[i]), sc.inv);
      }
    Dev<uint8_t> dkc(std::vector<uint8_t>(cache_elems, code_sentinel)), dvc(std::vector<uint8_t>(cache_elems, code_sentinel));
    Dev<float> dks(std::vector<float>(cache_rows, scale_sentinel)), dvs(std::vector<float>(cache_rows, scale_sentinel));
    Dev<uint16_t> dq8(std::vector<uint16_t>(want_q.size(), sentinel));
    a.q_out = dq8.p;
    a.k_cache = reinterpret_cast<uint16_t*>(dkc.p);
    a.v_cache = reinterpret_cast<uint16_t*>(dvc.p);
    a.k_scale = dks.p;
    a.v_scale = dvs.p;
    dgpp::ergo_qkv_finish(a, 0);
    require_same(dq8.get(), want_q, "qkv finish, fp8 cache: the query rows" + kind);
    require_same(dkc.get(), want_kc, "qkv finish, fp8 cache: the key codes" + kind);
    require_same(dvc.get(), want_vc, "qkv finish, fp8 cache: the value codes" + kind);
    require_same(dks.get(), want_ks, "qkv finish, fp8 cache: the key scales" + kind);
    require_same(dvs.get(), want_vs, "qkv finish, fp8 cache: the value scales" + kind);
  }
  (void)requests;
}

// The direct fp8 read takes a code as its own value: every e4m3 value is a
// bf16 value, and the bit form is the codec's decode.
void test_fp8_code_values() {
  for (int code = 0; code < 256; ++code) {
    const float want = dgpp::fp8_e4m3_bits_to_float(static_cast<uint8_t>(code));
    const uint16_t bits = dgpp::latent_fp8_code_bf16(static_cast<uint8_t>(code));
    const float got = bf16_bits_to_float(bits);
    const bool ok = std::isnan(want) ? std::isnan(got)
                                     : bits == float_to_bf16_bits(want) && got == want &&
                                           std::signbit(got) == std::signbit(want);
    if (!ok) throw std::runtime_error("fp8 code " + std::to_string(code) + ": its bf16 form is not the code's value");
  }
}

void test_relu2() {
  std::vector<uint16_t> in(65536), want(65536);
  for (int i = 0; i < 65536; ++i) {
    in[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
    const float x = bf16_bits_to_float(static_cast<uint16_t>(i));
    const float u = x < 0.0f ? 0.0f : x;  // the reference's ReLU: a NaN stays a NaN
    want[static_cast<size_t>(i)] = float_to_bf16_bits(u * u);
  }
  Dev<uint16_t> din(in), dout(in.size());
  dgpp::ergo_relu2_bf16(din.p, dout.p, 65536, 0);
  // A NaN in is a NaN out (the device and the host name it with different
  // payloads); every other value agrees to the bit.
  const std::vector<uint16_t> got = dout.get();
  long nans = 0;
  for (int i = 0; i < 65536; ++i) {
    const float g = bf16_bits_to_float(got[static_cast<size_t>(i)]), w = bf16_bits_to_float(want[static_cast<size_t>(i)]);
    if (std::isnan(w)) {
      if (!std::isnan(g)) throw std::runtime_error("relu squared: the NaN " + std::to_string(i) + " did not stay a NaN");
      ++nans;
    } else if (got[static_cast<size_t>(i)] != want[static_cast<size_t>(i)]) {
      throw std::runtime_error("relu squared: bf16 value " + std::to_string(i) + " differs");
    }
  }
  require(nans == 2 * 127, "every NaN pattern was fed");
}

// A rank's columns of a row set, and the bf16 rows widened: the two kernels
// the draft's tap projection folds through in a world.
void test_place_cols() {
  const int rows = 5, cols = 384, width = 1536, col0 = 768;
  std::vector<float> x(static_cast<size_t>(rows) * cols);
  for (size_t i = 0; i < x.size(); ++i) x[i] = (static_cast<float>(i % 977) - 488.0f) * 0.0371f + static_cast<float>(i) * 1e-4f;
  std::vector<uint16_t> want(static_cast<size_t>(rows) * width, uint16_t{0});
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < cols; ++j)
      want[static_cast<size_t>(r) * width + col0 + j] = float_to_bf16_bits(x[static_cast<size_t>(r) * cols + j]);
  Dev<float> dx(x);
  Dev<uint16_t> dout(std::vector<uint16_t>(want.size(), uint16_t{0x7fc0}));
  dgpp::ergo_place_cols_bf16(dx.p, rows, cols, col0, dout.p, width, 0);
  require(dout.get() == want, "a rank's columns are the rounded sums and every other column is zero");
  Dev<float> dwide(want.size());
  dgpp::ergo_widen_f32(dout.p, dwide.p, static_cast<int64_t>(want.size()), 0);
  const std::vector<float> wide = dwide.get();
  bool same = true;
  for (size_t i = 0; i < want.size(); ++i) same = same && wide[i] == bf16_bits_to_float(want[i]);
  require(same, "the widened rows are the bf16 values");
}

void test_single_route_order() {
  constexpr int K = 8, H = 513;
  Dev<int64_t> position(1);
  Dev<int32_t> order(K + 1);
  Dev<uint16_t> routes((K + 1) * H);
  for (const int64_t pos : {7, -1, 13}) {
    position.put({pos});
    std::vector<uint16_t> expected(routes.n, 0x7fff);
    routes.put(expected);
    dgpp::ergo_prepare_single_routes(position.p, order.p, routes.p, K, H, nullptr);
    const auto slots = order.get();
    for (int j = 0; j <= K; ++j)
      require(slots[j] == (pos < 0 ? -1 : (j == 0 ? K : j - 1)), "shared-first singleton order");
    if (pos < 0) std::fill(expected.begin(), expected.end(), 0);
    require(routes.get() == expected, "closed routes must be zero before the TP fold");
  }
}

// The exchange first sums each output shard, then adds the partials in
// rank order. Test its rounding separately from the whole-row combine.
void test_combine(bool exchange) {
  Rng rng(0xE463);
  struct Case {
    int hidden, top_k, experts, rows;
  };
  for (const Case& c : {Case{8192, 8, 24, 5}, Case{2048, 4, 16, 9}, Case{2048, 16, 40, 3}}) {
    const int H = c.hidden, K = c.top_k, E = c.experts, R = c.rows;
    std::vector<uint16_t> y(static_cast<size_t>(R) * (K + 1) * H);
    for (int s = 0; s < R * (K + 1); ++s)
      for (int e = 0; e < H; ++e)
        y[static_cast<size_t>(s) * H + e] = float_to_bf16_bits(static_cast<float>(rng.unit() + rng.unit()) * row_scale(s));
    std::vector<int32_t> ids(static_cast<size_t>(R) * K);
    for (int r = 0; r < R; ++r) {
      std::vector<int32_t> pick;
      while (static_cast<int>(pick.size()) < K) {
        const int32_t e = static_cast<int32_t>(rng.next() % static_cast<uint64_t>(E));
        if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
      }
      std::sort(pick.begin(), pick.end());
      std::copy(pick.begin(), pick.end(), ids.begin() + static_cast<size_t>(r) * K);
    }
    std::vector<float> weights(static_cast<size_t>(R) * K);
    for (auto& w : weights) w = static_cast<float>(0.05 + 0.6 * std::fabs(rng.unit()));
    const std::vector<float> scale = random_floats(rng, static_cast<size_t>(E) * H, 1.2f);
    const std::vector<float> shared = random_floats(rng, static_cast<size_t>(H), 1.2f);
    std::vector<float> x(static_cast<size_t>(R) * (K + 1));
    for (int s = 0; s < R * (K + 1); ++s) {
      const uint16_t* row = y.data() + static_cast<size_t>(s) * H;
      const int cols = exchange ? H / 4 : H;
      float sum = 0.f;
      for (int c = 0; c < H; c += cols)
        sum += row_squares(cols, [&](int e) { return bf16_bits_to_float(row[c + e]); });
      x[static_cast<size_t>(s)] = mean_plus_eps(sum, H, kEps);
    }
    const std::vector<float> rs = device_rsqrt(x);
    std::vector<uint16_t> want(static_cast<size_t>(R) * H);
    for (int r = 0; r < R; ++r)
      for (int e = 0; e < H; ++e) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
          const size_t s = static_cast<size_t>(r) * (K + 1) + j;
          const float yv = bf16_bits_to_float(y[s * H + e]);
          const float sc = scale[static_cast<size_t>(ids[static_cast<size_t>(r) * K + j]) * H + e];
          const float z = bf16_bits_to_float(float_to_bf16_bits(yv * rs[s] * sc));
          const float w = bf16_bits_to_float(float_to_bf16_bits(weights[static_cast<size_t>(r) * K + j]));
          const float zw = z * w;
          acc = acc + zw;
        }
        const float routed = bf16_bits_to_float(float_to_bf16_bits(acc));
        const size_t s = static_cast<size_t>(r) * (K + 1) + K;
        const float zs = bf16_bits_to_float(float_to_bf16_bits(bf16_bits_to_float(y[s * H + e]) * rs[s] * shared[static_cast<size_t>(e)]));
        want[static_cast<size_t>(r) * H + e] = float_to_bf16_bits(routed + zs);
      }
    Dev<uint16_t> dy(y), dout(want.size());
    Dev<int32_t> dids(ids);
    Dev<float> dw(weights), dscale(scale), dshared(shared), drnorm(static_cast<size_t>(R) * (K + 1));
    if (exchange) {
      const int cols = H / 4, pitch = R + 1;
      std::vector<int64_t> positions(R, 0);
      positions[1] = -1;
      Dev<int64_t> pos(positions);
      Dev<uint16_t> shards(y.size()), squares(4 * R * dgpp::ergo_square_unit_elems(K));
      std::vector<int32_t> units(4 * pitch, -1);
      for (int rank = 0; rank < 4; ++rank) {
        for (int r = 0; r < R; ++r) units[rank * pitch + r] = r * 4 + rank;
        auto* shard = shards.p + rank * R * (K + 1) * cols;
        DGPP_CUDA_OK(cudaMemcpy2D(shard, cols * 2, dy.p + rank * cols, H * 2, cols * 2, R * (K + 1),
                                  cudaMemcpyDeviceToDevice));
        dgpp::ergo_route_squares(shard, R, cols, K, squares.p, rank, 0, pos.p);
      }
      std::fill_n(want.begin() + H, H, 0);
      Dev<int32_t> map(units);
      for (bool mapped : {false, true}) {
        DGPP_CUDA_OK(cudaMemset(dout.p, 0xff, dout.n * 2));
        for (int rank = 0; rank < 4; ++rank)
          dgpp::ergo_moe_combine_cols(shards.p + rank * R * (K + 1) * cols, squares.p, 4, dids.p, dw.p, dscale.p,
                                      dshared.p, dout.p, mapped ? map.p : nullptr, pitch, rank, R, H, rank * cols,
                                      cols, cols, K, kEps, 0, pos.p);
        const auto got = dout.get();
        std::vector<uint16_t> ordered(want.size());
        for (int r = 0; r < R; ++r)
          for (int rank = 0; rank < 4; ++rank) {
            const int unit = mapped ? units[rank * pitch + r] : rank * R + r;
            std::copy_n(got.begin() + unit * cols, cols, ordered.begin() + r * H + rank * cols);
          }
        require_same(ordered, want, "gathered combine at hidden " + std::to_string(H));
      }
      continue;
    }
    dgpp::ergo_moe_combine(dy.p, dids.p, dw.p, dscale.p, dshared.p, dout.p, drnorm.p, R, H, K, kEps, 0);
    require_same(dout.get(), want, "combine at hidden " + std::to_string(H) + ", top " + std::to_string(K));
  }
}

void test_embedding() {
  Rng rng(0xE464);
  const int vocab = 96, hidden = 1000, world = 4;
  std::vector<float> table(static_cast<size_t>(vocab) * hidden);
  for (auto& x : table) x = static_cast<float>(rng.unit()) * std::ldexp(1.0f, static_cast<int>(rng.next() % 24) - 12);
  const std::vector<int64_t> tokens = {0, 95, 23, 24, 47, 48, 71, 72, 5, 5, 90};
  const int rows = static_cast<int>(tokens.size());
  Dev<float> dtable(table);
  Dev<int64_t> dtok(tokens);
  std::vector<float> want(static_cast<size_t>(rows) * hidden);
  for (int r = 0; r < rows; ++r)
    std::copy(table.begin() + tokens[static_cast<size_t>(r)] * hidden, table.begin() + (tokens[static_cast<size_t>(r)] + 1) * hidden,
              want.begin() + static_cast<size_t>(r) * hidden);
  {
    Dev<float> dh(want.size());
    dgpp::ergo_embed_gather(dtable.p, dtok.p, 0, dh.p, rows, hidden, 0);
    require_same(dh.get(), want, "the whole table's gather");
  }
  // The sharded form: every rank's terms, their element sums (one rank holds
  // a row, the others zeros), the merge.
  const int per = vocab / world;
  std::vector<float> sum(static_cast<size_t>(rows) * 3 * hidden, 0.0f);
  for (int rank = 0; rank < world; ++rank) {
    const int begin = rank * per;
    Dev<float> slice(std::vector<float>(table.begin() + static_cast<size_t>(begin) * hidden,
                                        table.begin() + static_cast<size_t>(begin + per) * hidden));
    Dev<uint16_t> dterms(sum.size());
    dgpp::ergo_embed_gather_terms(slice.p, dtok.p, begin, per, dterms.p, rows, hidden, 0);
    const std::vector<uint16_t> terms = dterms.get();
    for (int r = 0; r < rows; ++r) {
      const int64_t tok = tokens[static_cast<size_t>(r)];
      const bool mine = tok >= begin && tok < begin + per;
      for (int c = 0; c < hidden; ++c) {
        const size_t at = static_cast<size_t>(r) * 3 * hidden + c;
        uint16_t a = 0, b = 0, d = 0;
        if (mine) {
          const float x = table[static_cast<size_t>(tok) * hidden + c];
          a = float_to_bf16_bits(x);
          const float r1 = x - bf16_bits_to_float(a);
          b = float_to_bf16_bits(r1);
          d = float_to_bf16_bits(r1 - bf16_bits_to_float(b));
        }
        if (terms[at] != a || terms[at + hidden] != b || terms[at + 2 * hidden] != d)
          throw std::runtime_error("the sharded gather's terms at rank " + std::to_string(rank) + " row " + std::to_string(r));
      }
    }
    for (size_t i = 0; i < sum.size(); ++i) sum[i] += bf16_bits_to_float(terms[i]);
  }
  std::vector<uint16_t> folded(sum.size());
  for (size_t i = 0; i < sum.size(); ++i) {
    folded[i] = float_to_bf16_bits(sum[i]);
    if (bf16_bits_to_float(folded[i]) != sum[i]) throw std::runtime_error("a folded term is not a bf16 value");
  }
  Dev<uint16_t> dfolded(folded);
  Dev<float> dh(want.size());
  dgpp::ergo_embed_merge(dfolded.p, dh.p, rows, hidden, 0);
  require_same(dh.get(), want, "the sharded embedding after the fold");
}

void test_window() {
  Rng rng(0xE465);
  const int layers = 3, width = 256, requests = 2, ring = 24, rows = 10;
  const size_t plane = static_cast<size_t>(requests) * ring * width;
  const std::vector<uint16_t> k = random_bf16(rng, layers * plane, 1.0f), v = random_bf16(rng, layers * plane, 1.0f);
  Dev<uint16_t> dk(k), dv(v);
  const size_t bytes = dgpp::ergo_window_blob_bytes(layers, width, rows);
  for (const int64_t pos : {int64_t{37}, int64_t{4}, int64_t{10}}) {
    Dev<uint8_t> blob(bytes);
    dgpp::ergo_window_snapshot(dk.p, dv.p, plane, layers, width, /*req=*/1, ring, pos, rows, blob.p, 0);
    const std::vector<uint8_t> got = blob.get();
    std::vector<uint8_t> want(bytes, 0);
    std::memcpy(want.data(), &pos, 8);
    uint16_t* body = reinterpret_cast<uint16_t*>(want.data() + dgpp::kErgoWindowBlobHead);
    for (int l = 0; l < layers; ++l)
      for (int i = 0; i < rows; ++i) {
        const int64_t p = pos - rows + i;
        if (p < 0) continue;
        const size_t at = static_cast<size_t>(l) * plane + (static_cast<size_t>(1) * ring + static_cast<size_t>(p % ring)) * width;
        std::copy(k.begin() + at, k.begin() + at + width, body + (static_cast<size_t>(l) * 2 * rows + i) * width);
        std::copy(v.begin() + at, v.begin() + at + width, body + (static_cast<size_t>(l) * 2 * rows + rows + i) * width);
      }
    require_same(got, want, "the window snapshot at position " + std::to_string(pos));
    // The restore into another request's ring: the window's rows, nothing else.
    const uint16_t sentinel = 0x7FC2;
    Dev<uint16_t> rk(std::vector<uint16_t>(layers * plane, sentinel)), rv(std::vector<uint16_t>(layers * plane, sentinel));
    dgpp::ergo_window_restore(blob.p, rk.p, rv.p, plane, layers, width, /*req=*/0, ring, rows, 0);
    std::vector<uint16_t> want_k(layers * plane, sentinel), want_v(layers * plane, sentinel);
    for (int l = 0; l < layers; ++l)
      for (int i = 0; i < rows; ++i) {
        const int64_t p = pos - rows + i;
        if (p < 0) continue;
        const size_t src = static_cast<size_t>(l) * plane + (static_cast<size_t>(ring) + static_cast<size_t>(p % ring)) * width;
        const size_t dst = static_cast<size_t>(l) * plane + static_cast<size_t>(p % ring) * width;
        std::copy(k.begin() + src, k.begin() + src + width, want_k.begin() + dst);
        std::copy(v.begin() + src, v.begin() + src + width, want_v.begin() + dst);
      }
    require_same(rk.get(), want_k, "the restored key rows at position " + std::to_string(pos));
    require_same(rv.get(), want_v, "the restored value rows at position " + std::to_string(pos));
  }
}

// ---- the EXL3 row-form MoE kernels ------------------------------------

struct DevMatrix {
  dgpp::Exl3HostMatrix host;
  std::vector<double> inner;
  Dev<uint8_t> tiles;
  Dev<uint16_t> suh, svh;
  DevMatrix(Rng& rng, int n, int k, int bits)
      : host(dgpp::exl3_random_matrix(rng, n, k, bits, 0.03f, 1.0f)), inner(dgpp::exl3_inner_weights(host)),
        tiles(host.tiles), suh(host.suh), svh(host.svh) {}
  dgpp::Exl3Matrix view() const {
    dgpp::Exl3Matrix m = host.view();
    m.tiles = tiles.p;
    m.suh = suh.p;
    m.svh = svh.p;
    return m;
  }
};

void test_activation_exchange_tp4() {
  constexpr int E = 32, K = 8, H = 8192, In = 512;
  Rng rng(0xE46D);
  DevMatrix routed(rng, 1024, In, 3), shared(rng, 2048, In, 5);
  std::vector<uint16_t> scales((E + 1) * H);
  for (auto& x : scales) x = dgpp::float_to_fp16_bits(static_cast<float>(rng.unit()));
  Dev<uint16_t> suh(scales);
  std::vector<dgpp::MoeExpertView> views((E + 1) * 3);
  for (int e = 0; e <= E; ++e) {
    views[3 * e + 1] = dgpp::MoeExpertView::of((e == E ? shared : routed).view());
    auto& v = views[3 * e + 2];
    v.exl3_suh = suh.p + e * H;
    v.exl3_cols = e == E ? H : H / 2;
  }
  Dev<dgpp::MoeExpertView> dviews(views);
  for (int tokens : {1, 3, 10, 16, 17, 25, 32, 33, 64}) {
    const int slots = tokens * (K + 1);
    std::vector<int32_t> ids(tokens * K);
    std::vector<int64_t> positions(tokens);
    for (int t = 0; t < tokens; ++t) {
      positions[t] = t % 5 == 1 ? -1 : t;
      for (int j = 0; j < K; ++j) ids[t * K + j] = (t * 3 + j) % E;
    }
    Dev<int32_t> dids(ids), order(slots), runs(slots + dgpp::moe_run_groups_max(slots));
    Dev<int64_t> pos(positions);
    dgpp::launch_moe_slot_order(dids.p, order.p, slots, K, E, 0, true, runs.p, pos.p);
    std::vector<uint16_t> inputs(slots * In);
    for (auto& x : inputs) x = dgpp::float_to_fp16_bits(static_cast<float>(rng.unit()));
    Dev<uint16_t> xh(inputs), act(slots * 2048);
    const std::vector<uint16_t> init(4 * tokens * dgpp::kErgoActWidth, 0x5A5A);
    Dev<uint16_t> packed(init), direct(init);
    auto up = [&](uint16_t* dst, bool pack) {
      dgpp::launch_exl3_moe_slot_up_relu2(xh.p, In, dids.p, order.p, tokens == 1 ? nullptr : runs.p, dviews.p,
                                         2048, In, 0, 5, dst, 2048, slots, K, 3 * E, 2048, 0, tokens == 1 ? 4 : 8,
                                         pack);
    };
    constexpr int rank = 2;
    up(act.p, false);
    dgpp::ergo_act_pack(act.p, 2048, order.p, slots, K, 1024, 2048, 1024, 8192, dgpp::kErgoActWidth,
                        packed.p, nullptr, tokens, tokens, rank, 0);
    up(direct.p + rank * tokens * dgpp::kErgoActWidth, true);
    require_same(direct.get(), packed.get(), "TP4 up projection and pack at " + std::to_string(tokens) + " rows");

    Dev<uint16_t> wire(random_bf16(rng, 4 * tokens * dgpp::kErgoActWidth, 1.0f));
    dgpp::MoeGatheredRows g;
    g.base = wire.p;
    g.tokens = tokens;
    g.unit_elems = dgpp::kErgoActWidth;
    g.routed_piece = g.routed_stride = 1024;
    g.shared_piece = 2048;
    g.shared_off = 8192;
    g.routed_heavy_from = g.shared_heavy_from = 4;
    // Also check the untouched tails of routed slots and all padding.
    const std::vector<uint16_t> sentinel(slots * H, 0x5A5A);
    Dev<uint16_t> ref(sentinel), got(sentinel);
    dgpp::launch_exl3_moe_rotate_slots(nullptr, 0, dids.p, order.p, dviews.p, slots, K, H, E * 3, H, 2,
                                      ref.p, nullptr, H, 0, g);
    dgpp::ergo_rotate_down_tp4(wire.p, dids.p, order.p, dviews.p, E * 3, tokens, got.p, 0);
    require_same(got.get(), ref.get(), "TP4 down rotation at " + std::to_string(tokens) + " rows");
  }
}

struct MoeCase {
  int up_bits, down_bits, shared_bits;
};

void test_moe_rows() {
  Rng rng(0xE466);
  const int H = 1024, I = 256, I_s = 512, E = 6, K = 3, inter_max = std::max(I, I_s);
  const int max_tokens = 200, max_slots = 64 * (K + 1);  // the slot launches take up to 64 token rows
  for (const MoeCase& mc : {MoeCase{2, 3, 6}, MoeCase{3, 4, 6}, MoeCase{4, 4, 5}, MoeCase{5, 6, 5}, MoeCase{6, 2, 6},
                            MoeCase{0, 0, 5}, MoeCase{0, 3, 6}, MoeCase{3, 0, 5}}) {
    require(dgpp::exl3_moe_rows_widths_ok(mc.up_bits, mc.shared_bits) && dgpp::exl3_moe_rows_widths_ok(mc.down_bits, mc.shared_bits),
            "the case's widths are compiled");
    std::vector<DevMatrix> up, down;
    up.reserve(E + 1);
    down.reserve(E + 1);
    for (int e = 0; e < E; ++e) {
      up.emplace_back(rng, I, H, mc.up_bits ? mc.up_bits : 2 + e % 3);
      down.emplace_back(rng, H, I, mc.down_bits ? mc.down_bits : 4 - e % 3);
    }
    up.emplace_back(rng, I_s, H, mc.shared_bits);    // the shared expert
    down.emplace_back(rng, H, I_s, mc.shared_bits);
    std::vector<dgpp::MoeExpertView> views(static_cast<size_t>(E + 1) * 3);
    for (int e = 0; e <= E; ++e) {
      views[static_cast<size_t>(e) * 3 + 1] = dgpp::MoeExpertView::of(up[static_cast<size_t>(e)].view());
      views[static_cast<size_t>(e) * 3 + 2] = dgpp::MoeExpertView::of(down[static_cast<size_t>(e)].view());
    }
    Dev<dgpp::MoeExpertView> dviews(views);
    Dev<int32_t> dorder(static_cast<size_t>(max_slots));
    Dev<int32_t> druns(static_cast<size_t>(max_slots) + static_cast<size_t>(dgpp::moe_run_groups_max(max_slots)));
    Dev<uint16_t> dxh_up(static_cast<size_t>(max_slots) * H), dact(static_cast<size_t>(max_slots) * inter_max);
    Dev<uint16_t> dxh_down(static_cast<size_t>(max_slots) * inter_max), droutes(static_cast<size_t>(max_slots) * H);
    // The token rows and their routes: distinct ascending experts a row.
    const std::vector<uint16_t> x = random_bf16(rng, static_cast<size_t>(max_tokens) * H, 1.0f);
    std::vector<int32_t> ids(static_cast<size_t>(max_tokens) * K);
    for (int t = 0; t < max_tokens; ++t) {
      std::vector<int32_t> pick;
      while (static_cast<int>(pick.size()) < K) {
        const int32_t e = static_cast<int32_t>(rng.next() % static_cast<uint64_t>(E));
        if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
      }
      std::sort(pick.begin(), pick.end());
      std::copy(pick.begin(), pick.end(), ids.begin() + static_cast<size_t>(t) * K);
    }
    Dev<uint16_t> dx(x);
    Dev<int32_t> dids(ids);
    // One run of the layer's sequence over tokens [t0, t0 + n).
    const auto run = [&](int t0, int n, std::vector<int32_t>* order_out, std::vector<uint16_t>* act_out,
                         int up_cap = 8, int down_cap = 8, bool shared_early = false) {
      const int slots = n * (K + 1);
      const int32_t* gids = dids.p + static_cast<size_t>(t0) * K;
      const uint16_t* gx = dx.p + static_cast<size_t>(t0) * H;
      const int32_t* order = nullptr;
      const int32_t* runs = nullptr;
      if (n > 1) {
        dgpp::launch_moe_slot_order(gids, dorder.p, slots, K, E, 0, shared_early, druns.p);
        order = dorder.p;
        runs = druns.p;
      }
      dgpp::launch_exl3_moe_rotate_slots(gx, static_cast<size_t>(H), gids, order, dviews.p, slots, K, H, E * 3, I_s, 1,
                                         dxh_up.p, nullptr, static_cast<size_t>(H), 0);
      dgpp::launch_exl3_moe_slot_up_relu2(dxh_up.p, static_cast<size_t>(H), gids, order, runs, dviews.p, inter_max, H,
                                          mc.up_bits, mc.shared_bits, dact.p, inter_max, slots, K, E * 3, I_s, 0, up_cap);
      dgpp::launch_exl3_moe_rotate_slots(dact.p, static_cast<size_t>(inter_max), gids, order, dviews.p, slots, K,
                                         inter_max, E * 3, I_s, 2, dxh_down.p, nullptr, static_cast<size_t>(inter_max), 0);
      dgpp::launch_exl3_moe_slot_down_rows(dxh_down.p, static_cast<size_t>(inter_max), gids, order, runs, dviews.p, H,
                                           mc.down_bits, mc.shared_bits, droutes.p, H, slots, K, E * 3, I_s, 0, down_cap);
      std::vector<uint16_t> routes = droutes.get();
      routes.resize(static_cast<size_t>(slots) * H);
      if (order_out) {
        order_out->resize(static_cast<size_t>(slots));
        if (n > 1) {
          const std::vector<int32_t> o = dorder.get();
          std::copy(o.begin(), o.begin() + slots, order_out->begin());
        } else {
          for (int s = 0; s < slots; ++s) (*order_out)[static_cast<size_t>(s)] = s;
        }
      }
      if (act_out) {
        *act_out = dact.get();
        act_out->resize(static_cast<size_t>(slots) * inter_max);
      }
      return routes;
    };
    double worst_up = 0, worst_down = 0;
    std::vector<uint16_t> batch;  // the 64-row launch's routes
    for (const int n : {64, 1, 2, 5}) {
      std::vector<int32_t> order;
      std::vector<uint16_t> act;
      const std::vector<uint16_t> routes = run(0, n, &order, &act);
      // The same fragments and bf16 rounding at every cp.async ring depth.
      for (const int cap : {3, 4}) {
        std::vector<uint16_t> other_act;
        const auto other = run(0, n, nullptr, &other_act, cap, 7 - cap);
        require_same(other_act, act, "EXL3 up projection at another stage cap");
        require_same(other, routes, "EXL3 down projection at another stage cap");
      }
      if (n == 64) batch = routes;
      const int slots = n * (K + 1);
      std::vector<char> seen(static_cast<size_t>(slots), 0);
      std::vector<double> u, y;
      std::vector<uint16_t> act_row(static_cast<size_t>(inter_max));
      for (int p = 0; p < slots; ++p) {
        const int s = order[static_cast<size_t>(p)];
        require(s >= 0 && s < slots && !seen[static_cast<size_t>(s)], "the order is a permutation of the slots");
        seen[static_cast<size_t>(s)] = 1;
        // The oracle is exact over 2.6e5 products a row: judge every slot of
        // the small launches and a spread of the 64-row launch's.
        if (n == 64 && p % 9 != 0) continue;
        const int t = s / (K + 1), j = s % (K + 1);
        const int e = j == K ? E : ids[static_cast<size_t>(t) * K + j];
        const int width = j == K ? I_s : I;
        // The up stage: the activation row at the slot's POSITION.
        dgpp::exl3_oracle_row(up[static_cast<size_t>(e)].host, up[static_cast<size_t>(e)].inner, x.data() + static_cast<size_t>(t) * H, u);
        std::vector<double> want_act(static_cast<size_t>(width));
        for (int c = 0; c < width; ++c) want_act[static_cast<size_t>(c)] = std::max(u[static_cast<size_t>(c)], 0.0) * std::max(u[static_cast<size_t>(c)], 0.0);
        const uint16_t* got_act = act.data() + static_cast<size_t>(p) * inter_max;
        const CompareReport ra = compare_bf16_vs_oracle(got_act, want_act, 6.0, 1e-3);
        if (ra.mismatches != 0 || ra.nan_pattern_errors != 0)
          throw std::runtime_error("the up stage at " + std::to_string(n) + " rows, slot " + std::to_string(s) + ": " +
                                   std::to_string(ra.mismatches) + " mismatches, l2 " + std::to_string(ra.l2_rel));
        worst_up = std::max(worst_up, ra.l2_rel);
        // The down stage on the device's activation row: the route's row at
        // its LOGICAL slot.
        std::copy(got_act, got_act + width, act_row.begin());
        dgpp::exl3_oracle_row(down[static_cast<size_t>(e)].host, down[static_cast<size_t>(e)].inner, act_row.data(), y);
        const CompareReport rd = compare_bf16_vs_oracle(routes.data() + static_cast<size_t>(s) * H, y, 2.0, 1e-3);
        if (rd.mismatches != 0 || rd.nan_pattern_errors != 0)
          throw std::runtime_error("the down stage at " + std::to_string(n) + " rows, slot " + std::to_string(s) + ": " +
                                   std::to_string(rd.mismatches) + " mismatches, l2 " + std::to_string(rd.l2_rel));
        worst_down = std::max(worst_down, rd.l2_rel);
      }
    }
    // A row's routes do not depend on the rows beside it: every token alone,
    // and windows of the batch, are the 64-row launch's rows.
    const std::pair<int, int> windows[] = {{0, 1}, {7, 1}, {63, 1}, {3, 2}, {20, 8}, {4, 16},
                                          {9, 17}, {0, 31}, {32, 32}, {7, 33}, {1, 63}};
    for (const auto& window : windows) {
      const int t0 = window.first, n = window.second;
      const std::vector<uint16_t> part = run(t0, n, nullptr, nullptr);
      if (n >= 16 && n <= 33)
        require_same(run(t0, n, nullptr, nullptr, 8, 8, true), part, "shared-first run across tile boundaries");
      if (std::memcmp(part.data(), batch.data() + static_cast<size_t>(t0) * (K + 1) * H, part.size() * 2) != 0)
        throw std::runtime_error("rows [" + std::to_string(t0) + ", +" + std::to_string(n) + ") are not the batch's rows at widths " +
                                 std::to_string(mc.up_bits) + "/" + std::to_string(mc.down_bits) + "/" + std::to_string(mc.shared_bits));
    }
    // The grouped form over all 200 token rows against the slot form in
    // groups of 64: every route's row and every shared row, bit for bit.
    {
      const int T = max_tokens, routed = T * K, total = routed + T;
      std::vector<uint16_t> slot_rows(static_cast<size_t>(T) * (K + 1) * H);
      for (int t0 = 0; t0 < T; t0 += 64) {
        const int n = std::min(64, T - t0);
        const std::vector<uint16_t> part = run(t0, n, nullptr, nullptr);
        std::copy(part.begin(), part.end(), slot_rows.begin() + static_cast<size_t>(t0) * (K + 1) * H);
      }
      Dev<int32_t> drows(static_cast<size_t>(total)), dslot_row(static_cast<size_t>(routed));
      Dev<dgpp::MoeSegment> dsegs(static_cast<size_t>(E) + 1);
      dgpp::launch_moe_segment(dids.p, T, K, E, drows.p, dslot_row.p, dsegs.p, 0);
      const std::vector<dgpp::MoeSegment> segs = dsegs.get();
      int longest = 1, covered = 0;
      for (int e = 0; e < E; ++e) {
        longest = std::max(longest, segs[static_cast<size_t>(e)].rows);
        covered += segs[static_cast<size_t>(e)].rows;
      }
      require(covered == routed && segs[static_cast<size_t>(E)].row0 == routed && segs[static_cast<size_t>(E)].rows == T,
              "the segments cover the routes and the shared segment follows them");
      require(longest > 64, "an expert's segment spans more than one 64-row group");
      const size_t Hs = static_cast<size_t>(H), Is = static_cast<size_t>(inter_max);
      Dev<uint16_t> dgather(static_cast<size_t>(total) * Hs), dgact(static_cast<size_t>(total) * Is);
      Dev<uint16_t> dgroutes(static_cast<size_t>(total) * Hs);
      const dgpp::MoeSegment* shared = dsegs.p + E;
      dgpp::launch_moe_gather_rows(dx.p, drows.p, dgather.p, total, H, 0);
      dgpp::launch_exl3_moe_rotate_segments(dgather.p, Hs, dsegs.p, E, longest, dviews.p, 1, H, dgather.p, nullptr, Hs, 0);
      dgpp::launch_exl3_moe_rotate_segments(dgather.p, Hs, shared, 1, T, dviews.p, 1, H, dgather.p, nullptr, Hs, 0);
      {
        // The rotation that reads the token rows through the row map gives
        // the gathered rows' rotation bit for bit.
        Dev<uint16_t> dmapped(static_cast<size_t>(total) * Hs);
        dgpp::launch_exl3_moe_rotate_segments(dx.p, Hs, dsegs.p, E, longest, dviews.p, 1, H, dmapped.p, nullptr, Hs, 0,
                                              drows.p);
        dgpp::launch_exl3_moe_rotate_segments(dx.p, Hs, shared, 1, T, dviews.p, 1, H, dmapped.p, nullptr, Hs, 0,
                                              drows.p);
        require(dmapped.get() == dgather.get(), "the mapped rotation equals the rotation of the gathered rows");
      }
      dgpp::launch_exl3_moe_grouped_bf16(dgather.p, Hs, dsegs.p, E, longest, dviews.p, 1, mc.up_bits, dgact.p, Is, I, H, 0);
      dgpp::launch_exl3_moe_grouped_bf16(dgather.p, Hs, shared, 1, T, dviews.p, 1, mc.shared_bits, dgact.p, Is, I_s, H, 0);
      dgpp::ergo_relu2_rows_bf16(dgact.p, Is, routed, I, 0);
      dgpp::ergo_relu2_rows_bf16(dgact.p + static_cast<size_t>(routed) * Is, Is, T, I_s, 0);
      dgpp::launch_exl3_moe_rotate_segments(dgact.p, Is, dsegs.p, E, longest, dviews.p, 2, I, dgact.p, nullptr, Is, 0);
      dgpp::launch_exl3_moe_rotate_segments(dgact.p, Is, shared, 1, T, dviews.p, 2, I_s, dgact.p, nullptr, Is, 0);
      dgpp::launch_exl3_moe_grouped_bf16(dgact.p, Is, dsegs.p, E, longest, dviews.p, 2, mc.down_bits, dgroutes.p, Hs, H, I, 0);
      dgpp::launch_exl3_moe_grouped_bf16(dgact.p, Is, shared, 1, T, dviews.p, 2, mc.shared_bits, dgroutes.p, Hs, H, I_s, 0);
      const std::vector<uint16_t> grouped = dgroutes.get();
      // Mapped stores and both tile sizes must produce the same rows.
      if (mc.down_bits == 0) {
        std::vector<int32_t> reverse(routed);
        for (int r = 0; r < routed; ++r) reverse[r] = routed - 1 - r;
        Dev<int32_t> dmap(reverse);
        for (int rows : {64, 128}) {
          Dev<uint16_t> mapped(static_cast<size_t>(routed) * Hs);
          dgpp::launch_exl3_moe_grouped_bf16(dgact.p, Is, dsegs.p, E, longest, dviews.p, 2, mc.down_bits, mapped.p,
                                            Hs, H, I, 0, dmap.p, rows);
          const auto result = mapped.get();
          for (int r = 0; r < routed; ++r)
            require(std::memcmp(grouped.data() + r * Hs, result.data() + reverse[r] * Hs, Hs * 2) == 0,
                    "mixed widths with mapped stores");
        }
      }
      const std::vector<int32_t> slot_row = dslot_row.get();
      for (int t = 0; t < T; ++t)
        for (int j = 0; j <= K; ++j) {
          const size_t g = j < K ? static_cast<size_t>(slot_row[static_cast<size_t>(t) * K + j]) : static_cast<size_t>(routed) + t;
          if (std::memcmp(grouped.data() + g * Hs, slot_rows.data() + (static_cast<size_t>(t) * (K + 1) + j) * Hs, Hs * 2) != 0)
            throw std::runtime_error("the grouped form's row of token " + std::to_string(t) + " route " + std::to_string(j) +
                                     " is not the slot form's at widths " + std::to_string(mc.up_bits) + "/" +
                                     std::to_string(mc.down_bits) + "/" + std::to_string(mc.shared_bits));
        }
      // The combine reads either layout: the same token rows out.
      std::vector<float> weights(static_cast<size_t>(T) * K);
      for (auto& wv : weights) wv = static_cast<float>(0.05 + 0.6 * std::fabs(rng.unit()));
      const std::vector<float> scale = random_floats(rng, static_cast<size_t>(E) * H, 1.2f);
      const std::vector<float> shared_scale = random_floats(rng, static_cast<size_t>(H), 1.2f);
      Dev<float> dw(weights), dscale(scale), dshared(shared_scale);
      Dev<uint16_t> dslot(slot_rows), out_slot(static_cast<size_t>(T) * Hs), out_grouped(static_cast<size_t>(T) * Hs);
      Dev<float> drnorm(static_cast<size_t>(T) * (K + 1));
      dgpp::ergo_moe_combine(dslot.p, dids.p, dw.p, dscale.p, dshared.p, out_slot.p, drnorm.p, T, H, K, kEps, 0);
      dgpp::ergo_moe_combine(dgroutes.p, dids.p, dw.p, dscale.p, dshared.p, out_grouped.p, drnorm.p, T, H, K, kEps, 0,
                             dslot_row.p, routed);
      require_same(out_grouped.get(), out_slot.get(), "the combine over the grouped layout");
    }
    std::printf("  widths up %d down %d shared %d: l2_rel up %.2e down %.2e, grouped == slot\n", mc.up_bits, mc.down_bits,
                mc.shared_bits, worst_up, worst_down);
  }
  require(!dgpp::exl3_moe_rows_widths_ok(1, 6) && !dgpp::exl3_moe_rows_widths_ok(7, 6) && !dgpp::exl3_moe_rows_widths_ok(4, 4),
          "uncompiled width pairs are refused");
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
  const Case cases[] = {{"norm into a branch", test_norm},
                        {"sparse activation exchange", test_sparse_exchange},
                        {"sparse packet limit", test_packet_limit},
                        {"branch merge", test_merge},
                        {"rotary table", test_rope},
                        {"qkv finish", test_qkv_finish},
                        {"fp8 codes as bf16 values", test_fp8_code_values},
                        {"relu squared", test_relu2},
                        {"a rank's columns placed and widened", test_place_cols},
                        {"shared-first singleton route order", test_single_route_order},
                        {"MoE combine", [] { test_combine(false); }},
                        {"TP4 MoE combine", [] { test_combine(true); }},
                        {"TP4 activation exchange with shared-first runs and padding", test_activation_exchange_tp4},
                        {"embedding gather, terms and merge", test_embedding},
                        {"window snapshot and restore", test_window},
                        {"EXL3 MoE rows: up, down, row invariance, grouped == slot", test_moe_rows}};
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
