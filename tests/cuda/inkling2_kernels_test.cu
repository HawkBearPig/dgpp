// The Inkling 2 row kernels against host statements (docs/inkling2_mini_plan.md G2).
//
//   quantizers   the NVFP4 four-over-six and MXFP8 activation quantizers: the device kernels
//                equal their host statements bit for bit over rows of every magnitude, and
//                --dump-quant FILE writes the rows and results for the numpy reference
//                (tools/inkling2_reference_dump.py check-quant)
//   convolution  one launch over a run, the same run split across launches and one row at a
//                time give the same bits (the ring carries the earlier positions)
//   snapshot     a ring restored from a prefix snapshot continues with the same bits
//   mix          the mix with its norm against a double-precision statement
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/bf12_gemv.hpp"
#include "kernels/bf16_gemv.hpp"
#include "kernels/device_copy.hpp"
#include "kernels/gemv_wide.hpp"
#include "kernels/moe_launch.hpp"
#include "kernels/moe_route_tables.hpp"
#include "kernels/inkling2.hpp"
#include "kernels/minimax.hpp"
#include "kernels/mma_gemv.hpp"

using dgpp::bf16_bits_to_float;
using dgpp::float_to_bf16_bits;

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float unit() { return static_cast<float>(static_cast<double>(next() >> 11) / 9007199254740992.0 * 2.0 - 1.0); }
  float normal3() { return (unit() + unit() + unit()) * (1.0f / 3.0f); }
};

template <class T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    DGPP_CUDA_OK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
    DGPP_CUDA_OK(cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T)));
  }
  explicit Dev(const std::vector<T>& host) : Dev(host.size()) { upload(host); }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  void upload(const std::vector<T>& host) {
    require(host.size() <= n, "upload: too large");
    DGPP_CUDA_OK(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> host(n);
    DGPP_CUDA_OK(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
};

int bf16_ulps(uint16_t a, uint16_t b) {
  auto key = [](uint16_t v) -> int32_t {
    return (v & 0x8000u) ? -static_cast<int32_t>(v & 0x7FFFu) : static_cast<int32_t>(v & 0x7FFFu);
  };
  return std::abs(static_cast<int>(key(a) - key(b)));
}

// ---- the quantizers -----------------------------------------------------------------

std::vector<uint16_t> quantizer_rows(int rows, int k) {
  std::vector<uint16_t> x(static_cast<size_t>(rows) * k);
  Rng rng(11);
  for (int r = 0; r < rows; ++r) {
    // Rows from 2^-10 to 2^10, blocks inside a row spread over another 2^6.
    const float row_scale = std::exp2(10.0f * rng.unit());
    for (int c = 0; c < k; ++c) {
      const float block_scale = std::exp2(3.0f * static_cast<float>(((c / 16) * 7 + r) % 5 - 2));
      float v = row_scale * block_scale * rng.normal3();
      if (r == 0) v = 0.0f;                                  // an all-zero row
      if (r == 1) v = c == 37 ? 900.0f : 1e-3f * rng.unit(); // one outlier
      if (r == 2 && (c / 16) % 2 == 0) v = 0.0f;             // zero blocks
      if (r == 3) v = (c % 2 ? 6.0f : -4.0f);                // values on the grid
      if (r == 4) v = 1e-30f * rng.unit();                   // near the bottom of the format
      x[static_cast<size_t>(r) * k + c] = float_to_bf16_bits(v);
    }
  }
  return x;
}

void test_quantizers(const std::string& dump_path) {
  const int rows = 96, k = 256;
  const std::vector<uint16_t> x = quantizer_rows(rows, k);
  std::vector<uint16_t> host_inner(x.size()), host_mx(x.size());
  std::vector<float> host_outer(static_cast<size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    dgpp::ink2_quantize_nvfp4_host(x.data() + static_cast<size_t>(r) * k, k, host_inner.data() + static_cast<size_t>(r) * k,
                                   &host_outer[static_cast<size_t>(r)]);
    dgpp::ink2_requantize_mxfp8_host(x.data() + static_cast<size_t>(r) * k, k, host_mx.data() + static_cast<size_t>(r) * k);
  }
  Dev<uint16_t> dx(x), dinner(x.size()), dmx(x.size());
  Dev<float> douter(static_cast<size_t>(rows));
  dgpp::ink2_quantize_nvfp4(dx.p, k, rows, k, dinner.p, k, douter.p, nullptr, nullptr);
  dgpp::ink2_requantize_mxfp8(dx.p, k, rows, k, dmx.p, k, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  const auto inner = dinner.download();
  const auto mx = dmx.download();
  const auto outer = douter.download();
  size_t inner_diff = 0, mx_diff = 0, outer_diff = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    inner_diff += inner[i] != host_inner[i];
    mx_diff += mx[i] != host_mx[i];
  }
  for (int r = 0; r < rows; ++r) outer_diff += std::memcmp(&outer[static_cast<size_t>(r)], &host_outer[static_cast<size_t>(r)], 4) != 0;
  std::printf("quantizers: device vs host, nvfp4 inner %zu, nvfp4 outer %zu, mxfp8 %zu differing of %zu\n", inner_diff,
              outer_diff, mx_diff, x.size());
  require(inner_diff == 0 && outer_diff == 0 && mx_diff == 0, "quantizers: the device kernels differ from the host statements");
  if (!dump_path.empty()) {
    std::ofstream f(dump_path, std::ios::binary);
    const int32_t header[2] = {rows, k};
    f.write(reinterpret_cast<const char*>(header), 8);
    f.write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * 2));
    f.write(reinterpret_cast<const char*>(inner.data()), static_cast<std::streamsize>(inner.size() * 2));
    f.write(reinterpret_cast<const char*>(outer.data()), static_cast<std::streamsize>(outer.size() * 4));
    f.write(reinterpret_cast<const char*>(mx.data()), static_cast<std::streamsize>(mx.size() * 2));
    require(f.good(), "quantizers: cannot write " + dump_path);
    std::printf("quantizers: wrote %s\n", dump_path.c_str());
  }
  // The reconstruction error. NVFP4: a quarter of the block maximum, or for
  // a block far under the row maximum the smallest block scale's step (the
  // E4M3 scale bottoms out at 2^-9 of the row's outer scale). MXFP8: one
  // E4M3 step of the block maximum.
  double worst4 = 0, worst8 = 0;
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < k / 16; ++b) {
      double bmax = 0, e4 = 0;
      for (int c = 0; c < 16; ++c) {
        const size_t i = static_cast<size_t>(r) * k + b * 16 + c;
        const double v = bf16_bits_to_float(x[i]);
        bmax = std::max(bmax, std::fabs(v));
        e4 = std::max(e4, std::fabs(static_cast<double>(bf16_bits_to_float(inner[i])) * outer[static_cast<size_t>(r)] - v));
      }
      const double floor = static_cast<double>(outer[static_cast<size_t>(r)]) * std::exp2(-9.0);
      if (bmax > 0) worst4 = std::max(worst4, e4 / (bmax + 4.0 * floor));
    }
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < k / 32; ++b) {
      double bmax = 0, e8 = 0;
      for (int c = 0; c < 32; ++c) {
        const size_t i = static_cast<size_t>(r) * k + b * 32 + c;
        const double v = bf16_bits_to_float(x[i]);
        bmax = std::max(bmax, std::fabs(v));
        e8 = std::max(e8, std::fabs(static_cast<double>(bf16_bits_to_float(mx[i])) - v));
      }
      if (bmax > 1e-30) worst8 = std::max(worst8, e8 / bmax);
    }
  std::printf("quantizers: worst error over the block maximum, nvfp4 %.4f, mxfp8 %.4f\n", worst4, worst8);
  require(worst4 <= 0.26 && worst8 <= 0.07, "quantizers: reconstruction error out of range");
}

// The quantizer kernels on the rows a decode pass and a reader chunk give
// them (2,304 and 1,152 wide) with a zero row, a row of negative zeros, an
// outlier row and NaNs at the first, a middle and the last value of a block.
// NVFP4: a launch on 16-byte aligned rows takes the vector kernel and a
// launch off that grid the scalar one, and the two agree bit for bit. The
// host statement is no reference for a NaN row: its row maximum is a chain
// of comparisons and the kernels' is fmaxf, which skips a NaN. MXFP8: the
// warp kernel against the host statement, whose block maximum is the chain
// the kernel follows from the last NaN lane. A NaN matches a NaN.
void test_quantizer_forms() {
  const int rows = 10;
  for (int k : {2304, 1152, 256}) {
    std::vector<uint16_t> x(static_cast<size_t>(rows) * k);
    Rng rng(static_cast<uint64_t>(k));
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < k; ++c) {
        float v = 3.0f * rng.normal3();
        if (r == 0) v = 0.0f;
        if (r == 1) v = -0.0f;
        if (r == 2) v = c == k - 5 ? 2.0e4f : 1e-2f * rng.unit();
        if (r == 3) v = 1e-20f * rng.unit();
        x[static_cast<size_t>(r) * k + c] = float_to_bf16_bits(v);
      }
    // Rows 4 to 6 carry NaNs: 4 at block starts and ends, 5 in the last value of the row,
    // 6 everywhere in one block.
    for (int c : {0, 15, 16, 31, 32, 95, 100, k - 32, k - 17}) x[static_cast<size_t>(4) * k + c] = 0x7FC1;
    x[static_cast<size_t>(5) * k + k - 1] = 0xFFC0;
    for (int c = 64; c < 96; ++c) x[static_cast<size_t>(6) * k + c] = 0x7FC0;

    // The same values one element off the 16-byte grid.
    Dev<uint16_t> dx(x), dx_off(x.size() + 1), dinner(x.size()), dinner_off(x.size() + 1), dmx(x.size());
    Dev<float> douter(static_cast<size_t>(rows)), douter_off(static_cast<size_t>(rows));
    DGPP_CUDA_OK(cudaMemcpy(dx_off.p + 1, x.data(), x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    dgpp::ink2_quantize_nvfp4(dx.p, k, rows, k, dinner.p, k, douter.p, nullptr, nullptr);
    dgpp::ink2_quantize_nvfp4(dx_off.p + 1, k, rows, k, dinner_off.p + 1, k, douter_off.p, nullptr, nullptr);
    dgpp::ink2_requantize_mxfp8(dx.p, k, rows, k, dmx.p, k, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const auto inner = dinner.download(), inner_off = dinner_off.download(), mx = dmx.download();
    const auto outer = douter.download(), outer_off = douter_off.download();
    size_t inner_diff = 0, outer_diff = 0, mx_diff = 0;
    for (size_t i = 0; i < x.size(); ++i) inner_diff += inner[i] != inner_off[i + 1];
    for (int r = 0; r < rows; ++r)
      outer_diff += std::memcmp(&outer[static_cast<size_t>(r)], &outer_off[static_cast<size_t>(r)], 4) != 0;
    const auto is_nan = [](uint16_t b) { return (b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0; };
    std::vector<uint16_t> host_mx(static_cast<size_t>(k));
    for (int r = 0; r < rows; ++r) {
      dgpp::ink2_requantize_mxfp8_host(x.data() + static_cast<size_t>(r) * k, k, host_mx.data());
      for (int c = 0; c < k; ++c) {
        const uint16_t got = mx[static_cast<size_t>(r) * k + c], want = host_mx[static_cast<size_t>(c)];
        mx_diff += !(got == want || (is_nan(got) && is_nan(want)));
      }
    }
    std::printf("quantizer forms, k %d: nvfp4 vector vs scalar kernel inner %zu, outer %zu; mxfp8 vs host %zu differing\n",
                k, inner_diff, outer_diff, mx_diff);
    require(inner_diff == 0 && outer_diff == 0, "quantizer forms: the vector NVFP4 kernel differs from the scalar one");
    require(mx_diff == 0, "quantizer forms: the MXFP8 kernel differs from the host statement");
  }
  std::printf("[ OK ] the quantizer kernels' forms agree, NaN and zero rows included\n");
}

// ---- the convolution ring ---------------------------------------------------------------

struct ConvCase {
  int channels = 96, requests = 2, T = 40;
  int64_t slot_stride = 96 + 32;   // another stream's channels beside this one
  int64_t ring_offset = 32;
  std::vector<uint16_t> x;         // [T, channels]
  std::vector<float> taps;         // [channels, 4]
  ConvCase() {
    Rng rng(5);
    x.resize(static_cast<size_t>(T) * channels);
    for (auto& v : x) v = float_to_bf16_bits(rng.normal3());
    taps.resize(static_cast<size_t>(channels) * 4);
    for (auto& v : taps) v = 0.6f * rng.normal3();
  }
};

// Runs positions [0, T) of request `req` in launches of the given sizes
// (decode launches store in the kernel, the others with ink2_ring_store).
std::vector<uint16_t> run_conv(const ConvCase& c, const std::vector<int>& launches, bool decode, int req,
                               Dev<uint16_t>& ring) {
  Dev<uint16_t> dx(c.x), out(c.x.size());
  Dev<float> taps(c.taps);
  std::vector<int32_t> req_ids(static_cast<size_t>(c.T), req);
  std::vector<int64_t> pos(static_cast<size_t>(c.T));
  for (int t = 0; t < c.T; ++t) pos[static_cast<size_t>(t)] = t;
  Dev<int32_t> dreq(req_ids);
  Dev<int64_t> dpos(pos);
  int row0 = 0;
  for (int n : launches) {
    dgpp::Ink2ConvArgs a;
    a.x = dx.p + static_cast<size_t>(row0) * c.channels;
    a.x_stride = c.channels;
    a.taps = taps.p;
    a.scale = static_cast<float>(1.0 / std::sqrt(5.0));
    a.ring = ring.p;
    a.ring_request_stride = dgpp::kInk2RingSlots * c.slot_stride;
    a.ring_slot_stride = c.slot_stride;
    a.ring_offset = c.ring_offset;
    a.req_ids = dreq.p + row0;
    a.pos = dpos.p + row0;
    a.rows = n;
    a.channels = c.channels;
    a.store_inline = decode;
    a.out = out.p + static_cast<size_t>(row0) * c.channels;
    a.out_stride = c.channels;
    dgpp::ink2_conv(a, nullptr);
    if (!decode)
      dgpp::ink2_ring_store(a.x, c.channels, 0, ring.p, a.ring_request_stride, c.slot_stride, c.ring_offset, a.req_ids,
                            a.pos, n, c.channels, nullptr);
    row0 += n;
  }
  require(row0 == c.T, "run_conv: the launches do not cover the run");
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  return out.download();
}

void test_convolution() {
  const ConvCase c;
  const size_t ring_elems = static_cast<size_t>(c.requests) * dgpp::kInk2RingSlots * static_cast<size_t>(c.slot_stride);
  // The host statement.
  std::vector<uint16_t> want(c.x.size());
  for (int t = 0; t < c.T; ++t)
    for (int ch = 0; ch < c.channels; ++ch) {
      float acc = 0.0f;
      for (int lag = 3; lag >= 1; --lag)
        if (t - lag >= 0)
          acc += c.taps[static_cast<size_t>(ch) * 4 + lag] * bf16_bits_to_float(c.x[static_cast<size_t>(t - lag) * c.channels + ch]);
      const float self = bf16_bits_to_float(c.x[static_cast<size_t>(t) * c.channels + ch]);
      acc += c.taps[static_cast<size_t>(ch) * 4] * self;
      want[static_cast<size_t>(t) * c.channels + ch] = float_to_bf16_bits((acc + self) * static_cast<float>(1.0 / std::sqrt(5.0)));
    }
  Dev<uint16_t> ring_a(ring_elems), ring_b(ring_elems), ring_c(ring_elems), ring_d(ring_elems);
  const auto whole = run_conv(c, {c.T}, false, 1, ring_a);
  const auto split = run_conv(c, {7, 1, 13, 19}, false, 1, ring_b);
  const auto rows = run_conv(c, std::vector<int>(static_cast<size_t>(c.T), 1), true, 1, ring_c);
  const auto spec = run_conv(c, {5, 8, 3, 8, 8, 8}, true, 1, ring_d);
  int worst = 0;
  for (size_t i = 0; i < want.size(); ++i) worst = std::max(worst, bf16_ulps(whole[i], want[i]));
  std::printf("convolution: one launch vs the host statement, worst %d ulps\n", worst);
  require(worst <= 1, "convolution: the kernel differs from the host statement");
  require(whole == split, "convolution: a split run differs from one launch");
  require(whole == rows, "convolution: single rows differ from one launch");
  require(whole == spec, "convolution: decode launches differ from one launch");
  // The rings hold the same last positions whichever way they were written,
  // and nothing outside the stream's channels or the request was touched.
  const auto ra = ring_a.download(), rc = ring_c.download();
  require(ra == rc, "convolution: the rings differ between prefill and decode stores");
  for (size_t i = 0; i < ra.size(); ++i) {
    const size_t req = i / (dgpp::kInk2RingSlots * static_cast<size_t>(c.slot_stride));
    const size_t in_slot = i % static_cast<size_t>(c.slot_stride);
    if (req != 1 || in_slot < static_cast<size_t>(c.ring_offset)) require(ra[i] == 0, "convolution: a store outside the stream");
  }
  std::printf("convolution: split, single-row and decode launches are bit-identical to one launch\n");
}

void test_snapshot() {
  ConvCase c;
  c.slot_stride = c.channels;
  c.ring_offset = 0;
  const size_t ring_elems = static_cast<size_t>(c.requests) * dgpp::kInk2RingSlots * static_cast<size_t>(c.slot_stride);
  const int64_t request_stride = dgpp::kInk2RingSlots * c.slot_stride;
  Dev<uint16_t> ring(ring_elems);
  const auto whole = run_conv(c, std::vector<int>(static_cast<size_t>(c.T), 1), true, 0, ring);
  // Rebuild: run the first `cut` positions, snapshot, run on (the ring moves
  // past the snapshot), restore into the other request and continue there.
  for (const int cut : {0, 1, 2, 3, 17, 29}) {
    Dev<uint16_t> r2(ring_elems);
    Dev<uint8_t> snap(dgpp::ink2_ring_snapshot_bytes(c.slot_stride));
    ConvCase head = c;
    head.T = cut;
    head.x.resize(static_cast<size_t>(cut) * c.channels);
    if (cut > 0) (void)run_conv(head, std::vector<int>(static_cast<size_t>(cut), 1), true, 0, r2);
    dgpp::ink2_ring_snapshot(r2.p, c.slot_stride, cut, snap.p, nullptr);
    // Twenty more positions overwrite every slot.
    ConvCase more = c;
    if (cut + 20 <= c.T) {
      Dev<uint16_t> dx(c.x), out(c.x.size());
      Dev<float> taps(c.taps);
      std::vector<int32_t> req_ids(20, 0);
      std::vector<int64_t> pos(20);
      for (int i = 0; i < 20; ++i) pos[static_cast<size_t>(i)] = cut + i;
      Dev<int32_t> dreq(req_ids);
      Dev<int64_t> dpos(pos);
      for (int i = 0; i < 20; ++i) {
        dgpp::Ink2ConvArgs a;
        a.x = dx.p + static_cast<size_t>(cut + i) * c.channels;
        a.x_stride = c.channels;
        a.taps = taps.p;
        a.scale = 0.4472136f;
        a.ring = r2.p;
        a.ring_request_stride = request_stride;
        a.ring_slot_stride = c.slot_stride;
        a.req_ids = dreq.p + i;
        a.pos = dpos.p + i;
        a.rows = 1;
        a.channels = c.channels;
        a.store_inline = true;
        a.out = out.p;
        a.out_stride = c.channels;
        dgpp::ink2_conv(a, nullptr);
      }
    }
    dgpp::ink2_ring_restore(snap.p, c.slot_stride, r2.p + request_stride, nullptr);
    // Continue from `cut` in request 1.
    Dev<uint16_t> dx(c.x), out(c.x.size());
    Dev<float> taps(c.taps);
    const int rest = c.T - cut;
    std::vector<int32_t> req_ids(static_cast<size_t>(rest), 1);
    std::vector<int64_t> pos(static_cast<size_t>(rest));
    for (int i = 0; i < rest; ++i) pos[static_cast<size_t>(i)] = cut + i;
    Dev<int32_t> dreq(req_ids);
    Dev<int64_t> dpos(pos);
    dgpp::Ink2ConvArgs a;
    a.x = dx.p + static_cast<size_t>(cut) * c.channels;
    a.x_stride = c.channels;
    a.taps = taps.p;
    a.scale = static_cast<float>(1.0 / std::sqrt(5.0));
    a.ring = r2.p;
    a.ring_request_stride = request_stride;
    a.ring_slot_stride = c.slot_stride;
    a.req_ids = dreq.p;
    a.pos = dpos.p;
    a.rows = rest;
    a.channels = c.channels;
    a.out = out.p;
    a.out_stride = c.channels;
    dgpp::ink2_conv(a, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const auto got = out.download();
    for (size_t i = 0; i < static_cast<size_t>(rest) * c.channels; ++i)
      require(got[i] == whole[static_cast<size_t>(cut) * c.channels + i],
              "snapshot: a restored ring continues differently at cut " + std::to_string(cut));
  }
  std::printf("snapshot: a ring restored from a prefix snapshot continues with the same bits\n");
}

// ---- the mix -----------------------------------------------------------------------------

void test_mix() {
  const int rows = 9, H = 256, blocks = 3, queries = 3;
  Rng rng(3);
  std::vector<std::vector<uint16_t>> src(static_cast<size_t>(blocks) + 2, std::vector<uint16_t>(static_cast<size_t>(rows) * H));
  for (size_t n = 0; n < src.size(); ++n)
    for (auto& v : src[n]) v = float_to_bf16_bits((n == 1 ? 6.0f : 1.0f) * rng.normal3());
  std::vector<float> q(static_cast<size_t>(queries) * H);
  for (auto& v : q) v = 4.0f * rng.normal3() / std::sqrt(static_cast<float>(H));
  std::vector<uint16_t> w(static_cast<size_t>(queries) * H);
  for (auto& v : w) v = float_to_bf16_bits(1.0f + 0.1f * rng.unit());
  const float eps = 1e-6f;
  for (const bool with_addend : {false, true}) {
    std::vector<Dev<uint16_t>*> dsrc;
    for (auto& s : src) dsrc.push_back(new Dev<uint16_t>(s));
    Dev<float> dq(q);
    Dev<uint16_t> dw(w);
    Dev<uint16_t> out(static_cast<size_t>(queries) * rows * H);
    Dev<float> out_f(static_cast<size_t>(queries) * rows * H);
    dgpp::Ink2MixArgs m;
    for (int n = 0; n < blocks; ++n) m.stack[n] = dsrc[static_cast<size_t>(n)]->p;
    m.n_stack = blocks;
    m.last = dsrc[static_cast<size_t>(blocks)]->p;
    m.addend = with_addend ? dsrc[static_cast<size_t>(blocks) + 1]->p : nullptr;
    m.queries = dq.p;
    m.n_queries = queries;
    m.norm_eps = eps;
    m.rows = rows;
    m.hidden = H;
    for (int j = 0; j < queries; ++j) {
      m.norm_w[j] = dw.p + static_cast<size_t>(j) * H;
      m.out_bf16[j] = out.p + static_cast<size_t>(j) * rows * H;
    }
    dgpp::ink2_mix(m, nullptr);
    dgpp::Ink2MixArgs f = m;
    for (int j = 0; j < queries; ++j) {
      f.norm_w[j] = nullptr;
      f.out_bf16[j] = nullptr;
      f.out_f32[j] = out_f.p + static_cast<size_t>(j) * rows * H;
    }
    dgpp::ink2_mix(f, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const auto got = out.download();
    const auto got_f = out_f.download();
    int worst = 0;
    double worst_f = 0;
    for (int j = 0; j < queries; ++j)
      for (int r = 0; r < rows; ++r) {
        // The sources of this row in double precision.
        std::vector<std::vector<double>> x(static_cast<size_t>(blocks) + 1, std::vector<double>(static_cast<size_t>(H)));
        for (int n = 0; n <= blocks; ++n)
          for (int c = 0; c < H; ++c) {
            double v = bf16_bits_to_float(src[static_cast<size_t>(n)][static_cast<size_t>(r) * H + c]);
            if (n == blocks && with_addend) v += bf16_bits_to_float(src[static_cast<size_t>(blocks) + 1][static_cast<size_t>(r) * H + c]);
            x[static_cast<size_t>(n)][static_cast<size_t>(c)] = v;
          }
        std::vector<double> rstd(static_cast<size_t>(blocks) + 1), score(static_cast<size_t>(blocks) + 1);
        double top = -1e300;
        for (int n = 0; n <= blocks; ++n) {
          double ss = 0, dot = 0;
          for (int c = 0; c < H; ++c) {
            ss += x[static_cast<size_t>(n)][static_cast<size_t>(c)] * x[static_cast<size_t>(n)][static_cast<size_t>(c)];
            dot += x[static_cast<size_t>(n)][static_cast<size_t>(c)] * q[static_cast<size_t>(j) * H + c];
          }
          rstd[static_cast<size_t>(n)] = 1.0 / std::sqrt(ss / H + static_cast<double>(dgpp::kInk2MixEps));
          score[static_cast<size_t>(n)] = dot * rstd[static_cast<size_t>(n)];
          top = std::max(top, score[static_cast<size_t>(n)]);
        }
        double z = 0;
        for (int n = 0; n <= blocks; ++n) z += std::exp(score[static_cast<size_t>(n)] - top);
        std::vector<double> mix(static_cast<size_t>(H), 0.0);
        double ss = 0;
        for (int c = 0; c < H; ++c) {
          for (int n = 0; n <= blocks; ++n)
            mix[static_cast<size_t>(c)] += std::exp(score[static_cast<size_t>(n)] - top) / z * x[static_cast<size_t>(n)][static_cast<size_t>(c)] *
                                           rstd[static_cast<size_t>(n)];
          ss += mix[static_cast<size_t>(c)] * mix[static_cast<size_t>(c)];
        }
        const double norm = 1.0 / std::sqrt(ss / H + static_cast<double>(eps));
        for (int c = 0; c < H; ++c) {
          const size_t i = (static_cast<size_t>(j) * rows + r) * H + c;
          const double want = mix[static_cast<size_t>(c)] * norm * bf16_bits_to_float(w[static_cast<size_t>(j) * H + c]);
          worst = std::max(worst, bf16_ulps(got[i], float_to_bf16_bits(static_cast<float>(want))));
          worst_f = std::max(worst_f, std::fabs(got_f[i] - mix[static_cast<size_t>(c)]));
        }
      }
    for (auto* d : dsrc) delete d;
    std::printf("mix (%s): worst %d ulps with the norm, %.2e absolute on the FP32 mix\n",
                with_addend ? "partial plus addend" : "partial", worst, worst_f);
    require(worst <= 1 && worst_f <= 2e-5, "mix: the kernel differs from the double-precision statement");
  }
}

}  // namespace

// The kernel copy (kernels/device_copy.hpp) on spans that are not whole
// 16-byte units: three logits rows of a 200,058-value vocabulary from an odd
// first row (4-byte words), and a span that starts and ends on odd bytes.
// Nothing around a span moves.
// ---- the controllers' stages over several streams ------------------------------------------

// A visit's attention streams share a launch a stage. Every stream's rows are
// the bits of its own one-stream launch.
void test_blend_group() {
  const int rows = 5, H = 256, streams = 3;
  Rng rng(11);
  std::vector<std::vector<float>> dest(streams), message(streams);
  std::vector<std::vector<uint16_t>> norm(streams);
  for (int s = 0; s < streams; ++s) {
    dest[s].resize(static_cast<size_t>(rows) * H);
    message[s].resize(static_cast<size_t>(rows) * H);
    norm[s].resize(static_cast<size_t>(H));
    for (auto& v : dest[s]) v = (s == 1 ? 5.0f : 1.0f) * rng.normal3();
    for (auto& v : message[s]) v = 0.7f * rng.normal3();
    for (auto& v : norm[s]) v = float_to_bf16_bits(1.0f + 0.1f * rng.unit());
  }
  std::vector<float> gf(static_cast<size_t>(streams) * rows * 2 * H);
  for (auto& v : gf) v = 1.5f * rng.normal3();
  std::vector<Dev<float>*> dd, dm;
  std::vector<Dev<uint16_t>*> dn, dout, dout1;
  for (int s = 0; s < streams; ++s) {
    dd.push_back(new Dev<float>(dest[s]));
    dm.push_back(new Dev<float>(message[s]));
    dn.push_back(new Dev<uint16_t>(norm[s]));
    dout.push_back(new Dev<uint16_t>(static_cast<size_t>(rows) * H));
    dout1.push_back(new Dev<uint16_t>(static_cast<size_t>(rows) * H));
  }
  Dev<float> dgf(gf);
  Dev<uint16_t> pair(static_cast<size_t>(streams) * rows * 2 * H), pair1(static_cast<size_t>(rows) * 2 * H);
  dgpp::Ink2BlendGroup g;
  for (int s = 0; s < streams; ++s) {
    g.dest[s] = dd[static_cast<size_t>(s)]->p;
    g.message[s] = dm[static_cast<size_t>(s)]->p;
    g.norm_w[s] = dn[static_cast<size_t>(s)]->p;
    g.out[s] = dout[static_cast<size_t>(s)]->p;
  }
  g.streams = streams;
  g.rows = rows;
  g.hidden = H;
  dgpp::ink2_pair_norm_group(g, pair.p, nullptr);
  dgpp::ink2_blend_norm_group(g, dgf.p, 1e-6f, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  const auto got_pair = pair.download();
  for (int s = 0; s < streams; ++s) {
    const size_t at = static_cast<size_t>(s) * rows * 2 * H;
    dgpp::ink2_pair_norm(g.dest[s], g.message[s], pair1.p, rows, H, nullptr);
    dgpp::ink2_blend_norm(g.dest[s], g.message[s], dgf.p + at, g.norm_w[s], dout1[static_cast<size_t>(s)]->p, rows, H, 1e-6f,
                          nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const auto one_pair = pair1.download();
    for (size_t i = 0; i < one_pair.size(); ++i)
      require(got_pair[at + i] == one_pair[i], "blend group: stream " + std::to_string(s) + "'s pair norm differs from its own launch");
    require(dout[static_cast<size_t>(s)]->download() == dout1[static_cast<size_t>(s)]->download(),
            "blend group: stream " + std::to_string(s) + "'s blend differs from its own launch");
  }
  std::printf("blend group: three streams a launch are each stream's own launch, bit for bit\n");
}

// ---- the decode forms of the mix and the controllers ---------------------------------------

namespace {
template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

std::vector<uint16_t> bf16_values(Rng& rng, size_t count, float scale) {
  std::vector<uint16_t> v(count);
  for (auto& e : v) e = float_to_bf16_bits(scale * rng.normal3());
  return v;
}

// A packed matrix's arrays on the device.
struct PackedOnDevice {
  Dev<uint8_t> packed;
  Dev<uint32_t> rows, esc;
  Dev<uint16_t> raw;
  dgpp::Bf12Matrix m;
  PackedOnDevice(const dgpp::Bf12Host& h, int n, int k) : packed(h.packed), rows(h.rows), esc(h.esc), raw(h.raw) {
    m.packed = packed.p;
    m.rows = rows.p;
    m.esc = esc.p;
    m.raw = raw.p;
    m.n = n;
    m.k = k;
  }
};
}  // namespace

// A decode pass of one to eight rows takes the staged mix. It is the unstaged
// launch bit for bit at every row count, source count and query count, with
// and without the norm and the addend, at the model's width and a short one,
// and two mixes in one launch are each mix's own launch.
void test_mix_forms() {
  int cases = 0;
  for (const int H : {2304, 264}) {
    for (int rows = 1; rows <= dgpp::kInk2StagedRows; ++rows) {
      Rng rng(700 + 31 * static_cast<uint64_t>(rows) + static_cast<uint64_t>(H));
      const size_t plane = static_cast<size_t>(rows) * H;
      const int planes = 2 * dgpp::kInk2MaxSources + 3;
      std::vector<uint16_t> states = bf16_values(rng, static_cast<size_t>(planes) * plane, 1.0f);
      // A plane of larger values, and a zero row and a row of tiny and large values in two others.
      for (size_t i = 0; i < plane; ++i) states[2 * plane + i] = float_to_bf16_bits(40.0f * rng.normal3());
      for (int d = 0; d < H; ++d) states[plane + static_cast<size_t>(d)] = 0;
      if (rows > 1)
        for (int d = 0; d < H; ++d) states[3 * plane + static_cast<size_t>(H) + d] = float_to_bf16_bits((d % 7) ? 1e-20f : -3e4f);
      Dev<uint16_t> dstates(states);
      std::vector<float> queries(static_cast<size_t>(8) * H);
      for (auto& v : queries) v = rng.normal3() / std::sqrt(static_cast<float>(H));
      Dev<float> dq(queries);
      Dev<uint16_t> dnorm(bf16_values(rng, static_cast<size_t>(4) * H, 1.0f));
      Dev<uint16_t> ob(4 * plane), ob_ref(4 * plane);
      Dev<float> of(4 * plane), of_ref(4 * plane), of2(4 * plane), of2_ref(4 * plane);
      const auto state = [&](int i) { return dstates.p + static_cast<size_t>(i) * plane; };
      const auto args = [&](int n_stack, int nq, bool normed, bool addend, int first_plane, const float* q,
                            uint16_t* bf16_out, float* f32_out) {
        dgpp::Ink2MixArgs m;
        for (int n = 0; n < n_stack; ++n) m.stack[n] = state(first_plane + n);
        m.n_stack = n_stack;
        m.last = state(first_plane + n_stack);
        m.addend = addend ? state(first_plane + n_stack + 1) : nullptr;
        m.queries = q;
        m.n_queries = nq;
        for (int j = 0; j < nq; ++j) {
          if (normed) {
            m.norm_w[j] = dnorm.p + static_cast<size_t>(j) * H;
            m.out_bf16[j] = bf16_out + static_cast<size_t>(j) * plane;
          } else {
            m.out_f32[j] = f32_out + static_cast<size_t>(j) * plane;
          }
        }
        m.norm_eps = 1e-6f;
        m.rows = rows;
        m.hidden = H;
        m.decode = true;
        return m;
      };
      for (const int n_stack : {0, 1, 4, dgpp::kInk2MaxSources}) {
        for (const int nq : {1, 3, 4}) {
          for (const bool normed : {false, true}) {
            for (const bool addend : {false, true}) {
              dgpp::ink2_mix(args(n_stack, nq, normed, addend, 0, dq.p, ob.p, of.p), nullptr);
              dgpp::ink2_mix_ref(args(n_stack, nq, normed, addend, 0, dq.p, ob_ref.p, of_ref.p), nullptr);
              DGPP_CUDA_OK(cudaDeviceSynchronize());
              const bool same = normed ? same_bits(ob.download(), ob_ref.download()) : same_bits(of.download(), of_ref.download());
              require(same, "mix forms: the staged mix differs from the unstaged launch at width " + std::to_string(H) +
                                ", " + std::to_string(rows) + " rows, " + std::to_string(n_stack + 1) + " sources, " +
                                std::to_string(nq) + " queries");
              ++cases;
            }
          }
        }
        // A destination mix of one or three queries and a message mix of four in one launch.
        for (const int nq : {1, 3}) {
          const int bank = 1 + (n_stack + nq) % dgpp::kInk2MaxSources;
          const int bank_plane = dgpp::kInk2MaxSources + 2;
          dgpp::ink2_mix_pair(args(n_stack, nq, false, false, 0, dq.p, nullptr, of.p),
                              args(bank - 1, 4, false, false, bank_plane, dq.p + static_cast<size_t>(4) * H, nullptr, of2.p),
                              nullptr);
          dgpp::ink2_mix_ref(args(n_stack, nq, false, false, 0, dq.p, nullptr, of_ref.p), nullptr);
          dgpp::ink2_mix_ref(args(bank - 1, 4, false, false, bank_plane, dq.p + static_cast<size_t>(4) * H, nullptr, of2_ref.p),
                             nullptr);
          DGPP_CUDA_OK(cudaDeviceSynchronize());
          require(same_bits(of.download(), of_ref.download()) && same_bits(of2.download(), of2_ref.download()),
                  "mix forms: two mixes in one launch differ from their own launches at width " + std::to_string(H) + ", " +
                      std::to_string(rows) + " rows");
          ++cases;
        }
      }
    }
  }
  std::printf("mix forms: the staged mix and the paired launch are the unstaged launches, bit for bit (%d cases)\n", cases);
}

// The controllers' stages on a decode pass. The pair norm and the blend that
// load a thread's elements together are the reference kernels bit for bit.
// The rank projection and the gains on their own launches are the GEMV
// launches the GEMM wrapper issues for the same rows, bit for bit: on packed
// rows with escapes, a row the packing keeps BF16 and a zero row, on the BF16
// rows of a packed matrix, on a matrix without a companion, for one stream
// and three, with and without the request for the gains' weights.
void test_controller_forms() {
  (void)dgpp::gemv::enable_wide_rows();
  int cases = 0;
  // The pair norm and the blend.
  for (const int H : {2304, 264}) {
    for (int rows = 1; rows <= 8; ++rows) {
      const int streams = 3;
      Rng rng(900 + 17 * static_cast<uint64_t>(rows) + static_cast<uint64_t>(H));
      const size_t plane = static_cast<size_t>(rows) * H;
      std::vector<float> states(static_cast<size_t>(2 * streams) * plane);
      for (auto& v : states) v = 1.3f * rng.normal3();
      for (int d = 0; d < H; ++d) states[static_cast<size_t>(d)] = 0.0f;
      std::vector<float> gf(static_cast<size_t>(streams) * plane * 2);
      for (auto& v : gf) v = 1.5f * rng.normal3();
      Dev<float> dstates(states), dgf(gf);
      Dev<uint16_t> dnorm(bf16_values(rng, static_cast<size_t>(streams) * H, 1.0f));
      Dev<uint16_t> pair(static_cast<size_t>(streams) * plane * 2), pair_ref(static_cast<size_t>(streams) * plane * 2);
      Dev<uint16_t> out(static_cast<size_t>(streams) * plane), out_ref(static_cast<size_t>(streams) * plane);
      dgpp::Ink2BlendGroup g, gr;
      for (int s = 0; s < streams; ++s) {
        g.dest[s] = gr.dest[s] = dstates.p + static_cast<size_t>(2 * s) * plane;
        g.message[s] = gr.message[s] = dstates.p + static_cast<size_t>(2 * s + 1) * plane;
        g.norm_w[s] = gr.norm_w[s] = dnorm.p + static_cast<size_t>(s) * H;
        g.out[s] = out.p + static_cast<size_t>(s) * plane;
        gr.out[s] = out_ref.p + static_cast<size_t>(s) * plane;
      }
      g.streams = gr.streams = streams;
      g.rows = gr.rows = rows;
      g.hidden = gr.hidden = H;
      dgpp::ink2_pair_norm_group(g, pair.p, nullptr);
      dgpp::ink2_pair_norm_group_ref(gr, pair_ref.p, nullptr);
      dgpp::ink2_blend_norm_group(g, dgf.p, 1e-6f, nullptr);
      dgpp::ink2_blend_norm_group_ref(gr, dgf.p, 1e-6f, nullptr);
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      require(same_bits(pair.download(), pair_ref.download()),
              "controller forms: the pair norm differs from its reference at width " + std::to_string(H) + ", " +
                  std::to_string(rows) + " rows");
      require(same_bits(out.download(), out_ref.download()),
              "controller forms: the blend differs from its reference at width " + std::to_string(H) + ", " +
                  std::to_string(rows) + " rows");
      ++cases;
    }
  }
  // The two weight products at the model's shapes.
  const int H = 2304, R = 64, K = 2 * H, kStreams = 3;
  Rng rng(1300);
  std::vector<std::vector<uint16_t>> down_h(kStreams), gain_h(kStreams);
  std::vector<PackedOnDevice*> packed;
  std::vector<Dev<uint16_t>*> down_d, gain_d;
  for (int s = 0; s < kStreams; ++s) {
    down_h[s] = bf16_values(rng, static_cast<size_t>(R) * K, 0.05f);
    // Values far under a row's exponent window escape the packing.
    for (int e = 0; e < 40; ++e) down_h[s][static_cast<size_t>(rng.next() % (static_cast<uint64_t>(R) * K))] = float_to_bf16_bits(3e-13f);
    gain_h[s] = bf16_values(rng, static_cast<size_t>(K) * R, 0.2f);
    for (int c = 0; c < R; ++c) gain_h[s][static_cast<size_t>(5 + s) * R + c] = 0;
  }
  // Stream 1: a row of every exponent, which the packing keeps BF16, and a zero row.
  for (int c = 0; c < K; ++c) down_h[1][static_cast<size_t>(7) * K + c] = static_cast<uint16_t>(rng.next() % 0x7F00u);
  for (int c = 0; c < K; ++c) down_h[1][static_cast<size_t>(11) * K + c] = 0;
  size_t escapes = 0;
  int raw_rows = 0;
  for (int s = 0; s < kStreams; ++s) {
    const dgpp::Bf12Host host = dgpp::bf12_encode(down_h[s].data(), R, K);
    require(host.ok, "controller forms: the rank projection of stream " + std::to_string(s) + " did not pack");
    escapes += host.escapes;
    raw_rows += host.raw_rows;
    packed.push_back(new PackedOnDevice(host, R, K));
    down_d.push_back(new Dev<uint16_t>(down_h[s]));
    gain_d.push_back(new Dev<uint16_t>(gain_h[s]));
  }
  require(escapes > 0 && raw_rows > 0, "controller forms: the packed matrices hold no escape or no BF16 row");
  for (const int streams : {1, kStreams}) {
    for (int rows = 1; rows <= 8; ++rows) {
      Dev<uint16_t> pair(bf16_values(rng, static_cast<size_t>(streams) * rows * K, 1.0f));
      Dev<uint16_t> h(static_cast<size_t>(streams) * rows * R), h_ref(static_cast<size_t>(streams) * rows * R);
      Dev<float> gf(static_cast<size_t>(streams) * rows * K), gf_ref(static_cast<size_t>(streams) * rows * K);
      // Mode 0: the packed rows. Mode 1: the BF16 rows of a packed matrix. Mode 2: no companion.
      for (int mode = 0; mode < 3; ++mode) {
        dgpp::Ink2CtrlGroup c;
        dgpp::Bf12GemvProblem pp[4];
        dgpp::Bf16GemvProblem pb[4], pg[4];
        for (int s = 0; s < streams; ++s) {
          const int w = streams == 1 ? 1 : s;  // one stream: the matrix with the BF16 row and the zero row
          const size_t at = static_cast<size_t>(s) * rows;
          if (mode < 2) c.down_packed[s] = packed[static_cast<size_t>(w)]->m;
          c.down[s] = down_d[static_cast<size_t>(w)]->p;
          c.gain_forget[s] = gain_d[static_cast<size_t>(w)]->p;
          pp[s].act = pair.p + at * K;
          pp[s].act_row_stride = static_cast<size_t>(K);
          pp[s].packed = packed[static_cast<size_t>(w)]->m;
          pp[s].weight = down_d[static_cast<size_t>(w)]->p;
          pp[s].out = h_ref.p + at * R;
          pp[s].n = R;
          pb[s].act = pair.p + at * K;
          pb[s].act_row_stride = static_cast<size_t>(K);
          pb[s].weight = down_d[static_cast<size_t>(w)]->p;
          pb[s].out = h_ref.p + at * R;
          pb[s].n = R;
          pg[s].act = h_ref.p + at * R;
          pg[s].act_row_stride = static_cast<size_t>(R);
          pg[s].weight = gain_d[static_cast<size_t>(w)]->p;
          pg[s].out = gf_ref.p + at * K;
          pg[s].n = K;
        }
        c.pair = pair.p;
        c.h = h.p;
        c.gain_forget_out = gf.p;
        c.streams = streams;
        c.rows = rows;
        c.hidden = H;
        c.rank = R;
        c.down_bf16 = mode > 0;
        // The launches the GEMM wrapper issues for these rows.
        if (mode == 0) {
          if (streams == 1) dgpp::launch_bf12_gemv(pair.p, static_cast<size_t>(K), pp[0].packed, h_ref.p, false, rows, nullptr);
          else dgpp::launch_bf12_gemv_multi(pp, streams, false, rows, K, nullptr);
        } else {
          dgpp::launch_bf16_gemv_multi_rows(pb, streams, false, rows, K, nullptr);
        }
        dgpp::launch_bf16_gemv_multi_rows(pg, streams, true, rows, R, nullptr);
        require(dgpp::ink2_ctrl_down(c, /*request_gains=*/((rows + mode) & 1) != 0, nullptr),
                "controller forms: the rank projection refused a decode shape");
        require(dgpp::ink2_ctrl_gains(c, nullptr), "controller forms: the gains refused a decode shape");
        DGPP_CUDA_OK(cudaDeviceSynchronize());
        const std::string where = std::to_string(streams) + " streams, " + std::to_string(rows) + " rows, mode " + std::to_string(mode);
        require(same_bits(h.download(), h_ref.download()), "controller forms: the rank projection differs from the GEMV launch at " + where);
        require(same_bits(gf.download(), gf_ref.download()), "controller forms: the gains differ from the GEMV launch at " + where);
        ++cases;
      }
    }
  }
  // Shapes outside the forms launch nothing.
  {
    dgpp::Ink2CtrlGroup c;
    Dev<uint16_t> pair(static_cast<size_t>(9) * K), h(static_cast<size_t>(9) * R);
    Dev<float> gf(static_cast<size_t>(9) * K);
    c.down_packed[0] = packed[0]->m;
    c.down[0] = down_d[0]->p;
    c.gain_forget[0] = gain_d[0]->p;
    c.pair = pair.p;
    c.h = h.p;
    c.gain_forget_out = gf.p;
    c.streams = 1;
    c.rows = 9;
    c.hidden = H;
    c.rank = R;
    require(!dgpp::ink2_ctrl_down(c, false, nullptr) && !dgpp::ink2_ctrl_gains(c, nullptr),
            "controller forms: nine rows were taken");
    c.rows = 4;
    c.rank = 32;
    require(!dgpp::ink2_ctrl_gains(c, nullptr), "controller forms: a rank the gains are not built for was taken");
    c.rank = R;
    c.down_packed[0] = dgpp::Bf12Matrix{};
    require(!dgpp::ink2_ctrl_down(c, false, nullptr), "controller forms: a matrix with neither form resident was taken");
  }
  for (auto* p : packed) delete p;
  for (auto* p : down_d) delete p;
  for (auto* p : gain_d) delete p;
  std::printf("controller forms: the pair norm, the blend, the rank projection and the gains are their references, "
              "bit for bit (%d cases)\n", cases);
}

// ---- a decode pass of 9 to 32 rows ------------------------------------------------------------

// Several requests' rows in one pass launch a group's rank projections
// together. Each stream's rows are the BF16 tensor-core launch's without a
// workspace, bit for bit: for one, three and four streams of [64 x 4608], on
// weights with outliers and a zero row, at row counts on both sides of the
// kernel's two tile forms. A shape outside the form launches nothing.
void test_rank_wide() {
  const int K = 4608, R = 64, S = dgpp::kInk2MaxQueries;
  Rng rng(900);
  std::vector<uint16_t> weights = bf16_values(rng, static_cast<size_t>(S) * R * K, 0.06f);
  for (size_t i = 0; i < weights.size(); i += 997) weights[i] = float_to_bf16_bits(300.0f * rng.normal3());
  for (int c = 0; c < K; ++c) weights[static_cast<size_t>(R + 5) * K + c] = 0;  // a zero row of the second stream
  Dev<uint16_t> dw(weights);
  int cases = 0;
  for (const int rows : {9, 16, 17, 24, 32}) {
    std::vector<uint16_t> acts = bf16_values(rng, static_cast<size_t>(S) * rows * K, 3.0f);
    for (int c = 0; c < K; ++c) acts[static_cast<size_t>(K) + c] = 0;  // a zero row
    for (int c = 0; c < K; ++c) acts[static_cast<size_t>(2) * K + c] = float_to_bf16_bits((c % 5) ? 1e-20f : -3e4f);
    Dev<uint16_t> dact(acts);
    for (const int streams : {1, 3, 4}) {
      Dev<uint16_t> out(static_cast<size_t>(S) * rows * R), ref(static_cast<size_t>(S) * rows * R);
      dgpp::Ink2RankGroup g;
      for (int s = 0; s < streams; ++s) {
        g.act[s] = dact.p + static_cast<size_t>(s) * rows * K;
        g.weight[s] = dw.p + static_cast<size_t>(s) * R * K;
        g.out[s] = out.p + static_cast<size_t>(s) * rows * R;
        dgpp::launch_mma_gemv_bf16_bf16(g.act[s], static_cast<size_t>(K), g.weight[s], ref.p + static_cast<size_t>(s) * rows * R,
                                        rows, R, K, static_cast<size_t>(R), nullptr);
      }
      g.streams = streams;
      g.n = R;
      g.k = K;
      require(dgpp::ink2_rank_wide(g, static_cast<size_t>(K), rows, nullptr), "rank wide: the form refused its own shape");
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      require(same_bits(out.download(), ref.download()),
              "rank wide: the group's launch differs from the BF16 tensor-core launches at " + std::to_string(rows) +
                  " rows, " + std::to_string(streams) + " streams");
      ++cases;
    }
    // Outside the form: more rows than a launch takes, a k that is not whole windows.
    Dev<uint16_t> scratch(static_cast<size_t>(S) * rows * R);
    dgpp::Ink2RankGroup g;
    g.act[0] = dact.p;
    g.weight[0] = dw.p;
    g.out[0] = scratch.p;
    g.streams = 1;
    g.n = R;
    g.k = K;
    require(!dgpp::ink2_rank_wide(g, static_cast<size_t>(K), 33, nullptr), "rank wide: 33 rows were taken");
    g.k = K - 64;
    require(!dgpp::ink2_rank_wide(g, static_cast<size_t>(K), rows, nullptr), "rank wide: a k of part windows was taken");
  }
  std::printf("rank wide: a group's rank projections in one launch are the BF16 tensor-core launches, bit for bit (%d cases)\n",
              cases);
}

// The mix on such a pass. A mix of one query and a destination mix with a
// four-query message mix in one launch take the staged form, a mix of four
// queries on its own takes it while its blocks are one wave and the unstaged
// kernel past that. Every output is the unstaged launch's, bit for bit, with
// and without the norm and the addend.
void test_mix_wide_rows() {
  const int H = 2304;
  int cases = 0;
  for (const int rows : {9, 16, 24, 32}) {
    require(rows > dgpp::kInk2StagedRows && rows <= dgpp::kInk2StagedWideRows, "mix wide rows: the row counts under test");
    Rng rng(1300 + static_cast<uint64_t>(rows));
    const size_t plane = static_cast<size_t>(rows) * H;
    const int planes = 2 * dgpp::kInk2MaxSources + 3;
    std::vector<uint16_t> states = bf16_values(rng, static_cast<size_t>(planes) * plane, 1.0f);
    for (size_t i = 0; i < plane; ++i) states[2 * plane + i] = float_to_bf16_bits(40.0f * rng.normal3());
    for (int d = 0; d < H; ++d) states[plane + static_cast<size_t>(d)] = 0;
    for (int d = 0; d < H; ++d) states[3 * plane + static_cast<size_t>(H) + d] = float_to_bf16_bits((d % 7) ? 1e-20f : -3e4f);
    Dev<uint16_t> dstates(states);
    std::vector<float> queries(static_cast<size_t>(8) * H);
    for (auto& v : queries) v = rng.normal3() / std::sqrt(static_cast<float>(H));
    Dev<float> dq(queries);
    Dev<uint16_t> dnorm(bf16_values(rng, static_cast<size_t>(4) * H, 1.0f));
    Dev<uint16_t> ob(4 * plane), ob_ref(4 * plane);
    Dev<float> of(4 * plane), of_ref(4 * plane), of2(4 * plane), of2_ref(4 * plane);
    const auto state = [&](int i) { return dstates.p + static_cast<size_t>(i) * plane; };
    const auto args = [&](int n_stack, int nq, bool normed, bool addend, int first_plane, const float* q, uint16_t* bf16_out,
                          float* f32_out) {
      dgpp::Ink2MixArgs m;
      for (int n = 0; n < n_stack; ++n) m.stack[n] = state(first_plane + n);
      m.n_stack = n_stack;
      m.last = state(first_plane + n_stack);
      m.addend = addend ? state(first_plane + n_stack + 1) : nullptr;
      m.queries = q;
      m.n_queries = nq;
      for (int j = 0; j < nq; ++j) {
        if (normed) {
          m.norm_w[j] = dnorm.p + static_cast<size_t>(j) * H;
          m.out_bf16[j] = bf16_out + static_cast<size_t>(j) * plane;
        } else {
          m.out_f32[j] = f32_out + static_cast<size_t>(j) * plane;
        }
      }
      m.norm_eps = 1e-6f;
      m.rows = rows;
      m.hidden = H;
      m.decode = true;
      return m;
    };
    for (const int n_stack : {0, 4, dgpp::kInk2MaxSources}) {
      for (const int nq : {1, 4}) {
        for (const bool normed : {false, true}) {
          for (const bool addend : {false, true}) {
            dgpp::ink2_mix(args(n_stack, nq, normed, addend, 0, dq.p, ob.p, of.p), nullptr);
            dgpp::ink2_mix_ref(args(n_stack, nq, normed, addend, 0, dq.p, ob_ref.p, of_ref.p), nullptr);
            DGPP_CUDA_OK(cudaDeviceSynchronize());
            const bool same = normed ? same_bits(ob.download(), ob_ref.download()) : same_bits(of.download(), of_ref.download());
            require(same, "mix wide rows: the mix differs from the unstaged launch at " + std::to_string(rows) + " rows, " +
                              std::to_string(n_stack + 1) + " sources, " + std::to_string(nq) + " queries");
            ++cases;
          }
        }
      }
      // A destination mix of one query and a message mix of four in one launch.
      const int bank = 1 + (n_stack + 1) % dgpp::kInk2MaxSources;
      const int bank_plane = dgpp::kInk2MaxSources + 2;
      dgpp::ink2_mix_pair(args(n_stack, 1, false, false, 0, dq.p, nullptr, of.p),
                          args(bank - 1, 4, false, false, bank_plane, dq.p + static_cast<size_t>(4) * H, nullptr, of2.p), nullptr);
      dgpp::ink2_mix_ref(args(n_stack, 1, false, false, 0, dq.p, nullptr, of_ref.p), nullptr);
      dgpp::ink2_mix_ref(args(bank - 1, 4, false, false, bank_plane, dq.p + static_cast<size_t>(4) * H, nullptr, of2_ref.p), nullptr);
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      require(same_bits(of.download(), of_ref.download()) && same_bits(of2.download(), of2_ref.download()),
              "mix wide rows: two mixes in one launch differ from their own launches at " + std::to_string(rows) + " rows");
      ++cases;
    }
  }
  std::printf("mix wide rows: the mix at 9 to 32 rows is the unstaged launch, bit for bit (%d cases)\n", cases);
}

// ---- the ring store of a long run ---------------------------------------------------------------

// A launch of more than kInk2RingStoreRowsFrom rows stores through the kernel
// that decides once a row. The ring after it is the element launch's, byte
// for byte: a 4,096-row chunk on the stream's ring and on the key and value
// rings (an offset in the ring and in x), several prompts' runs in one launch
// with a row without a position, a break in a request's positions with four
// requests row by row, and runs on both sides of the rule's bound. The chunk
// is also held to the rule itself: its last kInk2RingSlots rows at their
// slots and nothing else.
void test_ring_store_rows() {
  constexpr int kRequests = 8, kSlot = 2304 + 2 * 1024, kMaxRows = 4096, kChannels = 2304;
  const int64_t request_stride = static_cast<int64_t>(dgpp::kInk2RingSlots) * kSlot;
  const size_t ring_elems = static_cast<size_t>(kRequests) * request_stride;
  Rng rng(41);
  std::vector<uint16_t> xs(static_cast<size_t>(kMaxRows) * kChannels);
  for (auto& v : xs) v = static_cast<uint16_t>(rng.next());
  Dev<uint16_t> x(xs), ring(ring_elems), ring_ref(ring_elems);
  Dev<int32_t> dreq(kMaxRows);
  Dev<int64_t> dpos(kMaxRows);
  int cases = 0;
  std::vector<uint16_t> last_ring;
  const auto check = [&](const std::string& what, const std::vector<int32_t>& req, const std::vector<int64_t>& pos,
                         int channels, int64_t x_stride, int64_t x_offset, int64_t ring_offset) {
    const int rows = static_cast<int>(req.size());
    dreq.upload(req);
    dpos.upload(pos);
    DGPP_CUDA_OK(cudaMemset(ring.p, 0x5A, ring_elems * 2));
    DGPP_CUDA_OK(cudaMemset(ring_ref.p, 0x5A, ring_elems * 2));
    dgpp::ink2_ring_store(x.p, x_stride, x_offset, ring.p, request_stride, kSlot, ring_offset, dreq.p, dpos.p, rows,
                          channels, nullptr);
    dgpp::ink2_ring_store_ref(x.p, x_stride, x_offset, ring_ref.p, request_stride, kSlot, ring_offset, dreq.p, dpos.p,
                              rows, channels, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    last_ring = ring.download();
    require(same_bits(last_ring, ring_ref.download()),
            "ring store rows: the ring differs from the element launch's, " + what + ", " + std::to_string(rows) + " rows");
    ++cases;
  };
  const auto run_of = [](std::vector<int32_t>& req, std::vector<int64_t>& pos, int r, int64_t p0, int count) {
    for (int i = 0; i < count; ++i) {
      req.push_back(r);
      pos.push_back(p0 + i);
    }
  };
  {
    std::vector<int32_t> req;
    std::vector<int64_t> pos;
    const int64_t p0 = 26614;
    run_of(req, pos, 2, p0, kMaxRows);
    check("a chunk on the stream's ring", req, pos, kChannels, kChannels, 0, 0);
    // The rule itself: the chunk's last kInk2RingSlots rows at their slots, every other element as it was.
    std::vector<uint16_t> want(ring_elems, 0x5A5A);
    for (int row = kMaxRows - dgpp::kInk2RingSlots; row < kMaxRows; ++row) {
      const int64_t slot = (p0 + row) % dgpp::kInk2RingSlots;
      for (int c = 0; c < kChannels; ++c)
        want[static_cast<size_t>(2 * request_stride + slot * kSlot + c)] = xs[static_cast<size_t>(row) * kChannels + c];
    }
    require(same_bits(last_ring, want), "ring store rows: a chunk's ring is not its last rows at their slots");
    check("a chunk on the key ring", req, pos, 1024, 1024, 0, 2304);
    check("a chunk on the value ring, an offset in x", req, pos, 1024, kChannels, 512, 2304 + 1024);
  }
  {
    std::vector<int32_t> req;
    std::vector<int64_t> pos;
    run_of(req, pos, 0, 0, 35);
    run_of(req, pos, 1, 7, 1);
    run_of(req, pos, 3, 100, 16);
    run_of(req, pos, 4, 5, 17);
    req.push_back(5);
    pos.push_back(-1);
    run_of(req, pos, 5, 40, 55);
    run_of(req, pos, 7, 1000, 101);
    check("six prompts' runs and a row without a position", req, pos, kChannels, kChannels, 0, 0);
  }
  {
    // A request's positions break with its slots apart, the row 16 ahead of a run's end is another
    // run's, and four requests alternate row by row for 16 positions each: every slot keeps one writer.
    std::vector<int32_t> req;
    std::vector<int64_t> pos;
    run_of(req, pos, 1, 896, 4);
    run_of(req, pos, 1, 1000, 4);
    run_of(req, pos, 5, 77, 16);
    run_of(req, pos, 6, 3, 14);
    run_of(req, pos, 6, 17, 2);
    const int ids[4] = {0, 2, 3, 4};
    for (int i = 0; i < 64; ++i) {
      req.push_back(ids[i % 4]);
      pos.push_back(2000 + i / 4);
    }
    run_of(req, pos, 7, 500, 100);
    require(static_cast<int>(req.size()) > dgpp::kInk2RingStoreRowsFrom, "ring store rows: the mixed launch takes the row form");
    check("a break in a run and four requests row by row", req, pos, kChannels, kChannels, 0, 0);
  }
  for (const int rows : {1, 16, 17, dgpp::kInk2RingStoreRowsFrom, dgpp::kInk2RingStoreRowsFrom + 1, 255, 1023, 4095}) {
    std::vector<int32_t> req;
    std::vector<int64_t> pos;
    run_of(req, pos, 6, 123456, rows);
    check("one run", req, pos, kChannels, kChannels, 0, 0);
  }
  std::printf("ring store rows: a long launch's ring is the element launch's, byte for byte (%d cases)\n", cases);
}

// ---- the register forms of the grouped expert kernels --------------------------------------

// A decode pass reads its NVFP4 experts through the register form of the
// grouped kernel at the expert widths of worlds 1, 2 and 4 (the four-rank
// slice, 288, ends on a quarter of a window). It is the tile kernel's chain,
// bit for bit, at every row count and with empty segments.
void test_expert_register_forms() {
  Rng rng(21);
  struct Shape { int n, k, rows; };
  const auto segments_of = [](int rows) {
    // Two experts share the rows unevenly; a third has none.
    std::vector<dgpp::MoeSegment> segs;
    const int second = rows / 3;
    segs.push_back(dgpp::MoeSegment{0, rows - second, 2});
    segs.push_back(dgpp::MoeSegment{0, 0, 1});
    if (second > 0) segs.push_back(dgpp::MoeSegment{rows - second, second, 0});
    return segs;
  };
  const int E = 3;
  // NVFP4: the shared launcher takes the register form at these widths; the
  // reference tile kernel is the chain. The one-node widths read whole lines
  // by row pairs, [200 x 320] ends on a partial tile, and the longest
  // segment picks the tile: 16 rows through 24, 27 of 40 the 32-row tile,
  // 40 of 60 the 64-row one.
  for (const Shape sh : {Shape{2304, 288, 1}, Shape{2304, 288, 7}, Shape{576, 2304, 3}, Shape{2304, 96, 4},
                         Shape{2304, 160, 8}, Shape{2304, 576, 23}, Shape{2304, 2304, 8}, Shape{2304, 1152, 24},
                         Shape{200, 320, 6}, Shape{2304, 1152, 40}, Shape{576, 576, 60}}) {
    const int n = sh.n, k = sh.k, rows = sh.rows;
    std::vector<uint8_t> pay(static_cast<size_t>(E) * n * k / 2), scl(static_cast<size_t>(E) * n * k / 16);
    for (auto& b : pay) b = static_cast<uint8_t>(rng.next() & 0xFF);
    for (auto& b : scl) b = dgpp::float_to_fp8_e4m3_bits(0.02f + 0.05f * rng.unit());
    std::vector<float> glob(static_cast<size_t>(E));
    for (auto& g : glob) g = 0.5f + rng.unit();
    Dev<uint8_t> dpay(pay), dscl(scl);
    Dev<float> dglob(glob);
    std::vector<dgpp::MoeExpertView> views(static_cast<size_t>(E) * 3);
    for (int e = 0; e < E; ++e)
      for (int which = 0; which < 3; ++which)
        views[static_cast<size_t>(e) * 3 + which] = dgpp::MoeExpertView{
            dpay.p + static_cast<size_t>(e) * n * k / 2, nullptr, dscl.p + static_cast<size_t>(e) * n * k / 16, dglob.p + e};
    Dev<dgpp::MoeExpertView> dviews(views);
    const auto segs = segments_of(rows);
    Dev<dgpp::MoeSegment> dsegs(segs);
    std::vector<uint16_t> act(static_cast<size_t>(rows) * k);
    for (auto& v : act) v = float_to_bf16_bits(rng.normal3());
    Dev<uint16_t> dact(act);
    const int max_rows = segs[0].rows;
    Dev<float> want(static_cast<size_t>(rows) * n), got(static_cast<size_t>(rows) * n);
    dgpp::launch_moe_grouped_mma_fp4_ref_f32(dact.p, static_cast<size_t>(k), dsegs.p, static_cast<int>(segs.size()), max_rows,
                                             0, dviews.p, 2, want.p, static_cast<size_t>(n), n, k, nullptr);
    dgpp::launch_moe_grouped_mma_fp4_f32(dact.p, static_cast<size_t>(k), dsegs.p, static_cast<int>(segs.size()), max_rows, 0,
                                         dviews.p, 2, got.p, static_cast<size_t>(n), n, k, nullptr, nullptr, dgpp::kFp4Group,
                                         rows <= 4 ? 16 : 64);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const auto a = want.download(), b = got.download();
    require(std::memcmp(a.data(), b.data(), a.size() * 4) == 0,
            "register forms: nvfp4 [" + std::to_string(n) + " x " + std::to_string(k) + "] at " + std::to_string(rows) +
                " rows differs from the reference tile kernel");
  }
  std::printf("register forms: the nvfp4 decode expert kernel is the tile kernel's chain at every width, bit for bit\n");

  // MXFP8: the register form reads the checkpoint's exponent byte per row
  // and 32 codes, the tile kernel the F32 scale the loader derives from it.
  // One-node gate / up and down, and the two- and four-node down widths.
  for (const Shape base : {Shape{2304, 2304, 0}, Shape{2304, 1152, 0}, Shape{2304, 576, 0}, Shape{2304, 288, 0}}) {
    const int n = base.n, k = base.k, cols = k / 32;
    std::vector<uint8_t> pay(static_cast<size_t>(E) * n * k), exps(static_cast<size_t>(E) * n * cols);
    for (auto& b : pay) {
      b = static_cast<uint8_t>(rng.next() & 0xFF);
      if ((b & 0x7F) == 0x7F) b ^= 1;  // no NaN codes
    }
    // Exponents around one, and one in sixteen anywhere the loader accepts (0 to 254).
    for (auto& b : exps) {
      const uint64_t r = rng.next();
      b = (r & 15) == 0 ? static_cast<uint8_t>((r >> 8) % 255) : static_cast<uint8_t>(119 + (r >> 8) % 6);
    }
    std::vector<float> scl(exps.size());
    for (size_t i = 0; i < exps.size(); ++i) scl[i] = std::ldexp(1.0f, static_cast<int>(exps[i]) - 127);
    Dev<uint8_t> dpay(pay), dexps(exps);
    Dev<float> dscl(scl);
    std::vector<dgpp::MoeExpertView> views(static_cast<size_t>(E) * 3);
    for (int e = 0; e < E; ++e)
      for (int which = 0; which < 3; ++which) {
        dgpp::MoeExpertView v{dpay.p + static_cast<size_t>(e) * n * k, dscl.p + static_cast<size_t>(e) * n * cols, nullptr,
                              nullptr, 0, 5};
        v.fp8_exponents = dexps.p + static_cast<size_t>(e) * n * cols;
        views[static_cast<size_t>(e) * 3 + which] = v;
      }
    Dev<dgpp::MoeExpertView> dviews(views);
    for (const int rows : {1, 8, 24, 40}) {
      const auto segs = segments_of(rows);
      Dev<dgpp::MoeSegment> dsegs(segs);
      std::vector<uint16_t> act(static_cast<size_t>(rows) * k);
      for (auto& v : act) v = float_to_bf16_bits(rng.normal3());
      Dev<uint16_t> dact(act);
      const int max_rows = segs[0].rows;
      require(dgpp::moe_grouped_mma_fp8_reg_accepts(dact.p, static_cast<size_t>(k), max_rows, k),
              "register forms: the mxfp8 form declines [" + std::to_string(n) + " x " + std::to_string(k) + "]");
      Dev<float> want(static_cast<size_t>(rows) * n), got(static_cast<size_t>(rows) * n);
      dgpp::launch_moe_grouped_mma_f32(dact.p, static_cast<size_t>(k), dsegs.p, static_cast<int>(segs.size()), max_rows, 0,
                                       dviews.p, 2, want.p, static_cast<size_t>(n), n, k, nullptr);
      dgpp::launch_moe_grouped_mma_fp8_reg_f32(dact.p, static_cast<size_t>(k), dsegs.p, static_cast<int>(segs.size()),
                                               max_rows, dviews.p, 2, got.p, static_cast<size_t>(n), n, k, nullptr);
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      const auto a = want.download(), b = got.download();
      require(std::memcmp(a.data(), b.data(), a.size() * 4) == 0,
              "register forms: mxfp8 [" + std::to_string(n) + " x " + std::to_string(k) + "] at " + std::to_string(rows) +
                  " rows differs from the tile kernel");
    }
  }
  std::printf("register forms: the mxfp8 decode expert kernel on exponent bytes is the tile kernel on F32 scales, bit for bit\n");
}

void test_device_copy() {
  constexpr size_t kVocab = 200058, kRows = 8;
  std::vector<float> src(kVocab * kRows), dst(kVocab * kRows, -7.0f), got(kVocab * kRows);
  for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i % 65521) * 0.25f - 3.0f;
  float *d_src = nullptr, *d_dst = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&d_src, src.size() * sizeof(float)));
  DGPP_CUDA_OK(cudaMalloc(&d_dst, dst.size() * sizeof(float)));
  DGPP_CUDA_OK(cudaMemcpy(d_src, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(d_dst, dst.data(), dst.size() * sizeof(float), cudaMemcpyHostToDevice));
  const size_t first_src = 1, first_dst = 3, rows = 3;
  dgpp::device_copy(d_dst + first_dst * kVocab, d_src + first_src * kVocab, rows * kVocab * sizeof(float), nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  DGPP_CUDA_OK(cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < got.size(); ++i) {
    const bool inside = i >= first_dst * kVocab && i < (first_dst + rows) * kVocab;
    const float want = inside ? src[i - first_dst * kVocab + first_src * kVocab] : -7.0f;
    require(got[i] == want, "device copy: value " + std::to_string(i) + (inside ? " was not copied" : " was overwritten"));
  }
  // Bytes: 1,001 of them from byte 3 of the source to byte 5 of the target.
  std::vector<uint8_t> before(4096), after(4096);
  DGPP_CUDA_OK(cudaMemcpy(before.data(), d_dst, before.size(), cudaMemcpyDeviceToHost));
  dgpp::device_copy(reinterpret_cast<uint8_t*>(d_dst) + 5, reinterpret_cast<const uint8_t*>(d_src) + 3, 1001, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  DGPP_CUDA_OK(cudaMemcpy(after.data(), d_dst, after.size(), cudaMemcpyDeviceToHost));
  const auto* raw = reinterpret_cast<const uint8_t*>(src.data());
  for (size_t i = 0; i < after.size(); ++i) {
    const bool inside = i >= 5 && i < 5 + 1001;
    require(after[i] == (inside ? raw[i - 5 + 3] : before[i]), "device copy: byte " + std::to_string(i));
  }
  cudaFree(d_src);
  cudaFree(d_dst);
  std::printf("device copy: word and byte spans off the 16-byte grid, neighbours untouched\n");
}

// Padding rows read no experts: with the rows' positions given, the segment
// builder leaves a padding token in no expert's row list, an expert only
// padding tokens selected has no rows, the live tokens' slots are listed as
// without positions, and the padding slots take the gathered rows behind
// the lists, one each, so no two slots share a row.
void test_padding_segments() {
  constexpr int kTokens = 12, kTopK = 8, kExperts = 128, kRouted = kTokens * kTopK;
  const std::vector<int64_t> pos = {-1, -1, 40, 41, -1, 90, -1, -1, 7, -1, -1, -1};
  std::vector<int32_t> ids(kRouted), rows(kRouted + kTokens), slot_row(kRouted);
  for (int t = 0; t < kTokens; ++t)
    for (int j = 0; j < kTopK; ++j)
      // Distinct experts within a token. Padding tokens alone select 120..127.
      ids[t * kTopK + j] = pos[t] >= 0 ? (t * 11 + j * 13) % 120 : 120 + j;
  int64_t* d_pos = nullptr;
  int32_t *d_ids = nullptr, *d_rows = nullptr, *d_slot_row = nullptr;
  dgpp::MoeSegment* d_segs = nullptr;
  DGPP_CUDA_OK(cudaMalloc(&d_pos, pos.size() * sizeof(int64_t)));
  DGPP_CUDA_OK(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)));
  DGPP_CUDA_OK(cudaMalloc(&d_rows, rows.size() * sizeof(int32_t)));
  DGPP_CUDA_OK(cudaMalloc(&d_slot_row, slot_row.size() * sizeof(int32_t)));
  DGPP_CUDA_OK(cudaMalloc(&d_segs, (kExperts + 1) * sizeof(dgpp::MoeSegment)));
  DGPP_CUDA_OK(cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  DGPP_CUDA_OK(cudaMemset(d_rows, 0xFF, rows.size() * sizeof(int32_t)));
  DGPP_CUDA_OK(cudaMemset(d_slot_row, 0xFF, slot_row.size() * sizeof(int32_t)));
  dgpp::launch_moe_segment(d_ids, kTokens, kTopK, kExperts, d_rows, d_slot_row, d_segs, nullptr, d_pos);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  std::vector<dgpp::MoeSegment> segs(kExperts + 1);
  DGPP_CUDA_OK(cudaMemcpy(rows.data(), d_rows, rows.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  DGPP_CUDA_OK(cudaMemcpy(slot_row.data(), d_slot_row, slot_row.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  DGPP_CUDA_OK(cudaMemcpy(segs.data(), d_segs, segs.size() * sizeof(dgpp::MoeSegment), cudaMemcpyDeviceToHost));
  int live_slots = 0;
  for (int t = 0; t < kTokens; ++t) live_slots += pos[t] >= 0 ? kTopK : 0;
  int listed = 0;
  for (int e = 0; e < kExperts; ++e) {
    require(segs[e].row0 == listed && segs[e].expert == e, "padding segments: the experts' row lists are not contiguous");
    if (e >= 120) require(segs[e].rows == 0, "padding segments: an expert only padding tokens selected has rows");
    for (int r = segs[e].row0; r < segs[e].row0 + segs[e].rows; ++r)
      require(pos[rows[r]] >= 0, "padding segments: an expert's row list holds a padding token");
    listed += segs[e].rows;
  }
  require(listed == live_slots, "padding segments: the experts list every live slot once");
  std::vector<int> seen(kRouted, 0);
  for (int i = 0; i < kRouted; ++i) {
    const int r = slot_row[i], t = i / kTopK;
    if (pos[t] >= 0) {
      require(r >= 0 && r < listed && rows[r] == t, "padding segments: a live slot names no gathered row of its token");
      const dgpp::MoeSegment& seg = segs[ids[i]];
      require(r >= seg.row0 && r < seg.row0 + seg.rows, "padding segments: a live slot sits outside its expert's rows");
    } else {
      require(r >= listed && r < kRouted && rows[r] == t, "padding segments: a padding slot names no row of its token behind the lists");
    }
    require(++seen[r] == 1, "padding segments: two slots share a gathered row");
  }
  for (int r = 0; r < kRouted; ++r) require(seen[r] == 1, "padding segments: a gathered row belongs to no slot");
  for (int t = 0; t < kTokens; ++t) require(rows[kRouted + t] == t, "padding segments: the shared rows moved");
  // The compact shared segment uses the same fixed base. Only its live
  // prefix is launched and the whole shared mapping is a permutation.
  dgpp::launch_moe_segment(d_ids, kTokens, kTopK, kExperts, d_rows, d_slot_row, d_segs, nullptr, d_pos, true);
  DGPP_CUDA_OK(cudaMemcpy(rows.data(), d_rows, rows.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  DGPP_CUDA_OK(cudaMemcpy(segs.data(), d_segs, segs.size() * sizeof(dgpp::MoeSegment), cudaMemcpyDeviceToHost));
  require(segs.back().row0 == kRouted && segs.back().rows == live_slots / kTopK,
          "compact shared segment includes closed rows");
  int live = kRouted, closed = kRouted + segs.back().rows;
  for (int t = 0; t < kTokens; ++t)
    require(rows[pos[t] >= 0 ? live++ : closed++] == t, "shared segment lost its stable row mapping");
  // Without positions every slot is listed, the padding tokens' included.
  dgpp::launch_moe_segment(d_ids, kTokens, kTopK, kExperts, d_rows, d_slot_row, d_segs, nullptr);
  DGPP_CUDA_OK(cudaDeviceSynchronize());
  DGPP_CUDA_OK(cudaMemcpy(segs.data(), d_segs, segs.size() * sizeof(dgpp::MoeSegment), cudaMemcpyDeviceToHost));
  int all = 0;
  for (int e = 0; e < kExperts; ++e) all += segs[e].rows;
  require(all == kRouted, "padding segments: without positions every slot is listed");
  cudaFree(d_pos);
  cudaFree(d_ids);
  cudaFree(d_rows);
  cudaFree(d_slot_row);
  cudaFree(d_segs);
  std::printf("[ OK ] padding rows are in no expert's row list\n");
}

// ---- the route tables ---------------------------------------------------------------------
// A decode pass's one-launch route tables against the launches they stand
// for (the segment builder, the slot rows and the compaction of the segments
// that hold rows): every table entry, with every token live and with padding
// rows among the live ones, from one token to the form's limit of 64.
void test_route_tables() {
  constexpr int kTopK = 8, kExperts = 128;
  for (int tokens : {1, 7, 8, 15, 16, 33, 64, 65, 257}) {
    for (int padded = 0; padded < 2; ++padded) {
      const int routed = tokens * kTopK, segments = std::min(kExperts, routed);
      std::vector<int64_t> pos(static_cast<size_t>(tokens));
      for (int t = 0; t < tokens; ++t) pos[static_cast<size_t>(t)] = (t % 5 == 1 || t == tokens - 1) ? -1 : 100 + t;
      std::vector<int32_t> ids(static_cast<size_t>(routed));
      for (int t = 0; t < tokens; ++t)
        for (int j = 0; j < kTopK; ++j)
          ids[static_cast<size_t>(t * kTopK + j)] = (t * 11 + j * 13 + tokens) % kExperts;  // distinct within a token
      Dev<int64_t> d_pos(pos);
      Dev<int32_t> d_ids(ids);
      const int64_t* positions = padded ? d_pos.p : nullptr;
      const size_t n_rows = static_cast<size_t>(routed + tokens), n_slots = static_cast<size_t>(routed);
      Dev<int32_t> a_rows(n_rows), a_slot_row(n_slots), a_row_slot(n_slots), b_rows(n_rows), b_slot_row(n_slots),
          b_row_slot(n_slots);
      Dev<dgpp::MoeSegment> a_segs(kExperts + 1), a_compact(kExperts), b_segs(kExperts + 1), b_compact(kExperts);
      // The same fill on both sides: an entry neither form writes compares equal.
      for (Dev<int32_t>* d : {&a_rows, &a_slot_row, &a_row_slot, &b_rows, &b_slot_row, &b_row_slot})
        DGPP_CUDA_OK(cudaMemset(d->p, 0xEE, d->n * sizeof(int32_t)));
      for (Dev<dgpp::MoeSegment>* d : {&a_segs, &a_compact, &b_segs, &b_compact})
        DGPP_CUDA_OK(cudaMemset(d->p, 0xEE, d->n * sizeof(dgpp::MoeSegment)));
      dgpp::launch_moe_segment(d_ids.p, tokens, kTopK, kExperts, a_rows.p, a_slot_row.p, a_segs.p, nullptr, positions);
      dgpp::moe_invert_slot_rows(a_slot_row.p, routed, a_row_slot.p, nullptr);
      if (segments < kExperts) dgpp::compact_moe_segments(a_segs.p, a_compact.p, kExperts, segments, nullptr);
      require(dgpp::moe_route_tables_single_block(tokens, kTopK, kExperts) == (tokens <= 64), "route table dispatch");
      dgpp::build_moe_route_tables(d_ids.p, tokens, kTopK, kExperts, positions, b_rows.p, b_slot_row.p, b_row_slot.p, b_segs.p,
                              segments < kExperts ? b_compact.p : nullptr, segments, nullptr);
      DGPP_CUDA_OK(cudaDeviceSynchronize());
      const auto same = [](const auto& a, const auto& b) {
        const auto ha = a.download(), hb = b.download();
        return std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(ha[0])) == 0;
      };
      const std::string tag = " at " + std::to_string(tokens) + " tokens" + (padded ? " with padding rows" : "");
      require(same(a_segs, b_segs), "route tables: the segments differ" + tag);
      require(same(a_rows, b_rows), "route tables: the gathered rows differ" + tag);
      require(same(a_slot_row, b_slot_row), "route tables: the slots' rows differ" + tag);
      require(same(a_row_slot, b_row_slot), "route tables: the rows' slots differ" + tag);
      require(same(a_compact, b_compact), "route tables: the compact segments differ" + tag);
    }
  }
  require(!dgpp::moe_route_tables_single_block(65, kTopK, kExperts) && !dgpp::moe_route_tables_single_block(8, kTopK, 257),
          "route tables: a shape past the one-block form is accepted");
  std::printf("[ OK ] the one-launch route tables are the separate launches' tables\n");
}

// ---- loop guidance --------------------------------------------------------------------
// The guided logits against the host statement, bit for bit, each row at
// its own request's strength (0 leaves a row untouched, -1 returns the
// earlier logit).
void test_loop_guidance() {
  const int kRows = 6, kRequests = 4;
  const int64_t kVocab = 4099;  // not a multiple of the kernel's threads
  Rng rng(29);
  std::vector<float> z(static_cast<size_t>(kRows) * kVocab), zr(z.size());
  for (int r = 0; r < kRows; ++r)
    for (int64_t v = 0; v < kVocab; ++v) {
      const size_t i = static_cast<size_t>(r) * kVocab + v;
      // Row 0 is close to uniform, row 1 has one dominant token, row 2 a tie
      // of two, the others a spread.
      float value = 6.0f * rng.normal3();
      if (r == 0) value = 0.01f * rng.unit();
      if (r == 1 && v == 17) value = 25.0f;
      if (r == 2 && (v == 5 || v == 4000)) value = 20.0f;
      z[i] = value;
      zr[i] = value + 2.0f * rng.normal3();
    }
  // Rows 0 to 5 belong to requests 0, 1, 2, 3, 1 and one outside the table.
  const std::vector<int32_t> row_request = {0, 1, 2, 3, 1, 9};
  const std::vector<float> strength = {0.0f, -1.0f, 0.3f, 1.0f};
  const auto row_strength = [&](int r) {
    const int q = row_request[static_cast<size_t>(r)];
    return q >= 0 && q < kRequests ? strength[static_cast<size_t>(q)] : 0.0f;
  };
  Dev<int32_t> d_request(row_request);
  Dev<float> d_strength(strength);
  {
    Dev<float> d_z(z), d_ref(zr);
    dgpp::ink2_logits_guide(d_z.p, d_ref.p, kRows, kVocab, d_request.p, d_strength.p, kRequests, nullptr);
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    const std::vector<float> got = d_z.download();
    for (int r = 0; r < kRows; ++r) {
      const float w = row_strength(r);
      for (int64_t v = 0; v < kVocab; ++v) {
        const size_t i = static_cast<size_t>(r) * kVocab + v;
        const float want = w == 0.0f ? z[i] : dgpp::ink2_guided_value_host(w, z[i], zr[i]);
        require(std::memcmp(&got[i], &want, 4) == 0, "loop guidance: a guided logit differs from the host statement");
        if (w == -1.0f) require(std::memcmp(&got[i], &zr[i], 4) == 0, "loop guidance: strength -1 is not the earlier logit");
      }
    }
  }
  std::printf("[ OK ] loop guidance: every row at its own request's strength\n");
}

int main(int argc, char** argv) {
  try {
    std::string dump;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--dump-quant" && i + 1 < argc) dump = argv[++i];
      else throw std::runtime_error("unknown argument " + a);
    }
    test_quantizers(dump);
    test_quantizer_forms();
    test_convolution();
    test_snapshot();
    test_mix();
    test_blend_group();
    test_mix_forms();
    test_controller_forms();
    test_rank_wide();
    test_mix_wide_rows();
    test_ring_store_rows();
    test_expert_register_forms();
    test_device_copy();
    test_padding_segments();
    test_route_tables();
    test_loop_guidance();
    std::printf("inkling2 kernels: PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "inkling2_kernels_test: %s\n", e.what());
    return 1;
  }
}
