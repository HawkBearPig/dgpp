// Check real GLM v2 projections against independent disk-plane dot
// products. Cycle >128 MiB of device weights to avoid warm L2 timings.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <vector>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/dsa.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernels/glm_projection.hpp"
#include "kernels/kernels.hpp"
#include "loaders/safetensors.hpp"
#include "models/glm_dsa/projection.hpp"

namespace {
using namespace dgpp;
template <class T>
struct Buffer {
  T* p = nullptr;
  explicit Buffer(size_t n) { DGPP_CUDA_OK(cudaMalloc(&p, n * sizeof(T))); }
  Buffer(const Buffer&) = delete;
  ~Buffer() { cudaFree(p); }
  void upload(const T* ptr, size_t n) {
    DGPP_CUDA_OK(cudaMemcpy(p, ptr, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> read(size_t n) const {
    std::vector<T> result(n);
    DGPP_CUDA_OK(cudaMemcpy(result.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return result;
  }
};

void check_quarters(bool exl) {
  const int width = 2624, part = exl ? 768 : width / 4;
  Buffer<uint16_t> input(8 * width), packed(8 * 4 * part), w(2048), a(8 * width), b(8 * width);
  std::vector<uint16_t> x(8 * width), quarters(8 * 4 * part);
  for (size_t i = 0; i < x.size(); ++i) x[i] = float_to_bf16_bits(std::sin(i * .019));
  input.upload(x.data(), x.size());
  w.upload(x.data(), 2048);
  for (int m = 1; m <= 8; ++m) {
    for (int r = 0; r < m; ++r)
      for (int i = 0; i < width; ++i)
        quarters[exl && i >= 2048 ? (3*m+r)*part + i-2048 : (i / part * m + r) * part + i % part] = x[r * width + i];
    packed.upload(quarters.data(), m * 4 * part);
    dsa_fused_qkv_rmsnorm(input.p, a.p, a.p + m * 2048, 2048, 512, m, w.p, w.p, 1e-5f, nullptr, width);
    dsa_glm_quarter_norm(packed.p, b.p, b.p + m * 2048, m, w.p, w.p, 1e-5f, nullptr, exl);
    if (a.read(m * 2560) != b.read(m * 2560)) throw std::runtime_error("quarter norm mismatch");
  }
}

// Read a single TP4 projection from the Xylolabs loop. Test each
// projection against the double oracle on one complete output block.
void measure_exl(const SafetensorsFile& file, const std::string& key, int n, int k) {
  const std::string p = "model.language_model.layers.26." + key;
  const auto& t = file.at(p + ".trellis");
  if (t.shape.size() != 3 || t.shape[2] != 96 || t.shape[0]*16 < k || t.shape[1]*16 < n ||
      t.dtype != DType::I16) throw std::runtime_error("invalid EXL3 trellis");
  Exl3HostMatrix host;
  host.bits = 6;
  host.rows = n;
  host.cols = k;
  host.tiles.resize(size_t(n)*k*6/8);
  exl3_retile(static_cast<const uint8_t*>(t.data), t.shape[0], t.shape[1], 6, 0, k/16, 0, n/16, host.tiles.data());
  auto scales = [&](const std::string& suffix, int len) {
    const auto& s = file.at(p + suffix);
    if (s.dtype != DType::F16 || s.nbytes() < len*2u) throw std::runtime_error("invalid EXL3 scales");
    auto ptr = static_cast<const uint16_t*>(s.data);
    return std::vector<uint16_t>(ptr, ptr + len);
  };
  host.suh = scales(".suh", k);
  host.svh = scales(".svh", n);
  // Rotate through at least 128 MiB of resident copies. Replaying a single
  // cached matrix overstates the bandwidth available to a full walk.
  const int copies = 1 + (128 << 20) / host.tiles.size();
  Buffer<uint8_t> tiles(host.tiles.size() * copies), workspace(exl3_gemm_ws_bytes_for(n, k));
  Buffer<uint16_t> suh(k), svh(n), input(k*8);
  Buffer<float> output(n*8);
  tiles.upload(host.tiles.data(), host.tiles.size());
  for (int i = 1; i < copies; ++i)
    DGPP_CUDA_OK(cudaMemcpy(tiles.p + i * host.tiles.size(), tiles.p, host.tiles.size(), cudaMemcpyDeviceToDevice));
  suh.upload(host.suh.data(), k);
  svh.upload(host.svh.data(), n);
  Exl3Matrix w{tiles.p, suh.p, svh.p, n, k, 6};
  std::vector<uint16_t> x(k*8);
  for (int j = 0; j < k*8; ++j) x[j] = float_to_bf16_bits(std::cos(j*.033) + std::sin(j*.049));
  input.upload(x.data(), x.size());
  auto bytes = exl3_gemm_ws_bytes_for(n, k);
  DGPP_CUDA_OK(cudaMemset(workspace.p, 0, bytes));
  auto run = [&](int rows, int j = 0) {
    w.tiles = tiles.p + (j % copies) * host.tiles.size();
    launch_exl3_gemm_f32(input.p, k, w, output.p, rows, n, k, n, nullptr, workspace.p, bytes);
  };
  run(8);
  auto got = output.read(8*n);
  const auto slice = exl3_host_rows_slice(host, 0, 128);
  const auto inner = exl3_inner_weights(slice);
  double diff = 0, norm = 0;
  for (int r = 0; r < 8; ++r) {
    std::vector<double> ref;
    exl3_oracle_row(slice, inner, x.data() + r*k, ref);
    for (int i = 0; i < 128; ++i) {
      diff += std::pow(got[r*n+i] - ref[i], 2);
      norm += ref[i] * ref[i];
    }
  }
  if (!(norm > 0 && diff < norm * 1.e-8)) throw std::runtime_error(key + " EXL3 oracle mismatch");
  cudaEvent_t start, end;
  DGPP_CUDA_OK(cudaEventCreate(&start));
  DGPP_CUDA_OK(cudaEventCreate(&end));
  for (int m : {1,2,4,6,8}) {
    run(m);
    auto prefix = output.read(m*n);
    if (!std::equal(prefix.begin(), prefix.end(), got.begin())) throw std::runtime_error("EXL3 row mismatch");
    DGPP_CUDA_OK(cudaEventRecord(start));
    for (int j = 0; j < 100; ++j) run(m, j);
    DGPP_CUDA_OK(cudaEventRecord(end));
    DGPP_CUDA_OK(cudaEventSynchronize(end));
    float ms;
    DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, end));
    printf("%s %dx%d rows=%d us=%.3f logical_GB/s=%.1f rel_l2=%.3g\n", key.c_str(), n, k, m,
           ms*10, host.tiles.size() / (ms*1.e4), sqrt(diff/norm));
  }
  if (key == "mlp.shared_experts.gate_proj" || key == "self_attn.q_b_proj") {
    Buffer<uint16_t> pair_y(n*8), pair_z(n*8);
    auto launch = [&](int m, int j, bool combined) {
      auto a = w, b = w;
      a.tiles = tiles.p + (2*j % copies) * host.tiles.size();
      b.tiles = tiles.p + ((2*j+1) % copies) * host.tiles.size();
      if (combined) {
        if (!launch_exl3_pair_bf16(input.p, a, b, pair_y.p, pair_z.p, m, nullptr, workspace.p, bytes))
          throw std::runtime_error("EXL3 pair declined");
      } else {
        launch_exl3_gemm_bf16(input.p, k, a, pair_y.p, m, n, k, n, nullptr, workspace.p, bytes);
        launch_exl3_gemm_bf16(input.p, k, b, pair_z.p, m, n, k, n, nullptr, workspace.p, bytes);
      }
    };
    for (int m : {1, 4, 8}) {
      launch(m, 0, false);
      auto y = pair_y.read(m*n), z = pair_z.read(m*n);
      launch(m, 0, true);
      if (y != pair_y.read(m*n) || z != pair_z.read(m*n))
        throw std::runtime_error("EXL3 pair mismatch");
      for (bool combined : {false, true}) {
        DGPP_CUDA_OK(cudaEventRecord(start));
        for (int j = 0; j < 100; ++j) launch(m, j, combined);
        DGPP_CUDA_OK(cudaEventRecord(end));
        DGPP_CUDA_OK(cudaEventSynchronize(end));
        float ms;
        DGPP_CUDA_OK(cudaEventElapsedTime(&ms, start, end));
        printf("%s pair rows=%d combined=%d us=%.3f\n", key.c_str(), m, int(combined), ms*10);
      }
    }
  }
  cudaEventDestroy(start);
  cudaEventDestroy(end);
}

void measure(const SafetensorsFile& file, const std::string& key, int n, int k) {
  const auto prefix = "model.language_model.layers.26." + key + ".weight";
  const auto& tensor = file.at(prefix + ".planes");
  const auto& s = file.at(prefix + ".scale");
  if (tensor.shape.size() != 4 || tensor.shape[0] < n || tensor.shape[1] < k / 128 ||
      tensor.shape[3] != 16 || tensor.dtype != DType::U8 || s.dtype != DType::F16 ||
      s.shape != std::vector<int64_t>{tensor.shape[0], tensor.shape[1]})
    throw std::runtime_error("projection shape");
  const int b = tensor.shape[2], stride = tensor.shape[1], groups = k / 128;
  const auto* planes = static_cast<const uint8_t*>(tensor.data);
  const auto* scales = static_cast<const uint16_t*>(s.data);
  GlmProjection w{nullptr, nullptr, n, k, b};
  size_t bytes = w.code_bytes() + w.scale_bytes();
  const int copies = int((128ull << 20) / bytes) + 1;
  std::vector<uint8_t> codes(w.code_bytes());
  std::vector<uint16_t> scale(n * groups);
  for (int r = 0; r < n; r++) {
    glm_pack_groups(codes.data() + r * groups * 128, planes + r * stride * 16 * b, groups, b);
    std::copy_n(scales + r * stride, groups, scale.data() + r * groups);
  }
  Buffer<uint8_t> dc(copies * codes.size());
  constexpr int width = kGlmProjectionRows;
  Buffer<uint16_t> ds(copies * scale.size()), dx(width * k), dy(width * n), dense(n * k);
  Buffer<float> rot(width * k);
  for (int j = 0; j < copies; j++) {
    DGPP_CUDA_OK(
        cudaMemcpy(dc.p + j * codes.size(), codes.data(), codes.size(), cudaMemcpyHostToDevice));
    DGPP_CUDA_OK(
        cudaMemcpy(ds.p + j * scale.size(), scale.data(), w.scale_bytes(), cudaMemcpyHostToDevice));
  }
  w.codes = dc.p;
  w.scales = ds.p;
  std::vector<uint16_t> x(width * k);
  for (int j = 0; j < width * k; j++)
    x[j] = float_to_bf16_bits(float(std::sin(j * 0.382) + std::cos(j * 0.037)));
  dx.upload(x.data(), x.size());
  glm_expand(w, dense.p, nullptr);
  auto mat = dense.read(n * k);
  // Independent sign and unnormalized Sylvester transform of the inputs.
  constexpr unsigned signs[] = {0x2e02373b, 0x1ddbace6, 0x2e0c9db9, 0x13af4e02};
  std::vector<double> xr(x.size());
  for (int i = 0; i < width * k; i += 128) {
    for (int c = 0; c < 128; c++)
      xr[i + c] = bf16_bits_to_float(x[i + c]) * ((signs[c / 32] >> (c % 32)) & 1 ? -1 : 1);
    for (int step = 1; step < 128; step *= 2)
      for (int j = 0; j < 128; j++)
        if (!(j & step)) {
          double a = xr[i + j], z = xr[i + j + step];
          xr[i + j] = a + z;
          xr[i + j + step] = a - z;
        }
  }
  glm_project(w, dx.p, dy.p, width, rot.p, nullptr);
  auto y = dy.read(width * n);
  double ref2 = 0, err2 = 0, bridge2 = 0;
  for (int r = 0; r < n; r += std::max(1, n / 128)) {
    double ref[width] = {}, baseline[width] = {};
    for (int j = 0; j < k; j++) {
      int code = 1 - (1 << (b - 1));
      for (int bit = 0; bit < b; bit++)
        code += ((planes[((r * stride + j / 128) * b + bit) * 16 + (j % 128) / 8] >> (j % 8)) & 1)
                << bit;
      double val = code * fp16_bits_to_float(scales[r * stride + j / 128]) / std::sqrt(128.);
      for (int m = 0; m < width; m++) {
        ref[m] += xr[m * k + j] * val;
        baseline[m] +=
            double(bf16_bits_to_float(x[m * k + j])) * bf16_bits_to_float(mat[r * k + j]);
      }
    }
    for (int m = 0; m < width; m++) {
      double actual = bf16_bits_to_float(y[m * n + r]);
      ref2 += ref[m] * ref[m];
      err2 += std::pow(actual - ref[m], 2);
      bridge2 += std::pow(actual - baseline[m], 2);
    }
  }
  if (!(ref2 > 0 && err2 / ref2 < 0.000025 && bridge2 / ref2 < 0.0001))
    throw std::runtime_error("projection mismatch " + key);
  cudaEvent_t a, z;
  DGPP_CUDA_OK(cudaEventCreate(&a));
  DGPP_CUDA_OK(cudaEventCreate(&z));
  for (int m = 1; m <= width; m++) {
    glm_project(w, dx.p, dy.p, m, rot.p, nullptr);
    auto got = dy.read(m * n);
    if (!std::equal(got.begin(), got.end(), y.begin())) throw std::runtime_error("row dependence");
    if (key == "mlp.shared_experts.gate_proj") {
      // Shift the second view by one row into the next identical copy.
      // This exercises distinct gate/up data and the wrap at the final row.
      auto up = w;
      up.codes += k;
      up.scales += k / 128;
      Buffer<uint16_t> u(m * n), ref(m * n);
      glm_project(up, dx.p, u.p, m, rot.p, nullptr);
      swiglu_limit_bf16(dy.p, u.p, ref.p, m * n, std::numeric_limits<float>::infinity(), nullptr);
      glm_project(w, dx.p, dy.p, m, rot.p, nullptr, &up);
      if (ref.read(m * n) != dy.read(m * n)) throw std::runtime_error("fused gate/up mismatch");
    }
    std::array<float, 7> times;
    int count = copies * 3;
    for (auto& t : times) {
      DGPP_CUDA_OK(cudaEventRecord(a));
      for (int j = 0; j < count; j++) {
        GlmProjection view = w;
        view.codes += j % copies * codes.size();
        view.scales += j % copies * scale.size();
        glm_project(view, dx.p, dy.p, m, rot.p, nullptr);
      }
      DGPP_CUDA_OK(cudaEventRecord(z));
      DGPP_CUDA_OK(cudaEventSynchronize(z));
      DGPP_CUDA_OK(cudaEventElapsedTime(&t, a, z));
      t *= 1000.f / count;
    }
    std::sort(times.begin(), times.end());
    printf(
        "%s n=%d k=%d bits=%d rows=%d rel_l2=%.5g vs_expanded=%.5g median_us=%.2f "
        "effective_GB_s=%.1f\n",
        key.c_str(), n, k, b, m, sqrt(err2 / ref2), sqrt(bridge2 / ref2), times[3],
        bytes / 1000. / times[3]);
  }
  if (key == "self_attn.o_proj")
    for (int bits : {6, 5, 4}) {
      // Restore the original codes and scales before each fit.
      dc.upload(codes.data(), codes.size());
      ds.upload(scale.data(), scale.size());
      w.storage = 8;
      glm_pack_output(w, bits, dense.p, nullptr);
      w.storage = bits;
      glm_expand(w, dense.p, nullptr);
      auto compact = dense.read(n * k);
      glm_project(w, dx.p, dy.p, width, rot.p, nullptr);
      const auto actual = dy.read(width * n);
      double norm = 0, rounding = 0, loss = 0;
      for (int i = 0; i < width * n; ++i) {
        double reference = 0;
        for (int j = 0; j < k; ++j)
          reference += double(bf16_bits_to_float(x[(i / n) * k + j])) *
                       bf16_bits_to_float(compact[(i % n) * k + j]);
        double value = bf16_bits_to_float(actual[i]);
        norm += reference * reference;
        rounding += std::pow(reference - value, 2);
        loss += std::pow(value - bf16_bits_to_float(y[i]), 2);
      }
      if (!(norm > 0 && rounding < norm * 0.0001 && loss < norm * 0.05))
        throw std::runtime_error("compact projection mismatch");
      if (bits == 6 && (mat != compact || y != actual))
        throw std::runtime_error("O6 changed the original projection");
      printf("O%d rel_l2_vs_expanded=%.5g rel_l2_vs_checkpoint=%.5g\n", bits, sqrt(rounding / norm),
             sqrt(loss / norm));
    }
  cudaEventDestroy(a);
  cudaEventDestroy(z);
}
}  // namespace
int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("usage: glm_loop_projection_check SNAPSHOT");
  check_quarters(false);
  check_quarters(true);
  const auto xy = std::filesystem::path(argv[1]) / "model-00028-of-00082.safetensors";
  if (std::filesystem::exists(xy)) {
    auto f = dgpp::SafetensorsFile::open(xy.string());
    measure_exl(*f, "self_attn.q_a_proj", 768, 6144);
    measure_exl(*f, "self_attn.kv_a_proj_with_mqa", 640, 6144);
    measure_exl(*f, "self_attn.q_b_proj", 4096, 2048);
    measure_exl(*f, "self_attn.o_proj", 6144, 4096);
    measure_exl(*f, "self_attn.indexer.wq_b", 4096, 2048);
    measure_exl(*f, "mlp.shared_experts.gate_proj", 512, 6144);
    measure_exl(*f, "mlp.shared_experts.down_proj", 6144, 512);
    return 0;
  }
  auto file = dgpp::SafetensorsFile::open(
      (std::filesystem::path(argv[1]) / "projection-26.safetensors").string());
  measure(*file, "self_attn.q_a_proj", 2048, 6144);
  measure(*file, "self_attn.q_b_proj", 4096, 2048);
  measure(*file, "self_attn.o_proj", 6144, 4096);
  measure(*file, "mlp.shared_experts.gate_proj", 512, 6144);
  measure(*file, "mlp.shared_experts.down_proj", 6144, 512);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
