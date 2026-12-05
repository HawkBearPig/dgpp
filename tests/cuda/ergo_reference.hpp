#pragma once
// A host reference of Amazon Ergo's forward for the tests, written from the
// release's Transformers implementation (transformers 5.25,
// models/ergo/modeling_ergo.py), one layer at a time on an fp32 residual
// stream in double arithmetic with the reference's rounding points:
//
//   every Linear's output rounds to bf16 (the branches are bf16); the norms
//   run on float values and round to bf16 where they feed a branch; the
//   router's logits are bf16 x bf16 products accumulated unrounded; the
//   routing weights round to bf16; each route's row is normalized, scaled
//   and rounded to bf16 before the weighted sum, which rounds once; the
//   residual gate mixes in fp32.
//
// An EXL3 projection runs the format's own chain on decoded tiles (the
// strict oracle of models/exl3_matrix.hpp: the activation row rotated and
// rounded to fp16 once, exact products in double), so a projection differs
// from the kernels' by their fp32 accumulation order and the rare bf16
// rounding that flips. The attention differs by more: the kernels round
// each unnormalized probability to bf16 before the value sum, the release
// rounds the normalized one, and this reference rounds neither.
//
// A layer is checked in its two halves, TEACHER-FORCED: each half runs on
// the engine's own input state, and the MoE half takes the engine's routes,
// having verified them against its own scores up to a near-tie margin.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/dtypes.hpp"
#include "loaders/safetensors.hpp"
#include "models/ergo/binding.hpp"
#include "models/ergo/config.hpp"
#include "models/exl3_matrix.hpp"

namespace ergoref {

using dgpp::ErgoConfig;

inline double bf16(double v) {
  return static_cast<double>(dgpp::bf16_bits_to_float(dgpp::float_to_bf16_bits(static_cast<float>(v))));
}

// One EXL3 matrix under the format's own chain (models/exl3_matrix.hpp's
// strict oracle): the bf16 input row times suh, the 128-point rotation and
// ONE rounding to fp16, exact products with the fp16 codebook values summed
// in double, the output rotation and svh in double. A correct kernel
// differs from it by its fp32 accumulation and rotation order only.
struct Mat {
  int64_t rows = 0, cols = 0;
  dgpp::Exl3HostMatrix m;
  std::vector<double> inner;
  // y[rows] = W x[cols], x holding bf16 values.
  void apply(const double* x, double* y) const {
    std::vector<uint16_t> bits(static_cast<size_t>(cols));
    for (int64_t k = 0; k < cols; ++k) bits[static_cast<size_t>(k)] = dgpp::float_to_bf16_bits(static_cast<float>(x[k]));
    std::vector<double> out;
    dgpp::exl3_oracle_row(m, inner, bits.data(), out);
    std::copy(out.begin(), out.end(), y);
  }
};

class Checkpoint {
 public:
  explicit Checkpoint(const std::string& dir) {
    namespace fs = std::filesystem;
    for (const auto& entry : fs::directory_iterator(dir))
      if (entry.path().extension() == ".safetensors") {
        auto f = dgpp::SafetensorsFile::open(entry.path().string());
        f->for_each([&](const dgpp::TensorInfo& t) { tensors_[t.name] = &t; });
        files_.push_back(std::move(f));
      }
  }
  const dgpp::TensorInfo& at(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("reference: tensor missing: " + name);
    return *it->second;
  }
  std::vector<double> f32(const std::string& name) const {
    const dgpp::TensorInfo& t = at(name);
    if (t.dtype != dgpp::DType::F32) throw std::runtime_error("reference: not F32: " + name);
    std::vector<double> out(t.numel());
    for (size_t i = 0; i < out.size(); ++i) {
      float v;
      std::memcpy(&v, static_cast<const uint8_t*>(t.data) + i * 4, 4);
      out[i] = v;
    }
    return out;
  }
  std::vector<double> bf16_tensor(const std::string& name) const {
    const dgpp::TensorInfo& t = at(name);
    if (t.dtype != dgpp::DType::BF16) throw std::runtime_error("reference: not BF16: " + name);
    std::vector<double> out(t.numel());
    for (size_t i = 0; i < out.size(); ++i) {
      uint16_t b;
      std::memcpy(&b, static_cast<const uint8_t*>(t.data) + i * 2, 2);
      out[i] = dgpp::bf16_bits_to_float(b);
    }
    return out;
  }
  // The EXL3 quadruple `base` as its dense weight [N, K].
  Mat exl3(const std::string& base) const {
    const dgpp::TensorInfo& tt = at(base + ".trellis");
    const dgpp::TensorInfo& ts = at(base + ".suh");
    const dgpp::TensorInfo& tv = at(base + ".svh");
    const int64_t kt = tt.shape[0], nt = tt.shape[1];
    dgpp::Exl3HostMatrix m;
    m.cols = kt * dgpp::kExl3Tile;
    m.rows = nt * dgpp::kExl3Tile;
    m.bits = static_cast<int>(tt.shape[2] / dgpp::kExl3Tile);
    m.tiles.resize(static_cast<size_t>(kt) * nt * dgpp::exl3_tile_bytes(m.bits));
    dgpp::exl3_retile(static_cast<const uint8_t*>(tt.data), kt, nt, m.bits, 0, kt, 0, nt, m.tiles.data());
    m.suh.resize(static_cast<size_t>(m.cols));
    m.svh.resize(static_cast<size_t>(m.rows));
    std::memcpy(m.suh.data(), ts.data, m.suh.size() * 2);
    std::memcpy(m.svh.data(), tv.data, m.svh.size() * 2);
    Mat out;
    out.rows = m.rows;
    out.cols = m.cols;
    out.inner = dgpp::exl3_inner_weights(m);
    out.m = std::move(m);
    return out;
  }

 private:
  std::vector<std::unique_ptr<dgpp::SafetensorsFile>> files_;
  std::map<std::string, const dgpp::TensorInfo*> tensors_;
};

// x * rsqrt(mean(x^2) + eps) * w over `n` values.
inline void rms_norm(const double* x, const double* w, int n, double eps, double* out) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const double r = 1.0 / std::sqrt(ss / n + eps);
  for (int i = 0; i < n; ++i) out[i] = x[i] * r * (w ? w[i] : 1.0);
}

struct RouteCheck {
  int near_ties = 0;       // routes the reference's scores cannot separate from the engine's choice
  int mismatches = 0;      // routes outside the margin
  double max_weight_err = 0.0;
};

class Reference {
 public:
  Reference(const ErgoConfig& cfg, const std::string& dir) : cfg_(cfg), ck_(dir) {}

  std::vector<double> embed(const std::vector<int64_t>& tokens) const {
    const int H = cfg_.hidden_size;
    const dgpp::TensorInfo& t = ck_.at("tok_embeddings.weight");
    std::vector<double> h(tokens.size() * H);
    for (size_t r = 0; r < tokens.size(); ++r)
      for (int c = 0; c < H; ++c) {
        float v;
        std::memcpy(&v, static_cast<const uint8_t*>(t.data) + (static_cast<size_t>(tokens[r]) * H + c) * 4, 4);
        h[r * H + c] = v;
      }
    return h;
  }

  // One layer over T rows at positions 0 .. T - 1 of one request: h (fp32
  // values, [T, H]) in, the layer's output state out. `routes`: the
  // engine's ids [T, top_k] ascending and weights (a MoE layer), checked
  // against the reference's scores; `margin`: the score gap under which a
  // different choice is a tie.
  std::vector<double> layer(int l, const std::vector<double>& h_in, int T, const int32_t* route_ids,
                            const float* route_weights, double margin, RouteCheck* check) {
    return ffn_half(l, attention_half(l, h_in, T), T, route_ids, route_weights, margin, check);
  }

  // The attention half: h after the attention branch's gate.
  std::vector<double> attention_half(int l, const std::vector<double>& h_in, int T) {
    const int H = cfg_.hidden_size;
    const double eps = cfg_.rms_norm_eps;
    const std::string p = dgpp::ergo_layer_prefix(l);
    std::vector<double> h = h_in;
    {
      const auto w_in = ck_.f32(p + "attention_norm.weight");
      const auto w_post = ck_.f32(p + "post_attention_norm.weight");
      const auto qn = ck_.f32(p + "attention.q_norm.weight");
      const auto kn = ck_.f32(p + "attention.k_norm.weight");
      const Mat wqkv = ck_.exl3(p + "attention.wqkv");
      const Mat wo = ck_.exl3(p + "attention.wo");
      const int NH = cfg_.num_attention_heads, NK = cfg_.num_key_value_heads, D = cfg_.head_dim;
      const int hpk = NH / NK;
      const bool sliding = cfg_.is_sliding_layer(l);
      std::vector<double> q(static_cast<size_t>(T) * NH * D), k(static_cast<size_t>(T) * NK * D),
          v(static_cast<size_t>(T) * NK * D);
      std::vector<double> x(H), proj(static_cast<size_t>(wqkv.rows)), tmp(D);
      for (int t = 0; t < T; ++t) {
        rms_norm(h.data() + static_cast<size_t>(t) * H, w_in.data(), H, eps, x.data());
        for (auto& e : x) e = bf16(e);
        wqkv.apply(x.data(), proj.data());
        for (auto& e : proj) e = bf16(e);
        for (int head = 0; head < NH + 2 * NK; ++head) {
          double* src = proj.data() + static_cast<size_t>(head) * D;
          double* dst = head < NH ? q.data() + (static_cast<size_t>(t) * NH + head) * D
                        : head < NH + NK ? k.data() + (static_cast<size_t>(t) * NK + head - NH) * D
                                         : v.data() + (static_cast<size_t>(t) * NK + head - NH - NK) * D;
          if (head >= NH + NK) {
            std::copy(src, src + D, dst);
            continue;
          }
          rms_norm(src, head < NH ? qn.data() : kn.data(), D, eps, tmp.data());
          for (int i = 0; i < D; ++i) tmp[i] = bf16(tmp[i]);
          if (sliding) {
            for (int i = 0; i < D / 2; ++i) {
              const float inv_freq = rope_inv_freq(i);
              const double angle = static_cast<double>(t) * static_cast<double>(inv_freq);
              const double c = static_cast<float>(std::cos(angle)), s = static_cast<float>(std::sin(angle));
              const double a = tmp[2 * i], b = tmp[2 * i + 1];
              dst[2 * i] = bf16(a * c - b * s);
              dst[2 * i + 1] = bf16(b * c + a * s);
            }
          } else {
            std::copy(tmp.begin(), tmp.end(), dst);
          }
        }
      }
      const double scale = std::pow(static_cast<double>(D), -0.5);
      const int window = sliding ? cfg_.local_attention_window : 0;
      std::vector<double> o(static_cast<size_t>(NH) * D), a(H), scores(static_cast<size_t>(T));
      for (int t = 0; t < T; ++t) {
        const int j0 = window > 0 ? std::max(0, t - window + 1) : 0;
        for (int head = 0; head < NH; ++head) {
          const int kv = head / hpk;
          const double* qh = q.data() + (static_cast<size_t>(t) * NH + head) * D;
          double mx = -1e300;
          for (int j = j0; j <= t; ++j) {
            const double* kh = k.data() + (static_cast<size_t>(j) * NK + kv) * D;
            double s = 0.0;
            for (int i = 0; i < D; ++i) s += qh[i] * kh[i];
            scores[static_cast<size_t>(j)] = s * scale;
            mx = std::max(mx, s * scale);
          }
          double denom = 0.0;
          for (int j = j0; j <= t; ++j) {
            scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - mx);
            denom += scores[static_cast<size_t>(j)];
          }
          double* oh = o.data() + static_cast<size_t>(head) * D;
          std::fill(oh, oh + D, 0.0);
          for (int j = j0; j <= t; ++j) {
            const double pj = scores[static_cast<size_t>(j)] / denom;
            const double* vh = v.data() + (static_cast<size_t>(j) * NK + kv) * D;
            for (int i = 0; i < D; ++i) oh[i] += pj * vh[i];
          }
          for (int i = 0; i < D; ++i) oh[i] = bf16(oh[i]);
        }
        wo.apply(o.data(), a.data());
        for (auto& e : a) e = bf16(e);
        merge(a.data(), w_post, ck_.f32(p + "post_attention_residual.scale"), h.data() + static_cast<size_t>(t) * H);
      }
    }
    return h;
  }

  // The MLP / MoE half: h after the feed-forward branch's gate.
  std::vector<double> ffn_half(int l, const std::vector<double>& h_in, int T, const int32_t* route_ids,
                               const float* route_weights, double margin, RouteCheck* check) {
    const int H = cfg_.hidden_size;
    const double eps = cfg_.rms_norm_eps;
    const std::string p = dgpp::ergo_layer_prefix(l);
    std::vector<double> h = h_in;
    const auto w_ffn = ck_.f32(p + "ffn_norm.weight");
    const auto w_post = ck_.f32(p + "post_ffn_norm.weight");
    const auto gate = ck_.f32(p + "post_ffn_residual.scale");
    const std::string f = p + "feed_forward.";
    std::vector<double> x(H), m(H);
    if (!cfg_.is_moe_layer(l)) {
      const Mat up = ck_.exl3(f + "up"), down = ck_.exl3(f + "down");
      std::vector<double> u(static_cast<size_t>(up.rows));
      for (int t = 0; t < T; ++t) {
        rms_norm(h.data() + static_cast<size_t>(t) * H, w_ffn.data(), H, eps, x.data());
        for (auto& e : x) e = bf16(e);
        mlp(up, down, x.data(), u, m.data());
        merge(m.data(), w_post, gate, h.data() + static_cast<size_t>(t) * H);
      }
      return h;
    }
    const int E = cfg_.num_experts, K = cfg_.num_experts_per_tok;
    const auto router = ck_.bf16_tensor(f + "gate_kernel");  // [H, E]
    const auto bias = ck_.f32(f + "router_bias");
    const auto scales = ck_.f32(f + "expert_output_norm.scale");  // [E, H]
    const auto shared_scale = ck_.f32(f + "shared_expert_output_norm.scale");
    const Mat sup = ck_.exl3(f + "shared_up_proj"), sdown = ck_.exl3(f + "shared_down_proj");
    std::map<int, std::pair<Mat, Mat>> experts;
    std::vector<double> u(static_cast<size_t>(std::max<int64_t>(sup.rows, cfg_.moe_intermediate_size)));
    std::vector<double> y(H), z(H), acc(H), score(static_cast<size_t>(E));
    for (int t = 0; t < T; ++t) {
      rms_norm(h.data() + static_cast<size_t>(t) * H, w_ffn.data(), H, eps, x.data());
      for (auto& e : x) e = bf16(e);
      // The router: sigmoid scores, the bias on the selection key only.
      for (int e = 0; e < E; ++e) {
        double s = 0.0;
        for (int c = 0; c < H; ++c) s += x[c] * router[static_cast<size_t>(c) * E + e];
        score[static_cast<size_t>(e)] = 1.0 / (1.0 + std::exp(-s));
      }
      const int32_t* ids = route_ids + static_cast<size_t>(t) * K;
      if (check) {
        // The engine's set against the reference's keys: the smallest
        // chosen key may not sit under the largest left out by more than
        // the margin.
        double chosen_min = 1e300, left_max = -1e300;
        std::vector<char> in(static_cast<size_t>(E), 0);
        for (int j = 0; j < K; ++j) in[static_cast<size_t>(ids[j])] = 1;
        for (int e = 0; e < E; ++e) {
          const double key = score[static_cast<size_t>(e)] + bias[static_cast<size_t>(e)];
          if (in[static_cast<size_t>(e)]) chosen_min = std::min(chosen_min, key);
          else left_max = std::max(left_max, key);
        }
        if (chosen_min < left_max) {
          if (left_max - chosen_min <= margin) ++check->near_ties;
          else ++check->mismatches;
        }
      }
      double sum = 0.0;
      for (int j = 0; j < K; ++j) sum += score[static_cast<size_t>(ids[j])];
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int j = 0; j < K; ++j) {
        const int e = ids[j];
        const double w = bf16(score[static_cast<size_t>(e)] / (sum + 1e-20) * cfg_.moe_routed_scaling_factor);
        if (check)
          check->max_weight_err = std::max(
              check->max_weight_err,
              std::fabs(w - bf16(route_weights[static_cast<size_t>(t) * K + j])) / std::max(std::fabs(w), 1e-30));
        auto it = experts.find(e);
        if (it == experts.end())
          it = experts.emplace(e, std::make_pair(ck_.exl3(f + "up_proj." + std::to_string(e)),
                                                 ck_.exl3(f + "down_proj." + std::to_string(e)))).first;
        mlp(it->second.first, it->second.second, x.data(), u, y.data());
        rms_norm(y.data(), scales.data() + static_cast<size_t>(e) * H, H, eps, z.data());
        for (int c = 0; c < H; ++c) acc[c] += w * bf16(z[c]);
      }
      mlp(sup, sdown, x.data(), u, y.data());
      rms_norm(y.data(), shared_scale.data(), H, eps, z.data());
      for (int c = 0; c < H; ++c) m[c] = bf16(bf16(acc[c]) + bf16(z[c]));
      merge(m.data(), w_post, gate, h.data() + static_cast<size_t>(t) * H);
    }
    return h;
  }

  // The head's logits [T, vocab] from the final state.
  std::vector<double> logits(const std::vector<double>& h, int T) {
    const int H = cfg_.hidden_size;
    const auto w = ck_.f32("norm.weight");
    const Mat head = ck_.exl3("output");
    std::vector<double> out(static_cast<size_t>(T) * head.rows), x(H);
    for (int t = 0; t < T; ++t) {
      rms_norm(h.data() + static_cast<size_t>(t) * H, w.data(), H, cfg_.rms_norm_eps, x.data());
      for (auto& e : x) e = bf16(e);
      head.apply(x.data(), out.data() + static_cast<size_t>(t) * head.rows);
    }
    return out;
  }

 private:
  // inv_freq[i] as the release builds it: fp32 exponent, power, reciprocal.
  float rope_inv_freq(int i) const {
    const float exponent = static_cast<float>(2 * i) / static_cast<float>(cfg_.head_dim);
    const float power = static_cast<float>(std::pow(static_cast<double>(static_cast<float>(cfg_.rope_theta)),
                                                    static_cast<double>(exponent)));
    return 1.0f / power;
  }
  // down(bf16(max(bf16(up(x)), 0)^2)), rounded to bf16.
  static void mlp(const Mat& up, const Mat& down, const double* x, std::vector<double>& u, double* y) {
    up.apply(x, u.data());
    for (int64_t i = 0; i < up.rows; ++i) {
      const double r = std::max(bf16(u[static_cast<size_t>(i)]), 0.0);
      u[static_cast<size_t>(i)] = bf16(r * r);
    }
    down.apply(u.data(), y);
    for (int64_t i = 0; i < down.rows; ++i) y[i] = bf16(y[i]);
  }
  // h = sigmoid(g) * norm(branch) + sqrt(1 + sigmoid(g)) * exp(-softplus(g) / 2) * h
  void merge(const double* branch, const std::vector<double>& w_post, const std::vector<double>& g, double* h) const {
    const int H = cfg_.hidden_size;
    std::vector<double> n(static_cast<size_t>(H));
    rms_norm(branch, w_post.data(), H, cfg_.rms_norm_eps, n.data());
    for (int c = 0; c < H; ++c) {
      const double gb = 1.0 / (1.0 + std::exp(-g[c]));
      const double gr = std::sqrt(1.0 + gb) * std::exp(-0.5 * std::log1p(std::exp(g[c])));
      h[c] = static_cast<double>(static_cast<float>(gb * n[c] + gr * h[c]));
    }
  }

  ErgoConfig cfg_;
  Checkpoint ck_;
};

}  // namespace ergoref
