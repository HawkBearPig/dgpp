#include "models/glimmer/vision.hpp"

#include <cmath>
#include <unordered_set>

#include "kernels/glimmer.hpp"
#include "kernels/qwen_vision.hpp"

namespace dgpp {
namespace {
constexpr int h = 1536, d = 96, heads = h / d, mlp = 8960, patch = 1176;
constexpr int max_rows = kMaxImageTokens * 4, tile = 128;
constexpr size_t work_bytes = 64u << 20;
}  // namespace

size_t GlimmerVision::Layout::assign(LayerBump& b) {
  auto bf = [&](size_t n) { return static_cast<uint16_t*>(b.alloc(n * 2)); };
  auto fp = [&](size_t n) { return static_cast<float*>(b.alloc(n * 4)); };
  auto linear = [&](size_t n, size_t k = 1) { return Linear{bf(n * k), bf(n)}; };
  before = linear(h);
  after = linear(h);
  for (auto& l : layers) {
    l.norm1 = linear(h);
    l.norm2 = linear(h);
    l.qkv = linear(3 * h, h);
    l.projection = linear(h, h);
    l.fc1 = linear(mlp, h);
    l.fc2 = linear(h, mlp);
  }
  patch = bf(h * 1176);
  positions = bf(1024 * h);
  adapter1 = bf(4096 * 6144);
  adapter2 = bf(4096 * 4096);
  projection = bf(6656 * 4096);
  rgb = static_cast<uint8_t*>(b.alloc(max_rows * 1176));
  order = static_cast<int32_t*>(b.alloc(max_rows * 4));
  patches = bf(max_rows * 1176);
  hidden = bf(max_rows * mlp);
  for (auto** vptr : {&x, &temp, &q, &k, &v, &attention}) *vptr = bf(max_rows * h);
  qkv = bf(max_rows * 3 * h);
  scores = fp(max_rows * heads * tile);
  probs = bf(max_rows * heads * tile);
  cos = fp(max_rows * d);
  sin = fp(max_rows * d);
  result = bf(kMaxImageTokens * 6656);
  workspace = b.alloc(work_bytes);
  return b.cursor;
}

size_t GlimmerVision::bytes() {
  LayerBump b;
  b.counting = true;
  b.capacity = SIZE_MAX;
  return Layout{}.assign(b);
}

GlimmerVision::GlimmerVision(const LoaderTensorMap& tensors, cudaStream_t stream)
    : stream_(stream) {
  arena_.init(bytes());
  w_.assign(arena_);
  std::unordered_set<std::string> used;
  auto read = [&](const std::string& key, DType type,
                  std::vector<int64_t> shape) -> const TensorInfo& {
    const auto it = tensors.find(key);
    if (it == tensors.end() || it->second->dtype != type || it->second->shape != shape)
      throw std::invalid_argument("Glimmer vision: missing or malformed " + key);
    used.insert(key);
    const auto& t = *it->second;
    const auto* data = static_cast<const uint8_t*>(t.data);
    for (size_t i = 0; i < t.nbytes(); ++i) digest_ = (digest_ ^ data[i]) * 1099511628211ull;
    return t;
  };
  const auto copy = [&](void* dst, const TensorInfo& t) {
    DGPP_CUDA_OK(cudaMemcpyAsync(dst, t.data, t.nbytes(), cudaMemcpyHostToDevice, stream));
  };
  const auto bf = [&](uint16_t* dst, const std::string& name, std::vector<int64_t> dims) {
    copy(dst, read(name, DType::BF16, std::move(dims)));
  };
  auto norm = [&](Linear dst, const std::string& key) {
    bf(dst.weight, key + ".weight", {h});
    bf(dst.bias, key + ".bias", {h});
  };
  // Staging uses the GEMM workspace. The largest MX matrix occupies
  // less than 14 MiB including its byte scales.
  auto* codes = static_cast<uint8_t*>(w_.workspace);
  auto projection = [&](Linear dst, const std::string& key, int n, int k, bool nvfp4 = false) {
    bf(dst.bias, key + ".bias", {n});
    if (nvfp4) {
      auto* scales = codes + n * k / 2;
      copy(codes, read(key + ".weight", DType::U8, {n, k / 2}));
      copy(scales, read(key + ".weight_scale", DType::F8_E4M3, {n, k / 16}));
      const auto& global = read(key + ".weight_scale_2", DType::F32, {1});
      float scale;
      std::memcpy(&scale, global.data, 4);
      if (!(scale > 0) || !std::isfinite(1.f / scale) || !std::isfinite(scale))
        throw std::invalid_argument("Glimmer vision: invalid scale for " + key);
      const float divisor = 1.f / scale;
      DGPP_CUDA_OK(cudaMemcpyAsync(w_.scores, &divisor, 4, cudaMemcpyHostToDevice, stream));
      glimmer_expand({codes, scales, w_.scores, n, k}, dst.weight, stream);
    } else {
      auto* scales = codes + n * k;
      copy(codes, read(key + ".weight", DType::F8_E4M3, {n, k}));
      copy(scales, read(key + ".weight_scale_inv", DType::U8, {n, k / 32}));
      glimmer_mxfp8(codes, scales, dst.weight, n * k, stream);
    }
  };
  const std::string tower = "model.vision_tower.";
  norm(w_.before, tower + "ln_pre");
  norm(w_.after, tower + "ln_post");
  bf(w_.patch, tower + "patch_embedder.patch_embedding.weight", {h, patch});
  bf(w_.positions, tower + "patch_embedder.position_embedding_table.weight", {1024, h});
  bf(w_.adapter1, "model.vision_adapter.fc1.weight", {4096, 6144});
  bf(w_.adapter2, "model.vision_adapter.fc2.weight", {4096, 4096});
  bf(w_.projection, "model.vision_projection.weight", {6656, 4096});
  for (int i = 0; i < 50; ++i) {
    const auto& l = w_.layers[i];
    const auto p = tower + "layers." + std::to_string(i) + ".";
    norm(l.norm1, p + "norm1");
    norm(l.norm2, p + "norm2");
    int offset = 0;
    for (const char* name : {"q_proj", "k_proj", "v_proj"}) {
      projection({l.qkv.weight + offset * h, l.qkv.bias + offset}, p + "attn." + name, h, h);
      offset += h;
    }
    projection(l.projection, p + "attn.proj", h, h);
    projection(l.fc1, p + "mlp.fc1", mlp, h, true);
    projection(l.fc2, p + "mlp.fc2", h, mlp);
  }
  DGPP_CUDA_OK(cudaStreamSynchronize(stream));
  for (const auto& [name, t] : tensors)
    if (name.starts_with("model.vision_") && !used.contains(name))
      throw std::invalid_argument("Glimmer vision: unexpected " + name);
}

void GlimmerVision::attention(int n, int begin, int count) {
  const int stride = n * d;
  const float scale = 1.f / std::sqrt(float(d));
  for (int i = 0; i < count; i += tile) {
    const int rows = std::min(tile, count - i), first = begin + i;
    gemm_.matmul_batched_bf16(w_.q + first * d, w_.k + begin * d, w_.scores, rows, count, d, heads,
                              stride, stride, rows * count, w_.workspace, work_bytes, stream_,
                              count);
    qwen_vision_softmax(w_.scores, w_.probs, heads * rows, count, scale, stream_);
    gemm_.matmul_batched_bf16(w_.probs, w_.v + begin * d, w_.scores, rows, d, count, heads,
                              rows * count, stride, rows * d, w_.workspace, work_bytes, stream_,
                              count, true);
    qwen_vision_store_attention(w_.scores, w_.attention, rows, n, h, heads, first, stream_);
  }
}

const uint16_t* GlimmerVision::encode(const ImageInput& im) {
  validate_image_pixels(im, true);
  if (im.grid != 28 || im.frames > 2 || im.pixtral || im.valid_width)
    throw std::invalid_argument("Glimmer vision: unsupported pixel grid");
  if (cached_.width == im.width && cached_.height == im.height && cached_.rgb == im.rgb)
    return w_.result;
  cached_ = {};
  const int width = im.width / 14, height = im.height / 14;
  const int n = width * height;
  std::vector<int32_t> order;
  std::vector<int> ends;
  for (int y = 0; y < height; y += 32)
    for (int x = 0; x < width; x += 32) {
      for (int j = y; j < std::min(y + 32, height); ++j)
        for (int i = x; i < std::min(x + 32, width); ++i) order.push_back(j * width + i);
      ends.push_back(static_cast<int>(order.size()));
    }
  DGPP_CUDA_OK(
      cudaMemcpyAsync(w_.order, order.data(), order.size() * 4, cudaMemcpyHostToDevice, stream_));
  DGPP_CUDA_OK(
      cudaMemcpyAsync(w_.rgb, im.rgb.data(), im.rgb.size(), cudaMemcpyHostToDevice, stream_));
  auto linear = [&](uint16_t* x, Linear a, uint16_t* y, int rows, int cols, int inner) {
    gemm_.matmul_linear_bf16(x, a.weight, a.bias, y, rows, cols, inner, w_.workspace, work_bytes,
                             stream_);
  };
  auto norm = [&](Linear a, uint16_t* dst) {
    qwen_vision_layernorm(w_.x, a.weight, a.bias, dst, n, h, 1e-5f, stream_);
  };
  glimmer_patch(w_.rgb, w_.order, w_.patches, im.width, im.height, im.is_video(), stream_);
  linear(w_.patches, {w_.patch, nullptr}, w_.x, n, h, patch);
  glimmer_position(w_.x, w_.positions, w_.order, w_.cos, w_.sin, width, height, stream_);
  norm(w_.before, w_.x);
  for (int i = 0; i < 50; ++i) {
    const auto& l = w_.layers[i];
    norm(l.norm1, w_.temp);
    linear(w_.temp, l.qkv, w_.qkv, n, 3 * h, h);
    qwen_vision_split_rope(w_.qkv, w_.q, w_.k, w_.v, w_.cos, w_.sin, n, h, heads, stream_);
    if (i % 4 == 3 || i == 49) {
      attention(n, 0, n);
    } else {
      int start = 0;
      for (const int end : ends) {
        attention(n, start, end - start);
        start = end;
      }
    }
    qwen_vision_unhead(w_.attention, w_.temp, n, h, heads, stream_);
    linear(w_.temp, l.projection, w_.q, n, h, h);
    qwen_vision_residual_add(w_.x, w_.q, n * h, stream_);
    norm(l.norm2, w_.temp);
    linear(w_.temp, l.fc1, w_.hidden, n, mlp, h);
    qwen_vision_gelu_exact(w_.hidden, n * mlp, stream_);
    linear(w_.hidden, l.fc2, w_.temp, n, h, mlp);
    qwen_vision_residual_add(w_.x, w_.temp, n * h, stream_);
  }
  norm(w_.after, w_.temp);
  glimmer_shuffle(w_.temp, w_.order, w_.x, width, height, stream_);
  const int rows = n / 4;
  linear(w_.x, {w_.adapter1, nullptr}, w_.q, rows, 4096, 6144);
  qwen_vision_gelu_exact(w_.q, rows * 4096, stream_);
  linear(w_.q, {w_.adapter2, nullptr}, w_.k, rows, 4096, 4096);
  qwen_vision_gelu_exact(w_.k, rows * 4096, stream_);
  linear(w_.k, {w_.projection, nullptr}, w_.result, rows, 6656, 4096);
  // The shared embedding normalization applies perception_emb_norm.
  cached_ = im;
  return w_.result;
}
}  // namespace dgpp
