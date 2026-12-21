#include "models/dsv41/vision.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "kernels/dsv41_vision.hpp"
#include "kernels/gemm.hpp"
#include "kernels/qwen_vision.hpp"
#include "models/dsv41/loader.hpp"

namespace dgpp {
namespace {
constexpr int kPatch = kDsv41Patch;
constexpr int kInput = 3 * kPatch * kPatch;
// The reference uses a 1 MiB cuBLASLt workspace and allows the default
// split-K reductions. Both choices affect BF16 rounding in the aligner.
constexpr size_t kWorkspace = 1ull << 20;

struct Buffers {
  uint8_t* rgb;
  float* rope;
  uint16_t *x, *tmp, *wide, *heads, *result;
  void* work;

  void init(LayerBump& arena, const Dsv41TextConfig& cfg) {
    const auto& c = cfg.vision;
    const size_t n = kMaxImageTokens * 9, h = c.hidden_size, d = h / c.num_attention_heads;
    auto bf = [&](size_t count) { return static_cast<uint16_t*>(arena.alloc(count * 2)); };
    rgb = static_cast<uint8_t*>(arena.alloc(n * kInput));
    rope = static_cast<float*>(arena.alloc(n * d * 2 * sizeof(float)));
    x = bf(n * h);
    tmp = bf(n * std::max(h, size_t(kInput)));
    // QKV, fused gate/up and the aligner run in sequence.
    wide = bf(std::max(
        {3 * n * h, 2 * n * c.intermediate_size, size_t(kMaxImageTokens) * cfg.hidden_size}));
    heads = bf(
        std::max({3 * n * h, n * c.intermediate_size, size_t(kMaxImageTokens) * cfg.hidden_size}));
    result = bf(size_t(kMaxImageTokens) * cfg.hidden_size);
    work = arena.alloc(kWorkspace);
  }
};

}  // namespace

size_t Dsv41VisionEncoder::workspace_bytes(const Dsv41TextConfig& cfg) {
  LayerBump arena;
  arena.counting = true;
  arena.capacity = SIZE_MAX;
  Buffers layout;
  layout.init(arena, cfg);
  return arena.cursor;
}

struct Dsv41VisionEncoder::Impl {
  Dsv41VisionConfig c;
  int output;
  const Dsv41VisionWeights& weights;
  cudaStream_t stream;
  CublasLtGemm gemm;
  LayerBump arena;
  Buffers b;
  ImageInput cached;

  Impl(const Dsv41TextConfig& cfg, const Dsv41VisionWeights& w, cudaStream_t s)
      : c(cfg.vision), output(cfg.hidden_size), weights(w), stream(s) {
    arena.init(workspace_bytes(cfg));
    b.init(arena, cfg);
  }

  const uint16_t* weight(const std::string& name) const { return weights.tower.at(name); }

  void linear(const std::string& name, const uint16_t* x, uint16_t* out, int rows, int cols, int k,
              bool bias = true) {
    gemm.matmul_linear_bf16(x, weight(name + ".weight"), bias ? weight(name + ".bias") : nullptr,
                            out, rows, cols, k, b.work, kWorkspace, stream,
                            {.fp32_reductions = false});
  }

  void run(const ImageInput& im) {
    const int pw = im.width / kPatch, ph = im.height / kPatch, n = pw * ph;
    const int h = c.hidden_size, heads = c.num_attention_heads, d = h / heads;
    const int inter = c.intermediate_size;
    DGPP_CUDA_OK(
        cudaMemcpyAsync(b.rgb, im.rgb.data(), im.rgb.size(), cudaMemcpyHostToDevice, stream));
    dsv41_vision_prepare(b.rgb, b.tmp, b.rope, pw, n, d, c.rope_theta, stream);
    linear("vision.patch_embed.proj", b.tmp, b.x, n, h, kInput);
    const int count = n * h;
    auto *q = b.heads, *k = q + count, *v = k + count;
    for (int l = 0; l < c.num_hidden_layers; ++l) {
      const auto p = "vision.blocks." + std::to_string(l) + ".";
      dsv41_vision_rmsnorm(b.x, weight(p + "norm1.weight"), b.tmp, n, h, stream);
      linear(p + "attn.wqkv", b.tmp, b.wide, n, 3 * h, h);
      qwen_vision_split_rope(b.wide, q, k, v, b.rope, b.rope + n * d, n, h, heads, stream);
      dsv41_vision_attention(q, k, v, b.tmp, n, heads, stream);
      linear(p + "attn.wo", b.tmp, b.wide, n, h, h);
      qwen_vision_residual_add(b.x, b.wide, count, stream);
      dsv41_vision_rmsnorm(b.x, weight(p + "norm2.weight"), b.tmp, n, h, stream);
      linear(p + "mlp.w1", b.tmp, b.wide, n, 2 * inter, h, false);
      dsv41_vision_swiglu(b.wide, b.heads, inter, n, stream);
      linear(p + "mlp.w2", b.heads, b.tmp, n, h, inter, false);
      qwen_vision_residual_add(b.x, b.tmp, count, stream);
    }
    dsv41_vision_rmsnorm(b.x, weight("vision.norm.weight"), b.tmp, n, h, stream);
    const int cols = (pw + 2) / 3, cells = cols * ((ph + 2) / 3);
    dsv41_vision_unfold(b.tmp, b.wide, pw, ph, h, stream);
    // F.unfold returns [9*h, cells]. Preserve its transpose view so the
    // first projection uses the same reduction layout as the checkpoint.
    gemm.matmul_linear_bf16(b.wide, weight("aligner.w1.weight"), weight("aligner.w1.bias"), b.heads,
                            cells, output, 9 * h, b.work, kWorkspace, stream,
                            {.act_km = true, .fp32_reductions = false});
    qwen_vision_gelu_exact(b.heads, cells * output, stream);
    linear("aligner.w2", b.heads, b.wide, cells, output, output);
    dsv41_vision_delimit(b.wide, weight("image_start"), weight("image_newline"),
                         weight("image_end"), b.result, im.tokens, cols, output, stream);
  }
};

Dsv41VisionEncoder::Dsv41VisionEncoder(const Dsv41TextConfig& cfg,
                                       const Dsv41VisionWeights& weights, cudaStream_t stream)
    : impl_(std::make_unique<Impl>(cfg, weights, stream)) {}

Dsv41VisionEncoder::~Dsv41VisionEncoder() = default;

const uint16_t* Dsv41VisionEncoder::encode(const ImageInput& im) {
  validate_image_pixels(im);
  if (im.grid != kDsv41ImageGrid) throw std::invalid_argument("DeepSeek vision: wrong pixel grid");
  auto& cached = impl_->cached;
  if (cached.width != im.width || cached.height != im.height || cached.rgb != im.rgb) {
    impl_->run(im);
    cached = im;
  }
  return impl_->b.result;
}
}  // namespace dgpp
