#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dgpp {

inline constexpr int kHy41Patch = 16;

// Resized RGB bytes, owned by the admission record. All ranks receive the
// same pixels and token spans; no URL or process-local pointer crosses the
// wire. `grid` is the family's pixels per visual-token side (patch_size *
// spatial_merge_size): 28 for the GLM5-Next tower, 32 for the Qwen3-VL one,
// 40 for Inkling 2 and 42 for DeepSeek. DeepSeek's last cell may be
// partial and its span includes the learned delimiters. Hy4.1 uses its
// 16-pixel patch size to distinguish its newline-bearing rows from Qwen's.
struct ImageInput {
  int64_t offset = 0;
  int tokens = 0;
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;
  int grid = 28;
  // MiniMax video segments contain 2/4/6/8 RGB frames. Each consecutive
  // pair produces one spatial token span; timestamp text separates spans.
  // All frames remain one cache identity: attention is bidirectional over
  // the segment, so later pixels can change its first token's embedding.
  // Hy4.1 encodes each frame independently. A single frame offset tags
  // that frame as video and makes it a separate prefix-cache identity.
  // Ling encodes one pair per 32-pixel-grid segment.
  int frames = 1;
  std::vector<int64_t> frame_offsets = {};
  // Inkling 2 keeps an image at its own size on a canvas padded right and
  // bottom to the grid. The padding is not image content: the tower reads a
  // pixel outside [0, valid_width) x [0, valid_height) as its processor's
  // padding value, whatever the canvas bytes hold. 0 x 0: the whole canvas
  // is content (every other family).
  int valid_width = 0, valid_height = 0;
  // Pixtral carries normalized BF16 patches, preserving fractional
  // pixels from area resampling. Each row ends with a text delimiter.
  bool pixtral = false;
  int content_width() const { return valid_width > 0 ? valid_width : width; }
  int content_height() const { return valid_height > 0 ? valid_height : height; }
  bool is_video() const { return frames != 1 || (grid == kHy41Patch && !frame_offsets.empty()); }
  int spans() const { return frames == 1 ? 1 : frames / 2; }
  int span_tokens() const { return tokens / spans(); }
  int64_t span_offset(int span) const { return is_video() ? frame_offsets.at(span) : offset; }
};
inline constexpr int kMaxImageTokens = 1024;
inline constexpr int kPixtralSide = 1540;
inline constexpr int kPixtralTokens = (kPixtralSide / 28) * (kPixtralSide / 28);
inline constexpr int kGlmImageGrid = 28;
inline constexpr int kQwenImageGrid = 32;
inline constexpr int kHy41ImageGrid = 2 * kHy41Patch;
inline constexpr int kHy41MaxCells = 4096;
inline constexpr int kHy41MaxVideoCells = 1024;
inline constexpr int kHy41MaxVideoTokens = 60000;  // 61,440,000 / 32², including row newlines
inline constexpr int kHy41MaxVideoFrames = 2048;
inline constexpr int64_t hy41_image_tokens(int64_t w, int64_t h) {
  return h / kHy41ImageGrid * (w / kHy41ImageGrid + 1);
}
inline constexpr int kInklingImageGrid = 40;
// DeepSeek merges 3x3 patches after attention. Only the patch grid must
// divide the canvas. The entire span (including delimiters) is visual.
inline constexpr int kDsv41Patch = 14;
inline constexpr int kDsv41ImageGrid = 3 * kDsv41Patch;
inline constexpr int kDsv41MinPixels = 544 * 544;
inline constexpr int64_t dsv41_image_tokens(int64_t w, int64_t h) {
  const auto cells = [](int64_t side) { return (side + kDsv41ImageGrid - 1) / kDsv41ImageGrid; };
  return 2 + cells(h) * (cells(w) + 1);
}
// The GLM tower's workspace bound; per-family sizes follow from pixels_for().
inline constexpr size_t kMaxImagePixels = 1024ull * 28 * 28;
// Bound decoded host data independently of the context's visual-token count.
inline constexpr size_t kMaxRequestImageBytes = 256ull << 20;

// Pixels a single image may occupy at this family's grid.
inline constexpr size_t pixels_for(int grid) {
  if (grid == kHy41Patch) return kHy41MaxCells * kHy41ImageGrid * kHy41ImageGrid;
  return static_cast<size_t>(kMaxImageTokens) * grid * grid;
}
inline bool image_grid_supported(int grid) {
  return grid == 28 || grid == 32 || grid == 40 || grid == kDsv41ImageGrid || grid == kHy41Patch;
}

// The checkpoint's three image delimiters, read from config.json: the
// trained start/end markers and the pad token repeated once per patch.
struct ImageTokens {
  int64_t start = -1;
  int64_t pad = -1;
  int64_t end = -1;
};
inline constexpr ImageTokens kHy41VideoTokens{120122, 120124, 120123};

inline void validate_image_pixels(const ImageInput& im, bool allow_video = false) {
  if (!image_grid_supported(im.grid))
    throw std::invalid_argument("unsupported image pixel grid");
  const bool pair = im.grid == kQwenImageGrid && im.frames == 2;
  if ((!allow_video && im.is_video()) ||
      (im.frames != 1 && !pair && (im.grid != 28 || im.frames < 2 || im.frames > 8 || im.frames % 2)))
    throw std::invalid_argument("unsupported video frame geometry");
  const int64_t g = im.grid;
  if (g == kHy41Patch) {
    const int64_t pixels = int64_t(im.width) * im.height;
    const int64_t cells = im.is_video() ? kHy41MaxVideoCells : kHy41MaxCells;
    if (im.width <= 0 || im.height <= 0 || im.width % kHy41ImageGrid || im.height % kHy41ImageGrid ||
        im.valid_width || im.valid_height || im.pixtral || (!im.is_video() && pixels < 4096) ||
        pixels > cells * kHy41ImageGrid * kHy41ImageGrid ||
        im.tokens != hy41_image_tokens(im.width, im.height) ||
        im.rgb.size() != uint64_t(pixels) * 3)
      throw std::invalid_argument("invalid Hy4.1 patch grid or image span");
    return;
  }
  if (g == kDsv41ImageGrid) {
    if (im.width <= 0 || im.height <= 0 || im.width % kDsv41Patch || im.height % kDsv41Patch ||
        im.valid_width || im.valid_height || im.pixtral || im.tokens > kMaxImageTokens ||
        im.tokens != dsv41_image_tokens(im.width, im.height) ||
        im.rgb.size() != uint64_t(im.width) * im.height * 3)
      throw std::invalid_argument("invalid DeepSeek patch grid or image span");
    return;
  }
  const int spans = im.spans();
  if (im.pixtral && (im.grid != 28 || im.frames != 1 || im.valid_width || im.valid_height ||
                     im.width > kPixtralSide || im.height > kPixtralSide))
    throw std::invalid_argument("invalid Pixtral canvas");
  const int limit = im.pixtral ? kPixtralTokens : kMaxImageTokens;
  if (im.tokens < 1 || im.tokens > limit * spans || im.width < 1 || im.height < 1 ||
      im.width % g != 0 || im.height % g != 0 ||
      static_cast<uint64_t>(im.width / g) * (im.height / g) * spans !=
          static_cast<uint64_t>(im.tokens) ||
      im.rgb.size() != static_cast<uint64_t>(im.width) * im.height * (im.pixtral ? 6 : 3) * im.frames)
    throw std::invalid_argument("invalid image RGB dimensions or token geometry");
  // A valid region names both sides, lies inside the canvas and reaches into
  // the last grid row and column (a canvas is never padded by a whole token).
  if ((im.valid_width == 0) != (im.valid_height == 0) || im.valid_width < 0 || im.valid_height < 0 ||
      im.valid_width > im.width || im.valid_height > im.height ||
      (im.valid_width > 0 && (im.frames != 1 || im.width - im.valid_width >= g ||
                              im.height - im.valid_height >= g)))
    throw std::invalid_argument("invalid image content region");
}

inline void validate_image_inputs(const std::vector<ImageInput>& images, size_t prompt_tokens,
                                  bool allow_video = false) {
  if (prompt_tokens > static_cast<size_t>(std::numeric_limits<int64_t>::max()))
    throw std::invalid_argument("image prompt length exceeds the position range");
  int64_t end = 0;
  size_t bytes = 0;
  for (const auto& im : images) {
    validate_image_pixels(im, allow_video);
    if ((!im.is_video() && !im.frame_offsets.empty()) ||
        (im.is_video() &&
         (im.frame_offsets.size() != size_t(im.spans()) || im.frame_offsets.front() != im.offset)))
      throw std::invalid_argument("invalid video token spans");
    for (int span = 0; span < im.spans(); ++span) {
      const int64_t at = im.span_offset(span);
      const int length = im.span_tokens() + (im.pixtral ? im.height / im.grid : 0);
      if (at < end || at < 0 || static_cast<uint64_t>(at) > prompt_tokens ||
          static_cast<size_t>(length) > prompt_tokens - static_cast<size_t>(at))
        throw std::invalid_argument("invalid image token span");
      end = at + length;
    }
    if (im.rgb.size() > kMaxRequestImageBytes - bytes)
      throw std::invalid_argument("decoded image data exceeds the 256 MiB request byte limit");
    bytes += im.rgb.size();
  }
}
}  // namespace dgpp
