#include "serve/image_inputs.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "common/base64.hpp"
#include "common/dtypes.hpp"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384
#include "../../third_party/stb/stb_image.h"

// WebP comes from the same single-file tradition as stb_image and needs no new
// build dependency; it decodes VP8, VP8L and alpha.
#define SIMPLEWEBP_IMPLEMENTATION
#define SIMPLEWEBP_DISABLE_STDIO
#include "../../third_party/simplewebp/simplewebp.h"

namespace dgpp::serve {
namespace {
// Antialiased bicubic, a=-0.5, matching the processor's uint8 resize.
double cubic(double x) {
  x = std::abs(x);
  if (x < 1) return ((1.5 * x - 2.5) * x) * x + 1;
  if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
  return 0;
}
struct Filter {
  int first;
  std::vector<double> weights;
};
double lanczos3(double x) {
  if (x == 0) return 1;
  if (std::abs(x) >= 3) return 0;
  const double a = x * 3.141592653589793;
  return (std::sin(a) / a) * (std::sin(a / 3) / (a / 3));
}
enum class Resampling { Floating, Pillow, TorchUint8, OpenCV };
// Bailing v1 video uses INTER_CUBIC. Its four taps have a=-0.75,
// replicated borders and 11-bit coefficients, with one final rounding.
Filter video_cubic(double center, int src) {
  const float x = static_cast<float>(center - 0.5);
  const int base = static_cast<int>(std::floor(x));
  const float t = x - base;
  const auto outer = [](float d) { return ((-0.75f * d + 3.75f) * d - 6.f) * d + 3.f; };
  const auto inner = [](float d) { return (1.25f * d - 2.25f) * d * d + 1.f; };
  const float a = outer(1 + t), b = inner(t), c = inner(1 - t);
  const float coeff[] = {a, b, c, 1.f - a - b - c};
  const int first = std::max(0, base - 1);
  Filter result{first, std::vector<double>(std::min(src, base + 3) - first)};
  for (int i = 0; i < 4; ++i)
    result.weights[std::clamp(base + i - 1, 0, src - 1) - first] +=
        std::nearbyint(coeff[i] * 2048.f) / 2048.f;
  return result;
}
std::vector<Filter> filters(int src, int dst, bool lanczos, Resampling mode) {
  const double radius = lanczos ? 3 : 2;
  std::vector<Filter> out;
  double largest = 0;
  const double scale = static_cast<double>(src) / dst, support = std::max(1.0, scale);
  for (int i = 0; i < dst; ++i) {
    const double center = (i + 0.5) * scale;
    if (mode == Resampling::OpenCV) {
      out.push_back(video_cubic(center, src));
      continue;
    }
    const int first = std::max(0, static_cast<int>(std::floor(center - radius * support + 0.5)));
    const int last = std::min(src, static_cast<int>(std::floor(center + radius * support + 0.5)));
    Filter f{first, {}};
    double sum = 0;
    for (int j = 0; j < last - first; ++j) {
      const double distance = (j + 0.5 + first - center) / support;
      const double w = lanczos ? lanczos3(distance) : cubic(distance);
      f.weights.push_back(w);
      sum += w;
    }
    for (auto& w : f.weights) {
      w /= sum;
      largest = std::max(largest, w);
    }
    out.push_back(std::move(f));
  }
  if (mode == Resampling::Pillow || mode == Resampling::TorchUint8) {
    // Pillow uses 22 fractional bits. Torch's uint8 antialiased resize
    // chooses one scale per axis so the weights fit in signed int16.
    int scale = 1 << 22;
    if (mode == Resampling::TorchUint8)
      while (scale * largest >= 32767.5) scale >>= 1;
    for (auto& f : out)
      for (auto& w : f.weights) w = std::round(w * scale) / scale;
  }
  return out;
}
// Write the cw*ch content rectangle, leaving the caller's padding untouched.
void resample(const uint8_t* rgb, int sw, int sh, uint8_t* dst, int cw, int ch, int dw,
              bool lanczos = false, Resampling mode = Resampling::Floating) {
  if (cw == sw && ch == sh) {
    for (int y = 0; y < ch; ++y)
      std::copy_n(rgb + static_cast<size_t>(y) * sw * 3, cw * 3,
                  dst + static_cast<size_t>(y) * dw * 3);
    return;
  }
  const auto fx = filters(sw, cw, lanczos, mode), fy = filters(sh, ch, lanczos, mode);
  const bool round_horizontal = mode == Resampling::Pillow || mode == Resampling::TorchUint8;
  const auto pixel = [mode](double value) {
    const double rounded = mode == Resampling::Floating ? std::nearbyint(value) : std::floor(value + 0.5);
    return std::clamp(rounded, 0.0, 255.0);
  };
  std::vector<float> tmp(static_cast<size_t>(sh) * cw * 3);
  for (int y = 0; y < sh; ++y)
    for (int x = 0; x < cw; ++x)
      for (int c = 0; c < 3; ++c) {
        double sum = 0;
        for (size_t j = 0; j < fx[x].weights.size(); ++j)
          sum += fx[x].weights[j] * rgb[(static_cast<size_t>(y) * sw + fx[x].first + j) * 3 + c];
        tmp[(static_cast<size_t>(y) * cw + x) * 3 + c] =
            static_cast<float>(round_horizontal ? pixel(sum) : sum);
      }
  for (int y = 0; y < ch; ++y)
    for (int x = 0; x < cw; ++x)
      for (int c = 0; c < 3; ++c) {
        double sum = 0;
        for (size_t j = 0; j < fy[y].weights.size(); ++j)
          sum += fy[y].weights[j] * tmp[((fy[y].first + j) * cw + x) * 3 + c];
        dst[(static_cast<size_t>(y) * dw + x) * 3 + c] =
            static_cast<uint8_t>(pixel(sum));
      }
}
// Python's round() on the integer/factor ratio: exact ties go to the even
// side, which std::lround would not reproduce.
int round_to_even(double ratio) {
  const double floor_value = std::floor(ratio);
  const double rest = ratio - floor_value;
  if (rest > 0.5) return static_cast<int>(floor_value) + 1;
  if (rest < 0.5) return static_cast<int>(floor_value);
  const int whole = static_cast<int>(floor_value);
  return (whole % 2) ? whole + 1 : whole;
}
}  // namespace
// mistral-common's area filter runs on floating point pixels. Store its
// normalized result in the patch convolution's [patch, channel, y, x]
// order, rounded to BF16 only once, at the vision encoder boundary.
static ImageInput pixtral_image(const uint8_t* rgb, int w, int h, int max_tokens) {
  const int side = std::min(kPixtralSide, 28 * static_cast<int>(std::sqrt(max_tokens)));
  const double scale = std::min(1., double(side) / std::max(w, h));
  const auto size = [&](int n) { return (std::max(1, int(std::nearbyint(n * scale))) + 27) / 28 * 28; };
  ImageInput out;
  out.pixtral = true;
  out.width = size(w);
  out.height = size(h);
  out.tokens = (out.width / 28) * (out.height / 28);
  out.rgb.resize(size_t(out.width) * out.height * 6);
  constexpr float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float stddev[] = {0.26862954f, 0.26130258f, 0.27577711f};
  const double sx = double(w) / out.width, sy = double(h) / out.height;
  for (int y = 0; y < out.height; ++y) {
    const double y0 = y * sy, y1 = std::min(double(h), (y + 1) * sy);
    for (int x = 0; x < out.width; ++x) {
      const double x0 = x * sx, x1 = std::min(double(w), (x + 1) * sx);
      float pixel[3]{};
      for (int j = int(y0); j < y1; ++j) {
        const float wy = (std::min(double(j + 1), y1) - std::max(double(j), y0)) / sy;
        for (int i = int(x0); i < x1; ++i) {
          const float wx = (std::min(double(i + 1), x1) - std::max(double(i), x0)) / sx;
          for (int c = 0; c < 3; ++c) pixel[c] += wx * wy * rgb[(j * w + i) * 3 + c];
        }
      }
      const int patch = (y / 14) * (out.width / 14) + x / 14;
      for (int c = 0; c < 3; ++c) {
        const int at = ((patch * 3 + c) * 14 + y % 14) * 14 + x % 14;
        const auto v = float_to_bf16_bits((pixel[c] / 255.f - mean[c]) / stddev[c]);
        std::memcpy(out.rgb.data() + 2 * at, &v, sizeof(v));
      }
    }
  }
  return out;
}

// Flash-1214 inference/image_processor.py. Fit the patch canvas to the
// span budget (one learned newline per merged row, two outer delimiters),
// then center the aspect-preserving resize on gray as in ImageOps.pad.
static ImageInput dsv41_image(const uint8_t* rgb, int sw, int sh, int limit) {
  constexpr int p = kDsv41Patch, cell = kDsv41ImageGrid;
  if (limit < 4) throw std::invalid_argument("DeepSeek image budget too small");
  int w = sw, h = sh;
  if (w * h < kDsv41MinPixels) {
    const double factor = std::sqrt(double(kDsv41MinPixels) / (w * h));
    w = int(w * factor);
    h = int(h * factor);
  }
  ImageInput im;
  im.grid = cell;
  im.width = (w + p - 1) / p * p;
  im.height = (h + p - 1) / p * p;
  if (dsv41_image_tokens(im.width, im.height) > limit) {
    const double aspect = double(h) / w;
    const double cols = std::sqrt((limit - 2) / aspect + 0.25) - 0.5;
    const double rows = cols * aspect;
    if (cols < 1) {
      im.width = cell;
      im.height = (limit - 2) / 2 * cell;
    } else if (rows < 1) {
      im.width = (limit - 3) * cell;
      im.height = cell;
    } else {
      const double scale = std::min(std::floor(cols) * cell / w, std::floor(rows) * cell / h);
      im.width = int(w * scale / p) * p;
      im.height = int(h * scale / p) * p;
    }
  }
  im.tokens = static_cast<int>(dsv41_image_tokens(im.width, im.height));
  if (im.width < 1 || im.height < 1 || im.tokens > limit)
    throw std::invalid_argument("DeepSeek image does not fit token budget");
  int cw = im.width, ch = im.height;
  const double ratio = double(sw) / sh;
  if (ratio > double(cw) / ch) ch = std::max(1, round_to_even(double(sh) / sw * cw));
  else if (ratio < double(cw) / ch) cw = std::max(1, round_to_even(ch * ratio));
  const int left = round_to_even((im.width - cw) * 0.5);
  const int top = round_to_even((im.height - ch) * 0.5);
  im.rgb.resize(size_t(im.width) * im.height * 3, 127);
  resample(rgb, sw, sh, im.rgb.data() + (top * im.width + left) * 3, cw, ch, im.width, false,
           Resampling::Pillow);
  return im;
}

ImageInput resize_image(const uint8_t* rgb, int width, int height, const ImagePreprocess& pp) {
  const bool hy41 = pp.grid == kHy41Patch;
  const int g = hy41 ? kHy41ImageGrid : pp.grid;
  const int cap = hy41 ? kHy41MaxCells : (pp.pixtral ? kPixtralTokens : kMaxImageTokens);
  if (!rgb || width < 1 || height < 1 || width > 16384 || height > 16384 ||
      !image_grid_supported(pp.grid) || pp.min_tokens < 1 || pp.min_tokens > pp.max_tokens ||
      pp.max_tokens > cap ||
      (hy41 && (pp.pixtral || pp.pad_to_grid || pp.native_size || pp.glimmer || pp.min_tokens < 4)))
    throw std::invalid_argument("image dimensions or token budget exceed supported limits");
  if (g == kDsv41ImageGrid) return dsv41_image(rgb, width, height, pp.max_tokens);
  if (pp.pixtral) return pixtral_image(rgb, width, height, pp.max_tokens);
  ImageInput out;
  out.grid = pp.grid;
  if (pp.glimmer) {
    // Select the nearest aspect ratio among floor/ceil pairs on the
    // merged patch grid. Equal ratios prefer the larger valid canvas.
    const double ratio = double(height) / width;
    const double h = std::min(double(height) / g, std::sqrt(pp.max_tokens * ratio));
    const double w = h / ratio;
    double best = 1e30;
    for (int rows : {std::max(1, int(h)), int(std::ceil(h))}) {
      for (int cols : {std::max(1, int(w)), int(std::ceil(w))}) {
        const int n = rows * cols;
        const double err = std::abs(double(rows) / cols - ratio);
        if (n > pp.max_tokens || err > best || (err == best && n <= out.tokens)) continue;
        out.height = rows * g;
        out.width = cols * g;
        out.tokens = n;
        best = err;
      }
    }
    if (!out.tokens) throw std::invalid_argument("image aspect ratio exceeds the Glimmer grid budget");
    out.rgb.resize(size_t(out.width) * out.height * 3);
    resample(rgb, width, height, out.rgb.data(), out.width, out.height, out.width, true);
    return out;
  }
  if (pp.native_size) {
    // The content keeps its size. Past the token ceiling it is the largest
    // aspect-preserving size whose padded grid fits (the same search as the
    // padded GLM canvas below).
    const auto align = [g](int n) { return (n + g - 1) / g * g; };
    const int64_t max_pixels = static_cast<int64_t>(pp.max_tokens) * g * g;
    int ch = height, cw = width;
    if (static_cast<int64_t>(align(height)) * align(width) > max_pixels) {
      int low = 1, high = height;
      ch = cw = 1;
      while (low <= high) {
        const int h = (low + high) / 2;
        const int w = std::max(1, static_cast<int>(static_cast<int64_t>(width) * h / height));
        if (static_cast<int64_t>(align(h)) * align(w) <= max_pixels) {
          ch = h;
          cw = w;
          low = h + 1;
        } else
          high = h - 1;
      }
    }
    const int th = align(ch), tw = align(cw);
    if (static_cast<int64_t>(th) * tw > max_pixels)
      throw std::invalid_argument("image does not fit the token budget at any size");
    out.width = tw;
    out.height = th;
    out.tokens = (tw / g) * (th / g);
    if (cw != tw || ch != th) {
      out.valid_width = cw;
      out.valid_height = ch;
    }
    out.rgb.resize(static_cast<size_t>(tw) * th * 3, 0);
    resample(rgb, width, height, out.rgb.data(), cw, ch, tw);
    return out;
  }
  if (pp.pad_to_grid) {
    if (pp.min_tokens < 16 || pp.max_tokens < 16)
      throw std::invalid_argument("image token budget must cover a 16-token canvas");
    const auto align = [g](int n) { return (n + g - 1) / g * g; };
    const int64_t min_pixels = static_cast<int64_t>(pp.min_tokens) * g * g;
    int th = align(height), tw = align(width);
    if (static_cast<int64_t>(th) * tw < min_pixels) {
      const double scale = std::sqrt(static_cast<double>(min_pixels) /
                                     (static_cast<double>(height) * width));
      th = align(static_cast<int>(std::ceil(height * scale)));
      tw = align(static_cast<int>(std::ceil(width * scale)));
    }
    if (static_cast<int64_t>(th) * tw > static_cast<int64_t>(pp.max_tokens) * g * g) {
      int low = 1, high = height;
      th = tw = g;
      while (low <= high) {
        const int h = (low + high) / 2;
        const int w = std::max(1, static_cast<int>(static_cast<int64_t>(width) * h / height));
        if (static_cast<int64_t>(align(h)) * align(w) <=
            static_cast<int64_t>(pp.max_tokens) * g * g) {
          th = align(h);
          tw = align(w);
          low = h + 1;
        } else
          high = h - 1;
      }
    }
    double scale = std::min(static_cast<double>(th) / height, static_cast<double>(tw) / width);
    if (static_cast<int64_t>(height) * width >= min_pixels) scale = std::min(1.0, scale);
    const int ch = std::max(1, std::min(th, static_cast<int>(std::floor(height * scale))));
    const int cw = std::max(1, std::min(tw, static_cast<int>(std::floor(width * scale))));
    out.width = tw;
    out.height = th;
    out.tokens = (tw / g) * (th / g);
    out.rgb.resize(static_cast<size_t>(tw) * th * 3, 0);
    resample(rgb, width, height, out.rgb.data(), cw, ch, tw);
    return out;
  }
  // smart_resize: nearest multiple of the grid, then the pixel budgets.
  // A side below the grid needs no special case: the min_pixels branch below
  // grows it, where the reference processor raises. The aspect bound matches
  // the reference.
  if (static_cast<double>(std::max(width, height)) / std::min(width, height) > 200.0)
    throw std::invalid_argument("image aspect ratio must be below 200");
  const int64_t min_pixels = static_cast<int64_t>(pp.min_tokens) * g * g,
                max_pixels = static_cast<int64_t>(pp.max_tokens) * g * g;
  int th = round_to_even(static_cast<double>(height) / g) * g,
      tw = round_to_even(static_cast<double>(width) / g) * g;
  // Hy4.1 checks the budget before imposing a one-cell floor. A narrow
  // image can round to zero and therefore take the minimum-area branch.
  if (!hy41 && pp.bicubic != Bicubic::Pillow) {
    th = std::max(g, th);
    tw = std::max(g, tw);
  }
  if (static_cast<int64_t>(th) * tw > max_pixels) {
    const double beta = std::sqrt(static_cast<double>(height) * width / max_pixels);
    th = std::max(g, static_cast<int>(std::floor(height / beta / g)) * g);
    tw = std::max(g, static_cast<int>(std::floor(width / beta / g)) * g);
  } else if (static_cast<int64_t>(th) * tw < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * width));
    th = std::max(g, static_cast<int>(std::ceil(height * beta / g)) * g);
    tw = std::max(g, static_cast<int>(std::ceil(width * beta / g)) * g);
  }
  out.width = tw;
  out.height = th;
  out.tokens = hy41 ? hy41_image_tokens(tw, th) : (tw / g) * (th / g);
  out.rgb.resize(static_cast<size_t>(tw) * th * 3);
  auto mode = hy41 ? Resampling::TorchUint8 : Resampling::Floating;
  if (pp.bicubic == Bicubic::Pillow) mode = Resampling::Pillow;
  if (pp.bicubic == Bicubic::OpenCV) mode = Resampling::OpenCV;
  resample(rgb, width, height, out.rgb.data(), tw, th, tw, false, mode);
  return out;
}
ImageInput resize_hy41_video_frame(const uint8_t* rgb, int width, int height, int frames) {
  if (!rgb || width < 1 || height < 1 || width > 16384 || height > 16384 ||
      frames < 1 || frames > kHy41MaxVideoFrames ||
      std::max(width, height) > 200 * std::min(width, height))
    throw std::invalid_argument("invalid Hy4.1 video dimensions or frame count");
  // HYV4VLVideoProcessor.smart_resize floors both scaled sides to the
  // merged grid. For each possible row count, intersect the attainable
  // column interval with both budgets. One cell is the floor on each axis.
  constexpr int g = kHy41ImageGrid;
  for (int rows = std::max(1, height / g); rows >= 1; --rows) {
    const int low = rows == 1 ? 1 : std::max(1, width * rows / height);
    const int high = std::max(1, (width * (rows + 1) - 1) / height);
    const int cols = std::min({high, std::max(1, width / g), kHy41MaxVideoCells / rows,
                               kHy41MaxVideoTokens / (frames * rows) - 1});
    if (cols < low) continue;
    ImageInput frame;
    frame.grid = kHy41Patch;
    frame.frame_offsets = {0};  // rebound when the template marker is expanded
    frame.width = cols * g;
    frame.height = rows * g;
    frame.tokens = rows * (cols + 1);
    frame.rgb.resize(size_t(frame.width) * frame.height * 3);
    resample(rgb, width, height, frame.rgb.data(), frame.width, frame.height, frame.width, true,
             Resampling::TorchUint8);
    return frame;
  }
  throw std::invalid_argument("Hy4.1 video exceeds the visual token budget");
}
ImageInput resize_glm_image(const uint8_t* rgb, int width, int height, int max_tokens) {
  ImagePreprocess pp;
  pp.grid = kGlmImageGrid;
  pp.max_tokens = max_tokens;
  return resize_image(rgb, width, height, pp);
}
void composite_on_checkerboard(const uint8_t* rgba, int width, int height, uint8_t* rgb) {
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) {
      const size_t i = static_cast<size_t>(y) * width + x;
      const uint32_t a = rgba[i * 4 + 3];
      const uint32_t square = ((x / 8 + y / 8) % 2 == 0) ? 204 : 153;
      for (int c = 0; c < 3; ++c)
        rgb[i * 3 + c] = static_cast<uint8_t>((rgba[i * 4 + c] * a + square * (255 - a) + 127) / 255);
    }
}
// Decode a WebP bitstream to packed 8-bit RGB, compositing alpha on white,
// or on the checkerboard for a family whose processor does.
namespace {
void decode_webp_rgb(const std::string& data, std::vector<uint8_t>* rgb, int* width, int* height,
                     bool checkerboard, bool drop_alpha) {
  simplewebp* image = nullptr;
  if (simplewebp_load_from_memory(const_cast<char*>(data.data()), data.size(), nullptr, &image) !=
          SIMPLEWEBP_NO_ERROR ||
      image == nullptr)
    throw std::invalid_argument("cannot decode WebP image");
  struct Guard {
    simplewebp* image;
    ~Guard() { simplewebp_unload(image); }
  } guard{image};

  size_t w = 0, h = 0;
  simplewebp_get_dimensions(image, &w, &h);
  if (w < 1 || h < 1 || static_cast<int64_t>(w) * h > 32 * 1024 * 1024)
    throw std::invalid_argument("invalid image or image exceeds 32 megapixels");

  std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);
  if (simplewebp_decode(image, rgba.data(), nullptr) != SIMPLEWEBP_NO_ERROR)
    throw std::invalid_argument("cannot decode WebP image");

  rgb->resize(static_cast<size_t>(w) * h * 3);
  if (checkerboard) {
    composite_on_checkerboard(rgba.data(), static_cast<int>(w), static_cast<int>(h), rgb->data());
    *width = static_cast<int>(w);
    *height = static_cast<int>(h);
    return;
  }
  for (size_t i = 0, n = static_cast<size_t>(w) * h; i < n; ++i) {
    const uint32_t a = rgba[i * 4 + 3];
    for (int c = 0; c < 3; ++c) {
      const uint32_t v = rgba[i * 4 + c];
      (*rgb)[i * 3 + c] =
          static_cast<uint8_t>(drop_alpha || a == 255 ? v : (v * a + 255 * (255 - a) + 127) / 255);
    }
  }
  *width = static_cast<int>(w);
  *height = static_cast<int>(h);
}
}  // namespace

ImageInput prepare_image(const minijson::Value& value, const std::string& param,
                         const ImagePreprocess& pp) {
  const auto* url = value.find("url");
  if (!value.is_object() || !url || !url->is_string())
    throw ImageInputError("image_url must contain a string url", param + ".url");
  ImagePreprocess spec = pp;
  if (const auto* detail = value.find("detail")) {
    if (!detail->is_string() || (detail->as_string() != "auto" && detail->as_string() != "high" &&
                                 detail->as_string() != "low"))
      throw ImageInputError("image detail must be auto, high or low", param + ".detail");
    if (detail->as_string() == "low") spec.max_tokens = spec.low_detail_tokens;
  }
  const auto s = url->as_string();
  const bool png = s.starts_with("data:image/png;base64,"),
             jpeg = s.starts_with("data:image/jpeg;base64,"),
             webp = s.starts_with("data:image/webp;base64,");
  if (!png && !jpeg && !webp)
    throw ImageInputError(
        "use a base64 data URI with image/png, image/jpeg or image/webp; "
        "remote URLs are not supported",
        param + ".url");
  try {
    const std::string data = decode_base64(s.substr(s.find(',') + 1), 20 * 1024 * 1024);
    if ((png && !std::string_view(data).starts_with("\x89PNG\r\n\x1a\n")) ||
        (jpeg && !std::string_view(data).starts_with("\xff\xd8\xff")) ||
        (webp &&
         !(std::string_view(data).size() >= 12 && std::string_view(data).substr(0, 4) == "RIFF" &&
           std::string_view(data).substr(8, 4) == "WEBP")))
      throw std::invalid_argument("image MIME type does not match its bytes");
    int w = 0, h = 0, channels = 0;
    if (webp) {
      std::vector<uint8_t> rgb;
      decode_webp_rgb(data, &rgb, &w, &h, spec.checkerboard_alpha, spec.grid == kDsv41ImageGrid);
      return resize_image(rgb.data(), w, h, spec);
    }
    const auto* bytes = reinterpret_cast<const stbi_uc*>(data.data());
    if (!stbi_info_from_memory(bytes, static_cast<int>(data.size()), &w, &h, &channels) || w < 1 ||
        h < 1 || static_cast<int64_t>(w) * h > 32 * 1024 * 1024)
      throw std::invalid_argument("invalid image or image exceeds 32 megapixels");
    // A PNG may carry transparency (an alpha channel, or a tRNS chunk the
    // header probe does not report): decode it with alpha and composite.
    const bool with_alpha = png && (spec.checkerboard_alpha || spec.pixtral);
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(bytes, static_cast<int>(data.size()), &w, &h, &channels, with_alpha ? 4 : 3),
        stbi_image_free);
    if (!pixels) throw std::invalid_argument("cannot decode image");
    if (with_alpha) {
      std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
      if (spec.pixtral) {
        for (int i = 0; i < w * h; ++i) {
          const int a = pixels.get()[4 * i + 3];
          for (int c = 0; c < 3; ++c)
            rgb[3 * i + c] = (a * pixels.get()[4 * i + c] + 255 * (255 - a) + 127) / 255;
        }
      } else {
        composite_on_checkerboard(pixels.get(), w, h, rgb.data());
      }
      pixels.reset();
      return resize_image(rgb.data(), w, h, spec);
    }
    return resize_image(pixels.get(), w, h, spec);
  } catch (const std::invalid_argument& e) {
    throw ImageInputError(e.what(), param + ".url");
  }
}
ImageInput prepare_glm_image(const minijson::Value& value, const std::string& param) {
  return prepare_image(value, param, ImagePreprocess{});
}
}  // namespace dgpp::serve
