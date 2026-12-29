#pragma once

#include "serve/image_inputs.hpp"

namespace dgpp::serve {
struct VideoInput {
  std::vector<ImageInput> segments;
  std::vector<double> timestamps;  // one per temporal pair for models with timestamp text
};
bool native_video_available();
// Inline MP4/WebM, sampled uniformly over the whole clip. MiniMax defaults
// to 1 fps in eight-frame segments. Glimmer defaults to 2 fps in temporal
// pairs and caps the clip at 600 frames. Hy4.1 uses individual frames.
// Ling samples up to 512 frames, with a timestamp at each pair's midpoint.
enum class VideoProcessor { MiniMax, Glimmer, Hy41, Ling };
VideoInput prepare_video(const minijson::Value&, const std::string& param, size_t byte_budget, VideoProcessor);
inline VideoInput prepare_minimax_video(const minijson::Value& value, const std::string& param,
                                 size_t byte_budget = kMaxRequestImageBytes) {
  return prepare_video(value, param, byte_budget, VideoProcessor::MiniMax);
}
}  // namespace dgpp::serve
