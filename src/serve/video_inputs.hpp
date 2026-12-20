#pragma once

#include "serve/image_inputs.hpp"

namespace dgpp::serve {
struct VideoInput {
  std::vector<ImageInput> segments;
  std::vector<double> timestamps;  // one timestamp per temporal patch (two frames)
};
bool native_video_available();
// Inline MP4/WebM, sampled uniformly over the whole clip. MiniMax defaults
// to 1 fps in eight-frame segments. Glimmer defaults to 2 fps in temporal
// pairs and caps the clip at 600 frames.
enum class VideoProcessor { MiniMax, Glimmer };
VideoInput prepare_video(const minijson::Value&, const std::string& param, size_t byte_budget, VideoProcessor);
inline VideoInput prepare_minimax_video(const minijson::Value& value, const std::string& param,
                                 size_t byte_budget = kMaxRequestImageBytes) {
  return prepare_video(value, param, byte_budget, VideoProcessor::MiniMax);
}
}  // namespace dgpp::serve
