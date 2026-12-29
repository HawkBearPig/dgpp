#include "serve/vision_frontend.hpp"

#include <iomanip>
#include <locale>
#include <sstream>
#include <utility>

#include "serve/video_inputs.hpp"

namespace dgpp::serve {
VisionFrontend::VisionFrontend(const dgpp::text::Tokenizer* tok,
                               const dgpp::text::ChatTemplate* tpl, VisionSpec spec,
                               bool model_opens_thinking)
    : TextFrontend(tok, tpl, model_opens_thinking), spec_(std::move(spec)) {
  const auto single = [&](const std::string& text, int64_t id, const char* what) {
    const auto ids = encode_text(text);
    if (ids.size() != 1 || ids.front() != id)
      throw std::invalid_argument(std::string("vision frontend: ") + what +
                                  " does not tokenize to the checkpoint's media token id");
  };
  single(spec_.start_text, spec_.ids.start, "the image start marker");
  single(spec_.pad_text, spec_.ids.pad, "the image pad token");
  single(spec_.end_text, spec_.ids.end, "the image end marker");
  if (spec_.preprocess.glimmer) {
    single("<|vid_start|>", 200082, "the video start marker");
    single("<|vid_end|>", 200083, "the video end marker");
    single("<|vid_frame_separator|>", 200087, "the frame separator");
  }
  if (spec_.preprocess.grid == kHy41Patch) {
    single("<｜hy_video▁start:opensource｜>", kHy41VideoTokens.start, "the video start marker");
    single("<｜hy_video▁end:opensource｜>", kHy41VideoTokens.end, "the video end marker");
  }
  if (spec_.preprocess.grid == kQwenImageGrid && spec_.video_id >= 0) {
    single("<|video_start|>", 157160, "the video start marker");
    single("<|video_end|>", 157161, "the video end marker");
  }
  if (spec_.video_id >= 0) single(spec_.video_text, spec_.video_id, "the video pad token");
}
bool VisionFrontend::supports_video() const {
  return spec_.video_id >= 0 && native_video_available();
}

// Glimmer escapes every special token in user text. Its Jinja template
// inserts one trusted marker per media part, which the processor expands
// after tokenization. A video keeps its own delimiters and timestamps.
ModelFrontend::ChatInput VisionFrontend::prepare_glimmer(const minijson::Value& globals) const {
  const auto prompt = encode_text(render_chat(globals));
  std::vector<VideoInput> media;
  size_t budget = kMaxRequestImageBytes;
  for (const auto& message : globals.at("messages").items()) {
    const auto* content = message.find("content");
    if (!content || !content->is_array()) continue;
    for (const auto& part : content->items()) {
      const auto* type = part.find("type");
      if (!type || !type->is_string()) continue;
      const std::string field(type->as_string());
      if (field != "image_url" && field != "video_url") continue;
      auto& input = media.emplace_back();
      if (field == "image_url")
        input.segments.push_back(prepare_image(part.at(field), field, spec_.preprocess));
      else
        input = prepare_video(part.at(field), field, budget, VideoProcessor::Glimmer);
      for (const auto& im : input.segments) {
        if (im.rgb.size() > budget) throw ImageInputError("decoded media exceed 256 MiB", field);
        budget -= im.rgb.size();
      }
    }
  }
  ChatInput result;
  size_t next = 0;
  for (const auto token : prompt) {
    const bool video = token == spec_.video_id;
    if (!video && token != spec_.ids.pad) {
      result.tokens.push_back(token);
      continue;
    }
    if (next == media.size() || media[next].segments.empty() ||
        video != media[next].segments.front().is_video())
      throw ImageInputError("unexpected media marker in Glimmer prompt", "messages");
    auto& input = media[next++];
    result.tokens.push_back(video ? 200082 : spec_.ids.start);
    for (size_t i = 0; i < input.segments.size(); ++i) {
      auto& im = input.segments[i];
      if (video) {
        if (i) result.tokens.push_back(200087);
        std::ostringstream timestamp;
        timestamp.imbue(std::locale::classic());
        timestamp << "Time: " << std::fixed << std::setprecision(1) << input.timestamps.at(i) << "s";
        const auto ids = encode_text(timestamp.str());
        result.tokens.insert(result.tokens.end(), ids.begin(), ids.end());
      }
      im.offset = static_cast<int64_t>(result.tokens.size());
      if (video) im.frame_offsets.push_back(im.offset);
      result.tokens.insert(result.tokens.end(), im.tokens, token);
      result.images.push_back(std::move(im));
    }
    result.tokens.push_back(video ? 200083 : spec_.ids.end);
  }
  if (next != media.size()) throw ImageInputError("missing Glimmer media marker", "messages");
  validate_image_inputs(result.images, result.tokens.size(), true);
  return result;
}

ModelFrontend::ChatInput VisionFrontend::prepare_chat(const minijson::Value& globals) const {
  if (spec_.preprocess.glimmer) return prepare_glimmer(globals);
  const bool hy41 = spec_.preprocess.grid == kHy41Patch;
  const bool ling = spec_.preprocess.grid == kQwenImageGrid && spec_.video_id >= 0;
  using V = minijson::Value;
  ChatInput out;
  std::vector<V> messages;
  std::vector<size_t> media_ends;
  size_t image_bytes = 0;
  const auto& original = globals.at("messages").items();
  for (size_t i = 0; i < original.size(); ++i) {
    const auto& msg = original[i];
    std::vector<minijson::Member> fields;
    for (const auto& field : msg.members()) {
      if (field.key != "content" || !field.value.is_array()) {
        fields.push_back(field);
        continue;
      }
      std::vector<V> parts;
      for (size_t j = 0; j < field.value.items().size(); ++j) {
        const auto& part = field.value.items()[j];
        const auto* type = part.find("type");
        const bool video = type && type->is_string() && type->as_string() == "video_url";
        if (!video && (!type || !type->is_string() || type->as_string() != "image_url")) {
          parts.push_back(part);
          continue;
        }
        const std::string field = video ? "video_url" : "image_url";
        const std::string where =
            "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "]." + field;
        if (video && !supports_video())
          throw ImageInputError("this model or build does not support video inputs", where);
        VideoInput media;
        if (video) {
          const auto processor = hy41 ? VideoProcessor::Hy41 : ling ? VideoProcessor::Ling : VideoProcessor::MiniMax;
          media = prepare_video(part.at(field), where, kMaxRequestImageBytes - image_bytes, processor);
        } else
          media.segments.push_back(prepare_image(part.at(field), where, spec_.preprocess));
        std::string placeholder;
        if (video && ling) placeholder = "<|video_start|>";
        size_t timestamp = 0;
        for (auto& image : media.segments) {
          if (image.rgb.size() > kMaxRequestImageBytes - image_bytes)
            throw ImageInputError("decoded media exceeds the 256 MiB request byte limit", where);
          image_bytes += image.rgb.size();
          if (hy41) {
            out.images.push_back(std::move(image));
            continue;
          }
          for (int span = 0; span < image.spans(); ++span) {
            if (video) {
              std::ostringstream time;
              time.imbue(std::locale::classic());
              time << (ling ? "<" : "]<]") << std::fixed << std::setprecision(1)
                   << media.timestamps.at(timestamp++) << (ling ? " seconds>" : " seconds[>[");
              placeholder += time.str();
            }
            placeholder += spec_.start_text;
            for (int k = 0; k < image.span_tokens(); ++k)
              placeholder += video ? spec_.video_text : spec_.pad_text;
            placeholder += spec_.end_text;
          }
          out.images.push_back(std::move(image));
        }
        if (video && ling) placeholder += "<|video_end|>";
        if (hy41) {
          // One typed part per clip preserves Jinja's numbering and role
          // checks. All of its frames expand inside the same delimiters.
          parts.push_back(V::make_object({{"type", V::make_string(video ? "video" : "image")}}));
          media_ends.push_back(out.images.size());
        } else
          parts.push_back(V::make_object({{"type", V::make_string("text")},
                                          {"text", V::make_owned_string(std::move(placeholder))}}));
      }
      fields.push_back({field.key, V::make_array(std::move(parts))});
    }
    messages.push_back(V::make_object(std::move(fields)));
  }
  std::vector<minijson::Member> fields;
  for (const auto& f : globals.members())
    fields.push_back(f.key == "messages" ? minijson::Member{f.key, V::make_array(messages)} : f);
  out.tokens = encode_text(render_chat(V::make_object(std::move(fields))));
  if (hy41) {
    size_t length = out.tokens.size(), next = 0, part = 0, copied = 0;
    for (const auto& image : out.images) length += image.tokens;
    std::vector<int64_t> expanded;
    if (!out.images.empty()) expanded.reserve(length);
    for (size_t i = 0; i < out.tokens.size(); ++i) {
      const auto id = out.tokens[i];
      const bool video = id == kHy41VideoTokens.start;
      if (!video && id != spec_.ids.start) {
        if (id == spec_.ids.pad || id == spec_.ids.end || id == kHy41VideoTokens.pad ||
            id == kHy41VideoTokens.end)
          throw ImageInputError("unexpected Hy4.1 media marker", "messages");
        continue;
      }
      const auto ids = video ? kHy41VideoTokens : spec_.ids;
      if (next == out.images.size() || video != out.images[next].is_video() ||
          i + 2 >= out.tokens.size() || out.tokens[i + 1] != ids.pad || out.tokens[i + 2] != ids.end)
        throw ImageInputError("unexpected Hy4.1 media marker", "messages");
      expanded.insert(expanded.end(), out.tokens.begin() + copied, out.tokens.begin() + i + 1);
      const size_t end = media_ends.at(part++);
      for (; next < end; ++next) {
        auto& im = out.images[next];
        im.offset = static_cast<int64_t>(expanded.size());
        if (video) im.frame_offsets.front() = im.offset;
        expanded.insert(expanded.end(), im.tokens, ids.pad);
      }
      copied = i + 2;  // keep the end marker with the next run of text
      i += 2;
    }
    if (next != out.images.size()) throw ImageInputError("missing Hy4.1 media marker", "messages");
    if (out.images.empty()) return out;
    expanded.insert(expanded.end(), out.tokens.begin() + copied, out.tokens.end());
    out.tokens = std::move(expanded);
    validate_image_inputs(out.images, out.tokens.size(), true);
    return out;
  }
  if (out.images.empty()) return out;
  size_t pos = 0;
  const auto is_media = [&](int64_t id) {
    return id == spec_.ids.pad || (spec_.video_id >= 0 && id == spec_.video_id);
  };
  for (auto& im : out.images) {
    const int64_t pad = im.is_video() ? spec_.video_id : spec_.ids.pad;
    for (int span = 0; span < im.spans(); ++span) {
      while (pos < out.tokens.size() && !is_media(out.tokens[pos])) ++pos;
      if (!span) im.offset = static_cast<int64_t>(pos);
      if (im.is_video()) im.frame_offsets.push_back(static_cast<int64_t>(pos));
      if (pos == 0 || pos == out.tokens.size() || out.tokens[pos - 1] != spec_.ids.start)
        throw ImageInputError("media markers in message text conflict with media inputs",
                              "messages");
      for (int j = 0; j < im.span_tokens(); ++j)
        if (pos >= out.tokens.size() || out.tokens[pos++] != pad)
          throw ImageInputError("media token expansion did not match media inputs", "messages");
      if (pos >= out.tokens.size() || out.tokens[pos] != spec_.ids.end)
        throw ImageInputError("media token expansion did not match media inputs", "messages");
    }
  }
  for (; pos < out.tokens.size(); ++pos)
    if (is_media(out.tokens[pos]))
      throw ImageInputError("extra media markers in message text", "messages");
  validate_image_inputs(out.images, out.tokens.size(), spec_.video_id >= 0);
  return out;
}
}  // namespace dgpp::serve
