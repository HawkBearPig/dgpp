#include "serve/frontend.hpp"
#include "serve/image_inputs.hpp"

namespace dgpp::serve {
ModelFrontend::ChatInput Dsv41Frontend::prepare_chat(const minijson::Value& globals) const {
  ChatInput out;
  size_t bytes = 0;
  text::Dsv41Prompt::ImageHandler handler;
  if (images_) {
    handler = [&](const minijson::Value& url, const std::string& field, int64_t offset) {
      ImagePreprocess pp;
      pp.grid = kDsv41ImageGrid;
      auto im = prepare_image(url, field, pp);
      if (im.rgb.size() > kMaxRequestImageBytes - bytes)
        throw ImageInputError("decoded images exceed the request byte limit", field);
      bytes += im.rgb.size();
      im.offset = offset;
      out.images.push_back(std::move(im));
      return out.images.back().tokens;
    };
  }
  out.tokens = text::Dsv41Prompt::encode(*tok_, globals, encoding_, handler);
  validate_image_inputs(out.images, out.tokens.size());
  return out;
}
}  // namespace dgpp::serve
