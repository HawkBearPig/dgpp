#pragma once

#include "serve/vision_frontend.hpp"

namespace dgpp::serve {
inline ImagePreprocess hy41_image_preprocess() {
  ImagePreprocess pp;
  pp.grid = kHy41Patch;
  pp.min_tokens = 4;
  pp.max_tokens = kHy41MaxCells;
  pp.pad_to_grid = false;
  return pp;
}

class Hy41VisionFrontend : public VisionFrontend {
 public:
  Hy41VisionFrontend(const text::Tokenizer* tok, const text::ChatTemplate* tpl, ImageTokens ids)
      : VisionFrontend(tok, tpl,
                       {ids, "<｜hy_image▁start:opensource｜>", "<｜hy_image▁pad:opensource｜>",
                        "<｜hy_image▁end:opensource｜>", hy41_image_preprocess(),
                        kHy41VideoTokens.pad, "<｜hy_video▁pad:opensource｜>"}) {}
};
}  // namespace dgpp::serve
