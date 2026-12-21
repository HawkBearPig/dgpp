#include "models/dsv41/model.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

#include "common/cuda_check.hpp"
#include "kernels/qwen_vision.hpp"

namespace dgpp {
namespace {
using Images = std::vector<ImageInput>;
struct ImageScope {
  const Images*& slot;
  const Images* previous;
  ImageScope(const Images*& slot, const Images* images)
      : slot(slot), previous(std::exchange(slot, images && !images->empty() ? images : nullptr)) {}
  ~ImageScope() { slot = previous; }
};
}  // namespace

void Dsv41Model::validate_images(const std::vector<int64_t>& ids, const Images& images, int64_t start) const {
  if (!vision_) throw std::invalid_argument("DeepSeek: checkpoint has no enabled vision tower");
  if (start < 0 || ids.size() > size_t(std::numeric_limits<int64_t>::max() - start))
    throw std::invalid_argument("DeepSeek image prefill: invalid position range");
  validate_image_inputs(images, size_t(start) + ids.size());
  for (const auto& im : images) {
    if (im.grid != kDsv41ImageGrid) throw std::invalid_argument("DeepSeek image prefill: wrong pixel grid");
    for (int64_t pos = std::max(start, im.offset); pos < im.offset + im.tokens; ++pos)
      if (ids[pos - start] != cfg_.image_token_id)
        throw std::invalid_argument("DeepSeek image prefill: image span contains a text token");
  }
}

Dsv41Model::Outputs Dsv41Model::session_prefill_images(int req, const std::vector<int64_t>& ids,
                                                       const Images& images, const std::vector<int64_t>& boundaries,
                                                       SnapshotRequest* snap) {
  validate_images(ids, images);
  ImageScope scope(active_images_, &images);
  return Base::session_prefill(req, ids, boundaries, snap);
}

Dsv41Model::Outputs Dsv41Model::session_prefill_resume_images(int req, const std::vector<int64_t>& ids,
                                                              const Images& images, const std::vector<int64_t>& boundaries,
                                                              SnapshotRequest* snap) {
  check_req(req, "session_prefill_resume_images");
  validate_images(ids, images, session_pos_[req]);
  ImageScope scope(active_images_, &images);
  return Base::session_prefill_resume(req, ids, boundaries, snap);
}

Dsv41Model::PrefillCursor Dsv41Model::session_prefill_begin(
    int req, const std::vector<int64_t>& prompt, int64_t reserve, int64_t chunk,
    const std::vector<int64_t>& boundaries, SnapshotRequest* snap, int64_t attach, const Images* images) {
  if (images && !images->empty()) validate_images(prompt, *images);
  auto cursor = Base::session_prefill_begin(req, prompt, reserve, chunk, boundaries, snap, attach);
  return {std::move(cursor), images && !images->empty() ? images : nullptr};
}

bool Dsv41Model::session_prefill_advance(PrefillCursor& cursor, int64_t chunk) {
  ImageScope scope(active_images_, cursor.images);
  const bool done = Base::session_prefill_advance(cursor, chunk);
  if (done) cursor.images = nullptr;
  return done;
}

void Dsv41Model::stage_image_mask(int64_t first, int rows) {
  DGPP_CUDA_OK(cudaMemsetAsync(image_mask_, 0, rows, stream_));
  for (const auto& im : *active_images_) {
    const int64_t begin = std::max(first, im.offset);
    const int64_t end = std::min(first + rows, im.offset + im.tokens);
    if (begin < end) DGPP_CUDA_OK(cudaMemsetAsync(image_mask_ + (begin - first), 1, end - begin, stream_));
  }
}

void Dsv41Model::apply_image_embeddings(int64_t first, int rows) {
  const int h = cfg_.hidden_size;
  for (const auto& im : *active_images_) {
    const int64_t begin = std::max(first, im.offset);
    const int64_t end = std::min(first + rows, im.offset + im.tokens);
    if (begin >= end) continue;
    // Encode the full grid even when the first visible row follows a
    // snapshot cut inside the image. Replace all four mHC streams after
    // the embedding gather (and any vocabulary-shard reduction).
    const auto* src = vision_->encode(im) + (begin - im.offset) * h;
    qwen_image_broadcast(src, cur_ + (begin - first) * 4 * h, end - begin, h, stream_);
  }
}
}  // namespace dgpp
