#include <algorithm>
#include <stdexcept>

#include "models/hy41/forward.hpp"
#include "models/hy41/image_positions.hpp"
#include "models/hy41/vision.hpp"

namespace dgpp {
namespace {
using Images = std::vector<ImageInput>;

// PrefillTask owns pixels across yields. Only the current walk can use
// them, even if a vision error unwinds a partially advanced cursor.
struct ImageScope {
  const Images*& bound;
  ImageScope(const Images*& target, const Images* images) : bound(target) { bound = images; }
  ~ImageScope() { bound = nullptr; }
};

void validate(const Hy41TextConfig& c, const std::vector<int64_t>& ids, const Images& images,
              int64_t start) {
  if (images.empty()) return;
  if (!c.vision) throw std::invalid_argument("Hy4.1-flash checkpoint has no vision tower");
  validate_image_inputs(images, start + ids.size(), true);
  auto expect = [&](int64_t position, int id) {
    if (position >= start && ids.at(position - start) != id)
      throw std::invalid_argument("Hy4.1-flash media token mismatch");
  };
  // Consecutive video frames share one pair of delimiters. Each frame
  // still starts a new M-RoPE block and has independent tower attention.
  for (size_t i = 0; i < images.size();) {
    const auto& first = images[i];
    const bool video = first.is_video();
    const size_t begin = i;
    if (first.offset < 1) throw std::invalid_argument("Hy4.1-flash missing media start");
    expect(first.offset - 1, video ? kHy41VideoTokens.start : c.image_start_token_id);
    int64_t end = first.offset;
    do {
      const auto& frame = images[i++];
      if (frame.grid != kHy41Patch || frame.width != first.width || frame.height != first.height ||
          frame.is_video() != video)
        throw std::invalid_argument("Hy4.1-flash inconsistent media grid");
      end += frame.tokens;
      for (int64_t p = std::max(start, frame.offset); p < end; ++p)
        expect(p, video ? c.video_token_id : c.image_token_id);
    } while (video && i < images.size() && images[i].offset == end);
    if (end >= start + static_cast<int64_t>(ids.size()) ||
        (video && (i - begin > kHy41MaxVideoFrames || end - first.offset > kHy41MaxVideoTokens)))
      throw std::invalid_argument("Hy4.1-flash invalid media boundaries");
    expect(end, video ? kHy41VideoTokens.end : c.image_end_token_id);
  }
}
}  // namespace

Hy41Model::Outputs Hy41Model::session_prefill_images(int req, const std::vector<int64_t>& ids,
                                                     const Images& images,
                                                     const std::vector<int64_t>& boundaries,
                                                     SnapshotRequest* snap) {
  validate(cfg_, ids, images, 0);
  ImageScope scope(images_, &images);
  return Base::session_prefill(req, ids, boundaries, snap);
}

Hy41Model::Outputs Hy41Model::session_prefill_resume_images(int req,
                                                            const std::vector<int64_t>& ids,
                                                            const Images& images,
                                                            const std::vector<int64_t>& boundaries,
                                                            SnapshotRequest* snap) {
  validate(cfg_, ids, images, session_position(req));
  ImageScope scope(images_, &images);
  return Base::session_prefill_resume(req, ids, boundaries, snap);
}

Hy41Model::PrefillCursor Hy41Model::session_prefill_begin(int req, const std::vector<int64_t>& ids,
                                                          int64_t reserve, int64_t chunk,
                                                          const std::vector<int64_t>& boundaries,
                                                          SnapshotRequest* snap, int64_t attach,
                                                          const Images* images) {
  if (images) validate(cfg_, ids, *images, 0);
  return {Base::session_prefill_begin(req, ids, reserve, chunk, boundaries, snap, attach), images};
}

bool Hy41Model::session_prefill_advance(PrefillCursor& cursor, int64_t chunk) {
  ImageScope scope(images_, cursor.images);
  return Base::session_prefill_advance(cursor, chunk);
}

void Hy41Model::apply_images(const RowRun& run, const RowInputs& in) {
  const hy41::PositionPages pages{pool_.mrope(), pool_.device_tables(), int(pool_.total_blocks()),
                                  in.req_ids, in.pos};
  if (!images_ || images_->empty() || run.decode) {
    hy41::text_positions(pages, in.spans, in.num_requests, stream_);
    return;
  }
  if (run.num_spans) throw std::logic_error("Hy4.1-flash image in a grouped text walk");
  const int64_t end = run.pos0 + run.T;
  int64_t next = run.pos0;
  for (const auto& image : *images_) {
    const int64_t begin = std::max(run.pos0, image.offset);
    const int64_t stop = std::min(end, image.offset + image.tokens);
    if (begin >= stop) continue;
    hy41::fragment_positions(pages, next - run.pos0, begin - next, 0, 0, 0, stream_);
    hy41::fragment_positions(pages, begin - run.pos0, stop - begin, begin - image.offset,
                             image.height / kHy41ImageGrid, image.width / kHy41ImageGrid + 1,
                             stream_);
    next = stop;
  }
  hy41::fragment_positions(pages, next - run.pos0, end - next, 0, 0, 0, stream_);
  vision_->apply(*images_, run.pos0, run.T, streams_, weights_.back(), gemm_, gemm_ws_,
                 gemm_ws_bytes_, stream_);
}
}  // namespace dgpp
