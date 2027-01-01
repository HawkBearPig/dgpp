#pragma once

#include <cstdint>
#include <stdexcept>

namespace dgpp {

// The target and MTP use the same block table. If the draft still needs
// the suffix's first token, catch-up writes row position - 1. Even a
// complete block containing that row must be private to the reader.
// Admission, disk restores and both session implementations use this count.
inline int64_t shared_prefix_blocks(int64_t position, int64_t block_tokens, int64_t mtp_position) {
  if (block_tokens <= 0) return 0;
  return (mtp_position == position - 1 ? position - 1 : position) / block_tokens;
}

template <class Pool, class Meta, class Stream>
void attach_prefix_blocks(Pool& pool, int req, const Meta& meta, int64_t block_tokens, bool mtp, Stream stream) {
  const int64_t full = meta.position / block_tokens;
  if (static_cast<int64_t>(meta.full_blocks.size()) != full)
    throw std::invalid_argument("session_attach: block list does not match the position");
  const int64_t shared = shared_prefix_blocks(meta.position, block_tokens, mtp ? meta.mtp_position : -1);
  if (!pool.share_blocks_into(req, meta.full_blocks.data(), shared, stream))
    throw std::runtime_error("session_attach: could not share the prefix blocks");
  if (shared == full && meta.position % block_tokens == 0) return;
  const int32_t source = shared < full ? meta.full_blocks.back() : meta.partial_block;
  if (source < 0) throw std::invalid_argument("session_attach: the snapshot lacks its partial block");
  if (!pool.ensure_request_blocks(req, meta.position, stream))
    throw std::runtime_error("session_attach: cache pool exhausted");
  pool.copy_block_contents(source, pool.request_table_row(req)[shared], stream);
}

}  // namespace dgpp
