#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace dgpp {

// Byte ranges of this rank's hash heads in the actual checkpoint shards.
// Loaders supply codes first, then block scales, both in lookup order.
struct NgramExtent {
  std::string path;
  uint64_t offset;
  uint64_t bytes;
};

// Empty keeps the original checkpoint-backed path. Independent of the
// resident layer images and of whether the table ends up on the device.
std::string ngram_cache_dir();

// Returns a local file containing the concatenated extents starting at
// byte zero, followed by identity and checksum metadata. Throws on a
// staging error. A configured cache must never silently serve over NFS.
std::string cache_ngram_table(const std::string& dir, std::span<const NgramExtent> extents);

}  // namespace dgpp
