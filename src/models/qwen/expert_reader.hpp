#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <unistd.h>
#include <vector>

#include "loaders/safetensors.hpp"

namespace dgpp::qwen_detail {

struct ExpertReadStats {
  uint64_t direct_bytes = 0;  // physical bytes, including page alignment
  uint64_t mapped_bytes = 0;  // logical bytes copied on fallback
  size_t reads = 0;
};

// One reader per layer worker. The shard puts the FP8 weights and their
// small F32 scale grids next to one another, but its offsets and the weight
// bump's destinations need not be page-aligned. Read each run into one
// aligned buffer and scatter only the requested bytes into the bump.
// The opener transfers ownership of a descriptor or returns -1 for mmap.
template <class Open>
ExpertReadStats read_expert_weights(std::vector<RawTensorCopy>& copies, Open open_shard) {
  if (copies.empty()) return {};
  constexpr uint64_t align = 4096;
  constexpr uint64_t capacity = 16u << 20;
  constexpr uint64_t max_gap = 64u << 10;
  const auto align_down = [](uint64_t offset) { return offset & ~(align - 1); };
  const auto align_up = [](uint64_t offset) { return (offset + align - 1) & ~(align - 1); };
  std::unique_ptr<void, decltype(&std::free)> buffer(std::aligned_alloc(align, capacity), std::free);
  std::sort(copies.begin(), copies.end(), [](const RawTensorCopy& a, const RawTensorCopy& b) {
    if (a.tensor->owner != b.tensor->owner)
      return std::less<const SafetensorsFile*>{}(a.tensor->owner, b.tensor->owner);
    return a.tensor->data_begin < b.tensor->data_begin;
  });
  const auto mapped_copy = [](const RawTensorCopy& copy) {
    const TensorInfo& t = *copy.tensor;
    if (t.owner) t.owner->prefetch(t);
    std::memcpy(copy.dst, t.data, t.nbytes());
    if (t.owner) t.owner->discard(t);
  };
  uint64_t direct_bytes = 0;
  uint64_t mapped_bytes = 0;
  size_t reads = 0;
  for (auto first = copies.begin(); first != copies.end();) {
    const auto* owner = first->tensor->owner;
    const auto shard_end = std::find_if(first, copies.end(), [owner](const RawTensorCopy& copy) {
      return copy.tensor->owner != owner;
    });
    const int fd = buffer && owner ? open_shard(*owner) : -1;
    if (fd < 0) {
      for (; first != shard_end; ++first) {
        mapped_copy(*first);
        mapped_bytes += first->tensor->nbytes();
      }
      continue;
    }
    for (; first != shard_end;) {
      const uint64_t start = align_down(first->tensor->data_begin);
      uint64_t end = first->tensor->data_end;
      auto next = first + 1;
      while (next != shard_end && next->tensor->data_begin <= end + max_gap &&
             align_up(std::max(end, next->tensor->data_end)) - start <= capacity) {
        end = std::max(end, next->tensor->data_end);
        ++next;
      }
      ssize_t got = -1;
      const uint64_t bytes = align_up(end) - start;
      if (bytes <= capacity) {
        do {
          got = ::pread(fd, buffer.get(), bytes, static_cast<off_t>(start));
        } while (got < 0 && errno == EINTR);
      }
      if (got >= 0 && static_cast<uint64_t>(got) >= end - start) {
        for (; first != next; ++first) {
          const TensorInfo& t = *first->tensor;
          std::memcpy(first->dst, static_cast<const uint8_t*>(buffer.get()) + (t.data_begin - start), t.nbytes());
        }
        direct_bytes += static_cast<uint64_t>(got);
        ++reads;
      } else {
        for (; first != next; ++first) {
          mapped_copy(*first);
          mapped_bytes += first->tensor->nbytes();
        }
      }
    }
    ::close(fd);
  }
  return {direct_bytes, mapped_bytes, reads};
}

}  // namespace dgpp::qwen_detail
