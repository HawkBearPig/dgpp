#pragma once

#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace dgpp::ngram {

inline size_t page_bytes() {
  static const auto bytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  return bytes;
}

// madvise rounds the end up. Extending by a full page would request
// the next page on every random read, even at the end of a mapping.
inline iovec page_range(const uint8_t* p, size_t bytes) {
  const auto addr = reinterpret_cast<uintptr_t>(p);
  const size_t offset = addr % page_bytes();
  return {reinterpret_cast<void*>(addr - offset), offset + bytes};
}

// One syscall for a small Qwen gather. An unavailable pidfd or a refused
// call only affects readahead. The mapped rows are always read by memcpy.
inline void advise_rows(std::vector<iovec>& rows) {
  static const int fd = static_cast<int>(syscall(SYS_pidfd_open, getpid(), 0));
  static std::atomic<bool> enabled{fd >= 0};
  if (enabled.load(std::memory_order_relaxed)) {
    if (syscall(SYS_process_madvise, fd, rows.data(), rows.size(), MADV_WILLNEED, 0) >= 0) return;
    enabled.store(false, std::memory_order_relaxed);
  }
  for (const auto& row : rows) madvise(row.iov_base, row.iov_len, MADV_WILLNEED);
}

// Visit all requested rows on the caller so invalid IDs fail before
// starting workers. Parts and scale planes can occupy separate mappings.
template <class Visit>
void prefetch(int64_t count, bool batch_small, const Visit& visit) {
  if (count < 512) {
    if (batch_small) {
      std::vector<iovec> rows;
      rows.reserve(static_cast<size_t>(count) * 2);
      visit([&](const uint8_t* p, size_t bytes) { rows.push_back(page_range(p, bytes)); });
      advise_rows(rows);
    } else {
      visit([](const uint8_t* p, size_t bytes) {
        const auto row = page_range(p, bytes);
        madvise(row.iov_base, row.iov_len, MADV_WILLNEED);
      });
    }
    return;
  }
  // Long prompts reuse pages, especially the scales. Sort virtual
  // addresses, issue one hint per contiguous run and overlap submission.
  const size_t page = page_bytes();
  std::vector<uintptr_t> pages;
  pages.reserve(static_cast<size_t>(count) * 2);
  visit([&](const uint8_t* p, size_t bytes) {
    const auto range = page_range(p, bytes);
    for (size_t off = 0; off < range.iov_len; off += page)
      pages.push_back(reinterpret_cast<uintptr_t>(range.iov_base) + off);
  });
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  const auto batch = [&](size_t first, size_t end) {
    while (first < end) {
      size_t last = first + 1;
      while (last < end && last - first < 128 && pages[last] == pages[last - 1] + page) ++last;
      madvise(reinterpret_cast<void*>(pages[first]), (last - first) * page, MADV_WILLNEED);
      first = last;
    }
  };
  const size_t chunk = std::max<size_t>(256, (pages.size() + 7) / 8);
  std::vector<std::jthread> requests;
  for (size_t i = chunk; i < pages.size(); i += chunk)
    requests.emplace_back(batch, i, std::min(pages.size(), i + chunk));
  batch(0, std::min(pages.size(), chunk));
}

inline constexpr int64_t kSerialRows = 256;

template <class Copy>
void copy_rows(int64_t total, const Copy& copy) {
  if (total <= kSerialRows) {
    copy(0, total);
    return;
  }
  const int64_t threads = std::min<int64_t>(16, (total + kSerialRows - 1) / kSerialRows);
  const int64_t span = (total + threads - 1) / threads;
  std::vector<std::jthread> workers;
  for (int64_t lo = span; lo < total; lo += span) workers.emplace_back(copy, lo, std::min(total, lo + span));
  copy(0, span);
}

}  // namespace dgpp::ngram
