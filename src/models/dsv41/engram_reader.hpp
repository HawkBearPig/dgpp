#pragma once

#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace dgpp {

// Bulk reads of the local Engram cache. The cache stores the 256-byte
// payloads first, then the 8-byte scale rows. Each piece fits in one 4 KiB
// read. Coalesce repeated pages, bypass the page cache for misses and
// scatter into token order, independent of completion order.
// Small gathers and any unsupported direct I/O use the ordinary mapping.
class EngramPageReader {
  static constexpr int kPage = 4096;
  static constexpr int kDepth = 192;
  static constexpr int kPayload = 256, kScales = 8, kRow = kPayload + kScales;

  struct Piece {
    uint64_t source;
    uint32_t dest;
    uint32_t size;
    uint64_t page() const { return source & ~uint64_t(kPage - 1); }
  };

  struct Queue {
    aio_context_t context = 0;
    iocb requests[kDepth]{};
    iocb* free[kDepth];
    io_event events[kDepth];
    alignas(kPage) uint8_t pages[kDepth][kPage];

    bool init(int fd) {
      if (::syscall(SYS_io_setup, kDepth, &context) != 0) return false;
      for (int i = 0; i < kDepth; ++i) {
        auto& r = requests[i];
        r.aio_fildes = fd;
        r.aio_lio_opcode = IOCB_CMD_PREAD;
        r.aio_buf = reinterpret_cast<uintptr_t>(pages[i]);
        r.aio_nbytes = kPage;
        free[i] = &r;
      }
      return true;
    }

    // io_destroy also waits for outstanding reads on the error path.
    void close() {
      if (context) ::syscall(SYS_io_destroy, context);
      context = 0;
    }
    ~Queue() { close(); }

    bool read(std::span<const Piece> pieces, uint8_t* dst) {
      int available = kDepth;
      size_t next = 0;
      while (next < pieces.size() || available < kDepth) {
        const int start = available;
        while (available && next < pieces.size()) {
          auto& r = *free[--available];
          r.aio_data = next;
          r.aio_offset = pieces[next].page();
          do {
            ++next;
          } while (next < pieces.size() && pieces[next].page() == uint64_t(r.aio_offset));
        }
        const int count = start - available;
        if (count && ::syscall(SYS_io_submit, context, count, free + available) != count) return false;
        const int pending = kDepth - available;
        const long done = ::syscall(SYS_io_getevents, context, std::min(pending, 16), pending, events, nullptr);
        if (done <= 0) return false;
        for (int i = 0; i < done; ++i) {
          const auto& event = events[i];
          if (event.res <= 0) return false;
          auto* r = reinterpret_cast<iocb*>(event.obj);
          const auto* data = reinterpret_cast<const uint8_t*>(r->aio_buf);
          const uint64_t page = r->aio_offset;
          for (size_t j = event.data; j < pieces.size() && pieces[j].page() == page; ++j) {
            const Piece& part = pieces[j];
            const size_t offset = part.source - page;
            // The last page may be short, but all requested bytes must be present.
            if (offset + part.size > size_t(event.res)) return false;
            std::memcpy(dst + part.dest, data + offset, part.size);
          }
          free[available++] = r;
        }
      }
      return true;
    }
  };

 public:
  static std::unique_ptr<EngramPageReader> open(const std::string& path, const struct stat& mapped) {
    std::unique_ptr<EngramPageReader> reader(new (std::nothrow) EngramPageReader);
    if (!reader) return nullptr;
    reader->fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    struct stat st {};
    if (reader->fd_ < 0 || ::fstat(reader->fd_, &st) || st.st_dev != mapped.st_dev || st.st_ino != mapped.st_ino ||
        !reader->queues_[0].init(reader->fd_) || !reader->queues_[1].init(reader->fd_))
      return nullptr;
    return reader;
  }

  ~EngramPageReader() {
    if (fd_ >= 0) ::close(fd_);
  }

  template <class RowAt>
  bool gather(uint8_t* mapping, uint64_t scales, int64_t rows, RowAt row_at, uint8_t* dst) {
    if (rows <= 0 || rows > std::numeric_limits<uint32_t>::max() / kRow || scales % kScales) return false;
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock || !queues_[0].context) return false;

    std::vector<Piece> parts;
    parts.reserve(2 * rows);
    for (int64_t i = 0; i < rows; ++i) {
      const uint64_t row = row_at(i);
      const auto dest = static_cast<uint32_t>(i * kRow);
      parts.push_back({row * kPayload, dest, kPayload});
      parts.push_back({scales + row * kScales, dest + kPayload, kScales});
    }
    std::sort(parts.begin(), parts.end(), [](const Piece& a, const Piece& b) { return a.source < b.source; });

    // Each queue normally owns a plane. A page crossing the boundary
    // belongs to one worker, including any scale bytes on that page.
    size_t split = rows;
    while (split < parts.size() && parts[split - 1].page() == parts[split].page()) ++split;
    std::span<Piece> batch(parts);
    bool first = false, second = false;
    try {
      std::jthread worker([&] {
        // Verification can leave the compact scale plane in the page
        // cache. Check its residency while the payload queue is busy.
        // A concurrent eviction can cost a fault, never a different byte.
        auto tail = batch.subspan(split);
        const uint64_t start = scales & ~uint64_t(kPage - 1);
        const size_t len = scales - start + (scales / kPayload) * kScales;
        if (!tail.empty() && ::sysconf(_SC_PAGESIZE) == kPage) {
          std::unique_ptr<unsigned char[]> hot(new (std::nothrow) unsigned char[(len + kPage - 1) / kPage]);
          if (hot && !::mincore(mapping + start, len, hot.get())) {
            size_t misses = 0;
            for (const Piece& part : tail) {
              if (hot[(part.source - start) / kPage] & 1)
                std::memcpy(dst + part.dest, mapping + part.source, kScales);
              else
                tail[misses++] = part;
            }
            tail = tail.first(misses);
          }
        }
        second = queues_[1].read(tail, dst);
      });
      first = queues_[0].read(batch.first(split), dst);
    } catch (const std::system_error&) {
      return false;
    }
    if (first && second) return true;
    // A short submission or failed read invalidates the free list. Retire
    // both queues before the caller redoes the entire gather via mmap.
    for (auto& queue : queues_) queue.close();
    return false;
  }

 private:
  EngramPageReader() = default;
  int fd_ = -1;
  std::mutex mutex_;
  Queue queues_[2];
};

}  // namespace dgpp
