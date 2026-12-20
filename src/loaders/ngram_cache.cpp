#include "loaders/ngram_cache.hpp"

#include <fcntl.h>
#include <linux/magic.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

#include "common/crc32c.hpp"
#include "common/log.hpp"
#include "loaders/resident_image.hpp"

namespace dgpp {
namespace {

namespace fs = std::filesystem;
constexpr size_t kChunk = 8 << 20;
uint64_t keep_bytes = 0;

[[noreturn]] void fail(const std::string& path, int error = errno) {
  throw std::system_error(error, std::generic_category(), "n-gram cache: " + path);
}

struct File {
  int fd;
  explicit File(const std::string& path, int flags) : fd(::open(path.c_str(), flags | O_CLOEXEC, 0600)) {
    if (fd < 0) fail(path);
  }
  ~File() { ::close(fd); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
};

// A Hub snapshot's symlinks resolve to immutable blob names. Include the
// file version for ordinary checkpoint directories as well. Two releases
// can have byte-identical tensor names, offsets and shapes.
std::string identity(std::span<const NgramExtent> extents) {
  std::string id = "dgpp-ngram-1\n";
  for (const auto& e : extents) {
    const auto path = fs::canonical(e.path).string();
    struct stat st {};
    if (::stat(path.c_str(), &st)) fail(path);
    const auto size = static_cast<uint64_t>(st.st_size);
    if (!S_ISREG(st.st_mode) || !e.bytes || e.offset > size || e.bytes > size - e.offset)
      throw std::runtime_error("n-gram cache: invalid source range in " + path);
    id += std::format("{}:{} {} {} {}.{} {}.{} {} {}\n", path.size(), path, st.st_ino, size,
                      st.st_mtim.tv_sec, st.st_mtim.tv_nsec, st.st_ctim.tv_sec, st.st_ctim.tv_nsec,
                      e.offset, e.bytes);
  }
  return id;
}

bool read_all(int fd, void* data, size_t len, uint64_t offset, const std::string& path) {
  auto* p = static_cast<uint8_t*>(data);
  while (len) {
    const auto n = ::pread(fd, p, len, static_cast<off_t>(offset));
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) fail(path);
    if (!n) return false;
    p += n;
    offset += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

void write_all(int fd, const void* data, size_t len, const std::string& path) {
  auto* p = static_cast<const uint8_t*>(data);
  while (len) {
    const auto n = ::write(fd, p, len);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) fail(path, n ? errno : EIO);
    p += n;
    len -= static_cast<size_t>(n);
  }
}

// Verify the local copy without rereading the remote tensor payloads.
bool valid(const std::string& path, const std::string& id, uint64_t bytes, uint64_t discard,
           std::vector<uint8_t>& buf) {
  if (!fs::exists(path)) return false;
  File file(path, O_RDONLY | O_NOFOLLOW);
  struct stat st {};
  if (::fstat(file.fd, &st)) fail(path);
  uint32_t expected = 0;
  std::string stored(id.size(), '\0');
  if (static_cast<uint64_t>(st.st_size) != bytes + id.size() + sizeof(expected) ||
      !read_all(file.fd, stored.data(), stored.size(), bytes, path) || stored != id ||
      !read_all(file.fd, &expected, sizeof(expected), bytes + id.size(), path))
    return false;
  uint32_t crc = 0;
  for (uint64_t pos = 0; pos < bytes; pos += buf.size()) {
    const size_t n = std::min<uint64_t>(buf.size(), bytes - pos);
    if (!read_all(file.fd, buf.data(), n, pos, path)) return false;
    crc = crc32c(buf.data(), n, crc);
    if (pos < discard)
      ::posix_fadvise(file.fd, pos, std::min<uint64_t>(n, discard - pos), POSIX_FADV_DONTNEED);
  }
  return crc == expected;
}

}  // namespace

std::string ngram_cache_dir() {
  const char* dir = std::getenv("DGPP_NGRAM_CACHE_DIR");
  if (!dir || !*dir) return {};
  if (std::string_view(dir).starts_with("~/")) {
    if (const char* home = std::getenv("HOME"); home && *home) return std::string(home) + (dir + 1);
  }
  if (*dir != '/') throw std::invalid_argument("DGPP_NGRAM_CACHE_DIR must be an absolute or ~/ path");
  return dir;
}

void set_ngram_cache_keep_bytes(uint64_t bytes) { keep_bytes = bytes; }
uint64_t ngram_cache_keep_bytes() { return keep_bytes; }

std::string cache_ngram_table(const std::string& dir, std::span<const NgramExtent> extents,
                              uint64_t keep_tail_bytes) {
  if (dir.empty() || extents.empty()) throw std::invalid_argument("n-gram cache: empty path or table");
  const std::string id = identity(extents);
  uint64_t bytes = 0;
  for (const auto& e : extents) {
    if (e.bytes > std::numeric_limits<off_t>::max() - bytes)
      throw std::invalid_argument("n-gram cache: table is too large");
    bytes += e.bytes;
  }
  fs::create_directories(dir);
  struct statfs fsinfo {};
  if (::statfs(dir.c_str(), &fsinfo)) fail(dir);
  if (fsinfo.f_type == NFS_SUPER_MAGIC || fsinfo.f_type == CIFS_SUPER_MAGIC ||
      fsinfo.f_type == SMB2_SUPER_MAGIC)
    throw std::runtime_error("DGPP_NGRAM_CACHE_DIR must be on local storage: " + dir);
  const auto key = ResidentImage::fold(id.data(), id.size());
  const std::string path = (fs::path(dir) / std::format("{:016x}.ngram", key)).string();
  // Serialize writers for this entry only. A killed writer leaves a
  // private partial file that the next builder can reclaim under the lock.
  File lock(path + ".lock", O_RDWR | O_CREAT | O_NOFOLLOW);
  if (::flock(lock.fd, LOCK_EX)) fail(path + ".lock");
  std::vector<uint8_t> buf(std::min<uint64_t>(bytes, kChunk));
  // Only the eviction hint changes. Every byte is still checksummed,
  // and a different page budget reuses exactly the same local file.
  const uint64_t discard = bytes - std::min(bytes, keep_tail_bytes);
  if (valid(path, id, bytes, discard, buf)) {
    DGPP_LOG_INFO("n-gram cache: verified {} ({} bytes)", path, bytes);
    return path;
  }
  DGPP_LOG_INFO("n-gram cache: staging {} bytes to {}", bytes, path);
  const std::string tmp = path + ".partial";
  if (::unlink(tmp.c_str()) && errno != ENOENT) fail(tmp);
  File dest(tmp, O_WRONLY | O_CREAT | O_EXCL);
  try {
    const int err = ::posix_fallocate(dest.fd, 0, static_cast<off_t>(bytes));
    if (err && err != EOPNOTSUPP && err != ENOSYS) fail(tmp, err);
    uint32_t crc = 0;
    for (const auto& e : extents) {
      File src(e.path, O_RDONLY);
      ::posix_fadvise(src.fd, e.offset, e.bytes, POSIX_FADV_SEQUENTIAL);
      for (uint64_t pos = 0; pos < e.bytes; pos += buf.size()) {
        const size_t n = std::min<uint64_t>(buf.size(), e.bytes - pos);
        if (!read_all(src.fd, buf.data(), n, e.offset + pos, e.path))
          throw std::runtime_error("n-gram cache: short read of " + e.path);
        crc = crc32c(buf.data(), n, crc);
        write_all(dest.fd, buf.data(), n, tmp);
        ::posix_fadvise(src.fd, e.offset + pos, n, POSIX_FADV_DONTNEED);
      }
    }
    if (identity(extents) != id) throw std::runtime_error("n-gram cache: source changed while staging");
    write_all(dest.fd, id.data(), id.size(), tmp);
    write_all(dest.fd, &crc, sizeof(crc), tmp);
    if (::fdatasync(dest.fd)) fail(tmp);
    // A zero length means through EOF, including the metadata.
    if (discard) ::posix_fadvise(dest.fd, 0, keep_tail_bytes ? discard : 0, POSIX_FADV_DONTNEED);
    fs::rename(tmp, path);
  } catch (...) {
    ::unlink(tmp.c_str());
    throw;
  }
  DGPP_LOG_INFO("n-gram cache: staged {}", path);
  return path;
}

}  // namespace dgpp
