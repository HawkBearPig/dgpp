#include "common/process_memory.hpp"

#include <sys/mman.h>
#include <sys/resource.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <string>

namespace dgpp {

namespace {

std::string limit_text(rlim_t v) {
  return v == RLIM_INFINITY ? "unlimited" : std::to_string(v) + " bytes";
}

}  // namespace

bool raise_memlock_soft_limit(std::string* error) {
  rlimit lim{};
  if (getrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
    const int err = errno;
    if (error) *error = std::string("getrlimit(RLIMIT_MEMLOCK) failed: ") + std::strerror(err);
    return false;
  }
  if (lim.rlim_cur == lim.rlim_max) return true;
  lim.rlim_cur = lim.rlim_max;
  if (setrlimit(RLIMIT_MEMLOCK, &lim) != 0) {
    const int err = errno;
    if (error) *error = std::string("setrlimit(RLIMIT_MEMLOCK) failed: ") + std::strerror(err);
    return false;
  }
  return true;
}

std::string memlock_status() {
  rlimit lim{};
  std::string limits = "RLIMIT_MEMLOCK unavailable";
  if (getrlimit(RLIMIT_MEMLOCK, &lim) == 0)
    limits = "RLIMIT_MEMLOCK soft " + limit_text(lim.rlim_cur) +
             ", hard " + limit_text(lim.rlim_max);
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    unsigned long long kib = 0;
    if (std::sscanf(line.c_str(), "VmPin: %llu kB", &kib) == 1)
      return limits + ", VmPin " + std::to_string(kib * 1024) + " bytes";
  }
  return limits + ", VmPin unavailable";
}

bool lock_process_memory(std::string* error, size_t* locked_bytes) {
  raise_memlock_soft_limit();
  // On fault: a page is locked once it is touched, and a page nothing has
  // touched is not read in to be locked. The whole of every mapped library
  // would otherwise sit in RAM (cuBLASLt alone is 600 MiB of file pages).
  // A kernel without the flag takes the plain form.
  int rc = mlockall(MCL_CURRENT | MCL_ONFAULT);
  if (rc != 0 && errno == EINVAL) rc = mlockall(MCL_CURRENT);
  if (rc != 0) {
    const int err = errno;
    rlimit lim{};
    getrlimit(RLIMIT_MEMLOCK, &lim);
    if (error)
      *error = std::string("mlockall(MCL_CURRENT) failed: ") +
               std::strerror(err) + " (RLIMIT_MEMLOCK soft " +
               limit_text(lim.rlim_cur) + ", hard " + limit_text(lim.rlim_max) +
               " — raise it with ulimit -l unlimited / LimitMEMLOCK=infinity)";
    return false;
  }
  if (locked_bytes) {
    *locked_bytes = 0;
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
      unsigned long long kb = 0;
      if (std::sscanf(line.c_str(), "VmLck: %llu kB", &kb) == 1) {
        *locked_bytes = static_cast<size_t>(kb) * 1024;
        break;
      }
    }
  }
  return true;
}

ProcessMemory process_memory_snapshot() {
  ProcessMemory m;
  std::ifstream in("/proc/self/status");
  std::string line;
  // Line by line: the file's first fields ("Name:", "State:") are not
  // numeric, and a token-wise read would stop there.
  while (std::getline(in, line)) {
    const size_t colon = line.find(':');
    if (colon == std::string::npos) continue;
    const std::string key = line.substr(0, colon);
    const uint64_t kib = std::strtoull(line.c_str() + colon + 1, nullptr, 10);
    if (key == "VmRSS") m.rss = static_cast<size_t>(kib) * 1024;
    else if (key == "RssAnon") m.anon = static_cast<size_t>(kib) * 1024;
    else if (key == "RssShmem") m.shmem = static_cast<size_t>(kib) * 1024;
    else if (key == "RssFile") m.file = static_cast<size_t>(kib) * 1024;
    else if (key == "VmLck") m.locked = static_cast<size_t>(kib) * 1024;
  }
  m.node_available = host_memory_available_bytes();
  return m;
}

size_t host_memory_available_bytes() {
  std::ifstream in("/proc/meminfo");
  std::string key;
  uint64_t kib = 0;
  std::string unit;
  while (in >> key >> kib >> unit)
    if (key == "MemAvailable:") return static_cast<size_t>(kib) * 1024;
  return 0;
}

}  // namespace dgpp
