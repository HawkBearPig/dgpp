#include "common/resident_image_dir.hpp"

#include <cstdlib>

#include "common/log.hpp"

namespace dgpp {
namespace {

std::string& resident_image_dir_storage() {
  static std::string dir;
  return dir;
}

}  // namespace

void set_resident_image_dir(const std::string& dir) {
  resident_image_dir_storage() = dir;
}
const std::string& resident_image_dir() { return resident_image_dir_storage(); }

void configure_resident_image_cache(int rank) {
  std::string dir;
  if (const char* mode = std::getenv("DGPP_RESIDENT_CACHE");
      mode && std::string(mode) == "off") {
    DGPP_LOG_INFO("rank {}: resident image cache off (DGPP_RESIDENT_CACHE)",
                  rank);
  } else if (const char* d = std::getenv("DGPP_RESIDENT_CACHE_DIR"); d && *d) {
    dir = d;
  } else if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) {
    dir = std::string(x) + "/dgpp/resident";
  } else if (const char* h = std::getenv("HOME"); h && *h) {
    dir = std::string(h) + "/.cache/dgpp/resident";
  }
  set_resident_image_dir(dir);
  if (!dir.empty())
    DGPP_LOG_INFO("rank {}: resident image cache at {}", rank, dir);
}

}  // namespace dgpp
