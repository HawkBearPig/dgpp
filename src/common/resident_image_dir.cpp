#include "common/resident_image_dir.hpp"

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

}  // namespace dgpp