#pragma once
// The resident image cache's location. Process-wide: set once, before any
// model family is constructed, and every family's layer stream reads it — the
// loaders key their resident image by it, so a serving box starts fast on the
// second run. Neutral on purpose: the directory is a property of the process,
// not of any one family, so it lives here rather than behind a family's name.
//
//   DGPP_RESIDENT_CACHE=off        disabled (empty directory)
//   DGPP_RESIDENT_CACHE_DIR=DIR    explicit directory
//   otherwise                      $XDG_CACHE_HOME/dgpp/resident, or
//                                  $HOME/.cache/dgpp/resident
#include <string>

namespace dgpp {

// The directory new resident images are written to and read from; empty when
// the cache is off. Set once at startup (configure_resident_image_cache).
void configure_resident_image_cache(int rank);
void set_resident_image_dir(const std::string& dir);
const std::string& resident_image_dir();

}  // namespace dgpp
