#pragma once

#include <cstdlib>
#include <optional>
#include <string>

#include "../common/temp_dir.hpp"

namespace dgpp::test {

struct NgramCacheFixture {
  TempDir dir{"dgpp-ngram"};
  std::optional<std::string> saved;

  NgramCacheFixture() {
    if (const char* old = std::getenv("DGPP_NGRAM_CACHE_DIR")) saved = old;
    ::setenv("DGPP_NGRAM_CACHE_DIR", dir.path().c_str(), 1);
  }
  ~NgramCacheFixture() {
    if (saved)
      ::setenv("DGPP_NGRAM_CACHE_DIR", saved->c_str(), 1);
    else
      ::unsetenv("DGPP_NGRAM_CACHE_DIR");
  }
};

}  // namespace dgpp::test
