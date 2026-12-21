#pragma once

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

namespace dgpp::test {

// Set before starting worker threads and restore after they join.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) previous_ = old;
    if ((value ? ::setenv(name, value, 1) : ::unsetenv(name)) != 0)
      throw std::runtime_error("cannot set " + name_);
  }
  ~ScopedEnv() {
    if (previous_) ::setenv(name_.c_str(), previous_->c_str(), 1);
    else ::unsetenv(name_.c_str());
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

}  // namespace dgpp::test
