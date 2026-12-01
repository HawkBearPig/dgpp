#pragma once

#include <algorithm>

#include "loaders/minijson.hpp"

namespace dgpp::serve {
inline bool api_name_ok(const minijson::Value* value) {
  if (!value || !value->is_string()) return false;
  const auto name = value->as_string();
  return !name.empty() && name.size() <= 64 &&
         std::all_of(name.begin(), name.end(), [](unsigned char c) {
           return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == '_' || c == '-';
         });
}
}  // namespace dgpp::serve
