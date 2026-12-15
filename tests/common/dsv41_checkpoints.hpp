#pragma once

#include <filesystem>
#include <string>

#include "loaders/hf_cache.hpp"

namespace dgpp::test {

// The native Flash releases share config, tokenizer and tensor shapes.
// Prefer the newest release when more than one snapshot is cached.
inline constexpr const char* kDsv41Checkpoints[] = {
    "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "deepseek-ai/DeepSeek-V4.1-Flash",
};

inline std::string dsv41_tokenizer_snapshot() {
  std::string err;
  for (const char* model : kDsv41Checkpoints) {
    const auto snap = hf::model_dir(model, &err);
    if (!snap.empty() && std::filesystem::is_regular_file(std::filesystem::path(snap) / "tokenizer.json"))
      return snap;
  }
  return {};
}

}  // namespace dgpp::test
