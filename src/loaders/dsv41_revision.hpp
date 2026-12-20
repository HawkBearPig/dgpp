#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>

namespace dgpp {
// The 1017 and 1214 configs and tokenizers are identical. For a local
// snapshot look for the new encoder entry point without executing it.
inline bool dsv41_is_1214(const std::filesystem::path& checkpoint, std::string_view model_id) {
  if (model_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214" ||
      model_id == "Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw") return true;
  std::ifstream source(checkpoint / "encoding" / "encoding.py");
  for (std::string line; std::getline(source, line);)
    if (line.starts_with("def tokenize_prompt(")) return true;
  return false;
}
}  // namespace dgpp
