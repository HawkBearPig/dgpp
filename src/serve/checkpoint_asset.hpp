#pragma once

#include <filesystem>
#include <string>

namespace dgpp::serve {

// The checkpoint's text asset `name`, or the Qwen4 release's compatibility
// copy under tokenizer-compat/ (its canonical tokenizer is a tiktoken
// encoder, not a tokenizer.json; tokenizer-compat/ carries the same BPE
// vocabulary and the Jinja template the engine renders). The top-level file
// wins when both exist; a miss on both returns the top-level path, so the
// loader's own missing-file error names the path it read.
inline std::filesystem::path checkpoint_text_asset(const std::string& ckpt, const char* name) {
  namespace fs = std::filesystem;
  const fs::path top = fs::path(ckpt) / name;
  if (fs::exists(top)) return top;
  const fs::path compat = fs::path(ckpt) / "tokenizer-compat" / name;
  if (fs::exists(compat)) return compat;
  if (std::string_view(name) == "tokenizer.json" && fs::exists(fs::path(ckpt) / "tekken.json"))
    return fs::path(ckpt) / "tekken.json";
  return top;
}

}  // namespace dgpp::serve
