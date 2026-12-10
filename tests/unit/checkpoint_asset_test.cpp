#include "serve/checkpoint_asset.hpp"

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "common/test.hpp"

namespace {

using dgpp::serve::checkpoint_text_asset;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

void touch(const std::filesystem::path& p) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream(p) << "x";
}

// A fresh directory, removed when the test ends (the checkpoint layout:
// the top-level asset, the tokenizer-compat/ copy, or neither).
struct TempCheckpoint {
  std::filesystem::path dir;
  TempCheckpoint() {
    std::string pattern = (std::filesystem::temp_directory_path() / "dgpp_asset_XXXXXX").string();
    require(::mkdtemp(pattern.data()) != nullptr, "mkdtemp failed");
    dir = pattern;
  }
  ~TempCheckpoint() {
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
  }
};

DGPP_TEST(checkpoint_asset_prefers_the_top_level_file) {
  TempCheckpoint ckpt;
  touch(ckpt.dir / "chat_template.jinja");
  touch(ckpt.dir / "tokenizer-compat" / "chat_template.jinja");
  require(checkpoint_text_asset(ckpt.dir.string(), "chat_template.jinja") ==
              ckpt.dir / "chat_template.jinja",
          "the top-level asset wins");
}

DGPP_TEST(checkpoint_asset_falls_back_to_the_compat_copy) {
  TempCheckpoint ckpt;
  touch(ckpt.dir / "tokenizer-compat" / "tokenizer.json");
  require(checkpoint_text_asset(ckpt.dir.string(), "tokenizer.json") ==
              ckpt.dir / "tokenizer-compat" / "tokenizer.json",
          "the tokenizer-compat copy is the Qwen4 release's text asset");
  // The fallback is per name: a missing file in both places is the
  // top-level path, whose read error names what was looked for.
  require(checkpoint_text_asset(ckpt.dir.string(), "vocab.json") == ckpt.dir / "vocab.json",
          "a miss returns the top-level path");
}

DGPP_TEST(checkpoint_asset_missing_file_returns_the_top_level_path) {
  TempCheckpoint ckpt;
  require(checkpoint_text_asset(ckpt.dir.string(), "tokenizer.json") == ckpt.dir / "tokenizer.json",
          "no compat directory, the top-level path");
}

}  // namespace
