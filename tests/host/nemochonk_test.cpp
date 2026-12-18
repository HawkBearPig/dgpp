#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "loaders/architecture.hpp"
#include "loaders/hf_cache.hpp"
#include "models/nemochonk/loader.hpp"
#include "serve/nemochonk_frontend.hpp"

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}  // namespace

int main(int argc, char** argv) try {
  namespace nemo = dgpp::nemo;
  std::string error;
  const auto path = dgpp::hf::model_dir("mistralai/NemoChonk-Flash-422B-A24B-Preview", &error);
  if (path.empty()) {
    std::fprintf(stderr, "NemoChonk: %s\n", error.c_str());
    return 2;
  }
  check(argc == 2, "expected prompt fixture");
  check(dgpp::detect_architecture_file(path) == dgpp::ModelArchitecture::NemoChonkFlash, "checkpoint detection");
  nemo::validate(path, 4);
  bool rejected = false;
  try {
    nemo::validate(path, 2);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "two-way placement must fail");
  check(nemo::resident_bytes() == 65560902032ull, "unexpected placement");
  const auto tok = dgpp::text::Tokenizer::load(path + "/tekken.json", 256);
  const dgpp::serve::NemoChonkFrontend frontend(&tok);
  std::ifstream file(argv[1]);
  std::string line;
  int count = 0;
  while (std::getline(file, line)) {
    const auto doc = dgpp::minijson::parse(line);
    const auto& ref = doc.root.at("tokens").items();
    const auto got = frontend.prepare_chat(doc.root).tokens;
    check(ref.size() == got.size(), "wrong prompt length");
    for (size_t i = 0; i < ref.size(); ++i) check(ref[i].as_int() == got[i], "wrong prompt ID");
    check(tok.decode(got, false) == doc.root.at("rendered").as_string(), "wrong prompt decode");
    ++count;
  }
  check(count >= 6, "empty or incomplete Tekken fixture");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
