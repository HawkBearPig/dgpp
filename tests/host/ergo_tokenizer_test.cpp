// Amazon Ergo's tokenizer and chat format on the real tokenizer.json: the
// engine's encode in both forms and its decode against Hugging Face
// tokenizers (tests/data/ergo_tokenizer_goldens.jsonl), and the prompt
// builder's ids against tokenizers' encode of what the checkpoint's template
// renders (tests/data/ergo_prompt_goldens.jsonl). The pack comes from the
// Hugging Face cache: without it the gate skips (rc 2), and it refuses a
// tokenizer.json of another revision than the goldens'.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/log.hpp"
#include "common/test.hpp"
#include "loaders/hf_cache.hpp"
#include "loaders/minijson.hpp"
#include "text/ergo_prompt.hpp"
#include "text/tokenizer.hpp"

namespace {

int g_argc = 0;
char** g_argv = nullptr;

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}
std::vector<std::string> lines_of(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("missing " + path);
  std::vector<std::string> out;
  for (std::string line; std::getline(in, line);)
    if (!line.empty()) out.push_back(line);
  return out;
}
std::vector<int64_t> ids_of(const dgpp::minijson::Value& v) {
  std::vector<int64_t> out;
  for (const auto& i : v.items()) out.push_back(i.as_int());
  return out;
}

}  // namespace

DGPP_TEST(ergo_tokenizer_and_prompt_on_the_real_pack) {
  const std::string data = g_argc > 1 ? g_argv[1] : "tests/data";
  const auto lines = lines_of(data + "/ergo_tokenizer_goldens.jsonl");
  const auto header = dgpp::minijson::parse(lines.at(0));
  const std::string model(header.root.find("model")->as_string());
  std::string err;
  const std::string snap = dgpp::hf::model_dir(model, &err);
  if (snap.empty()) {
    DGPP_LOG_WARN("ergo_tokenizer_test: model {} unavailable ({}); skipping", model, err);
    std::exit(2);
  }
  const dgpp::text::Tokenizer tok = dgpp::text::Tokenizer::load((std::filesystem::path(snap) / "tokenizer.json").string());
  char rev[17];
  std::snprintf(rev, sizeof rev, "%016llx", static_cast<unsigned long long>(tok.revision_hash()));
  require(header.root.find("revision_hash")->as_string() == rev, "the goldens were made from another tokenizer.json");

  size_t tokens = 0;
  for (size_t i = 1; i < lines.size(); ++i) {
    const auto c = dgpp::minijson::parse(lines[i]);
    const std::string text(c.root.find("text")->as_string());
    const std::vector<int64_t> ids = tok.encode(text);
    require(ids == ids_of(*c.root.find("ids")), "encode differs from tokenizers, case " + std::to_string(i));
    require(tok.encode_content(text) == ids_of(*c.root.find("content_ids")),
            "message text differs from tokenizers, case " + std::to_string(i));
    require(tok.decode(ids, false) == c.root.find("decoded")->as_string(), "decode differs from tokenizers, case " + std::to_string(i));
    tokens += ids.size();
  }
  std::printf("%zu texts, %zu tokens: the two encodes and the decode equal tokenizers'\n", lines.size() - 1, tokens);

  // The anchors: a prompt of the fabric runs and the control tokens.
  require(tok.encode("The capital of France is") == tok.encode_content("The capital of France is"), "plain text in both encodes");
  const auto controls = dgpp::text::ErgoPrompt::controls(tok);
  require(controls.of(dgpp::text::ErgoPrompt::Control::kOpen) == 7 && controls.of(dgpp::text::ErgoPrompt::Control::kClose) == 248 &&
              controls.of(dgpp::text::ErgoPrompt::Control::kThinkOpen) == 8 && controls.of(dgpp::text::ErgoPrompt::Control::kCallClose) == 11,
          "the control tokens' ids");

  // The chat format: the builder's ids are tokenizers' encode of the
  // template's render, for every golden whose text spells no special token.
  const auto prompts = lines_of(data + "/ergo_prompt_goldens.jsonl");
  int checked = 0;
  for (size_t i = 1; i < prompts.size(); ++i) {
    const auto c = dgpp::minijson::parse(prompts[i]);
    if (c.root.find("error") != nullptr || c.root.find("name")->as_string() == "case_4") continue;
    require(dgpp::text::ErgoPrompt::encode(tok, controls, *c.root.find("kwargs")) == tok.encode(c.root.find("render")->as_string()),
            "the prompt's ids differ from the encode of the template's render: " + std::string(c.root.find("name")->as_string()));
    ++checked;
  }
  std::printf("%d prompts: the builder's ids equal the encode of the template's render\n", checked);
  require(checked >= 100, "the prompt goldens cover the format");
}

int main(int argc, char** argv) {
  g_argc = argc;
  g_argv = argv;
  return ::dgpp::test::run_all();
}
