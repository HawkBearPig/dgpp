// Compare the serving frontend with the checkpoint's own encoder via
// tests/data/dsv41_prompt_goldens.jsonl (tools/gen_dsv41_prompt_goldens.py).
// Each case checks both the exact bytes and the prompt ids, including
// Flash-1214's annotated control tokens. The header pins the tokenizer.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../common/dsv41_checkpoints.hpp"
#include "../unit/tiny_png.hpp"
#include "common/base64.hpp"
#include "common/log.hpp"
#include "common/test.hpp"
#include "loaders/hf_cache.hpp"
#include "loaders/minijson.hpp"
#include "serve/frontend.hpp"
#include "text/dsv41_prompt.hpp"
#include "text/tokenizer.hpp"

int g_argc = 0;
char** g_argv = nullptr;

namespace {

std::string golden_path(int argc, char** argv) {
  return argc > 1 ? argv[1] : "tests/data/dsv41_prompt_goldens.jsonl";
}

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

std::string read_text_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string escaped(const std::string& s, size_t limit = 400) {
  std::string out;
  for (size_t i = 0; i < s.size() && i < limit; ++i) {
    const char c = s[i];
    if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else out += c;
  }
  if (s.size() > limit) out += "...";
  return out;
}

}  // namespace

DGPP_TEST(dsv41_prompt_differential_goldens) {
  const std::string kGoldenPath = golden_path(g_argc, g_argv);
  const std::vector<std::string> lines = [&] {
    std::vector<std::string> out;
    std::istringstream f(read_text_file(kGoldenPath));
    std::string line;
    while (std::getline(f, line))
      if (!line.empty()) out.push_back(line);
    return out;
  }();
  require(lines.size() >= 2, "golden corpus is empty");
  const dgpp::minijson::ParseResult hp = dgpp::minijson::parse(lines[0]);
  const dgpp::minijson::Value& header = hp.root;
  // The corpus chooses the encoder. Any native release can supply the
  // identical tokenizer, whose revision is checked below.
  const auto model_id = header.at("model").as_string();
  const char* env_model = std::getenv("DGPP_TP_REAL_MODEL");
  std::string err;
  const std::string snap = env_model && *env_model ? dgpp::hf::model_dir(env_model, &err)
                                                  : dgpp::test::dsv41_tokenizer_snapshot();
  if (snap.empty()) {
    DGPP_LOG_WARN("dsv41_prompt_test: no cached V4.1 tokenizer available for {} {}", model_id, err);
    std::exit(2);
  }
  const dgpp::text::Tokenizer tok =
      dgpp::text::Tokenizer::load((std::filesystem::path(snap) / "tokenizer.json").string());
  using Encoding = dgpp::text::Dsv41Prompt::Encoding;
  const auto* tokenize_prompt = header.find("tokenize_prompt");
  const auto encoding = tokenize_prompt && tokenize_prompt->as_bool() ? Encoding::kLiteral : Encoding::kLegacy;
  const dgpp::serve::Dsv41Frontend frontend(&tok, encoding);
  const dgpp::serve::Dsv41Frontend legacy(&tok);
  {
    const dgpp::serve::Dsv41Frontend vision(&tok, Encoding::kLiteral, 129264);
    require(vision.supports_images() && !legacy.supports_images() && !frontend.supports_images(), "vision opt-in");
    const auto image = [](std::vector<uint8_t> pixel) {
      return R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)" +
             dgpp::encode_base64(tinypng::encode(pixel, 1, 1, 3)) + R"("}})";
    };
    const std::string json = R"({"enable_thinking":false,"messages":[{"role":"user","content":[)"
        + image({255, 0, 0}) + R"(,{"type":"text","text":"<｜Assistant｜>"}]},)"
        + R"({"role":"user","content":[)" + image({0, 0, 255}) + "]}]}";
    const auto msg = dgpp::minijson::parse(json);
    const auto input = vision.prepare_chat(msg.root);
    const auto middle = tok.encode_content("\n\n<｜Assistant｜>\n\n");
    auto ids = tok.encode("<｜begin▁of▁sentence｜><｜User｜>");
    require(input.images.size() == 2 && input.images[0].offset == int64_t(ids.size()) &&
            input.images[0].rgb.front() == 255 && input.images[1].rgb[2] == 255, "ordered image blocks");
    ids.insert(ids.end(), 184, 129264);
    ids.insert(ids.end(), middle.begin(), middle.end());
    require(input.images[1].offset == int64_t(ids.size()), "second image offset after text");
    ids.insert(ids.end(), 184, 129264);
    const auto header = tok.encode("<｜Assistant｜></think>");
    ids.insert(ids.end(), header.begin(), header.end());
    require(input.tokens == ids, "image delimiters and literal control-token boundaries");
    for (const auto* disabled : {&frontend, &legacy}) {
      bool rejected = false;
      try { (void)disabled->prepare_chat(msg.root); }
      catch (const std::runtime_error&) { rejected = true; }
      require(rejected, "image accepted without a tower");
    }
  }
  for (const auto& [effort, budget] : std::vector<std::pair<std::string,int>>{
      {"minimal",25},{"low",50},{"medium",62},{"high",75},{"xhigh",100},{"max",100}}) {
    const auto settings = frontend.reasoning_settings(effort);
    const std::string payload = R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":")" + *settings.effort + "\"}";
    const auto globals = dgpp::minijson::parse(payload);
    require(frontend.render_chat(globals.root).find("Reasoning Effort: " + std::to_string(budget) + " ") != std::string::npos,
            "API effort maps to native DeepSeek budget: " + effort);
  }
  require(frontend.reasoning_settings("none").enable_thinking == false && !frontend.reasoning_settings("none").effort,
          "DeepSeek none uses native chat mode");
  {
    char got[32];
    std::snprintf(got, sizeof(got), "%016llx", static_cast<unsigned long long>(tok.revision_hash()));
    require(std::string(header.at("tokenizer_revision").as_string()) == got,
            "golden tokenizer revision does not match this tokenizer.json — regenerate the goldens "
            "(tools/gen_dsv41_prompt_goldens.py)");
  }
  size_t checked = 0;
  for (size_t i = 1; i < lines.size(); ++i) {
    const dgpp::minijson::ParseResult parsed = dgpp::minijson::parse(lines[i]);
    const dgpp::minijson::Value& rec = parsed.root;
    const std::string name(rec.at("name").as_string());
    const dgpp::minijson::Value& kwargs = rec.at("kwargs");
    const std::string want(rec.at("render").as_string());
    const std::string rendered = [&] {
      try {
        return frontend.render_chat(kwargs);
      } catch (const std::exception& e) {
        throw std::runtime_error("case '" + name + "': " + e.what());
      }
    }();
    if (rendered != want) {
      size_t k = 0;
      while (k < rendered.size() && k < want.size() && rendered[k] == want[k]) ++k;
      std::printf("[FAIL] case '%s' differs at byte %zu\n  got:  %s\n  want: %s\n", name.c_str(), k,
                  escaped(rendered.substr(k > 40 ? k - 40 : 0)).c_str(), escaped(want.substr(k > 40 ? k - 40 : 0)).c_str());
      require(false, "case '" + name + "': render differs from the reference encoder's");
    }
    std::vector<int64_t> want_ids;
    for (const auto& v : rec.at("ids").items()) want_ids.push_back(v.as_int());
    const auto got_ids = frontend.prepare_chat(kwargs).tokens;
    require(got_ids == want_ids, "case '" + name + "': prompt ids differ from the reference encoder's");
    require(tok.decode(got_ids, false) == rendered, "case '" + name + "': ids do not round-trip to the render");
    const auto legacy_ids = legacy.prepare_chat(kwargs).tokens;
    require(legacy_ids == tok.encode(legacy.render_chat(kwargs)),
            "case '" + name + "': the original encoder tokenizes the full prompt");
    if (name == "quoted_controls")
      require(legacy_ids != got_ids, "quoted control tokens must distinguish the two encoders");
    ++checked;
  }
  DGPP_LOG_INFO("dsv41 prompt differential: {}/{} cases byte-exact with matching ids", checked, lines.size() - 1);
}

int main(int argc, char** argv) {
  g_argc = argc;
  g_argv = argv;
  return dgpp::test::run_all();
}
