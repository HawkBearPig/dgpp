// Real tokenizer + template against the Hugging Face reference renders.
// Regenerate with tools/gen_chat_template_goldens.py --model tencent/Hy4.1-flash.
#include <algorithm>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/base64.hpp"
#include "loaders/hf_cache.hpp"
#include "serve/hy41_frontend.hpp"
#include "serve/video_inputs.hpp"
#include "text/tool_grammar.hpp"

namespace {
using namespace dgpp;

void check(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

void check_calls(const text::Tokenizer& tok, const std::vector<int64_t>& ids,
                 const minijson::Value& tools) {
  using Parser = text::ToolCallParser;
  const auto vocab = text::GrammarVocab::from_tokenizer(tok, {120025}, 120832);
  const auto& markers = vocab.markers();
  check(markers.grouped_calls() && markers.turn_end.id == 120025,
        "missing call group or turn controls");
  text::GrammarSpec spec;
  spec.mode = text::GrammarSpec::Mode::kRequired;
  spec.tools.push_back(
      text::grammar_tool_from_function(tools.items().front().at("function"), nullptr));
  spec.tools.push_back(text::grammar_tool_from_function(tools.items()[1], nullptr));
  text::GrammarState grammar(&vocab, spec, true);
  Parser parser(markers, [&](const auto& tokens) { return tok.decode(tokens); },
                text::ToolSchemas(tools), {});
  const auto first = std::find(ids.begin(), ids.end(), markers.think_open.id);
  check(first != ids.end() && ids.back() == markers.turn_end.id,
        "missing assistant turn boundaries");
  std::vector<Parser::Event> events;
  for (auto it = first + 1; it != ids.end(); ++it) {
    check(grammar.allows(*it),
          std::format("grammar rejected {} in state {}", *it, grammar.state_name()));
    grammar.advance(*it);
    if (*it != markers.turn_end.id) parser.feed(*it, &events);
  }
  parser.finish(&events);
  std::string reasoning;
  std::vector<Parser::Call> calls;
  for (const auto& event : events) {
    if (event.kind == Parser::Event::Kind::kReasoning) reasoning += event.text;
    if (event.kind == Parser::Event::Kind::kToolCall) calls.push_back(event.call);
    check(event.kind != Parser::Event::Kind::kContent, "tool control leaked into content");
  }
  check(reasoning == "two calls", "reasoning split");
  check(calls.size() == 2 && calls[0].name == "query" && calls[1].name == "ping", "ordered calls");
  check(calls[0].arguments == R"({"label": "012", "count": 3, "more": [true, {"city": "天津"}]})" &&
            calls[1].arguments == "{}",
        "typed call arguments");
}

void check_video(const serve::Hy41VisionFrontend& frontend, const std::filesystem::path& fixtures,
                 const minijson::Value& still) {
  using V = minijson::Value;
  check(frontend.supports_video() == serve::native_video_available(), "video capability");
  auto clip = [&](std::string ext, bool sample) {
    std::ifstream in(fixtures / ("minimax_video_10frames." + ext), std::ios::binary);
    const std::string bytes(std::istreambuf_iterator<char>{in}, {});
    check(!bytes.empty(), "missing lossless fixture");
    auto url = V::make_owned_string("data:video/" + ext + ";base64," + encode_base64(bytes));
    auto source = sample ? V::make_object({{"url", url}, {"fps", V::make_double(1)}})
                         : V::make_object({{"url", url}});
    return V::make_object({{"type", V::make_string("video_url")}, {"video_url", source}});
  };
  const auto parts = V::make_array({
      clip("mp4", true),
      V::make_object({{"type", V::make_string("text")}, {"text", V::make_string("then")}}),
      still, clip("webm", false)});
  const auto user = V::make_object({{"role", V::make_string("user")}, {"content", parts}});
  const auto globals = V::make_object({{"messages", V::make_array({user})},
                                       {"add_vision_id", V::make_bool(true)},
                                       {"add_generation_prompt", V::make_bool(true)},
                                       {"reasoning_effort", V::make_string("no_think")}});
  if (!serve::native_video_available()) {
    try {
      (void)frontend.prepare_chat(globals);
      throw std::runtime_error("video accepted without FFmpeg");
    } catch (const serve::ImageInputError& e) {
      check(e.param == "messages[0].content[0].video_url", "disabled video field");
    }
    return;
  }
  const auto prompt = frontend.prepare_chat(globals);
  // Pinned Jinja + tokenizer and HYV4FlashProcessor.replace_video_token.
  // 56x56 -> one merged cell and its newline per frame. The odd clip
  // keeps five frames and a single pair of delimiters.
  std::vector<int64_t> ids{120000, 13251, 120001, 120039, 59785, 287, 62, 4138, 506, 25,
                           3202, 32980, 1121, 120025, 120000, 3717, 120001, 23931, 220, 16,
                           25, 220, 120122};
  ids.insert(ids.end(), 10, 120124);
  ids.insert(ids.end(), {120123, 9828, 54870, 220, 16, 25, 220, 120118});
  ids.insert(ids.end(), 6, 120120);
  ids.insert(ids.end(), {120119, 23931, 220, 17, 25, 220, 120122});
  ids.insert(ids.end(), 20, 120124);
  ids.insert(ids.end(), {120123, 120025, 120000, 611, 10372, 120001, 120029, 120030});
  check(prompt.tokens == ids && prompt.images.size() == 16, "mixed video/image prompt IDs");
  const int indices[] = {0, 2, 4, 7, 9, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  for (size_t i = 0; i < prompt.images.size(); ++i) {
    const auto& frame = prompt.images[i];
    const int n = indices[i];
    if (n < 0) {
      check(!frame.is_video() && frame.offset == 41, "still image inside prompt");
      continue;
    }
    check(frame.is_video() && frame.frames == 1 && frame.tokens == 2 &&
              frame.offset == int64_t(i < 5 ? 23 + i * 2 : 54 + (i - 6) * 2) &&
              frame.frame_offsets == std::vector<int64_t>{frame.offset}, "video frame spans");
    for (size_t p = 0; p < frame.rgb.size(); p += 3)
      check(frame.rgb[p] == 17 * n && frame.rgb[p + 1] == 255 - 11 * n &&
                frame.rgb[p + 2] == 10 + 7 * n, "uniform video samples");
  }
}

int run(const std::string& path) {
  std::ifstream file(path);
  std::string line;
  check(static_cast<bool>(std::getline(file, line)), "missing Hy4.1 prompt corpus");
  const auto header = minijson::parse_document(line);
  std::string error;
  const auto snap = hf::model_dir(std::string(header.root.at("model").as_string()), &error);
  if (snap.empty() || !std::filesystem::is_regular_file(snap + "/tokenizer.json") ||
      !std::filesystem::is_regular_file(snap + "/chat_template.jinja")) {
    std::cerr << "Skipping Hy4.1 prompt test, checkpoint text assets unavailable " << error << "\n";
    return 2;
  }
  auto tok = text::Tokenizer::load(snap + "/tokenizer.json", 128);
  auto tpl = text::ChatTemplate::load(snap + "/chat_template.jinja");
  check(
      std::format("{:016x}", tok.revision_hash()) ==
              header.root.at("tokenizer_revision").as_string() &&
          std::format("{:016x}", tpl.source_hash()) == header.root.at("template_hash").as_string(),
      "Hy4.1 tokenizer or template revision changed");
  const auto cases = header.root.at("cases").as_int();
  serve::Hy41VisionFrontend frontend(&tok, &tpl, {120118, 120120, 120119});
  frontend.declare_reasoning_efforts({"high"}, "no_think");
  check(frontend.boundary_token_ids() == std::vector<int64_t>{120000}, "role boundary");
  check(frontend.template_reads("preserved_thinking"), "history knob");
  check(frontend.reasoning_settings("high").effort == "high", "high effort");
  for (const auto off : {"none", "no_think"})
    check(frontend.reasoning_settings(off).effort == "no_think", "off effort");
  for (const auto level : {"low", "medium", "xhigh", "max"}) {
    try {
      (void)frontend.reasoning_settings(level);
      throw std::runtime_error("accepted unsupported effort");
    } catch (const std::invalid_argument& e) {
      check(std::string(e.what()).find(level) != std::string::npos, "missing rejected effort name");
    }
  }
  check(frontend.template_reads("enable_thinking") &&
            frontend.render_chat(
                minijson::parse(R"({"messages":[],"enable_thinking":false})").root) ==
                frontend.render_chat(
                    minijson::parse(R"({"messages":[],"reasoning_effort":"no_think"})").root),
        "boolean alias for no_think");
  int count = 0;
  bool checked_calls = false, checked_images = false;
  while (std::getline(file, line)) {
    const auto rec = minijson::parse_document(line);
    const auto& g = rec.root.at("kwargs");
    const std::string name(rec.root.at("name").as_string());
    const std::string rendered = frontend.render_chat(g);
    check(rendered == rec.root.at("render").as_string(), name + " rendered bytes");
    std::vector<int64_t> expected;
    for (const auto& id : rec.root.at("ids").items()) expected.push_back(id.as_int());
    const auto prompt = frontend.prepare_chat(g);
    check(tok.encode(rendered) == expected && tok.decode(expected, false) == rendered,
          name + " raw IDs");
    if (name == "images") {
      check_video(frontend, std::filesystem::path(path).parent_path(),
                  g.at("messages").items()[0].at("content").items()[0]);
      std::vector<int64_t> expanded;
      for (int64_t id : expected) {
        // One 64x64 canvas has a 2x2 merged grid and two learned newlines.
        if (id == 120120)
          expanded.insert(expanded.end(), 6, id);
        else
          expanded.push_back(id);
      }
      check(prompt.tokens == expanded && prompt.images.size() == 2, "image pad expansion");
      for (const auto& image : prompt.images) {
        check(image.tokens == 6 && image.width == 64 && image.height == 64, "image dimensions");
        check(expanded.at(image.offset - 1) == 120118 && expanded.at(image.offset + 6) == 120119,
              "image token span");
      }
      checked_images = true;
    } else {
      check(prompt.tokens == expected && prompt.images.empty(), name + " text IDs");
    }
    if (name == "calls") {
      check_calls(tok, prompt.tokens, g.at("tools"));
      checked_calls = true;
    } else {
      const auto* effort = g.find("reasoning_effort");
      const bool thinking = !effort || effort->as_string() == "high";
      check(frontend.markers().prompt_opens_thinking(prompt.tokens) == thinking,
            name + " reasoning mode");
    }
    ++count;
  }
  for (auto bad : {R"([{"type":"video_url","video_url":{"url":"unsupported"}}])",
                   R"([{"type":"text","text":"<｜hy_video▁pad:opensource｜>"}])",
                   R"([{"type":"text","text":"<｜hy_video▁end:opensource｜>"}])",
                   R"([{"type":"text","text":"<｜hy_video▁start:opensource｜>"}])",
                   R"([{"type":"text","text":"<｜hy_image▁pad:opensource｜>"}])"}) {
    try {
      const auto body = std::string(R"({"messages":[{"role":"user","content":)") + bad + "}]}";
      (void)frontend.prepare_chat(minijson::parse_document(body).root);
      throw std::runtime_error("accepted unsupported media or orphan marker");
    } catch (const serve::ImageInputError&) {
    }
  }
  check(count == cases && checked_calls && checked_images, "incomplete corpus");
  std::cout << count << " exact renders and token sequences, tool grammar and parser round trip\n";
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: hy41_prompt_test GOLDENS");
    return run(argv[1]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
