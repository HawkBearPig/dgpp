// Differential renders from tools/gen_chat_template_goldens.py --model
// Xylolabs/Ling-3.3-flash-NVFP4.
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
#include "serve/qwen_vision_frontend.hpp"
#include "serve/video_inputs.hpp"
#include "text/tool_grammar.hpp"

namespace {
using namespace dgpp;

void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

void check_media(const serve::LingVisionFrontend& frontend, const std::filesystem::path& data,
                 const text::Tokenizer& tok) {
  check(frontend.supports_images() && frontend.supports_video() == serve::native_video_available(),
        "Ling media capabilities");
  const auto request = minijson::parse_document(R"({
    "messages": [{"role":"user","content":[
      {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0ioAAAAASUVORK5CYII="}},
      {"type":"text","text":"What colour?"}
    ]}], "add_generation_prompt":true
  })");
  const auto prompt = frontend.prepare_chat(request.root);
  check(prompt.images.size() == 1, "missing image");
  const auto& image = prompt.images.front();
  check(image.width == 64 && image.height == 64 && image.tokens == 4, "minimum image grid");
  const auto i = image.offset;
  check(prompt.tokens.at(i - 1) == 157158 && prompt.tokens.at(i + 4) == 157159 &&
            std::count(prompt.tokens.begin() + i, prompt.tokens.begin() + i + 4, 157157) == 4,
        "expanded image markers");
  const auto video = minijson::parse_document(R"({"messages":[{"role":"user","content":[
    {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}]}]})");
  try {
    (void)frontend.prepare_chat(video.root);
    throw std::runtime_error("accepted invalid video input");
  } catch (const serve::ImageInputError&) {
  }
  if (!frontend.supports_video()) return;
  for (const std::string ext : {"mp4", "webm"}) {
    std::ifstream file(data / ("minimax_video_10frames." + ext), std::ios::binary);
    const std::string bytes(std::istreambuf_iterator<char>(file), {});
    check(!bytes.empty(), "missing video fixture");
    const auto uri = "data:video/" + ext + ";base64," + encode_base64(bytes);
    // Five seconds sampled at 1 fps. Repeat the last frame and timestamp.
    const std::string json =
        R"({"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":")" + uri +
        R"(","fps":1}}]}],"add_generation_prompt":true})";
    const auto globals = minijson::parse_document(json);
    const auto clip = frontend.prepare_chat(globals.root);
    check(clip.images.size() == 3, "Ling temporal pair count");
    const auto text = tok.decode(clip.tokens, false);
    check(text.find("<|video_start|><0.5 seconds><|vision_start|><|video_pad|>") !=
                  std::string::npos &&
              text.find("<2.5 seconds><|vision_start|>") != std::string::npos &&
              text.find("<4.0 seconds><|vision_start|>") != std::string::npos &&
              text.find("<|vision_end|><|video_end|>") != std::string::npos,
          "Ling timestamps");
    for (const auto& pair : clip.images)
      check(pair.frames == 2 && pair.width == 384 && pair.height == 384 && pair.tokens == 144 &&
                pair.frame_offsets == std::vector<int64_t>{pair.offset} &&
                clip.tokens.at(pair.offset) == 156909,
            "Ling video segment geometry");
    const auto& last = clip.images.back().rgb;
    const auto halfway = last.begin() + last.size() / 2;
    check(std::equal(last.begin(), halfway, halfway), "Ling odd clip padding");
  }
}

void round_trip(const text::Tokenizer& tok, const minijson::Value& tools,
                const std::vector<int64_t>& prompt) {
  using Parser = text::ToolCallParser;
  const auto vocab = text::GrammarVocab::from_tokenizer(tok, {156892, 156895}, 157184);
  const auto& markers = vocab.markers();
  check(markers.call_newlines && vocab.call_turn_eos() == 156895, "Ling tool markers");
  text::GrammarSpec spec;
  spec.mode = text::GrammarSpec::Mode::kRequired;
  for (const auto& tool : tools.items())
    spec.tools.push_back(text::grammar_tool_from_function(tool.at("function"), nullptr));
  text::GrammarState grammar(&vocab, spec, true);
  Parser parser(markers, [&](const auto& ids) { return tok.decode(ids); }, text::ToolSchemas(tools),
                {});
  const auto first = std::find(prompt.begin(), prompt.end(), markers.think_open.id);
  const auto last = std::find(first, prompt.end(), markers.turn_end.id);
  check(last != prompt.end(), "missing assistant message");
  std::string reasoning;
  std::vector<Parser::Call> calls;
  for (auto it = first + 1; it <= last; ++it) {
    check(grammar.allows(*it), std::format("rejected {} in {}", *it, grammar.state_name()));
    grammar.advance(*it);
    std::vector<Parser::Event> events;
    if (it != last)
      parser.feed(*it, &events);
    else
      parser.finish(&events);
    for (const auto& event : events) {
      if (event.kind == Parser::Event::Kind::kReasoning) reasoning += event.text;
      if (event.kind == Parser::Event::Kind::kToolCall) calls.push_back(event.call);
      check(event.kind != Parser::Event::Kind::kContent, "structural LF leaked into content");
    }
  }
  check(reasoning == "check" && calls.size() == 2, "parallel calls");
  check(calls[0].name == "query" && calls[0].arguments == R"({"city": "天津", "days": 2})" &&
            calls[1].name == "ping" && calls[1].arguments == "{}",
        "typed arguments");
  text::GrammarState strict(&vocab, spec, false);
  for (const auto id : tok.encode("<tool_call>query\n")) strict.advance(id);
  check(strict.allows(markers.arg_key_open.id) && !strict.allows(markers.tool_call_close.id),
        "strict required arguments");
}
}  // namespace

int main(int argc, char** argv) try {
  check(argc == 2, "expected Ling prompt corpus");
  std::ifstream file(argv[1]);
  std::string line;
  check(static_cast<bool>(std::getline(file, line)), "missing Ling prompt corpus");
  const auto header = minijson::parse_document(line);
  std::string error;
  const auto snap = hf::model_dir(std::string(header.root.at("model").as_string()), &error);
  if (snap.empty()) {
    std::cerr << "Skipping Ling prompt test, checkpoint unavailable " << error << '\n';
    return 2;
  }
  const auto tok = text::Tokenizer::load(snap + "/tokenizer.json");
  const auto tpl = text::ChatTemplate::load(snap + "/chat_template.jinja");
  check(
      std::format("{:016x}", tok.revision_hash()) ==
              header.root.at("tokenizer_revision").as_string() &&
          std::format("{:016x}", tpl.source_hash()) == header.root.at("template_hash").as_string(),
      "Ling tokenizer or template revision changed");
  const serve::LingVisionFrontend frontend(&tok, &tpl, {157158, 157157, 157159});
  check_media(frontend, std::filesystem::path(argv[1]).parent_path(), tok);
  check(frontend.template_reads("enable_thinking") && frontend.template_reads("preserve_thinking"),
        "thinking switches");
  check(frontend.boundary_token_ids() == std::vector<int64_t>{157151}, "role boundary");
  int cases = 0;
  bool calls = false;
  while (std::getline(file, line)) {
    const auto record = minijson::parse_document(line);
    const auto& globals = record.root.at("kwargs");
    const std::string name(record.root.at("name").as_string());
    check(frontend.render_chat(globals) == record.root.at("render").as_string(), name + " render");
    std::vector<int64_t> ids;
    for (const auto& id : record.root.at("ids").items()) ids.push_back(id.as_int());
    check(frontend.prepare_chat(globals).tokens == ids, name + " token ids");
    check(frontend.markers().prompt_opens_thinking(ids) == (name != "plain"), name + " reasoning");
    if (name == "parallel") {
      round_trip(tok, globals.at("tools"), ids);
      calls = true;
    }
    ++cases;
  }
  check(calls && cases == header.root.at("cases").as_int(), "incomplete Ling prompt corpus");
  std::cout << cases
            << " Ling renders and token sequences, images, tool grammar and parser passed\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
