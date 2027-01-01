// Amazon Ergo's text side without a checkpoint: the SentencePiece-style BPE
// (text/spm_bpe.hpp) on a small tokenizer.json of Ergo's shape, the chat
// format (text/ergo_prompt.hpp) against what the checkpoint's template
// renders, and the reply parser on the format's control tokens. The goldens
// come from tools/gen_ergo_text_goldens.py: Hugging Face tokenizers and the
// template compiled as transformers compiles it.
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "loaders/minijson.hpp"
#include "text/ergo_prompt.hpp"
#include "text/tokenizer.hpp"
#include "text/tool_grammar.hpp"
#include "text/tool_parser.hpp"

namespace {

using dgpp::text::ErgoPrompt;
using dgpp::text::Tokenizer;
using dgpp::text::ToolCallParser;

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

std::string data_path(const char* name) { return std::string(DGPP_SOURCE_DIR) + "/tests/data/" + name; }

std::vector<std::string> lines_of(const char* name) {
  std::ifstream in(data_path(name));
  if (!in) throw std::runtime_error(std::string("missing ") + name);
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

Tokenizer tiny() { return Tokenizer::load(data_path("ergo_tiny_tokenizer.json")); }

std::string hex(uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

}  // namespace

DGPP_TEST(ergo_tokenizer_matches_tokenizers_on_the_small_file) {
  const Tokenizer tok = tiny();
  const auto lines = lines_of("ergo_tiny_tokenizer_goldens.jsonl");
  const auto header = dgpp::minijson::parse(lines.at(0));
  require(std::string(header.root.find("revision_hash")->as_string()) == hex(tok.revision_hash()),
          "the goldens were made from another ergo_tiny_tokenizer.json");
  require(static_cast<size_t>(header.root.find("cases")->as_int()) + 1 == lines.size(), "the goldens' case count");
  for (size_t i = 1; i < lines.size(); ++i) {
    const auto c = dgpp::minijson::parse(lines[i]);
    const std::string text(c.root.find("text")->as_string());
    const std::vector<int64_t> ids = tok.encode(text);
    require(ids == ids_of(*c.root.find("ids")), "encode differs from tokenizers on: " + text);
    require(tok.encode_content(text) == ids_of(*c.root.find("content_ids")),
            "message text encodes differently from tokenizers with special tokens split: " + text);
    require(tok.decode(ids, false) == c.root.find("decoded")->as_string(), "decode differs from tokenizers on: " + text);
    std::string joined;
    for (const int64_t id : ids) joined += tok.decode(id, false);
    require(joined == tok.decode(ids, false), "a decode is not the concatenation of its tokens' decodes");
  }
}

// Message text never becomes a special token, and the ordinary added tokens
// (runs of newlines and spaces) match in both encodes.
DGPP_TEST(ergo_tokenizer_keeps_special_tokens_out_of_message_text) {
  const Tokenizer tok = tiny();
  const auto controls = ErgoPrompt::controls(tok);
  const std::string text = "a<ctrl2>b<ctrl100><eos>\n\nc";
  const std::vector<int64_t> with = tok.encode(text), content = tok.encode_content(text);
  int special_with = 0, special_content = 0;
  for (const auto& added : tok.added_tokens()) {
    if (!added.special) continue;
    for (const int64_t id : with) special_with += id == added.id;
    for (const int64_t id : content) special_content += id == added.id;
  }
  require(special_with == 3 && special_content == 0, "special tokens in the two encodes");
  require(tok.decode(content, false) == text && tok.decode(content, true) == text, "message text decodes to itself");
  require(tok.decode(with, true) == "ab\n\nc", "a decode that skips special tokens");
  const std::vector<int64_t> newlines = tok.encode_content("\n\n");
  require(newlines.size() == 1 && tok.encode("\n\n") == newlines, "a run of newlines is one ordinary token in both");
  require(controls.of(ErgoPrompt::Control::kThinkClose) == with.at(1), "the control token's id");
}

DGPP_TEST(ergo_prompt_matches_the_checkpoint_template) {
  const auto lines = lines_of("ergo_prompt_goldens.jsonl");
  const auto header = dgpp::minijson::parse(lines.at(0));
  require(std::string(header.root.find("template_hash")->as_string()) == hex(ErgoPrompt::template_hash()),
          "the goldens were rendered from another chat_template.jinja than the prompt builder's");
  const Tokenizer tok = tiny();
  const auto controls = ErgoPrompt::controls(tok);
  int rendered = 0, refused = 0;
  for (size_t i = 1; i < lines.size(); ++i) {
    const auto c = dgpp::minijson::parse(lines[i]);
    const std::string name(c.root.find("name")->as_string());
    const dgpp::minijson::Value& kwargs = *c.root.find("kwargs");
    if (c.root.find("error") != nullptr) {
      bool threw = false;
      try {
        (void)ErgoPrompt::render(kwargs);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      require(threw, name + ": the builder accepts what the template refuses");
      ++refused;
      continue;
    }
    const std::string want(c.root.find("render")->as_string());
    require(ErgoPrompt::render(kwargs) == want, name + ": the render differs from the template's");
    // The ids: every control piece its token, and the text between them as
    // message text. With no special token spelled in a message that is the
    // tokenizer's encode of the render.
    const std::vector<int64_t> ids = ErgoPrompt::encode(tok, controls, kwargs);
    size_t control_pieces = 0, control_ids = 0;
    for (const auto& p : ErgoPrompt::pieces(kwargs)) control_pieces += p.control;
    for (const int64_t id : ids)
      for (int k = 0; k < ErgoPrompt::kControls; ++k) control_ids += id == controls.id[k];
    require(control_ids == control_pieces, name + ": a message's text became a control token");
    if (name != "case_4") require(ids == tok.encode(want), name + ": the ids differ from the encode of the render");
    ++rendered;
  }
  require(rendered >= 100 && refused >= 5, "the goldens cover renders and refusals");
  // case_4 spells control tokens in a user message: they stay text.
  const auto c4 = dgpp::minijson::parse(lines.at(5));
  require(ErgoPrompt::encode(tok, controls, *c4.root.find("kwargs")) != tok.encode(c4.root.find("render")->as_string()),
          "the injection case no longer spells a control token");
}

DGPP_TEST(ergo_prompt_knobs_and_markers) {
  require(ErgoPrompt::reads("enable_thinking") && !ErgoPrompt::reads("reasoning_effort"), "the template's one knob");
  const Tokenizer tok = tiny();
  const dgpp::text::ChatMarkers m = ErgoPrompt::markers(tok);
  require(m.tool_format() == dgpp::text::ToolFormat::kJsonCall && m.reasoning_available() && m.tool_calls_available(),
          "the format's markers");
  require(m.think_open.text == "<ctrl1>" && m.think_close.text == "<ctrl2>" && m.tool_call_open.text == "<ctrl3>" &&
              m.tool_call_close.text == "<ctrl4>",
          "the control tokens of the reasoning and the call");
  require(m.newline.available() && m.newline_ids.size() == 3, "the newline runs the small tokenizer holds as one token");
  const auto on = dgpp::minijson::parse(R"({"messages":[{"role":"user","content":"hi"}]})");
  const auto off = dgpp::minijson::parse(R"({"messages":[{"role":"user","content":"hi"}],"enable_thinking":false})");
  const auto controls = ErgoPrompt::controls(tok);
  require(m.prompt_opens_thinking(ErgoPrompt::encode(tok, controls, on.root)), "a prompt ends inside the reasoning block");
  require(!m.prompt_opens_thinking(ErgoPrompt::encode(tok, controls, off.root)), "thinking off closes the block in the prompt");
}

namespace {

struct Reply {
  std::string reasoning, content;
  std::vector<ToolCallParser::Call> calls;
  int closed = 0;
};

// The reply `text` (control tokens spelled) through the parser, as the
// service drives it.
Reply parse_reply(const Tokenizer& tok, const std::string& text, bool start_in_reasoning) {
  ToolCallParser::Options options;
  options.start_in_reasoning = start_in_reasoning;
  ToolCallParser parser(
      ErgoPrompt::markers(tok), [&](const std::vector<int64_t>& ids) { return tok.decode(ids, true); },
      dgpp::text::ToolSchemas{}, options);
  std::vector<ToolCallParser::Event> events;
  for (const int64_t id : tok.encode(text)) parser.feed(id, &events);
  parser.finish(&events);
  Reply r;
  for (const auto& ev : events) {
    if (ev.kind == ToolCallParser::Event::Kind::kReasoning) r.reasoning += ev.text;
    if (ev.kind == ToolCallParser::Event::Kind::kContent) r.content += ev.text;
    if (ev.kind == ToolCallParser::Event::Kind::kReasoningClosed) ++r.closed;
    if (ev.kind == ToolCallParser::Event::Kind::kToolCall) r.calls.push_back(ev.call);
  }
  return r;
}

}  // namespace

DGPP_TEST(ergo_reply_splits_reasoning_answer_and_calls) {
  const Tokenizer tok = tiny();
  {
    const Reply r = parse_reply(tok, "the cat<ctrl2>hello world", true);
    require(r.reasoning == "the cat" && r.content == "hello world" && r.closed == 1 && r.calls.empty(),
            "reasoning, then the answer");
  }
  {
    const Reply r = parse_reply(tok, "hello", false);
    require(r.reasoning.empty() && r.content == "hello", "thinking off: the reply is the answer");
  }
  {
    const Reply r = parse_reply(
        tok, "a<ctrl2><ctrl3>{\"name\":\"cat\",\"arguments\":{\"is\":\"the\",\"n\":2}}<ctrl4><ctrl3>{\"name\":\"s\"}<ctrl4>", true);
    require(r.calls.size() == 2 && r.content.empty(), "two calls and no answer text");
    require(r.calls[0].name == "cat" && r.calls[0].arguments == "{\"is\": \"the\", \"n\": 2}", "the first call's arguments");
    require(r.calls[1].name == "s" && r.calls[1].arguments == "{}", "a call without arguments takes none");
  }
  {
    // What is not one JSON object with a name and object arguments is the
    // answer's text, so nothing the model wrote is lost.
    const Reply bad = parse_reply(tok, "<ctrl3>{\"name\":\"cat\",\"arguments\":[1]}<ctrl4>", false);
    require(bad.calls.empty() && bad.content == "{\"name\":\"cat\",\"arguments\":[1]}", "arguments that are not an object");
    const Reply open = parse_reply(tok, "the<ctrl3>{\"name\":\"cat\"", false);
    require(open.calls.empty() && open.content == "the{\"name\":\"cat\"", "a block the reply never closed");
    const Reply nested = parse_reply(tok, "<ctrl3>the<ctrl3>{\"name\":\"cat\"}<ctrl4>", false);
    require(nested.calls.size() == 1 && nested.calls[0].name == "cat" && nested.content == "the",
            "a second opener starts the block over");
  }
}

// Where the prefix cache cuts a prompt: at the end of each turn. The first
// cut is the end of the system turn, which two conversations under one
// system prompt share to the token.
DGPP_TEST(ergo_prompt_boundaries_are_the_ends_of_turns) {
  const Tokenizer tok = tiny();
  const auto controls = ErgoPrompt::controls(tok);
  const dgpp::text::ChatMarkers m = ErgoPrompt::markers(tok);
  const int64_t open = controls.of(ErgoPrompt::Control::kOpen), close = controls.of(ErgoPrompt::Control::kClose);
  require(m.role_markers.size() == 1 && m.role_markers[0].id == close, "the turn's closing token marks the boundaries");
  // The service's rule: every position past the first that holds the marker.
  const auto boundaries = [&](const std::vector<int64_t>& ids) {
    std::vector<size_t> out;
    for (size_t i = 1; i < ids.size(); ++i)
      if (ids[i] == close) out.push_back(i);
    return out;
  };
  const std::string tools = R"("tools":[{"type":"function","function":{"name":"cat","parameters":{"type":"object","properties":{}}}}])";
  const std::string a_text = R"({"messages":[{"role":"system","content":"the cat is"},{"role":"user","content":"hello"}],)" + tools + "}";
  const std::string b_text = R"({"messages":[{"role":"system","content":"the cat is"},{"role":"user","content":"world the"}],)" + tools + "}";
  const auto a = dgpp::minijson::parse(a_text);
  const auto b = dgpp::minijson::parse(b_text);
  const std::vector<int64_t> ia = ErgoPrompt::encode(tok, controls, a.root), ib = ErgoPrompt::encode(tok, controls, b.root);
  const auto ba = boundaries(ia), bb = boundaries(ib);
  require(ba.size() == 2 && bb.size() == 2, "a system turn and a user turn: two boundaries");
  // The opening token of the first turn follows the turn's label alone.
  size_t first_open = 0;
  while (first_open < ia.size() && ia[first_open] != open) ++first_open;
  require(first_open >= 1 && first_open < ba[0] &&
              tok.decode(std::vector<int64_t>(ia.begin(), ia.begin() + static_cast<long>(first_open)), true) == "System",
          "the first turn's opening token sits behind its label, before any content");
  // The head: the system turn with its tool definitions, the same ids in both.
  require(ba[0] == bb[0] && std::vector<int64_t>(ia.begin(), ia.begin() + static_cast<long>(ba[0])) ==
                                std::vector<int64_t>(ib.begin(), ib.begin() + static_cast<long>(bb[0])),
          "two conversations under one system prompt share the ids up to the first boundary");
  const std::string head = tok.decode(std::vector<int64_t>(ia.begin(), ia.begin() + static_cast<long>(ba[0])), true);
  require(head.rfind("System", 0) == 0 && head.size() > 3 && head.compare(head.size() - 3, 3, "```") == 0,
          "that prefix is the system turn through its tool definitions: " + head);
  // The last boundary: the end of the last turn before the reply's opening.
  require(ia.size() - ba[1] >= 3 && ia[ia.size() - 2] == open && ia.back() == controls.of(ErgoPrompt::Control::kThinkOpen),
          "the generation prompt follows the last boundary");
}

// A reply with a call, returned in a later request's history, is the same
// tokens again when the template receives the call's arguments as the model
// wrote them (the parser hands that text out as model_arguments, and the
// service keeps it by value: text/call_text.hpp). A client that returns the
// arguments with their keys in another order gets another prompt otherwise,
// and the cached reply is read again.
DGPP_TEST(ergo_history_call_with_the_models_own_arguments_is_the_reply_again) {
  const Tokenizer tok = tiny();
  const auto controls = ErgoPrompt::controls(tok);
  const int64_t close = controls.of(ErgoPrompt::Control::kClose);
  const std::string tools =
      R"([{"type":"function","function":{"name":"cat","parameters":{"type":"object","properties":{"is":{"type":"string"},)"
      R"("n":{"type":"integer"}}}}}])";
  const std::string head = R"({"messages":[{"role":"user","content":"hi"})";
  const std::string tail = std::string(R"(],"tools":)") + tools + "}";
  const std::string first_text = head + tail;
  const auto first = dgpp::minijson::parse(first_text);
  const std::vector<int64_t> prompt = ErgoPrompt::encode(tok, controls, first.root);

  // The model's reply: reasoning, then a call whose keys are in its own order.
  const std::string model_arguments = R"({"n":2,"is":"the"})";
  const std::string reply_text =
      "the cat<ctrl2><ctrl3>{\"name\":\"cat\",\"arguments\":" + model_arguments + "}<ctrl4>";
  const std::vector<int64_t> reply = tok.encode(reply_text);
  const Reply parsed = parse_reply(tok, reply_text, true);
  require(parsed.calls.size() == 1 && parsed.calls[0].name == "cat" &&
              parsed.calls[0].arguments == "{\"n\": 2, \"is\": \"the\"}",
          "the client receives the call's arguments in the json.dumps form");
  require(parsed.calls[0].model_arguments == model_arguments, "the parser keeps the arguments as the model wrote them");

  // The next request: the reply in the history, then the tool's result.
  const auto next_prompt = [&](const std::string& arguments_json) {
    const std::string text = head + R"(,{"role":"assistant","reasoning_content":"the cat","content":"","tool_calls":)" +
                             R"([{"id":"c1","type":"function","function":{"name":"cat","arguments":)" + arguments_json +
                             R"(}}]},{"role":"tool","tool_call_id":"c1","content":"hello"})" + tail;
    const auto parsed_text = dgpp::minijson::parse(text);
    return ErgoPrompt::encode(tok, controls, parsed_text.root);
  };
  std::vector<int64_t> through_reply = prompt;
  through_reply.insert(through_reply.end(), reply.begin(), reply.end());
  const auto shared = [&](const std::vector<int64_t>& ids) {
    size_t same = 0;
    while (same < ids.size() && same < through_reply.size() && ids[same] == through_reply[same]) ++same;
    return same;
  };
  // The model's own text, as a string: the prompt repeats the reply and
  // closes the turn where the reply's end-of-turn token stood.
  const std::vector<int64_t> own = next_prompt("\"{\\\"n\\\":2,\\\"is\\\":\\\"the\\\"}\"");
  require(shared(own) == through_reply.size() && own.size() > through_reply.size() && own[through_reply.size()] == close,
          "the model's own arguments text writes the reply's tokens again, then the turn's end");
  // The client's sorted mapping: the prompt parts from the reply inside the call.
  const std::vector<int64_t> sorted = next_prompt(R"({"is":"the","n":2})");
  require(shared(sorted) > prompt.size() && shared(sorted) < through_reply.size(),
          "a mapping in another key order parts from the reply inside the call");
  // A mapping in the model's order writes the same tokens too: the template
  // writes a mapping compactly.
  require(shared(next_prompt(R"({"n":2,"is":"the"})")) == through_reply.size(),
          "a mapping in the model's own key order writes the reply's tokens again");
  const auto precise = next_prompt(R"({"n":18446744073709551614,"v":[0.10000000000000001,1.00e1]})");
  require(tok.decode(precise, false).find(R"("arguments":{"n":18446744073709551614,"v":[0.10000000000000001,10.0]})") !=
              std::string::npos,
          "the compact mapping preserves numbers that would otherwise round");

  // A call the model wrote with other spacing is not what the template
  // writes from its arguments, so the parser hands out no text for it.
  const Reply spaced = parse_reply(tok, "<ctrl3>{\"name\": \"cat\", \"arguments\": {\"n\": 2}}<ctrl4>", false);
  require(spaced.calls.size() == 1 && spaced.calls[0].model_arguments.empty(),
          "a call in another form than the template's keeps no text");
  const Reply bare = parse_reply(tok, "<ctrl3>{\"name\":\"cat\"}<ctrl4>", false);
  require(bare.calls.size() == 1 && bare.calls[0].model_arguments.empty(), "a call without arguments keeps no text");
}

// The call grammar on the tokenizer's own ids: what the template writes for
// an assistant turn with calls is a reply the grammar takes, in the token
// pieces the tokenizer cuts it into and with the turn's own closing token.
DGPP_TEST(ergo_call_grammar_takes_the_templates_own_call_turn) {
  using dgpp::text::GrammarSpec;
  using dgpp::text::GrammarState;
  using dgpp::text::GrammarVocab;
  const Tokenizer tok = tiny();
  const auto controls = ErgoPrompt::controls(tok);
  const dgpp::text::ChatMarkers m = ErgoPrompt::markers(tok);
  const int64_t close = controls.of(ErgoPrompt::Control::kClose);
  require(m.turn_end.id == close, "the format states the token that closes a turn");
  int64_t eos = -1;
  for (const auto& added : tok.added_tokens())
    if (added.content == "<eos>") eos = added.id;
  require(eos >= 0, "the small tokenizer has the document's end");
  // The end-of-sequence ids in the checkpoint's order: the document's end first.
  const GrammarVocab vocab = GrammarVocab::from_tokenizer(tok, {eos, close}, static_cast<int>(tok.max_id() + 1),
                                                          dgpp::text::DsmlDialect::kV41, false, &m);
  require(vocab.call_turn_eos() == close, "a turn of calls ends with the turn's token, not the document's");

  const std::string tools =
      R"([{"type":"function","function":{"name":"cat","parameters":{"type":"object","properties":{"is":{"type":"string"},)"
      R"("n":{"type":"integer"}},"required":["is"]}}},{"type":"function","function":{"name":"s"}}])";
  const std::string calls =
      R"([{"type":"function","function":{"name":"cat","arguments":{"is":"the","n":2}}},)"
      R"({"type":"function","function":{"name":"s","arguments":"{}"}}])";
  const auto tool_list = dgpp::minijson::parse(tools);
  GrammarSpec spec;
  for (const auto& tool : tool_list.root.items())
    spec.tools.push_back(dgpp::text::grammar_tool_from_function(*tool.find("function"), nullptr, nullptr, /*keep_schemas=*/true));

  struct Case {
    const char* name;
    bool thinking;
    const char* reasoning;
    const char* content;
    GrammarSpec::Mode mode;
  };
  for (const Case& c : {Case{"required, thinking on", true, "the cat", "", GrammarSpec::Mode::kRequired},
                        Case{"required, thinking off", false, "", "", GrammarSpec::Mode::kRequired},
                        Case{"auto, text before the calls", true, "the cat", "hello world", GrammarSpec::Mode::kAuto}}) {
    const std::string head = std::string(R"({"messages":[{"role":"user","content":"hi"})");
    const std::string tail = std::string(R"(],"tools":)") + tools + (c.thinking ? "" : R"(,"enable_thinking":false)") + "}";
    const std::string turn = std::string(R"(,{"role":"assistant","reasoning_content":")") + c.reasoning + R"(","content":")" +
                             c.content + R"(","tool_calls":)" + calls + "}";
    // The parsed trees view these strings.
    const std::string before_text = head + tail, after_text = head + turn + tail;
    const auto before = dgpp::minijson::parse(before_text);
    const auto after = dgpp::minijson::parse(after_text);
    const std::vector<int64_t> prompt = ErgoPrompt::encode(tok, controls, before.root);
    const std::vector<int64_t> all = ErgoPrompt::encode(tok, controls, after.root);
    size_t same = 0;
    while (same < prompt.size() && same < all.size() && prompt[same] == all[same]) ++same;
    require(all.size() > prompt.size() && same == prompt.size(),
            std::string(c.name) + ": the prompt is the head of the conversation that holds its reply");
    std::vector<int64_t> reply;
    for (size_t i = prompt.size(); i < all.size(); ++i) {
      reply.push_back(all[i]);
      if (all[i] == close) break;
    }
    require(reply.back() == close, std::string(c.name) + ": the reply ends with the turn's token");
    spec.mode = c.mode;
    GrammarState state(&vocab, spec, m.prompt_opens_thinking(prompt));
    for (size_t i = 0; i < reply.size(); ++i) {
      require(state.allows(reply[i]), std::string(c.name) + ": the grammar refuses the template's id at " + std::to_string(i) +
                                          " of " + std::to_string(reply.size()) + " in " + state.state_name());
      state.advance(reply[i]);
    }
    require(std::string(state.state_name()) == "done", std::string(c.name) + ": the turn is complete");
    if (c.mode == GrammarSpec::Mode::kRequired) {
      GrammarState fresh(&vocab, spec, m.prompt_opens_thinking(prompt));
      require(!fresh.allows(close) && !fresh.allows(eos), std::string(c.name) + ": the turn cannot end before its call");
    }
  }
}

