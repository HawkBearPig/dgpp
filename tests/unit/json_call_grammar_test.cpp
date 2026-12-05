// The constrained-decoding grammar of the JSON call format without a
// checkpoint: a call is one JSON object between two control tokens, and the
// grammar runs over a byte vocabulary that carries the control tokens as
// single ids with no text, as a tokenizer decodes them.
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "loaders/minijson.hpp"
#include "text/json_call_schema.hpp"
#include "text/tool_grammar.hpp"
#include "text/tool_parser.hpp"

namespace {
using namespace dgpp::text;

// The reasoning block's two tokens, the call block's two, the turn's end and
// the document's end, at ids 256 to 261 behind the bytes.
const std::vector<std::string> kControls = {"<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>", "</s>"};
const std::string T1 = kControls[0], T2 = kControls[1], C3 = kControls[2], C4 = kControls[3], END = kControls[4],
                  DOC = kControls[5];
constexpr int64_t kFirstControl = 256;
constexpr int64_t kTurnEnd = 260, kDocEnd = 261;

void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

ChatMarkers markers() {
  ChatMarkers m;
  m.think_open = {kFirstControl + 0, T1};
  m.think_close = {kFirstControl + 1, T2};
  m.tool_call_open = {kFirstControl + 2, C3};
  m.tool_call_close = {kFirstControl + 3, C4};
  m.turn_end = {kTurnEnd, END};
  m.json_calls = true;
  return m;
}

// Bytes 1..255 as single ids, the six control ids with no text, then any
// merged pieces. The end-of-sequence ids are the checkpoint's order: the
// document's end first.
GrammarVocab vocab(std::vector<std::string> extra = {}) {
  std::vector<std::string> texts(kFirstControl + kControls.size());
  for (int i = 1; i < 256; ++i) texts[static_cast<size_t>(i)] = std::string(1, static_cast<char>(i));
  texts.insert(texts.end(), extra.begin(), extra.end());
  const auto size = texts.size();
  return GrammarVocab(std::move(texts), markers(), {kDocEnd, kTurnEnd}, static_cast<int>(size), kTurnEnd);
}

int control_at(const std::string& text, size_t at) {
  for (size_t k = 0; k < kControls.size(); ++k)
    if (text.compare(at, kControls[k].size(), kControls[k]) == 0) return static_cast<int>(k);
  return -1;
}

std::vector<int64_t> byte_ids(const std::string& text) {
  std::vector<int64_t> ids;
  for (size_t at = 0; at < text.size();) {
    const int k = control_at(text, at);
    if (k < 0) {
      ids.push_back(static_cast<unsigned char>(text[at++]));
      continue;
    }
    ids.push_back(kFirstControl + k);
    at += kControls[static_cast<size_t>(k)].size();
  }
  return ids;
}

// The index of the first refused id, or ids.size(). The mask and the
// pointwise rule must agree on every id at every position.
size_t accepts(const GrammarVocab& v, const GrammarSpec& spec, const std::vector<int64_t>& ids, bool in_reasoning) {
  GrammarState state(&v, spec, in_reasoning);
  for (size_t i = 0; i < ids.size(); ++i) {
    TokenMask mask;
    state.mask(&mask);
    for (int id = 0; id < v.vocab_size(); ++id)
      require(mask.allows(id) == state.allows(id),
              "the mask and the pointwise rule differ in " + std::string(state.state_name()) + " at id " + std::to_string(id));
    if (!state.allows(ids[i])) return i;
    state.advance(ids[i]);
    require(state.active() || i + 1 == ids.size(), "an allowed id keeps the grammar alive");
  }
  return ids.size();
}

// The calls the reply parser reads from the same ids.
std::vector<ToolCallParser::Call> parsed_calls(const std::vector<int64_t>& ids, bool in_reasoning) {
  ToolCallParser::Options options;
  options.start_in_reasoning = in_reasoning;
  ToolCallParser parser(
      markers(),
      [](const std::vector<int64_t>& v) {
        std::string out;
        for (const int64_t id : v)
          if (id < kFirstControl) out += static_cast<char>(id);
        return out;
      },
      ToolSchemas(), options);
  std::vector<ToolCallParser::Event> events;
  for (const int64_t id : ids) {
    if (id == kTurnEnd || id == kDocEnd) break;
    parser.feed(id, &events);
  }
  parser.finish(&events);
  std::vector<ToolCallParser::Call> calls;
  for (const auto& ev : events)
    if (ev.kind == ToolCallParser::Event::Kind::kToolCall) calls.push_back(ev.call);
  return calls;
}

GrammarSpec tools_spec(GrammarSpec::Mode mode, bool parallel = true) {
  const auto weather = dgpp::minijson::parse(
      R"({"name":"get_weather","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},)"
      R"("days":{"type":"integer","minimum":0,"maximum":14},"units":{"type":"string","enum":["metric","imperial"]},)"
      R"("where":{"$ref":"#/$defs/place"}},"$defs":{"place":{"type":"object","properties":{"lat":{"type":"number"}},)"
      R"("required":["lat"],"additionalProperties":false}},"required":["city"],"additionalProperties":false}})");
  // A second tool with a definition of the same name and another shape. It
  // is not strict and opens its keys.
  const auto ship = dgpp::minijson::parse(
      R"({"name":"ship_to","parameters":{"type":"object","properties":{"where":{"$ref":"#/$defs/place"}},)"
      R"("$defs":{"place":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"],)"
      R"("additionalProperties":false}},"required":["where"],"additionalProperties":true}})");
  const auto clock = dgpp::minijson::parse(R"({"name":"get_time","parameters":{"type":"object","properties":{}}})");
  GrammarSpec spec;
  spec.mode = mode;
  spec.parallel = parallel;
  for (const auto* def : {&weather, &ship, &clock})
    spec.tools.push_back(grammar_tool_from_function(def->root, nullptr, nullptr, /*keep_schemas=*/true));
  return spec;
}

std::string call(const std::string& name, const std::string& args) {
  return C3 + R"({"name":")" + name + R"(","arguments":)" + args + "}" + C4;
}

DGPP_TEST(json_call_grammar_enforces_each_mode) {
  const GrammarVocab v = vocab();
  using Mode = GrammarSpec::Mode;
  // A reply that follows a prompt ending inside the reasoning block.
  const auto accepted = [&](const GrammarSpec& spec, const std::string& text) {
    const std::vector<int64_t> ids = byte_ids(text);
    return accepts(v, spec, ids, /*in_reasoning=*/true) == ids.size();
  };
  const std::string think = "Let me check the weather." + T2;
  const std::string paris = call("get_weather", R"({"city":"Paris","days":3})");
  const std::string clock = call("get_time", "{}");

  const auto autos = tools_spec(Mode::kAuto);
  require(accepted(autos, think + "It is sunny." + END), "auto: a plain answer");
  require(accepted(autos, think + "It is sunny." + DOC), "auto: an answer that ends the document");
  require(accepted(autos, think + paris + END), "auto: a call");
  require(accepted(autos, think + "One moment." + paris + clock + END), "auto: text and two calls");
  require(accepted(autos, think + C3 + R"({ "arguments" : {"units":"metric" , "city":"Oslo"} , "name" : "get_weather" })" + C4 + END),
          "auto: JSON whitespace and key order");
  require(accepted(autos, think + call("get_weather", R"({"city":"Oslo","where":{"lat":59.9}})") + END),
          "auto: an argument behind a $ref");
  require(!accepted(autos, think + call("get_weather", R"({"city":"Oslo","where":{"code":"x"}})") + END),
          "auto: a $ref argument off its tool's definition");
  require(accepted(autos, think + call("ship_to", R"({"where":{"code":"x"}})") + END),
          "auto: the second tool's definition of the same name");
  require(!accepted(autos, think + call("ship_to", R"({"where":{"lat":1.5}})") + END),
          "auto: the second tool under the first tool's definition");
  require(accepted(autos, think + call("ship_to", R"({"where":{"code":"x"},"note":"fragile"})") + END),
          "auto: a tool that left its keys open takes another key");
  require(!accepted(autos, think + call("ship_to", "{}") + END), "auto: a required argument of a tool that is not strict");
  require(!accepted(autos, think + call("get_weather", R"({"days":3})") + END), "auto: a required argument is missing");
  require(!accepted(autos, think + call("get_weather", R"({"city":"Paris","days":"three"})") + END),
          "auto: an argument of the wrong type");
  require(!accepted(autos, think + call("get_weather", R"({"city":"Paris","days":15})") + END), "auto: an integer past its maximum");
  require(!accepted(autos, think + call("get_weather", R"({"city":"Paris","units":"kelvin"})") + END),
          "auto: a value outside the enum");
  require(!accepted(autos, think + call("get_weather", R"({"city":"Paris","extra":1})") + END), "auto: an undeclared key");
  require(!accepted(autos, think + call("launch", "{}") + END), "auto: a tool that was not declared");
  require(!accepted(autos, think + C3 + R"({"name":"get_time"})" + C4 + END), "auto: a call without its arguments");
  require(!accepted(autos, think + C3 + R"({"name":"get_time","arguments":{},"id":1})" + C4 + END), "auto: a third key in the call");
  require(!accepted(autos, think + C3 + R"([{"name":"get_time","arguments":{}}])" + C4 + END), "auto: a body that is not an object");
  require(!accepted(autos, think + C3 + " " + R"({"name":"get_time","arguments":{}})" + C4 + END),
          "auto: whitespace before a call's body");
  require(!accepted(autos, think + C3 + R"({"name":"get_time","arguments":{}})" + " " + C4 + END),
          "auto: whitespace after a call's body");
  require(!accepted(autos, think + C3 + R"({"name":"get_time","arguments":{})" + END), "auto: the turn ends inside a call");
  require(!accepted(autos, think + C3 + R"({"name":"get_time",)" + C3), "auto: a call opens inside a call");
  require(!accepted(autos, think + C4), "auto: the closing token without a call");

  const auto single = tools_spec(Mode::kAuto, false);
  require(accepted(single, think + "Checking." + paris + END), "auto, one call: text, the call, the turn's end");
  require(!accepted(single, think + paris + clock + END), "auto, one call: a second call");
  require(!accepted(single, think + paris + DOC), "after its last call a turn ends with the turn's token");

  const auto none = tools_spec(Mode::kForbidCalls);
  require(accepted(none, think + "It is sunny." + END) && !accepted(none, think + paris + END), "none: text only");

  const auto required = tools_spec(Mode::kRequired);
  require(!accepted(required, think + "It is sunny." + END), "required: a turn without a call");
  require(!accepted(required, think + "One moment." + paris + END), "required: text before the call");
  require(!accepted(required, std::string("Thinking") + END), "required: the turn ends inside the reasoning");
  require(accepted(required, think + paris + END), "required: reasoning then the call");
  require(accepted(required, think + paris + clock + END), "required: several calls");
  require(!accepted(required, think + paris + "Done." + END), "required: text after the call");
  require(!accepted(tools_spec(Mode::kRequired, false), think + paris + clock + END), "required, one call: a second call");

  auto named = tools_spec(Mode::kNamed);
  named.named = "get_time";
  require(accepted(named, think + clock + END), "named: the named call");
  require(!accepted(named, think + paris + END), "named: another tool");
  require(!accepted(named, think + clock + clock + END), "named: a second call");
  require(!accepted(named, think + clock + "Done." + END), "named: text after the call");
  require(!accepted(named, think + "It is noon." + END), "named: no call");

  // Thinking switched off: the prompt closed the block and the reply is the body.
  const std::vector<int64_t> direct = byte_ids(paris + END);
  require(accepts(v, required, direct, /*in_reasoning=*/false) == direct.size(), "required with thinking off: the call first");
}

DGPP_TEST(json_call_grammar_accepted_calls_are_the_parsers_calls) {
  const GrammarVocab v = vocab();
  const auto spec = tools_spec(GrammarSpec::Mode::kRequired);
  const std::string reply = "Two lookups." + T2 + call("get_weather", R"({"city":"São Paulo","days":2,"units":"metric"})") +
                            C3 + R"({ "arguments": {}, "name": "get_time" })" + C4 + END;
  const std::vector<int64_t> ids = byte_ids(reply);
  require(accepts(v, spec, ids, true) == ids.size(), "the grammar takes the reply");
  const auto calls = parsed_calls(ids, true);
  require(calls.size() == 2, "the parser reads both calls");
  require(calls[0].name == "get_weather" && calls[1].name == "get_time", "the calls' names");
  const auto args = dgpp::minijson::parse(calls[0].arguments);
  require(args.root.find("city") && args.root.find("city")->as_string() == "São Paulo" && args.root.find("days")->as_int() == 2,
          "the first call's arguments");
  require(calls[1].arguments == "{}", "the second call's arguments");
}

DGPP_TEST(json_call_grammar_json_answers_beside_tools) {
  const GrammarVocab v = vocab();
  using Mode = GrammarSpec::Mode;
  const auto accepted = [&](const GrammarSpec& spec, const std::string& text) {
    const std::vector<int64_t> ids = byte_ids(text);
    return accepts(v, spec, ids, true) == ids.size();
  };
  const std::string think = "Scoring." + T2;
  const std::string schema =
      R"({"type":"object","properties":{"score":{"type":"integer","minimum":0,"maximum":10}},"required":["score"],"additionalProperties":false})";
  GrammarSpec json;
  json.mode = Mode::kJson;
  json.json_schema = schema;
  require(accepted(json, think + R"({"score": 7})" + END), "json: reasoning then the answer");
  require(!accepted(json, think + R"({"score": 11})" + END), "json: a value outside the schema");
  require(!accepted(json, think + call("get_time", "{}") + END), "json: a call where none is possible");

  auto either = tools_spec(Mode::kJsonOrTools);
  either.json_schema = schema;
  const std::string paris = call("get_weather", R"({"city":"Paris"})");
  require(accepted(either, think + R"({"score": 3})" + END), "json or tools: the answer");
  require(accepted(either, think + paris + END), "json or tools: a call");
  require(accepted(either, think + paris + call("get_time", "{}") + END), "json or tools: two calls");
  require(!accepted(either, think + paris + R"({"score": 3})" + END), "json or tools: an answer after a call");
  require(!accepted(either, think + paris + "\n" + call("get_time", "{}") + END), "json or tools: whitespace between calls");
  require(!accepted(either, think + R"({"score": 3})" + paris + END), "json or tools: a call after the answer");
  require(!accepted(either, think + END), "json or tools: neither");
  require(!accepted(either, think + "It is sunny." + END), "json or tools: text that is neither");
}

DGPP_TEST(json_call_grammar_reads_merged_tokens_and_copies) {
  // A call written in merged pieces of every size: a piece that spans a
  // JSON boundary is admitted exactly when its bytes are.
  const std::string body = R"({"name":"get_weather","arguments":{"city":"Paris","days":3}})";
  const auto spec = tools_spec(GrammarSpec::Mode::kRequired);
  const int64_t first_piece = kFirstControl + static_cast<int64_t>(kControls.size());
  for (const size_t chunk : {size_t{1}, size_t{2}, size_t{7}, size_t{17}, size_t{31}, size_t{10000}}) {
    std::vector<std::string> pieces;
    for (size_t i = 0; i < body.size(); i += chunk) pieces.push_back(body.substr(i, chunk));
    const GrammarVocab v = vocab(pieces);
    std::vector<int64_t> ids = {kFirstControl + 2};
    for (size_t i = 0; i < pieces.size(); ++i) ids.push_back(first_piece + static_cast<int64_t>(i));
    ids.push_back(kFirstControl + 3);
    ids.push_back(kTurnEnd);
    GrammarState state(&v, spec, false);
    require(!state.allows(kTurnEnd) && !state.allows(kDocEnd), "a required call cannot be skipped");
    for (size_t i = 0; i < ids.size(); ++i) {
      require(state.allows(ids[i]), "a merged piece is refused in " + std::string(state.state_name()) + ", chunk " +
                                        std::to_string(chunk) + ", position " + std::to_string(i));
      const GrammarState before = state;
      state.advance(ids[i]);
      require(before.allows(ids[i]), "advancing a copy leaves the original where it was");
    }
    require(std::string(state.state_name()) == "done", "the turn ends after its call");
  }
  // A merged piece that runs past the body's end is refused, and so is one
  // that opens with whitespace.
  const GrammarVocab v = vocab({body + "x", " " + body});
  GrammarState state(&v, spec, false);
  state.advance(kFirstControl + 2);
  require(std::string(state.state_name()) == "j-call", "the opening token enters the call's body");
  require(!state.allows(first_piece), "a piece that runs past the call's body");
  require(!state.allows(first_piece + 1), "a piece that opens the body with whitespace");
}

DGPP_TEST(json_call_schema_keeps_each_tools_definitions_apart) {
  const auto spec = tools_spec(GrammarSpec::Mode::kAuto);
  std::vector<const GrammarTool*> tools;
  for (const GrammarTool& t : spec.tools) tools.push_back(&t);
  const std::string text = json_call_schema(tools, "arguments");
  const auto parsed = dgpp::minijson::parse(text);
  const auto* defs = parsed.root.find("$defs");
  require(defs && defs->is_object() && defs->members().size() == 2, "one hoisted definition set for each tool that has one");
  require(defs->members()[0].key != defs->members()[1].key, "the sets have names of their own");
  const auto* any = parsed.root.find("anyOf");
  require(any && any->is_array() && any->items().size() == 3, "one alternative for each tool");
  // One tool stands as its call object, with no anyOf around it.
  const std::string one_text = json_call_schema({&spec.tools[2]}, "args");
  const auto one = dgpp::minijson::parse(one_text);
  require(one.root.find("anyOf") == nullptr && one.root.find("properties") && one.root.find("properties")->find("args"),
          "one tool is its call object under the format's key");
  (void)compile_json_call_schema(tools, "arguments", "tools");
}

}  // namespace
