// Muse Glimmer's recipient-routed message format and ATEM tool invocations:
// constrained-decoding grammar across all modes, parameter types, straddling
// tokens, mask/allows oracle agreement, and ToolCallParser round-trip.
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "loaders/minijson.hpp"
#include "text/tokenizer.hpp"
#include "text/tool_grammar.hpp"
#include "text/tool_parser.hpp"

namespace {
using namespace dgpp::text;

const std::string kStart = "<|start|>";
const std::string kMsg = "<|message|>";
const std::string kEom = "<|eom|>";
const std::string kEot = "<|eot|>";
const std::vector<std::string> kMarkerTexts = {kStart, kMsg, kEom, kEot};

constexpr int64_t kIdStart = 256;
constexpr int64_t kIdMsg = 257;
constexpr int64_t kIdEom = 258;
constexpr int64_t kIdEot = 259;

void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

ChatMarkers glimmer_markers() {
  ChatMarkers m;
  m.glimmer_start = {kIdStart, kStart};
  m.glimmer_message = {kIdMsg, kMsg};
  m.glimmer_eom = {kIdEom, kEom};
  m.turn_end = {kIdEot, kEot};
  m.role_markers.push_back(m.glimmer_start);
  return m;
}

GrammarVocab make_vocab(const std::vector<std::string>& extra = {}) {
  std::vector<std::string> texts(260);
  for (int i = 0; i < 256; ++i) texts[static_cast<size_t>(i)] = std::string(1, static_cast<char>(i));
  for (const std::string& s : extra) texts.push_back(s);
  return GrammarVocab(std::move(texts), glimmer_markers(), {kIdEot},
                      static_cast<int>(260 + extra.size()), kIdEot);
}

int marker_at(const std::string& text, size_t at) {
  for (size_t k = 0; k < kMarkerTexts.size(); ++k)
    if (text.compare(at, kMarkerTexts[k].size(), kMarkerTexts[k]) == 0) return static_cast<int>(k);
  return -1;
}

std::vector<int64_t> byte_ids(const std::string& reply) {
  std::vector<int64_t> out;
  for (size_t at = 0; at < reply.size();) {
    const int k = marker_at(reply, at);
    if (k >= 0) {
      out.push_back(kIdStart + k);
      at += kMarkerTexts[static_cast<size_t>(k)].size();
    } else {
      out.push_back(static_cast<unsigned char>(reply[at++]));
    }
  }
  return out;
}

void verify_mask_oracle(const GrammarVocab& v, const GrammarState& state) {
  TokenMask mask;
  state.mask(&mask);
  for (int id = 0; id < v.vocab_size(); ++id) {
    const bool m = mask.allows(id);
    const bool a = state.allows(id);
    if (m != a) {
      throw std::runtime_error("mask/allows disagree in " + std::string(state.state_name()) +
                               " for id " + std::to_string(id) + " text=" + v.text(id) +
                               " (mask=" + std::to_string(m) + " allows=" + std::to_string(a) + ")");
    }
  }
}

size_t accepts(const GrammarVocab& v, const GrammarSpec& spec, const std::vector<int64_t>& ids,
               bool check_oracle = false) {
  GrammarState state(&v, spec, /*prompt_opens_thinking=*/false);
  for (size_t i = 0; i < ids.size(); ++i) {
    if (check_oracle) verify_mask_oracle(v, state);
    if (!state.allows(ids[i])) return i;
    state.advance(ids[i]);
  }
  return ids.size();
}

GrammarSpec tools_spec(GrammarSpec::Mode mode, bool parallel = true) {
  const auto weather = dgpp::minijson::parse(R"({
    "name": "get_weather",
    "parameters": {
      "type": "object",
      "$defs": {"coord": {"type": "object", "properties": {"lat": {"type": "number"}}, "required": ["lat"], "additionalProperties": false}},
      "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer", "minimum": 1, "maximum": 14},
        "units": {"type": "string", "enum": ["metric", "imperial"]},
        "where": {"$ref": "#/$defs/coord"},
        "code": {"type": "string", "pattern": "^[A-Z]{2}$"}
      },
      "required": ["city"],
      "additionalProperties": false
    }
  })");
  const auto clock = dgpp::minijson::parse(R"({
    "name": "get_time",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": false}
  })");
  const auto open_tool = dgpp::minijson::parse(R"({
    "name": "emit_kv",
    "parameters": {
      "type": "object",
      "properties": {"tag": {"type": "string"}},
      "required": ["tag"],
      "additionalProperties": true
    }
  })");
  GrammarSpec spec;
  spec.mode = mode;
  spec.parallel = parallel;
  spec.tools.push_back(grammar_tool_from_function(weather.root, nullptr, nullptr, false));
  spec.tools.push_back(grammar_tool_from_function(clock.root, nullptr, nullptr, false));
  spec.tools.push_back(grammar_tool_from_function(open_tool.root, nullptr, nullptr, false));
  return spec;
}

std::string atem_call(const std::string& name, const std::string& params, bool newlines = true) {
  const std::string nl = newlines ? "\n" : "";
  return "<atem:function_calls>" + nl + "<atem:invoke name=\"" + name + "\">" + nl + params +
         "</atem:invoke>" + nl + "</atem:function_calls>";
}

std::string param(const std::string& k, const std::string& v, bool newline = true) {
  return "<atem:parameter name=\"" + k + "\">" + v + "</atem:parameter>" + (newline ? "\n" : "");
}

std::string msg_first(const std::string& recipient, const std::string& body, const std::string& end) {
  return " to=" + recipient + kMsg + body + end;
}

std::string msg_next(const std::string& recipient, const std::string& body, const std::string& end) {
  return kStart + "assistant to=" + recipient + kMsg + body + end;
}

DGPP_TEST(glimmer_tools_grammar_enforces_each_mode) {
  const GrammarVocab v = make_vocab();
  using Mode = GrammarSpec::Mode;
  const auto ok = [&](const GrammarSpec& spec, const std::string& text, bool oracle = false) {
    const std::vector<int64_t> ids = byte_ids(text);
    return accepts(v, spec, ids, oracle) == ids.size();
  };

  const std::string paris_body =
      atem_call("get_weather", param("city", "Paris") + param("days", "3") + param("units", "metric"));
  const std::string clock_body = atem_call("get_time", "");

  const auto autos = tools_spec(Mode::kAuto);
  require(ok(autos, msg_first("self", "Thinking.", kEom) + msg_next("user", "Sunny.", kEot), true),
          "auto: reasoning then user answer");
  require(ok(autos, msg_first("self", "Plan.", kEom) + msg_next("commentary", "Checking.", kEom) +
                        msg_next("get_weather", paris_body, kEot), true),
          "auto: reasoning, commentary, then tool call");
  require(ok(autos, msg_first("tool", paris_body, kEom) + msg_next("get_time", clock_body, kEot)),
          "auto: to=tool and parallel second call");
  require(ok(autos, msg_first("get_weather",
                              atem_call("get_weather", param("city", "Oslo") +
                                                           param("where", R"({"lat":59.9})") +
                                                           param("code", R"("NO")")),
                              kEot),
             true),
          "auto: $ref object and regex-constrained string parameter");
  require(ok(autos, msg_first("get_weather", atem_call("get_weather", param("city", "Oslo", false), false), kEot)),
          "auto: compact ATEM without newlines");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Oslo") + param("where", R"({"lon":10.7})")),
                               kEot)),
          "auto: $ref object off schema");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Oslo") + param("code", R"("no")")),
                               kEot)),
          "auto: regex pattern mismatch");
  require(!ok(autos, msg_first("get_weather", atem_call("get_weather", param("days", "3")), kEot)),
          "auto: missing required key");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Paris") + param("days", "three")),
                               kEot)),
          "auto: integer parameter with non-integer text");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Paris") + param("days", "15")),
                               kEot)),
          "auto: integer parameter past maximum");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Paris") + param("units", "kelvin")),
                               kEot)),
          "auto: enum parameter out of set");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Paris") + param("extra", "1")),
                               kEot)),
          "auto: undeclared key on closed schema");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Paris") + param("city", "Lyon")),
                               kEot)),
          "auto: duplicate closed key");
  require(!ok(autos, msg_first("launch", atem_call("launch", ""), kEot)),
          "auto: undeclared tool recipient");
  require(!ok(autos, msg_first("get_time", paris_body, kEot)),
          "auto: invoke disagrees with named recipient");
  require(!ok(autos, msg_first("get_weather",
                               atem_call("get_weather", param("city", "Paris") + param("days", " 3")),
                               kEot)),
          "auto: leading whitespace in JSON parameter");

  // Open key set: arbitrary undeclared keys allowed, duplicates forbidden, required key still enforced.
  require(ok(autos, msg_first("emit_kv",
                              atem_call("emit_kv", param("tag", "v1") + param("custom_k", "hello")),
                              kEot),
             true),
          "auto: open keys allow undeclared key");
  require(!ok(autos, msg_first("emit_kv", atem_call("emit_kv", param("custom_k", "hello")), kEot)),
          "auto: open keys still enforce required key");
  require(!ok(autos, msg_first("emit_kv",
                               atem_call("emit_kv", param("tag", "v1") + param("k", "1") + param("k", "2")),
                               kEot)),
          "auto: open keys reject duplicate key");

  // auto, parallel=false: at most one tool call.
  const auto single = tools_spec(Mode::kAuto, false);
  require(ok(single, msg_first("get_weather", paris_body, kEot)), "auto single: one call");
  require(!ok(single, msg_first("get_weather", paris_body, kEom) + msg_next("get_time", clock_body, kEot)),
          "auto single: second call rejected");

  // tool_choice: none
  const auto none = tools_spec(Mode::kForbidCalls);
  require(ok(none, msg_first("self", "No tools.", kEom) + msg_next("user", "Hi.", kEot)),
          "none: reasoning and user answer");
  require(!ok(none, msg_first("get_weather", paris_body, kEot)), "none: named tool recipient rejected");
  require(!ok(none, msg_first("tool", paris_body, kEot)), "none: generic tool recipient rejected");

  // tool_choice: required
  const auto required = tools_spec(Mode::kRequired);
  require(!ok(required, msg_first("self", "Thinking.", kEot)), "required: cannot end after thinking");
  require(!ok(required, msg_first("user", "No call.", kEot)), "required: user message forbidden");
  require(!ok(required, msg_first("commentary", "Wait.", kEom) + msg_next("get_weather", paris_body, kEot)),
          "required: commentary forbidden");
  require(ok(required, msg_first("self", "Need weather.", kEom) + msg_next("get_weather", paris_body, kEot), true),
          "required: one thinking block then call");
  require(!ok(required, msg_first("self", "One.", kEom) + msg_next("self", "Two.", kEom) +
                            msg_next("get_weather", paris_body, kEot)),
          "required: second thinking block before call forbidden");
  require(ok(required, msg_first("get_weather", paris_body, kEom) + msg_next("get_time", clock_body, kEot)),
          "required: parallel calls");
  require(!ok(required, msg_first("get_weather", paris_body, kEom) + msg_next("user", "Done.", kEot)),
          "required: user text after call forbidden");
  require(!ok(tools_spec(Mode::kRequired, false),
              msg_first("get_weather", paris_body, kEom) + msg_next("get_time", clock_body, kEot)),
          "required single: second call forbidden");

  // tool_choice: named
  auto named = tools_spec(Mode::kNamed);
  named.named = "get_time";
  require(ok(named, msg_first("self", "Checking time.", kEom) + msg_next("get_time", clock_body, kEot), true),
          "named: reasoning then named call");
  require(ok(named, msg_first("tool", clock_body, kEot)), "named: to=tool with named invoke");
  require(!ok(named, msg_first("tool", paris_body, kEot)), "named: to=tool with another invoke rejected");
  require(!ok(named, msg_first("get_weather", paris_body, kEot)), "named: another tool rejected");
  require(!ok(named, msg_first("get_time", clock_body, kEom) + msg_next("get_time", clock_body, kEot)),
          "named: second call rejected");
  require(!ok(named, msg_first("user", "Now.", kEot)), "named: user text rejected");
}

DGPP_TEST(glimmer_tools_grammar_json_answers_and_json_or_tools) {
  const GrammarVocab v = make_vocab();
  using Mode = GrammarSpec::Mode;
  const auto ok = [&](const GrammarSpec& spec, const std::string& text, bool oracle = false) {
    const std::vector<int64_t> ids = byte_ids(text);
    return accepts(v, spec, ids, oracle) == ids.size();
  };

  GrammarSpec json;
  json.mode = Mode::kJson;
  json.json_schema =
      R"({"type":"object","properties":{"score":{"type":"integer","minimum":0,"maximum":10}},"required":["score"],"additionalProperties":false})";
  require(ok(json, msg_first("self", "Scoring.", kEom) + msg_next("user", R"({"score": 7})", kEot), true),
          "json: reasoning then JSON user message");
  require(ok(json, msg_first("user", R"({"score":0})", kEot), true), "json: direct user JSON");
  require(!ok(json, msg_first("user", R"( {"score":0})", kEot)), "json: leading whitespace forbidden");
  require(!ok(json, msg_first("commentary", "Here:", kEom) + msg_next("user", R"({"score":0})", kEot)),
          "json: commentary forbidden so content stays valid JSON");
  require(!ok(json, msg_first("self", "One.", kEom) + msg_next("self", "Two.", kEom) +
                        msg_next("user", R"({"score":0})", kEot)),
          "json: second reasoning block forbidden");
  require(!ok(json, msg_first("user", R"({"score":11})", kEot)), "json: integer past schema maximum");
  require(!ok(json, msg_first("user", "seven", kEot)), "json: non-JSON text");
  require(!ok(json, msg_first("self", "Nothing.", kEot)), "json: cannot end without answer");
  require(!ok(json, msg_first("user", R"({"score":7})", kEom) + msg_next("user", "extra", kEot)),
          "json: cannot continue after JSON answer");

  GrammarSpec object;
  object.mode = Mode::kJson;
  require(ok(object, msg_first("user", R"({"any": [1, "two", null]})", kEot)), "json_object: any object");
  require(!ok(object, msg_first("user", "[1]", kEot)), "json_object: array rejected");

  auto either = tools_spec(Mode::kJsonOrTools);
  either.json_schema = json.json_schema;
  const std::string paris_body = atem_call("get_weather", param("city", "Paris"));
  require(ok(either, msg_first("self", "Answer directly.", kEom) + msg_next("user", R"({"score":3})", kEot), true),
          "json_or_tools: chooses JSON answer");
  require(ok(either, msg_first("self", "Call tool.", kEom) + msg_next("get_weather", paris_body, kEot), true),
          "json_or_tools: chooses tool call");
  require(!ok(either, msg_first("get_weather", paris_body, kEom) + msg_next("user", R"({"score":3})", kEot)),
          "json_or_tools: cannot emit JSON answer after a call");
  require(!ok(either, msg_first("self", "Neither.", kEot)), "json_or_tools: cannot end with neither");
}

DGPP_TEST(glimmer_tools_grammar_straddling_tokens_copies_and_parser_roundtrip) {
  // Include realistic BPE straddling tokens like ">\n", "}</", "\"</", and full
  // cross-tag chunks, and verify both mask/allows oracle agreement and
  // ToolCallParser round-trip.
  const std::vector<std::string> extras = {
      " to=",
      "assistant to=",
      ">\n",
      "\">\n",
      "}</",
      "\"</",
      "3</",
      "Seattle</atem:parameter>\n",
      "Seattle</atem:parameter>bad",
      "Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
      "</atem:invoke>\n</atem:function_calls>",
      "</atem:invoke>\n</atem:function_calls>junk",
  };
  const GrammarVocab v = make_vocab(extras);
  const auto spec = tools_spec(GrammarSpec::Mode::kRequired);

  // Build token sequence using straddling tokens:
  //   " to=" + "get_weather" + <|message|>
  //   "<atem:function_calls" + ">\n" + "<atem:invoke name=\"get_weather" + "\">\n"
  //   "<atem:parameter name=\"city\">" + "Seattle</atem:parameter>\n"
  //   "<atem:parameter name=\"days\">" + "3</" + "atem:parameter" + ">\n"
  //   "<atem:parameter name=\"where\">{\"lat\":47.6" + "}</" + "atem:parameter" + ">\n"
  //   "</atem:invoke>\n</atem:function_calls>" + <|eot|>
  const auto extra_id = [&](const std::string& tok) -> int64_t {
    for (size_t i = 0; i < extras.size(); ++i)
      if (extras[i] == tok) return 260 + static_cast<int64_t>(i);
    throw std::runtime_error("missing extra token: " + tok);
  };
  std::vector<int64_t> ids;
  const auto push_bytes = [&](const std::string& s) {
    for (unsigned char c : s) ids.push_back(c);
  };
  ids.push_back(extra_id(" to="));
  push_bytes("get_weather");
  ids.push_back(kIdMsg);
  push_bytes("<atem:function_calls");
  ids.push_back(extra_id(">\n"));
  push_bytes("<atem:invoke name=\"get_weather");
  ids.push_back(extra_id("\">\n"));
  push_bytes("<atem:parameter name=\"city\">");
  ids.push_back(extra_id("Seattle</atem:parameter>\n"));
  push_bytes("<atem:parameter name=\"days\">");
  ids.push_back(extra_id("3</"));
  push_bytes("atem:parameter");
  ids.push_back(extra_id(">\n"));
  push_bytes("<atem:parameter name=\"where\">{\"lat\":47.6");
  ids.push_back(extra_id("}</"));
  push_bytes("atem:parameter");
  ids.push_back(extra_id(">\n"));
  ids.push_back(extra_id("</atem:invoke>\n</atem:function_calls>"));
  ids.push_back(kIdEot);

  GrammarState state(&v, spec, false);
  for (size_t i = 0; i < ids.size(); ++i) {
    verify_mask_oracle(v, state);
    require(state.allows(ids[i]), "straddling token refused at " + std::to_string(i) + " in " + state.state_name());
    const GrammarState before = state;
    state.advance(ids[i]);
    require(before.allows(ids[i]), "speculative copy must stay independent");
  }
  require(std::string(state.state_name()) == "done", "straddling call reaches done");

  // Verify trailing-garbage tokens are refused by mask and allows.
  {
    GrammarState s(&v, spec, false);
    for (int64_t id : {extra_id(" to=")}) s.advance(id);
    for (unsigned char c : std::string("get_weather")) s.advance(c);
    s.advance(kIdMsg);
    for (unsigned char c : std::string("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">"))
      s.advance(c);
    verify_mask_oracle(v, s);
    require(!s.allows(extra_id("Seattle</atem:parameter>bad")),
            "free value token with invalid bytes past </atem:parameter> is refused");
    require(s.allows(extra_id("Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")),
            "multi-field straddling token is accepted");
    s.advance(extra_id("Seattle</atem:parameter>\n"));
    verify_mask_oracle(v, s);
    require(!s.allows(extra_id("</atem:invoke>\n</atem:function_calls>junk")),
            "call-close token with trailing bytes is refused");
  }

  // Round-trip through ToolCallParser to verify parser agrees 100%.
  const auto tools_json = dgpp::minijson::parse(R"([
    {"type":"function","function":{
      "name":"get_weather",
      "parameters":{"type":"object","properties":{
        "city":{"type":"string"},
        "days":{"type":"integer"},
        "where":{"type":"object","properties":{"lat":{"type":"number"}}}
      }}
    }}
  ])");
  ToolCallParser parser(
      glimmer_markers(),
      [&](const std::vector<int64_t>& seq) {
        std::string out;
        for (int64_t id : seq) {
          if (id >= kIdStart && id <= kIdEot) out += kMarkerTexts[static_cast<size_t>(id - kIdStart)];
          else out += v.text(id);
        }
        return out;
      },
      ToolSchemas(tools_json.root), {});
  std::vector<ToolCallParser::Event> events;
  for (int64_t id : ids) parser.feed(id, &events);
  parser.finish(&events);
  require(parser.calls() == 1, "parser extracted the constrained Glimmer call");
  bool saw_call = false;
  for (const auto& ev : events) {
    if (ev.kind == ToolCallParser::Event::Kind::kToolCall) {
      saw_call = true;
      require(ev.call.name == "get_weather", "parsed tool name");
      require(ev.call.arguments == R"({"city": "Seattle", "days": 3, "where": {"lat": 47.6}})",
              "parsed typed arguments: " + ev.call.arguments);
    }
  }
  require(saw_call, "saw kToolCall event");
}

DGPP_TEST(glimmer_tools_grammar_reserved_tool_name_uses_to_tool) {
  const auto user_fn = dgpp::minijson::parse(R"({
    "name": "user",
    "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
  })");
  GrammarSpec spec;
  spec.mode = GrammarSpec::Mode::kNamed;
  spec.named = "user";
  spec.tools.push_back(grammar_tool_from_function(user_fn.root, nullptr, nullptr, false));
  const GrammarVocab v = make_vocab();
  const std::string body = atem_call("user", param("id", "42"));
  const auto ok = [&](const std::string& text) {
    const auto ids = byte_ids(text);
    return accepts(v, spec, ids, true) == ids.size();
  };
  require(ok(msg_first("tool", body, kEot)), "reserved-name tool invokes via to=tool");
  require(!ok(msg_first("user", body, kEot)), "to=user is never treated as a tool call");
}

DGPP_TEST(glimmer_tools_grammar_real_tokenizer) {
  namespace fs = std::filesystem;
  std::vector<fs::path> hubs;
  if (const char* h = std::getenv("HF_HUB_CACHE"); h && *h) hubs.emplace_back(h);
  if (const char* h = std::getenv("HF_HOME"); h && *h) hubs.emplace_back(fs::path(h) / "hub");
  hubs.emplace_back("/mnt/models/huggingface/hub");
  if (const char* home = std::getenv("HOME"); home && *home)
    hubs.emplace_back(fs::path(home) / ".cache/huggingface/hub");
  fs::path tok_path;
  for (const fs::path& hub : hubs) {
    const fs::path snaps = hub / "models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots";
    if (!fs::is_directory(snaps)) continue;
    for (const auto& entry : fs::directory_iterator(snaps)) {
      if (fs::exists(entry.path() / "tokenizer.json")) {
        tok_path = entry.path() / "tokenizer.json";
        break;
      }
    }
    if (!tok_path.empty()) break;
  }
  if (tok_path.empty()) dgpp::test::skip("meta-models/Muse-Glimmer-1.5-30B-NVFP4 not in HF cache");

  const Tokenizer tok = Tokenizer::load(tok_path.string());
  const GrammarVocab v = GrammarVocab::from_tokenizer(tok, {200001, 200008}, 202048);
  require(v.markers().tool_format() == ToolFormat::kGlimmer, "real Glimmer tokenizer detected");
  require(v.usable(), "real Glimmer GrammarVocab is usable");
  v.prepare_json();

  const auto encode_reply = [&](const std::string& s) { return tok.encode(s); };
  const auto walk_with_mask = [&](const GrammarSpec& spec, const std::vector<int64_t>& ids) {
    GrammarState state(&v, spec, false);
    TokenMask mask;
    for (size_t i = 0; i < ids.size(); ++i) {
      state.mask(&mask);
      if (!mask.allows(ids[i]) || !state.allows(ids[i])) return i;
      state.advance(ids[i]);
    }
    return ids.size();
  };

  // Real BPE tokenization of a thinking + ATEM call turn (with ">\n", "}</", etc.).
  const std::string call_turn =
      " to=self<|message|>Need weather for Seattle.<|eom|>"
      "<|start|>assistant to=get_weather<|message|>"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"get_weather\">\n"
      "<atem:parameter name=\"city\">Seattle</atem:parameter>\n"
      "<atem:parameter name=\"days\">3</atem:parameter>\n"
      "<atem:parameter name=\"where\">{\"lat\":47.6}</atem:parameter>\n"
      "<atem:parameter name=\"units\">metric</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls><|eot|>";
  const auto req = tools_spec(GrammarSpec::Mode::kRequired);
  const auto call_ids = encode_reply(call_turn);
  require(walk_with_mask(req, call_ids) == call_ids.size(),
          "real Glimmer BPE call turn accepted by mask and allows");

  // Named tool rejects another tool on real BPE tokens.
  auto named = tools_spec(GrammarSpec::Mode::kNamed);
  named.named = "get_time";
  require(walk_with_mask(named, call_ids) < call_ids.size(),
          "real Glimmer BPE named mode refuses another tool");

  // Real BPE tokenization of a schema-constrained JSON answer.
  GrammarSpec json;
  json.mode = GrammarSpec::Mode::kJson;
  json.json_schema =
      R"({"type":"object","properties":{"answer":{"type":"string"},"score":{"type":"integer","minimum":0,"maximum":10}},"required":["answer","score"],"additionalProperties":false})";
  const std::string json_turn =
      " to=self<|message|>Computing score.<|eom|>"
      "<|start|>assistant to=user<|message|>"
      "{\"answer\":\"ok\",\"score\":9}<|eot|>";
  const auto json_ids = encode_reply(json_turn);
  require(walk_with_mask(json, json_ids) == json_ids.size(),
          "real Glimmer BPE json_schema turn accepted");
  const auto bad_json_ids = encode_reply(
      " to=user<|message|>{\"answer\":\"ok\",\"score\":11}<|eot|>");
  require(walk_with_mask(json, bad_json_ids) < bad_json_ids.size(),
          "real Glimmer BPE json_schema rejects out-of-range integer");
}

}  // namespace
