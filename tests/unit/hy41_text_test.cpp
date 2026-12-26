#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/test.hpp"
#include "text/chat_template.hpp"
#include "text/tool_grammar.hpp"
#include "text/tool_parser.hpp"

namespace {
using namespace dgpp::text;
using Parser = ToolCallParser;
using Mode = GrammarSpec::Mode;
using Ids = std::vector<int64_t>;

void expect(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

// Byte ids for plain text, one token per control. The group, call and
// argument controls are ordinary added tokens, visible on raw fallback.
enum : int64_t {
  kOpen = 256,
  kClose,
  kCall,
  kEndCall,
  kKey,
  kEndKey,
  kValue,
  kEndValue,
  kThinkEnd,
  kEos
};

GrammarVocab vocabulary() {
  std::vector<std::string> texts(kEos + 1);
  for (int i = 0; i < 256; ++i) texts[i] = std::string(1, static_cast<char>(i));
  ChatMarkers m;
  const auto token = [&](int id, const char* literal) {
    texts[id] = literal;
    return ChatMarker{id, literal};
  };
  m.tool_group_open = token(kOpen, "<tool_calls:opensource>");
  m.tool_group_close = token(kClose, "</tool_calls:opensource>");
  m.tool_call_open = token(kCall, "<tool_call:opensource>");
  m.tool_call_close = token(kEndCall, "</tool_call:opensource>");
  m.arg_key_open = token(kKey, "<arg_key:opensource>");
  m.arg_key_close = token(kEndKey, "</arg_key:opensource>");
  m.arg_value_open = token(kValue, "<arg_value:opensource>");
  m.arg_value_close = token(kEndValue, "</arg_value:opensource>");
  m.think_close = token(kThinkEnd, "</think:opensource>");
  return GrammarVocab(std::move(texts), std::move(m), {kEos}, kEos + 1);
}

DGPP_TEST(hy41_template_literal_format_is_bounded) {
  const auto render = [](const std::string& src) {
    return ChatTemplate::compile(src).render(
        Value::map_value({{"x", Value::string_value(":opensource")}}));
  };
  expect(render("{{ '<think{}>'.format(x) }}") == "<think:opensource>", "literal substitution");
  for (const char* expression :
       {"'{}{a}'.format(x)", "'{:99}'.format(x)", "'{0.value}'.format(x)", "'{}{}'.format(x)",
        "'{}'.format(4)", "'{}'.format(x, y=x)", "x.format(x)"}) {
    try {
      (void)render("{{ " + std::string(expression) + " }}");
      throw std::logic_error("bad format accepted");
    } catch (const std::runtime_error& e) {
      expect(std::string(e.what()).find("format") != std::string::npos,
             "missing format diagnostic");
    }
  }
}

DGPP_TEST(hy41_tool_group_commits_atomically) {
  const auto v = vocabulary();
  const auto decode = [&](const Ids& ids) {
    std::string result;
    for (auto id : ids) result += v.text(id);
    return result;
  };
  using Event = Parser::Event;
  Parser::Options opts;
  opts.track_tokens = true;
  opts.start_in_reasoning = false;
  const Ids group{kOpen, kCall,   'f',    kEndCall, kCall,     'g',     kKey,
                  'x',   kEndKey, kValue, '2',      kEndValue, kEndCall};
  Parser valid(v.markers(), decode, {}, opts);
  std::vector<Event> output;
  for (auto id : group) valid.feed(id, &output);
  expect(output.empty() && valid.calls() == 0, "partial group emitted calls");
  valid.feed(kClose, &output);
  expect(
      output.size() == 2 && output[0].call.name == "f" && output[1].call.arguments == R"({"x": 2})",
      "parallel call parse");
  for (const Ids& ids : {group, Ids{kOpen, kClose}, Ids{kOpen, kCall, 'f', kEndCall, 'X', kClose},
                         Ids{kCall, 'f', kEndCall}, Ids{kOpen, kCall, kEndCall, kClose},
                         Ids{kOpen, kCall, 'f', kCall, 'g', kEndCall, kClose}}) {
    Parser parser(v.markers(), decode, {}, opts);
    output.clear();
    for (auto id : ids) parser.feed(id, &output);
    parser.finish(&output);
    std::string text;
    size_t next = 0;
    for (const auto& ev : output) {
      expect(ev.kind == Event::Kind::kContent, "malformed group produced a call");
      text += ev.text;
      for (auto span : ev.tokens) expect(span.token == next++, "lost token provenance");
    }
    expect(text == decode(ids) && next == ids.size() && parser.calls() == 0, "lossy tool fallback");
  }
}

DGPP_TEST(hy41_grouped_call_grammar_masks) {
  const auto v = vocabulary();
  const auto step = [&](GrammarState& state, const Ids& tokens) {
    for (auto id : tokens) {
      TokenMask mask;
      state.mask(&mask);
      expect(mask.allows(id) && state.allows(id), "grammar rejected a valid continuation");
      state.advance(id);
    }
  };
  GrammarSpec spec;
  GrammarTool tool;
  tool.name = "f";
  spec.tools.push_back(tool);
  spec.named = "f";
  for (auto mode : {Mode::kAuto, Mode::kRequired, Mode::kNamed, Mode::kJsonOrTools}) {
    spec.mode = mode;
    for (bool parallel : {true, false}) {
      spec.parallel = parallel;
      GrammarState g(&v, spec, true);
      step(g, {'a', kThinkEnd});
      expect(!g.allows(kCall), "unwrapped call allowed");
      if (mode == Mode::kJsonOrTools) {
        auto json = g;
        step(json, {'{', '}', kEos});
      }
      if (mode == Mode::kRequired || mode == Mode::kNamed)
        expect(!g.allows('x') && !g.allows(kEos), "required call bypass");
      step(g, {kOpen});
      expect(!g.allows(kClose), "empty group allowed");
      step(g, {kCall, 'f', kKey, 'x', kEndKey, kValue, 'v'});
      expect(!g.allows(kEos) && !g.allows(kClose), "early EOS or closing group in value");
      step(g, {kEndValue, kEndCall});
      expect(!g.allows(kEos) && g.allows(kCall) == (parallel && mode != Mode::kNamed),
             "call count");
      if (g.allows(kCall)) step(g, {kCall, 'f', kEndCall});
      step(g, {kClose});
      expect(!g.allows(kOpen) && !g.allows('x'), "trailing text or repeat group");
      step(g, {kEos});
    }
  }
  spec.mode = Mode::kForbidCalls;
  GrammarState forbid(&v, spec, false);
  expect(forbid.allows('x') && !forbid.allows(kOpen) && !forbid.allows(kCall), "forbid calls");
}
}  // namespace
