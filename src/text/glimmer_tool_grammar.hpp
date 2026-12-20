#pragma once
// The constrained-decoding grammar of Muse Glimmer's recipient-routed reply
// format and ATEM tool invocations.
//
// The template's generation prompt already wrote "<|start|>assistant", so the
// first message begins immediately with its recipient header and every
// following message opens with "<|start|>assistant":
//
//   to=self<|message|> reasoning <|eom|>
//   <|start|>assistant to=commentary<|message|> update <|eom|>
//   <|start|>assistant to=NAME|tool<|message|><atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="KEY">VALUE</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls><|eom| or <|eot|>
//   <|start|>assistant to=user<|message|> answer <|eot|>
//
// Parameters follow the same typing contract as ToolCallParser::glimmer_call():
// plain strings are raw text up to "</atem:parameter>", enum/const strings
// match one exact value, and JSON-typed or pattern/format/grammar-constrained
// parameters run under JsonMachine. Closed key sets emit each declared key at
// most once; open key sets forbid duplicate keys; required keys gate closing.
//
// What a mode constrains:
//   kForbidCalls   no tool-call recipient
//   kAuto          calls at will (one when `parallel` is false), each well
//                  formed; self, commentary and user messages stay free
//   kRequired      the turn is its calls (at most one self block first, no
//                  commentary or user message, cannot end before a call)
//   kNamed         at most one self block, then one call to the named tool
//                  and the turn's end
//   kJson          at most one self block, then one user message holding a
//                  JSON value under the response schema, then the end
//   kJsonOrTools   at most one self block, then either that JSON user message
//                  or a turn of tool calls
//
// The mask is a pure function of the spec, the ids committed so far and the
// vocabulary's token texts, so every rank computes the same one.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "text/json_grammar.hpp"

namespace dgpp::text {

class GrammarVocab;
struct GrammarArg;
struct GrammarSpec;
struct GrammarTool;
struct TokenMask;

class GlimmerToolGrammar {
 public:
  // Throws std::invalid_argument for a spec this format cannot serve (a
  // required call without tools, a named function that is not a tool, an
  // invalid name or uncompilable schema). `vocab` may be null to validate.
  GlimmerToolGrammar(const GrammarVocab* vocab, const GrammarSpec& spec);

  // The mask for the next position. out->allowed == 0: unconstrained.
  void mask(TokenMask* out) const;
  bool allows(int64_t id) const;
  // The id was committed (allows(id) held).
  void advance(int64_t id);

  int calls() const { return calls_; }
  bool done() const { return stage_ == Stage::kDone; }
  const char* state_name() const;

 private:
  struct Data;
  enum class Stage {
    kNextStart,   // after <|eom|>: must emit <|start|>
    kHeader,      // " to=RECIPIENT" (first message) or "assistant to=RECIPIENT"
    kThinking,    // to=self body
    kCommentary,  // to=commentary body
    kUser,        // to=user free-text body
    kAnswer,      // to=user JSON answer (response_format)
    kCall,        // to=tool or to=NAME ATEM body
    kCallEnd,     // after </atem:function_calls>: <|eom|> or EOS
    kDone,        // EOS emitted
  };
  enum class CallStage {
    kCallsOpen,     // "<atem:function_calls>"
    kInvoke,        // optional '\n', then "<atem:invoke name=\"NAME\">"
    kParamOrClose,  // optional '\n', then "<atem:parameter name=\"..." or "</atem:invoke>"
    kFreeKey,       // open key set: attribute name up to '"'
    kFreeKeyGt,     // '>' closing an open key attribute
    kValueFree,     // raw parameter value up to "</atem:parameter>"
    kValueText,     // enum/const parameter value + "</atem:parameter>"
    kValueJson,     // JSON-typed parameter value + "</atem:parameter>"
    kCallsClose,    // optional '\n', then "</atem:function_calls>"
  };

  bool calls_allowed() const;
  bool user_allowed() const;
  bool commentary_allowed() const;
  bool thinking_allowed() const;
  bool end_allowed() const;
  bool another_message_possible() const;
  bool leading_whitespace(int64_t id) const;

  std::string_view header_prefix() const;
  std::vector<std::string> header_targets() const;
  const GrammarTool* current_tool() const;
  const GrammarArg* current_arg() const;
  bool key_used(std::string_view key) const;
  bool call_closable() const;
  std::vector<std::string> invoke_targets() const;
  std::vector<std::string> param_targets() const;
  std::vector<std::string> text_value_targets() const;

  void enter_param_or_close(bool allow_nl);
  void enter_value(const std::string& key);
  bool feed_call_bytes(std::string_view bytes);
  bool feed_json(int64_t id);

  std::shared_ptr<const Data> data_;
  Stage stage_ = Stage::kHeader;
  bool first_message_ = true;
  std::string header_;
  int header_tool_ = -1;  // >= 0 when header named a specific tool, -1 for "tool"
  int calls_ = 0;
  int thinking_blocks_ = 0;
  bool answered_ = false;
  bool json_started_ = false;
  JsonMachine json_;  // kAnswer

  // ATEM call state (active when stage_ == Stage::kCall).
  CallStage call_stage_ = CallStage::kCallsOpen;
  bool allow_nl_ = false;
  int tool_ = -1;
  int arg_ = -1;
  std::vector<std::string> used_keys_;
  std::string buf_;
  std::string key_buf_;
  std::string term_;
  bool value_json_started_ = false;
  JsonMachine value_json_;
};

}  // namespace dgpp::text
