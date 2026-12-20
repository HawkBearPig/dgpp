#pragma once
// The DeepSeek-V4.1 prompt renderer (docs/deepseek_v41_flash_plan.md G6):
// `encoding/encoding.py` (`encode_messages`) is the reference,
// including on Flash-1214, which also ships a Jinja example. The prompt format
// (encoding/README.md):
//   <｜begin▁of▁sentence｜>[<｜System｜>[effort prefix]{system}]
//   <｜User｜>{user}<｜Assistant｜><think>{reasoning}</think>{content}[\n\n<｜DSML｜ calls>...]<｜end▁of▁sentence｜>
//   ... the generation header after the last user (or mid-conversation
//   system) message: <｜Assistant｜> then <think> (thinking mode) or
//   </think> (chat mode).
// Tool results are <tool_result>...</tool_result> blocks inside the user
// turn (a `tool` message merges into the preceding user turn or opens
// one; consecutive user messages merge likewise), ordered by the previous
// assistant turn's call ids; tools are the "## Tools" block appended to
// the system message (the service's `tools` global attaches to the first
// system message, or to an empty one inserted at the front); earlier
// turns' reasoning is dropped in thinking mode unless the conversation
// carries tools (`clear_thinking`, default true); `enable_thinking` false
// is the reference's chat mode; `reasoning_effort` renders the numeric
// budget at the conversation's start in thinking mode (low 50, high 75
// as the reference maps them; minimal 25 and medium 62 interpolate; an
// integer in [1, 100] passes through; absent: the reference's default,
// high).
//
// Validation: tests/host/dsv41_prompt_test.cpp renders
// tests/data/dsv41_prompt_goldens.jsonl (tools/gen_dsv41_prompt_goldens.py:
// the snapshot's own encoder over the same globals) byte-exact, and the
// tokenizer ids of every render.
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "loaders/minijson.hpp"

namespace dgpp::text {

class Tokenizer;

class Dsv41Prompt {
 public:
  enum class Encoding { kLegacy, kLiteral };
  static Encoding encoding_for_checkpoint(const std::string& checkpoint, std::string_view model_id);

  // The service's globals: "messages" (the normalized OpenAI array; roles
  // system / user / assistant / tool), optional "tools" (the OpenAI
  // array), "reasoning_effort" (a string or an integer), "clear_thinking"
  // and "enable_thinking" (bools). Throws std::runtime_error naming the
  // offending field on anything the reference refuses (an unknown role,
  // image content, a namespace conflict).
  static std::string render(const minijson::Value& globals, Encoding encoding = Encoding::kLegacy);
  // Flash-1214's tokenize_prompt preserves control-token boundaries that
  // are lost in render()'s display string. Earlier releases tokenize the
  // entire rendered string, including added-token spellings in messages.
  // Called in rendered order, with the absolute position of the marker.
  // Returns the complete span length, including start, newlines and end.
  using ImageHandler = std::function<int(const minijson::Value&, const std::string&, int64_t)>;
  static std::vector<int64_t> encode(const Tokenizer& tok, const minijson::Value& globals, Encoding encoding,
                                     const ImageHandler& image = {});
  // One OpenAI tool entry's name as the schema lists it and the model
  // writes it in a DSML invoke: "namespace::name" when a namespace is
  // present (the entry's or the function's; a "ns::name" in the name
  // itself must agree), else the bare name. Throws std::invalid_argument
  // on a malformed entry (the renderer's own refusals).
  static std::string qualified_tool_name(const minijson::Value& tool);
  // The knobs this renderer reads (the service's chat_template_kwargs gate).
  static bool reads(std::string_view name);
  // The renderer's revision (the prefix cache's key stands on it, as on a
  // Jinja template's source hash): bumped whenever the render changes.
  static uint64_t source_hash(Encoding encoding = Encoding::kLegacy);

  static constexpr const char* kImage = "<｜deepseek_image｜>";
  static constexpr const char* kBos = "<｜begin▁of▁sentence｜>";
  static constexpr const char* kEos = "<｜end▁of▁sentence｜>";
  static constexpr const char* kUser = "<｜User｜>";
  static constexpr const char* kAssistant = "<｜Assistant｜>";
  static constexpr const char* kSystem = "<｜System｜>";
  static constexpr const char* kThinkOpen = "<think>";
  static constexpr const char* kThinkClose = "</think>";
  static constexpr const char* kDsml = "｜DSML｜";
};

}  // namespace dgpp::text
