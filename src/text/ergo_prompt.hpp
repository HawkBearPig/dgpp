#pragma once
// Amazon Ergo's chat format, as the checkpoint's chat_template.jinja writes
// it. A turn is `Label<ctrl0>...<ctrl100>` and turns are joined by a newline:
//   System<ctrl0>{text}{tool definitions}<ctrl100>
//   User<ctrl0>{text}<ctrl100>
//   Assistant<ctrl0><ctrl1>{reasoning}<ctrl2>{answer}<ctrl3>{call}<ctrl4>...<ctrl100>
//   CodeExecutor<ctrl0>{tool result}<ctrl100>
// The generation prompt is "\nAssistant<ctrl0><ctrl1>", with "<ctrl2>" behind
// it when the request switches thinking off, so the model's own output is
// the tail of an assistant turn.
//
// The prompt is built as control tokens and the text between them, and is
// encoded piece by piece: a control token by its id, a stretch of text
// through Tokenizer::encode_content, which never yields a special token.
// That is the vendor's own serving rule (the tokenizer config's
// sanitize_control_tokens, SentencePiece underneath): a message that spells
// "<ctrl2>" holds those characters and not the token. For a prompt whose
// text spells no special token the ids equal the tokenizer's encode of the
// rendered string.
//
// The renderer is this file's port of one template. template_hash() is that
// template's FNV-1a-64, and a checkpoint with another template is refused
// at load (serve/frontend.hpp).
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "loaders/minijson.hpp"
#include "text/tool_parser.hpp"

namespace dgpp::text {

class Tokenizer;

class ErgoPrompt {
 public:
  enum class Control { kOpen, kClose, kThinkOpen, kThinkClose, kCallOpen, kCallClose };
  static constexpr int kControls = 6;
  static const char* spelling(Control c);

  // One piece of a prompt: a control token, or the text up to the next one.
  struct Piece {
    bool control = false;
    Control which = Control::kOpen;
    std::string text;
  };
  // The service's globals: "messages" (the OpenAI array: roles system,
  // developer, user, assistant, tool, function), optional "tools" and
  // "enable_thinking". The generation prompt is appended. Throws
  // std::runtime_error with the template's own message on what it refuses
  // (an unknown role, content that is not text, tool parameters that are not
  // an object).
  static std::vector<Piece> pieces(const minijson::Value& globals);
  // The pieces as one string, every control token spelled: what the
  // template renders.
  static std::string render(const minijson::Value& globals);

  // The control tokens' ids. Throws when the tokenizer lacks one or holds it
  // as ordinary text, which a message could then write.
  struct Controls {
    int64_t id[kControls];
    int64_t of(Control c) const { return id[static_cast<int>(c)]; }
  };
  static Controls controls(const Tokenizer& tok);
  static std::vector<int64_t> encode(const Tokenizer& tok, const Controls& controls, const minijson::Value& globals);

  // The format's markers for the reply's parser and the call grammar: the
  // reasoning block's two control tokens, the call block's two with a JSON
  // body, <ctrl100> as the turn's end and the turns' boundary (where the
  // prefix cache cuts a prompt), and the bare newline tokens.
  static ChatMarkers markers(const Tokenizer& tok);

  // The knobs the template reads (the service's chat_template_kwargs gate).
  static bool reads(std::string_view name);
  static uint64_t template_hash();
};

}  // namespace dgpp::text
