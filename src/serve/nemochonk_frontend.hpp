#pragma once

#include "serve/generation_service.hpp"
#include "serve/image_inputs.hpp"
#include "text/call_text.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

namespace dgpp::serve {

// Mistral-common v15 frames all message content as literal bytes. Never
// run a control-token matcher over the text of a rendered conversation.
class NemoChonkFrontend final : public ModelFrontend {
 public:
  explicit NemoChonkFrontend(const text::Tokenizer* tok) : tok_(tok) {
    if (tok_->max_id() != 262143 || tok_->decode(1, false) != "<s>" || tok_->decode(2, false) != "</s>" ||
        tok_->decode(3, false) != "[INST]" || tok_->decode(4, false) != "[/INST]" ||
        tok_->decode(5, false) != "[AVAILABLE_TOOLS]" || tok_->decode(6, false) != "[/AVAILABLE_TOOLS]" ||
        tok_->decode(7, false) != "[TOOL_RESULTS]" || tok_->decode(8, false) != "[/TOOL_RESULTS]" ||
        tok_->decode(9, false) != "[TOOL_CALLS]" || tok_->decode(32, false) != "[ARGS]" ||
        tok_->decode(10, false) != "[IMG]" || tok_->decode(12, false) != "[IMG_BREAK]" ||
        tok_->decode(13, false) != "[IMG_END]" ||
        tok_->decode(17, false) != "[SYSTEM_PROMPT]" || tok_->decode(18, false) != "[/SYSTEM_PROMPT]" ||
        tok_->decode(34, false) != "[THINK]" || tok_->decode(35, false) != "[/THINK]" ||
        tok_->decode(36, false) != "[MODEL_SETTINGS]" || tok_->decode(37, false) != "[/MODEL_SETTINGS]")
      throw std::invalid_argument("NemoChonk: expected v15 Tekken controls");
  }
  std::vector<int64_t> encode_text(std::string_view text) const override { return tok_->encode_content(text); }
  bool supports_images() const override { return true; }
  std::string decode_ids(const std::vector<int64_t>& ids) const override { return tok_->decode(ids); }
  bool template_reads(std::string_view name) const override { return name == "reasoning_effort"; }
  ReasoningSettings reasoning_settings(std::string_view level) const override {
    if (level != "low" && level != "high" && level != "max")
      throw std::invalid_argument("NemoChonk reasoning_effort must be low, high or max");
    return {std::nullopt, std::string(level)};
  }
  std::string render_chat(const minijson::Value& globals) const override {
    return tok_->decode(prepare_chat(globals).tokens, false);
  }
  ChatInput prepare_chat(const minijson::Value& globals) const override {
    ChatInput out;
    auto& ids = out.tokens;
    const auto literal = [&](std::string_view value) {
      auto tokens = encode_text(value);
      ids.insert(ids.end(), tokens.begin(), tokens.end());
    };
    ids.push_back(1);
    const auto* effort = globals.find("reasoning_effort");
    const auto level = reasoning_settings(effort ? effort->as_string() : "high");
    const auto& messages = globals.at("messages").items();
    size_t i = 0;
    if (!messages.empty() && messages.front().at("role").as_string() == "system") {
      ids.push_back(17);
      literal(messages.front().at("content").as_string());
      ids.push_back(18);
      ++i;
    }
    if (const auto* tools = globals.find("tools"); tools && tools->is_array() && !tools->items().empty()) {
      ids.push_back(5);
      literal(text::Value::from_minijson(*tools).to_json(false));
      ids.push_back(6);
    }
    ids.push_back(36);
    literal("{\"reasoning_effort\": \"" + *level.effort + "\"}");
    ids.push_back(37);
    bool can_reply = false;
    size_t pending_results = 0;
    size_t image_bytes = 0;
    std::string user_text;
    const auto flush_text = [&] {
      if (user_text.empty()) return;
      literal(user_text);
      user_text.clear();
    };
    const auto is_user = [&](size_t index) {
      return index < messages.size() && messages[index].at("role").as_string() == "user";
    };
    for (; i < messages.size(); ++i) {
      const auto& m = messages[i];
      const auto role = m.at("role").as_string();
      const auto* content = m.find("content");
      if (pending_results) {
        if (role != "tool" || !content || !content->is_string())
          throw std::invalid_argument("NemoChonk expects a tool result at messages[" +
                                      std::to_string(i) + "] before the next instruction or reply");
        ids.push_back(7);
        literal(content->as_string());
        ids.push_back(8);
        --pending_results;
        can_reply = pending_results == 0;
      } else if (role == "user" && content) {
        // Steering after tool results starts a new instruction. Tekken v15 groups
        // adjacent user messages and joins their text before tokenization.
        if (i == 0 || !is_user(i - 1)) ids.push_back(3);
        const bool more_users = is_user(i + 1);
        bool needs_separator = !user_text.empty();
        const auto append_text = [&](std::string_view value) {
          if (value.empty()) return;
          if (needs_separator) user_text += "\n\n";
          user_text += value;
          needs_separator = false;
        };
        if (content->is_string() && user_text.empty() && !more_users) {
          literal(content->as_string());
        } else if (content->is_string()) {
          append_text(content->as_string());
        } else if (content->is_array()) {
          for (size_t j = 0; j < content->items().size(); ++j) {
            const auto& part = content->items()[j];
            const auto type = part.at("type").as_string();
            if (type == "text") {
              append_text(part.at("text").as_string());
              continue;
            }
            if (type != "image_url") throw std::invalid_argument("NemoChonk expects text or image_url parts");
            flush_text();
            needs_separator = false;
            const auto where = "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "].image_url";
            ImagePreprocess pp;
            pp.pixtral = true;
            pp.min_tokens = 1;
            pp.max_tokens = kPixtralTokens;
            auto image = prepare_image(part.at("image_url"), where, pp);
            if (image.rgb.size() > kMaxRequestImageBytes - image_bytes)
              throw ImageInputError("decoded images exceed the request byte limit", where);
            image_bytes += image.rgb.size();
            image.offset = ids.size();
            for (int y = 0; y < image.height / image.grid; ++y) {
              ids.insert(ids.end(), image.width / image.grid, 10);
              ids.push_back(12);
            }
            ids.back() = 13;
            out.images.push_back(std::move(image));
          }
        } else {
          throw std::invalid_argument("NemoChonk expects text or an array of content parts");
        }
        if (more_users) continue;
        flush_text();
        ids.push_back(4);
        can_reply = true;
      } else if (role == "assistant" && can_reply) {
        // Mistral-common replays the reasoning of every turn it is given.
        if (const auto* reasoning = m.find("reasoning_content"); reasoning && !reasoning->is_null()) {
          if (!reasoning->is_string())
            throw std::invalid_argument("NemoChonk expects string reasoning_content at messages[" +
                                        std::to_string(i) + "]");
          if (!reasoning->as_string().empty()) {
            ids.push_back(34);
            literal(reasoning->as_string());
            ids.push_back(35);
          }
        }
        if (content && content->is_string()) {
          literal(content->as_string());
        } else if (content && content->is_array()) {
          // Tekken v15 joins adjacent text parts before applying BPE.
          std::string assistant_text;
          for (const auto& part : content->items()) {
            const auto* type = part.is_object() ? part.find("type") : nullptr;
            const auto* text = part.is_object() ? part.find("text") : nullptr;
            if (!type || !type->is_string() || type->as_string() != "text" || !text || !text->is_string())
              throw std::invalid_argument("NemoChonk expects text parts in assistant content at messages[" +
                                          std::to_string(i) + "]");
            assistant_text += text->as_string();
          }
          literal(assistant_text);
        }
        const auto* calls = m.find("tool_calls");
        if (calls && calls->is_array()) {
          pending_results = calls->items().size();
          for (const auto& call : calls->items()) {
            const auto& fn = call.at("function");
            ids.push_back(9);
            literal(fn.at("name").as_string());
            ids.push_back(32);
            const auto& args = fn.at("arguments");
            if (args.is_string()) {
              if (!minijson::parse_document(args.as_string()).root.is_object())
                throw std::invalid_argument("NemoChonk tool arguments require an object");
              literal(args.as_string());
            } else {
              if (!args.is_object())
                throw std::invalid_argument("NemoChonk tool arguments require an object");
              literal(text::format_call_arguments(args, /*compact=*/false));
            }
          }
        }
        ids.push_back(2);
        can_reply = false;
      } else {
        throw std::invalid_argument("NemoChonk received an unexpected role at messages[" +
                                    std::to_string(i) + "]: " + std::string(role));
      }
    }
    if (pending_results) throw std::invalid_argument("NemoChonk needs one result per tool call");
    if (!can_reply)
      throw std::invalid_argument("NemoChonk needs a final user message or tool result");
    validate_image_inputs(out.images, ids.size());
    return out;
  }
  static text::ChatMarkers controls() {
    text::ChatMarkers markers;
    markers.tool_call_open = {9, "[TOOL_CALLS]"};
    markers.arg_key_open = {32, "[ARGS]"};
    markers.mistral_calls = true;
    markers.think_open = {34, "[THINK]"};
    markers.think_close = {35, "[/THINK]"};
    markers.model_opens_thinking = true;
    markers.turn_end = {2, "</s>"};
    markers.role_markers = {{3, "[INST]"}, {4, "[/INST]"}, {17, "[SYSTEM_PROMPT]"}};
    return markers;
  }
  text::ChatMarkers markers() const override { return controls(); }
  // The service passes recalled model argument text as a string and client
  // arguments as a parsed object; writing a string verbatim repeats the
  // model's own call spelling token for token.
  bool writes_call_arguments_as_given() const override { return true; }
  std::vector<int64_t> boundary_token_ids() const override { return {3, 4, 17}; }
 private:
  const text::Tokenizer* tok_;
};
}  // namespace dgpp::serve
