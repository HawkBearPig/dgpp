#pragma once

#include "serve/generation_service.hpp"
#include "text/tokenizer.hpp"

namespace dgpp::serve {

// Mistral-common v15 frames all message content as literal bytes. Never
// run a control-token matcher over the text of a rendered conversation.
class NemoChonkFrontend final : public ModelFrontend {
 public:
  explicit NemoChonkFrontend(const text::Tokenizer* tok) : tok_(tok) {
    if (tok_->max_id() != 262143 || tok_->decode(1, false) != "<s>" || tok_->decode(2, false) != "</s>" ||
        tok_->decode(3, false) != "[INST]" || tok_->decode(4, false) != "[/INST]" ||
        tok_->decode(17, false) != "[SYSTEM_PROMPT]" || tok_->decode(18, false) != "[/SYSTEM_PROMPT]" ||
        tok_->decode(34, false) != "[THINK]" || tok_->decode(35, false) != "[/THINK]" ||
        tok_->decode(36, false) != "[MODEL_SETTINGS]" || tok_->decode(37, false) != "[/MODEL_SETTINGS]")
      throw std::invalid_argument("NemoChonk: expected v15 Tekken controls");
  }
  std::vector<int64_t> encode_text(std::string_view text) const override { return tok_->encode_content(text); }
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
    ids.push_back(36);
    literal("{\"reasoning_effort\": \"" + *level.effort + "\"}");
    ids.push_back(37);
    bool user = true;
    for (; i < messages.size(); ++i) {
      const auto& m = messages[i];
      if (m.at("role").as_string() != (user ? "user" : "assistant") ||
          !m.at("content").is_string() || m.find("tool_calls"))
        throw std::invalid_argument("NemoChonk expects alternating user and assistant text messages");
      if (user) ids.push_back(3);
      literal(m.at("content").as_string());
      ids.push_back(user ? 4 : 2);
      user = !user;
    }
    if (user) throw std::invalid_argument("NemoChonk needs a final user message");
    return out;
  }
  static text::ChatMarkers controls() {
    text::ChatMarkers markers;
    markers.think_open = {34, "[THINK]"};
    markers.think_close = {35, "[/THINK]"};
    markers.model_opens_thinking = true;
    markers.turn_end = {2, "</s>"};
    markers.role_markers = {{3, "[INST]"}, {4, "[/INST]"}, {17, "[SYSTEM_PROMPT]"}};
    return markers;
  }
  text::ChatMarkers markers() const override { return controls(); }
  std::vector<int64_t> boundary_token_ids() const override { return {3, 4, 17}; }
 private:
  const text::Tokenizer* tok_;
};
}  // namespace dgpp::serve
