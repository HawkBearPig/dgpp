#pragma once
// The real ModelFrontend: the Stage 3/3b exact tokenizer and chat
// template behind the service's interface (M6 Stage 4). The service never
// links CUDA; this adapter is likewise host-only.
//
// Chat rendering: the service's template globals (minijson DOM: the
// normalized OpenAI messages array plus tools / reasoning_effort /
// clear_thinking when the request carried them) convert to the
// template's Value model via text::Value::from_minijson — member order
// preserved, exactly what the template interpreter consumes — with
// add_generation_prompt=true (this is a generation request).
//
// Markers (M6 6f): the template's reasoning and tool-call tokens looked
// up by text among the tokenizer's added tokens at construction — the
// service's parser keys on their ids, the forced tool_choice prefix on
// their text.
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "loaders/minijson.hpp"
#include "text/chat_template.hpp"
#include "text/dsv41_prompt.hpp"
#include "text/dsv4_prompt.hpp"
#include "text/ergo_prompt.hpp"
#include "text/tokenizer.hpp"
#include "text/tool_parser.hpp"
#include "serve/generation_service.hpp"

namespace dgpp::serve {

class TextFrontend : public ModelFrontend {
 public:
  // model_opens_thinking: the family's declaration that its template's
  // generation prompt opens no reasoning block and the model opens its
  // own <think> (ChatMarkers::model_opens_thinking; ServeFamily states it).
  TextFrontend(const dgpp::text::Tokenizer* tok,
              const dgpp::text::ChatTemplate* tpl, bool model_opens_thinking = false)
      : tok_(tok), tpl_(tpl) {
    if (tok_ == nullptr || tpl_ == nullptr)
      throw std::invalid_argument(
          "TextFrontend: tokenizer and chat template must both be loaded");
    markers_ = dgpp::text::ChatMarkers::from_tokenizer(*tok_);
    markers_.model_opens_thinking = model_opens_thinking;
  }

  std::vector<int64_t> encode_text(std::string_view text) const override {
    return tok_->encode(text);
  }

  std::string decode_ids(const std::vector<int64_t>& ids) const override {
    // skip_special_tokens=true — the SSE content contract (EOS and the
    // other special tokens never appear in generated text).
    return tok_->decode(ids, /*skip_special_tokens=*/true);
  }

  bool template_reads(std::string_view name) const override {
    return tpl_->reads(name) || (name == "enable_thinking" && has_binary_effort());
  }

  // The family's declaration that its template takes its own effort names
  // (ServeFamily::reasoning_efforts): the positive levels, and `off` when
  // the template has a word of its own for no reasoning. A request then
  // names one of these levels and gets that level. Every other name is
  // refused, so no level stands in for another. Without a declaration the
  // API's names map onto the template's tool format (below).
  void declare_reasoning_efforts(std::vector<std::string> levels, std::string off = {}) {
    if (levels.empty() || !tpl_->reads("reasoning_effort"))
      throw std::invalid_argument("TextFrontend: declared reasoning efforts need a template that reads reasoning_effort");
    efforts_ = std::move(levels);
    effort_off_ = std::move(off);
  }
  std::string_view reasoning_off_name() const override { return effort_off_; }

  ReasoningSettings reasoning_settings(std::string_view effort) const override {
    if (!efforts_.empty()) {
      ReasoningSettings declared;
      if (effort == "none" || (!effort_off_.empty() && effort == effort_off_)) {
        if (tpl_->reads("enable_thinking")) declared.enable_thinking = false;
        else if (!effort_off_.empty()) declared.effort = effort_off_;
        else throw std::invalid_argument("this model cannot disable reasoning");
        return declared;
      }
      if (std::find(efforts_.begin(), efforts_.end(), effort) == efforts_.end()) {
        std::string names;
        for (const std::string& level : efforts_) names += (names.empty() ? "" : ", ") + level;
        throw std::invalid_argument("this model has no " + std::string(effort) + " reasoning effort; it takes " + names +
                                    (effort_off_.empty() ? "" : ", and " + effort_off_ + " or none for no reasoning"));
      }
      if (tpl_->reads("enable_thinking")) declared.enable_thinking = true;
      declared.effort = std::string(effort);
      return declared;
    }
    // Inkling 2's template takes every effort name itself, "none" included
    // (a thinking effort level of 0, which lowers the reasoning without
    // switching it off). It reads no thinking switch.
    if (markers_.tool_format() == dgpp::text::ToolFormat::kInkling) {
      ReasoningSettings inkling;
      if (tpl_->reads("reasoning_effort")) inkling.effort = std::string(effort);
      return inkling;
    }
    auto out = ModelFrontend::reasoning_settings(effort);
    if (!out.effort) return out;
    // The checkpoint contracts differ: Qwen exposes low/medium/xhigh;
    // GLM's effort-aware template exposes low/high/max. Never pass an
    // unrecognised value through GLM's silent fallback to max.
    if (markers_.minimax_namespace.available()) {
      out.effort = effort == "minimal" ? "low" : effort == "xhigh" ? "max" : std::string(effort);
    } else if (markers_.tool_format() == dgpp::text::ToolFormat::kQwenXml) {
      out.effort = effort == "minimal" ? "low" :
                   (effort == "high" || effort == "max") ? "xhigh" : std::string(effort);
    } else if (markers_.tool_format() == dgpp::text::ToolFormat::kGlmMarkers) {
      out.effort = (effort == "minimal" || effort == "low") ? "low" :
                   (effort == "medium" || effort == "high") ? "high" : "max";
    }
    return out;
  }

  std::string render_chat(const minijson::Value& globals) const override {
    dgpp::text::Value::Members members;
    for (const minijson::Member& m : globals.members()) {
      // A binary effort template such as Hy4.1 has no separate switch.
      // The API has already checked for conflicts between the two fields.
      if (m.key == "enable_thinking" && has_binary_effort()) {
        if (!globals.find("reasoning_effort"))
          members.emplace_back("reasoning_effort", dgpp::text::Value::string_value(
                                                       m.value.as_bool() ? efforts_.front() : effort_off_));
        continue;
      }
      members.emplace_back(m.key, dgpp::text::Value::from_minijson(m.value));
    }
    if (markers_.glimmer_message.available())
      members.emplace_back("bos_token", dgpp::text::Value::string_value("<|begin_of_text|>"));
    members.emplace_back("add_generation_prompt",
                         dgpp::text::Value::boolean(true));
    return tpl_->render(dgpp::text::Value::map_value(std::move(members)));
  }

  dgpp::text::ChatMarkers markers() const override { return markers_; }
  std::vector<int64_t> boundary_token_ids() const override {
    std::vector<int64_t> ids;
    for (const dgpp::text::ChatMarker& m : markers_.role_markers) ids.push_back(m.id);
    return ids;
  }
  // Inkling 2's template writes no generation prompt: the model opens its
  // turn with "<|message_model|>" itself.
  int64_t self_opened_turn_marker() const override {
    return markers_.tool_format() == dgpp::text::ToolFormat::kInkling ? markers_.message_model.id : -1;
  }

 private:
  bool has_binary_effort() const {
    return !effort_off_.empty() && efforts_.size() == 1 && !tpl_->reads("enable_thinking");
  }

  const dgpp::text::Tokenizer* tok_;
  const dgpp::text::ChatTemplate* tpl_;
  dgpp::text::ChatMarkers markers_;
  std::vector<std::string> efforts_;  // the family's own positive levels; empty: the tool format's map
  std::string effort_off_;            // the template's own word for no reasoning, when it has one
};

// The DeepSeek-V4.1 frontend (docs/deepseek_v41_flash_plan.md G6):
// text/dsv41_prompt implements the release's encoding.py, including the
// control-token boundaries on Flash-1214. Markers come off its tokenizer (<think>,
// </think>, the ｜DSML｜ tag token, the <｜User｜> / <｜Assistant｜> /
// <｜System｜> turn markers as the prefix cache's boundaries).
class Dsv41Frontend : public ModelFrontend {
 public:
  using Encoding = dgpp::text::Dsv41Prompt::Encoding;
  explicit Dsv41Frontend(const dgpp::text::Tokenizer* tok, Encoding encoding = Encoding::kLegacy,
                         int64_t image_token = -1)
      : tok_(tok), encoding_(encoding), images_(image_token >= 0) {
    if (tok_ == nullptr) throw std::invalid_argument("Dsv41Frontend: the tokenizer must be loaded");
    if (images_ && (encoding != Encoding::kLiteral ||
                    tok_->encode(text::Dsv41Prompt::kImage) != std::vector<int64_t>{image_token}))
      throw std::invalid_argument("Dsv41Frontend: image marker does not match the 1214 tokenizer");
    markers_ = dgpp::text::ChatMarkers::from_tokenizer(*tok_);
  }
  std::vector<int64_t> encode_text(std::string_view text) const override { return tok_->encode(text); }
  std::string decode_ids(const std::vector<int64_t>& ids) const override {
    return tok_->decode(ids, /*skip_special_tokens=*/true);
  }
  bool template_reads(std::string_view name) const override { return dgpp::text::Dsv41Prompt::reads(name); }
  std::string render_chat(const minijson::Value& globals) const override {
    return dgpp::text::Dsv41Prompt::render(globals, encoding_);
  }
  bool supports_images() const override { return images_; }
  ChatInput prepare_chat(const minijson::Value& globals) const override;
  dgpp::text::ChatMarkers markers() const override { return markers_; }
  std::vector<int64_t> boundary_token_ids() const override {
    std::vector<int64_t> ids;
    for (const dgpp::text::ChatMarker& m : markers_.role_markers) ids.push_back(m.id);
    return ids;
  }

 private:
  const dgpp::text::Tokenizer* tok_;
  Encoding encoding_;
  bool images_;
  dgpp::text::ChatMarkers markers_;
};

// The DeepSeek-V4 frontend (DeepSeek-V4-Flash-0731, model_type
// deepseek_v4): text/dsv4_prompt renders its encoder's format; the markers
// come off its tokenizer (<think>, </think>, the ｜DSML｜ tag token, the
// <｜User｜> / <｜Assistant｜> turn markers as the prefix cache's boundaries —
// this tokenizer has no <｜System｜>). The tokenizer shares the tag token
// with DeepSeek-V4.1's, so the DSML spelling is stated here:
// DsmlDialect::kV4 ("<｜DSML｜tool_calls>", no space after the tag, no
// namespaces). The grammar vocabulary the engine builds must state the
// same (GrammarVocab::from_tokenizer's dsml_dialect argument).
class Dsv4Frontend : public ModelFrontend {
 public:
  static constexpr dgpp::text::DsmlDialect kDsmlDialect = dgpp::text::DsmlDialect::kV4;

  explicit Dsv4Frontend(const dgpp::text::Tokenizer* tok) : tok_(tok) {
    if (tok_ == nullptr) throw std::invalid_argument("Dsv4Frontend: the tokenizer must be loaded");
    markers_ = dgpp::text::ChatMarkers::from_tokenizer(*tok_);
    markers_.dsml_dialect = kDsmlDialect;
  }
  std::vector<int64_t> encode_text(std::string_view text) const override { return tok_->encode(text); }
  std::string decode_ids(const std::vector<int64_t>& ids) const override {
    return tok_->decode(ids, /*skip_special_tokens=*/true);
  }
  bool template_reads(std::string_view name) const override { return dgpp::text::Dsv4Prompt::reads(name); }
  std::string render_chat(const minijson::Value& globals) const override {
    return dgpp::text::Dsv4Prompt::render(globals);
  }
  dgpp::text::ChatMarkers markers() const override { return markers_; }
  std::vector<int64_t> boundary_token_ids() const override {
    std::vector<int64_t> ids;
    for (const dgpp::text::ChatMarker& m : markers_.role_markers) ids.push_back(m.id);
    return ids;
  }

 private:
  const dgpp::text::Tokenizer* tok_;
  dgpp::text::ChatMarkers markers_;
};

// The Amazon Ergo frontend: text/ergo_prompt builds the chat format the
// checkpoint's template writes, as control-token ids around text that is
// encoded as message text (it never becomes a control token). The reply's
// markers are the control tokens the format names: <ctrl1> and <ctrl2> around
// the reasoning, <ctrl3> and <ctrl4> around a call's JSON object, with
// <ctrl100> ending the turn as a stop id of the generation config.
class ErgoFrontend : public ModelFrontend {
 public:
  explicit ErgoFrontend(const dgpp::text::Tokenizer* tok) : tok_(tok) {
    if (tok_ == nullptr) throw std::invalid_argument("ErgoFrontend: the tokenizer must be loaded");
    controls_ = dgpp::text::ErgoPrompt::controls(*tok_);
    markers_ = dgpp::text::ErgoPrompt::markers(*tok_);
  }
  // Text a client sent (a completion prompt, a stop string): message text.
  std::vector<int64_t> encode_text(std::string_view text) const override { return tok_->encode_content(text); }
  std::string decode_ids(const std::vector<int64_t>& ids) const override {
    return tok_->decode(ids, /*skip_special_tokens=*/true);
  }
  bool template_reads(std::string_view name) const override { return dgpp::text::ErgoPrompt::reads(name); }
  std::string render_chat(const minijson::Value& globals) const override {
    return dgpp::text::ErgoPrompt::render(globals);
  }
  ChatInput prepare_chat(const minijson::Value& globals) const override {
    return {dgpp::text::ErgoPrompt::encode(*tok_, controls_, globals), {}};
  }
  dgpp::text::ChatMarkers markers() const override { return markers_; }
  // The template writes a string `arguments` between {"name":NAME,"arguments":
  // and } as it is (text/ergo_prompt.cpp, as the model's own template).
  bool writes_call_arguments_as_given() const override { return true; }
  std::vector<int64_t> boundary_token_ids() const override {
    std::vector<int64_t> ids;
    for (const dgpp::text::ChatMarker& m : markers_.role_markers) ids.push_back(m.id);
    return ids;
  }

 private:
  const dgpp::text::Tokenizer* tok_;
  dgpp::text::ErgoPrompt::Controls controls_;
  dgpp::text::ChatMarkers markers_;
};

}  // namespace dgpp::serve
