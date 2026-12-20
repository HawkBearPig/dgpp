#include "text/glimmer_tool_grammar.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "loaders/minijson.hpp"
#include "text/tool_grammar.hpp"

namespace dgpp::text {
namespace {

constexpr std::string_view kCallsOpen = "<atem:function_calls>";
constexpr std::string_view kInvokeOpen = "<atem:invoke name=\"";
constexpr std::string_view kInvokeClose = "</atem:invoke>";
constexpr std::string_view kParamOpen = "<atem:parameter name=\"";
constexpr std::string_view kParamClose = "</atem:parameter>";
constexpr std::string_view kCallsClose = "</atem:function_calls>";
constexpr std::string_view kAttrClose = "\">";

std::shared_ptr<const JsonSchema> compile_schema(const std::string& text, const char* what,
                                                 bool allow_unenforced) {
  try {
    const auto parsed = minijson::parse(text);
    if (allow_unenforced) {
      std::vector<std::string> unenforced;
      return std::make_shared<const JsonSchema>(compile_json_schema(parsed.root, &unenforced));
    }
    return std::make_shared<const JsonSchema>(compile_json_schema(parsed.root));
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string(what) + ": " + e.what());
  }
}

void set_bit(TokenMask* out, int64_t id) {
  if (id < 0 || id >= out->vocab) return;
  uint32_t& w = out->words[static_cast<size_t>(id >> 5)];
  const uint32_t bit = 1u << (id & 31);
  if (!(w & bit)) {
    w |= bit;
    ++out->allowed;
  }
}

void clear_bit(TokenMask* out, int64_t id) {
  if (id < 0 || id >= out->vocab) return;
  uint32_t& w = out->words[static_cast<size_t>(id >> 5)];
  const uint32_t bit = 1u << (id & 31);
  if (w & bit) {
    w &= ~bit;
    --out->allowed;
  }
}

void empty_mask(TokenMask* out, int vocab) {
  out->vocab = vocab;
  out->words.assign(static_cast<size_t>(TokenMask::words_for(vocab)), 0u);
  out->allowed = 0;
}

void list_mask(TokenMask* out, int vocab, const std::vector<int64_t>& ids) {
  empty_mask(out, vocab);
  for (const int64_t id : ids) set_bit(out, id);
}

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_reserved_recipient(std::string_view name) {
  return name == "self" || name == "commentary" || name == "user" || name == "tool";
}

bool match_any_prefix(const std::vector<std::string>& targets, std::string_view emitted) {
  for (const std::string& t : targets)
    if (t.size() >= emitted.size() && t.compare(0, emitted.size(), emitted) == 0) return true;
  return false;
}

bool match_exact(const std::vector<std::string>& targets, std::string_view emitted) {
  for (const std::string& t : targets)
    if (t == emitted) return true;
  return false;
}

}  // namespace

struct GlimmerToolGrammar::Data {
  const GrammarVocab* vocab = nullptr;
  GrammarSpec spec;
  std::vector<int> callable;
  std::vector<std::vector<std::shared_ptr<const JsonSchema>>> arg_schemas;
  std::shared_ptr<const JsonSchema> answer_schema;
  std::vector<uint32_t> text_words;
  int text_count = 0;
  std::vector<int32_t> lt_ids;
  std::vector<int32_t> gt_ids;
  std::vector<int32_t> key_special_ids;
};

GlimmerToolGrammar::GlimmerToolGrammar(const GrammarVocab* vocab, const GrammarSpec& spec) {
  auto data = std::make_shared<Data>();
  data->vocab = vocab;
  data->spec = spec;
  using Mode = GrammarSpec::Mode;
  const Mode mode = spec.mode;
  if ((mode == Mode::kRequired || mode == Mode::kNamed) && spec.tools.empty())
    throw std::invalid_argument("GlimmerToolGrammar: a required call needs tools");
  data->arg_schemas.resize(spec.tools.size());
  for (size_t t = 0; t < spec.tools.size(); ++t) {
    const GrammarTool& tool = spec.tools[t];
    if (tool.name.empty() || tool.name.find_first_of("\"<>\r\n") != std::string::npos)
      throw std::invalid_argument("tools.name: invalid Glimmer tool name");
    for (const std::string& k : tool.keys)
      if (k.empty() || k.find_first_of("\"<>\r\n") != std::string::npos)
        throw std::invalid_argument("parameters.properties." + k + ": invalid Glimmer parameter name");
    data->arg_schemas[t].resize(tool.args.size());
    for (size_t a = 0; a < tool.args.size(); ++a) {
      const GrammarArg& arg = tool.args[a];
      if (arg.kind != GrammarArg::Kind::kJson) continue;
      const std::string what = "parameters.properties." + arg.key;
      data->arg_schemas[t][a] = compile_schema(arg.schema, what.c_str(), /*allow_unenforced=*/true);
    }
    const bool named = mode == Mode::kNamed && tool.name == spec.named;
    if (named || mode == Mode::kAuto || mode == Mode::kRequired || mode == Mode::kJsonOrTools)
      data->callable.push_back(static_cast<int>(t));
  }
  if (mode == Mode::kNamed && data->callable.empty())
    throw std::invalid_argument("GlimmerToolGrammar: the named function is not among the tools");
  if (spec.has_json()) {
    data->answer_schema = spec.json_schema.empty()
                              ? std::make_shared<const JsonSchema>(json_object_schema())
                              : compile_schema(spec.json_schema, "response_format.json_schema",
                                               /*allow_unenforced=*/false);
  }
  if (vocab != nullptr) {
    const ChatMarkers& m = vocab->markers();
    if (!m.glimmer_start.available() || !m.glimmer_message.available() ||
        !m.glimmer_eom.available() || vocab->eos_ids().empty())
      throw std::invalid_argument(
          "GlimmerToolGrammar: vocabulary needs <|start|>, <|message|>, <|eom|> and an EOS id");
    const int n = vocab->vocab_size();
    data->text_words.assign(static_cast<size_t>(TokenMask::words_for(n)), 0u);
    for (int id = 0; id < n; ++id) {
      const std::string& text = vocab->text(id);
      if (text.empty()) continue;
      data->text_words[static_cast<size_t>(id >> 5)] |= 1u << (id & 31);
      ++data->text_count;
      bool has_lt = false, has_gt = false, has_special = false;
      for (const char c : text) {
        if (c == '<') {
          has_lt = true;
          has_special = true;
        } else if (c == '>') {
          has_gt = true;
          has_special = true;
        } else if (c == '"' || c == '\n' || c == '\r') {
          has_special = true;
        }
      }
      if (has_lt) data->lt_ids.push_back(id);
      if (has_gt) data->gt_ids.push_back(id);
      if (has_special) data->key_special_ids.push_back(id);
    }
  }
  data_ = std::move(data);
}

bool GlimmerToolGrammar::calls_allowed() const {
  using Mode = GrammarSpec::Mode;
  if (data_->callable.empty() || answered_) return false;
  switch (data_->spec.mode) {
    case Mode::kAuto:
    case Mode::kRequired:
    case Mode::kJsonOrTools:
      return data_->spec.parallel || calls_ == 0;
    case Mode::kNamed:
      return calls_ == 0;
    default:
      return false;
  }
}

bool GlimmerToolGrammar::user_allowed() const {
  using Mode = GrammarSpec::Mode;
  switch (data_->spec.mode) {
    case Mode::kJson:
      return !answered_;
    case Mode::kJsonOrTools:
      return !answered_ && calls_ == 0;
    case Mode::kRequired:
    case Mode::kNamed:
      return false;
    default:
      return true;
  }
}

bool GlimmerToolGrammar::commentary_allowed() const {
  using Mode = GrammarSpec::Mode;
  const Mode mode = data_->spec.mode;
  return mode == Mode::kAuto || mode == Mode::kForbidCalls;
}

bool GlimmerToolGrammar::thinking_allowed() const {
  using Mode = GrammarSpec::Mode;
  const Mode mode = data_->spec.mode;
  if (mode == Mode::kAuto || mode == Mode::kForbidCalls) return true;
  if (end_allowed()) return false;
  return thinking_blocks_ == 0;
}

bool GlimmerToolGrammar::end_allowed() const {
  using Mode = GrammarSpec::Mode;
  switch (data_->spec.mode) {
    case Mode::kRequired:
    case Mode::kNamed:
      return calls_ > 0;
    case Mode::kJson:
      return answered_;
    case Mode::kJsonOrTools:
      return answered_ || calls_ > 0;
    default:
      return true;
  }
}

bool GlimmerToolGrammar::another_message_possible() const {
  return calls_allowed() || user_allowed() || commentary_allowed() || thinking_allowed();
}

bool GlimmerToolGrammar::leading_whitespace(int64_t id) const {
  if (json_started_) return false;
  const std::string& text = data_->vocab->text(id);
  return !text.empty() && JsonLexer::is_ws(static_cast<uint8_t>(text[0]));
}

std::string_view GlimmerToolGrammar::header_prefix() const {
  return first_message_ ? " to=" : "assistant to=";
}

std::vector<std::string> GlimmerToolGrammar::header_targets() const {
  std::vector<std::string> out;
  const std::string prefix(header_prefix());
  if (thinking_allowed()) out.push_back(prefix + "self");
  if (commentary_allowed()) out.push_back(prefix + "commentary");
  if (user_allowed()) out.push_back(prefix + "user");
  if (calls_allowed()) {
    out.push_back(prefix + "tool");
    for (const int t : data_->callable) {
      const std::string& name = data_->spec.tools[static_cast<size_t>(t)].name;
      if (!is_reserved_recipient(name)) out.push_back(prefix + name);
    }
  }
  return out;
}

const GrammarTool* GlimmerToolGrammar::current_tool() const {
  return tool_ >= 0 && tool_ < static_cast<int>(data_->spec.tools.size())
             ? &data_->spec.tools[static_cast<size_t>(tool_)]
             : nullptr;
}

const GrammarArg* GlimmerToolGrammar::current_arg() const {
  const GrammarTool* t = current_tool();
  return t != nullptr && arg_ >= 0 && arg_ < static_cast<int>(t->args.size())
             ? &t->args[static_cast<size_t>(arg_)]
             : nullptr;
}

bool GlimmerToolGrammar::key_used(std::string_view key) const {
  for (const std::string& k : used_keys_)
    if (k == key) return true;
  return false;
}

bool GlimmerToolGrammar::call_closable() const {
  const GrammarTool* t = current_tool();
  if (t == nullptr) return true;
  for (const std::string& k : t->required_keys)
    if (!key_used(k)) return false;
  return true;
}

std::vector<std::string> GlimmerToolGrammar::invoke_targets() const {
  std::vector<std::string> out;
  if (header_tool_ >= 0) {
    out.push_back(std::string(kInvokeOpen) +
                  data_->spec.tools[static_cast<size_t>(header_tool_)].name +
                  std::string(kAttrClose));
    return out;
  }
  for (const int t : data_->callable) {
    out.push_back(std::string(kInvokeOpen) + data_->spec.tools[static_cast<size_t>(t)].name +
                  std::string(kAttrClose));
  }
  return out;
}

std::vector<std::string> GlimmerToolGrammar::param_targets() const {
  std::vector<std::string> out;
  const GrammarTool* t = current_tool();
  if (t != nullptr) {
    if (t->constrain_keys) {
      for (const std::string& k : t->keys)
        if (!key_used(k))
          out.push_back(std::string(kParamOpen) + k + std::string(kAttrClose));
    } else {
      out.push_back(std::string(kParamOpen));
    }
  }
  if (call_closable()) out.push_back(std::string(kInvokeClose));
  return out;
}

std::vector<std::string> GlimmerToolGrammar::text_value_targets() const {
  std::vector<std::string> out;
  const GrammarArg* a = current_arg();
  if (a != nullptr) {
    out.reserve(a->texts.size());
    for (const std::string& v : a->texts) out.push_back(v + std::string(kParamClose));
  }
  return out;
}

void GlimmerToolGrammar::enter_param_or_close(bool allow_nl) {
  call_stage_ = CallStage::kParamOrClose;
  allow_nl_ = allow_nl;
  arg_ = -1;
  buf_.clear();
  key_buf_.clear();
  term_.clear();
}

void GlimmerToolGrammar::enter_value(const std::string& key) {
  const GrammarTool* t = current_tool();
  arg_ = -1;
  if (t != nullptr) {
    for (size_t i = 0; i < t->args.size(); ++i)
      if (t->args[i].key == key) {
        arg_ = static_cast<int>(i);
        break;
      }
  }
  buf_.clear();
  term_.clear();
  const GrammarArg* a = current_arg();
  if (a != nullptr && a->kind == GrammarArg::Kind::kJson) {
    call_stage_ = CallStage::kValueJson;
    value_json_ = JsonMachine(
        data_->arg_schemas[static_cast<size_t>(tool_)][static_cast<size_t>(arg_)],
        &data_->vocab->json_tables());
    value_json_started_ = false;
  } else if (a != nullptr && a->kind == GrammarArg::Kind::kText && !a->texts.empty()) {
    call_stage_ = CallStage::kValueText;
  } else {
    call_stage_ = CallStage::kValueFree;
  }
}

bool GlimmerToolGrammar::feed_call_bytes(std::string_view bytes) {
  if (bytes.empty()) return false;
  for (const char ch : bytes) {
    if (stage_ != Stage::kCall) return false;
    switch (call_stage_) {
      case CallStage::kCallsOpen:
        buf_ += ch;
        if (kCallsOpen.compare(0, buf_.size(), buf_) != 0) return false;
        if (buf_.size() == kCallsOpen.size()) {
          call_stage_ = CallStage::kInvoke;
          allow_nl_ = true;
          buf_.clear();
        }
        break;
      case CallStage::kInvoke:
        if (allow_nl_ && buf_.empty() && ch == '\n') {
          allow_nl_ = false;
          break;
        }
        allow_nl_ = false;
        buf_ += ch;
        {
          const auto targets = invoke_targets();
          if (!match_any_prefix(targets, buf_)) return false;
          if (match_exact(targets, buf_)) {
            const std::string_view name(buf_.data() + kInvokeOpen.size(),
                                        buf_.size() - kInvokeOpen.size() - kAttrClose.size());
            tool_ = -1;
            for (const int t : data_->callable)
              if (data_->spec.tools[static_cast<size_t>(t)].name == name) {
                tool_ = t;
                break;
              }
            if (tool_ < 0) return false;
            used_keys_.clear();
            enter_param_or_close(/*allow_nl=*/true);
          }
        }
        break;
      case CallStage::kParamOrClose:
        if (allow_nl_ && buf_.empty() && ch == '\n') {
          allow_nl_ = false;
          break;
        }
        allow_nl_ = false;
        buf_ += ch;
        {
          const auto targets = param_targets();
          if (!match_any_prefix(targets, buf_)) return false;
          if (match_exact(targets, buf_)) {
            if (buf_ == kInvokeClose) {
              call_stage_ = CallStage::kCallsClose;
              allow_nl_ = true;
              buf_.clear();
            } else if (buf_ == kParamOpen) {
              call_stage_ = CallStage::kFreeKey;
              key_buf_.clear();
              buf_.clear();
            } else {
              const std::string key =
                  buf_.substr(kParamOpen.size(), buf_.size() - kParamOpen.size() - kAttrClose.size());
              used_keys_.push_back(key);
              enter_value(key);
            }
          }
        }
        break;
      case CallStage::kFreeKey:
        if (ch == '"') {
          if (key_buf_.empty() || key_used(key_buf_)) return false;
          call_stage_ = CallStage::kFreeKeyGt;
        } else {
          if (ch == '<' || ch == '>' || ch == '\n' || ch == '\r') return false;
          key_buf_ += ch;
        }
        break;
      case CallStage::kFreeKeyGt:
        if (ch != '>') return false;
        used_keys_.push_back(key_buf_);
        enter_value(key_buf_);
        break;
      case CallStage::kValueFree:
        buf_ += ch;
        if (ends_with(buf_, kParamClose)) {
          enter_param_or_close(/*allow_nl=*/true);
        } else if (buf_.size() > kParamClose.size() * 2) {
          buf_.erase(0, buf_.size() - kParamClose.size());
        }
        break;
      case CallStage::kValueText:
        buf_ += ch;
        {
          const auto targets = text_value_targets();
          if (!match_any_prefix(targets, buf_)) return false;
          if (match_exact(targets, buf_)) enter_param_or_close(/*allow_nl=*/true);
        }
        break;
      case CallStage::kValueJson:
        if (!term_.empty() || (value_json_.done() && ch == '<')) {
          term_ += ch;
          if (kParamClose.compare(0, term_.size(), term_) != 0) return false;
          if (term_.size() == kParamClose.size()) enter_param_or_close(/*allow_nl=*/true);
        } else {
          if (!value_json_started_ && JsonLexer::is_ws(static_cast<uint8_t>(ch))) return false;
          value_json_started_ = true;
          if (!value_json_.feed(static_cast<uint8_t>(ch))) return false;
        }
        break;
      case CallStage::kCallsClose:
        if (allow_nl_ && buf_.empty() && ch == '\n') {
          allow_nl_ = false;
          break;
        }
        allow_nl_ = false;
        buf_ += ch;
        if (kCallsClose.compare(0, buf_.size(), buf_) != 0) return false;
        if (buf_.size() == kCallsClose.size()) {
          ++calls_;
          stage_ = Stage::kCallEnd;
          buf_.clear();
        }
        break;
    }
  }
  return true;
}

bool GlimmerToolGrammar::feed_json(int64_t id) {
  json_started_ = true;
  for (const unsigned char byte : data_->vocab->text(id))
    if (!json_.feed(byte)) return false;
  return true;
}

void GlimmerToolGrammar::mask(TokenMask* out) const {
  out->allowed = 0;
  const GrammarVocab& v = *data_->vocab;
  const ChatMarkers& m = v.markers();
  const int vocab = v.vocab_size();
  switch (stage_) {
    case Stage::kDone:
      return;
    case Stage::kNextStart:
      list_mask(out, vocab, {m.glimmer_start.id});
      return;
    case Stage::kHeader: {
      empty_mask(out, vocab);
      const auto targets = header_targets();
      bool seen[256] = {};
      for (const std::string& t : targets) {
        if (t == header_) {
          set_bit(out, m.glimmer_message.id);
          continue;
        }
        if (t.size() <= header_.size() || t.compare(0, header_.size(), header_) != 0) continue;
        const unsigned char first = static_cast<unsigned char>(t[header_.size()]);
        if (seen[first]) continue;
        seen[first] = true;
        for (const int32_t id : v.ids_starting_with(first)) {
          const std::string& text = v.text(id);
          if (match_any_prefix(targets, header_ + text)) set_bit(out, id);
        }
      }
      if (out->allowed == 0)
        throw std::logic_error("GlimmerToolGrammar: a header position with no allowed id");
      return;
    }
    case Stage::kThinking:
    case Stage::kCommentary:
    case Stage::kUser:
      out->vocab = vocab;
      out->words = data_->text_words;
      out->allowed = data_->text_count;
      if (another_message_possible()) set_bit(out, m.glimmer_eom.id);
      if (end_allowed())
        for (const int64_t e : v.eos_ids()) set_bit(out, e);
      return;
    case Stage::kAnswer:
      json_.mask(v, out);
      if (!json_started_)
        for (const unsigned char ws : {' ', '\t', '\n', '\r'})
          for (const int32_t id : v.ids_starting_with(ws)) clear_bit(out, id);
      if (json_.done())
        for (const int64_t e : v.eos_ids()) set_bit(out, e);
      if (out->allowed == 0)
        throw std::logic_error("GlimmerToolGrammar: a JSON answer position with no allowed id");
      return;
    case Stage::kCallEnd: {
      std::vector<int64_t> ids;
      if (another_message_possible()) ids.push_back(m.glimmer_eom.id);
      for (const int64_t e : v.eos_ids()) ids.push_back(e);
      list_mask(out, vocab, ids);
      if (out->allowed == 0)
        throw std::logic_error("GlimmerToolGrammar: a call-end position with no allowed id");
      return;
    }
    case Stage::kCall: {
      if (call_stage_ == CallStage::kValueFree) {
        out->vocab = vocab;
        out->words = data_->text_words;
        out->allowed = data_->text_count;
        const size_t keep = kParamClose.size() - 1;
        const std::string tail =
            buf_.size() > keep ? buf_.substr(buf_.size() - keep) : buf_;
        for (const int32_t id : data_->gt_ids) {
          const std::string& text = v.text(id);
          if ((tail + text).find(kParamClose) == std::string::npos) continue;
          GlimmerToolGrammar trial = *this;
          if (!trial.feed_call_bytes(text)) clear_bit(out, id);
        }
        return;
      }
      if (call_stage_ == CallStage::kFreeKey) {
        out->vocab = vocab;
        out->words = data_->text_words;
        out->allowed = data_->text_count;
        for (const int32_t id : data_->key_special_ids) {
          GlimmerToolGrammar trial = *this;
          if (!trial.feed_call_bytes(v.text(id))) clear_bit(out, id);
        }
        if (out->allowed == 0)
          throw std::logic_error("GlimmerToolGrammar: a free-key position with no allowed id");
        return;
      }
      if (call_stage_ == CallStage::kValueJson && term_.empty()) {
        value_json_.mask(v, out);
        if (!value_json_started_)
          for (const unsigned char ws : {' ', '\t', '\n', '\r'})
            for (const int32_t id : v.ids_starting_with(ws)) clear_bit(out, id);
        for (const int32_t id : data_->lt_ids) {
          if (out->allows(id)) continue;
          GlimmerToolGrammar trial = *this;
          if (trial.feed_call_bytes(v.text(id))) set_bit(out, id);
        }
        if (out->allowed == 0)
          throw std::logic_error("GlimmerToolGrammar: a JSON parameter position with no allowed id");
        return;
      }
      // Text-matching call stages: collect the distinct next bytes and validate
      // every token starting with one of them through the byte state machine.
      bool seen[256] = {};
      const auto add_first = [&](unsigned char b) { seen[b] = true; };
      const auto add_targets = [&](const std::vector<std::string>& targets) {
        for (const std::string& t : targets)
          if (t.size() > buf_.size() && t.compare(0, buf_.size(), buf_) == 0)
            add_first(static_cast<unsigned char>(t[buf_.size()]));
      };
      switch (call_stage_) {
        case CallStage::kCallsOpen:
          add_first(static_cast<unsigned char>(kCallsOpen[buf_.size()]));
          break;
        case CallStage::kInvoke:
          if (allow_nl_ && buf_.empty()) add_first('\n');
          add_targets(invoke_targets());
          break;
        case CallStage::kParamOrClose:
          if (allow_nl_ && buf_.empty()) add_first('\n');
          add_targets(param_targets());
          break;
        case CallStage::kFreeKeyGt:
          add_first('>');
          break;
        case CallStage::kValueText:
          add_targets(text_value_targets());
          break;
        case CallStage::kValueJson:
          add_first(static_cast<unsigned char>(kParamClose[term_.size()]));
          break;
        case CallStage::kCallsClose:
          if (allow_nl_ && buf_.empty()) add_first('\n');
          add_first(static_cast<unsigned char>(kCallsClose[buf_.size()]));
          break;
        default:
          break;
      }
      empty_mask(out, vocab);
      for (int b = 0; b < 256; ++b) {
        if (!seen[b]) continue;
        for (const int32_t id : v.ids_starting_with(static_cast<unsigned char>(b))) {
          GlimmerToolGrammar trial = *this;
          if (trial.feed_call_bytes(v.text(id))) set_bit(out, id);
        }
      }
      if (out->allowed == 0)
        throw std::logic_error("GlimmerToolGrammar: a call position with no allowed id");
      return;
    }
  }
}

bool GlimmerToolGrammar::allows(int64_t id) const {
  const GrammarVocab& v = *data_->vocab;
  const ChatMarkers& m = v.markers();
  switch (stage_) {
    case Stage::kDone:
      return true;
    case Stage::kNextStart:
      return id == m.glimmer_start.id;
    case Stage::kHeader: {
      const auto targets = header_targets();
      if (id == m.glimmer_message.id) return match_exact(targets, header_);
      const std::string& text = v.text(id);
      if (text.empty()) return false;
      return match_any_prefix(targets, header_ + text);
    }
    case Stage::kThinking:
    case Stage::kCommentary:
    case Stage::kUser:
      if (id == m.glimmer_eom.id) return another_message_possible();
      if (v.is_eos(id)) return end_allowed();
      return id >= 0 && id < v.vocab_size() && !v.text(id).empty();
    case Stage::kAnswer:
      if (json_.done() && v.is_eos(id)) return true;
      return !leading_whitespace(id) && json_.allows(v, id);
    case Stage::kCallEnd:
      if (id == m.glimmer_eom.id) return another_message_possible();
      return v.is_eos(id);
    case Stage::kCall: {
      const std::string& text = v.text(id);
      if (text.empty()) return false;
      GlimmerToolGrammar trial = *this;
      return trial.feed_call_bytes(text);
    }
  }
  return false;
}

void GlimmerToolGrammar::advance(int64_t id) {
  const GrammarVocab& v = *data_->vocab;
  const ChatMarkers& m = v.markers();
  switch (stage_) {
    case Stage::kDone:
      return;
    case Stage::kNextStart:
      if (id == m.glimmer_start.id) {
        header_.clear();
        first_message_ = false;
        stage_ = Stage::kHeader;
      }
      return;
    case Stage::kHeader:
      if (id == m.glimmer_message.id) {
        const std::string_view prefix = header_prefix();
        const std::string_view recipient =
            header_.size() >= prefix.size() ? std::string_view(header_).substr(prefix.size())
                                            : std::string_view{};
        if (recipient == "self") {
          ++thinking_blocks_;
          stage_ = Stage::kThinking;
        } else if (recipient == "commentary") {
          stage_ = Stage::kCommentary;
        } else if (recipient == "user") {
          if (data_->spec.has_json()) {
            json_ = JsonMachine(data_->answer_schema, &v.json_tables());
            json_started_ = false;
            stage_ = Stage::kAnswer;
          } else {
            stage_ = Stage::kUser;
          }
        } else {
          header_tool_ = -1;
          if (recipient != "tool") {
            for (const int t : data_->callable)
              if (data_->spec.tools[static_cast<size_t>(t)].name == recipient) {
                header_tool_ = t;
                break;
              }
          }
          stage_ = Stage::kCall;
          call_stage_ = CallStage::kCallsOpen;
          allow_nl_ = false;
          tool_ = -1;
          arg_ = -1;
          used_keys_.clear();
          buf_.clear();
          key_buf_.clear();
          term_.clear();
        }
        return;
      }
      header_ += v.text(id);
      return;
    case Stage::kThinking:
    case Stage::kCommentary:
    case Stage::kUser:
      if (id == m.glimmer_eom.id) {
        stage_ = Stage::kNextStart;
      } else if (v.is_eos(id)) {
        stage_ = Stage::kDone;
      }
      return;
    case Stage::kAnswer:
      if (v.is_eos(id)) {
        answered_ = true;
        stage_ = Stage::kDone;
        return;
      }
      (void)feed_json(id);
      return;
    case Stage::kCall:
      (void)feed_call_bytes(v.text(id));
      return;
    case Stage::kCallEnd:
      if (id == m.glimmer_eom.id) {
        stage_ = Stage::kNextStart;
      } else if (v.is_eos(id)) {
        stage_ = Stage::kDone;
      }
      return;
  }
}

const char* GlimmerToolGrammar::state_name() const {
  switch (stage_) {
    case Stage::kNextStart: return "glimmer next-start";
    case Stage::kHeader: return "glimmer header";
    case Stage::kThinking: return "glimmer thinking";
    case Stage::kCommentary: return "glimmer commentary";
    case Stage::kUser: return "glimmer user";
    case Stage::kAnswer: return "glimmer answer";
    case Stage::kCallEnd: return "glimmer call-end";
    case Stage::kDone: return "done";
    case Stage::kCall:
      switch (call_stage_) {
        case CallStage::kCallsOpen: return "glimmer call-open";
        case CallStage::kInvoke: return "glimmer invoke";
        case CallStage::kParamOrClose: return "glimmer param-or-close";
        case CallStage::kFreeKey: return "glimmer free-key";
        case CallStage::kFreeKeyGt: return "glimmer free-key-end";
        case CallStage::kValueFree: return "glimmer value-free";
        case CallStage::kValueText: return "glimmer value-text";
        case CallStage::kValueJson: return "glimmer value-json";
        case CallStage::kCallsClose: return "glimmer call-close";
      }
      return "glimmer call";
  }
  return "?";
}

}  // namespace dgpp::text
