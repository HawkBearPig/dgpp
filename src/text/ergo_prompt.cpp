#include "text/ergo_prompt.hpp"

#include <stdexcept>
#include <utility>

#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

namespace dgpp::text {
namespace {

using JValue = minijson::Value;
using TValue = dgpp::text::Value;

constexpr const char* kDefaultSystem =
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present "
    "yourself as a real human being; act as a helpful assistant.";

[[noreturn]] void refuse(const std::string& what) { throw std::runtime_error(what); }

struct Builder {
  std::vector<ErgoPrompt::Piece> out;
  bool started = false;  // a turn has been written: the next one opens with a newline
  void text(std::string_view t) {
    if (t.empty()) return;
    if (!out.empty() && !out.back().control) {
      out.back().text.append(t);
      return;
    }
    ErgoPrompt::Piece p;
    p.text.assign(t);
    out.push_back(std::move(p));
  }
  void control(ErgoPrompt::Control c) {
    ErgoPrompt::Piece p;
    p.control = true;
    p.which = c;
    out.push_back(std::move(p));
  }
};

// The template's labels. Null: a role it refuses.
const char* label_of(std::string_view role) {
  if (role == "system" || role == "developer") return "System";
  if (role == "user") return "User";
  if (role == "assistant") return "Assistant";
  if (role == "tool" || role == "function") return "CodeExecutor";
  return nullptr;
}

std::string_view role_of(const JValue& message) {
  const JValue* role = message.find("role");
  return role && role->is_string() ? role->as_string() : std::string_view{};
}
bool is_result(const JValue& message) {
  const std::string_view role = role_of(message);
  return role == "tool" || role == "function";
}

// A message's content, a string or a list of text parts (the macro text_of).
// Absent and null content are empty.
std::string text_of(const JValue* content) {
  if (content == nullptr || content->is_null()) return {};
  if (content->is_string()) return std::string(content->as_string());
  if (!content->is_array()) refuse("Ergo message content must be a string or a list of text parts");
  std::string out;
  for (const JValue& part : content->items()) {
    if (part.is_string()) {
      out.append(part.as_string());
      continue;
    }
    const JValue* type = part.is_object() ? part.find("type") : nullptr;
    const std::string kind = type && type->is_string() ? std::string(type->as_string()) : std::string();
    if (kind != "text") refuse("Ergo supports text content only, got " + kind);
    const JValue* text = part.find("text");
    if (text == nullptr) continue;
    if (!text->is_string()) refuse("Ergo text part holds no string");
    out.append(text->as_string());
  }
  return out;
}

const TValue::JsonStyle kCompact{/*ensure_ascii=*/false, /*sort_keys=*/false, ",", ":"};

// dict(schema, **{key: value}): a key the map has keeps its place and takes
// the value, a new key goes to the end.
void put(TValue::Members* map, std::string_view key, TValue value) {
  for (auto& member : *map)
    if (member.first == key) {
      member.second = std::move(value);
      return;
    }
  map->emplace_back(std::string(key), std::move(value));
}

// The macro tool_definitions: every tool's whole schema in the client's key
// order, with the root's "type" and "properties" added where it has none.
std::string tool_definitions(const JValue& tools) {
  std::vector<TValue> definitions;
  for (const JValue& tool : tools.items()) {
    const JValue* function = tool.is_object() ? tool.find("function") : nullptr;
    if (function == nullptr || !function->is_object()) refuse("Ergo tool entry has no function object");
    const JValue* name = function->find("name");
    if (name == nullptr || !name->is_string()) refuse("Ergo tool function has no name");
    const JValue* parameters = function->find("parameters");
    if (parameters != nullptr && parameters->is_null()) parameters = nullptr;
    if (parameters != nullptr && !parameters->is_object()) refuse("Tool parameters must be a JSON object");
    const bool has_type = parameters != nullptr && parameters->find("type") != nullptr;
    const bool has_properties = parameters != nullptr && parameters->find("properties") != nullptr;
    TValue::Members schema;
    if (!has_type) {
      schema.emplace_back("type", TValue::string_value("object"));
      if (!has_properties) schema.emplace_back("properties", TValue::map_value({}));
    }
    if (parameters != nullptr)
      for (const minijson::Member& m : parameters->members()) {
        put(&schema, m.key, TValue::from_minijson(m.value));
        if (m.key == "type" && !has_properties) put(&schema, "properties", TValue::map_value({}));
      }
    const JValue* description = function->find("description");
    TValue described = description ? TValue::from_minijson(*description) : TValue::undefined();
    if (!described.truthy()) described = TValue::string_value("");
    TValue::Members fn;
    fn.emplace_back("name", TValue::string_value(std::string(name->as_string())));
    fn.emplace_back("description", std::move(described));
    fn.emplace_back("parameters", TValue::map_value(std::move(schema)));
    TValue::Members definition;
    definition.emplace_back("type", TValue::string_value("function"));
    definition.emplace_back("function", TValue::map_value(std::move(fn)));
    definitions.push_back(TValue::map_value(std::move(definition)));
  }
  return "\nThe tool definition is:\n\n```json\n" + TValue::list_value(std::move(definitions)).to_json(kCompact) + "\n```";
}

// The macro turn. `tools`: the definitions still to be written, which go at
// the end of the first system turn (null once written or when there are none).
void turn(Builder* b, std::string_view role, const JValue* message, std::string_view literal, const JValue** tools) {
  const char* label = label_of(role);
  if (label == nullptr) refuse("Unsupported Ergo chat role: " + std::string(role));
  if (b->started) b->text("\n");
  b->text(label);
  b->control(ErgoPrompt::Control::kOpen);
  b->started = true;
  if (role == "assistant") {
    // Every assistant turn has a reasoning block, empty when there is none.
    b->control(ErgoPrompt::Control::kThinkOpen);
    b->text(text_of(message->find("reasoning_content")));
    b->control(ErgoPrompt::Control::kThinkClose);
    b->text(text_of(message->find("content")));
    const JValue* calls = message->find("tool_calls");
    if (calls != nullptr && calls->is_array())
      for (const JValue& call : calls->items()) {
        const JValue* function = call.is_object() ? call.find("function") : nullptr;
        if (function == nullptr || !function->is_object()) refuse("Ergo tool call has no function object");
        const JValue* name = function->find("name");
        const TValue name_value = name ? TValue::from_minijson(*name) : TValue::undefined();
        if (!name_value.is_defined()) refuse("Ergo tool call has no name");
        const JValue* arguments = function->find("arguments");
        b->control(ErgoPrompt::Control::kCallOpen);
        if (arguments != nullptr && arguments->is_string() && !arguments->as_string().empty()) {
          // The arguments as the client's own JSON text.
          b->text("{\"name\":" + name_value.to_json(/*ensure_ascii=*/false) + ",\"arguments\":" +
                  std::string(arguments->as_string()) + "}");
        } else {
          TValue args = arguments ? TValue::from_minijson(*arguments) : TValue::undefined();
          if (!args.truthy()) args = TValue::map_value({});
          TValue::Members body;
          body.emplace_back("name", name_value);
          body.emplace_back("arguments", std::move(args));
          b->text(TValue::map_value(std::move(body)).to_json(kCompact));
        }
        b->control(ErgoPrompt::Control::kCallClose);
      }
  } else {
    b->text(message != nullptr ? text_of(message->find("content")) : std::string(literal));
    if (std::string_view(label) == "System" && *tools != nullptr) {
      b->text(tool_definitions(**tools));
      *tools = nullptr;
    }
  }
  b->control(ErgoPrompt::Control::kClose);
}

// Jinja's unique filter on the call ids: the first of each, strings compared
// without case (ASCII here, where Python folds every script).
std::string folded(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return out;
}
bool same_key(const TValue& a, const TValue& b) {
  if (a.kind() == TValue::Kind::String && b.kind() == TValue::Kind::String)
    return folded(a.as_string()) == folded(b.as_string());
  return a.equals(b);
}

}  // namespace

const char* ErgoPrompt::spelling(Control c) {
  switch (c) {
    case Control::kOpen: return "<ctrl0>";
    case Control::kClose: return "<ctrl100>";
    case Control::kThinkOpen: return "<ctrl1>";
    case Control::kThinkClose: return "<ctrl2>";
    case Control::kCallOpen: return "<ctrl3>";
    case Control::kCallClose: return "<ctrl4>";
  }
  return "";
}

std::vector<ErgoPrompt::Piece> ErgoPrompt::pieces(const minijson::Value& globals) {
  const JValue* messages = globals.find("messages");
  if (messages == nullptr || !messages->is_array()) refuse("Ergo chat needs a messages array");
  const JValue* tools = globals.find("tools");
  if (tools != nullptr && (!tools->is_array() || tools->items().empty())) tools = nullptr;

  Builder b;
  bool has_system = false;
  for (const JValue& m : messages->items()) {
    const std::string_view role = role_of(m);
    if (role == "system" || role == "developer") has_system = true;
  }
  if (!has_system) turn(&b, "system", nullptr, kDefaultSystem, &tools);

  const auto& list = messages->items();
  bool answered = false;  // the tool results behind the last assistant turn are already written
  for (size_t i = 0; i < list.size(); ++i) {
    const JValue& message = list[i];
    if (!message.is_object()) refuse("Ergo chat message is not an object");
    if (is_result(message) && answered) continue;
    answered = false;
    const std::string_view role = role_of(message);
    turn(&b, role, &message, {}, &tools);
    const JValue* calls = message.find("tool_calls");
    if (role != "assistant" || calls == nullptr || !calls->is_array() || calls->items().empty()) continue;
    // The format has no call id: the n-th result answers the n-th call. The
    // results that follow are written in the order of the calls, then the
    // results that match no call.
    answered = true;
    std::vector<const JValue*> results;
    for (size_t k = i + 1; k < list.size() && list[k].is_object() && is_result(list[k]); ++k) results.push_back(&list[k]);
    std::vector<TValue> call_ids;
    for (const JValue& call : calls->items()) {
      const JValue* id = call.is_object() ? call.find("id") : nullptr;
      if (id == nullptr) continue;
      const TValue value = TValue::from_minijson(*id);
      bool seen = false;
      for (const TValue& have : call_ids) seen = seen || same_key(have, value);
      if (!seen) call_ids.push_back(value);
    }
    const auto id_of = [](const JValue* result) {
      const JValue* id = result->find("tool_call_id");
      return id ? TValue::from_minijson(*id) : TValue::undefined();
    };
    for (const TValue& call_id : call_ids)
      for (const JValue* result : results)
        if (id_of(result).equals(call_id)) turn(&b, role_of(*result), result, {}, &tools);
    for (const JValue* result : results) {
      const TValue id = id_of(result);
      bool listed = false;
      for (const TValue& call_id : call_ids) listed = listed || id.equals(call_id);
      if (!listed) turn(&b, role_of(*result), result, {}, &tools);
    }
  }

  // The generation prompt: the reply opens inside its reasoning block, which
  // a request that switches thinking off closes at once.
  b.text("\nAssistant");
  b.control(Control::kOpen);
  b.control(Control::kThinkOpen);
  if (const JValue* thinking = globals.find("enable_thinking"); thinking && !TValue::from_minijson(*thinking).truthy())
    b.control(Control::kThinkClose);
  return std::move(b.out);
}

std::string ErgoPrompt::render(const minijson::Value& globals) {
  std::string out;
  for (const Piece& p : pieces(globals)) out += p.control ? spelling(p.which) : p.text;
  return out;
}

ErgoPrompt::Controls ErgoPrompt::controls(const Tokenizer& tok) {
  Controls c;
  for (int i = 0; i < kControls; ++i) {
    const char* name = spelling(static_cast<Control>(i));
    c.id[i] = -1;
    for (const auto& added : tok.added_tokens())
      if (added.content == name) {
        if (!added.special)
          throw std::runtime_error(std::string("Ergo tokenizer holds ") + name + " as ordinary text, which a message could write");
        c.id[i] = added.id;
      }
    if (c.id[i] < 0) throw std::runtime_error(std::string("Ergo tokenizer has no ") + name);
  }
  return c;
}

std::vector<int64_t> ErgoPrompt::encode(const Tokenizer& tok, const Controls& controls, const minijson::Value& globals) {
  std::vector<int64_t> ids;
  for (const Piece& p : pieces(globals)) {
    if (p.control) {
      ids.push_back(controls.of(p.which));
      continue;
    }
    const std::vector<int64_t> text = tok.encode_content(p.text);
    ids.insert(ids.end(), text.begin(), text.end());
  }
  return ids;
}

ChatMarkers ErgoPrompt::markers(const Tokenizer& tok) {
  const Controls c = controls(tok);
  const auto marker = [&](Control which) { return ChatMarker{c.of(which), spelling(which)}; };
  ChatMarkers m;
  m.think_open = marker(Control::kThinkOpen);
  m.think_close = marker(Control::kThinkClose);
  m.tool_call_open = marker(Control::kCallOpen);
  m.tool_call_close = marker(Control::kCallClose);
  m.json_calls = true;
  m.turn_end = marker(Control::kClose);
  // The prefix cache cuts a prompt where a turn ends. The closing token's
  // first place is the end of the system turn, tool definitions included,
  // which every conversation under that system prompt shares. The opening
  // token would not do: a turn opens with its label, so the first <ctrl0>
  // sits a token into the prompt, before any content, and the cache reads
  // a prompt's first marker past its start as the end of its head.
  m.role_markers.push_back(marker(Control::kClose));
  // The runs of newlines that are one token each.
  std::string run;
  for (int n = 1; n <= 4; ++n) {
    run.push_back('\n');
    const std::vector<int64_t> ids = tok.encode_content(run);
    if (ids.size() != 1) continue;
    if (n == 1) m.newline = ChatMarker{ids[0], "\n"};
    m.newline_ids.push_back(ids[0]);
  }
  return m;
}

bool ErgoPrompt::reads(std::string_view name) { return name == "enable_thinking"; }

// FNV-1a-64 of the chat_template.jinja this renderer ports (5,978 bytes, the
// HawkBearPig/Ergo-EXL3 packs' and Amazon's).
uint64_t ErgoPrompt::template_hash() { return 0x3bea9d49c4913f7cull; }

}  // namespace dgpp::text
