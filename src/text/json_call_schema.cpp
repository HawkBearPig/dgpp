#include "text/json_call_schema.hpp"

#include <stdexcept>
#include <utility>

#include "loaders/minijson.hpp"
#include "text/chat_template.hpp"
#include "text/tool_grammar.hpp"

namespace dgpp::text {
namespace {

std::string quoted(std::string_view text) { return Value::string_value(std::string(text)).to_json(false); }

// A reference into the hoisted definitions keeps its target under the
// tool's own names: "#/$defs/NAME/..." becomes "#/$defs/NAME<suffix>/..."
// for every NAME the tool's "$defs" holds.
std::string renamed_ref(std::string_view ref, const minijson::Value& defs, const std::string& suffix) {
  constexpr std::string_view kRoot = "#/$defs/";
  if (ref.substr(0, kRoot.size()) != kRoot) return std::string(ref);
  const size_t end = ref.find('/', kRoot.size());
  const std::string_view name = ref.substr(kRoot.size(), end == std::string_view::npos ? end : end - kRoot.size());
  if (defs.find(name) == nullptr) return std::string(ref);
  std::string out(kRoot);
  out.append(name).append(suffix);
  if (end != std::string_view::npos) out.append(ref.substr(end));
  return out;
}

minijson::Value renamed(const minijson::Value& v, const minijson::Value& defs, const std::string& suffix) {
  if (v.is_array()) {
    std::vector<minijson::Value> items;
    for (const minijson::Value& item : v.items()) items.push_back(renamed(item, defs, suffix));
    return minijson::Value::make_array(std::move(items));
  }
  if (!v.is_object()) return v;
  std::vector<minijson::Member> members;
  for (const minijson::Member& m : v.members()) {
    if (m.key == "$ref" && m.value.is_string())
      members.push_back({m.key, minijson::Value::make_owned_string(renamed_ref(m.value.as_string(), defs, suffix))});
    else
      members.push_back({m.key, renamed(m.value, defs, suffix)});
  }
  return minijson::Value::make_object(std::move(members));
}

// One tool's hoisted definitions: `"NAME<suffix>":{...}` members, comma
// separated ("" until an argument carries a "$defs").
struct ToolDefs {
  std::string suffix;
  std::string members;
};

// A property's schema inside the call schema: its "$ref" into the hoisted
// definitions when the property compiles on its own, an enum for a text
// argument without a schema, any JSON value otherwise (a definition that
// asked for strict typing was refused at the request boundary).
std::string property_schema(const GrammarArg& arg, ToolDefs* defs) {
  if (!arg.schema.empty()) {
    try {
      const auto parsed = minijson::parse(arg.schema);
      std::vector<std::string> unenforced;
      (void)compile_json_schema(parsed.root, &unenforced);
      const minijson::Value* ref = parsed.root.find("$ref");
      const minijson::Value* d = parsed.root.find("$defs");
      if (ref != nullptr && ref->is_string() && d != nullptr && d->is_object()) {
        // Every argument of a tool carries the same definitions: the first
        // one's are hoisted.
        if (defs->members.empty())
          for (const minijson::Member& m : d->members()) {
            if (!defs->members.empty()) defs->members += ',';
            defs->members += quoted(m.key + defs->suffix) + ":" + json_text_of(renamed(m.value, *d, defs->suffix));
          }
        return R"({"$ref":)" + quoted(renamed_ref(ref->as_string(), *d, defs->suffix)) + "}";
      }
      // A plain schema without references stands where it is.
      if (ref == nullptr && d == nullptr) return arg.schema;
    } catch (const std::exception&) {
    }
    return "{}";
  }
  if (arg.kind == GrammarArg::Kind::kText) {
    std::string schema = R"({"type":"string","enum":[)";
    for (size_t i = 0; i < arg.texts.size(); ++i) {
      if (i) schema += ',';
      schema += quoted(arg.texts[i]);
    }
    return schema + "]}";
  }
  return "{}";
}

// The arguments object of one tool.
std::string args_schema(const GrammarTool& tool, ToolDefs* defs) {
  if (tool.args.empty() && !tool.constrain_keys) return R"({"type":"object"})";
  std::string out = R"({"type":"object","properties":{)";
  for (size_t i = 0; i < tool.args.size(); ++i) {
    if (i) out += ',';
    out += quoted(tool.args[i].key) + ":" + property_schema(tool.args[i], defs);
  }
  out += R"(},"required":[)";
  for (size_t i = 0; i < tool.required_keys.size(); ++i) {
    if (i) out += ',';
    out += quoted(tool.required_keys[i]);
  }
  out += R"(],"additionalProperties":)";
  out += tool.constrain_keys ? "false}" : "true}";
  return out;
}

}  // namespace

std::string json_call_schema(const std::vector<const GrammarTool*>& tools, std::string_view args_key) {
  if (tools.empty()) throw std::invalid_argument("json_call_schema: no tools");
  std::string defs;
  std::vector<std::string> calls;
  for (size_t t = 0; t < tools.size(); ++t) {
    const GrammarTool& tool = *tools[t];
    if (tool.name.empty()) throw std::invalid_argument("tools.name: empty");
    ToolDefs tool_defs;
    tool_defs.suffix = "_" + std::to_string(t);
    const std::string args = args_schema(tool, &tool_defs);
    if (!tool_defs.members.empty()) {
      if (!defs.empty()) defs += ',';
      defs += tool_defs.members;
    }
    if (args_key.empty()) {
      if (tools.size() != 1) throw std::invalid_argument("standalone arguments require one tool");
      calls.push_back(args);
      continue;
    }
    calls.push_back(R"({"type":"object","properties":{"name":{"const":)" + quoted(tool.name) + "}," + quoted(args_key) +
                    ":" + args + R"(},"required":["name",)" + quoted(args_key) + R"(],"additionalProperties":false})");
  }
  const std::string head = defs.empty() ? std::string("{") : R"({"$defs":{)" + defs + "},";
  if (calls.size() == 1) return head + calls[0].substr(1);
  std::string out = head + R"("anyOf":[)";
  for (size_t i = 0; i < calls.size(); ++i) {
    if (i) out += ',';
    out += calls[i];
  }
  return out + "]}";
}

std::shared_ptr<const JsonSchema> compile_json_call_schema(const std::vector<const GrammarTool*>& tools,
                                                           std::string_view args_key, const char* what) {
  try {
    const std::string text = json_call_schema(tools, args_key);
    std::vector<std::string> unenforced;
    return std::make_shared<const JsonSchema>(compile_json_schema(minijson::parse(text).root, &unenforced));
  } catch (const std::exception& e) {
    throw std::invalid_argument(std::string(what) + ": " + e.what());
  }
}

}  // namespace dgpp::text
