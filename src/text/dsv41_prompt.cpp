#include "text/dsv41_prompt.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "loaders/dsv41_revision.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"

namespace dgpp::text {
namespace {

using dgpp::minijson::Member;

[[noreturn]] void refuse(const std::string& what) { throw std::runtime_error("dsv41 prompt: " + what); }

// Emit the same prompt as text for inspection or as Flash-1214 tokens.
// Keep adjacent literal fragments together until a control token: BPE
// merges can cross the boundary between a template literal and a field.
struct Prompt {
  const Tokenizer* tokenizer = nullptr;
  std::string text;
  std::vector<int64_t> ids;
  Dsv41Prompt::ImageHandler image;

  void flush() {
    if (text.empty()) return;
    const auto part = tokenizer->encode_content(text);
    ids.insert(ids.end(), part.begin(), part.end());
    text.clear();
  }

  void control(std::string_view marker) {
    if (!tokenizer) {
      text += marker;
      return;
    }
    flush();
    const auto token = tokenizer->encode(marker);
    if (token.size() != 1) refuse("missing control token " + std::string(marker));
    ids.push_back(token.front());
  }

  // Only these eight markers in prior assistant content, reasoning and
  // argument keys/values survive as control tokens in the reference.
  void assistant(std::string_view value) {
    static constexpr std::string_view grounding[] = {
        "<｜polygon｜>", "<｜/polygon｜>", "<｜point｜>", "<｜/point｜>",
        "<｜box｜>", "<｜/box｜>", "<｜ref｜>", "<｜/ref｜>"};
    size_t begin = 0;
    if (tokenizer) {
      for (size_t pos = value.find("<｜"); pos != std::string_view::npos; pos = value.find("<｜", pos + 1)) {
        for (const auto marker : grounding) {
          if (!value.substr(pos).starts_with(marker)) continue;
          text += value.substr(begin, pos - begin);
          control(marker);
          begin = pos + marker.size();
          break;
        }
      }
    }
    text += value.substr(begin);
  }

  void dsml(std::string_view tag, bool closing = false) {
    text += closing ? "</" : "<";
    control(Dsv41Prompt::kDsml);
    text += " ";
    text += tag;
  }
};

struct Param {
  std::string key;
  std::string value;  // the raw string, or the JSON text
  bool is_string = false;
};

struct ToolCall {
  std::string id;
  std::string name;  // namespace-qualified for the render
  std::vector<Param> params;
};

struct ImagePart {
  size_t offset;
  const minijson::Value* url;
  std::string field;
};

struct Block {
  std::vector<ImagePart> images;
  bool tool_result = false;
  std::string text;         // a text block, or the tool result's content
  std::string tool_use_id;  // tool_result
};

struct Msg {
  std::string role;
  std::string content;
  std::vector<Block> blocks;  // user turns after the merge
  bool has_blocks = false;
  std::string reasoning;
  bool has_reasoning = false;
  std::vector<ToolCall> calls;
  const minijson::Value* tools = nullptr;  // the system message's tools
};

std::string json_of(const minijson::Value& v) { return Value::from_minijson(v).to_json(/*ensure_ascii=*/false); }

// The text of a content field: a string, or the "\n\n"-joined text parts
// of an array. Keep image positions separate from user-supplied text.
std::string content_text(const minijson::Value* content, const std::string& where, bool mark_unsupported,
                         std::vector<ImagePart>* images) {
  if (content == nullptr || content->is_null()) return "";
  if (content->is_string()) return std::string(content->as_string());
  if (!content->is_array()) refuse(where + ".content must be a string or an array of content parts");
  std::string out;
  bool first = true;
  for (size_t i = 0; i < content->items().size(); ++i) {
    const auto& part = content->items()[i];
    if (!part.is_object()) refuse(where + ".content parts must be objects");
    const minijson::Value* type = part.find("type");
    const std::string t = type && type->is_string() ? std::string(type->as_string()) : "";
    if (t == "image_url" && images) {
      if (!first) out += "\n\n";
      first = false;
      images->push_back({out.size(), &part.at("image_url"), where + ".content[" + std::to_string(i) + "].image_url"});
      continue;
    }
    if (t == "image" || t == "image_url") refuse(where + ": unsupported image content");
    if (t != "text" && !mark_unsupported) continue;
    const minijson::Value* text = part.find("text");
    if (!first) out += "\n\n";
    first = false;
    if (t != "text") out += "[Unsupported " + (t.empty() ? "None" : t) + "]";
    else if (text && text->is_string()) out += text->as_string();
  }
  return out;
}

// "ns::name" with an explicit namespace that must agree (the reference's
// _split_tool_name).
std::pair<std::string, std::string> split_tool_name(const std::string& name, const std::string& ns, bool has_ns) {
  std::string space = has_ns ? ns : "";
  bool have = has_ns;
  std::string bare = name;
  const size_t sep = name.find("::");
  if (sep != std::string::npos) {
    const std::string prefix = name.substr(0, sep);
    bare = name.substr(sep + 2);
    if (have && space != prefix) refuse("conflicting tool namespaces: " + space + " != " + prefix);
    space = prefix;
    have = true;
  }
  if (bare.find("::") != std::string::npos) refuse("tool name must not contain '::': " + bare);
  if (have && space.find("::") != std::string::npos) refuse("tool namespace must not contain '::': " + space);
  return {have ? space : std::string(), bare};
}

// The namespace of a tool entry or call: a string, or {name, description}.
struct Namespace {
  bool present = false;
  std::string name;
  std::string description;
  bool has_description = false;
};

Namespace namespace_of(const minijson::Value* v) {
  Namespace ns;
  if (v == nullptr || v->is_null()) return ns;
  ns.present = true;
  if (v->is_string()) {
    ns.name = std::string(v->as_string());
  } else if (v->is_object()) {
    const minijson::Value* n = v->find("name");
    if (!n || !n->is_string()) refuse("namespace.name must be a string");
    ns.name = std::string(n->as_string());
    const minijson::Value* d = v->find("description");
    if (d && d->is_string() && !d->as_string().empty()) {
      ns.has_description = true;
      ns.description = std::string(d->as_string());
    }
  } else {
    refuse("namespace must be a string or an object");
  }
  return ns;
}

std::string qualified_tool_name_of(const minijson::Value& tool) {
  const minijson::Value* fn = tool.find("function");
  const minijson::Value& def = fn && fn->is_object() ? *fn : tool;
  Namespace ns = namespace_of(tool.find("namespace"));
  if (!ns.present) ns = namespace_of(def.find("namespace"));
  const minijson::Value* name = def.find("name");
  if (!name || !name->is_string()) refuse("tools[].function.name must be a string");
  const auto [space, bare] = split_tool_name(std::string(name->as_string()), ns.name, ns.present);
  return space.empty() ? bare : space + "::" + bare;
}

// One tool's schema line: the function object with its name qualified,
// the namespace popped and its description prefixed (the reference's
// tools_from_openai_format + to_json).
std::string render_tool_schema(const minijson::Value& tool) {
  const minijson::Value* fn = tool.find("function");
  const minijson::Value& def = fn && fn->is_object() ? *fn : tool;
  Namespace ns = namespace_of(tool.find("namespace"));
  if (!ns.present) ns = namespace_of(def.find("namespace"));
  const minijson::Value* name = def.find("name");
  if (!name || !name->is_string()) refuse("tools[].function.name must be a string");
  const auto [space, bare] = split_tool_name(std::string(name->as_string()), ns.name, ns.present);
  const std::string qualified = space.empty() ? bare : space + "::" + bare;
  Value::Members members;
  bool has_description = false;
  for (const Member& m : def.members()) {
    if (m.key == "namespace") continue;
    if (m.key == "name") {
      members.emplace_back("name", Value::string_value(qualified));
    } else if (m.key == "description") {
      has_description = true;
      std::string d = m.value.is_string() ? std::string(m.value.as_string()) : "";
      if (ns.has_description) d = ns.description + "\n" + d;
      members.emplace_back("description", Value::string_value(d));
    } else {
      members.emplace_back(m.key, Value::from_minijson(m.value));
    }
  }
  if (ns.has_description && !has_description) members.emplace_back("description", Value::string_value(ns.description + "\n"));
  return Value::map_value(std::move(members)).to_json(false);
}

void render_tools(Prompt& out, const minijson::Value& tools) {
  out.text += "## Tools\n\n";
  out.text += "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"";
  out.dsml("calls>\" block like the following:\n\n");
  out.dsml("calls>\n");
  out.dsml("invoke name=\"$TOOL_NAME\">\n");
  out.dsml("parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE");
  out.dsml("parameter>\n...\n", true);
  out.dsml("invoke>\n", true);
  out.dsml("invoke name=\"$TOOL_NAME2\">\n...\n");
  out.dsml("invoke>\n", true);
  out.dsml("calls>\n\n", true);
  out.text += "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, "
              "arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n";
  out.text += "If thinking_mode is enabled (triggered by ";
  out.control(Dsv41Prompt::kThinkOpen);
  out.text += "), you MUST output your complete reasoning inside ";
  out.control(Dsv41Prompt::kThinkOpen);
  out.text += "...";
  out.control(Dsv41Prompt::kThinkClose);
  out.text += " BEFORE any tool calls or final response.\n\nOtherwise, output directly after ";
  out.control(Dsv41Prompt::kThinkClose);
  out.text += " with tool calls or final response.\n\n### Available Tool Schemas\n\n";
  bool first = true;
  for (const minijson::Value& t : tools.items()) {
    if (!t.is_object()) refuse("tools[] must be objects");
    if (!first) out.text += "\n";
    first = false;
    out.text += render_tool_schema(t);
  }
  out.text += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
}

// An assistant tool call off the OpenAI form: the qualified name and the
// DSML parameter lines (a string argument raw, any other value as JSON;
// arguments that are not a JSON object become one under "arguments").
ToolCall parse_tool_call(const minijson::Value& tc, const std::string& where) {
  ToolCall call;
  if (const minijson::Value* id = tc.find("id"); id && id->is_string()) call.id = std::string(id->as_string());
  const minijson::Value* fn = tc.find("function");
  if (!fn || !fn->is_object()) refuse(where + ".function must be an object");
  if (call.id.empty())
    if (const minijson::Value* id = fn->find("id"); id && id->is_string()) call.id = std::string(id->as_string());
  const minijson::Value* name = fn->find("name");
  if (!name || !name->is_string()) refuse(where + ".function.name must be a string");
  Namespace ns = namespace_of(tc.find("namespace"));
  if (!ns.present) ns = namespace_of(fn->find("namespace"));
  const auto [space, bare] = split_tool_name(std::string(name->as_string()), ns.name, ns.present);
  call.name = space.empty() ? bare : space + "::" + bare;
  const minijson::Value* args = fn->find("arguments");
  // The arguments: an object, or a JSON string of one (a double-encoded
  // string parses twice); anything else is {"arguments": <as given>}.
  minijson::ParseResult parsed;
  const minijson::Value* obj = nullptr;
  std::string owned;
  if (args && args->is_object()) {
    obj = args;
  } else if (args && args->is_string()) {
    owned = std::string(args->as_string());
    for (int pass = 0; pass < 2 && obj == nullptr; ++pass) {
      try {
        parsed = minijson::parse(owned);
        if (parsed.root.is_object()) obj = &parsed.root;
        else if (parsed.root.is_string()) owned = std::string(parsed.root.as_string());
        else break;
      } catch (const std::exception&) {
        break;
      }
    }
  }
  if (obj != nullptr) {
    for (const Member& m : obj->members()) {
      Param p;
      p.key = m.key;
      if (m.value.is_string()) {
        p.is_string = true;
        p.value = std::string(m.value.as_string());
      } else {
        p.value = json_of(m.value);
      }
      call.params.push_back(std::move(p));
    }
  } else {
    Param p;
    p.key = "arguments";
    if (args && args->is_string()) {
      p.is_string = true;
      p.value = std::string(args->as_string());
    } else if (args) {
      p.value = json_of(*args);
    } else {
      p.is_string = true;
    }
    call.params.push_back(std::move(p));
  }
  return call;
}

void render_call(Prompt& out, const ToolCall& c) {
  out.dsml("invoke name=\"");
  out.text += c.name + "\">\n";
  for (size_t i = 0; i < c.params.size(); ++i) {
    const Param& p = c.params[i];
    if (i) out.text += "\n";
    out.dsml("parameter name=\"");
    out.assistant(p.key);
    out.text += p.is_string ? "\" string=\"true\">" : "\" string=\"false\">";
    out.assistant(p.value);
    out.dsml("parameter>", true);
  }
  out.text += "\n";
  out.dsml("invoke>", true);
}

int find_last_user_index(const std::vector<Msg>& msgs) {
  for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i)
    if (msgs[static_cast<size_t>(i)].role == "user" || (msgs[static_cast<size_t>(i)].role == "system" && i > 0)) return i;
  return -1;
}

int effort_budget(const minijson::Value* v) {
  if (v == nullptr || v->is_null()) return 75;  // the reference's default, "high"
  if (v->is_number()) {
    const int b = static_cast<int>(v->as_int());
    if (b < 1 || b > 100) refuse("reasoning_effort must be in [1, 100]");
    return b;
  }
  if (!v->is_string()) refuse("reasoning_effort must be a string or an integer");
  const std::string_view s = v->as_string();
  if (s == "low") return 50;
  if (s == "high") return 75;
  if (s == "max" || s == "xhigh") return 100;
  if (s == "medium") return 62;
  if (s == "minimal") return 25;
  refuse("reasoning_effort must be minimal, low, medium, high or max (or an integer in [1, 100])");
}

}  // namespace

bool Dsv41Prompt::reads(std::string_view name) {
  // `thinking` (2026-09-14): the key the vLLM DeepSeek-V4.1 template and
  // its clients use for the same switch — an alias of enable_thinking, so a
  // request written for that stack turns thinking off here too.
  return name == "enable_thinking" || name == "thinking" || name == "clear_thinking" ||
         name == "reasoning_effort";
}

Dsv41Prompt::Encoding Dsv41Prompt::encoding_for_checkpoint(const std::string& checkpoint, std::string_view model_id) {
  return dsv41_is_1214(checkpoint, model_id) ? Encoding::kLiteral : Encoding::kLegacy;
}

uint64_t Dsv41Prompt::source_hash(Encoding encoding) {
  return encoding == Encoding::kLiteral ? 0x64737634312d3033ull : 0x64737634312d3031ull;  // "dsv41-03" / "dsv41-01"
}

namespace {

void build_prompt(Prompt& out, const minijson::Value& globals, Dsv41Prompt::Encoding encoding) {
  const bool literal = encoding == Dsv41Prompt::Encoding::kLiteral;
  if (!globals.is_object()) refuse("globals must be an object");
  const minijson::Value* messages = globals.find("messages");
  if (!messages || !messages->is_array() || messages->items().empty()) refuse("messages is required and must be a non-empty array");
  const minijson::Value* tools = globals.find("tools");
  if (tools && (tools->is_null() || (tools->is_array() && tools->items().empty()))) tools = nullptr;
  if (tools && !tools->is_array()) refuse("tools must be an array");
  bool thinking = true, drop_thinking = true;
  if (const minijson::Value* v = globals.find("enable_thinking"); v && v->is_bool()) thinking = v->as_bool();
  if (const minijson::Value* v = globals.find("thinking"); v && v->is_bool()) thinking = v->as_bool();
  if (const minijson::Value* v = globals.find("clear_thinking"); v && v->is_bool()) drop_thinking = v->as_bool();
  const int budget = effort_budget(globals.find("reasoning_effort"));

  // ---- the messages in the reference's shape --------------------------------
  std::vector<Msg> raw;
  for (size_t i = 0; i < messages->items().size(); ++i) {
    const minijson::Value& m = messages->items()[i];
    const std::string where = "messages[" + std::to_string(i) + "]";
    if (!m.is_object()) refuse(where + " must be an object");
    const minijson::Value* role = m.find("role");
    if (!role || !role->is_string()) refuse(where + ".role must be a string");
    Msg msg;
    msg.role = std::string(role->as_string());
    // Flash-1214 merges user and tool blocks before processing their
    // content, retaining a placeholder for unsupported part types.
    const bool blocks = msg.role == "user" || msg.role == "tool";
    Block b;
    const bool allow_images = literal && msg.role == "user" && (!out.tokenizer || out.image);
    msg.content = content_text(m.find("content"), where, literal && blocks, allow_images ? &b.images : nullptr);
    constexpr std::string_view image = Dsv41Prompt::kImage;
    if (literal && msg.content.find(image) != std::string::npos)
      refuse(where + ".content contains an image placeholder");
    if (blocks) {
      b.text = std::move(msg.content);
      b.tool_result = msg.role == "tool";
      if (const auto* id = m.find("tool_call_id"); b.tool_result && id && id->is_string())
        b.tool_use_id = std::string(id->as_string());
      msg.blocks.push_back(std::move(b));
      msg.has_blocks = true;
    } else if (msg.role == "assistant") {
      if (const minijson::Value* rc = m.find("reasoning_content"); rc && rc->is_string()) {
        msg.has_reasoning = true;
        msg.reasoning = std::string(rc->as_string());
        if (literal && msg.reasoning.find(image) != std::string::npos)
          refuse(where + ".reasoning_content contains an image placeholder");
      }
      if (const minijson::Value* calls = m.find("tool_calls"); calls && calls->is_array())
        for (size_t k = 0; k < calls->items().size(); ++k)
          msg.calls.push_back(parse_tool_call(calls->items()[k], where + ".tool_calls[" + std::to_string(k) + "]"));
    } else if (msg.role != "system") {
      refuse(where + ": unknown role '" + msg.role + "' (system, user, assistant, tool)");
    }
    raw.push_back(std::move(msg));
  }
  // The tools ride the first system message, or an empty one in front.
  if (tools) {
    if (raw[0].role == "system") {
      raw[0].tools = tools;
    } else {
      Msg sys;
      sys.role = "system";
      sys.tools = tools;
      raw.insert(raw.begin(), std::move(sys));
    }
  }

  // ---- merge_tool_messages ------------------------------------------------------
  std::vector<Msg> merged;
  for (Msg& m : raw) {
    if (m.role == "tool") {
      if (!merged.empty() && merged.back().role == "user" && merged.back().has_blocks) {
        merged.back().blocks.push_back(std::move(m.blocks[0]));
      } else {
        Msg u;
        u.role = "user";
        u.blocks.push_back(std::move(m.blocks[0]));
        u.has_blocks = true;
        merged.push_back(std::move(u));
      }
    } else if (m.role == "user") {
      if (!merged.empty() && merged.back().role == "user" && merged.back().has_blocks) {
        for (Block& b : m.blocks) merged.back().blocks.push_back(std::move(b));
      } else {
        merged.push_back(std::move(m));
      }
    } else {
      merged.push_back(std::move(m));
    }
  }
  // ---- sort_tool_results_by_call_order --------------------------------------------
  {
    std::vector<std::pair<std::string, int>> order;  // the last assistant's call ids
    for (Msg& m : merged) {
      if (m.role == "assistant" && !m.calls.empty()) {
        order.clear();
        for (size_t i = 0; i < m.calls.size(); ++i)
          if (!m.calls[i].id.empty()) order.emplace_back(m.calls[i].id, static_cast<int>(i));
      } else if (m.role == "user" && m.has_blocks) {
        std::vector<Block*> tool_blocks;
        for (Block& b : m.blocks)
          if (b.tool_result) tool_blocks.push_back(&b);
        if (tool_blocks.size() > 1 && !order.empty()) {
          std::vector<Block> sorted;
          for (Block* b : tool_blocks) sorted.push_back(*b);
          const auto rank = [&](const Block& b) {
            for (const auto& [id, idx] : order)
              if (id == b.tool_use_id) return idx;
            return 0;
          };
          std::stable_sort(sorted.begin(), sorted.end(), [&](const Block& a, const Block& b) { return rank(a) < rank(b); });
          size_t k = 0;
          for (Block& b : m.blocks)
            if (b.tool_result) b = sorted[k++];
        }
      }
    }
  }
  // ---- drop_thinking --------------------------------------------------------------
  bool any_tools = false;
  for (const Msg& m : merged)
    if (m.tools) any_tools = true;
  const bool effective_drop = drop_thinking && !any_tools;
  std::vector<Msg> msgs;
  if (thinking && effective_drop) {
    const int last_user = find_last_user_index(merged);
    for (size_t i = 0; i < merged.size(); ++i) {
      Msg& m = merged[i];
      if (m.role == "user" || m.role == "system" || m.role == "tool" || static_cast<int>(i) >= last_user) {
        msgs.push_back(std::move(m));
      } else if (m.role == "assistant") {
        m.has_reasoning = false;
        m.reasoning.clear();
        msgs.push_back(std::move(m));
      }
    }
  } else {
    msgs = std::move(merged);
  }

  // ---- render ---------------------------------------------------------------------
  const int last_user = find_last_user_index(msgs);
  out.control(Dsv41Prompt::kBos);
  for (size_t index = 0; index < msgs.size(); ++index) {
    const Msg& m = msgs[index];
    if (m.role == "system" || (index == 0 && thinking)) out.control(Dsv41Prompt::kSystem);
    if (index == 0 && thinking)
      out.text += "Reasoning Effort: " + std::to_string(budget) +
                  " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    if (m.role == "system") {
      out.text += m.content;
      if (m.tools) {
        out.text += "\n\n";
        render_tools(out, *m.tools);
      }
    } else if (m.role == "user") {
      out.control(Dsv41Prompt::kUser);
      bool first = true;
      for (const Block& b : m.blocks) {
        if (!first) out.text += "\n\n";
        first = false;
        if (b.tool_result) out.text += "<tool_result>";
        size_t begin = 0;
        for (const auto& part : b.images) {
          out.text.append(b.text, begin, part.offset - begin);
          begin = part.offset;
          out.control(Dsv41Prompt::kImage);
          if (out.tokenizer) {
            const int count = out.image(*part.url, part.field, out.ids.size() - 1);
            if (count <= 0) refuse("empty image span");
            out.ids.insert(out.ids.end(), count - 1, out.ids.back());
          }
        }
        out.text.append(b.text, begin);
        if (b.tool_result) out.text += "</tool_result>";
      }
    } else if (m.role == "assistant") {
      if (thinking && (!effective_drop || static_cast<int>(index) > last_user)) {
        out.assistant(m.reasoning);
        out.control(Dsv41Prompt::kThinkClose);
      }
      out.assistant(m.content);
      if (!m.calls.empty()) {
        out.text += "\n\n";
        out.dsml("calls>\n");
        for (const auto& call : m.calls) {
          render_call(out, call);
          out.text += "\n";
        }
        out.dsml("calls>", true);
      }
      out.control(Dsv41Prompt::kEos);
    } else {
      refuse("unknown role after preprocessing: " + m.role);
    }
    // The transition: the generation header after the last user (or a
    // mid-conversation system) message, or before an assistant message.
    const bool followed_by_other =
        index + 1 < msgs.size() && msgs[index + 1].role != "assistant";
    if (!followed_by_other && (m.role == "user" || (m.role == "system" && index > 0))) {
      out.control(Dsv41Prompt::kAssistant);
      const bool open = thinking && (!effective_drop || static_cast<int>(index) >= last_user);
      out.control(open ? Dsv41Prompt::kThinkOpen : Dsv41Prompt::kThinkClose);
    }
  }
}

}  // namespace

std::string Dsv41Prompt::render(const minijson::Value& globals, Encoding encoding) {
  Prompt out;
  build_prompt(out, globals, encoding);
  return std::move(out.text);
}

std::vector<int64_t> Dsv41Prompt::encode(const Tokenizer& tok, const minijson::Value& globals, Encoding encoding,
                                        const ImageHandler& image) {
  if (encoding == Encoding::kLegacy) return tok.encode(render(globals));
  Prompt out;
  out.tokenizer = &tok;
  out.image = image;
  build_prompt(out, globals, encoding);
  out.flush();
  return std::move(out.ids);
}

std::string Dsv41Prompt::qualified_tool_name(const minijson::Value& tool) { return qualified_tool_name_of(tool); }

}  // namespace dgpp::text
