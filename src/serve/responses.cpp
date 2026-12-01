#include "serve/responses.hpp"

#include <set>
#include <stdexcept>

#include "common/base64.hpp"
#include "serve/json_out.hpp"
#include "serve/utf8.hpp"

namespace dgpp::serve {
namespace {
using minijson::Member;
using minijson::Value;
using Members = std::vector<Member>;
using Values = std::vector<Value>;

const Value& field(const Value& v, const char* name) {
  const auto* f = v.find(name);
  if (!f) throw std::invalid_argument(std::string("missing ") + name);
  return *f;
}
std::string str(const Value& v, const char* name) {
  const auto& f = field(v, name);
  if (!f.is_string()) throw std::invalid_argument(std::string(name) + " must be a string");
  return std::string(f.as_string());
}
std::string type_of(const Value& v) {
  return v.find("type") ? str(v, "type") : "";
}

std::string read_text(const Value& content, std::string_view kind) {
  if (content.is_string()) return std::string(content.as_string());
  if (!content.is_array()) throw std::invalid_argument("expected text content");
  std::string out;
  for (const auto& part : content.items()) {
    const auto type = type_of(part);
    if (type != kind) throw std::invalid_argument("unsupported text part: " + type);
    out += str(part, "text");
  }
  return out;
}

Value message(std::string_view role, std::string text) {
  return Value::make_object(
      {{"role", Value::make_string(role)}, {"content", Value::make_owned_string(std::move(text))}});
}

// Keep namespace identity even when two namespaces declare the same bare tool name.
// The ordinary chat parser understands these flat wire names on every supported model.
std::string wire_name(std::string_view name, std::string_view space) {
  return space.empty() ? std::string(name) : std::string(space) + "__" + std::string(name);
}
void add_tools(const Value& list, std::string_view space, ResponsesRequest& result, Values& tools) {
  if (!list.is_array()) throw std::invalid_argument("tools must be an array");
  for (const auto& tool : list.items()) {
    const auto type = type_of(tool);
    if (type == "namespace" && space.empty()) {
      const auto ns = str(tool, "name");
      if (ns.empty()) throw std::invalid_argument("empty tool namespace");
      add_tools(field(tool, "tools"), ns, result, tools);
      continue;
    }
    if (type != "function" && type != "custom")
      throw std::invalid_argument("unsupported Responses tool: " + type);
    const auto name = str(tool, "name");
    const auto wire = wire_name(name, space);
    if (!result.tools.emplace(wire, ResponseToolName{name, std::string(space)}).second)
      throw std::invalid_argument("duplicate or colliding tool name: " + wire);
    Members definition{{"name", Value::make_owned_string(wire)}};
    for (const auto& m : tool.members()) {
      if (m.key == "parameters" || m.key == "strict" || m.key == "description")
        definition.push_back(m);
      if (m.key == "format" && type == "custom") {
        if (type_of(m.value) == "grammar") {
          definition.push_back(
              {"format", Value::make_object(
                             {{"type", Value::make_string("grammar")},
                              {"grammar", Value::make_object(
                                              {{"syntax", field(m.value, "syntax")},
                                               {"definition", field(m.value, "definition")}})}})});
        } else
          definition.push_back(m);
      }
    }
    tools.push_back(Value::make_object({{"type", Value::make_owned_string(type)},
                                        {type, Value::make_object(std::move(definition))}}));
  }
}
constexpr std::string_view checkpoint_prefix = "dgpp-c1:";
constexpr std::string_view reasoning_prefix = "dgpp-r1:";
std::string unpack(std::string_view blob, std::string_view prefix) {
  if (!blob.starts_with(prefix))
    throw std::invalid_argument("unrecognized checkpoint or reasoning envelope");
  return decode_base64(blob.substr(prefix.size()), 16 * 1024 * 1024);
}

std::string output_array(const std::vector<std::string>& items) {
  std::string out = "[";
  for (const auto& item : items) {
    if (out.size() > 1) out += ',';
    out += item;
  }
  return out + "]";
}
}  // namespace

ResponsesRequest translate_responses(const Value& in) {
  ResponsesRequest result;
  Members chat;
  if (!in.is_object()) throw std::invalid_argument("expected a Responses object");
  std::set<std::string> keys;
  for (const auto& m : in.members()) {
    if (!keys.insert(m.key).second) throw std::invalid_argument("duplicate parameter: " + m.key);
    if (m.key == "model" || m.key == "stream" || m.key == "temperature" || m.key == "top_p" ||
        m.key == "prompt_cache_key" || m.key == "metadata" || m.key == "parallel_tool_calls")
      chat.push_back(m);
  }
  if (!in.find("stream") || !in.at("stream").as_bool())
    throw std::invalid_argument("stream:true is required");
  for (const char* key : {"previous_response_id", "conversation", "context_management"})
    if (const auto* v = in.find(key); v && !v->is_null())
      throw std::invalid_argument(std::string(key) + " requires server-side history");
  for (const char* key : {"store", "background"})
    if (const auto* v = in.find(key); v && !v->is_null() && (!v->is_bool() || v->as_bool()))
      throw std::invalid_argument(std::string(key) + " must be false");
  if (const auto* reasoning = in.find("reasoning"); reasoning && reasoning->find("effort"))
    chat.push_back({"reasoning_effort", reasoning->at("effort")});
  const auto& input = field(in, "input");
  result.compact = input.is_array() && !input.items().empty() &&
                   type_of(input.items().back()) == "compaction_trigger";
  Values tools, messages;
  if (const auto* tools_field = in.find("tools")) add_tools(*tools_field, "", result, tools);
  if (const auto* value = in.find("instructions"); value && !value->is_null()) {
    auto instructions = str(in, "instructions");
    if (!instructions.empty()) messages.push_back(message("system", std::move(instructions)));
  }
  std::string reasoning, answer;
  bool assistant = false;
  Values calls;
  auto flush = [&] {
    if (!assistant) return;
    Members m{{"role", Value::make_string("assistant")},
              {"content", Value::make_owned_string(std::move(answer))}};
    if (!reasoning.empty())
      m.push_back({"reasoning_content", Value::make_owned_string(std::move(reasoning))});
    if (!calls.empty()) m.push_back({"tool_calls", Value::make_array(std::move(calls))});
    messages.push_back(Value::make_object(std::move(m)));
    assistant = false;
    answer.clear();
    reasoning.clear();
    calls.clear();
  };
  if (input.is_string())
    messages.push_back(message("user", std::string(input.as_string())));
  else if (!input.is_array())
    throw std::invalid_argument("input must be text or an array");
  for (const auto& item : input.items()) {
    const auto type = type_of(item);
    if (type == "message" || (type.empty() && item.find("role"))) {
      const auto role = str(item, "role");
      const auto& content = field(item, "content");
      if (role == "assistant") {
        if (!answer.empty() || !calls.empty()) flush();
        assistant = true;
        answer = read_text(content, "output_text");
      } else {
        flush();
        if (role != "user" && role != "system" && role != "developer")
          throw std::invalid_argument("invalid message role");
        messages.push_back(Value::make_object(
            {{"role", item.at("role")},
             {"content", Value::make_owned_string(read_text(content, "input_text"))}}));
      }
    } else if (type == "reasoning") {
      flush();
      assistant = true;
      if (const auto* b = item.find("encrypted_content"); b && !b->is_null())
        reasoning = unpack(str(item, "encrypted_content"), reasoning_prefix);
      else if (const auto* c = item.find("content"); c && !c->is_null() && !c->items().empty())
        reasoning = read_text(*c, "reasoning_text");
      else if (const auto* s = item.find("summary"))
        reasoning = read_text(*s, "summary_text");
    } else if (type == "function_call" || type == "custom_tool_call") {
      assistant = true;
      const bool custom = type == "custom_tool_call";
      const auto ns =
          item.find("namespace") && !item.at("namespace").is_null() ? str(item, "namespace") : "";
      const auto name = wire_name(str(item, "name"), ns);
      calls.push_back(Value::make_object(
          {{"id", Value::make_owned_string(str(item, "call_id"))},
           {"type", Value::make_string(custom ? "custom" : "function")},
           {custom ? "custom" : "function",
            Value::make_object(
                {{"name", Value::make_owned_string(name)},
                 {custom ? "input" : "arguments",
                  Value::make_owned_string(str(item, custom ? "input" : "arguments"))}})}}));
    } else if (type == "function_call_output" || type == "custom_tool_call_output") {
      flush();
      messages.push_back(Value::make_object(
          {{"role", Value::make_string("tool")},
           {"tool_call_id", Value::make_owned_string(str(item, "call_id"))},
           {"content", Value::make_owned_string(read_text(field(item, "output"), "input_text"))}}));
    } else if (type == "compaction") {
      flush();
      auto summary = unpack(str(item, "encrypted_content"), checkpoint_prefix);
      messages.push_back(
          message("user", "Conversation handoff from the preceding context window:\n" + summary));
    } else if (type == "compaction_trigger" && &item == &input.items().back()) {
      flush();
      messages.push_back(
          message("user",
                  "Summarize this conversation for the next turn. Preserve the details needed "
                  "to continue and return only the summary."));
    } else if (type == "additional_tools") {
      add_tools(field(item, "tools"), "", result, tools);
    } else
      throw std::invalid_argument("unsupported Responses input item: " + type);
  }
  flush();
  if (!tools.empty()) chat.push_back({"tools", Value::make_array(std::move(tools))});
  if (result.compact && !result.tools.empty())
    chat.push_back({"tool_choice", Value::make_string("none")});
  if (!result.compact) {
    if (const auto* choice = in.find("tool_choice"); choice && !choice->is_null()) {
      if (choice->is_object()) {
        const auto type = type_of(*choice);
        if (type != "function" && type != "custom")
          throw std::invalid_argument("unsupported tool_choice");
        chat.push_back(
            {"tool_choice",
             Value::make_object({{"type", Value::make_owned_string(type)},
                                 {type, Value::make_object({{"name", Value::make_owned_string(str(
                                                                         *choice, "name"))}})}})});
      } else if (!result.tools.empty() || choice->as_string() != "auto")
        chat.push_back({"tool_choice", *choice});
    }
    if (const auto* t = in.find("text");
        t && t->find("format") && type_of(t->at("format")) != "text")
      throw std::invalid_argument("only plain text Responses output is supported");
  }
  if (const auto* cap = in.find("max_output_tokens"); cap && !cap->is_null())
    chat.push_back({"max_completion_tokens", *cap});
  chat.push_back({"messages", Value::make_array(std::move(messages))});
  result.chat = Value::make_object(std::move(chat));
  return result;
}

ResponsesOutput::ResponsesOutput(std::string id, std::string model, int64_t created,
                                 ResponsesRequest& request)
    : compact(request.compact),
      id_(std::move(id)),
      model_(std::move(model)),
      created_(created),
      tools_(std::move(request.tools)) {}

std::string ResponsesOutput::response(std::string_view status, std::string_view usage,
                                      std::string_view error) const {
  return "{\"id\":" + json_string(id_) +
         ",\"object\":\"response\",\"created_at\":" + json_int(created_) +
         ",\"model\":" + json_string(model_) + ",\"status\":" + json_string(status) +
         ",\"output\":" + output_array(output_) + ",\"usage\":" + std::string(usage) +
         ",\"error\":" + std::string(error) + ",\"incomplete_details\":" +
         (status == "incomplete" ? "{\"reason\":\"max_output_tokens\"}" : "null") + "}";
}
void ResponsesOutput::event(HttpResponseWriter& w, std::string_view type, std::string fields) {
  w.write_event("{\"type\":" + json_string(type) + ",\"sequence_number\":" + json_int(sequence_++) +
                    "," + fields + "}",
                type);
}
void ResponsesOutput::begin(HttpResponseWriter& w) {
  event(w, "response.created", "\"response\":" + response("in_progress"));
}
void ResponsesOutput::progress(HttpResponseWriter& w) {
  event(w, "response.in_progress", "\"response\":" + response("in_progress"));
}
void ResponsesOutput::complete_item(HttpResponseWriter& w, std::string item) {
  event(w, "response.output_item.done",
        "\"output_index\":" + json_int(output_.size()) + ",\"item\":" + item);
  output_.push_back(std::move(item));
}

void ResponsesOutput::write_text(HttpResponseWriter& w, bool reasoning, std::string delta) {
  const auto next = reasoning ? Part::reasoning : Part::message;
  if (part_ != next) {
    close_text(w);
    part_ = next;
    item_id_ = (reasoning ? "rs_" : "msg_") + id_ + "_" + json_int(output_.size());
    const std::string item = "\"id\":" + json_string(item_id_) + ",\"status\":\"in_progress\",";
    const std::string fields = "\"output_index\":" + json_int(output_.size());
    event(w, "response.output_item.added",
          fields + ",\"item\":{" + item +
              (reasoning ? "\"type\":\"reasoning\",\"summary\":[]}"
                         : "\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}"));
    event(w, reasoning ? "response.reasoning_summary_part.added" : "response.content_part.added",
          fields + ",\"item_id\":" + json_string(item_id_) +
              (reasoning ? ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}"
                         : ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\","
                           "\"annotations\":[]}"));
  }
  carry_utf8(&delta, &carry_);
  if (delta.empty()) return;
  text_ += delta;
  event(w, reasoning ? "response.reasoning_summary_text.delta" : "response.output_text.delta",
        "\"item_id\":" + json_string(item_id_) + ",\"output_index\":" + json_int(output_.size()) +
            (reasoning ? ",\"summary_index\":0" : ",\"content_index\":0") +
            ",\"delta\":" + json_string(delta));
}
void ResponsesOutput::close_text(HttpResponseWriter& w) {
  if (part_ == Part::none) return;
  const bool reasoning = part_ == Part::reasoning;
  if (!carry_.empty()) write_text(w, reasoning, finish_utf8(&carry_));
  const auto fields = "\"item_id\":" + json_string(item_id_) +
                      ",\"output_index\":" + json_int(output_.size()) +
                      (reasoning ? ",\"summary_index\":0" : ",\"content_index\":0");
  const std::string text = json_string(text_);
  event(w, reasoning ? "response.reasoning_summary_text.done" : "response.output_text.done",
        fields + ",\"text\":" + text);
  const auto part = reasoning
                        ? "{\"type\":\"summary_text\",\"text\":" + text + "}"
                        : "{\"type\":\"output_text\",\"annotations\":[],\"text\":" + text + "}";
  event(w, reasoning ? "response.reasoning_summary_part.done" : "response.content_part.done",
        fields + ",\"part\":" + part);
  const auto identity = "\"id\":" + json_string(item_id_) + ",\"status\":\"completed\",";
  complete_item(
      w,
      "{" + identity +
          (reasoning ? "\"type\":\"reasoning\",\"encrypted_content\":" +
                           json_string(std::string(reasoning_prefix) + encode_base64(text_)) +
                           ",\"summary\":[" + part + "]}"
                     : "\"type\":\"message\",\"role\":\"assistant\",\"content\":[" + part + "]}"));
  text_.clear();
  part_ = Part::none;
}

void ResponsesOutput::consume(HttpResponseWriter& w, const text::ToolCallParser::Event& ev) {
  if (compact) return;
  using K = text::ToolCallParser::Event::Kind;
  if (ev.kind == K::kReasoning || ev.kind == K::kContent) {
    write_text(w, ev.kind == K::kReasoning, ev.text);
  } else if (ev.kind == K::kToolCall) {
    close_text(w);
    const auto index = json_int(output_.size());
    const auto item_id = (ev.call.custom ? "ctc_" : "fc_") + id_ + "_" + index;
    const auto call_id = "call_" + id_ + "_" + index;
    const auto name = tools_.find(ev.call.name);
    const auto kind = ev.call.custom ? "custom_tool_call" : "function_call";
    const auto field = ev.call.custom ? "input" : "arguments";
    const std::string type =
        ev.call.custom ? "response.custom_tool_call_input" : "response.function_call_arguments";
    auto head = "{\"type\":" + json_string(kind) + ",\"id\":" + json_string(item_id) +
                ",\"call_id\":" + json_string(call_id) +
                ",\"name\":" + json_string(name == tools_.end() ? ev.call.name : name->second.name);
    if (name != tools_.end() && !name->second.space.empty())
      head += ",\"namespace\":" + json_string(name->second.space);
    std::string args = ev.call.arguments;
    sanitize_utf8(&args);
    const auto fields = "\"output_index\":" + index + ",\"item_id\":" + json_string(item_id);
    event(w, "response.output_item.added",
          "\"output_index\":" + index + ",\"item\":" + head + ",\"status\":\"in_progress\"," +
              json_string(field) + ":\"\"}");
    event(w, type + ".delta", fields + ",\"delta\":" + json_string(args));
    event(w, type + ".done", fields + "," + json_string(field) + ":" + json_string(args));
    complete_item(w, head + ",\"status\":\"completed\"," + json_string(field) + ":" +
                         json_string(args) + "}");
  }
}
void ResponsesOutput::fail(HttpResponseWriter& w, std::string_view code, std::string_view message) {
  event(w, "response.failed",
        "\"response\":" + response("failed", "null",
                                   "{\"code\":" + json_string(code) +
                                       ",\"message\":" + json_string(message) + "}"));
  w.end_stream();
}
void ResponsesOutput::finish(HttpResponseWriter& w, bool incomplete, int input_tokens, int cached,
                             int output_tokens, int reasoning_tokens, const std::string& summary,
                             bool called_tool) {
  close_text(w);
  if (compact && !incomplete) {
    if (called_tool || summary.find_first_not_of(" \t\n\r") == std::string::npos) {
      fail(w, "invalid_compaction", "The model did not produce a complete text handoff");
      return;
    }
    std::string clean = summary;
    sanitize_utf8(&clean);
    std::string item = "{\"type\":\"compaction\",\"id\":" + json_string("cmp_" + id_) +
                       ",\"encrypted_content\":" +
                       json_string(std::string(checkpoint_prefix) + encode_base64(clean)) + "}";
    event(w, "response.output_item.added", "\"output_index\":0,\"item\":" + item);
    complete_item(w, std::move(item));
  }
  auto usage =
      "{\"input_tokens\":" + json_int(input_tokens) +
      ",\"input_tokens_details\":{\"cached_tokens\":" + json_int(cached) +
      "},\"output_tokens\":" + json_int(output_tokens) +
      ",\"output_tokens_details\":{\"reasoning_tokens\":" + json_int(reasoning_tokens) +
      "},\"total_tokens\":" + json_int(static_cast<int64_t>(input_tokens) + output_tokens) + "}";
  event(w, incomplete ? "response.incomplete" : "response.completed",
        "\"response\":" + response(incomplete ? "incomplete" : "completed", usage));
  w.end_stream();
}
}  // namespace dgpp::serve
