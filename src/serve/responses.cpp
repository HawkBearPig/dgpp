#include "serve/responses.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

#include "adapters/sha256.hpp"
#include "common/base64.hpp"
#include "serve/api_name.hpp"
#include "serve/json_out.hpp"
#include "serve/utf8.hpp"
#include "text/json_grammar.hpp"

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

std::string read_text(const Value& content, std::string_view kind,
                      std::string_view alternate = {}) {
  if (content.is_string()) return std::string(content.as_string());
  if (!content.is_array()) throw std::invalid_argument("expected text content");
  std::string out;
  for (const auto& part : content.items()) {
    const auto type = type_of(part);
    if (part.find("prompt_cache_breakpoint"))
      throw std::invalid_argument("explicit cache breakpoints are not supported");
    if (type != kind && (alternate.empty() || type != alternate))
      throw std::invalid_argument("unsupported text part: " + type);
    out += str(part, "text");
  }
  return out;
}

Value message(std::string_view role, std::string text) {
  return Value::make_object(
      {{"role", Value::make_string(role)}, {"content", Value::make_owned_string(std::move(text))}});
}

// Stable across requests, including replay without the original catalog.
// Reserve the alias prefix in the flat namespace as well.
std::string wire_name(const Value& name, std::string_view space) {
  if (!api_name_ok(&name)) throw std::invalid_argument("invalid tool name");
  const std::string bare(name.as_string());
  if (space.empty() && !bare.starts_with("dgpp_ns_")) return bare;
  const auto digest = adapters::sha256(std::string(space) + ":" + bare);
  return "dgpp_ns_" + std::string(space.substr(0, 12)) + "_" + bare.substr(0, 18) + "_" +
         digest.substr(0, 24);
}
void add_tools(const Value& list, std::string_view space, std::string_view ns_description,
               ResponsesRequest& result, Values& tools, std::set<std::string>& batch) {
  if (!list.is_array()) throw std::invalid_argument("tools must be an array");
  for (const auto& tool : list.items()) {
    const auto type = type_of(tool);
    if (type == "namespace" && space.empty()) {
      if (!api_name_ok(tool.find("name"))) throw std::invalid_argument("invalid tool namespace");
      add_tools(field(tool, "tools"), str(tool, "name"), str(tool, "description"), result, tools,
                batch);
      continue;
    }
    if (type != "function" && type != "custom")
      throw std::invalid_argument("unsupported Responses tool: " + type);
    const auto name = str(tool, "name");
    const auto wire = wire_name(field(tool, "name"), space);
    if (!batch.insert(wire).second) throw std::invalid_argument("duplicate tool: " + name);
    auto [it, inserted] = result.tools.emplace(wire, ResponseToolName{name, std::string(space)});
    if (!inserted && (it->second.space != space || it->second.name != name))
      throw std::invalid_argument("tool alias collision");
    if (result.tools.size() > 128) throw std::invalid_argument("at most 128 tools are supported");
    Members definition{{"name", Value::make_owned_string(wire)}};
    if (!space.empty()) {
      std::string description = std::string(space) + "." + name;
      if (!ns_description.empty()) description += " — " + std::string(ns_description);
      if (const auto* d = tool.find("description"); d && !d->is_null())
        description += "\n" + str(tool, "description");
      definition.push_back({"description", Value::make_owned_string(std::move(description))});
      ns_description = {};
    }
    for (const auto& m : tool.members()) {
      if (m.value.is_null()) continue;
      if (m.key == "defer_loading" && (!m.value.is_bool() || m.value.as_bool()))
        throw std::invalid_argument("deferred tool loading is not supported");
      if (m.key == "allowed_callers") {
        bool direct = false;
        if (!m.value.is_array()) throw std::invalid_argument("allowed_callers must be an array");
        for (const auto& caller : m.value.items()) {
          if (caller.as_string() == "direct") direct = true;
          else if (caller.as_string() != "programmatic")
            throw std::invalid_argument("unknown tool caller");
        }
        if (!direct) throw std::invalid_argument("this server requires tools to allow direct calls");
      }
      if (m.key == "parameters" && !m.value.is_object())
        throw std::invalid_argument("parameters must be an object");
      if (m.key == "strict" && !m.value.is_bool())
        throw std::invalid_argument("strict must be a boolean");
      if (m.key == "description" && !m.value.is_string())
        throw std::invalid_argument("description must be a string");
      if (m.key == "parameters" || m.key == "strict" || (m.key == "description" && space.empty()))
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

void add_batch(const Value& list, ResponsesRequest& result, Values& tools) {
  std::set<std::string> batch;
  add_tools(list, "", "", result, tools, batch);
}

std::string call_name(const Value& item) {
  const auto* space = item.find("namespace");
  if (space && !space->is_null() && !api_name_ok(space))
    throw std::invalid_argument("invalid tool namespace");
  return wire_name(field(item, "name"), space ? space->as_string() : std::string_view{});
}
constexpr std::string_view checkpoint_prefix = "dgpp-c1:";
constexpr std::string_view reasoning_prefix = "dgpp-r1:";
std::string unpack(std::string_view blob, std::string_view prefix) {
  if (!blob.starts_with(prefix))
    throw std::invalid_argument("unrecognized checkpoint or reasoning envelope");
  auto text = decode_base64(blob.substr(prefix.size()), 16 * 1024 * 1024);
  if (!valid_utf8(text)) throw std::invalid_argument("invalid UTF-8 in replay envelope");
  return text;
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

void prepare_qwen_responses_history(Values& messages) {
  const auto first_turn = std::find_if(messages.begin(), messages.end(), [](const Value& entry) {
    return entry.at("role").as_string() != "system";
  });
  if (first_turn - messages.begin() > 1) {
    std::string instructions;
    for (auto it = messages.begin(); it != first_turn; ++it) {
      if (!instructions.empty()) instructions += "\n\n";
      instructions += it->at("content").as_string();
    }
    messages.front() = message("system", std::move(instructions));
    messages.erase(messages.begin() + 1, first_turn);
  }

  struct Call {
    size_t turn, index;
    const Value& function;
  };
  std::map<std::string_view, Call> pending;
  for (size_t i = 0; i < messages.size();) {
    if (const auto* calls = messages[i].find("tool_calls")) {
      for (size_t j = 0; j < calls->items().size(); ++j) {
        const auto& call = calls->items()[j];
        const auto id = call.at("id").as_string();
        if (id.empty() || !pending.emplace(id, Call{i, j, call.at("function")}).second)
          throw std::invalid_argument("tool calls must have distinct, nonempty call IDs");
      }
    }
    if (messages[i].at("role").as_string() != "tool") {
      ++i;
      continue;
    }
    const size_t first = i;
    std::vector<std::pair<Call, Value>> results;
    while (i < messages.size() && messages[i].at("role").as_string() == "tool") {
      auto call = pending.extract(messages[i].at("tool_call_id").as_string());
      if (call.empty()) throw std::invalid_argument("tool output needs a matching unanswered call_id");
      results.emplace_back(call.mapped(), std::move(messages[i++]));
    }
    // A complete parallel batch has a native positional representation.
    // For partial or interleaved results, identify each invocation explicitly.
    const auto* previous_calls = first ? messages[first - 1].find("tool_calls") : nullptr;
    const bool complete = previous_calls && previous_calls->items().size() == results.size() &&
        std::all_of(results.begin(), results.end(), [first](const auto& result) {
          return result.first.turn + 1 == first;
        });
    for (size_t j = 0; j < results.size(); ++j) {
      auto& [call, result] = results[j];
      if (complete) {
        messages[first + call.index] = std::move(result);
      } else {
        auto content = "Result for tool call " + std::to_string(call.index + 1) + " in message " +
                       std::to_string(call.turn + 1) + " " + text::json_text_of(call.function) +
                       ":\n" + std::string(result.at("content").as_string());
        messages[first + j] = Value::make_object({
            {"role", Value::make_string("tool")}, {"tool_call_id", result.at("tool_call_id")},
            {"content", Value::make_owned_string(std::move(content))}});
      }
    }
  }
}

Value ResponsesRequest::position_tools(const Value& normalized, bool initial_system_only,
                                       Value& prefix, Value& messages,
                                       std::vector<std::string>& custom) const {
  const auto& entries = normalized.items();
  prefix = Value::make_array(Values(entries.begin(), entries.begin() + updates.front().first));
  Values history = chat.at("messages").items();
  const auto first_turn = std::find_if(history.begin(), history.end(), [](const Value& entry) {
    const auto role = entry.at("role").as_string();
    return role != "developer" && role != "system";
  });
  const size_t leading_instructions = first_turn - history.begin();
  for (const auto& update : updates) {
    const auto begin = entries.begin() + update.first;
    const auto group = Value::make_array(Values(begin, begin + update.count));
    // Qwen XML templates only accept system instructions at the start. The
    // server has already validated the developer role and owns this catalog.
    const auto role = initial_system_only && update.message >= leading_instructions ? "user" : "developer";
    history.at(update.message) = message(
        role, "Additional client tools available from this point:\n" + text::json_text_of(group));
  }
  messages = Value::make_array(std::move(history));

  // A later batch may replace a schema. Keep every declaration in the
  // transcript, but arm the grammar and parser with its latest version.
  std::map<std::string_view, size_t> latest;
  for (size_t i = 0; i < entries.size(); ++i)
    latest[entries[i].at("function").at("name").as_string()] = i;
  Values active;
  custom.clear();
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto name = entries[i].at("function").at("name").as_string();
    if (latest.at(name) != i) continue;
    active.push_back(entries[i]);
    if (type_of(chat.at("tools").items()[i]) == "custom") custom.emplace_back(name);
  }
  return Value::make_array(std::move(active));
}

ResponsesRequest translate_responses(const Value& in) {
  ResponsesRequest result;
  Members chat;
  if (!in.is_object()) throw std::invalid_argument("expected a Responses object");
  std::set<std::string> keys;
  for (const auto& m : in.members()) {
    if (!keys.insert(m.key).second) throw std::invalid_argument("duplicate parameter: " + m.key);
    if (m.key == "model" || m.key == "stream" || m.key == "temperature" || m.key == "top_p" ||
        m.key == "prompt_cache_key" || m.key == "prompt_cache_options" ||
        m.key == "prompt_cache_retention" || m.key == "prefix_cache" || m.key == "metadata" ||
        m.key == "parallel_tool_calls")
      chat.push_back(m);
  }
  if (!in.find("stream") || !in.at("stream").as_bool())
    throw std::invalid_argument("stream:true is required");
  if (const auto* include = in.find("include"); include && !include->is_null()) {
    if (!include->is_array()) throw std::invalid_argument("include must be an array");
    for (const auto& item : include->items()) {
      if (item.as_string() != "reasoning.encrypted_content")
        throw std::invalid_argument("only reasoning.encrypted_content is supported in include");
      result.include_reasoning = true;
    }
  }
  if (const auto* top = in.find("top_logprobs"); top && !top->is_null())
    throw std::invalid_argument("top_logprobs is not supported on Responses");
  for (const char* key : {"previous_response_id", "conversation", "context_management"})
    if (const auto* v = in.find(key); v && !v->is_null())
      throw std::invalid_argument(std::string(key) + " requires server-side history");
  for (const char* key : {"store", "background"})
    if (const auto* v = in.find(key); v && !v->is_null() && (!v->is_bool() || v->as_bool()))
      throw std::invalid_argument(std::string(key) + " must be false");
  if (const auto* reasoning = in.find("reasoning"); reasoning && !reasoning->is_null()) {
    if (!reasoning->is_object()) throw std::invalid_argument("reasoning must be an object");
    for (auto key : {"summary", "generate_summary"})
      if (const auto* s = reasoning->find(key); s && !s->is_null())
        throw std::invalid_argument("reasoning summaries are not supported by this engine");
    if (const auto* effort = reasoning->find("effort"))
      chat.push_back({"reasoning_effort", *effort});
  }
  const auto& input = field(in, "input");
  result.compact = input.is_array() && !input.items().empty() &&
                   type_of(input.items().back()) == "compaction_trigger";
  Values tools, messages;
  if (const auto* tools_field = in.find("tools"); tools_field && !tools_field->is_null())
    add_batch(*tools_field, result, tools);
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
        answer = read_text(content, "output_text", "input_text");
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
      const auto name = call_name(item);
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
      if (str(item, "role") != "developer")
        throw std::invalid_argument("additional_tools requires role developer");
      const size_t first = tools.size();
      add_batch(field(item, "tools"), result, tools);
      if (tools.size() != first) {
        flush();
        result.updates.push_back({messages.size(), first, tools.size() - first});
        // Filled with the normalized schemas after the chat tool parser has
        // applied custom-tool wrapping and checked the active grammar.
        messages.push_back(message("developer", ""));
      }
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
        chat.push_back({"tool_choice",
                        Value::make_object(
                            {{"type", Value::make_owned_string(type)},
                             {type, Value::make_object({{"name", Value::make_owned_string(
                                                                     call_name(*choice))}})}})});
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
  const auto* choice = in.find("tool_choice");
  const auto* public_tools = in.find("tools");
  const auto* parallel = in.find("parallel_tool_calls");
  Members settings{
      {"parallel_tool_calls", parallel ? *parallel : Value::make_bool(true)},
      {"tools", public_tools && !public_tools->is_null() ? *public_tools : Value::make_array({})},
      {"tool_choice", result.compact                 ? Value::make_string("none")
                      : choice && !choice->is_null() ? *choice
                                                     : Value::make_string("auto")},
      {"store", Value::make_bool(false)}};
  for (const char* key : {"instructions", "max_output_tokens", "metadata", "temperature", "top_p",
                          "prompt_cache_key"})
    if (const auto* v = in.find(key)) settings.push_back({key, *v});
  result.response_fields = text::json_text_of(Value::make_object(std::move(settings)));
  return result;
}

ResponsesOutput::ResponsesOutput(std::string id, std::string model, int64_t created,
                                 ResponsesRequest& request)
    : compact(request.compact),
      id_(std::move(id)),
      model_(std::move(model)),
      response_fields_(std::move(request.response_fields)),
      created_(created),
      tools_(std::move(request.tools)),
      parallel_(!request.chat.find("parallel_tool_calls") || request.chat.at("parallel_tool_calls").as_bool()),
      require_call_(false),
      include_reasoning_(request.include_reasoning) {
  // The parser also recognizes model-generated markup on unmasked engines.
  // Keep only tools that can actually be dispatched for this request.
  if (const auto* choice = request.chat.find("tool_choice")) {
    if (choice->is_object()) {
      const auto name = choice->at(type_of(*choice)).at("name").as_string();
      std::erase_if(tools_, [&](const auto& tool) { return tool.first != name; });
      require_call_ = true;
    } else if (choice->as_string() == "none") {
      tools_.clear();
    } else {
      require_call_ = choice->as_string() == "required";
    }
  }
  response_fields_.pop_back();  // append the current state to these request settings in each event
}

bool ResponsesOutput::permits_call(const std::string& name, size_t previous_calls) const {
  return tools_.contains(name) && (parallel_ || previous_calls == 0);
}

std::string ResponsesOutput::response(std::string_view status, std::string_view usage,
                                      std::string_view error) const {
  return response_fields_ + ",\"id\":" + json_string(id_) +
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
  if (delta.empty()) return;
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
    if (!reasoning)
      event(w, "response.content_part.added",
            fields + ",\"item_id\":" + json_string(item_id_) +
                ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\","
                "\"annotations\":[]}");
  }
  if (reasoning && !include_reasoning_) return;
  carry_utf8(&delta, &carry_);
  if (delta.empty()) return;
  text_ += delta;
  if (!reasoning)
    event(w, "response.output_text.delta",
          "\"item_id\":" + json_string(item_id_) + ",\"output_index\":" + json_int(output_.size()) +
              ",\"content_index\":0,\"logprobs\":[],\"delta\":" + json_string(delta));
}

void ResponsesOutput::close_text(HttpResponseWriter& w, bool incomplete) {
  if (part_ == Part::none) return;
  const bool reasoning = part_ == Part::reasoning;
  if (!carry_.empty()) write_text(w, reasoning, finish_utf8(&carry_));
  auto item = "{\"id\":" + json_string(item_id_) +
              ",\"status\":" + json_string(incomplete ? "incomplete" : "completed");
  if (reasoning) {
    item += ",\"type\":\"reasoning\",\"summary\":[]";
    if (include_reasoning_)
      item += ",\"encrypted_content\":" + json_string(std::string(reasoning_prefix) + encode_base64(text_));
  } else {
    const auto fields = "\"item_id\":" + json_string(item_id_) +
                        ",\"output_index\":" + json_int(output_.size()) + ",\"content_index\":0";
    const auto text = json_string(text_);
    const auto part = "{\"type\":\"output_text\",\"annotations\":[],\"text\":" + text + "}";
    event(w, "response.output_text.done", fields + ",\"logprobs\":[],\"text\":" + text);
    event(w, "response.content_part.done", fields + ",\"part\":" + part);
    item += ",\"type\":\"message\",\"role\":\"assistant\",\"content\":[" + part + "]";
  }
  complete_item(w, item + "}");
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
    const auto& name = tools_.at(ev.call.name);
    const auto kind = ev.call.custom ? "custom_tool_call" : "function_call";
    const auto field = ev.call.custom ? "input" : "arguments";
    const std::string type =
        ev.call.custom ? "response.custom_tool_call_input" : "response.function_call_arguments";
    auto head = "{\"type\":" + json_string(kind) + ",\"id\":" + json_string(item_id) +
                ",\"call_id\":" + json_string(call_id) + ",\"name\":" + json_string(name.name);
    if (!name.space.empty()) head += ",\"namespace\":" + json_string(name.space);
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
  close_text(w, true);
  const auto error_code = code == "overloaded" ? "rate_limit_exceeded" : "server_error";
  event(w, "response.failed",
        "\"response\":" +
            response("failed", "null",
                     "{\"code\":" + json_string(error_code) + ",\"type\":" + json_string(code) +
                         ",\"message\":" + json_string(message) + "}"));
  w.end_stream();
}
void ResponsesOutput::finish(HttpResponseWriter& w, bool incomplete, int input_tokens, int cached,
                             int written, int output_tokens, int reasoning_tokens,
                             const std::string& summary, bool called_tool) {
  if (require_call_ && !incomplete && !called_tool) {
    fail(w, "invalid_tool_output", "The model finished without a required tool call");
    return;
  }
  close_text(w, incomplete);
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
      ",\"cache_write_tokens\":" + json_int(written) +
      "},\"output_tokens\":" + json_int(output_tokens) +
      ",\"output_tokens_details\":{\"reasoning_tokens\":" + json_int(reasoning_tokens) +
      "},\"total_tokens\":" + json_int(static_cast<int64_t>(input_tokens) + output_tokens) + "}";
  event(w, incomplete ? "response.incomplete" : "response.completed",
        "\"response\":" + response(incomplete ? "incomplete" : "completed", usage));
  w.end_stream();
}
}  // namespace dgpp::serve
