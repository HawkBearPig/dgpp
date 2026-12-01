// Stateless, full-history Responses transport. All generation runs through the chat scheduler.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "loaders/minijson.hpp"
#include "serve/http_server.hpp"
#include "text/tool_parser.hpp"

namespace dgpp::serve {

struct ResponseToolName {
  std::string name, space;
};

struct ResponsesRequest {
  struct ToolUpdate {
    size_t message, first, count;
  };
  minijson::Value chat;
  bool compact = false;
  bool include_reasoning = false;
  std::vector<ToolUpdate> updates;
  std::map<std::string, ResponseToolName> tools;
  std::string response_fields = "{}";
  // Split normalized declarations into the template prefix, positioned
  // developer messages and the current catalog for the constrained decoder.
  minijson::Value position_tools(const minijson::Value& normalized, bool initial_system_only,
                                 minijson::Value& prefix, minijson::Value& messages,
                                 std::vector<std::string>& custom) const;
};
ResponsesRequest translate_responses(const minijson::Value& input);
// Qwen XML renders one initial system message and positional, unlabelled tool results.
void prepare_qwen_responses_history(std::vector<minijson::Value>& messages);

class ResponsesOutput {
 public:
  ResponsesOutput(std::string id, std::string model, int64_t created, ResponsesRequest& request);
  void begin(HttpResponseWriter& writer);
  void progress(HttpResponseWriter& writer);
  bool permits_call(const std::string& name, size_t previous_calls) const;
  void consume(HttpResponseWriter& writer, const text::ToolCallParser::Event& event);
  void finish(HttpResponseWriter& writer, bool incomplete, int input_tokens, int cached,
              int written, int output_tokens, int reasoning_tokens, const std::string& summary,
              bool called_tool);
  void fail(HttpResponseWriter& writer, std::string_view code, std::string_view message);
  const bool compact;

 private:
  void event(HttpResponseWriter&, std::string_view type, std::string fields);
  std::string response(std::string_view status, std::string_view usage = "null",
                       std::string_view error = "null") const;
  void close_text(HttpResponseWriter&, bool incomplete = false);
  void write_text(HttpResponseWriter&, bool reasoning, std::string delta);
  void complete_item(HttpResponseWriter&, std::string item);
  std::string id_, model_, response_fields_;
  int64_t created_, sequence_ = 0;
  std::map<std::string, ResponseToolName> tools_;
  bool parallel_, require_call_, include_reasoning_;
  std::vector<std::string> output_;
  enum class Part { none, message, reasoning } part_ = Part::none;
  std::string item_id_, text_, carry_;
};

}  // namespace dgpp::serve
