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
  minijson::Value chat;
  bool compact = false;
  std::map<std::string, ResponseToolName> tools;
};
ResponsesRequest translate_responses(const minijson::Value& input);

class ResponsesOutput {
 public:
  ResponsesOutput(std::string id, std::string model, int64_t created, ResponsesRequest& request);
  void begin(HttpResponseWriter& writer);
  void progress(HttpResponseWriter& writer);
  void consume(HttpResponseWriter& writer, const text::ToolCallParser::Event& event);
  void finish(HttpResponseWriter& writer, bool incomplete, int input_tokens, int cached,
              int output_tokens, int reasoning_tokens, const std::string& summary,
              bool called_tool);
  void fail(HttpResponseWriter& writer, std::string_view code, std::string_view message);
  const bool compact;

 private:
  void event(HttpResponseWriter&, std::string_view type, std::string fields);
  std::string response(std::string_view status, std::string_view usage = "null",
                       std::string_view error = "null") const;
  void close_text(HttpResponseWriter&);
  void write_text(HttpResponseWriter&, bool reasoning, std::string delta);
  void complete_item(HttpResponseWriter&, std::string item);
  std::string id_, model_;
  int64_t created_, sequence_ = 0;
  std::map<std::string, ResponseToolName> tools_;
  std::vector<std::string> output_;
  enum class Part { none, message, reasoning } part_ = Part::none;
  std::string item_id_, text_, carry_;
};

}  // namespace dgpp::serve
