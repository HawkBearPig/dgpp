#pragma once
// The JSON schema of a tool call whose body is one JSON object,
//
//   {"name": NAME, ARGS: {...}}
//
// built from the request's tools. Two reply formats write a call that way:
// Inkling 2's typed call block (ARGS is "args") and the control-token block
// of the JSON call format (ARGS is "arguments", Amazon Ergo). The JSON schema
// machine runs the body under this schema, so a call names a callable tool
// and its arguments follow that tool's parameters.
//
// A tool reaches the grammar as a GrammarTool record whose arguments each
// carry a self-contained schema: the tool's whole parameters object under
// "$defs" and a "$ref" to the one property (tool_grammar.cpp
// argument_schema). The call schema hoists those definitions to its own
// root, one set a tool under names of its own, and points every property at
// them, so a property is typed exactly as it would be alone. The key set
// follows the tool record: the declared names unless the definition opened
// it, and every required name must be present.
//
// One tool gives its call object. Several give an anyOf of theirs, and the
// machine's frontier narrows to one as the bytes of the name arrive, in
// whatever order the model writes the two keys.
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "text/json_grammar.hpp"

namespace dgpp::text {

struct GrammarTool;

// The schema's JSON text. An empty args_key gives the arguments
// object alone for a single, already selected tool (Mistral v15).
std::string json_call_schema(const std::vector<const GrammarTool*>& tools, std::string_view args_key);

// The schema compiled. A property's narrowing keywords are tolerated, as a
// tool argument's are everywhere (json_grammar.hpp). Throws
// std::invalid_argument naming `what` when the composed schema does not
// compile.
std::shared_ptr<const JsonSchema> compile_json_call_schema(const std::vector<const GrammarTool*>& tools,
                                                           std::string_view args_key, const char* what);

}  // namespace dgpp::text
