#include "serve/generation_service.hpp"
#include "serve/api_name.hpp"
#include "serve/image_inputs.hpp"
#include "serve/prompt_opening.hpp"
#include "text/dsv41_prompt.hpp"
#include "text/glimmer_tool_grammar.hpp"
#include "text/inkling_tool_grammar.hpp"
#include "text/json_call_schema.hpp"
#include "text/minimax_tool_grammar.hpp"

#include <mutex>
#include <unordered_set>

#include <cstring>

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <limits>
#include <utility>

#include "common/log.hpp"
#include "serve/json_out.hpp"
#include "serve/utf8.hpp"

namespace dgpp::serve {

int64_t ServiceConfig::request_limit_tokens() const {
  return position_ceiling > 0 && kv_pool_tokens > 0
             ? std::min(position_ceiling, kv_pool_tokens)
             : std::max(position_ceiling, kv_pool_tokens);
}

namespace {

// Keep the label set bounded even when clients probe arbitrary paths.
constexpr const char* kRejectionNames[GenerationService::Stats::kRejectionReasons] = {
    "invalid_request", "unknown_route", "model", "context_length_exceeded"};

// A tool definition's schema notes are per DEFINITION, and an agent client
// sends the same definitions with every request: each distinct line is
// logged once — WARN for an argument left free, INFO for a bound merely not
// enforced — and at DEBUG after that (2026-09-06: the live log carried the
// same three WARN lines before every request).
void log_tool_schema_note(bool warn, size_t index, const std::string& text) {
  static std::mutex mu;
  static std::unordered_set<std::string> seen;
  constexpr size_t kMaxDistinct = 4096;
  bool first = false;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (seen.size() < kMaxDistinct) first = seen.insert(text).second;
  }
  if (!first) {
    DGPP_LOG_DEBUG("serve: tools[{}] {}", index, text);
  } else if (warn) {
    DGPP_LOG_WARN("serve: tools[{}] {} (logged once; at debug from now on)",
                  index, text);
  } else {
    DGPP_LOG_INFO("serve: tools[{}] {} (logged once; at debug from now on)",
                  index, text);
  }
}

using dgpp::sched::Scheduler;
using dgpp::sched::SchedulerRequest;
using dgpp::text::ToolCallParser;

// History kwargs are native template inputs, not aliases of one switch.
bool is_history_kwarg(std::string_view name) {
  return name == "preserve_thinking" || name == "preserved_thinking" || name == "preserve_reasoning" ||
         name == "clear_thinking" || name == "drop_thinking" ||
         name == "truncate_history_thinking";
}

bool valid_reasoning_effort(std::string_view value) {
  return value == "none" || value == "minimal" || value == "low" ||
         value == "medium" || value == "high" || value == "xhigh" || value == "max";
}

const minijson::Value* optional_field(const minijson::Value& body, std::string_view name) {
  const auto* v = body.find(name);
  return v && !v->is_null() ? v : nullptr;
}

bool bounded_integer(const minijson::Value& v, int64_t lo, int64_t hi) {
  if (v.kind() == minijson::Value::Kind::Int) return v.as_int() >= lo && v.as_int() <= hi;
  // Bounds here fit exactly in double; int64 seeds are checked separately.
  const double x = v.as_double();
  return v.is_number() && std::isfinite(x) && x == std::floor(x) &&
         x >= static_cast<double>(lo) && x <= static_cast<double>(hi);
}

// OpenAI finish_reason from the scheduler's retire reason. A turn that
// ended naturally after at least one parsed tool call is "tool_calls";
// the steps cap is "length" whatever was parsed.
const char* finish_reason(Scheduler::Result::Reason r, bool tool_calls) {
  switch (r) {
    case Scheduler::Result::Reason::kEos:
      return tool_calls ? "tool_calls" : "stop";
    case Scheduler::Result::Reason::kSteps: return "length";
    // A cancelled stream has no reader; a cancelled non-stream request
    // cannot exist (cancellation only follows a client disconnect).
    case Scheduler::Result::Reason::kCancelled: return "stop";
    // Shed at pool exhaustion (grow-on-demand): the answer is cut short,
    // which OpenAI's vocabulary calls "length"; the metrics and the log
    // carry the cause.
    case Scheduler::Result::Reason::kPoolExhausted: return "length";
    // The client's stop string matched: a natural end.
    case Scheduler::Result::Reason::kStop: return "stop";
    default: return "stop";
  }
}

// Response-only compatibility metrics. Existing usage, scheduler meters,
// Prometheus histograms and throughput logs retain their own definitions.
// llama.cpp server_slot_stats (9c2e0e491a82): prompt rates count uncached
// tokens; decode rates exclude the first token supplied by each prefill.
void append_timings(std::string* out, int prompt_tokens, int cached_tokens,
                    int completion_tokens, int prefill_tokens, double prompt_ms,
                    double predicted_ms) {
  const int computed_tokens = std::max(0, prompt_tokens - cached_tokens);
  const int decode_tokens = std::max(0, completion_tokens - prefill_tokens);
  out->append(",\"timings\":{\"prompt_n\":");
  append_json_int(out, computed_tokens);
  out->append(",\"cache_n\":");
  append_json_int(out, cached_tokens);
  out->append(",\"predicted_n\":");
  append_json_int(out, completion_tokens);
  out->append(",\"prompt_ms\":");
  append_json_float(out, prompt_ms);
  out->append(",\"prompt_per_token_ms\":");
  append_json_float(out, computed_tokens > 0 ? prompt_ms / computed_tokens : 0);
  out->append(",\"prompt_per_second\":");
  append_json_float(out, prompt_ms > 0 ? computed_tokens / prompt_ms * 1000 : 0);
  out->append(",\"predicted_ms\":");
  append_json_float(out, predicted_ms);
  out->append(",\"predicted_per_token_ms\":");
  append_json_float(out, decode_tokens > 0 ? predicted_ms / decode_tokens : 0);
  out->append(",\"predicted_per_second\":");
  append_json_float(out, predicted_ms > 0 ? decode_tokens / predicted_ms * 1000 : 0);
  out->push_back('}');
}

// The usage object, with the details OpenAI reports:
// prompt_tokens_details.cached_tokens — the prompt tokens the prefix cache
// served (the attach position) — and completion_tokens_details.
// reasoning_tokens — the generated ids that went to reasoning.
void append_usage(std::string* out, int prompt_tokens, int completion_tokens,
                  int cached_tokens, int reasoning_tokens) {
  out->append("\"usage\":{\"prompt_tokens\":");
  append_json_int(out, prompt_tokens);
  out->append(",\"completion_tokens\":");
  append_json_int(out, completion_tokens);
  out->append(",\"total_tokens\":");
  append_json_int(out, prompt_tokens + completion_tokens);
  out->append(",\"prompt_tokens_details\":{\"cached_tokens\":");
  append_json_int(out, cached_tokens);
  out->append("},\"completion_tokens_details\":{\"reasoning_tokens\":");
  append_json_int(out, reasoning_tokens);
  out->append("}}");
}

// The chat.completion.chunk preamble: id/object/created/model.
void append_chunk_preamble(std::string* out, const std::string& id,
                           int64_t created, const std::string& model) {
  out->append("{\"id\":");
  append_json_string(out, id);
  out->append(",\"object\":\"chat.completion.chunk\",\"created\":");
  append_json_int(out, created);
  out->append(",\"model\":");
  append_json_string(out, model);
  out->append(",\"system_fingerprint\":null,\"choices\":[");
}

std::string chat_chunk_first(const std::string& id, int64_t created,
                             const std::string& model, int index = 0) {
  std::string out;
  append_chunk_preamble(&out, id, created, model);
  out.append("{\"index\":");
  append_json_int(&out, index);
  out.append(
      ",\"delta\":{\"role\":\"assistant\",\"content\":\"\"},"
      "\"logprobs\":null,\"finish_reason\":null}]}");
  return out;
}

// One chunk carrying `delta_json` (a complete JSON object: the delta).
std::string chat_chunk_delta(const std::string& id, int64_t created,
                             const std::string& model,
                             const std::string& delta_json,
                             const std::string& logprobs_json = "",
                             int index = 0) {
  std::string out;
  append_chunk_preamble(&out, id, created, model);
  out.append("{\"index\":");
  append_json_int(&out, index);
  out.append(",\"delta\":");
  out.append(delta_json);
  out.append(",\"logprobs\":");
  out.append(logprobs_json.empty() ? "null" : logprobs_json);
  out.append(",\"finish_reason\":null}]}");
  return out;
}

std::string delta_text(const char* field, const std::string& text) {
  std::string out = "{\"";
  out.append(field);
  out.append("\":");
  append_json_string(&out, text);
  out.push_back('}');
  return out;
}

// The tool-call id: call_<16 hex>, a pure function of the record and the
// call's index (reproducible under the gates' fixed seeds, distinct per
// request and per call).
std::string tool_call_id(uint64_t tag, int index) {
  uint64_t z = tag * 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(index) +
               0x632BE59BD9B4E019ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  char buf[24];
  std::snprintf(buf, sizeof(buf), "call_%016llx",
                static_cast<unsigned long long>(z));
  return buf;
}

// The streamed tool-call deltas: one announcing the call (index, id, type,
// name, empty arguments) and one carrying the complete arguments string
// — a client that concatenates argument fragments sees one fragment.
std::string delta_tool_call_start(int index, const std::string& call_id,
                                  const std::string& name, bool custom = false) {
  std::string out = "{\"tool_calls\":[{\"index\":";
  append_json_int(&out, index);
  out.append(",\"id\":");
  append_json_string(&out, call_id);
  out.append(custom ? ",\"type\":\"custom\",\"custom\":{\"name\":" :
                      ",\"type\":\"function\",\"function\":{\"name\":");
  append_json_string(&out, name);
  out.append(custom ? ",\"input\":\"\"}}]}" : ",\"arguments\":\"\"}}]}");
  return out;
}

std::string delta_tool_call_arguments(int index, const std::string& args, bool custom = false) {
  std::string out = "{\"tool_calls\":[{\"index\":";
  append_json_int(&out, index);
  out.append(custom ? ",\"custom\":{\"input\":" : ",\"function\":{\"arguments\":");
  append_json_string(&out, args);
  out.append("}}]}");
  return out;
}

std::string chat_chunk_final(const std::string& id, int64_t created,
                             const std::string& model, const char* finish,
                             const std::string& logprobs_json = "",
                             int index = 0) {
  std::string out;
  append_chunk_preamble(&out, id, created, model);
  out.append("{\"index\":");
  append_json_int(&out, index);
  out.append(",\"delta\":{},\"logprobs\":");
  out.append(logprobs_json.empty() ? "null" : logprobs_json);
  out.append(",\"finish_reason\":");
  append_json_string(&out, finish);
  out.append("}]}");
  return out;
}

std::string chat_chunk_usage(const std::string& id, int64_t created,
                             const std::string& model, int prompt_tokens,
                             int completion_tokens, int cached_tokens,
                             int reasoning_tokens) {
  std::string out;
  out.append("{\"id\":");
  append_json_string(&out, id);
  out.append(",\"object\":\"chat.completion.chunk\",\"created\":");
  append_json_int(&out, created);
  out.append(",\"model\":");
  append_json_string(&out, model);
  out.append(",\"system_fingerprint\":null,\"choices\":[],");
  append_usage(&out, prompt_tokens, completion_tokens, cached_tokens,
               reasoning_tokens);
  out.push_back('}');
  return out;
}

// One choice of the one-shot chat.completion object (n choices join by
// index, 2026-09-06).
std::string chat_choice_json(int index, const std::string& message_json,
                             const char* finish,
                             const std::string& logprobs_json = "") {
  std::string out = "{\"index\":";
  append_json_int(&out, index);
  out.append(",\"message\":");
  out.append(message_json);
  out.append(",\"logprobs\":");
  out.append(logprobs_json.empty() ? "null" : logprobs_json);
  out.append(",\"finish_reason\":");
  append_json_string(&out, finish);
  out.push_back('}');
  return out;
}

// The one-shot chat.completion object around its joined choices.
std::string chat_completion_body(const std::string& id, int64_t created,
                                 const std::string& model,
                                 const std::string& choices_json,
                                 int prompt_tokens, int completion_tokens,
                                 int cached_tokens, int reasoning_tokens) {
  std::string out;
  out.append("{\"id\":");
  append_json_string(&out, id);
  out.append(",\"object\":\"chat.completion\",\"created\":");
  append_json_int(&out, created);
  out.append(",\"model\":");
  append_json_string(&out, model);
  out.append(",\"system_fingerprint\":null,\"choices\":[");
  out.append(choices_json);
  out.append("],");
  append_usage(&out, prompt_tokens, completion_tokens, cached_tokens,
               reasoning_tokens);
  out.push_back('}');
  return out;
}

// The legacy text_completion chunk shapes (POST /v1/completions).
std::string text_chunk_preamble_fields(const std::string& id, int64_t created,
                                       const std::string& model) {
  std::string out;
  out.append("{\"id\":");
  append_json_string(&out, id);
  out.append(",\"object\":\"text_completion\",\"created\":");
  append_json_int(&out, created);
  out.append(",\"model\":");
  append_json_string(&out, model);
  out.append(",\"system_fingerprint\":null,\"choices\":[");
  return out;
}

std::string text_chunk_first(const std::string& id, int64_t created,
                             const std::string& model) {
  std::string out = text_chunk_preamble_fields(id, created, model);
  out.append(
      "{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":null}]}");
  return out;
}

std::string text_chunk_delta(const std::string& id, int64_t created,
                             const std::string& model,
                             const std::string& delta,
                             const std::string& logprobs_json = "") {
  std::string out = text_chunk_preamble_fields(id, created, model);
  out.append("{\"index\":0,\"text\":");
  append_json_string(&out, delta);
  out.append(",\"logprobs\":");
  out.append(logprobs_json.empty() ? "null" : logprobs_json);
  out.append(",\"finish_reason\":null}]}");
  return out;
}

std::string text_chunk_final(const std::string& id, int64_t created,
                             const std::string& model, const char* finish,
                             const std::string& logprobs_json = "") {
  std::string out = text_chunk_preamble_fields(id, created, model);
  out.append("{\"index\":0,\"text\":\"\",\"logprobs\":");
  out.append(logprobs_json.empty() ? "null" : logprobs_json);
  out.append(",\"finish_reason\":");
  append_json_string(&out, finish);
  out.append("}]}");
  return out;
}

std::string text_choice_json(int index, const std::string& text,
                             const char* finish,
                             const std::string& logprobs_json = "") {
  std::string out = "{\"index\":";
  append_json_int(&out, index);
  out.append(",\"text\":");
  append_json_string(&out, text);
  out.append(",\"logprobs\":");
  out.append(logprobs_json.empty() ? "null" : logprobs_json);
  out.append(",\"finish_reason\":");
  append_json_string(&out, finish);
  out.push_back('}');
  return out;
}

std::string text_completion_body(const std::string& id, int64_t created,
                                 const std::string& model,
                                 const std::string& choices_json,
                                 int prompt_tokens, int completion_tokens,
                                 int cached_tokens) {
  std::string out;
  out.append("{\"id\":");
  append_json_string(&out, id);
  out.append(",\"object\":\"text_completion\",\"created\":");
  append_json_int(&out, created);
  out.append(",\"model\":");
  append_json_string(&out, model);
  out.append(",\"system_fingerprint\":null,\"choices\":[");
  out.append(choices_json);
  out.append("],");
  append_usage(&out, prompt_tokens, completion_tokens, cached_tokens, 0);
  out.push_back('}');
  return out;
}

// The model object, with the served surfaces as extensions: the sampling
// defaults (what an omitted field becomes), whether stochastic requests
// are executable on this engine at all, and the tool/reasoning surface.
std::string model_object(const ServiceConfig& scfg, const std::string& model_id, int64_t created,
                         bool sampling_available, const sample::Params& d, bool tools_available,
                         bool constraints_available, bool reasoning_in_content,
                         const ModelFrontend& frontend, bool images_available,
                         bool video_available, bool loop_guidance_available) {
  std::string out;
  out.append("{\"id\":");
  append_json_string(&out, model_id);
  out.append(",\"object\":\"model\",\"created\":");
  append_json_int(&out, created);
  out.append(",\"owned_by\":\"dgpp\",\"sampling\":{\"available\":");
  out.append(sampling_available ? "true" : "false");
  out.append(",\"defaults\":{\"temperature\":");
  append_json_float(&out, d.temperature);
  out.append(",\"top_p\":");
  append_json_float(&out, d.top_p);
  out.append(",\"top_k\":");
  append_json_int(&out, d.top_k);
  out.append(",\"min_p\":");
  append_json_float(&out, d.min_p);
  out.append(",\"repetition_penalty\":");
  append_json_float(&out, d.repetition_penalty);
  out.append(",\"frequency_penalty\":");
  append_json_float(&out, d.frequency_penalty);
  out.append(",\"presence_penalty\":");
  append_json_float(&out, d.presence_penalty);
  // A deployment with loop guidance names the strength a request inherits.
  if (loop_guidance_available) {
    out.append(",\"loop_guidance_strength\":");
    append_json_float(&out, d.loop_guidance < 0.0f ? 0.0f : d.loop_guidance);
  }
  out.append("}},\"tools\":{\"available\":");
  out.append(tools_available ? "true" : "false");
  out.append(",\"constrained\":");
  out.append(constraints_available ? "true" : "false");
  out.append("},\"response_format\":{\"json_object\":");
  out.append(constraints_available ? "true" : "false");
  out.append(",\"json_schema\":");
  out.append(constraints_available ? "true" : "false");
  out.append("},\"reasoning\":{\"in_content\":");
  out.append(reasoning_in_content ? "true" : "false");
  out.append(",\"effort_mapping\":{");
  bool first = true;
  // The API's names, then the family's own word for no reasoning when its
  // template has one. A name the model does not take is absent.
  std::vector<std::string> efforts{"none", "minimal", "low", "medium", "high", "xhigh", "max"};
  if (!frontend.reasoning_off_name().empty()) efforts.emplace_back(frontend.reasoning_off_name());
  for (const std::string& effort : efforts) {
    try {
      auto settings = frontend.reasoning_settings(effort == frontend.reasoning_off_name() ? "none" : effort);
      if (!first) out += ',';
      first = false;
      append_json_string(&out, effort); out += ":{";
      if (settings.enable_thinking) {
        out += "\"enable_thinking\":"; out += *settings.enable_thinking ? "true" : "false";
        if (settings.effort) out += ',';
      }
      if (settings.effort) { out += "\"reasoning_effort\":"; append_json_string(&out, *settings.effort); }
      out += '}';
    } catch (const std::invalid_argument&) { /* unsupported efforts are absent */ }
  }
  out += '}';
  out.append("},\"default_chat_template_kwargs\":");
  out.append(scfg.default_chat_template_kwargs);
  out.append(",\"input_modalities\":[\"text\"");
  if (images_available) out.append(",\"image\"");
  if (video_available) out.append(",\"video\"");
  out.append("]");
  // The rope ramp in force, under the names the deployment JSON uses, so
  // what an operator set is what a client reads, plus the three values the
  // ramp derives (the attention scale, the correction band, the ceiling it
  // reaches). Absent when the knob is off — the plain rope needs no
  // advertising, and a client that reads it must treat it as off.
  if (scfg.rope_scaling) {
    const dgpp::RopeScaling& rs = *scfg.rope_scaling;
    out.append(",\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":");
    append_json_float(&out, rs.factor);
    out.append(",\"original_max_position_embeddings\":");
    append_json_int(&out, rs.original_max_position_embeddings);
    out.append(",\"beta_fast\":");
    append_json_float(&out, rs.beta_fast);
    out.append(",\"beta_slow\":");
    append_json_float(&out, rs.beta_slow);
    out.append(",\"attn_factor\":");
    append_json_float(&out, rs.attn_factor);
    out.append(",\"mrope_cache_factor\":");
    append_json_float(&out, rs.mrope_cache_factor);
    out.append(",\"mscale\":");
    append_json_float(&out, rs.mscale());
    out.append(",\"correction_max_position_embeddings\":");
    append_json_int(&out, rs.correction_max_position());
    out.append(",\"scaled_max_position_embeddings\":");
    append_json_int(&out, rs.context_limit());
    out.push_back('}');
  }
  // The effective request context limit (review item 7): the MINIMUM of the
  // positional ceiling and the K/V pool, with both bounds beside it. A pool
  // past the ceiling seats concurrency, not a longer request, and a ceiling
  // past the pool asks for tokens the process never allocated — the two
  // numbers together are the honest answer, which is why all three ride the
  // response (docs/qwen_yarn_release_check.md reads them first).
  if (const int64_t limit = scfg.request_limit_tokens(); limit > 0) {
    // OpenAI-compatible clients commonly read only top-level window keys.
    out.append(",\"context_length\":");
    append_json_int(&out, limit);
    out.append(",\"max_model_len\":");
    append_json_int(&out, limit);
    out.append(",\"context\":{\"request_limit_tokens\":");
    append_json_int(&out, limit);
    out.append(",\"position_ceiling_tokens\":");
    if (scfg.position_ceiling > 0) append_json_int(&out, scfg.position_ceiling);
    else out.append("null");  // the family states no ceiling of its own
    out.append(",\"kv_pool_tokens\":");
    if (scfg.kv_pool_tokens > 0) append_json_int(&out, scfg.kv_pool_tokens);
    else out.append("null");
    out.append(",\"limited_by\":");
    append_json_string(
        &out, scfg.position_ceiling > 0 && scfg.kv_pool_tokens > 0
                  ? (scfg.position_ceiling <= scfg.kv_pool_tokens ? "position-ceiling" : "kv-pool")
                  : (scfg.position_ceiling > 0 ? "position-ceiling" : "kv-pool"));
    out.push_back('}');
  }
  out.push_back('}');
  return out;
}

// A minijson value is a string or an array whose items are strings or
// objects — the two content forms the template's visible_text renders
// (content parts: {type: "text", text} and the media kinds it answers
// with a reminder).
bool content_form_ok(const dgpp::minijson::Value& v) {
  if (v.is_string()) return true;
  if (!v.is_array()) return false;
  for (const auto& item : v.items()) {
    if (item.is_string()) continue;
    if (!item.is_object()) return false;
    const dgpp::minijson::Value* type = item.find("type");
    if (type == nullptr || !type->is_string()) return false;
  }
  return true;
}

}  // namespace

GenerationService::GenerationService(const ServiceConfig& cfg,
                                     dgpp::sched::SchedulerEngine* engine,
                                     const ModelFrontend* frontend,
                                     std::vector<int64_t> eos_token_ids)
    : cfg_(cfg),
      file_inputs_(cfg.file_inputs),
      engine_(engine),
      frontend_(frontend),
      markers_(frontend != nullptr ? frontend->markers()
                                   : dgpp::text::ChatMarkers{}),
      sched_(engine, std::move(eos_token_ids), cfg.queue_limit,
             cfg.admission) {
  if (engine_ == nullptr)
    throw std::invalid_argument("GenerationService: engine must not be null");
  if (frontend_ == nullptr)
    throw std::invalid_argument("GenerationService: frontend required");
  if (cfg_.model_id.empty())
    throw std::invalid_argument("GenerationService: model_id required");
  if (!valid_sse_ping_interval(cfg_.sse_ping_interval))
    throw std::invalid_argument(
        "GenerationService: sse_ping_interval must be -1 or positive seconds");
  meters_ = sched_.meters();
  prefix_stats_ = engine_->prefix_engine_stats();
  boundary_ids_ = frontend_->boundary_token_ids();
  std::sort(boundary_ids_.begin(), boundary_ids_.end());
  boundary_ids_.erase(std::unique(boundary_ids_.begin(), boundary_ids_.end()),
                      boundary_ids_.end());
  turn_marker_id_ = frontend_->self_opened_turn_marker();
  if (turn_marker_id_ >= 0 &&
      !std::binary_search(boundary_ids_.begin(), boundary_ids_.end(), turn_marker_id_))
    throw std::invalid_argument(
        "GenerationService: the self-opened turn marker is not one of the frontend's boundary tokens");
  const auto defaults = minijson::parse(cfg_.default_chat_template_kwargs);
  if (!defaults.root.is_object() ||
      cfg_.default_chat_template_kwargs.find_first_not_of(" \t\r\n", defaults.consumed) !=
          std::string::npos)
    throw std::invalid_argument("GenerationService: --default-chat-template-kwargs must be a JSON object");
  std::unordered_set<std::string> seen_defaults;
  for (const auto& m : defaults.root.members()) {
    const std::string where = "--default-chat-template-kwargs." + m.key;
    if (!seen_defaults.insert(m.key).second)
      throw std::invalid_argument(where + ": duplicate template parameter");
    if (is_history_kwarg(m.key) || m.key == "enable_thinking" || m.key == "thinking") {
      if (!m.value.is_bool()) throw std::invalid_argument(where + " must be a boolean");
      if ((m.key == "enable_thinking" || m.key == "thinking") &&
          !frontend_->template_reads("enable_thinking"))
        throw std::invalid_argument(where + ": this template has no thinking switch");
    } else if (m.key == "reasoning_effort") {
      if (!m.value.is_string() || !request_reasoning_effort(m.value.as_string()))
        throw std::invalid_argument(where + ": unsupported reasoning effort");
      (void)frontend_->reasoning_settings(*request_reasoning_effort(m.value.as_string()));
    } else {
      throw std::invalid_argument(where + ": unsupported template parameter");
    }
  }
  default_chat_template_kwargs_ = defaults.root;
  if (sched_.prefix_slots() > 0)
    DGPP_LOG_INFO(
        "serve: prefix cache on — {} snapshot slots, {} boundary token(s){}",
        sched_.prefix_slots(), boundary_ids_.size(),
        turn_marker_id_ >= 0 ? ", turns cut one token before the next speaker's marker" : "");
  // The sampling surface: the defaults must be a valid spec (an operator
  // error otherwise), and an engine that cannot draw serves GREEDY defaults
  // — loudly — rather than a stochastic mode it would silently ignore.
  sample::validate_params(cfg_.sampling_defaults);
  sampling_available_ = engine_->supports_sampling();
  loop_guidance_available_ = engine_->supports_loop_guidance();
  if (!loop_guidance_available_ && cfg_.sampling_defaults.loop_guidance > 0.0f)
    throw std::invalid_argument("GenerationService: a default loop guidance strength needs an engine with loop guidance");
  if (!sampling_available_ && cfg_.sampling_defaults.temperature > 0.0f) {
    DGPP_LOG_WARN(
        "serve: the bound engine cannot sample yet — the model's default "
        "(temperature {} top_p {}) is NOT served; omitted fields default to "
        "greedy and temperature > 0 is refused (400 sampling_unsupported)",
        cfg_.sampling_defaults.temperature, cfg_.sampling_defaults.top_p);
    cfg_.sampling_defaults = sample::greedy_params();
  }
  seed_rng_.seed(cfg_.fixed_seed.has_value()
                     ? *cfg_.fixed_seed
                     : static_cast<uint64_t>(std::random_device{}()) << 32 ^
                           static_cast<uint64_t>(std::random_device{}()));
  DGPP_LOG_INFO(
      "serve: sampling {} — defaults temperature {} top_p {} top_k {} min_p "
      "{} repetition_penalty {} frequency_penalty {} presence_penalty {}; seedless requests {}",
      sampling_available_ ? "available" : "unavailable (greedy engine)",
      cfg_.sampling_defaults.temperature, cfg_.sampling_defaults.top_p,
      cfg_.sampling_defaults.top_k, cfg_.sampling_defaults.min_p,
      cfg_.sampling_defaults.repetition_penalty, cfg_.sampling_defaults.frequency_penalty,
      cfg_.sampling_defaults.presence_penalty,
      cfg_.fixed_seed.has_value() ? "use the fixed seed " + std::to_string(*cfg_.fixed_seed)
                                  : std::string("draw a fresh seed each"));
  DGPP_LOG_INFO(
      "serve: tool calls {}; tool_choice/parallel_tool_calls {}; reasoning {}",
      markers_.tool_calls_available()
          ? "available (the template's markers are in the tokenizer)"
          : "unavailable (no tool-call markers in this tokenizer)",
      constraints_available() ? "enforced by constrained decoding"
                              : "not enforceable (no masks on this engine)",
      !markers_.reasoning_available()
          ? "not split (no </think> marker)"
          : cfg_.reasoning_in_content ? "folded into content"
                                      : "on reasoning_content");
  DGPP_LOG_INFO("serve: default chat template kwargs {}", cfg_.default_chat_template_kwargs);
  if (cfg_.model_call_text && markers_.tool_calls_available() && frontend_->writes_call_arguments_as_given()) {
    call_text_ = std::make_unique<dgpp::text::CallTextMemory>();
    DGPP_LOG_INFO("serve: a tool call in the history is written as the model wrote it when the client returns "
                  "the same arguments in another spelling (up to {} MiB of calls kept)",
                  call_text_->max_bytes() >> 20);
  }
  // The SSE tap: tokens and retires ride the scheduler's observer
  // callbacks straight into the request records.
  sched_.set_observer(this);
  // The service takes every token through the observer above and answers
  // from its own records: the scheduler keeps no retired request, so the
  // process's memory tracks the live requests, not the cumulative traffic.
  sched_.set_keep_retired(false);
  if (cfg_.preparation_max_bytes == 0)
    throw std::invalid_argument("GenerationService: preparation_max_bytes must be positive");
  try {
    for (int i = 0; i < engine_->max_concurrent_requests(); ++i)
      preparation_workers_.emplace_back([this] { preparation_loop(); });
  } catch (...) {
    stop_preparation();
    for (auto& worker : preparation_workers_) worker.join();
    throw;
  }
  DGPP_LOG_INFO(
      "serve: {} preparation workers (engine request slots), {} MiB retained payload budget",
      preparation_workers_.size(), cfg_.preparation_max_bytes >> 20);
}

GenerationService::~GenerationService() {
  file_inputs_.stop();
  stop_preparation();
  for (auto& worker : preparation_workers_) worker.join();
}

bool GenerationService::reserve_preparation_bytes(size_t bytes) {
  auto used = preparation_bytes_->load();
  do {
    if (bytes > cfg_.preparation_max_bytes - used) return false;
  } while (!preparation_bytes_->compare_exchange_weak(used, used + bytes));
  return true;
}

bool GenerationService::reserve_prepared_payload(PreparedRequest& result, size_t bytes) {
  if (!reserve_preparation_bytes(bytes)) {
    respond_error(result, 503, "request preparation is busy; retry later", "server_error", "",
                  "preparation_busy");
    return false;
  }
  result.accounted_bytes += bytes;
  return true;
}

void GenerationService::enqueue_preparation(const HttpRequest& request, HttpResponseWriter& writer,
                                            uint64_t tag,
                                            std::chrono::steady_clock::time_point arrived,
                                            bool file_processed) {
  const auto queued = std::chrono::steady_clock::now();
  bool stopped;
  {
    std::lock_guard lock(mutex_);
    stopped = shutdown_;
  }
  {
    std::lock_guard lock(preparation_mutex_);
    stopped = stopped || preparation_stopping_;
  }
  if (stopped) {
    respond_unavailable(writer);
    return;
  }
  const size_t limit = static_cast<size_t>(cfg_.queue_limit) + preparation_workers_.size();
  if (preparation_count_.load() >= limit || !reserve_preparation_bytes(request.body.size())) {
    {
      std::lock_guard lock(mutex_);
      ++stats_.requests_shed;
    }
    respond_error(writer, 503, "request preparation is busy; retry later", "server_error", "",
                  "preparation_busy");
    return;
  }
  const auto bytes = request.body.size();
  std::shared_ptr<PreparationJob> job;
  bool enqueued = false;
  try {
    job = std::make_shared<PreparationJob>();
    job->request = request;
    job->writer = &writer;
    job->file_processed = file_processed;
    job->result.tag = tag ? tag : next_tag_.fetch_add(1, std::memory_order_relaxed);
    job->result.arrived = arrived == std::chrono::steady_clock::time_point{} ? queued : arrived;
    job->result.queued = queued;
    job->result.accounted_bytes = bytes;
    preparation_jobs_.push_back(job);
    std::lock_guard lock(preparation_mutex_);
    // Shutdown can begin while the owned request is being copied. Publish
    // only while workers still accept work, under the same lock as stop.
    if (!preparation_stopping_) {
      preparation_queue_.push_back(job);
      preparation_count_.fetch_add(1);
      enqueued = true;
    }
  } catch (...) {
    std::erase(preparation_jobs_, job);
    preparation_bytes_->fetch_sub(bytes);
    throw;
  }
  if (!enqueued) {
    std::erase(preparation_jobs_, job);
    preparation_bytes_->fetch_sub(bytes);
    respond_unavailable(writer);
    return;
  }
  writer.set_stream_tag(job->result.tag);
  preparation_cv_.notify_one();
}

void GenerationService::preparation_loop() {
  for (;;) {
    std::shared_ptr<PreparationJob> job;
    bool stopped;
    {
      std::unique_lock lock(preparation_mutex_);
      preparation_cv_.wait(lock,
                           [this] { return preparation_stopping_ || !preparation_queue_.empty(); });
      if (preparation_queue_.empty()) return;
      job = std::move(preparation_queue_.front());
      preparation_queue_.pop_front();
      job->state = PreparationJob::State::running;
      stopped = preparation_stopping_;
    }
    auto& result = job->result;
    result.started = std::chrono::steady_clock::now();
    if (!stopped && !job->cancelled.load()) {
      try {
        if (job->request.path == "/v1/completions")
          prepare_completions(job->request, result);
        else if (job->request.path == "/v1/chat/completions" &&
                 !job->file_processed && FileInputs::needed(job->request))
          result.needs_file = true;
        else
          prepare_chat_completions(job->request, result);
      } catch (const std::exception& e) {
        respond_error(result, 500, std::string("handler error: ") + e.what(), "server_error");
      } catch (...) {
        respond_error(result, 500, "request preparation failed", "server_error");
      }
    }
    result.finished = std::chrono::steady_clock::now();
    {
      std::lock_guard lock(preparation_mutex_);
      job->state = PreparationJob::State::ready;
      preparation_ready_.push_back(std::move(job));
    }
    work_wakeup_();  // Result is visible before HTTP is notified.
  }
}

void GenerationService::stop_preparation() {
  {
    std::lock_guard lock(preparation_mutex_);
    preparation_stopping_ = true;
  }
  preparation_cv_.notify_all();
}

void GenerationService::respond_unavailable(HttpResponseWriter& writer) {
  std::string message;
  bool engine_failed;
  {
    std::lock_guard lock(mutex_);
    engine_failed = failed_;
    ++stats_.requests_shed;
    message = engine_failed
                  ? "the engine failed (" + failure_ + "); the service is restarting — retry"
                  : "the server is shutting down; retry on another instance";
  }
  respond_error(writer, 503, message, "server_error", "",
                engine_failed ? "engine_failure" : "server_shutdown");
}

void GenerationService::pump_preparations() {
  std::deque<std::shared_ptr<PreparationJob>> ready;
  {
    std::lock_guard lock(preparation_mutex_);
    ready.swap(preparation_ready_);
  }
  for (auto& job : ready) {
    auto& result = job->result;
    std::erase(preparation_jobs_, job);
    // Keep drain and byte accounting until the payload is admitted or
    // discarded, including exceptions and disconnected clients.
    struct Release {
      std::shared_ptr<PreparationJob>& job;
      std::atomic<size_t>& bytes;
      std::atomic<size_t>& count;
      size_t& charge;
      ~Release() {
        const auto n = charge;
        job.reset();
        bytes.fetch_sub(n);
        count.fetch_sub(1);
      }
    } release{job, *preparation_bytes_, preparation_count_, result.accounted_bytes};
    if (job->cancelled.load() || !job->writer) continue;
    bool stopped;
    {
      std::lock_guard lock(mutex_);
      stopped = shutdown_;
      stats_.preparation_wait_s.observe(
          std::chrono::duration<double>(result.started - result.queued).count());
      stats_.preparation_work_s.observe(
          std::chrono::duration<double>(result.finished - result.started).count());
      if (!stopped && result.error) {
        if (result.error->status >= 400 && result.error->status < 500)
          stats_.record_rejection(result.rejection);
        if (result.error->status == 503) ++stats_.requests_shed;
      }
    }
    if (stopped) {
      respond_unavailable(*job->writer);
    } else if (result.error) {
      job->writer->respond(result.error->status, result.error->content_type,
                           std::move(result.error->body));
    } else if (result.needs_file) {
      try {
        enqueue_file_work(job->request, *job->writer, true, result.tag, result.arrived);
      } catch (const std::exception& e) {
        respond_error(*job->writer, 500, std::string("file processing failed: ") + e.what(),
                      "server_error", "file", "file_processing_failed");
      }
    } else {
      if (result.needs_seed) {
        const auto seed = seed_rng_();
        for (size_t i = 0; i < result.requests.size(); ++i) result.requests[i].seed = seed + i;
      }
      // Retain the reservation through admission and generation. Merely
      // moving a result into the scheduler must not bypass the byte budget.
      auto reservation = std::make_unique<PreparationReservation>();
      reservation->budget = preparation_bytes_;
      reservation->bytes = result.accounted_bytes;
      result.accounted_bytes = 0;
      result.records.front()->group->preparation_reservation = std::move(reservation);
      for (auto& record : result.records) record->writer = job->writer;
      enqueue_group(std::move(result.records), std::move(result.requests));
    }
  }
}

// ---------------------------------------------------------------------------
// The sampling spec (both completion routes)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The stop-string scanner
// ---------------------------------------------------------------------------

std::string StopScanner::feed(std::string text) {
  if (hit) return {};
  std::string buf = std::move(hold);
  buf += text;
  hold.clear();
  // The earliest match of any stop string decides; the match and what
  // follows are never shown.
  size_t best = std::string::npos;
  for (const std::string& s : stops) {
    const size_t at = buf.find(s);
    if (at < best) best = at;
  }
  if (best != std::string::npos) {
    hit = true;
    buf.resize(best);
    return buf;
  }
  // The longest suffix of the buffer that is a proper prefix of some stop
  // string is held: the next piece decides it.
  size_t keep = 0;
  for (const std::string& s : stops) {
    const size_t most = std::min(buf.size(), s.size() - 1);
    for (size_t k = most; k > keep; --k) {
      if (buf.compare(buf.size() - k, k, s, 0, k) == 0) {
        keep = k;
        break;
      }
    }
  }
  hold.assign(buf, buf.size() - keep, keep);
  buf.resize(buf.size() - keep);
  return buf;
}

std::string StopScanner::finish() {
  std::string rest;
  rest.swap(hold);
  return hit ? std::string() : rest;
}

namespace {
constexpr int kMaxChoices = 128;         // OpenAI's schema bound; queue capacity still applies
constexpr size_t kMaxLogitBias = 1024;   // logit_bias entries
}  // namespace

std::optional<std::string> GenerationService::request_reasoning_effort(std::string_view name) const {
  if (valid_reasoning_effort(name)) return std::string(name);
  const std::string_view off = frontend_->reasoning_off_name();
  if (!off.empty() && name == off) return std::string("none");
  return std::nullopt;
}

bool GenerationService::parse_n(const dgpp::minijson::Value& body,
                                PreparedRequest& w, int* n) {
  *n = 1;
  const dgpp::minijson::Value* v = body.find("n");
  if (v == nullptr || v->is_null()) return true;
  if (!bounded_integer(*v, 1, kMaxChoices)) {
    respond_error(w, 400,
                  "n must be an integer in [1, " + std::to_string(kMaxChoices) +
                      "]",
                  "invalid_request_error", "n");
    return false;
  }
  *n = static_cast<int>(v->as_int(0));
  return true;
}

bool GenerationService::parse_stop(const dgpp::minijson::Value& body,
                                   PreparedRequest& w,
                                   std::vector<std::string>* stops) {
  stops->clear();
  const dgpp::minijson::Value* v = body.find("stop");
  if (v == nullptr || v->is_null()) return true;
  const auto bad = [&] {
    respond_error(w, 400,
                  "stop must be a non-empty string or an array of one to "
                  "four non-empty strings",
                  "invalid_request_error", "stop");
    return false;
  };
  const auto take = [&](const dgpp::minijson::Value& s) {
    if (!s.is_string() || s.as_string().empty()) return bad();
    stops->emplace_back(s.as_string());
    return true;
  };
  if (v->is_string()) return take(*v);
  if (!v->is_array() || v->items().empty() || v->items().size() > 4)
    return bad();
  for (const dgpp::minijson::Value& s : v->items())
    if (!take(s)) return false;
  return true;
}

bool GenerationService::parse_logit_bias(
    const dgpp::minijson::Value& body, PreparedRequest& w,
    std::vector<dgpp::sched::LogitBias>* bias) {
  bias->clear();
  const dgpp::minijson::Value* v = body.find("logit_bias");
  if (v == nullptr || v->is_null()) return true;
  if (!v->is_object()) {
    respond_error(w, 400,
                  "logit_bias must be an object mapping token ids to biases "
                  "in [-100, 100]",
                  "invalid_request_error", "logit_bias");
    return false;
  }
  if (v->members().empty()) return true;
  if (!engine_->supports_logit_bias() || cfg_.vocab_size <= 0) {
    respond_error(w, 400,
                  "logit_bias is not available on this engine",
                  "invalid_request_error", "logit_bias",
                  "logit_bias_unsupported");
    return false;
  }
  if (v->members().size() > kMaxLogitBias) {
    respond_error(w, 400,
                  "logit_bias has more than " + std::to_string(kMaxLogitBias) +
                      " entries",
                  "invalid_request_error", "logit_bias");
    return false;
  }
  std::unordered_set<int64_t> seen;
  for (const dgpp::minijson::Member& m : v->members()) {
    int64_t id = 0;
    bool digits = !m.key.empty() && m.key.size() <= 12;
    for (const char c : m.key) {
      if (c < '0' || c > '9') {
        digits = false;
        break;
      }
      id = id * 10 + (c - '0');
    }
    if (!digits) {
      respond_error(w, 400,
                    "logit_bias keys must be token ids (decimal strings); "
                    "got '" + m.key + "'",
                    "invalid_request_error", "logit_bias");
      return false;
    }
    if (id >= cfg_.vocab_size) {
      respond_error(w, 400,
                    "logit_bias token " + m.key + " is outside the vocabulary "
                    "(" + std::to_string(cfg_.vocab_size) + " ids)",
                    "invalid_request_error", "logit_bias");
      return false;
    }
    if (!m.value.is_number() || !(m.value.as_double(0.0) >= -100.0) ||
        !(m.value.as_double(0.0) <= 100.0)) {
      respond_error(w, 400,
                    "logit_bias values must be numbers in [-100, 100]; token " +
                        m.key + " is not",
                    "invalid_request_error", "logit_bias");
      return false;
    }
    if (!seen.insert(id).second) {
      respond_error(w, 400, "logit_bias lists token " + m.key + " twice",
                    "invalid_request_error", "logit_bias");
      return false;
    }
    dgpp::sched::LogitBias b;
    b.token = static_cast<int32_t>(id);
    b.bias = static_cast<float>(m.value.as_double(0.0));
    bias->push_back(b);
  }
  return true;
}

bool GenerationService::parse_sampling(const dgpp::minijson::Value& body,
                                       PreparedRequest& w,
                                       sample::Params* sampling,
                                       std::optional<uint64_t>* seed) {
  sample::Params p = cfg_.sampling_defaults;
  // One numeric field: present → a finite number inside [lo, hi] (an
  // integer when asked), else the 400 names it.
  const auto field = [&](const char* name, double lo, double hi,
                         bool integer, const auto& apply) -> bool {
    const dgpp::minijson::Value* v = body.find(name);
    if (v == nullptr || v->is_null()) return true;
    const double x = v->is_number() ? v->as_double(0.0) : 0.0;
    if (!v->is_number() || !std::isfinite(x) ||
        (integer && x != std::floor(x))) {
      respond_error(w, 400,
                    std::string(name) + " must be " +
                        (integer ? "an integer" : "a finite number"),
                    "invalid_request_error", name);
      return false;
    }
    if (x < lo || x > hi) {
      std::string range = "[";
      append_json_float(&range, lo);
      range += ", ";
      append_json_float(&range, hi);
      range += "]";
      respond_error(w, 400, std::string(name) + " must be in " + range,
                    "invalid_request_error", name);
      return false;
    }
    apply(x);
    return true;
  };
  bool has_seed = false;
  if (!field("temperature", 0.0, 2.0, false,
             [&](double x) { p.temperature = static_cast<float>(x); }) ||
      !field("top_p", 0.0, 1.0, false,
             [&](double x) { p.top_p = static_cast<float>(x); }) ||
      !field("top_k", 0.0, 2147483647.0, true,
             [&](double x) { p.top_k = static_cast<int>(x); }) ||
      !field("min_p", 0.0, 1.0, false,
             [&](double x) { p.min_p = static_cast<float>(x); }) ||
      !field("repetition_penalty", 0.0, 100.0, false,
             [&](double x) { p.repetition_penalty = static_cast<float>(x); }) ||
      !field("presence_penalty", -2.0, 2.0, false,
             [&](double x) { p.presence_penalty = static_cast<float>(x); }) ||
      !field("frequency_penalty", -2.0, 2.0, false,
             [&](double x) { p.frequency_penalty = static_cast<float>(x); }) ||
      !field("loop_guidance_strength", 0.0, 2.0, false,
             [&](double x) { p.loop_guidance = static_cast<float>(x); }))
    return false;
  if (p.loop_guidance > 0.0f && !loop_guidance_available_) {
    respond_error(w, 400,
                  "loop_guidance_strength moves the logits away from an earlier pass of a looped model; this "
                  "deployment runs without engine.loop_guidance. Omit the field or set it to 0",
                  "invalid_request_error", "loop_guidance_strength", "loop_guidance_unsupported");
    return false;
  }
  if (const auto* s = optional_field(body, "seed")) {
    if (s->kind() != minijson::Value::Kind::Int) {
      respond_error(w, 400, "seed must be a signed 64-bit integer", "invalid_request_error", "seed");
      return false;
    }
    has_seed = true;
    *seed = static_cast<uint64_t>(s->as_int());
  }
  // A zero-mass nucleus retains the most likely token. Express it through
  // the sampler's existing one-candidate path without changing GPU numerics.
  if (p.top_p == 0.0f) {
    p.top_p = 1.0f;
    p.top_k = 1;
  }
  try {
    sample::validate_params(p);
  } catch (const std::invalid_argument& e) {
    // The message starts with the field's name ("top_p must be in (0, 1]").
    const std::string what = e.what();
    respond_error(w, 400, what, "invalid_request_error",
                  what.substr(0, what.find(' ')));
    return false;
  }
  if (p.temperature > 0.0f && !sampling_available_) {
    respond_error(w, 400,
                  "temperature > 0 asks for stochastic sampling, which this "
                  "engine cannot execute yet (the graph engine's sampler is "
                  "the next slice); omit temperature or set it to 0",
                  "invalid_request_error", "temperature",
                  "sampling_unsupported");
    return false;
  }
  if (!has_seed)
    *seed = cfg_.fixed_seed;
  *sampling = p;
  return true;
}

// ---------------------------------------------------------------------------
// The chat request's conversation and tools (M6 6f)
// ---------------------------------------------------------------------------

bool GenerationService::parse_chat(const dgpp::minijson::Value& body, PreparedRequest& w,
                                   ChatPlan* plan, const ResponsesRequest* responses) {
  using dgpp::minijson::Member;
  using dgpp::minijson::Value;
  const auto refuse = [&](const std::string& message, const std::string& param,
                          const std::string& code = "") {
    respond_error(w, 400, message, "invalid_request_error", param, code);
    return false;
  };

  const Value* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array() ||
      messages->items().empty())
    return refuse("messages is required and must be a non-empty array",
                  "messages");

  // ---- tools --------------------------------------------------------------
  const Value* tools = body.find("tools");
  Value normalized_tools;
  if (tools && tools->is_array()) {
    std::vector<Value> entries;
    for (size_t i = 0; i < tools->items().size(); ++i) {
      const auto& tool = tools->items()[i];
      const auto* type = tool.find("type");
      if (markers_.grouped_calls()) {
        // Hy4.1 hides deferred definitions from the prompt. The grammar
        // would still offer those names without tool-search support.
        for (const auto key : {"", "function", "custom"}) {
          const auto* entry = *key ? tool.find(key) : &tool;
          const auto* flag = entry ? optional_field(*entry, "defer_loading") : nullptr;
          if (flag && (!flag->is_bool() || flag->as_bool())) {
            const auto path = "tools[" + std::to_string(i) + "]" + (*key ? std::string(".") + key : "");
            return refuse("deferred tool loading is not supported", path + ".defer_loading",
                          "unsupported_parameter");
          }
        }
      }
      if (!type || !type->is_string() || type->as_string() != "custom") { entries.push_back(tool); continue; }
      const std::string where = "tools[" + std::to_string(i) + "].custom";
      const auto* custom = tool.find("custom");
      if (!custom || !custom->is_object()) return refuse("custom must be an object", where);
      const auto* name = custom->find("name");
      if (!api_name_ok(name)) return refuse("custom.name must contain 1-64 letters, digits, underscores or dashes", where + ".name");
      std::string description;
      if (const auto* d = custom->find("description")) {
        if (!d->is_string()) return refuse("description must be a string", where + ".description");
        description = d->as_string();
      }
      description += "\nPass the complete free-form tool input in the input parameter, encoded as a JSON string literal.";
      std::vector<Member> schema{{"type", Value::make_string("string")}};
      if (const auto* format = custom->find("format")) {
        const auto* kind = format->find("type");
        if (!format->is_object() || !kind || !kind->is_string() ||
            (kind->as_string() != "text" && kind->as_string() != "grammar"))
          return refuse("custom format.type must be text or grammar", where + ".format.type");
        if (kind->as_string() == "grammar") {
          if (!constraints_available()) return refuse("custom grammars require constrained decoding", where + ".format", "constrained_decoding_unsupported");
          const auto* grammar = format->find("grammar");
          if (!grammar || !grammar->is_object()) return refuse("grammar must be an object", where + ".format.grammar");
          schema.push_back({"x-dgpp-grammar", *grammar});
          try { dgpp::text::compile_json_schema(Value::make_object(schema)); }
          catch (const std::invalid_argument& e) { return refuse(e.what(), where + ".format.grammar", "invalid_grammar"); }
          description += "\nInput grammar: " + dgpp::text::json_text_of(*grammar);
        }
      }
      plan->custom_tools.emplace_back(name->as_string());
      entries.push_back(Value::make_object({{"type", Value::make_string("function")},
        {"function", Value::make_object({{"name", *name},
          {"description", Value::make_owned_string(std::move(description))},
          {"strict", Value::make_bool(constraints_available())},
          {"parameters", Value::make_object({{"type", Value::make_string("object")},
            {"properties", Value::make_object({{"input", Value::make_object({
              {"anyOf", Value::make_array({Value::make_object(std::move(schema))})}})}})},
            {"required", Value::make_array({Value::make_string("input")})},
            {"additionalProperties", Value::make_bool(false)}})}})}}));
    }
    normalized_tools = Value::make_array(std::move(entries));
    tools = &normalized_tools;
  }
  Value prefix_tools, positioned_messages, active_tools;
  const bool positioned = responses && !responses->updates.empty();
  if (positioned) {
    const bool initial_system_only = markers_.tool_format() == dgpp::text::ToolFormat::kQwenXml;
    active_tools = responses->position_tools(normalized_tools, initial_system_only, prefix_tools,
                                             positioned_messages, plan->custom_tools);
    tools = &active_tools;
    messages = &positioned_messages;
  }
  const auto is_custom = [&](std::string_view name) {
    return std::find(plan->custom_tools.begin(), plan->custom_tools.end(), name) != plan->custom_tools.end();
  };
  Value allowed_tools;
  std::vector<std::string> tool_names;
  if (tools != nullptr) {
    if (!tools->is_array()) return refuse("tools must be an array", "tools");
    if (tools->items().size() > 128) return refuse("at most 128 tools are supported", "tools");
    for (size_t i = 0; i < tools->items().size(); ++i) {
      const Value& t = tools->items()[i];
      const std::string where = "tools[" + std::to_string(i) + "]";
      if (!t.is_object()) return refuse(where + " must be an object", where);
      const Value* type = t.find("type");
      if (type != nullptr &&
          (!type->is_string() || type->as_string() != "function"))
        return refuse(where + ".type must be \"function\"", where + ".type");
      const Value* fn = t.find("function");
      if (fn != nullptr && !fn->is_object())
        return refuse(where + ".function must be an object",
                      where + ".function");
      const Value& def = fn != nullptr ? *fn : t;
      const Value* name = def.find("name");
      if (!api_name_ok(name))
        return refuse(where + ".function.name is required and must be a "
                      "1-64 character string of letters, digits, underscores or dashes",
                      where + ".function.name");
      const Value* params = def.find("parameters");
      if (std::find(tool_names.begin(), tool_names.end(), name->as_string()) != tool_names.end())
        return refuse("tool names must be unique", where + ".function.name");
      if (const auto* strict = optional_field(def, "strict")) {
        if (!strict->is_bool()) return refuse("strict must be a boolean", where + ".function.strict");
        if (strict->as_bool() && !constraints_available())
          return refuse("strict tools require constrained decoding", where + ".function.strict",
                        "constrained_decoding_unsupported");
      }
      if (const auto* description = def.find("description"))
        if (!description->is_string()) return refuse("description must be a string", where + ".function.description");
      if (params != nullptr && !params->is_object())
        return refuse(where + ".function.parameters must be an object (a "
                      "JSON schema)",
                      where + ".function.parameters");
      tool_names.emplace_back(name->as_string());
    }
  }
  const bool have_tools = tools != nullptr && !tools->items().empty();
  if (have_tools && !tool_calls_available())
    return refuse(
        "tools cannot be served: this model's tokenizer has no tool-call "
        "markers, so the service could not parse the model's calls",
        "tools", "tools_unsupported");

  // ---- tool_choice --------------------------------------------------------
  enum class Choice { kAuto, kNone, kRequired, kNamed };
  Choice choice = Choice::kAuto;
  std::string named;
  if (const Value* tc = body.find("tool_choice")) {
    if (!have_tools && !(tc->is_string() && tc->as_string() == "none"))
      return refuse("tool_choice requires a non-empty tools array",
                    "tool_choice");
    if (tc->is_string()) {
      const std::string_view s = tc->as_string();
      if (s == "auto")
        choice = Choice::kAuto;
      else if (s == "none")
        choice = Choice::kNone;
      else if (s == "required")
        choice = Choice::kRequired;
      else
        return refuse("tool_choice must be \"auto\", \"none\", \"required\" "
                      "or {\"type\": \"function\", \"function\": {\"name\": "
                      "…}}",
                      "tool_choice");
    } else if (tc->is_object()) {
      const Value* type = tc->find("type");
      if (type && type->is_string() && type->as_string() == "allowed_tools") {
        if (!constraints_available())
          return refuse("allowed_tools requires constrained decoding", "tool_choice",
                        "constrained_decoding_unsupported");
        const auto* allowed = tc->find("allowed_tools");
        if (!allowed || !allowed->is_object())
          return refuse("allowed_tools must be an object", "tool_choice.allowed_tools");
        const auto* mode = allowed->find("mode");
        const auto* subset = allowed->find("tools");
        if (!mode || !mode->is_string() || (mode->as_string() != "auto" && mode->as_string() != "required"))
          return refuse("allowed_tools.mode must be auto or required", "tool_choice.allowed_tools.mode");
        if (!subset || !subset->is_array() || subset->items().empty())
          return refuse("allowed_tools.tools must be a non-empty array", "tool_choice.allowed_tools.tools");
        std::vector<Value> selected;
        std::unordered_set<std::string> seen;
        for (const auto& ref : subset->items()) {
          const auto* kind = ref.find("type");
          const bool custom = kind && kind->is_string() && kind->as_string() == "custom";
          const auto* fn = ref.find(custom ? "custom" : "function");
          const auto* name = fn && fn->is_object() ? fn->find("name") : nullptr;
          if (!kind || !kind->is_string() || (!custom && kind->as_string() != "function") || !name || !name->is_string() || is_custom(name->as_string()) != custom)
            return refuse("allowed tool must name a declared function or custom tool of the same type", "tool_choice.allowed_tools.tools");
          const std::string key(name->as_string());
          const auto pos = std::find(tool_names.begin(), tool_names.end(), key);
          if (pos == tool_names.end() || !seen.insert(key).second)
            return refuse("allowed tools must name distinct declared functions", "tool_choice.allowed_tools.tools");
          selected.push_back(tools->items()[static_cast<size_t>(pos - tool_names.begin())]);
        }
        allowed_tools = Value::make_array(std::move(selected));
        tools = &allowed_tools;
        choice = mode->as_string() == "required" ? Choice::kRequired : Choice::kAuto;
      } else {
        const bool custom = type && type->is_string() && type->as_string() == "custom";
        if (type != nullptr &&
            (!type->is_string() || (type->as_string() != "function" && !custom)))
          return refuse("tool_choice.type must be function or custom",
                        "tool_choice.type");
        const Value* fn = tc->find(custom ? "custom" : "function");
        const std::string name_param = custom ? "tool_choice.custom.name" : "tool_choice.function.name";
        const Value* name = fn != nullptr && fn->is_object() ? fn->find("name")
                                                              : nullptr;
        if (name == nullptr || !name->is_string())
          return refuse(name_param + " must be a string", name_param);
        named = std::string(name->as_string());
        if (std::find(tool_names.begin(), tool_names.end(), named) ==
            tool_names.end())
          return refuse("tool_choice names '" + named +
                            "', which is not one of the request's tools",
                        name_param);
        if (is_custom(named) != custom) return refuse("tool_choice type does not match the declared tool", "tool_choice.type");
        choice = Choice::kNamed;
      }
    } else {
      return refuse("tool_choice must be a string or an object", "tool_choice");
    }
  }

  // ---- parallel_tool_calls ----------------------------------------------
  bool parallel = true;
  if (const Value* ptc = body.find("parallel_tool_calls")) {
    if (!ptc->is_bool())
      return refuse("parallel_tool_calls must be a boolean",
                    "parallel_tool_calls");
    parallel = ptc->as_bool(true);
  }

  // ---- the grammar (M6 6g) ---------------------------------------------
  // tool_choice none / required / named and parallel_tool_calls false are
  // enforced by constrained decoding: the pick's mask on every rank.
  {
    using dgpp::text::GrammarSpec;
    GrammarSpec& g = plan->grammar;
    switch (choice) {
      case Choice::kAuto:
        // auto arms the grammar too (M6 6i): calls at will, but every call
        // well-formed — a known name, the closed keys, typed values.
        g.mode = have_tools ? GrammarSpec::Mode::kAuto : GrammarSpec::Mode::kNone;
        break;
      case Choice::kNone:
        g.mode = have_tools ? GrammarSpec::Mode::kForbidCalls : GrammarSpec::Mode::kNone;
        break;
      case Choice::kRequired: g.mode = GrammarSpec::Mode::kRequired; break;
      case Choice::kNamed:
        g.mode = GrammarSpec::Mode::kNamed;
        g.named = named;
        break;
    }
    g.parallel = parallel;
    if (g.active() && !constraints_available()) {
      if (responses && (responses->compact || (positioned && choice == Choice::kNone)))
        return refuse("disabling tools retained in the prompt requires a tool-call mask", "tools");
      // tool_choice none is served by leaving the tools out of the render
      // on any engine (the grammar is belt and braces), and auto with
      // parallel calls asked for no guarantee; required, named and
      // parallel_tool_calls false are guarantees only a masked pick gives.
      if (choice == Choice::kNone || (choice == Choice::kAuto && parallel)) {
        g = GrammarSpec{};
      } else {
        const char* field = choice == Choice::kAuto ? "parallel_tool_calls"
                                                    : "tool_choice";
        return refuse(
            std::string(field) +
                " cannot be enforced on this engine (it has no constrained "
                "decoding); omit it — tool_choice auto with "
                "parallel_tool_calls true is served",
            field, "constrained_decoding_unsupported");
      }
    }
    if (g.active()) {
      for (size_t i = 0; i < tools->items().size(); ++i) {
        const Value& t = tools->items()[i];
        const Value* fn = t.find("function");
        const Value& def = fn != nullptr && fn->is_object() ? *fn : t;
        // The closed key set and the typed arguments (M6 6g / 6i); a
        // strict function outside the enforceable subset is a 400 naming
        // the keyword path, a non-strict one leaves that value free.
        std::vector<std::string> warnings, notes;
        try {
          // The formats whose arguments are not GLM's typed values keep
          // every property's schema: MiniMax's recursive XML, Inkling 2's
          // JSON call body and the JSON call format's.
          const bool inkling = markers_.tool_format() == dgpp::text::ToolFormat::kInkling;
          const bool json_call = markers_.tool_format() == dgpp::text::ToolFormat::kJsonCall;
          const bool mistral = markers_.tool_format() == dgpp::text::ToolFormat::kMistral;
          g.tools.push_back(
              dgpp::text::grammar_tool_from_function(def, &warnings, &notes,
                markers_.tool_format() == dgpp::text::ToolFormat::kMiniMax || inkling || json_call || mistral));
          // Refuse a schema the call grammar cannot compile at the request
          // boundary, before a worker or a peer rank configures it.
          if (mistral) (void)dgpp::text::compile_json_call_schema({&g.tools.back()}, "", "parameters");
          if (json_call) (void)dgpp::text::compile_json_call_schema({&g.tools.back()}, "arguments", "parameters");
          if (inkling) {
            GrammarSpec one;
            one.mode = GrammarSpec::Mode::kAuto;
            one.tools.push_back(g.tools.back());
            // Refuse a schema the call grammar cannot compile at the
            // request boundary, before a worker or a peer rank configures it.
            dgpp::text::InklingToolGrammar validate(nullptr, one);
          }
          if (markers_.tool_format() == dgpp::text::ToolFormat::kGlimmer) {
            GrammarSpec one;
            one.mode = GrammarSpec::Mode::kAuto;
            one.tools.push_back(g.tools.back());
            dgpp::text::GlimmerToolGrammar validate(nullptr, one);
          }
          if (markers_.tool_format() == dgpp::text::ToolFormat::kMiniMax) {
            GrammarSpec one;
            one.tools.push_back(g.tools.back());
            // Refuse unrepresentable XML schemas at the request boundary,
            // before a worker or a peer rank configures its grammar.
            dgpp::text::MiniMaxToolGrammar validate(nullptr, one);
          }
        } catch (const std::invalid_argument& e) {
          const std::string prefix =
              "tools[" + std::to_string(i) + "]" + (fn != nullptr ? ".function." : ".");
          const std::string what = e.what();
          const size_t colon = what.find(':');
          return refuse(prefix + what,
                        prefix + (colon == std::string::npos ? what : what.substr(0, colon)),
                        "unsupported_schema");
        }
        for (const std::string& w : warnings) log_tool_schema_note(true, i, w);
        for (const std::string& n : notes) log_tool_schema_note(false, i, n);
        // The DSML invoke names the tool as the schema lists it —
        // "namespace::name" under a namespace — and the grammar's targets
        // must spell the same (the parser strips the namespace again).
        // DeepSeek-V4's dialect has no namespaces: the schema lists the
        // function's name as given, and so does the grammar.
        if (markers_.dsml_namespaces()) {
          try {
            g.tools.back().name = dgpp::text::Dsv41Prompt::qualified_tool_name(t);
          } catch (const std::exception& e) {
            const std::string prefix = "tools[" + std::to_string(i) + "]";
            return refuse(prefix + ": " + e.what(), prefix, "invalid_request_error");
          }
        }
      }
      // A named choice under DSML names the function; the target is its
      // qualified spelling.
      if (g.mode == GrammarSpec::Mode::kNamed && markers_.dsml_namespaces())
        for (const dgpp::text::GrammarTool& tool : g.tools)
          if (tool.name == g.named || (tool.name.size() > g.named.size() + 2 &&
                                       tool.name.compare(tool.name.size() - g.named.size() - 2, std::string::npos,
                                                         "::" + g.named) == 0))
            g.named = tool.name;
    }
  }

  // ---- response_format (M6 6h) -------------------------------------------
  // json_object and json_schema are guarantees of the same masked pick: the
  // content is one JSON text (an object in json_object mode; conforming to
  // the schema in json_schema mode), then the turn ends. The prompt is
  // untouched; the model reasons first when the template opens thinking.
  if (const Value* rf = body.find("response_format")) {
    if (!rf->is_object())
      return refuse("response_format must be an object", "response_format");
    const Value* type = rf->find("type");
    if (type == nullptr || !type->is_string())
      return refuse("response_format.type must be a string", "response_format.type");
    const std::string_view kind = type->as_string();
    if (kind != "text" && kind != "json_object" && kind != "json_schema")
      return refuse("response_format.type must be \"text\", \"json_object\" or "
                    "\"json_schema\"",
                    "response_format.type");
    if (kind != "text") {
      if (!constraints_available())
        return refuse(
            "response_format json_object / json_schema cannot be enforced "
            "on this engine (it has no constrained decoding)",
            "response_format", "constrained_decoding_unsupported");
      using dgpp::text::GrammarSpec;
      GrammarSpec& g = plan->grammar;
      // A required/named choice still owes a tool call. Auto can choose
      // either a call or the structured answer; none forces the answer.
      if (!have_tools || choice == Choice::kNone)
        g.mode = GrammarSpec::Mode::kJson;
      else if (choice == Choice::kAuto)
        g.mode = GrammarSpec::Mode::kJsonOrTools;
      if (kind == "json_schema") {
        const Value* js = rf->find("json_schema");
        if (js == nullptr || !js->is_object())
          return refuse("response_format.json_schema must be an object",
                        "response_format.json_schema");
        const Value* name = js->find("name");
        if (!api_name_ok(name))
          return refuse("response_format.json_schema.name must contain 1-64 "
                        "letters, digits, underscores or dashes",
                        "response_format.json_schema.name");
        const Value* strict_v = js->find("strict");
        if (strict_v != nullptr && !strict_v->is_bool() && !strict_v->is_null())
          return refuse("response_format.json_schema.strict must be a boolean",
                        "response_format.json_schema.strict");
        const bool strict = strict_v != nullptr && strict_v->as_bool(false);
        const Value* schema = js->find("schema");
        if (schema != nullptr && !schema->is_object())
          return refuse("response_format.json_schema.schema must be an object "
                        "(a JSON schema)",
                        "response_format.json_schema.schema");
        if (schema != nullptr) {
          // Compile here to refuse loudly: the subset is type, properties,
          // required, additionalProperties, items, minItems, maxItems,
          // enum, const, anyOf. strict: anything outside it is a 400 naming
          // the keyword; otherwise the schema falls back to free JSON with a
          // warning (OpenAI's non-strict mode promises no conformance).
          try {
            dgpp::text::compile_json_schema(*schema);
            g.json_schema = dgpp::text::json_text_of(*schema);
          } catch (const std::invalid_argument& e) {
            const std::string what = e.what();  // "schema.<path>: reason"
            const size_t colon = what.find(':');
            const std::string where =
                "response_format.json_schema." +
                (colon == std::string::npos ? std::string("schema") : what.substr(0, colon));
            if (strict)
              return refuse("response_format.json_schema.schema cannot be enforced: " +
                                what,
                            where, "unsupported_schema");
            DGPP_LOG_WARN(
                "serve: response_format json_schema '{}' is not strict and "
                "its schema is outside the enforceable subset ({}); serving "
                "it as json_object",
                std::string(name->as_string()), what);
            g.json_schema.clear();
          }
        }
      }
      if (!g.has_json()) g.json_schema.clear();  // required/named: tool-call turn
    }
  }

  // ---- reasoning_effort / chat_template_kwargs --------------------------
  std::optional<std::string> effort;
  if (const Value* re = optional_field(body, "reasoning_effort")) {
    if (re->is_string()) effort = request_reasoning_effort(re->as_string());
    if (!effort)
      return refuse("reasoning_effort must be none, minimal, low, medium, high, xhigh or max",
                    "reasoning_effort");
  }
  // Merge by exact key before validating/rendering. Explicit false is an
  // override; an omitted key inherits its server default. Top-level history
  // fields remain ignored provider extensions.
  std::vector<Member> kwargs = default_chat_template_kwargs_.members();
  std::unordered_set<std::string> seen_kwargs;
  if (const Value* kw = body.find("chat_template_kwargs")) {
    if (!kw->is_object())
      return refuse("chat_template_kwargs must be an object", "chat_template_kwargs");
    for (const Member& m : kw->members()) {
      const std::string where = "chat_template_kwargs." + m.key;
      if (!seen_kwargs.insert(m.key).second) return refuse("duplicate template parameter", where);
      auto existing = std::find_if(kwargs.begin(), kwargs.end(),
                                   [&](const Member& d) { return d.key == m.key; });
      if (existing == kwargs.end()) kwargs.push_back(m);
      else *existing = m;
    }
  }
  // A top-level request effort also overrides a server effort default.
  // Conflicts between two explicit request spellings retain their validation.
  if (effort && !seen_kwargs.contains("reasoning_effort"))
    std::erase_if(kwargs, [](const Member& m) { return m.key == "reasoning_effort"; });
  std::vector<Member> extra;
  for (const Member& m : kwargs) {
    const std::string where = "chat_template_kwargs." + m.key;
    if (is_history_kwarg(m.key)) {
      if (!m.value.is_bool()) return refuse(where + " must be a boolean", where);
      // History controls retain their native names, as in vLLM. The
      // template determines their meaning; no cross-name aliases or
      // conflict checks are applied, including for preserve_reasoning.
      extra.push_back(m);
    } else if (m.key == "reasoning_effort") {
      const std::optional<std::string> named =
          m.value.is_string() ? request_reasoning_effort(m.value.as_string()) : std::nullopt;
      if (!named)
        return refuse(where + " must be none, minimal, low, medium, high, xhigh or max",
                      where);
      if (effort.has_value() && *effort != *named)
        return refuse("reasoning_effort and chat_template_kwargs."
                      "reasoning_effort disagree; send one",
                      where);
      effort = named;
    } else if (m.key == "enable_thinking") {
      // A knob of the templates that read it (Qwen3.8-Flash-Next,
      // GLM-4.7: false closes the think block in the generation prompt);
      // GLM-5.3-Flash's never does — thinking is always on there.
      if (!frontend_->template_reads("enable_thinking"))
        return refuse(
            "this template has no enable_thinking knob; use reasoning_effort",
            where, "unsupported_parameter");
      if (!m.value.is_bool()) return refuse(where + " must be a boolean", where);
      extra.push_back(m);
    } else if (m.key == "thinking") {
      // The vLLM DeepSeek-V4.1 template's name for the same switch
      // (2026-09-14): an alias of enable_thinking, so a client written
      // for that stack turns thinking off here too.
      if (!frontend_->template_reads("enable_thinking"))
        return refuse(
            "this template has no thinking knob; use reasoning_effort",
            where, "unsupported_parameter");
      if (!m.value.is_bool()) return refuse(where + " must be a boolean", where);
      Member alias = m;
      alias.key = "enable_thinking";
      extra.push_back(alias);
    } else {
      return refuse(where + " is not a knob of this template (it reads "
                    "enable_thinking / thinking, preserve_reasoning, "
                    "native history controls (preserve_thinking / preserved_thinking / clear_thinking / "
                    "drop_thinking / truncate_history_thinking) and "
                    "reasoning_effort)",
                    where, "unsupported_parameter");
    }
  }

  // Resolve effort once, before rendering, including conflicts with either
  // spelling of the explicit thinking switch. Do not silently override it.
  std::optional<bool> thinking;
  for (const auto& m : extra) {
    if (m.key != "enable_thinking") continue;
    if (thinking && *thinking != m.value.as_bool())
      return refuse("thinking and enable_thinking disagree", "chat_template_kwargs.thinking");
    thinking = m.value.as_bool();
  }
  if (thinking) {
    std::erase_if(extra, [](const auto& m) { return m.key == "enable_thinking"; });
    extra.push_back({"enable_thinking", Value::make_bool(*thinking)});
  }
  if (effort) {
    ModelFrontend::ReasoningSettings settings;
    try { settings = frontend_->reasoning_settings(*effort); }
    catch (const std::invalid_argument& e) {
      return refuse(e.what(), "reasoning_effort", "unsupported_reasoning_effort");
    }
    if (thinking && ((*effort == "none") == *thinking))
      return refuse("reasoning_effort conflicts with the explicit thinking switch",
                    "chat_template_kwargs.enable_thinking");
    if (settings.enable_thinking && !thinking)
      extra.push_back({"enable_thinking", Value::make_bool(*settings.enable_thinking)});
    effort = settings.effort;
  }

  // ---- messages: validate and normalize ----------------------------------
  std::vector<Value> msgs;
  msgs.reserve(messages->items().size());
  for (size_t i = 0; i < messages->items().size(); ++i) {
    const Value& msg = messages->items()[i];
    const std::string where = "messages[" + std::to_string(i) + "]";
    if (!msg.is_object()) return refuse(where + " must be an object", where);
    const Value* role = msg.find("role");
    if (role == nullptr || !role->is_string())
      return refuse(where + ".role is required and must be a string",
                    where + ".role");
    // OpenAI's "developer" role is the renamed "system"; render it as such.
    const std::string_view raw_role = role->as_string();
    const std::string_view r = raw_role == "developer" ? "system" : raw_role;
    if (r != "system" && r != "user" && r != "assistant" && r != "tool")
      return refuse(where + ".role '" + std::string(r) +
                        "' is not one this template renders (developer, system, user, "
                        "assistant, tool)",
                    where + ".role");
    const Value* content = msg.find("content");
    Value normalized_content;
    for (const char* field : {"audio", "function_call"})
      if (optional_field(msg, field))
        return refuse("this message feature is not supported", where + "." + field, "unsupported_parameter");
    if (const auto* name = msg.find("name"))
      if (!name->is_string()) return refuse("name must be a string", where + ".name");
    const auto* refusal = optional_field(msg, "refusal");
    if (refusal && (r != "assistant" || !refusal->is_string()))
      return refuse("refusal must be a string on an assistant message", where + ".refusal");
    if ((!content || content->is_null()) && refusal) content = refusal;
    // Anthropic-style thinking parts in assistant history (Claude Code echoes them back
    // through LiteLLM) fold into reasoning_content, which the template already renders.
    std::string thinking_text;
    bool saw_thinking = false;
    if (content && content->is_array() && r != "tool") {
      std::vector<Value> parts;
      for (size_t j = 0; j < content->items().size(); ++j) {
        const auto& part = content->items()[j];
        const std::string at = where + ".content[" + std::to_string(j) + "]";
        const auto* type = part.find("type");
        if (!part.is_object() || !type || !type->is_string())
          return refuse("content part must be an object with a type", at);
        if (part.find("prompt_cache_breakpoint"))
          return refuse("explicit cache breakpoints are not supported", at + ".prompt_cache_breakpoint", "unsupported_parameter");
        if (r == "assistant" && (type->as_string() == "thinking" || type->as_string() == "redacted_thinking")) {
          if (type->as_string() == "thinking") {
            const auto* t = part.find("thinking");
            if (t && !t->is_string()) return refuse("thinking must be a string", at + ".thinking");
            if (t && !t->as_string().empty()) {
              if (!thinking_text.empty()) thinking_text += "\n\n";
              thinking_text += t->as_string();
            }
          }
          saw_thinking = true;
          continue;
        }
        if (type->as_string() == "image_url" || type->as_string() == "video_url") {
          const bool video = type->as_string() == "video_url";
          const std::string field = video ? "video_url" : "image_url";
          if (r != "user")
            return refuse("media inputs require a user message", at + ".type",
                          "unsupported_content_type");
          if (video ? (!frontend_->supports_video() || !engine_->supports_video())
                    : (!frontend_->supports_images() || !engine_->supports_images()))
            return refuse(video ? "the served model does not support video inputs"
                                : "the served model does not support image inputs",
                          at + ".type", "unsupported_content_type");
          const auto* image = part.find(field);
          if (!image || !image->is_object())
            return refuse(field + " must be an object", at + "." + field);
          parts.push_back(part);
          continue;
        }
        const bool is_refusal = r == "assistant" && type->as_string() == "refusal";
        if (is_refusal && content->items().size() != 1)
          return refuse("a refusal part must be the only content part", at);
        if (type->as_string() != "text" && !is_refusal)
          return refuse("this model accepts text content only", at + ".type", "unsupported_content_type");
        const auto* text = part.find(is_refusal ? "refusal" : "text");
        if (!text || !text->is_string()) return refuse("content part text must be a string", at);
        if (is_refusal) {
          parts.push_back(
              Value::make_object({{"type", Value::make_string("text")}, {"text", *text}}));
        } else {
          parts.push_back(part);
        }
      }
      // only thinking parts: the visible content is empty
      normalized_content = (saw_thinking && parts.empty()) ? Value::make_string("")
                                                            : Value::make_array(std::move(parts));
      content = &normalized_content;
    }
    std::vector<Member> members;
    members.reserve(msg.members().size() + 1);
    bool content_written = false;
    if (r == "assistant") {
      const Value* tcs = msg.find("tool_calls");
      std::vector<Value> calls;
      if (tcs != nullptr) {
        if (!tcs->is_array())
          return refuse(where + ".tool_calls must be an array",
                        where + ".tool_calls");
        for (size_t j = 0; j < tcs->items().size(); ++j) {
          Value tc = tcs->items()[j];
          const std::string at = where + ".tool_calls[" + std::to_string(j) + "]";
          if (!tc.is_object()) return refuse(at + " must be an object", at);
          if (const auto* type = tc.find("type"); type && type->is_string() && type->as_string() == "custom") {
            const auto* id = tc.find("id");
            if (!id || !id->is_string() || id->as_string().empty())
              return refuse("custom tool history requires a nonempty call id", at + ".id");
            const auto* custom = tc.find("custom");
            const auto* name = custom ? custom->find("name") : nullptr;
            const auto* input = custom ? custom->find("input") : nullptr;
            if (!custom || !custom->is_object() || !api_name_ok(name) || !input || !input->is_string())
              return refuse("custom tool history requires name and string input", at + ".custom");
            std::vector<Member> fields;
            if (const auto* id = tc.find("id")) fields.push_back({"id", *id});
            fields.push_back({"type", Value::make_string("function")});
            fields.push_back({"function", Value::make_object({{"name", *name},
              {"arguments", Value::make_object({{"input", *input}})}})});
            tc = Value::make_object(std::move(fields));
          }
          const Value* type = tc.find("type");
          if (type != nullptr &&
              (!type->is_string() || type->as_string() != "function"))
            return refuse(at + ".type must be \"function\"", at + ".type");
          const Value* id = tc.find("id");
          if (id != nullptr && !id->is_string())
            return refuse(at + ".id must be a string", at + ".id");
          const Value* fn = tc.find("function");
          if (fn == nullptr || !fn->is_object())
            return refuse(at + ".function must be an object", at + ".function");
          const Value* name = fn->find("name");
          if (name == nullptr || !name->is_string())
            return refuse(at + ".function.name must be a string",
                          at + ".function.name");
          // arguments: the OpenAI wire form is a JSON-object STRING; the
          // template iterates a mapping — parse it here (vLLM's
          // postprocess does the same); an object passes through.
          Value args_value;
          if (const Value* args = fn->find("arguments")) {
            if (args->is_object()) {
              args_value = *args;
            } else if (args->is_string()) {
              try {
                dgpp::minijson::ParseResult pr = dgpp::minijson::parse_document(args->as_string());
                if (!pr.root.is_object()) throw std::runtime_error("not an object");
                args_value = std::move(pr.root);
              } catch (const std::exception& e) {
                return refuse(at + ".function.arguments must be a JSON object "
                              "or the string of one (" + e.what() + ")",
                              at + ".function.arguments");
              }
            } else {
              return refuse(at + ".function.arguments must be a JSON object "
                            "or the string of one",
                            at + ".function.arguments");
            }
          } else {
            args_value = Value::make_object({});
          }
          // A call the model wrote in an earlier reply goes back as the model
          // wrote it, whatever key order and spelling the client returned,
          // so the prompt repeats that reply token for token. The value is
          // the same: nothing but an equal value recalls a text.
          if (call_text_)
            if (std::optional<std::string> written = call_text_->recall(name->as_string(), args_value))
              args_value = Value::make_owned_string(std::move(*written));
          std::vector<Member> fn_members;
          for (const Member& fm : fn->members())
            if (fm.key != "arguments") fn_members.push_back(fm);
          fn_members.push_back(Member{"arguments", std::move(args_value)});
          std::vector<Member> tc_members;
          for (const Member& tm : tc.members())
            if (tm.key != "function") tc_members.push_back(tm);
          tc_members.push_back(
              Member{"function", Value::make_object(std::move(fn_members))});
          calls.push_back(Value::make_object(std::move(tc_members)));
        }
      }
      const bool has_calls = !calls.empty();
      if (content == nullptr || content->is_null()) {
        if (!has_calls)
          return refuse(where + ".content is required for an assistant "
                        "message without tool_calls",
                        where + ".content");
      } else if (!content_form_ok(*content)) {
        return refuse(where + ".content must be a string or an array of "
                      "content parts",
                      where + ".content");
      }
      if (const Value* rc = msg.find("reasoning_content"))
        if (!rc->is_string() && !rc->is_null())
          return refuse(where + ".reasoning_content must be a string",
                        where + ".reasoning_content");
      for (const Member& m : msg.members()) {
        if (m.key == "content") {
          members.push_back(Member{"content", (content->is_null()
                                                   ? Value::make_string("")
                                                   : *content)});
          content_written = true;
        } else if (m.key == "tool_calls") {
          if (has_calls)
            members.push_back(Member{"tool_calls", Value::make_array(calls)});
        } else if (m.key == "reasoning_content" && m.value.is_null()) {
          // a null reasoning_content is "none" — the template tests
          // `is string`, so drop it
        } else {
          members.push_back(m);
        }
      }
      if (!content_written)
        members.push_back(Member{"content", Value::make_string("")});
      if (!thinking_text.empty()) {
        const Value* rc = msg.find("reasoning_content");
        if (rc == nullptr || rc->is_null())
          members.push_back(Member{"reasoning_content", Value::make_owned_string(thinking_text)});   // owned: thinking_text dies with this loop
      }
    } else if (r == "tool") {
      if (content == nullptr || !(content->is_string() || content->is_array()))
        return refuse(where + ".content is required for a tool message: a "
                      "string, or the template's list of outputs / tool "
                      "references",
                      where + ".content");
      bool standard_content = content->is_string();
      if (content->is_array()) {
        std::string text;
        bool all_text = true;
        for (const auto& part : content->items()) {
          if (!part.is_object()) return refuse("tool content parts must be objects", where + ".content");
          if (const auto* type = part.find("type")) {
            if (!type->is_string() || type->as_string() != "text")
              return refuse("this model accepts text content only", where + ".content", "unsupported_content_type");
            const auto* value = part.find("text");
            if (!value || !value->is_string()) return refuse("text must be a string", where + ".content");
            if (part.find("prompt_cache_breakpoint"))
              return refuse("explicit cache breakpoints are not supported", where + ".content", "unsupported_parameter");
            text += value->as_string();
          } else {
            // Preserve the existing template-specific output/reference list.
            all_text = false;
          }
        }
        if (all_text) {
          normalized_content = Value::make_owned_string(std::move(text));
          content = &normalized_content;
          standard_content = true;
        }
      }
      const Value* id = msg.find("tool_call_id");
      if ((standard_content && !id) || (id && !id->is_string()))
          return refuse(where + ".tool_call_id must be a string",
                        where + ".tool_call_id");
      for (const Member& m : msg.members())
        members.push_back(m.key == "content" ? Member{"content", *content} : m);
    } else {
      if (content == nullptr || !content_form_ok(*content))
        return refuse(where + ".content is required and must be a string or "
                      "an array of content parts",
                      where + ".content");
      for (const Member& m : msg.members())
        members.push_back(m.key == "content" ? Member{"content", *content} : m);
    }
    // The normalized role must reach the template (developer -> system);
    // the member copies above carried the original value.
    if (r != raw_role)
      for (Member& mm : members)
        if (mm.key == "role") mm.value = Value::make_owned_string("system");
    if (r == "assistant" && refusal)
      for (auto& m : members)
        if (m.key == "content" && (!msg.find("content") || msg.find("content")->is_null())) m.value = *content;
    msgs.push_back(Value::make_object(std::move(members)));
  }

  // ---- the template globals ----------------------------------------------
  if (responses && markers_.tool_format() == dgpp::text::ToolFormat::kQwenXml) {
    try {
      prepare_qwen_responses_history(msgs);
    } catch (const std::invalid_argument& e) {
      return refuse(e.what(), "input");
    }
  }
  std::vector<Member> globals;
  globals.push_back(Member{"messages", Value::make_array(std::move(msgs))});
  const auto* render_tools = positioned ? &prefix_tools : tools;
  if (render_tools && !render_tools->items().empty() &&
      (choice != Choice::kNone || (responses && responses->compact))) {
    // Keep function fields in their original wrapped or flat shape, plus
    // DeepSeek-V4.1 namespaces so rendered names agree with the tool grammar.
    // Omit unrelated metadata, such as BFCL's function-level response schemas.
    // DGPP_TOOLS_RAW=1 renders the tools verbatim.
    static const bool raw = std::getenv("DGPP_TOOLS_RAW") != nullptr;
    if (raw) {
      globals.push_back(Member{"tools", *render_tools});
    } else {
      const bool dsml = markers_.dsml_namespaces();
      const auto keep_function_field = [dsml](std::string_view key) {
        return key == "name" || key == "description" || key == "parameters" || key == "strict" ||
               (dsml && key == "namespace");
      };
      std::vector<Value> clean;
      for (const Value& t : render_tools->items()) {
        if (!t.is_object()) {
          clean.push_back(t);
          continue;
        }
        const bool flat = t.find("function") == nullptr;
        std::vector<Member> tm;
        for (const Member& m : t.members()) {
          if (m.key == "type" || (dsml && m.key == "namespace") ||
              (flat && keep_function_field(m.key))) {
            tm.push_back(m);
          } else if (m.key == "function" && m.value.is_object()) {
            std::vector<Member> fm;
            for (const Member& f : m.value.members())
              if (keep_function_field(f.key)) fm.push_back(f);
            tm.push_back(Member{"function", Value::make_object(std::move(fm))});
          }
        }
        clean.push_back(Value::make_object(std::move(tm)));
      }
      globals.push_back(Member{"tools", Value::make_array(std::move(clean))});
    }
  }
  if (effort.has_value())
    globals.push_back(
        Member{"reasoning_effort", Value::make_owned_string(*effort)});
  if (markers_.tool_format() == dgpp::text::ToolFormat::kGlimmer && plan->grammar.has_json() &&
      !plan->grammar.json_schema.empty()) {
    if (const Value* rf = body.find("response_format")) globals.push_back(Member{"response_format", *rf});
  }
  for (Member& m : extra) globals.push_back(std::move(m));
  plan->globals = Value::make_object(std::move(globals));
  plan->tools_requested = have_tools;
  if (have_tools) plan->schemas = dgpp::text::ToolSchemas(*tools);
  return true;
}

// ---------------------------------------------------------------------------
// The error contract: the OpenAI error object, never a bare string.
// ---------------------------------------------------------------------------

void GenerationService::respond_error(HttpResponseWriter& w, int status,
                                      const std::string& message,
                                      const std::string& type,
                                      const std::string& param,
                                      const std::string& code) {
  PreparedRequest result;
  respond_error(result, status, message, type, param, code);
  if (status >= 400 && status < 500) {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.record_rejection(result.rejection);
  }
  w.respond(status, "application/json", std::move(result.error->body));
}

void GenerationService::respond_error(PreparedRequest& w, int status, const std::string& message,
                                      const std::string& type, const std::string& param,
                                      const std::string& code) {
  if (code == "unknown_route") w.rejection = Stats::kUnknownRoute;
  else if (code == "context_length_exceeded") w.rejection = Stats::kContext;
  else if (param == "model") w.rejection = Stats::kModel;
  else w.rejection = Stats::kInvalidRequest;
  std::string body = "{\"error\":{\"message\":";
  append_json_string(&body, message);
  body.append(",\"type\":");
  append_json_string(&body, type);
  body.append(",\"param\":");
  if (param.empty())
    body.append("null");
  else
    append_json_string(&body, param);
  body.append(",\"code\":");
  if (code.empty())
    body.append("null");
  else
    append_json_string(&body, code);
  body.append("}}");
  w.error = FileResponse{status, "application/json", std::move(body)};
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

void GenerationService::handle(const HttpRequest& req,
                               HttpResponseWriter& w) {
  const std::string& p = req.path;
  if (p == "/v1/files" || p.starts_with("/v1/files/")) {
    enqueue_file_work(req, w, false);
    return;
  }
  if (p == "/v1/chat/completions" || p == "/v1/completions" || p == "/v1/responses") {
    if (req.method != "POST") {
      respond_error(w, 405, req.method + " is not allowed here; use POST",
                    "invalid_request_error");
      return;
    }
    enqueue_preparation(req, w);
    return;
  }
  if (p == "/v1/models" || p.rfind("/v1/models/", 0) == 0) {
    if (req.method != "GET") {
      respond_error(w, 405, req.method + " is not allowed here; use GET",
                    "invalid_request_error");
      return;
    }
    route_models(req, w);
    return;
  }
  if (p == "/health") {
    if (req.method != "GET") {
      respond_error(w, 405, "use GET for health", "invalid_request_error");
      return;
    }
    route_health(w);
    return;
  }
  if (p == "/metrics/prometheus") {
    if (req.method != "GET") {
      respond_error(w, 405, "use GET for metrics", "invalid_request_error");
      return;
    }
    route_metrics_prometheus(w);
    return;
  }
  if (p == "/metrics" || p == "/v1/metrics") {
    if (req.method != "GET") {
      respond_error(w, 405, "use GET for metrics", "invalid_request_error");
      return;
    }
    route_metrics(w);
    return;
  }
  respond_error(w, 404, "unknown route: " + req.method + " " + p,
                "invalid_request_error", "", "unknown_route");
}

void GenerationService::route_health(HttpResponseWriter& w) const {
  std::string failure;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (failed_) failure = failure_;
  }
  if (!failure.empty()) {
    // The engine failed (the v1 failure semantics): the process is on its
    // way out; a probe sees the reason, not a green light.
    w.respond(503, "application/json",
              "{\"status\":\"failed\",\"model\":" + json_string(cfg_.model_id) +
                  ",\"error\":" + json_string(failure) + "}");
    return;
  }
  w.respond(200, "application/json",
            "{\"status\":\"ok\",\"model\":" + json_string(cfg_.model_id) +
                "}");
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions
// ---------------------------------------------------------------------------

bool GenerationService::validate_chat_parameters(const minijson::Value& body, PreparedRequest& w) {
  const auto refuse = [&](const std::string& param, const std::string& message,
                          const std::string& code = "unsupported_parameter") {
    respond_error(w, 400, message, "invalid_request_error", param, code);
    return false;
  };
  // Compatible clients forward provider-specific options (for example
  // OpenCode's preserveThinking) at the top level. Preserve our historical
  // tolerance for unknown extensions; they do not become template globals
  // or generation settings. Reject known unsupported API features explicitly,
  // and validate the fields we implement in their respective parsers.
  const std::unordered_set<std::string> unsupported = {
      "web_search_options", "functions", "function_call", "prompt_cache_options"};
  const std::unordered_set<std::string> nullable_unsupported = {
      "audio",     "prediction",     "moderation", "prompt_cache_retention",
      "verbosity", "prompt_logprobs"};
  std::unordered_set<std::string> seen;
  for (const auto& m : body.members()) {
    if (!seen.insert(m.key).second) return refuse(m.key, "duplicate request parameter", "invalid_parameter");
    if (unsupported.count(m.key) || (nullable_unsupported.count(m.key) && !m.value.is_null()))
      return refuse(m.key, "'" + m.key + "' is not supported by this server");
  }
  if (const auto* v = optional_field(body, "store")) {
    if (!v->is_bool()) return refuse("store", "store must be a boolean", "invalid_parameter");
    if (v->as_bool()) return refuse("store", "stored completions are not supported; use store: false");
  }
  if (const auto* v = optional_field(body, "service_tier")) {
    if (!v->is_string() || (v->as_string() != "auto" && v->as_string() != "default"))
      return refuse("service_tier", "this server supports only the auto and default service tiers");
  }
  if (const auto* v = optional_field(body, "modalities")) {
    if (!v->is_array() || v->items().size() != 1 || !v->items()[0].is_string() ||
        v->items()[0].as_string() != "text")
      return refuse("modalities", "this model supports only modalities: [\"text\"]");
  }
  const auto characters = [](std::string_view s) {
    return std::count_if(s.begin(), s.end(), [](unsigned char c) { return (c & 0xc0) != 0x80; });
  };
  for (const char* name : {"user", "safety_identifier"}) {
    if (const auto* v = optional_field(body, name)) {
      if (!v->is_string() || (std::string_view(name) == "safety_identifier" && characters(v->as_string()) > 64))
        return refuse(name, std::string(name) + " must be a string (safety_identifier: at most 64 characters)",
                      "invalid_parameter");
    }
  }
  if (const auto* v = optional_field(body, "metadata")) {
    if (!v->is_object() || v->members().size() > 16)
      return refuse("metadata", "metadata must be an object with at most 16 entries", "invalid_parameter");
    for (const auto& m : v->members())
      if (characters(m.key) > 64 || !m.value.is_string() || characters(m.value.as_string()) > 512)
        return refuse("metadata", "metadata keys are limited to 64 characters and string values to 512 characters",
                      "invalid_parameter");
  }
  return true;
}

bool GenerationService::parse_max_tokens(const minijson::Value& body, PreparedRequest& w,
                                         int* steps, bool chat) {
  const auto* modern = chat ? optional_field(body, "max_completion_tokens") : nullptr;
  const auto* legacy = optional_field(body, "max_tokens");
  if (modern && legacy) {
    respond_error(w, 400, "max_tokens and max_completion_tokens are aliases; send one",
                  "invalid_request_error", "max_tokens");
    return false;
  }
  const auto* limit = modern ? modern : legacy;
  // Keep omission distinct from a client explicitly asking for the default.
  *steps = 0;
  if (!limit) return true;
  if (!bounded_integer(*limit, 1, std::numeric_limits<int>::max())) {
    respond_error(w, 400, "token limit must be an integer in [1, 2147483647]",
                  "invalid_request_error", modern ? "max_completion_tokens" : "max_tokens");
    return false;
  }
  *steps = static_cast<int>(limit->as_int());
  return true;
}

bool GenerationService::fit_output_budget(PreparedRequest& w, int64_t input, int* steps,
                                           bool responses) {
  // Chat and legacy Completions promise an explicit budget. An omitted cap
  // and Responses' max_output_tokens are ceilings. Use the whole pool here:
  // a busy slot can delay a request but must never shorten its answer.
  const bool flexible = responses || *steps == 0;
  const int requested = *steps == 0 ? cfg_.default_max_tokens : *steps;
  const int64_t end = input + requested;
  const int64_t limit = cfg_.request_limit_tokens();
  int64_t upper = limit > 0 ? std::min(limit, end) : end;
  const int64_t blocks = engine_->pool_blocks_total();
  // Some engines expose capacity only in blocks. Use the scheduler's
  // physical quote so speculative headroom also fits at the boundary.
  if (engine_->reservation_blocks(upper) > blocks) {
    int64_t lo = 0;
    while (lo < upper) {
      const int64_t mid = lo + (upper - lo + 1) / 2;
      if (engine_->reservation_blocks(mid) <= blocks) lo = mid;
      else upper = mid - 1;
    }
  }
  if (upper > input && (flexible || upper == end)) {
    *steps = static_cast<int>(upper - input);
    return true;
  }

  // Clients such as Hermes can retry with a smaller output cap if the
  // prompt fits. An input that fills the window needs a shorter history.
  const std::string bound = upper == cfg_.position_ceiling
                                ? std::to_string(upper) + "-token positional ceiling"
                                : "KV capacity";
  std::string message = "The maximum context length is " + std::to_string(upper) +
                        " tokens (" + bound + "). The prompt contains " +
                        std::to_string(input) + " input tokens. ";
  if (upper > input) message += "You requested " + std::to_string(requested) + " output tokens.";
  else message += "The prompt leaves no room for output.";
  respond_error(w, 400, message, "invalid_request_error", responses ? "input" : "max_tokens",
                "context_length_exceeded");
  return false;
}

bool GenerationService::parse_ignore_eos(const minijson::Value& body, PreparedRequest& w,
                                         bool* ignore) {
  *ignore = false;
  const auto* v = body.find("ignore_eos");
  if (!v) return true;
  if (!v->is_bool()) {
    respond_error(w, 400, "ignore_eos must be a boolean", "invalid_request_error", "ignore_eos");
    return false;
  }
  *ignore = v->as_bool();
  return true;
}

bool GenerationService::parse_sse_ping_interval(const minijson::Value& body, PreparedRequest& w,
                                                bool stream, int* interval) {
  *interval = cfg_.sse_ping_interval;
  const auto* value = body.find("sse_ping_interval");
  if (!value) return true;
  if (value->kind() != minijson::Value::Kind::Int || !valid_sse_ping_interval(value->as_int())) {
    respond_error(
        w, 400, "sse_ping_interval must be -1 (disabled) or an integer in [1, 2147483647] seconds",
        "invalid_request_error", "sse_ping_interval");
    return false;
  }
  if (!stream) {
    respond_error(w, 400, "sse_ping_interval requires stream: true", "invalid_request_error",
                  "sse_ping_interval");
    return false;
  }
  *interval = static_cast<int>(value->as_int());
  return true;
}

bool GenerationService::parse_stream_options(const minijson::Value& body, PreparedRequest& w,
                                              bool stream, bool* usage, bool* obfuscation) {
  *usage = false;
  *obfuscation = true;
  const auto* options = optional_field(body, "stream_options");
  if (!options) return true;
  if (!options->is_object() || !stream) {
    respond_error(w, 400, "stream_options must be an object and requires stream: true",
                  "invalid_request_error", "stream_options");
    return false;
  }
  for (const auto& m : options->members()) {
    if (m.key != "include_usage" && m.key != "include_obfuscation") {
      respond_error(w, 400, "unsupported stream option", "invalid_request_error",
                    "stream_options." + m.key, "unsupported_parameter");
      return false;
    }
    if (!m.value.is_bool()) {
      respond_error(w, 400, "stream option must be a boolean", "invalid_request_error", "stream_options." + m.key);
      return false;
    }
    (m.key == "include_usage" ? *usage : *obfuscation) = m.value.as_bool();
  }
  return true;
}

void GenerationService::prepare_chat_completions(const HttpRequest& req,
                                              PreparedRequest& w) {
  if (req.path == "/v1/responses" && !valid_utf8(req.body)) {
    respond_error(w, 400, "Responses input must be UTF-8", "invalid_request_error", "body");
    return;
  }
  dgpp::minijson::ParseResult parsed;
  try {
    parsed = dgpp::minijson::parse_document(req.body);
  } catch (const std::exception& e) {
    respond_error(w, 400, std::string("invalid JSON body: ") + e.what(),
                  "invalid_request_error", "body");
    return;
  }
  std::optional<ResponsesRequest> responses;
  if (req.path == "/v1/responses") {
    try {
      responses = translate_responses(parsed.root);
    } catch (const std::invalid_argument& e) {
      respond_error(w, 400, e.what(), "invalid_request_error", "input");
      return;
    }
  }
  const auto& body = responses ? responses->chat : parsed.root;
  if (!body.is_object()) {
    respond_error(w, 400, "the request body must be a JSON object",
                  "invalid_request_error", "body");
    return;
  }

  // model — must name the served model.
  const dgpp::minijson::Value* model = body.find("model");
  if (model == nullptr || !model->is_string()) {
    respond_error(w, 400, "model is required and must be a string",
                  "invalid_request_error", "model");
    return;
  }
  if (model->as_string() != cfg_.model_id) {
    respond_error(w, 404, "the model '" + std::string(model->as_string()) +
                              "' does not exist on this server (serving '" +
                              cfg_.model_id + "')",
                  "invalid_request_error", "model", "model_not_found");
    return;
  }

  if (!validate_chat_parameters(body, w)) return;
  int steps = 0;
  if (!parse_max_tokens(body, w, &steps, true)) return;
  bool ignore_eos = false;
  if (!parse_ignore_eos(body, w, &ignore_eos)) return;
  bool stream = false;
  if (const auto* sv = optional_field(body, "stream")) {
    if (!sv->is_bool()) {
      respond_error(w, 400, "stream must be a boolean", "invalid_request_error", "stream");
      return;
    }
    stream = sv->as_bool();
  }
  bool include_usage = false, include_obfuscation = true;
  if (!parse_stream_options(body, w, stream, &include_usage, &include_obfuscation)) return;
  int sse_ping_interval = cfg_.sse_ping_interval;
  if (!parse_sse_ping_interval(body, w, stream, &sse_ping_interval)) return;
  // prefix_cache (ours, M7): false opts the request out of the prefix
  // cache — no attach, no snapshot of its state.
  bool prefix_cache = true;
  if (const dgpp::minijson::Value* pcv = body.find("prefix_cache")) {
    if (!pcv->is_bool()) {
      respond_error(w, 400, "prefix_cache must be a boolean",
                    "invalid_request_error", "prefix_cache");
      return;
    }
    prefix_cache = pcv->as_bool(true);
  }
  // prompt_cache_key (OpenAI's field, our semantics): a string that pins
  // the prefix-cache entries this request creates or attaches to — memory
  // and the NVMe tier keep them past unpinned entries under pressure. A
  // pin is a priority, never a lookup key: matching stays by exact token
  // prefix. Null is absent.
  std::string prompt_cache_key;
  if (const dgpp::minijson::Value* ckv = body.find("prompt_cache_key")) {
    if (!ckv->is_null()) {
      if (!ckv->is_string() || ckv->as_string().empty() || ckv->as_string().size() > 256) {
        respond_error(w, 400, "prompt_cache_key must be a string of 1 to 256 bytes", "invalid_request_error",
                      "prompt_cache_key");
        return;
      }
      prompt_cache_key = std::string(ckv->as_string());
    }
  }

  // Sampling: the spec over the model's defaults (M6 6b). temperature 0
  // is the exact greedy path; anything the engine cannot execute is a 400.
  sample::Params sampling;
  std::optional<uint64_t> seed;
  if (!parse_sampling(body, w, &sampling, &seed)) return;

  // logprobs (bool) + top_logprobs (0..20): exact from the same sampler.
  int logprobs = -1;
  {
    const dgpp::minijson::Value* lp = optional_field(body, "logprobs");
    const dgpp::minijson::Value* top = optional_field(body, "top_logprobs");
    if (lp != nullptr && !lp->is_bool()) {
      respond_error(w, 400, "logprobs must be a boolean",
                    "invalid_request_error", "logprobs");
      return;
    }
    const bool want = lp != nullptr && lp->as_bool(false);
    if (top != nullptr) {
      const double x = top->is_number() ? top->as_double(-1.0) : -1.0;
      if (!top->is_number() || x != std::floor(x) || x < 0.0 || x > 20.0) {
        respond_error(w, 400, "top_logprobs must be an integer in [0, 20]",
                      "invalid_request_error", "top_logprobs");
        return;
      }
      if (!want) {
        respond_error(w, 400, "top_logprobs requires logprobs: true",
                      "invalid_request_error", "top_logprobs");
        return;
      }
    }
    if (want) {
      if (!engine_->supports_logprobs()) {
        respond_error(w, 400,
                      "logprobs are not available on this engine",
                      "invalid_request_error", "logprobs",
                      "logprobs_unsupported");
        return;
      }
      logprobs = top != nullptr ? static_cast<int>(top->as_double(0.0)) : 0;
      sampling.logprobs = logprobs;
    }
  }

  // n, stop and logit_bias.
  int n = 1;
  std::vector<std::string> stops;
  std::vector<dgpp::sched::LogitBias> logit_bias;
  if (!parse_n(body, w, &n) || !parse_stop(body, w, &stops) ||
      !parse_logit_bias(body, w, &logit_bias))
    return;

  // The conversation, the tools and the template knobs (M6 6f).
  ChatPlan plan;
  if (!parse_chat(body, w, &plan, responses ? &*responses : nullptr)) return;

  // The prompt: render the chat template over the globals, encode. A
  // constrained tool_choice changes nothing here — the grammar rides the
  // scheduler request and masks the pick on every rank (M6 6g).
  std::vector<int64_t> prompt;
  std::vector<ImageInput> images;
  try {
    auto input = frontend_->prepare_chat(plan.globals);
    prompt = std::move(input.tokens);
    images = std::move(input.images);
    validate_image_inputs(images, prompt.size(),
                          frontend_->supports_video() && engine_->supports_video());
  } catch (const ImageInputError& e) {
    respond_error(
        w, 400, e.what(), "invalid_request_error", e.param,
        e.param.find(".video_url") != std::string::npos ? "invalid_video" : "invalid_image");
    return;
  } catch (const std::exception& e) {
    respond_error(w, 400,
                  "the chat template rejected these messages: " +
                      std::string(e.what()),
                  "invalid_request_error", "messages");
    return;
  }
  if (prompt.empty()) {
    respond_error(w, 400, "the rendered prompt produced no tokens",
                  "invalid_request_error", "messages");
    return;
  }
  const bool opens_thinking = markers_.prompt_opens_thinking(prompt);
  ToolCallParser::Options popts;
  popts.track_tokens = logprobs >= 0;
  popts.start_in_reasoning = opens_thinking;
  popts.model_may_open_thinking = markers_.prompt_leaves_thinking_to_model(prompt);

  if (!fit_output_budget(w, prompt.size(), &steps, responses.has_value())) return;

  // Charge the source JSON again per choice as a conservative allowance
  // for retained metadata, schemas and grammar strings.
  size_t payload = prompt.size() * sizeof(int64_t) + req.body.size();
  for (const auto& image : images) payload += image.rgb.size();
  if (payload > cfg_.preparation_max_bytes / static_cast<size_t>(n) ||
      !reserve_prepared_payload(w, payload * static_cast<size_t>(n))) {
    if (!w.error)
      respond_error(w, 503, "prepared request exceeds the preparation byte budget", "server_error",
                    "", "preparation_busy");
    return;
  }

  // The request's n choices (2026-09-06): one record and one scheduler
  // request per choice, the same prompt (the prefix cache makes every
  // choice past the first an attach), per-choice seeds, one group for the
  // answer; admitted or shed together.
  const uint64_t tag = w.tag;
  std::string rid;
  {
    char suffix[17];
    std::snprintf(suffix, sizeof(suffix), "%016llx",
                  static_cast<unsigned long long>(tag));
    rid = (responses ? "resp_" : "chatcmpl-") + std::string(suffix);
  }
  const int64_t created = std::time(nullptr);
  auto group = std::make_shared<ChoiceGroup>();
  group->sse_ping_interval = sse_ping_interval;
  group->n = n;
  group->choices.resize(static_cast<size_t>(n));
  const std::vector<int64_t> boundaries = prompt_boundaries(prompt);
  // Sparse cuts stop at the opening's end, so a request that opts out of the
  // cache needs it too: it walks the chunks of a cold cached one.
  const auto& policy = sched_.admission_policy();
  const int64_t head_boundary =
      (prefix_cache || policy.prefill_sparse_cuts) && sched_.prefix_slots() > 0 &&
              policy.prefix_head_snapshots && sched_.prefix_body_snapshots()
          ? opening_boundary(*frontend_, plan.globals, prompt, boundaries)
          : -1;
  const auto arrived = w.arrived;
  std::vector<std::shared_ptr<StreamRecord>> records;
  std::vector<SchedulerRequest> requests;
  for (int choice = 0; choice < n; ++choice) {
    auto record = std::make_shared<StreamRecord>();
    record->tag = tag;
    record->id = rid;
    record->sched_id = choice == 0 ? rid : rid + "-" + std::to_string(choice);
    record->choice = choice;
    record->group = group;
    record->call_seed = tag ^ (static_cast<uint64_t>(choice) << 48);
    record->model = cfg_.model_id;
    record->created_unix = created;
    if (responses)
      record->responses = std::make_unique<ResponsesOutput>(rid, cfg_.model_id, created, *responses);
    record->chat = true;
    record->custom_tools = plan.custom_tools;
    record->stream = stream;
    record->include_usage = include_usage;
    record->include_obfuscation = include_obfuscation;
    record->report_service_tier = optional_field(body, "service_tier") != nullptr;
    if (const auto* metadata = optional_field(body, "metadata"))
      record->metadata = dgpp::text::json_text_of(*metadata);
    record->prompt_tokens = static_cast<int>(prompt.size());
    record->parser = std::make_unique<ToolCallParser>(
        markers_,
        [this](const std::vector<int64_t>& ids) {
          return frontend_->decode_ids(ids);
        },
        plan.schemas, popts);
    record->stop.stops = stops;
    record->reasoning_open = opens_thinking;
    record->logprobs = logprobs;
    record->arrived = arrived;

    SchedulerRequest sr;
    sr.id = record->sched_id;
    sr.boundaries = boundaries;
    sr.head_boundary = head_boundary;
    sr.no_cache = !prefix_cache;
    sr.cache_key = prompt_cache_key;
    sr.images = images;
    sr.prompt = prompt;
    sr.max_steps = steps;
    sr.ignore_eos = ignore_eos;
    sr.sampling = sampling;
    sr.seed = seed.value_or(0) + static_cast<uint64_t>(choice);
    sr.logprobs = logprobs;
    sr.grammar = plan.grammar;
    sr.logit_bias = logit_bias;
    records.push_back(std::move(record));
    requests.push_back(std::move(sr));
  }
  w.needs_seed = !seed.has_value();
  w.records = std::move(records);
  w.requests = std::move(requests);
}

// ---------------------------------------------------------------------------
// POST /v1/completions (the legacy prompt API)
// ---------------------------------------------------------------------------

void GenerationService::prepare_completions(const HttpRequest& req,
                                          PreparedRequest& w) {
  dgpp::minijson::ParseResult parsed;
  try {
    parsed = dgpp::minijson::parse_document(req.body);
  } catch (const std::exception& e) {
    respond_error(w, 400, std::string("invalid JSON body: ") + e.what(),
                  "invalid_request_error", "body");
    return;
  }
  const dgpp::minijson::Value& body = parsed.root;
  if (!body.is_object()) {
    respond_error(w, 400, "the request body must be a JSON object",
                  "invalid_request_error", "body");
    return;
  }
  const dgpp::minijson::Value* model = body.find("model");
  if (model == nullptr || !model->is_string()) {
    respond_error(w, 400, "model is required and must be a string",
                  "invalid_request_error", "model");
    return;
  }
  if (model->as_string() != cfg_.model_id) {
    respond_error(w, 404, "the model '" + std::string(model->as_string()) +
                              "' does not exist on this server",
                  "invalid_request_error", "model", "model_not_found");
    return;
  }
  std::unordered_set<std::string> seen;
  for (const auto& m : body.members()) {
    if (!seen.insert(m.key).second) {
      respond_error(w, 400, "duplicate request parameter", "invalid_request_error", m.key,
                    "invalid_parameter");
      return;
    }
  }
  const dgpp::minijson::Value* prompt = body.find("prompt");
  if (prompt == nullptr || !prompt->is_string()) {
    respond_error(w, 400,
                  "prompt is required and must be a string in v1 (prompt "
                  "arrays arrive with the batching stage)",
                  "invalid_request_error", "prompt");
    return;
  }

  int steps = 0;
  if (!parse_max_tokens(body, w, &steps, false)) return;
  bool ignore_eos = false;
  if (!parse_ignore_eos(body, w, &ignore_eos)) return;
  bool stream = false;
  if (const auto* sv = optional_field(body, "stream")) {
    if (!sv->is_bool()) {
      respond_error(w, 400, "stream must be a boolean", "invalid_request_error", "stream");
      return;
    }
    stream = sv->as_bool();
  }
  bool include_usage = false, include_obfuscation = false;
  if (!parse_stream_options(body, w, stream, &include_usage, &include_obfuscation)) return;
  int sse_ping_interval = cfg_.sse_ping_interval;
  if (!parse_sse_ping_interval(body, w, stream, &sse_ping_interval)) return;
  bool prefix_cache = true;
  if (const dgpp::minijson::Value* pcv = body.find("prefix_cache")) {
    if (!pcv->is_bool()) {
      respond_error(w, 400, "prefix_cache must be a boolean",
                    "invalid_request_error", "prefix_cache");
      return;
    }
    prefix_cache = pcv->as_bool(true);
  }
  // prompt_cache_key (OpenAI's field, our semantics): a string that pins
  // the prefix-cache entries this request creates or attaches to — memory
  // and the NVMe tier keep them past unpinned entries under pressure. A
  // pin is a priority, never a lookup key: matching stays by exact token
  // prefix. Null is absent.
  std::string prompt_cache_key;
  if (const dgpp::minijson::Value* ckv = body.find("prompt_cache_key")) {
    if (!ckv->is_null()) {
      if (!ckv->is_string() || ckv->as_string().empty() || ckv->as_string().size() > 256) {
        respond_error(w, 400, "prompt_cache_key must be a string of 1 to 256 bytes", "invalid_request_error",
                      "prompt_cache_key");
        return;
      }
      prompt_cache_key = std::string(ckv->as_string());
    }
  }

  sample::Params sampling;
  std::optional<uint64_t> seed;
  if (!parse_sampling(body, w, &sampling, &seed)) return;
  // The legacy logprobs: an integer 0..5 (null = none).
  int logprobs = -1;
  if (const dgpp::minijson::Value* lp = optional_field(body, "logprobs")) {
    const double x = lp->is_number() ? lp->as_double(-1.0) : -1.0;
    if (!lp->is_number() || x != std::floor(x) || x < 0.0 || x > 5.0) {
      respond_error(w, 400, "logprobs must be an integer in [0, 5]",
                    "invalid_request_error", "logprobs");
      return;
    }
    if (!engine_->supports_logprobs()) {
      respond_error(w, 400, "logprobs are not available on this engine",
                    "invalid_request_error", "logprobs",
                    "logprobs_unsupported");
      return;
    }
    logprobs = static_cast<int>(x);
    sampling.logprobs = logprobs;
  }

  if (optional_field(body, "prompt_logprobs")) {
    respond_error(w, 400, "'prompt_logprobs' is not supported by this server",
                  "invalid_request_error", "prompt_logprobs", "unsupported_parameter");
    return;
  }
  const char* unsupported[] = {"echo", "suffix", "top_logprobs",
                              "n",    "best_of", "user"};
  for (const char* param : unsupported) {
    if (body.find(param) != nullptr) {
      respond_error(w, 400,
                    std::string("'") + param +
                        "' is not supported in this server version",
                    "invalid_request_error", param, "unsupported_parameter");
      return;
    }
  }

  // stop and logit_bias.
  std::vector<std::string> stops;
  std::vector<dgpp::sched::LogitBias> logit_bias;
  if (!parse_stop(body, w, &stops) || !parse_logit_bias(body, w, &logit_bias))
    return;

  std::vector<int64_t> ids = frontend_->encode_text(prompt->as_string());
  if (ids.empty()) {
    respond_error(w, 400, "the prompt produced no tokens",
                  "invalid_request_error", "prompt");
    return;
  }
  if (!fit_output_budget(w, ids.size(), &steps)) return;

  if (!reserve_prepared_payload(w, ids.size() * sizeof(int64_t))) return;

  auto record = std::make_shared<StreamRecord>();
  record->tag = w.tag;
  {
    char suffix[17];
    std::snprintf(suffix, sizeof(suffix), "%016llx",
                  static_cast<unsigned long long>(record->tag));
    record->id = "cmpl-" + std::string(suffix);
  }
  record->sched_id = record->id;
  record->group = std::make_shared<ChoiceGroup>();
  record->group->sse_ping_interval = sse_ping_interval;
  record->group->choices.resize(1);
  record->call_seed = record->tag;
  record->stop.stops = stops;
  record->model = cfg_.model_id;
  record->created_unix = std::time(nullptr);
  record->chat = false;
  record->stream = stream;
  record->include_usage = include_usage;
  record->include_obfuscation = false;
  record->prompt_tokens = static_cast<int>(ids.size());

  SchedulerRequest sr;
  sr.id = record->id;
  sr.boundaries = prompt_boundaries(ids);
  sr.no_cache = !prefix_cache;
  sr.cache_key = prompt_cache_key;
  sr.prompt = std::move(ids);
  sr.max_steps = steps;
  sr.ignore_eos = ignore_eos;
  sr.sampling = sampling;
  sr.seed = seed.value_or(0);
  sr.logprobs = logprobs;
  sr.logit_bias = logit_bias;
  record->logprobs = logprobs;
  record->arrived = w.arrived;
  w.needs_seed = !seed.has_value();
  w.records.push_back(std::move(record));
  w.requests.push_back(std::move(sr));
}

// ---------------------------------------------------------------------------
// GET /v1/models
// ---------------------------------------------------------------------------

void GenerationService::route_models(const HttpRequest& req,
                                     HttpResponseWriter& w) {
  const int64_t created = std::time(nullptr);
  if (req.path == "/v1/models") {
    w.respond(
        200, "application/json",
        "{\"object\":\"list\",\"data\":[" +
            model_object(cfg_, cfg_.model_id, created, sampling_available_, cfg_.sampling_defaults,
                         tool_calls_available(), constraints_available(),
                         cfg_.reasoning_in_content, *frontend_,
                         frontend_->supports_images() && engine_->supports_images(),
                         frontend_->supports_video() && engine_->supports_video(), loop_guidance_available_) +
            "]}");
    return;
  }
  const std::string id = req.path.substr(std::string("/v1/models/").size());
  if (id == cfg_.model_id) {
    w.respond(
        200, "application/json",
        model_object(cfg_, id, created, sampling_available_, cfg_.sampling_defaults,
                     tool_calls_available(), constraints_available(),
                     cfg_.reasoning_in_content, *frontend_,
                     frontend_->supports_images() && engine_->supports_images(),
                     frontend_->supports_video() && engine_->supports_video(), loop_guidance_available_));
    return;
  }
  respond_error(w, 404, "the model '" + id + "' does not exist",
                "invalid_request_error", "model", "model_not_found");
}

// ---------------------------------------------------------------------------
// GET /metrics, /v1/metrics (JSON scheduler meters, published by the engine)
// ---------------------------------------------------------------------------

Scheduler::Meters GenerationService::meters() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return meters_;
}

void GenerationService::count_live(Scheduler::Meters* m,
                                   const std::vector<dgpp::PrefillMonitor::Request>& prefills) const {
  m->active = 0;
  m->queued = 0;
  m->prefilling = static_cast<int>(prefills.size());
  for (const auto& r : records_) {
    if (r->done || r->reject_overloaded) continue;
    const bool prefilling = std::any_of(prefills.begin(), prefills.end(),
                                       [&](const auto& p) { return p.id == r->sched_id; });
    if (prefilling || !r->ids.empty()) ++m->active;
    else ++m->queued;
  }
}

// GET /metrics/prometheus: the Prometheus text exposition (format 0.0.4).
// The JSON route's counters with Prometheus types under dgpp_ names, the
// latency and size distributions JSON cannot carry, and the three
// unprefixed, unlabeled spec_decode_* counters the route first served
// (tool-eval-bench scrapes those), kept verbatim. Rank 0's view: the
// serving rank's counters describe the whole world's work once.
void GenerationService::route_metrics_prometheus(HttpResponseWriter& w) {
  Scheduler::Meters m;
  Stats st;
  dgpp::sched::SchedulerEngine::PrefixEngineStats pe;
  const auto prefills = engine_->prefill_monitor()->snapshot();
  double snapshot_age_s = 0;
  int64_t pending_admissions = 0, pending_cancellations = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    m = meters_;
    st = stats_;
    pe = prefix_stats_;
    snapshot_age_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - meters_published_).count();
    pending_admissions = static_cast<int64_t>(pending_admissions_.size());
    pending_cancellations = static_cast<int64_t>(pending_cancels_.size());
    count_live(&m, prefills);
  }
  uint64_t drafted = 0, accepted = 0;
  for (int p = 0; p < m.mtp.depth && p < 8; ++p) {
    drafted += m.mtp.attempts[p];
    accepted += m.mtp.accepts[p];
  }
  prom::Writer out("model_name=\"" + prom::escape_label(cfg_.model_id) + "\"");
  out.raw(
      "# HELP spec_decode_num_draft_tokens_total Cumulative MTP draft tokens verified.\n"
      "# TYPE spec_decode_num_draft_tokens_total counter\n"
      "spec_decode_num_draft_tokens_total " +
      std::to_string(drafted) +
      "\n# HELP spec_decode_num_accepted_tokens_total Cumulative accepted draft tokens.\n"
      "# TYPE spec_decode_num_accepted_tokens_total counter\n"
      "spec_decode_num_accepted_tokens_total " +
      std::to_string(accepted) +
      "\n# HELP spec_decode_num_drafts_total Cumulative verification rounds.\n"
      "# TYPE spec_decode_num_drafts_total counter\n"
      "spec_decode_num_drafts_total " +
      std::to_string(m.mtp.attempts[0]) +
      "\n# HELP spec_decode_num_lookup_fused_total Cumulative steps whose drafts a prompt-history "
      "match replaced.\n"
      "# TYPE spec_decode_num_lookup_fused_total counter\n"
      "spec_decode_num_lookup_fused_total " +
      std::to_string(m.mtp.lookup_fused) +
      "\n# HELP spec_decode_num_lookup_agree_fused_total Cumulative fused steps taken below "
      "nstrong, on device-pick agreement.\n"
      "# TYPE spec_decode_num_lookup_agree_fused_total counter\n"
      "spec_decode_num_lookup_agree_fused_total " +
      std::to_string(m.mtp.lookup_agree_fused) +
      "\n# HELP spec_decode_num_lookup_sampled_fused_total Sampled steps with a complete history proposal.\n"
      "# TYPE spec_decode_num_lookup_sampled_fused_total counter\n"
      "spec_decode_num_lookup_sampled_fused_total " +
      std::to_string(m.mtp.lookup_sampled_fused) + "\n");

  const auto& policy = sched_.admission_policy();
  out.gauge("dgpp_build_info", "The server's build and world; the value is always 1.", int64_t{1},
            "version=\"" + prom::escape_label(cfg_.build_version) + "\",git_sha=\"" +
                prom::escape_label(cfg_.build_git_sha) + "\",world_size=\"" + std::to_string(cfg_.world_size) +
                "\",admission=\"" + dgpp::sched::AdmissionPolicy::name(policy.mode) + "\"");
  out.gauge("dgpp_engine_failed", "1 once the engine has failed (the service then refuses work).",
            int64_t{failed() ? 1 : 0});
  out.gauge("dgpp_max_concurrent_requests", "Engine request slots.", int64_t{engine_->max_concurrent_requests()});
  out.gauge("dgpp_preparation_workers", "Preparation workers, matching engine request slots.",
            static_cast<int64_t>(preparation_workers_.size()));
  out.gauge("dgpp_preparation_pending", "Requests preparing or awaiting preparation handoff.",
            static_cast<int64_t>(preparation_count_.load()));
  out.gauge("dgpp_preparation_payload_bytes",
            "Reserved input and prepared payload bytes, excluding transient scratch.",
            static_cast<int64_t>(preparation_bytes_->load()));
  out.gauge("dgpp_queue_limit", "Admission queue bound (beyond it, 503).", int64_t{cfg_.queue_limit});
  out.gauge("dgpp_kv_pool_tokens", "K/V pool capacity in tokens.", cfg_.kv_pool_tokens);
  out.gauge("dgpp_admission_window_tokens", "Grow-on-demand reservation step.", int64_t{policy.window_tokens});
  out.gauge("dgpp_admission_prefill_budget_tokens", "Prefill tokens per tick with decode active (0: monolithic).",
            int64_t{policy.prefill_budget_tokens});
  out.gauge("dgpp_admission_prefill_idle_budget_tokens", "Prefill tokens per tick without active decode.",
            int64_t{policy.prefill_idle_budget_tokens});
  out.gauge("dgpp_admission_prefill_early_admission", "Queued short text may join an in-flight prefill.",
            int64_t{policy.prefill_early_admission ? 1 : 0});
  out.gauge("dgpp_admission_decode_gap_target_ms", "Target gap between a request's token-producing passes; 0 disables.",
            int64_t{policy.decode_gap_target_ms});
  out.gauge("dgpp_admission_first_token_target_ms", "Target time from request arrival to first token, including queueing; 0 disables.",
            int64_t{policy.first_token_target_ms});
  out.gauge("dgpp_admission_prefill_latency_headroom_pct", "Fraction of latency target reserved for cost variation, percent.",
            int64_t{policy.prefill_latency.headroom_pct});
  out.gauge("dgpp_admission_prefill_growth_factor", "Maximum upward work probe relative to an observed quantum.",
            int64_t{policy.prefill_latency.growth_factor});
  out.gauge("dgpp_admission_prefill_cost_recovery_pct", "Weight of a cheaper observation in cost recovery, percent.",
            int64_t{policy.prefill_latency.recovery_pct});
  out.gauge("dgpp_admission_prefill_initial_tokens", "Starting automatic budget before measuring any workload; adjusted to engine geometry.",
            int64_t{policy.prefill_latency.initial_tokens});
  out.gauge("dgpp_admission_prefill_idle_floor_tokens", "Smallest automatic quantum while nothing decodes or waits for a slot; 0 means the alignment.",
            int64_t{policy.prefill_latency.idle_floor_tokens});
  out.gauge("dgpp_admission_prefill_idle_initial_tokens", "Automatic idle starting budget before measurement. Zero inherits the busy budget.",
            int64_t{policy.prefill_latency.idle_initial_tokens});
  out.gauge("dgpp_prefill_adaptive_limit_tokens", "Last leader-selected prefill ceiling; 0 means fixed budgeting.",
            m.prefill_adaptive_limit_tokens);
  out.gauge("dgpp_prefill_decode_pass_ms",
            "The decoders' own pass the controller takes out of the allowance before sizing a chunk, at the last "
            "tick's load; 0 with no decoders, none measured or fixed budgeting.",
            m.prefill_decode_pass_ms);
  out.counter("dgpp_first_token_target_misses_total", "Choices whose first token exceeded the configured latency target.",
              static_cast<int64_t>(st.first_token_target_misses));
  out.counter("dgpp_decode_gap_target_misses_total", "Token-producing passes exceeding a request's decode gap target.",
              static_cast<int64_t>(st.decode_gap_target_misses));

  // Occupancy.
  out.gauge("dgpp_num_requests_running", "Requests holding an engine slot (prefilling included).", int64_t{m.active});
  out.gauge("dgpp_num_requests_waiting", "Requests waiting for a slot.", int64_t{m.queued});
  out.gauge("dgpp_num_requests_prefilling", "Requests in prefill now.", int64_t{m.prefilling});
  out.gauge("dgpp_pending_admissions", "Admissions the engine thread has not applied yet.", pending_admissions);
  out.gauge("dgpp_pending_cancellations", "Cancellations the engine thread has not applied yet.", pending_cancellations);
  out.gauge("dgpp_kv_pool_blocks_total", "K/V pool blocks.", m.pool_blocks_total);
  out.gauge("dgpp_kv_pool_blocks_in_use", "K/V pool blocks reserved by live requests and cache entries.",
            m.pool_blocks_in_use);
  out.gauge("dgpp_kv_cache_usage_perc", "K/V pool blocks in use over total (0-1).",
            m.pool_blocks_total > 0 ? static_cast<double>(m.pool_blocks_in_use) / static_cast<double>(m.pool_blocks_total)
                                    : 0.0);
  out.gauge("dgpp_scheduler_snapshot_age_seconds", "Age of the scheduler counters below (published per engine pass).",
            snapshot_age_s);
  {
    int64_t total = 0, processed = 0;
    for (const auto& p : prefills) {
      total += p.total;
      processed += p.processed;
    }
    out.gauge("dgpp_prefill_inflight_prompt_tokens", "Prompt tokens of the prefills in progress.", total);
    out.gauge("dgpp_prefill_inflight_remaining_tokens", "Prompt tokens those prefills have left.", total - processed);
  }

  // Requests.
  out.counter("dgpp_requests_total", "Validated requests that reached admission.", st.requests_total);
  out.counter("dgpp_requests_shed_total", "Requests refused with 503 at the door or at admission.", st.requests_shed);
  out.counter("dgpp_requests_shed_pool_total", "Requests cut short at K/V pool exhaustion (grow-on-demand).",
              st.requests_shed_pool);
  out.counter("dgpp_requests_cancelled_total", "Client disconnects (and the stop).", st.requests_cancelled);
  out.counter("dgpp_requests_failed_total", "Live requests an engine failure cut off.", st.requests_failed);
  out.counter("dgpp_requests_rejected_total", "400-class refusals.", st.rejects_bad);
  for (int i = 0; i < Stats::kRejectionReasons; ++i)
    out.counter("dgpp_request_rejections_total", "400-class refusals by reason.", st.rejects_by_reason[i],
                std::string("reason=\"") + kRejectionNames[i] + "\"");
  out.counter("dgpp_tool_calls_total", "Parsed tool calls returned.", st.tool_calls_out);
  out.counter("dgpp_reservations_grown_total", "Grow-on-demand reservation growth events.", m.reservations_grown);
  {
    static constexpr const char* kReason[Stats::kReasons] = {"none", "eos", "length", "cancelled", "pool_exhausted",
                                                              "stop"};
    for (int i = 0; i < Stats::kReasons; ++i)
      out.counter("dgpp_request_finished_total", "Retired requests (choices) by scheduler reason.", st.finished[i],
                  std::string("reason=\"") + kReason[i] + "\"");
  }

  // Tokens and engine time.
  out.counter("dgpp_prompt_tokens_total", "Prompt tokens prefilled, prefix-cache attaches included.", m.prompt_tokens);
  out.counter("dgpp_prompt_tokens_computed_total", "Prompt tokens actually computed (attached prefixes excluded).",
              m.prompt_tokens_computed);
  out.counter("dgpp_prompt_tokens_cached_total", "Prompt tokens served from the prefix cache.",
              m.prompt_tokens - m.prompt_tokens_computed);
  out.counter("dgpp_generation_tokens_total", "Tokens generated.", m.tokens_generated);
  out.counter("dgpp_prompts_prefilled_total", "Prompts whose prefill completed.", m.prompts_prefilled);
  out.counter("dgpp_prefill_seconds_total", "Wall time inside the engine's prefill calls.", m.prefill_ms / 1000.0);
  out.counter("dgpp_prefill_request_seconds_total", "Per-request prefill waits, summed (a group credits each member).",
              m.prefill_request_ms / 1000.0);
  out.counter("dgpp_decode_steps_total", "Decode passes.", m.decode_steps);
  out.counter("dgpp_decode_rows_total", "Request-rows the decode passes carried.", m.decode_rows);
  out.counter("dgpp_decode_step_seconds_total", "Wall time inside the engine's decode steps.", m.step_ms / 1000.0);
  out.counter("dgpp_prefill_chunk_steps_total", "Budgeted prefill advances; a grouped walk counts once.", m.prefill_chunk_steps);
  out.counter("dgpp_prefill_chunk_budget_tokens_total", "Reader token budgets offered to budgeted prefill advances.", m.prefill_chunk_budget_tokens);
  out.counter("dgpp_prefill_chunk_available_tokens_total", "Reader budgets capped by remaining prompt tokens, before structural cuts.", m.prefill_chunk_available_tokens);
  out.counter("dgpp_prefill_chunk_computed_tokens_total", "Reader tokens computed in budgeted prefill advances.", m.prefill_chunk_computed_tokens);
  out.counter("dgpp_mixed_steps_total", "Decode passes sharing a walk with prefill.", m.mixed_steps);
  out.counter("dgpp_mixed_seconds_total", "Shared wall time included in both prefill and decode seconds; subtract once when summing.",
              m.mixed_ms / 1000.0);

  // Decode graph batches (docs/operations.md, decode graph batch counters).
  out.gauge("dgpp_decode_batch_last_slots", "Capacity of the last launched decode graph.",
            int64_t{m.decode_batch.slots});
  out.gauge("dgpp_decode_batch_last_active", "Requests in the last launched decode graph.",
            int64_t{m.decode_batch.active});
  out.gauge("dgpp_decode_batch_last_rows_per_request", "Verification width of the last launch.",
            int64_t{m.decode_batch.rows_per_request});
  out.counter("dgpp_decode_batch_replays_total", "Decode graph launches.", m.decode_batch.replays);
  out.counter("dgpp_decode_batch_rows_total", "Rows the decode graph launches carried.", m.decode_batch.rows);
  out.counter("dgpp_decode_batch_padded_rows_total", "Padded verification rows in those launches.",
              m.decode_batch.padded_rows);
  for (int slots = 1; slots <= sched::SchedulerEngine::DecodeBatchStats::kMaxSlots; ++slots)
    out.counter("dgpp_decode_batch_replays_by_slots_total", "Decode graph launches by graph capacity.",
                m.decode_batch.replays_by_slots[slots], "slots=\"" + std::to_string(slots) + "\"");

  // Speculative decoding (docs/openai-compatibility.md, speculative decoding counters).
  out.gauge("dgpp_spec_decode_depth", "Configured MTP draft depth (0: off).", int64_t{m.mtp.depth});
  out.counter("dgpp_spec_decode_num_drafts_total", "Request verification rounds.", m.mtp.attempts[0]);
  out.counter("dgpp_spec_decode_num_draft_tokens_total", "Draft tokens verified.", drafted);
  out.counter("dgpp_spec_decode_num_accepted_tokens_total", "Draft tokens accepted.", accepted);
  out.counter("dgpp_spec_decode_num_lookup_fused_total", "Steps whose drafts a prompt-history match replaced.",
              m.mtp.lookup_fused);
  out.counter("dgpp_spec_decode_num_lookup_agree_fused_total",
              "Fused steps taken below nstrong, on device-pick agreement.", m.mtp.lookup_agree_fused);
  out.counter("dgpp_spec_decode_num_lookup_sampled_fused_total",
              "Sampled steps with a complete history proposal.",
              m.mtp.lookup_sampled_fused);
  for (int p = 0; p < m.mtp.depth && p < 8; ++p)
    out.counter("dgpp_spec_decode_num_draft_tokens_per_pos_total", "Draft tokens verified at each draft position.",
                m.mtp.attempts[p], "position=\"" + std::to_string(p) + "\"");
  for (int p = 0; p < m.mtp.depth && p < 8; ++p)
    out.counter("dgpp_spec_decode_num_accepted_tokens_per_pos_total", "Draft tokens accepted at each draft position.",
                m.mtp.accepts[p], "position=\"" + std::to_string(p) + "\"");

  // The prefix cache.
  out.gauge("dgpp_prefix_cache_slots", "Prefix-cache snapshot slots (0: off).", int64_t{m.prefix_slots});
  out.gauge("dgpp_prefix_cache_entries", "Live prefix-cache entries.", int64_t{m.prefix_entries});
  out.gauge("dgpp_prefix_cache_blocks_pinned", "K/V pool blocks the entries pin.", m.prefix_blocks_pinned);
  out.gauge("dgpp_prefix_cache_pinned", "Entries a prompt_cache_key pins against eviction.", static_cast<int64_t>(m.prefix_pinned));
  out.gauge("dgpp_prefix_cache_snapshot_bytes", "Bytes per arena snapshot.", pe.snapshot_bytes);
  out.counter("dgpp_prefix_cache_hits_total", "Admissions that attached to an entry.", m.prefix_hits);
  out.counter("dgpp_prefix_cache_partial_hits_total", "Of the hits, admissions that attached inside an entry.",
              m.prefix_partial_hits);
  out.counter("dgpp_prefix_cache_misses_total", "Admissions that found no entry.", m.prefix_misses);
  out.counter("dgpp_prefix_cache_queries_total", "Prefix-cache lookups (hits plus misses).",
              m.prefix_hits + m.prefix_misses);
  out.counter("dgpp_prefix_cache_tokens_saved_total", "Prompt tokens attaches skipped.", m.prefix_tokens_saved);
  out.counter("dgpp_prefix_cache_snapshots_total", "Entries taken at prefill cuts.", m.prefix_snapshots);
  out.counter("dgpp_prefix_cache_head_snapshots_total",
              "Entries taken at or inside a prompt's opening.", m.prefix_head_snapshots);
  out.counter("dgpp_prefix_cache_close_entries_total", "Rolling snapshots kept as entries at retire.",
              m.prefix_close_entries);
  out.counter("dgpp_prefix_cache_rolling_snapshots_total", "Rolling snapshots of live requests.", m.prefix_rolling);
  out.counter("dgpp_prefix_cache_hop_snapshots_total", "Hop snapshots.", m.prefix_hops);
  out.counter("dgpp_prefix_cache_tail_snapshots_total",
              "Snapshots taken at an answer's last token after its final step ran past it.", m.prefix_tails);
  out.counter("dgpp_prefix_cache_evictions_total", "Entries evicted.", m.prefix_evictions);
  out.counter("dgpp_prefix_cache_duplicates_total", "Snapshots dropped as duplicates.", m.prefix_duplicates);
  out.counter("dgpp_prefix_cache_skipped_no_block_total",
              "Snapshots skipped because the K/V pool had no block to pin (pool pressure).",
              m.prefix_skipped_no_block);
  out.counter("dgpp_prefix_cache_skipped_no_slot_total", "Snapshots skipped for want of an arena slot.",
              m.prefix_skipped);
  out.counter("dgpp_prefix_cache_skipped_hop_fallback_total",
              "Hops passed by sampled fallback after snapshot capture was skipped.",
              m.prefix_skipped_hop_fallback);
  out.counter("dgpp_prefix_cache_skipped_hop_mismatch_total",
              "Hop snapshots dropped for inconsistent outcomes or arena contents.",
              m.prefix_skipped_hop_mismatch);
  out.counter("dgpp_prefix_cache_skipped_image_bytes_total", "Snapshots skipped over the image-bytes bound.",
              m.prefix_skipped_image_bytes);
  out.counter("dgpp_prefix_cache_arena_snapshots_total", "Arena snapshot copies.", pe.snapshots);
  out.counter("dgpp_prefix_cache_arena_snapshot_seconds_total", "Time in arena snapshot copies.",
              pe.snapshot_ms / 1000.0);
  out.counter("dgpp_prefix_cache_arena_attaches_total", "Arena attach copies.", pe.attaches);
  out.counter("dgpp_prefix_cache_arena_attach_seconds_total", "Time in arena attach copies.", pe.attach_ms / 1000.0);

  // Distributions.
  out.histogram("dgpp_time_to_first_token_seconds", "Door to first token, by prefix-cache attach.", st.ttft_hit_s,
                "prefix_cache=\"hit\"");
  out.histogram("dgpp_time_to_first_token_seconds", "Door to first token, by prefix-cache attach.", st.ttft_miss_s,
                "prefix_cache=\"miss\"");
  out.histogram("dgpp_request_queue_time_seconds", "Door to engine slot.", st.queue_s);
  out.histogram("dgpp_preparation_queue_time_seconds", "Time waiting for a preparation worker, per stage.", st.preparation_wait_s);
  out.histogram("dgpp_preparation_work_seconds", "Preparation worker time, per stage.", st.preparation_work_s);
  out.histogram("dgpp_request_prefill_time_seconds", "Engine slot to first token.", st.prefill_s);
  out.histogram("dgpp_request_decode_time_seconds", "First token to retire.", st.decode_s);
  out.histogram("dgpp_e2e_request_latency_seconds", "Door to retire.", st.e2e_s);
  out.histogram("dgpp_request_time_per_output_token_seconds", "Decode time per output token after the first.",
                st.tpot_s);
  out.histogram("dgpp_inter_token_latency_seconds",
                "Gap between engine passes that delivered a request's tokens (MTP lands several per pass).",
                st.itl_s);
  out.histogram("dgpp_decode_step_duration_seconds", "Engine decode step time (each pass's mean, per step).",
                st.step_s);
  out.histogram("dgpp_request_prompt_tokens", "Prompt tokens per request.", st.prompt_tokens);
  out.histogram("dgpp_request_generation_tokens", "Generated tokens per request.", st.generation_tokens);
  if (rank_metrics_)
    write_rank_metrics(out, rank_identity_, m, snapshot_age_s, /*ticks=*/-1, rank_collectives_);
  w.respond(200, "text/plain; version=0.0.4; charset=utf-8", out.take());
}

void GenerationService::route_metrics(HttpResponseWriter& w) {  Scheduler::Meters m;
  Stats st;
  const auto prefills = engine_->prefill_monitor()->snapshot();
  dgpp::sched::SchedulerEngine::PrefixEngineStats pe;
  dgpp::sched::SchedulerEngine::DiskEngineStats de;
  double snapshot_age_ms = 0;
  size_t pending_admissions = 0, pending_cancellations = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    m = meters_;
    st = stats_;
    pe = prefix_stats_;
    de = disk_stats_;
    snapshot_age_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - meters_published_).count();
    pending_admissions = pending_admissions_.size();
    pending_cancellations = pending_cancels_.size();
    count_live(&m, prefills);
  }
  std::string out = "{\"scheduler\":{\"active\":";
  append_json_int(&out, m.active);
  out.append(",\"queued\":");
  append_json_int(&out, m.queued);
  out.append(",\"terminal\":");
  append_json_int(&out, m.terminal);
  out.append(",\"records\":");
  append_json_int(&out, m.records);
  out.append(",\"record_tokens\":");
  append_json_int(&out, m.record_tokens);
  out.append(",\"pool_blocks_total\":");
  append_json_int(&out, m.pool_blocks_total);
  out.append(",\"pool_blocks_in_use\":");
  append_json_int(&out, m.pool_blocks_in_use);
  out.append(",\"prefilling\":");
  append_json_int(&out, m.prefilling);
  out.append(",\"tokens_generated\":");
  append_json_int(&out, m.tokens_generated);
  out.append(",\"snapshot_age_ms\":");
  append_json_float(&out, snapshot_age_ms);
  // The throughput line's counters, cumulative: a scraper
  // differences them the way the line does.
  out.append(",\"prompts_prefilled\":");
  append_json_int(&out, m.prompts_prefilled);
  out.append(",\"prompt_tokens\":");
  append_json_int(&out, m.prompt_tokens);
  out.append(",\"prompt_tokens_computed\":");
  append_json_int(&out, m.prompt_tokens_computed);
  out.append(",\"decode_steps\":");
  append_json_int(&out, m.decode_steps);
  out.append(",\"mixed_steps\":");
  append_json_int(&out, m.mixed_steps);
  out.append(",\"decode_rows\":");
  append_json_int(&out, m.decode_rows);
  out.append(",\"decode_batch\":{\"last_slots\":");
  append_json_int(&out, m.decode_batch.slots);
  out.append(",\"last_active\":");
  append_json_int(&out, m.decode_batch.active);
  out.append(",\"last_rows_per_request\":");
  append_json_int(&out, m.decode_batch.rows_per_request);
  out.append(",\"replays\":");
  append_json_int(&out, m.decode_batch.replays);
  out.append(",\"rows\":");
  append_json_int(&out, m.decode_batch.rows);
  out.append(",\"padded_rows\":");
  append_json_int(&out, m.decode_batch.padded_rows);
  out.append(",\"replays_by_slots\":{");
  for (int slots = 1; slots <= sched::SchedulerEngine::DecodeBatchStats::kMaxSlots; ++slots) {
    if (slots > 1) out.push_back(',');
    out.push_back('"');
    append_json_int(&out, slots);
    out.append("\":");
    append_json_int(&out, m.decode_batch.replays_by_slots[slots]);
  }
  out.append("}}");
  // Engine-lifetime verification counters, published by the scheduler.
  // num_drafts_total counts request verification rounds, not draft tokens.
  // Sum position attempts: scheduled verification depth can vary between rounds.
  out.append(",\"spec_decode\":{\"depth\":");
  append_json_int(&out, m.mtp.depth);
  out.append(",\"num_drafts_total\":");
  append_json_int(&out, m.mtp.attempts[0]);
  uint64_t drafted = 0, accepted = 0;
  for (int p = 0; p < m.mtp.depth && p < 8; ++p) {
    drafted += m.mtp.attempts[p];
    accepted += m.mtp.accepts[p];
  }
  out.append(",\"num_draft_tokens_total\":");
  append_json_int(&out, drafted);
  out.append(",\"num_accepted_tokens_total\":");
  append_json_int(&out, accepted);
  out.append(",\"num_draft_tokens_per_pos_total\":[");
  for (int p = 0; p < m.mtp.depth && p < 8; ++p) {
    if (p) out.push_back(',');
    append_json_int(&out, m.mtp.attempts[p]);
  }
  out.append("],\"num_accepted_tokens_per_pos_total\":[");
  for (int p = 0; p < m.mtp.depth && p < 8; ++p) {
    if (p) out.push_back(',');
    append_json_int(&out, m.mtp.accepts[p]);
  }
  out.append("],\"num_lookup_fused_total\":");
  append_json_int(&out, m.mtp.lookup_fused);
  out.append(",\"num_lookup_agree_fused_total\":");
  append_json_int(&out, m.mtp.lookup_agree_fused);
  out.append(",\"num_lookup_sampled_fused_total\":");
  append_json_int(&out, m.mtp.lookup_sampled_fused);
  out.append("}");
  {
    char tbuf[192];
    std::snprintf(tbuf, sizeof(tbuf), ",\"prefill_ms\":%.1f,\"prefill_request_ms\":%.1f,\"step_ms\":%.1f,\"mixed_ms\":%.1f",
                  m.prefill_ms, m.prefill_request_ms, m.step_ms, m.mixed_ms);
    out.append(tbuf);
  }
  out.append(",\"prefill_chunks\":{\"steps\":");
  append_json_int(&out, m.prefill_chunk_steps);
  out.append(",\"budget_tokens\":");
  append_json_int(&out, m.prefill_chunk_budget_tokens);
  out.append(",\"available_tokens\":");
  append_json_int(&out, m.prefill_chunk_available_tokens);
  out.append(",\"computed_tokens\":");
  append_json_int(&out, m.prefill_chunk_computed_tokens);
  out.append(",\"adaptive_limit_tokens\":");
  append_json_int(&out, m.prefill_adaptive_limit_tokens);
  {
    char dbuf[48];
    std::snprintf(dbuf, sizeof(dbuf), ",\"decode_pass_ms\":%.1f", m.prefill_decode_pass_ms);
    out.append(dbuf);
  }
  out.append("}");
  out.append("}");
  out.append(",\"service\":{\"requests_total\":");
  append_json_int(&out, static_cast<int64_t>(st.requests_total));
  out.append(",\"requests_shed\":");
  append_json_int(&out, static_cast<int64_t>(st.requests_shed));
  out.append(",\"pending_admissions\":");
  append_json_int(&out, static_cast<int64_t>(pending_admissions));
  out.append(",\"pending_cancellations\":");
  append_json_int(&out, static_cast<int64_t>(pending_cancellations));
  out.append(",\"requests_cancelled\":");
  append_json_int(&out, static_cast<int64_t>(st.requests_cancelled));
  out.append(",\"requests_shed_pool\":");
  append_json_int(&out, static_cast<int64_t>(st.requests_shed_pool));
  out.append(",\"requests_failed\":");
  append_json_int(&out, static_cast<int64_t>(st.requests_failed));
  out.append(failed() ? ",\"engine_failed\":true" : ",\"engine_failed\":false");
  out.append(",\"reservations_grown\":");
  append_json_int(&out, m.reservations_grown);
  out.append(",\"admission\":{\"mode\":\"");
  out.append(dgpp::sched::AdmissionPolicy::name(sched_.admission_policy().mode));
  out.append("\",\"window\":");
  append_json_int(&out, sched_.admission_policy().window_tokens);
  out.append(",\"prefill_budget_tokens\":");
  append_json_int(&out, sched_.admission_policy().prefill_budget_tokens);
  out.append(",\"prefill_idle_budget_tokens\":");
  append_json_int(&out, sched_.admission_policy().prefill_idle_budget_tokens);
  out.append(",\"prefill_early_admission\":");
  out.append(sched_.admission_policy().prefill_early_admission ? "true" : "false");
  out.append(",\"prefill_budget_automatic\":");
  out.append(sched_.admission_policy().prefill_budget_automatic ? "true" : "false");
  out.append(",\"decode_gap_target_ms\":");
  append_json_int(&out, sched_.admission_policy().decode_gap_target_ms);
  out.append(",\"first_token_target_ms\":");
  append_json_int(&out, sched_.admission_policy().first_token_target_ms);
  out.append(",\"prefill_latency_headroom_pct\":");
  append_json_int(&out, sched_.admission_policy().prefill_latency.headroom_pct);
  out.append(",\"prefill_growth_factor\":");
  append_json_int(&out, sched_.admission_policy().prefill_latency.growth_factor);
  out.append(",\"prefill_cost_recovery_pct\":");
  append_json_int(&out, sched_.admission_policy().prefill_latency.recovery_pct);
  out.append(",\"prefill_initial_tokens\":");
  append_json_int(&out, sched_.admission_policy().prefill_latency.initial_tokens);
  out.append(",\"prefill_idle_floor_tokens\":");
  append_json_int(&out, sched_.admission_policy().prefill_latency.idle_floor_tokens);
  if (sched_.admission_policy().prefill_latency.idle_initial_tokens) {
    out.append(",\"prefill_idle_initial_tokens\":");
    append_json_int(&out, sched_.admission_policy().prefill_latency.idle_initial_tokens);
  }
  out.append("}");
  out.append(",\"latency_target_misses\":{\"first_token\":");
  append_json_int(&out, static_cast<int64_t>(st.first_token_target_misses));
  out.append(",\"decode_gap\":");
  append_json_int(&out, static_cast<int64_t>(st.decode_gap_target_misses));
  out.append("}");
  out.append(",\"tokens_out\":");
  append_json_int(&out, static_cast<int64_t>(st.tokens_out));
  out.append(",\"rejects_bad\":");
  append_json_int(&out, static_cast<int64_t>(st.rejects_bad));
  out.append(",\"rejects_by_reason\":{");
  for (int i = 0; i < Stats::kRejectionReasons; ++i) {
    if (i) out.push_back(',');
    append_json_string(&out, kRejectionNames[i]);
    out.push_back(':');
    append_json_int(&out, static_cast<int64_t>(st.rejects_by_reason[i]));
  }
  out.push_back('}');
  out.append(",\"tool_calls_out\":");
  append_json_int(&out, static_cast<int64_t>(st.tool_calls_out));
  out.append("}");
  // The prefix cache (M7): capacity, hits, tokens saved, entries taken and
  // evicted, blocks pinned, the arena's measured copy times and the TTFT
  // split — every number an operator needs to size the arena.
  const auto avg = [](double sum, int64_t n) { return n > 0 ? sum / static_cast<double>(n) : 0.0; };
  char buf[64];
  const auto append_ms = [&](const char* key, double v) {
    std::snprintf(buf, sizeof(buf), ",\"%s\":%.3f", key, v);
    out.append(buf);
  };
  out.append(",\"prefix_cache\":{\"enabled\":");
  out.append(m.prefix_slots > 0 ? "true" : "false");
  out.append(",\"slots\":");
  append_json_int(&out, m.prefix_slots);
  out.append(",\"min_tokens\":");
  append_json_int(&out, sched_.admission_policy().prefix_min_tokens);
  out.append(sched_.admission_policy().prefix_head_snapshots ? ",\"head_cuts\":true"
                                                               : ",\"head_cuts\":false");
  out.append(sched_.admission_policy().prefill_sparse_cuts ? ",\"sparse_cuts_on\":true"
                                                           : ",\"sparse_cuts_on\":false");
  out.append(sched_.admission_policy().prefix_partial_hits ? ",\"partial_hits_on\":true"
                                                             : ",\"partial_hits_on\":false");
  out.append(sched_.admission_policy().prefix_shared_read ? ",\"shared_read_on\":true"
                                                          : ",\"shared_read_on\":false");
  out.append(sched_.admission_policy().prefix_tail_snapshots ? ",\"tail_snapshots_on\":true"
                                                               : ",\"tail_snapshots_on\":false");
  out.append(",\"entries\":");
  append_json_int(&out, m.prefix_entries);
  out.append(",\"hits\":");
  append_json_int(&out, m.prefix_hits);
  out.append(",\"misses\":");
  append_json_int(&out, m.prefix_misses);
  out.append(",\"tokens_saved\":");
  append_json_int(&out, m.prefix_tokens_saved);
  out.append(",\"partial_hits\":");
  append_json_int(&out, m.prefix_partial_hits);
  out.append(",\"snapshots\":");
  append_json_int(&out, m.prefix_snapshots);
  out.append(",\"head_snapshots\":");
  append_json_int(&out, m.prefix_head_snapshots);
  out.append(",\"close_entries\":");
  append_json_int(&out, m.prefix_close_entries);
  out.append(",\"rolling_snapshots\":");
  append_json_int(&out, m.prefix_rolling);
  out.append(",\"hop_snapshots\":");
  append_json_int(&out, m.prefix_hops);
  out.append(",\"tail_snapshots\":");
  append_json_int(&out, m.prefix_tails);
  out.append(",\"evictions\":");
  append_json_int(&out, m.prefix_evictions);
  out.append(",\"duplicates\":");
  append_json_int(&out, m.prefix_duplicates);
  out.append(",\"skipped_no_block\":");
  append_json_int(&out, m.prefix_skipped_no_block);
  out.append(",\"skipped_no_slot\":");
  append_json_int(&out, m.prefix_skipped);
  out.append(",\"skipped_hop_fallback\":");
  append_json_int(&out, m.prefix_skipped_hop_fallback);
  out.append(",\"skipped_hop_mismatch\":");
  append_json_int(&out, m.prefix_skipped_hop_mismatch);
  out.append(",\"skipped_image_bytes\":");
  append_json_int(&out, m.prefix_skipped_image_bytes);
  out.append(",\"image_bytes\":");
  append_json_int(&out, m.prefix_image_bytes);
  out.append(",\"blocks_pinned\":");
  append_json_int(&out, m.prefix_blocks_pinned);
  out.append(",\"pinned\":");
  append_json_int(&out, m.prefix_pinned);
  out.append(",\"snapshot_bytes\":");
  append_json_int(&out, pe.snapshot_bytes);
  out.append(",\"arena_snapshots\":");
  append_json_int(&out, pe.snapshots);
  append_ms("snapshot_ms_avg", avg(pe.snapshot_ms, pe.snapshots));
  out.append(",\"arena_attaches\":");
  append_json_int(&out, pe.attaches);
  append_ms("attach_ms_avg", avg(pe.attach_ms, pe.attaches));
  out.append(",\"ttft_hit_count\":");
  append_json_int(&out, static_cast<int64_t>(st.ttft_hit_count));
  append_ms("ttft_hit_ms_avg", avg(st.ttft_hit_ms, static_cast<int64_t>(st.ttft_hit_count)));
  out.append(",\"ttft_miss_count\":");
  append_json_int(&out, static_cast<int64_t>(st.ttft_miss_count));
  append_ms("ttft_miss_ms_avg", avg(st.ttft_miss_ms, static_cast<int64_t>(st.ttft_miss_count)));
  out.append(",\"key\":");
  append_json_string(&out, cfg_.prefix_key);
  // The NVMe cold tier (issue #26): the slab's occupancy, its entries and
  // block records, the spills and restores begun / committed / failed,
  // disk evictions, the ops in flight, the bytes moved and their times.
  out.append("},\"nvme_cache\":{\"enabled\":");
  out.append(m.disk_enabled ? "true" : "false");
  out.append(",\"pages_total\":");
  append_json_int(&out, m.disk_pages_total);
  out.append(",\"pages_used\":");
  append_json_int(&out, m.disk_pages_used);
  out.append(",\"page_bytes\":");
  append_json_int(&out, m.disk_page_bytes);
  out.append(",\"bytes_total\":");
  append_json_int(&out, m.disk_pages_total * m.disk_page_bytes);
  out.append(",\"bytes_used\":");
  append_json_int(&out, m.disk_pages_used * m.disk_page_bytes);
  out.append(",\"entries\":");
  append_json_int(&out, m.disk_entries);
  out.append(",\"blocks\":");
  append_json_int(&out, m.disk_blocks);
  out.append(",\"spills\":");
  append_json_int(&out, m.disk_spills);
  out.append(",\"spilled\":");
  append_json_int(&out, m.disk_spilled);
  out.append(",\"spill_failed\":");
  append_json_int(&out, m.disk_spill_failed);
  out.append(",\"spill_skipped\":");
  append_json_int(&out, m.disk_spill_skipped);
  out.append(",\"restores\":");
  append_json_int(&out, m.disk_restores);
  out.append(",\"restored\":");
  append_json_int(&out, m.disk_restored);
  out.append(",\"restore_failed\":");
  append_json_int(&out, m.disk_restore_failed);
  out.append(",\"tokens_restored\":");
  append_json_int(&out, m.disk_tokens_restored);
  out.append(",\"pinned\":");
  append_json_int(&out, m.disk_pinned);
  out.append(",\"adopted\":");
  append_json_int(&out, m.disk_adopted);
  out.append(",\"blocks_shared\":");
  append_json_int(&out, m.disk_blocks_shared);
  out.append(",\"evictions\":");
  append_json_int(&out, m.disk_evictions);
  out.append(",\"pending\":");
  append_json_int(&out, m.disk_pending);
  out.append(",\"worker_pending\":");
  append_json_int(&out, de.pending);
  out.append(",\"bytes_written\":");
  append_json_int(&out, de.bytes_written);
  out.append(",\"bytes_read\":");
  append_json_int(&out, de.bytes_read);
  out.append(",\"failures\":");
  append_json_int(&out, de.failures);
  append_ms("spill_ms_avg", avg(de.spill_ms, de.spills));
  append_ms("restore_ms_avg", avg(de.restore_ms, de.restores));
  out.append("},\"prefill\":{\"requests\":[");
  int64_t total = 0, processed = 0, cached = 0;
  const auto now = std::chrono::steady_clock::now();
  for (size_t i = 0; i < prefills.size(); ++i) {
    const auto& p = prefills[i];
    if (i) out.push_back(',');
    out.append("{\"id\":");
    append_json_string(&out, p.id);
    out.append(",\"slot\":");
    append_json_int(&out, p.slot);
    out.append(",\"prompt_tokens\":");
    append_json_int(&out, p.total);
    out.append(",\"processed_tokens\":");
    append_json_int(&out, p.processed);
    out.append(",\"cached_tokens\":");
    append_json_int(&out, p.cached);
    out.append(",\"computed_tokens\":");
    append_json_int(&out, p.processed - p.cached);
    out.append(",\"remaining_tokens\":");
    append_json_int(&out, p.total - p.processed);
    out.append(",\"elapsed_ms\":");
    append_json_float(&out, std::chrono::duration<double, std::milli>(now - p.started).count());
    out.push_back('}');
    total += p.total;
    processed += p.processed;
    cached += p.cached;
  }
  out.append("],\"prompt_tokens\":");
  append_json_int(&out, total);
  out.append(",\"processed_tokens\":");
  append_json_int(&out, processed);
  out.append(",\"cached_tokens\":");
  append_json_int(&out, cached);
  out.append(",\"computed_tokens\":");
  append_json_int(&out, processed - cached);
  out.append(",\"remaining_tokens\":");
  append_json_int(&out, total - processed);
  out.append("}}");
  w.respond(200, "application/json", std::move(out));
}

// ---------------------------------------------------------------------------
// The admission interface
// ---------------------------------------------------------------------------

void GenerationService::enqueue_group(
    std::vector<std::shared_ptr<StreamRecord>> records,
    std::vector<SchedulerRequest> requests) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++stats_.requests_total;
  // EVERY record enters the lifecycle list at enqueue — the observer,
  // the disconnect hook, and the pump must see a request that is
  // still waiting for the engine thread (a disconnect can race the
  // engine pass, and the cancel has to land either way).
  for (auto& r : records) records_.push_back(r);
  // A request's choices are admitted or shed TOGETHER (n, 2026-09-06): a
  // half-shed group would answer with fewer choices than asked.
  if (shutdown_ || pending_admissions_.size() + records.size() >
                       static_cast<size_t>(cfg_.queue_limit)) {
    for (auto& r : records) {
      r->reject_overloaded = true;
      r->shutting_down = shutdown_;
      r->engine_failed = failed_;
    }
    records.front()->group->counted_shed = true;
    ++stats_.requests_shed;
    return;
  }
  auto& first = *records.front();
  if (first.stream) {
    first.writer->begin_stream();
    if (first.responses) first.responses->begin(*first.writer);
  }
  for (size_t i = 0; i < records.size(); ++i)
    pending_admissions_.push_back(
        PendingAdmission{records[i], std::move(requests[i])});
}

void GenerationService::on_disconnect(uint64_t tag) {
  for (auto it = preparation_jobs_.begin(); it != preparation_jobs_.end(); ++it) {
    auto& job = *it;
    if (job->result.tag != tag) continue;
    job->writer = nullptr;
    job->cancelled.store(true);
    std::lock_guard lock(preparation_mutex_);
    if (job->state == PreparationJob::State::queued) {
      std::erase(preparation_queue_, job);
      preparation_bytes_->fetch_sub(job->result.accounted_bytes);
      preparation_count_.fetch_sub(1);
      preparation_jobs_.erase(it);
    }
    break;
  }
  for (auto& pending : file_work_)
    if (pending.tag == tag) pending.writer = nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  // Every record on the connection (a request's n choices share the tag).
  for (auto& r : records_) {
    if (r->tag != tag) continue;
    r->writer_dead = true;
    r->writer = nullptr;
    if (!r->done && !r->cancel_armed) {
      // Stage 4's contract: a client disconnect maps onto the same
      // deterministic retire path as scripted cancellation.
      r->cancel_armed = true;
      pending_cancels_.push_back(PendingCancel{r->sched_id});
      if (!r->group->counted_cancelled) {
        r->group->counted_cancelled = true;
        ++stats_.requests_cancelled;
      }
      DGPP_LOG_INFO("serve: request {} cancelled by client disconnect",
                    r->sched_id);
    }
  }
  // An unknown tag: a long-finished record's connection finally closed.
}

// ---------------------------------------------------------------------------
// The observer (engine thread — the scheduler's inline callbacks)
// ---------------------------------------------------------------------------

void GenerationService::push_content(StreamRecord& r, std::string text) {
  if (text.empty()) return;
  r.content += text;
  mark_content_logprobs(r);
  if (r.stream && !(r.responses && r.responses->compact)) {
    ParserEvent ev;
    ev.kind = ParserEvent::Kind::kContent;
    ev.text = std::move(text);
    r.pending.push_back(std::move(ev));
  }
}

void GenerationService::mark_content_logprobs(StreamRecord& r) {
  // The stop scanner emits a prefix of its input and may hold a tail.
  // Attribute only bytes that actually reached message.content.
  while (r.content_span_cursor < r.content_spans.size()) {
    const auto& span = r.content_spans[r.content_span_cursor];
    if (span.begin >= (r.chat ? r.content.size() : r.out_text.size())) break;
    r.content_lps[span.token] = true;
    ++r.content_span_cursor;
  }
}

void GenerationService::request_stop(StreamRecord& r) {
  if (r.stopped) return;
  r.stopped = true;
  r.stop_tokens = static_cast<int>(r.ids.size());
  pending_stops_.push_back(r.sched_id);
}

void GenerationService::absorb(StreamRecord& r, ParserEvent ev) {
  // usage's reasoning_tokens: the ids up to and including </think>.
  if (ev.kind == ParserEvent::Kind::kReasoningClosed) r.reasoning_open = false;
  // Past a stop match nothing more is shown (the request is retiring).
  if (r.stop.hit || !r.generation_error.empty()) return;
  // The fold knob: reasoning rides as content text, the model's own
  // "</think>" included where it produced it — exactly the decode a
  // client of a server without a reasoning parser would see.
  if (cfg_.reasoning_in_content && !r.responses) {
    if (ev.kind == ParserEvent::Kind::kReasoning) {
      ev.kind = ParserEvent::Kind::kContent;
    } else if (ev.kind == ParserEvent::Kind::kReasoningClosed) {
      ev.kind = ParserEvent::Kind::kContent;
      ev.text = markers_.think_close.text;
    }
  }
  switch (ev.kind) {
    case ParserEvent::Kind::kReasoning:
      if (r.responses && r.responses->compact) return;
      if (!r.responses) r.reasoning += ev.text;
      break;
    case ParserEvent::Kind::kContent:
      if (ev.text.empty()) return;
      for (const auto& span : ev.tokens)
        r.content_spans.push_back({span.token, r.content_input_bytes + span.begin,
                                   r.content_input_bytes + span.end});
      r.content_input_bytes += ev.text.size();
      if (r.stop.active()) {
        // The stop strings match the content: the scanner
        // shows what precedes a match and holds a tail that could still
        // begin one.
        std::string shown = r.stop.feed(ev.text);
        if (r.stop.hit) request_stop(r);
        if (shown.empty()) return;
        ev.text = std::move(shown);
      }
      r.content += ev.text;
      mark_content_logprobs(r);
      break;
    case ParserEvent::Kind::kToolCall:
      if (r.responses && !r.responses->permits_call(ev.call.name, r.calls.size())) {
        r.generation_error = "the model produced a tool call outside this request's tool selection";
        request_stop(r);
        return;
      }
      if (call_text_ && !ev.call.model_arguments.empty())
        call_text_->remember(ev.call.name, ev.call.model_arguments);
      if (std::find(r.custom_tools.begin(), r.custom_tools.end(), ev.call.name) != r.custom_tools.end()) {
        try {
          const auto parsed = dgpp::minijson::parse(ev.call.arguments);
          const auto* input = parsed.root.find("input");
          if (!input || !input->is_string()) throw std::invalid_argument("input must be a string");
          ev.call.arguments = std::string(input->as_string());
          ev.call.custom = true;
        } catch (const std::exception&) {
          r.generation_error = "the model produced an invalid custom tool input";
          request_stop(r);
          return;
        }
      }
      r.calls.push_back(ev.call);
      stats_.tool_calls_out++;
      break;
    case ParserEvent::Kind::kReasoningClosed:
      return;  // structural only
  }
  if (r.stream && !(r.responses && r.responses->compact)) r.pending.push_back(std::move(ev));
}

void GenerationService::on_token(const std::string& id, int64_t token,
                                 int steps_done) {
  bool output_ready = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : records_) {
      if (r->sched_id != id || r->done) continue;
      const auto now = std::chrono::steady_clock::now();
      if (steps_done == 1) {
        // The first token: the time to first token, split by whether the
        // prefix cache served the prompt's head (M7).
        const double ms = std::chrono::duration<double, std::milli>(now - r->arrived).count();
        if (sched_.admission_policy().first_token_target_ms > 0 &&
            ms > sched_.admission_policy().first_token_target_ms)
          ++stats_.first_token_target_misses;
        if (r->prefix_hit) {
          stats_.ttft_hit_count++;
          stats_.ttft_hit_ms += ms;
          stats_.ttft_hit_s.observe(ms / 1000.0);
        } else {
          stats_.ttft_miss_count++;
          stats_.ttft_miss_ms += ms;
          stats_.ttft_miss_s.observe(ms / 1000.0);
        }
        r->first_token_seen = true;
        r->first_token_at = now;
        r->last_pass_at = now;
        r->last_pass_tokens = 1;
        if (r->admit_seen)
          stats_.prefill_s.observe(std::chrono::duration<double>(now - r->admitted_at).count());
      }
      // Separate response timing state; the measurements above keep their
      // existing definitions, including queue time in TTFT.
      if (steps_done == 1) {
        ++r->group->prefill_tokens;
        if (r->choice == 0 && r->admit_seen)
          r->group->prompt_ms =
              std::chrono::duration<double, std::milli>(now - r->admitted_at).count();
      }
      if (r->group->first_token == std::chrono::steady_clock::time_point{})
        r->group->first_token = now;
      r->group->last_token = now;
      r->ids.push_back(token);
      if (r->logprobs >= 0) r->content_lps.push_back(false);
      if (r->chat) {
        if (r->reasoning_open) ++r->reasoning_tokens;
        // The parser routes the id by state (reasoning / content / a tool
        // call block) and yields the exact text deltas of each run.
        std::vector<ParserEvent> events;
        r->parser->feed(token, &events);
        // The model's own <think> (a prompt that left it the choice): the
        // opener counts as reasoning, as does everything through </think>.
        if (!r->reasoning_open && r->parser->in_reasoning()) {
          r->reasoning_open = true;
          ++r->reasoning_tokens;
        }
        for (ParserEvent& ev : events) absorb(*r, std::move(ev));
      } else {
        // Decoding concatenates per-token bytes. Only decode the new id;
        // stop scanning and the HTTP UTF-8 carry handle the visible text.
        std::string suffix = frontend_->decode_ids({token});
        if (r->logprobs >= 0 && !suffix.empty()) {
          r->content_spans.push_back({r->ids.size() - 1, r->content_input_bytes,
                                      r->content_input_bytes + suffix.size()});
          r->content_input_bytes += suffix.size();
        }
        if (r->stop.hit) {
          suffix.clear();
        } else if (r->stop.active()) {
          suffix = r->stop.feed(suffix);
          if (r->stop.hit) request_stop(*r);
        }
        r->delta += suffix;
        r->out_text += suffix;
        mark_content_logprobs(*r);
      }
      stats_.tokens_out++;
      output_ready = r->stream && (!r->pending.empty() || !r->delta.empty());
      break;
    }
  }
  if (output_ready) wakeup_();
  // The audit tap sees every engine event, even ones this record list
  // no longer knows (post-shutdown ticks) — cross-rank comparability
  // is the tap's entire job.
  if (audit_) audit_->on_token(id, token, steps_done);
}

void GenerationService::on_prefix(const std::string& id, const char* op,
                                  int64_t position, int slot) {
  const bool attach = std::strcmp(op, "attach") == 0;
  const bool stored = std::strcmp(op, "snapshot") == 0 || std::strcmp(op, "close") == 0;
  if (attach || stored) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : records_) {
      if (r->sched_id != id) continue;
      if (attach) {
        r->prefix_hit = true;
        r->prefix_position = position;
      } else {
        const int end = static_cast<int>(std::min<int64_t>(position, r->prompt_tokens));
        r->cache_write_end = std::max(r->cache_write_end, end);
      }
      break;
    }
  }
  if (audit_) audit_->on_prefix(id, op, position, slot);
}

void GenerationService::on_admit(const std::string& id, int slot) {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& r : records_) {
    if (r->sched_id != id || r->admit_seen) continue;
    r->admit_seen = true;
    r->admitted_at = std::chrono::steady_clock::now();
    stats_.queue_s.observe(std::chrono::duration<double>(r->admitted_at - r->arrived).count());
    break;
  }
  if (audit_) audit_->on_admit(id, slot);
}

std::vector<int64_t> GenerationService::prompt_boundaries(
    const std::vector<int64_t>& prompt) const {
  return role_boundaries(prompt, boundary_ids_, turn_marker_id_);
}

void GenerationService::on_token_logprobs(const std::string& id,
                                          int steps_done,
                                          const sample::Result& logprobs) {
  (void)steps_done;
  bool output_ready = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : records_) {
      if (r->sched_id != id || r->done) continue;
      if (r->logprobs >= 0) {
        r->lps.push_back(logprobs);
        r->lps_reported.push_back(false);
        output_ready = r->stream;
      }
      break;
    }
  }
  if (output_ready) wakeup_();
}

namespace {

void append_bytes_array(std::string* out, const std::string& s) {
  out->push_back('[');
  for (size_t i = 0; i < s.size(); ++i) {
    if (i) out->push_back(',');
    append_json_int(out, static_cast<unsigned char>(s[i]));
  }
  out->push_back(']');
}

}  // namespace

std::string GenerationService::logprobs_content(const StreamRecord& r,
                                                size_t from, size_t to,
                                                bool unreported_only) const {
  // {"content":[{"token","logprob","bytes","top_logprobs":[...]}, ...]}
  std::string out = "{\"content\":[";
  bool first = true;
  for (size_t i = from; i < to && i < r.lps.size(); ++i) {
    if (!r.content_lps[i] || (unreported_only && r.lps_reported[i])) continue;
    if (!first) out.push_back(',');
    first = false;
    const sample::Result& lp = r.lps[i];
    const std::string tok = frontend_->decode_ids({r.ids[i]});
    out.append("{\"token\":");
    {
      std::string shown(tok);  // the exact bytes ride in "bytes"; the text is UTF-8
      sanitize_utf8(&shown);
      append_json_string(&out, shown);
    }
    out.append(",\"logprob\":");
    append_json_float(&out, lp.logprob);
    out.append(",\"bytes\":");
    append_bytes_array(&out, tok);
    out.append(",\"top_logprobs\":[");
    for (size_t j = 0; j < lp.top_logprobs.size(); ++j) {
      if (j) out.push_back(',');
      const std::string alt = frontend_->decode_ids({lp.top_logprobs[j].first});
      out.append("{\"token\":");
      {
        std::string shown(alt);
        sanitize_utf8(&shown);
        append_json_string(&out, shown);
      }
      out.append(",\"logprob\":");
      append_json_float(&out, lp.top_logprobs[j].second);
      out.append(",\"bytes\":");
      append_bytes_array(&out, alt);
      out.push_back('}');
    }
    out.append("]}");
  }
  out.append("],\"refusal\":null}");
  return out;
}

std::string GenerationService::take_content_logprobs(StreamRecord& r) const {
  if (r.logprobs < 0) return {};
  std::string out = logprobs_content(r, 0, r.lps.size(), true);
  if (out == "{\"content\":[],\"refusal\":null}") return {};
  for (size_t i = 0; i < r.lps.size(); ++i)
    if (r.content_lps[i]) r.lps_reported[i] = true;
  return out;
}

std::string GenerationService::legacy_logprobs(const StreamRecord& r, size_t from, size_t to,
                                               bool unreported_only) const {
  // {"tokens":[...],"token_logprobs":[...],"top_logprobs":[{tok: lp}],
  //  "text_offset":[...]}
  std::string tokens = "[", lps = "[", tops = "[", offsets = "[";
  size_t offset = 0;
  bool first = true;
  for (size_t i = 0; i < r.lps.size() && i < to; ++i) {
    if (!r.content_lps[i]) continue;
    const std::string tok = frontend_->decode_ids({r.ids[i]});
    if (i < from || (unreported_only && r.lps_reported[i])) {
      offset += tok.size();
      continue;
    }
    if (!first) {
      tokens.push_back(',');
      lps.push_back(',');
      tops.push_back(',');
      offsets.push_back(',');
    }
    first = false;
    std::string shown = tok;
    sanitize_utf8(&shown);
    append_json_string(&tokens, shown);
    append_json_float(&lps, r.lps[i].logprob);
    tops.push_back('{');
    for (size_t j = 0; j < r.lps[i].top_logprobs.size(); ++j) {
      if (j) tops.push_back(',');
      shown = frontend_->decode_ids({r.lps[i].top_logprobs[j].first});
      sanitize_utf8(&shown);
      append_json_string(&tops, shown);
      tops.push_back(':');
      append_json_float(&tops, r.lps[i].top_logprobs[j].second);
    }
    tops.push_back('}');
    append_json_int(&offsets, static_cast<int64_t>(offset));
    offset += tok.size();
  }
  return "{\"tokens\":" + tokens + "],\"token_logprobs\":" + lps +
         "],\"top_logprobs\":" + tops + "],\"text_offset\":" + offsets + "]}";
}

std::string GenerationService::take_legacy_logprobs(StreamRecord& r) const {
  if (r.logprobs < 0) return {};
  auto out = legacy_logprobs(r, 0, r.lps.size(), true);
  if (out == "{\"tokens\":[],\"token_logprobs\":[],\"top_logprobs\":[],\"text_offset\":[]}")
    return {};
  for (size_t i = 0; i < r.lps.size(); ++i)
    if (r.content_lps[i]) r.lps_reported[i] = true;
  return out;
}

void GenerationService::observe_token_pass(StreamRecord& r, std::chrono::steady_clock::time_point now) {
  if (!r.first_token_seen || r.ids.size() <= r.last_pass_tokens) return;
  const double gap_s = std::chrono::duration<double>(now - r.last_pass_at).count();
  stats_.itl_s.observe(gap_s);
  if (sched_.admission_policy().decode_gap_target_ms > 0 &&
      gap_s * 1000 > sched_.admission_policy().decode_gap_target_ms)
    ++stats_.decode_gap_target_misses;
  r.last_pass_at = now;
  r.last_pass_tokens = r.ids.size();
}

void GenerationService::on_retire(const std::string& id,
                                 const Scheduler::Result& result) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : records_) {
      if (r->sched_id != id) continue;
      if (r->chat && r->parser && !r->done) {
        // An open block at the end flushes as content.
        std::vector<ParserEvent> events;
        r->parser->finish(&events);
        for (ParserEvent& ev : events) absorb(*r, std::move(ev));
      }
      if (!r->done) {
        // The stop scanner's held tail is real text when nothing matched.
        if (r->chat) {
          push_content(*r, r->stop.finish());
        } else {
          const std::string rest = r->stop.finish();
          r->delta += rest;
          r->out_text += rest;
          mark_content_logprobs(*r);
        }
      }
      r->done = true;
      r->reason = result.reason;
      {
        const auto now = std::chrono::steady_clock::now();
        observe_token_pass(*r, now);
        stats_.e2e_s.observe(std::chrono::duration<double>(now - r->arrived).count());
        stats_.prompt_tokens.observe(r->prompt_tokens);
        stats_.generation_tokens.observe(result.steps_done);
        if (r->first_token_seen) {
          const double decode = std::chrono::duration<double>(now - r->first_token_at).count();
          stats_.decode_s.observe(decode);
          if (result.steps_done > 1) stats_.tpot_s.observe(decode / (result.steps_done - 1));
        }
        const int reason = static_cast<int>(result.reason);
        if (reason >= 0 && reason < Stats::kReasons) ++stats_.finished[reason];
      }
      // A stopped request's tokens past the match were generated but never
      // shown: the usage counts up to the token that completed the match.
      r->completion_tokens = r->stopped ? r->stop_tokens : result.steps_done;
      if (r->group) {
        r->group->completion_tokens += r->completion_tokens;
        r->group->reasoning_tokens += r->reasoning_tokens;
        if (r->choice == 0)
          r->group->cached_tokens =
              r->prefix_hit ? static_cast<int>(r->prefix_position) : 0;
      }
      if (result.reason == Scheduler::Result::Reason::kPoolExhausted && !r->group->counted_pool) {
        r->group->counted_pool = true;
        ++stats_.requests_shed_pool;
      }
      break;
    }
  }
  wakeup_();  // retirement also makes non-streaming responses ready
  if (result.reason == Scheduler::Result::Reason::kPoolExhausted)
    DGPP_LOG_WARN("serve: request '{}' cut short at KV pool exhaustion after {} "
                  "tokens (finish_reason length; grow-on-demand shed)",
                  id, result.steps_done);
  if (audit_) audit_->on_retire(id, result);
}

// ---------------------------------------------------------------------------
// idle(): the record pump (HTTP thread)
// ---------------------------------------------------------------------------

void GenerationService::enqueue_file_work(const HttpRequest& req, HttpResponseWriter& writer, bool chat,
    uint64_t tag, std::chrono::steady_clock::time_point arrived) {
  if (file_work_.size() >= static_cast<size_t>(cfg_.file_inputs.workers)) {
    respond_error(writer, 503, "file preprocessing is busy; retry later", "server_error", "file", "file_processing_busy");
    return;
  }
  if (!tag) tag = next_tag_.fetch_add(1, std::memory_order_relaxed);
  if (arrived == std::chrono::steady_clock::time_point{}) arrived = std::chrono::steady_clock::now();
  writer.set_stream_tag(tag);
  std::promise<FileResponse> result;
  auto future = result.get_future();
  auto worker = std::async(std::launch::async, [this, req, chat, result = std::move(result),
                                                wakeup = work_wakeup_]() mutable {
    try {
      result.set_value(chat ? FileResponse{200, "application/json", file_inputs_.prepare(req).body}
                            : file_inputs_.route(req));
    } catch (...) {
      result.set_exception(std::current_exception());
    }
    // std::async's own future becomes ready only after this function
    // returns. Publish through a separate promise before notifying HTTP.
    wakeup();
  });
  file_work_.push_back({tag, &writer, chat, arrived, std::move(future), std::move(worker)});
  pending_file_count_.fetch_add(1);
}

void GenerationService::pump_file_work() {
  for (size_t i = 0; i < file_work_.size();) {
    auto& pending = file_work_[i];
    if (pending.result.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) { ++i; continue; }
    auto job = std::move(pending);
    file_work_.erase(file_work_.begin() + static_cast<std::ptrdiff_t>(i));
    if (!job.writer) { pending_file_count_.fetch_sub(1); continue; }
    try {
      auto result = job.result.get();
      if (job.chat) {
        HttpRequest request;
        request.method = "POST"; request.path = "/v1/chat/completions"; request.body = std::move(result.body);
        enqueue_preparation(request, *job.writer, job.tag, job.arrived, true);
      } else job.writer->respond(result.status, result.content_type, std::move(result.body));
    } catch (const FileInputError& e) {
      respond_error(*job.writer, e.status, e.what(), e.status >= 500 ? "server_error" : "invalid_request_error", e.param, e.code);
    } catch (const std::exception&) {
      respond_error(*job.writer, 500, "file processing failed", "server_error", "file", "file_processing_failed");
    }
    pending_file_count_.fetch_sub(1);
  }
}

void GenerationService::idle() { pump_file_work(); pump_preparations(); pump_records(); }

void GenerationService::write_stream_event(StreamRecord& r, std::string event, bool usage) {
  // Delay the preamble until an actual completion chunk is ready. Empty
  // completions still need it before their terminal chunk, and UTF-8 tails
  // can produce the first output only when the stream is finishing.
  if (!usage && !r.first_chunk_sent) {
    r.first_chunk_sent = true;
    write_stream_event(r, r.chat ? chat_chunk_first(r.id, r.created_unix, r.model, r.choice)
                                 : text_chunk_first(r.id, r.created_unix, r.model));
  }
  event.pop_back();  // every caller supplies a complete completion JSON object
  if (r.include_usage && !usage) event.append(",\"usage\":null");
  if (r.report_service_tier) event.append(",\"service_tier\":\"default\"");
  if (r.chat && r.include_obfuscation && !usage) {
    // Pad to 128-byte buckets, with at least 16 random padding characters.
    // This is transport padding only; it never enters the model's transcript.
    event.append(",\"obfuscation\":\"");
    const size_t padding = 16 + (128 - (event.size() + 16 + 2) % 128) % 128;
    constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    for (size_t i = 0; i < padding; ++i) event.push_back(alphabet[obfuscation_rng_() % 62]);
    event.push_back('"');
  }
  event.push_back('}');
  if (!r.chat && usage) {
    const auto at = event.find("chat.completion.chunk");
    if (at != std::string::npos) event.replace(at, 21, "text_completion");
  }
  r.writer->write_event(event);
}

void GenerationService::flush_chat_stream(StreamRecord& r) {
  // Take the unflushed events (and, when a chunk will carry them, the
  // logprobs entries since the last flush) under the lock; format and
  // write outside it.
  std::vector<ParserEvent> events;
  std::string lp_json;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    events.swap(r.pending);
    lp_json = take_content_logprobs(r);
  }
  if (r.responses) {
    for (const auto& ev : events) r.responses->consume(*r.writer, ev);
    return;
  }
  for (const ParserEvent& ev : events) {
    std::string delta;
    switch (ev.kind) {
      case ParserEvent::Kind::kReasoning: {
        std::string text = ev.text;
        carry_utf8(&text, &r.carry_reasoning);
        if (text.empty()) continue;  // wholly held back: an incomplete character
        delta = delta_text("reasoning_content", text);
        break;
      }
      case ParserEvent::Kind::kContent: {
        std::string text = ev.text;
        carry_utf8(&text, &r.carry_content);
        if (text.empty()) continue;
        delta = delta_text("content", text);
        break;
      }
      case ParserEvent::Kind::kToolCall: {
        const int index = r.calls_announced++;
        const std::string call_id = tool_call_id(r.call_seed, index);
        write_stream_event(r, chat_chunk_delta(
            r.id, r.created_unix, r.model,
            delta_tool_call_start(index, call_id, ev.call.name, ev.call.custom), "",
            r.choice));
        std::string args = ev.call.arguments;
        sanitize_utf8(&args);  // a whole call's arguments: complete by construction
        delta = delta_tool_call_arguments(index, args, ev.call.custom);
        break;
      }
      case ParserEvent::Kind::kReasoningClosed:
        continue;
    }
    write_stream_event(r, chat_chunk_delta(r.id, r.created_unix, r.model,
                                           delta, "", r.choice));
  }
  // Logprobs follow the batch's visible deltas. An empty delta is valid;
  // provenance may arrive after a buffered parser block or stop tail.
  if (!lp_json.empty()) {
    write_stream_event(r, chat_chunk_delta(r.id, r.created_unix, r.model,
                                           "{}", lp_json, r.choice));
  }
}

// The stream's end: whatever a field still holds is an incomplete
// character — U+FFFD, in one last delta per field.
void GenerationService::flush_stream_carries(StreamRecord& r) {
  if (r.chat) {
    for (auto [carry, field] : {std::pair{&r.carry_reasoning, "reasoning_content"},
                                std::pair{&r.carry_content, "content"}}) {
      const std::string rest = finish_utf8(carry);
      if (rest.empty()) continue;
      write_stream_event(r, chat_chunk_delta(r.id, r.created_unix, r.model,
                                             delta_text(field, rest), "",
                                             r.choice));
    }
    return;
  }
  const std::string rest = finish_utf8(&r.carry_text);
  if (!rest.empty())
    write_stream_event(r, text_chunk_delta(r.id, r.created_unix, r.model, rest, ""));
}

void GenerationService::flush_legacy_stream(StreamRecord& r) {
  std::string delta;
  std::string lp_json;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    delta.swap(r.delta);
    if (wakeup_) {
      lp_json = take_legacy_logprobs(r);
    } else if (!delta.empty() && r.logprobs >= 0 && r.lps.size() > r.lps_flushed) {
      lp_json = legacy_logprobs(r, r.lps_flushed, r.lps.size());
      r.lps_flushed = r.lps.size();
    }
  }
  carry_utf8(&delta, &r.carry_text);
  // A wake can drain text between on_token and on_token_logprobs. Send
  // late metadata without waiting for another text token or retirement.
  if (!delta.empty() || (wakeup_ && !lp_json.empty()))
    write_stream_event(r,
        text_chunk_delta(r.id, r.created_unix, r.model, delta, lp_json));
}

void GenerationService::pump_records() {
  // Snapshot the drainable records under the lock; writers/formatting
  // happen outside it.
  std::vector<std::shared_ptr<StreamRecord>> live;
  std::vector<std::shared_ptr<StreamRecord>> finished;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& r : records_) {
      if (r->done || r->reject_overloaded)
        finished.push_back(r);
      else
        live.push_back(r);
    }
  }

  for (auto& r : live) {
    if (r->writer == nullptr || r->writer_dead) continue;
    if (!r->stream) continue;  // one-shots answer once, at finish
    if (r->chat)
      flush_chat_stream(*r);
    else
      flush_legacy_stream(*r);
  }

  // Append once all choices have retired. Prompt accounting follows
  // choice 0, as usage does; decode throughput spans the group's tokens.
  auto append_group_timings = [this](const StreamRecord& r, std::string* out) {
    double prompt_ms = 0, predicted_ms = 0;
    int prefill_tokens = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const ChoiceGroup& g = *r.group;
      prompt_ms = g.prompt_ms;
      prefill_tokens = g.prefill_tokens;
      if (prefill_tokens > 0) {
        // Match llama.cpp's one-microsecond minimum for a generated token.
        predicted_ms = std::max(0.001, std::chrono::duration<double, std::milli>(
                                          g.last_token - g.first_token).count());
      }
    }
    out->pop_back();
    append_timings(out, r.prompt_tokens, r.group->cached_tokens,
                   r.group->completion_tokens, prefill_tokens, prompt_ms, predicted_ms);
    out->push_back('}');
  };

  for (auto& r : finished) {
    if (r->writer != nullptr && !r->writer_dead) {
      ChoiceGroup& g = *r->group;
      if (r->reject_overloaded || r->shutting_down || r->engine_failed || !r->generation_error.empty()) {
        // A shed request, or one the stop interrupted (M6 6c): the
        // one-shot gets the 503 object; a stream that already began gets
        // the error event + [DONE] (the only shape an SSE client can
        // see) — after the tokens it did produce, which were real. An
        // engine failure (the v1 failure semantics) takes the same two
        // shapes under the engine_failure code: the tokens a stream got
        // were committed on every rank before the failure. A request's n
        // choices share one answer: the first choice through here writes
        // it (every choice's committed tokens first), the others find it
        // ended.
        const bool failed = r->engine_failed;
        const bool shutdown = r->shutting_down || failed;
        std::string failure;
        if (failed) {
          std::lock_guard<std::mutex> lock(mutex_);
          failure = failure_;
        }
        const std::string msg = !r->generation_error.empty() ? r->generation_error :
            failed ? (r->reject_overloaded
                          ? "the engine failed (" + failure +
                                "); the service is restarting — retry"
                          : "the engine failed (" + failure +
                                ") — this response is incomplete; the "
                                "service is restarting, retry")
            : !shutdown ? "the server is overloaded — the admission queue is "
                          "full; retry after backing off"
            : r->reject_overloaded
                ? "the server is shutting down; retry on another instance"
                : "the server is shutting down — this response is "
                  "incomplete; retry on another instance";
        const char* code = !r->generation_error.empty() ? "invalid_tool_output" : failed ? "engine_failure"
                           : shutdown ? "server_shutdown"
                                      : "overloaded";
        if (g.ended) {
          // A sibling choice already answered for the request.
        } else if (r->responses && r->writer->stream_open()) {
          flush_chat_stream(*r);
          r->responses->fail(*r->writer, code, msg);
          g.ended = true;
        } else if (r->stream && r->writer->stream_open()) {
          if (shutdown && !r->reject_overloaded) {
            for (auto& sib : finished) {
              if (sib->group != r->group || sib->writer == nullptr ||
                  sib->writer_dead)
                continue;
              if (sib->chat)
                flush_chat_stream(*sib);
              else
                flush_legacy_stream(*sib);
              flush_stream_carries(*sib);
            }
          }
          // Headers were already sent in handle(); an SSE client can
          // only see an error event + [DONE] (OpenAI's stream-error
          // shape), whether or not a role chunk preceded it.
          std::string ev = "{\"error\":{\"message\":";
          append_json_string(&ev, msg);
          ev.append(",\"type\":\"server_error\",\"param\":null,\"code\":\"");
          ev.append(code);
          ev.append("\"}}");
          r->writer->write_event(ev);
          r->writer->write_event("[DONE]");
          r->writer->end_stream();
          r->first_chunk_sent = true;
          g.ended = true;
        } else {
          respond_error(*r->writer, 503, msg, "server_error", "", code);
          g.ended = true;
        }
      } else if (r->responses) {
        flush_chat_stream(*r);
        if (r->reason == Scheduler::Result::Reason::kPoolExhausted) {
          r->responses->fail(*r->writer, "overloaded", "KV pool exhausted during generation");
        } else {
          const bool incomplete = r->reason != Scheduler::Result::Reason::kEos &&
                                  r->reason != Scheduler::Result::Reason::kStop;
          const int written = std::max(0, r->cache_write_end - g.cached_tokens);
          r->responses->finish(*r->writer, incomplete, r->prompt_tokens, g.cached_tokens, written,
                               g.completion_tokens, g.reasoning_tokens, r->content,
                               !r->calls.empty());
        }
        g.ended = true;
      } else if (r->stream) {
        // Flush any straggler events, then this choice's terminal chunk.
        // The final chunk carries any remaining visible-token logprobs.
        // EOS and hidden reasoning/tool tokens are not content logprobs.
        // The stream ends — the usage chunk, [DONE] — once every choice
        // of the request is done.
        if (r->chat)
          flush_chat_stream(*r);
        else
          flush_legacy_stream(*r);
        flush_stream_carries(*r);
        std::string lp_json;
        if (r->logprobs >= 0) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (r->lps.size() > r->lps_flushed) {
            lp_json = r->chat   ? take_content_logprobs(*r)
                      : wakeup_ ? take_legacy_logprobs(*r)
                                : legacy_logprobs(*r, r->lps_flushed, r->lps.size());
            r->lps_flushed = r->lps.size();
          }
        }
        const char* finish = finish_reason(r->reason, !r->calls.empty());
        std::string terminal =
            r->chat ? chat_chunk_final(r->id, r->created_unix, r->model,
                                       finish, lp_json, r->choice)
                    : text_chunk_final(r->id, r->created_unix, r->model,
                                       finish, lp_json);
        const bool last_choice = g.finished + 1 == g.n && !g.ended;
        if (last_choice && !r->include_usage) append_group_timings(*r, &terminal);
        write_stream_event(*r, std::move(terminal));
        if (++g.finished == g.n && !g.ended) {
          if (r->include_usage) {
            std::string usage = chat_chunk_usage(
                r->id, r->created_unix, r->model, r->prompt_tokens,
                g.completion_tokens, g.cached_tokens, g.reasoning_tokens);
            append_group_timings(*r, &usage);
            write_stream_event(*r, std::move(usage), true);
          }
          r->writer->write_event("[DONE]");
          r->writer->end_stream();
          g.ended = true;
        }
      } else {
        // The one-shot completion object: this choice's JSON now, the
        // answer once every choice of the request is in. Its texts are
        // complete by construction except for a last character a cap cut
        // in half: that one becomes U+FFFD (JSON text must be UTF-8).
        sanitize_utf8(&r->content);
        sanitize_utf8(&r->reasoning);
        sanitize_utf8(&r->out_text);
        for (ToolCall& call : r->calls) sanitize_utf8(&call.arguments);
        std::string lp_json;
        if (r->logprobs >= 0) {
          std::lock_guard<std::mutex> lock(mutex_);
          lp_json = r->chat ? logprobs_content(*r, 0, r->lps.size())
                            : legacy_logprobs(*r);
        }
        const char* finish = finish_reason(r->reason, !r->calls.empty());
        if (r->chat) {
          // {"role","content"(null when only calls),"reasoning_content"?,
          //  "tool_calls"?}
          std::string msg = "{\"role\":\"assistant\",\"content\":";
          if (r->content.empty() && !r->calls.empty())
            msg.append("null");
          else
            append_json_string(&msg, r->content);
          if (!r->reasoning.empty()) {
            msg.append(",\"reasoning_content\":");
            append_json_string(&msg, r->reasoning);
          }
          if (!r->calls.empty()) {
            msg.append(",\"tool_calls\":[");
            for (size_t i = 0; i < r->calls.size(); ++i) {
              if (i) msg.push_back(',');
              msg.append("{\"id\":");
              append_json_string(
                  &msg, tool_call_id(r->call_seed, static_cast<int>(i)));
              msg.append(r->calls[i].custom ? ",\"type\":\"custom\",\"custom\":{\"name\":" :
                                             ",\"type\":\"function\",\"function\":{\"name\":");
              append_json_string(&msg, r->calls[i].name);
              msg.append(r->calls[i].custom ? ",\"input\":" : ",\"arguments\":");
              append_json_string(&msg, r->calls[i].arguments);
              msg.append("}}");
            }
            msg.push_back(']');
          }
          msg.append(",\"refusal\":null}");
          g.choices[static_cast<size_t>(r->choice)] =
              chat_choice_json(r->choice, msg, finish, lp_json);
        } else {
          g.choices[static_cast<size_t>(r->choice)] =
              text_choice_json(r->choice, r->out_text, finish, lp_json);
        }
        if (++g.finished == g.n && !g.ended) {
          std::string joined;
          for (size_t i = 0; i < g.choices.size(); ++i) {
            if (i) joined.push_back(',');
            joined += g.choices[i];
          }
          std::string response = r->chat ? chat_completion_body(r->id, r->created_unix, r->model,
                                             joined, r->prompt_tokens,
                                             g.completion_tokens,
                                             g.cached_tokens,
                                             g.reasoning_tokens)
                      : text_completion_body(r->id, r->created_unix, r->model,
                                             joined, r->prompt_tokens,
                                             g.completion_tokens,
                                             g.cached_tokens);
          append_group_timings(*r, &response);
          response.pop_back();
          if (r->report_service_tier) response.append(",\"service_tier\":\"default\"");
          if (!r->metadata.empty()) response.append(",\"metadata\":" + r->metadata);
          response.push_back('}');
          r->writer->respond(200, "application/json", std::move(response));
          g.ended = true;
        }
      }
    }
    // Records leave the list only here — done and (writer drained or
    // dead). A cancelled-but-still-generating record keeps its entry
    // until on_retire lands.
  }

  // Drain all choices and terminal events first. The writer owns one silence
  // clock per connection; sibling choices cannot cause duplicate pings. This
  // runs on the HTTP thread even while an engine pass is blocked in prefill.
  for (auto& r : live) {
    if (!r->stream || !r->writer || r->writer_dead || r->group->ended) continue;
    if (r->responses) {
      if (r->writer->stream_idle(r->group->sse_ping_interval)) r->responses->progress(*r->writer);
    } else r->writer->ping_if_idle(r->group->sse_ping_interval);
  }

  std::lock_guard<std::mutex> lock(mutex_);
  for (auto& r : finished) {
    auto it = std::find(records_.begin(), records_.end(), r);
    if (it != records_.end()) records_.erase(it);
  }
}

// ---------------------------------------------------------------------------
// engine_pass() — the app's engine loop body
// ---------------------------------------------------------------------------

bool GenerationService::engine_pass(const PreTickHook& pre_tick) {
  std::vector<PendingAdmission> admissions;
  std::vector<PendingCancel> cancels;
  std::vector<std::string> stops;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    admissions.swap(pending_admissions_);
    cancels.swap(pending_cancels_);
    stops.swap(pending_stops_);
  }
  // The arrival gather: requests sent together reach the engine a few
  // milliseconds apart (their HTTP parse and tokenization), and the first
  // would otherwise start its read-in alone, one tick ahead of the rest.
  // An idle engine waits once for the burst — rank 0's timing only: the
  // peers replay the journal's order.
  if (cfg_.admission_gather_ms > 0 && !admissions.empty()) {
    const auto meters = sched_.meters();
    if (meters.active == 0 && meters.queued == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.admission_gather_ms));
      std::lock_guard<std::mutex> lock(mutex_);
      admissions.insert(admissions.end(), std::make_move_iterator(pending_admissions_.begin()),
                        std::make_move_iterator(pending_admissions_.end()));
      pending_admissions_.clear();
      cancels.insert(cancels.end(), std::make_move_iterator(pending_cancels_.begin()),
                     std::make_move_iterator(pending_cancels_.end()));
      pending_cancels_.clear();
      stops.insert(stops.end(), std::make_move_iterator(pending_stops_.begin()),
                   std::make_move_iterator(pending_stops_.end()));
      pending_stops_.clear();
    }
  }
  PassEvents events;
  bool rejected = false;
  for (auto& a : admissions) {
    bool admitted = false;
    bool journaled = false;
    try {
      if (pre_tick) {
        // The journal serializes the EXACT request the scheduler takes
        // (a copy — std::move would leave a husk for the record pump).
        events.submits.push_back(a.request);
        journaled = true;
        admitted = sched_.try_submit(events.submits.back());
      } else {
        admitted = sched_.try_submit(std::move(a.request));
      }
    } catch (const std::exception& e) {
      // Unreachable by construction (the route validated everything
      // the scheduler re-checks) — but a bug here must not wedge the
      // waiting client.
      DGPP_LOG_ERROR("serve: admission rejected: {}", e.what());
    }
    if (!admitted) {
      rejected = true;
      // A shed (queue full) or a rejected request died HERE, on rank
      // 0 — peers must never learn it existed, or their identical
      // queues would diverge from rank 0's.
      if (journaled) events.submits.pop_back();
      std::lock_guard<std::mutex> lock(mutex_);
      a.record->reject_overloaded = true;
      if (!a.record->group->counted_shed) {
        a.record->group->counted_shed = true;
        ++stats_.requests_shed;
      }
    }
  }
  if (rejected) wakeup_();  // before a potentially long prefill in tick()
  for (const auto& c : cancels) {
    // Only cancels that HIT ride the journal (rank 0's scheduler state
    // changed). A late cancel is a no-op everywhere — peers' state is
    // identical, so replaying it would no-op there too; silence is
    // cheaper than noise.
    if (sched_.cancel(c.scheduler_id) && pre_tick)
      events.cancels.push_back(c.scheduler_id);
  }
  // The stop-string retires: like cancels — only the ones
  // that hit ride the journal, every rank retires the request at this
  // quantum with Reason::kStop.
  for (const std::string& id : stops) {
    if (sched_.stop(id) && pre_tick) events.stops.push_back(id);
  }

  // The fixed journal position: this record and the tick below are one
  // atomic unit — rank 0 never ticks without broadcasting, a peer
  // never ticks without a record (see fabric_serve.hpp). The prefix
  // cache's digest after the previous tick rides along (M7) — taken
  // BEFORE this record's cold tier commits fold into it, since a peer
  // compares its own before applying the record.
  if (sched_.prefix_slots() > 0) {
    events.has_prefix_digest = true;
    events.prefix_digest = sched_.prefix_digest();
  }
  // The op stream's fold after the previous tick (M9): the peers compare
  // theirs before applying this record.
  if (audit_ != nullptr && audit_->has_digest()) {
    events.has_op_digest = true;
    events.op_digest = audit_->digest();
  }
  // The NVMe cold tier's commits (issue #26): the world's verdicts on the
  // ops every rank reported, applied before the tick — the record carries
  // them so the peers apply the same list at the same quantum. A world of
  // one commits its own completions.
  if (sched_.disk_enabled()) {
    if (disk_source_) {
      events.disk_commits = disk_source_();
    } else {
      for (const auto& c : sched_.poll_disk_completions())
        events.disk_commits.push_back({c.op, c.ok});
    }
    sched_.apply_disk_commits(events.disk_commits);
  }
  events.prefill_budget = sched_.next_prefill_budget();
  if (pre_tick) pre_tick(events);

  const bool more = sched_.tick(events.prefill_budget);  // may throw on scheduler contract
                                       // violations — the app treats
                                       // that as fatal (operator class)
  // This rank's cold tier completions since the last pass, to the
  // collector (rank 0 of a fabric); a world of one polls at the next pass.
  if (sched_.disk_enabled() && disk_sink_) disk_sink_(sched_.poll_disk_completions());

  {
    std::lock_guard<std::mutex> lock(mutex_);
    meters_ = sched_.meters();
    prefix_stats_ = engine_->prefix_engine_stats();
    disk_stats_ = engine_->disk_engine_stats();
    meters_published_ = std::chrono::steady_clock::now();
    // The pass's decode steps, each at the pass's mean step time.
    const int64_t steps = meters_.decode_steps - observed_decode_steps_;
    if (steps > 0) {
      const double each_s = (meters_.step_ms - observed_step_ms_) / 1000.0 / static_cast<double>(steps);
      for (int64_t i = 0; i < steps; ++i) stats_.step_s.observe(each_s);
    }
    observed_decode_steps_ = meters_.decode_steps;
    observed_step_ms_ = meters_.step_ms;
    // One inter-token gap per request per pass that delivered its tokens.
    for (auto& r : records_) observe_token_pass(*r, meters_published_);
    return more || !pending_admissions_.empty();
  }
}

int GenerationService::begin_shutdown() {
  file_inputs_.stop();
  std::unique_lock<std::mutex> lock(mutex_);
  shutdown_ = true;
  for (auto& a : pending_admissions_) {
    a.record->reject_overloaded = true;
    a.record->shutting_down = true;
    if (!a.record->group->counted_shed) {
      a.record->group->counted_shed = true;
      ++stats_.requests_shed;
    }
  }
  pending_admissions_.clear();
  int interrupted = 0;
  for (auto& r : records_) {
    if (r->done || r->reject_overloaded || r->shutting_down) continue;
    // Live (queued or generating): the next pass's cancel sweep retires
    // it on every rank before any engine op — exact, since the sweep
    // precedes the step — and on_retire marks it done; the pump then
    // answers it with the shutdown error, not a finish.
    r->shutting_down = true;
    if (!r->group->counted_cancelled) {
      r->group->counted_cancelled = true;
      ++stats_.requests_cancelled;
    }
    pending_cancels_.push_back(PendingCancel{r->sched_id});
    ++interrupted;
  }
  lock.unlock();
  stop_preparation();
  work_wakeup_();
  wakeup_();
  return interrupted;
}

bool GenerationService::drained() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (pending_file_count_.load() != 0) return false;
  if (preparation_count_.load() != 0) return false;
  if (!pending_admissions_.empty() || !pending_cancels_.empty()) return false;
  for (const auto& r : records_)
    if (r->writer != nullptr && !r->writer_dead) return false;  // an answer owed
  return true;
}

int GenerationService::fail_engine(const std::string& what) {
  file_inputs_.stop();
  engine_->prefill_monitor()->clear();
  std::unique_lock<std::mutex> lock(mutex_);
  if (!failed_) {
    failed_ = true;
    failure_ = what;
  }
  shutdown_ = true;  // the door closes with the engine
  for (auto& a : pending_admissions_) {
    a.record->reject_overloaded = true;
    a.record->engine_failed = true;
    if (!a.record->group->counted_shed) {
      a.record->group->counted_shed = true;
      ++stats_.requests_shed;
    }
  }
  pending_admissions_.clear();
  pending_cancels_.clear();  // no pass will ever apply them
  int interrupted = 0;
  for (auto& r : records_) {
    if (r->done || r->reject_overloaded || r->shutting_down || r->engine_failed)
      continue;
    // Live (queued or generating): no retire will come — the pump finishes
    // it now, after whatever it produced (an open parser block flushes as
    // content, as at a retire).
    if (r->chat && r->parser) {
      std::vector<ParserEvent> events;
      r->parser->finish(&events);
      for (ParserEvent& ev : events) absorb(*r, std::move(ev));
    }
    r->engine_failed = true;
    r->done = true;
    if (!r->group->counted_failed) {
      r->group->counted_failed = true;
      ++stats_.requests_failed;
    }
    ++interrupted;
  }
  lock.unlock();
  stop_preparation();
  work_wakeup_();
  wakeup_();
  return interrupted;
}

bool GenerationService::failed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return failed_;
}

GenerationService::Stats GenerationService::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

}  // namespace dgpp::serve
