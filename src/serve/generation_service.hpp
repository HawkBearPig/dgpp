#pragma once
#include <future>
#include <optional>
#include "serve/file_inputs.hpp"

#include "kernels/rope_scaling.hpp"  // ServiceConfig's rope surface (what /v1/models reports)
// OpenAI-compatible text-generation service over the scheduler.
// Supported fields are validated before admission. Known unsupported API
// features return 400 naming the parameter; unknown top-level client
// extensions are ignored for compatibility. Sampling defaults
// come from the model configuration, and constrained output requires
// an engine that supports token masks.
//

//   POST /v1/responses          stateless text and tool history, named SSE events.
//   POST /v1/chat/completions   messages[] (developer/system/user/assistant/tool;
//                               string or content-part content, assistant
//                               tool_calls and reasoning_content, tool
//                               tool_call_id), max_tokens or
//                               max_completion_tokens, stream,
//                               stream_options.include_usage/include_obfuscation; sampling:
//                               temperature, top_p, presence_penalty,
//                               frequency_penalty, seed (the OpenAI
//                               fields) plus top_k, min_p and
//                               repetition_penalty (HF extensions) and
//                               loop_guidance_strength (a looped model
//                               under engine.loop_guidance; 0 is the
//                               model's own logits) —
//                               every omitted field takes the model's
//                               generation_config.json default (M6 6b,
//                               DESIGN §10); temperature 0 is the exact
//                               greedy path. An engine that cannot
//                               sample yet serves greedy defaults and
//                               refuses temperature > 0 with
//                               sampling_unsupported. logprobs (bool) and
//                               top_logprobs (0..20) report visible content
//                               tokens' log-probabilities and
//                               alternatives (the OpenAI content shape),
//                               exact from the same sampler; temperature
//                               0 reports under the raw distribution.
//                               Tools (M6 6f, DESIGN §11): tools,
//                               tool_choice (auto / none / required /
//                               {function: name}), parallel_tool_calls,
//                               reasoning_effort and
//                               chat_template_kwargs render through the
//                               checkpoint's template; the response
//                               carries reasoning_content, content and
//                               tool_calls parsed from the token ids,
//                               finish_reason "tool_calls" when a call
//                               parsed. tool_choice required / named /
//                               none and parallel_tool_calls false are
//                               guarantees through constrained decoding
//                               (M6 6g, DESIGN §10): the request carries
//                               the tool-call grammar and every rank's
//                               pick obeys its mask — the model reasons
//                               first, then can only write a valid call
//                               to an allowed function (or none, or one).
//                               An engine without masks refuses those
//                               fields (constrained_decoding_unsupported).
//   POST /v1/completions        the legacy prompt API (string prompt).
//   GET  /v1/models, /v1/models/{id}   the model object with the sampling
//                               defaults and, additively, the rope ramp in
//                               force and the effective request context
//                               limit (the lesser of the positional ceiling
//                               and the K/V pool).
//   GET  /health               liveness (the fabric harnesses' probe).
//   GET  /metrics, /v1/metrics  JSON counters and live prefill progress (ours).
// See docs/openai-compatibility.md for the complete capability profile.
//
// Thread ownership (HTTP, preparation workers and engine):
//   * HTTP thread — HttpServer::serve() calls handle()/idle()/
//     on_disconnect(). Owns sockets, dispatches preparation, publishes
//     ready admissions, and formats SSE chunks from the rings.
//   * Preparation workers — one per configured engine slot. Parse and
//     validate owned requests, render, tokenize and prepare images.
//     Results return to HTTP in completion order; workers never write sockets.
//   * Engine thread — the app calls engine_pass() in a loop: it drains
//     the admission/cancel queue into the scheduler and runs one
//     scheduler quantum (sched.tick()). The scheduler observer (which
//     is this service) appends token/retire events to the request
//     records under the lock; the chat records' tool-call parser runs
//     there too (pure host work, rank 0 only — the fabric never sees it).
//   * The service mutex covers the event queue and the record list;
//     a separate mutex/condition variable protects preparation handoff.
//     sockets are only ever written by the HTTP thread (idle()).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "loaders/minijson.hpp"
#include "sched/scheduler.hpp"
#include "text/call_text.hpp"
#include "text/tool_parser.hpp"
#include "serve/http_server.hpp"
#include "serve/responses.hpp"
#include "serve/prometheus.hpp"
#include "serve/rank_metrics.hpp"

namespace dgpp::serve {

// The tokenizer + chat-template interface. The real binding (TextFrontend)
// wraps the Stage 3/3b exact tokenizer and template; tests bind a fake
// so the whole HTTP/SSE/lifecycle stack runs without a model cache.
class ModelFrontend {
 public:
  // Loaded frontends are shared: preparation calls can overlap each other
  // and decode calls on the engine/HTTP threads. Per-call state must be local
  // or synchronized; model assets remain immutable while serving.
  struct ReasoningSettings {
    std::optional<bool> enable_thinking;
    std::optional<std::string> effort;
  };
  virtual ~ModelFrontend() = default;
  // text -> token ids (the exact ByteLevel-BPE encode).
  virtual std::vector<int64_t> encode_text(std::string_view text) const = 0;
  // ids -> bytes with special tokens skipped. Must equal the concatenation
  // of decode_ids({id}) for each id: streaming decodes only the new token.
  // Individual results may split UTF-8; the HTTP layer buffers those bytes.
  virtual std::string decode_ids(const std::vector<int64_t>& ids) const = 0;
  // The template globals (minijson DOM object: "messages" — the OpenAI
  // messages array, normalized — plus optional "tools",
  // "reasoning_effort", "clear_thinking" and whatever else the request's
  // chat_template_kwargs carried) rendered through the checkpoint's chat
  // template with the generation prompt appended — the prompt the
  // scheduler will prefill.
  virtual std::string render_chat(const minijson::Value& globals) const = 0;
  struct ChatInput {
    std::vector<int64_t> tokens;
    std::vector<ImageInput> images;
  };
  virtual bool supports_images() const { return false; }
  virtual bool supports_video() const { return false; }
  virtual ChatInput prepare_chat(const minijson::Value& globals) const {
    return {encode_text(render_chat(globals)), {}};
  }

  // The template's marker tokens (DESIGN §11): the reasoning split and
  // the tool-call parser key on their ids. A frontend without them
  // (the default) serves plain chat: tool requests refuse, nothing is
  // split.
  virtual dgpp::text::ChatMarkers markers() const { return {}; }
  // Whether the checkpoint's template reads the global `name` (the knob
  // gate for chat_template_kwargs: enable_thinking is a knob of the
  // Qwen3.8-Flash-Next and GLM-4.7 templates, not of GLM-5.3-Flash's).
  virtual bool template_reads(std::string_view) const { return false; }
  // Resolve API effort into controls the model actually consumes. Models
  // with only a thinking switch map every positive effort to that switch;
  // a model whose template reads neither control (Flint, 2026-10-22: the
  // model opens its own <think> block) takes a positive effort as a
  // no-op — nothing to set — and refuses "none" as every always-on model.
  // A family's own word for no reasoning, when its template has one beside
  // the API's "none" (Qwen4-35B-A3B's "off"). A request may send it where it
  // sends an effort, and it reads as "none". Empty: the API's names alone.
  virtual std::string_view reasoning_off_name() const { return {}; }
  virtual ReasoningSettings reasoning_settings(std::string_view effort) const {
    ReasoningSettings out;
    if (effort == "none") {
      if (template_reads("enable_thinking")) out.enable_thinking = false;
      else if (markers().reasoning_available())
        throw std::invalid_argument("this model cannot disable reasoning");
    } else {
      if (template_reads("enable_thinking")) out.enable_thinking = true;
      if (template_reads("reasoning_effort")) out.effort = std::string(effort);
    }
    return out;
  }
  // The prefix cache's boundary tokens (M7): the ids whose positions in a
  // prompt are its structural boundaries — the template's role markers
  // (<|system|>, <|user|>, <|assistant|>, <|observation|>), so consecutive
  // turns of one conversation cut at the same positions. Empty: no
  // boundaries (the cache still cuts at chunk multiples).
  virtual std::vector<int64_t> boundary_token_ids() const { return {}; }
  // A template that writes no generation prompt (Inkling 2): the model
  // opens its turn with its own role marker, so a prompt carries no marker
  // at its end and a finished answer stops one token short of the next
  // speaker's marker. Such a frontend names the model's marker (one of its
  // boundary tokens). The service then cuts one token before every change
  // of speaker, and at the last token of a prompt the model will answer:
  // the positions a prompt's prefill and an answer's close snapshot stand
  // at, so the next turn and a repeated prompt attach there. -1: the
  // template writes the generation prompt and the markers are the cuts.
  virtual int64_t self_opened_turn_marker() const { return -1; }
  // Whether the template writes a tool call's `arguments` into the prompt
  // as they are when they arrive as a string (Ergo's does, between
  // {"name":NAME,"arguments": and }). The service hands such a frontend
  // the model's own text of a call it wrote earlier in place of the
  // client's spelling of the same value (ServiceConfig::model_call_text),
  // and a mapping otherwise.
  virtual bool writes_call_arguments_as_given() const { return false; }
};

struct ServiceConfig {
  FileInputConfig file_inputs;
  // What /v1/models reports and what requests must name in "model".
  std::string model_id;
  int default_max_tokens = 256;  // capped to remaining context when omitted
  int queue_limit = 64;          // admission bound; beyond → 503
  int admission_gather_ms = 3;   // an idle engine's wait for the rest of an arriving burst (0: none)
  // Retained input and prepared payloads; transient parser/frontend scratch
  // is additionally bounded by the request limits and the worker count.
  size_t preparation_max_bytes = 1024ull * 1024 * 1024;
  int sse_ping_interval = kDefaultSsePingInterval;  // seconds; -1 disables
  dgpp::sched::AdmissionPolicy admission;  // full-reserve unless told otherwise
  // The sampling defaults every omitted request field takes: the
  // checkpoint's generation_config.json with the process's overrides
  // applied (DESIGN §10's HF contract). temperature 0 is greedy. When the
  // bound engine cannot sample, the constructor collapses them to greedy
  // and logs it — the service never advertises a mode it cannot execute.
  sample::Params sampling_defaults = sample::greedy_params();
  // The seed for requests that omit one. Absent: rank 0 draws a fresh seed
  // per request (and the journal carries it). Set: every seedless request
  // uses it — the gates' reproducible runs.
  std::optional<uint64_t> fixed_seed;
  // Reasoning on the wire: false (default) routes the ids before </think>
  // to the message's reasoning_content (the vLLM/DeepSeek convention);
  // true folds them into content as "<think>…</think>" text for clients
  // that expect the raw transcript.
  bool reasoning_in_content = false;
  // JSON object of defaults for supported template kwargs. Requests override
  // the same keys; native history names are never translated into each other.
  std::string default_chat_template_kwargs = "{}";
  // A tool call in a request's history is written as the model wrote it
  // when the model wrote that call in an earlier reply and the client sends
  // the same arguments back in its own spelling (key order, spacing,
  // escapes): the prompt then repeats the cached reply token for token.
  // Only on a frontend that writes argument text as given.
  bool model_call_text = true;
  // The prefix cache's key (M7), reported by /v1/metrics: the tokenizer
  // revision, the template hash and the checkpoint the entries were taken
  // under (the cache is per process; the key names what it is bound to).
  std::string prefix_key;
  // The vocabulary bound for logit_bias ids: the model's
  // vocab_size; 0 refuses logit_bias (the bound is unknown).
  int64_t vocab_size = 0;
  // The request-context surface (review item 7, 2026-09-18): the rope ramp
  // this process serves with (engine.rope_scaling, absent = the
  // checkpoint's plain rope) and the two bounds on one request — the
  // family's positional ceiling (what its rope table can address) and the
  // K/V pool a request seats in. /v1/models reports the ramp, both bounds
  // and the effective limit, which is their MINIMUM: a YaRN ramp lifts what
  // a request may reach and enlarges nothing (docs/qwen38_flash_next_plan.md
  // §1.9.1). 0 = the family does not state it; the field stays off the
  // response (every field here is additive to the model object).
  std::optional<dgpp::RopeScaling> rope_scaling;
  int64_t position_ceiling = 0;
  int64_t kv_pool_tokens = 0;
  int64_t request_limit_tokens() const;
  // The build and world /metrics/prometheus reports on dgpp_build_info
  // (the app fills them; empty / 1 in the host rigs).
  std::string build_version;
  std::string build_git_sha;
  int world_size = 1;
};

// The stop-string scanner (OpenAI's `stop`, 2026-09-06). Fed the visible
// text as it is produced, it returns what may be shown now: everything up
// to the first match of a stop string (the match and what follows are
// never shown; `hit` stays set), or everything but a tail that could still
// begin a stop string across the next piece (held, and prepended to the
// next piece). `finish()` releases the hold at the end of a stream that
// never matched.
struct StopScanner {
  std::vector<std::string> stops;
  std::string hold;
  bool hit = false;
  bool active() const { return !stops.empty(); }
  std::string feed(std::string text);
  std::string finish();
};

class GenerationService : public HttpHandler,
                          public dgpp::sched::SchedulerObserver {
 public:
  GenerationService(const ServiceConfig& cfg,
                    dgpp::sched::SchedulerEngine* engine,
                    const ModelFrontend* frontend,
                    std::vector<int64_t> eos_token_ids);
  ~GenerationService() override;

  // ---- HttpHandler (HTTP thread) --------------------------------------
  void handle(const HttpRequest& req, HttpResponseWriter& w) override;
  void set_wakeup(HttpWakeup wakeup) override { wakeup_ = std::move(wakeup); }
  bool needs_work_wakeup() const override { return true; }
  void set_work_wakeup(HttpWakeup wakeup) override { work_wakeup_ = std::move(wakeup); }
  void idle() override;
  void on_disconnect(uint64_t tag) override;

  // ---- engine-loop side (the app's engine thread) ---------------------
  // One engine pass's scheduler-state changes — exactly what the fabric
  // journal broadcasts (service/fabric_serve.hpp). submits are the
  // requests try_submit ACCEPTED; cancels are the ids whose cancel()
  // hit. Sheds (503 at the door or at admission) die on rank 0 and
  // never ride the journal — peers only ever see state changes their
  // identical queues will replay.
  struct PassEvents {
    std::optional<int64_t> prefill_budget;  // leader-selected adaptive limit
    std::vector<dgpp::sched::SchedulerRequest> submits;
    std::vector<std::string> cancels;
    std::vector<std::string> stops;  // the stop-string retires
    // The NVMe cold tier's commits (issue #26): the ops every rank has
    // reported, with the world's verdict, applied to the scheduler BEFORE
    // this tick on every rank (rank 0 collects, the record carries them).
    std::vector<dgpp::sched::Scheduler::DiskCommit> disk_commits;
    // The prefix cache's decision digest after the previous tick (M7): the
    // record carries it so every peer compares before applying this one.
    bool has_prefix_digest = false;
    uint64_t prefix_digest = 0;
    // The audit observer's op-stream fold after the previous tick (M9's
    // continuous drift check): rides the record when an observer with a
    // fold is attached.
    bool has_op_digest = false;
    uint64_t op_digest = 0;
  };
  // Invoked (engine thread) with the pass's events AFTER the drain and
  // immediately BEFORE the tick — the one fixed position where the
  // fabric broadcasts the record. The tick and its record are atomic:
  // rank 0 never ticks without broadcasting, a peer never ticks
  // without a record, so tick counts are identical by construction.
  using PreTickHook = std::function<void(const PassEvents&)>;

  // Applies every queued admission/cancel, then runs one scheduler
  // quantum. Returns whether work remains pending (the app may idle-
  // sleep when false; the pending-admission queue is drained first, so
  // arrivals always make the next pass productive).
  bool engine_pass(const PreTickHook& pre_tick = nullptr);
  // The NVMe cold tier's hooks (issue #26), rank 0 of a fabric: `source`
  // returns the commits ready for this pass (the world's verdicts the
  // collector has assembled) and `sink` takes this rank's own completions
  // after the tick (for the collector). Without hooks — a world of one —
  // a pass commits its own completions directly.
  using DiskCommitSource = std::function<std::vector<dgpp::sched::Scheduler::DiskCommit>()>;
  using DiskCompletionSink =
      std::function<void(const std::vector<dgpp::sched::SchedulerEngine::DiskCompletion>&)>;
  void set_disk_hooks(DiskCommitSource source, DiskCompletionSink sink) {
    disk_source_ = std::move(source);
    disk_sink_ = std::move(sink);
  }

  // Optional audit tap on the engine event stream (tokens + retires,
  // engine thread). The fabric verification hashes the per-rank streams
  // against each other — the smoke's md5 procedure, serving edition. w1
  // leaves it unset.
  // Rank 0's own dgpp_rank_* families on /metrics/prometheus (the peers
  // serve theirs on their metrics listeners); `collectives` may be null.
  void set_rank_metrics(RankIdentity id, const std::atomic<uint64_t>* collectives) {
    rank_identity_ = std::move(id);
    rank_collectives_ = collectives;
    rank_metrics_ = true;
  }
  void set_audit_observer(dgpp::sched::SchedulerObserver* audit) {
    audit_ = audit;
  }

  // Stops accepting: every pending record is answered 503 and the
  // Drain-on-stop (M6 6c). begin_shutdown() — engine thread, at a pass
  // boundary — marks the service closed (new requests answer 503
  // server_shutdown), sheds the not-yet-admitted queue the same way, and
  // flags every live request for cancellation; the caller then runs one
  // more engine_pass(): the cancels ride the journal and the tick's cancel
  // sweep retires them on every rank at the same quantum, with no engine
  // op (so the bus never comes down under a collective). The interrupted
  // streams get the shutdown error event and [DONE], one-shots a 503 —
  // pumped by the HTTP thread, which the app keeps alive until drained()
  // says every answer is out. Returns the number of live requests
  // interrupted.
  int begin_shutdown();
  // Every record is answered (or its client is gone) and nothing is
  // pending: the HTTP server may stop without cutting a client off.
  bool drained() const;

  // The v1 failure semantics (DESIGN §9 item 6; built 2026-09-05): any
  // engine or fabric failure fails the service. fail_engine() — from ANY
  // thread: the engine thread after an engine op threw (a bus watchdog, a
  // journal write to a dead peer, a contract violation), or rank 0's peer
  // death watch while the engine thread is inside a collective the dead
  // rank will never complete — marks the service failed: every live
  // request is answered with the engine_failure error AFTER the tokens it
  // produced (each was committed on every rank before the failure, and no
  // rank commits anything after it — nothing uncommitted ever reaches a
  // client), queued and later requests get 503 engine_failure, /health
  // turns 503, and drained() says when the HTTP pump has answered everyone
  // so the process may exit nonzero. Idempotent. Returns the number of
  // live requests interrupted.
  int fail_engine(const std::string& what);
  bool failed() const;

  struct Stats {
    // HTTP requests, regardless of n; scheduler/TTFT counters count choices.
    uint64_t requests_total = 0;     // validated requests reaching admission
    uint64_t requests_shed = 0;      // 503s at the door or at admission
    uint64_t requests_cancelled = 0;  // client disconnects (and the stop)
    uint64_t requests_shed_pool = 0;  // grow-on-demand: cut short at exhaustion
    uint64_t requests_failed = 0;    // live requests an engine failure cut off
    uint64_t tokens_out = 0;
    uint64_t rejects_bad = 0;        // 400-class refusals
    enum Rejection { kInvalidRequest, kUnknownRoute, kModel, kContext, kRejectionReasons };
    uint64_t rejects_by_reason[kRejectionReasons] = {};
    void record_rejection(Rejection reason) {
      ++rejects_bad;
      ++rejects_by_reason[reason];
    }
    uint64_t tool_calls_out = 0;     // parsed tool calls
    // The prefix cache's time to first token (M7), door to first token, for
    // requests that attached to an entry and for those that did not.
    uint64_t ttft_hit_count = 0;
    double ttft_hit_ms = 0;
    uint64_t ttft_miss_count = 0;
    double ttft_miss_ms = 0;
    uint64_t first_token_target_misses = 0;
    uint64_t decode_gap_target_misses = 0;
    // The distributions behind /metrics/prometheus, in seconds or tokens:
    // door to first token (split by prefix-cache attach), door to slot
    // (queue), slot to first token (prefill), first token to retire
    // (decode), door to retire (end to end), the decode time per output
    // token after the first, the gap between engine passes that delivered
    // a request's tokens, the per-request prompt and generation sizes, and
    // the engine's mean step time per pass (weighted by the pass's steps).
    prom::Histogram ttft_hit_s{prom::latency_buckets()};
    prom::Histogram ttft_miss_s{prom::latency_buckets()};
    prom::Histogram queue_s{prom::latency_buckets()};
    prom::Histogram preparation_wait_s{prom::latency_buckets()};
    prom::Histogram preparation_work_s{prom::latency_buckets()};
    prom::Histogram prefill_s{prom::latency_buckets()};
    prom::Histogram decode_s{prom::latency_buckets()};
    prom::Histogram e2e_s{prom::latency_buckets()};
    prom::Histogram tpot_s{prom::step_buckets()};
    prom::Histogram itl_s{prom::step_buckets()};
    prom::Histogram step_s{prom::step_buckets()};
    prom::Histogram prompt_tokens{prom::token_buckets()};
    prom::Histogram generation_tokens{prom::token_buckets()};
    // Retired requests by scheduler reason (Scheduler::Result::Reason).
    static constexpr int kReasons = 6;
    uint64_t finished[kReasons] = {};
  };
  Stats stats() const;
  // The scheduler's meters as published after the last engine pass (the
  // throughput line reads them on the engine thread; /v1/metrics too).
  dgpp::sched::Scheduler::Meters meters() const;

  // The defaults actually served (after the engine-capability collapse)
  // and whether stochastic requests are executable at all.
  const sample::Params& sampling_defaults() const {
    return cfg_.sampling_defaults;
  }
  bool sampling_available() const { return sampling_available_; }
  // Whether requests may carry tools (the frontend has the markers), and
  // whether tool_choice / parallel_tool_calls can be enforced (the engine
  // masks the pick).
  bool tool_calls_available() const {
    return markers_.tool_calls_available();
  }
  // The same mask guarantees a JSON answer (response_format json_object and
  // json_schema).
  bool constraints_available() const {
    return tool_calls_available() && markers_.tool_format() != dgpp::text::ToolFormat::kGlimmer &&
           engine_->supports_constraints();
  }

 private:
  using ParserEvent = dgpp::text::ToolCallParser::Event;
  using ToolCall = dgpp::text::ToolCallParser::Call;

  // A request's n choices (2026-09-06): one record per choice, one writer,
  // one end sequence once every choice is done — the usage summed, the
  // one-shot's choices assembled by index.
  struct PreparationReservation {
    std::shared_ptr<std::atomic<size_t>> budget;
    size_t bytes = 0;
    ~PreparationReservation() {
      if (budget) budget->fetch_sub(bytes);
    }
  };
  struct ChoiceGroup {
    std::unique_ptr<PreparationReservation> preparation_reservation;
    int sse_ping_interval = kDefaultSsePingInterval;
    int n = 1;
    int finished = 0;            // choices whose end sequence is written
    bool ended = false;          // the stream ended / the one-shot answered
    bool counted_shed = false, counted_cancelled = false;
    bool counted_pool = false, counted_failed = false;
    int completion_tokens = 0;   // summed over the choices
    int reasoning_tokens = 0;
    int cached_tokens = 0;       // choice 0's prefix-cache attach position
    // Response-only timings, written on the engine thread under mutex_.
    // Prompt time is choice 0's admission to first token. Decode spans the
    // earliest first token to the last token across all choices.
    double prompt_ms = 0;
    int prefill_tokens = 0;  // one first token per choice that generated any
    std::chrono::steady_clock::time_point first_token, last_token;
    std::vector<std::string> choices;  // one-shot: each choice's JSON
  };

  struct StreamRecord {
    uint64_t tag = 0;        // on_disconnect correlation (one per connection)
    std::string id;          // the response id (shared by a request's choices)
    std::string sched_id;    // the scheduler request id: `id` for choice 0,
                             // `id-<choice>` for the others (n, 2026-09-06)
    int choice = 0;          // the choice index this record fills
    std::shared_ptr<ChoiceGroup> group;  // the request's choices together
    uint64_t call_seed = 0;  // tool_call ids: the tag and the choice
    std::string model;
    int64_t created_unix = 0;
    std::unique_ptr<ResponsesOutput> responses;
    bool chat = false;       // chat route (the parser path) vs legacy
    bool stream = false;
    bool include_usage = false;
    bool include_obfuscation = true;
    bool report_service_tier = false;
    std::string metadata;
    bool first_chunk_sent = false;
    bool done = false;         // retired or rejected — ready to finish
    bool reject_overloaded = false;
    bool shutting_down = false;  // interrupted or shed by the stop (M6 6c):
                                 // answered with the server_shutdown error
    bool engine_failed = false;  // cut off or refused by an engine failure:
                                 // answered with the engine_failure error
    bool writer_dead = false;  // on_disconnect fired; never touch it
    bool cancel_armed = false; // disconnect seen; cancel enqueued
    dgpp::sched::Scheduler::Result::Reason reason =
        dgpp::sched::Scheduler::Result::Reason::kNone;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    // The stop strings: the scanner over the visible text
    // (chat: the content; legacy: the text), the stop enqueued once, the
    // token count at the match (the usage's completion_tokens).
    StopScanner stop;
    bool stopped = false;
    int stop_tokens = 0;
    // usage.completion_tokens_details.reasoning_tokens: the
    // ids the parser routed to reasoning (</think> included) while the
    // prompt's <think> was open.
    bool reasoning_open = false;
    int reasoning_tokens = 0;
    // The prefix cache (M7): when the request arrived at the door, whether
    // it attached to an entry and at what position (the TTFT split).
    std::chrono::steady_clock::time_point arrived;
    // The latency distributions (/metrics/prometheus): when the scheduler
    // gave the request a slot (the queue's end, the prefill's start), its
    // first token, and the last engine pass that delivered tokens with the
    // count it had then (one inter-token observation per pass: MTP lands
    // several tokens at once).
    bool admit_seen = false;
    std::chrono::steady_clock::time_point admitted_at;
    bool first_token_seen = false;
    std::chrono::steady_clock::time_point first_token_at;
    std::chrono::steady_clock::time_point last_pass_at;
    size_t last_pass_tokens = 0;
    bool prefix_hit = false;
    int64_t prefix_position = 0;
    int cache_write_end = 0;  // furthest input token included in a published prefix
    // UTF-8 carries (the soak's find, 2026-09-05): a byte-level BPE token
    // can end inside a multi-byte character, and JSON text must be UTF-8 —
    // an incomplete trailing sequence is held here and prepended to the
    // field's next delta; what is left at the end becomes U+FFFD.
    std::string carry_reasoning, carry_content, carry_args, carry_text;
    int logprobs = -1;         // -1 none; N = top-N alternatives requested
    std::vector<sample::Result> lps;  // one per id when logprobs >= 0
    std::vector<bool> content_lps;  // generated tokens contributing visible content
    std::vector<bool> lps_reported;
    std::vector<ParserEvent::TokenSpan> content_spans;
    size_t content_input_bytes = 0;
    size_t content_span_cursor = 0;
    size_t lps_flushed = 0;    // streaming: entries already sent
    std::vector<int64_t> ids;  // generated so far
    // Legacy completions: incremental decoded bytes.
    std::string delta;         // unflushed text delta (the ring)
    std::string out_text;      // the visible text: the stop cut applied
    // Chat: the parser splits the ids into reasoning / content / calls.
    std::unique_ptr<dgpp::text::ToolCallParser> parser;
    std::vector<ParserEvent> pending;  // streams: events not yet flushed
    std::string reasoning;     // accumulated (one-shots)
    std::string content;       // accumulated (one-shots)
    std::vector<ToolCall> calls;
    std::vector<std::string> custom_tools;
    std::string generation_error;
    int calls_announced = 0;   // streaming: calls already sent (HTTP thread)
    HttpResponseWriter* writer = nullptr;  // HTTP thread only
  };

  // Workers own their request and result; only HTTP touches writers and
  // publishes completed groups. No parsed views escape the owned request.
  struct PreparedRequest {
    uint64_t tag = 0;
    std::chrono::steady_clock::time_point arrived, queued, started, finished;
    size_t accounted_bytes = 0;
    bool needs_file = false, needs_seed = false;
    std::optional<FileResponse> error;
    Stats::Rejection rejection = Stats::kInvalidRequest;
    std::vector<std::shared_ptr<StreamRecord>> records;
    std::vector<dgpp::sched::SchedulerRequest> requests;
  };
  struct PreparationJob {
    HttpRequest request;
    PreparedRequest result;
    HttpResponseWriter* writer = nullptr;  // HTTP only
    bool file_processed = false;
    enum class State { queued, running, ready } state = State::queued;
    std::atomic<bool> cancelled{false};
  };
  void enqueue_preparation(const HttpRequest&, HttpResponseWriter&, uint64_t tag = 0,
                           std::chrono::steady_clock::time_point arrived = {},
                           bool file_processed = false);
  void preparation_loop();
  void pump_preparations();
  void respond_unavailable(HttpResponseWriter&);
  void stop_preparation();
  bool reserve_preparation_bytes(size_t bytes);
  bool reserve_prepared_payload(PreparedRequest&, size_t bytes);
  void prepare_chat_completions(const HttpRequest& req, PreparedRequest& w);
  void prepare_completions(const HttpRequest& req, PreparedRequest& w);
  void route_models(const HttpRequest& req, HttpResponseWriter& w);
  void route_health(HttpResponseWriter& w) const;
  void route_metrics(HttpResponseWriter& w);
  void route_metrics_prometheus(HttpResponseWriter& w);
  // Both metrics routes' live gauges (under mutex_): admissions whose
  // synchronous prefill has not returned count as active, requests still
  // waiting in the HTTP queue as queued.
  void count_live(dgpp::sched::Scheduler::Meters* m,
                  const std::vector<dgpp::PrefillMonitor::Request>& prefills) const;
  bool validate_chat_parameters(const minijson::Value& body, PreparedRequest& w);
  bool parse_max_tokens(const minijson::Value& body, PreparedRequest& w, int* steps, bool chat);
  bool fit_output_budget(PreparedRequest& w, int64_t input, int* steps, bool responses = false);
  // OpenAI's ignore_eos: generate to the token limit whatever is drawn.
  bool parse_ignore_eos(const minijson::Value& body, PreparedRequest& w, bool* ignore);
  bool parse_sse_ping_interval(const minijson::Value& body, PreparedRequest& w, bool stream,
                               int* interval);
  bool parse_stream_options(const minijson::Value& body, PreparedRequest& w,
                            bool stream, bool* usage, bool* obfuscation);
  void write_stream_event(StreamRecord& r, std::string event, bool usage = false);
  void mark_content_logprobs(StreamRecord& r);

  // The request's sampling spec: every present field validated and
  // applied over the defaults. An absent seed is drawn by HTTP on handoff.
  // Records 400 (naming the field) and returns false on any refusal.
  bool parse_sampling(const dgpp::minijson::Value& body,
                      PreparedRequest& w, sample::Params* sampling,
                      std::optional<uint64_t>* seed);
  // n, stop and logit_bias: validated per the schema, 400
  // naming the field otherwise; logit_bias also needs an engine that can
  // bias the pick and the vocabulary bound.
  // A request's effort name as the service reads it: one of the API's
  // names, or the family's own word for no reasoning read as "none".
  // Empty for any other string.
  std::optional<std::string> request_reasoning_effort(std::string_view name) const;
  bool parse_n(const dgpp::minijson::Value& body, PreparedRequest& w, int* n);
  bool parse_stop(const dgpp::minijson::Value& body, PreparedRequest& w,
                  std::vector<std::string>* stops);
  bool parse_logit_bias(const dgpp::minijson::Value& body, PreparedRequest& w,
                        std::vector<dgpp::sched::LogitBias>* bias);

  // The chat request's conversation and tool fields (M6 6f): validates
  // the messages (roles, content forms, assistant tool_calls, tool
  // messages), tools, tool_choice, parallel_tool_calls, reasoning_effort
  // and chat_template_kwargs; produces the template globals, the forced
  // prefix (tool_choice required / named), the parser's schemas and the
  // seeded function name. Responds 400 and returns false on any refusal.
  struct ChatPlan {
    dgpp::minijson::Value globals;
    dgpp::text::GrammarSpec grammar;  // the pick's constraint (inactive: none)
    bool tools_requested = false;
    dgpp::text::ToolSchemas schemas;
    std::vector<std::string> custom_tools;
  };
  bool parse_chat(const dgpp::minijson::Value& body, PreparedRequest& w, ChatPlan* plan,
                  const ResponsesRequest* responses);
  void enqueue_file_work(const HttpRequest& req, HttpResponseWriter& writer, bool chat,
                         uint64_t tag = 0,
                         std::chrono::steady_clock::time_point arrived = {});
  void pump_file_work();

  // The OpenAI error body (never a bare string).
  void respond_error(HttpResponseWriter& w, int status,
                     const std::string& message, const std::string& type,
                     const std::string& param = "",
                     const std::string& code = "");
  static void respond_error(PreparedRequest& w, int status,
                            const std::string& message, const std::string& type,
                            const std::string& param = "", const std::string& code = "");

  // A request's n choices at once: admitted or shed together.
  void enqueue_group(std::vector<std::shared_ptr<StreamRecord>> records,
                     std::vector<dgpp::sched::SchedulerRequest> requests);
  // The visible content (chat) past the stop scanner: accumulated for the
  // one-shot, queued for the stream. `request_stop` enqueues the record's
  // stop once (under the lock, on the engine thread).
  void push_content(StreamRecord& r, std::string text);
  void request_stop(StreamRecord& r);

  // Shared by both streaming and one-shot records: appends one token
  // (the observer, engine thread) and decodes the text suffix.
  void on_token(const std::string& id, int64_t token,
                int steps_done) override;
  void on_token_logprobs(const std::string& id, int steps_done,
                         const sample::Result& logprobs) override;
  // Folds one parser event into a chat record (under the lock): the
  // accumulated texts and calls, the fold knob, the stream's queue.
  void absorb(StreamRecord& r, ParserEvent ev);
  // The OpenAI logprobs content entries for record tokens [from, to).
  std::string logprobs_content(const StreamRecord& r, size_t from,
                               size_t to, bool unreported_only = false) const;
  std::string take_content_logprobs(StreamRecord& r) const;
  // The legacy text_completion logprobs object over every token.
  std::string legacy_logprobs(const StreamRecord& r, size_t from = 0, size_t to = SIZE_MAX,
                              bool unreported_only = false) const;
  std::string take_legacy_logprobs(StreamRecord& r) const;
  void on_retire(const std::string& id,
                 const dgpp::sched::Scheduler::Result& result) override;
  // Under mutex_: observe a pass's new tokens once, including its final
  // batch before the HTTP pump can remove a retired record.
  void observe_token_pass(StreamRecord& r, std::chrono::steady_clock::time_point now);
  // Grow-on-demand's growth events (M6 6d) ride to the audit observer:
  // they are rank-identical scheduler state, so the op streams carry them.
  void on_grow(const std::string& id, int64_t reserved_tokens) override {
    if (audit_) audit_->on_grow(id, reserved_tokens);
  }
  // The prefix cache's decisions (M7) ride to the audit observer too; an
  // attach marks the record for the TTFT split.
  void on_prefix(const std::string& id, const char* op, int64_t position,
                 int slot) override;
  // A request got its slot: the queue-time / prefill-time split.
  void on_admit(const std::string& id, int slot) override;
  // The prompt's structural boundaries: every position (>= 1) holding one
  // of the frontend's boundary tokens. Under a self-opened turn marker
  // (ModelFrontend::self_opened_turn_marker) a marker that changes the
  // speaker counts one position earlier, and so does the end of a prompt
  // the model will answer.
  std::vector<int64_t> prompt_boundaries(const std::vector<int64_t>& prompt) const;

  // idle()'s record pump: flushes deltas, finishes done records.
  void pump_records();
  // One stream's unflushed events (and logprobs) as SSE chunks.
  void flush_chat_stream(StreamRecord& r);
  void flush_legacy_stream(StreamRecord& r);
  void flush_stream_carries(StreamRecord& r);  // the held UTF-8 tails, at the end

  ServiceConfig cfg_;
  HttpWakeup wakeup_;  // installed before producers start; immutable while running
  HttpWakeup work_wakeup_;
  // Parsed once at startup; string values borrow storage from cfg_.
  minijson::Value default_chat_template_kwargs_;
  // The calls the model wrote, by value (null: off, or the frontend does
  // not write argument text as given). Its own lock: the preparation
  // workers recall while the engine thread remembers.
  std::unique_ptr<dgpp::text::CallTextMemory> call_text_;
  FileInputs file_inputs_;
  struct PendingFileWork {
    uint64_t tag;
    HttpResponseWriter* writer;
    bool chat;
    std::chrono::steady_clock::time_point arrived;
    std::future<FileResponse> result;
    std::future<void> worker;  // joins before file_inputs_ is destroyed
  };
  std::vector<PendingFileWork> file_work_;  // HTTP thread only; destroyed before file_inputs_
  std::atomic<size_t> pending_file_count_{0};  // observed by shutdown drain
  dgpp::sched::SchedulerEngine* engine_;
  const ModelFrontend* frontend_;
  dgpp::text::ChatMarkers markers_;
  std::vector<int64_t> boundary_ids_;  // the frontend's, sorted (M7)
  int64_t turn_marker_id_ = -1;        // the frontend's self-opened turn marker, or -1
  dgpp::sched::Scheduler sched_;  // engine thread only (except try_submit
                                 // under the lock via engine_pass)
  // Engine-thread-only (set once before the loop, read in the observer
  // callbacks, which the scheduler invokes on the engine thread).
  dgpp::sched::SchedulerObserver* audit_ = nullptr;

  // Everything below lives under mutex_ (the one lock, held briefly).
  struct PendingAdmission {
    std::shared_ptr<StreamRecord> record;
    dgpp::sched::SchedulerRequest request;
  };
  struct PendingCancel {
    std::string scheduler_id;
  };
  std::vector<PendingAdmission> pending_admissions_;
  std::vector<PendingCancel> pending_cancels_;
  std::vector<std::string> pending_stops_;  // scheduler ids whose stop matched
  std::vector<std::shared_ptr<StreamRecord>> records_;
  dgpp::sched::Scheduler::Meters meters_;  // engine-published, mutex-guarded
  dgpp::sched::SchedulerEngine::PrefixEngineStats prefix_stats_;
  dgpp::sched::SchedulerEngine::DiskEngineStats disk_stats_;
  DiskCommitSource disk_source_;
  DiskCompletionSink disk_sink_;
  std::chrono::steady_clock::time_point meters_published_ = std::chrono::steady_clock::now();
  // The step-time histogram's watermark: the decode steps and step wall
  // time already observed (engine pass, under mutex_).
  int64_t observed_decode_steps_ = 0;
  bool rank_metrics_ = false;  // set before serving, read-only after
  RankIdentity rank_identity_;
  const std::atomic<uint64_t>* rank_collectives_ = nullptr;
  double observed_step_ms_ = 0.0;
  bool shutdown_ = false;
  bool failed_ = false;      // fail_engine() happened
  std::string failure_;      // its reason (the clients' message carries it)
  mutable std::mutex mutex_;

  // HTTP-thread-only counters guarded by std::atomic where cross-thread.
  std::atomic<uint64_t> next_tag_{(static_cast<uint64_t>(std::random_device{}()) << 32) ^
                                 static_cast<uint64_t>(std::random_device{}())};
  Stats stats_;  // written under mutex_ (cheap, exact)
  bool sampling_available_ = false;
  bool loop_guidance_available_ = false;  // the engine's model takes a per-request guidance strength
  std::mt19937_64 seed_rng_;  // HTTP thread only (prepared request handoff)
  std::mt19937_64 obfuscation_rng_{std::random_device{}()};  // independent of sampler seeds

  // Separate from the engine's lock. Workers sleep until work or shutdown;
  // neither preparation nor joining a worker holds the engine mutex.
  std::mutex preparation_mutex_;
  std::condition_variable preparation_cv_;
  bool preparation_stopping_ = false;
  std::deque<std::shared_ptr<PreparationJob>> preparation_queue_, preparation_ready_;
  std::vector<std::shared_ptr<PreparationJob>> preparation_jobs_;  // HTTP only
  std::vector<std::thread> preparation_workers_;
  std::atomic<size_t> preparation_count_{0};
  // Reservations can outlive the preparation job and return capacity when
  // the last choice record is released, including during service teardown.
  std::shared_ptr<std::atomic<size_t>> preparation_bytes_ =
      std::make_shared<std::atomic<size_t>>(0);
};

}  // namespace dgpp::serve
