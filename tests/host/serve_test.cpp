// Generation-service tests using the real HTTP server with a deterministic
// FakeEngine and FakeFrontend. These run without a GPU or model cache and
// cover response formats, request validation and lifecycle behavior:
//   * the exact chat.completion / chat.completion.chunk shapes;
//   * stream lifecycle: role chunk, ordered content deltas whose
//     concatenation equals the full text, finish_reason, usage,
//     [DONE];
//   * EOS → "stop" vs the steps cap → "length";
//   * the unsupported-field checks (sampling, tools, model) with the OpenAI
//     error object naming the param;
//   * overload: 503 at the admission door;
//   * client disconnect mid-stream → scheduler cancellation (metrics);
//   * /v1/models, /health, /metrics and its /v1/metrics alias.
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <optional>
#include <random>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "../common/utf8.hpp"
#include "common/base64.hpp"
#include "common/log.hpp"
#include "common/test.hpp"
#include "sched/scheduler.hpp"
#include "serve/cluster_config.hpp"
#include "serve/generation_service.hpp"
#include "serve/http_server.hpp"
#include "serve/image_inputs.hpp"
#include "serve/json_out.hpp"
#include "serve/prefill_policy.hpp"
#include "serve/prompt_opening.hpp"
#include "serve/serve_stats.hpp"
#include "text/chat_template.hpp"
#include "text/dsv41_prompt.hpp"
#include "text/dsv4_prompt.hpp"

namespace {

using dgpp::sched::SchedulerEngine;
using dgpp::serve::GenerationService;
using dgpp::serve::HttpServer;
using dgpp::serve::ModelFrontend;
using dgpp::serve::ServiceConfig;

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

constexpr int32_t kFakeEos = 999;  // the fake's end-of-sequence id

// The deterministic fake model: token i of a request whose rendered
// prompt is P bytes long is ((len*31 + i*7) % 250) + 1 — printable-ish,
// never 0, never kFakeEos. A prompt with len % 4 == 3 answers EOS as
// its second token (an early-stop scenario the gate can target).
// Printable ASCII without the two JSON-escaped characters, so a fake's text
// appears verbatim in a response (the service renders every text as UTF-8
// since the 2026-09-05 soak, replacing what is not — the earlier formula's
// bytes above 0x7F were exactly that).
int32_t fake_token(size_t prompt_len, int index) {
  static const std::string alphabet = []() {
    std::string a;
    for (int c = 33; c <= 126; ++c)
      if (c != '"' && c != '\\') a.push_back(static_cast<char>(c));
    return a;
  }();
  return static_cast<int32_t>(static_cast<unsigned char>(
      alphabet[(prompt_len * 31 + static_cast<size_t>(index) * 7) % alphabet.size()]));
}
bool fake_eos_second(size_t prompt_len) { return prompt_len % 4 == 3; }
bool fake_eos_prefill(size_t prompt_len) { return prompt_len % 4 == 2; }

// A test switches the fake engine's loop guidance on before it builds a rig
// (the service reads the capability once, at construction).
std::atomic<bool> g_fake_loop_guidance{false};

class FakeEngine : public SchedulerEngine {
 public:
  bool supports_loop_guidance() const override { return g_fake_loop_guidance; }
  std::atomic<bool> report_decode_batch{false};
  DecodeBatchStats decode_batch_stats() const override {
    if (!report_decode_batch) return {};
    DecodeBatchStats stats;
    stats.slots = 6;
    stats.active = 5;
    stats.rows_per_request = 2;
    stats.replays = 3;
    stats.rows = 29;
    stats.padded_rows = 2;
    stats.replays_by_slots[1] = 1;
    stats.replays_by_slots[6] = 1;
    stats.replays_by_slots[16] = 1;
    return stats;
  }

  std::atomic<int> mtp_fixture{0};
  static MtpAcceptance mtp_counters(int fixture) {
    if (fixture == 3) return MtpAcceptance{3, {10, 8, 6}, {7, 4, 2}};
    if (fixture == 1) return MtpAcceptance{1, {1ULL << 33}, {1ULL << 32}};
    if (fixture == 8) return MtpAcceptance{8, {8, 7, 6, 5, 4, 3, 2, 1}, {7, 6, 5, 4, 3, 2, 1, 0}};
    return {};
  }
  MtpAcceptance mtp_acceptance() const override { return mtp_counters(mtp_fixture.load()); }

  std::atomic<bool> images_available{false};
  std::atomic<bool> video_available{false};
  std::atomic<int> image_prefills{0};
  bool supports_images() const override { return images_available; }
  bool supports_video() const override { return video_available; }
  bool supports_image_prefix_cache() const override { return images_available; }
  int32_t prefill_images(int req, const std::vector<int64_t>& prompt, const std::vector<dgpp::ImageInput>& images) override {
    require(!images.empty(), "decoded media reaches the engine");
    dgpp::validate_image_inputs(images, prompt.size(), video_available);
    ++image_prefills;
    return prefill(req, prompt);
  }

  struct Live {
    size_t prompt_len = 0;
    int64_t held_blocks = 0;
    int served = 0;
    int32_t last_token = -1;
  };
  FakeEngine(int slots, int64_t total_blocks, int64_t block_tokens,
             bool can_sample = false)
      : slots_(slots), total_blocks_(total_blocks),
        block_tokens_(block_tokens), can_sample_(can_sample) {}

  // The sampling interface: a sampling-capable fake records the spec each slot
  // was armed with (the request interface's evidence); a greedy fake inherits
  // the base refusal.
  struct Armed {
    dgpp::sample::Params params;
    uint64_t seed = 0;
  };
  bool supports_sampling() const override { return can_sample_; }
  void configure_sampling(int req, const dgpp::sample::Params& p,
                          uint64_t seed) override {
    if (!can_sample_) {
      SchedulerEngine::configure_sampling(req, p, seed);
      return;
    }
    std::lock_guard<std::mutex> lock(armed_mu_);
    armed_.push_back(Armed{p, seed});
  }
  std::vector<Armed> armed() const {
    std::lock_guard<std::mutex> lock(armed_mu_);
    return armed_;
  }
  // Logprobs: the sampling-capable fake reports every token with logprob
  // -(index+1)/4 and top-N alternatives (the token itself first).
  bool supports_logprobs() const override { return can_sample_; }
  void configure_logprobs(int req, int logprobs) override {
    if (!can_sample_) {
      SchedulerEngine::configure_logprobs(req, logprobs);
      return;
    }
    report_[req] = logprobs;
  }
  std::vector<dgpp::sample::Result> take_logprobs(int req) override {
    std::vector<dgpp::sample::Result> out;
    out.swap(pending_lps_[req]);
    return out;
  }
  // Constrained decoding (M6 6g): the sampling-capable fake can mask and
  // records every active grammar it is armed with (the request interface's
  // evidence); it does not enforce it — the scripts are the outputs.
  bool supports_constraints() const override { return can_sample_; }
  void configure_constraint(int req,
                            const dgpp::text::GrammarSpec& g) override {
    if (!can_sample_) {
      SchedulerEngine::configure_constraint(req, g);
      return;
    }
    if (!g.active()) return;
    std::lock_guard<std::mutex> lock(armed_mu_);
    grammars_.push_back(g);
  }
  std::vector<dgpp::text::GrammarSpec> grammars() const {
    std::lock_guard<std::mutex> lock(armed_mu_);
    return grammars_;
  }
  // The logit bias: the sampling-capable fake can bias and
  // records every non-empty table it is armed with (slot, entries).
  bool supports_logit_bias() const override { return can_sample_; }
  void configure_logit_bias(int req,
                            const std::vector<dgpp::sched::LogitBias>& bias) override {
    if (!can_sample_) {
      SchedulerEngine::configure_logit_bias(req, bias);
      return;
    }
    if (bias.empty()) return;
    std::lock_guard<std::mutex> lock(armed_mu_);
    biases_.emplace_back(req, bias);
  }
  std::vector<std::pair<int, std::vector<dgpp::sched::LogitBias>>> biases() const {
    std::lock_guard<std::mutex> lock(armed_mu_);
    return biases_;
  }

  // The boundaries each prefill was told to stop at.
  std::vector<std::vector<int64_t>> prefill_stops() const {
    std::lock_guard<std::mutex> lock(armed_mu_);
    return prefill_stops_;
  }

  // The prefix cache interface (M7): an arena of `slots` snapshot slots at pool
  // alignment `align`; the fake records the ops ("X:slot:pos" an attach,
  // "N:slot:pos" a prefill-cut snapshot, "RS:slot:pos" a rolling one,
  // "F:arena" a release) and pins the blocks an entry holds.
  void set_prefix_arena(int slots, int64_t align) {
    arena_slots_ = slots;
    arena_align_ = align;
  }
  dgpp::sched::SchedulerEngine::PrefixInfo prefix_info() const override {
    dgpp::sched::SchedulerEngine::PrefixInfo info;
    info.arena_slots = arena_slots_;
    info.align = arena_align_;
    info.block_tokens = block_tokens_;
    return info;
  }
  int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                         dgpp::sched::SchedulerEngine::PrefixPrefill* plan) override {
    if (plan->images && !plan->images->empty()) {
      require(images_available, "image payload survives cached admission");
      dgpp::validate_image_inputs(*plan->images, prompt.size(), video_available);
      ++image_prefills;
    }
    if (plan->attach_slot >= 0) {
      std::lock_guard<std::mutex> lock(armed_mu_);
      prefix_ops_.push_back("X:" + std::to_string(req) + ":" +
                            std::to_string(plan->attach_position));
    }
    const int32_t token = prefill(req, prompt);
    if (plan->head_snap_slot >= 0) {
      pinned_[plan->head_snap_slot] =
          (plan->head_snap_position + block_tokens_ - 1) / block_tokens_;
      plan->head_snap_taken = true;
      std::lock_guard<std::mutex> lock(armed_mu_);
      prefix_ops_.push_back("H:" + std::to_string(req) + ":" +
                            std::to_string(plan->head_snap_position));
    }
    if (plan->tools_snap_slot >= 0) {
      pinned_[plan->tools_snap_slot] =
          (plan->tools_snap_position + block_tokens_ - 1) / block_tokens_;
      plan->tools_snap_taken = true;
      std::lock_guard<std::mutex> lock(armed_mu_);
      prefix_ops_.push_back("T:" + std::to_string(req) + ":" +
                            std::to_string(plan->tools_snap_position));
    }
    if (plan->snap_slot >= 0) {
      pinned_[plan->snap_slot] = plan->snap_position / block_tokens_ +
                                 (plan->snap_position % block_tokens_ != 0 ? 1 : 0);
      plan->snap_taken = true;
      std::lock_guard<std::mutex> lock(armed_mu_);
      prefix_ops_.push_back("N:" + std::to_string(req) + ":" +
                            std::to_string(plan->snap_position));
    }
    return token;
  }
  void prefix_snapshot(int req, int slot, int64_t position) override {
    pinned_[slot] = position / block_tokens_ + (position % block_tokens_ != 0 ? 1 : 0);
    std::lock_guard<std::mutex> lock(armed_mu_);
    prefix_ops_.push_back("RS:" + std::to_string(req) + ":" + std::to_string(position));
  }
  void prefix_release(int slot) override {
    pinned_.erase(slot);
    std::lock_guard<std::mutex> lock(armed_mu_);
    prefix_ops_.push_back("F:" + std::to_string(slot));
  }
  std::vector<std::string> prefix_ops() const {
    std::lock_guard<std::mutex> lock(armed_mu_);
    return prefix_ops_;
  }

  int max_concurrent_requests() const override { return slots_; }
  int64_t pool_blocks_total() const override { return total_blocks_; }
  int64_t pool_blocks_in_use() const override {
    int64_t sum = 0;
    for (const auto& [slot, live] : live_) sum += live.held_blocks;
    for (const auto& [slot, blocks] : pinned_) sum += blocks;
    return sum;
  }
  int64_t blocks_for_tokens(int64_t tokens) const override {
    return (tokens + block_tokens_ - 1) / block_tokens_;
  }

  // A scripted answer for prompts of exactly `prompt_len` ids (the 6f
  // gates: tool-call and reasoning id streams); EOS once it runs out.
  void script(size_t prompt_len, std::vector<int32_t> ids) {
    scripts_[prompt_len] = std::move(ids);
  }
  int32_t next_token(const Live& live, int index) const {
    const auto s = scripts_.find(live.prompt_len);
    if (s != scripts_.end())
      return index < static_cast<int>(s->second.size()) ? s->second[index]
                                                        : kFakeEos;
    if (index == 0)
      return fake_eos_prefill(live.prompt_len) ? kFakeEos
                                               : fake_token(live.prompt_len, 0);
    return fake_eos_second(live.prompt_len) && index == 1
               ? kFakeEos
               : fake_token(live.prompt_len, index);
  }

  int32_t prefill(int req, const std::vector<int64_t>& prompt) override {
    if (hold_prefill.load()) {
      prefill_monitor()->update(req, static_cast<int64_t>(prompt.size() / 2));
      prefill_entered = true;
      const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (hold_prefill.load() && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (live_.count(req) != 0)
      throw std::runtime_error("fake: prefill on live slot");
    Live live;
    live.prompt_len = prompt.size();
    live.served = 1;
    live.last_token = next_token(live, 0);
    live_[req] = live;
    note_logprobs(req, live.last_token, 0);
    return live.last_token;
  }
  std::atomic<bool> hold_prefill{false}, prefill_entered{false};
  bool resumable_prefill = false;
  std::atomic<bool> hold_chunk{false}, chunk_entered{false};
  std::atomic<int> chunks_computed{0};
  int64_t prefill_chunk_alignment() const override { return resumable_prefill ? 4 : 0; }
  int64_t prefill_chunk_limit() const override { return resumable_prefill ? 16 : 0; }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t reserved,
                     int64_t, const PrefixPrefill& plan) override {
    if (plan.boundaries) {
      std::lock_guard<std::mutex> lock(armed_mu_);
      prefill_stops_.push_back(*plan.boundaries);
    }
    const auto first = prefill(req, prompt);
    reserve(req, reserved);
    partial_prefills_[req] = {static_cast<int64_t>(prompt.size()), first};
  }
  PrefillProgress advance_prefill(int req, int64_t budget) override {
    chunk_entered = true;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (hold_chunk && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto& pending = partial_prefills_.at(req);
    const int64_t count = std::min(pending.first, budget);
    pending.first -= count;
    ++chunks_computed;
    return {count, pending.first == 0 ? pending.second : -1};
  }

  void note_logprobs(int req, int32_t token, int index) {
    if (report_.count(req) == 0 || report_[req] < 0) return;
    dgpp::sample::Result r;
    r.token = token;
    r.logprob = -static_cast<float>(index + 1) / 4.0f;
    for (int j = 0; j < report_[req]; ++j)
      r.top_logprobs.emplace_back(token + j, r.logprob - static_cast<float>(j));
    pending_lps_[req].push_back(r);
  }

  void reserve(int req, int64_t tokens) override {
    Live& live = live_.at(req);
    live.held_blocks = blocks_for_tokens(tokens);
  }

  std::atomic<int> tokens_per_step{1};  // speculative passes in timing tests
  std::vector<int32_t> step(int req) override {
    // The failure injection (the v1 failure semantics gate): the n-th step
    // call across every slot throws, as a bus watchdog or a journal write
    // to a dead peer would inside an engine op.
    if (fail_at_step_ > 0 && ++steps_seen_ == fail_at_step_)
      throw std::runtime_error("fake: injected engine failure at step " +
                               std::to_string(fail_at_step_));
    Live& live = live_.at(req);
    std::vector<int32_t> tokens;
    for (int i = 0; i < tokens_per_step.load(); ++i) {
      live.last_token = next_token(live, live.served);
      note_logprobs(req, live.last_token, live.served);
      ++live.served;
      tokens.push_back(live.last_token);
    }
    return tokens;
  }
  void fail_at_step(int n) { fail_at_step_ = n; }

  void close(int req) override { partial_prefills_.erase(req); live_.erase(req); }

 private:
  std::map<size_t, std::vector<int32_t>> scripts_;
  int slots_;
  int64_t total_blocks_;
  int64_t block_tokens_;
  bool can_sample_ = false;
  int fail_at_step_ = 0, steps_seen_ = 0;
  int arena_slots_ = 0;
  int64_t arena_align_ = 1;
  std::map<int, int64_t> pinned_;
  std::vector<std::string> prefix_ops_;  // under armed_mu_
  std::vector<std::vector<int64_t>> prefill_stops_;
  std::map<int, Live> live_;
  std::map<int, std::pair<int64_t, int32_t>> partial_prefills_;
  std::map<int, int> report_;
  std::map<int, std::vector<dgpp::sample::Result>> pending_lps_;
  mutable std::mutex armed_mu_;
  std::vector<Armed> armed_;
  std::vector<dgpp::text::GrammarSpec> grammars_;
  std::vector<std::pair<int, std::vector<dgpp::sched::LogitBias>>> biases_;
};

// The markers of the fake tokenizer: 1001..1009, decoding to their
// literal text (not special, exactly like the real added tokens).
constexpr int64_t kThinkOpen = 1001, kThinkClose = 1002, kToolOpen = 1003, kToolClose = 1004,
                  kKeyOpen = 1005, kKeyClose = 1006, kValueOpen = 1007, kValueClose = 1008,
                  kDsml = 1009;
const std::vector<std::pair<std::string, int64_t>>& marker_table() {
  static const std::vector<std::pair<std::string, int64_t>> t = {
      {"</tool_call>", kToolClose}, {"<tool_call>", kToolOpen}, {"</arg_value>", kValueClose},
      {"<arg_value>", kValueOpen},  {"</arg_key>", kKeyClose},  {"<arg_key>", kKeyOpen},
      {"</think>", kThinkClose},    {"<think>", kThinkOpen},    {"｜DSML｜", kDsml},
  };
  return t;
}

// A minijson value back to compact JSON (the tests read what the service
// handed the template).
std::string json_of(const dgpp::minijson::Value& v) {
  using K = dgpp::minijson::Value::Kind;
  switch (v.kind()) {
    case K::Null: return "null";
    case K::Bool: return v.as_bool() ? "true" : "false";
    case K::Int: return std::to_string(v.as_int());
    case K::Double: {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%g", v.as_double());
      return buf;
    }
    case K::String: return dgpp::serve::json_string(v.as_string());
    case K::Array: {
      std::string out = "[";
      for (size_t i = 0; i < v.items().size(); ++i)
        out += (i ? "," : "") + json_of(v.items()[i]);
      return out + "]";
    }
    case K::Object: {
      std::string out = "{";
      for (size_t i = 0; i < v.members().size(); ++i)
        out += (i ? "," : "") + ("\"" + v.members()[i].key + "\":") +
               json_of(v.members()[i].value);
      return out + "}";
    }
  }
  return "?";
}

// The fake frontend: bytes ↔ ids (the marker strings map to their ids,
// leftmost-longest like the real added-token scan), and a deterministic
// chat render — the concatenation of every message's content (string, or
// the text of its parts), plus "<think>" when the fake models this
// template's generation prompt — the test computes prompt lengths from
// the same rule. It keeps the last globals the service handed it.
class FakeFrontend : public ModelFrontend {
 public:
  std::function<void(std::string_view)> encode_hook;
  std::function<std::string(const dgpp::minijson::Value&)> render_hook;
  mutable std::atomic<size_t> decoded_ids{0};
  std::atomic<bool> images_available{false};
  std::atomic<bool> video_available{false};
  bool supports_images() const override { return images_available; }
  bool supports_video() const override { return video_available; }
  ChatInput prepare_chat(const dgpp::minijson::Value& globals) const override {
    auto input = ModelFrontend::prepare_chat(globals);
    const auto& messages = globals.at("messages").items();
    for (size_t i = 0; i < messages.size(); ++i) {
      const auto* content = messages[i].find("content");
      if (!content || !content->is_array()) continue;
      for (size_t j = 0; j < content->items().size(); ++j) {
        if (content->items()[j].find("video_url")) {
          const int64_t offset = input.tokens.size();
          input.images.push_back(
              {offset, 2, 28, 56, std::vector<uint8_t>(28 * 56 * 3 * 2), 28, 2, {offset}});
          input.tokens.insert(input.tokens.end(), 2, 200026);
          continue;
        }
        const auto* image = content->items()[j].find("image_url");
        if (!image) continue;
        auto im = dgpp::serve::prepare_glm_image(*image,
            "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "].image_url");
        im.offset = input.tokens.size();
        input.tokens.insert(input.tokens.end(), im.tokens, 154854);
        input.images.push_back(std::move(im));
      }
    }
    return input;
  }

  explicit FakeFrontend(bool with_markers = false, bool with_dsml = false,
                        dgpp::text::DsmlDialect dsml_dialect = dgpp::text::DsmlDialect::kV41)
      : with_markers_(with_markers), with_dsml_(with_dsml), dsml_dialect_(dsml_dialect) {}
  // The template knob gate: a template that reads enable_thinking (Qwen3.8-
  // Flash-Next, GLM-4.7) accepts it in chat_template_kwargs; the default
  // fake, like GLM-5.3-Flash's template, does not.
  std::atomic<bool> reads_enable_thinking{false};
  std::atomic<bool> reads_reasoning_effort{true};
  // Qwen3.8-Flash-Next's template reads preserve_thinking (it drops the
  // history's reasoning blocks when false); other templates read their
  // own native control names.
  std::atomic<bool> reads_preserve_thinking{false};
  std::atomic<bool> reads_clear_thinking{false};
  // A family's own word for no reasoning (Qwen4-35B-A3B's "off"), and the
  // positive levels its template takes when it takes its own set: any other
  // name is refused, as TextFrontend refuses it under a declaration.
  std::string off_name;
  std::vector<std::string> own_levels;
  std::string_view reasoning_off_name() const override { return off_name; }
  ReasoningSettings reasoning_settings(std::string_view effort) const override {
    if (own_levels.empty()) return ModelFrontend::reasoning_settings(effort);
    ReasoningSettings out;
    if (effort == "none") {
      out.enable_thinking = false;
      return out;
    }
    if (std::find(own_levels.begin(), own_levels.end(), effort) == own_levels.end())
      throw std::invalid_argument("this model has no " + std::string(effort) + " reasoning effort");
    out.enable_thinking = true;
    out.effort = std::string(effort);
    return out;
  }
  bool template_reads(std::string_view name) const override {
    return (name == "reasoning_effort" && reads_reasoning_effort) || (name == "enable_thinking" && reads_enable_thinking) ||
           (name == "preserve_thinking" && reads_preserve_thinking) ||
           (name == "clear_thinking" && reads_clear_thinking);
  }

  std::vector<int64_t> encode_text(std::string_view text) const override {
    if (encode_hook) encode_hook(text);
    std::vector<int64_t> ids;
    for (size_t i = 0; i < text.size();) {
      bool matched = false;
      for (const auto& [s, id] : marker_table()) {
        if (text.compare(i, s.size(), s) == 0) {
          ids.push_back(id);
          i += s.size();
          matched = true;
          break;
        }
      }
      if (!matched) ids.push_back(static_cast<unsigned char>(text[i++]));
    }
    return ids;
  }
  std::string decode_ids(const std::vector<int64_t>& ids) const override {
    decoded_ids.fetch_add(ids.size(), std::memory_order_relaxed);
    std::string out;
    for (int64_t id : ids) {
      if (id == kFakeEos) continue;
      bool matched = false;
      for (const auto& [s, mid] : marker_table())
        if (mid == id) {
          out += s;
          matched = true;
          break;
        }
      if (!matched && id >= 0 && id < 256) out.push_back(static_cast<char>(id));
    }
    return out;
  }
  std::string render_chat(const dgpp::minijson::Value& globals) const override {
    if (render_hook) return render_hook(globals);
    {
      std::lock_guard<std::mutex> lock(mu_);
      // The service's second rendering, which finds the opening, is not the request's.
      const std::string json = json_of(globals);
      if (json.find("opening probe") == std::string::npos) last_globals_ = json;
    }
    std::string out;
    for (const auto& msg : globals.at("messages").items()) {
      const auto* content = msg.find("content");
      if (content == nullptr) continue;
      if (content->is_string()) {
        out.append(content->as_string());
      } else {
        for (const auto& part : content->items())
          if (const auto* text = part.find("text")) out.append(text->as_string());
      }
    }
    if (with_markers_) out.append("<think>");
    return out;
  }
  dgpp::text::ChatMarkers markers() const override {
    dgpp::text::ChatMarkers m;
    if (!with_markers_) return m;
    m.think_open = {kThinkOpen, "<think>"};
    m.think_close = {kThinkClose, "</think>"};
    if (glimmer_format) {
      m.glimmer_start = {kToolOpen, "<|start|>"};
      m.glimmer_message = {kToolClose, "<|message|>"};
      m.glimmer_eom = {kKeyOpen, "<|eom|>"};
      m.turn_end = {kKeyClose, "<|eot|>"};
      return m;
    }
    if (json_call_format) {
      // The JSON call format: the two call tokens around one JSON object.
      m.tool_call_open = {kToolOpen, "<tool_call>"};
      m.tool_call_close = {kToolClose, "</tool_call>"};
      m.json_calls = true;
      return m;
    }
    if (with_dsml_) {
      m.dsml = {kDsml, "｜DSML｜"};
      m.dsml_dialect = dsml_dialect_;
      return m;
    }
    m.tool_call_open = {kToolOpen, "<tool_call>"};
    m.tool_call_close = {kToolClose, "</tool_call>"};
    m.arg_key_open = {kKeyOpen, "<arg_key>"};
    m.arg_key_close = {kKeyClose, "</arg_key>"};
    m.arg_value_open = {kValueOpen, "<arg_value>"};
    m.arg_value_close = {kValueClose, "</arg_value>"};
    if (grouped_call_format) {
      m.tool_group_open = {1010, "<tool_calls:opensource>"};
      m.tool_group_close = {1011, "</tool_calls:opensource>"};
    }
    return m;
  }
  std::string last_globals() const {
    std::lock_guard<std::mutex> lock(mu_);
    return last_globals_;
  }
  // The prefix cache's boundary token (M7): the byte '|' plays the role
  // marker — a prompt "ab|cd|ef" has boundaries at 2 and 5.
  // A template without a generation prompt (Inkling 2): '|' is the user's
  // marker and '^' the one the model opens its own turn with. The service
  // reads both declarations when it is built, so a test sets the switch
  // before it builds its rig.
  static inline std::atomic<bool> model_opens_turn{false};
  // A family whose call is one JSON object between the two call tokens
  // (Amazon Ergo). The service reads the markers when it is built, so a test
  // sets the switch before it builds its rig.
  static inline std::atomic<bool> json_call_format{false};
  static inline std::atomic<bool> glimmer_format{false};
  static inline std::atomic<bool> grouped_call_format{false};
  // A template that writes a string `arguments` into the prompt as it is
  // (Amazon Ergo's), and the service's key for the calls it hands such a
  // frontend. Both are read when the rig is built.
  static inline std::atomic<bool> call_text_as_given{false};
  static inline std::atomic<bool> model_call_text{true};
  bool writes_call_arguments_as_given() const override { return call_text_as_given; }
  std::vector<int64_t> boundary_token_ids() const override {
    if (model_opens_turn) return {static_cast<int64_t>('|'), static_cast<int64_t>('^')};
    return {static_cast<int64_t>('|')};
  }
  int64_t self_opened_turn_marker() const override { return model_opens_turn ? static_cast<int64_t>('^') : -1; }

 private:
  bool with_markers_;
  bool with_dsml_;
  dgpp::text::DsmlDialect dsml_dialect_;
  mutable std::mutex mu_;
  mutable std::string last_globals_;
};

// --- the raw-socket client (as the http gate's) ------------------------
class Client {
 public:
  explicit Client(uint16_t port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    require(fd_ >= 0, "client socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    require(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1,
            "client inet_pton");
    require(::connect(fd_, reinterpret_cast<sockaddr*>(&addr),
                      sizeof(addr)) == 0,
            "client connect");
    int yes = 1;
    ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
  }
  ~Client() {
    if (fd_ >= 0) ::close(fd_);
  }
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  void send_all(std::string_view s) {
    size_t off = 0;
    while (off < s.size()) {
      const ssize_t put = ::send(fd_, s.data() + off, s.size() - off, 0);
      require(put > 0, "client send");
      off += static_cast<size_t>(put);
    }
  }
  // Everything that arrives within the budget (EOF sets closed_).
  std::string read_available(int timeout_ms) {
    std::string out;
    int waited = 0;
    while (true) {
      pollfd p{fd_, POLLIN, 0};
      const int r = ::poll(&p, 1, 10);
      if (r < 0) break;
      if (r == 0) {
        waited += 10;
        if (waited >= timeout_ms) break;
        continue;
      }
      char buf[4096];
      const ssize_t got = ::recv(fd_, buf, sizeof(buf), 0);
      if (got > 0) {
        out.append(buf, static_cast<size_t>(got));
        waited = 0;
        continue;
      }
      if (got == 0) closed_ = true;
      break;
    }
    return out;
  }
  // Reads until `needle` shows up (or the budget dies) — for responses
  // that only complete after the engine runs.
  std::string read_until(const std::string& needle, int budget_ms) {
    std::string out;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(budget_ms);
    while (out.find(needle) == std::string::npos &&
           std::chrono::steady_clock::now() < deadline && !closed_) {
      pollfd p{fd_, POLLIN, 0};
      if (::poll(&p, 1, 25) > 0) {
        char buf[4096];
        const ssize_t got = ::recv(fd_, buf, sizeof(buf), 0);
        if (got > 0) out.append(buf, static_cast<size_t>(got));
        if (got == 0) closed_ = true;
      }
    }
    return out;
  }
  // Read a complete HTTP response without depending on connection closure
  // or on the JSON fitting in a single recv().
  std::string read_response(int budget_ms) {
    std::string out;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(budget_ms);
    while (std::chrono::steady_clock::now() < deadline && !closed_) {
      const auto headers = out.find("\r\n\r\n");
      if (headers != std::string::npos) {
        const auto length = out.find("Content-Length: ");
        if (length < headers) {
          const auto bytes = std::strtoull(out.c_str() + length + 16, nullptr, 10);
          if (out.size() >= headers + 4 + bytes) return out;
        } else if (out.ends_with("\r\n0\r\n\r\n")) {
          return out;
        }
      }
      pollfd p{fd_, POLLIN, 0};
      if (::poll(&p, 1, 25) > 0) {
        char buf[4096];
        const ssize_t got = ::recv(fd_, buf, sizeof(buf), 0);
        if (got > 0) out.append(buf, static_cast<size_t>(got));
        if (got == 0) closed_ = true;
      }
    }
    throw std::runtime_error("incomplete HTTP response: " + out);
  }
  void hard_close() {
    ::shutdown(fd_, SHUT_RDWR);
    ::close(fd_);
    fd_ = -1;
  }

 private:
  int fd_ = -1;
  bool closed_ = false;
};

// --- the service rig: HTTP thread + gated engine thread ---------------
struct ServiceRig {
  static constexpr int kSlots = 4;
  FakeEngine engine;
  FakeFrontend frontend;
  ServiceConfig cfg;
  GenerationService service;
  HttpServer http;

  std::thread http_loop;
  std::thread engine_loop;
  std::atomic<bool> gate{false};   // pause the engine thread (tests)
  std::atomic<int> pass_delay_ms{0};  // slow the engine to a human pace (tests)
  std::atomic<bool> stopping{false};
  std::atomic<bool> failed{false};  // an engine op threw: the app's failure path ran

  // `sampling_defaults`: the served defaults (greedy unless a test hands
  // the checkpoint's stochastic ones); `can_sample`: whether the fake
  // engine advertises the sampler.
  // `with_markers`: the fake tokenizer carries the template's markers and
  // the fake render opens <think> (the 6f rigs); `reasoning_in_content`:
  // the fold knob.
  explicit ServiceRig(int queue_limit = 8,
                      dgpp::sample::Params sampling_defaults = dgpp::sample::greedy_params(),
                      bool can_sample = false, std::optional<uint64_t> fixed_seed = std::nullopt,
                      bool with_markers = false, bool reasoning_in_content = false,
                      dgpp::sched::AdmissionPolicy admission = {}, int prefix_slots = 0,
                      dgpp::serve::FileInputConfig file_inputs = {},
                      // The request-context surface (review item 7): the rig's
                      // rope ramp and its two bounds, advertised on /v1/models.
                      std::optional<dgpp::RopeScaling> rope_scaling = std::nullopt,
                      int64_t position_ceiling = 0, int64_t kv_pool_tokens = 0,
                      bool resumable_prefill = false, bool with_dsml = false,
                      std::string default_chat_template_kwargs = "{}",
                      int sse_ping_interval = dgpp::serve::kDefaultSsePingInterval,
                      dgpp::text::DsmlDialect dsml_dialect = dgpp::text::DsmlDialect::kV41,
                      int slots = kSlots, size_t preparation_max_bytes = 1024ull * 1024 * 1024)
      : engine(slots, /*total_blocks=*/100, /*block_tokens=*/4, can_sample),
        frontend(with_markers, with_dsml, dsml_dialect),
        cfg([&] {
          ServiceConfig c;
          c.model_id = "glm-5.3-flash-fp8";
          c.default_max_tokens = 8;
          c.queue_limit = queue_limit;
          c.preparation_max_bytes = preparation_max_bytes;
          c.sampling_defaults = sampling_defaults;
          c.fixed_seed = fixed_seed;
          c.reasoning_in_content = reasoning_in_content;
          c.model_call_text = FakeFrontend::model_call_text;
          engine.resumable_prefill = resumable_prefill;
          c.admission = dgpp::serve::resolve_prefill_policy(admission, engine);
          c.vocab_size = 512;  // the fake's ids are bytes and markers
          c.rope_scaling = rope_scaling;
          c.position_ceiling = position_ceiling;
          c.kv_pool_tokens = kv_pool_tokens;
          c.file_inputs = std::move(file_inputs);
          c.default_chat_template_kwargs = std::move(default_chat_template_kwargs);
          c.sse_ping_interval = sse_ping_interval;
          return c;
        }()),
        service((engine.set_prefix_arena(prefix_slots, 4), cfg), &engine, &frontend, {kFakeEos}),
        http(0, &service, /*max_connections=*/64, "127.0.0.1",
             dgpp::serve::kDefaultHttpMaxBodyBytes,
             std::getenv("DGPP_TEST_STREAM_WAKE") != nullptr) {
    http_loop = std::thread([this] { http.serve(); });
    engine_loop = std::thread([this] {
      while (!stopping.load()) {
        if (gate.load()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        bool more = false;
        try {
          more = service.engine_pass();
        } catch (const std::exception& e) {
          // The app's failure path (the v1 failure semantics): fail the
          // service, leave the loop; the HTTP pump answers everyone.
          service.fail_engine(e.what());
          failed = true;
          stopping = true;
          break;
        }
        if (!more)
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        else if (pass_delay_ms.load() > 0)
          std::this_thread::sleep_for(std::chrono::milliseconds(pass_delay_ms.load()));
      }
    });
  }
  // The app's drain-on-stop (M6 6c), minus the journal: the engine thread
  // stops at a pass boundary, begin_shutdown() flags the live requests and
  // sheds the queue, one more pass retires them, and the HTTP pump answers
  // everything before the server stops.
  int drain(bool stop_http) {
    stopping = true;
    gate = false;
    if (engine_loop.joinable()) engine_loop.join();
    const int interrupted = service.begin_shutdown();
    service.engine_pass();
    for (int i = 0; i < 200 && !service.drained(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if (stop_http) {
      http.stop();
      if (http_loop.joinable()) http_loop.join();
    }
    return interrupted;
  }
  ~ServiceRig() {
    stopping = true;
    http.stop();
    if (http_loop.joinable()) http_loop.join();
    if (engine_loop.joinable()) engine_loop.join();
  }
  ServiceRig(const ServiceRig&) = delete;
  ServiceRig& operator=(const ServiceRig&) = delete;

  uint16_t port() const { return http.port(); }
};

const std::string kModel = "glm-5.3-flash-fp8";

std::string chat_body(const std::string& content, int max_tokens,
                      const std::string& extra = "") {
  return "{\"model\":\"" + kModel +
         "\",\"messages\":[{\"role\":\"user\",\"content\":\"" + content +
         "\"}],\"max_tokens\":" + std::to_string(max_tokens) + extra + "}";
}

// The text the fake model generates for a prompt of `prompt_len` bytes
// over `n` tokens (the same arithmetic as FakeEngine, decoded).
std::string fake_text(size_t prompt_len, int n) {
  std::string out;
  for (int i = 0; i < n; ++i)
    out.push_back(static_cast<char>(fake_token(prompt_len, i)));
  return out;
}

// The double behind `"key":<number>` in a response body, or -1 when the
// key is absent. The timings windows are wall clock, so the checks are of
// their arithmetic, never of their values.
double json_number(const std::string& resp, const std::string& key) {
  const size_t at = resp.find(key);
  return at == std::string::npos
             ? -1
             : std::strtod(resp.c_str() + at + key.size(), nullptr);
}

void post_completion(Client& client, bool chat, const std::string& extra, int tokens = 3) {
  const std::string body =
      chat ? chat_body("abcde", tokens, extra)
           : "{\"model\":\"" + kModel +
                 "\",\"prompt\":\"abcde\",\"max_tokens\":" + std::to_string(tokens) + extra + "}";
  client.send_all(std::string("POST /v1/") + (chat ? "chat/completions" : "completions") +
                  " HTTP/1.1\r\nHost: t\r\nContent-Length: " + std::to_string(body.size()) +
                  "\r\n\r\n" + body);
}

constexpr std::string_view kPingFrame = "e\r\n: keep-alive\n\n\r\n";

DGPP_TEST(serve_ssePing_queuedChoicesAndLegacyCompleteNormally) {
  for (bool chat : {true, false}) {
    ServiceRig rig;
    rig.gate = true;
    Client client(rig.port());
    post_completion(
        client, chat,
        ",\"stream\":true,\"sse_ping_interval\":1,\"stream_options\":{\"include_usage\":true}" +
            std::string(chat ? ",\"n\":3" : ""));
    const auto response = client.read_until(std::string(kPingFrame), 2500);
    const auto ping = response.find(kPingFrame);
    require(ping != std::string::npos, "queued request receives a chunked SSE comment");
    require(response.find(kPingFrame, ping + kPingFrame.size()) == std::string::npos,
            "choices share one ping per interval");
    require(response.find("data: ") == std::string::npos,
            "keep-alives do not send completion chunks before generation");
    require(client.read_until(std::string(kPingFrame), 250).empty(), "no duplicate choice ping");
    require(rig.service.stats().tokens_out == 0, "ping does not count as generated tokens");
    rig.gate = false;
    const auto completed = client.read_until("0\r\n\r\n", 3000);
    require(completed.find("data: [DONE]") != std::string::npos, "stream finishes normally");
    require(completed.find("\"finish_reason\":\"length\"") != std::string::npos,
            "finish reason unchanged");
    require(completed.find(chat ? "\"completion_tokens\":9" : "\"completion_tokens\":3") !=
                std::string::npos,
            "pings do not enter usage");
    require(completed.find(kPingFrame) == std::string::npos, "active output suppresses pings");
    require(client.read_until(std::string(kPingFrame), 1200).empty(), "no ping after DONE");
    // Reusing the same connection must not inherit the previous ping policy.
    post_completion(client, chat, "");
    const auto one_shot = client.read_until("\"usage\"", 2000);
    require(one_shot.find("200 OK") != std::string::npos &&
                one_shot.find(kPingFrame) == std::string::npos,
            "the next non-stream response stays JSON");
  }
}

DGPP_TEST(serve_ssePing_blockedPrefillDoesNotCountAsEngineProgress) {
  ServiceRig rig;
  rig.engine.hold_prefill = true;
  struct Release {
    FakeEngine& engine;
    ~Release() { engine.hold_prefill = false; }
  } release{rig.engine};
  Client client(rig.port());
  post_completion(client, true, ",\"stream\":true,\"sse_ping_interval\":1");
  for (int i = 0; i < 500 && !rig.engine.prefill_entered; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  require(rig.engine.prefill_entered, "prefill is blocked");
  const auto epoch = rig.engine.prefill_monitor()->progress_epoch();
  require(client.read_until(std::string(kPingFrame), 2500).find(kPingFrame) != std::string::npos,
          "ping arrives before synchronous prefill returns");
  require(rig.engine.prefill_monitor()->progress_epoch() == epoch &&
              rig.service.stats().tokens_out == 0,
          "transport activity does not advance the engine or token counters");
  client.hard_close();
  for (int i = 0; i < 500 && rig.service.stats().requests_cancelled == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  require(rig.service.stats().requests_cancelled == 1,
          "pinging request can disconnect during prefill");
}

DGPP_TEST(serve_ssePing_betweenTokensAndDuringActiveOutput) {
  for (const int delay_ms : {1400, 250}) {
    ServiceRig rig;
    rig.pass_delay_ms = delay_ms;
    Client client(rig.port());
    post_completion(client, true, ",\"stream\":true,\"sse_ping_interval\":1", 8);
    const auto response = client.read_until("data: [DONE]", 15000);
    require(response.find("data: [DONE]") != std::string::npos, "decode finishes");
    require((response.find(kPingFrame) != std::string::npos) == (delay_ms > 1000),
            "only gaps in emitted output cause pings");
    if (delay_ms > 1000)
      require(response.find("\"content\":\"" + fake_text(5, 1)) < response.find(kPingFrame),
              "content arrives before the decode-gap ping");
  }
}

DGPP_TEST(serve_ssePing_serverDefaultAndRequestOverride) {
  for (const int server_interval : {1, -1}) {
    ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false, {}, 0, {},
                   std::nullopt, 0, 0, false, false, "{}", server_interval);
    rig.gate = true;
    Client inherited(rig.port()), overridden(rig.port()), one_shot(rig.port());
    post_completion(inherited, true, ",\"stream\":true");
    post_completion(
        overridden, false,
        ",\"stream\":true,\"sse_ping_interval\":" + std::to_string(server_interval == 1 ? -1 : 1));
    post_completion(one_shot, true, "");
    const auto base = inherited.read_until(std::string(kPingFrame), 1300);
    const auto custom =
        overridden.read_until(std::string(kPingFrame), server_interval == 1 ? 300 : 1300);
    require((base.find(kPingFrame) != std::string::npos) == (server_interval == 1),
            "server default honored");
    require((custom.find(kPingFrame) != std::string::npos) == (server_interval == -1),
            "request overrides default");
    require(one_shot.read_until(std::string(kPingFrame), 100).empty(),
            "non-stream requests never ping");
  }
}

DGPP_TEST(serve_ssePing_rejectsInvalidRequestIntervals) {
  ServiceRig rig;
  for (bool chat : {true, false}) {
    for (const char* value :
         {"0", "-2", "true", "null", "\"1\"", "1.5", "1.0", "2147483648", "1e100"}) {
      Client client(rig.port());
      post_completion(client, chat, std::string(",\"stream\":true,\"sse_ping_interval\":") + value);
      const auto response = client.read_until("\"param\":\"sse_ping_interval\"", 1000);
      require(response.find("400 Bad Request") != std::string::npos &&
                  response.find("\"param\":\"sse_ping_interval\"") != std::string::npos,
              "invalid interval rejected by name before admission");
    }
    Client client(rig.port());
    post_completion(client, chat, ",\"sse_ping_interval\":1");
    require(client.read_until("requires stream: true", 1000).find("400 Bad Request") !=
                std::string::npos,
            "explicit interval requires streaming");
  }
  require(rig.service.stats().requests_total == 0, "invalid requests never reach admission");
}

DGPP_TEST(serve_admission_refusesABudgetPastThePositionalCeiling) {
  // GIVEN a 400-token pool past a 12-token positional ceiling (the excess
  // pool seats concurrency, never a longer request),
  ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false, {}, 0, {},
                 std::nullopt, /*position_ceiling=*/12, /*kv_pool_tokens=*/400);
  const auto post = [&](bool chat, int max_tokens, const char* until) {
    Client c(rig.port());
    const std::string budget = ",\"max_tokens\":" + std::to_string(max_tokens) + "}";
    const std::string body =
        chat ? "{\"model\":\"glm-5.3-flash-fp8\",\"messages\":[{\"role\":\"user\",\"content\":\"abcd\"}]" + budget
             : "{\"model\":\"glm-5.3-flash-fp8\",\"prompt\":\"abcd\"" + budget;
    c.send_all(std::string("POST ") + (chat ? "/v1/chat/completions" : "/v1/completions") +
               " HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    return c.read_until(until, 3000);
  };
  for (bool chat : {true, false}) {
    // WHEN a 4-id prompt asks for one token past the ceiling,
    const std::string over = post(chat, 9, "\"code\":");
    // THEN it is refused before admission with the context code, naming
    // the ceiling rather than the pool it would have fit in,
    require(over.find("400 Bad Request") != std::string::npos &&
                over.find("context_length_exceeded") != std::string::npos &&
                over.find("12-token positional ceiling") != std::string::npos,
            "past the ceiling: " + over.substr(0, 400));
    // and a budget that meets the ceiling exactly is served.
    const std::string fits = post(chat, 8, "\"finish_reason\"");
    require(fits.find("200 OK") != std::string::npos, "at the ceiling: " + fits.substr(0, 400));
  }
  require(rig.service.stats().requests_total == 2, "only the fitting requests reach admission");
}

DGPP_TEST(serve_chatNonStream_exactCompletionShape) {
  // GIVEN the service with a 4-byte prompt ("abcd" → 4 ids, no early
  // EOS) and max_tokens 3,
  ServiceRig rig;
  Client c(rig.port());

  // WHEN the chat completion completes,
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(chat_body("abcd", 3).size()) +
             "\r\n\r\n" + chat_body("abcd", 3));
  const std::string resp = c.read_until("usage", 5000);

  // THEN the body is the chat.completion object: the exact generated
  // text, finish_reason "length" (the steps cap), and usage counting
  // prompt 4 / completion 3 / total 7.
  require(resp.find("200 OK") != std::string::npos, "status: " + resp);
  require(resp.find("\"object\":\"chat.completion\"") != std::string::npos,
          "object kind");
  require(resp.find("\"role\":\"assistant\",\"content\":\"" +
                    fake_text(4, 3) + "\"") != std::string::npos,
          "content text: " + resp);
  require(resp.find("\"finish_reason\":\"length\"") != std::string::npos,
          "steps cap → length");
  require(resp.find("\"prompt_tokens\":4,\"completion_tokens\":3,"
                    "\"total_tokens\":7") != std::string::npos,
          "usage arithmetic: " + resp);
  // Response timings count uncached prompt work and exclude the prefill
  // pick from decode rates. Usage continues counting every generated token.
  require(resp.find("\"timings\":{\"prompt_n\":4,\"cache_n\":0,"
                    "\"predicted_n\":3,") != std::string::npos,
          "timings counters: " + resp);
  const double prompt_ms = json_number(resp, "\"prompt_ms\":");
  const double predicted_ms = json_number(resp, "\"predicted_ms\":");
  require(prompt_ms > 0, "prompt_ms measures the admission-to-first-token window");
  require(predicted_ms >= 0, "predicted_ms present");
  require(std::fabs(json_number(resp, "\"prompt_per_token_ms\":") -
                        prompt_ms / 4) <= 1e-6 + 1e-3 * prompt_ms / 4,
          "prompt_per_token_ms divides prompt_ms by prompt_n");
  const double predicted_rate =
      predicted_ms > 0 ? 2 / predicted_ms * 1000 : 0;
  require(std::fabs(json_number(resp, "\"predicted_per_second\":") -
                        predicted_rate) <= 1e-6 + 1e-3 * predicted_rate,
          "predicted_per_second excludes the prefill pick");
}

DGPP_TEST(serve_chatOneTokenLimit_returnsExactlyOneToken) {
  // The prefill pick is completion token one. This boundary used to fall
  // through to the same tick's decode because only step() checked the cap.
  ServiceRig rig;
  Client c(rig.port());
  const std::string body = chat_body("abcd", 1);
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  const std::string resp = c.read_until("usage", 5000);

  require(resp.find("\"role\":\"assistant\",\"content\":\"" +
                    fake_text(4, 1) + "\"") != std::string::npos,
          "max_tokens=1 content: " + resp);
  require(resp.find("\"prompt_tokens\":4,\"completion_tokens\":1,"
                    "\"total_tokens\":5") != std::string::npos,
          "max_tokens=1 usage: " + resp);
  require(resp.find("\"finish_reason\":\"length\"") != std::string::npos,
          "one-token cap finishes by length");
}

DGPP_TEST(serve_chatStream_chunkLifecycleInOrder) {
  // GIVEN a streaming request with include_usage (prompt "abcde" — 5
  // bytes triggers neither EOS rule, so the run goes to the cap),
  ServiceRig rig;
  Client c(rig.port());
  const std::string body =
      chat_body("abcde", 3, ",\"stream\":true,"
                             "\"stream_options\":{\"include_usage\":true}");

  // WHEN the stream completes,
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  const std::string resp = c.read_until("[DONE]", 5000);

  // THEN the lifecycle is exactly OpenAI's: headers, role chunk, the
  // generated text arriving as in-order content deltas (tokens may
  // coalesce into a chunk — the client contract is their
  // concatenation), the final chunk (length), the usage chunk, [DONE].
  require(resp.find("text/event-stream") != std::string::npos,
          "SSE content type");
  const size_t role = resp.find("\"delta\":{\"role\":\"assistant\","
                                "\"content\":\"\"}");
  const size_t final =
      resp.find("\"delta\":{},\"logprobs\":null,\"finish_reason\":\"length\"");
  const size_t usage =
      resp.find("\"choices\":[],\"usage\":{\"prompt_tokens\":5,"
                "\"completion_tokens\":3,\"total_tokens\":8,"
                "\"prompt_tokens_details\":{\"cached_tokens\":0},"
                "\"completion_tokens_details\":{\"reasoning_tokens\":0}},"
                "\"timings\":{\"prompt_n\":5,\"cache_n\":0,"
                "\"predicted_n\":3,");
  require(usage != std::string::npos &&
              resp.find("\"prompt_per_token_ms\"", usage) != std::string::npos &&
              resp.find("\"predicted_per_second\"", usage) != std::string::npos,
          "the usage chunk's timings carry the derived rates");
  const size_t done = resp.find("data: [DONE]");
  require(role != std::string::npos, "role chunk present");
  // Concatenate every content payload in arrival order.
  std::string concatenated;
  size_t pos = 0;
  int content_chunks = 0;
  while ((pos = resp.find("\"content\":\"", pos)) != std::string::npos) {
    const size_t vstart = pos + std::string("\"content\":\"").size();
    const size_t vend = resp.find("\"", vstart);
    require(vend != std::string::npos, "content field terminated");
    // The role chunk's empty content carries no text.
    if (vend > vstart) {
      concatenated.append(resp, vstart, vend - vstart);
      ++content_chunks;
    }
    pos = vend;
  }
  require(content_chunks >= 1, "content deltas present");
  require(concatenated == fake_text(5, 3),
          "concatenated deltas == the generated text: got \"" +
              concatenated + "\" expected \"" + fake_text(5, 3) + "\"");
  require(final != std::string::npos && final > role, "final chunk present");
  require(usage != std::string::npos && usage > final,
          "usage chunk after the final chunk");
  require(done != std::string::npos && done > usage, "[DONE] last");
}

DGPP_TEST(serve_eosMidAnswer_finishReasonStop) {
  // GIVEN a prompt of 3 bytes (len % 4 == 3 → the fake answers EOS as
  // its second token),
  ServiceRig rig;
  Client c(rig.port());

  // WHEN the completion runs to its natural stop,
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(chat_body("abc", 8).size()) +
             "\r\n\r\n" + chat_body("abc", 8));
  const std::string resp = c.read_until("usage", 5000);

  // THEN finish_reason is "stop" (EOS beat the cap), completion tokens
  // count the EOS pick (2), and the EOS id itself contributes no text.
  require(resp.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "EOS → stop: " + resp);
  require(resp.find("\"prompt_tokens\":3,\"completion_tokens\":2,"
                    "\"total_tokens\":5") != std::string::npos,
          "EOS counted as a completion token");
  require(resp.find("\"content\":\"" + fake_text(3, 1) + "\"") !=
              std::string::npos,
          "one text token, then EOS (decoded to nothing)");
}

DGPP_TEST(serve_ignoreEos_runsPastTheStopToTheTokenLimit) {
  // GIVEN the same 3-byte prompt, whose second token is EOS,
  ServiceRig rig;
  Client c(rig.port());

  // WHEN the request asks to ignore it,
  const std::string body = chat_body("abc", 8, ",\"ignore_eos\":true");
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  const std::string resp = c.read_until("usage", 5000);

  // THEN it runs to the cap instead: finish_reason "length", all 8
  // completion tokens counted. The EOS is still drawn and still counted —
  // ignoring it changes when the request retires, not what it samples.
  require(resp.find("\"finish_reason\":\"length\"") != std::string::npos,
          "ignore_eos → the cap, not the stop: " + resp);
  require(resp.find("\"prompt_tokens\":3,\"completion_tokens\":8,"
                    "\"total_tokens\":11") != std::string::npos,
          "every token to the cap is counted: " + resp);
}

DGPP_TEST(serve_ignoreEos_defaultsOffAndRefusesNonBooleans) {
  ServiceRig rig;
  for (const std::string extra : {"", ",\"ignore_eos\":false"}) {
    // Omitted or explicitly false: EOS still retires the request.
    Client c(rig.port());
    const std::string body = chat_body("abc", 8, extra);
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("usage", 5000);
    require(resp.find("\"finish_reason\":\"stop\"") != std::string::npos,
            "the default is unchanged: " + resp);
  }
  for (const std::string path : {"/v1/chat/completions", "/v1/completions"}) {
    for (const std::string value : {"null", "\"yes\"", "1", "[]", "{}"}) {
      // Every non-boolean, including explicit null, is refused by name.
      Client c(rig.port());
      const std::string extra = ",\"ignore_eos\":" + value;
      const std::string body = path == "/v1/chat/completions"
          ? chat_body("abcd", 2, extra)
          : "{\"model\":\"" + kModel +
                "\",\"prompt\":\"abcd\",\"max_tokens\":2" + extra + "}";
      c.send_all("POST " + path + " HTTP/1.1\r\nHost: t\r\n"
                 "Content-Type: application/json\r\nContent-Length: " +
                 std::to_string(body.size()) + "\r\n\r\n" + body);
      const std::string resp = c.read_until("}", 5000);
      require(resp.find("400 Bad Request\r\n") != std::string::npos &&
                  resp.find("\"param\":\"ignore_eos\"") != std::string::npos,
              path + " must reject ignore_eos=" + value + ": " + resp);
    }
  }
}

DGPP_TEST(serve_refusalLadder_openAIErrorObjects) {
  // GIVEN the service,
  ServiceRig rig;

  // THEN every unimplemented knob refuses with the OpenAI error object
  // naming the param — never a silent ignore, never a bare string.
  const auto post_and_expect = [&](const std::string& body, int status,
                                   const std::string& needle) {
    Client c(rig.port());
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_available(800);
    require(resp.find(std::to_string(status) + " ") != std::string::npos,
            "status " + std::to_string(status) + ": " + resp.substr(0, 120));
    require(resp.find("\"error\":{") != std::string::npos,
            "error object shape: " + resp.substr(0, 200));
    require(resp.find(needle) != std::string::npos,
            "needle " + needle + ": " + resp.substr(0, 400));
  };
  // A greedy-only engine refuses stochastic requests by capability; an
  // out-of-range top_p is refused by validation regardless of engine.
  post_and_expect(chat_body("abcd", 3, ",\"temperature\":0.7"), 400,
                  "\"code\":\"sampling_unsupported\"");
  post_and_expect(chat_body("abcd", 3, ",\"top_p\":5"), 400,
                  "\"param\":\"top_p\"");
  post_and_expect(chat_body("abcd", 3, ",\"logit_bias\":{\"1\":2}"), 400,
                  "\"param\":\"logit_bias\"");
  post_and_expect(chat_body("abcd", 3,
                            ",\"tools\":[{\"type\":\"function\"}]"),
                  400, "\"param\":\"tools[0].function.name\"");
  post_and_expect(chat_body("abcd", 3, ",\"user\":123"), 400,
                  "\"param\":\"user\"");
  post_and_expect(
      "{\"model\":\"wrong-model\",\"messages\":[{\"role\":\"user\","
      "\"content\":\"hi\"}]}",
      404, "\"code\":\"model_not_found\"");
  post_and_expect("{not json", 400, "invalid JSON body");
  // Content parts render through the template (6f); a part without a
  // type, a role the template does not know, and tools on a frontend
  // without the markers all refuse by name.
  post_and_expect(
      "{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"user\","
      "\"content\":[{\"text\":\"hi\"}]}]}",
      400, "\"param\":\"messages[0].content[0]\"");
  post_and_expect(
      "{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"unknown\","
      "\"content\":\"hi\"}]}",
      400, "\"param\":\"messages[0].role\"");
  post_and_expect(chat_body("abcd", 3,
                            ",\"tools\":[{\"type\":\"function\","
                            "\"function\":{\"name\":\"f\"}}]"),
                  400, "\"code\":\"tools_unsupported\"");
}

DGPP_TEST(serve_overloadedQueue_503AtTheDoor) {
  // GIVEN a one-deep admission queue and a PAUSED engine (the pending
  // admission cannot drain),
  ServiceRig rig(/*queue_limit=*/1);
  rig.gate = true;

  // WHEN two requests arrive,
  Client first(rig.port());
  first.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
                 "Content-Type: application/json\r\nContent-Length: " +
                 std::to_string(chat_body("abcd", 2).size()) +
                 "\r\n\r\n" + chat_body("abcd", 2));
  // (Non-streaming requests receive NOTHING until they complete — no
  // early bytes to await; the first one just sits pending.)
  for (int i = 0; i < 1000 && rig.service.stats().requests_total == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  require(rig.service.stats().requests_total == 1, "first preparation reaches the held admission queue");
  Client second(rig.port());
  second.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
                  "Content-Type: application/json\r\nContent-Length: " +
                  std::to_string(chat_body("efgh", 2).size()) +
                  "\r\n\r\n" + chat_body("efgh", 2));

  // THEN the second is shed at the door with 503 + the error object
  // (the overload contract), while the first still completes once the
  // engine resumes.
  const std::string shed = second.read_available(800);
  require(shed.find("503") != std::string::npos, "503 at the door: " +
                                                      shed.substr(0, 120));
  require(shed.find("\"code\":\"overloaded\"") != std::string::npos,
          "overload error object");
  Client third(rig.port());
  const auto streaming = chat_body("efgh", 2, ",\"stream\":true");
  third.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: " +
                  std::to_string(streaming.size()) + "\r\n\r\n" + streaming);
  const auto stream_shed = third.read_until("overloaded", 1000);
  require(stream_shed.starts_with("HTTP/1.1 503") && stream_shed.find("text/event-stream") == std::string::npos,
          "streaming overload is rejected before sending successful stream headers");
  rig.gate = false;
  const std::string done = first.read_until("usage", 5000);
  require(done.find("\"finish_reason\":\"length\"") != std::string::npos,
          "the first request completes after the pause: " + done.substr(0, 200));
}

DGPP_TEST(serve_clientDisconnectMidStream_mapsToSchedulerCancel) {
  // GIVEN a paused engine and a streaming request whose connection the
  // client will kill,
  ServiceRig rig;
  rig.gate = true;
  Client c(rig.port());
  const std::string body = chat_body("abcdefgh", 6, ",\"stream\":true");
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  require(c.read_available(500).find("text/event-stream") !=
              std::string::npos,
          "stream headers arrived before the disconnect");

  // WHEN the client vanishes and the engine resumes,
  c.hard_close();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  rig.gate = false;

  // THEN the disconnect became a scheduler cancellation: metrics
  // counts it, and the record settles without any writer touch (the
  // engine runs to a cancelled retire within a couple passes).
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  Client m(rig.port());
  m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string metrics = m.read_until("requests_cancelled", 2000);
  require(metrics.find("\"requests_cancelled\":1") != std::string::npos,
          "the disconnect counted as one cancellation: " +
              metrics.substr(metrics.find("service")));
}

DGPP_TEST(serve_modelsHealthMetrics_theOpsSurface) {
  // GIVEN the service,
  ServiceRig rig;

  // WHEN the operational endpoints are read,
  Client models(rig.port());
  models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string ml = models.read_available(800);
  Client health(rig.port());
  health.send_all("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string hl = health.read_available(800);
  Client metrics(rig.port());
  metrics.send_all("GET /metrics HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string met = metrics.read_available(800);
  Client legacy_metrics(rig.port());
  legacy_metrics.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string legacy_met = legacy_metrics.read_available(800);

  // THEN each answers its documented shape.
  require(ml.find("\"object\":\"list\"") != std::string::npos &&
              ml.find("\"id\":\"" + kModel + "\"") != ml.npos &&
              ml.find("\"object\":\"model\"") != std::string::npos,
          "models list: " + ml.substr(0, 200));
  require(hl.find("\"status\":\"ok\"") != std::string::npos, "health");
  require(met.find("HTTP/1.1 200 OK\r\n") == 0 &&
              met.find("Content-Type: application/json\r\n") != std::string::npos,
          "metrics returns JSON directly: " + met.substr(0, 200));
  require(met.find("\"scheduler\":{") != std::string::npos &&
              met.find("\"service\":{") != std::string::npos,
          "metrics sections: " + met.substr(0, 200));
  const auto first = dgpp::minijson::parse(std::string_view(met).substr(met.find("\r\n\r\n") + 4));
  const auto second = dgpp::minijson::parse(std::string_view(legacy_met).substr(legacy_met.find("\r\n\r\n") + 4));
  for (const char* key : {"skipped_hop_fallback", "skipped_hop_mismatch"})
    require(first.root.at("prefix_cache").at(key).as_int() == 0,
            std::string("idle prefix counter: ") + key);
  for (const char* key : {"service", "prefix_cache", "prefill"})
    require(json_of(first.root.at(key)) == json_of(second.root.at(key)), "metrics aliases agree");
  for (const auto& m : first.root.at("scheduler").members())
    if (m.key != "snapshot_age_ms")
      require(json_of(m.value) == json_of(second.root.at("scheduler").at(m.key)), "scheduler gauges agree");
}

DGPP_TEST(serve_prometheusExposition_countersAndDistributions) {
  // GIVEN the service after one chat completion (prompt 4, three tokens,
  // the steps cap),
  ServiceRig rig;
  {
    Client c(rig.port());
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(chat_body("abcd", 3).size()) + "\r\n\r\n" + chat_body("abcd", 3));
    require(c.read_until("usage", 5000).find("200 OK") != std::string::npos, "the completion ran");
  }

  // WHEN the exposition is read,
  Client m(rig.port());
  m.send_all("GET /metrics/prometheus HTTP/1.1\r\nHost: t\r\n\r\n");
  // The final metric name can arrive before its labels and value. Consume
  // the complete response so TCP fragmentation cannot truncate the checks.
  const std::string r = m.read_response(2000);

  // THEN it is the text format: the route's original unlabeled lines
  // intact, every family declared once, the counters typed and labeled
  // with the model, and each distribution holding the request.
  const std::string model = "model_name=\"" + kModel + "\"";
  const auto has = [&](const std::string& line) { return r.find(line) != std::string::npos; };
  require(r.find("HTTP/1.1 200 OK\r\n") == 0 && has("Content-Type: text/plain; version=0.0.4"),
          "exposition content type: " + r.substr(0, 200));
  for (const char* legacy : {"\nspec_decode_num_draft_tokens_total 0\n", "\nspec_decode_num_accepted_tokens_total 0\n",
                             "\nspec_decode_num_drafts_total 0\n"})
    require(has(legacy), std::string("legacy line kept: ") + legacy);
  require(has("# TYPE dgpp_requests_total counter\n") && has("dgpp_requests_total{" + model + "} 1\n"),
          "requests counter: " + r);
  require(has("dgpp_request_finished_total{" + model + ",reason=\"length\"} 1\n"), "finish reason");
  require(has("dgpp_generation_tokens_total{" + model + "} 3\n"), "generated tokens");
  require(has("dgpp_build_info{" + model + ",version=\"\",git_sha=\"\",world_size=\"1\",admission=\"full\"} 1\n"),
          "build info");
  require(has("dgpp_max_concurrent_requests{" + model + "} 4\n"), "engine slots");
  require(has("dgpp_num_requests_running{" + model + "} 0\n") && has("dgpp_num_requests_waiting{" + model + "} 0\n"),
          "idle occupancy");
  for (const char* h : {"dgpp_e2e_request_latency_seconds", "dgpp_request_queue_time_seconds",
                        "dgpp_request_prefill_time_seconds", "dgpp_request_decode_time_seconds",
                        "dgpp_request_time_per_output_token_seconds", "dgpp_request_prompt_tokens",
                        "dgpp_request_generation_tokens"}) {
    require(has(std::string(h) + "_count{" + model + "} 1\n"), std::string("one observation: ") + h);
    require(has(std::string(h) + "_bucket{" + model + ",le=\"+Inf\"} 1\n"), std::string("+Inf bucket: ") + h);
  }
  require(has("dgpp_time_to_first_token_seconds_count{" + model + ",prefix_cache=\"miss\"} 1\n") &&
              has("dgpp_time_to_first_token_seconds_count{" + model + ",prefix_cache=\"hit\"} 0\n"),
          "TTFT split by attach");
  require(has("dgpp_request_prompt_tokens_bucket{" + model + ",le=\"1\"} 0\n") &&
              has("dgpp_request_prompt_tokens_bucket{" + model + ",le=\"8\"} 1\n") &&
              has("dgpp_request_generation_tokens_sum{" + model + "} 3\n"),
          "size buckets");
  for (const char* family : {"dgpp_time_to_first_token_seconds", "dgpp_inter_token_latency_seconds",
                             "dgpp_decode_step_duration_seconds", "dgpp_spec_decode_depth",
                             "dgpp_decode_batch_replays_by_slots_total", "dgpp_prefix_cache_skipped_no_block_total",
                             "dgpp_prefix_cache_skipped_hop_fallback_total",
                             "dgpp_prefix_cache_skipped_hop_mismatch_total"}) {
    const std::string header = std::string("# TYPE ") + family + " ";
    const size_t first = r.find(header);
    require(first != std::string::npos && r.find(header, first + 1) == std::string::npos,
            std::string("declared exactly once: ") + family);
  }
}

DGPP_TEST(serve_interTokenMetrics_surviveRetirementBeforePassPublication) {
  // The HTTP thread may finish a request while the engine thread is still
  // in its retirement callback. Exercise that ordering deliberately, for
  // one-token replies, scalar decode and several tokens from one MTP pass.
  class BatchEngine : public FakeEngine {
   public:
    explicit BatchEngine(int batch) : FakeEngine(4, 100, 4), batch_(batch) {}
    std::vector<int32_t> step(int req) override {
      std::vector<int32_t> tokens;
      for (int i = 0; i < batch_; ++i) tokens.push_back(FakeEngine::step(req).front());
      return tokens;
    }
   private:
    int batch_;
  };
  struct DrainOnRetire : dgpp::sched::SchedulerObserver {
    GenerationService& service;
    bool retired = false;
    explicit DrainOnRetire(GenerationService& s) : service(s) {}
    void on_token(const std::string&, int64_t, int) override {}
    void on_retire(const std::string&, const dgpp::sched::Scheduler::Result&) override {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!service.drained() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      require(service.drained(), "HTTP removed the record before the engine pass completed");
      retired = true;
    }
  };

  for (const bool stream : {false, true}) {
    for (const auto& [batch, tokens] : {std::pair{1, 1}, std::pair{1, 3}, std::pair{3, 7}}) {
      BatchEngine engine(batch);
      FakeFrontend frontend;
      ServiceConfig cfg;
      cfg.model_id = kModel;
      cfg.vocab_size = 512;
      GenerationService service(cfg, &engine, &frontend, {kFakeEos});
      DrainOnRetire observer(service);
      service.set_audit_observer(&observer);
      HttpServer http(0, &service, 8);
      std::thread http_loop([&] { http.serve(); });
      struct Join {
        HttpServer& http;
        std::thread& loop;
        ~Join() { http.stop(); loop.join(); }
      } join{http, http_loop};
      Client client(http.port());
      post_completion(client, true, stream ? ",\"stream\":true" : "", tokens);
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (service.stats().requests_total == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      require(service.stats().requests_total == 1, "request arrived before the first engine pass");
      const uint64_t expected_gaps = static_cast<uint64_t>((tokens - 1) / batch);
      const int passes = std::max(1, static_cast<int>(expected_gaps));
      for (int pass = 0; pass < passes; ++pass) service.engine_pass();
      require(observer.retired, "request retired in the expected number of passes");
      const std::string response = client.read_until(stream ? "data: [DONE]" : "usage", 2000);
      require(response.find("200 OK") != std::string::npos, "completion still succeeds");
      const auto stats = service.stats();
      require(stats.tokens_out == static_cast<uint64_t>(tokens), "generated token count is unchanged");
      require(stats.itl_s.count() == expected_gaps,
              "one latency observation per batch after the first token, including the retiring batch");
      service.engine_pass();
      require(service.stats().itl_s.count() == expected_gaps, "idle passes do not count the final batch twice");
    }
  }
}

DGPP_TEST(serve_decodeBatchMetrics_retainsLastLaunchWhileIdle) {
  ServiceRig rig;
  for (const bool reported : {false, true}) {
    rig.engine.report_decode_batch = reported;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (rig.service.meters().decode_batch.replays != (reported ? 3 : 0) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(rig.service.meters().decode_batch.replays == (reported ? 3 : 0),
            "engine telemetry reaches the published snapshot");
    for (const char* path : {"/metrics", "/v1/metrics"}) {
      Client client(rig.port());
      client.send_all(std::string("GET ") + path + " HTTP/1.1\r\nHost: t\r\n\r\n");
      const auto response = client.read_available(800);
      const auto parsed =
          dgpp::minijson::parse(std::string_view(response).substr(response.find("\r\n\r\n") + 4));
      const auto& scheduler = parsed.root.at("scheduler");
      require(scheduler.at("active").as_int() == 0 && scheduler.at("queued").as_int() == 0,
              "last launch does not imply current occupancy");
      const auto& batch = scheduler.at("decode_batch");
      for (const auto& [key, value] :
           std::vector<std::pair<std::string, int>>{{"last_slots", 6},
                                                    {"last_active", 5},
                                                    {"last_rows_per_request", 2},
                                                    {"replays", 3},
                                                    {"rows", 29},
                                                    {"padded_rows", 2}})
        require(batch.at(key).as_int() == (reported ? value : 0), "decode batch " + key);
      const auto& histogram = batch.at("replays_by_slots");
      require(histogram.members().size() == 16, "all slot buckets are exposed");
      for (int slots = 1; slots <= 16; ++slots)
        require(histogram.at(std::to_string(slots)).as_int() ==
                    (reported && (slots == 1 || slots == 6 || slots == 16) ? 1 : 0),
                "scalar, batched and zero histogram buckets");
    }
  }
}

DGPP_TEST(serve_specDecodeMetrics_countVariableDepthAndReset) {
  ServiceRig rig;
  struct Case {
    int fixture;
    int64_t rounds, drafted, accepted;
  };
  const Case cases[] = {{0, 0, 0, 0},
                        {3, 10, 24, 13},
                        {1, 1LL << 33, 1LL << 33, 1LL << 32},
                        {8, 8, 36, 28},
                        {0, 0, 0, 0}};
  for (const auto& test : cases) {
    const int fixture = test.fixture;
    rig.engine.mtp_fixture.store(fixture);
    const auto expected = FakeEngine::mtp_counters(fixture);
    for (int i = 0; i < 200 && rig.service.meters().mtp.depth != expected.depth; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(rig.service.meters().mtp.depth == expected.depth, "MTP snapshot published");

    // Both routes expose the same contract, including engines without MTP.
    for (const char* path : {"/metrics", "/v1/metrics"}) {
      Client c(rig.port());
      c.send_all(std::string("GET ") + path + " HTTP/1.1\r\nHost: t\r\n\r\n");
      const auto response = c.read_available(800);
      require(response.find("HTTP/1.1 200 OK\r\n") == 0, "metrics HTTP status");
      const auto body = response.find("\r\n\r\n");
      require(body != std::string::npos, "metrics body present");
      const auto parsed = dgpp::minijson::parse(std::string_view(response).substr(body + 4));
      const auto& spec = parsed.root.at("scheduler").at("spec_decode");
      require(spec.at("depth").as_int() == expected.depth, "configured MTP depth");
      const auto& attempts = spec.at("num_draft_tokens_per_pos_total").items();
      const auto& accepts = spec.at("num_accepted_tokens_per_pos_total").items();
      require(attempts.size() == static_cast<size_t>(expected.depth) &&
                  accepts.size() == attempts.size(),
              "one counter per speculative position");
      for (int p = 0; p < expected.depth; ++p) {
        require(attempts[p].as_int() == static_cast<int64_t>(expected.attempts[p]),
                "per-position attempts");
        require(accepts[p].as_int() == static_cast<int64_t>(expected.accepts[p]),
                "per-position accepts");
      }
      require(spec.at("num_drafts_total").as_int() == test.rounds, "verification rounds");
      require(spec.at("num_draft_tokens_total").as_int() == test.drafted,
              "draft tokens count actual attempts, not rounds times maximum depth");
      require(spec.at("num_accepted_tokens_total").as_int() == test.accepted,
              "accepted draft tokens");
    }
  }
}

DGPP_TEST(serve_legacyCompletions_theTextCompletionObject) {
  // GIVEN the legacy prompt API,
  ServiceRig rig;
  Client c(rig.port());
  const std::string body =
      "{\"model\":\"" + kModel + "\",\"prompt\":\"hello\","
      "\"max_tokens\":2}";

  // WHEN it completes,
  c.send_all("POST /v1/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  const std::string resp = c.read_until("usage", 5000);

  // THEN the body is the text_completion object with the same token
  // arithmetic.
  require(resp.find("\"object\":\"text_completion\"") != std::string::npos,
          "legacy object: " + resp.substr(0, 200));
  require(resp.find("\"text\":\"" + fake_text(5, 2) + "\"") !=
              std::string::npos,
          "legacy text");
  require(resp.find("\"prompt_tokens\":5,\"completion_tokens\":2,"
                    "\"total_tokens\":7") != std::string::npos,
          "legacy usage");
  require(resp.find("\"timings\":{\"prompt_n\":5,\"cache_n\":0,"
                    "\"predicted_n\":2,") != std::string::npos,
          "legacy timings: " + resp);
}

// The checkpoint's defaults for the sampling rigs (generation_config.json:
// temperature 1.0, top_p 0.95, nothing else).
dgpp::sample::Params model_defaults() {
  dgpp::sample::Params p;
  p.temperature = 1.0f;
  p.top_p = 0.95f;
  return p;
}

std::string post_chat(ServiceRig& rig, const std::string& body,
                      const std::string& until = "", int budget_ms = 3000) {
  Client c(rig.port());
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  return until.empty() ? c.read_available(800) : c.read_until(until, budget_ms);
}

void expect_invalid_request(const std::string& resp, const std::string& param) {
  require(resp.find("400 Bad Request\r\n") != std::string::npos,
          "expected 400 for " + param + ": " + resp);
  const size_t body = resp.find("\r\n\r\n");
  require(body != std::string::npos, "complete response headers");
  const auto parsed = dgpp::minijson::parse(std::string_view(resp).substr(body + 4));
  const auto& error = parsed.root.at("error");
  require(error.at("type").as_string() == "invalid_request_error",
          "invalid request error type: " + resp);
  require(error.at("param").as_string() == param, "error names " + param + ": " + resp);
}

DGPP_TEST(serve_json_numbersAndCompleteRequestBodies) {
  ServiceRig rig(8, model_defaults(), true);
  for (bool chat : {false, true}) {
    const auto body = [&](const std::string& extra) {
      return chat ? chat_body("abcd", 2, extra)
                  : "{\"model\":\"" + kModel + "\",\"prompt\":\"abcd\",\"max_tokens\":2" + extra +
                        "}";
    };
    const auto post = [&](const std::string& payload, bool valid = false) {
      Client c(rig.port());
      c.send_all("POST " + std::string(chat ? "/v1/chat/completions" : "/v1/completions") +
                 " HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
                 std::to_string(payload.size()) + "\r\n\r\n" + payload);
      return c.read_until(valid ? "usage" : "\"param\"", 3000);
    };
    const size_t armed = rig.engine.armed().size();
    for (const char* token : {"1e", "1e+", "1.2.3", "1-2", "01", "1.", "1.e2", "1e309"})
      expect_invalid_request(post(body(",\"temperature\":" + std::string(token))), "body");
    for (const char* extra : {",\"x_vendor\":1e+", ",\"x_vendor\":{\"nested\":[01]}"})
      expect_invalid_request(post(body(extra)), "body");
    for (bool stream : {false, true})
      for (const std::string& suffix :
           {std::string("junk"), std::string("{}"), std::string(" true"), std::string("\n[]"),
            std::string(1, '\0'), std::string("\v"), std::string("\f")})
        expect_invalid_request(post(body(stream ? ",\"stream\":true" : "") + suffix), "body");
    expect_invalid_request(post(body(",\"seed\":1e0")), "seed");
    expect_invalid_request(post(body(",\"seed\":9223372036854775808")), "seed");
    require(rig.engine.armed().size() == armed, "invalid JSON never arms the engine");
    for (const char* extra : {"", ",\"temperature\":1e+0", ",\"temperature\":-0.0",
                              ",\"seed\":9223372036854775807", ",\"seed\":-9223372036854775808"})
      require(post(body(extra) + " \t\r\n", true).find("200 OK") != std::string::npos,
              "valid numeric syntax and whitespace still complete after refusals");
    for (const char* number : {"2e0", "2.0", "1e20"}) {
      auto payload = body("");
      const size_t at = payload.find("\"max_tokens\":2") + std::strlen("\"max_tokens\":");
      payload.replace(at, 1, number);
      const auto response = post(payload, std::string_view(number) != "1e20");
      if (std::string_view(number) == "1e20")
        expect_invalid_request(response, "max_tokens");
      else
        require(response.find("200 OK") != std::string::npos, "integral doubles remain accepted");
    }
  }
}

DGPP_TEST(serve_json_fileBodiesValidatedBeforeNormalization) {
  ServiceRig rig(8, model_defaults(), true);
  const std::string body =
      "{\"model\":\"" + kModel +
      R"(","messages":[{"role":"user","content":[{"type":"file","file":{"filename":"input.txt","file_data":"aGVsbG8="}}]}],"max_tokens":2})";
  for (const std::string& suffix :
       {std::string("junk"), std::string("{}"), std::string(" \n[]"), std::string(1, '\0')})
    expect_invalid_request(post_chat(rig, body + suffix, "\"param\""), "body");
  auto malformed = body;
  malformed.insert(malformed.size() - 1, "e");
  expect_invalid_request(post_chat(rig, malformed, "\"param\""), "body");
  require(rig.engine.armed().empty(), "malformed file requests never arm the engine");
  require(post_chat(rig, body + " \t\r\n", "usage").find("200 OK") != std::string::npos,
          "valid padded file request completes");
  require(rig.frontend.last_globals().find("hello") != std::string::npos,
          "file normalization still extracts text");
}

DGPP_TEST(serve_templateLimits_rejectBeforeEncodingAndRecover) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"{{ range(262145)|length }}", "range elements"},
      {"{% macro f() %}{{ f() }}{% endmacro %}{{ f() }}", "render depth"},
      {"{% set n = namespace(s='reject') %}{% for i in range(22) %}"
       "{% set n.s = n.s + n.s %}{% endfor %}", "string bytes"},
  };
  for (const auto& [body, reason] : cases) {
    const auto tpl = dgpp::text::ChatTemplate::compile(
        "{% if messages[0].content == 'reject' %}" + body +
        "{% else %}{{ messages[0].content }}{% endif %}");
    std::atomic<int> encoded{0};
    ServiceRig rig;
    rig.frontend.render_hook = [&](const dgpp::minijson::Value& globals) {
      return tpl.render(dgpp::text::Value::from_minijson(globals));
    };
    rig.frontend.encode_hook = [&](std::string_view) { ++encoded; };
    for (const bool stream : {false, true}) {
      const int before = encoded.load();
      const auto response = post_chat(
          rig, chat_body("reject", 1, stream ? ",\"stream\":true" : ""));
      expect_invalid_request(response, "messages");
      require(response.find("chat-template: line 1: resource limit: " + reason) != std::string::npos,
              "template refusal retains its line and reason: " + response);
      require(response.find("text/event-stream") == std::string::npos,
              "template refusal precedes streaming headers");
      require(encoded.load() == before, "rejected render must not reach tokenization");
      const auto recovered = post_chat(rig, chat_body("abcd", 1), "usage");
      require(recovered.find("200 OK") != std::string::npos,
              "the same template and service recover after refusal: " + recovered);
      require(encoded.load() == before + 1 && !rig.failed.load(),
              "only the valid request reaches tokenization and the engine stays healthy");
    }
  }
}

std::string assistant_history_body(const std::string& messages) {
  return "{\"model\":\"" + kModel + "\",\"max_tokens\":1,\"messages\":["
         "{\"role\":\"user\",\"content\":\"hi\"}," + messages + "]}";
}

std::string assistant_history_globals(ServiceRig& rig, const std::string& messages) {
  const auto response = post_chat(rig, assistant_history_body(messages), "usage");
  require(response.find("200 OK") != std::string::npos,
          "assistant history is accepted: " + response);
  return rig.frontend.last_globals();
}

DGPP_TEST(serve_json_stringToolArgumentsAreCompleteDocuments) {
  ServiceRig rig;
  const auto history = [&](const std::string& arguments) {
    return R"({"role":"assistant","tool_calls":[{"id":"call_1","type":"function",)"
           R"("function":{"name":"f","arguments":)" +
           arguments + "}}]}";
  };
  for (const std::string& input : {std::string(R"({"x":1e+})"), std::string(R"({"x":01})"),
                                   std::string(R"({"x":1.2.3})"), std::string(R"({"x":1}junk)"),
                                   std::string(R"({"x":1}{})"), std::string(R"({"x":1})") + '\0'})
    expect_invalid_request(
        post_chat(
            rig,
            assistant_history_body(history(json_of(dgpp::minijson::Value::make_string(input)))),
            "\"param\""),
        "messages[1].tool_calls[0].function.arguments");
  for (const auto& arguments :
       {std::string(R"({"x":1e0})"),
        json_of(dgpp::minijson::Value::make_string("{\"x\":1e0} \t\r\n"))}) {
    const auto globals = assistant_history_globals(rig, history(arguments));
    const auto parsed = dgpp::minijson::parse(globals);
    require(parsed.root.at("messages")
                    .items()[1]
                    .at("tool_calls")
                    .items()[0]
                    .at("function")
                    .at("arguments")
                    .at("x")
                    .as_double() == 1.0,
            "object and complete string tool arguments agree");
  }
  const auto custom = assistant_history_globals(
      rig, R"({"role":"assistant","tool_calls":[{"id":"call_2","type":"custom",)"
           R"("custom":{"name":"exec","input":"1e+ trailing text"}}]})");
  require(custom.find("1e+ trailing text") != std::string::npos,
          "custom tool input remains raw text");
}

DGPP_TEST(serve_refusalParts_preserveTextAndLaterHistory) {
  ServiceRig rig;
  for (const std::string& text : {std::string(), std::string("No."),
                                  std::string(128, 'r') + " refusé 思考\n\"quoted\"\\tail"}) {
    const std::string messages =
        R"({"role":"assistant","content":[{"type":"refusal","refusal":)" +
        json_of(dgpp::minijson::Value::make_string(text)) +
        R"(}]},{"role":"user","content":"again"},)"
        R"({"role":"assistant","content":[{"type":"text","text":"later","marker":"keep"}]})";
    const auto globals = assistant_history_globals(rig, messages);
    const auto parsed = dgpp::minijson::parse(globals);
    const auto& history = parsed.root.at("messages").items();
    require(history.size() == 4, "all history messages survive normalization");
    const auto& parts = history[1].at("content").items();
    require(parts.size() == 1 && parts[0].at("type").as_string() == "text" &&
                parts[0].at("text").as_string() == text && !parts[0].find("refusal"),
            "refusal parts become text without losing empty, escaped or UTF-8 content");
    const auto& later = history[3].at("content").items();
    require(later.size() == 1 && later[0].at("type").as_string() == "text" &&
                later[0].at("text").as_string() == "later" &&
                later[0].at("marker").as_string() == "keep",
            "ordinary text parts retain their fields after a refusal message");
  }
}

DGPP_TEST(serve_refusalParts_rejectInvalidContent) {
  ServiceRig rig;
  for (const std::string parts :
       {R"([{"type":"refusal"}])", R"([{"type":"refusal","refusal":7}])",
        R"([{"type":"refusal","refusal":"No."},{"type":"text","text":"extra"}])"}) {
    expect_invalid_request(
        post_chat(rig, assistant_history_body(R"({"role":"assistant","content":)" + parts + "}"),
                  "\"error\""),
        "messages[1].content[0]");
  }
  expect_invalid_request(
      post_chat(rig,
                assistant_history_body(
                    R"({"role":"user","content":[{"type":"refusal","refusal":"No."}]})"),
                "\"error\""),
      "messages[1].content[0].type");
}

DGPP_TEST(serve_thinkingParts_preserveOwnedTextAndVisibleParts) {
  ServiceRig rig;
  // Force heap storage and retain the text past the per-message normalization
  // loop. ASan catches using make_string on the local concatenation buffer.
  const std::string thinking = std::string(2048, 'x') + " réfléchi 思考";
  const std::string messages =
      R"({"role":"assistant","content":[{"type":"thinking","thinking":)" +
      json_of(dgpp::minijson::Value::make_string(thinking)) +
      R"(,"signature":"signature_to_drop"},{"type":"text","text":"hello"},)"
      R"({"type":"redacted_thinking","data":"opaque_to_drop"},)"
      R"({"type":"thinking","thinking":""},{"type":"thinking","thinking":"second"},)"
      R"({"type":"text","text":" world"}]},)"
      R"({"role":"user","content":"again"},)"
      R"({"role":"assistant","content":[{"type":"thinking","thinking":"independent"},)"
      R"({"type":"text","text":"next"}]})";
  const auto globals = assistant_history_globals(rig, messages);
  const auto parsed = dgpp::minijson::parse(globals);
  const auto& history = parsed.root.at("messages").items();
  const auto& message = history[1];
  require(message.at("reasoning_content").as_string() == thinking + "\n\nsecond",
          "nonempty thinking parts join in order with their UTF-8 text intact");
  const auto& content = message.at("content").items();
  require(content.size() == 2 && content[0].at("type").as_string() == "text" &&
              content[0].at("text").as_string() == "hello" &&
              content[1].at("type").as_string() == "text" &&
              content[1].at("text").as_string() == " world",
          "visible text parts keep their order and contents");
  require(history[3].at("reasoning_content").as_string() == "independent",
          "each assistant message retains its own reasoning");
  require(globals.find("opaque_to_drop") == std::string::npos &&
              globals.find("signature_to_drop") == std::string::npos,
          "redacted payloads and signatures do not reach the template");
}

DGPP_TEST(serve_thinkingParts_explicitReasoningWinsIncludingEmptyString) {
  ServiceRig rig;
  for (const auto& [field, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {"", "folded"}, {R"(,"reasoning_content":null)", "folded"},
           {R"(,"reasoning_content":"explicit")", "explicit"},
           {R"(,"reasoning_content":"")", ""}}) {
    const auto globals = assistant_history_globals(
        rig, R"({"role":"assistant","content":[{"type":"thinking","thinking":"folded"},)"
             R"({"type":"text","text":"answer"}])" + field + "}");
    const auto parsed = dgpp::minijson::parse(globals);
    const auto& message = parsed.root.at("messages").items()[1];
    require(message.at("reasoning_content").as_string() == expected,
            "explicit reasoning wins; absent or null reasoning uses thinking parts");
    size_t count = 0;
    for (const auto& member : message.members())
      if (member.key == "reasoning_content") ++count;
    require(count == 1, "normalization emits exactly one reasoning_content member");
  }
}

DGPP_TEST(serve_thinkingParts_onlyThinkingHasEmptyVisibleContent) {
  ServiceRig rig;
  for (const std::string parts : {
           R"([{"type":"thinking","thinking":"hmm"}])",
           R"([{"type":"thinking","thinking":""}])",
           R"([{"type":"redacted_thinking","data":"opaque"}])",
           R"([{"type":"thinking","thinking":"hmm"},{"type":"redacted_thinking","data":"opaque"}])"}) {
    const auto globals = assistant_history_globals(
        rig, R"({"role":"assistant","content":)" + parts + "}");
    const auto parsed = dgpp::minijson::parse(globals);
    const auto& message = parsed.root.at("messages").items()[1];
    require(message.at("content").is_string() && message.at("content").as_string().empty(),
            "thinking-only history has an empty visible string");
    const auto* reasoning = message.find("reasoning_content");
    if (parts.find("hmm") != std::string::npos)
      require(reasoning && reasoning->as_string() == "hmm", "thinking text is retained");
    else
      require(!reasoning, "empty or redacted thinking does not invent reasoning text");
  }
}

DGPP_TEST(serve_thinkingParts_toolCallHistoryKeepsReasoningAndArguments) {
  ServiceRig rig;
  const auto globals = assistant_history_globals(
      rig, R"({"role":"assistant","content":[{"type":"thinking","thinking":"use tool"}],)"
           R"("tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather",)"
           R"("arguments":"{\"city\":\"Paris\"}"}}]},)"
           R"({"role":"tool","tool_call_id":"call_1","content":"18C"})");
  const auto parsed = dgpp::minijson::parse(globals);
  const auto& history = parsed.root.at("messages").items();
  const auto& message = history[1];
  require(message.at("content").is_string() && message.at("content").as_string().empty(),
          "a tool call with only thinking has empty visible content");
  require(message.at("reasoning_content").as_string() == "use tool",
          "tool-call reasoning reaches the template");
  const auto& call = message.at("tool_calls").items()[0];
  require(call.at("id").as_string() == "call_1" &&
              call.at("function").at("name").as_string() == "get_weather" &&
              call.at("function").at("arguments").at("city").as_string() == "Paris",
          "tool-call IDs and names survive and string arguments become an object");
  require(history[2].at("tool_call_id").as_string() == "call_1" &&
              history[2].at("content").as_string() == "18C",
          "the matching tool result is preserved");
}

DGPP_TEST(serve_thinkingParts_invalidFieldsAndOtherRolesStillRejected) {
  ServiceRig rig;
  const auto refused = [&](const std::string& messages, const std::string& param) {
    expect_invalid_request(
        post_chat(rig, assistant_history_body(messages), "\"error\""), param);
  };
  for (const std::string value : {"null", "false", "7", "[]", "{}"}) {
    for (const std::string reasoning : {"", R"(,"reasoning_content":"explicit")"}) {
      refused(R"({"role":"assistant","content":[{"type":"thinking","thinking":)" +
                  value + "}]" + reasoning + "}",
              "messages[1].content[0].thinking");
    }
  }
  for (const std::string role : {"user", "system", "developer", "tool"}) {
    for (const std::string kind : {"thinking", "redacted_thinking"}) {
      refused("{\"role\":\"" + role + "\",\"tool_call_id\":\"call_1\",\"content\":["
              "{\"type\":\"" + kind + "\",\"thinking\":\"hmm\"}]}",
              role == "tool" ? "messages[1].content" : "messages[1].content[0].type");
    }
  }
  for (const std::string kind : {"thinking", "redacted_thinking"}) {
    refused(R"({"role":"assistant","content":[{"type":")" + kind +
                R"(","thinking":"hmm","prompt_cache_breakpoint":true}]})",
            "messages[1].content[0].prompt_cache_breakpoint");
  }
  refused(R"({"role":"assistant","content":[{"type":"thinking","thinking":"hmm"},)"
          R"({"type":"audio"}]})", "messages[1].content[1].type");
  refused(R"({"role":"assistant","content":[{"type":"thinking","thinking":"hmm"}],)"
          R"("reasoning_content":123})", "messages[1].reasoning_content");
}

DGPP_TEST(serve_api_nullableFieldsAndTextCapabilities) {
  ServiceRig rig;
  const auto response = post_chat(rig, chat_body("abcd", 2,
      R"(,"max_completion_tokens":null,"stream":null,"stream_options":null,"temperature":null,"top_p":null,"seed":null,"n":null,"logprobs":null,"top_logprobs":null,"reasoning_effort":null,"store":false,"modalities":["text"],"tool_choice":"none","parallel_tool_calls":false,"service_tier":"auto","metadata":{"job":"audit"},"user":"client","safety_identifier":"test")"), "\"metadata\"");
  require(response.find("200 OK") != std::string::npos, "nullable/default text fields accepted: " + response);
  const auto parsed = dgpp::minijson::parse(std::string_view(response).substr(response.find("\r\n\r\n") + 4));
  require(parsed.root.at("service_tier").as_string() == "default", "actual service tier reported");
  require(parsed.root.at("metadata").at("job").as_string() == "audit", "metadata echoed");
}

DGPP_TEST(serve_api_integerBoundsAndUnsupportedParameters) {
  ServiceRig rig;
  for (const auto& [extra, param] : {
      std::pair{R"(,"max_completion_tokens":1.5)", "max_completion_tokens"},
      std::pair{R"(,"max_completion_tokens":2147483648)", "max_completion_tokens"},
      std::pair{R"(,"max_completion_tokens":1e100)", "max_completion_tokens"},
      std::pair{R"(,"seed":9223372036854775808)", "seed"},
      std::pair{R"(,"seed":-9223372036854775809)", "seed"},
      std::pair{R"(,"n":1e100)", "n"},
      std::pair{R"(,"store":true)", "store"},
      std::pair{R"(,"modalities":["audio"])", "modalities"},
      std::pair{R"(,"verbosity":"high")", "verbosity"},
      std::pair{R"(,"prompt_cache_options":{"ttl":"30m"})", "prompt_cache_options"},
      std::pair{R"(,"web_search_options":{})", "web_search_options"},
      std::pair{R"(,"stream_options":{"include_usage":true})", "stream_options"}}) {
    const auto body = "{\"model\":\"" + kModel + R"(","messages":[{"role":"user","content":"abcd"}])" + extra + "}";
    expect_invalid_request(post_chat(rig, body, "\"param\""), param);
  }
  for (const char* seed : {"9223372036854775807", "-9223372036854775808"}) {
    const auto response = post_chat(rig, chat_body("abcd", 2, std::string(",\"seed\":") + seed), "usage");
    require(response.find("200 OK") != std::string::npos, "int64 boundary seed accepted");
  }
}

DGPP_TEST(serve_api_opencodeProviderExtensionsRemainCompatible) {
  ServiceRig rig(8, model_defaults(), true);
  // The request carries the GLM template's native history control.
  rig.frontend.reads_clear_thinking = true;
  const std::string settings = R"(,"seed":42,"temperature":0.7,"top_p":0.95,"min_p":0.05,"presence_penalty":0.2,"repetition_penalty":1.1,"chat_template_kwargs":{"clear_thinking":false})";
  require(post_chat(rig, chat_body("abcd", 2, settings), "usage").find("200 OK") != std::string::npos,
          "baseline request accepted");
  const auto globals = rig.frontend.last_globals();
  const auto baseline = rig.engine.armed().back();
  for (const std::string extension : {
       R"(,"preserveThinking":true)", R"(,"preserveThinking":false)",
       R"(,"preserveThinking":true,"client_extension":{"temperature":100,"store":true})"}) {
    for (bool stream : {false, true}) {
      const auto response = post_chat(rig, chat_body("abcd", 2, settings + extension +
          (stream ? R"(,"stream":true,"stream_options":{"include_usage":true})" : "")),
          stream ? "\r\n0\r\n\r\n" : "usage");
      require(response.starts_with("HTTP/1.1 200 OK") &&
                  response.find("\"completion_tokens\":2") != std::string::npos,
              "OpenCode provider extensions work on both response paths: " + response);
      require(rig.frontend.last_globals() == globals, "unknown options never alter template globals");
      const auto armed = rig.engine.armed().back();
      require(armed.seed == baseline.seed && armed.params.temperature == baseline.params.temperature &&
                  armed.params.top_p == baseline.params.top_p && armed.params.min_p == baseline.params.min_p &&
                  armed.params.presence_penalty == baseline.params.presence_penalty &&
                  armed.params.repetition_penalty == baseline.params.repetition_penalty,
              "provider extensions do not override validated sampling settings");
    }
  }
  for (const auto& [extra, param] : {
       std::pair{R"(,"temperature":100)", "temperature"},
       std::pair{R"(,"store":true)", "store"},
       std::pair{R"(,"web_search_options":{})", "web_search_options"},
       std::pair{R"(,"audio":{"voice":"alloy","format":"wav"})", "audio"}}) {
    expect_invalid_request(post_chat(rig, chat_body("abcd", 2,
        std::string(R"(,"preserveThinking":true)") + extra), "\"param\""), param);
  }
}

DGPP_TEST(serve_api_developerAndUnsupportedMedia) {
  ServiceRig rig;
  const auto response = post_chat(rig, "{\"model\":\"" + kModel +
      R"(","max_tokens":2,"messages":[{"role":"developer","content":[{"type":"text","text":"abcd"}]}]})", "usage");
  require(response.find("200 OK") != std::string::npos, "developer message accepted");
  require(rig.frontend.last_globals().find("\"role\":\"system\"") != std::string::npos,
          "developer instructions reach the checkpoint's system role");
  expect_invalid_request(post_chat(rig, "{\"model\":\"" + kModel +
      R"(","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/image"}}]}]})", "\"param\""),
      "messages[0].content[0].type");
}

DGPP_TEST(serve_api_streamUsageAndObfuscation) {
  ServiceRig rig;
  for (const bool obfuscation : {false, true}) {
    const auto response = post_chat(rig, chat_body("abcd", 3,
        std::string(R"(,"stream":true,"stream_options":{"include_usage":true,"include_obfuscation":)") +
        (obfuscation ? "true}" : "false}")), "\r\n0\r\n\r\n", 5000);
    size_t at = 0;
    int usage_chunks = 0, delta_chunks = 0;
    while ((at = response.find("data: ", at)) != std::string::npos) {
      at += 6;
      const auto end = response.find("\n\n", at);
      const auto payload = response.substr(at, end - at);
      if (payload == "[DONE]") break;
      const auto parsed = dgpp::minijson::parse(payload);
      const auto& chunk = parsed.root;
      require(chunk.at("object").as_string() == "chat.completion.chunk", "stream object");
      if (chunk.at("choices").items().empty()) {
        ++usage_chunks;
        require(chunk.at("usage").at("completion_tokens").as_int() == 3, "final usage");
      } else {
        ++delta_chunks;
        require(chunk.at("usage").is_null(), "non-final usage is null");
        require((chunk.find("obfuscation") != nullptr) == obfuscation, "obfuscation opt-out honored");
        if (obfuscation) require(payload.size() % 128 == 0, "stream payload size normalized");
      }
      at = end;
    }
    require(usage_chunks == 1 && delta_chunks >= 2, "one final usage chunk");
  }
}


DGPP_TEST(serve_auto_prefill_disconnect_releases_slot_before_the_remaining_chunks) {
  for (bool stream : {false, true}) {
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = -1;
    ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false,
                   policy, 0, {}, std::nullopt, 0, 0, true);
    rig.engine.hold_chunk = true;
    struct Release { FakeEngine& engine; ~Release() { engine.hold_chunk = false; } } release{rig.engine};
    Client request(rig.port());
    const auto body = chat_body(std::string(128, 'a'), 8,
                               stream ? ",\"stream\":true" : ",\"stream\":false");
    request.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: " +
                     std::to_string(body.size()) + "\r\n\r\n" + body);
    for (int i = 0; i < 500 && !rig.engine.chunk_entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.engine.chunk_entered, "automatic budget entered resumable prefill");
    request.hard_close();
    for (int i = 0; i < 500 && rig.service.stats().requests_cancelled == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.service.stats().requests_cancelled == 1, "disconnect registered during a chunk");
    rig.engine.hold_chunk = false;
    for (int i = 0; i < 500 && rig.service.meters().terminal == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.service.meters().terminal == 1 && rig.service.meters().pool_blocks_in_use == 0,
            "cancel returns the slot and reservation at the first yield");
    require(rig.engine.chunks_computed == 1, "abandoned prompt never computes a second chunk");
    require(rig.engine.prefill_monitor()->snapshot().empty(), "cancel clears live prefill progress");
    const auto fresh = post_chat(rig, chat_body("abcdefgh", 2), "usage", 2000);
    require(fresh.find("200 OK") != std::string::npos, "fresh request reuses the released slot");
  }
}

DGPP_TEST(serve_disconnect_during_blocked_prefill_counts_before_the_tick_returns) {
  for (bool stream : {false, true}) {
    ServiceRig rig;
    rig.engine.hold_prefill = true;
    struct Release { FakeEngine& engine; ~Release() { engine.hold_prefill = false; } } release{rig.engine};
    Client request(rig.port());
    const auto body = chat_body("abcdefgh", 100, stream ? ",\"stream\":true" : ",\"stream\":false");
    request.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: " +
                     std::to_string(body.size()) + "\r\n\r\n" + body);
    for (int i = 0; i < 500 && !rig.engine.prefill_entered.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.engine.prefill_entered.load(), "prefill entered");
    request.hard_close();
    for (int i = 0; i < 500 && rig.service.stats().requests_cancelled == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.service.stats().requests_cancelled == 1, "disconnect counted before prefill returns");
    Client metrics(rig.port());
    metrics.send_all("GET /metrics HTTP/1.1\r\nHost: t\r\n\r\n");
    const auto response = metrics.read_until("\"remaining_tokens\":4}}", 1000);
    const auto parsed = dgpp::minijson::parse(std::string_view(response).substr(response.find("\r\n\r\n") + 4));
    require(parsed.root.at("scheduler").at("prefilling").as_int() == 1, "prefill still running after cancellation queued");
    require(parsed.root.at("service").at("pending_cancellations").as_int() == 1, "cancel waits for scheduler pass boundary");
    rig.engine.hold_prefill = false;
    for (int i = 0; i < 500 && rig.service.meters().terminal == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.service.meters().terminal == 1, "request retires after prefill returns");
  }
}

DGPP_TEST(serve_metrics_liveDuringBlockedPrefill) {
  ServiceRig rig;
  rig.engine.hold_prefill = true;
  Client request(rig.port());
  const auto body = chat_body("abcdefgh", 2);
  request.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n" + body);
  for (int i = 0; i < 500 && !rig.engine.prefill_entered.load(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  require(rig.engine.prefill_entered.load(), "engine entered synchronous prefill");
  for (const char* path : {"/metrics", "/v1/metrics"}) {
    Client metrics(rig.port());
    metrics.send_all(std::string("GET ") + path + " HTTP/1.1\r\nHost: t\r\n\r\n");
    const auto response = metrics.read_until("\"remaining_tokens\":4}}", 1000);
    const auto parsed = dgpp::minijson::parse(std::string_view(response).substr(response.find("\r\n\r\n") + 4));
    require(parsed.root.at("scheduler").at("prefilling").as_int() == 1, "live prefill gauge");
    require(parsed.root.at("scheduler").at("active").as_int() == 1, "active during prefill");
    const auto& progress = parsed.root.at("prefill");
    require(progress.at("prompt_tokens").as_int() == 8 && progress.at("processed_tokens").as_int() == 4,
            "chunk progress visible before scheduler pass returns");
    require(progress.at("requests").items().size() == 1, "request detail");
  }
  rig.engine.hold_prefill = false;
  require(request.read_until("usage", 3000).find("200 OK") != std::string::npos, "request finishes after release");
  require(rig.engine.prefill_monitor()->snapshot().empty(), "completed prefill removed");
}

DGPP_TEST(serve_chatStream_usageRequiresOptIn) {
  ServiceRig rig;
  for (const std::string options :
       {"", ",\"stream_options\":{}", ",\"stream_options\":{\"include_usage\":false}"}) {
    // Read through the HTTP chunk terminator, not just an early content delta.
    const std::string resp =
        post_chat(rig, chat_body("abcd", 3, ",\"stream\":true" + options), "\r\n0\r\n\r\n", 5000);
    require(resp.find("200 OK\r\n") != std::string::npos && resp.ends_with("\r\n0\r\n\r\n") &&
                resp.find("data: [DONE]\n\n") != std::string::npos,
            "completed stream for options " + options + ": " + resp);
    require(resp.find("\"usage\":{") == std::string::npos,
            "no usage object without opt-in: " + resp);
    require(resp.find("\"choices\":[]") == std::string::npos,
            "no usage-only chunk without opt-in: " + resp);
  }
}

DGPP_TEST(serve_streamOptions_invalidTypesNameTheField) {
  ServiceRig rig;
  for (const auto& [options, param] :
       {std::pair{"false", "stream_options"},
        std::pair{"{\"include_usage\":null}", "stream_options.include_usage"}}) {
    expect_invalid_request(
        post_chat(rig, chat_body("abcd", 3,
                                 ",\"stream\":true,\"stream_options\":" + std::string(options))),
        param);
  }
}

bool same_float(float a, float b) {
  return std::memcmp(&a, &b, sizeof(float)) == 0;
}

DGPP_TEST(serve_sampling_defaultsFillOmittedFieldsAndReachTheEngine) {
  // GIVEN a sampling-capable engine and the checkpoint's defaults,
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true);

  // THEN /v1/models advertises the surface and the exact defaults,
  {
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string ml = models.read_available(800);
    require(ml.find("\"sampling\":{\"available\":true,\"defaults\":{"
                    "\"temperature\":1,\"top_p\":0.95,\"top_k\":0,"
                    "\"min_p\":0,\"repetition_penalty\":1,"
                    "\"frequency_penalty\":0,\"presence_penalty\":0}}") != std::string::npos,
            "models sampling surface: " + ml.substr(0, 400));
  }

  // WHEN a request omits every sampling field, one names a seed and
  // overrides, and one asks for greedy explicitly,
  const std::string r1 = post_chat(rig, chat_body("abcd", 2), "usage");
  const std::string r2 = post_chat(
      rig,
      chat_body("abcd", 2,
                ",\"seed\":42,\"temperature\":0.7,\"top_p\":0.5,"
                "\"presence_penalty\":1.5,\"frequency_penalty\":-0.25,"
                "\"top_k\":40,\"min_p\":0.05,\"repetition_penalty\":1.1"),
      "usage");
  const std::string r3 =
      post_chat(rig, chat_body("abcd", 2, ",\"temperature\":0"), "usage");
  require(r1.find("\"object\":\"chat.completion\"") != std::string::npos &&
              r2.find("\"object\":\"chat.completion\"") != std::string::npos &&
              r3.find("\"object\":\"chat.completion\"") != std::string::npos,
          "all three requests complete");

  // THEN the engine was armed, in order, with the defaults + a drawn seed,
  // the explicit spec + seed 42, and the greedy spec.
  const std::vector<FakeEngine::Armed> armed = rig.engine.armed();
  require(armed.size() == 3, "three slots armed, got " +
                                 std::to_string(armed.size()));
  require(same_float(armed[0].params.temperature, 1.0f) &&
              same_float(armed[0].params.top_p, 0.95f) &&
              armed[0].params.top_k == 0,
          "omitted fields take the model defaults");
  require(same_float(armed[1].params.temperature, 0.7f) &&
              same_float(armed[1].params.top_p, 0.5f) &&
              same_float(armed[1].params.presence_penalty, 1.5f) &&
              same_float(armed[1].params.frequency_penalty, -0.25f) &&
              armed[1].params.top_k == 40 &&
              same_float(armed[1].params.min_p, 0.05f) &&
              same_float(armed[1].params.repetition_penalty, 1.1f) &&
              armed[1].seed == 42,
          "explicit fields override the defaults exactly");
  require(same_float(armed[2].params.temperature, 0.0f),
          "temperature 0 is the greedy spec");
  require(armed[0].seed != armed[2].seed,
          "seedless requests draw distinct seeds");
}

DGPP_TEST(serve_sampling_penaltyDefaultsAndRequestOverrides) {
  // Exercise both HTTP routes and both greedy and stochastic requests.
  for (bool chat : {false, true}) {
    for (float temperature : {0.0f, 0.8f}) {
      const auto deployment = dgpp::serve::parse_cluster_config(
          R"({"model":"m","world_size":1,"engine":{"repetition_penalty":1.25,"frequency_penalty":0.5,"presence_penalty":0.25}})",
          "penalty defaults");
      auto defaults = model_defaults();
      defaults.temperature = temperature;
      defaults.repetition_penalty = *deployment.engine.repetition_penalty;
      defaults.frequency_penalty = *deployment.engine.frequency_penalty;
      defaults.presence_penalty = *deployment.engine.presence_penalty;
      ServiceRig rig(8, defaults, true);
      const std::vector<std::string> overrides{
          "",
          ",\"frequency_penalty\":0",
          ",\"repetition_penalty\":1,\"frequency_penalty\":0,\"presence_penalty\":0",
          ",\"repetition_penalty\":null,\"frequency_penalty\":null,\"presence_penalty\":null",
          ",\"repetition_penalty\":1,\"frequency_penalty\":-0.0,\"presence_penalty\":0",
          ",\"repetition_penalty\":1,\"frequency_penalty\":0,\"presence_penalty\":-0.5"};
      for (const auto& extra : overrides) {
        Client c(rig.port());
        const std::string body =
            chat ? chat_body("abcd", 2, extra)
                 : "{\"model\":\"glm-5.3-flash-fp8\",\"prompt\":\"abcd\",\"max_tokens\":2" + extra +
                       "}";
        c.send_all("POST " + std::string(chat ? "/v1/chat/completions" : "/v1/completions") +
                   " HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n\r\n" + body);
        require(c.read_until("usage", 3000).find("200 OK") != std::string::npos,
                "penalty request completes");
      }
      const auto armed = rig.engine.armed();
      require(armed.size() == overrides.size(), "all penalty requests reached the engine");
      const float expected[][3] = {{1.25f, 0.5f, 0.25f}, {1.25f, 0.0f, 0.25f}, {1.0f, 0.0f, 0.0f},
                                   {1.25f, 0.5f, 0.25f}, {1.0f, -0.0f, 0.0f},  {1.0f, 0.0f, -0.5f}};
      for (size_t i = 0; i < armed.size(); ++i) {
        const auto& p = armed[i].params;
        require(same_float(p.repetition_penalty, expected[i][0]) &&
                    same_float(p.frequency_penalty, expected[i][1]) &&
                    same_float(p.presence_penalty, expected[i][2]) &&
                    same_float(p.temperature, temperature),
                "only explicit request values override deployment defaults");
        require(dgpp::sample::needs_context_penalties(p) == (i != 2),
                "the effective parameters select neutral versus active preparation");
      }
      Client models(rig.port());
      models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
      const auto advertised = models.read_until("presence_penalty", 3000);
      require(
          advertised.find(
              "\"repetition_penalty\":1.25,\"frequency_penalty\":0.5,\"presence_penalty\":0.25") !=
              std::string::npos,
          "model metadata advertises deployment defaults, unchanged by requests");
    }
  }
}

DGPP_TEST(serve_sampling_validationNamesTheField) {
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true);
  const auto refused = [&](const std::string& extra, const std::string& param) {
    const std::string resp = post_chat(rig, chat_body("abcd", 2, extra));
    require(resp.find("400 ") != std::string::npos &&
                resp.find("\"param\":\"" + param + "\"") != std::string::npos,
            "expected a 400 naming " + param + ": " + resp.substr(0, 300));
  };
  refused(",\"temperature\":2.5", "temperature");
  refused(",\"temperature\":\"hot\"", "temperature");
  require(post_chat(rig, chat_body("abcd", 2, ",\"top_p\":0"), "usage").find("200 OK") != std::string::npos,
          "top_p zero is valid and selects the highest-probability token");
  refused(",\"top_p\":-0.1", "top_p");
  refused(",\"top_p\":1.01", "top_p");
  refused(",\"presence_penalty\":2.5", "presence_penalty");
  refused(",\"frequency_penalty\":-3", "frequency_penalty");
  refused(",\"top_k\":1.5", "top_k");
  refused(",\"top_k\":-1", "top_k");
  refused(",\"min_p\":2", "min_p");
  refused(",\"repetition_penalty\":0", "repetition_penalty");
  refused(",\"seed\":1.5", "seed");
  const auto armed = rig.engine.armed();
  require(armed.size() == 1 && armed[0].params.top_k == 1 && armed[0].params.top_p == 1.0f,
          "only the valid top_p zero request reached the engine, as a singleton nucleus");
}

DGPP_TEST(serve_loopGuidance_strengthIsARequestFieldOfAGuidedDeployment) {
  // GIVEN an engine without loop guidance,
  {
    ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(), /*can_sample=*/true);
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    require(models.read_available(800).find("loop_guidance_strength") == std::string::npos,
            "a deployment without loop guidance advertises no strength");
    // THEN a request that asks for it is refused by capability,
    const std::string refused = post_chat(rig, chat_body("abcd", 2, ",\"loop_guidance_strength\":0.3"));
    require(refused.find("400 ") != std::string::npos &&
                refused.find("\"code\":\"loop_guidance_unsupported\"") != std::string::npos &&
                refused.find("\"param\":\"loop_guidance_strength\"") != std::string::npos,
            "guidance refused by capability: " + refused.substr(0, 300));
    // a strength of zero is the model's own output and is served,
    const std::string zero = post_chat(rig, chat_body("abcd", 2, ",\"loop_guidance_strength\":0"), "usage");
    require(zero.find("\"object\":\"chat.completion\"") != std::string::npos, "strength 0 is served");
    // and a field-less request leaves the strength to the deployment.
    const std::string plain = post_chat(rig, chat_body("abcd", 2), "usage");
    require(plain.find("\"object\":\"chat.completion\"") != std::string::npos, "the field-less request is served");
    const auto armed = rig.engine.armed();
    require(armed.size() == 2 && armed[0].params.loop_guidance == 0.0f && armed[1].params.loop_guidance < 0.0f,
            "an explicit zero and an unset strength reach the engine as such");
  }
  // GIVEN an engine with loop guidance and a deployment strength of 0.25,
  g_fake_loop_guidance = true;
  struct Reset {
    ~Reset() { g_fake_loop_guidance = false; }
  } reset;
  dgpp::sample::Params defaults = dgpp::sample::greedy_params();
  defaults.loop_guidance = 0.25f;
  ServiceRig rig(/*queue_limit=*/8, defaults, /*can_sample=*/true);
  Client models(rig.port());
  models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string ml = models.read_available(800);
  require(ml.find("\"loop_guidance_strength\":0.25") != std::string::npos,
          "the deployment's strength is advertised: " + ml.substr(0, 400));
  // THEN a field-less request inherits it, a request's own value replaces
  // it, and zero switches guidance off for that request.
  for (const char* extra : {"", ",\"loop_guidance_strength\":0.5", ",\"loop_guidance_strength\":0"}) {
    const std::string ok = post_chat(rig, chat_body("abcd", 2, extra), "usage");
    require(ok.find("\"object\":\"chat.completion\"") != std::string::npos, std::string("served: ") + extra);
  }
  const auto armed = rig.engine.armed();
  require(armed.size() == 3 && armed[0].params.loop_guidance == 0.25f && armed[1].params.loop_guidance == 0.5f &&
              armed[2].params.loop_guidance == 0.0f,
          "the deployment's strength, a request's own and zero reach the engine");
  // The range is the field's own.
  for (const char* extra : {",\"loop_guidance_strength\":2.5", ",\"loop_guidance_strength\":-0.1",
                            ",\"loop_guidance_strength\":\"high\""}) {
    const std::string resp = post_chat(rig, chat_body("abcd", 2, extra));
    require(resp.find("400 ") != std::string::npos &&
                resp.find("\"param\":\"loop_guidance_strength\"") != std::string::npos,
            std::string("expected a 400 naming loop_guidance_strength: ") + resp.substr(0, 300));
  }
}

DGPP_TEST(serve_fuzz_loopGuidanceStrengthNeverBreaksARequest) {
  // Random values in the request's loop_guidance_strength, beside random
  // valid sampling fields: a finite number in [0, 2] reaches the engine as
  // sent, an absent or null field as the deployment's strength, and every
  // other value is a 400 that names the field. The server answers every one.
  g_fake_loop_guidance = true;
  struct Reset {
    ~Reset() { g_fake_loop_guidance = false; }
  } reset;
  dgpp::sample::Params defaults = dgpp::sample::greedy_params();
  defaults.loop_guidance = 0.25f;
  ServiceRig rig(/*queue_limit=*/8, defaults, /*can_sample=*/true);
  std::mt19937_64 rng(20261125);
  struct Case {
    std::string json;  // the field's value as written; empty: no field
    bool ok;
    float want;        // the strength the engine must see
  };
  const std::vector<Case> fixed = {
      {"", true, 0.25f},          {"null", true, 0.25f},     {"0", true, 0.0f},        {"-0.0", true, 0.0f},
      {"2", true, 2.0f},          {"2.0", true, 2.0f},       {"1e-9", true, 1e-9f},    {"0.30000000000000004", true, 0.3f},
      {"2.0000001", false, 0.0f}, {"-1e-9", false, 0.0f},    {"-1", false, 0.0f},      {"1e300", false, 0.0f},
      {"\"0.3\"", false, 0.0f},   {"true", false, 0.0f},     {"false", false, 0.0f},   {"[0.3]", false, 0.0f},
      {"{\"s\":0.3}", false, 0.0f}, {"\"\"", false, 0.0f},   {"[]", false, 0.0f},      {"{}", false, 0.0f},
  };
  int accepted = 0, refused = 0;
  for (int i = 0; i < 240; ++i) {
    Case c;
    if (i < static_cast<int>(fixed.size())) {
      c = fixed[static_cast<size_t>(i)];
    } else {
      // A random number around the range's edges and inside it.
      const double u = static_cast<double>(rng() >> 11) / 9007199254740992.0;
      const double value = (rng() & 1) ? u * 2.0 : (u - 0.5) * 8.0;
      char text[64];
      std::snprintf(text, sizeof text, "%.17g", value);
      c.json = text;
      c.ok = value >= 0.0 && value <= 2.0;
      c.want = static_cast<float>(value);
    }
    std::string extra;
    if (!c.json.empty()) extra += ",\"loop_guidance_strength\":" + c.json;
    // Valid fields beside it, in a random subset.
    const uint64_t pick = rng();
    if (pick & 1) extra += ",\"temperature\":0.7,\"seed\":" + std::to_string(rng() % 100000);
    if (pick & 2) extra += ",\"top_k\":40";
    if (pick & 4) extra += ",\"repetition_penalty\":1.1";
    if (pick & 8) extra += ",\"presence_penalty\":0.5";
    const size_t before = rig.engine.armed().size();
    const std::string resp = post_chat(rig, chat_body("abcd", 2, extra), c.ok ? "usage" : "\"param\"");
    if (c.ok) {
      require(resp.find("\"object\":\"chat.completion\"") != std::string::npos,
              "fuzz: a valid strength was not served: " + c.json + " -> " + resp.substr(0, 200));
      const auto armed = rig.engine.armed();
      require(armed.size() == before + 1 && armed.back().params.loop_guidance == c.want,
              "fuzz: the engine did not see the strength " + c.json);
      ++accepted;
    } else {
      require(resp.find("400 ") != std::string::npos &&
                  resp.find("\"param\":\"loop_guidance_strength\"") != std::string::npos,
              "fuzz: expected a 400 naming loop_guidance_strength for " + c.json + ": " + resp.substr(0, 200));
      require(rig.engine.armed().size() == before, "fuzz: a refused strength reached the engine: " + c.json);
      ++refused;
    }
  }
  require(accepted > 60 && refused > 60, "fuzz: both verdicts were exercised");
  const std::string after = post_chat(rig, chat_body("abcd", 2), "usage");
  require(after.find("\"object\":\"chat.completion\"") != std::string::npos, "after the fuzz a completion still answers");
}

DGPP_TEST(serve_sampling_greedyEngineCollapsesDefaultsLoudly) {
  // GIVEN the checkpoint's stochastic defaults but an engine that cannot
  // sample (today's graph engine),
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/false);

  // THEN the served defaults are greedy and say so,
  Client models(rig.port());
  models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string ml = models.read_available(800);
  require(ml.find("\"sampling\":{\"available\":false,\"defaults\":{"
                  "\"temperature\":0,") != std::string::npos,
          "collapsed defaults: " + ml.substr(0, 400));
  // a field-less request is served (greedy),
  const std::string ok = post_chat(rig, chat_body("abcd", 2), "usage");
  require(ok.find("\"object\":\"chat.completion\"") != std::string::npos,
          "the greedy default is served");
  // and an explicit stochastic request is refused by capability.
  const std::string refused =
      post_chat(rig, chat_body("abcd", 2, ",\"temperature\":1"));
  require(refused.find("\"code\":\"sampling_unsupported\"") !=
              std::string::npos,
          "stochastic request refused: " + refused.substr(0, 300));
}

DGPP_TEST(serve_sampling_fixedSeedAppliesToSeedlessRequests) {
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true,
                 /*fixed_seed=*/uint64_t{777});
  (void)post_chat(rig, chat_body("abcd", 2), "usage");
  (void)post_chat(rig, chat_body("abcd", 2, ",\"seed\":5"), "usage");
  const std::vector<FakeEngine::Armed> armed = rig.engine.armed();
  require(armed.size() == 2 && armed[0].seed == 777 && armed[1].seed == 5,
          "the fixed seed fills seedless requests; explicit seeds win");
}

DGPP_TEST(serve_logprobs_openAIShapesOnEveryRoute) {
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true);
  // Non-stream chat: the content array with one entry per token, each with
  // the token text, its bytes and top_logprobs.
  const std::string one =
      post_chat(rig, chat_body("abcd", 3, ",\"logprobs\":true,\"top_logprobs\":2"),
                "usage");
  require(one.find("\"logprobs\":{\"content\":[{\"token\":") != std::string::npos,
          "chat logprobs content: " + one.substr(0, 400));
  require(one.find("\"logprob\":-0.25,\"bytes\":[") != std::string::npos,
          "the first token's logprob and bytes: " + one.substr(0, 600));
  require(one.find("\"top_logprobs\":[{\"token\":") != std::string::npos,
          "top_logprobs entries");
  {
    size_t count = 0, pos = 0;
    while ((pos = one.find("\"bytes\":[", pos)) != std::string::npos) {
      ++count;
      pos += 8;
    }
    // 3 tokens, each with 2 alternatives: 9 bytes arrays.
    require(count == 9, "three entries with two alternatives each, got " +
                            std::to_string(count));
  }
  // Streaming chat: content chunks carry the entries since the last one.
  {
    Client c(rig.port());
    const std::string body =
        chat_body("abcd", 3, ",\"stream\":true,\"logprobs\":true");
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("[DONE]", 5000);
    require(resp.find("\"logprobs\":{\"content\":[{\"token\":") != std::string::npos,
            "streamed logprobs: " + resp.substr(0, 400));
    require(resp.find("\"top_logprobs\":[]") != std::string::npos,
            "logprobs without top_logprobs report empty alternatives");
  }
  // Legacy completions: the tokens/token_logprobs/top_logprobs/text_offset
  // object.
  {
    Client c(rig.port());
    const std::string body =
        "{\"model\":\"" + kModel + "\",\"prompt\":\"hello\",\"max_tokens\":2,"
        "\"logprobs\":1}";
    c.send_all("POST /v1/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("usage", 5000);
    require(resp.find("\"logprobs\":{\"tokens\":[") != std::string::npos &&
                resp.find("\"token_logprobs\":[-0.25,-0.5]") != std::string::npos &&
                resp.find("\"text_offset\":[0,1]") != std::string::npos,
            "legacy logprobs object: " + resp.substr(0, 500));
  }
  // Refusals name the field.
  const std::string no_flag =
      post_chat(rig, chat_body("abcd", 2, ",\"top_logprobs\":2"));
  require(no_flag.find("\"param\":\"top_logprobs\"") != std::string::npos,
          "top_logprobs without logprobs");
  const std::string too_many =
      post_chat(rig, chat_body("abcd", 2, ",\"logprobs\":true,\"top_logprobs\":25"));
  require(too_many.find("\"param\":\"top_logprobs\"") != std::string::npos,
          "top_logprobs above 20");
  ServiceRig greedy_rig(/*queue_limit=*/8);
  const std::string unsupported =
      post_chat(greedy_rig, chat_body("abcd", 2, ",\"logprobs\":true"));
  require(unsupported.find("\"code\":\"logprobs_unsupported\"") != std::string::npos,
          "an engine without logprobs refuses");
}


// ---- M6 6f: tools and reasoning ------------------------------------------

std::string post_until_usage(ServiceRig& rig, const std::string& body) {
  return post_chat(rig, body, "usage", 5000);
}

std::vector<int32_t> script_of(const ServiceRig& rig, const std::string& text,
                               bool eos = true) {
  std::vector<int32_t> out;
  for (const int64_t id : rig.frontend.encode_text(text))
    out.push_back(static_cast<int32_t>(id));
  if (eos) out.push_back(kFakeEos);
  return out;
}

const std::string kWeatherTools =
    ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
    "\"description\":\"Weather\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":"
    "\"integer\"}},\"required\":[\"city\"]}}}]";

DGPP_TEST(serve_logprobs_visibleContentOnly) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, true);
  for (const auto& [turn, expected, extra] : {
       std::tuple{std::string("Think</think>OK<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>"),
                  std::string("OK"), std::string("")},
       std::tuple{std::string("Think</think>OKSTOPafter"), std::string("OK"), std::string(",\"stop\":\"STOP\"")},
       std::tuple{std::string("Think</think>OK<tool_call>broken"), std::string("OK<tool_call>broken"), std::string("")},
       std::tuple{std::string("Think</think>OKST"), std::string("OKST"), std::string(",\"stop\":\"STOP\"")}}) {
    for (bool stream : {false, true}) {
      rig.engine.script(5, script_of(rig, turn));
      const auto response = post_chat(rig, chat_body("abcd", 100,
          ",\"logprobs\":true" + extra + (stream ? ",\"stream\":true" : "")),
          stream ? "\r\n0\r\n\r\n" : "usage", 5000);
      std::string tokens, content;
      const auto inspect = [&](const dgpp::minijson::Value& choice) {
        const auto& msg = choice.at(stream ? "delta" : "message");
        if (const auto* text = msg.find("content"); text && text->is_string()) content += text->as_string();
        const auto& lp = choice.at("logprobs");
        if (!lp.is_null()) {
          require(lp.at("refusal").is_null(), "required refusal logprobs field");
          for (const auto& token : lp.at("content").items()) tokens += token.at("token").as_string();
        }
      };
      if (stream) {
        size_t at = 0;
        while ((at = response.find("data: ", at)) != std::string::npos) {
          at += 6;
          const auto end = response.find("\n\n", at);
          const auto payload = response.substr(at, end - at);
          if (payload == "[DONE]") break;
          const auto parsed = dgpp::minijson::parse(payload);
          for (const auto& choice : parsed.root.at("choices").items()) inspect(choice);
          at = end;
        }
      } else {
        const auto parsed = dgpp::minijson::parse(std::string_view(response).substr(response.find("\r\n\r\n") + 4));
        inspect(parsed.root.at("choices").items()[0]);
      }
      require(content == expected && tokens == expected,
              "visible tokens only, including buffered tails: content=" + content + " logprobs=" + tokens);
    }
  }
}

DGPP_TEST(serve_metrics_requestCountsDoNotCountChoices) {
  ServiceRig rig;
  (void)post_chat(rig, chat_body("abcd", 2, ",\"n\":3"), "usage");
  require(rig.service.stats().requests_total == 1, "n=3 is one HTTP request");
  (void)post_chat(rig, chat_body("abcd", 2, ",\"store\":true"), "unsupported_parameter");
  require(rig.service.stats().rejects_bad == 1, "bad request counter records the refusal");
}

DGPP_TEST(serve_api_allowedToolsAndToolTextParts) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, true);
  const std::string tools = R"(,"tools":[{"type":"function","function":{"name":"first"}},{"type":"function","function":{"name":"second"}}])";
  const std::string choice = R"(,"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"second"}}]}})";
  (void)post_chat(rig, chat_body("abcd", 2, tools + choice), "usage");
  const auto grammars = rig.engine.grammars();
  require(grammars.size() == 1 && grammars[0].mode == dgpp::text::GrammarSpec::Mode::kRequired &&
              grammars[0].tools.size() == 1 && grammars[0].tools[0].name == "second",
          "only allowed function reaches the decoding constraint");
  const std::string body = "{\"model\":\"" + kModel +
      R"(","max_tokens":2,"messages":[{"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"ab"},{"type":"text","text":"cd"}]}]})";
  require(post_chat(rig, body, "usage").find("200 OK") != std::string::npos, "standard tool text parts accepted");
  require(rig.frontend.last_globals().find(R"("content":"abcd")") != std::string::npos,
          "tool text parts retain their order through template normalization");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2,
      R"(,"tools":[{"type":"function","function":{"name":"bad name"}}])")), "tools[0].function.name");
}

// Concatenates every `"<field>":"..."` payload in arrival order (the SSE
// delta contract: clients concatenate fragments).
std::string concat_field(const std::string& resp, const std::string& field) {
  std::string out;
  const std::string needle = "\"" + field + "\":\"";
  size_t pos = 0;
  while ((pos = resp.find(needle, pos)) != std::string::npos) {
    const size_t vstart = pos + needle.size();
    size_t vend = vstart;
    while (vend < resp.size() && resp[vend] != '"') vend += resp[vend] == '\\' ? 2 : 1;
    out.append(resp, vstart, vend - vstart);
    pos = vend;
  }
  return out;
}

DGPP_TEST(serve_tools_renderOnlyTheOpenAIToolFields) {
  // GIVEN a frontend with the template's markers (tool calls available),
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  // WHEN a client sends tools carrying fields outside the OpenAI tool schema
  // -- a per-function `response` schema (the Berkeley Function Calling
  // Leaderboard's OpenAI handler sends one for 161 of its 162 multi-turn
  // functions) and a
  // vendor key on the tool object --
  const std::string tools =
      ",\"tools\":[{\"type\":\"function\",\"x_vendor\":{\"id\":7},\"function\":{"
      "\"name\":\"get_weather\",\"description\":\"Weather\",\"strict\":false,"
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
      "\"required\":[\"city\"]},"
      "\"response\":{\"type\":\"object\",\"properties\":{\"temp_c_marker\":{\"type\":\"number\"}}}}}]";
  (void)post_until_usage(rig, chat_body("abcd", 2, tools));
  const std::string g = rig.frontend.last_globals();
  // THEN the template sees type and function.{name, description, parameters,
  // strict} -- what SGLang and vLLM render after parsing tools into the
  // OpenAI model -- and nothing else.
  require(g.find("\"name\":\"get_weather\"") != std::string::npos &&
              g.find("\"description\":\"Weather\"") != std::string::npos &&
              g.find("\"city\"") != std::string::npos && g.find("\"strict\":false") != std::string::npos,
          "the OpenAI tool fields reach the template: " + g);
  require(g.find("temp_c_marker") == std::string::npos && g.find("\"response\"") == std::string::npos,
          "a function's response schema is not rendered: " + g);
  require(g.find("x_vendor") == std::string::npos, "unknown tool-level keys are not rendered: " + g);
}

DGPP_TEST(serve_tools_preserveFlatDefinitionsWhileFiltering) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true);
  // Flat definitions are accepted with or without an explicit tool type.
  // Keep their shape and member order, including arbitrary schema properties.
  const std::string fields =
      R"("strict":true,"name":"lookup","description":"Lookup","parameters":{"type":"object","properties":{"response":{"type":"string"},"namespace":{"type":"string"}}})";
  for (const std::string& type : {std::string{}, std::string{R"("type":"function",)"}}) {
    const std::string expected = "[{" + type + fields + "}]";
    const std::string tools =
        ",\"tools\":[{" + type + fields +
        R"(,"response":{"response_schema_marker":true},"x_vendor":7,"namespace":"unused"}])";
    const auto response = post_until_usage(rig, chat_body("abcd", 2, tools));
    require(response.find("200 OK") != std::string::npos, "flat tools accepted: " + response);
    const std::string globals = rig.frontend.last_globals();
    const auto parsed = dgpp::minijson::parse(globals);
    require(json_of(parsed.root.at("tools")) == expected,
            "flat tool fields and order preserved, extras removed: " + globals);
    // Use the real renderer too: erasing a flat definition previously made
    // DeepSeek reject it for a missing function name.
    require(dgpp::text::Dsv41Prompt::render(parsed.root).find("\"name\": \"lookup\"") !=
                std::string::npos,
            "flat definitions remain renderable by DeepSeek");
  }
}

DGPP_TEST(serve_tools_dsmlNamespacesMatchRenderedAndConstrainedNames) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true, false, {}, 0, {},
                 std::nullopt, 0, 0, /*resumable_prefill=*/false, /*with_dsml=*/true);
  const std::string ns = R"("namespace":{"name":"search","description":"Search tools"})";
  const std::string fields =
      R"("name":"lookup","description":"Lookup","parameters":{"type":"object","properties":{}},"response":{"response_schema_marker":true})";
  size_t expected_grammars = 0;
  // The renderer accepts namespaces on the wrapper, the function or a flat
  // definition. All three must retain their descriptions and qualified names.
  for (const std::string& tool :
       {"{\"type\":\"function\"," + ns + ",\"function\":{" + fields + "}}",
        "{\"type\":\"function\",\"function\":{" + ns + "," + fields + "}}",
        "{" + ns + "," + fields + "}"}) {
    for (
        const std::string& choice :
        {std::string{R"(,"tool_choice":"required")"},
         std::string{R"(,"tool_choice":{"type":"function","function":{"name":"lookup"}})"},
         std::string{
             R"(,"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"lookup"}}]}})"}}) {
      const auto response =
          post_until_usage(rig, chat_body("abcd", 2, ",\"tools\":[" + tool + "]" + choice));
      require(response.find("200 OK") != std::string::npos,
              "namespaced tools accepted: " + response);
      const std::string globals = rig.frontend.last_globals();
      const auto parsed = dgpp::minijson::parse(globals);
      const std::string prompt = dgpp::text::Dsv41Prompt::render(parsed.root);
      const auto grammars = rig.engine.grammars();
      require(grammars.size() == ++expected_grammars, "each request installs a constraint");
      const auto& grammar = grammars.back();
      require(grammar.tools.size() == 1 && grammar.tools[0].name == "search::lookup",
              "the grammar retains the qualified tool name");
      require(prompt.find("\"name\": \"" + grammar.tools[0].name + "\"") != std::string::npos,
              "rendered tool name must agree with the decoding constraint: " + prompt);
      if (grammar.mode == dgpp::text::GrammarSpec::Mode::kNamed)
        require(grammar.named == grammar.tools[0].name,
                "named choice uses the same qualified name");
      require(prompt.find("Search tools\\nLookup") != std::string::npos,
              "the namespace description reaches the model: " + prompt);
      require(globals.find("response_schema_marker") == std::string::npos,
              "DeepSeek still drops unrelated tool fields: " + globals);
    }
  }
}

// The DeepSeek-V4 dialect of DSML has no tool namespaces: a `namespace`
// field is unrelated metadata there (dropped like any other), the grammar
// names the function as given, and the rendered schema agrees with it.
DGPP_TEST(serve_tools_dsmlV4DialectHasNoNamespaces) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true, false, {}, 0, {},
                 std::nullopt, 0, 0, /*resumable_prefill=*/false, /*with_dsml=*/true, "{}",
                 dgpp::serve::kDefaultSsePingInterval, dgpp::text::DsmlDialect::kV4);
  const std::string ns = R"("namespace":{"name":"search","description":"Search tools"})";
  const std::string fields =
      R"("name":"lookup","description":"Lookup","parameters":{"type":"object","properties":{}},"response":{"response_schema_marker":true})";
  size_t expected_grammars = 0;
  for (const std::string& tool :
       {"{\"type\":\"function\"," + ns + ",\"function\":{" + fields + "}}",
        "{\"type\":\"function\",\"function\":{" + ns + "," + fields + "}}",
        "{" + ns + "," + fields + "}",
        "{\"type\":\"function\",\"function\":{" + fields + "}}"}) {
    for (const std::string& choice :
         {std::string{R"(,"tool_choice":"required")"},
          std::string{R"(,"tool_choice":{"type":"function","function":{"name":"lookup"}})"}}) {
      const auto response =
          post_until_usage(rig, chat_body("abcd", 2, ",\"tools\":[" + tool + "]" + choice));
      require(response.find("200 OK") != std::string::npos, "tools accepted: " + response);
      const std::string globals = rig.frontend.last_globals();
      require(globals.find("namespace") == std::string::npos && globals.find("response_schema_marker") == std::string::npos,
              "the V4 dialect drops namespaces with the other unrelated tool fields: " + globals);
      const auto parsed = dgpp::minijson::parse(globals);
      const std::string prompt = dgpp::text::Dsv4Prompt::render(parsed.root);
      const auto grammars = rig.engine.grammars();
      require(grammars.size() == ++expected_grammars, "each request installs a constraint");
      const auto& grammar = grammars.back();
      require(grammar.tools.size() == 1 && grammar.tools[0].name == "lookup", "the grammar names the function as given");
      if (grammar.mode == dgpp::text::GrammarSpec::Mode::kNamed)
        require(grammar.named == "lookup", "a named choice names the same function");
      require(prompt.find("{\"name\": \"lookup\", \"description\": \"Lookup\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}") !=
                  std::string::npos,
              "the rendered schema is the function as given, agreeing with the constraint: " + prompt);
      require(prompt.find("<｜DSML｜tool_calls>") != std::string::npos && prompt.find("<｜DSML｜ calls>") == std::string::npos,
              "the tools block teaches the V4 spelling");
    }
  }
}

DGPP_TEST(serve_tools_requestSideRendersThroughTheTemplateAndRefusesByName) {
  // GIVEN a frontend with the template's markers (tool calls available),
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  {
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string ml = models.read_available(800);
    require(ml.find("\"tools\":{\"available\":true,\"constrained\":false},"
                    "\"response_format\":{\"json_object\":false,\"json_schema\":false},"
                    "\"reasoning\":{\"in_content\":false,\"effort_mapping\":") != std::string::npos,
            "models advertise the tool surface (no masks on a greedy engine): " +
                ml.substr(0, 400));
  }

  // WHEN requests carry tools and template knobs, THEN the template sees
  // exactly what OpenAI semantics prescribe.
  (void)post_until_usage(rig, chat_body("abcd", 2, kWeatherTools));
  std::string g = rig.frontend.last_globals();
  require(g.find("\"tools\":[{\"type\":\"function\",\"function\":{\"name\":"
                 "\"get_weather\"") != std::string::npos,
          "tools reach the template (tool_choice auto): " + g);
  require(g.find("\"messages\":[{\"role\":\"user\",\"content\":\"abcd\"}]") !=
              std::string::npos,
          "messages pass through: " + g);

  (void)post_until_usage(
      rig, chat_body("abcd", 2, kWeatherTools + ",\"tool_choice\":\"none\""));
  g = rig.frontend.last_globals();
  require(g.find("\"tools\"") == std::string::npos,
          "tool_choice none omits the tools from the render: " + g);

  // The history-thinking knob reaches a template that reads it, verbatim in
  // this spelling (the GLM/DeepSeek one). It goes back
  // off below because the refusals at the end of this test need a template
  // with no such knob.
  rig.frontend.reads_clear_thinking = true;
  (void)post_until_usage(
      rig, chat_body("abcd", 2,
                     ",\"reasoning_effort\":\"low\",\"chat_template_kwargs\":"
                     "{\"clear_thinking\":false}"));
  rig.frontend.reads_clear_thinking = false;
  g = rig.frontend.last_globals();
  require(g.find("\"reasoning_effort\":\"low\"") != std::string::npos &&
              g.find("\"clear_thinking\":false") != std::string::npos,
          "reasoning_effort and chat_template_kwargs render: " + g);
  for (const std::string& extra : {
           std::string(",\"reasoning_effort\":\"xhigh\""),
           std::string(",\"chat_template_kwargs\":{\"reasoning_effort\":\"xhigh\"}")}) {
    (void)post_until_usage(rig, chat_body("abcd", 2, extra));
    require(rig.frontend.last_globals().find("\"reasoning_effort\":\"xhigh\"") != std::string::npos,
            "xhigh reaches the template through either API spelling");
  }

  // The assistant tool_calls wire form (arguments as a JSON string) is
  // parsed into the mapping the template iterates; a null assistant
  // content becomes ""; tool messages pass with their tool_call_id, in
  // both content forms.
  const std::string conversation =
      "{\"model\":\"" + kModel + "\",\"max_tokens\":2,\"messages\":["
      "{\"role\":\"user\",\"content\":\"hi\"},"
      "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":"
      "\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"arguments\":\"{\\\"city\\\": \\\"Paris\\\", \\\"days\\\": 2}\"}}]},"
      "{\"role\":\"tool\",\"content\":\"18C\",\"tool_call_id\":\"call_1\"},"
      "{\"role\":\"assistant\",\"content\":\"It is 18C.\",\"reasoning_content\":"
      "\"looked it up\"},"
      "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"and Rome?\"}]},"
      "{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"call_2\",\"type\":"
      "\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":"
      "{\"city\":\"Rome\"}}}]},"
      "{\"role\":\"tool\",\"content\":[{\"tool_call_id\":\"call_2\",\"output\":"
      "\"20C\"}]}]" + kWeatherTools + "}";
  const std::string ok = post_until_usage(rig, conversation);
  require(ok.find("\"object\":\"chat.completion\"") != std::string::npos,
          "the tool conversation is served: " + ok.substr(0, 300));
  g = rig.frontend.last_globals();
  require(g.find("{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"id\":"
                 "\"call_1\",\"type\":\"function\",\"function\":{\"name\":"
                 "\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"days\":2}}}]}") !=
              std::string::npos,
          "string arguments parsed to a mapping, null content to \"\": " + g);
  require(g.find("\"arguments\":{\"city\":\"Rome\"}") != std::string::npos,
          "object arguments pass through: " + g);
  require(g.find("\"reasoning_content\":\"looked it up\"") != std::string::npos,
          "reasoning_content passes through: " + g);
  require(g.find("{\"role\":\"tool\",\"content\":[{\"tool_call_id\":\"call_2\","
                 "\"output\":\"20C\"}]}") != std::string::npos,
          "the tool output list passes through: " + g);

  // Missing non-assistant content must not inherit assistant normalization.
  for (const std::string message :
       {"{\"role\":\"user\"}", "{\"role\":\"user\",\"content\":null}", "{\"role\":\"tool\"}"}) {
    expect_invalid_request(
        post_chat(rig, "{\"model\":\"" + kModel + "\",\"messages\":[" + message + "]}"),
        "messages[0].content");
  }

  // The refusals name the field.
  const auto refused = [&](const std::string& body, const std::string& needle) {
    const std::string resp = post_chat(rig, body);
    require(resp.find("400 ") != std::string::npos &&
                resp.find(needle) != std::string::npos,
            "expected a 400 with " + needle + ": " + resp.substr(0, 400));
  };
  refused(chat_body("abcd", 2, ",\"tool_choice\":\"required\""),
          "\"param\":\"tool_choice\"");
  refused(chat_body("abcd", 2, kWeatherTools + ",\"tool_choice\":\"sometimes\""),
          "\"param\":\"tool_choice\"");
  refused(chat_body("abcd", 2,
                    kWeatherTools + ",\"tool_choice\":{\"type\":\"function\","
                                    "\"function\":{\"name\":\"nope\"}}"),
          "\"param\":\"tool_choice.function.name\"");
  refused(chat_body("abcd", 2, kWeatherTools + ",\"parallel_tool_calls\":false"),
          "\"code\":\"constrained_decoding_unsupported\"");
  refused(chat_body("abcd", 2, kWeatherTools + ",\"tool_choice\":\"required\""),
          "\"code\":\"constrained_decoding_unsupported\"");
  refused(chat_body("abcd", 2, ",\"tools\":[{\"type\":\"function\","
                               "\"function\":{\"description\":\"x\"}}]"),
          "\"param\":\"tools[0].function.name\"");
  refused(chat_body("abcd", 2, ",\"reasoning_effort\":\"extreme\""),
          "\"param\":\"reasoning_effort\"");
  refused(chat_body("abcd", 2, ",\"chat_template_kwargs\":{\"enable_thinking\":false}"),
          "\"param\":\"chat_template_kwargs.enable_thinking\"");
  refused(chat_body("abcd", 2, ",\"chat_template_kwargs\":{\"foo\":1}"),
          "\"param\":\"chat_template_kwargs.foo\"");
  refused(chat_body("abcd", 2,
                    ",\"reasoning_effort\":\"low\",\"chat_template_kwargs\":"
                    "{\"reasoning_effort\":\"high\"}"),
          "\"param\":\"chat_template_kwargs.reasoning_effort\"");
  refused("{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"user\","
          "\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":null}]}",
          "\"param\":\"messages[1].content\"");
  refused("{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"user\","
          "\"content\":\"hi\"},{\"role\":\"assistant\",\"tool_calls\":[{\"function\":"
          "{\"name\":\"f\",\"arguments\":\"[1]\"}}]}]}",
          "\"param\":\"messages[1].tool_calls[0].function.arguments\"");
  refused("{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"tool\","
          "\"content\":7}]}",
          "\"param\":\"messages[0].content\"");
}

DGPP_TEST(serve_enableThinkingIsAcceptedOnlyWhenTheTemplateReadsIt) {
  // GLM-4.7's and Qwen3.8-Flash-Next's templates read enable_thinking (false
  // closes the think block in the generation prompt): the service passes
  // it through to the render as a boolean global. A template that never
  // reads it (GLM-5.3-Flash's) refuses it as before (the case above).
  ServiceRig rig;
  rig.frontend.reads_enable_thinking = true;
  const std::string ok = post_until_usage(
      rig, chat_body("abcd", 2, ",\"chat_template_kwargs\":{\"enable_thinking\":false}"));
  require(ok.find("\"object\":\"chat.completion\"") != std::string::npos,
          "enable_thinking accepted by a template that reads it: " + ok.substr(0, 300));
  const std::string g = rig.frontend.last_globals();
  require(g.find("\"enable_thinking\":false") != std::string::npos,
          "enable_thinking reaches the render globals: " + g);
  const std::string bad = post_chat(rig, chat_body("abcd", 2, ",\"chat_template_kwargs\":{\"enable_thinking\":\"no\"}"));
  require(bad.find("must be a boolean") != std::string::npos, "a non-boolean enable_thinking is refused: " + bad);
}

DGPP_TEST(serve_preserveThinkingIsPassedToTheTemplatesThatReadIt) {
  // Qwen3.8-Flash-Next's template reads preserve_thinking (false keeps the
  // reasoning blocks of the assistant turns after the last user query only):
  // the service passes it through as a boolean global and otherwise renders
  // the request unchanged. A non-boolean is a type error rather than a
  // silent truthiness read.
  ServiceRig rig;
  rig.frontend.reads_preserve_thinking = true;
  const std::string ok = post_until_usage(
      rig, chat_body("abcd", 2,
                     ",\"chat_template_kwargs\":{\"preserve_thinking\":false}"));
  require(ok.find("\"object\":\"chat.completion\"") != std::string::npos,
          "preserve_thinking accepted by a template that reads it: " + ok.substr(0, 300));
  require(rig.frontend.last_globals().find("\"preserve_thinking\":false") != std::string::npos,
          "preserve_thinking reaches the render globals: " + rig.frontend.last_globals());
  const std::string bad = post_chat(
      rig, chat_body("abcd", 2, ",\"chat_template_kwargs\":{\"preserve_thinking\":\"no\"}"));
  require(bad.find("must be a boolean") != std::string::npos,
          "a non-boolean preserve_thinking is refused: " + bad);
}

DGPP_TEST(serve_historyThinkingKwargsKeepTheirNativeNames) {
  ServiceRig rig;
  for (bool supported : {false, true}) {
    rig.frontend.reads_preserve_thinking = supported;
    for (const char* name : {"preserve_thinking", "preserved_thinking", "preserve_reasoning", "clear_thinking",
                             "drop_thinking", "truncate_history_thinking"}) {
      for (bool keep : {false, true}) {
        const auto ok = post_until_usage(
            rig, chat_body("abcd", 2, std::string(",\"chat_template_kwargs\":{\"") + name +
                                         "\":" + (keep ? "true}" : "false}")));
        require(ok.find("200 OK") != std::string::npos, "native kwarg is served: " + ok);
        const auto globals = dgpp::minijson::parse(rig.frontend.last_globals());
        require(globals.root.at(name).as_bool() == keep, "native kwarg retains its value");
        for (const char* other : {"preserve_thinking", "preserved_thinking", "preserve_reasoning", "clear_thinking",
                                  "drop_thinking", "truncate_history_thinking"})
          if (std::string_view(name) != other)
            require(globals.root.find(other) == nullptr,
                    "a history kwarg never sets a differently named template global");
      }
    }
  }
}

DGPP_TEST(serve_historyThinkingKwargsRemainIndependent) {
  ServiceRig rig;
  rig.frontend.reads_preserve_thinking = true;
  rig.frontend.reads_clear_thinking = true;
  for (const char* kwargs : {
           R"({"preserve_reasoning":false,"preserve_thinking":true,"clear_thinking":true})",
           R"({"clear_thinking":true,"preserve_thinking":true,"preserve_reasoning":false})"}) {
    const auto ok = post_until_usage(
        rig, chat_body("abcd", 2, ",\"chat_template_kwargs\":" + std::string(kwargs)));
    require(ok.find("200 OK") != std::string::npos, "independent kwargs are served: " + ok);
    const auto globals = dgpp::minijson::parse(rig.frontend.last_globals());
    require(globals.root.at("preserve_thinking").as_bool() &&
                globals.root.at("clear_thinking").as_bool() &&
                !globals.root.at("preserve_reasoning").as_bool(),
            "different native keys retain their values regardless of JSON order");
  }
}

DGPP_TEST(serve_historyThinkingValidationNamesTheField) {
  ServiceRig rig;
  for (const char* name : {"preserve_thinking", "preserved_thinking", "preserve_reasoning", "clear_thinking",
                           "drop_thinking", "truncate_history_thinking"}) {
    const std::string key = std::string("\"") + name + "\":";
    const auto post_kw = [&](const std::string& kwargs) {
      return post_chat(rig, chat_body("abcd", 2, ",\"chat_template_kwargs\":{" + kwargs + "}"));
    };
    for (const char* value : {"null", "\"false\"", "0"})
      expect_invalid_request(post_kw(key + value), "chat_template_kwargs." + std::string(name));
    expect_invalid_request(post_kw(key + "true," + key + "false"),
                           "chat_template_kwargs." + std::string(name));
  }
}

DGPP_TEST(serve_historyThinkingTopLevelFieldsAreIgnored) {
  ServiceRig rig;
  for (bool supported : {false, true}) {
    rig.frontend.reads_preserve_thinking = supported;
    (void)post_until_usage(rig, chat_body("abcd", 2));
    const auto baseline = rig.frontend.last_globals();
    for (const char* name : {"preserve_thinking", "preserve_reasoning", "preserveThinking"}) {
      for (const char* value : {"true", "false", "null", "\"no\""}) {
        const std::string top = std::string(",\"") + name + "\":" + value;
        const auto ok = post_until_usage(rig, chat_body("abcd", 2, top));
        require(ok.find("200 OK") != std::string::npos, "top-level extension is served: " + ok);
        require(rig.frontend.last_globals() == baseline,
                "top-level history field is ignored even without template kwargs");
        if (supported) {
          const auto nested = post_until_usage(
              rig, chat_body("abcd", 2, top +
                             R"(,"chat_template_kwargs":{"preserve_reasoning":false,"preserve_thinking":true})"));
          require(nested.find("200 OK") != std::string::npos, "nested controls are served: " + nested);
          const auto globals = dgpp::minijson::parse(rig.frontend.last_globals());
          require(globals.root.at("preserve_thinking").as_bool(),
                  "top-level history field does not interfere with template kwargs");
        }
      }
    }
  }
}

DGPP_TEST(serve_historyThinkingRequestOverridesOnlyTheSameDefaultKey) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, false, false, {}, 0, {},
                 {}, 0, 0, false, false,
                 R"({"preserve_thinking":true,"clear_thinking":true,"preserve_reasoning":false})");
  const auto globals_after = [&](const std::string& suffix) {
    const auto response = post_until_usage(rig, chat_body("abcd", 2, suffix));
    require(response.find("200 OK") != std::string::npos, "request served: " + response);
    return dgpp::minijson::parse(rig.frontend.last_globals()).root;
  };
  for (const char* suffix : {"", R"(,"chat_template_kwargs":{})",
                             R"(,"preserve_thinking":false,"preserveThinking":false)"}) {
    const auto globals = globals_after(suffix);
    require(globals.at("preserve_thinking").as_bool() && globals.at("clear_thinking").as_bool(),
            "omitted kwargs inherit the server's native defaults; top-level extensions are ignored");
  }
  for (const char* suffix : {
           R"(,"chat_template_kwargs":{"preserve_thinking":false,"preserve_reasoning":true})",
           R"(,"chat_template_kwargs":{"preserve_reasoning":true,"preserve_thinking":false})"}) {
    const auto globals = globals_after(suffix);
    require(!globals.at("preserve_thinking").as_bool() && globals.at("preserve_reasoning").as_bool(),
            "explicit false and true each override their matching default key");
    require(globals.at("clear_thinking").as_bool(), "other native defaults remain unchanged");
    size_t occurrences = 0;
    for (const auto& member : globals.members())
      if (member.key == "preserve_thinking") ++occurrences;
    require(occurrences == 1, "overridden key occurs exactly once in the render globals");
  }
  const auto inherited = globals_after("");
  require(inherited.at("preserve_thinking").as_bool() && !inherited.at("preserve_reasoning").as_bool(),
          "a request never mutates the server defaults for subsequent requests");
  Client c(rig.port());
  c.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
  const auto models = c.read_available(800);
  require(models.find(R"("default_chat_template_kwargs":{"preserve_thinking":true,"clear_thinking":true,"preserve_reasoning":false})") != std::string::npos,
          "model metadata reports the exact configured defaults: " + models);
}

DGPP_TEST(serve_templateKwargDefaultsRespectRequestReasoningEffort) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, false, false, {}, 0, {},
                 {}, 0, 0, false, false, R"({"reasoning_effort":"high"})");
  for (const char* suffix : {"", R"(,"reasoning_effort":"low")",
                             R"(,"chat_template_kwargs":{"reasoning_effort":"low"})"}) {
    const auto response = post_until_usage(rig, chat_body("abcd", 2, suffix));
    require(response.find("200 OK") != std::string::npos, "effort default/override is served: " + response);
    const auto raw = rig.frontend.last_globals();
    const auto globals = dgpp::minijson::parse(raw);
    require(globals.root.at("reasoning_effort").as_string() == (std::string_view(suffix).empty() ? "high" : "low"),
            "either request spelling overrides the server's effort default");
  }
}

DGPP_TEST(serve_templateKwargDefaultsAreValidatedAtStartup) {
  for (const char* defaults : {"null", "[]", "{", "{} garbage",
                               R"({"preserve_thinking":"false"})",
                               R"({"preserve_thinking":true,"preserve_thinking":false})",
                               R"({"reasoning_effort":"extreme"})", R"({"unknown":true})"}) {
    bool refused = false;
    try {
      ServiceRig rig(8, model_defaults(), true, std::nullopt, false, false, {}, 0, {},
                     {}, 0, 0, false, false, defaults);
    } catch (const std::exception&) {
      refused = true;
    }
    require(refused, std::string("invalid template defaults fail at startup: ") + defaults);
  }
}

DGPP_TEST(serve_templateReadsMeansTheRenderCanSeeTheGlobal) {
  // The gate above is ChatTemplate::reads, which must answer "can this
  // render depend on the global" — not "does this word appear in the file".
  // A source-text search calls all five of these a knob of the template.
  const auto reads = [](const std::string& src, std::string_view name) {
    return dgpp::text::ChatTemplate::compile(src).reads(name);
  };
  require(!reads("{# preserve_thinking is not a knob here #}hi", "preserve_thinking"),
          "a comment is not a read");
  require(!reads(R"({{ "preserve_thinking" }})", "preserve_thinking"),
          "a printed word is not a read");
  require(!reads("{% if m.preserve_thinking %}a{% endif %}", "preserve_thinking"),
          "an attribute of another object is not a read of the global");
  require(!reads("{% set preserve_thinking = true %}{{ preserve_thinking }}",
                 "preserve_thinking"),
          "a name the template sets for itself is not the client's knob");
  require(!reads("{% for preserve_thinking in items %}{{ preserve_thinking }}{% endfor %}",
                 "preserve_thinking"),
          "a loop variable is not a read of the global");
  require(reads("{% for preserve_thinking in items %}{{ preserve_thinking }}{% endfor %}",
                "items"),
          "the iterable still is");
  require(!reads("{% macro f(preserve_thinking) %}{{ preserve_thinking }}{% endmacro %}{{ f(1) }}",
                 "preserve_thinking"),
          "a macro parameter is not a read of the global");
  require(reads("{% if preserve_thinking is defined and preserve_thinking %}a{% else %}b{% endif %}",
                "preserve_thinking"),
          "the real thing: an is-defined test on the global");
  require(reads("{% for m in messages %}{{ preserve_thinking }}{% endfor %}", "preserve_thinking"),
          "a read inside a loop counts");
}

DGPP_TEST(serve_toolCalls_oneShotMessageShapeAndFinishReason) {
  // GIVEN a scripted turn: reasoning, </think>, content, one call with a
  // string and an integer argument, EOS (prompt "abcd" + <think> = 5 ids),
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  const std::string turn =
      "Think</think>Sure<tool_call>get_weather<arg_key>city</arg_key>"
      "<arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3"
      "</arg_value></tool_call>";
  const std::vector<int32_t> script = script_of(rig, turn);
  rig.engine.script(5, script);

  // WHEN the chat completion completes,
  const std::string resp =
      post_until_usage(rig, chat_body("abcd", 64, kWeatherTools));

  // THEN the message carries content, reasoning_content and the parsed
  // call with json.dumps-form arguments; finish_reason is "tool_calls".
  require(resp.find("\"message\":{\"role\":\"assistant\",\"content\":\"Sure\","
                    "\"reasoning_content\":\"Think\",\"tool_calls\":[{\"id\":"
                    "\"call_") != std::string::npos,
          "message shape: " + resp);
  require(resp.find("\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                    "\"arguments\":\"{\\\"city\\\": \\\"Paris\\\", \\\"days\\\": 3}\"}}],\"refusal\":null}") !=
              std::string::npos,
          "tool call shape: " + resp);
  require(resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos,
          "finish_reason tool_calls: " + resp);
  require(resp.find("\"prompt_tokens\":5,\"completion_tokens\":" +
                    std::to_string(script.size())) != std::string::npos,
          "usage counts every id (EOS included): " + resp);

  // A turn with calls only reports content null.
  ServiceRig rig2(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                  /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  rig2.engine.script(
      6, script_of(rig2, "Think</think><tool_call>get_weather<arg_key>city"
                         "</arg_key><arg_value>Rome</arg_value></tool_call>"));
  const std::string only =
      post_until_usage(rig2, chat_body("abcde", 64, kWeatherTools));
  require(only.find("\"content\":null,\"reasoning_content\":\"Think\","
                    "\"tool_calls\":[") != std::string::npos,
          "content null with calls only: " + only);
  Client m(rig2.port());
  m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string metrics = m.read_until("tool_calls_out", 2000);
  require(metrics.find("\"tool_calls_out\":1") != std::string::npos,
          "metrics count the call: " + metrics);
}

DGPP_TEST(serve_toolCalls_streamDeltasInOrder) {
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  rig.engine.script(
      5, script_of(rig, "Think</think>Sure<tool_call>get_weather<arg_key>city"
                        "</arg_key><arg_value>Paris</arg_value><arg_key>days"
                        "</arg_key><arg_value>3</arg_value></tool_call>"
                        "<tool_call>get_weather<arg_key>city</arg_key>"
                        "<arg_value>Oslo</arg_value></tool_call>"));
  Client c(rig.port());
  const std::string body =
      chat_body("abcd", 128, kWeatherTools + ",\"stream\":true");
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  const std::string resp = c.read_until("[DONE]", 5000);

  // The deltas: reasoning_content fragments, content fragments, then per
  // call one announcing delta (index, id, name, empty arguments) and one
  // with the complete arguments; the final chunk says tool_calls.
  require(concat_field(resp, "reasoning_content") == "Think",
          "reasoning deltas concatenate: " + resp);
  require(concat_field(resp, "content") == "Sure",
          "content deltas concatenate: " + resp);
  const size_t role = resp.find("\"delta\":{\"role\":\"assistant\"");
  const size_t reasoning = resp.find("\"delta\":{\"reasoning_content\":\"");
  const size_t content = resp.find("\"delta\":{\"content\":\"");
  const size_t start0 = resp.find(
      "\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_");
  const size_t args0 = resp.find(
      "\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":"
      "\"{\\\"city\\\": \\\"Paris\\\", \\\"days\\\": 3}\"}}]}");
  const size_t start1 = resp.find(
      "\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"call_");
  const size_t args1 = resp.find(
      "\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":"
      "\"{\\\"city\\\": \\\"Oslo\\\"}\"}}]}");
  const size_t final = resp.find("\"delta\":{},\"logprobs\":null,"
                                 "\"finish_reason\":\"tool_calls\"");
  const size_t done = resp.find("data: [DONE]");
  require(role != std::string::npos && reasoning != std::string::npos &&
              content != std::string::npos && start0 != std::string::npos &&
              args0 != std::string::npos && start1 != std::string::npos &&
              args1 != std::string::npos && final != std::string::npos &&
              done != std::string::npos,
          "every chunk kind present: " + resp);
  require(role < reasoning && reasoning < content && content < start0 &&
              start0 < args0 && args0 < start1 && start1 < args1 &&
              args1 < final && final < done,
          "chunks in arrival order: " + resp);
  require(resp.find("\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                    "\"arguments\":\"\"}}]}") != std::string::npos,
          "the announcing delta carries the name and empty arguments");
  // The two calls carry distinct ids.
  const size_t id0 = resp.find("\"id\":\"call_", start0);
  const size_t id1 = resp.find("\"id\":\"call_", start1);
  require(resp.substr(id0, 27) != resp.substr(id1, 27), "distinct call ids");
}

DGPP_TEST(serve_toolCalls_duplicateGlmKeysBecomeContent) {
  const std::string block =
      "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome</arg_value>"
      "<arg_key>city</arg_key><arg_value>Oslo</arg_value></tool_call>";
  for (const bool stream : {false, true}) {
    ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                   /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
    rig.engine.script(5, script_of(rig, "Think</think>Before" + block + "After"));
    const std::string response =
        post_chat(rig, chat_body("abcd", 128, kWeatherTools + (stream ? ",\"stream\":true" : "")),
                  stream ? "[DONE]" : "usage", 5000);
    require(response.find("200 OK") != std::string::npos, "request completes: " + response);
    require(response.find("\"tool_calls\"") == std::string::npos,
            "a duplicate-key block never becomes a structured tool call: " + response);
    require(concat_field(response, "content") == "Before" + block + "After",
            "literal fallback is identical in streaming and one-shot responses");
    require(concat_field(response, "reasoning_content") == "Think",
            "reasoning remains separate from malformed tool content");
    require(response.find("\"finish_reason\":\"stop\"") != std::string::npos,
            "malformed tool content finishes as text");
  }
}

DGPP_TEST(serve_toolChoice_armsTheGrammarNotThePrompt) {
  // tool_choice required / named / none and parallel_tool_calls false ride
  // the request as a grammar (M6 6g): the prompt is untouched (the model
  // reasons first), the engine is armed with the spec, and the parsed
  // turn carries the reasoning and the call.
  using Mode = dgpp::text::GrammarSpec::Mode;
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true,
                 std::nullopt, /*with_markers=*/true);
  {
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    require(models.read_available(800).find(
                "\"tools\":{\"available\":true,\"constrained\":true}") !=
                std::string::npos,
            "models advertise constrained decoding");
  }
  const std::string closed_tools =
      ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":"
      "\"string\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"],"
      "\"additionalProperties\":false}}},{\"type\":\"function\",\"function\":"
      "{\"name\":\"get_time\"}}]";
  rig.engine.script(5, script_of(rig, "Think</think><tool_call>get_weather"
                                      "<arg_key>city</arg_key><arg_value>Rome"
                                      "</arg_value></tool_call>"));
  // required: the prompt keeps its 5 ids, the turn reasons then calls.
  const std::string required = post_until_usage(
      rig, chat_body("abcd", 64, closed_tools + ",\"tool_choice\":\"required\""));
  require(required.find("\"prompt_tokens\":5,") != std::string::npos,
          "no forced prefix on the prompt: " + required);
  require(required.find("\"reasoning_content\":\"Think\"") != std::string::npos &&
              required.find("\"name\":\"get_weather\",\"arguments\":"
                            "\"{\\\"city\\\": \\\"Rome\\\"}\"") != std::string::npos &&
              required.find("\"finish_reason\":\"tool_calls\"") != std::string::npos,
          "the turn reasons first, then calls: " + required);
  // named, none, auto+single, required+single: the specs the engine got.
  (void)post_until_usage(
      rig, chat_body("abcd", 64,
                     closed_tools + ",\"tool_choice\":{\"type\":\"function\","
                                    "\"function\":{\"name\":\"get_time\"}}"));
  (void)post_until_usage(
      rig, chat_body("abcd", 64, closed_tools + ",\"tool_choice\":\"none\""));
  (void)post_until_usage(
      rig, chat_body("abcd", 64, closed_tools + ",\"parallel_tool_calls\":false"));
  (void)post_until_usage(
      rig, chat_body("abcd", 64, closed_tools + ",\"tool_choice\":\"required\","
                                                "\"parallel_tool_calls\":false"));
  (void)post_until_usage(rig, chat_body("abcd", 64, closed_tools));  // auto
  const std::vector<dgpp::text::GrammarSpec> g = rig.engine.grammars();
  require(g.size() == 6, "six tool requests armed a grammar (auto arms the "
                         "well-formed-call grammar too, M6 6i), got " +
                             std::to_string(g.size()));
  require(g[0].mode == Mode::kRequired && g[0].parallel &&
              g[0].tools.size() == 2 && g[0].tools[0].name == "get_weather" &&
              g[0].tools[0].constrain_keys &&
              g[0].tools[0].keys == std::vector<std::string>{"city", "days"} &&
              g[0].tools[1].name == "get_time" && !g[0].tools[1].constrain_keys,
          "required: the tools with their closed key set");
  // The typed arguments (M6 6i): city a free string, days an integer
  // under the JSON machine.
  using Kind = dgpp::text::GrammarArg::Kind;
  require(g[0].tools[0].args.size() == 2 && g[0].tools[0].args[0].key == "city" &&
              g[0].tools[0].args[0].kind == Kind::kFree &&
              g[0].tools[0].args[1].key == "days" && g[0].tools[0].args[1].kind == Kind::kJson &&
              g[0].tools[0].args[1].schema.find("integer") != std::string::npos &&
              g[0].tools[1].args.empty(),
          "the typed arguments ride with the tools");
  require(g[1].mode == Mode::kNamed && g[1].named == "get_time", "named");
  require(g[2].mode == Mode::kForbidCalls, "none forbids calls");
  require(rig.frontend.last_globals().find("\"tools\"") != std::string::npos,
          "the last (auto) request rendered the tools");
  require(g[3].mode == Mode::kAuto && !g[3].parallel, "auto + single call");
  require(g[4].mode == Mode::kRequired && !g[4].parallel, "required + single");
  require(g[5].mode == Mode::kAuto && g[5].parallel && g[5].tools.size() == 2,
          "auto: calls at will, every call well-formed");
  // A schema that omits additionalProperties closes its declared keys: the
  // key slot is free text otherwise, which is what lets the model write an
  // undeclared or repeated name (2026-09-19).
  (void)post_until_usage(
      rig, chat_body("abcd", 64, kWeatherTools + ",\"tool_choice\":\"required\""));
  const std::vector<dgpp::text::GrammarSpec> g2 = rig.engine.grammars();
  require(g2.size() == 7 && g2[6].tools[0].constrain_keys &&
              g2[6].tools[0].keys == std::vector<std::string>{"city", "days"},
          "an omitted additionalProperties: the declared keys are closed");
  // A strict function whose schema leaves the enforceable subset is a 400
  // naming the keyword path; the same schema without strict is served
  // with that value typed and the narrowing unenforced, and a
  // keyword that changes the value's shape leaves it free.
  const std::string strict_tools =
      ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"strict\":STRICT,"
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"days\":{\"type\":"
      "\"number\",\"maxLength\":2}}}}}]";
  {
    std::string body = strict_tools;
    body.replace(body.find("STRICT"), 6, "true");
    const std::string resp = post_chat(rig, chat_body("abcd", 2, body));
    require(resp.find("400 ") != std::string::npos &&
                resp.find("\"param\":\"tools[0].function.parameters.properties.days.maxLength\"") !=
                    std::string::npos &&
                resp.find("\"code\":\"unsupported_schema\"") != std::string::npos,
            "strict refuses by keyword path: " + resp.substr(0, 400));
    body = strict_tools;
    body.replace(body.find("STRICT"), 6, "false");
    (void)post_until_usage(rig, chat_body("abcd", 64, body));
    const std::vector<dgpp::text::GrammarSpec> g3 = rig.engine.grammars();
    require(g3.size() == 8 && g3[7].tools[0].args.size() == 1 &&
                g3[7].tools[0].args[0].kind == Kind::kJson &&
                g3[7].tools[0].args[0].schema.find("maxLength") != std::string::npos,
            "non-strict: a narrowing keyword keeps the value typed");
    std::string shaped = strict_tools;
    shaped.replace(shaped.find("STRICT"), 6, "false");
    shaped.replace(shaped.find("\"maxLength\":2"), std::string("\"maxLength\":2").size(), "\"$ref\":\"#/x\"");
    (void)post_until_usage(rig, chat_body("abcd", 64, shaped));
    const std::vector<dgpp::text::GrammarSpec> g4 = rig.engine.grammars();
    require(g4.size() == 9 && g4[8].tools[0].args.size() == 1 &&
                g4[8].tools[0].args[0].kind == Kind::kFree,
            "non-strict: a shape keyword outside the subset leaves the value free");
    std::string bounded = strict_tools;
    bounded.replace(bounded.find("STRICT"), 6, "true");
    bounded.replace(bounded.find("\"maxLength\":2"), std::string("\"maxLength\":2").size(),
                    "\"minimum\":0,\"maximum\":10");
    (void)post_until_usage(rig, chat_body("abcd", 64, bounded));
    const auto numeric = rig.engine.grammars().back().tools[0];
    require(numeric.strict && numeric.args[0].kind == Kind::kJson &&
                numeric.args[0].schema.find("minimum") != std::string::npos,
            "strict tool functions accept and enforce number bounds");
  }
}

DGPP_TEST(serve_history_aCallTheModelWroteGoesBackAsTheModelWroteIt) {
  // The model writes a call with its own key order. The client returns the
  // call in its history with the keys sorted, as an agent client does. On a
  // frontend that writes argument text as given, the template receives the
  // model's own text for that call, and a mapping for a call whose value is
  // another. The key off, or a frontend that renders a mapping, changes
  // nothing.
  const std::string model_call = R"({"name":"get_weather","arguments":{"days":2,"city":"Rome é"}})";
  const std::string model_args = R"({"days":2,"city":"Rome é"})";
  const auto history = [](const std::string& arguments) {
    std::string escaped;
    for (const char c : arguments) {
      if (c == '"' || c == '\\') escaped.push_back('\\');
      escaped.push_back(c);
    }
    return "{\"model\":\"" + kModel +
           "\",\"messages\":[{\"role\":\"user\",\"content\":\"abcd\"},{\"role\":\"assistant\",\"content\":\"\","
           "\"reasoning_content\":\"Think\",\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":"
           "{\"name\":\"get_weather\",\"arguments\":\"" + escaped +
           "\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"sunny\"}],\"max_tokens\":4" +
           kWeatherTools + "}";
  };
  // The same value as the client spells it (sorted keys, the character
  // itself instead of its escape), and another value.
  const std::string returned = "{\"city\":\"Rome \xC3\xA9\",\"days\":2}";
  const std::string other = "{\"city\":\"Rome \xC3\xA9\",\"days\":3}";
  // What the template receives, as the globals' JSON writes it.
  const auto as_text = [](const std::string& arguments) {
    std::string out = "\"arguments\":\"";
    for (const char c : arguments) {
      if (c == '"' || c == '\\') out.push_back('\\');
      out.push_back(c);
    }
    return out + "\"";
  };
  struct Switches {
    Switches(bool as_given, bool key) {
      FakeFrontend::json_call_format = true;
      FakeFrontend::call_text_as_given = as_given;
      FakeFrontend::model_call_text = key;
    }
    ~Switches() {
      FakeFrontend::json_call_format = false;
      FakeFrontend::call_text_as_given = false;
      FakeFrontend::model_call_text = true;
    }
  };
  for (const auto& [as_given, key] : std::vector<std::pair<bool, bool>>{{true, true}, {true, false}, {false, true}}) {
    const Switches switches(as_given, key);
    ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true, std::nullopt, /*with_markers=*/true);
    const std::string which = std::string(as_given ? "text as given" : "a mapping") + (key ? ", key on" : ", key off");
    rig.engine.script(5, script_of(rig, "Think</think><tool_call>" + model_call + "</tool_call>"));
    const std::string first = post_until_usage(rig, chat_body("abcd", 96, kWeatherTools));
    require(first.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
                first.find("\\\"days\\\": 2") != std::string::npos,
            which + ": the model's call is served: " + first);
    // The call comes back in the client's spelling.
    rig.engine.script(5, script_of(rig, "Fine</think>ok"));
    const std::string second = post_until_usage(rig, history(returned));
    require(second.find("\"error\"") == std::string::npos, which + ": the next turn is served: " + second);
    const std::string globals = rig.frontend.last_globals();
    const bool model_text = globals.find(as_text(model_args)) != std::string::npos;
    const bool mapping = globals.find("\"arguments\":{") != std::string::npos;
    if (as_given && key)
      require(model_text && !mapping, which + ": the template receives the model's own text: " + globals);
    else
      require(mapping && !model_text, which + ": the template receives the client's mapping: " + globals);
    // Another value is the client's own: a mapping, whatever the switches.
    rig.engine.script(5, script_of(rig, "Fine</think>ok"));
    const std::string third = post_until_usage(rig, history(other));
    require(third.find("\"error\"") == std::string::npos, which + ": a call the model did not write is served");
    const std::string globals3 = rig.frontend.last_globals();
    require(globals3.find("\"arguments\":{") != std::string::npos && globals3.find("\"days\":3") != std::string::npos &&
                globals3.find(as_text(model_args)) == std::string::npos,
            which + ": a call with another value stays the client's mapping: " + globals3);
  }
}

DGPP_TEST(serve_toolChoice_jsonCallFormatArmsTheGrammar) {
  // A family whose call is one JSON object between two tokens has the same
  // guarantees: required and named choices, strict tools and a response
  // format beside tools ride the request as a grammar, and every argument
  // keeps its schema, which is all that types a JSON call body.
  using Mode = dgpp::text::GrammarSpec::Mode;
  struct Format {
    Format() { FakeFrontend::json_call_format = true; }
    ~Format() { FakeFrontend::json_call_format = false; }
  } format;
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true, std::nullopt, /*with_markers=*/true);
  {
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string body = models.read_available(800);
    require(body.find("\"tools\":{\"available\":true,\"constrained\":true}") != std::string::npos &&
                body.find("\"response_format\":{\"json_object\":true,\"json_schema\":true}") != std::string::npos,
            "models advertise constrained decoding for the JSON call format: " + body);
  }
  const auto tools = [](const char* strict) {
    return std::string(",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",") + strict +
           "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":"
           "\"integer\"}},\"required\":[\"city\",\"days\"],\"additionalProperties\":false}}},{\"type\":\"function\","
           "\"function\":{\"name\":\"get_time\"}}]";
  };
  rig.engine.script(5, script_of(rig, "Think</think><tool_call>{\"name\":\"get_weather\",\"arguments\":"
                                      "{\"city\":\"Rome\",\"days\":2}}</tool_call>"));
  const std::string required = post_until_usage(rig, chat_body("abcd", 96, tools("") + ",\"tool_choice\":\"required\""));
  require(required.find("\"reasoning_content\":\"Think\"") != std::string::npos &&
              required.find("\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\": \\\"Rome\\\", \\\"days\\\": 2}\"") !=
                  std::string::npos &&
              required.find("\"finish_reason\":\"tool_calls\"") != std::string::npos,
          "required is served and the JSON call is parsed: " + required);
  const std::string named = post_until_usage(
      rig, chat_body("abcd", 96, tools("") + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_time\"}}"));
  const std::string strict = post_until_usage(rig, chat_body("abcd", 96, tools("\"strict\":true,")));
  const std::string either = post_until_usage(
      rig, chat_body("abcd", 96, tools("") + ",\"response_format\":{\"type\":\"json_object\"}"));
  for (const std::string* response : {&named, &strict, &either})
    require(response->find("\"error\"") == std::string::npos, "the request is served: " + *response);
  const std::vector<dgpp::text::GrammarSpec> g = rig.engine.grammars();
  require(g.size() == 4, "four requests armed a grammar, got " + std::to_string(g.size()));
  require(g[0].mode == Mode::kRequired && g[1].mode == Mode::kNamed && g[1].named == "get_time" &&
              g[2].mode == Mode::kAuto && g[2].tools[0].strict && g[3].mode == Mode::kJsonOrTools,
          "required, named, strict under auto, and a response format beside tools");
  for (const dgpp::text::GrammarSpec& spec : g) {
    require(spec.tools.size() == 2 && spec.tools[0].args.size() == 2, "the tools ride with their arguments");
    for (const dgpp::text::GrammarArg& arg : spec.tools[0].args)
      require(arg.schema.find("\"$ref\"") != std::string::npos, "argument '" + arg.key + "' keeps its schema");
    require(spec.tools[0].required_keys == std::vector<std::string>({"city", "days"}), "the required keys");
  }
  // A strict tool outside the enforceable subset is refused at the request.
  const std::string outside = post_chat(
      rig,
      chat_body("abcd", 96,
                ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"strict\":true,\"parameters\":"
                "{\"type\":\"object\",\"properties\":{\"x\":{\"oneOf\":[{\"type\":\"string\"}]}}}}}]"),
      "\"error\"", 5000);
  require(outside.find("\"code\":\"unsupported_schema\"") != std::string::npos, "a strict schema outside the subset: " + outside);
}

DGPP_TEST(serve_reasoning_foldKnobAndUnterminatedCallAtTheCap) {
  // The fold knob: reasoning rides as content with the model's own
  // </think>, no reasoning_content field.
  ServiceRig fold(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                  /*can_sample=*/false, std::nullopt, /*with_markers=*/true,
                  /*reasoning_in_content=*/true);
  fold.engine.script(5, script_of(fold, "Think</think>Sure"));
  const std::string folded = post_until_usage(fold, chat_body("abcd", 64));
  require(folded.find("\"content\":\"Think</think>Sure\"") != std::string::npos &&
              folded.find("reasoning_content") == std::string::npos &&
              folded.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "folded: " + folded);
  {
    Client models(fold.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    require(models.read_available(800).find("\"reasoning\":{\"in_content\":true,") !=
                std::string::npos,
            "models report the fold");
  }
  // Streamed, the fold's </think> is a content delta in place.
  {
    Client c(fold.port());
    const std::string body = chat_body("abcd", 64, ",\"stream\":true");
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("[DONE]", 5000);
    require(concat_field(resp, "content") == "Think</think>Sure" &&
                resp.find("reasoning_content") == std::string::npos,
            "folded stream: " + resp);
  }

  // The steps cap inside a block: the literal text is content,
  // finish_reason length, no tool_calls.
  ServiceRig cap(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  cap.engine.script(5, script_of(cap, "</think><tool_call>get_weather<arg_key>"
                                      "city</arg_key><arg_value>Paris"));
  const std::string capped =
      post_until_usage(cap, chat_body("abcd", 6, kWeatherTools));
  require(capped.find("\"content\":\"<tool_call>get_\"") != std::string::npos &&
              capped.find("tool_calls") == std::string::npos &&
              capped.find("\"finish_reason\":\"length\"") != std::string::npos &&
              capped.find("\"completion_tokens\":6,") != std::string::npos,
          "capped block: " + capped);
}

DGPP_TEST(serve_responseFormat_armsTheJsonGrammar) {
  // response_format (M6 6h): json_object and json_schema ride the request
  // as the JSON grammar — the prompt untouched, the engine armed with the
  // schema text — and the content is the JSON the model produced.
  using Mode = dgpp::text::GrammarSpec::Mode;
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true,
                 std::nullopt, /*with_markers=*/true);
  {
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    require(models.read_available(800).find(
                "\"response_format\":{\"json_object\":true,\"json_schema\":true}") !=
                std::string::npos,
            "models advertise response_format");
  }
  rig.engine.script(5, script_of(rig, "Think</think>{\"city\": \"Rome\"}"));
  const std::string json_object = post_until_usage(
      rig, chat_body("abcd", 64, ",\"response_format\":{\"type\":\"json_object\"}"));
  require(json_object.find("\"prompt_tokens\":5,") != std::string::npos &&
              json_object.find("\"reasoning_content\":\"Think\"") != std::string::npos &&
              json_object.find("\"content\":\"{\\\"city\\\": \\\"Rome\\\"}\"") !=
                  std::string::npos &&
              json_object.find("\"finish_reason\":\"stop\"") != std::string::npos,
          "json_object: reasoning then the JSON as content: " + json_object);
  const std::string schema =
      "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},"
      "\"required\":[\"city\"],\"additionalProperties\":false}";
  (void)post_until_usage(
      rig, chat_body("abcd", 64,
                     ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":"
                     "{\"name\":\"place\",\"strict\":true,\"schema\":" + schema + "}}"));
  // Not strict and outside the subset: served as json_object (a warning).
  (void)post_until_usage(
      rig, chat_body("abcd", 64,
                     ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":"
                     "{\"name\":\"p\",\"schema\":{\"type\":\"string\",\"maxLength\":3}}}"));
  // type text: no grammar.
  (void)post_until_usage(rig, chat_body("abcd", 64, ",\"response_format\":{\"type\":\"text\"}"));
  const std::vector<dgpp::text::GrammarSpec> g = rig.engine.grammars();
  require(g.size() == 3, "three JSON requests armed a grammar (text arms none), got " +
                             std::to_string(g.size()));
  require(g[0].mode == Mode::kJson && g[0].json_schema.empty() && g[0].tools.empty(),
          "json_object: the free JSON grammar");
  require(g[1].mode == Mode::kJson && g[1].json_schema.find("\"city\"") != std::string::npos &&
              g[1].json_schema.find("additionalProperties") != std::string::npos,
          "json_schema: the schema text rides: " + g[1].json_schema);
  require(g[2].mode == Mode::kJson && g[2].json_schema.empty(),
          "non-strict unsupported schema falls back to json_object");
  require(rig.frontend.last_globals().find("response_format") == std::string::npos,
          "the prompt does not carry the format");

  const std::string numeric_format =
      R"(,"response_format":{"type":"json_schema","json_schema":{"name":"score","strict":true,"schema":{"type":"number","minimum":0,"maximum":10}}})";
  (void)post_until_usage(rig, chat_body("abcd", 64, numeric_format));
  require(rig.engine.grammars().back().json_schema.find("\"minimum\": 0") != std::string::npos,
          "strict number bounds reach the engine");
  for (const std::string& format : {std::string(R"(,"response_format":{"type":"json_object"})"), numeric_format}) {
    for (const auto& choice : std::vector<std::pair<std::string, Mode>>{
             {"", Mode::kJsonOrTools},
             {R"(,"tool_choice":"none")", Mode::kJson},
             {R"(,"tool_choice":"required")", Mode::kRequired},
             {R"(,"tool_choice":{"type":"function","function":{"name":"get_weather"}})", Mode::kNamed}}) {
      (void)post_until_usage(rig, chat_body("abcd", 64, kWeatherTools + format + choice.first +
                                          R"(,"parallel_tool_calls":false)"));
      const auto grammar = rig.engine.grammars().back();
      require(grammar.mode == choice.second && !grammar.parallel && !grammar.tools.empty(),
              "response format preserves tool choice, definitions and parallel flag");
    }
    // The final turn keeps the tools and includes an assistant call and
    // its result, as a normal agent loop does.
    const std::string conversation =
        "{\"model\":\"" + kModel + "\",\"max_tokens\":64,\"messages\":["
        R"({"role":"user","content":"abcd"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"18C"}])" +
        kWeatherTools + format + "}";
    const std::string response = post_until_usage(rig, conversation);
    require(response.find("200 ") != std::string::npos &&
                rig.engine.grammars().back().mode == Mode::kJsonOrTools,
            "tool result followed by structured output is accepted: " + response.substr(0, 300));
  }

  // The refusals: strict + unsupported keyword, bad type, missing name.
  const auto refused = [&](const std::string& extra, const std::string& param,
                           const std::string& code) {
    const std::string resp = post_chat(rig, chat_body("abcd", 2, extra));
    require(resp.find("400 ") != std::string::npos &&
                resp.find("\"param\":\"" + param + "\"") != std::string::npos &&
                (code.empty() || resp.find("\"code\":\"" + code + "\"") != std::string::npos),
            "expected a 400 naming " + param + " / " + code + ": " + resp.substr(0, 400));
  };
  refused(",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"p\","
          "\"strict\":true,\"schema\":{\"type\":\"object\",\"properties\":{\"city\":"
          "{\"type\":\"string\",\"maxLength\":3}}}}}",
          "response_format.json_schema.schema.properties.city.maxLength", "unsupported_schema");
  refused(",\"response_format\":{\"type\":\"yaml\"}", "response_format.type", "");
  refused(",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{}}}",
          "response_format.json_schema.name", "");
  refused(",\"response_format\":\"json_object\"", "response_format", "");
  // A greedy engine has no masks: JSON modes are refused, text is fine.
  ServiceRig greedy(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                    /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  {
    const std::string resp = post_chat(
        greedy, chat_body("abcd", 2, ",\"response_format\":{\"type\":\"json_object\"}"));
    require(resp.find("400 ") != std::string::npos &&
                resp.find("\"code\":\"constrained_decoding_unsupported\"") != std::string::npos,
            "greedy engine refuses json_object: " + resp.substr(0, 300));
    Client models(greedy.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    require(models.read_available(800).find(
                "\"response_format\":{\"json_object\":false,\"json_schema\":false}") !=
                std::string::npos,
            "models report the absence");
  }
}

DGPP_TEST(serve_shutdown_drainsInFlightWorkWithTheShutdownError) {
  // Drain-on-stop (M6 6c): a stream mid-generation is retired by the drain
  // pass and answered with the server_shutdown error event and [DONE]
  // after the tokens it produced (no finish chunk); a request still in
  // the admission queue is shed with a 503 server_shutdown; a request
  // arriving after the door closed gets the same 503; the metrics count
  // the interruption as a cancellation; drained() turns true only once
  // every answer is out.
  ServiceRig rig(/*queue_limit=*/8);
  rig.engine.script(5, script_of(rig, std::string(300, 'x')));
  rig.pass_delay_ms = 2;  // ~2 ms per token: the pump sees it mid-generation
  // A stream: let it produce a few chunks, then hold the engine between
  // passes — the request is live in the scheduler, mid-generation.
  Client stream(rig.port());
  {
    const std::string body = chat_body("abcd", 300, ",\"stream\":true");
    stream.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body);
  }
  std::string head = stream.read_until("\"content\":\"x", 3000);
  require(head.find("\"content\":\"x") != std::string::npos,
          "the stream produced content before the stop: " + head.substr(0, 300));
  rig.gate = true;
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  // A one-shot that lands in the admission queue while the engine is held.
  Client queued(rig.port());
  {
    const std::string body = chat_body("efgh", 8);
    queued.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  require(!rig.service.drained(), "not drained while work is live");
  const int interrupted = rig.drain(/*stop_http=*/false);
  require(interrupted == 1, "one live request interrupted, got " + std::to_string(interrupted));
  const std::string tail = head + stream.read_until("[DONE]", 3000);
  require(tail.find("\"code\":\"server_shutdown\"") != std::string::npos &&
              tail.find("this response is incomplete") != std::string::npos &&
              tail.find("data: [DONE]") != std::string::npos,
          "the interrupted stream ends with the shutdown error event: " + tail.substr(tail.size() > 600 ? tail.size() - 600 : 0));
  require(tail.find("\"finish_reason\":\"stop\"") == std::string::npos &&
              tail.find("\"finish_reason\":\"length\"") == std::string::npos,
          "no finish chunk on an interrupted stream");
  const std::string shed = queued.read_until("}}", 3000);
  require(shed.find("503 ") != std::string::npos &&
              shed.find("\"code\":\"server_shutdown\"") != std::string::npos &&
              shed.find("retry on another instance") != std::string::npos,
          "the queued one-shot is shed with 503 server_shutdown: " + shed.substr(0, 400));
  // The door is closed: a new request gets the same 503.
  const std::string late = post_chat(rig, chat_body("ijkl", 4));
  require(late.find("503 ") != std::string::npos &&
              late.find("\"code\":\"server_shutdown\"") != std::string::npos,
          "a request after the stop is refused: " + late.substr(0, 300));
  require(rig.service.drained(), "drained once every answer is out");
  {
    Client m(rig.port());
    m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string metrics = m.read_until("requests_cancelled", 2000);
    require(metrics.find("\"requests_cancelled\":1") != std::string::npos &&
                metrics.find("\"requests_shed\":2") != std::string::npos,
            "metrics: one interruption, two sheds: " + metrics.substr(0, 400));
  }
}

DGPP_TEST(serve_engineFailure_answersLiveStreamsAfterTheirCommittedTokensOnly) {
  // The v1 failure semantics (M8's exit criterion "injected rank failure
  // leaves committed state unchanged", DESIGN §9 item 6): an engine op
  // throws mid-generation. The stream gets exactly the tokens the scheduler
  // committed before the failure (the fake fails on its n-th step, so the
  // count is known: the prefill's token plus n-1 steps), then the
  // engine_failure error event and [DONE], no finish chunk; a later request
  // is refused 503 engine_failure at the door; /health turns 503 with the
  // reason; the metrics count the interruption; drained() turns true once
  // every answer is out — the app then exits nonzero.
  ServiceRig rig(/*queue_limit=*/8);
  std::string text;
  for (int i = 0; i < 300; ++i) text.push_back(static_cast<char>('a' + i % 26));
  rig.engine.script(4, script_of(rig, text));  // "abcd" renders to 4 ids
  rig.pass_delay_ms = 2;
  constexpr int kFailAt = 6;  // tokens committed: prefill + 5 steps = 6
  rig.engine.fail_at_step(kFailAt);
  Client stream(rig.port());
  {
    const std::string body = chat_body("abcd", 300, ",\"stream\":true");
    stream.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body);
  }
  const std::string raw = stream.read_until("data: [DONE]", 5000);
  require(rig.failed.load(), "the rig's engine loop ran the failure path");
  require(rig.service.failed(), "the service reports the failure");
  // The committed tokens, all of them and nothing more.
  std::string content;
  size_t at = 0;
  while ((at = raw.find("\"content\":\"", at)) != std::string::npos) {
    at += 11;
    const size_t end = raw.find('"', at);
    content.append(raw, at, end - at);
    at = end;
  }
  require(content == text.substr(0, kFailAt),
          "the stream carries exactly the " + std::to_string(kFailAt) +
              " committed tokens: got '" + content + "'");
  require(raw.find("\"code\":\"engine_failure\"") != std::string::npos &&
              raw.find("injected engine failure") != std::string::npos &&
              raw.find("this response is incomplete") != std::string::npos,
          "the stream ends with the engine_failure error event naming the cause: " +
              raw.substr(raw.size() > 500 ? raw.size() - 500 : 0));
  require(raw.find("\"finish_reason\":\"") == std::string::npos,
          "no finish chunk on a failed stream");
  const size_t err_at = raw.find("\"error\"");
  require(raw.find("\"content\":\"", err_at) == std::string::npos,
          "no token after the error event");
  // The door: a later request is refused with the failure.
  const std::string late = post_chat(rig, chat_body("ijkl", 4));
  require(late.find("503 ") != std::string::npos &&
              late.find("\"code\":\"engine_failure\"") != std::string::npos &&
              late.find("restarting") != std::string::npos,
          "a request after the failure is refused 503 engine_failure: " + late.substr(0, 300));
  {
    Client h(rig.port());
    h.send_all("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string health = h.read_until("}", 2000);
    require(health.find("503 ") != std::string::npos &&
                health.find("\"status\":\"failed\"") != std::string::npos &&
                health.find("injected engine failure") != std::string::npos,
            "/health reports the failure: " + health.substr(0, 300));
  }
  {
    Client m(rig.port());
    m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string metrics = m.read_until("engine_failed", 2000);
    require(metrics.find("\"requests_failed\":1") != std::string::npos &&
                metrics.find("\"engine_failed\":true") != std::string::npos,
            "metrics: one request failed, the engine flagged: " + metrics.substr(0, 400));
  }
  for (int i = 0; i < 200 && !rig.service.drained(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  require(rig.service.drained(), "drained once every answer is out");
  require(rig.service.fail_engine("again") == 0, "fail_engine is idempotent");
}

DGPP_TEST(serve_admission_growPolicyShedsTheYoungestWithFinishLength) {
  // Grow-on-demand (M6 6d) on the service: two 300-token requests whose
  // lifetimes (77 blocks each) exceed the 100-block pool together are both
  // admitted under grow (window 8), grow at tick top, and when the pool is
  // spent the younger is cut short with finish_reason "length" while the
  // older completes; the metrics carry the policy, the growth count and
  // the shed. The default rig reports the full-reserve policy.
  dgpp::sched::AdmissionPolicy grow;
  grow.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  grow.window_tokens = 8;
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/false,
                 /*reasoning_in_content=*/false, grow);
  rig.engine.script(5, script_of(rig, std::string(300, 'x')));
  Client a(rig.port()), b(rig.port());
  for (Client* c : {&a, &b}) {
    const std::string body = chat_body("abcd", 300);
    c->send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body);
  }
  const std::string ra = a.read_until("\"usage\"", 10000);
  const std::string rb = b.read_until("\"usage\"", 10000);
  const auto completion_tokens = [](const std::string& r) {
    const size_t at = r.find("\"completion_tokens\":");
    return at == std::string::npos ? -1 : std::atoi(r.c_str() + at + 20);
  };
  const int ta = completion_tokens(ra), tb = completion_tokens(rb);
  require(ra.find("\"finish_reason\":\"length\"") != std::string::npos &&
              rb.find("\"finish_reason\":\"length\"") != std::string::npos,
          "both finish length: " + ra.substr(0, 200) + " / " + rb.substr(0, 200));
  require((ta == 300 && tb > 0 && tb < 300) || (tb == 300 && ta > 0 && ta < 300),
          "one completes 300 tokens, the other is cut short: " + std::to_string(ta) +
              " / " + std::to_string(tb));
  {
    Client m(rig.port());
    m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string metrics = m.read_until("\"admission\"", 2000);
    require(metrics.find("\"requests_shed_pool\":1") != std::string::npos &&
                metrics.find("\"admission\":{\"mode\":\"grow\",\"window\":8,\"prefill_budget_tokens\":0,\"prefill_idle_budget_tokens\":0,\"prefill_early_admission\":false,\"prefill_budget_automatic\":false,\"decode_gap_target_ms\":0,\"first_token_target_ms\":0,\"prefill_latency_headroom_pct\":15,\"prefill_growth_factor\":2,\"prefill_cost_recovery_pct\":25,\"prefill_initial_tokens\":256,\"prefill_idle_floor_tokens\":1024}") !=
                    std::string::npos &&
                metrics.find("\"reservations_grown\":0") == std::string::npos,
            "metrics: the shed, the policy, the growth: " + metrics.substr(0, 500));
  }
  ServiceRig plain(/*queue_limit=*/8);
  Client m(plain.port());
  m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
  require(m.read_until("\"admission\"", 2000).find(
              "\"admission\":{\"mode\":\"full\",\"window\":256,\"prefill_budget_tokens\":0,\"prefill_idle_budget_tokens\":0,\"prefill_early_admission\":false,\"prefill_budget_automatic\":false,\"decode_gap_target_ms\":0,\"first_token_target_ms\":0,\"prefill_latency_headroom_pct\":15,\"prefill_growth_factor\":2,\"prefill_cost_recovery_pct\":25,\"prefill_initial_tokens\":256,\"prefill_idle_floor_tokens\":1024}") != std::string::npos,
          "the default policy is full-reserve");
}

}  // namespace

// The prefix cache through the service (M7 stage B): the boundaries come
// from the frontend's boundary token ('|' here) at their positions in the
// prompt ids, the second identical request attaches to the first's entry
// at the deepest cut (position 4 of "ab|cd|ef": the image of the boundary
// at 5), "prefix_cache": false opts out, a non-boolean is refused by name,
// and /v1/metrics reports the cache.

// ---------------------------------------------------------------------------
// M9's malformed-HTTP fuzzing (2026-09-05): a byte-level mutator over the
// server's limit ladder. Valid requests (health, models, chat, legacy
// completions, a stream, a tools call) are mutated — bit flips, byte
// insertions and deletions, truncations, duplicated slices, hostile
// Content-Length values, a chunked Transfer-Encoding, oversized request
// lines, header floods past the 16 KiB cap, JSON garbage and invalid
// UTF-8 in the body, pipelined pairs, foreign HTTP versions, pure binary —
// and delivered whole, in fragments, half-closed or abandoned. The server
// must answer (any status), wait for more (an incomplete request) or
// close; it must never crash, wedge, or stop serving: after the storm a
// well-formed health probe and a chat completion answer exactly as before.
// Deterministic under DGPP_FUZZ_SEED; DGPP_FUZZ_ITERS scales the run
// (ctest's default is short; the ASan run goes long).
// ---------------------------------------------------------------------------
class FuzzConn {
 public:
  explicit FuzzConn(uint16_t port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    require(fd_ >= 0, "fuzz socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    require(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "fuzz inet_pton");
    require(::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
            "fuzz connect");
    int yes = 1;
    ::setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
  }
  ~FuzzConn() {
    if (fd_ >= 0) ::close(fd_);
  }
  FuzzConn(const FuzzConn&) = delete;
  FuzzConn& operator=(const FuzzConn&) = delete;
  // Sends what it can; a peer that already closed (a 431 + close) is fine.
  void send_lossy(std::string_view s) {
    size_t off = 0;
    while (off < s.size()) {
      const ssize_t put = ::send(fd_, s.data() + off, s.size() - off, MSG_NOSIGNAL);
      if (put <= 0) return;
      off += static_cast<size_t>(put);
    }
  }
  void half_close() { ::shutdown(fd_, SHUT_WR); }
  // Whatever arrives within the budget; true when the peer closed.
  std::string read_some(int timeout_ms, bool* closed) {
    std::string out;
    *closed = false;
    int waited = 0;
    while (waited < timeout_ms) {
      pollfd p{fd_, POLLIN, 0};
      const int r = ::poll(&p, 1, 10);
      if (r < 0) break;
      if (r == 0) {
        waited += 10;
        continue;
      }
      char buf[4096];
      const ssize_t n = ::recv(fd_, buf, sizeof buf, 0);
      if (n <= 0) {
        *closed = true;
        break;
      }
      out.append(buf, static_cast<size_t>(n));
    }
    return out;
  }

 private:
  int fd_ = -1;
};

DGPP_TEST(serve_fuzz_malformedHttpNeverBreaksTheServer) {
  ServiceRig rig(/*queue_limit=*/8);
  uint64_t seed = 0x9e3779b97f4a7c15ull;
  int iters = 800;
  if (const char* s = std::getenv("DGPP_FUZZ_SEED"); s && *s) seed = std::strtoull(s, nullptr, 0);
  if (const char* s = std::getenv("DGPP_FUZZ_ITERS"); s && *s) iters = std::atoi(s);
  auto next = [&]() {  // splitmix64
    seed += 0x9e3779b97f4a7c15ull;
    uint64_t z = seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  const auto pick = [&](size_t n) { return n == 0 ? size_t{0} : static_cast<size_t>(next() % n); };
  const auto framed = [](const std::string& method, const std::string& path,
                         const std::string& body) {
    std::string r = method + " " + path + " HTTP/1.1\r\nHost: t\r\n";
    if (!body.empty())
      r += "Content-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n";
    return r + "\r\n" + body;
  };
  const std::vector<std::string> templates = {
      framed("GET", "/health", ""),
      framed("GET", "/v1/models", ""),
      framed("POST", "/v1/chat/completions", chat_body("abcd", 2)),
      framed("POST", "/v1/chat/completions", chat_body("abcd", 3, ",\"stream\":true")),
      framed("POST", "/v1/completions",
             "{\"model\":\"" + kModel + "\",\"prompt\":\"abcd\",\"max_tokens\":2}"),
      framed("POST", "/v1/chat/completions",
             chat_body("abcd", 2, kWeatherTools + ",\"tool_choice\":\"auto\"")),
      framed("POST", "/v1/chat/completions",
             chat_body("abcd", 2, ",\"temperature\":0.7,\"top_p\":0.9,\"logprobs\":true,"
                                  "\"top_logprobs\":2,\"seed\":7")),
  };
  const char* cl_values[] = {"-1", "0", "99999999999", "abc", "1e9", "", "4294967296",
                             "18446744073709551616", " 12", "12 13", "0x10"};
  size_t answered = 0, silent = 0, closed_on_us = 0;
  std::map<std::string, size_t> statuses;
  for (int it = 0; it < iters; ++it) {
    std::string req = templates[pick(templates.size())];
    const int k = 1 + static_cast<int>(pick(4));
    for (int m = 0; m < k; ++m) {
      switch (pick(13)) {
        case 0: if (!req.empty()) req[pick(req.size())] ^= static_cast<char>(1 << pick(8)); break;
        case 1: if (!req.empty()) req.erase(pick(req.size()), 1); break;
        case 2: req.insert(pick(req.size() + 1), 1, static_cast<char>(next() & 0xff)); break;
        case 3: req.resize(pick(req.size() + 1)); break;
        case 4: {
          if (req.empty()) break;
          const size_t a = pick(req.size()), n = pick(req.size() - a + 1);
          req.insert(pick(req.size() + 1), req.substr(a, n));
          break;
        }
        case 5: {
          const size_t at = req.find("Content-Length: ");
          if (at == std::string::npos) break;
          const size_t end = req.find("\r\n", at);
          req.replace(at + 16, end - (at + 16), cl_values[pick(sizeof cl_values / sizeof *cl_values)]);
          break;
        }
        case 6: {
          const size_t at = req.find("\r\n");
          if (at != std::string::npos) req.insert(at + 2, "Transfer-Encoding: chunked\r\n");
          break;
        }
        case 7: req = "GET /" + std::string(pick(24 * 1024), 'a') + " HTTP/1.1\r\nHost: t\r\n\r\n" + req; break;
        case 8: {
          const size_t at = req.find("\r\n");
          if (at == std::string::npos) break;
          std::string flood;
          const size_t n = 1 + pick(700);
          for (size_t i = 0; i < n; ++i) flood += "X-F" + std::to_string(i) + ": " + std::string(1 + pick(40), 'y') + "\r\n";
          req.insert(at + 2, flood);
          break;
        }
        case 9: {
          const size_t at = req.find("\r\n\r\n");
          if (at == std::string::npos) break;
          std::string body;
          switch (pick(6)) {
            case 0: body = std::string(1 + pick(200), '{'); break;
            case 1: body = "{\"messages\":[{\"role\":\"user\",\"content\":\"\xff\xfe\xc3\x28\"}],\"model\":\"" + kModel + "\"}"; break;
            case 2: body = "{\"model\":\"" + kModel + "\",\"messages\":[],\"max_tokens\":1e400}"; break;
            case 3: body = "[" + std::string(pick(5000), '[') + "]"; break;
            case 4: body = "{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"user\",\"content\":" + std::to_string(next()) + "}],\"max_tokens\":-5,\"temperature\":\"hot\",\"tools\":{},\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":\"^\"}}}}}}"; break;
            default: for (size_t i = 0; i < 1 + pick(300); ++i) body.push_back(static_cast<char>(next() & 0xff)); break;
          }
          req = req.substr(0, at + 4) + body;
          const size_t cl = req.find("Content-Length: ");
          if (cl != std::string::npos && pick(2) == 0) {
            const size_t end = req.find("\r\n", cl);
            req.replace(cl + 16, end - (cl + 16), std::to_string(body.size()));
          }
          break;
        }
        case 10: req += templates[pick(templates.size())]; break;
        case 11: {
          const size_t at = req.find("HTTP/1.1");
          if (at != std::string::npos) req.replace(at, 8, pick(2) ? "HTTP/1.0" : "HTTP/2.0");
          break;
        }
        default: {
          req.clear();
          for (size_t i = 0; i < 1 + pick(600); ++i) req.push_back(static_cast<char>(next() & 0xff));
          break;
        }
      }
    }
    FuzzConn c(rig.port());
    const size_t style = pick(10);
    if (style < 7) {
      c.send_lossy(req);
    } else {
      size_t off = 0;
      const size_t pieces = 1 + pick(5);
      for (size_t p = 0; p < pieces && off < req.size(); ++p) {
        const size_t n = p + 1 == pieces ? req.size() - off : 1 + pick(req.size() - off);
        c.send_lossy(std::string_view(req).substr(off, n));
        off += n;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    if (style == 8) c.half_close();
    if (style == 9) continue;  // abandoned without reading
    bool closed = false;
    const std::string got = c.read_some(style == 8 ? 200 : 40, &closed);
    if (got.rfind("HTTP/1.1 ", 0) == 0) {
      ++answered;
      ++statuses[got.substr(9, 3)];
    } else if (closed) {
      ++closed_on_us;
    } else {
      require(got.empty(), "a reply that is not an HTTP/1.1 status line: " + got.substr(0, 80));
      ++silent;
    }
  }
  // The server is unharmed: a health probe and a completion as in the
  // first test, on fresh connections.
  {
    Client h(rig.port());
    h.send_all("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string health = h.read_until("}", 3000);
    require(health.find("200 ") != std::string::npos && health.find("\"status\":\"ok\"") != std::string::npos,
            "after the fuzz storm /health still answers: " + health.substr(0, 200));
  }
  {
    const std::string resp = post_chat(rig, chat_body("abcd", 3), "usage", 5000);
    require(resp.find("200 ") != std::string::npos &&
                resp.find("\"content\":\"" + fake_text(4, 3) + "\"") != std::string::npos,
            "after the fuzz storm a completion answers exactly: " + resp.substr(0, 300));
  }
  require(!rig.failed.load() && !rig.service.failed(), "the engine never failed");
  std::string table;
  for (const auto& [code, n] : statuses) table += code + ":" + std::to_string(n) + " ";
  DGPP_LOG_INFO("fuzz: {} iterations, {} answered ({}), {} closed on us, {} silent (incomplete requests)",
                iters, answered, table, closed_on_us, silent);
  require(statuses.count("400") + statuses.count("431") + statuses.count("413") +
                  statuses.count("411") + statuses.count("501") > 0,
          "the limit ladder was exercised");
}

DGPP_TEST(serve_garbageAfterAPendingOneShot_waitsThenClosesCleanly) {
  // The fuzzer's second find (ASan, 2026-09-05): a valid one-shot followed
  // on the same connection by a malformed request. The server used to
  // parse the garbage at once, answer 400 with close, and free the
  // connection at the pass's sweep without telling the service, whose
  // pending record still held the writer — a use-after-free when the
  // engine's answer arrived. Two fixes: every close of a tagged connection
  // notifies the handler (defense in depth), and a connection carries one
  // request at a time — the garbage waits in the buffer behind the pending
  // one-shot, is parsed after its answer, and the 400 + close then dangles
  // nothing. Nothing is cancelled; the service serves on.
  ServiceRig rig(/*queue_limit=*/8);
  rig.gate = true;  // the one-shot stays pending in the scheduler
  Client c(rig.port());
  const std::string body = chat_body("abcd", 4);
  c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body + "GARBAGE\r\n\r\n");
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  require(c.read_available(50).empty(),
          "the garbage waits behind the pending one-shot (nothing answered yet)");
  rig.gate = false;
  const std::string raw = c.read_until("malformed request line", 5000);
  const size_t ok = raw.find("HTTP/1.1 200");
  const size_t bad = raw.find("HTTP/1.1 400");
  require(ok != std::string::npos && bad != std::string::npos && ok < bad &&
              raw.find("\"content\":\"" + fake_text(4, 4) + "\"") != std::string::npos,
          "the one-shot's exact answer, then the 400 for the garbage: " + raw.substr(0, 400));
  for (int i = 0; i < 200 && !rig.service.drained(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  require(rig.service.drained(), "nothing owed to a closed connection");
  {
    Client m(rig.port());
    m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string metrics = m.read_until("engine_failed", 2000);
    require(metrics.find("\"requests_cancelled\":0") != std::string::npos,
            "nothing was orphaned or cancelled: " + metrics.substr(0, 300));
  }
  const std::string resp = post_chat(rig, chat_body("abcd", 3), "usage", 5000);
  require(resp.find("\"content\":\"" + fake_text(4, 3) + "\"") != std::string::npos,
          "the service serves on: " + resp.substr(0, 200));
}

DGPP_TEST(serve_pipelinedRequests_areAnsweredOneAtATimeInOrder) {
  // The fuzzer's third find (ASan, 2026-09-05): two requests pipelined on
  // one connection were dispatched back to back, the second overwrote the
  // connection's disconnect tag, and the first record's writer was freed
  // at the close without notice. The server now reads one request at a
  // time per connection: the second waits in the buffer until the first is
  // answered, then is parsed at the loop's tail. Both answers arrive, in
  // order, each exact.
  ServiceRig rig(/*queue_limit=*/8);
  rig.gate = true;  // the first request stays pending while the second is buffered
  Client c(rig.port());
  const std::string b1 = chat_body("abcd", 2), b2 = chat_body("abcd", 3);
  const auto framed = [](const std::string& b) {
    return "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
           "Content-Type: application/json\r\nContent-Length: " +
           std::to_string(b.size()) + "\r\n\r\n" + b;
  };
  c.send_all(framed(b1) + framed(b2));
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  require(c.read_available(50).empty(), "nothing answered while the engine is held");
  rig.gate = false;
  std::string raw;
  for (int i = 0; i < 400; ++i) {
    raw += c.read_available(20);
    size_t n = 0, at = 0;
    while ((at = raw.find("HTTP/1.1 200", at)) != std::string::npos) { ++n; at += 12; }
    if (n >= 2 && raw.rfind("usage") != std::string::npos && raw.find("usage") != raw.rfind("usage")) break;
  }
  const size_t first = raw.find("\"content\":\"" + fake_text(4, 2) + "\"");
  const size_t second = raw.find("\"content\":\"" + fake_text(4, 3) + "\"");
  require(first != std::string::npos && second != std::string::npos && first < second,
          "both pipelined answers, in order: " + raw.substr(0, 400));
  require(rig.service.drained(), "nothing owed");
}

std::pair<std::string, std::string> utf8_completion_text(
    const std::string& response, bool chat, bool stream) {
  require(response.find("200 OK") != std::string::npos, "UTF-8 request succeeds");
  // Check the entire wire response, including logprob strings and each SSE
  // payload, with scalar-value validation independent of the serving helper.
  dgpp::test::require_utf8(response);
  std::string content, reasoning;
  const auto inspect = [&](const dgpp::minijson::Value& root) {
    for (const auto& choice : root.at("choices").items()) {
      const auto& message = chat ? choice.at(stream ? "delta" : "message") : choice;
      if (const auto* field = message.find(chat ? "content" : "text"); field && field->is_string())
        content += field->as_string();
      if (const auto* field = message.find("reasoning_content"); field && field->is_string())
        reasoning += field->as_string();
    }
  };
  if (stream) {
    require(response.find("data: [DONE]") != std::string::npos, "UTF-8 stream finishes");
    for (size_t at = 0; (at = response.find("data: ", at)) != std::string::npos;) {
      at += 6;
      const auto end = response.find("\n\n", at);
      require(end != std::string::npos, "complete SSE payload");
      const auto payload = response.substr(at, end - at);
      if (payload == "[DONE]") break;
      dgpp::test::require_utf8(payload);
      inspect(dgpp::minijson::parse(payload).root);
      at = end + 2;
    }
  } else {
    const auto start = response.find("\r\n\r\n");
    require(start != std::string::npos, "complete response headers");
    inspect(dgpp::minijson::parse(std::string_view(response).substr(start + 4)).root);
  }
  return {content, reasoning};
}

std::string post_utf8_completion(ServiceRig& rig, bool chat, bool stream,
                                 const std::string& quoted_prompt,
                                 const std::string& extra = "",
                                 const std::string& until = "") {
  const std::string input = chat ? "\"messages\":[{\"role\":\"user\",\"content\":" + quoted_prompt + "}]"
                                 : "\"prompt\":" + quoted_prompt;
  const std::string body = "{\"model\":\"" + kModel + "\"," + input +
      ",\"max_tokens\":256" + (stream ? ",\"stream\":true" : "") + extra + "}";
  Client client(rig.port());
  client.send_all(std::string("POST /v1/") + (chat ? "chat/completions" : "completions") +
      " HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body);
  return client.read_until(until.empty() ? (stream ? "\r\n0\r\n\r\n" : "usage") : until, 5000);
}

DGPP_TEST(serve_incremental_decode_preserves_text_with_linear_work) {
  const std::string text = "é📭中" + std::string(72, 'x') + "\n";
  for (const bool chat : {false, true}) {
    ServiceRig rig(8, model_defaults(), false, std::nullopt, chat);
    // Several accepted tokens per pass must still be decoded only once.
    rig.engine.tokens_per_step = 4;
    const auto script = script_of(rig, chat ? text + "</think>" + text : text);
    rig.engine.script(chat ? 5 : 4, script);
    for (const bool stream : {false, true}) {
      rig.frontend.decoded_ids = 0;
      const auto response = post_utf8_completion(rig, chat, stream, "\"abcd\"");
      const auto [content, reasoning] = utf8_completion_text(response, chat, stream);
      require(content == text && reasoning == (chat ? text : ""),
              "streamed and one-shot text match the full decoded output");
      require(rig.frontend.decoded_ids.load() <= script.size(),
              "completion and chat text must decode a linear number of ids");
      require(response.find("\"finish_reason\":\"stop\"") != std::string::npos,
              "the skipped EOS still finishes the request normally");
    }
  }
}

DGPP_TEST(serve_utf8_escapedAndRawPromptsReachFrontendIdentically) {
  const std::string text = "📭🏢𠀀";
  for (const bool chat : {false, true}) {
    ServiceRig rig(8, model_defaults(), false, std::nullopt, chat);
    rig.pass_delay_ms = 2;
    rig.engine.script(text.size() + (chat ? 1 : 0),
                      script_of(rig, chat ? text + "</think>" + text : text));
    for (const bool stream : {false, true}) {
      for (const std::string& prompt : {"\"" + text + "\"",
                                      std::string(R"("\ud83d\udced\ud83c\udfe2\ud840\udc00")")}) {
        const auto response = post_utf8_completion(rig, chat, stream, prompt);
        const auto [content, reasoning] = utf8_completion_text(response, chat, stream);
        require(content == text && reasoning == (chat ? text : ""),
                "escaped and raw supplementary characters survive both response modes");
        if (chat) {
          const auto globals = rig.frontend.last_globals();
          require(dgpp::minijson::parse(globals).root.at("messages").items().front().at("content").as_string() == text,
                  "the frontend receives correct UTF-8 from escaped input");
        }
      }
    }
  }
}

DGPP_TEST(serve_utf8_invalidOutputIsReplacedInContentReasoningAndLogprobs) {
  const std::string bytes = "\xED\xA0\xBD|\xED\xB3\xAD|\xC0\x80|\xE0\x80\x80|"
                            "\xF0\x80\x80\x80|\xF4\x90\x80\x80|\xF5\x80\x80\x80|"
                            "\xE2\x82" "A|📭\xE2\x82";
  const std::string expected = "���|���|��|���|����|����|����|�A|📭�";
  for (const bool chat : {false, true}) {
    ServiceRig rig(8, model_defaults(), true, std::nullopt, chat);
    rig.pass_delay_ms = 2;
    rig.engine.script(chat ? 5 : 4, script_of(rig, chat ? bytes + "</think>" + bytes : bytes));
    for (const bool stream : {false, true}) {
      const auto response = post_utf8_completion(rig, chat, stream, "\"abcd\"",
          chat ? ",\"logprobs\":true,\"top_logprobs\":2" : ",\"logprobs\":2");
      const auto [content, reasoning] = utf8_completion_text(response, chat, stream);
      require(content == expected && reasoning == (chat ? expected : ""),
              "invalid UTF-8 is replaced without losing following valid characters");
    }
  }
}

DGPP_TEST(serve_utf8_malformedHexEscapesAreBadRequests) {
  ServiceRig rig;
  for (const bool chat : {false, true}) {
    for (const char* prompt : {R"("\u12xz")", R"("\ud83d\udcez")", R"("\ud83d\u123")"}) {
      const auto response = post_utf8_completion(rig, chat, false, prompt, "", "\"error\"");
      require(response.find("400 Bad Request") != std::string::npos,
              "malformed hex is rejected before generation");
    }
  }
}

DGPP_TEST(serve_utf8_aCharacterSplitAcrossTokensIsHeldUntilComplete) {
  // The soak's find: a byte-level BPE token can end inside a
  // multi-byte character, and the delta carried its bytes as they came —
  // a JSON text that is not UTF-8, on which a strict client (Python's
  // json.loads over the payload bytes) raised; the soak's chat workers died
  // on the first accented name. A stream now holds an incomplete trailing
  // sequence back until the next delta completes it, renders one still
  // held at the end as U+FFFD, and a one-shot's cap-cut last character
  // becomes U+FFFD too. The fake tokenizer decodes ids below 256 to single
  // bytes, so "é" is the two tokens 0xC3 0xA9 and a lone 0xE2 an
  // incomplete character.
  ServiceRig rig(/*queue_limit=*/8);
  rig.engine.script(4, {0xC3, 0xA9, 'x', 0xE2});  // é, x, then a cut character
  const std::string want_e = std::string("\xC3\xA9");
  const std::string fffd = std::string("\xEF\xBF\xBD");
  {
    Client c(rig.port());
    const std::string body = chat_body("abcd", 4, ",\"stream\":true");
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string raw = c.read_until("data: [DONE]", 5000);
    // The split character arrives whole, never as a lone lead byte; the
    // cut one at the end arrives as U+FFFD; every content string is UTF-8.
    require(raw.find("\"content\":\"" + want_e + "\"") != std::string::npos,
            "the split character is delivered whole: " + raw.substr(0, 400));
    require(raw.find("\"content\":\"\xC3\"") == std::string::npos &&
                raw.find("\"content\":\"\xE2\"") == std::string::npos,
            "no delta ends inside a character");
    require(raw.find("\"content\":\"" + fffd + "\"") != std::string::npos,
            "the cap-cut character becomes U+FFFD: " + raw.substr(raw.size() > 500 ? raw.size() - 500 : 0));
    size_t at = 0;
    while ((at = raw.find("\"content\":\"", at)) != std::string::npos) {
      at += 11;
      const size_t end = raw.find('"', at);
      const std::string piece = raw.substr(at, end - at);
      dgpp::test::require_utf8(piece);
      at = end;
    }
  }
  // The one-shot: "éx" and the cut character as U+FFFD.
  const std::string resp = post_chat(rig, chat_body("abcd", 4), "usage", 5000);
  require(resp.find("\"content\":\"" + want_e + "x" + fffd + "\"") != std::string::npos,
          "the one-shot's content is UTF-8 with the cut character replaced: " + resp.substr(0, 400));
  // The legacy route streams the same discipline.
  {
    Client c(rig.port());
    const std::string body = "{\"model\":\"" + kModel + "\",\"prompt\":\"abcd\",\"max_tokens\":4,\"stream\":true}";
    c.send_all("POST /v1/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string raw = c.read_until("data: [DONE]", 5000);
    // (The legacy path coalesces the tokens a flush finds pending, so the
    // character may share its delta with the "x" that follows it.)
    require(raw.find("\"text\":\"" + want_e) != std::string::npos &&
                raw.find("\"text\":\"\xC3\"") == std::string::npos &&
                raw.find("\"text\":\"" + fffd + "\"") != std::string::npos,
            "the legacy stream holds the split character and replaces the cut one: " + raw.substr(0, 4000));
  }
}

DGPP_TEST(serve_prefixCache_boundariesAttachOptOutAndMetrics) {
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/false,
                 /*reasoning_in_content=*/false, dgpp::sched::AdmissionPolicy{},
                 /*prefix_slots=*/4);
  const auto post = [&](const std::string& body) {
    Client c(rig.port());
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    return c.read_until("usage", 5000) + c.read_available(300);
  };
  // The message content field, JSON-escaped as the wire carries it.
  const auto content_of = [](const std::string& resp) {
    const size_t a = resp.find("\"content\":\"");
    if (a == std::string::npos) return std::string();
    const size_t b = resp.find("\"}", a);
    return b == std::string::npos ? std::string() : resp.substr(a, b - a);
  };
  const std::string first = post(chat_body("ab|cd|ef", 3));
  const std::string second = post(chat_body("ab|cd|ef", 3));
  require(first.find("200 OK") != std::string::npos && second.find("200 OK") != std::string::npos,
          "both requests answer: " + first.substr(0, 120));
  const std::string want = content_of(first);
  require(want.size() > 11 && content_of(second) == want,
          "identical answers, hot and cold: " + second.substr(0, 400));
  std::vector<std::string> ops = rig.engine.prefix_ops();
  // The first: an entry at cut 4, a rolling snapshot at 8 (the prompt end,
  // aligned), the close entry from it. The second: the attach at 4, its
  // own rolling at 8 (a duplicate of the close entry — released).
  std::string joined;
  for (const std::string& op : ops) joined += op + " ";
  require(joined.find("N:0:4 ") != std::string::npos && joined.find("X:0:4 ") != std::string::npos,
          "prefix ops: " + joined);

  const std::string out = post(chat_body("ab|cd|ef", 3, ",\"prefix_cache\":false"));
  require(out.find("200 OK") != std::string::npos && content_of(out) == want,
          "the opted-out request answers the same: " + out.substr(0, 400));
  require(rig.engine.prefix_ops().size() == ops.size(), "opted out: no prefix ops");
  const std::string bad = post(chat_body("ab|cd|ef", 3, ",\"prefix_cache\":3"));
  require(bad.find("400") != std::string::npos &&
              bad.find("\"param\":\"prefix_cache\"") != std::string::npos,
          "a non-boolean prefix_cache is refused by name: " + bad.substr(0, 300));

  Client metrics(rig.port());
  metrics.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
  const std::string met = metrics.read_available(800);
  require(met.find("\"prefix_cache\":{\"enabled\":true,\"slots\":4") != std::string::npos &&
              met.find("\"hits\":1,\"misses\":1,\"tokens_saved\":4") != std::string::npos &&
              met.find("\"ttft_hit_count\":1") != std::string::npos &&
              met.find("\"ttft_miss_count\":2") != std::string::npos,
          "metrics: " + met);
}

// The opening of a chat holds its tools and leading system messages, whichever
// of them it has. 0 without either, -1 when the template cannot render them alone.
DGPP_TEST(serve_openingBoundary_coversWhatThePromptOpensWith) {
  class Rows : public FakeFrontend {
   public:
    bool whole_chat_only = false;
    ChatInput prepare_chat(const dgpp::minijson::Value& globals) const override {
      ChatInput out;
      const auto part = [&](int64_t marker, const std::string& text) {
        out.tokens.push_back(marker);
        for (const char c : text) out.tokens.push_back(1000 + static_cast<unsigned char>(c));
      };
      const auto& messages = globals.at("messages").items();
      if (whole_chat_only && messages.back().at("content").as_string() != "ask")
        throw std::invalid_argument("the template needs the whole conversation");
      if (const auto* tools = globals.find("tools"); tools && !tools->items().empty())
        part(1, "tools");
      for (const auto& m : messages)
        part(m.at("role").as_string() == "user" ? 3 : 2, std::string(m.at("content").as_string()));
      part(4, "");
      return out;
    }
  } frontend;
  const auto at = [&](const std::string& body) {
    const std::string json = "{" + body + "}";  // the parsed values point into it
    const auto doc = dgpp::minijson::parse(json);
    const auto prompt = frontend.prepare_chat(doc.root).tokens;
    return dgpp::serve::opening_boundary(frontend, doc.root, prompt,
                                         dgpp::serve::role_boundaries(prompt, {1, 2, 3, 4}, -1));
  };
  const std::string tools = "\"tools\":[{\"type\":\"function\"}],";
  const std::string sys = "{\"role\":\"system\",\"content\":\"rules\"},";
  const std::string more = "{\"role\":\"developer\",\"content\":\"more\"},";
  const std::string ask = "{\"role\":\"user\",\"content\":\"ask\"}";
  require(at("\"messages\":[" + sys + ask + "]") == 6, "a system prompt");
  require(at("\"messages\":[" + sys + more + ask + "]") == 11, "two system messages");
  require(at(tools + "\"messages\":[" + ask + "]") == 6, "tools without a system prompt");
  require(at(tools + "\"messages\":[" + sys + ask + "]") == 12, "tools and a system prompt");
  require(at("\"messages\":[" + ask + "]") == 0, "neither");
  frontend.whole_chat_only = true;
  require(at("\"messages\":[" + sys + ask + "]") == -1,
          "a template that refuses the opening alone");
}

// The head snapshot stands where the leading system messages end, whatever
// breaks the template puts before that. The fake arena aligns at 4.
DGPP_TEST(serve_prefixCache_headSnapshotStandsBeforeTheFirstUserMessage) {
  dgpp::sched::AdmissionPolicy policy;
  policy.prefix_head_snapshots = true;
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/false,
                 /*reasoning_in_content=*/false, policy, /*prefix_slots=*/8);
  const auto post = [&](const std::string& messages) {
    const std::string body =
        "{\"model\":\"" + kModel + "\",\"messages\":[" + messages + "],\"max_tokens\":1}";
    Client c(rig.port());
    c.send_all(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
        "Content-Type: application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("usage", 5000) + c.read_available(300);
    require(resp.find("200 OK") != std::string::npos,
            "the request answers: " + resp.substr(0, 200));
  };
  // "tool|" ends at 4, the system text at 12; the user's marker is at 12.
  const std::string sys = "{\"role\":\"system\",\"content\":\"tool|systems\"},";
  post(sys + "{\"role\":\"user\",\"content\":\"|first one|end\"}");
  const size_t before = rig.engine.prefix_ops().size();
  post(sys + "{\"role\":\"user\",\"content\":\"|other two|end\"}");
  std::string joined;
  for (const std::string& op : rig.engine.prefix_ops()) joined += op + " ";
  const auto ops = rig.engine.prefix_ops();
  bool attached = false;
  for (size_t i = before; i < ops.size(); ++i)
    attached = attached ||
               (ops[i][0] == 'X' && ops[i].size() > 3 && ops[i].substr(ops[i].rfind(':')) == ":12");
  require(attached, "the second conversation attaches at the system prompt's end: " + joined);
}

// A request that opts out of the cache stops where a cold cached one does,
// sparse cuts or not: the service names both the end of the opening.
DGPP_TEST(serve_prefixCache_optedOutRequestStopsWhereAColdOneDoes) {
  for (const bool sparse : {false, true}) {
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_head_snapshots = true;
    policy.prefill_sparse_cuts = sparse;
    policy.prefill_budget_tokens = 16;
    std::vector<std::vector<int64_t>> stops;
    for (const std::string cache : {"true", "false"}) {
      ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                     /*can_sample=*/false, std::nullopt, /*with_markers=*/false,
                     /*reasoning_in_content=*/false, policy, /*prefix_slots=*/8, {}, std::nullopt,
                     0, 0, /*resumable_prefill=*/true);
      // "tool|" ends at 4, the system text at 12, then four short messages.
      const std::string out =
          post_chat(rig, "{\"model\":\"" + kModel +
                             "\",\"messages\":[{\"role\":\"system\",\"content\":\"tool|systems\"},"
                             "{\"role\":\"user\",\"content\":\"|one|two|six|end\"}],"
                             "\"max_tokens\":1,\"prefix_cache\":" + cache + "}",
                    "reasoning_tokens\":");
      require(out.find("200 OK") != out.npos, "the request answers: " + out.substr(0, 200));
      const auto seen = rig.engine.prefill_stops();
      std::string shown = cache + (sparse ? " sparse" : "") + ":";
      for (const auto& walk : seen) {
        shown += " |";
        for (const int64_t b : walk) shown += " " + std::to_string(b);
      }
      require(seen.size() == 1, "one prefill: " + shown);
      stops.push_back(seen[0]);
      if (cache == "true") {
        Client m(rig.port());
        m.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\n\r\n");
        const std::string metrics = m.read_until("partial_hits_on", 2000);
        const std::string want = sparse ? "\"sparse_cuts_on\":true" : "\"sparse_cuts_on\":false";
        require(metrics.find(want) != metrics.npos, "metrics reports sparse_cuts_on: " + metrics);
      }
    }
    require(stops[0] == stops[1], "both walks stop at the same boundaries");
    require(std::count(stops[0].begin(), stops[0].end(), 12) == 1, "the opening's end is a stop");
    require(stops[0].size() == (sparse ? 3u : 5u),
            "the stops: " + std::to_string(stops[0].size()));
  }
}

// A template that writes no generation prompt: the model opens its turn
// with its own marker ('^' here), so a prompt has no marker at its end. The
// cuts then stand one token before every change of speaker and at the last
// token of a prompt the model answers. The fake arena aligns at 4.
DGPP_TEST(serve_prefixCache_cutsAtTurnEndsWhenTheModelOpensItsTurn) {
  struct Switch {
    Switch() { FakeFrontend::model_opens_turn = true; }
    ~Switch() { FakeFrontend::model_opens_turn = false; }
  } on;
  ServiceRig rig(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                 /*can_sample=*/false, std::nullopt, /*with_markers=*/false,
                 /*reasoning_in_content=*/false, dgpp::sched::AdmissionPolicy{},
                 /*prefix_slots=*/8);
  const auto post = [&](const std::string& content) {
    const std::string body = chat_body(content, 3);
    Client c(rig.port());
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("usage", 5000) + c.read_available(300);
    require(resp.find("200 OK") != std::string::npos, "the request answers: " + resp.substr(0, 160));
    return resp;
  };
  const auto ops_since = [&](size_t from) {
    const std::vector<std::string> ops = rig.engine.prefix_ops();
    std::string joined;
    for (size_t i = from; i < ops.size(); ++i) joined += ops[i] + " ";
    return joined;
  };
  const auto has = [](const std::string& joined, const std::string& op) { return joined.find(op) != std::string::npos; };

  // A prompt of nine tokens with no marker past its first: its end, position
  // 8, is the cut. The first request stores the state there and an
  // identical one attaches to it.
  size_t mark = 0;
  const std::string first = post("|abcdefgh");
  std::string ops = ops_since(mark);
  require(has(ops, "N:0:8 ") && !has(ops, "X:"), "a snapshot at the prompt's last token: " + ops);
  mark = rig.engine.prefix_ops().size();
  const std::string again = post("|abcdefgh");
  ops = ops_since(mark);
  require(has(ops, "X:0:8 "), "the repeated prompt attaches at its last token: " + ops);
  require(again.find("\"cached_tokens\":8") != std::string::npos, "the usage reports the attach: " + again.substr(0, 600));

  // The next turn: the same nine tokens, the model's answer under its own
  // marker at 9, the user's marker at 12. Both changes of speaker cut one
  // token earlier (8 and 11, the latter's aligned image is 8), and the
  // prompt's end cuts at 16. The turn attaches at 8 and stores 16.
  mark = rig.engine.prefix_ops().size();
  post("|abcdefgh^xy|pqrs");
  ops = ops_since(mark);
  require(has(ops, "X:0:8 ") && has(ops, "N:0:16 "), "the next turn attaches at the turn's end and stores its own: " + ops);

  // A marker that continues the same speaker cuts at itself: '|' at 4
  // after '|' at 0. The deepest cut is still the prompt's end, 12.
  mark = rig.engine.prefix_ops().size();
  post("|xyz|uvwxyzab");
  ops = ops_since(mark);
  require(has(ops, "N:0:12 "), "the end of a prompt with two parts of one speaker: " + ops);

  // A prompt that ends inside the model's own block is continued, not
  // answered: no cut at its end. The change of speaker at 8 cuts at 7,
  // whose aligned image is 4.
  mark = rig.engine.prefix_ops().size();
  post("|mnopqrs^tuvw");
  ops = ops_since(mark);
  require(has(ops, "N:0:4 ") && !has(ops, "N:0:12 "), "a prompt the model continues takes no cut at its end: " + ops);
}

DGPP_TEST(serve_throughputLog_reports_unfinished_prefill_work) {
  using dgpp::serve::ThroughputLog;
  const auto now = ThroughputLog::Clock::now();
  ThroughputLog log(1.0, 0);
  dgpp::sched::Scheduler::Meters m;
  m.prefix_slots = 4;
  require(log.observe(m, nullptr, now).empty(), "prime the interval");
  m.active = m.prefilling = 1;
  m.prompt_tokens = m.prompt_tokens_computed = 256;
  m.prefill_ms = 512;
  const auto line = log.observe(m, nullptr, now + std::chrono::seconds(1));
  require(line.find("prefill 0 prompts / 256 tok, 256 tok/s, 2.00 ms/tok (51 % of wall), 0 tok cached") !=
              std::string::npos && line.find("1 prefilling") != std::string::npos,
          "partial work has a rate without invented completed prompts or cache hits: " + line);
}

DGPP_TEST(serve_throughputLog_oneLinePerIntervalWithTheDeltas_thenQuiet) {
  // GIVEN a 10-second throughput line on rank 0 with an injected clock,
  using dgpp::serve::ServiceCounts;
  using dgpp::serve::ThroughputLog;
  using Clock = ThroughputLog::Clock;
  const std::string::size_type npos = std::string::npos;
  ThroughputLog log(/*interval_s=*/10.0, /*rank=*/0);
  const Clock::time_point t0 = Clock::now();
  const auto at = [&](double s) {
    return t0 + std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(s));
  };
  dgpp::sched::Scheduler::Meters m;
  m.pool_blocks_total = 100;
  m.prefix_slots = 4;
  ServiceCounts sc;

  // THEN the first call primes the baseline and says nothing, and nothing
  // inside the interval speaks either, whatever happened.
  require(log.observe(m, &sc, at(0)).empty(), "priming is silent");
  m.prompts_prefilled = 1;
  m.prompt_tokens = 120;
  m.prompt_tokens_computed = 100;
  m.prefill_ms = 500.0;
  m.decode_steps = 200;
  m.decode_rows = 400;
  m.tokens_generated = 700;
  m.step_ms = 8000.0;
  m.active = 2;
  m.queued = 1;
  m.pool_blocks_in_use = 25;
  m.prefix_entries = 3;
  m.prefix_hits = 1;
  sc.requests_total = 3;
  sc.requests_shed = 1;
  require(log.observe(m, &sc, at(5)).empty(), "no line inside the interval");

  // At the interval: one line with the deltas as rates over the elapsed time.
  const std::string line = log.observe(m, &sc, at(10));
  // Decode leads: the interval's tok/s, the pace while
  // decoding (8000 ms over 700 tokens), the step, the counts and share.
  require(line.find("stats: rank 0 | 10.0 s | decode 70.0 tok/s, 11.4 ms/tok, "
                    "40.0 ms/step (200 steps / 700 tok, 80 % of wall)") != npos,
          "the decode group: " + line);
  require(line.find("| mtp ") == npos, "no MTP group unless asked: " + line);
  require(line.find("| prefill 1 prompt / 100 tok, 10 tok/s, 5.00 ms/tok, "
                    "500 ms avg (5 % of wall), 20 tok cached (1/1 hit)") != npos,
          "the prefill group: " + line);
  require(line.find("| live 2, queued 1 | pool 25/100 blocks (25 %) | prefix "
                    "cache 3/4 entries | requests +3 (shed 1, cancelled 0)") !=
              npos,
          "the state tail: " + line);
  // With MTP the yield group follows decode: 700 tokens over 400 request
  // rows is 1.75 per row, and the engine's per-position counts give the
  // measured acceptance of each draft (here depth 2: 150/200 and 90/200).
  {
    ThroughputLog mlog(10.0, /*rank=*/0, /*mtp=*/true);
    dgpp::sched::Scheduler::Meters zero;
    require(mlog.observe(zero, &sc, at(0)).empty(), "priming is silent (mtp)");
    m.mtp.depth = 2;
    m.mtp.attempts[0] = 200;
    m.mtp.accepts[0] = 150;
    m.mtp.attempts[1] = 200;
    m.mtp.accepts[1] = 90;
    const std::string ml = mlog.observe(m, &sc, at(10));
    require(ml.find("| mtp 1.75 tok/step/req, accept p1 75 % p2 45 % | prefill") != npos,
            "the MTP group: " + ml);
    m.mtp = {};
  }

  // The interval after the work ends writes one closing line of zeros ...
  m.active = 0;
  m.queued = 0;
  const std::string closing = log.observe(m, &sc, at(20));
  require(closing.find("| prefill 0 prompts / 0 tok") != npos &&
              closing.find("(0 steps / 0 tok, 0 % of wall)") != npos &&
              closing.find("| live 0, queued 0 |") != npos,
          "the closing line: " + closing);
  // ... and an idle world then stays quiet.
  require(log.observe(m, &sc, at(30)).empty() &&
              log.observe(m, &sc, at(40)).empty(),
          "an idle world stays quiet");
  // Work returning brings the line back, over the interval's true length.
  m.decode_steps = 201;
  m.decode_rows = 401;
  m.tokens_generated = 702;
  const std::string back = log.observe(m, &sc, at(52));
  require(back.find("| 12.0 s | decode") != npos &&
              back.find("(1 step / 2 tok, ") != npos &&
              back.find("| prefill 0 prompts") != npos,
          "the line returns with work: " + back);

  // A peer's line (no service counts) names its rank and carries none.
  ThroughputLog peer(10.0, /*rank=*/2);
  require(peer.observe(m, nullptr, at(0)).empty(), "peer priming is silent");
  m.decode_steps = 202;
  const std::string pl = peer.observe(m, nullptr, at(10));
  require(pl.find("stats: rank 2 | 10.0 s |") != npos &&
              pl.find("requests +") == npos,
          "a peer's line: " + pl);

  // Interval 0 disables the line entirely.
  ThroughputLog off(0.0, /*rank=*/1);
  require(!off.enabled() && off.observe(m, nullptr, at(0)).empty() &&
              off.observe(m, nullptr, at(100)).empty(),
          "interval 0 disables the line");
}

// A raw POST to /v1/completions (the legacy route), read through `until`.
std::string post_legacy(ServiceRig& rig, const std::string& body,
                        const std::string& until, int budget_ms = 5000) {
  Client c(rig.port());
  c.send_all("POST /v1/completions HTTP/1.1\r\nHost: t\r\n"
             "Content-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  return c.read_until(until, budget_ms);
}
DGPP_TEST(serve_promptLogprobs_rejectsUnsupportedScoringOnBothRoutes) {
  ServiceRig rig(8, model_defaults(), true);
  for (bool chat : {false, true}) {
    for (bool stream : {false, true}) {
      for (const std::string value :
           {"0", "1", "-1", "1.5", "true", "false", "\"0\"", "[]", "{}"}) {
        const std::string extra =
            ",\"prompt_logprobs\":" + value + (stream ? ",\"stream\":true" : "");
        const std::string body = chat ? chat_body("abcd", 2, extra)
                                      : "{\"model\":\"" + kModel +
                                            "\",\"prompt\":\"abcd\",\"max_tokens\":2" + extra + "}";
        const auto response = chat ? post_chat(rig, body, "unsupported_parameter")
                                   : post_legacy(rig, body, "unsupported_parameter");
        expect_invalid_request(response, "prompt_logprobs");
        require(response.find("\"code\":\"unsupported_parameter\"") != std::string::npos,
                "prompt scoring is explicitly unsupported, not silently ignored");
        require(response.find("text/event-stream") == std::string::npos,
                "reject before starting a stream");
      }
    }
  }
  require(rig.engine.armed().empty(), "unsupported scoring never reaches generation");
}

DGPP_TEST(serve_promptLogprobs_nullAndOmissionPreserveGeneratedLogprobs) {
  ServiceRig rig(8, model_defaults(), true);
  for (bool chat : {false, true}) {
    for (bool stream : {false, true}) {
      for (bool explicit_null : {false, true}) {
        const std::string extra = std::string(chat ? ",\"logprobs\":true" : ",\"logprobs\":1") +
                                  (explicit_null ? ",\"prompt_logprobs\":null" : "") +
                                  (stream ? ",\"stream\":true" : "");
        const std::string body = chat ? chat_body("abcd", 2, extra)
                                      : "{\"model\":\"" + kModel +
                                            "\",\"prompt\":\"abcd\",\"max_tokens\":2" + extra + "}";
        const std::string until = stream ? "[DONE]" : "usage";
        const auto response = chat ? post_chat(rig, body, until) : post_legacy(rig, body, until);
        require(response.starts_with("HTTP/1.1 200 OK"), "null is omission on both routes");
        require(response.find(chat ? "\"logprob\":-0.25" : "\"token_logprobs\":[-0.25") !=
                    std::string::npos,
                "generated-token logprobs remain available");
      }
    }
  }
}

DGPP_TEST(serve_parameters_duplicateFieldsRejectBeforeGeneration) {
  ServiceRig rig(8, model_defaults(), true);
  for (bool chat : {false, true}) {
    for (bool stream : {false, true}) {
      Client client(rig.port());
      const auto post = [&](const std::string& extra) {
        const std::string options = extra + (stream ? ",\"stream\":true" : "");
        const std::string body = chat ? chat_body("abcd", 2, options)
                                      : "{\"model\":\"" + kModel +
                                            "\",\"prompt\":\"abcd\",\"max_tokens\":2" + options +
                                            "}";
        client.send_all(
            std::string("POST ") + (chat ? "/v1/chat/completions" : "/v1/completions") +
            " HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body);
        return client.read_response(5000);
      };
      const size_t armed = rig.engine.armed().size();
      const auto admitted = rig.service.stats().requests_total;
      for (const auto& [extra, param] :
           {std::pair{R"(,"prompt_logprobs":null,"prompt_logprobs":0)", "prompt_logprobs"},
            std::pair{R"(,"prompt_logprobs":0,"prompt_logprobs":null)", "prompt_logprobs"},
            std::pair{R"(,"prompt_logprobs":null,"prompt_logprobs":null)", "prompt_logprobs"},
            std::pair{R"(,"prompt_logprobs":null,"\u0070rompt_logprobs":1)", "prompt_logprobs"},
            std::pair{R"(,"max_tokens":3)", "max_tokens"},
            std::pair{R"(,"model":"glm-5.3-flash-fp8")", "model"},
            std::pair{R"(,"logprobs":null,"logprobs":1)", "logprobs"},
            std::pair{R"(,"client_extension":null,"client_extension":{})", "client_extension"}}) {
        const auto response = post(extra);
        expect_invalid_request(response, param);
        require(response.find("text/event-stream") == std::string::npos,
                "duplicate fields never start SSE");
        if (!chat)
          require(response.find("\"code\":\"invalid_parameter\"") != std::string::npos,
                  "legacy duplicate fields use the invalid_parameter code");
      }
      require(rig.engine.armed().size() == armed && rig.service.stats().requests_total == admitted,
              "duplicate fields never reach admission or generation");
      const auto response =
          post(std::string(R"(,"prompt_logprobs":null,"logprobs":)") + (chat ? "true" : "1"));
      require(response.starts_with("HTTP/1.1 200 OK") &&
                  response.find(chat ? "\"logprob\":-0.25" : "\"token_logprobs\":[-0.25") !=
                      std::string::npos,
              "the same connection still serves valid null and generated logprobs after refusals");
    }
  }
}

// A one-shot chat read through the usage object's last key.
std::string post_full(ServiceRig& rig, const std::string& body) {
  return post_chat(rig, body, "reasoning_tokens\":", 5000);
}

DGPP_TEST(serve_stop_cutsTheVisibleTextAtTheMatchAndFinishesStop) {
  // GIVEN the fake's deterministic text for the 4-id prompt "abcd" and a
  // two-character stop string inside it (two one-character tokens: the
  // first is held until the second decides the match),
  ServiceRig rig;
  const std::string full = fake_text(4, 12);
  const std::string stop = full.substr(3, 2);
  const std::string prefix = full.substr(0, 3);
  // WHEN a one-shot carries it,
  const std::string one =
      post_full(rig, chat_body("abcd", 12, ",\"stop\":\"" + stop + "\""));
  // THEN the content ends before the match, finish_reason is stop, and the
  // usage counts the tokens through the one that completed the match.
  require(one.find("\"content\":\"" + prefix + "\"") != std::string::npos &&
              one.find("\"finish_reason\":\"stop\"") != std::string::npos &&
              one.find("\"completion_tokens\":5,") != std::string::npos,
          "one-shot stop: " + one);
  // Streamed: the deltas concatenate to the same prefix (no delta ever
  // shows the stop string), the final chunk says stop, the usage agrees.
  {
    Client c(rig.port());
    const std::string body =
        chat_body("abcd", 12,
                  ",\"stop\":[\"" + stop + "\"],\"stream\":true,"
                  "\"stream_options\":{\"include_usage\":true}");
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("[DONE]", 5000);
    require(concat_field(resp, "content") == prefix &&
                resp.find("\"finish_reason\":\"stop\"") != std::string::npos &&
                resp.find("\"completion_tokens\":5,") != std::string::npos,
            "streamed stop: " + resp);
  }
  // The legacy route cuts its text the same way.
  {
    const std::string body = "{\"model\":\"" + kModel +
                             "\",\"prompt\":\"abcd\",\"max_tokens\":12,"
                             "\"stop\":\"" + stop + "\"}";
    const std::string resp = post_legacy(rig, body, "reasoning_tokens\":");
    require(resp.find("\"text\":\"" + prefix + "\"") != std::string::npos &&
                resp.find("\"finish_reason\":\"stop\"") != std::string::npos,
            "legacy stop: " + resp);
  }
  // A stop that never matches changes nothing: the whole text, length.
  {
    const std::string resp =
        post_full(rig, chat_body("abcd", 12, ",\"stop\":\"~~~~\""));
    require(resp.find("\"content\":\"" + full + "\"") != std::string::npos &&
                resp.find("\"finish_reason\":\"length\"") != std::string::npos,
            "no match: " + resp);
  }
  // A match at the very start: empty content, one token counted.
  {
    const std::string resp = post_full(
        rig, chat_body("abcd", 12, ",\"stop\":\"" + full.substr(0, 1) + "\""));
    require(resp.find("\"content\":\"\"") != std::string::npos &&
                resp.find("\"completion_tokens\":1,") != std::string::npos,
            "match at the start: " + resp);
  }
  // The shape is validated by name.
  for (const std::string bad :
       {",\"stop\":\"\"", ",\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"]",
        ",\"stop\":5", ",\"stop\":[\"\"]"}) {
    const std::string resp = post_chat(rig, chat_body("abcd", 3, bad));
    require(resp.find("400") != std::string::npos &&
                resp.find("\"param\":\"stop\"") != std::string::npos,
            "refused by name: " + bad + " -> " + resp.substr(0, 200));
  }
}

DGPP_TEST(serve_n_answersEveryChoiceByIndexAndSumsTheUsage) {
  ServiceRig rig;
  const std::string text = fake_text(4, 3);
  // One-shot: two choices, both complete and indexed, the usage summed.
  const std::string one = post_full(rig, chat_body("abcd", 3, ",\"n\":2"));
  require(one.find("\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                   "\"content\":\"" + text + "\",\"refusal\":null}") != std::string::npos &&
              one.find("{\"index\":1,\"message\":{\"role\":\"assistant\","
                       "\"content\":\"" + text + "\",\"refusal\":null}") != std::string::npos &&
              one.find("\"prompt_tokens\":4,\"completion_tokens\":6,"
                       "\"total_tokens\":10") != std::string::npos,
          "n=2 one-shot: " + one);
  // Streamed: deltas for both indices, one finish per choice, one usage
  // chunk with the sum and one [DONE].
  {
    Client c(rig.port());
    const std::string body =
        chat_body("abcd", 3,
                  ",\"n\":2,\"stream\":true,"
                  "\"stream_options\":{\"include_usage\":true}");
    c.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\n"
               "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n\r\n" + body);
    const std::string resp = c.read_until("[DONE]", 5000);
    const auto count = [&](const std::string& s) {
      size_t n = 0, p = 0;
      while ((p = resp.find(s, p)) != std::string::npos) {
        ++n;
        p += s.size();
      }
      return n;
    };
    require(count("\"index\":1,\"delta\"") >= 3 && count("\"index\":0,\"delta\"") >= 3,
            "deltas for both choices: " + resp);
    require(count("\"finish_reason\":\"length\"") == 2 && count("[DONE]") == 1 &&
                count("\"usage\":{") == 1 &&
                resp.find("\"completion_tokens\":6,") != std::string::npos,
            "the end sequence once: " + resp);
  }
  // The bound: n outside [1, 128], or not an integer, is refused by name.
  for (const std::string bad : {",\"n\":0", ",\"n\":129", ",\"n\":1.5", ",\"n\":\"2\""}) {
    const std::string resp = post_chat(rig, chat_body("abcd", 3, bad));
    require(resp.find("400") != std::string::npos &&
                resp.find("\"param\":\"n\"") != std::string::npos,
            "n refused: " + bad + " -> " + resp.substr(0, 200));
  }
}

DGPP_TEST(serve_logitBias_reachesTheEngineAndIsValidatedByName) {
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true);
  const std::string ok = post_full(
      rig, chat_body("abcd", 2,
                     ",\"logit_bias\":{\"5\":-100,\"7\":2.5},\"temperature\":0"));
  require(ok.find("200 OK") != std::string::npos, "accepted: " + ok.substr(0, 200));
  const auto armed = rig.engine.biases();
  require(armed.size() == 1 && armed[0].second.size() == 2 &&
              armed[0].second[0].token == 5 && armed[0].second[0].bias == -100.0f &&
              armed[0].second[1].token == 7 && armed[0].second[1].bias == 2.5f,
          "the entries reached the engine");
  // An empty object is no bias.
  (void)post_full(rig, chat_body("abcd", 2, ",\"logit_bias\":{}"));
  require(rig.engine.biases().size() == 1, "an empty logit_bias arms nothing");
  // Refused by name: a non-numeric key, a value outside [-100, 100], an id
  // outside the vocabulary, a non-object.
  for (const std::string bad :
       {",\"logit_bias\":{\"x\":1}", ",\"logit_bias\":{\"5\":101}",
        ",\"logit_bias\":{\"600\":1}", ",\"logit_bias\":[1,2]"}) {
    const std::string resp = post_chat(rig, chat_body("abcd", 2, bad));
    require(resp.find("400") != std::string::npos &&
                resp.find("\"param\":\"logit_bias\"") != std::string::npos,
            "refused: " + bad + " -> " + resp.substr(0, 300));
  }
  // A greedy-only engine refuses it with its own code.
  ServiceRig greedy;
  const std::string un =
      post_chat(greedy, chat_body("abcd", 2, ",\"logit_bias\":{\"5\":1}"));
  require(un.find("400") != std::string::npos &&
              un.find("\"code\":\"logit_bias_unsupported\"") != std::string::npos,
          "greedy-only: " + un.substr(0, 300));
}

DGPP_TEST(serve_usage_reportsCachedAndReasoningTokens) {
  // Reasoning: the ids up to and including </think>.
  ServiceRig think(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                   /*can_sample=*/false, std::nullopt, /*with_markers=*/true);
  think.engine.script(5, script_of(think, "Th</think>Sure"));
  const std::string resp = post_full(think, chat_body("abcd", 64));
  require(resp.find("\"reasoning_content\":\"Th\"") != std::string::npos &&
              resp.find("\"completion_tokens_details\":{\"reasoning_tokens\":3") !=
                  std::string::npos &&
              resp.find("\"prompt_tokens_details\":{\"cached_tokens\":0}") !=
                  std::string::npos,
          "reasoning tokens: " + resp);
  // Cached: the prefix cache's attach position on the second identical
  // request (the sweep's cut at 4).
  ServiceRig cache(/*queue_limit=*/8, dgpp::sample::greedy_params(),
                   /*can_sample=*/false, std::nullopt, /*with_markers=*/false,
                   /*reasoning_in_content=*/false, dgpp::sched::AdmissionPolicy{},
                   /*prefix_slots=*/4);
  const std::string cold = post_full(cache, chat_body("ab|cd|ef", 3));
  const std::string hot = post_full(cache, chat_body("ab|cd|ef", 3));
  require(cold.find("\"cached_tokens\":0}") != std::string::npos &&
              hot.find("\"cached_tokens\":4}") != std::string::npos,
          "cached tokens: " + hot);
}

DGPP_TEST(serve_extensions_customToolsWireHistoryAndChoice) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, true);
  const std::string tools = R"(,"tools":[{"type":"custom","custom":{"name":"code_exec","description":"Run code","format":{"type":"text"}}},{"type":"function","function":{"name":"normal","parameters":{"type":"object","properties":{}}}}])";
  const std::string turn = "Think</think><tool_call>code_exec<arg_key>input</arg_key><arg_value>\"print(\\\"hi\\\")\\n\"</arg_value></tool_call>";
  rig.engine.script(5, script_of(rig, turn));
  const auto one = post_until_usage(rig, chat_body("abcd", 128, tools + R"(,"tool_choice":{"type":"custom","custom":{"name":"code_exec"}})"));
  require(one.find(R"("type":"custom","custom":{"name":"code_exec","input":"print(\"hi\")\n"})") != std::string::npos,
          "custom one-shot returns input, not JSON arguments: " + one);
  require(one.find(R"("finish_reason":"tool_calls")") != std::string::npos, "custom finish reason");
  const auto stream = post_chat(rig, chat_body("abcd", 128, tools + R"(,"stream":true,"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"custom","custom":{"name":"code_exec"}}]}})"), "[DONE]", 5000);
  require(stream.find(R"("type":"custom","custom":{"name":"code_exec","input":""})") != std::string::npos,
          "custom stream announces type/name/input: " + stream);
  require(stream.find(R"("custom":{"input":"print(\"hi\")\n"})") != std::string::npos,
          "custom input deltas reconstruct exact free-form text: " + stream);
  require(rig.engine.grammars().back().tools.size() == 1, "allowed_tools filters mixed tool types");
  const std::string history = "{\"model\":\"" + kModel + R"JSON(","messages":[{"role":"user","content":"abcd"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"custom","custom":{"name":"code_exec","input":"print(1)"}}]},{"role":"tool","tool_call_id":"call_1","content":"1"}],"max_tokens":2)JSON" + tools + "}";
  const auto response = post_until_usage(rig, history);
  require(response.find("200 OK") != std::string::npos, "custom call history accepted: " + response);
  require(rig.frontend.last_globals().find(R"JSON("arguments":{"input":"print(1)"})JSON") != std::string::npos,
          "custom history translated into model tool format");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, tools + R"(,"tool_choice":{"type":"function","function":{"name":"code_exec"}})")), "tool_choice.type");
}

DGPP_TEST(serve_extensions_reasoningMapsAndConflicts) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, true);
  rig.frontend.reads_enable_thinking = true;
  auto response = post_until_usage(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"none")"));
  require(response.find("200 OK") != std::string::npos, "none accepted for switchable model");
  require(rig.frontend.last_globals().find(R"("enable_thinking":false)") != std::string::npos &&
          rig.frontend.last_globals().find("reasoning_effort") == std::string::npos, "none disables native thinking switch");
  response = post_until_usage(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"max")"));
  require(response.find("200 OK") != std::string::npos && rig.frontend.last_globals().find(R"("reasoning_effort":"max")") != std::string::npos,
          "native max reaches model");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"none","chat_template_kwargs":{"thinking":true})")), "chat_template_kwargs.enable_thinking");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false})")), "chat_template_kwargs.enable_thinking");
  rig.frontend.reads_enable_thinking = false;
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"none")")), "reasoning_effort");
}

DGPP_TEST(serve_extensions_fileUploadsInlineReferencesAndDeletion) {
  ServiceRig rig;
  const auto http = [&](const std::string& method, const std::string& path,
                        const std::string& body = "", const std::string& type = "application/json") {
    Client c(rig.port());
    c.send_all(method + " " + path + " HTTP/1.1\r\nHost: t\r\nContent-Type: " + type +
      "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    return c.read_available(800);
  };
  const std::string inline_body = "{\"model\":\"" + kModel + R"(","messages":[{"role":"user","content":[{"type":"text","text":"Read this"},{"type":"file","file":{"filename":"input.txt","file_data":"aGVsbG8="}}]}],"max_tokens":2})";
  auto answer = post_until_usage(rig, inline_body);
  require(answer.find("200 OK") != std::string::npos, "inline file accepted: " + answer);
  require(rig.frontend.last_globals().find("hello") != std::string::npos &&
          rig.frontend.last_globals().find("aGVsbG8=") == std::string::npos, "decoded text reaches prompt");
  const std::string upload = "--BOUND\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n--BOUND\r\nContent-Disposition: form-data; name=\"file\"; filename=\"data.txt\"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--BOUND--\r\n";
  const auto created = http("POST", "/v1/files", upload, "multipart/form-data; boundary=BOUND");
  require(created.find("200 OK") != std::string::npos, "upload accepted: " + created);
  const auto meta = dgpp::minijson::parse(std::string_view(created).substr(created.find("\r\n\r\n")+4));
  const std::string id(meta.root.at("id").as_string());
  const auto reference = "{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"file\",\"file\":{\"file_id\":\"" + id + "\"}}]}],\"max_tokens\":2}";
  const auto referenced = post_until_usage(rig, reference);
  require(referenced.find("200 OK") != std::string::npos, "file_id input accepted: " + referenced);
  require(http("GET", "/v1/files/"+id+"/content").ends_with("hello"), "download returns original file");
  require(http("GET", "/v1/files").find(id) != std::string::npos, "list includes upload");
  const auto deleted = http("DELETE", "/v1/files/"+id);
  const auto deletion = dgpp::minijson::parse(std::string_view(deleted).substr(deleted.find("\r\n\r\n")+4));
  require(deletion.root.at("deleted").as_bool(), "delete file: " + deleted);
  require(post_chat(rig, reference).find("404 Not Found") != std::string::npos, "deleted reference fails");
  std::string bad = inline_body;
  bad.replace(bad.find("aGVsbG8="), 8, "aGVsbG9=");
  require(post_chat(rig, bad).find("400 Bad Request") != std::string::npos, "invalid base64 padding rejected");
}

DGPP_TEST(serve_extensions_pdfWorkersKeepHealthResponsiveAndBounded) {
  std::string directory = "/tmp/dgpp-pdf-worker-test-XXXXXX";
  require(mkdtemp(directory.data()) != nullptr, "temporary extractor directory");
  struct Cleanup { std::string path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{directory};
  const std::string command = directory + "/extract";
  { std::ofstream out(command); out << "#!/bin/sh\nexec /bin/sleep 10\n"; }
  require(chmod(command.c_str(), 0700) == 0, "executable test extractor");
  dgpp::serve::FileInputConfig config;
  config.pdf_command = command; config.pdf_timeout_ms = 1000; config.workers = 1;
  ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false, {}, 0, config);
  const std::string body = "{\"model\":\"" + kModel + R"(","messages":[{"role":"user","content":[{"type":"file","file":{"filename":"x.pdf","file_data":"JVBERi0="}}]}],"max_tokens":2})";
  const auto request = "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  Client document(rig.port()); document.send_all(request);
  require(document.read_available(100).empty(), "extractor still processing");
  Client probe(rig.port()); probe.send_all("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
  require(probe.read_until("\"status\":\"ok\"", 250).find("200 OK") != std::string::npos,
          "health responds during PDF extraction");
  Client busy(rig.port()); busy.send_all(request);
  require(busy.read_until("file_processing_busy", 250).find("503 Service Unavailable") != std::string::npos,
          "configured worker cap bounds processing");
  require(document.read_until("PDF extraction timed out", 2000).find("408 Request Timeout") != std::string::npos,
          "extractor deadline returns an API error and reaps the process");
  Client interrupted(rig.port()); interrupted.send_all(request);
  require(interrupted.read_available(100).empty(), "next extractor processing");
  rig.drain(false);
  require(interrupted.read_until("server_shutdown", 500).find("503 Service Unavailable") != std::string::npos,
          "shutdown stops extraction and drains its error response");
  require(rig.service.drained(), "file preprocessing participates in shutdown drain");
}

DGPP_TEST(serve_hy41_rejectsDeferredToolsBeforeFiltering) {
  struct Format {
    Format() { FakeFrontend::grouped_call_format = true; }
    ~Format() { FakeFrontend::grouped_call_format = false; }
  } format;
  ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, true);
  for (const auto& [tool, param] : std::vector<std::pair<std::string, std::string>>{
      {R"({"name":"f","defer_loading":true})", "tools[0].defer_loading"},
      {R"({"function":{"name":"f","defer_loading":true}})", "tools[0].function.defer_loading"},
      {R"({"type":"custom","custom":{"name":"f","defer_loading":"yes"}})", "tools[0].custom.defer_loading"}}) {
    const auto body = chat_body("abcd", 2, R"(,"tools":[)" + tool + "]");
    expect_invalid_request(post_chat(rig, body, "\"param\""), param);
  }
  const auto body = chat_body("abcd", 2, R"(,"tools":[{"name":"f","defer_loading":false}])");
  require(post_until_usage(rig, body).starts_with("HTTP/1.1 200"), "direct tools remain available");
}

DGPP_TEST(serve_edge_customToolValidationAndHistory) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, true);
  const std::string prefix = R"(,"tools":[{"type":"custom","custom":)";
  for (const auto& [custom, param] : std::vector<std::pair<std::string,std::string>>{
      {"null", "tools[0].custom"}, {"{}", "tools[0].custom.name"},
      {R"({"name":"bad name"})", "tools[0].custom.name"},
      {R"({"name":"exec","description":false})", "tools[0].custom.description"},
      {R"({"name":"exec","format":null})", "tools[0].custom.format.type"},
      {R"({"name":"exec","format":{"type":"json"}})", "tools[0].custom.format.type"},
      {R"({"name":"exec","format":{"type":"grammar"}})", "tools[0].custom.format.grammar"},
      {R"({"name":"exec","format":{"type":"grammar","grammar":{"syntax":"regex","definition":"["}}})", "tools[0].custom.format.grammar"},
      {R"({"name":"exec","format":{"type":"grammar","grammar":{"syntax":"lark","definition":"start: a\na: start"}}})", "tools[0].custom.format.grammar"},
      {R"({"name":"exec","format":{"type":"grammar","grammar":{"syntax":"unknown","definition":"x"}}})", "tools[0].custom.format.grammar"}}) {
    expect_invalid_request(post_chat(rig, chat_body("abcd", 2, prefix + custom + "}]"), "\"param\""), param);
  }
  const std::string tools = R"(,"tools":[{"type":"custom","custom":{"name":"exec"}}])";
  for (const auto& [choice, param] : std::vector<std::pair<std::string,std::string>>{
      {R"({"type":"custom","custom":{}})", "tool_choice.custom.name"},
      {R"({"type":"custom","custom":{"name":"missing"}})", "tool_choice.custom.name"},
      {R"({"type":"function","function":{"name":"exec"}})", "tool_choice.type"},
      {R"({"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"custom","custom":{"name":"exec"}},{"type":"custom","custom":{"name":"exec"}}]}})", "tool_choice.allowed_tools.tools"}}) {
    expect_invalid_request(post_chat(rig, chat_body("abcd", 2, tools + ",\"tool_choice\":" + choice), "\"param\""), param);
  }
  const std::string history_prefix = "{\"model\":\"" + kModel + R"(","messages":[{"role":"assistant","tool_calls":[)";
  for (const auto& [call, param] : std::vector<std::pair<std::string,std::string>>{
      {R"({"type":"custom","custom":{"name":"exec","input":""}})", "messages[0].tool_calls[0].id"},
      {R"({"id":"call_1","type":"custom","custom":{"name":"exec","input":{}}})", "messages[0].tool_calls[0].custom"}}) {
    expect_invalid_request(post_chat(rig, history_prefix + call + "]}]}", "\"param\""), param);
  }
  const auto accepted = post_until_usage(rig, history_prefix + R"({"id":"call_1","type":"custom","custom":{"name":"exec","input":""}})" + "]}],\"max_tokens\":2}");
  require(accepted.find("200 OK") != std::string::npos, "empty custom history input is a valid string");
}

DGPP_TEST(serve_edge_reasoningAliasesAndSwitchOnlyModels) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, true);
  rig.frontend.reads_enable_thinking = true;
  for (const auto* value : {"false", "1", "[]", "\"extreme\""})
    expect_invalid_request(post_chat(rig, chat_body("abcd", 2, std::string(",\"reasoning_effort\":") + value), "\"param\""), "reasoning_effort");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"})"), "\"param\""), "chat_template_kwargs.reasoning_effort");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"chat_template_kwargs":{"thinking":true,"enable_thinking":false})"), "\"param\""), "chat_template_kwargs.thinking");
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"chat_template_kwargs":{"enable_thinking":true,"enable_thinking":false})"), "\"param\""), "chat_template_kwargs.enable_thinking");
  const auto response = post_until_usage(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"none","chat_template_kwargs":{"thinking":false,"enable_thinking":false})"));
  require(response.find("200 OK") != std::string::npos, "agreeing reasoning aliases accepted");
  const auto globals_text = rig.frontend.last_globals();
  const auto globals = dgpp::minijson::parse(globals_text);
  int switches = 0;
  for (const auto& m : globals.root.members()) switches += m.key == "enable_thinking";
  require(switches == 1, "thinking aliases produce one unambiguous native global");
  rig.frontend.reads_reasoning_effort = false;
  for (const auto* effort : {"minimal","low","medium","high","xhigh","max"}) {
    const auto result = post_until_usage(rig, chat_body("abcd", 2, std::string(R"(,"reasoning_effort":")") + effort + "\""));
    require(result.find("200 OK") != std::string::npos, "switch-only model accepts positive effort");
    require(rig.frontend.last_globals().find(R"("enable_thinking":true)") != std::string::npos &&
            rig.frontend.last_globals().find("reasoning_effort") == std::string::npos, "no invented effort level on switch-only model");
  }
  rig.frontend.reads_enable_thinking = false;
  // Always-on models such as Flint accept positive effort without inventing
  // template controls, but still cannot disable reasoning.
  for (const auto* effort : {"minimal", "low", "medium", "high", "xhigh", "max"}) {
    const auto result = post_until_usage(
        rig, chat_body("abcd", 2, std::string(R"(,"reasoning_effort":")") + effort + "\""));
    require(result.find("200 OK") != std::string::npos,
            "always-on model accepts positive effort");
    const auto rendered_globals = rig.frontend.last_globals();
    const auto parsed_globals = dgpp::minijson::parse(rendered_globals);
    require(!parsed_globals.root.find("enable_thinking") &&
                !parsed_globals.root.find("reasoning_effort"),
            "always-on model receives no invented template controls");
  }
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"none")"),
                                  "\"param\""),
                         "reasoning_effort");
}

// A family that takes its own effort names (Qwen4-35B-A3B: low, high, xhigh,
// and off): a request gets the level it names, the family's off word reads
// as the API's "none", and a name the model does not have is refused.
DGPP_TEST(serve_edge_ownReasoningLevelsAndOffWord) {
  ServiceRig rig;
  rig.frontend.reads_enable_thinking = true;
  // Without an off word of the family's, "off" is not an effort name.
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"off")"), "\"param\""),
                         "reasoning_effort");
  rig.frontend.off_name = "off";
  rig.frontend.own_levels = {"low", "high", "xhigh"};
  for (const std::string spelling : {R"(,"reasoning_effort":"off")", R"(,"chat_template_kwargs":{"reasoning_effort":"off"})",
                                     R"(,"reasoning_effort":"none")",
                                     R"(,"reasoning_effort":"off","chat_template_kwargs":{"reasoning_effort":"none"})"}) {
    const auto result = post_until_usage(rig, chat_body("abcd", 2, spelling));
    require(result.find("200 OK") != std::string::npos, "the off word is accepted: " + spelling);
    const auto globals = rig.frontend.last_globals();
    require(globals.find(R"("enable_thinking":false)") != std::string::npos &&
                globals.find("reasoning_effort") == std::string::npos,
            "the off word turns the switch off and names no level: " + globals);
  }
  for (const std::string level : {"low", "high", "xhigh"}) {
    const auto result = post_until_usage(rig, chat_body("abcd", 2, R"(,"reasoning_effort":")" + level + "\""));
    require(result.find("200 OK") != std::string::npos, "the model's own level is accepted: " + level);
    const auto globals = rig.frontend.last_globals();
    require(globals.find(R"("reasoning_effort":")" + level + "\"") != std::string::npos &&
                globals.find(R"("enable_thinking":true)") != std::string::npos,
            "the template receives the level the request named: " + globals);
  }
  for (const std::string other : {"minimal", "medium", "max"}) {
    const auto refused = post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":")" + other + "\""), "\"param\"");
    expect_invalid_request(refused, "reasoning_effort");
    require(refused.find("unsupported_reasoning_effort") != std::string::npos &&
                refused.find("this model has no " + other + " reasoning effort") != std::string::npos,
            "a level the model does not have is refused by name: " + refused);
  }
  // The off word and an explicit thinking switch that says on disagree.
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"off","chat_template_kwargs":{"enable_thinking":true})"),
                                   "\"param\""),
                         "chat_template_kwargs.enable_thinking");
  // Two spellings that name different levels still disagree.
  expect_invalid_request(post_chat(rig, chat_body("abcd", 2, R"(,"reasoning_effort":"off","chat_template_kwargs":{"reasoning_effort":"low"})"),
                                   "\"param\""),
                         "chat_template_kwargs.reasoning_effort");
}

DGPP_TEST(serve_edge_filePreprocessingPipeliningAndDisconnect) {
  ServiceRig rig;
  const std::string body = "{\"model\":\"" + kModel + R"(","messages":[{"role":"user","content":[{"type":"\u0066ile","\u0066ile":{"\u0066ilename":"x.txt","\u0066ile_data":"aGVsbG8="}}]}],"max_tokens":2})";
  const std::string request = "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  Client pipeline(rig.port());
  pipeline.send_all(request + "GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
  const auto responses = pipeline.read_until(R"("status":"ok")", 3000);
  require(responses.find("chat.completion") < responses.find(R"("status":"ok")"), "file chat response precedes pipelined health response");
  require(responses.find("400 Bad Request") == std::string::npos && rig.frontend.last_globals().find("hello") != std::string::npos,
          "escaped file part reaches ordinary completion pipeline");
  for (int i = 0; i < 12; ++i) { Client gone(rig.port()); gone.send_all(request); gone.hard_close(); }
  Client health(rig.port()); health.send_all("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
  require(health.read_until(R"("status":"ok")", 3000).find("200 OK") != std::string::npos,
          "disconnect during preprocessing never leaves stale response writers");
}

DGPP_TEST(serve_edge_customToolsMultipleChoicesAndExactStreamingInput) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, true);
  const std::string input = "\nprint(\"日本語😀\")\\tail\t";
  const std::string encoded = dgpp::text::Value::string_value(input).to_json(false);
  const std::string turn = "ok</think><tool_call>exec<arg_key>input</arg_key><arg_value>" + encoded +
      "</arg_value></tool_call><tool_call>normal<arg_key>value</arg_key><arg_value>7</arg_value></tool_call>";
  rig.engine.script(5, script_of(rig, turn));
  const std::string tools = R"(,"n":2,"tools":[{"type":"custom","custom":{"name":"exec"}},{"type":"function","function":{"name":"normal","parameters":{"type":"object","properties":{"value":{"type":"integer"}}}}}])";
  const auto response = post_until_usage(rig, chat_body("abcd", 128, tools));
  const auto parsed = dgpp::minijson::parse(std::string_view(response).substr(response.find("\r\n\r\n")+4));
  const auto& choices = parsed.root.at("choices").items();
  require(choices.size() == 2, "two choices returned");
  for (const auto& choice : choices) {
    const auto& calls = choice.at("message").at("tool_calls").items();
    require(calls.size() == 2 && calls[0].at("type").as_string() == "custom" && calls[1].at("type").as_string() == "function",
            "mixed tool types retain independent wire shapes");
    require(calls[0].at("custom").at("input").as_string() == input, "one-shot custom input preserves exact Unicode and whitespace");
    require(choice.at("finish_reason").as_string() == "tool_calls", "both choices finish as tool calls");
  }
  require(choices[0].at("message").at("tool_calls").items()[0].at("id").as_string() !=
          choices[1].at("message").at("tool_calls").items()[0].at("id").as_string(), "call IDs differ across choices");
  const auto stream = post_chat(rig, chat_body("abcd", 128, tools + R"(,"stream":true,"stream_options":{"include_usage":true})"), "[DONE]", 5000);
  std::map<int, std::string> inputs;
  std::map<int, int> starts, finishes;
  int usage_chunks = 0;
  for (size_t at = 0; (at = stream.find("data: ", at)) != std::string::npos;) {
    at += 6;
    const auto end = stream.find('\n', at);
    const auto payload = std::string_view(stream).substr(at, end-at);
    if (payload == "[DONE]") break;
    const auto event = dgpp::minijson::parse(payload);
    if (const auto* usage = event.root.find("usage"); usage && usage->is_object()) ++usage_chunks;
    for (const auto& choice : event.root.at("choices").items()) {
      const int index = choice.at("index").as_int();
      if (const auto* finish = choice.find("finish_reason"); finish && finish->as_string() == "tool_calls") ++finishes[index];
      const auto* calls = choice.at("delta").find("tool_calls");
      if (!calls) continue;
      for (const auto& call : calls->items()) {
        if (const auto* custom = call.find("custom")) {
          require(call.at("index").as_int() == 0 && !call.find("function"), "custom delta preserves tool index and type");
          if (custom->find("name")) ++starts[index];
          if (const auto* delta = custom->find("input")) inputs[index] += delta->as_string();
        }
      }
    }
  }
  require(inputs.size() == 2 && inputs[0] == input && inputs[1] == input && starts[0] == 1 && starts[1] == 1 &&
          finishes[0] == 1 && finishes[1] == 1 && usage_chunks == 1, "SSE reconstructs both custom inputs, one finish per choice, one final usage");
}

DGPP_TEST(serve_edge_malformedModelCustomOutputTerminatesWithError) {
  ServiceRig rig(8, model_defaults(), true, std::nullopt, true);
  rig.engine.script(5, script_of(rig, "ok</think><tool_call>exec<arg_key>wrong</arg_key><arg_value>oops</arg_value></tool_call>"));
  const std::string tools = R"(,"tools":[{"type":"custom","custom":{"name":"exec"}}])";
  const auto once = post_chat(rig, chat_body("abcd", 128, tools), "invalid_tool_output", 3000);
  require(once.find("server_error") != std::string::npos && once.find("200 OK") == std::string::npos,
          "malformed custom result cannot become a successful completion");
  const auto stream = post_chat(rig, chat_body("abcd", 128, tools + R"(,"stream":true)"), "[DONE]", 3000);
  require(stream.find("invalid_tool_output") != std::string::npos && stream.find("[DONE]") != std::string::npos &&
          stream.find(R"("finish_reason":"tool_calls")") == std::string::npos, "stream emits terminal error and DONE");
}

namespace {

size_t require_stream_preamble(const std::string& response, bool chat, int choice = 0) {
  const std::string preamble =
      "\"index\":" + std::to_string(choice) +
      (chat ? ",\"delta\":{\"role\":\"assistant\",\"content\":\"\"}" : ",\"text\":\"\"") +
      ",\"logprobs\":null,\"finish_reason\":null";
  const auto first = response.find(preamble);
  require(first != std::string::npos && response.find(preamble, first + 1) == std::string::npos,
          "exactly one preamble per choice: " + response);
  return first;
}

}  // namespace

DGPP_TEST(serve_streamPreamble_emptyCompletionsKeepPreamble) {
  for (bool chat : {true, false}) {
    for (bool initial_stop : {false, true}) {
      ServiceRig rig;
      // Either the prefill pick is EOS, or all output is a stop string.
      rig.engine.script(5, initial_stop ? std::vector<int32_t>{'X'} : std::vector<int32_t>{});
      Client client(rig.port());
      post_completion(client, chat,
                      std::string(R"(,"stream":true,"stream_options":{"include_usage":true})") +
                          (chat ? R"(,"n":2)" : "") + (initial_stop ? R"(,"stop":"X")" : ""));
      const auto response = client.read_until("0\r\n\r\n", 5000);
      for (int choice = 0; choice < (chat ? 2 : 1); ++choice) {
        const auto first = require_stream_preamble(response, chat, choice);
        const std::string terminal = "\"index\":" + std::to_string(choice) +
                                     (chat ? ",\"delta\":{}" : ",\"text\":\"\"") +
                                     ",\"logprobs\":null,\"finish_reason\":\"stop\"";
        const auto finish = response.find(terminal);
        require(finish != std::string::npos && first < finish,
                "empty choice starts before its terminal chunk: " + response);
      }
      const auto usage = response.find("\"choices\":[],\"usage\":{");
      require(usage != std::string::npos && response.find("\"finish_reason\":\"stop\"") < usage &&
                  usage < response.find("data: [DONE]"),
              "usage and DONE follow the completed choices: " + response);
    }
  }
}

DGPP_TEST(serve_streamPreamble_truncatedUtf8KeepsPreamble) {
  for (bool chat : {true, false}) {
    ServiceRig rig;
    rig.engine.script(5, {0xE2});
    Client client(rig.port());
    post_completion(client, chat, R"(,"stream":true)", 1);
    const auto response = client.read_until("0\r\n\r\n", 5000);
    const auto first = require_stream_preamble(response, chat);
    const auto replacement = response.find("\xEF\xBF\xBD");
    const auto finish = response.find(R"("finish_reason":"length")");
    require(replacement != std::string::npos && finish != std::string::npos &&
                first < replacement && replacement < finish,
            "preamble precedes the final UTF-8 replacement: " + response);
  }
}

DGPP_TEST(serve_streamPreamble_waitsForOutput) {
  for (bool chat : {true, false}) {
    ServiceRig rig;
    rig.engine.hold_prefill = true;
    struct Release {
      FakeEngine& engine;
      ~Release() { engine.hold_prefill = false; }
    } release{rig.engine};
    Client client(rig.port());
    post_completion(client, chat, R"(,"stream":true)", 1);
    for (int i = 0; i < 500 && !rig.engine.prefill_entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(rig.engine.prefill_entered, "prefill is blocked");
    const auto headers = client.read_available(100);
    require(headers.find("text/event-stream") != std::string::npos,
            "headers arrive before generation");
    require(headers.find("data: ") == std::string::npos,
            "no completion chunk before prefill finishes: " + headers);
    rig.engine.hold_prefill = false;
    const auto response = client.read_until("0\r\n\r\n", 5000);
    const auto first = require_stream_preamble(response, chat);
    const std::string output =
        std::string(chat ? "\"content\":\"" : "\"text\":\"") + fake_text(5, 1) + "\"";
    const auto content = response.find(output);
    require(content != std::string::npos && first < content &&
                content < response.find(R"("finish_reason":"length")"),
            "delayed preamble precedes the first output: " + response);
  }
}

namespace {

std::string timing_completion(ServiceRig& rig, bool chat, const std::string& prompt,
                              int tokens, const std::string& extra = "") {
  const std::string body = chat ? chat_body(prompt, tokens, extra)
      : "{\"model\":\"" + kModel + "\",\"prompt\":\"" + prompt +
        "\",\"max_tokens\":" + std::to_string(tokens) + extra + "}";
  Client client(rig.port());
  client.send_all(std::string("POST /v1/") + (chat ? "chat/completions" : "completions") +
      " HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body);
  const auto response = client.read_response(5000);
  require(response.starts_with("HTTP/1.1 200 OK"), "timing request succeeded: " + response);
  return response;
}

void timing_near(double actual, double expected, const std::string& message) {
  require(std::isfinite(actual) && actual >= 0 &&
              std::fabs(actual - expected) <= 1e-6 + 1e-9 * std::fabs(expected), message);
}

void require_timing_rates(const std::string& json, int prompt, int cached,
                          int generated, int choices) {
  require(json_number(json, "\"prompt_n\":") == prompt - cached &&
              json_number(json, "\"cache_n\":") == cached &&
              json_number(json, "\"predicted_n\":") == generated,
          "response timing counters: " + json);
  const double prefill = json_number(json, "\"prompt_ms\":");
  const double decode = json_number(json, "\"predicted_ms\":");
  require(prefill > 0 && decode >= 0.001, "finite timing windows for generated tokens");
  timing_near(json_number(json, "\"prompt_per_second\":"),
              (prompt - cached) * 1000 / prefill, "prefill throughput counts computed tokens");
  timing_near(json_number(json, "\"prompt_per_token_ms\":"),
              prefill / (prompt - cached), "prefill latency counts computed tokens");
  const int decoded = generated - choices;
  timing_near(json_number(json, "\"predicted_per_second\":"),
              decoded * 1000 / decode, "decode throughput excludes each choice's prefill pick");
  timing_near(json_number(json, "\"predicted_per_token_ms\":"),
              decoded > 0 ? decode / decoded : 0, "decode latency excludes prefill picks");
}

}  // namespace

DGPP_TEST(serve_timings_cachedRequestsPreserveExistingCounters) {
  for (bool chat : {false, true}) {
    ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt,
                   false, false, {}, 4);
    for (int cached : {0, 4}) {
      const auto response = timing_completion(rig, chat, "ab|cd|ef", 3);
      require_timing_rates(response, 8, cached, 3, 1);
      const auto parsed = dgpp::minijson::parse(
          std::string_view(response).substr(response.find("\r\n\r\n") + 4));
      const auto& usage = parsed.root.at("usage");
      require(usage.at("prompt_tokens").as_int() == 8 &&
                  usage.at("completion_tokens").as_int() == 3 &&
                  usage.at("total_tokens").as_int() == 11 &&
                  usage.at("prompt_tokens_details").at("cached_tokens").as_int() == cached,
              "usage retains full prompt and completion counts on both endpoints");
    }
    // The HTTP response can finish before engine_pass publishes its meters.
    for (int i = 0; i < 1000 && rig.service.meters().prompts_prefilled != 2; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    Client metrics(rig.port());
    metrics.send_all("GET /v1/metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n");
    const auto response = metrics.read_response(3000);
    const auto parsed = dgpp::minijson::parse(
        std::string_view(response).substr(response.find("\r\n\r\n") + 4));
    const auto& scheduler = parsed.root.at("scheduler");
    require(scheduler.at("prompt_tokens").as_int() == 16 &&
                scheduler.at("prompt_tokens_computed").as_int() == 12 &&
                scheduler.at("tokens_generated").as_int() == 6,
            "JSON metrics preserve total/computed/generated definitions");
    const auto& chunks = scheduler.at("prefill_chunks");
    require(chunks.at("steps").as_int() == 0 && chunks.at("budget_tokens").as_int() == 0 &&
                chunks.at("available_tokens").as_int() == 0 && chunks.at("computed_tokens").as_int() == 0,
            "monolithic prefills are excluded from budget utilization counters");
    Client prometheus(rig.port());
    prometheus.send_all("GET /metrics/prometheus HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n");
    const auto exposition = prometheus.read_response(3000);
    for (const auto& [name, count] : {
         std::pair{"dgpp_prompt_tokens_total", 16}, {"dgpp_prompt_tokens_computed_total", 12},
         {"dgpp_prompt_tokens_cached_total", 4}, {"dgpp_generation_tokens_total", 6},
         {"dgpp_prefill_chunk_steps_total", 0}, {"dgpp_prefill_chunk_budget_tokens_total", 0},
         {"dgpp_prefill_chunk_available_tokens_total", 0}, {"dgpp_prefill_chunk_computed_tokens_total", 0},
         {"dgpp_first_token_target_misses_total", 0}, {"dgpp_decode_gap_target_misses_total", 0}}) {
      require(exposition.find(std::string(name) + "{model_name=\"" + kModel + "\"} " +
                                  std::to_string(count) + "\n") != std::string::npos,
              "Prometheus preserves existing counter " + std::string(name));
    }
  }
}

DGPP_TEST(serve_timings_excludeQueueAndPreserveLatencyHistograms) {
  for (bool resumed : {false, true}) {
    dgpp::sched::AdmissionPolicy policy;
    policy.decode_gap_target_ms = policy.first_token_target_ms = 1;
    if (resumed) policy.prefill_budget_tokens = 8;
    ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt,
                   false, false, policy, 0, {}, std::nullopt, 0, 0, resumed);
    rig.gate = true;
    rig.pass_delay_ms = 2;
    Client client(rig.port());
    const auto body = chat_body(std::string(40, 'a'), 3);
    client.send_all("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body);
    for (int i = 0; i < 1000 && rig.service.stats().requests_total == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    require(rig.service.stats().requests_total == 1, "request reaches gated admission queue");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    rig.gate = false;
    const auto response = client.read_response(5000);
    require_timing_rates(response, 40, 0, 3, 1);
    const auto stats = rig.service.stats();
    require(stats.first_token_target_misses == 1 && stats.decode_gap_target_misses > 0,
            "queue delay and delayed token passes record latency target misses");
    const double prompt_ms = json_number(response, "\"prompt_ms\":");
    require(stats.queue_s.count() == 1 && stats.prefill_s.count() == 1 &&
                stats.ttft_miss_s.count() == 1 && stats.decode_s.count() == 1 &&
                stats.tpot_s.count() == 1 && stats.queue_s.sum() > 0,
            "existing latency histograms retain one observation per request");
    timing_near(prompt_ms, stats.prefill_s.sum() * 1000,
                "response prefill uses admission, including all resumed chunks");
    timing_near(stats.ttft_miss_ms, prompt_ms + stats.queue_s.sum() * 1000,
                "existing TTFT still includes the queue wait");
    timing_near(stats.ttft_miss_ms, stats.ttft_miss_s.sum() * 1000,
                "TTFT counter and histogram keep the same window");
    timing_near(stats.tpot_s.sum(), stats.decode_s.sum() / 2,
                "existing TPOT keeps its first-token-to-retirement window");
    if (resumed) require(rig.engine.chunks_computed > 1, "probe covers resumed prefill");
  }
}

DGPP_TEST(serve_timings_streamPlacementPreservesUsageOptIn) {
  for (bool chat : {false, true}) {
    for (int choices : {1, 6}) {
      if (!chat && choices != 1) continue;
      for (int usage_mode : {-1, 0, 1}) {
        ServiceRig rig;
        std::string extra = ",\"stream\":true";
        if (chat) extra += ",\"n\":" + std::to_string(choices);
        if (usage_mode >= 0)
          extra += std::string(",\"stream_options\":{\"include_usage\":") +
                   (usage_mode ? "true}" : "false}");
        const auto response = timing_completion(rig, chat, "abcd", 3, extra);
        size_t at = 0;
        int timings = 0, usages = 0, finishes = 0, done = 0;
        bool saw_timings = false;
        while ((at = response.find("data: ", at)) != std::string::npos) {
          at += 6;
          const auto end = response.find("\n\n", at);
          const auto payload = response.substr(at, end - at);
          if (payload == "[DONE]") { ++done; break; }
          require(!saw_timings, "timings appear only on the final JSON event");
          const auto parsed = dgpp::minijson::parse(payload);
          const auto& chunk = parsed.root;
          const auto* usage = chunk.find("usage");
          const auto& items = chunk.at("choices").items();
          if (items.empty()) {
            ++usages;
            require(usage_mode == 1 && usage != nullptr && usage->is_object(),
                    "usage-only event still requires opt-in");
            require(usage->at("prompt_tokens").as_int() == 4 &&
                        usage->at("completion_tokens").as_int() == 3 * choices,
                    "stream usage still sums every choice's full completion");
          } else {
            if (!items.front().at("finish_reason").is_null()) ++finishes;
            require(usage_mode == 1 ? usage != nullptr && usage->is_null() : usage == nullptr,
                    "non-usage events preserve the original usage contract");
          }
          if (chunk.find("timings")) {
            ++timings;
            saw_timings = true;
            require_timing_rates(payload, 4, 0, 3 * choices, choices);
            require(usage_mode == 1 ? items.empty() : finishes == choices,
                    "timings follow the final choice, on usage or finish as requested");
          }
          at = end;
        }
        require(timings == 1 && usages == (usage_mode == 1 ? 1 : 0) &&
                    finishes == choices && done == 1,
                "one timing object and the existing stream lifecycle on both endpoints");
      }
    }
  }
}

DGPP_TEST(serve_timings_decodeRatesHandlePrefillOnlyAndSpeculativeChoices) {
  for (bool chat : {false, true}) {
    for (int choices : {1, 6}) {
      if (!chat && choices != 1) continue;
      for (int tokens : {1, 7}) {
        ServiceRig rig;
        rig.engine.tokens_per_step = 3;
        const auto response = timing_completion(rig, chat, "abcd", tokens,
            chat ? ",\"n\":" + std::to_string(choices) : "");
        require_timing_rates(response, 4, 0, tokens * choices, choices);
        const auto parsed = dgpp::minijson::parse(
            std::string_view(response).substr(response.find("\r\n\r\n") + 4));
        require(parsed.root.at("usage").at("completion_tokens").as_int() == tokens * choices,
                "usage includes prefill picks even when decode throughput is zero");
        require(parsed.root.at("choices").items().size() == static_cast<size_t>(choices),
                "every choice remains in the one-shot response");
      }
    }
  }
}

std::string post_responses(ServiceRig& rig, const std::string& body) {
  Client client(rig.port());
  client.send_all(
      "POST /v1/responses HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
      "Content-Length: " +
      std::to_string(body.size()) + "\r\n\r\n" + body);
  return client.read_response(5000);
}

// The parsed values borrow the raw HTTP response.
std::vector<dgpp::minijson::Value> response_events(const std::string& raw) {
  std::vector<dgpp::minijson::Value> events;
  size_t pos = 0;
  while ((pos = raw.find("event: ", pos)) != std::string::npos) {
    const size_t end = raw.find('\n', pos);
    const auto type = raw.substr(pos + 7, end - pos - 7);
    require(raw.compare(end, 7, "\ndata: ") == 0, "missing SSE data");
    pos = end + 7;
    const size_t next = raw.find("\n\n", pos);
    auto event = dgpp::minijson::parse_document(std::string_view(raw).substr(pos, next - pos)).root;
    require(event.at("type").as_string() == type &&
                event.at("sequence_number").as_int() == static_cast<int64_t>(events.size()),
            "SSE name and sequence match the payload");
    events.push_back(std::move(event));
    pos = next + 2;
  }
  require(!events.empty(), "expected Responses events: " + raw.substr(0, 300));
  return events;
}

DGPP_TEST(serve_responses_partial_output_and_wire_schema) {
  for (bool fail : {false, true}) {
    ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true);
    rig.engine.script(6, script_of(rig, "</think>Hello world."));
    if (fail) rig.engine.fail_at_step(3);
    const auto raw = post_responses(
        rig,
        R"({"stream":true,"model":"glm-5.3-flash-fp8","input":"Hello","max_output_tokens":4})");
    const auto events = response_events(raw);
    const auto& created = events.front().at("response");
    require(created.at("parallel_tool_calls").as_bool() && created.at("tools").items().empty() &&
                created.at("tool_choice").as_string() == "auto",
            "creation includes the effective settings");
    const auto& terminal = events.back().at("response");
    require(terminal.at("status").as_string() == (fail ? "failed" : "incomplete"),
            "terminal status");
    if (fail) {
      require(terminal.at("error").at("code").as_string() == "server_error",
              "standard failure code");
    } else {
      require(
          terminal.at("usage").at("input_tokens_details").at("cache_write_tokens").as_int(-1) == 0,
          "disabled prefix pool has zero cache writes");
    }
    std::string deltas;
    for (const auto& e : events) {
      const auto type = e.at("type").as_string();
      if (type == "response.output_text.delta") deltas += e.at("delta").as_string();
      if (type == "response.output_text.delta" || type == "response.output_text.done")
        require(e.at("logprobs").is_array(), "text events carry logprobs");
    }
    const auto& item = terminal.at("output").items().at(0);
    require(!deltas.empty() && item.at("status").as_string() == "incomplete" &&
                item.at("content").items().at(0).at("text").as_string() == deltas &&
                json_of(events[events.size() - 2].at("item")) == json_of(item),
            "interrupted item retains exactly the committed text");
  }
}

DGPP_TEST(serve_responses_reasoning_replay_and_cache_policy) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true, false, {}, 4);
  const std::string prefix = R"({"model":"glm-5.3-flash-fp8","stream":true,"input":"ab|cd|ef")";
  const std::string options = R"(,"max_output_tokens":32})";
  rig.engine.script(9, script_of(rig, "private</think>answer"));
  const auto raw = post_responses(rig, prefix + R"(,"include":["reasoning.encrypted_content"])" + options);
  const auto events = response_events(raw);
  const auto& response = events.back().at("response");
  const auto& item = response.at("output").items().at(0);
  require(
      raw.find("private") == std::string::npos &&
          raw.find("reasoning_summary") == std::string::npos &&
          item.at("summary").items().empty() &&
          item.at("encrypted_content").as_string() == "dgpp-r1:" + dgpp::encode_base64("private"),
      "reasoning is available only in the replay envelope");
  const auto replay = post_responses(
      rig,
      R"({"model":"glm-5.3-flash-fp8","stream":true,"input":[)" + json_of(item) +
          R"(,{"role":"assistant","content":[{"type":"input_text","text":"answer"}]},{"role":"user","content":"again"}]})");
  require(replay.find("response.completed") != std::string::npos ||
              replay.find("response.incomplete") != std::string::npos,
          "assistant input parts and the reasoning envelope replay together");
  require(rig.frontend.last_globals().find(R"("reasoning_content":"private")") != std::string::npos,
          "the next turn recovers the hidden reasoning");
  require(response.at("usage").at("input_tokens_details").at("cache_write_tokens").as_int() > 0,
          "cold cache reports published input tokens");
  for (const char* selection : {"", R"(,"include":[])"}) {
    const auto plain = post_responses(rig, prefix + selection + options);
    const auto plain_events = response_events(plain);
    const auto& outputs = plain_events.back().at("response").at("output").items();
    require(outputs.at(0).at("type").as_string() == "reasoning" &&
                plain.find("encrypted_content") == std::string::npos &&
                plain.find("private") == std::string::npos,
            "reasoning replay is opt-in");
  }
  for (const char* field :
       {R"(,"prompt_cache_options":{"mode":"explicit"})", R"(,"reasoning":{"summary":"auto"})",
        R"(,"include":["message.output_text.logprobs"])", R"(,"top_logprobs":3)",
        R"(,"include":"reasoning.encrypted_content")"}) {
    const auto rejected = post_responses(rig, prefix + field + options);
    require(rejected.starts_with("HTTP/1.1 400"),
            "unsupported request controls fail before streaming");
  }
  const auto malformed =
      prefix + ",\"instructions\":\"" + std::string(1, char(0xff)) + "\"" + options;
  require(post_responses(rig, malformed).starts_with("HTTP/1.1 400"),
          "reject invalid UTF-8 before SSE");
  const auto bad_checkpoint = post_responses(
      rig,
      R"({"model":"glm-5.3-flash-fp8","stream":true,"input":[{"type":"compaction","encrypted_content":"dgpp-c1:/w=="}]})");
  require(bad_checkpoint.starts_with("HTTP/1.1 400"), "replayed text must also be UTF-8");
  const auto uncached = post_responses(rig, prefix + R"(,"prefix_cache":false)" + options);
  const auto last = response_events(uncached);
  const auto& usage = last.back().at("response").at("usage").at("input_tokens_details");
  require(usage.at("cached_tokens").as_int() == 0 && usage.at("cache_write_tokens").as_int() == 0,
          "cache opt-out neither attaches nor writes");
}

DGPP_TEST(serve_responses_only_dispatches_selected_direct_tools) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true);
  const std::string prefix =
      R"({"model":"glm-5.3-flash-fp8","stream":true,"max_output_tokens":64,"input":"hello")";
  rig.engine.script(6, script_of(rig, "</think><tool_call>lookup</tool_call>"));
  for (const char* selection : {"", R"(,"tools":[{"type":"function","name":"other"}])",
       R"(,"tools":[{"type":"function","name":"lookup"}],"tool_choice":"none")",
       R"(,"tools":[{"type":"function","name":"lookup"},{"type":"function","name":"other"}],"tool_choice":{"type":"function","name":"other"})"}) {
    const auto rejected = post_responses(rig, prefix + selection + "}");
    const auto events = response_events(rejected);
    require(events.back().at("type").as_string() == "response.failed" &&
                events.back().at("response").at("output").items().empty() &&
                rejected.find("response.function_call_arguments") == std::string::npos &&
                rejected.find("response.output_item.added") == std::string::npos,
            "out-of-selection calls never reach the stream");
  }
  const std::string tool = R"(,"tools":[{"type":"function","name":"lookup",)";
  for (const char* restriction : {R"("allowed_callers":["programmatic"])", R"("allowed_callers":[])",
                                   R"("defer_loading":true)"}) {
    require(post_responses(rig, prefix + tool + restriction + "}]}").starts_with("HTTP/1.1 400"),
            "unsupported invocation restrictions fail before streaming");
  }
  const auto allowed = post_responses(rig, prefix + tool + R"("allowed_callers":["direct","programmatic"],"defer_loading":false}]})");
  const auto events = response_events(allowed);
  require(events.back().at("response").at("output").items().at(0).at("name").as_string() == "lookup",
          "a tool allowing direct calls remains available");
  rig.engine.script(6, script_of(rig, "</think><tool_call>lookup</tool_call><tool_call>lookup</tool_call>"));
  const auto repeated = post_responses(
      rig, prefix + R"(,"tools":[{"type":"function","name":"lookup"}],"parallel_tool_calls":false})");
  const auto repeated_events = response_events(repeated);
  require(repeated_events.back().at("type").as_string() == "response.failed" &&
              repeated_events.back().at("response").at("output").items().size() == 1,
          "a second call cannot escape a single-call selection");
}

DGPP_TEST(serve_responses_qwen_replays_instructions_and_matches_tool_results) {
  const auto history = dgpp::minijson::parse_document(R"([
    {"role":"system","content":"A"},{"role":"system","content":"B"},{"role":"user","content":"Q"},
    {"role":"assistant","tool_calls":[
      {"id":"paris","function":{"name":"population","arguments":{"city":"Paris"}}},
      {"id":"berlin","function":{"name":"population","arguments":{"city":"Berlin"}}}]},
    {"role":"tool","tool_call_id":"berlin","content":"3800000"},
    {"role":"tool","tool_call_id":"paris","content":"2100000"}])");
  auto messages = history.root.items();
  dgpp::serve::prepare_qwen_responses_history(messages);
  require(messages.size() == 5 && messages[0].at("content").as_string() == "A\n\nB" &&
              messages[3].at("content").as_string() == "2100000" &&
              messages[4].at("content").as_string() == "3800000",
          "the initial system message and positional tool results preserve their meaning");
  messages = history.root.items();
  messages.pop_back();
  dgpp::serve::prepare_qwen_responses_history(messages);
  const auto partial = messages.back().at("content").as_string();
  require(partial.find("Berlin") != std::string::npos && partial.ends_with("3800000"),
          "a partial batch identifies the actual invocation");
  const auto repeated = dgpp::minijson::parse_document(R"([
    {"role":"assistant","tool_calls":[{"id":"a","function":{"name":"roll","arguments":{}}},
                                     {"id":"b","function":{"name":"roll","arguments":{}}}]},
    {"role":"tool","tool_call_id":"b","content":"6"}])");
  messages = repeated.root.items();
  dgpp::serve::prepare_qwen_responses_history(messages);
  require(messages.back().at("tool_call_id").as_string() == "b" &&
              messages.back().at("content").as_string().find("tool call 2 in message 1") != std::string::npos,
          "a partial result distinguishes two identical invocations");
}

DGPP_TEST(serve_responses_tool_identity_position_and_updates) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true);
  const std::string name(64, 'a');
  const std::string body =
      R"({"stream":true,"model":"glm-5.3-flash-fp8","tools":[)"
      R"({"type":"function","name":"crm__list","parameters":null},)"
      R"({"type":"namespace","name":"crm","description":"CRM tools","tools":[)"
      R"({"type":"function","name":"list"},{"type":"function","name":")" +
      name +
      R"("}]}],)"
      R"("input":[{"role":"user","content":"FIRST"},{"role":"assistant","content":"BEFORE"},)"
      R"({"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"late","description":"VERSION1"}]},)"
      R"({"role":"user","content":"SECOND"},{"type":"additional_tools","role":"developer","tools":[)"
      R"({"type":"function","name":"late","description":"VERSION2","parameters":{"type":"object","properties":{"new_arg":{"type":"string"}}}}]},)"
      R"({"role":"user","content":"THIRD"}],"tool_choice":{"type":"function","name":"late"}})";
  const auto posted = post_responses(rig, body);
  require(posted.starts_with("HTTP/1.1 200"),
          "valid names and null schema are accepted: " + posted.substr(0, 300));
  const auto globals_json = rig.frontend.last_globals();
  const auto globals = dgpp::minijson::parse_document(globals_json);
  const auto prompt = dgpp::text::Dsv41Prompt::render(globals.root);
  const auto first = prompt.find("VERSION1"), second = prompt.find("VERSION2");
  require(prompt.find("BEFORE") < first && first < prompt.find("SECOND") &&
              prompt.find("SECOND") < second && second < prompt.find("THIRD"),
          "the real DeepSeek renderer preserves both declaration positions");
  const auto& initial = globals.root.at("tools").items();
  require(initial.size() == 3, "only request-level schemas go into the prefix");
  const auto doc = dgpp::minijson::parse_document(body);
  const auto translated = dgpp::serve::translate_responses(doc.root);
  for (const auto& tool : initial) {
    const auto alias = std::string(tool.at("function").at("name").as_string());
    require(alias.size() <= 64 && translated.tools.contains(alias),
            "bounded and reversible wire name");
  }
  const auto grammar = rig.engine.grammars().back();
  require(
      grammar.named == "late" && grammar.tools.size() == 4 && grammar.tools.back().args.size() == 1,
      "only the latest tool schema is callable");
  auto wrong_role = body;
  wrong_role.replace(wrong_role.find("developer"), 9, "user");
  require(post_responses(rig, wrong_role).starts_with("HTTP/1.1 400"),
          "only a developer can add tools");
}

DGPP_TEST(serve_responses_compaction_preserves_request_settings) {
  const std::string history =
      R"({"stream":true,"instructions":"Use SI units.","input":[)"
      R"({"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"convert","description":"Convert a measurement."}]},)"
      R"({"role":"user","content":"The length is two metres."})";
  const std::string plain = history + "]}";
  const std::string trigger = history + R"(,{"type":"compaction_trigger"}],"max_output_tokens":16000})";
  const auto ordinary_body = dgpp::minijson::parse(plain);
  const auto compact_body = dgpp::minijson::parse(trigger);
  const auto ordinary = dgpp::serve::translate_responses(ordinary_body.root);
  const auto compact = dgpp::serve::translate_responses(compact_body.root);
  const auto& messages = ordinary.chat.at("messages").items();
  const auto& compact_messages = compact.chat.at("messages").items();
  require(messages.size() == 3 && compact_messages.size() == 4 &&
              messages[0].at("content").as_string() == "Use SI units." &&
              json_of(messages[0]) == json_of(compact_messages[0]) &&
              json_of(messages[1]) == json_of(compact_messages[1]) &&
              json_of(messages[2]) == json_of(compact_messages[2]),
          "compaction preserves instructions and history before appending the summary request");
  const auto& tools = ordinary.chat.at("tools");
  require(tools.items().size() == 1 &&
              tools.items()[0].at("function").at("description").as_string() == "Convert a measurement." &&
              json_of(tools) == json_of(compact.chat.at("tools")),
          "the caller's tool definition is the same on both turns");
  require(compact.chat.at("max_completion_tokens").as_int() == 16000 &&
              !ordinary.chat.find("max_completion_tokens"),
          "forward the caller's budget and defer an omitted limit to service configuration");
}

DGPP_TEST(serve_responses_native_checkpoint_and_tool_roundtrip) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true, false, {}, 4);
  const auto post = [&](const std::string& body) { return post_responses(rig, body); };
  const std::string common =
      R"({"model":"glm-5.3-flash-fp8","stream":true,"max_output_tokens":80,"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}}],"input":[)";
  const std::string history = "ab|cd|ef";
  const std::string user = R"({"role":"user","content":")" + history + R"("})";
  // Seed the prefix pool with a normal tool-enabled turn. The compact request
  // appends a handoff instruction to that same history.
  rig.engine.script(history.size() + 1, script_of(rig, "</think>OK"));
  const auto cold = post(common + user + "]}");
  require(cold.find(R"("cached_tokens":0)") != std::string::npos, "ordinary turn starts cold");
  const std::string compact_request = common + user + R"(,{"type":"compaction_trigger"}]})";
  const auto prepared =
      dgpp::serve::translate_responses(dgpp::minijson::parse(compact_request).root);
  const auto prompt_length = history.size() + 1;  // the fake template appends one thinking token
  const auto compact_len =
      prompt_length + prepared.chat.at("messages").items().back().at("content").as_string().size();
  rig.engine.script(compact_len, script_of(rig, "THOUGHT</think>Keep Cobalt."));
  const auto saved = post(compact_request);
  require(saved.find("event: response.completed") != std::string::npos &&
              saved.find(R"("cached_tokens":0)") == std::string::npos &&
              saved.find(R"("cached_tokens":)") != std::string::npos,
          "compaction reuses the ordinary prompt prefix");
  const auto marker = std::string("dgpp-c1:") + dgpp::encode_base64("Keep Cobalt.");
  require(saved.find(marker) != std::string::npos && saved.find("THOUGHT") == std::string::npos,
          "completed summary envelope without leaking scratch text: " + saved.substr(0, 800));
  require(rig.frontend.last_globals().find("lookup") != std::string::npos,
          "compact rendered the tool catalog");
  require(rig.engine.grammars().back().mode == dgpp::text::GrammarSpec::Mode::kForbidCalls,
          "compact forbids calls");
  const std::string replay =
      common + R"({"type":"compaction","encrypted_content":")" + marker + R"("},)" + user +
      R"(],"tool_choice":{"type":"function","name":"lookup"}})";
  const auto replay_len =
      prompt_length +
      std::string("Conversation handoff from the preceding context window:\nKeep Cobalt.").size();
  rig.engine.script(replay_len, script_of(rig, "</think><tool_call>lookup</tool_call>"));
  const auto after = post(replay);
  require(after.find(R"("type":"function_call")") != std::string::npos,
          "resumed native tools: " + after.substr(0, 800));
  const auto grammar = rig.engine.grammars().back();
  require(grammar.mode == dgpp::text::GrammarSpec::Mode::kNamed && grammar.named == "lookup",
          "the resumed turn enforces its named tool choice");
  require(rig.frontend.last_globals().find("Keep Cobalt.") != std::string::npos,
          "replayed summary");
  rig.engine.script(compact_len, script_of(rig, std::string(120, 'x'), false));
  const auto partial = post(compact_request);
  require(partial.find("response.incomplete") != std::string::npos &&
              partial.find("dgpp-c1:") == std::string::npos,
          "token cap must never mint a checkpoint");
  const auto bad =
      post(common + R"({"type":"compaction","encrypted_content":"foreign:YWJj"}]})");
  require(bad.find("400 Bad Request") != std::string::npos, "unknown envelopes fail clearly");

  const auto hosted = post(
      R"({"model":"glm-5.3-flash-fp8","stream":true,"input":"hello","tools":[{"type":"web_search"}]})");
  require(hosted.find("400 Bad Request") != std::string::npos &&
              hosted.find("unsupported Responses tool") != std::string::npos,
          "unsupported hosted tools are reported to the caller");

  // A failed generation after SSE headers have been sent must retire with a
  // Responses error. It cannot publish a replayable partial summary.
  rig.engine.fail_at_step(1);
  const auto failed = post(compact_request);
  require(failed.find("event: response.failed") != std::string::npos &&
              failed.find(R"("type":"engine_failure")") != std::string::npos &&
              failed.find("dgpp-c1:") == std::string::npos &&
              failed.find("[DONE]") == std::string::npos,
          "failed compaction terminates the Responses stream without a checkpoint");
}

DGPP_TEST(serve_responses_compaction_progress_and_disconnect_before_first_token) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), true, std::nullopt, true, false, {}, 0, {},
                 std::nullopt, 0, 0, false, false, "{}", 1);
  rig.gate = true;
  Client client(rig.port());
  const std::string request =
      R"({"model":"glm-5.3-flash-fp8","stream":true,"input":[{"role":"user","content":"keep Cobalt"},{"type":"compaction_trigger"}]})";
  client.send_all(
      "POST /v1/responses HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(request.size()) + "\r\n\r\n" + request);
  const auto stream = client.read_until("event: response.in_progress", 3500);
  require(stream.find("event: response.created") < stream.find("event: response.in_progress") &&
              stream.find("event: response.in_progress") != std::string::npos,
          "client receives Responses progress during queueing/prefill");
  client.hard_close();
  for (int i = 0; i < 500 && rig.service.stats().requests_cancelled == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  require(rig.service.stats().requests_cancelled == 1, "disconnect cancels queued compaction");
  rig.gate = false;
  for (int i = 0; i < 500 && !rig.service.drained(); ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  require(rig.service.drained(), "cancelled compaction releases the scheduler reservation");
}

int main() {
  dgpp::set_log_level_from_env("DGPP_LOG_LEVEL");
  return dgpp::test::run_all();
}

namespace {
// Five-second maintenance polls make notification regressions fail without
// relying on sub-25-ms scheduling. Engine callbacks are driven by the test.
struct WakeServiceRig {
  FakeEngine engine{4, 100, 4, true};
  FakeFrontend frontend;
  struct Service : GenerationService {
    using GenerationService::GenerationService;
    std::mutex ready_mutex;
    std::condition_variable ready;
    uint64_t tag = 0;
    void handle(const dgpp::serve::HttpRequest& req, dgpp::serve::HttpResponseWriter& w) override {
      GenerationService::handle(req, w);
      std::lock_guard lock(ready_mutex);
      tag = w.stream_tag();
      ready.notify_all();
    }
    uint64_t wait_request() {
      std::unique_lock lock(ready_mutex);
      require(ready.wait_for(lock, std::chrono::seconds(1), [&] { return tag != 0; }),
              "request registered");
      return tag;
    }
  } service;
  HttpServer http;
  std::thread loop;
  explicit WakeServiceRig(dgpp::serve::FileInputConfig files = {}, int queue_limit = 64)
      : service(
            [&] {
              ServiceConfig cfg;
              cfg.model_id = kModel;
              cfg.vocab_size = 512;
              cfg.queue_limit = queue_limit;
              cfg.file_inputs = std::move(files);
              cfg.sampling_defaults = model_defaults();
              return cfg;
            }(),
            &engine, &frontend, {kFakeEos}),
        http(0, &service, 8, "127.0.0.1", dgpp::serve::kDefaultHttpMaxBodyBytes, true, 5000),
        loop([&] { http.serve(); }) {}
  ~WakeServiceRig() {
    http.stop();
    loop.join();
  }
  std::string id(bool chat) {
    char tag[17];
    std::snprintf(tag, sizeof(tag), "%016llx",
                  static_cast<unsigned long long>(service.wait_request()));
    return std::string(chat ? "chatcmpl-" : "cmpl-") + tag;
  }
};
}  // namespace

DGPP_TEST(serve_wake_tokens_late_logprobs_and_retirement) {
  for (bool chat : {false, true}) {
    WakeServiceRig rig;
    Client client(rig.http.port());
    post_completion(client, chat,
                    chat ? R"(,"stream":true,"logprobs":true)" : R"(,"stream":true,"logprobs":1)");
    const auto id = rig.id(chat);
    require(client.read_until("\r\n\r\n", 500).find("200 OK") != std::string::npos,
            "stream headers");
    auto& observer = static_cast<dgpp::sched::SchedulerObserver&>(rig.service);
    observer.on_token(id, 'A', 1);
    const auto text = client.read_until(chat ? "\"content\":\"A\"" : "\"text\":\"A\"", 500);
    require(text.find(chat ? "\"content\":\"A\"" : "\"text\":\"A\"") != std::string::npos,
            "token wakes HTTP before maintenance poll");
    dgpp::sample::Result lp;
    lp.logprob = -0.25f;
    observer.on_token_logprobs(id, 1, lp);
    const auto metadata = client.read_until("-0.25", 500);
    require(metadata.find("-0.25") != std::string::npos,
            "metadata alone wakes and drains after text");
    dgpp::sched::Scheduler::Result result;
    result.steps_done = 1;
    result.reason = dgpp::sched::Scheduler::Result::Reason::kSteps;
    observer.on_retire(id, result);
    require(client.read_until("0\r\n\r\n", 500).find("data: [DONE]") != std::string::npos,
            "retirement alone wakes and terminates the stream");
  }
}

DGPP_TEST(serve_wake_one_shot_shutdown_and_failure) {
  for (int action : {0, 1, 2}) {
    WakeServiceRig rig;
    Client client(rig.http.port());
    post_completion(client, false, "");
    const auto id = rig.id(false);
    // Let the request's own HTTP pass complete without producing a response.
    require(client.read_available(50).empty(), "pending one-shot has no response");
    if (action == 0) {
      auto& observer = static_cast<dgpp::sched::SchedulerObserver&>(rig.service);
      dgpp::sched::Scheduler::Result result;
      result.reason = dgpp::sched::Scheduler::Result::Reason::kSteps;
      observer.on_retire(id, result);
    } else if (action == 1) {
      rig.service.begin_shutdown();
    } else {
      rig.service.fail_engine("test failure");
    }
    const auto response = client.read_until(action == 0   ? "usage"
                                            : action == 1 ? "server_shutdown"
                                                          : "engine_failure",
                                            500);
    require(response.find(action == 0 ? "200 OK" : "503 Service Unavailable") != std::string::npos,
            "asynchronous one-shot outcome wakes HTTP");
  }
}

DGPP_TEST(serve_wake_engine_admission_rejection_precedes_next_tick) {
  WakeServiceRig rig({}, 1);
  std::vector<std::unique_ptr<Client>> clients;
  for (int i = 0; i < 6; ++i) {
    clients.push_back(std::make_unique<Client>(rig.http.port()));
    post_completion(*clients.back(), false, R"(,"stream":true)", 64);
    require(clients.back()->read_until("\r\n\r\n", 500).find("200 OK") != std::string::npos,
            "request enters the HTTP admission queue");
    if (i < 5) rig.service.engine_pass();  // four slots, then the scheduler's one queue entry
  }
  rig.service.engine_pass([&](const GenerationService::PassEvents&) {
    // No token/retire callback from the next tick can supply a missing wake.
    const auto response = clients.back()->read_until("data: [DONE]", 500);
    require(response.find("\"code\":\"overloaded\"") != std::string::npos &&
                response.find("data: [DONE]") != std::string::npos,
            "scheduler rejection wakes HTTP before model execution resumes");
  });
}

DGPP_TEST(serve_wake_legacy_logprobs_wait_for_visible_stop_tail) {
  WakeServiceRig rig;
  Client client(rig.http.port());
  post_completion(client, false, R"(,"stream":true,"logprobs":1,"stop":"ABZ")");
  const auto id = rig.id(false);
  require(client.read_until("\r\n\r\n", 500).find("200 OK") != std::string::npos, "headers");
  auto& observer = static_cast<dgpp::sched::SchedulerObserver&>(rig.service);
  dgpp::sample::Result lp;
  lp.logprob = -0.25f;
  observer.on_token(id, 'A', 1);
  observer.on_token_logprobs(id, 1, lp);
  observer.on_token(id, 'B', 2);
  observer.on_token_logprobs(id, 2, lp);
  require(client.read_available(100).empty(), "held stop tail emits neither preamble nor metadata");
  observer.on_token(id, 'X', 3);
  observer.on_token_logprobs(id, 3, lp);
  dgpp::sched::Scheduler::Result result;
  result.steps_done = 3;
  result.reason = dgpp::sched::Scheduler::Result::Reason::kSteps;
  observer.on_retire(id, result);
  const auto response = client.read_until("0\r\n\r\n", 500);
  std::string content, tokens;
  for (size_t at = 0; (at = response.find("data: ", at)) != std::string::npos;) {
    at += 6;
    const auto end = response.find("\n\n", at);
    const auto payload = response.substr(at, end - at);
    if (payload == "[DONE]") break;
    const auto parsed = dgpp::minijson::parse(payload);
    for (const auto& choice : parsed.root.at("choices").items()) {
      content += choice.at("text").as_string();
      const auto& probs = choice.at("logprobs");
      if (!probs.is_null())
        for (const auto& token : probs.at("tokens").items()) tokens += token.as_string();
    }
    at = end;
  }
  require(content == "ABX" && tokens == content,
          "released tail retains each token's metadata once");
}

DGPP_TEST(serve_wake_file_result_and_exception_are_published_before_notification) {
  for (bool fail : {false, true}) {
    std::string directory = "/tmp/dgpp-wake-file-XXXXXX";
    require(mkdtemp(directory.data()) != nullptr, "temporary extractor directory");
    struct Cleanup {
      std::string path;
      ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{directory};
    const auto command = directory + "/extract";
    // Delay completion beyond the request pass so its own socket readiness
    // cannot hide a missing result notification. No model work is needed.
    {
      std::ofstream out(command);
      out << "#!/bin/sh\nsleep 0.1\n" << (fail ? "exit 1\n" : "printf hello > \"$5\"\n");
    }
    require(chmod(command.c_str(), 0700) == 0, "executable test extractor");
    dgpp::serve::FileInputConfig config;
    config.pdf_command = command;
    WakeServiceRig rig(config);
    Client client(rig.http.port());
    const std::string body =
        "{\"model\":\"" + kModel +
        R"(","messages":[{"role":"user","content":[{"type":"file","file":{"filename":"data.pdf","file_data":"JVBERi0="}}]}],"max_tokens":2,"stream":true})";
    client.send_all(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: "
        "application/json\r\nContent-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body);
    rig.service.wait_request();
    const auto response = client.read_until(fail ? "\"error\"" : "\r\n\r\n", 1000);
    require(response.find(fail ? "\"error\"" : "200 OK") != std::string::npos,
            "file result or exception delivered before five-second poll");
  }
}

DGPP_TEST(serve_images_capability_validation_and_streaming) {
  ServiceRig rig;
  const std::string png =
      "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/"
      "x8AAwMCAO+a0ioAAAAASUVORK5CYII=";
  const auto body = [&](const std::string& url, bool stream) {
    return "{\"model\":\"glm-5.3-flash-fp8\",\"max_tokens\":1,\"stream\":" +
           std::string(stream ? "true" : "false") +
           ",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":"
           "\"describe\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"" +
           url + "\"}}]}]}";
  };
  auto response = post_chat(rig, body(png, false), "unsupported_content_type");
  require(response.find("400 Bad Request") != std::string::npos,
          "text-only frontend refuses images");
  rig.frontend.images_available = true;
  response = post_chat(rig, body(png, false), "unsupported_content_type");
  require(response.find("400 Bad Request") != std::string::npos, "text-only engine refuses images");
  rig.engine.images_available = true;
  response = post_chat(rig, body(png, false), "usage");
  require(response.find("200 OK") != std::string::npos &&
              response.find("\"prompt_tokens\":24") != std::string::npos,
          "image expansion counted in usage: " + response);
  response = post_chat(rig, body(png, true), "[DONE]");
  require(
      response.find("200 OK") != std::string::npos && response.find("[DONE]") != std::string::npos,
      "image SSE completes");
  require(rig.engine.image_prefills == 2, "image payload reached both prefills");
  response = post_chat(rig, body("data:image/png;base64,AAAA", false), "invalid_image");
  require(response.find("messages[0].content[1].image_url.url") != std::string::npos,
          "invalid image names the precise field");
}

DGPP_TEST(serve_video_requires_both_capabilities_and_reaches_the_engine) {
  ServiceRig rig;
  const std::string body =
      R"({"model":"glm-5.3-flash-fp8","max_tokens":1,"messages":[{"role":"user","content":[{"type":"video_url","video_url":{"url":"fixture"}}]}]})";
  auto response = post_chat(rig, body, "unsupported_content_type");
  require(response.find("400 Bad Request") != std::string::npos, "text frontend refuses video");
  rig.frontend.video_available = true;
  response = post_chat(rig, body, "unsupported_content_type");
  require(response.find("400 Bad Request") != std::string::npos, "image-only engine refuses video");
  rig.engine.images_available = true;
  rig.engine.video_available = true;
  response = post_chat(rig, body, "usage");
  require(response.find("200 OK") != std::string::npos && rig.engine.image_prefills == 1,
          "video payload reaches prefill");
  Client models(rig.port());
  models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
  require(models.read_available(800).find("\"input_modalities\":[\"text\",\"video\"]") !=
              std::string::npos,
          "model capabilities report the effective video modality");
  auto wrong_role = body;
  wrong_role.replace(wrong_role.find("user"), 4, "assistant");
  response = post_chat(rig, wrong_role, "unsupported_content_type");
  require(response.find("400 Bad Request") != std::string::npos, "video requires a user message");
}

DGPP_TEST(serve_models_reports_the_active_rope_and_the_effective_limit) {
  // The request-context surface (review item 7, 2026-09-18): what ramp is in
  // force, and what one request may actually reach. Both fields are additive —
  // a build with the knob off, or a rig that names neither bound, sends
  // exactly the model object it sent before.
  {
    ServiceRig rig;
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string ml = models.read_available(800);
    require(ml.find("\"rope_scaling\"") == std::string::npos &&
                ml.find("\"context\"") == std::string::npos &&
                ml.find("\"context_length\"") == std::string::npos &&
                ml.find("\"max_model_len\"") == std::string::npos,
            "nothing advertised when nothing is set: " + ml.substr(0, 600));
  }
  // The 512K recipe: YaRN x2 over 262 144 positions, in a 1 048 576-token
  // pool. The ramp rides the deployment's own field names with the values it
  // derives, and the limit is the MINIMUM of the two bounds — the ceiling
  // here, because the pool clears it.
  {
    ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false, {}, 0, {},
                   dgpp::RopeScaling{2.0, 262144, 32.0, 1.0, 1.0, 4.0}, 524288, 1048576);
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string ml = models.read_available(800);
    require(ml.find("\"rope_scaling\":{\"rope_type\":\"yarn\",\"factor\":2") != std::string::npos &&
                ml.find("\"original_max_position_embeddings\":262144") != std::string::npos &&
                ml.find("\"scaled_max_position_embeddings\":524288") != std::string::npos,
            "the active ramp: " + ml);
    require(ml.find("\"context_length\":524288") != std::string::npos &&
                ml.find("\"max_model_len\":524288") != std::string::npos &&
                ml.find("\"context\":{\"request_limit_tokens\":524288,"
                    "\"position_ceiling_tokens\":524288,\"kv_pool_tokens\":1048576,"
                    "\"limited_by\":\"position-ceiling\"}") != std::string::npos,
            "the ceiling is the smaller bound: " + ml);
  }
  // The other half of the sentence: a pool SHORTER than the ceiling (an
  // engine.kv_capacity below the YaRN limit) is what bounds the request, and
  // the response says so — and with the knob unset the ramp stays off the
  // wire, so a client can never read a YaRN it is not getting.
  {
    ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false, {}, 0, {},
                   std::nullopt, 524288, 262144);
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    const std::string ml = models.read_available(800);
    require(ml.find("\"rope_scaling\"") == std::string::npos, "plain rope: " + ml);
    require(ml.find("\"request_limit_tokens\":262144") != std::string::npos &&
                ml.find("\"limited_by\":\"kv-pool\"") != std::string::npos,
            "the pool is the smaller bound: " + ml);
    Client detail(rig.port());
    detail.send_all("GET /v1/models/" + kModel + " HTTP/1.1\r\nHost: t\r\n\r\n");
    const auto raw = detail.read_response(2000);
    const auto parsed = dgpp::minijson::parse_document(std::string_view(raw).substr(raw.find("\r\n\r\n") + 4));
    const auto& model = parsed.root;
    require(model.at("context_length").as_int() == 262144 &&
                model.at("max_model_len").as_int() == model.at("context").at("request_limit_tokens").as_int(),
            "the detail endpoint advertises the same window to flat and nested readers");
  }
}

DGPP_TEST(serve_outputBudget_clipsOnlyDefaultsAndResponses) {
  // Both advertised bounds, and a third engine that quotes blocks only.
  for (const int limit : {12, 16, 400}) {
    ServiceRig rig(8, model_defaults(), true, std::nullopt, false, false, {}, 0, {}, std::nullopt,
                   limit == 12 ? 12 : 0, limit == 400 ? 0 : 16);
    const auto prompt = std::string(limit - 4, 'x');
    const auto chat = "{\"model\":\"" + kModel + "\",\"messages\":[{\"role\":\"user\",\"content\":\"" +
                      prompt + "\"}]";
    const auto legacy = "{\"model\":\"" + kModel + "\",\"prompt\":\"" + prompt + "\"";
    for (const std::string suffix : {"}", ",\"max_tokens\":null}"}) {
      const auto one = post_full(rig, chat + suffix);
      const auto two = post_legacy(rig, legacy + suffix, "reasoning_tokens\":");
      for (const auto& result : {one, two})
        require(json_number(result, "\"completion_tokens\":") == 4,
                "an omitted cap uses just the remaining context: " + result);
    }
    for (const auto& over : {post_chat(rig, chat + ",\"max_completion_tokens\":8}", "context_length_exceeded"),
                             post_legacy(rig, legacy + ",\"max_tokens\":8}", "context_length_exceeded")}) {
      require(over.find("400 Bad Request") != over.npos &&
                  over.find("maximum context length is " + std::to_string(limit) + " tokens") != over.npos &&
                  over.find("prompt contains " + std::to_string(limit - 4) + " input tokens") != over.npos &&
                  over.find("requested 8 output tokens") != over.npos,
              "an explicit cap equal to the default yields a recoverable error: " + over);
    }
    const auto full = post_chat(rig, chat_body(std::string(limit, 'x'), 1), "context_length_exceeded");
    require(full.find("no room for output") != full.npos && full.find("requested ") == full.npos,
            "a full prompt cannot be retried with a smaller output cap: " + full);
    const auto response = post_responses(rig, "{\"stream\":true,\"model\":\"" + kModel + "\",\"input\":\"" + prompt +
                                              "\",\"max_output_tokens\":8}");
    require(response.find("200 OK") != response.npos && json_number(response, "\"output_tokens\":") == 4,
            "Responses keeps treating its explicit cap as a ceiling: " + response);
  }
}

DGPP_TEST(serve_rejections_discoveryAndInferenceCountOnce) {
  ServiceRig rig;
  const auto get = [&](const std::string& path) {
    Client c(rig.port());
    c.send_all("GET " + path + " HTTP/1.1\r\nHost: t\r\n\r\n");
    return c.read_response(2000);
  };
  require(get("/v1/props").find("404 Not Found") != std::string::npos, "foreign discovery probe");
  require(get("/v1/models/missing").find("model_not_found") != std::string::npos, "detail lookup");
  post_chat(rig, R"({"model":"missing","messages":[]})", "model_not_found");
  post_chat(rig, chat_body("abcd", 0), "invalid_request_error");
  post_chat(rig, chat_body("abcd", 400), "context_length_exceeded");
  const auto raw = get("/metrics");
  const auto metrics = dgpp::minijson::parse_document(std::string_view(raw).substr(raw.find("\r\n\r\n") + 4));
  const auto& service = metrics.root.at("service");
  require(service.at("rejects_bad").as_int() == 5 && service.at("requests_total").as_int() == 0,
          "direct and prepared rejections count once and never reach admission");
  const auto prom = get("/metrics/prometheus");
  for (const char* reason : {"unknown_route", "model", "invalid_request", "context_length_exceeded"}) {
    const int count = std::string_view(reason) == "model" ? 2 : 1;
    require(service.at("rejects_by_reason").at(reason).as_int() == count &&
                prom.find("dgpp_request_rejections_total{model_name=\"" + kModel + "\",reason=\"" +
                          reason + "\"} " + std::to_string(count) + "\n") != prom.npos,
            std::string("same rejection counts on both routes for ") + reason);
  }
}

DGPP_TEST(serve_images_prefix_cache_defaults_on_and_respects_opt_out) {
  ServiceRig rig(8, dgpp::sample::greedy_params(), false, std::nullopt, false, false, {}, 4);
  rig.frontend.images_available = true;
  rig.engine.images_available = true;
  const std::string body =
      R"({"model":"glm-5.3-flash-fp8","max_tokens":1,"messages":[{"role":"user","content":[)"
      R"({"type":"text","text":"ab|cd|ef"},{"type":"image_url","image_url":{"url":)"
      R"("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a0ioAAAAASUVORK5CYII="}}]}]})";
  const auto first = post_chat(rig, body, "usage");
  const auto second = post_chat(rig, body, "usage");
  require(first.find("200 OK") != std::string::npos && second.find("\"cached_tokens\":4") != std::string::npos,
          "image request uses its available prefix by default: " + second);
  const auto operations = rig.engine.prefix_ops();
  const auto disabled = body.substr(0, body.size() - 1) + ",\"prefix_cache\":false}";
  const auto uncached = post_chat(rig, disabled, "usage");
  require(uncached.find("\"cached_tokens\":0") != std::string::npos &&
              rig.engine.prefix_ops() == operations && rig.engine.image_prefills == 3,
          "explicit opt-out still performs image prefill without cache operations");

}

namespace {
struct PreparationGate {
  std::mutex mutex;
  std::condition_variable changed;
  int entered = 0;
  bool open = false;
  void enter(std::string_view text) {
    if (!text.starts_with("slow")) return;
    std::unique_lock lock(mutex);
    ++entered;
    changed.notify_all();
    changed.wait(lock, [&] { return open; });
  }
  void wait(int count) {
    std::unique_lock lock(mutex);
    require(changed.wait_for(lock, std::chrono::seconds(3), [&] { return entered >= count; }),
            "configured preparation workers start independently");
  }
  void release() {
    std::lock_guard lock(mutex);
    open = true;
    changed.notify_all();
  }
  struct Release {
    PreparationGate& gate;
    ~Release() { gate.release(); }
  };
};
std::unique_ptr<ServiceRig> preparation_rig(int slots, int queue_limit = 8,
                                            size_t bytes = 1ull << 30) {
  return std::make_unique<ServiceRig>(queue_limit, dgpp::sample::greedy_params(), false,
                                      std::nullopt, false, false, dgpp::sched::AdmissionPolicy{}, 0,
                                      dgpp::serve::FileInputConfig{}, std::nullopt, 0, 0, false,
                                      false, "{}", dgpp::serve::kDefaultSsePingInterval,
                                      dgpp::text::DsmlDialect::kV41, slots, bytes);
}
void send_preparation(Client& client, std::string_view prompt, bool chat = true,
                      bool stream = false) {
  const auto body = chat ? chat_body(std::string(prompt), 2, stream ? ",\"stream\":true" : "")
                         : "{\"model\":\"" + kModel + "\",\"prompt\":\"" + std::string(prompt) +
                               "\",\"max_tokens\":2}";
  client.send_all(std::string("POST /v1/") + (chat ? "chat/completions" : "completions") +
                  " HTTP/1.1\r\nHost: t\r\nContent-Length: " + std::to_string(body.size()) +
                  "\r\n\r\n" + body);
}
std::string preparation_metrics(ServiceRig& rig) {
  Client metrics(rig.port());
  metrics.send_all("GET /metrics/prometheus HTTP/1.1\r\nHost: t\r\n\r\n");
  return metrics.read_response(1000);
}
}  // namespace

DGPP_TEST(serve_preparation_smallRequestAndHealthPassBlockedPreparation) {
  PreparationGate gate;
  auto rig = preparation_rig(2);
  PreparationGate::Release release{gate};
  rig->frontend.encode_hook = [&](std::string_view text) { gate.enter(text); };
  Client slow(rig->port());
  send_preparation(slow, "slow request");
  gate.wait(1);
  Client health(rig->port());
  health.send_all("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
  require(health.read_response(1000).find("200 OK") != std::string::npos,
          "HTTP responds while preparation is held");
  Client quick(rig->port());
  send_preparation(quick, "quick", false);
  require(quick.read_response(1000).find("200 OK") != std::string::npos,
          "a later legacy request completes before an earlier chat preparation");
  require(rig->service.stats().requests_total == 1, "held request has not reached admission");
  Client stream(rig->port());
  send_preparation(stream, "stream", true, true);
  require(stream.read_until("[DONE]", 1000).find("[DONE]") != std::string::npos,
          "SSE output drains while another request is preparing");
  gate.release();
  require(slow.read_response(2000).find("200 OK") != std::string::npos, "held chat completes");
}

DGPP_TEST(serve_preparation_poolMatchesEngineSlotsAndBoundsQueue) {
  for (int slots : {1, 2, 4, 16}) {
    PreparationGate gate;
    auto rig = preparation_rig(slots, 1);
    PreparationGate::Release release{gate};
    rig->frontend.encode_hook = [&](std::string_view text) { gate.enter(text); };
    std::vector<std::unique_ptr<Client>> clients;
    for (int i = 0; i < slots; ++i) {
      clients.push_back(std::make_unique<Client>(rig->port()));
      send_preparation(*clients.back(), "slow");
    }
    gate.wait(slots);
    clients.push_back(std::make_unique<Client>(rig->port()));
    send_preparation(*clients.back(), "slow queued");
    const std::string pending = "dgpp_preparation_pending{model_name=\"" + kModel + "\"} " +
                                std::to_string(slots + 1) + "\n";
    bool queued = false;
    for (int i = 0; i < 50 && !queued; ++i)
      queued = preparation_metrics(*rig).find(pending) != std::string::npos;
    require(queued, "one request queues behind every configured worker");
    {
      std::lock_guard lock(gate.mutex);
      require(gate.entered == slots, "pool does not create a thread for queued work");
    }
    Client excess(rig->port());
    send_preparation(excess, "quick");
    require(excess.read_response(1000).find("preparation_busy") != std::string::npos,
            "full preparation queue sheds immediately");
    clients.pop_back();  // Disconnect the unstarted request, freeing its slot.
    const std::string reclaimed =
        "dgpp_preparation_pending{model_name=\"" + kModel + "\"} " + std::to_string(slots) + "\n";
    bool freed = false;
    for (int i = 0; i < 50 && !freed; ++i)
      freed = preparation_metrics(*rig).find(reclaimed) != std::string::npos;
    require(freed, "disconnect releases queued work before running workers finish");
    clients.clear();
    gate.release();
  }
}

DGPP_TEST(serve_preparation_payloadBudgetIncludesPreparedTokensAndReclaimsErrors) {
  auto rig = preparation_rig(2, 8, 512);
  Client expanded(rig->port());
  send_preparation(expanded, std::string(150, 'a'), false);
  require(expanded.read_response(1000).find("preparation_busy") != std::string::npos,
          "small source whose token payload exceeds the budget is refused");
  Client oversized(rig->port());
  send_preparation(oversized, std::string(600, 'a'), false);
  require(oversized.read_response(1000).find("preparation_busy") != std::string::npos,
          "input byte budget applies before tokenization");
  Client quick(rig->port());
  send_preparation(quick, "quick", false);
  require(quick.read_response(1000).find("200 OK") != std::string::npos,
          "rejected requests return their byte reservations");
}

DGPP_TEST(serve_preparation_shutdownIncludesQueuedAndRunningRequests) {
  PreparationGate gate;
  auto rig = preparation_rig(1);
  PreparationGate::Release release{gate};
  rig->frontend.encode_hook = [&](std::string_view text) { gate.enter(text); };
  Client running(rig->port()), queued(rig->port());
  send_preparation(running, "slow");
  gate.wait(1);
  send_preparation(queued, "quick");
  // Synchronize with HTTP dispatch before initiating shutdown.
  const std::string pending = "dgpp_preparation_pending{model_name=\"" + kModel + "\"} 2\n";
  bool seen = false;
  for (int i = 0; i < 50 && !seen; ++i)
    seen = preparation_metrics(*rig).find(pending) != std::string::npos;
  require(seen, "both requests are pending");
  rig->service.begin_shutdown();
  require(!rig->service.drained(), "running preparation participates in drain");
  gate.release();
  require(running.read_response(1000).find("server_shutdown") != std::string::npos &&
              queued.read_response(1000).find("server_shutdown") != std::string::npos,
          "shutdown answers both preparations without admitting either");
  require(rig->service.stats().requests_total == 0, "no preparation admitted after shutdown");
}

DGPP_TEST(serve_preparation_workerExceptionDoesNotLoseCapacity) {
  auto rig = preparation_rig(1);
  rig->frontend.encode_hook = [](std::string_view text) {
    if (text == "throw") throw std::runtime_error("frontend fixture failure");
  };
  Client bad(rig->port());
  send_preparation(bad, "throw", false);
  require(bad.read_response(1000).find("500 Internal Server Error") != std::string::npos,
          "legacy frontend exception becomes an HTTP error");
  Client good(rig->port());
  send_preparation(good, "quick", false);
  require(good.read_response(1000).find("200 OK") != std::string::npos,
          "worker survives a preparation exception");
}

DGPP_TEST(serve_preparation_runningDisconnectDiscardsResult) {
  PreparationGate gate;
  auto rig = preparation_rig(1);
  PreparationGate::Release release{gate};
  rig->frontend.encode_hook = [&](std::string_view text) { gate.enter(text); };
  {
    Client running(rig->port());
    send_preparation(running, "slow");
    gate.wait(1);
  }
  // A second request must queue until the disconnected worker returns.
  Client next(rig->port());
  send_preparation(next, "quick", false);
  const std::string pending = "dgpp_preparation_pending{model_name=\"" + kModel + "\"} 2\n";
  bool seen = false;
  for (int i = 0; i < 50 && !seen; ++i)
    seen = preparation_metrics(*rig).find(pending) != std::string::npos;
  require(seen, "running disconnect retains capacity until the worker returns");
  gate.release();
  require(next.read_response(2000).find("200 OK") != std::string::npos,
          "worker capacity is reusable after disconnect");
  require(rig->service.stats().requests_total == 1,
          "disconnected preparation never reaches engine admission");
  require(preparation_metrics(*rig).find("dgpp_preparation_payload_bytes{model_name=\"" + kModel +
                                         "\"} 0\n") != std::string::npos,
          "discarded and completed payload reservations are released");
}

DGPP_TEST(serve_preparation_byteReservationSurvivesAdmissionHandoff) {
  auto rig = preparation_rig(2, 8, 900);
  rig->gate = true;
  Client first(rig->port());
  send_preparation(first, std::string(50, 'a'), false);
  for (int i = 0; i < 1000 && rig->service.stats().requests_total == 0; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  require(rig->service.stats().requests_total == 1,
          "first prepared payload waits for engine admission");
  Client second(rig->port());
  send_preparation(second, std::string(50, 'b'), false);
  require(second.read_response(1000).find("preparation_busy") != std::string::npos,
          "handing a payload to admission does not bypass its byte reservation");
  rig->gate = false;
  require(first.read_response(2000).find("200 OK") != std::string::npos, "first request completes");
  Client third(rig->port());
  send_preparation(third, std::string(50, 'c'), false);
  require(third.read_response(2000).find("200 OK") != std::string::npos,
          "retirement returns the payload reservation");
}

DGPP_TEST(serve_glimmer_constraintsAndResponseFormat) {
  struct Reset {
    ~Reset() { FakeFrontend::glimmer_format = false; }
  } reset;
  FakeFrontend::glimmer_format = true;
  ServiceRig rig(/*queue_limit=*/8, model_defaults(), /*can_sample=*/true,
                 std::nullopt, /*with_markers=*/true);
  {
    Client models(rig.port());
    models.send_all("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    require(models.read_available(800).find(
                "\"response_format\":{\"json_object\":true,\"json_schema\":true}") !=
                std::string::npos,
            "Glimmer advertises constrained response_format");
  }
  const std::string weather_tools =
      R"(,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}}}])";
  const std::string schema =
      R"({"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false})";
  const std::string rf =
      R"(,"response_format":{"type":"json_schema","json_schema":{"name":"reply","strict":true,"schema":)" +
      schema + "}}";
  (void)post_until_usage(
      rig, chat_body("abcd", 16, weather_tools + R"(,"tool_choice":"required","parallel_tool_calls":false)"));
  (void)post_until_usage(
      rig, chat_body("abcd", 16,
                     weather_tools +
                         R"(,"tool_choice":{"type":"function","function":{"name":"get_weather"}})"));
  (void)post_until_usage(rig, chat_body("abcd", 16, rf));
  const std::string globals_with_rf = rig.frontend.last_globals();
  require(globals_with_rf.find("\"response_format\"") != std::string::npos,
          "Glimmer forwards json_schema response_format to its chat template");
  (void)post_until_usage(rig, chat_body("abcd", 16, weather_tools + rf));
  const auto grammars = rig.engine.grammars();
  using Mode = dgpp::text::GrammarSpec::Mode;
  require(grammars.size() == 4, "four constrained Glimmer requests armed grammars");
  require(grammars[0].mode == Mode::kRequired && !grammars[0].parallel,
          "Glimmer required single call");
  require(grammars[1].mode == Mode::kNamed && grammars[1].named == "get_weather",
          "Glimmer named call");
  require(grammars[2].mode == Mode::kJson && grammars[2].json_schema.find("\"answer\"") != std::string::npos,
          "Glimmer json_schema response_format");
  require(grammars[3].mode == Mode::kJsonOrTools && !grammars[3].tools.empty() &&
              grammars[3].json_schema.find("\"answer\"") != std::string::npos,
          "Glimmer auto tools + json_schema");
}
