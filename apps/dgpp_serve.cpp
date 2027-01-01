// OpenAI-compatible text service for GLM-5.3, Qwen3.8 and GLM-4.7.
// Rank 0 owns HTTP ingress, tokenization and template rendering. Its
// engine thread drains admissions and cancellations, journals them to
// peers, then runs one scheduler tick. Peers apply the record and tick
// without an HTTP frontend.
//
// Multi-rank execution uses resident weights and distributed picks.
// Single-node graph mode also uses resident weights, with identity bus
// collectives. Single-node mode without graph decode streams layers
// through the eager engine. The memory plan validates the chosen shape.
//
// Threads: HTTP owns connections and responses; a fixed pool prepares
// requests. The engine owns model execution; journal peers follow rank 0's
// scheduler operations.
// See DESIGN §11 and docs/operations.md.
//

// USAGE
//   dgpp-serve --model ORG/NAME | --checkpoint-dir DIR
//     [--port N (default 18080; rank 0 only)] [--kv-capacity TOKENS]
//     [--kv-dtype bf16|fp8|fp4] [--prefill bounded|exact]
//     [--max-concurrency N] [--queue-limit N] [--default-max-tokens N]
//     [--max-connections N] [--no-eos]
//   fabric: --world N --rank R (--peer HOST when rank > 0)
//     [--fabric-port N (29970)] [--journal-port N (29971)]
//     [--rendezvous-timeout-ms N (120000)]
//     [--decode-graph [--mtp]] [--graph-batch-min-live N]
//       (adaptive scalar/fixed batch; concurrency * T <= 8; N defaults to
//        min(4, max-concurrency) and must lie in [1, max-concurrency])
//   sampling (M6 6b): the defaults come from generation_config.json;
//     [--temperature X] [--top-p X] [--top-k N] [--min-p X]
//     [--repetition-penalty X] override them for the process, [--seed N]
//     fixes the seed of every request that omits one.
//   tools and reasoning (M6 6f): requests may carry tools / tool_choice /
//     reasoning_effort / chat_template_kwargs; the response splits
//     reasoning_content, content and tool_calls from the token ids on
//     rank 0 (DESIGN §11); [--reasoning-in-content] folds the reasoning
//     into content for clients that expect the raw transcript. Every engine samples
//     exactly (DESIGN §10, the device path; §9 under --mtp, the exact
//     speculative accept test on the device).
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "adapters/artifact.hpp"
#include "adapters/bus_sum.hpp"
#include "adapters/sha256.hpp"
#include "common/bf16_residency.hpp"
#include "common/resident_image_dir.hpp"
#include "common/cpu_wait.hpp"
#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "common/process_memory.hpp"
#include "dgpp_version.hpp"
#include "engine/eager_engine.hpp"
#include "engine/graph_engine.hpp"
#include "engine/memory_plan.hpp"
#include "engine/verify_schedule.hpp"
#include "kernels/bf12_companions.hpp"
#include "kernels/draft_head.hpp"
#include "kernels/l2_prefetch.hpp"
#include "kernels/latent_format.hpp"
#include "kernels/packq_gemm.hpp"
#include "loaders/architecture.hpp"
#include "loaders/hf_cache.hpp"
#include "loaders/ngram_cache.hpp"
#include "models/dory/binding.hpp"
#include "models/dory/config.hpp"
#include "models/dory/forward.hpp"
#include "models/dory/loader.hpp"
#include "models/dsv4/config.hpp"
#include "models/dsv4/loader.hpp"
#include "models/dsv4/model.hpp"
#include "models/dsv41/config.hpp"
#include "models/dsv41/loader.hpp"
#include "models/dsv41/model.hpp"
#include "models/flint/config.hpp"
#include "models/flint/forward.hpp"
#include "models/hy41/forward.hpp"
#include "models/glimmer/forward.hpp"
#include "models/inkling2/config.hpp"
#include "models/inkling2/draft.hpp"
#include "models/inkling2/forward.hpp"
#include "models/glm/fabric_engine.hpp"
#include "models/glm/forward.hpp"
#include "models/glm/gen_engine.hpp"
#include "models/moe_layer.hpp"
#include "models/glm4/config.hpp"
#include "models/glm4/forward.hpp"
#include "models/glm_dsa/config.hpp"
#include "models/ling/forward.hpp"
#include "models/ling/vision.hpp"
#include "models/nemochonk/forward.hpp"
#include "serve/nemochonk_frontend.hpp"
#include "models/ergo/config.hpp"
#include "models/ergo/forward.hpp"
#include "models/glm_dsa/model.hpp"
#include "models/mimo/config.hpp"
#include "models/mimo/forward.hpp"
#include "models/minimax/dspark.hpp"
#include "models/minimax/forward.hpp"
#include "models/qwen/config.hpp"
#include "models/qwen/forward.hpp"
#include "models/qwen/model35.hpp"
#include "net/collective_bus.hpp"
#include "net/bus_kernel.hpp"
#include "sched/scheduler.hpp"
#include "serve/checkpoint_asset.hpp"
#include "serve/cluster_config.hpp"
#include "serve/engine_watchdog.hpp"
#include "serve/fabric_serve.hpp"
#include "serve/frontend.hpp"
#include "serve/generation_service.hpp"
#include "serve/glm_vision_frontend.hpp"
#include "serve/hy41_frontend.hpp"
#include "serve/http_server.hpp"
#include "serve/inkling_vision_frontend.hpp"
#include "serve/minimax_vision_frontend.hpp"
#include "serve/nvme_cache_check.hpp"
#include "serve/prefill_policy.hpp"
#include "serve/qwen_vision_frontend.hpp"
#include "serve/rank_metrics.hpp"
#include "serve/shutdown_watchdog.hpp"
#include "text/chat_template.hpp"
#include "text/dsv41_prompt.hpp"
#include "text/dsv4_prompt.hpp"
#include "text/tokenizer.hpp"
#include "text/tool_grammar.hpp"

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

// SIGINT/SIGTERM → the orderly stop (flush, then exit). Installed for
// every rank: peers poll the flag between journal reads.
std::atomic<bool> g_stop_requested{false};
std::atomic<int> g_stop_signals{0};
void on_signal(int) {
  g_stop_requested.store(true);
  if (g_stop_signals.fetch_add(1) >= 1) std::_Exit(2);
}

// A peer follows rank 0's journal to the stop record during graceful
// shutdown. The independent watchdog bounds this wait; the signal handler
// forces an immediate exit on a second signal, even inside a collective.
bool peer_should_stop(int rank) {
  static std::atomic<bool> warned{false};
  const int n = g_stop_signals.load();
  if (n == 1 && !warned.exchange(true))
    DGPP_LOG_WARN(
        "rank {}: signal — following rank 0's journal to its stop record "
        "(drain-on-stop); a second signal exits now, under whatever "
        "collective is in flight",
        rank);
  return n >= 2;
}

// The op stream goes to disk as it is recorded (OpStreamObserver::open);
// a rank that cannot open its file says so once and keeps the stream in
// memory, as every run did before 2026-09-13.
void open_ops_file(dgpp::serve::OpStreamObserver* oplog,
                   const std::string& path) {
  if (!oplog->open(path))
    DGPP_LOG_ERROR("serve: cannot write {} — the op stream stays in memory",
                   path);
}

struct ServeKnobs {
  std::string checkpoint_id;  // Hugging Face repository before any API model alias
  size_t tokenizer_word_cache_entries = 0;
  dgpp::serve::FileInputConfig file_inputs;
  int world = 1;  // dgpp_build_info's world_size
  uint16_t http_port = 8080;
  std::string http_bind = "0.0.0.0";
  int64_t http_max_body_bytes = dgpp::serve::kDefaultHttpMaxBodyBytes;
  int sse_ping_interval = dgpp::serve::kDefaultSsePingInterval;
  std::string stream_flush = "pass";
  int max_connections = 64;
  int queue_limit = 64;
  int admission_gather_ms = 3;
  int default_max_tokens = 256;
  dgpp::sample::Params sampling_defaults = dgpp::sample::greedy_params();
  std::optional<uint64_t> fixed_seed;
  bool reasoning_in_content = false;
  bool model_call_text = true;  // a history call as the model wrote it (ServiceConfig)
  // Native template defaults; request kwargs override the same keys.
  std::string default_chat_template_kwargs = "{}";
  dgpp::sched::AdmissionPolicy admission;  // M6 6d: full (default) or grow
  double stats_interval_s = 10.0;  // the throughput line's period; 0 = off
  bool mtp = false;                // the throughput line's MTP group
  // The request-context surface (review item 7, 2026-09-18): what /v1/models
  // reports beside the sampling defaults. The two bounds of one request — the
  // family's positional ceiling and the K/V pool it seats in — plus the rope
  // ramp that lifted the ceiling when the knob is on. The app computes them
  // (it owns the pool arithmetic and the knob); the service only puts them on
  // the wire. 0 = this family does not report it, and the field stays off the
  // response.
  int64_t position_ceiling = 0;
  int64_t kv_pool_tokens = 0;
  std::optional<dgpp::RopeScaling> rope_scaling;
};

// Pinned words for the sampler's collectives, allocated BEFORE the world
// forms (the allocation discipline) and released after the bus stops.
struct PinnedWords {
  uint16_t* data = nullptr;
  explicit PinnedWords(size_t elems) {
    DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&data),
                               sizeof(uint16_t) * std::max<size_t>(elems, 2),
                               cudaHostAllocDefault));
  }
  ~PinnedWords() {
    if (data) cudaFreeHost(data);
  }
  PinnedWords(const PinnedWords&) = delete;
  PinnedWords& operator=(const PinnedWords&) = delete;
};

// The pre-flight memory check: every byte the model, the
// prefix arena and the engine will allocate, from the same formulas their
// constructors use, against the node's free memory — BEFORE the first
// allocation. A configuration that does not fit is refused here with the
// plan itemized and the largest context that would fit named; the
// alternative was the node driven into its memory watermark (the 262k-token
// context that froze the fabric and needed a reboot). The measure is the
// kernel's MemAvailable (the GB10's unified pool is the host's memory): the
// device's own free figure counts 0.6 to 0.8 GiB of kernel reserves that
// are never handed out.
// The check runs once the CUDA runtime and the bus are up, so their memory
// is already out of the free figure. What a rank takes after the check and
// the plan does not list is the driver's records for the memory it hands
// out (kDevicePageRecordShare). The check adds them to the plan and refuses
// what does not fit: no margin is kept on top, and its log line says what
// the plan leaves. On Ergo at world 4 with a 262,144-token pool that figure
// is 1.1 to 1.2 GiB on three of the nodes, which have 0.95 to 1.15 GiB
// available while they serve. The
// loader's pinned staging mirror is a plan item that the resident families
// free before their caches are allocated, so a load does not peak above the
// steady state. An overshoot hangs the fabric rather than erroring, so the
// head node must not run builds beside a serving world that fills it.
constexpr double kPageRecordShare = dgpp::kDevicePageRecordShare;
// engine.memory_headroom_gib's default. The key is an operator's reserve for
// whatever else a node runs.
constexpr double kMemoryHeadroomGib = 0.0;

std::string gib(double bytes) {
  return std::format("{:.2f} GiB", bytes / (1024.0 * 1024.0 * 1024.0));
}

// ---- the family interface ------------------------------------
// What the boot needs from a model family — its config facts, its memory
// plan, its model and its engines — so one server boots GLM-5.3-Flash and
// Qwen3.8-Flash-Next from config.json's architecture. The engine adapters
// are templates over the model (engine/*.hpp); the family owns the model
// and hands out the adapters behind the scheduler's engine interface.
struct ServeGraphEngine {
  virtual ~ServeGraphEngine() = default;
  virtual dgpp::sched::SchedulerEngine* engine() = 0;
  virtual void warm_captures(const std::vector<int64_t>& prompt) = 0;
  // The scheduled verify depth (engine/verify_schedule.hpp), before the
  // warm capture; throws for a family without a confidence head.
  virtual void configure_verify_schedule(bool on, float row_ms, float lambda, int min_depth, float base_ms,
                                         bool adapt, int max_options, int max_live) = 0;
  // engine.mtp_schedule_per_request, behind configure_verify_schedule; throws
  // for a family whose pass keeps equal rows a request.
  virtual void configure_schedule_per_request(bool on, bool reuse_graphs, bool adapt_scalar) = 0;
  // engine.mtp_schedule_best_option: the recorded depth of the largest
  // expected gain in place of the next deeper one.
  virtual void set_schedule_best_option(bool on) = 0;
  // The sampled requests' draft rule (engine.mtp_draft), before the warm capture.
  virtual void set_proposal_drafts(bool on) = 0;
  // engine.mtp_draft_temperature: the drawn drafts' temperature as a fraction of the request's.
  virtual void set_proposal_temperature_scale(float scale) = 0;
  // engine.mtp_verify: block verification (true) or the token rule, before the warm capture.
  virtual void set_block_verify(bool on) = 0;
  virtual void set_decode_pdl(bool on) = 0;
  // engine.dflash_batch_rows: the block drafter's batched verify rows budget, before the warm capture.
  virtual void configure_block_rows_budget(int budget) = 0;
  // engine.mtp_schedule_sampled_scale, before the warm capture.
  virtual void set_sampled_schedule_scale(float scale) = 0;
  // engine.mtp_schedule_drawn: drawn drafts follow the schedule, before the warm capture.
  virtual void set_sampled_schedule_drawn(bool on) = 0;
  // engine.lookup_draft*: fuse strong prompt-history matches into MTP
  // drafts, before the warm capture.
  virtual void set_lookup_drafts(bool on, int nmin, int nstrong, int agree) = 0;
  // engine.prefill_group: several cold prompts as the spans of one walk.
  virtual void set_prefill_group(bool on) = 0;
};

template <class Model>
struct ServeGraphEngineOf final : ServeGraphEngine {
  dgpp::GraphEngineAdapter<Model> eng;
  template <class... A>
  explicit ServeGraphEngineOf(A&&... a) : eng(std::forward<A>(a)...) {}
  dgpp::sched::SchedulerEngine* engine() override { return &eng; }
  void warm_captures(const std::vector<int64_t>& p) override { eng.warm_captures(p); }
  void configure_verify_schedule(bool on, float row_ms, float lambda, int min_depth, float base_ms,
                                 bool adapt, int max_options, int max_live) override {
    eng.configure_verify_schedule(on, row_ms, lambda, min_depth, base_ms, adapt, max_options, max_live);
  }
  void configure_schedule_per_request(bool on, bool reuse_graphs, bool adapt_scalar) override {
    eng.configure_schedule_per_request(on, reuse_graphs, adapt_scalar);
  }
  void set_schedule_best_option(bool on) override { eng.set_schedule_best_option(on); }
  void set_proposal_drafts(bool on) override { eng.set_proposal_drafts(on); }
  void set_proposal_temperature_scale(float scale) override { eng.set_proposal_temperature_scale(scale); }
  void set_block_verify(bool on) override { eng.set_block_verify(on); }
  void set_decode_pdl(bool on) override { eng.set_decode_pdl(on); }
  void configure_block_rows_budget(int budget) override { eng.configure_block_rows_budget(budget); }
  void set_sampled_schedule_scale(float scale) override { eng.set_sampled_schedule_scale(scale); }
  void set_sampled_schedule_drawn(bool on) override { eng.set_sampled_schedule_drawn(on); }
  void set_lookup_drafts(bool on, int nmin, int nstrong, int agree) override {
    eng.set_lookup_drafts(on, nmin, nstrong, agree);
  }
  void set_prefill_group(bool on) override { eng.set_prefill_group(on); }
};

struct ServeFamily {
  virtual ~ServeFamily() = default;
  virtual const char* name() const = 0;
  virtual bool has_ngram_table() const { return false; }
  virtual int64_t vocab_size() const = 0;
  virtual const std::vector<int64_t>& eos_token_ids() const = 0;
  virtual int64_t block_tokens() const = 0;
  virtual int prefill_chunk_tokens() const = 0;
  // engine.prefill_chunk_tokens, before the plan and the model. A family
  // whose chunk is fixed refuses the key.
  virtual void set_prefill_chunk_tokens(int tokens) {
    throw std::invalid_argument(std::string("engine.prefill_chunk_tokens ") + std::to_string(tokens) + ": the " + name() +
                                " family's prefill chunk is fixed at " + std::to_string(prefill_chunk_tokens()) +
                                " tokens (leave the key out)");
  }
  // engine.decode_attention_runs, before the model: a request's decode rows
  // walk its keys together. A family without that form refuses the key's
  // false, since its rows already walk alone.
  virtual void set_decode_attention_runs(bool on) {
    if (!on)
      throw std::invalid_argument(std::string("engine.decode_attention_runs false: the ") + name() +
                                  " family's decode rows have no shared walk to turn off (leave the key out)");
  }
  virtual void set_expert_parallel(bool on) {
    if (on)
      throw std::invalid_argument(std::string("engine.expert_parallel true: the ") + name() +
                                  " family does not support expert-parallel routed experts");
  }
  // Empty when a pool of `pool_tokens` fits the family's id spaces.
  virtual std::string pool_check(int64_t pool_tokens) const = 0;
  virtual const char* kv_format_name() const = 0;
  // The model's positional ceiling: the largest context the family's rope
  // can address. 0 = the family has no bound of its own (the others hold
  // theirs in the checkpoint's max_position_embeddings and keep the pool
  // note silent). A pool above it is legal — it seats concurrent
  // requests — but a single request can never pass it, so the launcher
  // says so out loud.
  virtual int64_t position_limit() const { return 0; }
  // Whether the family's chat template leaves the reasoning block to the
  // model: its generation prompt neither opens <think> nor closes a block,
  // and the model opens its own (MiMo-V2.6, Flint). The declaration goes
  // to the frontend's markers and the grammar vocabulary
  // (ChatMarkers::model_opens_thinking); a prompt's tokens never decide it.
  virtual bool model_opens_thinking() const { return false; }
  // The reasoning effort names of the family's chat template, when the
  // template takes its own set: the positive levels, and the template's own
  // word for no reasoning. A request then gets the level it names and any
  // other name is refused (TextFrontend::declare_reasoning_efforts). Empty
  // levels: the frontend maps the API's names for the template's tool format.
  struct ReasoningEfforts {
    std::vector<std::string> levels;
    std::string off;
  };
  virtual ReasoningEfforts reasoning_efforts() const { return {}; }
  // The decode rows the family serves in one fixed batch at most (2026-09-10,
  // engine/decode_outputs.hpp): the session-core families take the derived
  // shape up to kDecodeRowsMax; GLM-5.3-Flash takes it up to 32 since
  // 2026-10-14 (its build-time 8 before), as do the full GLM and GLM-4.7.
  virtual int decode_rows_cap() const = 0;
  // The MTP depth when neither the flag nor the file names one: one draft,
  // or the DSpark block's five (DeepSeek-V4.1).
  virtual int default_mtp_depth() const { return 1; }
  // The rows a slot's draft walks whatever the verify depth: the DSpark
  // families draft their whole block every pass (0: the draft's rows are the
  // verify rows').
  virtual int draft_block_rows() const { return 0; }
  // engine.mtp_draft "auto": whether the family's sampled requests draft
  // greedily (the draft's argmax under the P(draft) accept) — true where the
  // draft head's argmax is the better proposal than a draw from it.
  virtual bool greedy_draft_default() const { return false; }
  // What one recorded decode graph holds of the device once instantiated,
  // with the draft's block in it or without. A family that says so has its
  // graphs in the memory plan (scheduled_graph_variants of them). 0: the
  // plan's headroom covers them.
  virtual size_t graph_variant_bytes(bool /*draft*/) const { return 0; }
  // The same for a per-request variant (engine.mtp_schedule_per_request: a
  // batch's graph for one total of verify rows), where it differs.
  virtual size_t graph_shared_rows_variant_bytes(bool draft) const { return graph_variant_bytes(draft); }
  // The same for a variant of a step that also prefills, which is the pick
  // and draft tail alone (scheduled_mixed_graph_variants of them).
  virtual size_t graph_mixed_variant_bytes(bool /*draft*/) const { return 0; }
  // The bus's latency slot: the family's widest recorded decode fold
  // (`decode_rows` bf16 rows of its boundary width).
  virtual size_t lat_slot_bytes(int decode_rows) const = 0;
  virtual dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world, bool fabric,
                                int slots, bool mtp, int decode_rows) const = 0;
  virtual size_t snapshot_bytes(int world, bool mtp) const = 0;
  // One cache block's bytes across the pool's planes (the NVMe cold tier's
  // record, issue #26) at this shape; 0 for a family without a paged cache.
  virtual size_t cache_block_bytes(int world, bool mtp) const = 0;
  virtual void build_model(dgpp::BoundaryReducer* reducer, int rank, int world, bool fabric,
                           int forward_rows, int64_t pool_tokens, int slots, bool mtp, int decode_rows) = 0;
  virtual void destroy_model() = 0;
  virtual size_t model_snapshot_bytes() const = 0;
  virtual std::unique_ptr<ServeGraphEngine> make_graph_engine(
      dgpp::net::CollectiveBus* bus, int rank, int world, uint16_t* pick_scratch,
      int batch_min_live, uint16_t* prefix_scratch, uint16_t* gather_scratch, int candidates,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots, int mtp_depth,
      bool compact_batches, int lookup_tail = 0) = 0;
  virtual std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots) = 0;
  // The block drafter's checkpoint directory (DFlash2; empty = none) and
  // whether its matrices are converted to FP8 at load (engine.dflash_weights).
  // Called after construction, before plan/build. Families without a
  // drafter refuse it.
  virtual void set_draft_model(const std::string& dir, bool weights_fp8) {
    (void)weights_fp8;
    if (!dir.empty())
      throw std::invalid_argument(std::string(name()) + ": no block drafter (dflash_model) support");
  }
  // Whether this family records the block drafter's draft inside the decode
  // graph step (the session_graph_capture_block_draft pair the graph engine
  // duck-types). A family that takes a drafter but not the capture would
  // replay a step that records no draft at all: the verify stays exact and the
  // acceptance collapses with no diagnostic, so the combination is refused at
  // startup instead. Opt-in: the capture is what earns the flag.
  virtual bool block_draft_graph_ok() const { return false; }
  virtual void configure_mtp_depth(int depth) {
    if (depth > 5)
      throw std::invalid_argument("engine.mtp_depth: this family supports at most 5 drafts");
  }
};

// GLM-5.3-Flash: the DSA pool's block and pool-id geometry, the latent
// cache format, the resident vocab-sharded fabric model / the streaming
// world-1 one.
struct GlmFamily final : ServeFamily {
  dgpp::GlmTextConfig cfg;
  std::string ckpt;
  int world = 1;
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  std::unique_ptr<dgpp::GlmDiagnosticModel> model;
  GlmFamily(const std::string& checkpoint, int world_, dgpp::LatentFormat fmt)
      : cfg(dgpp::GlmTextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint), world(world_), kv_format(fmt) {}
  dgpp::DsaConfig dsa() const {
    dgpp::DsaConfig d = cfg.dsa_config();
    d.tp_size = world;
    d.latent_format = kv_format;
    return d;
  }
  const char* name() const override { return "glm5"; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t block_tokens() const override { return dsa().block_tokens; }
  int prefill_chunk_tokens() const override { return dgpp::GlmDiagnosticModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t pool_tokens) const override {
    const dgpp::DsaConfig d = dsa();
    const int64_t pools = (pool_tokens / d.block_tokens) * dgpp::DsaGeometry::from_config(d).pools_per_block;
    if (pools >= (int64_t(1) << 21)) return "exceeds the DSA pool-id space (2^21 pools)";
    return "";
  }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::GlmDiagnosticModel::decode_rows_cap(); }
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::GlmDiagnosticModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::GlmResidency::Resident : dgpp::GlmResidency::Streaming,
        fabric ? dgpp::GlmHeadSharding::VocabSharded : dgpp::GlmHeadSharding::Full, slots,
        fabric && mtp, kv_format, /*serving_logits=*/true, decode_rows);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::GlmDiagnosticModel::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::GlmDiagnosticModel::kv_block_bytes_static(cfg, world_, mtp, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    model = std::make_unique<dgpp::GlmDiagnosticModel>(
        cfg, ckpt, forward_rows, pool_tokens, reducer, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::GlmResidency::Resident : dgpp::GlmResidency::Streaming,
        fabric ? dgpp::GlmHeadSharding::VocabSharded : dgpp::GlmHeadSharding::Full, slots,
        fabric && mtp, kv_format, /*serving_logits=*/true, decode_rows);
    // Neither the eager nor graph serving path consumes diagnostic routes.
    model->set_decode_route_traces(false);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::GlmDiagnosticModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::GlmDiagnosticModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// The Qwen4 text stack (Qwen3.8-Flash-Next and Qwen4-35B-A3B): the paged
// K/V + compressed-key pool (64-token blocks, pool ids in 21 bits), bf16
// caches, the resident fabric model / the streaming world-1 one (172 GiB
// does not fit one rank resident on the larger checkpoint).
struct QwenFamily final : ServeFamily {
  dgpp::QwenTextConfig cfg;
  std::string ckpt;
  std::string dflash;  // the DFlash2 drafter's checkpoint dir (empty: off)
  std::unique_ptr<dgpp::QwenModel> model;
  bool fp8_head_mma;
  dgpp::LatentFormat kv_format;
  const char* name_;  // "qwen4_exp" or "qwen4_moe": the architecture it was built from
  QwenFamily(const std::string& checkpoint, const std::optional<dgpp::RopeScaling>& rope_scaling,
             bool head_mma, dgpp::LatentFormat kv_fmt, const char* family_name)
      : cfg(dgpp::QwenTextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint),
        fp8_head_mma(head_mma),
        kv_format(kv_fmt),
        name_(family_name) {
    // The Qwen KV-cache format (engine.kv_dtype): bf16 or fp8 (e4m3 rows with
    // one scale per (slot, kv-head), with BF16 or native FP8 attention).
    // fp4 is rejected here (not implemented). See docs/qwen_fp8_kv_plan.md.
    if (kv_format != dgpp::LatentFormat::kBf16 && kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument(std::string("engine.kv_dtype ") +
                                  dgpp::latent_format_name(kv_format) +
                                  " is not supported for Qwen (bf16 or fp8)");
    // The fused BF16 MTP expert format is a process-wide flag (set from the
    // engine config or CLI before the family is built); it must be on the
    // config before the binding table and the loader see it.
    cfg.mtp_experts_bf16_fused = dgpp::QwenLayerStream::mtp_experts_bf16_fused();
    // The QAD export ships its draft experts as weight-only NVFP4: the
    // RadixArk release's fused-BF16 reading of them is a different checkpoint.
    if (cfg.mtp_experts_nvfp4 && cfg.mtp_experts_bf16_fused)
      throw std::runtime_error(
          "engine.mtp_expert_format bf16_fused is the RadixArk release's layout; this checkpoint ships NVFP4 "
          "draft experts (leave the key at its default fp8)");
    if (cfg.dense_mxfp8_shipped)
      DGPP_LOG_INFO("qwen: the checkpoint ships its dense stack as MXFP8 (served as shipped; engine.dense_weights "
                    "applies to the BF16 remainder), its n-gram table {}, its draft experts {}",
                    cfg.ngram_table_nvfp4 ? "as NVFP4" : "as e4m3", cfg.mtp_experts_nvfp4 ? "as weight-only NVFP4" : "as block FP8");
    // The AutoRound hybrid ships its dense stack as block FP8: the fp8 dense
    // mode is the only one that reads it, so it is selected here whatever
    // the recipe says (docs/qwen38_autoround_int4_plan.md D4).
    if (cfg.dense_fp8_shipped && !dgpp::QwenLayerStream::dense_weights_fp8()) {
      dgpp::QwenLayerStream::set_dense_weights_fp8(true);
      DGPP_LOG_INFO("qwen: the checkpoint ships its dense stack as block FP8 — engine.dense_weights = fp8 selected");
    }
    // The engine's opt-in YaRN ramp (engine.rope_scaling): it rides the
    // parsed config, so the layer's table, the session's max_context()
    // and the memory plan's context line all take it from one place.
    if (rope_scaling.has_value()) {
      rope_scaling->validate("engine.rope_scaling");
      cfg.rope_scaling = *rope_scaling;
      if (rope_scaling->original_max_position_embeddings != cfg.max_position_embeddings)
        DGPP_LOG_WARN(
            "engine.rope_scaling: original_max_position_embeddings {} differs from the "
            "checkpoint's max_position_embeddings {} — the ramp band is computed from the "
            "knob's value",
            rope_scaling->original_max_position_embeddings, cfg.max_position_embeddings);
      DGPP_LOG_INFO(
          "{}: YaRN rope on — factor {}, original {} positions, correction band from {} "
          "(mrope cache x{}), beta_fast {} beta_slow {}, attention factor {:.10g} (mscale {:.10g}); "
          "context cap {}",
          name_, rope_scaling->factor, rope_scaling->original_max_position_embeddings,
          rope_scaling->correction_max_position(), rope_scaling->mrope_cache_factor,
          rope_scaling->beta_fast, rope_scaling->beta_slow, rope_scaling->attn_factor,
          static_cast<double>(rope_scaling->mscale()), cfg.context_limit());
    }
  }
  const char* name() const override { return name_; }
  bool has_ngram_table() const override { return !cfg.ple_layer_ids.empty(); }
  // Qwen4-35B-A3B's template takes low, high and xhigh, and off for no
  // reasoning (its model card's levels). Qwen3.8-Flash-Next's low, medium
  // and xhigh stay on the frontend's map.
  ReasoningEfforts reasoning_efforts() const override {
    if (std::string_view(name_) == "qwen4_moe") return {{"low", "high", "xhigh"}, "off"};
    return {};
  }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t block_tokens() const override { return dgpp::QwenModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::QwenModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t pool_tokens) const override {
    if (pool_tokens / cfg.indexer_compress_ratio >= (int64_t(1) << 21))
      return "exceeds the QSA pool-id space (2^21 pools)";
    return "";
  }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  // The YaRN-scaled ceiling (or the checkpoint's when the knob is off).
  int64_t position_limit() const override { return cfg.context_limit(); }
  // The small-row kernels keep their dispatch; wider batches use the
  // general shared-expert tail and runtime-sized session scratch.
  int decode_rows_cap() const override { return dgpp::QwenModel::decode_rows_cap(); }
  // The PLE layer's key partial is hc x hidden wide (plan D4) — the widest
  // fold the decode graph records.
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hyper_width()) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::QwenModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric || !dflash.empty() ? dgpp::QwenResidency::Resident : dgpp::QwenResidency::Streaming,
        slots, fabric && mtp, decode_rows, /*serving_logits=*/true, kv_format, dflash);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::QwenModel::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::QwenModel::kv_block_bytes_static(cfg, 0, world_, mtp, kv_format, dflash);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    // The resident image cache: the same directory the process configured
    // at startup (prepare_serving_process).
    dgpp::QwenLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::QwenModel>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric || !dflash.empty() ? dgpp::QwenResidency::Resident : dgpp::QwenResidency::Streaming,
        reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, fabric && mtp, decode_rows, fp8_head_mma,
        /*serving_logits=*/true, kv_format, dflash);
  }
  // The drafter (2026-10-20 port of the Qwen35 DFlash2 walk): its recorded
  // block draft (session_graph_capture_block_draft/_batch, mirrors and the
  // capture-aware folds) re-hosted in commit 40da8852..0fae644e, so the
  // decode graph records it (block_draft_graph_ok).
  void set_draft_model(const std::string& dir, bool) override { dflash = dir; }
  bool block_draft_graph_ok() const override { return true; }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::QwenModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::QwenModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// GLM-4.7 (Glm4MoeForCausalLM, NVFP4): the paged K/V pool (64-token
// blocks, bf16), no recurrent state (snapshots at any position), the
// resident fabric model / the streaming world-1 one.
struct Glm4Family final : ServeFamily {
  dgpp::Glm4TextConfig cfg;
  std::string ckpt;
  std::unique_ptr<dgpp::Glm4Model> model;
  explicit Glm4Family(const std::string& checkpoint)
      : cfg(dgpp::Glm4TextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint) {}
  const char* name() const override { return "glm4_moe"; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t block_tokens() const override { return dgpp::Glm4Model::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::Glm4Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return "bf16"; }
  // The row walk, the attention's split scratch, the MoE slot path and the
  // draft window all take the runtime ceiling (the batched depth >= 2
  // chain, 2026-09-10).
  int decode_rows_cap() const override { return dgpp::Glm4Model::decode_rows_cap(); }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::Glm4Model::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::Glm4Residency::Resident : dgpp::Glm4Residency::Streaming, slots,
        fabric && mtp, decode_rows, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::Glm4Model::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::Glm4Model::kv_block_bytes_static(cfg, 0, world_, mtp);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    dgpp::Glm4LayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::Glm4Model>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::Glm4Residency::Resident : dgpp::Glm4Residency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, fabric && mtp, decode_rows,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::Glm4Model>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::Glm4Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// The full GLM-5.3 (GlmMoeDsaForCausalLM, int4/int8 pack-quantized;
// docs/glm53_plan.md G6): the DSA pool (128-token blocks: the latent rows
// with their rope keys on every layer in the --kv-dtype format, the fp8
// index caches on the 21 indexed layers), no recurrent state (snapshots at
// any position), the resident fabric model / the streaming world-1 one.
struct GlmDsaFamily final : ServeFamily {
  dgpp::GlmDsaTextConfig cfg;
  std::string ckpt;
  int world = 1;
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  std::unique_ptr<dgpp::GlmDsaModel> model;
  void set_draft_model(const std::string& dir, bool fp8) override {
    if (!cfg.loop || world != 4) throw std::invalid_argument("GLM DFlash2 requires GLM-5.4 TP4");
    const auto draft = dgpp::DFlash2Config::from_json_file(dir + "/config.json");
    if (draft.head_dim != 64) throw std::invalid_argument("expected GLM-5.4 DFlash2");
    draft.validate_against({cfg.hidden_size, cfg.vocab_size, cfg.visits(), cfg.max_position_embeddings});
    cfg.dflash_dir = dir;
    cfg.dflash_fp8 = fp8;
  }
  bool block_draft_graph_ok() const override { return cfg.loop; }
  GlmDsaFamily(const std::string& checkpoint, int world_, dgpp::LatentFormat fmt)
      : cfg(dgpp::GlmDsaTextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint), world(world_), kv_format(fmt) {}
  const char* name() const override { return "glm_moe_dsa"; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t block_tokens() const override { return dgpp::GlmDsaModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::GlmDsaModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t pool_tokens) const override {
    // Per-token selection: a pool id is a token slot, 21 bits in the select keys.
    if (pool_tokens >= (int64_t(1) << 21)) return "exceeds the DSA pool-id space (2^21 tokens)";
    return "";
  }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  // The loop drafter stacks eight full blocks. Keep the original cap elsewhere.
  int decode_rows_cap() const override { return cfg.loop ? dgpp::GlmDsaModel::decode_rows_cap() : 32; }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::GlmDsaModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::GlmDsaResidency::Resident : dgpp::GlmDsaResidency::Streaming, slots,
        fabric && mtp, decode_rows, kv_format, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::GlmDsaModel::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::GlmDsaModel::kv_block_bytes_static(cfg, world_, mtp, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    dgpp::GlmDsaLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::GlmDsaModel>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::GlmDsaResidency::Resident : dgpp::GlmDsaResidency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, fabric && mtp, decode_rows, kv_format,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::GlmDsaModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::GlmDsaModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// DeepSeek-V4.1-Flash (DeepseekV41ForCausalLM, MXFP4 experts + fp8 dense
// as shipped; docs/deepseek_v41_flash_plan.md G7): the CSA2 pool (128-token
// blocks: the fp4-block compressed KV and the fp4 index keys of the four
// kv sources, the fp8-block window rings on every layer, the compressor
// tails) plus the Engram context — the prefix snapshot holds the rings,
// the tails and the context (aligned at 128); the Engram tables stay
// mmap'ed from the checkpoint or the local n-gram cache (the sidecar
// `dgpp_engram_tables.json` stays with the checkpoint, generated with
// tools/dsv41_engram_tables.py); the DSpark draft is the mtp
// block (depth = the verified block length, default 5).
struct Dsv41Family final : ServeFamily {
  dgpp::Dsv41TextConfig cfg;
  std::string ckpt;
  std::vector<int64_t> eos;
  std::unique_ptr<dgpp::Dsv41Model> model;
  Dsv41Family(const std::string& checkpoint, std::string_view model_id, int index_topk, int candidate_topk_blocks, int candidate_block_size)
      : cfg(dgpp::Dsv41TextConfig::from_json_file((fs::path(checkpoint) / "config.json").string(), model_id)),
        ckpt(checkpoint), eos{cfg.eos_token_id} {
    // The deployment's index budget (engine.index_topk / candidate_topk_blocks /
    // candidate_block_size, 2026-10-18) replaces the checkpoint's before the
    // memory plan, the layer shapes and the model read the config. Every
    // rank applies the same values (the config digest and the settings
    // record carry them): the selected entries must agree across the world.
    const int shipped_topk = cfg.index_topk, shipped_blocks = cfg.candidate_topk_blocks,
              shipped_block = cfg.candidate_block_size;
    cfg.apply_index_budget(index_topk, candidate_topk_blocks, candidate_block_size);
    if (cfg.index_topk != shipped_topk || cfg.candidate_topk_blocks != shipped_blocks ||
        cfg.candidate_block_size != shipped_block)
      DGPP_LOG_INFO("dsv41: index budget {} entries per query from a candidate pool of {} blocks x {} (the "
                    "checkpoint's {} from {} x {}; engine.index_topk / candidate_topk_blocks / candidate_block_size)",
                    cfg.index_topk, cfg.candidate_topk_blocks, cfg.candidate_block_size, shipped_topk,
                    shipped_blocks, shipped_block);
  }
  const char* name() const override { return "deepseek_v41"; }
  bool has_ngram_table() const override { return !cfg.engram_layer_ids.empty(); }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return eos; }
  int64_t block_tokens() const override { return dgpp::Dsv41Model::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::Dsv41Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t pool_tokens) const override {
    // The ratio-1 kv source's entries are token slots, 21 bits in the select keys.
    if (pool_tokens >= (int64_t(1) << 21)) return "exceeds the CSA2 entry-id space (2^21 entries)";
    return "";
  }
  const char* kv_format_name() const override { return "fp4_block main + fp8_block window"; }
  int decode_rows_cap() const override { return dgpp::Dsv41Model::decode_rows_cap(); }
  int default_mtp_depth() const override { return cfg.dspark_block_size; }
  void configure_mtp_depth(int depth) override {
    // DSpark uses a noise token for each additional position. A wider
    // block changes the proposal only. Verification still uses the
    // target logits for every position, including the last one.
    if (depth <= cfg.dspark_block_size) return;
    if (cfg.dspark_block_size != 5 || depth >= dgpp::kSpecRows)
      throw std::invalid_argument("engine.mtp_depth: unsupported DeepSeek V4.1 draft width");
    cfg.dspark_block_size = depth;
  }
  int draft_block_rows() const override { return cfg.dspark_block_size; }
  // Measured 2026-10-19 (four nodes, temperature 1, C1, 256 tokens x 3 per
  // class): the block's argmax under the token rule 2.87 / 1.77 / 4.25
  // tokens per pass (code / prose / JSON) against a draw from it 3.19 /
  // 2.11 / 4.18 — but a sampled-draft slot verifies the whole block every
  // pass (the depth schedule is for greedy slots), so the draw's passes
  // cost 53 ms against 46 / 40 / 51: 60.1 / 39.2 / 78.4 tok/s against
  // 62.2 / 45.4 / 84.1, and 69.5 / 49.9 / 84.8 with mtp_verify block.
  bool greedy_draft_default() const override { return true; }
  // The widest fold the decode graph records: the Engram kv partial
  // [rows, (hc + 1) x hidden] on layers 1 and 14.
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hc_mult + 1) *
           static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::Dsv41Model::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::Dsv41Residency::Resident : dgpp::Dsv41Residency::Streaming, slots,
        fabric && mtp, decode_rows, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::Dsv41Model::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int, bool) const override {
    return dgpp::Dsv41Model::kv_block_bytes_static(cfg);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    dgpp::Dsv41LayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    if (cfg.weights_exl3 && dgpp::Dsv41LayerStream::engram_source_dir().empty())
      throw std::invalid_argument(
          std::string("EXL3 requires the matching base release's Engram shards. Set engine.engram_source to "
                      "deepseek-ai/DeepSeek-V4.1-Flash-") + (cfg.rank_blocked_exl3() ? "1214" : "1017"));
    if (cfg.weights_exl3 && dgpp::Dsv41Model::default_prefill_act_native())
      throw std::invalid_argument(
          "engine.prefill_activations native is the DeepSeek release's recipe (fp8 activations in front of its fp8 and "
          "fp4 multiplies); an EXL3 pack's multiplies rotate the activation row and define no such quantization: "
          "leave the key at bf16 for this pack");
    model = std::make_unique<dgpp::Dsv41Model>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::Dsv41Residency::Resident : dgpp::Dsv41Residency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, fabric && mtp, decode_rows,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::Dsv41Model>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::Dsv41Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// DeepSeek-V4-Flash (DeepseekV4ForCausalLM, the 0731 release: MXFP4 experts
// + fp8 dense as shipped): the paged pool (128-token blocks: every
// compressing layer's own bf16 KV, the ratio-4 layers' index keys) with the
// window and compressor rings per slot — all positional, so the prefix
// snapshot is the rings as they stand (aligned at 128); the DSpark draft is
// the mtp block (depth = the verified block length, default 5).
struct Dsv4Family final : ServeFamily {
  dgpp::Dsv4Config cfg;
  std::string ckpt;
  std::vector<int64_t> eos;
  std::unique_ptr<dgpp::Dsv4Model> model;
  explicit Dsv4Family(const std::string& checkpoint)
      : cfg(dgpp::Dsv4Config::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint), eos{cfg.eos_token_id} {}
  const char* name() const override { return "deepseek_v4"; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return eos; }
  int64_t block_tokens() const override { return dgpp::Dsv4Model::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::Dsv4Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t pool_tokens) const override {
    // A ratio-4 cache holds a quarter of the tokens as entries, 21 bits in the select keys.
    if (pool_tokens >= (int64_t(1) << 23)) return "exceeds the ratio-4 entry-id space (2^21 entries)";
    return "";
  }
  const char* kv_format_name() const override { return "bf16 rows (act_quant 448 + rotated 64)"; }
  int decode_rows_cap() const override { return dgpp::Dsv4Model::decode_rows_cap(); }
  int default_mtp_depth() const override { return cfg.dspark_block_size; }
  int draft_block_rows() const override { return cfg.dspark_block_size; }
  // Measured 2026-10-01 (four nodes, temperature 1, 16 fixed 2K-token prompts,
  // depth 3): the block's argmax 2.45 tokens per pass, a draw from it 2.17.
  bool greedy_draft_default() const override { return true; }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::Dsv4Model::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::Dsv4Residency::Resident : dgpp::Dsv4Residency::Streaming, slots,
        fabric && mtp, decode_rows, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::Dsv4Model::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int, bool) const override { return dgpp::Dsv4Model::kv_block_bytes_static(cfg); }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    dgpp::Dsv4LayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::Dsv4Model>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::Dsv4Residency::Resident : dgpp::Dsv4Residency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, fabric && mtp, decode_rows,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::Dsv4Model>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::Dsv4Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// MiMo-V2.6-Flash (MiMoV2ForCausalLM, fp8 dense + MXFP4 experts as
// shipped; docs/mimo_v26_flash_plan.md): the paged K/V pool (64-token
// blocks, bf16 K 192 / V 128 wide, every layer's rows — the sliding-window
// layers read theirs through the window), no recurrent state (snapshots at
// any position), the first draft layer as the mtp block, the resident
// fabric model / the streaming world-1 one. The vision and audio encoders
// in the checkpoint are not served (text prompts only).
struct MimoFamily final : ServeFamily {
  dgpp::MimoTextConfig cfg;
  std::string ckpt;
  // The K/V pool's format (engine.kv_dtype): bf16, or the fp8 row form per
  // head (models/kv_pool.hpp) — the fp4 latent forms are the GLM DSA
  // caches' alone and are refused here by name.
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  std::unique_ptr<dgpp::MimoModel> model;
  MimoFamily(const std::string& checkpoint, dgpp::LatentFormat fmt)
      : cfg(dgpp::MimoTextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint), kv_format(fmt) {
    if (kv_format != dgpp::LatentFormat::kBf16 && kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument(std::string("engine.kv_dtype ") + dgpp::latent_format_name(kv_format) +
                                  " is not implemented for the MiMo-V2 K/V cache (bf16 or fp8)");
  }
  const char* name() const override { return "mimo_v2"; }
  // The template's generation prompt ends in "assistant\n" (its
  // enable_thinking=false form in "<think></think>"): the model opens <think>.
  bool model_opens_thinking() const override { return true; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t block_tokens() const override { return dgpp::MimoModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::MimoModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::MimoModel::decode_rows_cap(); }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::MimoModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::MimoResidency::Resident : dgpp::MimoResidency::Streaming, slots,
        fabric && mtp, decode_rows, kv_format, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::MimoModel::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::MimoModel::kv_block_bytes_static(cfg, 0, world_, mtp, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    dgpp::MimoLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::MimoModel>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::MimoResidency::Resident : dgpp::MimoResidency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, fabric && mtp, decode_rows, kv_format,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::MimoModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::MimoModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

struct LingFamily final : ServeFamily {
  using Model = dgpp::ling::Model;
  dgpp::ling::Config cfg;
  std::unique_ptr<Model> model;
  std::string ckpt;
  std::vector<int64_t> eos;

  LingFamily(const std::string& checkpoint, int world)
      : cfg(dgpp::ling::Config::read(checkpoint, world)), ckpt(checkpoint), eos{cfg.eos} {
    if (cfg.vision) eos.push_back(156892);
  }
  const char* name() const override { return "bailing_moe_v3_vl"; }
  int64_t vocab_size() const override { return cfg.vocab; }
  const std::vector<int64_t>& eos_token_ids() const override { return eos; }
  int64_t block_tokens() const override { return dgpp::ling::kv_block; }
  void set_draft_model(const std::string& dir, bool weights_fp8) override {
    if (weights_fp8) throw std::invalid_argument("Ling DSpark requires dflash_weights=checkpoint");
    cfg.dspark_dir = dir;
  }
  bool block_draft_graph_ok() const override { return true; }
  bool greedy_draft_default() const override { return true; }
  int prefill_chunk_tokens() const override { return Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t tokens) const override {
    return tokens / dgpp::ling::pool_size >= (int64_t{1} << 21) ? "Ling: too many compressed index keys" : "";
  }
  const char* kv_format_name() const override { return "bf16"; }
  int64_t position_limit() const override { return cfg.context; }
  // Preserve the complete [anchor, five proposals] feed for all eight
  // slots. Scheduled verification can consume a shorter prefix per slot.
  int decode_rows_cap() const override { return cfg.dspark_dir.empty() ? 32 : 48; }
  size_t lat_slot_bytes(int rows) const override { return size_t(rows) * cfg.hidden * 2; }
  dgpp::MemoryPlan plan(int rows, int64_t context, int, int, bool, int slots, bool, int decode) const override {
    auto plan = Model::plan_memory(cfg, rows, context, slots, decode);
    if (cfg.vision) dgpp::ling::Vision::plan(plan, ckpt, cfg.hidden);
    return plan;
  }
  size_t snapshot_bytes(int, bool) const override { return Model::state_bytes(cfg); }
  size_t cache_block_bytes(int, bool) const override { return Model::block_bytes(cfg); }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int, bool, int rows, int64_t pool,
                   int slots, bool, int decode) override {
    model = std::make_unique<Model>(ckpt, cfg, rank, reducer, rows, pool, slots, decode);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(
      dgpp::net::CollectiveBus* bus, int rank, int world, uint16_t* pick_scratch,
      int batch_min_live, uint16_t* prefix_scratch, uint16_t* gather_scratch, int candidates,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots, int mtp_depth,
      bool compact_batches, int lookup_tail) override {
    return std::make_unique<ServeGraphEngineOf<Model>>(
        model.get(), bus, rank, world, pick_scratch, vocab_size(), 60000, batch_min_live,
        prefix_scratch, gather_scratch, candidates, grammar, prefix_slots, mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

struct NemoChonkFamily final : ServeFamily {
  using Model = dgpp::nemo::Model;
  dgpp::nemo::Config cfg;
  std::unique_ptr<Model> model;
  std::string ckpt;
  std::vector<int64_t> eos{2};

  NemoChonkFamily(const std::string& checkpoint, int world)
      : cfg(dgpp::nemo::validate(checkpoint, world)), ckpt(checkpoint) {}
  const char* name() const override { return cfg.nano ? "nemochonk_nano" : "nemochonk_flash"; }
  int default_mtp_depth() const override { return 3; }
  bool wide_chain = false;
  bool prefill_checkpoint = false;
  dgpp::nemo::PrefillOptions prefill;
  void configure_mtp_depth(int depth) override {
    if (depth > 5 && !wide_chain)
      throw std::invalid_argument("NemoChonk: more than five drafts require four-rank Flash "
                                  "with adaptive per-request MTP scheduling");
  }
  int64_t vocab_size() const override { return dgpp::nemo::vocab; }
  const std::vector<int64_t>& eos_token_ids() const override { return eos; }
  int64_t block_tokens() const override { return dgpp::nemo::block; }
  int prefill_chunk_tokens() const override { return Model::prefill_chunk_tokens(); }
  void set_prefill_chunk_tokens(int tokens) override {
    if (tokens > 4096 && (cfg.nano || cfg.ranks != 4))
      throw std::invalid_argument("NemoChonk: chunks above 4096 require four-rank Flash");
    Model::set_prefill_chunk_tokens(tokens);
  }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return "fp8"; }
  int64_t position_limit() const override { return dgpp::nemo::context; }
  // Warm capture on GB10 averages about 16 MiB per walk and under
  // 2 MiB for a mixed step's pick and draft tail.
  size_t graph_variant_bytes(bool) const override { return size_t{18} << 20; }
  size_t graph_mixed_variant_bytes(bool) const override { return size_t{2} << 20; }
  bool model_opens_thinking() const override { return true; }
  int decode_rows_cap() const override { return wide_chain ? 64 : 32; }
  size_t lat_slot_bytes(int rows) const override { return size_t(rows) * (cfg.hidden + cfg.latent) * 2; }
  dgpp::MemoryPlan plan(int rows, int64_t context, int, int, bool, int slots, bool mtp, int decode) const override {
    return Model::plan_memory(rows, context, slots, decode, mtp, cfg, prefill);
  }
  size_t snapshot_bytes(int, bool mtp) const override {
    return cfg.state_bytes() + (mtp ? cfg.hidden * 2 : 0);
  }
  size_t cache_block_bytes(int, bool mtp) const override { return Model::block_bytes(mtp, cfg); }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int, bool, int rows, int64_t pool,
                   int slots, bool mtp, int decode) override {
    model = std::make_unique<Model>(ckpt, rank, reducer, rows, pool, slots, decode, mtp, cfg, prefill);
    model->enable_prefill_checkpoint(prefill_checkpoint);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(
      dgpp::net::CollectiveBus* bus, int rank, int world, uint16_t* pick_scratch,
      int batch_min_live, uint16_t* prefix_scratch, uint16_t* gather_scratch, int candidates,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots, int mtp_depth,
      bool compact_batches, int lookup_tail) override {
    return std::make_unique<ServeGraphEngineOf<Model>>(
        model.get(), bus, rank, world, pick_scratch, vocab_size(), 60000, batch_min_live,
        prefix_scratch, gather_scratch, candidates, grammar, prefix_slots, mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

struct DoryFamily final : ServeFamily {
  dgpp::DoryConfig cfg;
  std::string ckpt;
  std::unique_ptr<dgpp::DoryModel> model;
  DoryFamily(const std::string& checkpoint, int world)
      : cfg(dgpp::DoryConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint) {
    dgpp::dory_validate_world(world);  // throws for any world but 1, naming the key
  }
  const char* name() const override { return "dory"; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t block_tokens() const override { return dgpp::DoryModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::DoryModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return "bf16"; }  // the pool has no other form
  int decode_rows_cap() const override { return dgpp::DoryModel::decode_rows_cap(); }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int, int, bool, int slots, bool,
                        int decode_rows) const override {
    return dgpp::DoryModel::plan_memory(cfg, forward_rows, context, dgpp::DoryResidency::Resident,
                                        slots, decode_rows, /*serving_logits=*/true,
                                        dgpp::DoryModel::kv_policy());
  }
  size_t snapshot_bytes(int, bool) const override {
    return dgpp::DoryModel::session_snapshot_bytes(cfg, false);
  }
  size_t cache_block_bytes(int, bool) const override {
    return dgpp::DoryModel::kv_block_bytes_static(cfg, dgpp::DoryModel::kv_policy());
  }
  void build_model(dgpp::BoundaryReducer*, int, int, bool, int forward_rows, int64_t pool_tokens,
                   int slots, bool, int decode_rows) override {
    // The resident image cache: the same directory the process configured
    // at startup (prepare_serving_process), so paths.resident_cache
    // applies (docs/adding_a_model.md §2).
    dgpp::DoryLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::DoryModel>(cfg, ckpt, forward_rows, pool_tokens,
                                              dgpp::DoryResidency::Resident, slots, decode_rows,
                                              /*serving_logits=*/true, dgpp::DoryModel::kv_policy());
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::DoryModel>>(
        model.get(), bus, rank, 1, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::DoryModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};
struct GlimmerFamily final : ServeFamily {
  dgpp::GlimmerConfig cfg;
  std::string ckpt;
  std::unique_ptr<dgpp::GlimmerModel> model;
  GlimmerFamily(const std::string& path, dgpp::LatentFormat fmt, bool native)
      : cfg(dgpp::GlimmerConfig::load(path)), ckpt(path) {
    if (fmt != dgpp::LatentFormat::kBf16) throw std::invalid_argument("Muse Glimmer requires engine.kv_dtype bf16");
    cfg.native = native && !cfg.w4a16;
  }
  const char* name() const override { return "muse_glimmer"; }
  ReasoningEfforts reasoning_efforts() const override { return {{"low", "medium", "high", "xhigh"}, {}}; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t position_limit() const override { return cfg.max_position_embeddings; }
  int64_t block_tokens() const override { return dgpp::GlimmerModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::GlimmerModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return "bf16"; }
  int decode_rows_cap() const override { return dgpp::GlimmerModel::decode_rows_cap(); }
  size_t lat_slot_bytes(int rows) const override { return static_cast<size_t>(rows) * cfg.hidden_size * 2; }
  void set_draft_model(const std::string& dir, bool fp8) override {
    if (fp8) throw std::invalid_argument("Muse Glimmer uses engine.dflash_weights checkpoint (NVFP4)");
    cfg.set_draft(dir);
  }
  bool block_draft_graph_ok() const override { return true; }
  static void check(bool mtp) {
    if (mtp) throw std::invalid_argument("Muse Glimmer uses engine.dflash_model with engine.mtp false");
  }
  dgpp::MemoryPlan plan(int rows, int64_t context, int rank, int world, bool, int slots,
                        bool mtp, int decode) const override {
    check(mtp);
    return dgpp::GlimmerModel::plan_memory(cfg, rows, context, rank, world, slots, decode, true);
  }
  size_t snapshot_bytes(int, bool mtp) const override {
    check(mtp);
    return dgpp::GlimmerModel::snapshot_stamp;
  }
  size_t cache_block_bytes(int world, bool mtp) const override {
    check(mtp);
    return dgpp::GlimmerModel::kv_block_bytes_static(cfg, world);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world, bool, int rows,
                   int64_t capacity, int slots, bool mtp, int decode) override {
    check(mtp);
    dgpp::GlimmerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::GlimmerModel>(cfg, ckpt, rows, capacity, reducer, rank, world, slots, decode, true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::GlimmerModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::GlimmerModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

struct Hy41Family final : ServeFamily {
  dgpp::Hy41TextConfig cfg;
  std::string ckpt;
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  std::unique_ptr<dgpp::Hy41Model> model;
  Hy41Family(const std::string& checkpoint, dgpp::LatentFormat fmt)
      : cfg(dgpp::Hy41TextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint),
        kv_format(fmt) {
    if (kv_format != dgpp::LatentFormat::kBf16 && kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument("Hy4.1-flash requires engine.kv_dtype=bf16 or fp8");
  }
  const char* name() const override { return "hy_v4_flash"; }
  bool has_ngram_table() const override { return true; }
  ReasoningEfforts reasoning_efforts() const override { return {{"high"}, "no_think"}; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t position_limit() const override { return cfg.max_position_embeddings; }
  int64_t block_tokens() const override { return dgpp::Hy41Model::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::Hy41Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::Hy41Model::decode_rows_cap(); }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) *
           static_cast<size_t>(std::max(cfg.hidden_size, dgpp::hy41::kEngramWidth)) * 2;
  }
  // DFly is bundled with the target and uses the graph block verifier.
  // The token rule uses P(draft) for its deterministic argmax proposals.
  void configure_mtp_depth(int depth) override { cfg.enable_dfly(depth); }
  int draft_block_rows() const override { return cfg.dfly_depth; }
  bool greedy_draft_default() const override { return true; }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric,
                        int slots, bool mtp, int decode_rows) const override {
    return dgpp::Hy41Model::plan_memory(cfg, forward_rows, context, fabric ? rank : 0,
                                        fabric ? world_ : 1, dgpp::Hy41Residency::Resident, slots,
                                        mtp, decode_rows, kv_format, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::Hy41Model::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool) const override {
    return dgpp::Hy41Model::kv_block_bytes_static(cfg, 0, world_, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric,
                   int forward_rows, int64_t pool_tokens, int slots, bool mtp,
                   int decode_rows) override {
    dgpp::Hy41LayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::Hy41Model>(
        cfg, ckpt, forward_rows, pool_tokens, dgpp::Hy41Residency::Resident, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, mtp, decode_rows, kv_format,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override {
    return model ? model->session_snapshot_bytes() : 0;
  }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(
      dgpp::net::CollectiveBus* bus, int rank, int world_, uint16_t* pick_scratch,
      int batch_min_live, uint16_t* prefix_scratch, uint16_t* gather_scratch, int candidates,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots, int mtp_depth,
      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::Hy41Model>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::Hy41Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

struct FlintFamily final : ServeFamily {
  dgpp::FlintTextConfig cfg;
  std::string ckpt;
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  std::unique_ptr<dgpp::FlintModel> model;
  FlintFamily(const std::string& checkpoint, dgpp::LatentFormat fmt)
      : cfg(dgpp::FlintTextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint), kv_format(fmt) {
    if (kv_format != dgpp::LatentFormat::kBf16 && kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument(std::string("engine.kv_dtype ") + dgpp::latent_format_name(kv_format) +
                                  " is not implemented for the Flint K/V cache (bf16 or fp8)");
  }
  const char* name() const override { return "flint"; }
  // The template's generation prompt ends at "<|assistant|>\n" and reads
  // no thinking switch: the model opens its own <think>.
  bool model_opens_thinking() const override { return true; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  // The checkpoint's positional ceiling (262144): a larger pool seats more
  // requests, a single request never passes it.
  int64_t position_limit() const override { return cfg.max_position_embeddings; }
  int64_t block_tokens() const override { return dgpp::FlintModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::FlintModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::FlintModel::decode_rows_cap(); }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  static void refuse_mtp(bool mtp) {
    if (mtp)
      throw std::invalid_argument("engine.mtp: the Flint family has no draft head (set \"mtp\": false; the plain world)");
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    refuse_mtp(mtp);
    return dgpp::FlintModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::FlintResidency::Resident : dgpp::FlintResidency::Streaming, slots,
        /*mtp=*/false, decode_rows, kv_format, /*serving_logits=*/true);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    refuse_mtp(mtp);
    return dgpp::FlintModel::session_snapshot_bytes(cfg, world_, false);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    refuse_mtp(mtp);
    return dgpp::FlintModel::kv_block_bytes_static(cfg, 0, world_, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    refuse_mtp(mtp);
    dgpp::FlintLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::FlintModel>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::FlintResidency::Resident : dgpp::FlintResidency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, /*mtp=*/false, decode_rows, kv_format,
        /*serving_logits=*/true);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::FlintModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::FlintModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// Amazon Ergo in the EXL3 trellis packs (docs/ergo_plan.md): the fp32
// residual walk with paged K/V on the full layers and rings on the sliding
// ones. No draft block yet.
struct ErgoFamily final : ServeFamily {
  dgpp::ErgoConfig cfg;
  std::string ckpt;
  std::unique_ptr<dgpp::ErgoModel> model;
  dgpp::Exl3MoePolicy exl3_moe;
  dgpp::LatentFormat kv_format;  // the full layers' K/V rows: bf16 or the fp8 row form
  ErgoFamily(const std::string& checkpoint, dgpp::LatentFormat fmt)
      : cfg(dgpp::ErgoConfig::from_checkpoint_dir(checkpoint)), ckpt(checkpoint), kv_format(fmt) {
    if (kv_format != dgpp::LatentFormat::kBf16 && kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument(std::string("engine.kv_dtype ") + dgpp::latent_format_name(kv_format) +
                                  " is not implemented for the Ergo K/V cache (bf16 or fp8)");
  }
  const char* name() const override { return "ergo"; }
  // A sampled request drafts the DSpark block's argmax and takes the
  // scheduled verify depth. A drawn draft is accepted no more often and its
  // request verifies the whole block every pass: at temperature 0.8 on four
  // nodes, 29.3 tokens/s against 39.5 at one request and 34.9 against 53.2
  // at four, where plain decode gives 25.4 and 46.4.
  bool greedy_draft_default() const override { return true; }
  // A pass is about 2,000 kernel nodes with the draft's block. Measured as
  // the memory a warm-up took on a node with room to spare, less the
  // driver's page records: 56 variants of the one-depth schedule held 1,647
  // MiB (29.4 MiB each), and 104 of the per-request schedule 2,910 MiB,
  // which puts its 66 shared-rows variants at 27.2 MiB each. A plain pass's
  // graph held 10.5 MiB.
  size_t graph_variant_bytes(bool draft) const override { return draft ? size_t{59} << 19 : size_t{11} << 20; }
  size_t graph_shared_rows_variant_bytes(bool draft) const override {
    return draft ? size_t{55} << 19 : size_t{11} << 20;
  }
  // The tail of a verify that ran beside a prefill: the 24 of a four-slot
  // schedule took 46.7 to 47.9 MiB on the four ranks.
  size_t graph_mixed_variant_bytes(bool /*draft*/) const override { return size_t{1} << 21; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  int64_t position_limit() const override { return cfg.max_position_embeddings; }
  int64_t block_tokens() const override { return dgpp::ErgoModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::ErgoModel::prefill_chunk_tokens(); }
  void set_prefill_chunk_tokens(int tokens) override { dgpp::ErgoModel::set_prefill_chunk_tokens(tokens); }
  void set_decode_attention_runs(bool on) override {
    dgpp::ErgoAttentionLayer::set_decode_runs(on);
    dgpp::DFlash2Drafter::set_causal_runs(on);
  }
  void set_expert_parallel(bool on) override { dgpp::ErgoModel::set_expert_parallel(on); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::ErgoModel::decode_rows_cap(); }
  // The widest fold the decode graph records: every route's row of a MoE
  // layer in TP mode, or the sharded embedding's 3-bf16-term fold in EP mode
  // (where MoE folds only 2 rows: [y_routed | shared_partial]).
  size_t lat_slot_bytes(int decode_rows) const override {
    const size_t mult = dgpp::ErgoModel::expert_parallel()
                            ? size_t{3}
                            : static_cast<size_t>(cfg.num_experts_per_tok + 1);
    return static_cast<size_t>(decode_rows) * mult * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  // Amazon's DSpark draft is a checkpoint of its own: engine.dflash_model.
  // engine.dflash_weights fp8: its matrices as fp8, converted at load.
  std::string draft;
  bool draft_fp8 = false;
  void set_draft_model(const std::string& dir, bool weights_fp8) override {
    draft = dir;
    draft_fp8 = weights_fp8;
  }
  bool block_draft_graph_ok() const override { return true; }
  static void refuse_mtp(bool mtp) {
    if (mtp)
      throw std::invalid_argument("engine.mtp: the Ergo family has no MTP block (set \"mtp\": false; its draft is engine.dflash_model)");
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    refuse_mtp(mtp);
    return dgpp::ErgoModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::ErgoResidency::Resident : dgpp::ErgoResidency::Streaming, slots, /*mtp=*/false,
        decode_rows, /*serving_logits=*/true, draft, kv_format, draft_fp8);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    refuse_mtp(mtp);
    return dgpp::ErgoModel::session_snapshot_bytes(cfg, world_, false);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    refuse_mtp(mtp);
    return dgpp::ErgoModel::kv_block_bytes_static(cfg, 0, world_, draft, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    refuse_mtp(mtp);
    dgpp::ErgoLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::ErgoModel>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::ErgoResidency::Resident : dgpp::ErgoResidency::Streaming, reducer, fabric ? rank : 0,
        fabric ? world_ : 1, slots, /*mtp=*/false, decode_rows, /*serving_logits=*/true, draft, kv_format, draft_fp8);
    if (exl3_moe != dgpp::Exl3MoePolicy{}) model->set_exl3_policy(exl3_moe);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override {
    // Keep prefix slot counts identical even on the ranks with fewer heads.
    if (!model) return 0;
    return std::max(model->session_snapshot_bytes(), snapshot_bytes(model->tp_world(), false));
  }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::ErgoModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::ErgoModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// Inkling 2 (docs/inkling2_mini_plan.md): the looped model. A token passes
// every visit of the layer stack, each with its own K/V plane and
// convolution state. engine.activations picks the experts' input recipe.
struct Inkling2Family final : ServeFamily {
  dgpp::Inkling2Config cfg;
  std::string ckpt;
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  bool native_activations = false;
  std::unique_ptr<dgpp::Inkling2Model> model;
  Inkling2Family(const std::string& checkpoint, dgpp::LatentFormat fmt, bool native,
                 const dgpp::Inkling2LoopOptions& loop)
      : cfg(dgpp::Inkling2Config::from_checkpoint_dir(checkpoint)), ckpt(checkpoint), kv_format(fmt),
        native_activations(native) {
    if (kv_format != dgpp::LatentFormat::kBf16)
      throw std::invalid_argument(std::string("engine.kv_dtype ") + dgpp::latent_format_name(kv_format) +
                                  " is not implemented for the Inkling 2 K/V cache (bf16)");
    // The deployment's loop guidance: the memory plan, the cache geometry
    // and the model all follow the config from here.
    cfg.apply_loop_options(loop);
    if (cfg.loop_guidance)
      DGPP_LOG_INFO("inkling2: loop guidance on: {} reference visits a token beside the model's {}, default strength {}",
                    cfg.reference_visits(), cfg.num_visits(), cfg.loop_guidance_strength);
  }
  const char* name() const override { return "inkling2_loop"; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  // The checkpoint's positional ceiling (1048576): a larger pool seats more
  // requests, a single request never passes it.
  int64_t position_limit() const override { return cfg.max_position_embeddings; }
  int64_t block_tokens() const override { return dgpp::Inkling2Model::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::Inkling2Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::Inkling2Model::decode_rows_cap(); }
  // The widest fold the decode graph records: a sublayer output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  // engine.dflash_model: a DFlash2 draft checkpoint in place of the bundled
  // draft model (models/inkling2/draft.hpp). The memory plan, the cache
  // geometry and the model follow the config from here, and the decode graph
  // records its block draft as it records the bundled draft's.
  void set_draft_model(const std::string& dir, bool weights_fp8) override {
    if (dir.empty()) return;
    dgpp::inkling2_use_dflash2(cfg, dir, weights_fp8);
    DGPP_LOG_INFO("inkling2: draft model {} ({} layers, a block of {}, {} weights) in place of the bundled draft model",
                  dir, cfg.dflash2.num_hidden_layers, cfg.dflash2.block_size, weights_fp8 ? "fp8" : "bf16");
  }
  bool block_draft_graph_ok() const override { return true; }
  // engine.mtp runs the bundled draft model: a block of the checkpoint's
  // width every step, of which engine.mtp_schedule may verify fewer rows.
  void configure_mtp_depth(int depth) override {
    if (!cfg.draft.present)
      throw std::invalid_argument("engine.mtp: this Inkling 2 checkpoint bundles no draft model (mtp_config)");
    if (depth != cfg.draft.drafts())
      throw std::invalid_argument("engine.mtp_depth: Inkling 2 requires its draft block's width " +
                                  std::to_string(cfg.draft.drafts()) +
                                  "; engine.mtp_schedule can select fewer verification rows");
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::Inkling2Model::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::Inkling2Residency::Resident : dgpp::Inkling2Residency::Streaming, slots, mtp,
        decode_rows, kv_format, /*serving_logits=*/true, native_activations);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::Inkling2Model::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::Inkling2Model::kv_block_bytes_static(cfg, 0, world_, kv_format, mtp);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    dgpp::Inkling2LayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::Inkling2Model>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::Inkling2Residency::Resident : dgpp::Inkling2Residency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, mtp, decode_rows, kv_format,
        /*serving_logits=*/true, native_activations);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::Inkling2Model>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::Inkling2Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

struct MinimaxFamily final : ServeFamily {
  dgpp::MinimaxConfig cfg;
  std::string ckpt;
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  bool native_activations = false;
  std::unique_ptr<dgpp::MinimaxModel> model;
  MinimaxFamily(const std::string& checkpoint, dgpp::LatentFormat fmt, bool native)
      : cfg(dgpp::MinimaxConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint),
        kv_format(fmt), native_activations(native) {
    (void)dgpp::MinimaxKvPool::head_bytes(fmt);
  }
  const char* name() const override { return "minimax_m3"; }
  // The shipped template leaves adaptive <mm:think> emission to the model.
  bool model_opens_thinking() const override { return true; }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return cfg.eos_token_ids; }
  // The checkpoint's positional ceiling: a larger pool seats more
  // requests, a single request never passes it.
  int64_t position_limit() const override { return cfg.max_position_embeddings; }
  int64_t block_tokens() const override { return dgpp::MinimaxModel::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::MinimaxModel::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::MinimaxModel::decode_rows_cap(); }
  // The widest fold the decode graph records: a block output [rows, hidden].
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  void configure_mtp_depth(int depth) override {
    if (!cfg.dspark)
      throw std::invalid_argument("engine.mtp: MiniMax requires its bundled dspark/config.json");
    if (depth != cfg.dspark->drafts())
      throw std::invalid_argument("engine.mtp_depth: MiniMax requires its checkpoint block width " +
                                  std::to_string(cfg.dspark->drafts()) +
                                  "; engine.mtp_schedule can select fewer verification rows");
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric,
                        int slots, bool mtp, int decode_rows) const override {
    return dgpp::MinimaxModel::plan_memory(
        cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
        fabric ? dgpp::LoaderResidency::Resident : dgpp::LoaderResidency::Streaming, slots, mtp,
        decode_rows, kv_format, /*serving_logits=*/true, native_activations);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::MinimaxModel::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::MinimaxModel::kv_block_bytes_static(cfg, 0, world_, kv_format, mtp);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric,
                   int forward_rows, int64_t pool_tokens, int slots, bool mtp,
                   int decode_rows) override {
    dgpp::MinimaxLayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::MinimaxModel>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric ? dgpp::LoaderResidency::Resident : dgpp::LoaderResidency::Streaming, reducer,
        fabric ? rank : 0, fabric ? world_ : 1, slots, mtp, decode_rows, kv_format,
        /*serving_logits=*/true, native_activations);
  }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override {
    return model ? model->session_snapshot_bytes() : 0;
  }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(
      dgpp::net::CollectiveBus* bus, int rank, int world_, uint16_t* pick_scratch,
      int batch_min_live, uint16_t* prefix_scratch, uint16_t* gather_scratch, int candidates,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots, int mtp_depth,
      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::MinimaxModel>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample,
      const dgpp::text::GrammarVocab* grammar, int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::MinimaxModel>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

// Qwen3.8-27B dense family (FP8 text-only, bf16 K/V pool, the MTP draft layer).
// engine.dense_weights = fp8 requantizes its BF16 lm head to block FP8 and
// engine.prefill_fp8_per_tensor selects the per-tensor prefill recipe; both
// are static settings on Qwen35Model applied before the plan and the build.
struct Qwen35Family final : ServeFamily {
  dgpp::Qwen35TextConfig cfg;
  std::string ckpt;
  std::string dflash;  // the DFlash2 drafter's checkpoint dir (empty: off)
  std::vector<int64_t> eos_;
  std::unique_ptr<dgpp::Qwen35Model> model;
  // The Full layers' K/V pool format (engine.kv_dtype): bf16, or the fp8
  // storage form — at the release's kv_cache_scheme scales where it ships
  // them, unit scales otherwise (models/qwen/model35.hpp:
  // Qwen35KvPoolShape::fp8). The attention's
  // arithmetic on that pool is engine.prefill_attention (a model static).
  dgpp::LatentFormat kv_format = dgpp::LatentFormat::kBf16;
  Qwen35Family(const std::string& checkpoint,
               const std::optional<dgpp::RopeScaling>& rope_scaling = std::nullopt,
               dgpp::LatentFormat kv_format_ = dgpp::LatentFormat::kBf16)
      : cfg(dgpp::Qwen35TextConfig::from_json_file((fs::path(checkpoint) / "config.json").string())),
        ckpt(checkpoint), kv_format(kv_format_) {
    if (cfg.eos_token_ids.empty())
      throw std::invalid_argument("Qwen3.5: the config names no EOS token");
    if (kv_format != dgpp::LatentFormat::kBf16 && kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument(std::string("engine.kv_dtype ") + dgpp::latent_format_name(kv_format) +
                                  ": the Qwen3.5 K/V pool takes bf16 or fp8");
    if (kv_format == dgpp::LatentFormat::kFp8)
      DGPP_LOG_INFO("qwen3.5: engine.kv_dtype fp8 — the Full layers' K/V as e4m3 codes {}",
                    cfg.quant_kind == dgpp::Qwen35QuantKind::Nvfp4Mixed
                        ? "at the release's shipped k_scale / v_scale"
                        : "at unit scales (this release ships no kv_cache_scheme: the codes are the e4m3 rounding of K and V)");
    for (int64_t id : cfg.eos_token_ids) eos_.push_back(id);
    // The engine's opt-in YaRN ramp (engine.rope_scaling): it rides the
    // parsed config, so the Full layers' tables, the drafter's table, the
    // session's max_context() and the memory plan's context line all take
    // it from one place. The band parameters are the Qwen3.8-Flash-Next
    // recipe's until the 27B release check signs its own (identical rope
    // geometry: 64 rotary dims, theta 1e7, mrope [11,11,10]).
    if (rope_scaling.has_value()) {
      rope_scaling->validate("engine.rope_scaling");
      cfg.rope_scaling = *rope_scaling;
      if (rope_scaling->original_max_position_embeddings != cfg.max_position_embeddings)
        DGPP_LOG_WARN(
            "engine.rope_scaling: original_max_position_embeddings {} differs from the "
            "checkpoint's max_position_embeddings {} — the ramp band is computed from the "
            "knob's value",
            rope_scaling->original_max_position_embeddings, cfg.max_position_embeddings);
      DGPP_LOG_INFO(
          "qwen3_5: YaRN rope on — factor {}, original {} positions, correction band from {} "
          "(mrope cache x{}), beta_fast {} beta_slow {}, attention factor {:.10g} (mscale {:.10g}); "
          "context cap {}",
          rope_scaling->factor, rope_scaling->original_max_position_embeddings,
          rope_scaling->correction_max_position(), rope_scaling->mrope_cache_factor,
          rope_scaling->beta_fast, rope_scaling->beta_slow, rope_scaling->attn_factor,
          static_cast<double>(rope_scaling->mscale()), cfg.context_limit());
    }
  }
  const char* name() const override { return "qwen3_5"; }
  // The request-context ceiling: the checkpoint's positions, or the ramp's
  // when engine.rope_scaling is set (the ctor above puts it on the config).
  int64_t position_limit() const override { return cfg.context_limit(); }
  int64_t vocab_size() const override { return cfg.vocab_size; }
  const std::vector<int64_t>& eos_token_ids() const override { return eos_; }
  int64_t block_tokens() const override { return dgpp::Qwen35Model::kv_block_tokens_static(); }
  int prefill_chunk_tokens() const override { return dgpp::Qwen35Model::prefill_chunk_tokens(); }
  std::string pool_check(int64_t) const override { return ""; }
  const char* kv_format_name() const override { return dgpp::latent_format_name(kv_format); }
  int decode_rows_cap() const override { return dgpp::Qwen35Model::decode_rows_cap(); }
  size_t lat_slot_bytes(int decode_rows) const override {
    return static_cast<size_t>(decode_rows) * static_cast<size_t>(cfg.hidden_size) * 2;
  }
  dgpp::MemoryPlan plan(int forward_rows, int64_t context, int rank, int world_, bool fabric, int slots,
                        bool mtp, int decode_rows) const override {
    return dgpp::Qwen35Model::plan_memory(cfg, forward_rows, context, fabric ? rank : 0, fabric ? world_ : 1,
                                          fabric || !dflash.empty() ? dgpp::LoaderResidency::Resident : dgpp::LoaderResidency::Streaming,
                                          slots, fabric && mtp, decode_rows, dflash, kv_format);
  }
  size_t snapshot_bytes(int world_, bool mtp) const override {
    return dgpp::Qwen35Model::session_snapshot_bytes(cfg, world_, mtp);
  }
  size_t cache_block_bytes(int world_, bool mtp) const override {
    return dgpp::Qwen35Model::kv_block_bytes_static(cfg, 0, world_, mtp, dflash, kv_format);
  }
  void build_model(dgpp::BoundaryReducer* reducer, int rank, int world_, bool fabric, int forward_rows,
                   int64_t pool_tokens, int slots, bool mtp, int decode_rows) override {
    // The resident image cache: the same directory the process configured
    // at startup (prepare_serving_process).
    dgpp::Qwen35LayerStream::set_resident_image_dir(dgpp::resident_image_dir());
    model = std::make_unique<dgpp::Qwen35Model>(
        cfg, ckpt, forward_rows, pool_tokens,
        fabric || !dflash.empty() ? dgpp::LoaderResidency::Resident : dgpp::LoaderResidency::Streaming,
        reducer, fabric ? rank : 0,
        fabric ? world_ : 1, slots, decode_rows, fabric && mtp, dflash, kv_format);
  }
  void set_draft_model(const std::string& dir, bool) override { dflash = dir; }
  // The block draft records in this family's capture (the
  // session_graph_capture_block_draft pair, the graph worlds since 2026-10-04,
  // for both the DFlash2 and the DFlash v1 drafter), so the decode graph is a
  // legal drafter world here.
  bool block_draft_graph_ok() const override { return true; }
  void destroy_model() override { model.reset(); }
  size_t model_snapshot_bytes() const override { return model ? model->session_snapshot_bytes() : 0; }
  std::unique_ptr<ServeGraphEngine> make_graph_engine(dgpp::net::CollectiveBus* bus, int rank,
                                                      int world_, uint16_t* pick_scratch,
                                                      int batch_min_live, uint16_t* prefix_scratch,
                                                      uint16_t* gather_scratch, int candidates,
                                                      const dgpp::text::GrammarVocab* grammar,
                                                      int prefix_slots, int mtp_depth,
                                                      bool compact_batches, int lookup_tail = 0) override {
    return std::make_unique<ServeGraphEngineOf<dgpp::Qwen35Model>>(
        model.get(), bus, rank, world_, pick_scratch, cfg.vocab_size, /*pick_timeout_ms=*/60000,
        batch_min_live, prefix_scratch, gather_scratch, candidates, grammar, prefix_slots,
        mtp_depth, compact_batches, lookup_tail);
  }
  std::unique_ptr<dgpp::sched::SchedulerEngine> make_eager_engine(
      int slots, dgpp::DecodePick pick, dgpp::DecodeSample sample, const dgpp::text::GrammarVocab* grammar,
      int prefix_slots) override {
    return std::make_unique<dgpp::EagerEngineAdapter<dgpp::Qwen35Model>>(
        model.get(), slots, std::move(pick), std::move(sample), grammar, prefix_slots);
  }
};

std::unique_ptr<ServeFamily> make_family(const std::string& ckpt, std::string_view model_id, int world,
                                         dgpp::LatentFormat kv_format,
                                         const std::optional<dgpp::RopeScaling>& rope_scaling,
                                         bool fp8_head_mma, int index_topk, int candidate_topk_blocks,
                                         int candidate_block_size, const std::string& activations,
                                         const dgpp::Inkling2LoopOptions& loop) {
  const dgpp::ModelArchitecture arch =
      dgpp::detect_architecture_file(ckpt);
  if (activations != "bf16" && activations != "native")
    throw std::invalid_argument("engine.activations must be bf16 or native");
  // Loop guidance is a looped family's: no other family runs its layers more
  // than once, so a key that names it there is a misconfiguration.
  if (arch != dgpp::ModelArchitecture::Inkling2Loop && (loop.guidance || loop.strength != 0.0f))
    throw std::invalid_argument(
        "engine.loop_guidance* are the looped family's (inkling2_loop); this checkpoint's family runs every layer "
        "once");
  if (arch == dgpp::ModelArchitecture::DeepseekV41)
    return std::make_unique<Dsv41Family>(ckpt, model_id, index_topk, candidate_topk_blocks, candidate_block_size);
  // The index budget is the DeepSeek-V4.1 indexer's: no other family has a
  // configurable selection, so a key that names one is a misconfiguration.
  if (index_topk > 0 || candidate_topk_blocks > 0 || candidate_block_size > 0)
    throw std::invalid_argument(
        "engine.index_topk, engine.candidate_topk_blocks and engine.candidate_block_size are the DeepSeek-V4.1 "
        "(deepseek_v41) indexer's budget; this checkpoint's family has no configurable selection budget");
  if (arch == dgpp::ModelArchitecture::DeepseekV4) return std::make_unique<Dsv4Family>(ckpt);
  if (arch == dgpp::ModelArchitecture::MimoV2) return std::make_unique<MimoFamily>(ckpt, kv_format);
  if (arch == dgpp::ModelArchitecture::Ling33) {
    if (activations != "bf16" || kv_format != dgpp::LatentFormat::kBf16)
      throw std::invalid_argument("Ling requires engine.activations=bf16 and engine.kv_dtype=bf16");
    return std::make_unique<LingFamily>(ckpt, world);
  }
  if (arch == dgpp::ModelArchitecture::NemoChonkFlash || arch == dgpp::ModelArchitecture::NemoChonkNano) {
    if (activations != "native" || kv_format != dgpp::LatentFormat::kFp8)
      throw std::invalid_argument("NemoChonk requires engine.activations=native and engine.kv_dtype=fp8");
    return std::make_unique<NemoChonkFamily>(ckpt, world);
  }
  if (arch == dgpp::ModelArchitecture::Dory) return std::make_unique<DoryFamily>(ckpt, world);
  if (arch == dgpp::ModelArchitecture::MuseGlimmer)
    return std::make_unique<GlimmerFamily>(ckpt, kv_format, activations == "native");
  if (arch == dgpp::ModelArchitecture::Hy41Flash) return std::make_unique<Hy41Family>(ckpt, kv_format);
  if (arch == dgpp::ModelArchitecture::Flint) return std::make_unique<FlintFamily>(ckpt, kv_format);
  if (arch == dgpp::ModelArchitecture::Ergo) return std::make_unique<ErgoFamily>(ckpt, kv_format);
  if (arch == dgpp::ModelArchitecture::MinimaxM3)
    return std::make_unique<MinimaxFamily>(ckpt, kv_format, activations == "native");
  if (arch == dgpp::ModelArchitecture::Inkling2Loop)
    return std::make_unique<Inkling2Family>(ckpt, kv_format, activations == "native", loop);
  if (arch == dgpp::ModelArchitecture::Qwen4Exp)
    return std::make_unique<QwenFamily>(ckpt, rope_scaling, fp8_head_mma, kv_format, "qwen4_exp");
  if (arch == dgpp::ModelArchitecture::Qwen4Moe)
    return std::make_unique<QwenFamily>(ckpt, rope_scaling, fp8_head_mma, kv_format, "qwen4_moe");
  if (arch == dgpp::ModelArchitecture::Qwen3_5)
    return std::make_unique<Qwen35Family>(ckpt, rope_scaling, kv_format);
  if (arch == dgpp::ModelArchitecture::Glm4Moe) return std::make_unique<Glm4Family>(ckpt);
  if (arch == dgpp::ModelArchitecture::GlmMoeDsa) return std::make_unique<GlmDsaFamily>(ckpt, world, kv_format);
  return std::make_unique<GlmFamily>(ckpt, world, kv_format);
}

// Use one memory reading for both optional cache growth and preflight.
struct RankMemory {
  size_t free_bytes = 0, total_bytes = 0, available = 0;
  size_t reserve;
  explicit RankMemory(double headroom_gib) : reserve(static_cast<size_t>(headroom_gib * (1ull << 30))) {
    DGPP_CUDA_OK(cudaMemGetInfo(&free_bytes, &total_bytes));
    available = dgpp::host_memory_available_bytes();
  }
  size_t budget() const { return available ? available : free_bytes; }
  size_t spare(size_t planned) const {
    if (budget() <= reserve) return 0;
    const size_t limit = static_cast<size_t>(static_cast<double>(budget() - reserve) / (1.0 + kPageRecordShare));
    return limit > planned ? limit - planned : 0;
  }
};

void check_memory_plan(
    int rank, const dgpp::MemoryPlan& plan,
    size_t prefix_arena_bytes, size_t engine_bytes, int64_t block_tokens,
    const std::function<dgpp::MemoryPlan(int64_t)>& plan_at, const RankMemory& memory) {
  const size_t kMemoryHeadroomBytes = memory.reserve;
  const size_t budget = memory.budget();
  const size_t planned = plan.total_bytes() + prefix_arena_bytes + engine_bytes;
  const size_t records = static_cast<size_t>(static_cast<double>(planned) * kPageRecordShare);
  const size_t need = planned + records;
  std::string items;
  for (const auto& it : plan.items) {
    if (it.device + it.pinned < (size_t{1} << 20)) continue;
    items += it.name + " " + gib(static_cast<double>(it.device + it.pinned));
    if (it.pinned) items += " (" + gib(static_cast<double>(it.pinned)) + " pinned)";
    items += "; ";
  }
  DGPP_LOG_INFO("rank {}: memory plan for a {}-token context — {}prefix cache {}; engine {}",
                rank, plan.context_tokens, items, gib(static_cast<double>(prefix_arena_bytes)),
                gib(static_cast<double>(engine_bytes)));
  DGPP_LOG_INFO(
      "rank {}: memory plan total {} ({} device + {} pinned) + {} of driver page records against "
      "{} available, which leaves {} (reserve asked: {}; device free {} of {}, host available {})",
      rank, gib(static_cast<double>(planned)), gib(static_cast<double>(plan.device_bytes())),
      gib(static_cast<double>(plan.pinned_bytes() + prefix_arena_bytes + engine_bytes)),
      gib(static_cast<double>(records)), gib(static_cast<double>(budget)),
      gib(static_cast<double>(budget) - static_cast<double>(need)),
      gib(static_cast<double>(kMemoryHeadroomBytes)),
      gib(static_cast<double>(memory.free_bytes)), gib(static_cast<double>(memory.total_bytes)),
      gib(static_cast<double>(memory.available)));
  if (need + kMemoryHeadroomBytes <= budget) return;
  // The plan is affine in the context: its slope from two points names the
  // largest context this node could hold with everything else as configured.
  std::string hint;
  if (plan.context_tokens > block_tokens) {
    const dgpp::MemoryPlan below = plan_at(plan.context_tokens - block_tokens);
    const double per_token =
        static_cast<double>(plan.total_bytes()) - static_cast<double>(below.total_bytes());
    if (per_token > 0) {
      const double per = per_token / static_cast<double>(block_tokens);
      // The page records ride on every planned byte, the context's included.
      const double with_records = 1.0 + kPageRecordShare;
      const double fixed = (static_cast<double>(plan.total_bytes()) -
                            per * static_cast<double>(plan.context_tokens) +
                            static_cast<double>(prefix_arena_bytes + engine_bytes)) *
                               with_records +
                           static_cast<double>(kMemoryHeadroomBytes);
      const double room = static_cast<double>(budget) - fixed;
      const int64_t feasible =
          room > 0 ? static_cast<int64_t>(room / (per * with_records)) / block_tokens * block_tokens : 0;
      hint = std::format(
          " At {:.1f} KiB per context token, the largest kv_capacity this node holds as "
          "configured is about {} tokens.",
          per / 1024.0, feasible);
    }
  }
  std::vector<const dgpp::MemoryPlan::Item*> largest;
  for (const auto& it : plan.items) largest.push_back(&it);
  std::sort(largest.begin(), largest.end(), [](const auto* a, const auto* b) {
    return a->device + a->pinned > b->device + b->pinned;
  });
  std::string top;
  for (size_t i = 0; i < largest.size() && i < 3; ++i)
    top += (i ? ", " : "") + largest[i]->name + " " +
           gib(static_cast<double>(largest[i]->device + largest[i]->pinned));
  throw std::runtime_error(std::format(
      "rank {}: the configuration needs {} ({} planned and {} of driver page records) plus a "
      "reserve of {} but this node has {} available — refusing to allocate (the largest items: {}).{} "
      "Lower engine.kv_capacity, engine.max_concurrency or engine.prefix_cache_gib, or choose "
      "a smaller engine.kv_dtype.",
      rank, gib(static_cast<double>(need)), gib(static_cast<double>(planned)),
      gib(static_cast<double>(records)), gib(static_cast<double>(kMemoryHeadroomBytes)),
      gib(static_cast<double>(budget)), top, hint));
}

// The rank-0 serving stack, shared by both worlds: everything above
// the engine interface (tokenizer/template, service, HTTP, the engine
// loop). The fabric passes the journal — its hook rides engine_pass,
// one record per pass between the drain and the tick — plus the oplog
// audit tap (the 4-way consistency evidence). w1 passes null for both and
// the loop is exactly Stage 4a's. The caller destroys the engine adapter
// and stops the bus after this loop has joined.
// The prefix cache's arena (M7): the snapshot slots a per-rank budget of
// `gib` GiB holds at this model's session state size; 0 = off.
int prefix_arena_slots(size_t bytes, double gib) {
  if (gib <= 0.0) return 0;
  if (bytes == 0) return 0;
  const double budget = gib * 1024.0 * 1024.0 * 1024.0;
  const double slots = std::floor(budget / static_cast<double>(bytes));
  return static_cast<int>(std::min(slots, 4096.0));
}

// The checkpoint's text asset `name`, or the Qwen4 release's compatibility
// copy under tokenizer-compat/ (dgpp::serve::checkpoint_text_asset, tested
// in tests/unit/checkpoint_asset_test.cpp).
using dgpp::serve::checkpoint_text_asset;

// The checkpoints built on the qwen4 text stack: Qwen3.8-Flash-Next
// (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`). An engine lever written
// for that stack applies to both; a family check that names one of them
// alone would refuse the other's legitimate configuration.
bool qwen4_family(std::string_view name) { return name == "qwen4_exp" || name == "qwen4_moe"; }
bool nemochonk_family(std::string_view name) { return name == "nemochonk_flash" || name == "nemochonk_nano"; }

int serve_openai(dgpp::sched::SchedulerEngine* engine, int64_t vocab_size,
                 const std::vector<int64_t>& eos_ids, const std::string& ckpt,
                 const std::string& model_display, const ServeKnobs& k,
                 bool no_eos, double boot_s,
                 dgpp::serve::JournalWriter* journal,
                 dgpp::serve::OpStreamObserver* oplog, const std::string& family_name,
                 bool model_opens_thinking, const ServeFamily::ReasoningEfforts& reasoning_efforts,
                 const std::atomic<uint64_t>* collective_progress = nullptr) {
  const dgpp::text::Tokenizer tok = dgpp::text::Tokenizer::load(
      checkpoint_text_asset(ckpt, "tokenizer.json").string(), k.tokenizer_word_cache_entries);
  DGPP_LOG_INFO(
      "serve: tokenizer word cache {} entries (0 disables it; at most 256 mapped bytes per word)",
      k.tokenizer_word_cache_entries);
  // DeepSeek's reference is its encoder, even when the release includes
  // a Jinja example.
  std::optional<dgpp::text::ChatTemplate> tpl;
  std::unique_ptr<dgpp::serve::ModelFrontend> frontend;
  uint64_t template_hash = 0;
  if (nemochonk_family(family_name)) {
    frontend = std::make_unique<dgpp::serve::NemoChonkFrontend>(&tok);
    template_hash = 0x74656b6b656e000full;
  } else if (family_name == "deepseek_v41") {
    const auto encoding = dgpp::text::Dsv41Prompt::encoding_for_checkpoint(ckpt, k.checkpoint_id);
    frontend = std::make_unique<dgpp::serve::Dsv41Frontend>(
        &tok, encoding, engine->supports_images() ? engine->image_token_ids().pad : -1);
    template_hash = dgpp::text::Dsv41Prompt::source_hash(encoding);
    DGPP_LOG_INFO("serve: tokenizer {:#x}, the DeepSeek-V4.1 prompt renderer {:#x}", tok.revision_hash(),
                  template_hash);
  } else if (family_name == "deepseek_v4") {
    frontend = std::make_unique<dgpp::serve::Dsv4Frontend>(&tok);
    template_hash = dgpp::text::Dsv4Prompt::source_hash();
    DGPP_LOG_INFO("serve: tokenizer {:#x}, the DeepSeek-V4 prompt renderer {:#x}", tok.revision_hash(),
                  template_hash);
  } else if (family_name == "ergo") {
    // Ergo's chat format is built by text/ergo_prompt, a port of one
    // chat_template.jinja: a checkpoint that ships another is refused.
    const fs::path jinja = fs::path(ckpt) / "chat_template.jinja";
    if (fs::exists(jinja)) {
      std::ifstream in(jinja, std::ios::binary);
      const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      uint64_t hash = 1469598103934665603ull;
      for (const char c : source) hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ull;
      if (hash != dgpp::text::ErgoPrompt::template_hash())
        throw std::runtime_error(std::format(
            "serve: this checkpoint's chat_template.jinja ({:#x}) is not the one the Ergo prompt builder was written "
            "from ({:#x})",
            hash, dgpp::text::ErgoPrompt::template_hash()));
    }
    frontend = std::make_unique<dgpp::serve::ErgoFrontend>(&tok);
    template_hash = dgpp::text::ErgoPrompt::template_hash();
    DGPP_LOG_INFO("serve: tokenizer {:#x}, the Ergo prompt builder for template {:#x}", tok.revision_hash(), template_hash);
  } else {
    tpl.emplace(dgpp::text::ChatTemplate::load(checkpoint_text_asset(ckpt, "chat_template.jinja").string()));
    template_hash = tpl->source_hash();
    DGPP_LOG_INFO("serve: tokenizer {:#x}, template {:#x} loaded", tok.revision_hash(), template_hash);
    // A family whose engine carries a vision tower serves images with it: the
    // same template, with each image_url part replaced by the checkpoint's own
    // delimiters and one pad token per visual token. The delimiter ids come
    // from the checkpoint config, so nothing here is model-specific but the
    // family's processor geometry, which the spec carries.
    std::unique_ptr<dgpp::serve::ModelFrontend> vision_frontend;
    if (engine->supports_images()) {
      const auto ids = engine->image_token_ids();
      if (family_name == "glm5")
        vision_frontend = std::make_unique<dgpp::serve::GlmVisionFrontend>(&tok, &*tpl, ids);
      else if (family_name == "hy_v4_flash")
        vision_frontend = std::make_unique<dgpp::serve::Hy41VisionFrontend>(&tok, &*tpl, ids);
      else if (family_name == "bailing_moe_v3_vl")
        vision_frontend = std::make_unique<dgpp::serve::LingVisionFrontend>(&tok, &*tpl, ids);
      else if (qwen4_family(family_name) || family_name == "qwen3_5")
        vision_frontend = std::make_unique<dgpp::serve::QwenVisionFrontend>(&tok, &*tpl, ids);
      else if (family_name == "muse_glimmer") {
        dgpp::serve::ImagePreprocess prep{28, 1, dgpp::kMaxImageTokens, false, 256};
        prep.glimmer = true;
        vision_frontend = std::make_unique<dgpp::serve::VisionFrontend>(
            &tok, &*tpl, dgpp::serve::VisionSpec{ids, "<|image_start|>", "<|patch|>", "<|image_end|>",
                                                 prep, 200091, "<|video|>"});
      } else if (family_name == "minimax_m3")
        vision_frontend = std::make_unique<dgpp::serve::MinimaxVisionFrontend>(&tok, &*tpl, ids);
      else if (family_name == "inkling2_loop")
        vision_frontend = std::make_unique<dgpp::serve::InklingVisionFrontend>(&tok, &*tpl, ids);
    }
    frontend = vision_frontend ? std::move(vision_frontend)
                               : std::make_unique<dgpp::serve::TextFrontend>(&tok, &*tpl, model_opens_thinking);
    if (!reasoning_efforts.levels.empty()) {
      // Every template frontend is a TextFrontend (the vision ones derive
      // from it).
      static_cast<dgpp::serve::TextFrontend&>(*frontend).declare_reasoning_efforts(reasoning_efforts.levels,
                                                                                    reasoning_efforts.off);
      std::string names;
      for (const std::string& level : reasoning_efforts.levels) names += (names.empty() ? "" : ", ") + level;
      DGPP_LOG_INFO("serve: the {} template takes the reasoning efforts {}{} (the family's declaration); "
                    "other names are refused",
                    family_name, names, reasoning_efforts.off.empty() ? "" : " and " + reasoning_efforts.off);
    }
    if (model_opens_thinking)
      DGPP_LOG_INFO("serve: the {} template leaves the reasoning block to the model (the family's declaration)",
                    family_name);
    if (engine->supports_images())
      DGPP_LOG_INFO("serve: image inputs enabled ({} visual tokens per image max)",
                    dgpp::kMaxImageTokens);
  }

  dgpp::serve::ServiceConfig scfg;
  scfg.file_inputs = k.file_inputs;
  scfg.model_id = model_display;
  scfg.default_max_tokens = k.default_max_tokens;
  scfg.queue_limit = k.queue_limit;
  scfg.admission_gather_ms = k.admission_gather_ms;
  scfg.sse_ping_interval = k.sse_ping_interval;
  scfg.sampling_defaults = k.sampling_defaults;
  scfg.fixed_seed = k.fixed_seed;
  scfg.reasoning_in_content = k.reasoning_in_content;
  scfg.model_call_text = k.model_call_text;
  scfg.default_chat_template_kwargs = k.default_chat_template_kwargs;
  scfg.admission = k.admission;
  scfg.vocab_size = vocab_size;  // logit_bias's id bound
  // The request-context surface (review item 7): what the app computed from
  // the family, the pool and the knob, verbatim onto /v1/models.
  scfg.position_ceiling = k.position_ceiling;
  scfg.kv_pool_tokens = k.kv_pool_tokens;
  scfg.rope_scaling = k.rope_scaling;
  scfg.build_version = DGPP_VERSION;
  scfg.build_git_sha = DGPP_GIT_SHA;
  scfg.world_size = k.world;
  {
    // The prefix cache's key (M7): what the entries are bound to.
    char key[96];
    std::snprintf(key, sizeof(key), "tok:%016llx tpl:%016llx",
                  static_cast<unsigned long long>(tok.revision_hash()),
                  static_cast<unsigned long long>(template_hash));
    scfg.prefix_key = std::string(key) + " ckpt:" + fs::path(ckpt).filename().string();
  }
  std::vector<int64_t> eos =
      no_eos ? std::vector<int64_t>{} : eos_ids;

  dgpp::serve::GenerationService service(scfg, engine, frontend.get(),
                                           std::move(eos));
  if (oplog) service.set_audit_observer(oplog);
  if (k.world > 1)
    service.set_rank_metrics({0, k.world, DGPP_VERSION, DGPP_GIT_SHA}, collective_progress);
  // The NVMe cold tier's verdicts (issue #26) on a fabric: every rank's
  // completion of an op lands in the collector — the peers' over the
  // journal's return path, this rank's from its own tier after each pass —
  // and the commits ready at a pass ride that pass's record.
  std::optional<dgpp::serve::DiskCommitCollector> disk_commits;
  if (journal && engine->disk_info().enabled) {
    disk_commits.emplace(k.world);
    service.set_disk_hooks(
        [&]() {
          for (const auto& [peer, line] : journal->poll_peer_lines()) {
            uint64_t op = 0;
            bool ok = false;
            if (!dgpp::serve::decode_disk_status(line, &op, &ok)) {
              DGPP_LOG_WARN("journal: rank {} sent an unexpected line: '{}'", peer, line);
              continue;
            }
            disk_commits->add(peer, op, ok);
          }
          return disk_commits->take_ready();
        },
        [&](const std::vector<dgpp::sched::SchedulerEngine::DiskCompletion>& done) {
          for (const auto& c : done) disk_commits->add(0, c.op, c.ok);
        });
  }
  dgpp::serve::HttpServer http(k.http_port, &service, k.max_connections, k.http_bind,
                               k.http_max_body_bytes, k.stream_flush == "wake");
  DGPP_LOG_INFO("serve: HTTP request body limit {} bytes", k.http_max_body_bytes);

  std::atomic<bool> drained{false};  // the engine thread's drain is done
  // The v1 failure semantics (DESIGN §9 item 6, PLAN M9; built 2026-09-05):
  // ANY engine or fabric failure fails the service — an engine op that
  // throws (a bus watchdog, a scheduler contract violation, a journal
  // write to a dead peer) or a peer's death seen by the journal watch
  // while the engine thread is inside a collective that rank will never
  // complete. The service answers every live stream with the engine_failure
  // error after its committed tokens, one-shots and later requests get a
  // 503, and the process exits with status 2 once the answers are out
  // (serve_run.sh or the supervisor restarts the world; the resident image
  // makes that ~25 s). No drain pass, no stop record, no bus teardown: the
  // engine thread may be stuck in the bus, and the peers see the journal
  // close when this process exits.
  std::atomic<bool> engine_failed{false};
  const auto fail_service = [&](const std::string& what) {
    if (engine_failed.exchange(true)) return;
    const int n = service.fail_engine(what);
    DGPP_LOG_ERROR(
        "serve: ENGINE FAILURE — {}; {} in-flight request(s) answered with "
        "the engine_failure error after their committed tokens; exiting "
        "nonzero once the answers are out",
        what, n);
    g_stop_requested.store(true);
  };
  if (journal)
    journal->watch_peers([&](int peer, const std::string& why) {
      fail_service("rank " + std::to_string(peer) + " died (" + why + ")");
    });
  dgpp::serve::EngineWatchdog engine_watchdog(
      *engine->prefill_monitor(), std::chrono::seconds(120), collective_progress);
  DGPP_LOG_INFO("serve: engine progress deadline 120 s (scheduler passes, prefill progress and completed collectives)");
  std::thread engine_loop([&] {
    const auto pass = [&] {
      return journal
                 ? service.engine_pass(
                       [&](const dgpp::serve::GenerationService::PassEvents&
                               events) {
                         journal->broadcast(
                             dgpp::serve::encode_journal_tick(events));
                       })
                 : service.engine_pass();
    };
    // The throughput line (serve_stats.hpp): fed after every pass, idle
    // passes included, so its intervals end on time.
    dgpp::serve::ThroughputLog stats(k.stats_interval_s, /*rank=*/0, k.mtp);
    const auto observe = [&] {
      const dgpp::serve::GenerationService::Stats st = service.stats();
      const dgpp::serve::ServiceCounts sc{st.requests_total, st.requests_shed,
                                           st.requests_cancelled};
      stats.observe(service.meters(), &sc);
    };
    while (!g_stop_requested.load()) {
      const auto work = engine_watchdog.work();
      try {
        const bool worked = pass();
        observe();
        if (!worked) std::this_thread::sleep_for(std::chrono::milliseconds(5));
      } catch (const std::exception& e) {
        fail_service(e.what());
        drained.store(true);
        return;
      }
    }
    if (engine_failed.load()) {  // the watch fired: no drain, no stop record
      drained.store(true);
      return;
    }
    // The peer watch ends before the drain: the stop record releases the
    // peers, whose exits close their journal connections — an orderly
    // departure, not a death.
    if (journal) journal->stop_watch();
    // Drain-on-stop (M6 6c). This is a pass boundary: no collective is in
    // flight on any rank (a stop that lands mid-prefill waited the pass
    // out above). Close the door, shed the queue, flag every live request,
    // then one more pass: the cancels ride the journal and every rank's
    // cancel sweep retires them at this same quantum with no engine op;
    // only then the stop record, which releases the peers' read loops.
    const auto t0 = std::chrono::steady_clock::now();
    const int interrupted = service.begin_shutdown();
    try {
      pass();
      if (journal) journal->broadcast(dgpp::serve::encode_journal_stop());
    } catch (const std::exception& e) {
      DGPP_LOG_ERROR("serve: the drain pass or the stop broadcast failed: {}",
                     e.what());
    }
    DGPP_LOG_INFO(
        "serve: stop — {} in-flight request(s) retired through the drain "
        "pass{}, the queue shed, in {:.0f} ms",
        interrupted, journal ? " on every rank" : "",
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count());
    drained.store(true);
  });
  std::thread stop_watcher([&] {
    while (!g_stop_requested.load())
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    // The final pass may be a prefill: wait it out, then let the HTTP
    // thread's pump answer every interrupted stream (the error event and
    // [DONE]) and shed one-shot (503) before the server stops — bounded,
    // so a client that never reads cannot hold the process.
    while (!drained.load() && !engine_failed.load())
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (int i = 0; i < 150 && !service.drained(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    if (!service.drained())
      DGPP_LOG_WARN("serve: stop — answers still owed after the 3 s grace; "
                    "closing the server");
    http.stop();
  });

  dgpp::log_memory_ledger("rank 0 at listening");
  DGPP_LOG_INFO(
      "serve: listening on :{} — {} (boot {:.1f}s){}; endpoints: POST "
      "/v1/chat/completions, POST /v1/completions, POST /v1/responses, GET /v1/models, GET "
      "/health, GET /metrics, GET /v1/metrics",
      http.port(), scfg.model_id, boot_s, journal ? " [fabric rank 0]" : "");
  http.serve();

  stop_watcher.join();
  if (engine_failed.load()) {
    // The failure exit: the answers are out (or the grace expired). The
    // engine thread may be inside a collective a dead rank will never
    // complete, so nothing is joined or torn down — the op stream's tail
    // is flushed (the file holds what was committed here) and the process
    // ends with status 2; the peers see the journal close and exit.
    if (journal) journal->stop_watch();
    if (oplog) oplog->flush();
    DGPP_LOG_ERROR("serve: exiting with status 2 after the engine failure");
    std::fflush(nullptr);
    std::_Exit(2);
  }
  engine_loop.join();
  if (oplog) oplog->flush();  // the op stream's tail — the file is the run's
  DGPP_LOG_INFO("serve: stopped cleanly");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  dgpp::set_log_level_from_env("DGPP_LOG_LEVEL");
  // An uncaught exception or a bare std::terminate still leaves a
  // timestamped line with the reason, not libstdc++'s bare "terminate
  // called" (2026-09-06: every line the server prints carries a stamp).
  std::set_terminate([] {
    const std::exception_ptr current = std::current_exception();
    if (current) {
      try {
        std::rethrow_exception(current);
      } catch (const std::exception& e) {
        DGPP_LOG_ERROR("serve: terminating on an uncaught exception: {}", e.what());
      } catch (...) {
        DGPP_LOG_ERROR("serve: terminating on an uncaught non-standard exception");
      }
    } else {
      DGPP_LOG_ERROR("serve: std::terminate called");
    }
    std::fflush(nullptr);
    std::abort();
  });
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--version") {
      std::printf("dgpp-serve %s (git %s, cuda %d.%d)\n", DGPP_VERSION, DGPP_GIT_SHA,
                  CUDART_VERSION / 1000, (CUDART_VERSION % 1000) / 10);
      return 0;
    }
  }
  DGPP_LOG_INFO("dgpp-serve {} (git {})", DGPP_VERSION, DGPP_GIT_SHA);
  DGPP_LOG_INFO("host waits: {}", dgpp::cpu_wait::supported()
                                      ? "park on the awaited word (WFET)"
                                      : "poll (this CPU has no WFET)");

  static constexpr const char* kUsage =
      "usage: dgpp-serve --config CLUSTER.json --rank R | --model ORG/NAME | --checkpoint-dir DIR\n"
      "  [--version]: print the version and exit\n"
      "  [--memory-plan]: log the memory plan for this rank's configured shape\n"
      "    (the same check every boot runs before allocating) and exit 0 when\n"
      "    it fits the node's free memory, 1 when it does not; no world forms\n"
      "  [--config PATH]: resolved cluster JSON containing the model,\n"
      "    the world (the node list), this rank's peer, the ports and every\n"
      "    engine knob below; flags given after it override\n"
      "  [--port N (default 18080; rank 0 only)]\n"
      "  [--bind-host IPV4 (default 0.0.0.0; rank 0 only)]\n"
      "  [--metrics-port N (default 0 = off; ranks > 0 only)]: the peer's\n"
      "    dgpp_rank_* metrics listener (GET /metrics/prometheus); config ports.metrics\n"
      "  [--metrics-bind HOST (default: this rank's node address; resolves to IPv4; ranks > 0 "
      "only)]\n"
      "  [--stream-flush pass|wake (default pass; rank 0 only)]:\n"
      "    Output polling or immediate notification; overrides http.stream_flush.\n"
      "  [--sse-ping-interval N (default 30 seconds; -1 disables; rank 0 only)]:\n"
      "    SSE comments while a stream is silent; overrides http.sse_ping_interval\n"
      "    in cluster JSON; request sse_ping_interval overrides the server setting.\n"
      "    N must be -1 or an integer in [1, 2147483647]; engine deadlines are unchanged.\n"
      "  [--http-max-body-bytes N (default 268435456 = 256 MiB; rank 0 only)]:\n"
      "    positive serialized request-body byte limit, independent of KV tokens\n"
      "  [--kv-capacity TOKENS (default 8192)]: the KV pool per rank; a prompt\n"
      "    plus its answer must fit. Before anything is allocated the memory\n"
      "    plan (the model, the pool, the activations, the prefix cache) is\n"
      "    checked against the node's free memory and refused with the plan\n"
      "    itemized when it does not fit\n"
      "  [--fp8-head gemv|mma (default gemv)]: opt in to Qwen FP8 head streaming MMA.\n"
      "  [--[no-]qwen4-fp8-batch-parity]: favor repeatable single-rank Qwen4 FP8 batches (default off).\n"
      "  [--bf16-weights checkpoint|bf12|bf12+bf16 (default checkpoint)]: the resident\n"
      "    form of the bf16 weights the decode GEMV reads. bf12: a lossless 12-bit\n"
      "    form ALONE (bitwise the bf16 GEMV, 0.75 of the bytes per step and of the\n"
      "    memory; a prefill GEMM expands what it reads into a small scratch, about\n"
      "    1.5 % of a long prefill). bf12+bf16: both forms resident (the same decode;\n"
      "    prefill reads the bf16 bytes in place; +0.75 of those matrices' memory)\n"
      "  [--kv-dtype bf16|fp8|fp4 (default bf16)]: the latent cache's storage\n"
      "    format. Supported formats and savings depend on the model. Hy4.1\n"
      "    uses matching native bf16 or fp8 attention for prefill and decode.\n"
      "  [--prefill bounded|exact (default bounded)]: the DeepSeek-V4.1 prefill —\n"
      "    bounded runs the decoder over the last window rows of each prompt\n"
      "    (the model's own serving recipe, half the prefill work), exact every\n"
      "    layer over every row (the parity mode)\n"
      "  [--dory-loops N (dory only, default: the checkpoint's)]: override the\n"
      "    recurrent block's loop count — changes what the engine computes\n"
      "  [--dory-kv-cache per_loop|last_loop (dory only, default per_loop)]:\n"
      "    per_loop gives every loop its own K/V planes (exact); last_loop\n"
      "    shares one plane per layer and keeps the last loop's rows\n"
      "  [config: engine.rope_scaling {rope_type, factor,\n"
      "    original_max_position_embeddings, beta_fast, beta_slow,\n"
      "    attn_factor, mrope_cache_factor}]: the opt-in YaRN rope ramp\n"
      "    (qwen4_exp / qwen4_moe only — set for another family it is a startup error,\n"
      "    not a warning), off when absent. factor 2 with original\n"
      "    262144 and mrope_cache_factor 4 is the vLLM 512K recipe (the QSA\n"
      "    rope table, its attention mscale and the 524288-token context cap;\n"
      "    the K/V pool it reaches is engine.kv_capacity, which it moves not\n"
      "    one byte — deploy/README.md, and /v1/models reports the result)\n"
      "  [--max-concurrency N (default 8, the decode-row bound)]\n"
      "  [--queue-limit N (default 64)] [--default-max-tokens N (256)]\n"
      "  [--max-connections N (default 64)] [--no-eos]\n"
      "  fabric (Stage 4b): --world N --rank R (--peer HOST when rank>0)\n"
      "    [--fabric-port N (29970)] [--journal-port N (29971)]\n"
      "    [--rendezvous-timeout-ms N (120000)]\n"
      "    [--decode-graph [--mtp | --no-mtp]]\n"
      "    [--ergo-token-owned-decode (shard concurrent Ergo MoE rows on four ranks and two flag lanes)]\n"
      "    [--graph-batch-min-live N (default min(2, max-concurrency);\n"
      "      must be in [1, max-concurrency])]\n"
      "      (the row batch needs max-concurrency * (1 + mtp depth) <= 8)\n"
      "    [--mtp-depth N]  draft tokens per step (1..7; family-specific limits apply)\n"
      "    [--prefill-fp8-per-tensor]  Qwen3.8-27B: prefill GEMMs on cuBLASLt's per-tensor e4m3 kernels\n"
      "      (engine.prefill_fp8_per_tensor; ~2x the prefill rate, +23 GiB, changes greedy output)\n"
      "    [--dflash-model DIR_OR_ID]  DFlash2 block drafter checkpoint: the drafter's world. It\n"
      "      replaces the MTP draft on an MTP template (the draft's own settings go with the switch\n"
      "      unless named; --mtp beside it is a contradiction and refused); past world 1 it runs on\n"
      "      the decode graph\n"
      "    [--no-dflash]  run plain from a drafter template on the decode graph (the A/B knob; add --mtp for the MTP world)\n"
      "    [--no-dflash-verify-graph]  the multi-slot verify as an eager batch (engine.dflash_verify_graph)\n"
      "    [--no-prefill-group]  one cold prompt per prefill walk (engine.prefill_group false)\n"
      "    [--no-l2-prefetch] [--l2-prefetch-form load|lines|touch] [--l2-prefetch-window-mib N]\n"
      "    [--l2-prefetch-boundary-window-mib N] [--l2-prefetch-boundary-rate off|light|medium|full]\n"
      "    [--l2-prefetch-layer-rate off|light|medium|full] [--no-l2-prefetch-merge]  the L2 weight prefetcher (engine.l2_prefetch*)\n"
      "    [--no-dflash-draft-batch]  one block forward per slot (engine.dflash_draft_batch)\n"
      "    [--dflash-depth N]  verify only the first N drafts per step, 0 = the block (engine.dflash_depth)\n"
      "    [--mtp-schedule]  the confidence-scheduled verify depth (DeepSeek-V4.1's\n"
      "      DSpark): a step verifies only the drafts whose prefix survival beats\n"
      "      the value of a verify row; exact\n"
      "      [--mtp-schedule-row-ms X (8)] [--mtp-schedule-base-ms X (28)]\n"
      "      [--mtp-schedule-lambda X (0 = 1/(base+row) tok/ms)]\n"
      "      [--mtp-schedule-min-depth N (1)]\n"
      "      [--mtp-schedule-max-live N (0 = no limit): past N live requests a\n"
      "        step verifies and drafts the minimum depth only]\n"
      "      [--mtp-schedule-sampled-scale X (0.93; 0 = sampled requests verify\n"
      "        the whole block): a sampled request's acceptance as a fraction of\n"
      "        the confidence head's, with argmax drafts (--mtp-draft greedy)]\n"
      "      [--mtp-schedule-drawn: a sampled request with drawn drafts\n"
      "        (--mtp-draft sampled) follows the schedule at that scale]\n"
      "    [--sampling-candidates N (default 128, in [1, 256]): the sampled\n"
      "      pick's per-rank candidate width; narrower falls back more]\n"
      "  memory plan: [--memory-headroom-gib X (default 0)]: what the plan check keeps free\n"
      "  prefix cache (M7): [--prefix-cache-gib X (default 1.5)]: the\n"
      "    snapshot arena per rank (slots = X GiB / one session's state);\n"
      "    [--no-prefix-cache] turns it off; every rank takes rank 0's slot\n"
      "    count from the warm record\n"
      "  admission (M6 6d): [--admission full|grow (default full)]\n"
      "    [--admission-window N (default 256)]: grow reserves prompt + N\n"
      "    tokens, grows at tick top, and sheds the youngest request\n"
      "    (finish_reason length) when the pool runs out; every rank takes\n"
      "    rank 0's policy from the warm record\n"
      "  [--prefill-budget-tokens N (default -1)]: automatic 256-token starting chunks, adjusted\n"
      "    to engine alignment/capacity; 0 disables budgeted prefill\n"
      "  [--prefill-idle-budget-tokens N (default 0)]: larger budget without active decode; 0 uses "
      "the busy budget\n"
      "    with an explicit busy budget, or up to 4096 for automatic grouped prefill\n"
      "  [--decode-gap-target-ms N (1000)] [--first-token-target-ms N (3000)]: adaptive\n"
      "    prefill latency objectives; zero disables a target, both zero select fixed budgets\n"
      "  [--prefill-latency-headroom-pct N (15)] [--prefill-growth-factor N (2)]\n"
      "  [--prefill-cost-recovery-pct N (25)]: controller safety margin, growth and recovery\n"
      "  [--prefill-initial-tokens N (256)]: initial automatic budget, adjusted to engine geometry\n"
      "  [--prefill-early-admission | --no-prefill-early-admission]: let queued\n"
      "    short text join an in-flight prefill (default follows engine mixed-execution support)\n"
      "  [--prefill-sparse-cuts | --no-prefill-sparse-cuts (default off)]: of the message\n"
      "    boundaries, end a prefill chunk only at those a snapshot can be saved at\n"
      "  [--prefix-min-tokens N (default 1024)]: no prefix-cache entry below this position; a\n"
      "    short prompt attaches to what exists but never takes a snapshot slot\n"
      "  [--prefix-head-snapshots | --no-prefix-head-snapshots (default on)]: a cold prompt\n"
      "    also keeps the cut where its opening ends (the tools and the system prompt)\n"
      "  [--prefix-partial-hits | --no-prefix-partial-hits (default on)]: a prompt that parts\n"
      "    from every cached entry before the entry's position opens on the tokens it shares\n"
      "    with the nearest one (families whose cache state is positional only)\n"
      "  [--prefix-shared-read | --no-prefix-shared-read (default off)]: let concurrent text\n"
      "    chats wait for a matching opening snapshot during prefill. Requires head snapshots\n"
      "    and automatic or positive --prefill-budget-tokens\n"
      "  [--prefix-tail-snapshots | --no-prefix-tail-snapshots (default on)]: an answer that\n"
      "    ended on an earlier token of a multi-token step keeps its entry at its last token\n"
      "    (families that can save a slot's state behind its position)\n"
      "  bus (the prefill's bulk all-reduce): [--bulk-pace-gbps X]: sender\n"
      "    pacing per (peer, lane) queue pair (default: derived from the\n"
      "    port rate, port / ((world-1) x lanes) x 0.85; 0 = unpaced)\n"
      "    [--bulk-inflight N (default 4)]: stripes in flight per lane\n"
      "  sampling (defaults from generation_config.json; temperature 0 =\n"
      "  greedy): [--temperature X] [--top-p X] [--top-k N] [--min-p X]\n"
      "    [--repetition-penalty X] [--frequency-penalty X] [--presence-penalty X]\n"
      "    [--seed N (for requests that omit one)]\n"
      "  reasoning (M6 6f): [--reasoning-in-content] folds the ids before\n"
      "    </think> into content instead of reasoning_content\n"
      "  tool history: [--model-call-text | --no-model-call-text (default on)]: a tool call the\n"
      "    model wrote earlier is written into the prompt as the model wrote it when the client\n"
      "    returns the same arguments in another key order or spelling (templates that write\n"
      "    argument text as given)\n"
      "  template defaults: [--default-chat-template-kwargs JSON (default {})]\n"
      "    sets native template kwargs; request kwargs override the same keys\n"
      "  logging: [--stats-interval-s X (default 10; 0 = off)]: one INFO line\n"
      "    per interval with the aggregate prefill and decode throughput,\n"
      "    the live and queued counts, the pool and the prefix cache; the\n"
      "    per-token, per-window and per-cache-decision lines sit at DEBUG\n"
      "    (DGPP_LOG_LEVEL=debug)\n";

  std::string ckpt, model_id, peer, dflash_model;
  bool windowed_kv = false, dflash_attention_mix = false;
  int window_prefix_histories = 0;
  bool dflash_verify_graph = true, dflash_draft_batch = true;
  bool prefill_group = true;  // engine.prefill_group: several cold prompts as one walk
  bool l2_prefetch = true, l2_prefetch_merge = true;  // engine.l2_prefetch*
  std::string l2_prefetch_form = "load", l2_prefetch_full_form = "16x8", l2_prefetch_boundary_rate = "light",
              l2_prefetch_layer_rate = "light";
  int l2_prefetch_window_mib = 12, l2_prefetch_boundary_window_mib = 20;
  int dflash_depth = 0;
  std::string dflash_weights = "checkpoint";  // engine.dflash_weights: checkpoint | fp8
  uint16_t port = 8080, fabric_port = 29970, journal_port = 29971;
  // A peer's metrics listener (rank_metrics.hpp): 0 = off; the address
  // defaults to this rank's node in the config.
  uint16_t metrics_port = 0;
  std::string metrics_bind;
  int64_t kv_capacity = 8192;
  size_t tokenizer_word_cache_entries = 0;
  int64_t http_max_body_bytes = dgpp::serve::kDefaultHttpMaxBodyBytes;
  int sse_ping_interval = dgpp::serve::kDefaultSsePingInterval;
  std::string stream_flush = "pass";
  std::string kv_dtype = "bf16";  // the latent cache's format
  std::string ngram_table = "resident";  // the Qwen n-gram table: resident | mmap
  std::string ngram_table_model;         // the table's shards from another cached snapshot (engine.ngram_table_model)
  std::string engram_source;             // the DeepSeek-V4.1 Engram tables' snapshot (engine.engram_source)
  std::string fp8_head = "gemv";
  bool qwen4_fp8_batch_parity = false;
  std::string draft_head = "exact";         // the MTP draft head's read: exact | screen (engine.draft_head)
  int draft_head_blocks = 32;               // the screen's candidate cap (engine.draft_head_blocks)
  std::string dense_weights = "checkpoint";  // the Qwen dense stack: checkpoint | fp8
  std::string mtp_expert_format = "fp8";    // the Qwen MTP draft experts: fp8 | bf16_fused | bf16 (qwen3_5 MoE)
  std::string bf16_weights = "checkpoint";  // the bf16 decode weights' resident form: checkpoint | bf12 | bf12+bf16
  std::string draft_vocab;                  // the Qwen draft head's vocabulary slice (engine.draft_vocab)
  bool prefill_bf16_partials = false;       // the opt-in prefill levers (engine.prefill_*; 2026-09-30)
  bool prefill_fold_scales = false;
  bool prefill_fp8_gemm = false;
  bool prefill_fp8_experts = false;  // the Qwen4 routed experts' UE8M0 re-encode + block-scaled prefill (opt-in)
  bool prefill_fp8_per_tensor = false;  // the Qwen3.8-27B per-tensor prefill recipe (opt-in)
  std::string prefill_activations = "bf16";  // "native": the checkpoint's activation recipe on prefill rows
  std::string activations = "bf16";  // MiniMax target: every row, including decode
  // Inkling 2's loop guidance (engine.loop_guidance*).
  bool loop_guidance = false;
  float loop_guidance_strength = 0.0f;
  std::string prefill_attention = "bf16", decode_attention = "bf16";
  bool prefill_attention_set = false, decode_attention_set = false;
  std::string expert_gemm = "wide";         // the packed expert GEMM's form and companions (engine.expert_*)
  int expert_gemm_prefetch = 3;
  bool expert_tile_list = true;
  bool expert_gemm_pair = false;
  bool ngram_prestage = true;               // engine.ngram_prestage (Qwen)
  int ngram_cache_keep_mib = 0;
  std::string prefill = "bounded";  // the DeepSeek-V4.1 prefill: bounded | exact
  int dory_loops = 0;                   // engine.dory_loops (Dory1.0-4B; 0 = the checkpoint's)
  std::string dory_kv_cache = "per_loop";  // engine.dory_kv_cache: per_loop | last_loop
  std::string prefill_dense = "auto";  // FP8 grid prefill projections: auto | tile | streaming
  bool prefill_fold_overlap = true;    // the DeepSeek-V4.1 prefill's boundary folds under the other row block's compute
  bool prefill_replicate_attention = false;  // Keep all encoder head shards for TP4 prefill
  bool decode_pdl = true;              // the decode graph's kernel edges programmatic (engine/graph_pdl.hpp)
  std::string prefill_window = "flash";  // the DeepSeek-V4.1 prefill's window attention: flash | scalar
  std::string decode_window = "flash";   // the DeepSeek-V4.1 decode's window attention: flash | scalar
  dgpp::Exl3MoePolicy exl3_moe;
  std::string profiling = "off", l2_prefetch_ffn_rate;
  std::string collective_transport = "write";  // the latency collectives' transport: write | flag | send
  bool ergo_token_owned_decode = false;
  bool ergo_activation_gather = false;  // engine.ergo_activation_gather
  // The opt-in YaRN rope ramp (engine.rope_scaling): absent = the plain
  // table, the default and the behaviour every earlier build had.
  std::optional<dgpp::RopeScaling> rope_scaling;
  std::string embed_sharding = "replicated";  // the full GLM-5.3's embedding: replicated | vocab
  std::string mtp_head = "checkpoint";        // the full GLM-5.3 draft head: checkpoint | fp8
  std::string attention_weights = "checkpoint";  // GLM attention projection policy
  // The DeepSeek-V4.1 index budget (engine.index_topk / candidate_topk_blocks /
  // candidate_block_size): 0 = the checkpoint's.
  int index_topk = 0, candidate_topk_blocks = 0, candidate_block_size = 0;
  int max_concurrency = 8, queue_limit = 64, default_max_tokens = 256, admission_gather_ms = 3;
  dgpp::serve::FileInputConfig file_inputs;
  bool compact_batches = true;
  int graph_batch_min_live = 0;  // 0 = min(2, max_concurrency) (the batch family, 2026-09-07)
  // The sampled pick's candidate width per rank on the graph engines (the
  // planned 128; narrower forces the exact gather fallback more often —
  // the width sweep's knob, scripts/serve_width_sweep.sh).
  int sampling_candidates = dgpp::kSamplingCandidates;
  std::string admission_mode = "full";
  int admission_window = 256;
  int prefill_budget_tokens = -1;
  int prefill_idle_budget_tokens = 0;
  int prefill_chunk_tokens = 0;  // engine.prefill_chunk_tokens: the most prompt tokens one forward takes; 0: the family's own
  bool nemochonk_prefill_checkpoint = false;
  bool nemochonk_prefill_wy = false;
  bool nemochonk_prefill_mxfp8 = false;
  bool decode_attention_runs = true;  // engine.decode_attention_runs: a request's decode rows walk its keys together
  bool expert_parallel = false;  // engine.expert_parallel: whole routed experts per rank (Ergo EP mode)
  int decode_gap_target_ms = dgpp::sched::kDefaultDecodeGapTargetMs;
  int first_token_target_ms = dgpp::sched::kDefaultFirstTokenTargetMs;
  dgpp::sched::PrefillLatencyTuning prefill_latency;
  std::optional<bool> prefill_early_admission_override;
  // The prefix cache's entry policy (2026-09-28): no entry below the floor,
  // and a cold prompt keeps the cut where its opening ends.
  int prefix_min_tokens = 1024;
  bool prefix_head_snapshots = true;
  bool prefill_sparse_cuts = false;
  bool prefix_partial_hits = true;
  bool prefix_shared_read = false;
  bool prefix_tail_snapshots = true;
  int prefix_pin_max_pct = 50;
  // The bulk collective's sender pacing (prefill all-reduces): negative
  // derives the per-QP rate from the port at bus start.
  double bulk_pace_gbps = -1.0;
  int bulk_inflight = -1;
  int max_connections = 64;
  int world = 1, rank = 0, rendezvous_timeout_ms = 120000;
  bool no_eos = false, decode_graph = false, mtp = false;
  bool runtime_adapters = false;
  bool runtime_adapter_verify_weights = false;
  std::string runtime_adapter_path, runtime_adapter_id;
  std::optional<dgpp::adapters::CheckpointIdentity> adapter_base;
  std::optional<dgpp::adapters::Manifest> runtime_manifest;
  int mtp_depth = 1;  // draft tokens per step (needs --mtp; family-specific limit)
  bool no_mtp_cli = false, mtp_depth_cli = false, mtp_schedule_cli = false;  // given on the command line
  bool no_dflash_cli = false, dflash_model_cli = false, mtp_cli = false;
  bool lookup_draft_cli = false, lookup_tail_cli = false, draft_head_cli = false;
  bool mtp_depth_explicit = false;  // named by the flag or the file (else the family's default)
  bool mtp_schedule = false;  // the confidence-scheduled verify depth (needs --mtp)
  double mtp_schedule_row_ms = 8.0;
  double mtp_schedule_base_ms = 28.0;
  double mtp_schedule_lambda = 0.0;  // 0: the reservation rate 1 / (base + row)
  int mtp_schedule_min_depth = 1;
  int mtp_schedule_options = 0;  // engine.mtp_schedule_options: at most this many scheduled depths (0: the budget's count)
  int mtp_schedule_max_live = 0;  // engine.mtp_schedule_max_live: past this many live requests a step verifies and drafts the minimum depth only (0: no limit)
  bool mtp_schedule_per_request = false;  // engine.mtp_schedule_per_request: a batched pass verifies each request's own depth
  bool mtp_schedule_best_option = false;  // engine.mtp_schedule_best_option: the recorded depth of the largest expected gain
  bool mtp_schedule_adapt = true;  // lambda follows the modeled throughput (floored at the configured lambda)
  double mtp_schedule_sampled_scale = 0.93;  // engine.mtp_schedule_sampled_scale
  bool mtp_schedule_drawn = false;  // engine.mtp_schedule_drawn: drawn drafts follow the schedule
  std::string mtp_draft = "auto";  // engine.mtp_draft: auto | sampled | greedy
  double mtp_draft_temperature = 1.0;  // engine.mtp_draft_temperature: the drawn drafts' temperature / the request's
  std::string mtp_verify = "token";  // engine.mtp_verify: token | block
  int dflash_batch_rows = 0;  // engine.dflash_batch_rows: the drafter's batched verify rows budget (0: whole blocks)
  bool lookup_draft = false;  // engine.lookup_draft: fuse strong prompt-history matches into MTP drafts
  int lookup_nmin = 6, lookup_nstrong = 8, lookup_agree = 2;
  int lookup_tail = 0;  // engine.lookup_tail: extra verify rows past the MTP block (0: the block alone)
  double prefix_cache_gib = 1.5;  // M7: the snapshot arena; 0 = off
  double memory_headroom_gib = kMemoryHeadroomGib;  // engine.memory_headroom_gib: free memory the plan check keeps
  // The NVMe cold tier (issue #26): the top-level nvme_cache block of the
  // cluster config; on/off, the capacity and the minimum ride the settings
  // record, the path is each rank's own.
  bool nvme_cache = false;
  std::string nvme_cache_path = "~/dgpp/nvme-cache";
  std::string nvme_cache_required_mount;
  double nvme_cache_gib = 0.0;
  int64_t nvme_cache_min_tokens = 0;
  int64_t nvme_cache_chunk_mib = 64;
  int64_t nvme_cache_max_ops = 4;
  double nvme_cache_reserve_gib = 1.0;
  bool nvme_cache_persist = true;
  std::string nvme_cache_reuse_binding;
  bool nvme_cache_allow_buffered = false;
  int64_t nvme_cache_op_timeout_s = 120;
  std::optional<float> temperature, top_p, min_p, repetition_penalty;
  std::optional<float> frequency_penalty, presence_penalty;
  std::optional<int> top_k;
  std::optional<uint64_t> fixed_seed;
  bool reasoning_in_content = false;
  bool model_call_text = true;
  std::string default_chat_template_kwargs = "{}";
  std::string model_alias;
  double stats_interval_s = 10.0;  // the throughput line's period
  // The cluster config: found first, whatever its position,
  // because the flags after it override what it sets.
  std::string config_path;
  std::string http_bind = "0.0.0.0";
  int config_rank = 0;
  bool memory_plan_only = false;  // --memory-plan: the check alone, then exit
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--config") config_path = argv[i + 1];
    else if (std::string(argv[i]) == "--rank") config_rank = std::atoi(argv[i + 1]);
  }
  if (!config_path.empty()) {
    dgpp::serve::ClusterConfig c;
    try {
      c = dgpp::serve::load_cluster_config(config_path);
    } catch (const std::exception& e) {
      DGPP_LOG_ERROR("{}", e.what());
      return 2;
    }
    model_id = c.model;
    world = c.world();
    rank = config_rank;
    if (rank > 0 && rank < world) peer = c.nodes[0];
    port = static_cast<uint16_t>(c.http_port);
    http_bind = c.http_bind;
    tokenizer_word_cache_entries = c.tokenizer_word_cache_entries;
    http_max_body_bytes = c.http_max_body_bytes;
    sse_ping_interval = c.sse_ping_interval;
    stream_flush = c.stream_flush;
    if (!c.node_env.empty()) {
      if (rank < 0 || rank >= world) {
        DGPP_LOG_ERROR("rank is outside configured nodes");
        return 2;
      }
      for (const auto& [key, value] : c.node_env[rank])
        setenv(key.c_str(), dgpp::serve::expand_home(value).c_str(), 1);
      dgpp::set_log_level_from_env("DGPP_LOG_LEVEL");
    }
    fabric_port = static_cast<uint16_t>(c.fabric_port);
    journal_port = static_cast<uint16_t>(c.journal_port);
    metrics_port = static_cast<uint16_t>(c.metrics_port);
    if (rank >= 0 && rank < world) metrics_bind = c.nodes[rank];
    const dgpp::serve::ClusterConfig::Engine& e = c.engine;
    runtime_adapters = e.runtime_adapters;
    runtime_adapter_verify_weights = e.runtime_adapter_verify_weights;
    runtime_adapter_path = e.runtime_adapter_path;
    max_concurrency = e.max_concurrency;
    kv_capacity = e.kv_capacity;
    kv_dtype = e.kv_dtype;
    ngram_table = e.ngram_table;
    ngram_table_model = e.ngram_table_model;
    engram_source = e.engram_source;
    dense_weights = e.dense_weights;
    fp8_head = e.fp8_head;
    qwen4_fp8_batch_parity = e.qwen4_fp8_batch_parity;
    draft_head = e.draft_head;
    draft_head_blocks = e.draft_head_blocks;
    mtp_expert_format = e.mtp_expert_format;
    bf16_weights = e.bf16_weights;
    draft_vocab = e.draft_vocab;
    prefill_bf16_partials = e.prefill_bf16_partials;
    prefill_fold_scales = e.prefill_fold_scales;
    prefill_fp8_gemm = e.prefill_fp8_gemm;
    prefill_fp8_experts = e.prefill_fp8_experts;
    prefill_fp8_per_tensor = e.prefill_fp8_per_tensor;
    prefill_activations = e.prefill_activations;
    activations = e.activations;
    loop_guidance = e.loop_guidance;
    loop_guidance_strength = static_cast<float>(e.loop_guidance_strength);
    prefill_attention = e.prefill_attention;
    decode_attention = e.decode_attention;
    prefill_attention_set = e.prefill_attention_set;
    decode_attention_set = e.decode_attention_set;
    expert_gemm = e.expert_gemm;
    expert_gemm_prefetch = e.expert_gemm_prefetch;
    expert_tile_list = e.expert_tile_list;
    expert_gemm_pair = e.expert_gemm_pair;
    ngram_prestage = e.ngram_prestage;
    ngram_cache_keep_mib = e.ngram_cache_keep_mib;
    prefill = e.prefill;
    dory_loops = e.dory_loops;
    dory_kv_cache = e.dory_kv_cache;
    prefill_dense = e.prefill_dense;
    prefill_fold_overlap = e.prefill_fold_overlap;
    prefill_replicate_attention = e.prefill_replicate_attention;
    decode_pdl = e.decode_pdl;
    prefill_window = e.prefill_window;
    decode_window = e.decode_window;
    exl3_moe = e.exl3_moe;
    profiling = e.profiling;
    l2_prefetch_ffn_rate = e.l2_prefetch_ffn_rate;
    collective_transport = e.collective_transport;
    ergo_token_owned_decode = e.ergo_token_owned_decode;
    ergo_activation_gather = e.ergo_activation_gather;
    rope_scaling = e.rope_scaling;
    embed_sharding = e.embed_sharding;
    mtp_head = e.mtp_head;
    attention_weights = e.attention_weights;
    index_topk = e.index_topk;
    candidate_topk_blocks = e.candidate_topk_blocks;
    candidate_block_size = e.candidate_block_size;
    default_max_tokens = e.default_max_tokens;
    file_inputs = e.file_inputs;
    queue_limit = e.queue_limit;
    admission_gather_ms = e.admission_gather_ms;
    max_connections = e.max_connections;
    no_eos = e.no_eos;
    decode_graph = e.decode_graph;
    mtp = e.mtp;
    if (dflash_model.empty()) dflash_model = e.dflash_model;  // the flag wins
    windowed_kv = e.windowed_kv;
    window_prefix_histories = e.window_prefix_histories;
    dflash_attention_mix = e.dflash_attention_mix;
    dflash_verify_graph = e.dflash_verify_graph;
    prefill_group = e.prefill_group;
    l2_prefetch = e.l2_prefetch;
    l2_prefetch_form = e.l2_prefetch_form;
    l2_prefetch_full_form = e.l2_prefetch_full_form;
    l2_prefetch_window_mib = e.l2_prefetch_window_mib;
    l2_prefetch_boundary_window_mib = e.l2_prefetch_boundary_window_mib;
    l2_prefetch_boundary_rate = e.l2_prefetch_boundary_rate;
    l2_prefetch_layer_rate = e.l2_prefetch_layer_rate;
    l2_prefetch_merge = e.l2_prefetch_merge;
    dflash_draft_batch = e.dflash_draft_batch;
    dflash_depth = e.dflash_depth;
    dflash_weights = e.dflash_weights;
    mtp_depth = e.mtp_depth;
    mtp_depth_explicit = e.mtp_depth_set;
    mtp_schedule = e.mtp_schedule;
    mtp_schedule_row_ms = e.mtp_schedule_row_ms;
    mtp_schedule_base_ms = e.mtp_schedule_base_ms;
    mtp_schedule_lambda = e.mtp_schedule_lambda;
    mtp_schedule_min_depth = e.mtp_schedule_min_depth;
    mtp_schedule_options = e.mtp_schedule_options;
    mtp_schedule_max_live = e.mtp_schedule_max_live;
    mtp_schedule_per_request = e.mtp_schedule_per_request;
    mtp_schedule_best_option = e.mtp_schedule_best_option;
    mtp_schedule_adapt = e.mtp_schedule_adapt;
    mtp_schedule_sampled_scale = e.mtp_schedule_sampled_scale;
    mtp_schedule_drawn = e.mtp_schedule_drawn;
    mtp_draft = e.mtp_draft;
    mtp_draft_temperature = e.mtp_draft_temperature;
    mtp_verify = e.mtp_verify;
    dflash_batch_rows = e.dflash_batch_rows;
    lookup_draft = e.lookup_draft;
    lookup_nmin = e.lookup_nmin;
    lookup_nstrong = e.lookup_nstrong;
    lookup_agree = e.lookup_agree;
    lookup_tail = e.lookup_tail;
    compact_batches = e.compact_batches;
    graph_batch_min_live = e.graph_batch_min_live;
    sampling_candidates = e.sampling_candidates;
    repetition_penalty = e.repetition_penalty;
    frequency_penalty = e.frequency_penalty;
    presence_penalty = e.presence_penalty;
    prefix_cache_gib = e.prefix_cache_gib;
    memory_headroom_gib = e.memory_headroom_gib;
    nvme_cache = c.nvme_cache.enabled;
    nvme_cache_path = c.nvme_cache.path;
    nvme_cache_required_mount = c.nvme_cache.required_mount;
    nvme_cache_gib = c.nvme_cache.capacity_gib;
    nvme_cache_min_tokens = c.nvme_cache.min_tokens;
    nvme_cache_chunk_mib = c.nvme_cache.chunk_mib;
    nvme_cache_max_ops = c.nvme_cache.max_ops;
    nvme_cache_reserve_gib = c.nvme_cache.reserve_gib;
    nvme_cache_persist = c.nvme_cache.persist;
    nvme_cache_reuse_binding = c.nvme_cache.reuse_binding;
    nvme_cache_allow_buffered = c.nvme_cache.allow_buffered;
    nvme_cache_op_timeout_s = c.nvme_cache.op_timeout_s;
    admission_mode = e.admission;
    admission_window = e.admission_window;
    model_alias = e.model_alias;
    prefill_budget_tokens = e.prefill_budget_tokens;
    prefill_idle_budget_tokens = e.prefill_idle_budget_tokens;
    prefill_chunk_tokens = e.prefill_chunk_tokens;
    nemochonk_prefill_checkpoint = e.nemochonk_prefill_checkpoint;
    nemochonk_prefill_wy = e.nemochonk_prefill_wy;
    nemochonk_prefill_mxfp8 = e.nemochonk_prefill_mxfp8;
    decode_attention_runs = e.decode_attention_runs;
    expert_parallel = e.expert_parallel;
    decode_gap_target_ms = e.decode_gap_target_ms;
    first_token_target_ms = e.first_token_target_ms;
    prefill_latency = e.prefill_latency;
    prefill_early_admission_override = e.prefill_early_admission;
    prefix_min_tokens = e.prefix_min_tokens;
    prefill_sparse_cuts = e.prefill_sparse_cuts;
    prefix_head_snapshots = e.prefix_head_snapshots;
    prefix_partial_hits = e.prefix_partial_hits;
    prefix_shared_read = e.prefix_shared_read;
    prefix_tail_snapshots = e.prefix_tail_snapshots;
    prefix_pin_max_pct = e.prefix_pin_max_pct;
    bulk_pace_gbps = e.bulk_pace_gbps;
    bulk_inflight = e.bulk_inflight;
    rendezvous_timeout_ms = e.rendezvous_timeout_ms;
    stats_interval_s = e.stats_interval_s;
    reasoning_in_content = e.reasoning_in_content;
    model_call_text = e.model_call_text;
    // The resident image cache's directory, unless the environment says.
    if (!c.paths.resident_cache.empty())
      setenv("DGPP_RESIDENT_CACHE_DIR",
             dgpp::serve::expand_home(c.paths.resident_cache).c_str(), 0);
    DGPP_LOG_INFO("config {}: model {}, world {}, rank {}, http :{}, fabric :{}, journal :{}",
                  config_path, model_id, world, rank, port, fabric_port, journal_port);
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto next = [&]() -> std::string {
      require(i + 1 < argc, "missing value for " + a);
      return argv[++i];
    };
    if (a == "--model") model_id = next();
    else if (a == "--model-alias") model_alias = next();
    else if (a == "--checkpoint-dir") ckpt = next();
    else if (a == "--port") port = static_cast<uint16_t>(std::stoi(next()));
    else if (a == "--bind-host") http_bind = next();
    else if (a == "--stream-flush") {
      stream_flush = next();
      if (!dgpp::serve::valid_stream_flush(stream_flush)) {
        DGPP_LOG_ERROR("--stream-flush must be pass or wake");
        return 2;
      }
    } else if (a == "--sse-ping-interval") {
      const std::string value = next();
      const auto [end, error] =
          std::from_chars(value.data(), value.data() + value.size(), sse_ping_interval);
      if (error != std::errc{} || end != value.data() + value.size() ||
          !dgpp::serve::valid_sse_ping_interval(sse_ping_interval)) {
        DGPP_LOG_ERROR(
            "--sse-ping-interval must be -1 (disabled) or an integer in [1, 2147483647] seconds");
        return 2;
      }
    } else if (a == "--http-max-body-bytes") {
      const std::string value = next();
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), http_max_body_bytes);
      if (error != std::errc{} || end != value.data() + value.size() || http_max_body_bytes < 1) {
        DGPP_LOG_ERROR("--http-max-body-bytes must be a positive integer byte count");
        return 2;
      }
    } else if (a == "--kv-capacity")
      kv_capacity = std::stoll(next());
    else if (a == "--kv-dtype") kv_dtype = next();
    else if (a == "--ngram-table") ngram_table = next();
    else if (a == "--ngram-table-model") ngram_table_model = next();
    else if (a == "--engram-source") engram_source = next();
    else if (a == "--dense-weights") dense_weights = next();
    else if (a == "--fp8-head")
      fp8_head = next();
    else if (a == "--qwen4-fp8-batch-parity") qwen4_fp8_batch_parity = true;
    else if (a == "--no-qwen4-fp8-batch-parity") qwen4_fp8_batch_parity = false;
    else if (a == "--draft-head") {
      draft_head = next();
      draft_head_cli = true;
    } else if (a == "--draft-head-blocks") draft_head_blocks = std::stoi(next());
    else if (a == "--mtp-expert-format") mtp_expert_format = next();
    else if (a == "--bf16-weights") bf16_weights = next();
    else if (a == "--draft-vocab") draft_vocab = next();
    else if (a == "--prefill-bf16-partials") prefill_bf16_partials = true;
    else if (a == "--prefill-fold-scales") prefill_fold_scales = true;
    else if (a == "--prefill-fp8-gemm") prefill_fp8_gemm = true;
    else if (a == "--prefill-fp8-experts") prefill_fp8_experts = true;
    else if (a == "--prefill-fp8-per-tensor") prefill_fp8_per_tensor = true;
    else if (a == "--expert-gemm") expert_gemm = next();
    else if (a == "--expert-gemm-prefetch") expert_gemm_prefetch = std::stoi(next());
    else if (a == "--no-expert-tile-list") expert_tile_list = false;
    else if (a == "--expert-gemm-pair") expert_gemm_pair = true;
    else if (a == "--no-ngram-prestage") ngram_prestage = false;
    else if (a == "--prefill") prefill = next();
    else if (a == "--dory-loops") dory_loops = std::stoi(next());
    else if (a == "--dory-kv-cache") dory_kv_cache = next();
    else if (a == "--embed-sharding") embed_sharding = next();
    else if (a == "--mtp-head") mtp_head = next();
    else if (a == "--attention-weights") attention_weights = next();
    else if (a == "--memory-plan") memory_plan_only = true;
    else if (a == "--max-concurrency") max_concurrency = std::stoi(next());
    else if (a == "--queue-limit") queue_limit = std::stoi(next());
    else if (a == "--admission-gather-ms") admission_gather_ms = std::stoi(next());
    else if (a == "--default-max-tokens") default_max_tokens = std::stoi(next());
    else if (a == "--max-connections") max_connections = std::stoi(next());
    else if (a == "--no-eos") no_eos = true;
    else if (a == "--decode-graph") decode_graph = true;
    else if (a == "--ergo-token-owned-decode") ergo_token_owned_decode = true;
    else if (a == "--no-ergo-token-owned-decode") ergo_token_owned_decode = false;
    else if (a == "--ergo-activation-gather") ergo_activation_gather = true;
    else if (a == "--no-ergo-activation-gather") ergo_activation_gather = false;
    else if (a == "--graph-batch-min-live")
      graph_batch_min_live = std::stoi(next());
    else if (a == "--mtp") {
      mtp = true;
      mtp_cli = true;
    } else if (a == "--dflash-model") {
      dflash_model = next();
      dflash_model_cli = true;
    } else if (a == "--no-dflash") {
      // The plain world from a drafter template (the A/B knob): the drafter
      // runs on the eager engine, whose plain world without a drafter would
      // stream its layers (0.65 tok/s measured), so the knob lands on the
      // decode graph — the same resident plain world the MTP templates'
      // --no-mtp gives; --mtp [--mtp-depth N] beside it is the MTP world.
      dflash_model.clear();
      dflash_model_cli = false;  // --no-dflash wins a --dflash-model on the same line
      decode_graph = true;
      no_dflash_cli = true;
    }
    else if (a == "--no-dflash-verify-graph") dflash_verify_graph = false;
    else if (a == "--no-prefill-group") prefill_group = false;
    else if (a == "--no-l2-prefetch") l2_prefetch = false;
    else if (a == "--l2-prefetch-form") l2_prefetch_form = next();
    else if (a == "--l2-prefetch-full-form") l2_prefetch_full_form = next();
    else if (a == "--l2-prefetch-window-mib") l2_prefetch_window_mib = std::stoi(next());
    else if (a == "--l2-prefetch-boundary-window-mib") l2_prefetch_boundary_window_mib = std::stoi(next());
    else if (a == "--l2-prefetch-boundary-rate") l2_prefetch_boundary_rate = next();
    else if (a == "--l2-prefetch-layer-rate") l2_prefetch_layer_rate = next();
    else if (a == "--no-l2-prefetch-merge") l2_prefetch_merge = false;
    else if (a == "--no-dflash-draft-batch") dflash_draft_batch = false;
    else if (a == "--dflash-depth") dflash_depth = std::stoi(next());
    else if (a == "--dflash-weights") dflash_weights = next();
    else if (a == "--no-mtp") {  // the plain T=1 world from an MTP template (the A/B knob)
      mtp = false;
      no_mtp_cli = true;
    }
    else if (a == "--mtp-depth") {
      mtp_depth = std::stoi(next());
      mtp_depth_explicit = true;
      mtp_depth_cli = true;
    }
    else if (a == "--mtp-schedule") {
      mtp_schedule = true;
      mtp_schedule_cli = true;
    }
    else if (a == "--no-mtp-schedule") {  // a fixed verify depth from a scheduled template (the campaign's mode knob)
      mtp_schedule = false;
      mtp_schedule_cli = true;
    }
    else if (a == "--mtp-schedule-row-ms") mtp_schedule_row_ms = std::stod(next());
    else if (a == "--mtp-schedule-base-ms") mtp_schedule_base_ms = std::stod(next());
    else if (a == "--mtp-schedule-lambda") mtp_schedule_lambda = std::stod(next());
    else if (a == "--mtp-schedule-min-depth") mtp_schedule_min_depth = std::stoi(next());
    else if (a == "--mtp-schedule-options") mtp_schedule_options = std::stoi(next());
    else if (a == "--mtp-schedule-max-live") mtp_schedule_max_live = std::stoi(next());
    else if (a == "--mtp-schedule-per-request") mtp_schedule_per_request = true;
    else if (a == "--mtp-schedule-best-option") mtp_schedule_best_option = true;
    else if (a == "--mtp-schedule-adapt") mtp_schedule_adapt = true;
    else if (a == "--mtp-schedule-fixed-lambda") mtp_schedule_adapt = false;
    else if (a == "--mtp-schedule-sampled-scale") mtp_schedule_sampled_scale = std::stod(next());
    else if (a == "--mtp-schedule-drawn") mtp_schedule_drawn = true;
    else if (a == "--mtp-draft") mtp_draft = next();
    else if (a == "--mtp-draft-temperature") mtp_draft_temperature = std::stod(next());
    else if (a == "--mtp-verify") mtp_verify = next();
    else if (a == "--dflash-batch-rows") dflash_batch_rows = std::stoi(next());
    else if (a == "--lookup-draft") {
      lookup_draft = true;
      lookup_draft_cli = true;
    } else if (a == "--no-lookup-draft") {
      lookup_draft = false;
      lookup_draft_cli = true;
    } else if (a == "--lookup-nmin") lookup_nmin = std::stoi(next());
    else if (a == "--lookup-nstrong") lookup_nstrong = std::stoi(next());
    else if (a == "--lookup-agree") lookup_agree = std::stoi(next());
    else if (a == "--lookup-tail") {
      lookup_tail = std::stoi(next());
      lookup_tail_cli = true;
    } else if (a == "--sampling-candidates") sampling_candidates = std::stoi(next());
    else if (a == "--prefix-cache-gib") prefix_cache_gib = std::stod(next());
    else if (a == "--no-prefix-cache") prefix_cache_gib = 0.0;
    else if (a == "--memory-headroom-gib") memory_headroom_gib = std::stod(next());
    else if (a == "--admission") admission_mode = next();
    else if (a == "--admission-window") admission_window = std::stoi(next());
    else if (a == "--prefill-budget-tokens") prefill_budget_tokens = std::stoi(next());
    else if (a == "--prefill-idle-budget-tokens") prefill_idle_budget_tokens = std::stoi(next());
    else if (a == "--prefill-chunk-tokens") prefill_chunk_tokens = std::stoi(next());
    else if (a == "--no-decode-attention-runs") decode_attention_runs = false;
    else if (a == "--expert-parallel") expert_parallel = true;
    else if (a == "--decode-gap-target-ms" || a == "--first-token-target-ms") {
      const std::string value = next();
      int& target = a == "--decode-gap-target-ms" ? decode_gap_target_ms : first_token_target_ms;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), target);
      if (error != std::errc{} || end != value.data() + value.size() ||
          target < 0 || target > dgpp::sched::kMaxLatencyTargetMs) {
        DGPP_LOG_ERROR("{} must be an integer in [0, 3600000] ms", a);
        return 2;
      }
    }
    else if (a == "--prefill-latency-headroom-pct" || a == "--prefill-growth-factor" ||
             a == "--prefill-cost-recovery-pct" || a == "--prefill-initial-tokens") {
      const std::string value = next();
      int& tuning = a == "--prefill-latency-headroom-pct" ? prefill_latency.headroom_pct
          : a == "--prefill-growth-factor" ? prefill_latency.growth_factor
          : a == "--prefill-cost-recovery-pct" ? prefill_latency.recovery_pct : prefill_latency.initial_tokens;
      const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), tuning);
      if (error != std::errc{} || end != value.data() + value.size() || !prefill_latency.valid()) {
        DGPP_LOG_ERROR("Invalid {}: headroom [0,50] percent, growth [2,4], recovery [1,100] percent, initial tokens [1,1073741824]", a);
        return 2;
      }
    }
    else if (a == "--prefill-early-admission") prefill_early_admission_override = true;
    else if (a == "--no-prefill-early-admission") prefill_early_admission_override = false;
    else if (a == "--prefill-sparse-cuts") prefill_sparse_cuts = true;
    else if (a == "--no-prefill-sparse-cuts") prefill_sparse_cuts = false;
    else if (a == "--prefix-min-tokens") prefix_min_tokens = std::stoi(next());
    else if (a == "--prefix-head-snapshots") prefix_head_snapshots = true;
    else if (a == "--no-prefix-head-snapshots") prefix_head_snapshots = false;
    else if (a == "--prefix-partial-hits") prefix_partial_hits = true;
    else if (a == "--no-prefix-partial-hits") prefix_partial_hits = false;
    else if (a == "--prefix-shared-read")
      prefix_shared_read = true;
    else if (a == "--no-prefix-shared-read")
      prefix_shared_read = false;
    else if (a == "--prefix-tail-snapshots") prefix_tail_snapshots = true;
    else if (a == "--no-prefix-tail-snapshots") prefix_tail_snapshots = false;
    else if (a == "--bulk-pace-gbps") bulk_pace_gbps = std::stod(next());
    else if (a == "--bulk-inflight") bulk_inflight = std::stoi(next());
    else if (a == "--world") world = std::stoi(next());
    else if (a == "--rank") rank = std::stoi(next());
    else if (a == "--peer") peer = next();
    else if (a == "--fabric-port")
      fabric_port = static_cast<uint16_t>(std::stoi(next()));
    else if (a == "--journal-port")
      journal_port = static_cast<uint16_t>(std::stoi(next()));
    else if (a == "--metrics-port")
      metrics_port = static_cast<uint16_t>(std::stoi(next()));
    else if (a == "--metrics-bind") metrics_bind = next();
    else if (a == "--rendezvous-timeout-ms")
      rendezvous_timeout_ms = std::stoi(next());
    else if (a == "--temperature") temperature = std::stof(next());
    else if (a == "--top-p") top_p = std::stof(next());
    else if (a == "--top-k") top_k = std::stoi(next());
    else if (a == "--min-p") min_p = std::stof(next());
    else if (a == "--repetition-penalty") repetition_penalty = std::stof(next());
    else if (a == "--frequency-penalty")
      frequency_penalty = std::stof(next());
    else if (a == "--presence-penalty")
      presence_penalty = std::stof(next());
    else if (a == "--seed") fixed_seed = std::stoull(next());
    else if (a == "--reasoning-in-content") reasoning_in_content = true;
    else if (a == "--model-call-text") model_call_text = true;
    else if (a == "--no-model-call-text") model_call_text = false;
    else if (a == "--default-chat-template-kwargs") default_chat_template_kwargs = next();
    else if (a == "--stats-interval-s") stats_interval_s = std::stod(next());
    else if (a == "--config") next();  // applied above, before the flags
    else {
      std::fputs(kUsage, stderr);
      return a == "--help" ? 0 : 1;
    }
  }
  // A model id names a cached snapshot: resolved here for the head (its
  // settings record and the family's defaults below read the checkpoint)
  // and again after the handshake for a peer that takes the id from rank 0.
  std::string resolved_model;
  const auto resolve_model = [&]() -> bool {
    if (model_id.empty() || resolved_model == model_id) return true;
    std::string err;
    const std::string snapshot = dgpp::hf::model_dir(model_id, &err);
    if (snapshot.empty()) {
      DGPP_LOG_ERROR("--model {}: {}", model_id, err);
      return false;
    }
    ckpt = snapshot;
    resolved_model = model_id;
    DGPP_LOG_INFO("model {} -> {}", model_id, snapshot);
    return true;
  };
  if (!model_id.empty() && !resolve_model()) return 1;
  // --no-mtp on a template that sets a draft depth or the scheduled depth
  // (engine.mtp_depth / engine.mtp_schedule): the plain world — the
  // template's MTP settings go with the switch unless the command line
  // itself asked for them (then the checks below refuse the combination).
  // Until 2026-10-02 the template's depth survived the flag and the launch
  // failed with "--mtp-depth N needs --mtp".
  if (no_mtp_cli && !mtp) {
    if (!mtp_depth_cli) {
      mtp_depth = 1;
      mtp_depth_explicit = false;
    }
    if (!mtp_schedule_cli) mtp_schedule = false;
  }
  // --no-dflash on a drafter template that schedules the verify depth
  // (engine.mtp_schedule, the drafter recipes since 2026-10-05): the
  // schedule and its cost model are the drafter's — the plain world, and
  // the MTP world beside it (--mtp --mtp-depth N), run without it unless
  // the command line asked for it.
  if (no_dflash_cli) {
    // An explicit disable wins regardless of the order of the CLI flags.
    dflash_model.clear();
    dflash_model_cli = false;
    if (!mtp_schedule_cli) mtp_schedule = false;
  }
  // --dflash-model on the command line replaces the template's MTP world, as
  // its usage has claimed since the drafter landed (until 2026-10-24 the flag
  // only worked on a template that already set mtp false; on an MTP template
  // it tripped the "not both" refusal below, which is why RadixArk NVFP4
  // carried a second drafter template instead of a knob). The MTP group is the
  // draft it replaces, so it goes with the switch the way --no-mtp's does: the
  // depth, the schedule, the lookup drafts and the tail (the block drafter
  // refuses a tail outright, engine/graph_engine.hpp), and the screened head
  // — unless the command line named them. So an MTP template plus the flag is
  // the drafter world the standalone template carried, setting for setting.
  if (dflash_model_cli && !dflash_model.empty() && !mtp_cli) {
    mtp = false;
    if (!mtp_depth_cli) {
      mtp_depth = 1;
      mtp_depth_explicit = false;
    }
    if (!mtp_schedule_cli) mtp_schedule = false;
    if (!lookup_draft_cli) lookup_draft = false;
    if (!lookup_tail_cli) lookup_tail = 0;
    if (!draft_head_cli) draft_head = "exact";
  }
  // The DFlash2 block drafter (models/dflash2/drafter.hpp): a standalone
  // checkpoint (a directory or a cached HF id) that replaces the MTP
  // draft. World 1 without the decode graph is the eager engine's drafter
  // (the batched verify graph, the stacked redrafts); the graph worlds —
  // the fabric, or one Spark with the decode graph — record the block
  // proposal inside the step (2026-10-04, engine/graph_engine.hpp).
  std::string dflash_dir;
  if (!dflash_model.empty()) {
    if (mtp) {
      DGPP_LOG_ERROR("engine.dflash_model replaces engine.mtp: enable one or the other, not both");
      return 2;
    }
    if (world > 1 && !decode_graph) {
      DGPP_LOG_ERROR("engine.dflash_model past world 1 runs on the decode graph: set engine.decode_graph");
      return 2;
    }
    if (mtp_schedule && dflash_batch_rows > 0) {
      DGPP_LOG_ERROR("engine.mtp_schedule and engine.dflash_batch_rows are exclusive: the schedule sets a step's verify rows");
      return 2;
    }
    if (std::filesystem::is_directory(dflash_model)) {
      dflash_dir = dflash_model;
    } else {
      std::string err;
      dflash_dir = dgpp::hf::model_dir(dflash_model, &err);
      if (dflash_dir.empty()) {
        DGPP_LOG_ERROR("dflash_model {}: {}", dflash_model, err);
        return 1;
      }
    }
    DGPP_LOG_INFO("dflash2 drafter -> {} (verify graph {}, draft batch {}, depth {})", dflash_dir,
                  dflash_verify_graph ? "on" : "off", dflash_draft_batch ? "on" : "off",
                  dflash_depth == 0 ? "block" : std::to_string(dflash_depth));
  }
  // The MTP depth a family defaults (DeepSeek-V4.1's DSpark block verifies
  // five drafts): resolved on every rank before the settings record leaves
  // rank 0, from the checkpoint's architecture alone.
  if (mtp && !mtp_depth_explicit && !ckpt.empty()) {
    const dgpp::ModelArchitecture arch =
        dgpp::detect_architecture_file(ckpt);
    if (arch == dgpp::ModelArchitecture::NemoChonkFlash || arch == dgpp::ModelArchitecture::NemoChonkNano) {
      mtp_depth = 3;
    } else if (arch == dgpp::ModelArchitecture::MinimaxM3) {
      const auto draft =
          dgpp::minimax_dspark_config_file((fs::path(ckpt) / "dspark" / "config.json").string());
      mtp_depth = draft.drafts();
      DGPP_LOG_INFO("serve: --mtp on MiniMax: the DSpark block's {} drafts", mtp_depth);
    } else if (arch == dgpp::ModelArchitecture::Inkling2Loop) {
      const dgpp::Inkling2Config inkling = dgpp::Inkling2Config::from_checkpoint_dir(ckpt);
      if (inkling.draft.present) {
        mtp_depth = inkling.draft.drafts();
        DGPP_LOG_INFO("serve: --mtp on Inkling 2: the draft block's {} drafts", mtp_depth);
      }
    } else if (arch == dgpp::ModelArchitecture::DeepseekV41) {
      mtp_depth = dgpp::Dsv41TextConfig::from_json_file((fs::path(ckpt) / "config.json").string()).dspark_block_size;
      DGPP_LOG_INFO("serve: --mtp without --mtp-depth on DeepSeek-V4.1: the DSpark block's {} drafts", mtp_depth);
    } else if (arch == dgpp::ModelArchitecture::DeepseekV4) {
      mtp_depth = dgpp::Dsv4Config::from_json_file((fs::path(ckpt) / "config.json").string()).dspark_block_size;
      DGPP_LOG_INFO("serve: --mtp without --mtp-depth on DeepSeek-V4: the DSpark block's {} drafts", mtp_depth);
    }
  }
  if (runtime_adapters) {
    try {
      if (runtime_adapter_path.empty())
        throw std::runtime_error(
            "engine.runtime_adapters requires engine.runtime_adapter_path for serving");
      if (dgpp::detect_architecture_file(ckpt) !=
          dgpp::ModelArchitecture::GlmMoeDsa)
        throw std::runtime_error("engine.runtime_adapters currently requires GLM DSA");
      const auto manifest_path = fs::path(runtime_adapter_path) / "dgpp_adapter.json";
      if (fs::file_size(manifest_path) > dgpp::adapters::kMaxManifestBytes)
        throw std::runtime_error("runtime adapter manifest exceeds budget");
      runtime_adapter_id = dgpp::adapters::file_sha256(manifest_path.string());
      rendezvous_timeout_ms = std::max(rendezvous_timeout_ms, 900000);
    } catch (const std::exception& e) {
      DGPP_LOG_ERROR("runtime adapter startup: {}", e.what());
      return 2;
    }
  }
  // Admission remains automatic/on/off through the settings handshake.
  // Resolve it from the constructed engine before publishing the warm record.
  // ---- the fabric's first handshake: the head pushes the
  // world's shape. Rank 0 opens the journal and accepts the full world
  // before building anything; the peers connect (retrying within the
  // rendezvous window) and take the model, the world size, the fabric port
  // and every engine knob from rank 0's settings record — their own flags
  // or file supplied only the bootstrap (rank 0's address, the journal
  // port, this rank) and the local paths. The bus world forms later, after
  // the model build, exactly as before (its connect retries too).
  std::optional<dgpp::serve::JournalWriter> journal;
  std::optional<dgpp::serve::JournalReader> reader;
  const auto make_world_settings = [&] {
    dgpp::serve::WorldSettings ws;
    ws.version = DGPP_VERSION;
    ws.runtime_adapter_id = runtime_adapter_id;
    ws.model = model_id;
    ws.checkpoint = ckpt;
    ws.world = world;
    ws.fabric_port = fabric_port;
    ws.max_concurrency = max_concurrency;
    ws.kv_capacity = kv_capacity;
    ws.kv_dtype = kv_dtype;
    ws.ngram_table = ngram_table;
    ws.dense_weights = dense_weights;
    ws.fp8_head = fp8_head;
    ws.qwen4_fp8_batch_parity = qwen4_fp8_batch_parity;
    ws.draft_head = draft_head;
    ws.draft_head_blocks = draft_head_blocks;
    ws.mtp_expert_format = mtp_expert_format;
    ws.bf16_weights = bf16_weights;
    ws.draft_vocab = draft_vocab;
    ws.prefill_bf16_partials = prefill_bf16_partials;
    ws.prefill_fold_scales = prefill_fold_scales;
    ws.prefill_fp8_gemm = prefill_fp8_gemm;
    ws.prefill_fp8_experts = prefill_fp8_experts;
    ws.prefill_fp8_per_tensor = prefill_fp8_per_tensor;
    ws.prefill_activations = prefill_activations;
    ws.activations = activations;
    ws.loop_guidance = loop_guidance;
    ws.loop_guidance_strength = loop_guidance_strength;
    ws.prefill_attention = prefill_attention;
    ws.decode_attention = decode_attention;
    ws.dflash_model = dflash_model;
    ws.windowed_kv = windowed_kv;
    ws.window_prefix_histories = window_prefix_histories;
    ws.dflash_attention_mix = dflash_attention_mix;
    ws.dflash_verify_graph = dflash_verify_graph;
    ws.prefill_group = prefill_group;
    ws.l2_prefetch = l2_prefetch;
    ws.l2_prefetch_form = l2_prefetch_form;
    ws.l2_prefetch_full_form = l2_prefetch_full_form;
    ws.l2_prefetch_window_mib = l2_prefetch_window_mib;
    ws.l2_prefetch_boundary_window_mib = l2_prefetch_boundary_window_mib;
    ws.l2_prefetch_boundary_rate = l2_prefetch_boundary_rate;
    ws.l2_prefetch_layer_rate = l2_prefetch_layer_rate;
    ws.l2_prefetch_merge = l2_prefetch_merge;
    ws.dflash_draft_batch = dflash_draft_batch;
    ws.dflash_depth = dflash_depth;
    ws.dflash_weights = dflash_weights;
    ws.expert_gemm = expert_gemm;
    ws.expert_gemm_prefetch = expert_gemm_prefetch;
    ws.expert_tile_list = expert_tile_list;
    ws.expert_gemm_pair = expert_gemm_pair;
    ws.ngram_prestage = ngram_prestage;
    ws.ngram_cache_keep_mib = ngram_cache_keep_mib;
    ws.prefill = prefill;
    ws.dory_loops = dory_loops;
    ws.dory_kv_cache = dory_kv_cache;
    ws.prefill_dense = prefill_dense;
    ws.prefill_fold_overlap = prefill_fold_overlap;
    ws.prefill_replicate_attention = prefill_replicate_attention;
    ws.decode_pdl = decode_pdl;
    ws.prefill_window = prefill_window;
    ws.decode_window = decode_window;
    ws.collective_transport = collective_transport;
    ws.ergo_token_owned_decode = ergo_token_owned_decode;
    ws.ergo_activation_gather = ergo_activation_gather;
    ws.rope_scaling = rope_scaling;
    ws.embed_sharding = embed_sharding;
    ws.mtp_head = mtp_head;
    ws.attention_weights = attention_weights;
    ws.index_topk = index_topk;
    ws.candidate_topk_blocks = candidate_topk_blocks;
    ws.candidate_block_size = candidate_block_size;
    ws.default_max_tokens = default_max_tokens;
    ws.queue_limit = queue_limit;
    ws.no_eos = no_eos;
    ws.decode_graph = decode_graph;
    ws.mtp = mtp;
    ws.mtp_depth = mtp_depth;
    ws.mtp_schedule = mtp_schedule;
    ws.mtp_schedule_row_ms = mtp_schedule_row_ms;
    ws.mtp_schedule_base_ms = mtp_schedule_base_ms;
    ws.mtp_schedule_lambda = mtp_schedule_lambda;
    ws.mtp_schedule_min_depth = mtp_schedule_min_depth;
    ws.mtp_schedule_options = mtp_schedule_options;
    ws.mtp_schedule_max_live = mtp_schedule_max_live;
    ws.mtp_schedule_per_request = mtp_schedule_per_request;
    ws.mtp_schedule_best_option = mtp_schedule_best_option;
    ws.mtp_schedule_adapt = mtp_schedule_adapt;
    ws.mtp_schedule_sampled_scale = mtp_schedule_sampled_scale;
    ws.mtp_schedule_drawn = mtp_schedule_drawn;
    ws.mtp_draft = mtp_draft;
    ws.mtp_draft_temperature = mtp_draft_temperature;
    ws.mtp_verify = mtp_verify;
    ws.dflash_batch_rows = dflash_batch_rows;
    ws.lookup_draft = lookup_draft;
    ws.lookup_nmin = lookup_nmin;
    ws.lookup_nstrong = lookup_nstrong;
    ws.lookup_agree = lookup_agree;
    ws.lookup_tail = lookup_tail;
    ws.compact_batches = compact_batches;
    ws.graph_batch_min_live = graph_batch_min_live;
    ws.sampling_candidates = sampling_candidates;
    ws.prefix_cache_gib = prefix_cache_gib;
    ws.memory_headroom_gib = memory_headroom_gib;
    ws.admission = admission_mode;
    ws.admission_window = admission_window;
    ws.prefill_budget_tokens = prefill_budget_tokens;
    ws.prefill_idle_budget_tokens = prefill_idle_budget_tokens;
    ws.prefill_chunk_tokens = prefill_chunk_tokens;
    ws.nemochonk_prefill_checkpoint = nemochonk_prefill_checkpoint;
    ws.nemochonk_prefill_wy = nemochonk_prefill_wy;
    ws.nemochonk_prefill_mxfp8 = nemochonk_prefill_mxfp8;
    ws.decode_attention_runs = decode_attention_runs;
    ws.expert_parallel = expert_parallel;
    ws.exl3_moe = exl3_moe;
    ws.profiling = profiling;
    ws.l2_prefetch_ffn_rate = l2_prefetch_ffn_rate;
    ws.decode_gap_target_ms = decode_gap_target_ms;
    ws.first_token_target_ms = first_token_target_ms;
    ws.prefill_latency = prefill_latency;
    ws.prefill_early_admission = prefill_early_admission_override;
    ws.prefix_min_tokens = prefix_min_tokens;
    ws.prefill_sparse_cuts = prefill_sparse_cuts;
    ws.prefix_head_snapshots = prefix_head_snapshots;
    ws.prefix_partial_hits = prefix_partial_hits;
    ws.prefix_shared_read = prefix_shared_read;
    ws.prefix_tail_snapshots = prefix_tail_snapshots;
    ws.prefix_pin_max_pct = prefix_pin_max_pct;
    ws.bulk_pace_gbps = bulk_pace_gbps;
    ws.bulk_inflight = bulk_inflight;
    ws.rendezvous_timeout_ms = rendezvous_timeout_ms;
    ws.stats_interval_s = stats_interval_s;
    ws.reasoning_in_content = reasoning_in_content;
    ws.nvme_cache = nvme_cache;
    ws.nvme_cache_capacity_gib = nvme_cache ? nvme_cache_gib : 0.0;
    ws.nvme_cache_min_tokens = nvme_cache ? nvme_cache_min_tokens : 0;
    ws.nvme_cache_chunk_mib = nvme_cache_chunk_mib;
    ws.nvme_cache_max_ops = nvme_cache_max_ops;
    ws.nvme_cache_reserve_gib = nvme_cache_reserve_gib;
    ws.nvme_cache_persist = nvme_cache_persist;
    ws.nvme_cache_reuse_binding = nvme_cache_reuse_binding;
    ws.nvme_cache_op_timeout_s = nvme_cache_op_timeout_s;
    return ws;
  };
  const auto canonical = [&] {
    return dgpp::serve::canonical_world_config(make_world_settings(), journal_port);
  };
  // Dory1.0-4B is a one-rank family (the reference refuses
  // tensor_parallel_size != 1; docs/dory_plan.md §2): refuse a world > 1
  // before the journal handshake, so every rank's log names the reason
  // rather than a rendezvous timeout. An unreadable config.json is NOT a
  // refusal here — the checkpoint's own read errors belong to the normal
  // path (serve_startup_test boots a world on an empty directory and
  // expects the capacity-knob refusal, not an abort). DoryFamily's
  // constructor keeps the same check for the paths that reach the build.
  if (!ckpt.empty() && (world > 1 || kv_dtype == "fp8" || prefill_attention_set ||
                        decode_attention_set)) {
    std::optional<dgpp::ModelArchitecture> arch;
    try {
      arch = dgpp::detect_architecture_file(ckpt);
    } catch (const std::exception&) {
    }
    // Resolve before the journal push. Hy4.1 reads the native latent
    // format in all phases, including DFly proposals and verification.
    if (arch == dgpp::ModelArchitecture::Hy41Flash) {
      if ((prefill_attention_set && prefill_attention != kv_dtype) ||
          (decode_attention_set && decode_attention != kv_dtype)) {
        DGPP_LOG_ERROR("Hy4.1-flash requires engine.prefill_attention and engine.decode_attention "
                       "to match engine.kv_dtype={} or be omitted", kv_dtype);
        return 2;
      }
      if (kv_dtype == "fp8") prefill_attention = decode_attention = kv_dtype;
    }
    if (world > 1 && arch == dgpp::ModelArchitecture::Dory) {
      try {
        dgpp::dory_validate_world(world);
      } catch (const std::exception& e) {
        DGPP_LOG_ERROR("{}", e.what());
        return 1;
      }
    }
  }
  if ((world > 1 || rank > 0) && !memory_plan_only) {
    try {
      if (rank == 0) {
        require(world > 1, "--world must be > 1 for a fabric head");
        require(journal_port != fabric_port, "--journal-port must differ from --fabric-port");
        journal.emplace(journal_port);
        DGPP_LOG_INFO("journal: listening on :{} for {} peer(s)",
                      journal->port(), world - 1);
        journal->accept_peers(world, rendezvous_timeout_ms);
        // The row batch's threshold resolves before the push, so the
        // settings record and the effective config print the same value
        // (2026-09-06: `batchmin=0` on one line, `=4` on the next).
        if (graph_batch_min_live == 0)
          graph_batch_min_live = std::min(2, max_concurrency);
        const dgpp::serve::WorldSettings ws = make_world_settings();
        journal->broadcast(dgpp::serve::encode_journal_settings(ws));
        DGPP_LOG_INFO("journal: settings pushed to {} peer(s): {}", world - 1,
                      canonical());
      } else {
        require(!peer.empty(), "ranks > 0 need --peer (rank 0's address) or --config");
        reader.emplace(peer, journal_port, rendezvous_timeout_ms, rank);
        dgpp::serve::WorldSettings ws;
        if (!dgpp::serve::wait_journal_settings(
                &*reader, [rank] { return peer_should_stop(rank); }, &ws,
                DGPP_VERSION)) {
          DGPP_LOG_INFO("rank {}: no settings from rank 0 — exiting", rank);
          return 0;
        }
        const std::string own = canonical();
        if (ws.runtime_adapter_id != runtime_adapter_id)
          throw std::runtime_error("runtime adapter opt-in/content differs across ranks");
        model_id = ws.model;
        if (model_id.empty()) ckpt = ws.checkpoint;
        world = ws.world;
        fabric_port = static_cast<uint16_t>(ws.fabric_port);
        max_concurrency = ws.max_concurrency;
        kv_capacity = ws.kv_capacity;
        kv_dtype = ws.kv_dtype;
        ngram_table = ws.ngram_table;
        dense_weights = ws.dense_weights;
        fp8_head = ws.fp8_head;
        qwen4_fp8_batch_parity = ws.qwen4_fp8_batch_parity;
        draft_head = ws.draft_head;
        draft_head_blocks = ws.draft_head_blocks;
        mtp_expert_format = ws.mtp_expert_format;
        bf16_weights = ws.bf16_weights;
        draft_vocab = ws.draft_vocab;
        prefill_bf16_partials = ws.prefill_bf16_partials;
        prefill_fold_scales = ws.prefill_fold_scales;
        prefill_fp8_gemm = ws.prefill_fp8_gemm;
        prefill_fp8_experts = ws.prefill_fp8_experts;
        prefill_fp8_per_tensor = ws.prefill_fp8_per_tensor;
        activations = ws.activations;
        prefill_activations = ws.prefill_activations;
        loop_guidance = ws.loop_guidance;
        loop_guidance_strength = ws.loop_guidance_strength;
        prefill_attention = ws.prefill_attention;
        decode_attention = ws.decode_attention;
        dflash_model = ws.dflash_model;
        windowed_kv = ws.windowed_kv;
        window_prefix_histories = ws.window_prefix_histories;
        dflash_attention_mix = ws.dflash_attention_mix;
        dflash_verify_graph = ws.dflash_verify_graph;
        prefill_group = ws.prefill_group;
        l2_prefetch = ws.l2_prefetch;
        l2_prefetch_form = ws.l2_prefetch_form;
        l2_prefetch_full_form = ws.l2_prefetch_full_form;
        l2_prefetch_window_mib = ws.l2_prefetch_window_mib;
        l2_prefetch_boundary_window_mib = ws.l2_prefetch_boundary_window_mib;
        l2_prefetch_boundary_rate = ws.l2_prefetch_boundary_rate;
        l2_prefetch_layer_rate = ws.l2_prefetch_layer_rate;
        l2_prefetch_merge = ws.l2_prefetch_merge;
        dflash_draft_batch = ws.dflash_draft_batch;
        dflash_depth = ws.dflash_depth;
        dflash_weights = ws.dflash_weights;
        expert_gemm = ws.expert_gemm;
        expert_gemm_prefetch = ws.expert_gemm_prefetch;
        expert_tile_list = ws.expert_tile_list;
        expert_gemm_pair = ws.expert_gemm_pair;
        ngram_prestage = ws.ngram_prestage;
        ngram_cache_keep_mib = ws.ngram_cache_keep_mib;
        prefill = ws.prefill;
        dory_loops = ws.dory_loops;
        dory_kv_cache = ws.dory_kv_cache;
        prefill_dense = ws.prefill_dense;
        prefill_fold_overlap = ws.prefill_fold_overlap;
        prefill_replicate_attention = ws.prefill_replicate_attention;
        decode_pdl = ws.decode_pdl;
        prefill_window = ws.prefill_window;
        decode_window = ws.decode_window;
        exl3_moe = ws.exl3_moe;
        profiling = ws.profiling;
        l2_prefetch_ffn_rate = ws.l2_prefetch_ffn_rate;
        collective_transport = ws.collective_transport;
        ergo_token_owned_decode = ws.ergo_token_owned_decode;
        ergo_activation_gather = ws.ergo_activation_gather;
        rope_scaling = ws.rope_scaling;
        embed_sharding = ws.embed_sharding;
        mtp_head = ws.mtp_head;
        attention_weights = ws.attention_weights;
        index_topk = ws.index_topk;
        candidate_topk_blocks = ws.candidate_topk_blocks;
        candidate_block_size = ws.candidate_block_size;
        default_max_tokens = ws.default_max_tokens;
        queue_limit = ws.queue_limit;
        no_eos = ws.no_eos;
        decode_graph = ws.decode_graph;
        mtp = ws.mtp;
        mtp_depth = ws.mtp_depth;
        mtp_schedule = ws.mtp_schedule;
        mtp_schedule_row_ms = ws.mtp_schedule_row_ms;
        mtp_schedule_base_ms = ws.mtp_schedule_base_ms;
        mtp_schedule_lambda = ws.mtp_schedule_lambda;
        mtp_schedule_min_depth = ws.mtp_schedule_min_depth;
        mtp_schedule_options = ws.mtp_schedule_options;
        mtp_schedule_max_live = ws.mtp_schedule_max_live;
        mtp_schedule_per_request = ws.mtp_schedule_per_request;
        mtp_schedule_best_option = ws.mtp_schedule_best_option;
        mtp_schedule_adapt = ws.mtp_schedule_adapt;
        mtp_schedule_sampled_scale = ws.mtp_schedule_sampled_scale;
        mtp_schedule_drawn = ws.mtp_schedule_drawn;
        mtp_draft = ws.mtp_draft;
        mtp_draft_temperature = ws.mtp_draft_temperature;
        mtp_verify = ws.mtp_verify;
        dflash_batch_rows = ws.dflash_batch_rows;
        lookup_draft = ws.lookup_draft;
        lookup_nmin = ws.lookup_nmin;
        lookup_nstrong = ws.lookup_nstrong;
        lookup_agree = ws.lookup_agree;
        lookup_tail = ws.lookup_tail;
        compact_batches = ws.compact_batches;
        graph_batch_min_live = ws.graph_batch_min_live;
        sampling_candidates = ws.sampling_candidates;
        prefix_cache_gib = ws.prefix_cache_gib;
        memory_headroom_gib = ws.memory_headroom_gib;
        admission_mode = ws.admission;
        admission_window = ws.admission_window;
        prefill_budget_tokens = ws.prefill_budget_tokens;
        prefill_idle_budget_tokens = ws.prefill_idle_budget_tokens;
        prefill_chunk_tokens = ws.prefill_chunk_tokens;
        nemochonk_prefill_checkpoint = ws.nemochonk_prefill_checkpoint;
        nemochonk_prefill_wy = ws.nemochonk_prefill_wy;
        nemochonk_prefill_mxfp8 = ws.nemochonk_prefill_mxfp8;
        decode_attention_runs = ws.decode_attention_runs;
        expert_parallel = ws.expert_parallel;
        decode_gap_target_ms = ws.decode_gap_target_ms;
        first_token_target_ms = ws.first_token_target_ms;
        prefill_latency = ws.prefill_latency;
        prefill_early_admission_override = ws.prefill_early_admission;
        prefix_min_tokens = ws.prefix_min_tokens;
        prefill_sparse_cuts = ws.prefill_sparse_cuts;
        prefix_head_snapshots = ws.prefix_head_snapshots;
        prefix_partial_hits = ws.prefix_partial_hits;
        prefix_shared_read = ws.prefix_shared_read;
        prefix_tail_snapshots = ws.prefix_tail_snapshots;
        prefix_pin_max_pct = ws.prefix_pin_max_pct;
        bulk_pace_gbps = ws.bulk_pace_gbps;
        bulk_inflight = ws.bulk_inflight;
        rendezvous_timeout_ms = ws.rendezvous_timeout_ms;
        stats_interval_s = ws.stats_interval_s;
        reasoning_in_content = ws.reasoning_in_content;
        nvme_cache = ws.nvme_cache;
        nvme_cache_reuse_binding = ws.nvme_cache_reuse_binding;
        if (nvme_cache) {
          nvme_cache_gib = ws.nvme_cache_capacity_gib;
          nvme_cache_min_tokens = ws.nvme_cache_min_tokens;
          nvme_cache_chunk_mib = ws.nvme_cache_chunk_mib;
          nvme_cache_max_ops = ws.nvme_cache_max_ops;
          nvme_cache_reserve_gib = ws.nvme_cache_reserve_gib;
          nvme_cache_persist = ws.nvme_cache_persist;
          nvme_cache_op_timeout_s = ws.nvme_cache_op_timeout_s;
        }
        const std::string now = canonical();
        if (own != now)
          DGPP_LOG_WARN(
              "rank {}: rank 0's settings override this rank's own — ran: {} ; "
              "runs: {}",
              rank, own, now);
        else
          DGPP_LOG_INFO("rank {}: settings from rank 0: {}", rank, now);
      }
    } catch (const std::exception& e) {
      DGPP_LOG_ERROR("rank {}: the settings handshake failed: {}", rank, e.what());
      return 1;
    }
  }

  if (!model_id.empty() && !resolve_model()) return 1;
  if (ckpt.empty()) {
    std::fputs(kUsage, stderr);
    return 1;
  }
  if (rank == 0) DGPP_LOG_INFO("serve: HTTP stream flush {}", stream_flush);
  if (rank == 0) DGPP_LOG_INFO("serve: SSE ping interval {} s (-1 disables)", sse_ping_interval);
  if (kv_capacity < 1 || max_concurrency < 1 || queue_limit < 1 ||
      default_max_tokens < 1 || max_connections < 1) {
    DGPP_LOG_ERROR("all capacity knobs must be >= 1");
    return 1;
  }
  const std::optional<dgpp::LatentFormat> kv_format_opt =
      dgpp::latent_format_from_string(kv_dtype);
  if (!kv_format_opt) {
    DGPP_LOG_ERROR("--kv-dtype must be bf16, fp8 or fp4, got '{}'", kv_dtype);
    return 2;
  }
  const dgpp::LatentFormat kv_format = *kv_format_opt;
  if (ngram_table != "resident" && ngram_table != "mmap") {
    DGPP_LOG_ERROR("--ngram-table must be resident or mmap, got '{}'", ngram_table);
    return 2;
  }
  // The Qwen n-gram table's residency: set before the plan and the load
  // (both read it; the table's bytes leave the plan under mmap).
  dgpp::QwenLayerStream::set_ngram_table_mmap(ngram_table == "mmap");
  // The table's shards from another cached snapshot (the AutoRound hybrid
  // ships none): resolved like --model, set before the family opens the
  // checkpoint (the loader admits only the table's tensors from it).
  if (!ngram_table_model.empty()) {
    std::string err;
    const std::string dir = dgpp::hf::table_dir(ngram_table_model, &err);
    if (dir.empty()) {
      DGPP_LOG_ERROR("engine.ngram_table_model {}: {}", ngram_table_model, err);
      return 1;
    }
    dgpp::QwenLayerStream::set_ngram_table_dir(dir);
    DGPP_LOG_INFO("n-gram table shards from {} -> {}", ngram_table_model, dir);
  }
  // The DeepSeek-V4.1 Engram tables from another cached snapshot (the EXL3
  // pack ships none): resolved like --model, set before the family opens
  // the checkpoint (the loader admits only the table tensors from it; the
  // Engram sidecar falls back to it). The family check below refuses the
  // key for any other family.
  if (!engram_source.empty()) {
    std::string err;
    const std::string dir = dgpp::hf::table_dir(engram_source, &err);
    if (dir.empty()) {
      DGPP_LOG_ERROR("engine.engram_source {}: {}", engram_source, err);
      return 1;
    }
    dgpp::Dsv41LayerStream::set_engram_source_dir(dir);
    DGPP_LOG_INFO("Engram table shards from {} -> {}", engram_source, dir);
  }
  if (fp8_head != "gemv" && fp8_head != "mma") {
    DGPP_LOG_ERROR("engine.fp8_head (--fp8-head) must be gemv or mma, got '{}'", fp8_head);
    return 1;
  }
  if (dense_weights != "checkpoint" && dense_weights != "fp8") {
    DGPP_LOG_ERROR("--dense-weights must be checkpoint or fp8, got '{}'", dense_weights);
    return 2;
  }
  if (fp8_head == "mma" && dense_weights != "fp8") {
    DGPP_LOG_ERROR("engine.fp8_head mma requires engine.dense_weights fp8");
    return 1;
  }
  if (qwen4_fp8_batch_parity) {
    if (world != 1 || dense_weights != "fp8") {
      DGPP_LOG_ERROR("engine.qwen4_fp8_batch_parity requires world_size 1 and engine.dense_weights fp8");
      return 1;
    }
    // Keep short prompts whole when they arrive during another prefill.
    if (!prefill_early_admission_override.has_value()) prefill_early_admission_override = false;
  }
  if (draft_head != "exact" && draft_head != "screen") {
    DGPP_LOG_ERROR("engine.draft_head (--draft-head) must be exact or screen, got '{}'", draft_head);
    return 1;
  }
  if (draft_head_blocks < 1 || draft_head_blocks > dgpp::kHeadScreenMaxBlocks) {
    DGPP_LOG_ERROR("engine.draft_head_blocks (--draft-head-blocks) must be in [1, {}], got {}",
                   dgpp::kHeadScreenMaxBlocks, draft_head_blocks);
    return 1;
  }
  dgpp::Bf16Residency bf16_mode = dgpp::Bf16Residency::Checkpoint;
  if (!dgpp::parse_bf16_residency(bf16_weights, &bf16_mode)) {
    DGPP_LOG_ERROR("--bf16-weights must be checkpoint, bf12 or bf12+bf16, got '{}'", bf16_weights);
    return 2;
  }
  // The bf16 decode weights' resident form: set before the plan and the
  // build (the loaders lay layers out by it, the plan counts by it, every
  // family's model packs by it).
  dgpp::set_bf16_residency(bf16_mode);
  if (dflash_batch_rows < 0) {
    DGPP_LOG_ERROR("--dflash-batch-rows must be >= 0, got {}", dflash_batch_rows);
    return 2;
  }
  if (mtp_verify != "token" && mtp_verify != "block") {
    DGPP_LOG_ERROR("--mtp-verify must be token or block, got '{}'", mtp_verify);
    return 2;
  }
  if (!(mtp_draft_temperature > 0.0 && mtp_draft_temperature <= 4.0)) {
    DGPP_LOG_ERROR("--mtp-draft-temperature must be in (0, 4], got {}", mtp_draft_temperature);
    return 2;
  }
  if (mtp_draft != "auto" && mtp_draft != "sampled" && mtp_draft != "greedy") {
    DGPP_LOG_ERROR("--mtp-draft must be auto, sampled or greedy, got '{}'", mtp_draft);
    return 1;
  }
  if (lookup_tail < 0) {
    DGPP_LOG_ERROR("--lookup-tail must be >= 0, got {}", lookup_tail);
    return 2;
  }
  if (!(lookup_nmin >= 1 && lookup_nstrong >= lookup_nmin && lookup_agree >= 0)) {
    DGPP_LOG_ERROR("--lookup thresholds must satisfy 1 <= --lookup-nmin <= --lookup-nstrong, got {}/{}/{}",
                   lookup_nmin, lookup_nstrong, lookup_agree);
    return 2;
  }
  if (prefill != "bounded" && prefill != "exact") {
    DGPP_LOG_ERROR("--prefill must be bounded or exact, got '{}'", prefill);
    return 2;
  }
  // The DeepSeek-V4.1 prefill mode: every model built from here on takes it.
  dgpp::Dsv41Model::set_default_prefill_bounded(prefill == "bounded");
  dgpp::Dsv41Model::set_default_prefill_dense_tile(prefill_dense != "streaming");
  dgpp::QwenModel::set_default_prefill_dense_tile(prefill_dense == "tile");
  dgpp::Dsv41Model::set_default_prefill_fold_overlap(prefill_fold_overlap);
  dgpp::Dsv41Model::set_default_prefill_replicate_attention(prefill_replicate_attention);
  dgpp::Dsv41Model::set_default_prefill_window_flash(prefill_window == "flash");
  dgpp::Dsv41Model::set_default_decode_window_flash(decode_window == "flash");
  dgpp::QwenLayerStream::set_dense_weights_fp8(dense_weights == "fp8");
  {
    // The L2 weight prefetcher's settings, before any model builds its prefetcher.
    if (l2_prefetch_window_mib < 1 || l2_prefetch_window_mib > 64 || l2_prefetch_boundary_window_mib < 0 ||
        l2_prefetch_boundary_window_mib > 64) {
      DGPP_LOG_ERROR("--l2-prefetch-window-mib must be 1..64 and --l2-prefetch-boundary-window-mib 0..64 (got {}, {})",
                     l2_prefetch_window_mib, l2_prefetch_boundary_window_mib);
      return 2;
    }
    dgpp::L2PrefetchSettings l2;
    l2.enabled = l2_prefetch;
    l2.merge = l2_prefetch_merge;

    l2.window_bytes = static_cast<size_t>(l2_prefetch_window_mib) << 20;
    l2.boundary_window_bytes = static_cast<size_t>(l2_prefetch_boundary_window_mib) << 20;
    try {
      l2.form = dgpp::l2_prefetch_form(l2_prefetch_form);
      l2.full_form = dgpp::l2_prefetch_full_form(l2_prefetch_full_form);
      l2.boundary_rate = dgpp::l2_prefetch_rate(l2_prefetch_boundary_rate);
      if (!l2_prefetch_ffn_rate.empty()) l2.ffn_rate = dgpp::l2_prefetch_rate(l2_prefetch_ffn_rate);
      l2.layer_rate = dgpp::l2_prefetch_rate(l2_prefetch_layer_rate);
      dgpp::l2_prefetch_configure(l2);
    } catch (const std::exception& e) {
      DGPP_LOG_ERROR("engine.l2_prefetch*: {}", e.what());
      return 2;
    }
  }
  // The opt-in prefill levers (2026-09-30): each default off, never
  // bitwise the default chain; a deployment turns one on in its config.
  if (prefill_fp8_gemm && dense_weights != "fp8") {
    DGPP_LOG_ERROR("engine.prefill_fp8_gemm requires engine.dense_weights fp8");
    return 2;
  }
  // The packed expert GEMM's form and companions (engine.expert_*,
  // engine.ngram_prestage): deployment settings, never environment switches.
  const int expert_form = dgpp::packq_gemm_form_index(expert_gemm);
  if (expert_form < 0) {
    DGPP_LOG_ERROR("engine.expert_gemm must be wide, wide3, wide4, wide4r or narrow, got '{}'", expert_gemm);
    return 2;
  }
  if (expert_gemm_prefetch < 0 || expert_gemm_prefetch > 16) {
    DGPP_LOG_ERROR("engine.expert_gemm_prefetch must be 0..16, got {}", expert_gemm_prefetch);
    return 2;
  }
  dgpp::packq_gemm_set_form(expert_form);
  dgpp::packq_gemm_set_prefetch(expert_gemm_prefetch);
  dgpp::MoeLayer::set_prefill_options(prefill_bf16_partials, prefill_fold_scales, expert_tile_list,
                                         expert_gemm_pair);
  dgpp::QwenLayerStream::set_prefill_fp8_gemm(prefill_fp8_gemm);
  // The Qwen4 routed experts' UE8M0 re-encode (2026-12-08): the loader's
  // resident form and the prefill chain's routed kernels follow it; the
  // memory plan reads it too. Set before the stream is built.
  dgpp::QwenLayerStream::set_prefill_fp8_experts(prefill_fp8_experts);
  // The Qwen3.8-27B family's two opt-in FP8 levers beyond its checkpoint
  // (both read by its memory plan and its constructor): the per-tensor
  // prefill recipe and the BF16 lm head requantized to block FP8.
  dgpp::Qwen35Model::set_prefill_fp8_per_tensor(prefill_fp8_per_tensor);
  dgpp::Qwen35Model::set_dense_weights_fp8(dense_weights == "fp8");
  // The checkpoint's activation recipe on prefill rows (engine.prefill_activations).
  dgpp::Qwen35Model::set_native_activations(prefill_activations == "native");
  dgpp::Dsv41Model::set_default_prefill_act_native(prefill_activations == "native");
  // The prefill attention's arithmetic on the fp8 pool (engine.prefill_attention).
  dgpp::Qwen35Model::set_fp8_attention(prefill_attention == "fp8");
  dgpp::QwenModel::set_native_attention(prefill_attention == "fp8", decode_attention == "fp8");
  // The Dory1.0-4B loop (engine.dory_loops, engine.dory_kv_cache; plan D1,
  // D2): statics applied before the memory plan and the model build. The
  // exact defaults: the checkpoint's n_recurrent_loops, per_loop.
  if (dory_loops < 0) {
    DGPP_LOG_ERROR("--dory-loops must be a positive integer, got {}", dory_loops);
    return 2;
  }
  try {
    if (dory_loops > 0) dgpp::DoryModel::set_recurrent_loops(dory_loops);
    dgpp::DoryModel::set_kv_policy(dgpp::DoryModel::parse_kv_policy(dory_kv_cache));
  } catch (const std::invalid_argument& e) {
    DGPP_LOG_ERROR("{}", e.what());
    return 2;
  }
  if (dflash_weights != "checkpoint" && dflash_weights != "fp8") {
    DGPP_LOG_ERROR("--dflash-weights must be checkpoint or fp8, got '{}'", dflash_weights);
    return 2;
  }
  dgpp::Qwen35Model::set_dflash2_weights_fp8(dflash_weights == "fp8");
  dgpp::QwenModel::set_dflash2_weights_fp8(dflash_weights == "fp8");
  if (dflash_depth < 0 || dflash_depth > 7) {
    DGPP_LOG_ERROR("engine.dflash_depth (--dflash-depth) must be in [0, 7], got {}", dflash_depth);
    return 2;
  }
  dgpp::Qwen35Model::set_dflash_options(dflash_verify_graph, dflash_draft_batch, dflash_depth);
  dgpp::GlmDsaModel::set_dflash_options(dflash_verify_graph, dflash_draft_batch, dflash_depth);
  dgpp::QwenModel::set_dflash_options(dflash_verify_graph, dflash_draft_batch, dflash_depth);
  if (prefill_fp8_per_tensor)
    DGPP_LOG_INFO("serve: engine.prefill_fp8_per_tensor on — prefill GEMMs on per-tensor e4m3 (not transcript-preserving)");
  dgpp::QwenLayerStream::set_ngram_prestage(ngram_prestage);
  dgpp::set_ngram_cache_keep_bytes(static_cast<uint64_t>(ngram_cache_keep_mib) << 20);
  dgpp::Dsv41EngramLayer::set_prestage(ngram_prestage);  // the DeepSeek-V4.1 Engram tables' chunk-ahead staging
  if (expert_gemm != "wide" || expert_gemm_prefetch != 3 || !expert_tile_list || expert_gemm_pair || !ngram_prestage)
    DGPP_LOG_INFO("expert GEMM settings: form={} prefetch={} tile_list={} pair={} ngram_prestage={}", expert_gemm,
                  expert_gemm_prefetch, expert_tile_list ? 1 : 0, expert_gemm_pair ? 1 : 0, ngram_prestage ? 1 : 0);
  if (prefill_bf16_partials || prefill_fold_scales || prefill_fp8_gemm || prefill_fp8_experts)
    DGPP_LOG_INFO("prefill levers on (not bitwise the default chain): bf16_partials={} fold_scales={} fp8_gemm={} "
                  "fp8_experts={}",
                  prefill_bf16_partials ? 1 : 0, prefill_fold_scales ? 1 : 0, prefill_fp8_gemm ? 1 : 0,
                  prefill_fp8_experts ? 1 : 0);
  if (!draft_vocab.empty()) {
    std::string err;
    if (!dgpp::QwenLayerStream::set_draft_vocab(draft_vocab, &err)) {
      DGPP_LOG_ERROR("engine.draft_vocab {}: {}", draft_vocab, err);
      return 1;
    }
  }
  if (mtp_expert_format != "fp8" && mtp_expert_format != "bf16_fused" &&
      mtp_expert_format != "bf16") {
    DGPP_LOG_ERROR("--mtp-expert-format must be fp8, bf16_fused or bf16 (qwen3_5 MoE draft), got '{}'",
                   mtp_expert_format);
    return 2;
  }
  // The RadixArk fusion flag: set before the plan and the load (both read it
  // through QwenLayerStream::mtp_experts_bf16_fused and loader_format()).
  // The qwen3_5 MoE draft flag rides beside it (per-expert BF16 encoded to
  // block FP8 at load when "bf16").
  dgpp::QwenLayerStream::set_mtp_expert_format(mtp_expert_format == "bf16_fused");
  dgpp::Qwen35LayerStream::set_mtp_expert_format(mtp_expert_format);
  // The draft head's screen (engine.draft_head; kernels/draft_head.hpp): a
  // process-wide setting every family reads at construction (its memory
  // plan too) — the decode drafts' head reads through the 2-bit copy.
  dgpp::draft_head_configure(dgpp::DraftHeadSettings{draft_head == "screen" ? draft_head_blocks : 0});
  if (draft_head == "screen")
    DGPP_LOG_INFO("draft head: screen (2-bit rotated copy, cap {} blocks of 128 rows; kernels/head_screen.hpp)",
                  draft_head_blocks);
  if (embed_sharding != "replicated" && embed_sharding != "vocab") {
    DGPP_LOG_ERROR("--embed-sharding must be replicated or vocab, got '{}'", embed_sharding);
    return 2;
  }
  // The full GLM-5.3's embedding rows: set before the plan and the load
  // (both read it; the other families keep their tables whole).
  dgpp::GlmDsaLayerStream::set_embed_vocab_sharded(embed_sharding == "vocab");
  dgpp::Dsv41LayerStream::set_embed_vocab_sharded(embed_sharding == "vocab");
  dgpp::Dsv4LayerStream::set_embed_vocab_sharded(embed_sharding == "vocab");
  if (mtp_head != "checkpoint" && mtp_head != "fp8") {
    DGPP_LOG_ERROR("--mtp-head must be checkpoint or fp8, got '{}'", mtp_head);
    return 2;
  }
  // The full GLM-5.3 draft head's form: set before the plan and the load
  // (the loader encodes the FP8 copy beside the head's rows).
  dgpp::GlmDsaLayerStream::set_mtp_head_fp8(mtp_head == "fp8");
  if (attention_weights != "checkpoint" && attention_weights != "int4" &&
      attention_weights != "glm54-split" && attention_weights != "glm54-o4" &&
      attention_weights != "glm54-split-o4" && attention_weights != "glm54-split-o5" &&
      attention_weights != "glm54-split-o6") {
    DGPP_LOG_ERROR("invalid --attention-weights mode, got '{}'", attention_weights);
    return 2;
  }
  dgpp::GlmDsaLayerStream::set_attention_weights_int4(attention_weights == "int4");
  if (world > 1) {
    require(rank >= 0 && rank < world, "--rank outside --world");
    require(!peer.empty() || rank == 0,
            "ranks > 0 need --peer (rank 0's fabric IP)");
    require(journal_port != fabric_port,
            "--journal-port must differ from --fabric-port");
  }
  if (mtp && !decode_graph) {
    DGPP_LOG_ERROR("--mtp currently requires --decode-graph");
    return 1;
  }
  // The graph world: the fabric, or a world of one with the
  // decode graph — the resident model, the graph engine and MTP on a single
  // Spark over a bus whose collectives are the identity. Without the graph
  // a world of one streams the layers through the eager engine (below).
  const bool graph_world = world > 1 || decode_graph;
  if (max_concurrency > dgpp::kPickMaxRequests) {
    DGPP_LOG_ERROR("--max-concurrency must be at most {} request slots (got {})",
                   dgpp::kPickMaxRequests, max_concurrency);
    return 1;
  }
  // Validate sampling and admission options before constructing the model.
  // The graph batch threshold is resolved below from the configured slots.
  if (sampling_candidates < 1 || sampling_candidates > dgpp::kSampleMaxCandidates) {
    DGPP_LOG_ERROR("--sampling-candidates must be in [1, {}], got {}",
                   dgpp::kSampleMaxCandidates, sampling_candidates);
    return 2;
  }
  if (admission_mode != "full" && admission_mode != "grow") {
    DGPP_LOG_ERROR("--admission must be full or grow, got '{}'", admission_mode);
    return 2;
  }
  try {
    const auto defaults = dgpp::minijson::parse(default_chat_template_kwargs);
    if (!defaults.root.is_object() ||
        default_chat_template_kwargs.find_first_not_of(" \t\r\n", defaults.consumed) !=
            std::string::npos)
      throw std::invalid_argument("expected a JSON object");
  } catch (const std::exception& e) {
    DGPP_LOG_ERROR("--default-chat-template-kwargs: {}", e.what());
    return 2;
  }
  if (admission_window < 1) {
    DGPP_LOG_ERROR("--admission-window must be at least 1, got {}", admission_window);
    return 2;
  }
  if (prefix_cache_gib < 0.0) {
    DGPP_LOG_ERROR("--prefix-cache-gib must be >= 0, got {}", prefix_cache_gib);
    return 2;
  }
  if (!(memory_headroom_gib >= 0.0 && memory_headroom_gib <= 64.0)) {
    DGPP_LOG_ERROR("--memory-headroom-gib must be from 0 to 64, got {}", memory_headroom_gib);
    return 2;
  }
  if (nvme_cache && !(nvme_cache_gib > 0.0)) {
    DGPP_LOG_ERROR("nvme_cache.capacity_gib must be positive when the NVMe cache is enabled (got {})",
                   nvme_cache_gib);
    return 2;
  }
  if (!nvme_cache_reuse_binding.empty() && (!nvme_cache || !nvme_cache_persist)) {
    DGPP_LOG_ERROR("nvme_cache.reuse_binding requires enabled and persist to be true");
    return 2;
  }
  if (nvme_cache && !(prefix_cache_gib > 0.0)) {
    DGPP_LOG_ERROR("nvme_cache.enabled needs the prefix cache (engine.prefix_cache_gib > 0): the tier holds "
                   "what the arena evicts");
    return 2;
  }
  if (nvme_cache && nvme_cache_min_tokens < 0) {
    DGPP_LOG_ERROR("nvme_cache.min_tokens must be >= 0, got {}", nvme_cache_min_tokens);
    return 2;
  }
  if (nvme_cache && (nvme_cache_op_timeout_s < 0 || nvme_cache_op_timeout_s > 86400)) {
    DGPP_LOG_ERROR("nvme_cache.op_timeout_s must be in [0, 86400], got {}", nvme_cache_op_timeout_s);
    return 2;
  }
  if (prefix_pin_max_pct < 0 || prefix_pin_max_pct > 100) {
    DGPP_LOG_ERROR("engine.prefix_pin_max_pct must be in [0, 100], got {}", prefix_pin_max_pct);
    return 2;
  }
  if (!(stats_interval_s >= 0.0)) {
    DGPP_LOG_ERROR("--stats-interval-s must be >= 0, got {}", stats_interval_s);
    return 2;
  }
  if (mtp_schedule && !((mtp || !dflash_model.empty()) && decode_graph)) {
    DGPP_LOG_ERROR("--mtp-schedule needs --decode-graph with --mtp or a DFlash2 drafter (the scheduled verify depth is a graph-engine feature)");
    return 2;
  }
  // min_depth's ceiling is the draft width: mtp_depth for the MTP draft;
  // with a DFlash2 drafter the block's drafts, known once the drafter's
  // config is read (the graph engine's configure_verify_schedule refuses a
  // min_depth past it).
  if (mtp_schedule && (!(mtp_schedule_row_ms > 0.0) || mtp_schedule_base_ms < 0.0 || mtp_schedule_lambda < 0.0 ||
                       mtp_schedule_min_depth < 0 || (dflash_model.empty() && mtp_schedule_min_depth > mtp_depth) ||
                       mtp_schedule_options < 0 || mtp_schedule_options > 6 ||
                       mtp_schedule_max_live < 0 || mtp_schedule_max_live > 64)) {
    DGPP_LOG_ERROR("--mtp-schedule: row_ms > 0, base_ms >= 0, lambda >= 0, min_depth in [0, the draft width], options in [0, 6] and max_live in [0, 64] (got {}, {}, {}, {}, {}, {})",
                   mtp_schedule_row_ms, mtp_schedule_base_ms, mtp_schedule_lambda, mtp_schedule_min_depth, mtp_schedule_options,
                   mtp_schedule_max_live);
    return 2;
  }
  if (!(mtp_schedule_sampled_scale >= 0.0 && mtp_schedule_sampled_scale <= 1.0)) {
    DGPP_LOG_ERROR("--mtp-schedule-sampled-scale must be in [0, 1], got {}", mtp_schedule_sampled_scale);
    return 2;
  }
  if (mtp_depth < 1 || mtp_depth > 7) {
    DGPP_LOG_ERROR("--mtp-depth must be in [1, 7], got {}", mtp_depth);
    return 2;
  }
  if (!mtp && mtp_depth != 1) {
    DGPP_LOG_ERROR("--mtp-depth {} needs --mtp", mtp_depth);
    return 2;
  }
  if (graph_batch_min_live == 0) {
    // The batch family: the smallest batch that covers the
    // live slots replays, so two live requests pay four rows — the
    // crossover moves from four to two.
    graph_batch_min_live = std::min(2, max_concurrency);
  } else if (graph_batch_min_live < 1 ||
             graph_batch_min_live > max_concurrency) {
    DGPP_LOG_ERROR(
        "--graph-batch-min-live must be in [1, --max-concurrency] (got {} "
        "with {} slot(s))",
        graph_batch_min_live, max_concurrency);
    return 1;
  }
  if (prefill_budget_tokens < -1 || prefill_budget_tokens > (1 << 30)) {
    DGPP_LOG_ERROR("--prefill-budget-tokens must be -1 (automatic) or in [0, 1073741824]");
    return 1;
  }
  if (prefix_shared_read && (!prefix_head_snapshots || prefill_budget_tokens == 0)) {
    DGPP_LOG_ERROR("--prefix-shared-read needs --prefix-head-snapshots and a prefill budget");
    return 1;
  }

  if (decode_gap_target_ms < 0 || decode_gap_target_ms > dgpp::sched::kMaxLatencyTargetMs ||
      first_token_target_ms < 0 || first_token_target_ms > dgpp::sched::kMaxLatencyTargetMs) {
    DGPP_LOG_ERROR("Latency targets must be in [0, 3600000] ms; zero disables that target");
    return 2;
  }
  if (prefill_idle_budget_tokens < 0 || prefill_idle_budget_tokens > (1 << 30) ||
      (prefill_idle_budget_tokens > 0 &&
       (prefill_budget_tokens == 0 || prefill_idle_budget_tokens < prefill_budget_tokens))) {
    DGPP_LOG_ERROR("--prefill-idle-budget-tokens must be 0 or at least the enabled busy budget, at most 1073741824");
    return 1;
  }
  if (prefix_min_tokens < 0 || prefix_min_tokens > (1 << 30)) {
    DGPP_LOG_ERROR("--prefix-min-tokens must be in [0, 1073741824]");
    return 1;
  }

  // The effective configuration: what this rank runs after the
  // config, the flags and (on a peer) rank 0's settings — canonicalized and
  // digested; rank 0 puts the digest on the warm record and every peer
  // compares its own before it serves. With the settings pushed by the head
  // the digests agree by construction; the check stays as the assertion
  // that they did. Rank-0-only knobs (the HTTP port, the connection cap,
  // the sampling defaults) are left out.
  if (runtime_adapters &&
      ((kv_dtype != "bf16" && kv_dtype != "fp8") ||
       (bf16_weights != "checkpoint" && bf16_weights != "bf12") ||
       attention_weights != "checkpoint" || !dflash_model.empty() || nvme_cache || lookup_draft ||
       prefill_bf16_partials || prefill_fold_scales || expert_gemm != "wide" ||
       expert_gemm_prefetch != 3 || !expert_tile_list || expert_gemm_pair ||
       collective_transport != "write")) {
    DGPP_LOG_ERROR(
        "engine.runtime_adapters requires BF16/FP8 KV, checkpoint/BF12 weights, checkpoint "
        "attention, no external/lookup drafts or NVMe cache, and the default "
        "expert/prefill/transport recipe");
    return 2;
  }
  const std::string effective_config = canonical();
  const std::string config_digest = dgpp::serve::config_digest(effective_config);
  DGPP_LOG_INFO("config: {} (digest {})", effective_config, config_digest);

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  dgpp::serve::ShutdownWatchdog shutdown_watchdog(g_stop_requested);

  try {
    // Registration precedes prepare_serving_process(), which pins the host
    // working set after the bus is up. Prepare its limit before CUDA too,
    // including when DGPP_MLOCK=off skips that later optional pin.
    DGPP_LOG_DEBUG("serve: rank {} memlock before preparation: {}", rank, dgpp::memlock_status());
    std::string memlock_error;
    if (!dgpp::raise_memlock_soft_limit(&memlock_error))
      DGPP_LOG_WARN("serve: rank {} {}", rank, memlock_error);
    DGPP_LOG_DEBUG("serve: rank {} memlock after preparation: {}", rank, dgpp::memlock_status());
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      DGPP_LOG_ERROR("no CUDA device visible");
      return 1;
    }

    const auto t_boot = std::chrono::steady_clock::now();
    // The family from config.json's architecture (loaders/architecture.hpp):
    // everything below the engine interface comes from it.
    dgpp::Inkling2LoopOptions loop_options;
    loop_options.guidance = loop_guidance;
    loop_options.strength = loop_guidance_strength;
    std::unique_ptr<ServeFamily> family =
        make_family(ckpt, model_id, world, kv_format, rope_scaling, fp8_head == "mma", index_topk, candidate_topk_blocks,
                    candidate_block_size, activations, loop_options);
    if (window_prefix_histories && (!windowed_kv || nvme_cache || !prefix_cache_gib))
      throw std::invalid_argument("engine.window_prefix_histories requires windowed_kv and an in-memory prefix cache");
    if (windowed_kv) {
      auto* ink = dynamic_cast<Inkling2Family*>(family.get());
      if (!ink) throw std::invalid_argument("engine.windowed_kv currently requires Inkling 2");
      ink->cfg.windowed_kv = true;
    }
    if (qwen4_fp8_batch_parity) {
      auto* qwen = dynamic_cast<QwenFamily*>(family.get());
      if (!qwen || !qwen->cfg.experts_fp8_f32_scales)
        throw std::invalid_argument("engine.qwen4_fp8_batch_parity requires Qwen4-35B-A3B-FP8");
      qwen->cfg.fp8_batch_parity = true;
      DGPP_LOG_INFO("Qwen4 FP8 batch parity enabled (prefill_early_admission={})",
                    *prefill_early_admission_override);
    }
    if (dflash_attention_mix) {
      auto* qwen = dynamic_cast<QwenFamily*>(family.get());
      if (!qwen || dflash_dir.empty())
        throw std::invalid_argument("engine.dflash_attention_mix requires a Qwen hyper-connection target and DFlash2");
      qwen->cfg.dflash_attention_mix = true;
    }
    // engine.ergo_activation_gather, before the plan and the model: the
    // loader's slices, the resident image's key and the model's buffers
    // follow it.
    if (exl3_moe != dgpp::Exl3MoePolicy{}) {
      auto* adapter = dynamic_cast<ErgoFamily*>(family.get());
      if (!adapter) throw std::invalid_argument("engine.exl3_moe_* requires EXL3 expert kernels");
      if (!ergo_activation_gather && exl3_moe.wide_min_rows != dgpp::Exl3MoePolicy::kDefaultWideMinRows)
        throw std::invalid_argument("engine.exl3_moe_wide_min_rows requires activation exchange");
      adapter->exl3_moe = exl3_moe;
    }
    if (!l2_prefetch_ffn_rate.empty() && dynamic_cast<const ErgoFamily*>(family.get()) == nullptr)
      throw std::invalid_argument("engine.l2_prefetch_ffn_rate requires Ergo");
    if (ergo_activation_gather && expert_parallel)
      throw std::invalid_argument("engine.expert_parallel and engine.ergo_activation_gather cannot both be true");
    if (ergo_activation_gather) {
      if (dynamic_cast<const ErgoFamily*>(family.get()) == nullptr)
        throw std::invalid_argument(std::string("engine.ergo_activation_gather: the ") + family->name() +
                                    " family has no such placement");
      if (world < 2)
        throw std::invalid_argument("engine.ergo_activation_gather needs a world of several ranks");
      dgpp::ErgoPlacement::set_down_by_rows(true);
      DGPP_LOG_INFO("rank {}: the experts' down projections by output rows, the ranks exchange activation slices "
                    "(engine.ergo_activation_gather)", rank);
    }
    if (prefill_chunk_tokens > 0) {
      family->set_prefill_chunk_tokens(prefill_chunk_tokens);
      DGPP_LOG_INFO("rank {}: a prefill forward takes up to {} tokens (engine.prefill_chunk_tokens)", rank,
                    family->prefill_chunk_tokens());
    }
    if (nemochonk_prefill_wy || nemochonk_prefill_mxfp8) {
      auto* nf = dynamic_cast<NemoChonkFamily*>(family.get());
      if (!nf || nf->cfg.nano || nf->cfg.ranks != 4 || nf->prefill_chunk_tokens() < 4096 ||
          nf->prefill_chunk_tokens() % 4096)
        throw std::invalid_argument("NemoChonk WY and MXFP8 prefill require four-rank Flash "
                                    "with engine.prefill_chunk_tokens a multiple of 4096");
      nf->prefill = {.wy = nemochonk_prefill_wy, .mxfp8 = nemochonk_prefill_mxfp8};
      DGPP_LOG_INFO("rank {}: lossy NemoChonk prefill WY={} MXFP8={}", rank, nf->prefill.wy, nf->prefill.mxfp8);
    }
    if (nemochonk_prefill_checkpoint) {
      auto* nf = dynamic_cast<NemoChonkFamily*>(family.get());
      if (!nf || nf->cfg.nano || nf->cfg.ranks != 4 || nf->prefill_chunk_tokens() < 8192)
        throw std::invalid_argument("engine.nemochonk_prefill_checkpoint requires four-rank NemoChonk Flash "
                                    "with engine.prefill_chunk_tokens of at least 8192");
      nf->prefill_checkpoint = true;
      DGPP_LOG_INFO("rank {}: NemoChonk in-pass prefill checkpoint enabled", rank);
    }
    if (!decode_attention_runs) {
      family->set_decode_attention_runs(false);
      DGPP_LOG_INFO("rank {}: every decode row walks its keys alone (engine.decode_attention_runs false)", rank);
    }
    if (expert_parallel) {
      if (world < 2)
        throw std::invalid_argument("engine.expert_parallel needs a world of several ranks");
      family->set_expert_parallel(true);
      DGPP_LOG_INFO("rank {}: expert-parallel routed experts enabled (engine.expert_parallel true)", rank);
    }
    auto* loop_family = dynamic_cast<GlmDsaFamily*>(family.get());
    if (loop_family && loop_family->cfg.loop) {
      if (runtime_adapters || attention_weights == "int4" || mtp_head != "checkpoint")
        throw std::invalid_argument("unsupported GLM-5.4 projection or adapter mode");
      if (loop_family->cfg.xy_exl3 &&
          (bf16_weights != "checkpoint" || (attention_weights != "checkpoint" && attention_weights != "glm54-split")))
        throw std::invalid_argument("Xylolabs requires checkpoint BF16 weights and checkpoint or glm54-split attention");
      loop_family->cfg.split_qkv = attention_weights.starts_with("glm54-split");
      if (attention_weights.ends_with("-o4") || attention_weights.ends_with("-o5") ||
          attention_weights.ends_with("-o6"))
        loop_family->cfg.output_bits = attention_weights.back() - '0';
      if (loop_family->cfg.split_qkv && (world != 4 || !decode_graph ||
          (collective_transport != "write" && collective_transport != "flag") ||
          dgpp::net::configured_lane_devices().size() != 2))
        throw std::invalid_argument("glm54-split needs TP4 graph decode on two lanes with write or flag transport");
      if (loop_family->cfg.output_bits != 8 && world < 2)
        throw std::invalid_argument("compact GLM attention needs resident weights");
    } else if (attention_weights.starts_with("glm54-")) {
      throw std::invalid_argument("GLM-5.4 projection mode requires a loop checkpoint");
    }
    if (runtime_adapters) {
      const auto* glm = dynamic_cast<GlmDsaFamily*>(family.get());
      if (!glm) throw std::runtime_error("runtime adapter requires GLM DSA");
      if (runtime_adapter_verify_weights) {
        DGPP_LOG_INFO("rank {}: runtime adapter: verifying full checkpoint contents", rank);
        adapter_base = dgpp::adapters::fingerprint_checkpoint(
            ckpt, [rank](const std::string& name, uint64_t size) {
              DGPP_LOG_INFO("rank {}: runtime adapter: hashing {} ({} bytes)", rank, name, size);
            });
      } else {
        DGPP_LOG_INFO(
            "rank {}: runtime adapter: checking checkpoint metadata and weight sizes "
            "(full weight verification disabled)",
            rank);
        adapter_base = dgpp::adapters::inspect_checkpoint_metadata(ckpt);
      }
      runtime_manifest =
          dgpp::adapters::load_bundle(runtime_adapter_path, glm->cfg, *adapter_base, world);
      if (runtime_manifest->id != runtime_adapter_id)
        throw std::runtime_error("runtime adapter manifest changed during startup");
      DGPP_LOG_INFO("rank {}: runtime adapter: bundle verified ({}), {} projections", rank,
                    runtime_adapter_verify_weights ? "full checkpoint" : "metadata and factors",
                    runtime_manifest->projections.size());
    }
    if (!dflash_dir.empty()) {
      try {
        family->set_draft_model(dflash_dir, dflash_weights == "fp8");
      } catch (const std::exception& e) {
        DGPP_LOG_ERROR("{}", e.what());
        return 2;
      }
      if (decode_graph && !family->block_draft_graph_ok()) {
        DGPP_LOG_ERROR(
            "engine.dflash_model on {} runs the eager engine: set engine.decode_graph false "
            "(the recorded block draft is not ported to this family)",
            family->name());
        return 2;
      }
    }
    if (fp8_head == "mma" && !qwen4_family(family->name())) {
      DGPP_LOG_ERROR("engine.fp8_head mma requires the Qwen4 family and engine.dense_weights fp8");
      return 1;
    }
    const std::string family_name = std::string(family->name());
    if (auto* hy = dynamic_cast<Hy41Family*>(family.get())) {
      if ((bf16_weights != "checkpoint" && bf16_weights != "bf12") ||
          dgpp::bf16_residency() == dgpp::Bf16Residency::Bf12AndBf16 ||
          dense_weights != "checkpoint" || !ngram_table_model.empty()) {
        DGPP_LOG_ERROR(
            "Hy4.1-flash requires engine.bf16_weights=checkpoint or bf12, "
            "engine.dense_weights=checkpoint and the checkpoint's own Engram tables");
        return 2;
      }
      if (prefill_attention != kv_dtype || decode_attention != kv_dtype) {
        DGPP_LOG_ERROR("Hy4.1-flash attention settings disagree with the native KV format");
        return 2;
      }
      DGPP_LOG_INFO("serve: Hy4.1-flash native attention prefill={}, decode={}, KV={}",
                    prefill_attention, decode_attention, kv_dtype);
      hy->cfg.mmap_engram = ngram_table == "mmap";
      if (hy->cfg.mmap_engram && (!hy->cfg.nvfp4_experts || world != 1)) {
        DGPP_LOG_ERROR("Hy4.1-flash engine.ngram_table=mmap requires one rank and NVFP4 experts");
        return 2;
      }
      if (draft_head != "exact" || mtp_head != "checkpoint") {
        DGPP_LOG_ERROR("Hy4.1-flash DFly requires the exact checkpoint head before logit correction");
        return 2;
      }
      if (mtp && (mtp_draft == "sampled" || lookup_tail)) {
        DGPP_LOG_ERROR("Hy4.1-flash DFly requires greedy draft proposals and no lookup tail");
        return 2;
      }
      DGPP_LOG_INFO(
          "serve: Hy4.1-flash weight residency {}, experts {}, Engram {}, DFly proposals {}",
          dgpp::bf16_residency_name(dgpp::bf16_residency()),
          hy->cfg.nvfp4_experts ? "NVFP4" : "BF16", ngram_table, mtp ? mtp_depth : 0);
    }
    if (auto* nf = dynamic_cast<NemoChonkFamily*>(family.get())) {
      // Only the adaptive packed schedule separates a wide slot feed
      // from its three-draft batch. Fixed schedules retain their row cap.
      nf->wide_chain = mtp && mtp_schedule && mtp_schedule_adapt && mtp_schedule_per_request &&
                       dgpp::nemo::Model::batch_chain_limit(nf->cfg, mtp_depth) < mtp_depth;
    }
    if (mtp) family->configure_mtp_depth(mtp_depth);
    // The Dory family's two keys (docs/dory_plan.md D1, D2) and its two
    // refusals (plan D4): no draft layer, so speculation is refused by name,
    // and the loop keys belong to no other family.
    if (family_name != "dory" && (dory_loops > 0 || dory_kv_cache != "per_loop")) {
      DGPP_LOG_ERROR("engine.dory_loops / engine.dory_kv_cache are the Dory1.0-4B loop's keys; "
                     "the {} family has no loop",
                     family_name);
      return 1;
    }
    if (family_name == "bailing_moe_v3_vl" && mtp) {
      DGPP_LOG_ERROR("Ling has no bundled MTP layer. Set engine.mtp=false and use engine.dflash_model for DSpark");
      return 1;
    }
    if (family_name == "dory" && mtp) {
      DGPP_LOG_ERROR("the {} family ships no draft layer (docs/dory_plan.md D4): run it with "
                     "engine.mtp false (--no-mtp from the flag)",
                     family_name);
      return 1;
    }
    if (rope_scaling.has_value() && !qwen4_family(family_name) && family_name != "qwen3_5") {
      // A refused start, not a warning (review item 8, 2026-09-18): a WARN
      // scrolls past in a boot log and the world then serves with a knob the
      // operator asked for left unapplied — the same config digest on every
      // rank (the ramp rides the settings record), a memory plan sized for the
      // YaRN ceiling and a rope that never reached it. The knob is built for
      // the Qwen QSA rope table and the Qwen3.8-27B full-attention rope table
      // (same geometry) and no other family's, so the only honest
      // answer here is to stop and name what to change.
      DGPP_LOG_ERROR(
          "engine.rope_scaling is set but the loaded model is the {} family; this override "
          "currently supports the Qwen3.8-Flash-Next (qwen4_exp), Qwen4-35B-A3B (qwen4_moe) and "
          "Qwen3.8-27B (qwen3_5) families only. Remove engine.rope_scaling, or point --checkpoint "
          "at a Qwen3.8-Flash-Next, Qwen4-35B-A3B or Qwen3.8-27B checkpoint.",
          family->name());
      return 1;
    }
    if (mtp_head == "fp8" && std::string(family->name()) != "glm_moe_dsa")
      DGPP_LOG_WARN("engine.mtp_head = fp8 applies to the full GLM-5.3's draft block; {} ignores it", family->name());
    if (embed_sharding == "vocab" && std::string(family->name()) != "glm_moe_dsa" &&
        std::string(family->name()) != "deepseek_v41" && std::string(family->name()) != "deepseek_v4")
      DGPP_LOG_WARN("engine.embed_sharding = vocab applies to the full GLM-5.3 and the DeepSeek families; {} keeps its "
                    "embedding replicated", family->name());
    DGPP_LOG_INFO("serve: model family {} ({})", family->name(), ckpt);
    // The decode rows (2026-09-10, engine/decode_outputs.hpp): the fixed
    // batch holds every slot's verify rows — max_concurrency x (1 + the
    // MTP depth) — floored at kDecodeRows so every existing recipe keeps
    // its exact shape (4 slots x 2 rows = 8). The family's cap bounds it:
    // Qwen supports up to 64 rows; GLM-4.7, the full GLM-5.3 and
    // GLM-5.3-Flash up to 32. Fitting batch families remain available when
    // a deeper configuration exceeds the full-batch ceiling.
    // Reject configurations whose depth-1 batch already exceeds the cap.
    // The DFlash2 eager path verifies a full block per slot per step: the
    // fixed batch must hold max_concurrency blocks (the engine's batched
    // speculative pass caps itself to what the rows allow).
    const int graph_rows_per_request = !dflash_dir.empty()
                                           ? dgpp::kSpecRows
                                           : (mtp ? 1 + mtp_depth + lookup_tail : 1);
    int decode_rows = std::max(dgpp::kDecodeRows, max_concurrency * graph_rows_per_request);
    if (decode_rows > family->decode_rows_cap()) {
      if (!decode_graph) {
        decode_rows = family->decode_rows_cap();  // eager: a narrower spec batch
      } else if ((mtp_depth > 1 || !dflash_dir.empty()) && max_concurrency * 2 <= family->decode_rows_cap()) {
        // The MTP chain past depth 1 and the block drafter alike: the graph
        // engine batches the slots whose blocks fit the ceiling and replays
        // scalar graphs for a live set past them.
        DGPP_LOG_INFO(
            "serve: {} slots x {} rows exceed the {} family's {}-row decode ceiling; "
            "{} uses fitting batch families where supported, otherwise scalar graphs",
            max_concurrency, graph_rows_per_request, family->name(), family->decode_rows_cap(),
            dflash_dir.empty() ? "depth " + std::to_string(mtp_depth) : std::string("the block drafter"));
        decode_rows = family->decode_rows_cap();
      } else {
        DGPP_LOG_ERROR(
            "--decode-graph needs --max-concurrency * (1 + mtp depth + lookup tail) <= {} on the {} "
            "family (got {} * {})",
            family->decode_rows_cap(), family->name(), max_concurrency, graph_rows_per_request);
        return 1;
      }
    }
    // A block draft walks its whole block per slot at any verify depth: the
    // batch holds the slots' blocks too (six slots at depth 3 verify 24 rows
    // and draft 30), up to the cap — the batch families past it are not
    // captured, as for the verify rows above.
    if (decode_graph && mtp && family->draft_block_rows() > 0 &&
        max_concurrency * family->draft_block_rows() > family->decode_rows_cap()) {
      // (Found at warm-up, seven minutes in, before this check: ten slots
      // of a 5-row block against 32 rows.)
      DGPP_LOG_ERROR("the {} family drafts a {}-row block per slot inside its {}-row decode batch: "
                     "--max-concurrency must be at most {} with MTP (got {})",
                     family->name(), family->draft_block_rows(), family->decode_rows_cap(),
                     family->decode_rows_cap() / family->draft_block_rows(), max_concurrency);
      return 1;
    }
    if (mtp && family->draft_block_rows() > 0)
      decode_rows = std::max(decode_rows,
                             std::min(family->decode_rows_cap(), max_concurrency * family->draft_block_rows()));
    DGPP_LOG_INFO("serve: decode rows {} ({} slot(s) x {} row(s) per request, floor {}, the {} family's cap {})",
                  decode_rows, max_concurrency, graph_rows_per_request, dgpp::kDecodeRows, family->name(),
                  family->decode_rows_cap());
    if (prefill_attention != "bf16" && family_name != "hy_v4_flash" && family_name != "qwen3_5" &&
        !qwen4_family(family->name())) {
      DGPP_LOG_ERROR("serve: engine.prefill_attention {} requires Hy4.1-flash or supported Qwen "
                     "with an fp8 K/V pool, got {}",
                     prefill_attention, family->name());
      return 2;
    }
    if (decode_attention != "bf16" && family_name != "hy_v4_flash" && !qwen4_family(family->name())) {
      DGPP_LOG_ERROR("serve: engine.decode_attention {} requires Hy4.1-flash, Qwen3.8-Flash-Next or Qwen4-35B-A3B, got {}",
                    decode_attention, family->name());
      return 2;
    }
    if (prefill_activations != "bf16" && std::string(family->name()) != "qwen3_5" &&
        std::string(family->name()) != "deepseek_v41") {
      DGPP_LOG_ERROR("serve: engine.prefill_activations {} is the Qwen3.5 and DeepSeek-V4.1 families' lever (the "
                     "checkpoint's activation recipe on prefill rows); the {} family's prefill chain has its own keys",
                     prefill_activations, family->name());
      return 2;
    }
    if (prefill_fp8_experts && !qwen4_family(family->name())) {
      DGPP_LOG_ERROR("serve: engine.prefill_fp8_experts is the Qwen4 family's routed-expert lever (the Qwen "
                     "loader's UE8M0 re-encode + the block-scaled prefill chain); the {} family has no such path",
                     family->name());
      return 2;
    }
    if (std::string(family->name()) != "glm5" && std::string(family->name()) != "glm_moe_dsa" &&
        std::string(family->name()) != "mimo_v2" && std::string(family->name()) != "flint" &&
        std::string(family->name()) != "ergo" && !nemochonk_family(family_name) &&
        std::string(family->name()) != "qwen3_5" && family_name != "hy_v4_flash" &&
        !qwen4_family(family->name()) && kv_dtype != "bf16")
      DGPP_LOG_WARN(
          "serve: --kv-dtype {} applies to the GLM-5.3 and Hy4.1-flash latent caches, the MiMo-V2, "
          "Flint and Ergo K/V caches "
          "and the Qwen3.5 / Qwen3.8-Flash-Next K/V pools only; the {} caches stay bf16",
          kv_dtype, family->name());
    if (!qwen4_family(family->name()) && family_name != "hy_v4_flash" && ngram_table != "resident")
      DGPP_LOG_WARN("serve: --ngram-table {} applies to the Qwen n-gram table only; the {} family has none",
                    ngram_table, family->name());
    if (prefill_fp8_per_tensor && std::string(family->name()) != "qwen3_5") {
      DGPP_LOG_ERROR("engine.prefill_fp8_per_tensor is the Qwen3.8-27B (qwen3_5) prefill recipe; {} has no such path",
                     family->name());
      return 1;
    }
    if (!qwen4_family(family->name()) && std::string(family->name()) != "qwen3_5" &&
        dense_weights != "checkpoint")
      DGPP_LOG_WARN("serve: --dense-weights {} applies to the Qwen dense stack only; the {} family loads as shipped",
                    dense_weights, family->name());
    if (!qwen4_family(family->name()) &&
        std::string(family->name()) != "qwen3_5" && mtp_expert_format != "fp8")
      DGPP_LOG_WARN("serve: --mtp-expert-format {} applies to the Qwen draft experts only; the {} family loads as shipped",
                    mtp_expert_format, family->name());
    if (bf16_weights != "checkpoint" &&
        (std::string(family->name()) == "deepseek_v4" || std::string(family->name()) == "deepseek_v41"))
      DGPP_LOG_INFO("serve: --bf16-weights {} on the {} family packs the lm head: the tensor-core decode form reads "
                    "its 12-bit companion (the bf16 bytes stay resident for the prefill forms); the other bf16 sites "
                    "serve as shipped",
                    bf16_weights, family->name());
    if (bf16_weights == "bf12" && std::string(family->name()) == "qwen3_5")
      DGPP_LOG_INFO("serve: --bf16-weights bf12 on the {} family packs the drafter's layers and fc taps, the MTP fc "
                    "and a bf16 lm head, and keeps their bf16 bytes resident (one drafter arena; the stacked "
                    "redrafts read bf16): the same residency as bf12+bf16",
                    family->name());
    if (!engram_source.empty() && std::string(family->name()) != "deepseek_v41") {
      DGPP_LOG_ERROR("engine.engram_source names the DeepSeek-V4.1 (deepseek_v41) Engram tables' snapshot; {} has no such path",
                     family->name());
      return 1;
    }
    // 1017 and 1214 have identical configs, tokenizer files and Engram
    // tensor shapes. The repository ID or upstream encoder distinguishes
    // the 1214 snapshot before the loader can mix their learned weights.
    const auto* flash = dynamic_cast<const Dsv41Family*>(family.get());
    const bool rank_blocked_flash = flash && flash->cfg.rank_blocked_exl3();
    if (rank_blocked_flash &&
        dgpp::text::Dsv41Prompt::encoding_for_checkpoint(dgpp::Dsv41LayerStream::engram_source_dir(), engram_source) !=
            dgpp::text::Dsv41Prompt::Encoding::kLiteral) {
      DGPP_LOG_ERROR("the rank-blocked EXL3 pack requires engine.engram_source deepseek-ai/DeepSeek-V4.1-Flash-1214");
      return 1;
    }
    if (std::string(family->name()) != "deepseek_v41" && prefill != "bounded")
      DGPP_LOG_WARN("serve: --prefill {} applies to the DeepSeek-V4.1 family only; the {} family prefills every layer",
                    prefill, family->name());
    if (std::string(family->name()) == "deepseek_v41")
      DGPP_LOG_INFO("serve: DeepSeek-V4.1 prefill mode {} ({})", prefill,
                    prefill == "bounded" ? "the decoder over the last window rows of each prompt" : "every layer over every row");
    const dgpp::GlmGenerationDefaults generation_defaults =
        dgpp::GlmGenerationDefaults::from_checkpoint_dir(ckpt, family->vocab_size(), family_name == "hy_v4_flash");
    // Stop policy must not mutate the model's trained token semantics:
    // Qwen PLE uses config.json's EOS to pad and reset n-gram history.
    const auto generation_eos =
        generation_defaults.effective_eos_token_ids(family->eos_token_ids());

    // The served sampling defaults: the file's values, then the process
    // overrides (DESIGN §10 — defaults from the model, overrides from the
    // command line). Validated here so an operator typo dies at boot.
    dgpp::sample::Params sampling_defaults;
    sampling_defaults.temperature = generation_defaults.effective_temperature();
    sampling_defaults.top_p = generation_defaults.effective_top_p();
    sampling_defaults.top_k = generation_defaults.effective_top_k();
    sampling_defaults.min_p = generation_defaults.effective_min_p();
    sampling_defaults.repetition_penalty =
        generation_defaults.effective_repetition_penalty();
    if (nemochonk_family(family_name) && !generation_defaults.file_found) {
      sampling_defaults.temperature = 1.f;
      sampling_defaults.top_p = 1.f;
      sampling_defaults.min_p = 0.005f;
    }
    if (temperature) sampling_defaults.temperature = *temperature;
    if (top_p) sampling_defaults.top_p = *top_p;
    if (top_k) sampling_defaults.top_k = *top_k;
    if (min_p) sampling_defaults.min_p = *min_p;
    if (repetition_penalty)
      sampling_defaults.repetition_penalty = *repetition_penalty;
    if (frequency_penalty) sampling_defaults.frequency_penalty = *frequency_penalty;
    if (presence_penalty) sampling_defaults.presence_penalty = *presence_penalty;
    // A deployment with loop guidance gives a request that names no strength its own.
    if (loop_guidance) sampling_defaults.loop_guidance = loop_guidance_strength;
    try {
      dgpp::sample::validate_params(sampling_defaults);
    } catch (const std::invalid_argument& e) {
      DGPP_LOG_ERROR("serve: invalid sampling defaults: {}", e.what());
      return 1;
    }
    DGPP_LOG_INFO(
        "serve: sampling defaults temperature {} top_p {} top_k {} min_p {} "
        "repetition_penalty {} frequency_penalty {} presence_penalty {} ({}; overrides: "
        "{}{}{}{}{}{}{}{})",
        sampling_defaults.temperature, sampling_defaults.top_p, sampling_defaults.top_k,
        sampling_defaults.min_p, sampling_defaults.repetition_penalty,
        sampling_defaults.frequency_penalty, sampling_defaults.presence_penalty,
        generation_defaults.file_found ? "from generation_config.json"
                                       : "no generation_config.json: greedy",
        temperature ? "temperature " : "", top_p ? "top_p " : "", top_k ? "top_k " : "",
        min_p ? "min_p " : "", repetition_penalty ? "repetition_penalty " : "",
        frequency_penalty ? "frequency_penalty " : "", presence_penalty ? "presence_penalty " : "",
        (temperature || top_p || top_k || min_p || repetition_penalty || frequency_penalty ||
         presence_penalty)
            ? ""
            : "none");

    // Pool sizing: the shared DSA pool is the admission budget (the
    // same arithmetic as the scheduler receipt), sliced per rank at
    // world>1 — every rank computes the same numbers from the same
    // config. The pool IS the context bound (a prompt plus its answer must
    // fit it); the model's per-forward row bound is the prefill chunk
    // (2026-09-06: it used to be the whole context, and every activation
    // buffer grew with kv_capacity — 200 GB at 262k tokens).
    const int64_t block_tokens = family->block_tokens();
    const int64_t pool_tokens = ((kv_capacity + block_tokens - 1) /
                                 block_tokens) * block_tokens;
    if (const std::string why = family->pool_check(pool_tokens); !why.empty())
      throw std::runtime_error("--kv-capacity " + std::to_string(kv_capacity) + " " + why);
    // The positional ceiling (the family's rope table's reach; the Qwen
    // knob lifts it). A pool past it is allowed — it seats concurrent
    // requests — but one request can never exceed the ceiling, so say so
    // rather than let an operator take the pool for the context.
    if (const int64_t limit = family->position_limit(); limit > 0 && pool_tokens > limit) {
      if (rope_scaling)
        DGPP_LOG_INFO(
            "--kv-capacity {} (a {}-token pool) exceeds the {} family's {}-token positional "
            "ceiling with engine.rope_scaling enabled: the excess pool is concurrency headroom; "
            "no single request can pass {} tokens.",
            kv_capacity, pool_tokens, family->name(), limit, limit);
      else
        DGPP_LOG_WARN(
            "--kv-capacity {} (a {}-token pool) exceeds the {} family's {}-token positional "
            "ceiling: no single request can pass {} tokens. Enable engine.rope_scaling "
            "(original_max_position_embeddings x factor) to lift the ceiling, or accept the "
            "pool as concurrency headroom.",
            kv_capacity, pool_tokens, family->name(), limit, limit);
    }
    // The effective request context limit (review item 7, 2026-09-18), stated
    // at startup and reported by /v1/models: the lesser of the family's
    // positional ceiling and the pool a request seats in. The two are
    // different machines — engine.rope_scaling lifts the first and moves no
    // byte of the second (docs/qwen38_flash_next_plan.md §1.9.1) — so an
    // operator reading one number off a boot log reads the right one.
    const int64_t position_ceiling = family->position_limit();
    const int64_t context_limit =
        position_ceiling > 0 ? std::min(position_ceiling, pool_tokens) : pool_tokens;
    if (position_ceiling > 0)
      DGPP_LOG_INFO(
          "serve: request context limit {} tokens — the lesser of the {}-token positional "
          "ceiling ({}) and the {}-token K/V pool (engine.kv_capacity {}); one request may "
          "reach the limit, the pool is what seats them all",
          context_limit, position_ceiling,
          rope_scaling
              ? std::format("engine.rope_scaling yarn x{} over {} positions", rope_scaling->factor,
                            rope_scaling->original_max_position_embeddings)
              : std::string("the checkpoint's own rope"),
          pool_tokens, kv_capacity);
    else
      DGPP_LOG_INFO(
          "serve: request context limit {} tokens (the {}-token K/V pool from engine.kv_capacity {}; "
          "this family states no positional ceiling of its own)",
          context_limit, pool_tokens, kv_capacity);
    // The forward rows: the family's chunk, raised to a configured prefill
    // budget above it (2026-09-29: the AutoRound hybrid's expert GEMM tiles
    // pad 38 % of 4096-token chunks' segments and 17 % of 8192's; the
    // memory plan below sizes the workspaces for whatever is chosen).
    const int64_t chunk_pref = std::max<int64_t>(
        {static_cast<int64_t>(family->prefill_chunk_tokens()), static_cast<int64_t>(prefill_budget_tokens),
         static_cast<int64_t>(prefill_idle_budget_tokens)});
    const int forward_rows = static_cast<int>(std::min<int64_t>(pool_tokens, chunk_pref));
    // The pre-flight memory check's inputs (see check_memory_plan): the
    // prefix arena at this shape, and the engine's own buffers (the sampler
    // tables per slot, the prompt id buffers per context token, a margin).
    // The hot window pool and private state share one memory bound.
    // NVMe deployments retain the self-contained serialized layout.
    auto* window_cfg = windowed_kv && !nvme_cache && prefix_cache_gib > 0
                           ? &dynamic_cast<Inkling2Family&>(*family).cfg
                           : nullptr;
    dgpp::WindowBudget windows;
    double arena_gib = prefix_cache_gib;
    const auto set_windows = [&](const dgpp::WindowBudget& plan) {
      window_cfg->window_pin_sets = static_cast<int>(plan.histories);
      if (plan.histories)
        arena_gib = static_cast<double>(plan.slots * plan.state_bytes) / (1ull << 30);
    };
    if (window_cfg) {
      const auto budget = static_cast<size_t>(prefix_cache_gib * (1ull << 30));
      windows = dgpp::Inkling2Model::window_budget(*window_cfg, world, mtp && graph_world, max_concurrency,
                                                   forward_rows, budget);
      set_windows(windows);
    }
    const size_t snapshot_bytes = family->snapshot_bytes(world, mtp && graph_world);
    int arena_slots = prefix_arena_slots(snapshot_bytes, arena_gib);
    // The NVMe cold tier's pre-flight (issue #26): the slab's directory,
    // the free space beside it and the minimum capacity, from the family's
    // block record and snapshot sizes, before anything is allocated; its
    // staging buffers join the engine's bytes in the memory plan.
    const size_t kNvmeChunkBytes = static_cast<size_t>(nvme_cache_chunk_mib) << 20;
    const size_t nvme_staging_bytes = nvme_cache ? dgpp::nvme_tier_staging_bytes(kNvmeChunkBytes) : 0;
    dgpp::serve::NvmeCachePlan nvme_plan;
    // The binding a slab that outlives the process is kept under: the
    // binary (a release may lay a block's planes out differently at the
    // same byte count, or compute its KV differently), the checkpoint, the
    // effective settings (their digest) and the slab's geometry — a start
    // under another one never sees these entries.
    const std::string nvme_binding =
        nvme_cache && nvme_cache_persist
            ? dgpp::serve::nvme_cache_binding(
                  DGPP_VERSION, config_digest, ckpt, family->cache_block_bytes(world, mtp && graph_world),
                  snapshot_bytes, nvme_cache_gib, block_tokens, world, nvme_cache_reuse_binding)
            : std::string();
    if (nvme_cache) {
      nvme_plan = dgpp::serve::plan_nvme_cache(nvme_cache_path, nvme_cache_gib, rank,
                                               family->cache_block_bytes(world, mtp && graph_world),
                                               snapshot_bytes, block_tokens, context_limit,
                                               /*create_directory=*/!memory_plan_only && nvme_cache_reuse_binding.empty(),
                                               static_cast<size_t>(nvme_cache_reserve_gib * 1024.0 * 1024.0 * 1024.0),
                                               nvme_binding, kNvmeChunkBytes,
                                               nvme_cache_required_mount, nvme_cache_allow_buffered);
      if (nvme_plan.error.empty() && !nvme_cache_reuse_binding.empty()) {
        nvme_plan.error = dgpp::serve::check_nvme_cache_reuse(nvme_plan, nvme_binding, rank, block_tokens);
        if (nvme_plan.error.empty())
          DGPP_LOG_INFO("rank {}: NVMe cache: explicitly reusing binding {}; build/settings identity overridden, "
                        "format, geometry, checksums and world agreement still checked", rank, nvme_binding);
      }
      DGPP_LOG_INFO("rank {}: {}", rank, nvme_plan.describe());
      DGPP_LOG_INFO("rank {}: {}", rank, nvme_plan.storage.describe());
      if (const auto warning = nvme_plan.storage.warning(nvme_cache_allow_buffered); !warning.empty())
        DGPP_LOG_WARN("rank {}: {}", rank, warning);
      if (!nvme_plan.error.empty()) {
        DGPP_LOG_ERROR("rank {}: NVMe cache preflight refused — {}", rank, nvme_plan.error);
        return 1;
      }
      if (arena_slots <= 0) {
        DGPP_LOG_ERROR("rank {}: the NVMe cache needs prefix cache slots (the arena holds none at this budget)",
                       rank);
        return 1;
      }
    }
    const int adapter_graph_nodes =
        runtime_manifest && decode_graph
            ? dgpp::adapters::Runtime::extra_graph_nodes(
                  *runtime_manifest, world,
                  dynamic_cast<GlmDsaFamily*>(family.get())->cfg.hidden_size)
            : 0;
    // Every sharded MoE fold records a gather as well. Preserve the entire
    // ordinary graph budget, including the drafter and sampling collectives.
    const auto* ergo_family = dynamic_cast<const ErgoFamily*>(family.get());
    // The activation exchange records three gathers a MoE layer in place of
    // one fold, on any world, and takes the bus's partitioned collectives
    // where it has them. It replaces the token-owned fold.
    const int exchange_graph_nodes =
        ergo_activation_gather && ergo_family && decode_graph ? 2 * ergo_family->cfg.num_moe_layers() : 0;
    const bool partitioned_bus = world == 4 && collective_transport == "flag" &&
                                 dgpp::net::configured_lane_devices().size() == 2;
    const int route_graph_nodes =
        ergo_token_owned_decode && !ergo_activation_gather && !expert_parallel && ergo_family && decode_graph &&
                graph_batch_min_live > 1 && max_concurrency > 1 && decode_rows >= 3 && partitioned_bus
            ? ergo_family->cfg.num_moe_layers()
            : 0;
    const bool nemo = dynamic_cast<const NemoChonkFamily*>(family.get()) != nullptr;
    const int nemo_graph_nodes =
        nemo && decode_graph && collective_transport == "write"
            ? std::max(0, dgpp::nemo::Model::graph_node_bound(decode_rows, graph_rows_per_request - 1) -
                              dgpp::net::kBusMaxGraphGens)
            : 0;
    const bool split_glm = loop_family && loop_family->cfg.split_qkv;
    // Narrow GLM graphs fold QKV-A, attention and FFN once per visit.
    // Wide graphs drop the QKV-A fold but may split both residual folds
    // into reduce-scatter and gather. Leave the base headroom for drafting.
    int glm_graph_nodes = split_glm ? loop_family->cfg.visits() : 0;
    if (split_glm && collective_transport == "write" &&
        dgpp::net::bus_write_two_stage(true, world, dgpp::net::configured_lane_devices().size(),
                                       static_cast<size_t>(decode_rows) * loop_family->cfg.hidden_size))
      glm_graph_nodes *= 2;
    const int extra_graph_nodes = glm_graph_nodes + adapter_graph_nodes + route_graph_nodes +
                                  exchange_graph_nodes + nemo_graph_nodes;
    const auto bus_profiling = profiling == "detailed" ? dgpp::net::BusProfiling::kDetailed
                               : profiling == "timing" ? dgpp::net::BusProfiling::kTiming
                                                       : dgpp::net::BusProfiling::kOff;
    const auto bus_transport = collective_transport == "write"  ? dgpp::net::BusLatencyTransport::kWrite
                               : collective_transport == "flag" ? dgpp::net::BusLatencyTransport::kFlag
                                                                 : dgpp::net::BusLatencyTransport::kSend;
    const size_t extra_graph_bytes = static_cast<size_t>(extra_graph_nodes) * dgpp::net::kBusMaxGraphVariants *
                                     dgpp::net::bus_cell_bytes(bus_transport, bus_profiling);
    const auto install_runtime = [&](dgpp::net::CollectiveBus* bus) {
      if (!runtime_manifest) return;
      adapter_base->check_unchanged(ckpt);
      auto* glm = dynamic_cast<GlmDsaFamily*>(family.get());
      if (!glm || !glm->model)
        throw std::logic_error("runtime adapter requires a loaded GLM DSA model");
      dgpp::adapters::SumFp32Stream sum;
      if (world > 1) {
        if (!bus) throw std::logic_error("runtime adapter has no fabric");
        int max_rank = 1;
        for (const auto& projection : runtime_manifest->projections)
          max_rank = std::max(max_rank, projection.rank);
        sum = dgpp::adapters::bus_sum_stream(*bus, rank, world,
                                             static_cast<size_t>(forward_rows) * max_rank, 60000);
      }
      glm->model->set_runtime_adapter(
          std::make_unique<dgpp::adapters::Runtime>(
              *runtime_manifest, rank, world, forward_rows, glm->cfg.hidden_size,
              glm->cfg.num_hidden_layers, dgpp::adapters::SumFp32{}, runtime_adapters,
              std::move(sum)),
          runtime_adapters);
      DGPP_LOG_INFO("rank {}: runtime adapter {} installed", rank, runtime_manifest->id);
      runtime_manifest->projections.clear();  // factors now reside on the device
    };
    const size_t adapter_bytes =
        runtime_manifest
            ? dgpp::adapters::Runtime::factor_bytes(*runtime_manifest, world) +
                  dgpp::adapters::Runtime::serving_scratch_bytes(
                      *runtime_manifest, world, forward_rows,
                      dynamic_cast<GlmDsaFamily*>(family.get())->cfg.hidden_size) +
                  (size_t{64} << 20)
            : 0;
    // The recorded decode graphs, for a family that says what one holds:
    // the variants a warm-up records, counted as the engine counts its
    // scheduled depth options (configure_verify_schedule).
    // A per-request schedule waits for confidence near the
    // previous replay's end. Share one graph per shape across both events.
    // DFly at eight slots and depth three needs 134 bus variants
    // here. Duplicating every executable would exceed the 256 IDs.
    const bool reuse_graphs = (ergo_family || flash || nemo || family_name == "hy_v4_flash") &&
                              mtp_schedule && mtp_schedule_per_request;
    size_t graph_bytes = 0;
    if (decode_graph && family->graph_variant_bytes(!dflash_dir.empty()) > 0) {
      const int depth = graph_rows_per_request - 1;
      int options = 1;
      if (mtp_schedule && depth > 0) {
        const int batch_slots = std::min(max_concurrency, decode_rows / graph_rows_per_request);
        int families = batch_slots >= 2 ? 1 : 0;
        for (const int k : {2, 3, 4, 6, 8, 12})
          if (batch_slots >= 2 && k < batch_slots) ++families;
        const int fit = dgpp::net::kBusMaxGraphVariants / (2 * (max_concurrency + families));
        const int span = depth - mtp_schedule_min_depth + 1;
        options = std::max(1, mtp_schedule_options > 0 ? std::min({span, fit, mtp_schedule_options})
                                                        : std::min(span, fit));
      }
      const bool singleton = nemo && compact_batches && (!mtp_schedule || mtp_schedule_per_request);
      int packed_depth = depth;
      if (const auto* nf = dynamic_cast<const NemoChonkFamily*>(family.get()); nf && mtp_schedule_adapt)
        packed_depth = dgpp::nemo::Model::batch_chain_limit(nf->cfg, depth);
      int shared_rows = 0;
      const int variants = dgpp::scheduled_graph_variants(max_concurrency, depth, decode_rows, options,
                                                          mtp_schedule && mtp_schedule_per_request, &shared_rows,
                                                          reuse_graphs, singleton, packed_depth);
      const int mixed = dgpp::scheduled_mixed_graph_variants(max_concurrency, depth, decode_rows, options,
                                                           reuse_graphs, singleton);
      graph_bytes = static_cast<size_t>(variants - shared_rows) * family->graph_variant_bytes(!dflash_dir.empty()) +
                    static_cast<size_t>(shared_rows) * family->graph_shared_rows_variant_bytes(!dflash_dir.empty()) +
                    static_cast<size_t>(mixed) * family->graph_mixed_variant_bytes(!dflash_dir.empty());
      DGPP_LOG_INFO("rank {}: the decode graphs in the memory plan's engine item: {} variants and {} for steps that "
                    "also prefill, {}",
                    rank, variants, mixed, gib(static_cast<double>(graph_bytes)));
    }
    const size_t engine_bytes =
        static_cast<size_t>(max_concurrency) * static_cast<size_t>(family->vocab_size()) * 8 +
        static_cast<size_t>(pool_tokens) * 16 + (size_t{64} << 20) + nvme_staging_bytes +
        adapter_bytes + extra_graph_bytes + graph_bytes;
    // The tier's opening (issue #26), once the engine exists and before any
    // capture: the slab file at the planned capacity, the worker, the
    // staging buffers.
    const auto enable_nvme_cache = [&](dgpp::sched::SchedulerEngine* eng) {
      if (!nvme_cache) return;
      dgpp::sched::SchedulerEngine::DiskEnable en;
      en.slab_path = nvme_plan.slab;
      en.required_mount = nvme_cache_required_mount;
      en.capacity_bytes = nvme_plan.capacity_bytes;
      en.chunk_bytes = kNvmeChunkBytes;
      en.min_tokens = nvme_cache_min_tokens;  // 0: every entry memory keeps (engine.prefix_min_tokens floors them)
      en.max_ops = static_cast<int>(nvme_cache_max_ops);
      en.rank = rank;
      en.persist = nvme_cache_persist;
      en.binding = nvme_binding;
      en.require_existing = !nvme_cache_reuse_binding.empty();
      en.allow_buffered = nvme_cache_allow_buffered;
      en.op_timeout_s = static_cast<int>(nvme_cache_op_timeout_s);
      if (ergo_family) {
        // Rank zero holds a widest K/V slice. The preflight uses that slice
        // on every rank, including for the persisted cache binding.
        en.logical_block_bytes = nvme_plan.page_bytes;
        en.logical_blob_bytes = snapshot_bytes;
      }
      eng->disk_enable(en);
      const dgpp::sched::SchedulerEngine::DiskInfo info = eng->disk_info();
      // The pre-flight sized the slab from the family's static estimate of a
      // block's planes; the tier sized it from the pool as built. They must
      // agree, or the minimum the check enforced and the page count the
      // world's decisions assume are not this slab's — a defect in the
      // family's estimate, refused here rather than discovered on a restore.
      if (info.page_bytes != nvme_plan.page_bytes || info.pages != nvme_plan.pages)
        throw std::runtime_error(std::format(
            "NVMe cache: the family's static block estimate ({} bytes/page, {} pages) disagrees with the pool "
            "as built ({} bytes/page, {} pages) — the estimate omits a plane",
            nvme_plan.page_bytes, nvme_plan.pages, info.page_bytes, info.pages));
      // The blob is the family's static snapshot estimate against the arena
      // as built; a slot that came out a page larger (DeepSeek-V4.1's
      // 3.476 MiB estimate against 3.5 MiB built, 2026-10-27) moves the
      // minimum by that page, which is worth a line, not a refusal.
      if (info.blob_pages != nvme_plan.blob_pages)
        DGPP_LOG_WARN("rank {}: NVMe cache: the snapshot blob spans {} pages as built against {} in the plan (the "
                      "family's static snapshot estimate is off by {} bytes); the minimum capacity was checked "
                      "with the plan's figure",
                      rank, info.blob_pages, nvme_plan.blob_pages,
                      static_cast<int64_t>(info.blob_pages - nvme_plan.blob_pages) *
                          static_cast<int64_t>(info.page_bytes));
      DGPP_LOG_INFO("rank {}: NVMe cache on — {} pages of {} bytes ({:.2f} GiB), entries of at least {} tokens, "
                    "{} MiB slices, {} ops in flight at most",
                    rank, info.pages, info.page_bytes,
                    static_cast<double>(info.pages) * static_cast<double>(info.page_bytes) /
                        (1024.0 * 1024.0 * 1024.0),
                    info.min_tokens, nvme_cache_chunk_mib, info.max_ops);
      // A world of one decides its own adoption; a fabric decides at the
      // warm handshake, every rank's candidate compared.
      if (world == 1 && nvme_cache_persist) eng->disk_adopt(eng->disk_candidate_digest() != "0");
    };
    const auto check_rank_memory = [&] {
      const auto plan_at = [&](int64_t context) {
        return family->plan(static_cast<int>(std::min<int64_t>(context, forward_rows)), context, rank,
                            world, graph_world, max_concurrency, mtp && graph_world, decode_rows);
      };
      auto plan = plan_at(pool_tokens);
      const RankMemory memory(memory_headroom_gib);
      if (window_cfg) {
        // Estimate one deep cut per slot plus independently retained
        // head and closing cuts when enabled. Overlap can seat more.
        const size_t target = window_prefix_histories
                                  ? window_prefix_histories
                                  : max_concurrency * (1 + prefix_head_snapshots + prefix_tail_snapshots);
        // Optional growth must leave the operator's reserve intact even
        // on families with unpriced CUDA graphs. The measured gap between
        // preflight and listening can reach 8 GiB (docs/benchmarks.md).
        // This allowance never makes a previously viable plan fail.
        const size_t unpriced = decode_graph && !graph_bytes ? size_t{8} << 30 : 0;
        const size_t spare = memory.spare(plan.total_bytes() + engine_bytes + arena_slots * snapshot_bytes + unpriced);
        const auto local = windows.grow(target, spare);
        const size_t agreed = dgpp::serve::agree_window_histories(
            journal ? &*journal : nullptr, reader ? &*reader : nullptr, local.histories, rendezvous_timeout_ms);
        if (agreed < windows.histories)
          throw std::runtime_error("inconsistent window prefix budgets across ranks");
        if (agreed > windows.histories) {
          set_windows(windows.grow(agreed, spare));
          arena_slots = prefix_arena_slots(snapshot_bytes, arena_gib);
          plan = plan_at(pool_tokens);
        }
        DGPP_LOG_INFO("rank {}: window prefix pool sized for {} independent histories "
                      "(baseline {}, target {}, local capacity {}), state arena {:.3f} GiB",
                      rank, agreed, windows.histories, target, local.histories, arena_gib);
      }
      const size_t prefix_arena_bytes = static_cast<size_t>(arena_slots) * snapshot_bytes;
      DGPP_LOG_INFO(
          "rank {}: prefix cache plan — {} GiB budget, {} slots of {:.3f} MiB, {:.3f} GiB allocated; "
          "cached K/V blocks share the {}-token pool",
          rank, prefix_cache_gib, arena_slots, static_cast<double>(snapshot_bytes) / (1024.0 * 1024.0),
          static_cast<double>(prefix_arena_bytes) / (1ull << 30), pool_tokens);
      check_memory_plan(rank, plan, prefix_arena_bytes, engine_bytes, block_tokens, plan_at, memory);
      dgpp::log_memory_ledger(std::format("rank {} after the plan check", rank));
    };
    if (memory_plan_only) {
      try {
        check_rank_memory();
      } catch (const std::runtime_error& e) {
        DGPP_LOG_ERROR("{}", e.what());
        return 1;
      }
      DGPP_LOG_INFO("rank {}: the memory plan fits", rank);
      return 0;
    }
    std::vector<int64_t> eos =
        no_eos ? std::vector<int64_t>{} : generation_eos;
    const std::string model_display = model_alias.empty()
                                            ? (model_id.empty()
                                                   ? fs::path(ckpt).filename().string()
                                                   : model_id)
                                            : model_alias;
    // Constrained decoding (M6 6g): every rank builds the grammar's token
    // table from the same tokenizer.json, so the masks it derives from a
    // journal record are identical on every rank. Peers keep no tokenizer
    // otherwise (records carry ids); this table is the one thing of it
    // they need.
    const dgpp::text::GrammarVocab grammar_vocab = [&] {
      const dgpp::text::Tokenizer tok = dgpp::text::Tokenizer::load(
          checkpoint_text_asset(ckpt, "tokenizer.json").string());
      // The DSML tag spelling is the family's (the two DeepSeek families
      // share the tag token; the tokenizer cannot tell them apart).
      // Ergo's markers are control tokens its format names, not markers a
      // tokenizer is searched for: the family's prompt builder states them.
      const bool ergo = std::string(family->name()) == "ergo";
      const dgpp::text::ChatMarkers declared =
          nemo ? dgpp::serve::NemoChonkFrontend::controls()
               : ergo ? dgpp::text::ErgoPrompt::markers(tok) : dgpp::text::ChatMarkers{};
      dgpp::text::GrammarVocab v = dgpp::text::GrammarVocab::from_tokenizer(
          tok, generation_eos, static_cast<int>(family->vocab_size()),
          std::string(family->name()) == "deepseek_v4" ? dgpp::text::DsmlDialect::kV4
                                                       : dgpp::text::DsmlDialect::kV41,
          family->model_opens_thinking(), (ergo || nemo) ? &declared : nullptr);
      DGPP_LOG_INFO(
          "serve: grammar vocabulary built ({} ids, tool markers {}, "
          "call-turn EOS {})",
          family->vocab_size(),
          v.markers().tool_calls_available() ? "present" : "absent",
          v.call_turn_eos());
      // The JSON grammar's tables (M6 6h): built now, on every rank, so
      // the first response_format request pays nothing.
      const auto t0 = std::chrono::steady_clock::now();
      v.prepare_json();
      DGPP_LOG_INFO("serve: JSON grammar tables built in {:.2f} s",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      return v;
    }();
    const auto boot_s = [&] {
      return std::chrono::duration<double>(
                 std::chrono::steady_clock::now() - t_boot)
          .count();
    };

    ServeKnobs knobs;
    knobs.checkpoint_id = model_id;
    knobs.http_port = port;
    knobs.tokenizer_word_cache_entries = tokenizer_word_cache_entries;
    knobs.http_bind = http_bind;
    knobs.http_max_body_bytes = http_max_body_bytes;
    knobs.sse_ping_interval = sse_ping_interval;
    knobs.stream_flush = stream_flush;
    knobs.max_connections = max_connections;
    knobs.queue_limit = queue_limit;
    knobs.admission_gather_ms = admission_gather_ms;
    knobs.admission.mode = admission_mode == "grow"
                               ? dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand
                               : dgpp::sched::AdmissionPolicy::Mode::kFullReserve;
    knobs.admission.window_tokens = admission_window;
    knobs.admission.prefill_budget_tokens = prefill_budget_tokens;
    knobs.admission.prefill_idle_budget_tokens = prefill_idle_budget_tokens;
    knobs.admission.decode_gap_target_ms = decode_gap_target_ms;
    knobs.admission.first_token_target_ms = first_token_target_ms;
    knobs.admission.prefill_latency = prefill_latency;
    knobs.admission.prefix_min_tokens = prefix_min_tokens;
    knobs.admission.prefill_sparse_cuts = prefill_sparse_cuts;
    knobs.admission.prefix_head_snapshots = prefix_head_snapshots;
    knobs.admission.prefix_partial_hits = prefix_partial_hits;
    knobs.admission.prefix_shared_read = prefix_shared_read;
    knobs.admission.prefix_tail_snapshots = prefix_tail_snapshots;
    knobs.admission.prefix_pin_max_pct = prefix_pin_max_pct;
    knobs.default_max_tokens = default_max_tokens;
    knobs.file_inputs = file_inputs;
    knobs.sampling_defaults = sampling_defaults;
    knobs.fixed_seed = fixed_seed;
    knobs.reasoning_in_content = reasoning_in_content;
    knobs.model_call_text = model_call_text;
    knobs.default_chat_template_kwargs = default_chat_template_kwargs;
    knobs.mtp = mtp || !dflash_dir.empty();  // the throughput line's MTP group (the drafter reports through it)
    knobs.stats_interval_s = stats_interval_s;
    knobs.world = world;
    knobs.position_ceiling = position_ceiling;
    knobs.kv_pool_tokens = pool_tokens;
    knobs.rope_scaling = rope_scaling;

    // ---- world > 1: the fabric (Stage 4b) ------------------------------
    if (graph_world) {
      // ALLOCATION DISCIPLINE (the burst-wedge lesson): the pick
      // scratch pins BEFORE the bus world forms; nothing allocates
      // between collectives.
      uint16_t* pick_scratch = nullptr;
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&pick_scratch),
                                 sizeof(uint16_t) * dgpp::kPickScratchElems(world),
                                 cudaHostAllocDefault));
      // The sampler's two tables (the candidate/LSE fold and the fallback
      // gather), pinned before the world forms like the pick scratch.
      PinnedWords sample_prefix(dgpp::fabric_sampling_prefix_scratch_elems(world));
      PinnedWords sample_gather(dgpp::sampling_gather_scratch_elems(family->vocab_size()));
      std::unique_ptr<dgpp::net::CollectiveBus> bus;
      try {
        // The activation exchange gathers intermediate slices in place of
        // folding a full hidden row per route. Size all send, receive and
        // staging rings for the collectives this placement actually uses.
        const size_t slot_bytes = ergo_activation_gather && ergo_family && ergo_family->cfg.num_moe_layers() > 0
                                      ? dgpp::ErgoExchangeLayout::from_config(ergo_family->cfg, world)
                                            .decode_slot_bytes(decode_rows)
                                      : family->lat_slot_bytes(decode_rows);
        dgpp::net::BusOptions bus_options = dgpp::fabric_bus_options(
            rank, world, fabric_port, peer, rendezvous_timeout_ms, slot_bytes);
        bus_options.graph_nodes_per_variant += extra_graph_nodes;
        if (bulk_pace_gbps >= 0) bus_options.bulk_pace_gbps = bulk_pace_gbps;
        if (bulk_inflight >= 0) bus_options.bulk_inflight_per_lane = bulk_inflight;
        bus_options.profiling = bus_profiling;
        bus_options.latency_transport = bus_transport;
        // On four ranks with two rails, wait on the trailer of a wide
        // verification batch before reading the payload. The bus keeps
        // the ordinary grid for small messages and other topologies.
        bus_options.write_trailer_wait = bus_transport == dgpp::net::BusLatencyTransport::kWrite;
        // The bus selects two-stage reductions by message size and rails.
        const bool glimmer = dynamic_cast<const GlimmerFamily*>(family.get()) != nullptr;
        // Hy4.1 also gathers disjoint projection columns on the two-rail graph.
        if (split_glm || nemo || glimmer || dynamic_cast<const Hy41Family*>(family.get()))
          bus_options.write_two_stage = bus_options.write_trailer_wait && world == 4;
        if (flash)
          bus_options.write_two_stage = bus_options.write_trailer_wait && world == 4 &&
                                        flash->cfg.hidden_size == 5120 && flash->cfg.num_hidden_layers == 40;
        bus_options.pair_bulk_segments = (nemo && world == 3 && bus_options.write_trailer_wait) ||
            ((nemo || glimmer) && (partitioned_bus || bus_options.write_two_stage)) ||
            (collective_transport == "flag" && std::string_view(family->name()) == "ergo") ||
            (prefill_replicate_attention && std::string_view(family->name()) == "deepseek_v41" &&
             (collective_transport == "flag" || bus_options.write_two_stage));
        bus_options.token_owned_graphs = route_graph_nodes > 0 || ((nemo || exchange_graph_nodes > 0) && partitioned_bus);
        bus = std::make_unique<dgpp::net::CollectiveBus>(bus_options);
        std::string err;
        if (!bus->start(&err))
          throw std::runtime_error("rank " + std::to_string(rank) +
                                   " bus start: " + err);

        // The journal star formed first (above, before either side built a
        // model): rank 0 accepted the full world and pushed the settings
        // record, so every rank here runs the same shape. A short world was
        // refused there, with the reason in the log.

        // NemoChonk and DeepSeek-V4.1-Flash use stream-ordered reductions.
        // DGPP_DSV41_EAGER_FOLD=1 selects host-driven folds for DeepSeek.
        const bool stream_folds = nemo || family_name == "hy_v4_flash" ||
                                  (std::string(family->name()) == "deepseek_v41" &&
                                   std::getenv("DGPP_DSV41_EAGER_FOLD") == nullptr) ||
                                  std::string(family->name()) == "deepseek_v4";
        std::unique_ptr<dgpp::BoundaryReducer> reducer_owner;
        if (stream_folds)
          reducer_owner = std::make_unique<dgpp::BusStreamReducer>(*bus);
        else if (partitioned_bus && ergo_activation_gather && ergo_family && ergo_family->cfg.num_moe_layers() > 0) {
          // Keep the TP4 prefill crossover at the four-request setting.
          // Doubling the graph capacity to 64 rows otherwise turns a
          // 527-token output gather into two zero-padded all-reduces.
          const auto layout = dgpp::ErgoExchangeLayout::from_config(ergo_family->cfg, world);
          reducer_owner = std::make_unique<dgpp::BusBoundaryReducer>(*bus, 60000, layout.decode_slot_bytes(32));
        } else
          reducer_owner = std::make_unique<dgpp::BusBoundaryReducer>(*bus);
        if (world > 1)
          DGPP_LOG_INFO("rank {}: boundary reducer {}", rank,
                        stream_folds ? "stream-ordered (the folds launch on the model stream)"
                                     : "host-driven");
        // A world of one folds nothing: the model runs without a boundary
        // reducer (the graph engine's recorder still binds for captures,
        // where its record hooks are the identity).
        dgpp::BoundaryReducer* const model_reducer = world > 1 ? reducer_owner.get() : nullptr;
        dgpp::prepare_serving_process(rank);
        check_rank_memory();
        const auto t_model = std::chrono::steady_clock::now();
        dgpp::log_memory_ledger(std::format("rank {} after the bus", rank));
        family->build_model(model_reducer, rank, world, /*fabric=*/true, forward_rows, pool_tokens,
                            max_concurrency, mtp, decode_rows);
        install_runtime(bus.get());
        dgpp::log_memory_ledger(std::format("rank {} after the model", rank));
        DGPP_LOG_INFO(
            "rank {}: model constructed in {:.1f}s (resident, {} request "
            "slots, {}-token pool in {}, {}-row forwards)",
            rank,
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          t_model)
                .count(),
            max_concurrency, pool_tokens, family->kv_format_name(),
            forward_rows);

        // The prefix cache's arena (M7): as many snapshot slots as the
        // budget holds; every rank computes the same count from the same
        // geometry, and the warm record carries rank 0's for the peers to
        // check against.
        const int prefix_slots = prefix_arena_slots(family->model_snapshot_bytes(), arena_gib);
        DGPP_LOG_INFO(
            "rank {}: prefix cache {} — {} snapshot slot(s) of {:.1f} MiB "
            "({:.2f} GiB asked)",
            rank, prefix_slots > 0 ? "on" : "off", prefix_slots,
            static_cast<double>(family->model_snapshot_bytes()) / (1024.0 * 1024.0),
            prefix_cache_gib);
        // The admission policy every rank runs (M6 6d): rank 0's, carried
        // by the warm record; a peer's own flags yield to it.
        dgpp::sched::AdmissionPolicy peer_policy = knobs.admission;
        int peer_prefix_slots = prefix_slots;
        std::string rank0_config;  // the warm record's config digest
        // The engine behind the scheduler's interface: the graph engine's
        // holder (its warm-up needs the adapter) or the eager adapter. Both
        // die before the model (family->destroy_model at every exit).
        std::unique_ptr<ServeGraphEngine> graph_holder;
        std::unique_ptr<dgpp::sched::SchedulerEngine> engine;
        const auto engine_ptr = [&]() -> dgpp::sched::SchedulerEngine* {
          return graph_holder ? graph_holder->engine() : engine.get();
        };
        const auto engine_release = [&] {
          graph_holder.reset();
          engine.reset();
          family->destroy_model();
        };
        const auto start_warm = [&](dgpp::sched::SchedulerEngine* eng) {
          // Any rank can be last out of cold checkpoint loading. Wait on TCP
          // before launching collectives, whose deadlines bound execution,
          // not disk I/O on a peer. Apply the same hold to graph and eager serving.
          // The readiness lines carry each rank's NVMe cache candidate (the
          // previous run's index digest): rank 0 adopts only when every
          // rank holds the same one, and says so on the warm record.
          const bool persisted = nvme_cache && nvme_cache_persist;
          if (rank == 0) {
            if (journal) {
              std::vector<std::pair<int, std::string>> notes;
              // A peer can still be copying its tables from shared storage
              // when this rank has a warm cache. Match the launcher's cold
              // boot allowance here, leaving transport deadlines unchanged.
              const int ready_ms = family->has_ngram_table() && !dgpp::ngram_cache_dir().empty()
                                       ? std::max(rendezvous_timeout_ms, 3600000)
                                       : rendezvous_timeout_ms;
              if (!journal->wait_peers_ready(ready_ms,
                                             [rank] { return peer_should_stop(rank); }, &notes)) return false;
              bool adopt = false;
              if (persisted) {
                const std::string own = eng->disk_candidate_digest();
                adopt = own != "0";
                for (const auto& [peer, note] : notes)
                  if (note != own) {
                    if (adopt)
                      DGPP_LOG_INFO("rank 0: NVMe cache: rank {}'s previous index ({}) is not rank 0's ({})", peer,
                                    note.empty() ? "none" : note, own);
                    adopt = false;
                  }
                DGPP_LOG_INFO("rank 0: NVMe cache: {}",
                              adopt ? "every rank holds the same previous index; the world adopts it"
                                    : (nvme_cache_reuse_binding.empty()
                                           ? "no previous index every rank holds; the slabs start fresh"
                                           : "no previous index every rank holds; explicit reuse refused"));
                eng->disk_adopt(adopt);
              }
              journal->broadcast(dgpp::serve::encode_journal_warm(
                  knobs.admission, prefix_slots, config_digest, adopt));
            }
            return true;
          }
          reader->send_ready(persisted ? eng->disk_candidate_digest() : std::string());
          bool adopt = false;
          const bool ok = dgpp::serve::wait_journal_warm(
              &*reader, [rank] { return peer_should_stop(rank); },
              &peer_policy, &peer_prefix_slots, &rank0_config, &adopt);
          if (ok && persisted) eng->disk_adopt(adopt);
          return ok;
        };
        if (decode_graph) {
          std::unique_ptr<ServeGraphEngine> graph_engine =
              family->make_graph_engine(bus.get(), rank, world, pick_scratch, graph_batch_min_live,
                                        sample_prefix.data, sample_gather.data, sampling_candidates,
                                        &grammar_vocab, prefix_slots, mtp_depth, compact_batches, lookup_tail);
          knobs.admission = dgpp::serve::resolve_prefill_policy(
              knobs.admission, *graph_engine->engine(), prefill_early_admission_override);
          peer_policy = knobs.admission;
          {
            // Name the sizing policy outright: a field operator with both
            // targets at zero had to infer fixed budgeting from the
            // metrics (2026-10-21).
            const auto& adm = knobs.admission;
            const bool adaptive = adm.prefill_budget_tokens > 0 &&
                                  (adm.decode_gap_target_ms > 0 || adm.first_token_target_ms > 0);
            const std::string sizing =
                adm.prefill_budget_tokens <= 0 ? std::string()
                : adaptive ? "; adaptive: decode-gap target " + std::to_string(adm.decode_gap_target_ms) +
                                 " ms, first-token target " + std::to_string(adm.first_token_target_ms) +
                                 " ms (0 = off), explicit budgets are caps"
                           : "; fixed budgets (both latency targets 0)";
            DGPP_LOG_INFO("rank {}: prefill budget {} tokens/tick (0 = full prompt), {} with nothing decoding{}{}",
                          rank, adm.prefill_budget_tokens,
                          adm.prefill_idle_budget_tokens > 0 ? adm.prefill_idle_budget_tokens : adm.prefill_budget_tokens,
                          graph_engine->engine()->prefill_group_advance() ? "; in-flight prompts share one walk" : "",
                          sizing);
          }
          graph_engine->set_proposal_temperature_scale(static_cast<float>(mtp_draft_temperature));
          graph_engine->set_block_verify(mtp_verify == "block");
          graph_engine->set_decode_pdl(decode_pdl);
          graph_engine->set_prefill_group(prefill_group);
          graph_engine->set_lookup_drafts(lookup_draft, lookup_nmin, lookup_nstrong, lookup_agree);
          if (lookup_draft && !dflash_dir.empty())
            DGPP_LOG_INFO("rank {}: context-lookup drafting on (nstrong {}): a request decoding alone verifies the "
                          "continuation of a match from beyond the draft model's reach in place of its block",
                          rank, lookup_nstrong);
          else if (lookup_draft)
            DGPP_LOG_INFO("rank {}: context-lookup drafting on (nmin {}/nstrong {}/agree {}): strong "
                          "prompt-history matches replace MTP drafts within the verify rows",
                          rank, lookup_nmin, lookup_nstrong, lookup_agree);
          if (lookup_tail > 0)
            DGPP_LOG_INFO("rank {}: lookup tail mode: {} extra verify rows past the MTP block (fewer batch "
                          "slots for a longer block while copying)",
                          rank, lookup_tail);
          if (!prefill_group) DGPP_LOG_INFO("serve: cold prompts prefill one per walk (engine.prefill_group false)");
          if (!dflash_dir.empty()) graph_engine->configure_block_rows_budget(dflash_batch_rows);
          if (mtp_verify == "block")
            DGPP_LOG_INFO("rank {}: sampled chains decided by block verification (engine.mtp_verify block)", rank);
          if (mtp) {
            const bool greedy_draft = mtp_draft == "greedy" || (mtp_draft == "auto" && family->greedy_draft_default());
            graph_engine->set_proposal_drafts(!greedy_draft);
            DGPP_LOG_INFO("rank {}: sampled requests draft {} (engine.mtp_draft {})", rank,
                          greedy_draft ? "the draft's argmax, accepted with probability P(draft)"
                                       : "a draw from the draft's distribution under the ratio verify",
                          mtp_draft);
          } else if (!dflash_dir.empty()) {
            // The block drafter's rule for sampled requests (engine.mtp_draft):
            // the recorded walk draws each draft from the selector's softmax
            // and the verify tests it by the ratio rule (the reference
            // speculator's form), or the argmax walk under the P(draft)
            // accept ("greedy"). "auto" is the family's default, as on the
            // bundled draft's branch above. Exact either way. Only an argmax
            // draft takes the scheduled verify depth.
            const bool greedy_draft = mtp_draft == "greedy" || (mtp_draft == "auto" && family->greedy_draft_default());
            graph_engine->set_proposal_drafts(!greedy_draft);
            DGPP_LOG_INFO("rank {}: the DFlash2 block proposal ({} drafts a step) on the decode graph; sampled "
                          "requests {} (engine.mtp_draft {}, draft temperature {} x the request's)",
                          rank, family_name == "bailing_moe_v3_vl" ? 5 : dgpp::kSpecRows - 1,
                          greedy_draft ? "take the walk's argmax, accepted with probability P(draft)"
                                       : "draw each draft from the selector's softmax under the ratio verify",
                          mtp_draft, mtp_draft_temperature);
          }
          enable_nvme_cache(graph_engine->engine());
          dgpp::sched::SchedulerEngine* const warm_engine = graph_engine->engine();
          if (mtp_schedule) {
            // The value of decode time: the configured throughput, or the
            // reservation rate of the configured curve (a plain step's).
            const float lambda = mtp_schedule_lambda > 0.0
                                     ? static_cast<float>(mtp_schedule_lambda)
                                     : dgpp::verify_reservation_lambda(static_cast<float>(mtp_schedule_base_ms),
                                                                       static_cast<float>(mtp_schedule_row_ms));
            graph_engine->set_sampled_schedule_scale(static_cast<float>(mtp_schedule_sampled_scale));
            graph_engine->set_sampled_schedule_drawn(mtp_schedule_drawn);
            graph_engine->configure_verify_schedule(true, static_cast<float>(mtp_schedule_row_ms), lambda,
                                                    mtp_schedule_min_depth,
                                                    static_cast<float>(mtp_schedule_base_ms), mtp_schedule_adapt,
                                                    mtp_schedule_options, mtp_schedule_max_live);
            if (mtp_schedule_per_request) {
              // For the TP2 rank-blocked pack, also narrow the next DSpark
              // proposal block on short scalar passes. The graph engine
              // checks the confidence head and available depth.
              const bool adapt = world == 4 || (world == 2 && rank_blocked_flash);
              graph_engine->configure_schedule_per_request(true, reuse_graphs, adapt && !mtp_schedule_best_option);
            }
            graph_engine->set_schedule_best_option(mtp_schedule_best_option);
            if (mtp_schedule_best_option)
              DGPP_LOG_INFO("rank {}: between the recorded verify depths a step takes the one of the largest expected "
                            "gain (engine.mtp_schedule_best_option)",
                            rank);
          }
          // Record every graph variant now, on every rank at this same
          // point, so no capture pauses a live stream later. The warm-up
          // is a run of collectives, so the journal releases it only after
          // every rank has finished constructing its model and engine.
          if (!start_warm(warm_engine)) {
            graph_engine.reset();
            family->destroy_model();
            cudaFreeHost(pick_scratch);
            bus->stop();
            DGPP_LOG_INFO("rank {}: exited cleanly", rank);
            return 0;
          }
          dgpp::log_memory_ledger(std::format("rank {} after the graph engine", rank));
          const auto t_warm = std::chrono::steady_clock::now();
          graph_engine->warm_captures(std::vector<int64_t>(4, 0));
          dgpp::log_memory_ledger(std::format("rank {} after the warm capture", rank));
          DGPP_LOG_INFO(
              "rank {}: graph variants warm-captured in {:.2f}s",
              rank,
              std::chrono::duration<double>(
                  std::chrono::steady_clock::now() - t_warm)
                  .count());
          graph_holder = std::move(graph_engine);
        } else {
          engine = family->make_eager_engine(
              max_concurrency,
              dgpp::make_fabric_pick(bus.get(), rank, world, pick_scratch, family->vocab_size()),
              dgpp::make_fabric_sample(bus.get(), rank, world, sample_prefix.data, sample_gather.data,
                                       family->vocab_size()),
              &grammar_vocab, prefix_slots);
          knobs.admission = dgpp::serve::resolve_prefill_policy(
              knobs.admission, *engine, prefill_early_admission_override);
          peer_policy = knobs.admission;
          enable_nvme_cache(engine.get());
          // The eager fabric path exchanges the warm record too: it
          // carries the admission policy (no capture to start here).
          if (!start_warm(engine.get())) {
            engine_release();
            cudaFreeHost(pick_scratch);
            bus->stop();
            return 0;
          }
        }

        if (rank != 0 && !rank0_config.empty() && rank0_config != config_digest) {
          // The configuration check: this rank would run a
          // different world than rank 0 — a different model, world size,
          // fabric port or engine knob. The op streams could never agree;
          // refuse before the first tick, naming what this rank runs (rank
          // 0's log has its own line).
          DGPP_LOG_ERROR(
              "rank {}: configuration differs from rank 0's (digest {} vs {}); "
              "this rank runs: {} — refusing to serve",
              rank, config_digest, rank0_config, effective_config);
          return 1;
        }
        if (rank != 0) {
          // THE PEER: no HTTP, no tokenizer — journal records carry
          // prompt ids (rank 0 already tokenized). Apply, tick,
          // repeat: this loop is the whole peer (§11's mirror). The
          // scheduler is constructed with rank 0's queue_limit — the
          // streams are identical, so the bound must be too.
          if (peer_policy != knobs.admission)
            DGPP_LOG_WARN(
                "rank {}: admission policy from rank 0's warm record ({} / "
                "window {}) overrides this rank's flags ({} / {})",
                rank, dgpp::sched::AdmissionPolicy::name(peer_policy.mode),
                peer_policy.window_tokens,
                dgpp::sched::AdmissionPolicy::name(knobs.admission.mode),
                knobs.admission.window_tokens);
          if (peer_prefix_slots != prefix_slots)
            DGPP_LOG_WARN(
                "rank {}: prefix cache slots from rank 0's warm record ({}) "
                "override this rank's {} (the arena must hold them)",
                rank, peer_prefix_slots, prefix_slots);
          dgpp::sched::Scheduler sched(engine_ptr(), eos, queue_limit, peer_policy,
                                     peer_prefix_slots);
          sched.set_keep_retired(false);  // as rank 0's service: no history
          dgpp::serve::OpStreamObserver oplog;
          open_ops_file(&oplog, "serve_rank" + std::to_string(rank) + ".ops");
          sched.set_observer(&oplog);
          dgpp::serve::ThroughputLog stats(stats_interval_s, rank, mtp);
          std::unique_ptr<dgpp::serve::RankMetricsServer> rank_metrics;
          if (metrics_port != 0) {
            const std::string bind = metrics_bind.empty() ? std::string("127.0.0.1") : metrics_bind;
            rank_metrics = std::make_unique<dgpp::serve::RankMetricsServer>(
                metrics_port, bind, dgpp::serve::RankIdentity{rank, world, DGPP_VERSION, DGPP_GIT_SHA},
                &bus->completion_epoch());
            rank_metrics->publish(sched.meters(), 0);
            DGPP_LOG_INFO("rank {}: metrics on http://{}:{}/metrics/prometheus", rank, bind,
                          rank_metrics->port());
          }
          DGPP_LOG_INFO("rank {}: following rank 0's journal (admission {}, window {})",
                        rank, dgpp::sched::AdmissionPolicy::name(peer_policy.mode),
                        peer_policy.window_tokens);
          dgpp::serve::run_journal_peer(
              &sched, &*reader, [rank] { return peer_should_stop(rank); },
              [rank, &oplog] {
                // Rank 0's journal closed while this rank is inside a tick
                // — a collective rank 0 will never complete. The v1 failure
                // semantics: flush the op stream (what was committed here)
                // and exit nonzero at once, never wait on the bus watchdog.
                DGPP_LOG_ERROR(
                    "rank {}: rank 0's journal closed under a collective — "
                    "the world is over; exiting with status 3",
                    rank);
                oplog.flush();
                std::fflush(nullptr);
                std::_Exit(3);
              },
              /*watch_poll_ms=*/100, &oplog, &stats,
              [&rank_metrics](const dgpp::sched::Scheduler::Meters& m, int64_t ticks) {
                if (rank_metrics) rank_metrics->publish(m, ticks);
              });
          oplog.flush();
          engine_release();
          cudaFreeHost(pick_scratch);
          bus->stop();
          DGPP_LOG_INFO("rank {}: exited cleanly", rank);
          return 0;
        }
        dgpp::serve::OpStreamObserver oplog;  // rank 0's audit leg
        open_ops_file(&oplog, "serve_rank0.ops");
        const int rc = serve_openai(engine_ptr(), family->vocab_size(), generation_eos, ckpt,
                                    model_display, knobs, no_eos, boot_s(), journal ? &*journal : nullptr, &oplog,
                                    family->name(), family->model_opens_thinking(), family->reasoning_efforts(),
                                    &bus->completion_epoch());
        engine_release();
        cudaFreeHost(pick_scratch);
        bus->stop();
        return rc;
      } catch (...) {
        if (pick_scratch) cudaFreeHost(pick_scratch);
        throw;
      }
    }

    // ---- world 1: the local reference (Stage 4a) -----------------------
    dgpp::prepare_serving_process(/*rank=*/0);
    check_rank_memory();
    const auto t_model = std::chrono::steady_clock::now();
    family->build_model(/*reducer=*/nullptr, /*rank=*/0, /*world=*/1, /*fabric=*/false, forward_rows,
                        pool_tokens, max_concurrency, /*mtp=*/false, decode_rows);
    install_runtime(nullptr);
    DGPP_LOG_INFO(
        "serve: model constructed in {:.1f}s (streaming, {} request slots, "
        "{}-token pool in {}, {}-row forwards)",
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      t_model)
            .count(),
        max_concurrency, pool_tokens, family->kv_format_name(),
        forward_rows);

    const int prefix_slots = prefix_arena_slots(family->model_snapshot_bytes(), arena_gib);
    DGPP_LOG_INFO("serve: prefix cache {} — {} snapshot slot(s) of {:.1f} MiB",
                  prefix_slots > 0 ? "on" : "off", prefix_slots,
                  static_cast<double>(family->model_snapshot_bytes()) / (1024.0 * 1024.0));
    std::unique_ptr<dgpp::sched::SchedulerEngine> engine = family->make_eager_engine(
        max_concurrency, dgpp::make_w1_pick(family->vocab_size()), dgpp::make_w1_sample(family->vocab_size()),
        &grammar_vocab, prefix_slots);
    knobs.admission = dgpp::serve::resolve_prefill_policy(
        knobs.admission, *engine, prefill_early_admission_override);
    enable_nvme_cache(engine.get());
    const int rc = serve_openai(engine.get(), family->vocab_size(), generation_eos, ckpt,
                                model_display, knobs, no_eos, boot_s(), /*journal=*/nullptr,
                                /*oplog=*/nullptr, family->name(), family->model_opens_thinking(),
                                family->reasoning_efforts());
    engine.reset();
    family->destroy_model();
    return rc;
  } catch (const std::exception& e) {
    DGPP_LOG_ERROR("serve: {}", e.what());
    return 1;
  }
}
