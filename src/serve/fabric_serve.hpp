#pragma once
// Admission journal for synchronizing schedulers across ranks (DESIGN §11).
// Rank 0 accepts HTTP requests and sends newline-framed JSON over a TCP star:
//
//   {"op":"settings", ...}       model, world and engine settings, sent first
//   {"op":"warm","adm":{...},"pc":N,"cfg":"<digest>","da":1}
//   {"op":"tick","s":[{"id":"…","p":[ids],"m":N,"b":[...],"nc":1}],"c":["id"],"dk":[[op,1]],"pd":D,"od":F}
//   {"op":"stop"}
//
// The NVMe cold tier (issue #26) adds the journal's one return path: a
// peer writes "disk <op> <0|1>\n" when its tier finishes an op; rank 0
// reads those lines between passes, and once every rank (itself
// included) has reported an op it journals the world's verdict in the
// next tick's "dk" — ok only when every rank succeeded — which every
// scheduler applies before that tick.
//
// The settings record precedes model construction. Warm supplies admission
// settings and prefix slot count, checks the configuration digest and
// coordinates graph warm capture before the first tick. A tick carries
// accepted submissions and cancellations; p contains token IDs, b the
// prompt boundaries and nc the cache opt-out flag. Rejected HTTP requests
// stay on rank 0. Tokens, retirements and cache decisions are derived by
// each scheduler from the same inputs.
//
// Rank 0 broadcasts each tick after draining submissions and before calling
// sched.tick(). Peers apply the record and execute that tick. Collectives
// keep engine operations aligned, so stop and subsequent records are
// handled between ticks. A peer rejecting an admitted request is a fatal
// scheduler divergence.
//
// od is rank 0's FNV-1a operation-stream fold after the previous tick; pd
// is its prefix-decision digest. Peers compare their own values before
// applying the record and report the tick on a mismatch. Shutdown hashes
// compare the complete streams.
//
// Journal watches detect socket closure even while an engine is inside a
// collective. Rank 0 fails active streams after their completed tokens;
// peers exit on loss of rank 0. The bus watchdog handles silent node loss.
// There is no failover within a running world.
#include <atomic>
#include <cstdio>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "kernels/exl3_moe_policy.hpp"
#include "kernels/rope_scaling.hpp"
#include "sched/scheduler.hpp"
#include "net/tcp.hpp"
#include "serve/generation_service.hpp"
#include "serve/serve_stats.hpp"

namespace dgpp::serve {

// The audit tap on the engine event stream. The fabric run attaches
// one on every rank (rank 0 through GenerationService::set_audit_
// observer, peers through Scheduler::set_observer) and the
// verification hashes the per-rank texts against each other — the
// smoke's md5 procedure, serving edition. The format is deliberately
// deterministic and rank-independent: same events in the same order
// MUST produce the same bytes on every rank. Appends happen on the
// engine thread; readers (the run's exit write, the tests' live polls)
// take copies under the lock.
class OpStreamObserver final : public dgpp::sched::SchedulerObserver {
 public:
  void on_token(const std::string& id, int64_t token,
                int steps_done) override;
  void on_retire(const std::string& id,
                 const dgpp::sched::Scheduler::Result& result) override;
  void on_grow(const std::string& id, int64_t reserved_tokens) override;
  void on_prefix(const std::string& id, const char* op, int64_t position,
                 int slot) override;
  // The stream so far, when held in memory (the tests' live polls; ""
  // once open() streams it to a file).
  std::string text() const;
  // Streams every line to `path` as it is recorded (the file truncated
  // here, flushed at every retire and by flush()) instead of holding the
  // run's whole stream in memory until an exit-time write — the op stream
  // on disk at every moment, a killed rank's evidence included, and a
  // process that does not grow with its traffic (2026-09-13: 37 bytes per
  // generated token for the process's lifetime). False when the file
  // cannot be opened; the stream then stays in memory as before.
  bool open(const std::string& path);
  void flush();
  OpStreamObserver() = default;
  ~OpStreamObserver();
  // The running FNV-1a fold of every line recorded so far (the journal's
  // "od", the continuous drift check).
  bool has_digest() const override { return true; }
  uint64_t digest() const override;

 private:
  void append(const std::string& line, bool flush = false);  // under the lock
  mutable std::mutex mutex_;
  std::string text_;
  std::FILE* file_ = nullptr;   // the sink once open()
  bool write_failed_ = false;   // the short write logged once
  uint64_t digest_ = 0xcbf29ce484222325ull;
};

// ---- wire codec ----------------------------------------------------------

std::string encode_journal_tick(const GenerationService::PassEvents& events);
std::string encode_journal_stop();
// The warm record carries rank 0's admission policy (M6 6d) and its prefix
// cache slot count (M7): every rank's scheduler must run the same ones,
// and the peers take them from here.
std::string encode_journal_warm(
    const dgpp::sched::AdmissionPolicy& policy = dgpp::sched::AdmissionPolicy{},
    int prefix_slots = 0,
    const std::string& config_digest = "",
    bool disk_adopt = false);

// The settings record (2026-09-06, the productionizing pass): what rank 0
// pushes to every peer over the journal BEFORE anything builds — the first
// record a peer reads. The head is the one source of the world's shape:
// the model, the world size, the fabric port and every engine knob that
// shapes the op stream; a peer's own flags or file yield to it (logged
// when they differed). The effective-config digest on the warm record
// then holds by construction and stays as an assertion.
struct WorldSettings {
  std::string runtime_adapter_id;  // empty keeps ordinary serving unchanged
  std::string version;     // rank 0's dgpp version: a mixed-version world refuses to form
  std::string model;       // the HF model id ("" when rank 0 ran from a directory)
  std::string checkpoint;  // rank 0's checkpoint directory (a peer without an id uses it)
  int world = 1;
  int fabric_port = 0;
  int max_concurrency = 0;
  int64_t kv_capacity = 0;
  std::string kv_dtype = "bf16";  // the latent cache's format
  std::string ngram_table = "resident";  // the Qwen n-gram table's residency
  bool qwen4_fp8_batch_parity = false;
  std::string fp8_head = "gemv";         // Qwen head: gemv | mma (opt-in)
  std::string draft_head = "exact";      // the MTP draft head's read: exact | screen (2026-10-13)
  int draft_head_blocks = 32;            // the screen's candidate cap in 128-row blocks
  std::string dense_weights = "checkpoint";  // the Qwen dense stack's form
  std::string mtp_expert_format = "fp8";      // the Qwen MTP draft experts: fp8 | bf16_fused
  std::string bf16_weights = "checkpoint";   // the bf16 decode weights' resident form: checkpoint | bf12 | bf12+bf16
  std::string draft_vocab;                   // the Qwen draft head's vocabulary slice (.npy of ids); empty = whole
  bool prefill_bf16_partials = false;        // the opt-in prefill levers (2026-09-30); absent legacy field = off
  bool prefill_fold_scales = false;
  bool prefill_fp8_gemm = false;
  bool prefill_fp8_experts = false;  // the Qwen4 routed experts' UE8M0 re-encode + block-scaled prefill (opt-in)
  bool prefill_fp8_per_tensor = false;  // the Qwen3.8-27B per-tensor prefill recipe (opt-in)
  std::string prefill_activations = "bf16";  // "native": the checkpoint's activation recipe on prefill rows
  std::string activations = "bf16";  // MiniMax and Inkling 2 targets: every row, including decode
  // Inkling 2's loop guidance (engine.loop_guidance*).
  bool windowed_kv = false;  // bound local K/V by the trained attention mask
  int window_prefix_histories = 0;  // target full windows, zero estimates from request slots and cuts
  bool loop_guidance = false;
  float loop_guidance_strength = 0.0f;
  std::string prefill_attention = "bf16";    // Qwen3.5 / Flash-Next attention over an fp8 pool
  std::string decode_attention = "bf16";     // Flash-Next QSA: bf16 or native fp8 compute
  std::string dflash_model;             // the DFlash2 drafter (Qwen3.8-27B, world 1); empty: none
  bool dflash_attention_mix = false;  // learned HC mix at the next attention site
  bool dflash_verify_graph = true;
  bool prefill_group = true;  // engine.prefill_group (2026-10-05): every rank admits the same way
  // engine.l2_prefetch* (2026-10-05): every rank prefetches the same way (the step's timing).
  bool l2_prefetch = true, l2_prefetch_merge = true;
  std::string l2_prefetch_form = "load", l2_prefetch_full_form = "16x8", l2_prefetch_boundary_rate = "light",
              l2_prefetch_layer_rate = "light";
  std::string l2_prefetch_ffn_rate;
  int l2_prefetch_window_mib = 12, l2_prefetch_boundary_window_mib = 20;
  bool dflash_draft_batch = true;
  int dflash_depth = 0;
  std::string dflash_weights = "checkpoint";  // engine.dflash_weights: every rank serves the drafter the same way
  std::string expert_gemm = "wide";          // the packed expert GEMM's form (2026-09-30); absent legacy field = wide
  int expert_gemm_prefetch = 3;
  bool expert_tile_list = true;
  bool expert_gemm_pair = false;
  bool ngram_prestage = true;
  int ngram_cache_keep_mib = 0;
  std::string prefill = "bounded";           // the DeepSeek-V4.1 prefill mode: bounded | exact
  int dory_loops = 0;                  // engine.dory_loops (Dory1.0-4B, world 1 only; 0 = the checkpoint's)
  std::string dory_kv_cache = "per_loop";    // engine.dory_kv_cache: per_loop | last_loop
  std::string prefill_dense = "auto";        // family default | tile | streaming
  bool prefill_fold_overlap = true;
  bool prefill_replicate_attention = false;  // Keep all encoder head shards for TP4 prefill
  bool decode_pdl = true;                    // the decode graph's kernel edges programmatic          // the DeepSeek-V4.1 prefill's boundary folds under the other row block's compute
  std::string prefill_window = "flash";      // the DeepSeek-V4.1 prefill's window attention: flash | scalar
  std::string decode_window = "flash";       // the DeepSeek-V4.1 decode's window attention: flash | scalar
  Exl3MoePolicy exl3_moe;
  std::string profiling = "off";
  std::string collective_transport = "write"; // the latency collectives' transport: write | flag | send
  bool ergo_token_owned_decode = false;
  bool ergo_activation_gather = false;        // engine.ergo_activation_gather
  std::optional<dgpp::RopeScaling> rope_scaling;  // the opt-in YaRN ramp: absent = plain
  std::string embed_sharding = "replicated";  // the full GLM-5.3's embedding: replicated | vocab
  std::string mtp_head = "checkpoint";        // the full GLM-5.3 draft head: checkpoint | fp8
  std::string attention_weights = "checkpoint";  // the full GLM-5.3 attention projections: checkpoint | int4
  // The DeepSeek-V4.1 index budget (engine.index_topk / candidate_topk_blocks /
  // candidate_block_size, 2026-10-18): 0 = the checkpoint's. Every rank
  // selects the same entries or the ranks' attention diverges.
  int index_topk = 0;
  int candidate_topk_blocks = 0;
  int candidate_block_size = 0;
  int default_max_tokens = 0;
  int queue_limit = 0;
  bool no_eos = false;
  bool compact_batches = false;
  bool decode_graph = false;
  bool mtp = false;
  int mtp_depth = 1;  // draft tokens per step
  // The scheduled verify depth and its constants (identical on every rank:
  // the depth decision must agree across the world).
  bool mtp_schedule = false;
  double mtp_schedule_row_ms = 8.0;
  double mtp_schedule_base_ms = 28.0;
  double mtp_schedule_lambda = 0.0;
  int mtp_schedule_min_depth = 1;
  int mtp_schedule_options = 0;
  int mtp_schedule_max_live = 0;
  bool mtp_schedule_adapt = true;
  bool mtp_schedule_per_request = false;  // engine.mtp_schedule_per_request
  bool mtp_schedule_best_option = false;  // engine.mtp_schedule_best_option
  double mtp_schedule_sampled_scale = 0.93;  // engine.mtp_schedule_sampled_scale
  bool mtp_schedule_drawn = false;  // engine.mtp_schedule_drawn
  std::string mtp_draft = "auto";  // engine.mtp_draft: every rank resolves the same rule
  double mtp_draft_temperature = 1.0;  // engine.mtp_draft_temperature: every rank draws the same chain
  // engine.lookup_draft*: every rank fuses the same drafts (deterministic
  // off the same mirrors) — a mismatch would desync the world.
  bool lookup_draft = false;
  int lookup_nmin = 6, lookup_nstrong = 8, lookup_agree = 2;
  int lookup_tail = 0;  // engine.lookup_tail: every rank verifies the same rows
  std::string mtp_verify = "token";  // engine.mtp_verify: every rank decides the chain by the same rule
  int dflash_batch_rows = 0;  // engine.dflash_batch_rows: every rank batches the same rows
  int graph_batch_min_live = 0;
  int sampling_candidates = 0;
  double prefix_cache_gib = 0.0;
  double memory_headroom_gib = 0.0;  // engine.memory_headroom_gib: every rank checks its plan the same way
  std::string admission;
  int admission_window = 0;
  int prefill_budget_tokens = 0;  // settings: -1 = automatic; absent legacy field = disabled
  int prefill_idle_budget_tokens = 0;
  int prefill_chunk_tokens = 0;  // engine.prefill_chunk_tokens; 0: the family's own
  bool nemochonk_prefill_checkpoint = false;
  bool nemochonk_prefill_wy = false;
  bool nemochonk_prefill_mxfp8 = false;
  bool decode_attention_runs = true;  // engine.decode_attention_runs
  bool expert_parallel = false;  // engine.expert_parallel
  int decode_gap_target_ms = 0;  // absent legacy fields retain fixed budgeting
  int first_token_target_ms = 0;
  sched::PrefillLatencyTuning prefill_latency;
  // Unresolved settings: nullopt = engine capability default. Absent legacy
  // fields remain explicitly false; the warm record is always concrete.
  std::optional<bool> prefill_early_admission = false;
  bool prefill_sparse_cuts = false;   // chunks end only where a snapshot can be saved; absent = off
  int prefix_min_tokens = 0;          // the prefix cache's entry floor (2026-09-28); absent legacy field = 0
  bool prefix_head_snapshots = false;  // the head cut (2026-09-28); absent legacy field = off
  bool prefix_partial_hits = false;    // the attach inside an entry (2026-11-13); absent legacy field = off
  bool prefix_shared_read = false;     // one reader per opening; absent field = off
  bool prefix_tail_snapshots = false;  // the snapshot behind an answer's last step (2026-12-05); absent legacy field = off
  int prefix_pin_max_pct = 50;        // the pin cap (2026-10-28); absent legacy field = 50
  double bulk_pace_gbps = 0.0;
  int bulk_inflight = 0;
  int rendezvous_timeout_ms = 0;
  double stats_interval_s = 0.0;
  bool reasoning_in_content = false;
  // The NVMe cold tier (issue #26): on/off and the capacity every rank's
  // slab is sized to (the page count is a decision input, so the world
  // runs one capacity); the path stays each rank's own.
  bool nvme_cache = false;
  double nvme_cache_capacity_gib = 0.0;
  int64_t nvme_cache_min_tokens = 0;
  int64_t nvme_cache_chunk_mib = 64;   // the staging slice (pacing, the memory plan)
  int64_t nvme_cache_max_ops = 4;      // ops started but not committed (a decision input)
  double nvme_cache_reserve_gib = 1.0;  // the pre-flight's free-space reserve
  bool nvme_cache_persist = true;      // the slab outlives the process
  std::string nvme_cache_reuse_binding;  // explicit existing binding, shared by the world
  int64_t nvme_cache_op_timeout_s = 120;  // an op without progress this long fails
  bool operator==(const WorldSettings&) const = default;
};
std::string encode_journal_settings(const WorldSettings& s);
// Canonical effective configuration string used for cross-rank digest checks
// and automatic NVMe prefix-cache binding (config_digest(canonical_world_config(...))).
std::string canonical_world_config(const WorldSettings& s, uint16_t journal_port);

struct JournalRecord {
  bool stop = false;
  bool warm = false;
  bool settings = false;  // the settings record (2026-09-06)
  WorldSettings world_settings;
  bool has_admission = false;  // warm: the policy rode along
  dgpp::sched::AdmissionPolicy admission;
  int prefix_slots = 0;          // warm: rank 0's prefix cache slots
  std::string config_digest;     // warm: rank 0's effective-config digest ("cfg", 2026-09-06)
  bool disk_adopt = false;       // warm: the world adopts its previous NVMe cache index ("da")
  bool has_prefix_digest = false;  // tick: rank 0's digest rode along
  uint64_t prefix_digest = 0;
  bool has_op_digest = false;      // tick: rank 0's op-stream fold rode along
  uint64_t op_digest = 0;
  std::optional<int64_t> prefill_budget;  // leader's adaptive limit for this tick
  std::vector<dgpp::sched::SchedulerRequest> submits;
  std::vector<std::string> cancels;
  std::vector<std::string> stops;  // the stop-string retires,
                                   // applied like cancels ("sp")
  std::vector<dgpp::sched::Scheduler::DiskCommit> disk_commits;  // "dk"
};
// The peer's status line for a finished cold tier op (the return path),
// and its parse; false when the line is not one.
std::string encode_disk_status(uint64_t op, bool ok);
bool decode_disk_status(std::string_view line, uint64_t* op, bool* ok);

// Rank 0's collector of the world's verdicts (issue #26): every rank's
// completion of an op lands here; once all `world` ranks have reported it,
// take_ready() hands the commit out — ok when every rank succeeded — in
// op order.
class DiskCommitCollector {
 public:
  explicit DiskCommitCollector(int world) : world_(world) {}
  void add(int rank, uint64_t op, bool ok);
  std::vector<dgpp::sched::Scheduler::DiskCommit> take_ready();
  size_t pending() const { return pending_.size(); }

 private:
  struct Pending {
    int reports = 0;
    bool ok = true;
    std::vector<int> ranks;
  };
  int world_ = 1;
  std::map<uint64_t, Pending> pending_;
};
// The tick record's cross-rank check (M7): rank 0's prefix-cache digest
// after the previous tick against this rank's. Throws on a mismatch — the
// schedulers' cache decisions diverged, a fabric emergency.
void check_prefix_digest(const JournalRecord& rec,
                         const dgpp::sched::Scheduler& sched);
// The continuous drift check (M9): rank 0's op-stream fold after the
// previous tick against this rank's observer's. Throws on a mismatch,
// naming the tick — the ranks' engine event streams diverged, a fabric
// emergency. A record without "od", or a null observer, checks nothing.
void check_op_digest(const JournalRecord& rec,
                     const dgpp::sched::SchedulerObserver* oplog, int64_t tick);
// Throws on any malformed record — a corrupt journal is a fabric
// emergency, not a condition to paper over.
JournalRecord decode_journal_line(std::string_view line);

// ---- rank 0 ----------------------------------------------------------------

class JournalWriter {
 public:
  // Binds the journal port (0 = ephemeral; see port()) but does not
  // wait for peers — the app binds first so peers can be launched
  // against a known port, then accepts.
  explicit JournalWriter(uint16_t listen_port);

  uint16_t port() const { return listener_.port(); }

  // Accepts world-1 peer connections in any order and reads each one's
  // hello ("hello <rank>\n"), so the
  // connections are known by rank. Throws when the full world fails to
  // land within accept_timeout_ms — a short world cannot serve, and
  // pretending otherwise would wedge every request at its first
  // collective.
  void accept_peers(int world, int accept_timeout_ms);

  // Every peer announces readiness after constructing its model and engine.
  // Hold the warm record until all have arrived, using the startup timeout,
  // so cold loading cannot spend the first collective's execution deadline.
  // Returns false on shutdown; throws on a missing, closed or malformed peer.
  // Every peer's "ready" line; a peer may append a note (the NVMe cache's
  // candidate index digest), returned per rank through `notes`.
  bool wait_peers_ready(int timeout_ms, const std::function<bool()>& should_stop,
                        std::vector<std::pair<int, std::string>>* notes = nullptr);

  // One line to every peer. A peer that cannot take it is a dead
  // member of a live-serving world — the fabric is broken, and this
  // says so loudly.
  void broadcast(const std::string& line);
  void broadcast_payload(const std::string& payload, int timeout_ms);

  // The peer liveness watch (the death discipline above): a thread
  // polling every peer connection each `poll_ms`; the first closed or
  // reset one calls `on_death(rank, why)` ONCE, from the watch thread, and
  // the watch ends. The caller fails the service from that callback
  // (GenerationService::fail_engine is thread-safe) without waiting for a
  // bus watchdog. stop_watch() joins the thread (the destructor too).
  void watch_peers(std::function<void(int, const std::string&)> on_death,
                   int poll_ms = 100);
  void stop_watch();
  // The rank of a closed or reset peer connection, or 0.
  int dead_peer() const;
  // Closes every peer connection now — what rank 0's process exit does;
  // the tests' stand-in for it (the peers see EOF).
  void close_peers();
  // The return path (issue #26): every complete line the peers have
  // written since the last poll, as (rank, line), without blocking. The
  // engine thread's alone (broadcast's too); the death watch only peeks.
  std::vector<std::pair<int, std::string>> poll_peer_lines();
  // Separate research protocol phase: bounded binary replies on the existing
  // journal star. Do not mix with readiness/line replies in the same phase.
  // A shared deadline covers the complete gather, including partial reads.
  std::vector<std::pair<int, std::string>> gather_peer_payloads(size_t max_bytes, int timeout_ms);
  ~JournalWriter();

 private:
  dgpp::net::TcpListener listener_;
  std::vector<dgpp::net::TcpConn> peers_;  // arrival order; peer_ranks_ names them
  std::vector<int> peer_ranks_;
  std::vector<std::string> peer_pending_;  // per peer: the unfinished line
  std::thread watch_;
  std::atomic<bool> watch_stop_{false};
};

// ---- peers ------------------------------------------------------------------

class JournalReader {
 public:
  // Connects to rank 0's journal port, RETRYING within the window: the
  // peer's bus rendezvous can complete before rank 0 binds the journal
  // (a race measured in tens of milliseconds), and a single-shot
  // connect loses it. Throws once the whole window expires — startup
  // is exceptional and the peer wants the reason in its log. Sends the
  // hello ("hello <rank>\n") that names the connection to rank 0.
  JournalReader(const std::string& host, uint16_t port,
                int connect_timeout_ms, int rank);

  // Called after settings and model construction, before waiting for warm.
  void send_ready(const std::string& note = "");

  // The next complete record (newline stripped). false when rank 0's
  // journal closed (clean stop or crash — EOF either way) or the
  // caller's stop flag fired; the two are indistinguishable to the
  // peer on purpose: both mean "the world is over, exit now".
  // A peer with work left after a tick expects another record promptly.
  // The hint applies only to the first wait for this record.
  bool read_line(const std::function<bool()>& should_stop,
                 std::string* line, bool expect_tick = false);
  // Rank 0's connection is closed or reset (nothing consumed; pending
  // records read as alive). The in-tick watch's probe.
  bool rank0_closed() const { return conn_.peer_closed(); }
  // Closes the connection (a peer's death, from rank 0's side — the
  // tests' stand-in for the process going away). shutdown() does it
  // from another thread while the loop reads: the read sees EOF, rank 0
  // sees the FIN.
  void close() { conn_.close(); }
  void shutdown() { conn_.shutdown_rw(); }
  // The return path (issue #26): one status line to rank 0. False when
  // the connection is gone (the loop sees the EOF next).
  bool send_line(const std::string& line);
  // Counterpart to gather_peer_payloads. The caller's control record selects
  // the binary phase; ordinary serving never calls these operations.
  bool send_payload(const std::string& payload, int timeout_ms);
  std::string read_payload(size_t expected_bytes, int timeout_ms);

 private:
  dgpp::net::TcpConn conn_;
  std::string pending_;
  bool busy_poll_ = false;
};

// Before allocating shared window pages, agree on the smallest capacity
// any rank can afford. A plan-only invocation has neither endpoint.
size_t agree_window_histories(JournalWriter* head, JournalReader* peer, size_t local, int timeout_ms);

// The peer's startup hold: blocks until rank 0's warm record. Returns
// false when the journal ended (EOF or the caller's stop flag) — the
// peer exits cleanly, as it would from the loop. Throws when the first
// record is anything else: rank 0 ticked before warming, a protocol
// order this design says cannot happen.
bool wait_journal_warm(JournalReader* reader,
                       const std::function<bool()>& should_stop,
                       dgpp::sched::AdmissionPolicy* policy = nullptr,
                       int* prefix_slots = nullptr,
                       std::string* config_digest = nullptr,
                       bool* disk_adopt = nullptr);
// The peer's first read (2026-09-06): rank 0's settings record, sent right
// after the journal star forms and before either side builds a model.
// Returns false when the stream ended or a stop arrived first; throws when
// the first record is anything else (a protocol violation).
// `my_version` (optional): this rank's dgpp version; a record from another
// version throws — a mixed-version world refuses to form.
bool wait_journal_settings(JournalReader* reader,
                           const std::function<bool()>& should_stop,
                           WorldSettings* out,
                           const std::string& my_version = "");

// The peer serving loop: apply each record, then tick — the exact
// mirror of rank 0's engine passes (§11). Returns on the stop record,
// journal EOF, or the caller's stop flag. Throws on journal
// corruption or scheduler divergence (both are fabric emergencies).
// Attach the observer BEFORE calling: the loop drives the scheduler,
// so whatever the observer should see, it sees here.
// `on_rank0_death` (optional): the in-tick watch — a thread that, while
// the loop is inside sched->tick() (a collective a dead rank 0 can never
// complete), polls rank 0's connection every `watch_poll_ms` and calls
// the hook ONCE when it closes; the hook is expected not to return to
// the loop (the app writes its op stream and exits nonzero). Between
// ticks the read loop sees the EOF itself and returns as before.
// `oplog` (optional): this rank's op-stream observer, whose fold every
// record's "od" is compared against before the record is applied (the
// continuous drift check) — the same observer attached to the scheduler.
// `stats` (optional): this rank's throughput line, fed the scheduler's
// meters after every tick (serve_stats.hpp).
void run_journal_peer(dgpp::sched::Scheduler* sched, JournalReader* reader,
                      const std::function<bool()>& should_stop,
                      const std::function<void()>& on_rank0_death = nullptr,
                      int watch_poll_ms = 100,
                      const dgpp::sched::SchedulerObserver* oplog = nullptr,
                      ThroughputLog* stats = nullptr,
                      // After every applied tick: the meters and the ticks so
                      // far (the peer's metrics listener publishes them).
                      const std::function<void(const dgpp::sched::Scheduler::Meters&, int64_t)>& on_tick = {});

}  // namespace dgpp::serve
