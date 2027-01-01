// M6 Stage 2b: the scheduler policy gate. A recording FakeEngine stands in
// for GlmDiagnosticModel + the pick, so every policy decision is pinned
// WITHOUT a GPU, a model cache, or the bus — this gate always runs.
//
// What is pinned here (the op stream is the contract):
//   * strict alternation — at most one admission, exactly one decode step
//     per tick, admission first;
//   * FCFS admission without head-of-line blocking, budget-deferred
//     until a peer retires, and the loud admission deadlock;
//   * round-robin decode by arrival order, slot reuse (lowest free);
//   * EOS on the prefill pick and mid-run; the steps cap;
//   * scripted cancellation, and THE ISOLATION PROPERTY: a request's
//     generated ids are identical whether it runs alone or interleaved
//     with (and cancelled around) other requests;
//   * determinism — the same scenario produces the identical op stream.
//
// The fake also enforces the engine interface: scripts are consumed in order,
// each slot owns its pending transcript, and close() must find a live
// reservation to release.
#include <cstdlib>
#include <random>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "common/log.hpp"

#include "common/test.hpp"
#include "engine/pool_exhausted.hpp"
#include "engine/row_batch.hpp"
#include "sched/scheduler.hpp"
#include "serve/prefill_policy.hpp"

namespace {

using dgpp::sched::Scheduler;
using dgpp::sched::SchedulerEngine;
using dgpp::sched::SchedulerRequest;

void require(bool cond, const std::string& what) {
  if (!cond) throw std::runtime_error(what);
}

// The recording engine: scripted token episodes per slot (episodes queue,
// so a retired slot's next admission consumes the next episode), mirrored
// block reservations, and the op stream the tests pin.
class FakeEngine : public SchedulerEngine {
 public:
  // The boundaries the scheduler handed the last prefill (the cut rule's gate).
  std::vector<int64_t> last_boundaries;
  FakeEngine(int slots, int64_t total_blocks, int64_t block_tokens,
             int batch_capacity = 1, bool can_sample = false)
      : slots_(slots),
        total_blocks_(total_blocks),
        block_tokens_(block_tokens),
        batch_capacity_(batch_capacity),
        can_sample_(can_sample) {}

  // The sampling interface (M6 6b): a sampling-capable fake records the arming
  // in the op stream ("A:slot:seed"), so its position relative to the
  // prefill is pinned; a greedy fake inherits the base refusal.
  bool supports_sampling() const override { return can_sample_; }
  void configure_sampling(int req, const dgpp::sample::Params& p,
                          uint64_t seed) override {
    if (!can_sample_) {
      SchedulerEngine::configure_sampling(req, p, seed);
      return;
    }
    if (p.temperature > 0.0f)
      ops_.push_back("A:" + std::to_string(req) + ":" + std::to_string(seed));
  }
  // Logprobs: a sampling-capable fake reports one entry per token it
  // returns (logprob = -token, one alternative), only for armed slots.
  bool supports_logprobs() const override { return can_sample_; }
  void configure_logprobs(int req, int logprobs) override {
    if (!can_sample_) {
      SchedulerEngine::configure_logprobs(req, logprobs);
      return;
    }
    report_[req] = logprobs;
    if (logprobs >= 0) ops_.push_back("L:" + std::to_string(req));
  }
  std::vector<dgpp::sample::Result> take_logprobs(int req) override {
    std::vector<dgpp::sample::Result> out;
    out.swap(pending_lps_[req]);
    return out;
  }
  // Constrained decoding (M6 6g): a sampling-capable fake can mask and
  // records the grammar arming ("G:slot:mode:tools") right after the
  // sampling arming; a greedy fake inherits the base refusal.
  bool supports_constraints() const override { return can_sample_; }
  void configure_constraint(int req,
                            const dgpp::text::GrammarSpec& g) override {
    if (!can_sample_) {
      SchedulerEngine::configure_constraint(req, g);
      return;
    }
    if (g.active())
      ops_.push_back("G:" + std::to_string(req) + ":" +
                     std::to_string(static_cast<int>(g.mode)) + ":" +
                     std::to_string(g.tools.size()));
  }
  // The logit bias: a sampling-capable fake can bias and
  // records the arming ("B:slot:entries") after the grammar's.
  bool supports_logit_bias() const override { return can_sample_; }
  void configure_logit_bias(int req,
                            const std::vector<dgpp::sched::LogitBias>& b) override {
    if (!can_sample_) {
      SchedulerEngine::configure_logit_bias(req, b);
      return;
    }
    if (!b.empty())
      ops_.push_back("B:" + std::to_string(req) + ":" + std::to_string(b.size()));
  }

  // Arms `slot`'s NEXT scalar episode: prefill returns tokens[0], then each
  // step returns one following token.
  void arm(int slot, std::vector<int32_t> tokens, int max_steps) {
    require(!tokens.empty(), "fake: cannot arm an empty token script");
    Episode e;
    e.first = tokens.front();
    e.max_steps = max_steps;
    for (size_t i = 1; i < tokens.size(); ++i)
      e.steps.push_back({tokens[i]});
    episodes_[slot].push_back(std::move(e));
  }

  // Arms the new speculative interface directly: prefill returns `first`, and
  // each subsequent engine step returns one scripted batch.
  void arm_batches(int slot, int32_t first,
                   std::vector<std::vector<int32_t>> steps, int max_steps) {
    episodes_[slot].push_back(Episode{first, std::move(steps), max_steps});
  }

  const std::vector<std::string>& ops() const { return ops_; }
  const std::vector<std::vector<int>>& batch_calls() const {
    return batch_calls_;
  }
  std::string op_stream() const {
    std::string s;
    for (const std::string& op : ops_) {
      if (!s.empty()) s += " ";
      s += op;
    }
    return s;
  }

  // The prefix cache interface (M7): an arena of `slots` snapshot slots with
  // pool alignment `align`. The fake records every op — "X:slot:pos@arena"
  // an attach, "N:slot:pos@arena" a snapshot taken at a prefill cut,
  // "RS:slot:pos@arena" a rolling snapshot, "F:arena" a release — and pins
  // the blocks an entry holds (position / block_tokens rounded up) so the
  // pool meters see them exactly as the real pool does.
  void set_prefix_arena(int slots, int64_t align, int64_t chunk_tokens = 2048) {
    arena_slots_ = slots;
    arena_align_ = align;
    arena_chunk_ = chunk_tokens;
  }
  dgpp::sched::SchedulerEngine::PrefixInfo prefix_info() const override {
    dgpp::sched::SchedulerEngine::PrefixInfo info;
    info.arena_slots = arena_slots_;
    info.align = arena_align_;
    info.block_tokens = block_tokens_;
    info.chunk_tokens = arena_chunk_;
    info.step_tokens_max = step_tokens_max_;
    info.prefill_lookahead = prefill_lookahead_;
    info.attach_within = attach_within_;
    info.body_snapshots = body_snapshots_;
    info.snapshot_behind_rows = snapshot_behind_rows_;
    return info;
  }
  // The snapshot behind a slot's position: the fake's position is the
  // tokens it has returned less the pending one, so after a step whose
  // later tokens the scheduler dropped the two differ by the rows it names.
  // "TS:req:pos@arena" in the op stream. fail_next_behind() models the
  // pool without a block for the copy: the slot is left empty.
  void set_snapshot_behind_rows(int n) { snapshot_behind_rows_ = n; }
  void fail_next_behind() { fail_next_behind_ = true; }
  bool prefix_snapshot_behind(int req, int slot, int64_t position, int rows_behind) override {
    require(live_.count(req) != 0, "fake: snapshot behind an unopened slot");
    const Live& live = live_.at(req);
    require(rows_behind >= 1 && rows_behind <= snapshot_behind_rows_,
            "fake: " + std::to_string(rows_behind) + " rows behind exceed what the engine declared");
    const int64_t engine_position = live.prompt_tokens + static_cast<int64_t>(live.returned) - 1;
    require(position + rows_behind == engine_position,
            "fake: snapshot behind at " + std::to_string(position) + " + " + std::to_string(rows_behind) +
                " is not the slot's position " + std::to_string(engine_position));
    if (pinned_.count(slot) != 0) {
      pinned_.erase(slot);
      pinned_positions_.erase(slot);
    }
    if (fail_next_behind_) {
      fail_next_behind_ = false;
      return false;
    }
    pin(slot, position);
    ops_.push_back("TS:" + std::to_string(req) + ":" + std::to_string(position) + "@" +
                   std::to_string(slot));
    return true;
  }
  int snapshot_behind_rows_ = 0;
  bool fail_next_behind_ = false;
  // The attach inside an entry: the fake then takes an attach position
  // below the arena slot's own (an engine that does not declare it refuses).
  void set_attach_within(bool on) { attach_within_ = on; }
  bool attach_within_ = false;
  void set_body_snapshots(bool on) { body_snapshots_ = on; }
  bool body_snapshots_ = true;
  // The two-token step's hop (M7): the fake commits whatever its script
  // says per step; an armed hop is taken ("H:req:pos@slot") when the step
  // returns two tokens, at the position the scheduler named, which must be
  // the committed count + 1.
  void set_step_tokens_max(int n) { step_tokens_max_ = n; }
  void prefix_arm_hop(int req, int slot, int64_t position) override {
    require(live_.count(req) != 0, "fake: hop armed on an unopened slot");
    hop_armed_[req] = {slot, position};
    hop_results_[req] = {PrefixHopStatus::kNone, slot, position};
  }
  PrefixHopResult take_prefix_hop_result(int req) override {
    const auto result = hop_results_[req];
    hop_results_.erase(req);
    return result;
  }
  int step_tokens_max_ = 1;
  bool prefill_lookahead_ = false;
  std::map<int, std::pair<int, int64_t>> hop_armed_;
  std::map<int, PrefixHopResult> hop_results_;
  int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                         dgpp::sched::SchedulerEngine::PrefixPrefill* plan) override {
    require(plan != nullptr && plan->boundaries != nullptr, "fake: plan");
    last_boundaries = *plan->boundaries;
    if (plan->attach_slot >= 0) {
      require(pinned_.count(plan->attach_slot) != 0, "fake: attach from an empty arena slot");
      require(pinned_positions_[plan->attach_slot] == plan->attach_position ||
                  (attach_within_ && plan->attach_position > 0 &&
                   plan->attach_position < pinned_positions_[plan->attach_slot]),
              "fake: attach position differs from the arena slot's");
      ops_.push_back("X:" + std::to_string(req) + ":" +
                     std::to_string(plan->attach_position) + "@" +
                     std::to_string(plan->attach_slot));
    }
    // The session refuses a snapshot where its walk does not stop.
    const auto stops_at = [&](int slot, int64_t position) {
      if (slot < 0 || position == static_cast<int64_t>(prompt.size()) || position % arena_chunk_ == 0)
        return true;
      return std::any_of(plan->boundaries->begin(), plan->boundaries->end(),
                         [&](int64_t b) { return b / arena_align_ * arena_align_ == position; });
    };
    require(stops_at(plan->snap_slot, plan->snap_position) &&
                stops_at(plan->body_snap_slot, plan->body_snap_position) &&
                stops_at(plan->head_snap_slot, plan->head_snap_position) &&
                stops_at(plan->tools_snap_slot, plan->tools_snap_position),
            "fake: a snapshot where no chunk ends");
    const int32_t token = prefill(req, prompt);
    if (plan->snap_slot >= 0) {
      require(pinned_.count(plan->snap_slot) == 0, "fake: snapshot into an occupied arena slot");
      pin(plan->snap_slot, plan->snap_position);
      plan->snap_taken = true;
      ops_.push_back("N:" + std::to_string(req) + ":" +
                     std::to_string(plan->snap_position) + "@" +
                     std::to_string(plan->snap_slot));
    }
    if (plan->body_snap_slot >= 0) {
      require(pinned_.count(plan->body_snap_slot) == 0, "fake: body snapshot slot occupied");
      pin(plan->body_snap_slot, plan->body_snap_position);
      plan->body_snap_taken = true;
      ops_.push_back("N:" + std::to_string(req) + ":" + std::to_string(plan->body_snap_position) +
                     "@" + std::to_string(plan->body_snap_slot));
    }
    if (plan->head_snap_slot >= 0) {
      require(pinned_.count(plan->head_snap_slot) == 0, "fake: head snapshot slot occupied");
      require(plan->head_snap_position > plan->attach_position &&
                  plan->head_snap_position < plan->snap_position,
              "fake: the head cut sits between the attach and the deepest cut");
      pin(plan->head_snap_slot, plan->head_snap_position);
      plan->head_snap_taken = true;
      ops_.push_back("H:" + std::to_string(req) + ":" + std::to_string(plan->head_snap_position) +
                     "@" + std::to_string(plan->head_snap_slot));
    }
    if (plan->tools_snap_slot >= 0) {
      require(pinned_.count(plan->tools_snap_slot) == 0, "fake: tools snapshot slot occupied");
      require(plan->tools_snap_position > plan->attach_position &&
                  plan->tools_snap_position < plan->snap_position,
              "fake: the head cut sits between the attach and the deepest cut");
      pin(plan->tools_snap_slot, plan->tools_snap_position);
      plan->tools_snap_taken = true;
      ops_.push_back("T:" + std::to_string(req) + ":" + std::to_string(plan->tools_snap_position) +
                     "@" + std::to_string(plan->tools_snap_slot));
    }
    return token;
  }
  void prefix_snapshot(int req, int slot, int64_t position) override {
    require(live_.count(req) != 0, "fake: rolling snapshot of an unopened slot");
    const Live& live = live_.at(req);
    // The scheduler's view of the committed position must be the fake's:
    // prompt + tokens returned so far - 1 (the last is pending).
    require(position == live.prompt_tokens + static_cast<int64_t>(live.returned) - 1,
            "fake: rolling snapshot position " + std::to_string(position) +
                " differs from the slot's committed " +
                std::to_string(live.prompt_tokens + static_cast<int64_t>(live.returned) - 1));
    if (pinned_.count(slot) != 0) pinned_.erase(slot);
    pin(slot, position);
    ops_.push_back("RS:" + std::to_string(req) + ":" + std::to_string(position) +
                   "@" + std::to_string(slot));
  }
  void prefix_release(int slot) override {
    // Like PrefixArena, releasing an armed but not yet taken snapshot is a no-op.
    if (pinned_.count(slot) == 0) return;
    pinned_.erase(slot);
    pinned_positions_.erase(slot);
    ops_.push_back("F:" + std::to_string(slot));
  }
  int64_t prefix_position(int slot) const override {
    return pinned_.count(slot) ? pinned_positions_.at(slot) : -1;
  }
  int64_t pinned_blocks() const {
    int64_t n = 0;
    for (const auto& [slot, blocks] : pinned_) n += blocks;
    return n;
  }

  // The NVMe cold tier (issue #26): an in-memory slab of `pages` records.
  // Spills and restores complete after `disk_latency_` polls (the tests
  // drive the commits through the scheduler like the journal does); the
  // fake records "DS:op:slot" (a spill begun), "DR:op:slot:pos" (a
  // restore begun) and pins the restored slot's blocks like a snapshot's.
  // Identities: every pinned slot carries a generation stamp, so a
  // restored entry's blocks are fresh identities, as the real pool's.
  void set_disk(int64_t pages, int64_t blob_pages = 1, int64_t min_tokens = 0, int latency = 1) {
    disk_pages_ = pages;
    disk_blob_pages_ = blob_pages;
    disk_min_tokens_ = min_tokens;
    disk_latency_ = latency;
  }
  void fail_next_disk_op() { disk_fail_next_ = true; }
  void set_disk_max_ops(int n) { disk_max_ops_ = n; }
  int64_t disk_ops_begun() const { return disk_ops_begun_; }
  dgpp::sched::SchedulerEngine::DiskInfo disk_info() const override {
    dgpp::sched::SchedulerEngine::DiskInfo i;
    i.enabled = disk_pages_ > 0;
    i.pages = disk_pages_;
    i.page_bytes = 4096;
    i.blob_pages = disk_blob_pages_;
    i.min_tokens = disk_min_tokens_;
    i.persist = disk_persist_;
    i.max_ops = disk_max_ops_;
    return i;
  }
  // Across a "restart" (nvme_cache.persist): the ids runs the spills wrote
  // (by page), the index the scheduler handed over last, and what a new
  // engine adopts from a previous one.
  void set_disk_persist(bool on) { disk_persist_ = on; }
  void adopt_from(const FakeEngine& previous) {
    adopted_ = previous.index_;
    adopted_digests_ = previous.index_digests_;
    disk_store_ = previous.disk_store_;
    fake_crc_ = previous.fake_crc_;
  }
  int index_writes() const { return index_writes_; }
  const std::vector<uint8_t>& persisted_index() const { return index_; }
  std::vector<uint8_t> disk_adopted_index() const override { return adopted_; }
  bool disk_read_pages(int64_t page, int64_t count, void* dst) override {
    const auto it = disk_store_.find(page);
    if (it == disk_store_.end()) return false;
    const size_t bytes = static_cast<size_t>(count) * 4096;
    std::memset(dst, 0, bytes);
    std::memcpy(dst, it->second.data(), std::min(bytes, it->second.size() * sizeof(int64_t)));
    return true;
  }
  void disk_persist_index(const std::vector<uint8_t>& bytes, const std::vector<uint64_t>& digests) override {
    index_ = bytes;
    index_digests_ = digests;
    ++index_writes_;
  }
  // The fake slab's checksums: one counter per page, bumped by every spill
  // that writes it, folded the way the real tier folds its CRC table.
  uint64_t disk_pages_digest(const std::vector<int64_t>& pages, uint64_t position) const override {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int i = 0; i < 8; ++i) {
      h ^= (position >> (8 * i)) & 0xffu;
      h *= 0x100000001b3ull;
    }
    for (const int64_t p : pages) {
      const auto it = fake_crc_.find(p);
      const uint32_t crc = it == fake_crc_.end() ? 0 : it->second;
      for (int i = 0; i < 4; ++i) {
        h ^= (crc >> (8 * i)) & 0xffu;
        h *= 0x100000001b3ull;
      }
    }
    return h;
  }
  std::vector<uint64_t> disk_adopted_digests() const override { return adopted_digests_; }
  const std::vector<uint64_t>& persisted_digests() const { return index_digests_; }
  std::string disk_candidate_digest() const override { return adopted_.empty() ? "0" : "candidate"; }
  dgpp::sched::SchedulerEngine::DiskBlocks disk_entry_blocks(int slot) const override {
    require(pinned_.count(slot) != 0, "fake: disk blocks of an empty arena slot");
    dgpp::sched::SchedulerEngine::DiskBlocks b;
    const int64_t position = pinned_positions_.at(slot);
    const uint64_t gen = pinned_gen_.at(slot);
    for (int64_t i = 0; i < position / block_tokens_; ++i) b.identities.push_back((gen << 32) | static_cast<uint64_t>(i));
    b.partial_identity = position % block_tokens_ != 0 ? ((gen << 32) | 0xffffu) : 0;
    b.mtp_position = std::max<int64_t>(0, prefix_mtp_position(slot));
    return b;
  }
  void disk_spill_begin(const dgpp::sched::SchedulerEngine::DiskSpill& sp) override {
    require(pinned_.count(sp.slot) != 0, "fake: spill of an empty arena slot");
    ops_.push_back("DS:" + std::to_string(sp.op) + ":" + std::to_string(sp.slot));
    if (!sp.ids.empty()) disk_store_[sp.ids_page] = sp.ids;
    for (int64_t q = 0; q < disk_blob_pages_ + sp.ids_pages; ++q) ++fake_crc_[sp.blob_page + q];
    for (const int64_t p : sp.pages)
      if (p >= 0) ++fake_crc_[p];
    if (sp.partial_page >= 0) ++fake_crc_[sp.partial_page];
    disk_pending_.push_back({sp.op, disk_latency_, !disk_fail_next_});
    disk_fail_next_ = false;
    ++disk_ops_begun_;
  }
  dgpp::sched::SchedulerEngine::DiskBlocks disk_restore_begin(
      const dgpp::sched::SchedulerEngine::DiskRestore& rs) override {
    require(pinned_.count(rs.slot) == 0, "fake: restore into an occupied arena slot");
    const int64_t need = static_cast<int64_t>(rs.pages.size()) + (rs.partial_page >= 0 ? 1 : 0);
    require(pool_blocks_in_use() + need <= total_blocks_, "fake: restore without free blocks");
    // Every restored block is the entry's own (the real tier acquires
    // fresh blocks); the pin counts them all.
    pinned_[rs.slot] = need;
    pinned_positions_[rs.slot] = rs.position;
    pinned_gen_[rs.slot] = ++gen_;
    ops_.push_back("DR:" + std::to_string(rs.op) + ":" + std::to_string(rs.slot) + ":" +
                   std::to_string(rs.position));
    disk_pending_.push_back({rs.op, disk_latency_, !disk_fail_next_});
    disk_fail_next_ = false;
    ++disk_ops_begun_;
    return disk_entry_blocks(rs.slot);
  }
  std::vector<dgpp::sched::SchedulerEngine::DiskCompletion> disk_poll() override {
    std::vector<dgpp::sched::SchedulerEngine::DiskCompletion> out;
    for (auto it = disk_pending_.begin(); it != disk_pending_.end();) {
      if (--it->left > 0) {
        ++it;
        continue;
      }
      out.push_back({it->op, it->ok});
      it = disk_pending_.erase(it);
    }
    return out;
  }
  struct PendingDisk {
    uint64_t op;
    int left;
    bool ok;
  };
  int64_t disk_pages_ = 0, disk_blob_pages_ = 1, disk_min_tokens_ = 0;
  int disk_latency_ = 1;
  bool disk_persist_ = false;
  int disk_max_ops_ = 4;
  std::map<int64_t, std::vector<int64_t>> disk_store_;
  std::map<int64_t, uint32_t> fake_crc_;
  std::vector<uint8_t> index_, adopted_;
  std::vector<uint64_t> index_digests_, adopted_digests_;
  int index_writes_ = 0;
  bool disk_fail_next_ = false;
  int64_t disk_ops_begun_ = 0;
  std::vector<PendingDisk> disk_pending_;
  std::map<int, uint64_t> pinned_gen_;
  uint64_t gen_ = 0;

  int max_concurrent_requests() const override { return slots_; }
  int decode_batch_capacity() const override { return batch_capacity_; }
  int64_t pool_blocks_total() const override { return total_blocks_; }
  int64_t pool_blocks_in_use() const override {
    int64_t sum = 0;
    for (const auto& [slot, live] : live_) sum += live.held_blocks;
    return sum + pinned_blocks();
  }
  int64_t blocks_for_tokens(int64_t tokens) const override {
    return (tokens + block_tokens_ - 1) / block_tokens_;
  }

  int32_t prefill(int req, const std::vector<int64_t>& prompt) override {
    std::vector<Episode>& queue = episodes_[req];
    require(!queue.empty(), "fake: prefill on slot " + std::to_string(req) +
                               " with no armed episode");
    Live live;
    live.episode = std::move(queue.front());
    queue.erase(queue.begin());
    live.prompt_tokens = static_cast<int64_t>(prompt.size());
    live.last_token = live.episode.first;
    live.returned = 1;
    live_[req] = live;
    ops_.push_back("P:" + std::to_string(req) + ":" +
                   std::to_string(prompt.size()));
    note_logprobs(req, {live.last_token});
    return live.last_token;
  }
  void note_logprobs(int req, const std::vector<int32_t>& tokens) {
    if (report_.count(req) == 0 || report_[req] < 0) return;
    for (const int32_t t : tokens) {
      dgpp::sample::Result r;
      r.token = t;
      r.logprob = -static_cast<float>(t);
      r.top_logprobs.emplace_back(t, -static_cast<float>(t));
      pending_lps_[req].push_back(r);
    }
  }

  void reserve(int req, int64_t tokens) override {
    require(live_.count(req) != 0,
            "fake: reserve on unopened slot " + std::to_string(req));
    Live& live = live_[req];
    // Full-reserve pins the lifetime once; grow-on-demand (M6 6d) starts
    // inside it and grows monotonically, never past it.
    require(tokens >= live.prompt_tokens + 1 &&
                tokens <= live.prompt_tokens + live.episode.max_steps,
            "fake: reservation outside [prompt + 1, prompt + max_steps]");
    require(blocks_for_tokens(tokens) >= live.held_blocks,
            "fake: a reservation shrank");
    live.held_blocks = blocks_for_tokens(tokens);
  }

  std::vector<int32_t> step(int req) override {
    require(live_.count(req) != 0,
            "fake: step on unopened slot " + std::to_string(req));
    Live& live = live_[req];
    require(live.next_step < live.episode.steps.size(),
            "fake: token script exhausted for slot " +
                std::to_string(req) + " (a step the policy should not "
                "have issued — script the test correctly)");
    std::vector<int32_t> out = live.episode.steps[live.next_step++];
    const int32_t prev_token = live.last_token;
    if (!out.empty()) live.last_token = out.back();
    if (hop_armed_.count(req) != 0) {
      const auto [slot, position] = hop_armed_[req];
      hop_armed_.erase(req);
      hop_results_[req].status = PrefixHopStatus::kNotTaken;
      if (out.size() >= 2) {
        require(position == live.prompt_tokens + static_cast<int64_t>(live.returned),
                "fake: hop position " + std::to_string(position) +
                    " is not the committed count + 1 (" +
                    std::to_string(live.prompt_tokens + static_cast<int64_t>(live.returned)) + ")");
        if (pinned_.count(slot) != 0) pinned_.erase(slot);
        pin(slot, position);
        hop_results_[req].status = PrefixHopStatus::kStored;
        ops_.push_back("H:" + std::to_string(req) + ":" + std::to_string(position) +
                       "@" + std::to_string(slot));
      }
    }
    live.returned += out.size();
    ops_.push_back("S:" + std::to_string(req) + ":" +
                   std::to_string(prev_token));
    note_logprobs(req, out);
    return out;
  }

  std::vector<std::vector<int32_t>> step_batch(
      const std::vector<int>& reqs) override {
    batch_calls_.push_back(reqs);
    return SchedulerEngine::step_batch(reqs);
  }

  void close(int req) override {
    require(live_.count(req) != 0,
            "fake: close on unopened slot " + std::to_string(req));
    require(live_[req].held_blocks > 0,
            "fake: close with no reservation on slot " +
                std::to_string(req) + " (double close?)");
    live_.erase(req);
    hop_armed_.erase(req);
    hop_results_.erase(req);
    ops_.push_back("C:" + std::to_string(req));
  }

 private:
  struct Episode {
    int32_t first = -1;
    std::vector<std::vector<int32_t>> steps;
    int max_steps = 0;
  };
  struct Live {
    Episode episode;
    int64_t held_blocks = 0;
    int64_t prompt_tokens = 0;
    size_t next_step = 0;
    int32_t last_token = -1;
    size_t returned = 0;  // tokens handed to the scheduler (the pending one included)
  };
  void pin(int slot, int64_t position) {
    // Partial-pin mode models the real pool: an entry's full blocks are the
    // request's own (shared by reference), only its partial-block copy
    // costs a block, and the pool throws when overdrawn. The default counts
    // every block below the position (the older gates' arithmetic).
    pinned_[slot] = partial_pins_
                        ? (position % block_tokens_ != 0 ? 1 : 0)
                        : position / block_tokens_ + (position % block_tokens_ != 0 ? 1 : 0);
    pinned_positions_[slot] = position;
    pinned_gen_[slot] = ++gen_;
    if (partial_pins_ && pool_blocks_in_use() > total_blocks_)
      throw std::runtime_error("fake: pool overdrawn by a snapshot (" +
                               std::to_string(pool_blocks_in_use()) + " of " +
                               std::to_string(total_blocks_) + " blocks)");
  }

 public:
  void set_partial_pins(bool on) { partial_pins_ = on; }

 protected:
  bool partial_pins_ = false;

  int slots_;
  int arena_slots_ = 0;
  int64_t arena_align_ = 1;
  int64_t arena_chunk_ = 2048;
  std::map<int, int64_t> pinned_;           // arena slot -> blocks pinned
  std::map<int, int64_t> pinned_positions_;  // arena slot -> position
  int64_t total_blocks_;
  int64_t block_tokens_;
  int batch_capacity_ = 1;
  bool can_sample_ = false;
  std::map<int, int> report_;
  std::map<int, std::vector<dgpp::sample::Result>> pending_lps_;
  std::map<int, std::vector<Episode>> episodes_;
  std::map<int, Live> live_;
  std::vector<std::string> ops_;
  std::vector<std::vector<int>> batch_calls_;
};

SchedulerRequest make_request(const std::string& id, int prompt_len,
                              int max_steps, int cancel_after = 0) {
  SchedulerRequest r;
  r.id = id;
  r.prompt.assign(static_cast<size_t>(prompt_len), 7);
  r.max_steps = max_steps;
  r.cancel_after = cancel_after;
  return r;
}

// EOS id used by every script (token 999 in the streams).
constexpr int32_t kEos = 999;

std::string ids_joined(const std::vector<int64_t>& ids) {
  std::string s;
  for (int64_t t : ids) {
    if (!s.empty()) s += ",";
    s += std::to_string(t);
  }
  return s;
}

// A fake that takes prefill groups: cold prompts within `span` tokens
// admit together in one call (the op "PG:n" then the members' P ops).
class GroupFakeEngine : public FakeEngine {
 public:
  GroupFakeEngine(int slots, int64_t total_blocks, int64_t block_tokens, int64_t span, int64_t total)
      : FakeEngine(slots, total_blocks, block_tokens), span_(span), total_(total) {}
  int64_t prefill_group_span_limit() const override { return span_; }
  int64_t prefill_group_total_limit() const override { return total_; }
  std::vector<int32_t> prefill_group(const std::vector<int>& reqs,
                                     const std::vector<const std::vector<int64_t>*>& prompts) override {
    ops_.push_back("PG:" + std::to_string(reqs.size()));
    return SchedulerEngine::prefill_group(reqs, prompts);
  }
 private:
  int64_t span_, total_;
};

class ChunkFakeEngine : public FakeEngine {
 public:
  explicit ChunkFakeEngine(int64_t total_blocks = 100, int slots = 2) : FakeEngine(slots, total_blocks, 2, 2) {}
  int64_t prefill_chunk_alignment() const override { return 2; }
  int64_t prefill_chunk_limit() const override { return 16; }
  int64_t prefill_group_span_limit() const override { return 16; }
  int64_t prefill_group_total_limit() const override { return 32; }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t reserved,
                     int64_t budget, const PrefixPrefill& plan) override {
    if (plan.boundaries) last_boundaries = *plan.boundaries;
    auto copy = plan;
    const int32_t first = plan.attach_slot >= 0 || plan.snap_slot >= 0 ||
                                  plan.body_snap_slot >= 0 || plan.head_snap_slot >= 0 ||
                                  plan.tools_snap_slot >= 0
                              ? FakeEngine::prefill_cached(req, prompt, &copy)
                              : FakeEngine::prefill(req, prompt);
    FakeEngine::reserve(req, reserved);
    pending_[req] = {static_cast<int64_t>(prompt.size()) - plan.attach_position,
                     budget,
                     first,
                     copy.snap_taken,
                     copy.body_snap_taken,
                     copy.head_snap_taken,
                     copy.tools_snap_taken};
  }
  PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
    auto& pending = pending_.at(req);
    const int64_t count = std::min(pending.remaining, budget > 0 ? budget : pending.budget);
    pending.remaining -= count;
    ops_.push_back("PF:" + std::to_string(req) + ":" + std::to_string(count));
    PrefillProgress out{count, pending.remaining == 0 ? pending.first : -1, pending.snap,
                        pending.body, pending.head, pending.tools};
    if (pending.remaining == 0) pending_.erase(req);
    return out;
  }
  std::vector<int32_t> step(int req) override {
    require(!pending_.contains(req), "an unfinished prefill must not decode");
    return FakeEngine::step(req);
  }
  void close(int req) override {
    pending_.erase(req);
    FakeEngine::close(req);
  }
 private:
  struct Pending {
    int64_t remaining, budget;
    int32_t first;
    bool snap, body, head, tools;
  };
  std::map<int, Pending> pending_;
};

DGPP_TEST(scheduler_serving_auto_prefill_budget_respects_engine_geometry_and_opt_out) {
  struct GeometryEngine : ChunkFakeEngine {
    int64_t align = 128, limit = 2048;
    int64_t prefill_chunk_alignment() const override { return align; }
    int64_t prefill_chunk_limit() const override { return limit; }
  } engine;
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = -1;
  const auto resolved = [&] { return dgpp::serve::resolve_prefill_policy(policy, engine); };
  require(resolved().prefill_budget_tokens == 256, "automatic busy budget bounds decoder interruptions");
  engine.limit = 128;
  require(resolved().prefill_budget_tokens == 128, "small forward limit caps the budget");
  engine.align = 512;
  engine.limit = 2200;
  require(resolved().prefill_budget_tokens == 512, "automatic busy budget holds at least one aligned chunk");
  engine.align = 192;
  require(resolved().prefill_budget_tokens == 192, "automatic busy budget rounds down to alignment");
  engine.limit = 2048;
  engine.align = 128;
  policy.prefill_latency.initial_tokens = 511;
  require(resolved().prefill_budget_tokens == 384, "configured initial budget follows engine alignment");
  policy.prefill_latency.initial_tokens = 256;
  policy.prefill_idle_budget_tokens = 128;
  require(resolved().prefill_budget_tokens == 128, "explicit idle budget can bound the automatic busy budget");
  policy.prefill_idle_budget_tokens = 0;
  policy.prefill_budget_tokens = 0;
  require(resolved().prefill_budget_tokens == 0, "explicit full-prompt opt-out survives");
  policy.prefill_budget_tokens = 1024;
  require(resolved().prefill_budget_tokens == 1024, "explicit chunk size survives");
  policy.prefill_budget_tokens = -1;
  engine.align = engine.limit = 0;
  require(resolved().prefill_budget_tokens == 0, "unsupported engine keeps synchronous prefill");
  // An engine that advances its in-flight prompts as one walk: the idle
  // budget defaults to a capped large forward; an explicit one survives.
  struct GroupGeometry : GeometryEngine {
    bool prefill_group_advance() const override { return true; }
  } grouped;
  grouped.limit = 4096;
  const auto regrouped = [&] { return dgpp::serve::resolve_prefill_policy(policy, grouped); };
  require(regrouped().prefill_budget_tokens == 256 && regrouped().prefill_idle_budget_tokens == 4096,
          "grouped readers use the shared busy and idle starting values");
  grouped.limit = 8192;
  require(regrouped().prefill_idle_budget_tokens == 4096, "automatic idle work stays bounded on larger engines");
  policy.prefill_latency.initial_tokens = 8192;
  require(regrouped().prefill_budget_tokens == 4096 && regrouped().prefill_idle_budget_tokens == 4096,
          "initial budget cannot raise the automatic idle ceiling");
  policy.prefill_latency.initial_tokens = 256;
  grouped.limit = 2200;
  require(regrouped().prefill_idle_budget_tokens == 2176, "idle budget respects capacity and alignment");
  grouped.align = grouped.limit = 8192;
  require(regrouped().prefill_budget_tokens == 8192 && regrouped().prefill_idle_budget_tokens == 8192,
          "an engine requiring larger aligned chunks remains supported");
  grouped.align = 128;
  grouped.limit = 4096;
  require(resolved().prefill_idle_budget_tokens == 0, "other engines keep one budget");
  policy.prefill_idle_budget_tokens = 1024;
  require(regrouped().prefill_budget_tokens == 256 && regrouped().prefill_idle_budget_tokens == 1024,
          "an explicit idle budget survives");
  policy.prefill_budget_tokens = 1024;
  policy.prefill_idle_budget_tokens = 0;
  require(regrouped().prefill_budget_tokens == 1024 && regrouped().prefill_idle_budget_tokens == 0,
          "an explicit busy budget retains fixed-budget behavior when idle is zero");
}

DGPP_TEST(scheduler_serving_auto_admission_uses_execution_capabilities) {
  struct ExecutionEngine : ChunkFakeEngine {
    bool shared = false;
    bool supports_mixed_prefill() const override { return shared; }
  } engine;
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = -1;
  const auto resolve = [&](std::optional<bool> requested = std::nullopt) {
    return dgpp::serve::resolve_prefill_policy(policy, engine, requested);
  };
  require(!resolve().prefill_early_admission, "chunking alone does not promise shared execution");
  engine.shared = true;
  require(resolve().prefill_early_admission, "an unnamed shared executor enables automatic admission");
  require(!resolve(false).prefill_early_admission, "explicit false overrides execution support");
  policy.prefill_budget_tokens = 4;
  require(resolve().prefill_early_admission, "an explicit budget still resolves automatic admission");
  policy.prefill_budget_tokens = 0;
  require(!resolve().prefill_early_admission, "monolithic admission has no early-admission default");
  policy.prefill_budget_tokens = 4;
  engine.shared = false;
  require(resolve(true).prefill_early_admission, "explicit policy remains available without shared execution");
}

DGPP_TEST(scheduler_chunked_prefill_bounds_work_and_keeps_decode_running) {
  ChunkFakeEngine engine;
  engine.arm(0, {10, 11, 12, 13, 14, 15, 16, 17}, 8);
  engine.arm(1, {20, 21, 22}, 3);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  SchedulerRequest decode;
  decode.id = "decode";
  decode.prompt = {1, 2};
  decode.max_steps = 8;
  sched.submit(decode);
  sched.tick();
  SchedulerRequest longer;
  longer.id = "long";
  longer.prompt.assign(11, 3);
  longer.max_steps = 3;
  sched.submit(longer);
  for (int tick = 0; tick < 2; ++tick) {
    const auto before = sched.meters().tokens_generated;
    sched.tick();
    require(sched.meters().tokens_generated == before + 1, "decode progresses between prefill chunks");
    require(sched.find("long")->steps_done == 0 && sched.meters().prefilling == 1,
            "partial chunks expose no generated tokens");
    require(sched.meters().prefilling == 1 && sched.meters().prompt_tokens_computed == 2 + 4 * (tick + 1),
            "in-progress prefill tokens are accounted once");
    require(sched.meters().prompt_tokens == sched.meters().prompt_tokens_computed,
            "logical and computed progress advance together; cold chunks are never negative cache hits");
    const auto progress = engine.prefill_monitor()->snapshot();
    require(progress.size() == 1 && progress[0].id == "long" && progress[0].total == 11 &&
                progress[0].processed == 4 * (tick + 1) && progress[0].cached == 0,
            "live monitor follows resumable chunk progress without reporting generated tokens");
  }
  sched.tick();
  require(sched.meters().tokens_generated > 5 && sched.meters().prefilling == 0,
          "only the final chunk publishes the first token");
  require(engine.prefill_monitor()->snapshot().empty(), "completed prefill leaves no live entry");
  sched.run_to_completion();
  require(sched.find("long")->generated == std::vector<int64_t>({20, 21, 22}), "chunked transcript");
  require(sched.meters().prompt_tokens_computed == 13 && sched.meters().pool_blocks_in_use == 0,
          "no double counting or reservation leak");
  const auto chunks = sched.meters();
  require(chunks.prefill_chunk_steps == 3 && chunks.prefill_chunk_budget_tokens == 12 &&
              chunks.prefill_chunk_available_tokens == 11 && chunks.prefill_chunk_computed_tokens == 11,
          "chunk meters exclude monolithic prompts and distinguish a final short tail from unused work");
}

// An engine that advances its in-flight prefills as one walk: every prompt
// past one aligned chunk reads in through its cursor (even one within the
// budget), a tick begins as many as the budget has shares, and the
// in-flight prompts advance through ONE engine call per tick.
DGPP_TEST(scheduler_group_advance_reads_co_arrivals_in_through_one_walk_per_tick) {
  class GroupAdvance : public ChunkFakeEngine {
   public:
    GroupAdvance() : ChunkFakeEngine(1000, 4) {}
    bool prefill_group_advance() const override { return true; }
    std::vector<PrefillProgress> advance_prefill_group(const std::vector<int>& reqs,
                                                       const std::vector<int64_t>& budgets) override {
      std::string op = "GA";
      for (const int64_t b : budgets) op += ":" + std::to_string(b);
      ops_.push_back(op);
      return ChunkFakeEngine::advance_prefill_group(reqs, budgets);
    }
  } engine;
  engine.arm(0, {10, 11, 12}, 3);
  engine.arm(1, {20, 21, 22}, 3);
  engine.arm(2, {30, 31, 32}, 3);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 8;
  Scheduler sched(&engine, {}, 0, policy);
  const int lens[3] = {9, 7, 5};
  for (int i = 0; i < 3; ++i) {
    SchedulerRequest r;
    r.id = "r" + std::to_string(i);
    r.prompt.assign(static_cast<size_t>(lens[i]), 3 + i);
    r.max_steps = 3;
    sched.submit(r);
  }
  const auto count = [&](const std::string& op) {
    return std::count(engine.ops().begin(), engine.ops().end(), op);
  };
  // Tick 1: the three queued prompts begin together (even the ones within
  // the budget: they are past one aligned chunk) and share one walk. 21
  // tokens outstanding, more than two ticks: the split is max-min fair.
  sched.tick();
  require(count("GA:4:2:2") == 1 && count("PF:0:4") == 1 && count("PF:1:2") == 1 && count("PF:2:2") == 1,
          "prompts queued together begin together, on fair shares (one engine call)");
  require(sched.meters().prefilling == 3, "three prompts in flight");
  // Tick 2: 13 tokens outstanding, within two ticks of the end: the budget
  // goes to the longest remainders, bringing them level.
  sched.tick();
  require(count("GA:4:4") == 1 && count("PF:0:4") == 2 && count("PF:1:4") == 1,
          "near the end the budget levels the remainders");
  require(sched.meters().prefilling == 3, "nobody finishes ahead of the others");
  // Tick 3: 5 tokens outstanding — every prompt finishes in the same walk.
  sched.tick();
  require(count("GA:2:2:4") == 1 && count("PF:0:1") == 1 && count("PF:1:1") == 1 && count("PF:2:3") == 1,
          "the prompts finish together");
  require(sched.meters().prefilling == 0, "all three decode from the same tick");
  const auto chunks = sched.meters();
  require(chunks.prefill_chunk_steps == 3 && chunks.prefill_chunk_budget_tokens == 24 &&
              chunks.prefill_chunk_available_tokens == 21 && chunks.prefill_chunk_computed_tokens == 21,
          "group chunk meters count three physical advances, without counting each member as a walk");
  sched.run_to_completion();
  require(sched.find("r0")->generated == std::vector<int64_t>({10, 11, 12}) &&
              sched.find("r1")->generated == std::vector<int64_t>({20, 21, 22}) &&
              sched.find("r2")->generated == std::vector<int64_t>({30, 31, 32}),
          "group-advanced transcripts");
  require(sched.meters().prompt_tokens_computed == 21 && sched.meters().pool_blocks_in_use == 0,
          "no double counting or reservation leak");
  // Far from the end the split is max-min fair: a short prompt beside a
  // long one takes equal units until it is met, finishes, and what it
  // leaves goes to the long one.
  GroupAdvance uneven;
  uneven.arm(0, {10, 11}, 2);
  uneven.arm(1, {20, 21}, 2);
  Scheduler fair(&uneven, {}, 0, policy);
  SchedulerRequest big;
  big.id = "big";
  big.prompt.assign(40, 3);
  big.max_steps = 2;
  fair.submit(big);
  fair.tick();
  SchedulerRequest small;
  small.id = "small";
  small.prompt.assign(5, 4);
  small.max_steps = 2;
  fair.submit(small);
  const auto ucount = [&](const std::string& op) {
    return std::count(uneven.ops().begin(), uneven.ops().end(), op);
  };
  fair.tick();
  require(ucount("GA:4:4") == 1 && ucount("PF:0:4") == 1 && ucount("PF:1:4") == 1, "equal units far from the end");
  fair.tick();
  require(ucount("GA:6:2") == 1 && ucount("PF:0:6") == 1 && ucount("PF:1:1") == 1,
          "the short prompt finishes; its slack goes to the long one");
  require(fair.meters().prefilling == 1 && fair.find("small")->steps_done >= 1, "the short prompt decodes while the long one reads in");
  fair.run_to_completion();
  require(fair.find("big")->generated == std::vector<int64_t>({10, 11}) &&
              fair.find("small")->generated == std::vector<int64_t>({20, 21}),
          "fair-split transcripts");
  // The busy budget is a quantum per reading prompt: beside a decoding
  // request, two prompts read in at twice the one-prompt budget, and the
  // decode keeps its pass every tick.
  GroupAdvance busy;
  busy.arm(0, {10, 11, 12, 13, 14, 15, 16, 17}, 8);
  busy.arm(1, {20, 21}, 2);
  busy.arm(2, {30, 31}, 2);
  dgpp::sched::AdmissionPolicy quantum;
  quantum.prefill_budget_tokens = 4;
  Scheduler shared(&busy, {}, 0, quantum);
  SchedulerRequest decode;
  decode.id = "decode";
  decode.prompt = {1, 2};
  decode.max_steps = 8;
  shared.submit(decode);
  shared.tick();
  for (int i = 0; i < 2; ++i) {
    SchedulerRequest r;
    r.id = "reader" + std::to_string(i);
    r.prompt.assign(12, 5 + i);
    r.max_steps = 2;
    shared.submit(r);
  }
  for (int tick = 0; tick < 3; ++tick) {
    const auto before = shared.meters().tokens_generated;
    shared.tick();
    require(std::count(busy.ops().begin(), busy.ops().end(), "GA:4:4") == tick + 1,
            "two reading prompts take a quantum each per tick");
    require(shared.meters().tokens_generated > before, "the decode keeps its pass between the walks");
  }
  require(shared.meters().prefilling == 0, "both prompts finished in the third walk");
  shared.run_to_completion();
  require(shared.find("reader0")->generated == std::vector<int64_t>({20, 21}) &&
              shared.find("reader1")->generated == std::vector<int64_t>({30, 31}),
          "busy-quantum transcripts");
}

DGPP_TEST(scheduler_chunked_images_keep_decode_running_and_cancel_cleanly) {
  class ImageChunks : public ChunkFakeEngine {
   public:
    bool supports_images() const override { return true; }
    bool supports_image_prefix_cache() const override { return true; }
    bool supports_image_chunked_prefill() const override { return true; }
    void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t reserved,
                        int64_t budget, const PrefixPrefill& plan) override {
      require(plan.images && plan.images->size() == 12, "all historical images reach the cursor");
      require(plan.images->back().offset == 23 && plan.images->back().rgb[0] == 123,
              "image spans and pixels survive admission");
      ChunkFakeEngine::begin_prefill(req, prompt, reserved, budget, plan);
    }
  } engine;
  engine.arm(0, {10, 11, 12, 13, 14, 15, 16, 17}, 8);
  engine.arm(1, {20, 21, 22}, 3);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("decode", 2, 8));
  sched.tick();
  auto request = make_request("images", 25, 3);
  for (int i = 0; i < 12; ++i)
    request.images.push_back({2 * i + 1, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 123)});
  sched.submit(request);
  for (int i = 0; i < 3; ++i) {
    const auto tokens = sched.meters().tokens_generated;
    sched.tick();
    require(sched.meters().tokens_generated == tokens + 1, "decode continues during image prefill");
    require(sched.find("images")->steps_done == 0, "unfinished images cannot decode");
  }
  require(sched.cancel("images"), "image prefill can be cancelled at a yield");
  sched.tick();
  require(sched.meters().prefilling == 0 && engine.prefill_monitor()->snapshot().empty(),
          "cancelled image cursor released");
  while (sched.tick()) {}
  require(sched.meters().pool_blocks_in_use == 0, "image cancellation releases reservation");
}

DGPP_TEST(scheduler_chunked_prefill_yields_reservation_to_older_decode) {
  ChunkFakeEngine engine(10);
  engine.arm(0, {10, 11, 12, 13, 14, 15, 16, 17}, 8);
  engine.arm(1, {20, 21, 22}, 3);
  dgpp::sched::AdmissionPolicy policy;
  policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  policy.window_tokens = 2;
  policy.prefill_budget_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("older", 2, 8));
  sched.tick();
  sched.submit(make_request("younger", 11, 3));
  sched.tick();
  sched.tick();
  require(sched.meters().prefilling == 1 && sched.meters().pool_blocks_in_use == 10,
          "the unfinished younger request owns the remaining reservation");
  sched.tick();
  const auto* younger = sched.find("younger");
  require(younger->reason == Scheduler::Result::Reason::kPoolExhausted && younger->generated.empty(),
          "shed unfinished younger prefill before interrupting older decode");
  sched.run_to_completion();
  require(sched.find("older")->generated == std::vector<int64_t>({10, 11, 12, 13, 14, 15, 16, 17}),
          "older transcript survives pool pressure");
  require(sched.meters().prompt_tokens_computed == 10 && sched.meters().prompt_tokens == 10 &&
              sched.meters().pool_blocks_in_use == 0,
          "partial work is counted and the reservation is released");
}

DGPP_TEST(scheduler_prefill_cuts_only_where_a_snapshot_can_stand) {
  // GIVEN a 40-token prompt with structural boundaries at 4, 8 and 32 and a
  // chunked engine, WHEN the entry floor sits at 16, THEN the engine cuts
  // at 32 only (its aligned image clears the floor); with the floor at 0
  // every boundary cuts, and with the cache off none does — a cut a
  // snapshot never stands on made the cold walk differ from a group walk.
  // A request that opts out of the cache (variant 3) walks the cached
  // prompt's cuts: the opt-out changes what is kept, not the arithmetic.
  for (const int variant : {0, 1, 2, 3}) {
    ChunkFakeEngine engine;
    if (variant != 2) engine.set_prefix_arena(4, 2, 4);
    engine.arm(0, {10, 11}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 16;
    policy.prefix_min_tokens = variant == 1 ? 16 : 0;
    Scheduler sched(&engine, {}, 0, policy, variant == 2 ? 0 : -1);
    SchedulerRequest request;
    request.id = "cuts";
    request.prompt.assign(40, 3);
    request.max_steps = 2;
    request.boundaries = {4, 8, 32};
    request.no_cache = variant == 3;
    sched.submit(request);
    sched.tick();
    const std::vector<int64_t> want = variant == 1   ? std::vector<int64_t>{32}
                                      : variant == 2 ? std::vector<int64_t>{}
                                                     : std::vector<int64_t>{4, 8, 32};
    require(engine.last_boundaries == want,
            "variant " + std::to_string(variant) + ": the engine cuts at " +
                std::to_string(engine.last_boundaries.size()) + " boundaries, expected " +
                std::to_string(want.size()));
    sched.run_to_completion();
    if (variant == 3)
      require(sched.meters().prefix_entries == 0, "the opted-out prompt still publishes no entry");
  }
}

DGPP_TEST(scheduler_chunked_prefill_cancel_at_each_yield_releases_cache_and_reservations) {
  for (const int chunks : {1, 2}) {
    ChunkFakeEngine engine;
    engine.set_prefix_arena(4, 2, 4);
    engine.arm(0, {10, 11}, 2);
    engine.arm(0, {20, 21}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4;
    Scheduler sched(&engine, {}, 0, policy);
    sched.set_keep_retired(false);
    SchedulerRequest request;
    request.id = "cancel";
    request.prompt.assign(11, 3);
    request.max_steps = 2;
    request.boundaries = {4, 8};
    sched.submit(request);
    for (int i = 0; i < chunks; ++i) sched.tick();
    require(sched.meters().prefix_entries == 0, "an unfinished prefill does not publish a cache entry");
    require(sched.cancel("cancel"), "in-progress prefill is cancellable");
    sched.tick();
    require(engine.prefill_monitor()->snapshot().empty(), "cancelled prefill leaves no live entry");
    require(!sched.has_pending() && sched.meters().pool_blocks_in_use == 0 && sched.meters().records == 0,
            "cancellation releases snapshot, blocks and compacted request record");
    request.id = "reuse";
    request.prompt = {4, 5};
    request.boundaries.clear();
    sched.submit(request);
    sched.run_to_completion();
    require(sched.meters().active == 0 &&
                sched.meters().pool_blocks_in_use == sched.meters().prefix_blocks_pinned,
            "the reused slot releases its reservation; only completed cache entries remain");
  }
}

DGPP_TEST(scheduler_chunked_prefill_group_respects_the_total_tick_budget) {
  for (const int first_length : {3, 5}) {
    ChunkFakeEngine engine;
    engine.arm(0, {10, 11}, 2);
    engine.arm(0, {20, 21}, 2);  // a deferred second prompt reuses the lowest free slot
    engine.arm(1, {20, 21}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("first", first_length, 2));
    sched.submit(make_request("second", 5, 2));
    sched.tick();
    require(sched.meters().prompts_prefilled == (first_length == 3 ? 2 : 1),
            "a group contains only the prompts that fit the tick's token budget");
    sched.run_to_completion();
  }
}

DGPP_TEST(scheduler_idle_prefill_budget_tracks_decode_retirement) {
  ChunkFakeEngine engine;
  engine.arm(0, {10, 11, 12}, 3);
  engine.arm(1, {20, 21}, 2);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  policy.prefill_idle_budget_tokens = 16;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("peer", 2, 3));
  sched.tick();
  sched.submit(make_request("long", 23, 2));
  sched.tick();
  require(sched.find("peer")->status == Scheduler::Result::Status::kDone &&
              sched.meters().prompt_tokens_computed == 6,
          "use the busy budget for the tick in which the decoding peer finishes");
  sched.tick();
  require(sched.meters().prompt_tokens_computed == 22 && sched.meters().prefilling == 1,
          "increase the next chunk's budget after the peer retires");
  sched.run_to_completion();
  require(sched.find("long")->generated == std::vector<int64_t>({20, 21}) &&
              sched.meters().prompt_tokens_computed == 25 && sched.meters().pool_blocks_in_use == 0,
          "resizing preserves completion, accounting and reservation release");
}

DGPP_TEST(scheduler_idle_prefill_budget_applies_to_first_chunk_and_groups) {
  for (const bool grouped : {false, true}) {
    ChunkFakeEngine engine;
    engine.arm(0, {10, 11}, 2);
    engine.arm(1, {20, 21}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4;
    policy.prefill_idle_budget_tokens = 16;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("first", grouped ? 5 : 23, 2));
    if (grouped) sched.submit(make_request("second", 5, 2));
    sched.tick();
    require(sched.meters().prompt_tokens_computed == (grouped ? 10 : 16),
            "idle admission uses the larger budget for both groups and continuations");
    if (!grouped) {
      require(sched.cancel("first"), "idle continuation can be cancelled at its first yield");
      sched.tick();
    }
    sched.run_to_completion();
    require(sched.meters().pool_blocks_in_use == 0, "idle admission releases reservations");
  }
}

DGPP_TEST(scheduler_chunked_prefill_budget_rejects_unsupported_and_unaligned_configs) {
  FakeEngine old(2, 100, 2);
  ChunkFakeEngine chunked;
  for (auto* engine : std::vector<SchedulerEngine*>{&old, &chunked}) {
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 3;
    bool rejected = false;
    try { Scheduler sched(engine, {}, 0, policy); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid continuation policy must fail before admission");
  }
  for (const auto& [busy, idle] : std::vector<std::pair<int, int>>{{0, 16}, {4, -2}, {4, 2}, {4, 7}, {4, 18}}) {
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = busy;
    policy.prefill_idle_budget_tokens = idle;
    bool rejected = false;
    try { Scheduler sched(&chunked, {}, 0, policy); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "idle budget requires enabled, ordered, aligned budgets within scratch capacity");
  }
}

DGPP_TEST(scheduler_groupPrefill_admitsQueuedShortPromptsTogether) {
  // GIVEN three 5-token requests queued at once, 3 slots, an engine that
  // takes groups of prompts within 8 tokens: one tick admits all three in
  // one prefill (PG:3 then each slot's P), then the steps round-robin.
  GroupFakeEngine engine(/*slots=*/3, /*total_blocks=*/100, /*block_tokens=*/4, /*span=*/8, /*total=*/64);
  engine.arm(0, {1, 2}, /*max_steps=*/2);
  engine.arm(1, {4, 5}, /*max_steps=*/2);
  engine.arm(2, {7, 8}, /*max_steps=*/2);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 2));
  sched.submit(make_request("b", 5, 2));
  sched.submit(make_request("c", 5, 2));
  try {
    sched.run_to_completion();
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string(e.what()) + "\n  ops so far: " + engine.op_stream());
  }
  const std::string got = engine.op_stream();
  require(got.rfind("PG:3 P:0:5 P:1:5 P:2:5", 0) == 0,
          "the three queued prompts admit as one group:\n  got: " + got);
  require(sched.results().size() == 3, "three results");
  const auto meters = sched.meters();
  require(std::abs(meters.prefill_request_ms - 3 * meters.prefill_ms) < 1e-6,
          "a grouped prefill counts execution once and request wait per member");
  require(ids_joined(sched.results()[0].generated) == "1,2", "a ids");
  require(ids_joined(sched.results()[1].generated) == "4,5", "b ids");
  require(ids_joined(sched.results()[2].generated) == "7,8", "c ids");
  // A prompt past the span limit admits alone (the group stops at it).
  GroupFakeEngine engine2(/*slots=*/3, /*total_blocks=*/100, /*block_tokens=*/4, /*span=*/8, /*total=*/64);
  engine2.arm(0, {1}, 1);  // a
  engine2.arm(1, {4}, 1);  // c pairs with a
  engine2.arm(0, {7}, 1);  // b admits alone after a retires, in the lowest free slot
  Scheduler sched2(&engine2, {kEos});
  sched2.submit(make_request("a", 5, 1));
  sched2.submit(make_request("b", 9, 1));  // past the span limit
  sched2.submit(make_request("c", 5, 1));
  try {
    sched2.run_to_completion();
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string(e.what()) + "\n  ops so far: " + engine2.op_stream());
  }
  const std::string got2 = engine2.op_stream();
  require(got2.rfind("PG:2 P:0:5 P:1:5", 0) == 0,
          "the long prompt stays out of the group; the short ones pair:\n  got: " + got2);
  require(got2.find("P:0:9") != std::string::npos, "the long prompt admits alone:\n  got: " + got2);
}

DGPP_TEST(scheduler_strictAlternation_pinnedOpSequence) {
  // GIVEN three 5-token requests (max 3 steps each), 2 slots, an ample
  // pool; slots arm in the deterministic assignment order (a->0, b->1,
  // c reuses 0 after a retires):
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3}, /*max_steps=*/3);   // a
  engine.arm(1, {4, 5, 6}, /*max_steps=*/3);   // b
  engine.arm(0, {7, 8, 9}, /*max_steps=*/3);   // c (slot 0's 2nd episode)
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));
  sched.submit(make_request("b", 5, 3));
  sched.submit(make_request("c", 5, 3));

  // WHEN the scheduler runs to completion,
  sched.run_to_completion();

  // THEN the op stream is exactly the pinned policy: one admission per
  // tick before the step, round-robin by arrival, retirement-triggered
  // admission of c, lowest-free-slot reuse, and close on every retire.
  const std::string expected =
      "P:0:5 S:0:1 P:1:5 S:1:4 S:0:2 C:0 P:0:5 S:1:5 C:1 S:0:7 S:0:8 C:0";
  require(engine.op_stream() == expected,
          "op stream drifted from the pinned policy:\n  got:      " +
              engine.op_stream() + "\n  expected: " + expected);
  require(sched.results().size() == 3, "three results");
  for (const auto& res : sched.results()) {
    require(res.status == Scheduler::Result::Status::kDone,
            "all three retire Done (steps cap)");
    require(res.reason == Scheduler::Result::Reason::kSteps,
            "all three retire on the steps cap");
    require(res.steps_done == 3, "each generated 3 tokens");
  }
  require(ids_joined(sched.results()[0].generated) == "1,2,3", "a ids");
  require(ids_joined(sched.results()[1].generated) == "4,5,6", "b ids");
  require(ids_joined(sched.results()[2].generated) == "7,8,9", "c ids");
}

DGPP_TEST(scheduler_batchEngine_stepsRoundRobinSliceInOnePass) {
  // GIVEN a two-row engine and two requests. Strict admission still opens
  // at most one request per tick; once both are active, one physical pass
  // receives both slots in round-robin order.
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4,
                    /*batch_capacity=*/2);
  engine.arm(0, {10, 11, 12}, /*max_steps=*/3);  // a
  engine.arm(1, {20, 21, 22}, /*max_steps=*/3);  // b
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));
  sched.submit(make_request("b", 5, 3));

  sched.run_to_completion();

  // Tick 1 carries a. Tick 2 admits b, then rotates from a to [b,a] in one
  // call (a retires independently at its cap). Tick 3 carries b alone.
  const std::vector<std::vector<int>> want_batches = {{0}, {1, 0}, {1}};
  require(engine.batch_calls() == want_batches,
          "batch engine did not receive the canonical round-robin slices");
  require(ids_joined(sched.results()[0].generated) == "10,11,12",
          "batched a transcript");
  require(ids_joined(sched.results()[1].generated) == "20,21,22",
          "batched b transcript");
}

DGPP_TEST(scheduler_meters_countPromptsStepsAndRowsForTheThroughputLine) {
  // GIVEN the slice test's two-row engine and two requests (5- and 7-token
  // prompts, three tokens each),
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4,
                    /*batch_capacity=*/2);
  engine.arm(0, {10, 11, 12}, /*max_steps=*/3);  // a
  engine.arm(1, {20, 21, 22}, /*max_steps=*/3);  // b
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));
  sched.submit(make_request("b", 7, 3));
  require(sched.meters().prompts_prefilled == 0 &&
              sched.meters().decode_steps == 0,
          "nothing counted before the first tick");

  sched.run_to_completion();

  // THEN the throughput line's counters read the passes the slice test
  // pinned: two prefills of 12 prompt tokens, all computed (no cache);
  // three decode passes carrying four request-rows ({a}, {b,a}, {b}); six
  // tokens; timings that are at least not negative on a fake.
  const Scheduler::Meters m = sched.meters();
  require(m.prompts_prefilled == 2 && m.prompt_tokens == 12 &&
              m.prompt_tokens_computed == 12,
          "two prompts, 12 tokens, none from a cache");
  require(m.decode_steps == 3 && m.decode_rows == 4,
          "three decode passes over four request-rows");
  require(m.tokens_generated == 6, "six tokens generated");
  require(m.prefill_ms >= 0.0 && m.step_ms >= 0.0,
          "the engine timings are non-negative");
}

DGPP_TEST(scheduler_batchEngine_capacityBelowActive_rotatesFairly) {
  // GIVEN a three-slot engine whose physical pass carries only two rows.
  // Once three requests are active, each tick advances the next two in
  // arrival rotation and the cursor lands on the slice's last member, so
  // every request is stepped in two of every three ticks.
  FakeEngine engine(/*slots=*/3, /*total_blocks=*/100, /*block_tokens=*/4,
                    /*batch_capacity=*/2);
  engine.arm(0, {10, 11, 12, 13, 14}, /*max_steps=*/5);  // a
  engine.arm(1, {20, 21, 22, 23, 24}, /*max_steps=*/5);  // b
  engine.arm(2, {30, 31, 32, 33, 34}, /*max_steps=*/5);  // c
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 5));
  sched.submit(make_request("b", 5, 5));
  sched.submit(make_request("c", 5, 5));

  sched.run_to_completion();

  // Tick 1: admit a, step {a}. Tick 2: admit b, rotate from a: {b, a}.
  // Tick 3: admit c, rotate from a: {b, c}. Tick 4: from c: {a, b}.
  // Tick 5: from b: {c, a} — a reaches its cap here. Tick 6: {b, c}; b
  // retires. Tick 7: {c}; c retires.
  const std::vector<std::vector<int>> want_batches = {
      {0}, {1, 0}, {1, 2}, {0, 1}, {2, 0}, {1, 2}, {2}};
  require(engine.batch_calls() == want_batches,
          "capacity-2 slices did not rotate fairly over three requests");
  require(ids_joined(sched.results()[0].generated) == "10,11,12,13,14",
          "rotated a transcript");
  require(ids_joined(sched.results()[1].generated) == "20,21,22,23,24",
          "rotated b transcript");
  require(ids_joined(sched.results()[2].generated) == "30,31,32,33,34",
          "rotated c transcript");
}

DGPP_TEST(scheduler_poolBudget_defersAdmissionUntilPeerRetires) {
  // GIVEN two requests each reserving 2 blocks (5+3 tokens at 4
  // tokens/block) against a 2-block pool — only one fits at a time:
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/2, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3}, /*max_steps=*/3);  // a
  engine.arm(0, {4, 5, 6}, /*max_steps=*/3);  // b (admits after a frees)
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));
  sched.submit(make_request("b", 5, 3));

  // WHEN run to completion,
  sched.run_to_completion();

  // THEN b is deferred (no P until a's C), admitted on the very next
  // tick, and both finish normally — the budget, not the slot count,
  // gated b (2 slots were open the whole time).
  const std::string expected =
      "P:0:5 S:0:1 S:0:2 C:0 P:0:5 S:0:4 S:0:5 C:0";
  require(engine.op_stream() == expected,
          "budget-deferral stream drifted:\n  got:      " +
              engine.op_stream() + "\n  expected: " + expected);
  require(sched.results()[0].status == Scheduler::Result::Status::kDone,
          "a Done");
  require(sched.results()[1].status == Scheduler::Result::Status::kDone,
          "b Done");
}

DGPP_TEST(scheduler_capacityBelowSmallestReservation_throwsDeadlock) {
  // GIVEN one request needing 2 blocks against a 1-block pool — it can
  // never fit and nothing else can retire to free space:
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/1, /*block_tokens=*/4);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));

  // WHEN run, THEN the scheduler rejects the input with an error (an operator sizing
  // error — never a hang, never a silent partial run).
  bool threw = false;
  try {
    sched.run_to_completion();
  } catch (const std::runtime_error& e) {
    threw = true;
    require(std::string(e.what()).find("admission deadlock") !=
                std::string::npos,
            "the error must name the deadlock: " + std::string(e.what()));
  }
  require(threw, "run_to_completion must throw on an unfixable queue");
  require(engine.ops().empty(), "no ops may run before the deadlock");
}

DGPP_TEST(scheduler_eosOnPrefillPick_retiresImmediatelyThenPeerAdmits) {
  // GIVEN a whose first picked token is EOS (the model answered in one
  // token) and b behind it:
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {kEos}, /*max_steps=*/5);    // a: EOS on the prefill pick
  engine.arm(0, {7, 8}, /*max_steps=*/2);    // b: reuses the freed slot
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 5));
  sched.submit(make_request("b", 5, 2));

  // WHEN run,
  sched.run_to_completion();

  // THEN a retires with a single generated token (Done/eos — no step
  // op for it), b admits on the next tick, and b's steps cap ends it.
  const std::string expected = "P:0:5 C:0 P:0:5 S:0:7 C:0";
  require(engine.op_stream() == expected,
          "prefill-EOS stream drifted:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected);
  const auto& a = sched.results()[0];
  require(a.status == Scheduler::Result::Status::kDone &&
             a.reason == Scheduler::Result::Reason::kEos &&
             a.steps_done == 1 && ids_joined(a.generated) == "999",
          "a: one token, Done/eos");
  const auto& b = sched.results()[1];
  require(b.status == Scheduler::Result::Status::kDone &&
             b.reason == Scheduler::Result::Reason::kSteps &&
             ids_joined(b.generated) == "7,8",
          "b: steps cap, both tokens");
}

DGPP_TEST(scheduler_cancellation_isolatedPeerTranscriptUnchanged) {
  // GIVEN the headline property: x runs twice — once solo, once
  // interleaved with y, which is cancelled after 2 of its 4 tokens.
  const auto run_pair = [&](bool with_y) {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.arm(0, {1, 2, 3, 4}, /*max_steps=*/4);  // x -> slot 0
    if (with_y) engine.arm(1, {5, 6, 7, 8}, /*max_steps=*/4);  // y
    Scheduler sched(&engine, {kEos});
    sched.submit(make_request("x", 5, 4));
    if (with_y) sched.submit(make_request("y", 5, 4, /*cancel_after=*/2));
    sched.run_to_completion();
    return std::make_pair(engine.op_stream(), sched.results()[0]);
  };

  // WHEN both runs complete,
  const auto [solo_stream, solo_x] = run_pair(false);
  const auto [pair_stream, pair_x] = run_pair(true);

  // THEN x's transcript is IDENTICAL alone vs interleaved-with-a-
  // cancelled-peer: same ids, same status, same step count. The peer's
  // cancellation released its slot mid-flight and touched nothing else.
  require(ids_joined(solo_x.generated) == "1,2,3,4", "x solo ids");
  require(ids_joined(pair_x.generated) == "1,2,3,4",
          "x interleaved ids must equal solo: " +
              ids_joined(pair_x.generated));
  require(solo_x.status == pair_x.status &&
             solo_x.reason == pair_x.reason &&
             solo_x.steps_done == pair_x.steps_done,
          "x's terminal state must be identical across runs");
  // And the pair run shows y admitted, stepped twice, cancelled, closed
  // — while x keeps decoding to its cap.
  const std::string expected =
      "P:0:5 S:0:1 P:1:5 S:1:5 C:1 S:0:2 S:0:3 C:0";
  require(pair_stream == expected,
          "pair stream drifted:\n  got:      " + pair_stream +
              "\n  expected: " + expected);
}

DGPP_TEST(scheduler_sameScenarioTwice_identicalOpStreams) {
  // GIVEN a scenario with deferral, cancellation, and EOS mixed,
  const auto run = [&]() {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/3, /*block_tokens=*/4);
    // Pool fits one reservation at a time; x EOSes on its 3rd token
    // (before its cap), freeing space for y early.
    engine.arm(0, {1, 2, kEos}, /*max_steps=*/4);  // x -> slot 0
    engine.arm(0, {7, 8}, /*max_steps=*/2);        // y -> reuses slot 0
    Scheduler sched(&engine, {kEos});
    sched.submit(make_request("x", 5, 4));
    sched.submit(make_request("y", 5, 2, /*cancel_after=*/1));
    sched.run_to_completion();
    std::vector<std::string> summary;
    for (const auto& r : sched.results())
      summary.push_back(std::to_string(static_cast<int>(r.status)) + ":" +
                        ids_joined(r.generated));
    return std::make_pair(engine.op_stream(), summary);
  };

  // WHEN run twice,
  const auto first = run();
  const auto second = run();

  // THEN the op stream AND every result are identical — the §11
  // identical-rank-order invariant in miniature (if two runs of the
  // same pure function ever disagree, the fabric would desync).
  require(first.first == second.first,
          "op streams must be identical across runs");
  require(first.second == second.second,
          "results must be identical across runs");
}

DGPP_TEST(scheduler_eosMidRun_retiresBeforeStepsCap) {
  // GIVEN a request whose 3rd token is EOS with a 5-step cap,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {1, 2, kEos}, /*max_steps=*/5);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 5));

  // WHEN run,
  sched.run_to_completion();

  // THEN it retires Done/eos at 3 tokens — EOS dominates the cap.
  const std::string expected = "P:0:5 S:0:1 S:0:2 C:0";
  require(engine.op_stream() == expected,
          "mid-run EOS stream drifted:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected);
  const auto& a = sched.results()[0];
  require(a.reason == Scheduler::Result::Reason::kEos && a.steps_done == 3,
          "Done/eos at 3 tokens");
}

DGPP_TEST(scheduler_oneTokenCap_retiresOnPrefillWithoutDecode) {
  // GIVEN a request whose whole output budget is the prefill pick,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {17}, /*max_steps=*/1);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("one", 5, 1));

  // WHEN it runs, THEN no decode step is issued: the prefill pick is token
  // one by the SchedulerRequest contract and therefore meets the cap.
  sched.run_to_completion();
  require(engine.op_stream() == "P:0:5 C:0",
          "max_steps=1 must not issue an extra decode: " +
              engine.op_stream());
  const auto& out = sched.results()[0];
  require(out.reason == Scheduler::Result::Reason::kSteps &&
              out.steps_done == 1 && ids_joined(out.generated) == "17",
          "one-token cap must return exactly the prefill pick");
}

DGPP_TEST(scheduler_multiTokenStep_eosInMiddleDropsSuffix) {
  // GIVEN one speculative pass that returns a token, EOS, then a token the
  // device happened to decide after the public request had ended,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm_batches(0, /*first=*/1, {{2, kEos, 77}}, /*max_steps=*/8);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("spec", 5, 8));

  // WHEN it runs, THEN EOS is observable and the suffix is not.
  sched.run_to_completion();
  require(engine.op_stream() == "P:0:5 S:0:1 C:0",
          "one speculative pass then close");
  const auto& out = sched.results()[0];
  require(out.reason == Scheduler::Result::Reason::kEos &&
              out.steps_done == 3 && ids_joined(out.generated) == "1,2,999",
          "tokens after an in-batch EOS must be dropped");
}

DGPP_TEST(scheduler_multiTokenStep_capOvershootDropsSuffix) {
  // GIVEN two output slots left and a speculative pass returning three,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm_batches(0, /*first=*/1, {{2, 3, 4}}, /*max_steps=*/3);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("spec", 5, 3));

  // WHEN it runs, THEN exactly the remaining two land in the transcript.
  sched.run_to_completion();
  const auto& out = sched.results()[0];
  require(out.reason == Scheduler::Result::Reason::kSteps &&
              out.steps_done == 3 && ids_joined(out.generated) == "1,2,3",
          "a speculative batch must truncate exactly at max_steps");
}

using dgpp::sched::QueueFullError;
using dgpp::sched::SchedulerObserver;

// The recording observer: every event in global fire order (the SSE tap
// in miniature — ordering IS the contract being tested).
class RecordingObserver : public SchedulerObserver {
 public:
  struct Event {
    std::string kind;  // "tok" | "end"
    std::string id;
    int64_t token = -1;
    int steps_done = -1;
    Scheduler::Result::Status status{};
  };
  void on_token(const std::string& id, int64_t token,
                int steps_done) override {
    events_.push_back({"tok", id, token, steps_done, {}});
  }
  void on_retire(const std::string& id,
                 const Scheduler::Result& result) override {
    events_.push_back({"end", id, -1, result.steps_done, result.status});
  }
  const std::vector<Event>& events() const { return events_; }
  std::string replay() const {
    std::string s;
    for (const Event& e : events_) {
      if (!s.empty()) s += " ";
      if (e.kind == "tok") s += "T(" + e.id + "," + std::to_string(e.token) + ")";
      else s += "E(" + e.id + "," + std::to_string(e.steps_done) + ")";
    }
    return s;
  }

 private:
  std::vector<Event> events_;
};

// DGPP_TEST(scheduler_observer...) uses this; keep helpers below the
// observer so the replay formatting stays next to the contract.
size_t count_kind(const RecordingObserver& o, const std::string& kind,
                  const std::string& id) {
  size_t n = 0;
  for (const auto& e : o.events())
    if (e.kind == kind && e.id == id) ++n;
  return n;
}

DGPP_TEST(scheduler_submit_rejectsManifestErrorsLoudly) {
  // GIVEN a scheduler with one request,
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));

  // WHEN malformed requests are submitted, THEN each refusal names the
  // offense (identical on every rank — a partial manifest would
  // deadlock the fabric).
  const auto throws_with = [&](SchedulerRequest r, const std::string& needle) {
    try {
      sched.submit(std::move(r));
    } catch (const std::invalid_argument& e) {
      require(std::string(e.what()).find(needle) != std::string::npos,
              "refusal must name it: " + std::string(e.what()));
      return;
    }
    throw std::runtime_error("submit should have refused: " + needle);
  };
  throws_with(make_request("a", 5, 3), "duplicate");
  throws_with(make_request("b", 0, 3), "empty prompt");
  throws_with(make_request("b", 5, 0), "at least one token");
  throws_with(make_request("b", 5, 3, /*cancel_after=*/4), "cancel_after");
}

// ---------------------------------------------------------------------------
// Stage 4 surface: tick mode, dynamic arrival, bounded queue, external
// cancel, the observer, meters.
// ---------------------------------------------------------------------------

DGPP_TEST(scheduler_tickLoop_matchesRunToCompletion_exactly) {
  // GIVEN a scenario mixing deferral, scripted cancellation, and EOS,
  const auto run = [&](bool tick_mode) {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/3, /*block_tokens=*/4);
    engine.arm(0, {1, 2, kEos}, /*max_steps=*/4);  // x -> slot 0
    engine.arm(0, {7, 8}, /*max_steps=*/2);        // y -> reuses slot 0
    Scheduler sched(&engine, {kEos});
    sched.submit(make_request("x", 5, 4));
    sched.submit(make_request("y", 5, 2, /*cancel_after=*/1));
    // WHEN driven either by run_to_completion or by raw ticks,
    if (tick_mode)
      while (sched.tick()) {
      }
    else
      sched.run_to_completion();
    std::vector<std::string> summary;
    for (const auto& r : sched.results())
      summary.push_back(std::to_string(static_cast<int>(r.status)) + ":" +
                        ids_joined(r.generated));
    return std::make_pair(engine.op_stream(), summary);
  };

  // THEN both drivers produce the IDENTICAL op stream and results — the
  // tick extraction must be a pure refactor (the fabric's manifest path
  // rides on it staying bit-equal).
  const auto batch = run(false);
  const auto ticked = run(true);
  require(batch.first == ticked.first,
          "tick-mode op stream drifted from run_to_completion:\n  batch: " +
              batch.first + "\n  tick:  " + ticked.first);
  require(batch.second == ticked.second,
          "tick-mode results drifted from run_to_completion");
}

DGPP_TEST(scheduler_dynamicArrival_transcriptsMatchSolo) {
  // GIVEN a generating mid-answer, with b arriving mid-run,
  const auto solo = [&](const char* id, std::vector<int32_t> script,
                        int max_steps) {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.arm(0, std::move(script), max_steps);
    Scheduler sched(&engine, {kEos});
    sched.submit(make_request(id, 5, max_steps));
    sched.run_to_completion();
    return ids_joined(sched.results()[0].generated);
  };
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3, 4}, /*max_steps=*/4);  // a -> slot 0
  engine.arm(1, {5, 6}, /*max_steps=*/2);       // b -> slot 1
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 4));

  // WHEN a ticks twice alone, b submits mid-run, and the loop drives to
  // completion (the service's exact arrival shape),
  require(sched.tick(), "tick 1 works");
  require(sched.tick(), "tick 2 works");
  sched.submit(make_request("b", 5, 2));
  while (sched.tick()) {
  }

  // THEN the op stream shows b admitted at the next tick's alternation
  // slot, and both transcripts equal their solo runs — dynamic arrival
  // preserves the isolation property.
  const std::string expected =
      "P:0:5 S:0:1 S:0:2 P:1:5 S:1:5 C:1 S:0:3 C:0";
  require(engine.op_stream() == expected,
          "dynamic-arrival stream drifted:\n  got:      " +
              engine.op_stream() + "\n  expected: " + expected);
  require(ids_joined(sched.results()[0].generated) ==
              solo("a", {1, 2, 3, 4}, 4),
          "a's transcript must match its solo run");
  require(ids_joined(sched.results()[1].generated) == solo("b", {5, 6}, 2),
          "b's transcript must match its solo run");
  require(!sched.has_pending(), "nothing pending after completion");
}

DGPP_TEST(scheduler_boundedQueue_shedsWhenFullThenAdmits) {
  // GIVEN a scheduler with a one-deep admission queue,
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3}, /*max_steps=*/3);  // a -> slot 0
  engine.arm(1, {4, 5, 6}, /*max_steps=*/3);  // b -> slot 1
  Scheduler sched(&engine, {kEos}, /*queue_limit=*/1);
  sched.submit(make_request("a", 5, 3));

  // WHEN the queue is full, try_submit sheds (no throw — this is load,
  // not an error) and submit throws QueueFullError; after a's admission
  // drains the queue, b lands and runs normally.
  require(!sched.try_submit(make_request("b", 5, 3)),
          "try_submit must shed when the queue is full");
  bool shed = false;
  try {
    sched.submit(make_request("b", 5, 3));
  } catch (const QueueFullError&) {
    shed = true;
  }
  require(shed, "submit must throw QueueFullError at the bound");
  require(sched.tick(), "tick admits a (draining the queue)");
  require(sched.try_submit(make_request("b", 5, 3)),
          "b lands once the queue has room");
  while (sched.tick()) {
  }
  require(sched.results().size() == 2,
          "exactly a and the landed b — a shed request is never recorded");
}

DGPP_TEST(scheduler_externalCancel_retiresAtNextTickWithoutExtraStep) {
  // GIVEN a mid-generation request (three tokens served, one to go),
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3, 4}, /*max_steps=*/4);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 4));
  require(sched.tick(), "tick 1: admit + first step");
  require(sched.tick(), "tick 2: second step");

  // WHEN the client disconnects (external cancel) before the next tick,
  require(sched.cancel("a"), "cancel flags a live request");

  // THEN the next tick's SWEEP retires a — Cancelled with the tokens
  // served so far, NO fourth engine op (a cancelled request never pays
  // one more step), and the tick reports idle-after (the retirement
  // rode on the false — the documented tick contract). A late re-cancel
  // is a no-op.
  require(!sched.tick(), "the sweep tick retires a and reports idle-after");
  const std::string expected = "P:0:5 S:0:1 S:0:2 C:0";
  require(engine.op_stream() == expected,
          "cancel must retire without an extra step:\n  got:      " +
              engine.op_stream() + "\n  expected: " + expected);
  const auto& a = sched.results()[0];
  require(a.status == Scheduler::Result::Status::kCancelled &&
              a.reason == Scheduler::Result::Reason::kCancelled &&
              a.steps_done == 3 && ids_joined(a.generated) == "1,2,3",
          "a: Cancelled at 3 tokens");
  require(!sched.cancel("a"), "re-cancel of a terminal request is a no-op");
  require(!sched.has_pending(), "idle after the cancel");
  require(!sched.tick(), "a further tick is idle");
}

DGPP_TEST(scheduler_externalCancel_queuedRequestNeverAdmits) {
  // GIVEN a pool that fits one reservation at a time: a active, b queued,
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/2, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3}, /*max_steps=*/3);  // a -> slot 0
  engine.arm(1, {4, 5, 6}, /*max_steps=*/3);  // b -> slot 1 (never used)
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));
  sched.submit(make_request("b", 5, 3));
  require(sched.tick(), "tick 1 admits a; b defers on budget");

  // WHEN b is cancelled while queued,
  require(sched.cancel("b"), "cancel flags the queued request");
  while (sched.tick()) {
  }

  // THEN b retires Cancelled having never touched an engine slot (no
  // prefill, no close — the op stream is a's solo stream) and a
  // finishes untouched.
  const std::string expected = "P:0:5 S:0:1 S:0:2 C:0";
  require(engine.op_stream() == expected,
          "queued cancel must be invisible to the engine:\n  got:      " +
              engine.op_stream() + "\n  expected: " + expected);
  const auto& b = sched.results()[1];
  require(b.status == Scheduler::Result::Status::kCancelled &&
              b.steps_done == 0 && b.generated.empty() && b.slot == -1,
          "b: Cancelled, never admitted");
  require(sched.results()[0].status == Scheduler::Result::Status::kDone &&
              ids_joined(sched.results()[0].generated) == "1,2,3",
          "a finished normally");
}

DGPP_TEST(scheduler_observer_eventsInFireOrderWithLifecycle) {
  // GIVEN a scenario with EOS, a steps cap, and a cancellation (b reuses
  // slot 0 after a's EOS retires it — lowest-free-slot policy),
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {1, kEos}, /*max_steps=*/5);  // a: EOS at token 2
  engine.arm(0, {4, 5, 6}, /*max_steps=*/3);  // b: reuses slot 0
  Scheduler sched(&engine, {kEos});
  RecordingObserver observer;
  sched.set_observer(&observer);
  sched.submit(make_request("a", 5, 5));
  sched.submit(make_request("b", 5, 3, /*cancel_after=*/2));

  // WHEN run to completion,
  sched.run_to_completion();

  // THEN the observer saw every token BEFORE the retire that may follow
  // it, one retire per request, and the counts/steps match the results.
  const std::string expected =
      "T(a,1) T(a,999) E(a,2) T(b,4) T(b,5) E(b,2)";
  require(observer.replay() == expected,
          "event order drifted:\n  got:      " + observer.replay() +
              "\n  expected: " + expected);
  require(count_kind(observer, "end", "a") == 1 &&
              count_kind(observer, "end", "b") == 1,
          "exactly one retire event per request");
  const auto& a = sched.results()[0];
  const auto& b = sched.results()[1];
  require(a.reason == Scheduler::Result::Reason::kEos && a.steps_done == 2,
          "a: EOS at 2 tokens");
  require(b.status == Scheduler::Result::Status::kCancelled &&
              b.steps_done == 2,
          "b: cancelled after 2 tokens");
}

DGPP_TEST(scheduler_meters_trackQueueActiveTerminalAndTokens) {
  // GIVEN a bounded queue with one request landing,
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/2, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3}, /*max_steps=*/3);  // a
  engine.arm(0, {7, 8}, /*max_steps=*/2);     // b: admits after a retires
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 3));
  sched.submit(make_request("b", 5, 2));

  // WHEN sampled mid-run and after completion,
  const auto mid = sched.meters();  // everything queued pre-tick
  while (sched.tick()) {
  }
  const auto end = sched.meters();

  // THEN the meters agree with the policy at both points (pool meters
  // read the engine's own accounting, so in-use matches its arithmetic).
  require(mid.queued == 2 && mid.active == 0 && mid.terminal == 0 &&
              mid.tokens_generated == 0 && mid.pool_blocks_total == 2,
          "pre-tick meters: two queued, nothing moving");
  require(end.queued == 0 && end.active == 0 && end.terminal == 2 &&
              end.tokens_generated == 5 && end.pool_blocks_in_use == 0,
          "post-run meters: both terminal, 5 tokens total, pool drained");
}

DGPP_TEST(scheduler_retire_releasesEverythingButTheTombstoneAndResult) {
  // GIVEN three long-prompt requests on a batch scheduler (retired records
  // kept: the manifest contract), run to completion,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/1000, /*block_tokens=*/4);
  engine.arm(0, {1, 2, 3}, /*max_steps=*/3);  // a
  engine.arm(0, {4, 5, 6}, /*max_steps=*/3);  // b
  engine.arm(0, {7, 8, 9}, /*max_steps=*/3);  // c
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 1000, 3));
  sched.submit(make_request("b", 1000, 3));
  sched.submit(make_request("c", 1000, 3));
  const auto queued = sched.meters();
  sched.run_to_completion();
  const auto done = sched.meters();

  // THEN the records held their prompts while queued (3,000 ids) and only
  // the results' generated ids after (9): a retired request releases its
  // prompt, keeps its result, and its tombstone still answers to its id.
  require(queued.records == 3 && queued.record_tokens == 3000,
          "queued records hold their prompts");
  require(done.records == 3 && done.terminal == 3 && done.record_tokens == 9,
          "retired records hold only the results' generated ids");
  require(sched.results().size() == 3 &&
              ids_joined(sched.results()[0].generated) == "1,2,3" &&
              ids_joined(sched.results()[2].generated) == "7,8,9",
          "the results are intact");
  require(!sched.cancel("a"), "a late cancel of a kept tombstone is a no-op");
  bool duplicate = false;
  try {
    sched.submit(make_request("a", 5, 3));
  } catch (const std::invalid_argument&) {
    duplicate = true;
  }
  require(duplicate, "a kept tombstone still rejects its id");
}

DGPP_TEST(scheduler_keepRetiredOff_compactsEveryTickAndMovesNoOp) {
  // GIVEN two identically armed two-row engines under two schedulers, one
  // keeping retired records (the batch contract), one not (the service's
  // and the peers' setting), and a script whose retirements interleave
  // with live requests: a and b overlap and b outlives a; c and d wait in
  // the queue, take slot 0 in turn, and d outlives b,
  const auto arm = [](FakeEngine& e) {
    e.arm(0, {1, 2, 3}, /*max_steps=*/3);             // a: slot 0
    e.arm(1, {10, 11, 12, 13, 14}, /*max_steps=*/5);  // b: slot 1
    e.arm(0, {20, 21}, /*max_steps=*/2);              // c: slot 0 after a
    e.arm(0, {30, 31, 32, 33}, /*max_steps=*/4);      // d: slot 0 after c
  };
  FakeEngine keep_engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4,
                         /*batch_capacity=*/2);
  FakeEngine drop_engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4,
                         /*batch_capacity=*/2);
  arm(keep_engine);
  arm(drop_engine);
  Scheduler keep(&keep_engine, {kEos});
  Scheduler drop(&drop_engine, {kEos});
  drop.set_keep_retired(false);
  for (Scheduler* s : {&keep, &drop}) {
    s->submit(make_request("a", 5, 3));
    s->submit(make_request("b", 5, 5));
    s->submit(make_request("c", 5, 2));
    s->submit(make_request("d", 5, 4));
  }

  // WHEN both tick to completion, the compacting one checked after every
  // tick,
  int ticks = 0;
  bool compacted_under_load = false;
  for (;;) {
    const bool more_keep = keep.tick();
    const bool more_drop = drop.tick();
    ++ticks;
    require(more_keep == more_drop, "the schedulers disagree on pending work");
    const auto k = keep.meters();
    const auto d = drop.meters();
    // THEN after every tick the compacting scheduler holds exactly its live
    // requests (results parallel to them, none terminal), while the other
    // keeps every record,
    require(d.records == d.active + d.queued,
            "tick " + std::to_string(ticks) + ": " + std::to_string(d.records) +
                " records held against " + std::to_string(d.active + d.queued) +
                " live");
    require(static_cast<int64_t>(drop.results().size()) == d.records &&
                std::none_of(drop.results().begin(), drop.results().end(),
                             [](const Scheduler::Result& r) {
                               return r.status == Scheduler::Result::Status::kDone ||
                                      r.status == Scheduler::Result::Status::kCancelled;
                             }),
            "tick " + std::to_string(ticks) + ": a retired result survived");
    require(k.records == 4 && k.terminal == d.terminal,
            "the batch scheduler keeps its four records; retirements agree");
    if (d.active > 0 && k.terminal > 0) compacted_under_load = true;
    if (!more_keep) break;
  }
  require(compacted_under_load, "the script must retire under live load");
  // the compaction moved no op — the same admissions, the same round-robin
  // slices and the same closes reached both engines — and the counters,
  // the transcripts and a late cancel read the same either way.
  require(drop_engine.op_stream() == keep_engine.op_stream(),
          "the op stream moved across a compaction:\n  kept:      " +
              keep_engine.op_stream() + "\n  compacted: " +
              drop_engine.op_stream());
  require(drop_engine.batch_calls() == keep_engine.batch_calls(),
          "the batch slices moved across a compaction");
  require(keep.results().size() == 4 &&
              ids_joined(keep.results()[1].generated) == "10,11,12,13,14" &&
              ids_joined(keep.results()[3].generated) == "30,31,32,33",
          "the batch scheduler's transcripts");
  require(drop.meters().records == 0 && drop.results().empty() &&
              drop.meters().terminal == 4 && drop.meters().tokens_generated == 14 &&
              keep.meters().tokens_generated == 14 && !drop.has_pending(),
          "drained: nothing held, four retirements and 14 tokens counted");
  require(!drop.cancel("a") && !keep.cancel("a"),
          "a late cancel is a no-op, compacted or kept");
}

// Grow-on-demand (M6 6d): the observer's growth events.
struct GrowLog final : dgpp::sched::SchedulerObserver {
  std::vector<std::string> grows, retires, evictions;
  void on_token(const std::string&, int64_t, int) override {}
  void on_retire(const std::string& id, const Scheduler::Result& r) override {
    retires.push_back(id + ":" + std::to_string(static_cast<int>(r.reason)) + ":" +
                      std::to_string(r.steps_done));
  }
  void on_grow(const std::string& id, int64_t tokens) override {
    grows.push_back(id + ":" + std::to_string(tokens));
  }
  void on_prefix(const std::string& id, const char* op, int64_t, int slot) override {
    if (std::string(op) == "evict") evictions.push_back(id + ":" + std::to_string(slot));
  }
};

std::vector<int32_t> long_script(int n) {
  std::vector<int32_t> t;
  for (int i = 0; i < n; ++i) t.push_back(3 + (i % 5));  // never kEos
  return t;
}

DGPP_TEST(scheduler_growOnDemand_admitsEarlyGrowsAtTickTopAndShedsTheYoungest) {
  // Pool 6 blocks of 4 tokens; two requests of prompt 4 + 12 steps (16
  // tokens = 4 blocks each). Full-reserve admits one at a time. Grow with
  // a 4-token window reserves 8 tokens = 2 blocks each: both admitted at
  // once; each grows at tick top when its next step would write past its
  // reservation; when the pool cannot cover even the minimum the YOUNGEST
  // is shed (Done / kPoolExhausted) and the oldest completes its 12 steps.
  // Every decision is a function of scheduler state alone: two identical
  // runs produce identical engine op streams and observer logs.
  using Mode = dgpp::sched::AdmissionPolicy::Mode;
  const auto run = [](Mode mode, std::string* ops, GrowLog* log) {
    FakeEngine engine(2, 6, 4);
    engine.arm(0, long_script(12), 12);
    engine.arm(mode == Mode::kGrowOnDemand ? 1 : 0, long_script(12), 12);
    dgpp::sched::AdmissionPolicy policy;
    policy.mode = mode;
    policy.window_tokens = 4;
    Scheduler sched(&engine, {kEos}, 0, policy);
    sched.set_observer(log);
    sched.submit(make_request("a", 4, 12));
    sched.submit(make_request("b", 4, 12));
    sched.run_to_completion();
    *ops = engine.op_stream();
    return std::make_pair(sched.results(), sched.meters());
  };
  std::string ops1, ops2, ops_full;
  GrowLog log1, log2, log_full;
  const auto [res1, m1] = run(Mode::kGrowOnDemand, &ops1, &log1);
  const auto [res2, m2] = run(Mode::kGrowOnDemand, &ops2, &log2);
  const auto [resf, mf] = run(Mode::kFullReserve, &ops_full, &log_full);
  // Both admitted before either retired (P:1 precedes C:0).
  require(ops1.find("P:1") != std::string::npos &&
              ops1.find("P:1") < ops1.find("C:0"),
          "grow: b admitted while a is live: " + ops1);
  require(ops_full.find("C:0") < ops_full.find("P:0:") + 1 ||
              ops_full.find("C:0") < ops_full.rfind("P:0"),
          "full: b admitted only after a retired: " + ops_full);
  require(res1[0].status == Scheduler::Result::Status::kDone &&
              res1[0].reason == Scheduler::Result::Reason::kSteps &&
              res1[0].steps_done == 12,
          "grow: the oldest completes its 12 steps");
  require(res1[1].status == Scheduler::Result::Status::kDone &&
              res1[1].reason == Scheduler::Result::Reason::kPoolExhausted &&
              res1[1].steps_done < 12 && res1[1].steps_done > 0,
          "grow: the youngest shed at exhaustion after some tokens, got " +
              std::to_string(res1[1].steps_done));
  require(!log1.grows.empty() && m1.reservations_grown ==
                                     static_cast<int64_t>(log1.grows.size()),
          "grow: growth events observed and metered");
  require(m1.requests_shed_pool == 1 && m1.pool_blocks_in_use == 0,
          "grow: one shed, the pool empty at the end");
  require(resf[0].reason == Scheduler::Result::Reason::kSteps &&
              resf[1].reason == Scheduler::Result::Reason::kSteps &&
              log_full.grows.empty() && mf.requests_shed_pool == 0,
          "full-reserve: both complete, nothing grows or sheds");
  // Determinism: the same manifest, the same streams.
  require(ops1 == ops2 && log1.grows == log2.grows && log1.retires == log2.retires,
          "grow: two runs are identical");
  // The growth targets are monotone per request and never exceed the
  // lifetime (16 tokens); the first grow lands before the 5th step (the
  // 8-token reservation covers prompt 4 + 3 written tokens + 1).
  int64_t last_a = 0;
  for (const std::string& g : log1.grows) {
    if (g.rfind("a:", 0) != 0) continue;
    const int64_t t = std::stoll(g.substr(2));
    require(t > last_a && t <= 16, "grow: a's reservation grows monotonically within its lifetime");
    last_a = t;
  }
  require(last_a == 16, "grow: a reached its full reservation");
}

DGPP_TEST(scheduler_growOnDemand_aLoneRequestShedsItselfAndAWindowNeverBelowTheStepWidth) {
  // A single request that can never fit its lifetime is admitted under
  // grow (the door check is the service's) and sheds ITSELF when the pool
  // is spent: Done / kPoolExhausted with the tokens it got. And the
  // window is clamped to the engine's step width plus one, so a step
  // never writes past a reservation.
  FakeEngine engine(1, 3, 4);  // 12 tokens of pool
  engine.arm(0, long_script(40), 40);
  dgpp::sched::AdmissionPolicy policy;
  policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  policy.window_tokens = 1;  // below the width + 1: clamped to 2
  Scheduler sched(&engine, {kEos}, 0, policy);
  sched.submit(make_request("solo", 4, 40));
  sched.run_to_completion();
  const Scheduler::Result& r = sched.results()[0];
  require(r.status == Scheduler::Result::Status::kDone &&
              r.reason == Scheduler::Result::Reason::kPoolExhausted,
          "solo: shed itself at exhaustion");
  // 12 tokens of pool: prompt 4 + the generated tokens the KV holds; the
  // pending pick is the last one — at most 9 tokens generated.
  require(r.steps_done >= 7 && r.steps_done <= 9,
          "solo: generated what the pool allowed, got " + std::to_string(r.steps_done));
  require(sched.meters().requests_shed_pool == 1 && sched.meters().pool_blocks_in_use == 0,
          "solo: metered and released");
  bool threw = false;
  try {
    dgpp::sched::AdmissionPolicy bad;
    bad.window_tokens = 0;
    Scheduler s(&engine, {kEos}, 0, bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "a zero window is refused");
}

}  // namespace

DGPP_TEST(scheduler_sampling_specArmsTheSlotBeforeItsPrefillPick) {
  // GIVEN a sampling-capable engine and one stochastic request,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4,
                    /*batch_capacity=*/1, /*can_sample=*/true);
  engine.arm(0, {1, 2}, /*max_steps=*/2);
  Scheduler sched(&engine, {kEos});
  SchedulerRequest r = make_request("a", 5, 2);
  r.sampling.temperature = 1.0f;
  r.sampling.top_p = 0.95f;
  r.seed = 99;
  sched.submit(std::move(r));

  // WHEN it runs,
  sched.run_to_completion();

  // THEN the slot was armed with the request's seed immediately before its
  // prefill (the prefill pick is the first draw), and nothing else moved.
  require(engine.op_stream() == "A:0:99 P:0:5 S:0:1 C:0",
          "arming must precede the prefill: " + engine.op_stream());

  // AND a greedy request on the same engine arms nothing.
  FakeEngine greedy_engine(1, 100, 4, 1, /*can_sample=*/true);
  greedy_engine.arm(0, {1, 2}, 2);
  Scheduler greedy(&greedy_engine, {kEos});
  greedy.submit(make_request("g", 5, 2));
  greedy.run_to_completion();
  require(greedy_engine.op_stream() == "P:0:5 S:0:1 C:0",
          "greedy requests keep the exact op stream: " +
              greedy_engine.op_stream());

  // AND a constrained request arms its grammar after the sampling spec and
  // before the prefill — the prefill pick is the first masked position.
  FakeEngine constrained_engine(1, 100, 4, 1, /*can_sample=*/true);
  constrained_engine.arm(0, {1, 2}, 2);
  Scheduler constrained(&constrained_engine, {kEos});
  SchedulerRequest c = make_request("c", 5, 2);
  c.sampling.temperature = 1.0f;
  c.seed = 7;
  c.grammar.mode = dgpp::text::GrammarSpec::Mode::kRequired;
  c.grammar.tools.push_back(dgpp::text::GrammarTool{"f", false, {}, {}, {}, false});
  constrained.submit(std::move(c));
  constrained.run_to_completion();
  require(constrained_engine.op_stream() == "A:0:7 G:0:3:1 P:0:5 S:0:1 C:0",
          "the grammar arms before the prefill: " +
              constrained_engine.op_stream());
}

DGPP_TEST(scheduler_sampling_refusalsAreManifestErrors) {
  // A stochastic request against a greedy-only engine, and an invalid spec
  // against any engine, throw at submit — identically on every rank, never
  // reaching the engine.
  FakeEngine greedy_engine(1, 100, 4);
  Scheduler greedy(&greedy_engine, {kEos});
  SchedulerRequest stochastic = make_request("s", 5, 2);
  stochastic.sampling.temperature = 0.8f;
  bool threw = false;
  try {
    greedy.submit(stochastic);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "a greedy engine must refuse a stochastic request");
  require(greedy_engine.op_stream().empty(), "nothing reached the engine");

  // A constrained request against an engine without masks: refused at
  // submit too, and identically so on every rank.
  SchedulerRequest constrained = make_request("c", 5, 2);
  constrained.grammar.mode = dgpp::text::GrammarSpec::Mode::kForbidCalls;
  threw = false;
  try {
    greedy.submit(constrained);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "an engine without masks must refuse a constrained request");
  require(greedy_engine.op_stream().empty(), "nothing reached the engine");

  FakeEngine sampling_engine(1, 100, 4, 1, /*can_sample=*/true);
  Scheduler sampler(&sampling_engine, {kEos});
  SchedulerRequest bad = make_request("b", 5, 2);
  bad.sampling.temperature = 1.0f;
  bad.sampling.top_p = 2.0f;
  threw = false;
  try {
    sampler.submit(bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "an invalid spec must be refused at submit");
  require(!sampler.has_pending(), "the refused request was never queued");
}

// The logprobs channel: a request that asks arms the slot ("L") before the
// prefill, every token's entry reaches the observer right after its
// on_token — including the two tokens of a speculative step — and a
// request that asks on an engine that reports none is refused at submit.
class LogprobObserver : public dgpp::sched::SchedulerObserver {
 public:
  void on_token(const std::string& id, int64_t token, int steps_done) override {
    events.push_back("T:" + id + ":" + std::to_string(token) + ":" +
                     std::to_string(steps_done));
  }
  void on_token_logprobs(const std::string& id, int steps_done,
                         const dgpp::sample::Result& lp) override {
    events.push_back("L:" + id + ":" + std::to_string(lp.token) + ":" +
                     std::to_string(steps_done) + ":" +
                     std::to_string(lp.top_logprobs.size()));
  }
  void on_retire(const std::string&, const Scheduler::Result&) override {}
  std::vector<std::string> events;
};

DGPP_TEST(scheduler_logprobs_rideWithEveryTokenWhenAsked) {
  FakeEngine engine(1, 100, 4, 1, /*can_sample=*/true);
  engine.arm_batches(0, 10, {{11, 12}, {13}}, /*max_steps=*/4);
  Scheduler sched(&engine, {kEos});
  LogprobObserver observer;
  sched.set_observer(&observer);
  SchedulerRequest r = make_request("a", 5, 4);
  r.logprobs = 1;
  r.sampling.logprobs = 1;
  sched.submit(std::move(r));
  sched.run_to_completion();
  require(engine.op_stream() == "L:0 P:0:5 S:0:10 S:0:12 C:0",
          "arming precedes the prefill: " + engine.op_stream());
  const std::vector<std::string> want{
      "T:a:10:1", "L:a:10:1:1", "T:a:11:2", "L:a:11:2:1", "T:a:12:3",
      "L:a:12:3:1", "T:a:13:4", "L:a:13:4:1"};
  require(observer.events == want, "every token's logprobs follow its on_token");

  FakeEngine greedy_engine(1, 100, 4);
  Scheduler greedy(&greedy_engine, {kEos});
  SchedulerRequest ask = make_request("b", 5, 2);
  ask.logprobs = 0;
  ask.sampling.logprobs = 0;
  bool threw = false;
  try {
    greedy.submit(ask);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "an engine without logprobs refuses at submit");
}

// ---- the prefix cache (M7 stage B) ------------------------------------------
// The fake's geometry below: blocks of 4 tokens, pool alignment 4, chunks
// of 2048 (never reached), so a prompt's cuts are the aligned images of its
// boundaries only.

SchedulerRequest make_cached_request(const std::string& id,
                                     std::vector<int64_t> prompt,
                                     std::vector<int64_t> boundaries,
                                     int max_steps) {
  SchedulerRequest r;
  r.id = id;
  r.prompt = std::move(prompt);
  r.boundaries = std::move(boundaries);
  r.max_steps = max_steps;
  return r;
}

std::vector<int64_t> counted_prompt(int n, int64_t base = 100) {
  std::vector<int64_t> p(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) p[static_cast<size_t>(i)] = base + i;
  return p;
}

// Physical block identities for growth under cache pressure. Aligned snapshots
// share full blocks with requests and other snapshots; only the last reference
// frees a block. The older fake's additive snapshot accounting cannot exercise
// an eviction that releases no physical capacity.
class SharedPrefixEngine : public FakeEngine {
 public:
  SharedPrefixEngine(int slots, int64_t blocks, int arena_slots)
      : FakeEngine(slots, blocks, 4) {
    set_prefix_arena(arena_slots, 4);
  }
  int64_t pool_blocks_in_use() const override {
    std::set<int> blocks;
    for (const auto& [req, ids] : request_blocks_) blocks.insert(ids.begin(), ids.end());
    for (const auto& [slot, ids] : snapshot_blocks_) blocks.insert(ids.begin(), ids.end());
    return static_cast<int64_t>(blocks.size());
  }
  int32_t prefill(int req, const std::vector<int64_t>& prompt) override {
    const int32_t token = FakeEngine::prefill(req, prompt);
    allocate(req, blocks_for_tokens(static_cast<int64_t>(prompt.size())));
    return token;
  }
  int32_t prefill_cached(int req, const std::vector<int64_t>& prompt, PrefixPrefill* plan) override {
    if (plan->attach_slot >= 0) request_blocks_[req] = snapshot_blocks_.at(plan->attach_slot);
    const int32_t token = FakeEngine::prefill_cached(req, prompt, plan);
    if (plan->snap_taken) snapshot(req, plan->snap_slot, plan->snap_position);
    if (plan->body_snap_taken) snapshot(req, plan->body_snap_slot, plan->body_snap_position);
    if (plan->head_snap_taken) snapshot(req, plan->head_snap_slot, plan->head_snap_position);
    if (plan->tools_snap_taken) snapshot(req, plan->tools_snap_slot, plan->tools_snap_position);
    return token;
  }
  void reserve(int req, int64_t tokens) override {
    FakeEngine::reserve(req, tokens);
    allocate(req, reservation_blocks(tokens));
  }
  void prefix_snapshot(int req, int slot, int64_t position) override {
    FakeEngine::prefix_snapshot(req, slot, position);
    snapshot(req, slot, position);
  }
  void prefix_release(int slot) override {
    const int64_t before = pool_blocks_in_use();
    FakeEngine::prefix_release(slot);
    snapshot_blocks_.erase(slot);
    releases.emplace_back(slot, before - pool_blocks_in_use());
  }
  void close(int req) override {
    FakeEngine::close(req);
    request_blocks_.erase(req);
  }
  std::vector<std::pair<int, int64_t>> releases;

 private:
  void allocate(int req, int64_t count) {
    auto& blocks = request_blocks_[req];
    while (static_cast<int64_t>(blocks.size()) < count) blocks.push_back(next_block_++);
    require(pool_blocks_in_use() <= pool_blocks_total(), "shared prefix fake: pool overdrawn");
  }
  void snapshot(int req, int slot, int64_t position) {
    require(position % 4 == 0, "shared prefix fake: snapshots must be block-aligned");
    const auto& blocks = request_blocks_.at(req);
    require(position / 4 <= static_cast<int64_t>(blocks.size()), "snapshot exceeds the reservation");
    snapshot_blocks_[slot] = std::vector<int>(blocks.begin(), blocks.begin() + position / 4);
  }
  int next_block_ = 0;
  std::map<int, std::vector<int>> request_blocks_, snapshot_blocks_;
};

// The chunked, walk-advancing version of the physical fake: the same
// block-identity accounting as SharedPrefixEngine (an eviction that only
// drops the cache's extra ref frees no physical block), plus ChunkFakeEngine's
// resumable prefill and one-walk-per-tick group advance (the "GA" op).
class ChunkSharedPrefixEngine : public SharedPrefixEngine {
 public:
  ChunkSharedPrefixEngine(int slots, int64_t blocks, int arena_slots)
      : SharedPrefixEngine(slots, blocks, arena_slots) {}
  int64_t prefill_chunk_alignment() const override { return 4; }
  int64_t prefill_chunk_limit() const override { return 16; }
  bool prefill_group_advance() const override { return true; }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t reserved,
                     int64_t budget, const PrefixPrefill& plan) override {
    if (plan.boundaries) last_boundaries = *plan.boundaries;
    auto copy = plan;
    const int32_t first = plan.attach_slot >= 0 || plan.snap_slot >= 0 ||
                                  plan.body_snap_slot >= 0 || plan.head_snap_slot >= 0 ||
                                  plan.tools_snap_slot >= 0
                              ? prefill_cached(req, prompt, &copy)
                              : prefill(req, prompt);
    reserve(req, reserved);
    pending_[req] = {static_cast<int64_t>(prompt.size()) - copy.attach_position,
                     budget,
                     first,
                     copy.snap_taken,
                     copy.body_snap_taken,
                     copy.head_snap_taken,
                     copy.tools_snap_taken};
  }
  PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
    auto& pending = pending_.at(req);
    const int64_t count = std::min(pending.remaining, budget > 0 ? budget : pending.budget);
    pending.remaining -= count;
    ops_.push_back("PF:" + std::to_string(req) + ":" + std::to_string(count));
    PrefillProgress out{count, pending.remaining == 0 ? pending.first : -1, pending.snap,
                        pending.body, pending.head, pending.tools};
    if (pending.remaining == 0) pending_.erase(req);
    return out;
  }
  std::vector<PrefillProgress> advance_prefill_group(const std::vector<int>& reqs,
                                                     const std::vector<int64_t>& budgets) override {
    std::string op = "GA";
    for (const int64_t b : budgets) op += ":" + std::to_string(b);
    ops_.push_back(op);
    std::vector<PrefillProgress> out;
    for (size_t i = 0; i < reqs.size(); ++i) out.push_back(advance_prefill(reqs[i], budgets[i]));
    return out;
  }
  std::vector<int32_t> step(int req) override {
    require(!pending_.contains(req), "an unfinished prefill must not decode");
    return SharedPrefixEngine::step(req);
  }
  void close(int req) override {
    pending_.erase(req);
    SharedPrefixEngine::close(req);
  }

 private:
  struct Pending {
    int64_t remaining, budget;
    int32_t first;
    bool snap, body, head, tools;
  };
  std::map<int, Pending> pending_;
};

DGPP_TEST(scheduler_growOnDemand_reclaimsIdleCacheBeforeSheddingAndReplays) {
  const auto run = [] {
    SharedPrefixEngine engine(1, 8, 4);
    dgpp::sched::AdmissionPolicy policy;
    policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
    policy.window_tokens = 4;
    Scheduler sched(&engine, {}, 0, policy);
    engine.arm(0, {10}, 1);
    sched.submit(make_cached_request("seed", counted_prompt(13), {12}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_entries == 1 && engine.pool_blocks_in_use() == 3,
            "one idle entry holds three of eight physical blocks");

    engine.arm(0, long_script(24), 24);
    auto live = make_request("live", 4, 24);
    live.no_cache = true;
    sched.submit(live);
    GrowLog log;
    sched.set_observer(&log);
    sched.run_to_completion();
    require(sched.find("live")->steps_done == 24 && sched.meters().requests_shed_pool == 0,
            "a seven-block lifetime reclaims idle cache instead of shedding after 16 tokens");
    require(sched.meters().prefix_evictions == 1 && engine.pool_blocks_in_use() == 0 &&
                engine.releases == std::vector<std::pair<int, int64_t>>{{0, 3}},
            "growth releases the engine snapshot, accounts for eviction, and returns all blocks");
    require(log.evictions == std::vector<std::string>{"live:0"},
            "the journal observer attributes eviction to the growing request");
    return std::make_pair(engine.op_stream(), sched.prefix_digest());
  };
  require(run() == run(), "replicated requests produce identical engine operations and cache digests");
}

DGPP_TEST(scheduler_growOnDemand_reclaimsOnlyTheMinimumAndPreservesLRU) {
  // Two independent one-block entries; a three-block initial reservation.
  // The next full window needs two blocks, but the next step needs just one.
  for (const int pool : {5, 6}) {
    SharedPrefixEngine engine(1, pool, 4);
    dgpp::sched::AdmissionPolicy policy;
    policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
    policy.window_tokens = 8;
    Scheduler sched(&engine, {kEos}, 0, policy);
    for (int i = 0; i < 2; ++i) {
      engine.arm(0, {10}, 1);
      sched.submit(make_cached_request("seed" + std::to_string(i), counted_prompt(5, 100 + i * 100), {4}, 1));
      sched.run_to_completion();
    }
    auto script = long_script(8);
    script.push_back(kEos);
    engine.arm(0, script, 16);
    auto live = make_request("live", 4, 16);
    live.no_cache = true;
    sched.submit(live);
    GrowLog log;
    sched.set_observer(&log);
    sched.run_to_completion();
    require(sched.find("live")->reason == Scheduler::Result::Reason::kEos &&
                sched.meters().requests_shed_pool == 0 && log.grows == std::vector<std::string>{"live:13"},
            "minimum growth keeps the request alive without reserving an unnecessary full window");
    const int evictions = pool == 5 ? 1 : 0;
    require(sched.meters().prefix_evictions == evictions &&
                engine.pool_blocks_in_use() == 2 - evictions,
            "evict only for the next step; keep all cache when the minimum already fits");
    require(engine.releases == (evictions ? std::vector<std::pair<int, int64_t>>{{0, 1}}
                                         : std::vector<std::pair<int, int64_t>>{}),
            "the oldest idle entry is the only victim");
  }
}

DGPP_TEST(scheduler_growOnDemand_retriesEvictionsThatReleaseNoSharedBlocks) {
  SharedPrefixEngine engine(1, 6, 4);
  dgpp::sched::AdmissionPolicy policy;
  policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  policy.window_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  engine.arm(0, {10}, 1);
  sched.submit(make_cached_request("seed", counted_prompt(5), {4}, 1));
  sched.run_to_completion();
  engine.arm(0, {10}, 1);
  sched.submit(make_cached_request("extend", counted_prompt(9), {4, 8}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_entries == 2 && engine.pool_blocks_in_use() == 2,
          "two idle histories share their first physical block");
  engine.arm(0, long_script(20), 20);
  auto live = make_request("live", 4, 20);
  live.no_cache = true;
  sched.submit(live);
  sched.run_to_completion();
  require(sched.find("live")->steps_done == 20 && sched.meters().requests_shed_pool == 0,
          "zero-reclaim eviction does not trigger shedding or stop reclamation");
  require(engine.releases == std::vector<std::pair<int, int64_t>>{{0, 0}, {1, 2}} &&
              sched.meters().prefix_evictions == 2 && engine.pool_blocks_in_use() == 0,
          "keep evicting until physical blocks return, then drain without a leak");
}

DGPP_TEST(scheduler_growOnDemand_preservesAttachedEntriesUntilTrueExhaustion) {
  SharedPrefixEngine engine(1, 5, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  policy.window_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  engine.arm(0, {10}, 1);
  sched.submit(make_cached_request("seed", counted_prompt(13), {12}, 1));
  sched.run_to_completion();
  engine.arm(0, long_script(24), 24);
  sched.submit(make_cached_request("attached", counted_prompt(13), {12}, 24));
  sched.run_to_completion();
  require(sched.meters().prefix_hits == 1 && sched.meters().requests_shed_pool == 1 &&
              sched.find("attached")->reason == Scheduler::Result::Reason::kPoolExhausted,
          "an attached history cannot provide capacity; true exhaustion still sheds");
  require(sched.meters().prefix_evictions == 0 && engine.releases.empty() &&
              engine.pool_blocks_in_use() == 3,
          "attached entry survives growth and its references remain after the shed");
}

DGPP_TEST(scheduler_growOnDemand_shedsYoungestOnlyAfterReclaimingIdleCache) {
  SharedPrefixEngine engine(2, 6, 4);
  dgpp::sched::AdmissionPolicy policy;
  policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  policy.window_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  engine.arm(0, {10}, 1);
  sched.submit(make_cached_request("seed", counted_prompt(5), {4}, 1));
  sched.run_to_completion();
  for (int i = 0; i < 2; ++i) {
    engine.arm(i, long_script(16), 16);
    auto request = make_request(i == 0 ? "older" : "younger", 4, 16);
    request.no_cache = true;
    sched.submit(request);
  }
  sched.run_to_completion();
  require(sched.find("older")->steps_done == 16 &&
              sched.find("younger")->reason == Scheduler::Result::Reason::kPoolExhausted &&
              sched.meters().requests_shed_pool == 1,
          "real oversubscription retains oldest-first priority after cache reclamation");
  require(engine.releases == std::vector<std::pair<int, int64_t>>{{0, 1}} &&
              engine.op_stream().find("F:0") < engine.op_stream().find("C:1") &&
              engine.pool_blocks_in_use() == 0,
          "the idle history is released before any live request is shed");
}

DGPP_TEST(scheduler_window_pressure_evicts_or_skips_an_optional_pin) {
  struct Engine : FakeEngine {
    Engine() : FakeEngine(1, 100, 4) { set_prefix_arena(8, 1); }
    bool blocked = false;
    bool prefix_reserve_window(int, int64_t) override { return !blocked; }
    void prefix_snapshot(int req, int slot, int64_t pos) override {
      if (blocked) {
        FakeEngine::prefix_release(slot);
        throw dgpp::WindowPinsExhausted("test window full");
      }
      FakeEngine::prefix_snapshot(req, slot, pos);
    }
  } engine;
  Scheduler sched(&engine, {kEos});
  engine.arm(0, {1}, 1);
  sched.submit(make_cached_request("seed", counted_prompt(13), {5}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_entries >= 1, "seeded victim");
  engine.blocked = true;
  engine.arm(0, {1, 2, 3}, 3);
  sched.submit(make_cached_request("pressure", counted_prompt(16, 200), {5}, 3));
  sched.run_to_completion();
  require(sched.find("pressure")->steps_done == 3 && sched.meters().prefix_evictions > 0 &&
              sched.meters().prefix_entries == 0 && engine.pinned_blocks() == 0,
          "evict under window pressure, then finish even if no victim remains");
  engine.blocked = false;
  engine.arm(0, {1}, 1);
  sched.submit(make_cached_request("again", counted_prompt(13), {5}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_entries >= 1, "snapshot resumes after pressure");
}

DGPP_TEST(scheduler_prefixCache_secondIdenticalPromptAttachesAtTheDeepestCut) {
  // GIVEN a 21-token prompt with boundaries at 5 and 13 (cuts 4 and 12) run
  // twice, back to back, on an engine with a four-slot arena:
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(1, {1, 2, 3}, 3);
  Scheduler sched(&engine, {kEos});
  require(sched.prefix_slots() == 4, "the cache takes the engine's arena");
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  sched.submit(make_cached_request("b", counted_prompt(21), {5, 13}, 3));
  sched.run_to_completion();

  // THEN the first prefill takes an entry at the deepest cut (12), the
  // second attaches to it there and takes none (the cut is the entry's);
  // both answers are the scripts'. The rolling snapshots: committed
  // positions 21, 22 — never aligned before the cap — so none.
  const std::string expected =
      "P:0:21 N:0:12@0 S:0:1 X:1:12@0 P:1:21 S:1:1 S:0:2 C:0 S:1:2 C:1";
  require(engine.op_stream() == expected,
          "prefix cache op stream:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected);
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_hits == 1 && m.prefix_misses == 1 && m.prefix_snapshots == 1 &&
              m.prefix_tokens_saved == 12 && m.prefix_entries == 1 &&
              m.prefix_blocks_pinned == 3,
          "prefix meters: one miss, one hit of 12 tokens, one entry pinning 3 blocks");
  require(ids_joined(sched.results()[1].generated) == "1,2,3", "b's ids");
}

DGPP_TEST(scheduler_prefixCache_reusesLongDocumentWithChangedTail) {
  FakeEngine engine(1, 10000, 64);
  engine.set_prefix_arena(6, 4);
  Scheduler sched(&engine, {});
  const auto original = counted_prompt(8221);
  auto changed = original;
  for (size_t i = 8192; i < changed.size(); ++i) changed[i] += 100000;
  for (int i = 0; i < 3; ++i) {
    engine.arm(0, {10}, 1);
    sched.submit(make_cached_request(std::to_string(i), i == 0 ? original : changed, {8220}, 1));
    sched.run_to_completion();
    if (i == 1)
      require(sched.meters().prefix_tokens_saved == 6144,
              "a changed question must reuse the earlier shared-document snapshot");
  }
  require(sched.meters().prefix_hits == 2 && sched.meters().prefix_misses == 1,
          "changed tail and identical repeat both hit");
  require(sched.meters().prefix_tokens_saved == 6144 + 8220,
          "identical repeats still use the deepest cut");
}

DGPP_TEST(scheduler_prefixCache_documentPolicyUnderArenaPressure) {
  for (int slots : {1, 2, 6, 27}) {
    FakeEngine engine(1, 10000, 4);
    engine.set_prefix_arena(slots, 4, 8);
    Scheduler sched(&engine, {});
    for (int i = 0; i < 7; ++i) {
      auto prompt = counted_prompt(39);
      prompt[35] += 100 * i;
      engine.arm(0, {10}, 1);
      sched.submit(make_cached_request(std::to_string(i), prompt, {36}, 1));
      sched.run_to_completion();
    }
    const auto meters = sched.meters();
    require(meters.prefix_entries <= slots, "document policy obeys arena capacity");
    if (slots >= 2)
      require(meters.prefix_hits == 6 && meters.prefix_tokens_saved == 6 * 24,
              "one shared body survives seven question variants under LRU pressure");
    else
      require(meters.prefix_hits == 0 && meters.prefix_snapshots == 7,
              "one-slot arena keeps the original deepest-snapshot behavior");
    auto edited = counted_prompt(39);
    edited[23] += 1000;
    engine.arm(0, {10}, 1);
    sched.submit(make_cached_request("body-edit", edited, {36}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_misses == meters.prefix_misses + 1,
            "editing before the body cut must miss");
  }
}

DGPP_TEST(scheduler_prefixCache_documentPolicyLeavesShortAndOptedOutPromptsAlone) {
  FakeEngine engine(1, 1000, 4);
  engine.set_prefix_arena(6, 4, 8);
  Scheduler sched(&engine, {});
  engine.arm(0, {10}, 1);
  sched.submit(make_cached_request("short", counted_prompt(31), {28}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_snapshots == 1, "fewer than four chunks: only the deepest cut");
  auto uncached = make_cached_request("off", counted_prompt(39), {36}, 1);
  uncached.no_cache = true;
  engine.arm(0, {10}, 1);
  sched.submit(uncached);
  sched.run_to_completion();
  require(sched.meters().prefix_snapshots == 1 && sched.meters().prefix_misses == 1,
          "opted-out long prompt never uses the arena");
}

DGPP_TEST(scheduler_prefixCache_documentContinuationPublishesBothSnapshots) {
  ChunkFakeEngine engine(1000);
  engine.set_prefix_arena(6, 2, 8);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 8;
  Scheduler sched(&engine, {}, 0, policy);
  auto prompt = counted_prompt(39);
  for (int i = 0; i < 3; ++i) {
    engine.arm(0, {10}, 1);
    if (i == 1) prompt[36] += 1000;
    sched.submit(make_cached_request(std::to_string(i), prompt, {38}, 1));
    sched.run_to_completion();
  }
  require(sched.meters().prefix_hits == 2 && sched.meters().prefix_tokens_saved == 24 + 38,
          "continuations publish the body and final cuts for later requests");
}

DGPP_TEST(scheduler_prefixCache_mtpLookaheadRejectsAnEditExactlyAtTheCut) {
  FakeEngine engine(1, 1000, 4);
  engine.set_prefix_arena(8, 4, 8);
  engine.prefill_lookahead_ = true;
  Scheduler sched(&engine, {});
  for (int i = 0; i < 3; ++i) {
    auto prompt = counted_prompt(39);
    if (i == 1) prompt[24] += 1000;
    if (i == 2) prompt[25] += 2000;
    engine.arm(0, {10}, 1);
    sched.submit(make_cached_request(std::to_string(i), prompt, {36}, 1));
    sched.run_to_completion();
    if (i == 1)
      require(sched.meters().prefix_hits == 0, "changed lookahead must not attach stale MTP state");
  }
  require(sched.meters().prefix_hits == 1 && sched.meters().prefix_tokens_saved == 24,
          "entries with distinct lookahead tokens coexist; a later tail edit reuses the right one");
}

DGPP_TEST(scheduler_prefixCache_promptEndpointSkipsOnlyAnExactRepeat) {
  class EndpointEngine : public ChunkFakeEngine {
   public:
    EndpointEngine() : ChunkFakeEngine(4096) {}
    PrefixInfo prefix_info() const override {
      auto info = ChunkFakeEngine::prefix_info();
      info.prompt_endpoint = true;
      return info;
    }
  } engine;
  engine.set_prefix_arena(12, 2, 512);
  engine.prefill_lookahead_ = true;
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 16;
  Scheduler sched(&engine, {}, 0, policy);
  auto prompt = counted_prompt(1024);
  for (int i = 0; i < 3; ++i) {
    if (i == 2) prompt.back() += 1;
    engine.arm(0, {10, 11}, 2);
    sched.submit(make_cached_request(std::to_string(i), prompt, {}, 2));
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == (i == 0 ? 0 : i == 1 ? 1024 : 1536),
            "exact repeat restores all tokens, tail edit restores the preceding chunk");
  }
}

DGPP_TEST(scheduler_prefixCache_wideComputeKeepsThePlannedSnapshotBoundary) {
  class WideEngine : public ChunkFakeEngine {
   public:
    WideEngine() : ChunkFakeEngine(4096) {}
    int64_t prefill_chunk_limit() const override { return 2048; }
    PrefixInfo prefix_info() const override {
      auto info = ChunkFakeEngine::prefix_info();
      info.chunk_tokens = 2048;
      info.cache_chunk_tokens = 512;
      info.prompt_endpoint = true;
      return info;
    }
  };
  for (int budget : {16, 2048}) {
    WideEngine engine;
    engine.set_prefix_arena(12, 2, 512);
    engine.prefill_lookahead_ = true;
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = budget;
    Scheduler sched(&engine, {}, 0, policy);
    engine.arm(0, {10, 11}, 2);
    sched.submit(make_cached_request("wide", counted_prompt(1024), {}, 2));
    sched.run_to_completion();
    require(engine.last_boundaries == std::vector<int64_t>{512},
            "a single forward and a resumable prefill both declare the inner snapshot");
    engine.arm(0, {10, 11}, 2);
    auto disabled = make_cached_request("disabled", counted_prompt(1024), {}, 2);
    disabled.no_cache = true;
    engine.last_boundaries.clear();
    sched.submit(std::move(disabled));
    sched.run_to_completion();
    require(engine.last_boundaries == std::vector<int64_t>{512} && sched.meters().prefix_tokens_saved == 0,
            "opting out retains the same cuts without attaching");
  }
}

DGPP_TEST(prefixCache_promptEndpointIsDistinctFromRollingAndLookaheadState) {
  using dgpp::sched::PrefixCache;
  PrefixCache cache({4, 4, 8});
  auto ids = counted_prompt(17);
  const auto hash = PrefixCache::hash_prefix(ids.data(), 8);
  const int endpoint = cache.insert(ids.data(), 8, cache.take_free_slot(), 1, {}, PrefixCache::kPromptEnd);
  require(endpoint >= 0 && cache.lookup(ids, {8}, {hash}) < 0, "endpoint cannot supply a lookahead cut");
  require(cache.whole(ids).entry < 0, "an endpoint cannot supply a continuation off the cut grid");
  const int rolling = cache.insert(ids.data(), 8, cache.take_free_slot(), 2);
  require(rolling >= 0 && cache.lookup(ids, {8}, {hash}) == rolling, "rolling entry coexists with endpoint");
  require(cache.whole(ids).entry == rolling, "an earlier endpoint cannot shadow an eligible rolling entry");
  require(cache.find_exact(ids.data(), 8, hash, {}, PrefixCache::kPromptEnd) == endpoint, "exact endpoint hit");
  ++ids[7];
  require(cache.find_exact(ids.data(), 8, hash, {}, PrefixCache::kPromptEnd) < 0, "hash collision checks tokens");
}

DGPP_TEST(prefixCache_lookaheadAndRollingEntriesDedupeSafely) {
  using dgpp::sched::PrefixCache;
  PrefixCache cache({4, 4, 8});
  auto ids = counted_prompt(17);
  const auto h = PrefixCache::hash_prefix(ids.data(), 8);
  require(cache.insert(ids.data(), 8, cache.take_free_slot(), 1, {}, ids[8]) >= 0, "prefill entry");
  require(cache.lookup(ids, {8}, {h}) >= 0, "unchanged lookahead hits");
  ids[8] += 1;
  require(cache.lookup(ids, {8}, {h}) < 0, "changed lookahead misses");
  const int rolling = cache.insert(ids.data(), 8, cache.take_free_slot(), 2);
  require(rolling >= 0,
          "unconstrained rolling entry is not discarded for constrained prefill state");
  require(cache.lookup(ids, {8}, {h}) == rolling,
          "rolling state can catch up to a different next token");
  const int duplicate_slot = cache.take_free_slot();
  require(cache.insert(ids.data(), 8, duplicate_slot, 3, {}, ids[8]) < 0,
          "unconstrained state safely supersedes a new constrained duplicate");
  cache.give_back_slot(duplicate_slot);
}

DGPP_TEST(scheduler_prefixCache_documentContinuationCancelAndFailureReleaseBothSlots) {
  class FailingEngine : public ChunkFakeEngine {
   public:
    FailingEngine() : ChunkFakeEngine(1000) {}
    bool fail = false;
    PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
      if (fail) {
        fail = false;
        throw std::runtime_error("injected continuation failure");
      }
      return ChunkFakeEngine::advance_prefill(req, budget);
    }
  };
  for (bool fail : {false, true}) {
    FailingEngine engine;
    engine.set_prefix_arena(2, 2, 8);
    engine.arm(0, {10}, 1);
    engine.arm(0, {20}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_cached_request("unfinished", counted_prompt(39), {38}, 1));
    sched.tick();
    require(sched.meters().prefix_entries == 0, "unfinished prefill cannot publish snapshots");
    if (fail) {
      engine.fail = true;
      bool threw = false;
      try {
        sched.tick();
      } catch (const std::runtime_error&) {
        threw = true;
      }
      require(threw, "engine failures propagate to the serving loop");
    }
    require(sched.cancel("unfinished"), "cancel pending/failed prefill");
    sched.run_to_completion();
    require(engine.pinned_blocks() == 0 && sched.meters().pool_blocks_in_use == 0,
            "failed/cancelled prefill releases both snapshots and its live reservation");
    sched.submit(make_cached_request("reuse", counted_prompt(39), {38}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_snapshots == 2, "both arena slots are available after cleanup");
  }
}

DGPP_TEST(scheduler_prefixCache_syncFailureAfterBodySnapshotReleasesItsBlocks) {
  class FailingEngine : public FakeEngine {
   public:
    FailingEngine() : FakeEngine(1, 1000, 4) {}
    bool fail = true;
    int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                           PrefixPrefill* plan) override {
      if (!fail) return FakeEngine::prefill_cached(req, prompt, plan);
      fail = false;
      auto partial = *plan;
      partial.snap_slot = -1;
      FakeEngine::prefill_cached(req, prompt, &partial);
      live_.erase(req);  // the real adapter unwinds an unreserved failed prefill
      throw std::runtime_error("injected failure after earlier snapshot");
    }
  } engine;
  engine.set_prefix_arena(2, 4, 8);
  engine.arm(0, {10}, 1);
  engine.arm(0, {20}, 1);
  Scheduler sched(&engine, {});
  sched.submit(make_cached_request("failed", counted_prompt(39), {36}, 1));
  bool threw = false;
  try {
    sched.tick();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "prefill failure propagates");
  require(sched.cancel("failed"), "discard the failed admission");
  sched.run_to_completion();
  require(engine.pinned_blocks() == 0 && sched.meters().pool_blocks_in_use == 0,
          "early snapshot is released even when final snapshot never ran");
  sched.submit(make_cached_request("reuse", counted_prompt(39), {36}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_snapshots == 2, "both slots returned after sync failure");
}

DGPP_TEST(prefixCache_nearestNamesWhereAMissedPromptDiverges) {
  // The miss diagnostic: among the live entries, the one
  // sharing the longest prefix with a prompt, and that length.
  using dgpp::sched::PrefixCache;
  PrefixCache::Config cfg;
  cfg.slots = 4;
  cfg.align = 4;
  PrefixCache cache(cfg);
  require(cache.nearest(counted_prompt(8)).entry < 0, "an empty cache names nothing");
  const std::vector<int64_t> a = counted_prompt(40);
  const int e0 = cache.insert(a.data(), 12, cache.take_free_slot(), 1);
  const int e1 = cache.insert(a.data(), 36, cache.take_free_slot(), 2);
  require(e0 >= 0 && e1 >= 0, "two entries over the same sequence");
  std::vector<int64_t> edited = a;
  for (size_t i = 20; i < edited.size(); ++i) edited[i] += 1000;
  PrefixCache::Nearest n = cache.nearest(edited);
  require(n.entry == e1 && n.common == 20, "the deeper entry shares 20 tokens: the edit is at 20");
  std::vector<int64_t> first = a;
  first[0] += 1000;
  n = cache.nearest(first);
  require(n.common == 0 && n.entry == e1, "nothing shared: the deeper entry named, common 0");
  std::vector<int64_t> longer = a;
  longer.push_back(900);
  n = cache.nearest(longer);
  require(n.entry == e1 && n.common == 36, "a prompt extending the entry shares all of it");
  std::vector<int64_t> shorter(a.begin(), a.begin() + 10);
  n = cache.nearest(shorter);
  require(n.common == 10 && n.entry == e1, "a shorter prompt shares its own length; the deeper among equals");
  // The ghosts: an evicted entry is still named at the prompt's cut.
  const std::vector<int64_t> cuts = {12, 36};
  const std::vector<uint64_t> hashes = {PrefixCache::hash_prefix(a.data(), 12),
                                        PrefixCache::hash_prefix(a.data(), 36)};
  require(cache.ghost_at(cuts, hashes).position == 0, "nothing evicted yet");
  require(cache.evict_lru() >= 0, "the LRU entry (e0, used at 1) goes");
  PrefixCache::Ghost g = cache.ghost_at(cuts, hashes);
  require(g.position == 12 && g.eviction == 1 && g.last_use == 1, "the ghost at cut 12");
  require(cache.evict_lru() >= 0, "then e1");
  g = cache.ghost_at(cuts, hashes);
  require(g.position == 36 && g.eviction == 2, "the deepest cut's ghost is named first");
  require(cache.ghost_at({12}, {PrefixCache::hash_prefix(edited.data(), 12)}).position == 12 &&
              cache.ghost_at({20}, {PrefixCache::hash_prefix(edited.data(), 20)}).position == 0,
          "a ghost answers by prefix hash and position, not by the prompt's tail");
}

DGPP_TEST(scheduler_prefixCache_twoInterleavedConversationsKeepHittingUnderATightArena) {
  // Two multi-turn conversations advancing in lockstep on a two-slot engine
  // with a six-slot arena (2026-09-07: the agent session's pattern —
  // several streams, each turn extending its predecessor's prompt). A
  // echoes its answers verbatim into the next prompt (a client returning
  // the reasoning: the turn attaches at the CLOSE entry and prefills only
  // the new message); B rewrites the answer's tokens (a client stripping
  // the reasoning: the turn attaches at the previous prompt's deepest cut,
  // its assistant header, and re-prefills the rewritten answer too). Every
  // turn after the first must hit even as the arena turns over: four
  // entries per round against six slots, two of them the live rolling
  // snapshots.
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/400, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/6, /*align=*/4);
  Scheduler sched(&engine, {kEos});
  constexpr int kHeader = 7;  // the assistant header: a boundary at the prompt's end
  struct Conv {
    std::string name;
    bool echo;
    std::vector<int64_t> prompt;
    std::vector<int64_t> boundaries;
    int64_t base;
  };
  const auto opening = [&](Conv* c, int64_t base) {
    c->base = base;
    c->prompt = counted_prompt(21, base);     // system + user
    c->boundaries = {5, 13};
    c->prompt.push_back(kHeader);             // <|assistant|>
    c->boundaries.push_back(static_cast<int64_t>(c->prompt.size()) - 1);
  };
  Conv A{"A", true, {}, {}, 0}, B{"B", false, {}, {}, 0};
  opening(&A, 100);
  opening(&B, 5000);
  const auto align = [](int64_t x) { return (x / 4) * 4; };
  std::vector<int64_t> expect_attach;  // per turn, the positions both must attach at
  int64_t gen_serial = 1000;
  for (int turn = 0; turn < 4; ++turn) {
    // The scripts: five answer tokens then EOS, distinct per turn.
    std::vector<int> script;
    for (int i = 0; i < 5; ++i) script.push_back(static_cast<int>(gen_serial) + i);
    gen_serial += 10;
    script.push_back(static_cast<int>(kEos));
    engine.arm(0, script, 8);
    engine.arm(1, script, 8);
    const std::string ia = A.name + std::to_string(turn), ib = B.name + std::to_string(turn);
    sched.submit(make_cached_request(ia, A.prompt, A.boundaries, 8));
    sched.submit(make_cached_request(ib, B.prompt, B.boundaries, 8));
    sched.run_to_completion();
    // The next prompts: the answer (echoed, or rewritten for B), the EOS
    // as the next message's marker, four new tokens, the header.
    for (Conv* c : {&A, &B}) {
      const int64_t prev_len = static_cast<int64_t>(c->prompt.size());
      const int64_t eos_at = prev_len + 5;
      // The expectation for the turn to come: A at the close entry
      // (aligned image of the EOS position), B at the previous prompt's
      // header cut.
      expect_attach.push_back(c->echo ? align(eos_at) : align(prev_len - 1));
      for (int i = 0; i < 5; ++i)
        c->prompt.push_back(c->echo ? script[static_cast<size_t>(i)]
                                    : script[static_cast<size_t>(i)] + 777);
      c->prompt.push_back(kEos);
      c->boundaries.push_back(eos_at);
      for (int i = 0; i < 4; ++i) c->prompt.push_back(c->base + 300 + turn * 4 + i);
      c->prompt.push_back(kHeader);
      c->boundaries.push_back(static_cast<int64_t>(c->prompt.size()) - 1);
    }
  }
  // Every turn after the first attached, at the expected position.
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_misses == 2 && m.prefix_hits == 6,
          "two cold openings, six hits: misses " + std::to_string(m.prefix_misses) +
              " hits " + std::to_string(m.prefix_hits));
  std::vector<int64_t> attached;
  {
    std::istringstream ops(engine.op_stream());
    std::string op;
    while (ops >> op)
      if (op.rfind("X:", 0) == 0) {
        const size_t colon = op.find(':', 2);
        attached.push_back(std::stoll(op.substr(colon + 1, op.find('@') - colon - 1)));
      }
  }
  std::vector<int64_t> want(expect_attach.begin(), expect_attach.end() - 2);  // the last round's expectation is for a turn never sent
  std::sort(attached.begin(), attached.end());
  std::sort(want.begin(), want.end());
  std::string got_s, want_s;
  for (const int64_t x : attached) got_s += std::to_string(x) + " ";
  for (const int64_t x : want) want_s += std::to_string(x) + " ";
  require(attached == want, "attach positions: got " + got_s + "; expected " + want_s);
  require(m.prefix_evictions > 0, "the arena turned over: " + std::to_string(m.prefix_evictions));
}

DGPP_TEST(scheduler_prefixCache_cancelledHistoryReusesOnlyMatchingCommittedPrefixes) {
  const char* scenarios[] = {"full history",  "one undelivered token", "truncated before cut",
                             "edited answer", "edited prompt",         "changed boundary"};
  // A normal completion is the control: cancellation after the same nine
  // tokens should preserve the same eligible prefix, not force a rewind.
  for (bool cancel : {false, true}) {
    for (int scenario = 0; scenario < 6; ++scenario) {
      FakeEngine engine(1, 100, 4);
      engine.set_prefix_arena(8, 4);
      std::vector<int32_t> script;
      for (int i = 0; i < 40; ++i) script.push_back(31 + i);
      engine.arm(0, script, 40);
      engine.arm(0, {90}, 1);
      Scheduler sched(&engine, {kEos});
      const auto prompt = counted_prompt(21);
      sched.submit(make_cached_request("first", prompt, {5, 13}, cancel ? 40 : 9));
      if (cancel) {
        for (int i = 0; i < 50 && sched.meters().tokens_generated < 9; ++i) sched.tick();
        require(sched.meters().tokens_generated == 9, "generated exactly nine tokens");
        require(sched.cancel("first"), "cancel the live request");
      }
      sched.run_to_completion();
      require(sched.results()[0].generated.size() == 9, "matching response lengths");
      require(sched.results()[0].reason == (cancel ? Scheduler::Result::Reason::kCancelled
                                                   : Scheduler::Result::Reason::kSteps),
              "the control completes and the interrupted request cancels");
      auto delivered = sched.results()[0].generated;
      if (scenario == 1) delivered.resize(8);
      if (scenario == 2) delivered.resize(5);
      auto next = prompt;
      next.insert(next.end(), delivered.begin(), delivered.end());
      const int64_t boundary = static_cast<int64_t>(next.size());
      next.insert(next.end(), {9000, 9001, 9002});
      if (scenario == 3) next[21] = 7000;
      if (scenario == 4) next[0] = 7000;
      const auto before = sched.meters();
      sched.submit(make_cached_request("next", next, {5, 13, scenario == 5 ? 24 : boundary}, 1));
      sched.run_to_completion();
      const auto saved = sched.meters().prefix_tokens_saved - before.prefix_tokens_saved;
      const int expected = scenario == 4 ? 0 : scenario < 2 ? 28 : 12;
      require(saved == expected, std::string(cancel ? "cancel: " : "complete: ") +
                                     scenarios[scenario] + " saved=" + std::to_string(saved));
    }
  }
}

DGPP_TEST(scheduler_prefixCache_cancelledSpeculativeBatchRetainsOnlyEligibleCuts) {
  // A scripted cancel can cut a two-token batch short. Only a snapshot at
  // a committed position that is also a cut in the new history may attach.
  const int expected[] = {12, 12, 24, 24, 24, 12, 28};
  for (int stop = 2; stop <= 8; ++stop) {
    FakeEngine engine(1, 100, 4);
    engine.set_prefix_arena(8, 4);
    engine.set_step_tokens_max(2);
    engine.arm_batches(0, 31, {{32, 33}, {34, 35}, {36, 37}, {38, 39}}, 20);
    engine.arm(0, {90}, 1);
    Scheduler sched(&engine, {kEos});
    const auto prompt = counted_prompt(21);
    auto request = make_cached_request("first", prompt, {5, 13}, 20);
    request.cancel_after = stop;
    sched.submit(request);
    sched.run_to_completion();
    const auto generated = sched.results()[0].generated;
    require(generated.size() == static_cast<size_t>(stop),
            "scripted cancellation truncates the batch");
    auto next = prompt;
    next.insert(next.end(), generated.begin(), generated.end());
    const int64_t boundary = static_cast<int64_t>(next.size());
    next.push_back(9000);
    const auto before = sched.meters();
    sched.submit(make_cached_request("next", next, {5, 13, boundary}, 1));
    sched.run_to_completion();
    const auto saved = sched.meters().prefix_tokens_saved - before.prefix_tokens_saved;
    require(saved <= 21 + stop - 1, "never attach beyond the committed response prefix");
    require(saved == expected[stop - 2], "eligible cut after cancellation at token " +
                                             std::to_string(stop) +
                                             ": saved=" + std::to_string(saved));
  }
}

DGPP_TEST(scheduler_prefixCache_cancelledHistoryReclaimsSharedBlocksUnderPressure) {
  // Physical block identities matter: the prompt and rolling snapshots
  // share their first block. Evicting only the prompt entry cannot free it.
  for (int arena_slots : {1, 2, 3}) {
    SharedPrefixEngine engine(1, 8, arena_slots);
    Scheduler sched(&engine, {kEos});
    for (int round = 0; round < 12; ++round) {
      const auto prompt = counted_prompt(9, 1000 + round * 100);
      engine.arm(0, long_script(12), 12);
      const auto before = sched.meters();
      sched.submit(make_cached_request("cancel-" + std::to_string(round), prompt, {4}, 12));
      for (int tick = 0; tick < 20 && sched.meters().tokens_generated < before.tokens_generated + 5;
           ++tick) {
        sched.tick();
        require(engine.pool_blocks_in_use() <= 8, "cancellation fixture stays within the pool");
      }
      require(sched.meters().tokens_generated == before.tokens_generated + 5,
              "cancel after a committed rolling snapshot exists");
      require(sched.cancel("cancel-" + std::to_string(round)), "cancel the active request");
      sched.run_to_completion();
      require(!sched.has_pending() && sched.meters().requests_shed_pool == 0,
              "old cancelled histories do not shed later requests");
      require(engine.pool_blocks_in_use() == 3,
              "only three physical snapshot blocks remain after cancellation");
      require(sched.meters().prefix_entries <= arena_slots, "arena slots do not leak");
      require(sched.meters().prefix_misses == before.prefix_misses + 1,
              "each distinct history starts with a cache miss");

      auto next = prompt;
      const auto& generated = sched.find("cancel-" + std::to_string(round))->generated;
      next.insert(next.end(), generated.begin(), generated.end());
      next.push_back(9000);
      engine.arm(0, {90}, 1);
      const auto saved = sched.meters().prefix_tokens_saved;
      sched.submit(make_cached_request("reuse-" + std::to_string(round), next, {4, 14}, 1));
      sched.run_to_completion();
      require(sched.meters().prefix_tokens_saved == saved + 12,
              "the newest cancelled history remains reusable under pressure");
      require(engine.pool_blocks_in_use() == 3, "reuse releases its private suffix blocks");
    }
    require(sched.meters().prefix_evictions > 0, "the test exercised eviction");
    if (arena_slots > 1) {
      require(std::any_of(engine.releases.begin(), engine.releases.end(),
                          [](const auto& release) { return release.second == 0; }),
              "eviction includes a shared reference that frees no physical blocks");
    }
    // An uncached request reserves the entire pool. All cancelled-history
    // references must be evictable, including multiple refs to one block.
    engine.arm(0, {kEos}, 23);
    auto flush = make_request("full-pool", 9, 23);
    flush.no_cache = true;
    sched.submit(flush);
    sched.run_to_completion();
    require(sched.find("full-pool")->reason == Scheduler::Result::Reason::kEos,
            "cache retention does not prevent full-pool admission");
    require(engine.pool_blocks_in_use() == 0 && sched.meters().prefix_entries == 0,
            "all retained blocks and arena entries are reclaimed");
  }
}

DGPP_TEST(scheduler_prefixCache_cancelledHistoryHonorsOptOutAndEntryFloor) {
  for (bool opt_out : {false, true}) {
    SharedPrefixEngine engine(1, 8, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_min_tokens = opt_out ? 0 : 32;
    Scheduler sched(&engine, {kEos}, 0, policy);
    for (int round = 0; round < 12; ++round) {
      engine.arm(0, long_script(12), 12);
      auto request =
          make_cached_request("cancel-" + std::to_string(round), counted_prompt(9), {4}, 12);
      request.no_cache = opt_out;
      request.cancel_after = 5;
      sched.submit(request);
      sched.run_to_completion();
      require(sched.find(request.id)->reason == Scheduler::Result::Reason::kCancelled,
              "request is cancelled rather than shed");
      require(engine.pool_blocks_in_use() == 0 && sched.meters().prefix_entries == 0 &&
                  sched.meters().prefix_close_entries == 0,
              "opted-out or below-floor cancellations retain no blocks or entries");
    }
  }
}

DGPP_TEST(scheduler_prefixCache_cancelledHistoryRandomizedReplay) {
  // Fixed seeds exercise batch cuts, short client delivery, edited histories,
  // lookahead identity and small arenas. Replay must make identical decisions;
  // no hit may extend past either the matching ids or the committed prefix.
  const auto run = [](uint32_t seed) {
    std::mt19937 rng(seed);
    const int alignments[] = {1, 4, 8};
    const int align = alignments[rng() % 3];
    FakeEngine engine(1, 128, 4);
    engine.set_prefix_arena(1 + rng() % 4, align, 16);
    engine.prefill_lookahead_ = rng() % 2;
    engine.set_step_tokens_max(8);
    std::vector<std::vector<int32_t>> batches;
    int token = 1001;
    while (token < 1080) {
      std::vector<int32_t> batch;
      const int count = 1 + rng() % 8;
      for (int i = 0; i < count; ++i) batch.push_back(token++);
      batches.push_back(std::move(batch));
    }
    engine.arm_batches(0, 1000, batches, 64);
    engine.arm(0, {90}, 1);
    Scheduler sched(&engine, {kEos});
    const auto prompt = counted_prompt(17 + rng() % 65);
    const int stop = 1 + rng() % 40;
    const bool external = rng() % 2;
    auto first = make_cached_request("cancel", prompt, {8, 16}, 64);
    if (!external) first.cancel_after = stop;
    sched.submit(first);
    if (external) {
      for (int tick = 0; tick < 100 && sched.meters().tokens_generated < stop; ++tick) sched.tick();
      require(sched.cancel("cancel"), "external cancellation remains live");
    }
    sched.run_to_completion();
    const auto& result = *sched.find("cancel");
    require(result.reason == Scheduler::Result::Reason::kCancelled, "random cancellation retires");
    auto history = prompt;
    history.insert(history.end(), result.generated.begin(), result.generated.end());
    auto next = history;
    next.resize(prompt.size() + rng() % (result.generated.size() + 1));
    const int64_t boundary = static_cast<int64_t>(next.size());
    if (rng() % 2) next[rng() % next.size()] += 5000;
    next.insert(next.end(), {9000, 9001, 9002});
    int64_t common = 0;
    while (common < static_cast<int64_t>(std::min(history.size(), next.size())) &&
           history[common] == next[common]) ++common;
    const auto before = sched.meters().prefix_tokens_saved;
    sched.submit(make_cached_request("next", next, {8, 16, boundary}, 1));
    sched.run_to_completion();
    const auto saved = sched.meters().prefix_tokens_saved - before;
    require(saved <= common && saved <= static_cast<int64_t>(history.size()) - 1,
            "a cancelled cache hit stays inside matching committed history, seed " + std::to_string(seed));
    require(saved % align == 0, "the reused cut is aligned");
    // An uncached request consumes the entire pool, forcing every retained
    // entry to relinquish its arena slot and blocks after the replay.
    engine.arm(0, {kEos}, 128 * 4 - 4);
    auto flush = make_request("flush", 4, 128 * 4 - 4);
    flush.no_cache = true;
    sched.submit(flush);
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == 0 && sched.meters().prefix_entries == 0,
            "random replay leaves every retained block reclaimable");
    return std::make_pair(engine.op_stream(), sched.prefix_digest());
  };
  for (uint32_t seed = 0; seed < 512; ++seed)
    require(run(seed) == run(seed), "random cancellation replay agrees across ranks");
}

DGPP_TEST(scheduler_prefixCache_cancelledSingletonAlignmentStillRequiresAMatchingCut) {
  for (const int boundary : {28, 30}) {
    FakeEngine engine(1, 128, 4);
    engine.set_prefix_arena(4, 1);
    engine.arm(0, long_script(40), 40);
    engine.arm(0, {90}, 1);
    Scheduler sched(&engine, {kEos});
    const auto prompt = counted_prompt(21);
    sched.submit(make_cached_request("cancel", prompt, {5, 13}, 40));
    for (int tick = 0; tick < 20 && sched.meters().tokens_generated < 9; ++tick) sched.tick();
    require(sched.cancel("cancel"), "cancel after nine generated tokens");
    sched.run_to_completion();
    require(sched.meters().prefix_close_entries == 1, "the prior rolling snapshot is retained");
    auto next = prompt;
    const auto& generated = sched.find("cancel")->generated;
    next.insert(next.end(), generated.begin(), generated.end());
    next.push_back(9000);
    sched.submit(make_cached_request("next", next, {5, 13, boundary}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == (boundary == 28 ? 28 : 13),
            "a boundary after the pending token does not match the older rolling position");
  }
}

DGPP_TEST(scheduler_prefixCache_rollingSnapshotBecomesTheCloseEntryTheNextTurnAttachesTo) {
  // GIVEN a 21-token prompt whose answer runs six tokens and ends in EOS:
  // committed positions 21 (after the prefill pick), 22, 23, 24 <- aligned,
  // 25, 26 (the EOS pending) — one rolling snapshot at 24; at retire the
  // entry sits at floor((27 - 1) / 4) * 4 = 24, the aligned image of the
  // EOS token's position 26.
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
  engine.arm(0, {31, 32, 33, 34, 35, kEos}, 8);
  Scheduler sched(&engine, {kEos});
  const std::vector<int64_t> prompt = counted_prompt(21);
  sched.submit(make_cached_request("a", prompt, {5, 13}, 8));
  sched.run_to_completion();
  const std::string expected_a =
      "P:0:21 N:0:12@0 S:0:31 S:0:32 S:0:33 RS:0:24@1 S:0:34 S:0:35 C:0";
  require(engine.op_stream() == expected_a,
          "turn one:\n  got:      " + engine.op_stream() + "\n  expected: " + expected_a);
  Scheduler::Meters m = sched.meters();
  require(m.prefix_rolling == 1 && m.prefix_close_entries == 1 && m.prefix_entries == 2,
          "one rolling snapshot became the close entry; two entries live");

  // WHEN the next turn arrives: the conversation so far (the prompt, the
  // five answer tokens, the EOS as the next message's marker) and a new
  // message, with boundaries at the markers (5, 13, 26 -> cuts 4, 12, 24):
  std::vector<int64_t> next = prompt;
  next.insert(next.end(), {31, 32, 33, 34, 35, kEos});
  next.insert(next.end(), {200, 201, 202, 203});
  engine.arm(0, {41, 42}, 2);
  sched.submit(make_cached_request("b", next, {5, 13, 26}, 2));
  sched.run_to_completion();

  // THEN it attaches at 24 (the close entry, the deepest cut) and prefills
  // the seven remaining tokens; no new entry at a cut (24 is the deepest),
  // and its own close entry at 32 — the retire-time snapshot, its committed
  // position 31 + 2 - 1 being aligned.
  const std::string expected_b = expected_a + " X:0:24@1 P:0:31 S:0:41 RS:0:32@2 C:0";
  require(engine.op_stream() == expected_b,
          "turn two:\n  got:      " + engine.op_stream() + "\n  expected: " + expected_b);
  m = sched.meters();
  require(m.prefix_hits == 1 && m.prefix_tokens_saved == 24, "the second turn hit at 24");
}

DGPP_TEST(scheduler_prefixCache_anAnswerThatEndsInsideAStepKeepsItsEntryAtItsLastToken) {
  // GIVEN an engine whose steps return up to four tokens and which saves a
  // slot's state up to `behind` rows behind its position (align 1, entries
  // opened at their own position only): a 21-token prompt, the first token
  // from the prefill, a two-token step, then a step of four whose second
  // token is the EOS (the draft had the turn's end and what follows it).
  // The scheduler's committed count at the retire is 21 + 5 - 1 = 25, the
  // engine's position 27.
  struct Outcome {
    std::string ops;
    Scheduler::Meters m;
  };
  const auto run = [](bool key, int behind, bool fail) {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/4, /*align=*/1);
    engine.set_step_tokens_max(4);
    engine.set_snapshot_behind_rows(behind);
    if (fail) engine.fail_next_behind();
    engine.arm_batches(0, 31, {{32, 33}, {34, kEos, 77, 78}}, 16);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_tail_snapshots = key;
    Scheduler sched(&engine, {kEos}, 0, policy);
    const std::vector<int64_t> prompt = counted_prompt(21);
    sched.submit(make_cached_request("a", prompt, {5, 13}, 16));
    sched.run_to_completion();
    require(sched.find("a")->generated == std::vector<int64_t>({31, 32, 33, 34, kEos}),
            "the answer is its tokens through the EOS; the step's later tokens are dropped");
    // The next turn: the conversation so far, the EOS as the next message's
    // marker (a boundary at its position, 25), and a new message.
    std::vector<int64_t> next = prompt;
    next.insert(next.end(), {31, 32, 33, 34, kEos, 200, 201, 202, 203});
    engine.arm(0, {41, kEos}, 2);
    sched.submit(make_cached_request("b", next, {5, 13, 25}, 2));
    sched.run_to_completion();
    return Outcome{engine.op_stream(), sched.meters()};
  };
  const std::string turn_one = "P:0:21 N:0:13@0 RS:0:21@1 S:0:31 RS:0:23@1 S:0:33";

  // WHEN the key is on and the engine reaches two rows back THEN the retire
  // takes the state at 25 behind the step, the entry stands at the answer's
  // last token, and the next turn opens there.
  {
    const Outcome o = run(true, 3, false);
    const std::string expected = turn_one + " TS:0:25@1 C:0 X:0:25@1 P:0:30 RS:0:30@2 S:0:41 RS:0:31@2 C:0";
    require(o.ops == expected, "tail snapshot:\n  got:      " + o.ops + "\n  expected: " + expected);
    require(o.m.prefix_tails == 1 && o.m.prefix_close_entries == 2 && o.m.prefix_hits == 1 &&
                o.m.prefix_tokens_saved == 25 && o.m.prefix_skipped_no_block == 0,
            "one snapshot behind the step; the next turn saved the prompt and the answer");
  }
  // WHEN the key is off, or the engine takes no snapshot behind its
  // position, or reaches fewer rows back than the step ran past the EOS
  // THEN the entry stays where the last rolling snapshot stood (23), which
  // is no cut of the next turn: it opens at the prompt's own cut, 13.
  for (const auto& [key, behind] : std::vector<std::pair<bool, int>>{{false, 3}, {true, 0}, {true, 1}}) {
    const Outcome o = run(key, behind, false);
    const std::string expected = turn_one + " C:0 X:0:13@0 P:0:30 N:0:25@2 RS:0:30@3 S:0:41 RS:0:31@3 C:0";
    require(o.ops == expected, "no tail snapshot (key " + std::to_string(key) + ", rows " + std::to_string(behind) +
                                   "):\n  got:      " + o.ops + "\n  expected: " + expected);
    require(o.m.prefix_tails == 0 && o.m.prefix_tokens_saved == 13, "the next turn saved the prompt's cut only");
  }
  // WHEN the pool has no block for the copy THEN the slot is empty, the
  // answer leaves no entry, and the count says why.
  {
    const Outcome o = run(true, 3, true);
    require(o.ops.rfind(turn_one + " C:0 X:0:13@0 P:0:30 N:0:25@", 0) == 0 && o.ops.find("TS:") == std::string::npos,
            "failed tail snapshot: " + o.ops);
    require(o.m.prefix_tails == 0 && o.m.prefix_skipped_no_block == 1 && o.m.prefix_close_entries == 1 &&
                o.m.prefix_tokens_saved == 13,
            "a tail snapshot without a block leaves no entry");
  }
}

DGPP_TEST(scheduler_prefixCache_anAnswerCutByItsCapInsideAStepKeepsItsEntryToo) {
  // GIVEN the same engine and an answer whose cap (four tokens) falls on the
  // first token of a three-token step: committed 21 + 4 - 1 = 24, the engine
  // two rows past it. THEN the retire takes the state at 24.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/1);
  engine.set_step_tokens_max(4);
  engine.set_snapshot_behind_rows(3);
  engine.arm_batches(0, 31, {{32, 33}, {34, 35, 36}}, 4);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefix_tail_snapshots = true;
  Scheduler sched(&engine, {kEos}, 0, policy);
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 4));
  sched.run_to_completion();
  const std::string expected = "P:0:21 N:0:13@0 RS:0:21@1 S:0:31 RS:0:23@1 S:0:33 TS:0:24@1 C:0";
  require(engine.op_stream() == expected,
          "capped inside a step:\n  got:      " + engine.op_stream() + "\n  expected: " + expected);
  require(sched.meters().prefix_tails == 1 && sched.meters().prefix_close_entries == 1 &&
              engine.prefix_position(1) == 24,
          "the entry stands at the capped answer's committed count");
}

DGPP_TEST(scheduler_prefixCache_aCancelledAnswerTakesNoSnapshotBehindItsStep) {
  // GIVEN an answer cancelled after a multi-token step THEN no snapshot is
  // taken behind the step: the rolling entry stands as it did before the key.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/1);
  engine.set_step_tokens_max(4);
  engine.set_snapshot_behind_rows(3);
  engine.arm_batches(0, 31, {{32, 33}, {34, 35, 36}, {37, 38}}, 16);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefix_tail_snapshots = true;
  Scheduler sched(&engine, {kEos}, 0, policy);
  auto request = make_cached_request("a", counted_prompt(21), {5, 13}, 16);
  request.cancel_after = 5;
  sched.submit(request);
  sched.run_to_completion();
  require(engine.op_stream().find("TS:") == std::string::npos && sched.meters().prefix_tails == 0,
          "a cancel takes no snapshot behind the step: " + engine.op_stream());
}

DGPP_TEST(scheduler_prefixCache_retireAtAnAlignedPositionSnapshotsTheLiveState) {
  // GIVEN a 21-token prompt whose answer ends at the cap after four tokens:
  // committed positions 21, 22, 23 — never aligned before the cap — and 24
  // at retire, aligned. THEN the retire takes the snapshot from the live
  // slot (before the close) and it becomes the close entry at 24, where
  // the next turn (a marker at the fourth answer token's position, 24)
  // cuts and attaches.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
  engine.arm(0, {31, 32, 33, 34}, 4);
  engine.arm(0, {41}, 1);
  Scheduler sched(&engine, {kEos});
  const std::vector<int64_t> prompt = counted_prompt(21);
  sched.submit(make_cached_request("a", prompt, {5, 13}, 4));
  sched.run_to_completion();
  const std::string expected_a = "P:0:21 N:0:12@0 S:0:31 S:0:32 S:0:33 RS:0:24@1 C:0";
  require(engine.op_stream() == expected_a,
          "retire-time snapshot:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected_a);
  require(sched.meters().prefix_close_entries == 1, "the close entry at 24");
  std::vector<int64_t> next = prompt;
  next.insert(next.end(), {31, 32, 33, kEos, 200, 201});
  sched.submit(make_cached_request("b", next, {5, 13, 24}, 1));
  sched.run_to_completion();
  const std::string expected_b = expected_a + " X:0:24@1 P:0:27 C:0";
  require(engine.op_stream() == expected_b,
          "the next turn attaches at 24:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected_b);
}

DGPP_TEST(scheduler_prefixCache_aStepCutShortByTheCapTakesNoRetireSnapshot) {
  // A two-token step whose first token completes the answer (the cap at
  // four tokens: 31, [32,33], [34,35] — 35 dropped) leaves the engine's
  // state one row past the committed position; the retire-time snapshot
  // cannot be taken from the live slot there (the fake, like the real
  // arena, refuses a position that is not its own). With an align of 1
  // (GLM-4.7: every position is snapshot-eligible) the rolling entry at 23
  // stands as the close entry and no snapshot is attempted at 24.
  {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/4, /*align=*/1);
    engine.set_step_tokens_max(2);
    engine.arm_batches(0, 31, {{32, 33}, {34, 35}}, 4);
    Scheduler sched(&engine, {kEos});
    sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 4));
    sched.run_to_completion();
    const std::string ops = engine.op_stream();
    require(ops.find("RS:0:23@") != std::string::npos, "align 1: the rolling snapshot at 23 was taken: " + ops);
    require(ops.find("RS:0:24@") == std::string::npos, "align 1: no retire-time snapshot at 24: " + ops);
    require(ops.size() >= 3 && ops.compare(ops.size() - 3, 3, "C:0") == 0, "align 1: the slot closed: " + ops);
    require(sched.meters().prefix_close_entries == 1, "align 1: the rolling entry at 23 is the close entry");
  }
  // With an align of 4 the cut lands exactly on the aligned 24 (21 + 4 - 1):
  // the old retire path asked for the live snapshot there and the arena
  // refused (the fabric's first GLM-4.7 request, 2026-09-10).
  {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
    engine.set_step_tokens_max(2);
    engine.arm_batches(0, 31, {{32, 33}, {34, 35}}, 4);
    Scheduler sched(&engine, {kEos});
    sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 4));
    sched.run_to_completion();
    const std::string ops = engine.op_stream();
    require(ops.find("RS:0:24@") == std::string::npos, "align 4: no retire-time snapshot at 24: " + ops);
    require(ops.size() >= 3 && ops.compare(ops.size() - 3, 3, "C:0") == 0, "align 4: the slot closed: " + ops);
  }
}

DGPP_TEST(scheduler_prefixCache_twoTokenStepsHopOverAnAlignedPositionAndSnapshotIt) {
  // The MTP graph's two-token steps (M7's measured limit, closed
  // 2026-09-05): a 21-token prompt's committed count runs 21, 23, 25 —
  // never ON 24 — so no rolling snapshot could land there. The scheduler
  // arms the engine at 23 for the hop over 24 (the fake takes the state
  // after the step's first row when the step commits two), and the hop
  // becomes the close entry the next turn (a marker at 24) attaches to.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
  engine.set_step_tokens_max(2);
  engine.arm_batches(0, 31, {{32, 33}, {34, 35}, {36, 37}}, 6);
  engine.arm(0, {41}, 1);
  Scheduler sched(&engine, {kEos});
  const std::vector<int64_t> prompt = counted_prompt(21);
  sched.submit(make_cached_request("a", prompt, {5, 13}, 6));
  sched.run_to_completion();
  // Committed 21 (22 is not aligned: no arm) → [32,33] → 23, armed for 24 →
  // [34,35] commits two: the hop at 24 → 25 (26 not aligned) → [36,37] →
  // the cap at six tokens (37 dropped) → retire with committed 26: the
  // close entry is the hop's, at 24.
  const std::string expected_a = "P:0:21 N:0:12@0 S:0:31 H:0:24@1 S:0:33 S:0:35 C:0";
  require(engine.op_stream() == expected_a,
          "the hop:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected_a);
  require(sched.meters().prefix_hops == 1 && sched.meters().prefix_rolling == 1 &&
              sched.meters().prefix_close_entries == 1,
          "one hop, counted as a rolling snapshot, one close entry");
  std::vector<int64_t> next = prompt;
  next.insert(next.end(), {31, 32, 33, kEos, 200, 201});
  sched.submit(make_cached_request("b", next, {5, 13, 24}, 1));
  sched.run_to_completion();
  const std::string expected_b = expected_a + " X:0:24@1 P:0:27 C:0";
  require(engine.op_stream() == expected_b,
          "the next turn attaches at the hop's entry:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected_b);
  // A one-token engine never arms (the plain stream), and a two-token step
  // that commits one token lands on the position: the regular rolling
  // snapshot takes it at the next tick.
  FakeEngine one(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  one.set_prefix_arena(/*slots=*/4, /*align=*/4);
  one.set_step_tokens_max(2);
  one.arm_batches(0, 31, {{32, 33}, {34}, {35, 36}}, 6);
  Scheduler sched1(&one, {kEos});
  sched1.submit(make_cached_request("a", prompt, {5, 13}, 6));
  sched1.run_to_completion();
  // 21 → [32,33] → 23 (armed for 24) → [34] commits one: 24, no hop → the
  // rolling snapshot at 24 before the next step → [35,36] → the cap.
  const std::string expected_one = "P:0:21 N:0:12@0 S:0:31 S:0:33 RS:0:24@1 S:0:34 C:0";
  require(one.op_stream() == expected_one,
          "a one-token step lands on the position:\n  got:      " + one.op_stream() +
              "\n  expected: " + expected_one);
  require(sched1.meters().prefix_hops == 0 && sched1.meters().prefix_rolling == 1,
          "no hop, one rolling snapshot");
}

DGPP_TEST(scheduler_prefixCache_skippedHopNeverPublishesAnEmptyOrReplacedSlot) {
  class SkippingEngine : public FakeEngine {
   public:
    explicit SkippingEngine(int64_t skip) : FakeEngine(1, 100, 64), skip_(skip) {}
    std::vector<int32_t> step(int req) override {
      const auto it = hop_armed_.find(req);
      if (it != hop_armed_.end() && it->second.second == skip_) {
        // PrefixArena releases the old snapshot before attempting its
        // replacement. Model the full-pool return with the slot empty.
        prefix_release(it->second.first);
        hop_results_[req].status = PrefixHopStatus::kNoBlock;
        hop_armed_.erase(it);
      }
      return FakeEngine::step(req);
    }
   private:
    int64_t skip_;
  };
  for (const int64_t skip : {24, 28}) {
    SkippingEngine engine(skip);
    engine.set_partial_pins(true);
    engine.set_prefix_arena(4, 4);
    engine.set_step_tokens_max(2);
    const int cap = skip == 24 ? 6 : 8;
    engine.arm_batches(0, 31, {{32, 33}, {34, 35}, {36, 37}, {38, 39}}, cap);
    engine.arm(0, {41}, 1);
    Scheduler sched(&engine, {kEos});
    const auto prompt = counted_prompt(21);
    sched.submit(make_cached_request("skip", prompt, {12}, cap));
    sched.run_to_completion();
    const auto meters = sched.meters();
    require(meters.prefix_hops == (skip == 24 ? 0 : 1) &&
                meters.prefix_skipped_no_block == 1 && meters.prefix_close_entries == 0,
            "a skipped first hop or replacement cannot become a close entry");
    require(meters.prefix_entries == 1 && engine.pinned_blocks() == 1,
            "only the prefill entry survives; the rolling slot was returned");
    auto next = prompt;
    next.insert(next.end(), {31, 32, 33, 34, 35, 36, 37, 38, 39});
    sched.submit(make_cached_request("reuse", next, {12, skip}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_hits == 1 && sched.meters().prefix_tokens_saved == 12,
            "the next request attaches to the valid prefill entry, not the skipped hop");
    require(sched.meters().prefix_snapshots == 2,
            "the returned rolling slot is reusable by the next prefill");
  }
}

DGPP_TEST(scheduler_prefixCache_sampledFallbackPreservesOnlyThePreviousSnapshot) {
  class FallbackEngine : public FakeEngine {
   public:
    explicit FallbackEngine(int64_t skip) : FakeEngine(1, 100, 64), skip_(skip) {}
    std::vector<int32_t> step(int req) override {
      const auto it = hop_armed_.find(req);
      if (it != hop_armed_.end() && it->second.second == skip_) {
        // The device accepted one row: no capture, the previous slot is
        // untouched. Sampled host fallback then accepts another token.
        hop_results_[req].status = PrefixHopStatus::kNotTaken;
        hop_armed_.erase(it);
      }
      return FakeEngine::step(req);
    }
   private:
    int64_t skip_;
  };
  for (int64_t skip : {24, 28}) {
    FallbackEngine engine(skip);
    engine.set_partial_pins(true);
    engine.set_prefix_arena(4, 4);
    engine.set_step_tokens_max(2);
    const int cap = skip == 24 ? 6 : 8;
    engine.arm_batches(0, 31, {{32, 33}, {34, 35}, {36, 37}, {38, 39}}, cap);
    engine.arm(0, {41}, 1);
    Scheduler sched(&engine, {kEos});
    auto prompt = counted_prompt(21);
    sched.submit(make_cached_request("fallback", prompt, {12}, cap));
    sched.run_to_completion();
    const auto m = sched.meters();
    require(m.prefix_hops == (skip == 24 ? 0 : 1) && m.prefix_skipped_hop_fallback == 1 &&
                m.prefix_skipped_no_block == 0 && m.prefix_skipped_hop_mismatch == 0,
            "an untaken hop is not a successful hop or a pool failure");
    require(m.prefix_close_entries == (skip == 24 ? 0 : 1),
            "only an existing snapshot becomes a close entry");
    require(engine.take_prefix_hop_result(0).status == SchedulerEngine::PrefixHopStatus::kNone,
            "retired slots cannot return a stale outcome");
    prompt.insert(prompt.end(), {31, 32, 33, 34, 35, 36, 37, 38, 39});
    sched.submit(make_cached_request("reuse", prompt, {12, 24}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == (skip == 24 ? 12 : 24),
            "the next turn attaches to the known valid snapshot");
  }
}

DGPP_TEST(scheduler_prefixCache_inconsistentHopOutcomesReleaseTheRollingSlot) {
  class BrokenEngine : public FakeEngine {
   public:
    explicit BrokenEngine(int mode) : FakeEngine(1, 100, 64), mode_(mode) {}
    std::vector<int32_t> step(int req) override {
      const auto it = hop_armed_.find(req);
      const int slot = it != hop_armed_.end() && it->second.second == 28 ? it->second.first : -1;
      auto tokens = FakeEngine::step(req);
      if (slot >= 0) {
        switch (mode_) {
          case 0: pinned_positions_[slot] = 26; break;  // stored at the wrong position
          case 1: hop_results_[req].status = PrefixHopStatus::kNotTaken; break;  // slot changed anyway
          case 2: hop_results_[req].status = PrefixHopStatus::kNoBlock; break;  // still filled
          case 3: hop_results_[req] = {}; break;  // missing outcome
          case 4: ++hop_results_[req].slot; break;  // another slot's outcome
        }
      }
      return tokens;
    }
   private:
    int mode_;
  };
  for (int mode = 0; mode < 5; ++mode) {
    BrokenEngine engine(mode);
    engine.set_partial_pins(true);
    engine.set_prefix_arena(2, 4);
    engine.set_step_tokens_max(2);
    engine.arm_batches(0, 31, {{32, 33}, {34, 35}, {36, 37}, {38, 39}}, 8);
    engine.arm(0, {41}, 1);
    Scheduler sched(&engine, {kEos});
    auto prompt = counted_prompt(21);
    sched.submit(make_cached_request("bad", prompt, {12}, 8));
    sched.run_to_completion();
    require(sched.meters().prefix_hops == 1 && sched.meters().prefix_skipped_hop_mismatch == 1 &&
                sched.meters().prefix_close_entries == 0 && engine.pinned_blocks() == 1,
            "inconsistent metadata drops only the rolling snapshot without leaking blocks");
    prompt.insert(prompt.end(), {31, 32, 33, 34, 35, 36, 37, 38, 39});
    sched.submit(make_cached_request("reuse", prompt, {12, 24}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == 12 && sched.meters().prefix_snapshots == 2,
            "the surviving entry and the released arena slot remain usable");
  }
}

DGPP_TEST(scheduler_prefixCache_untakenPrefillReturnsSlotsAndCountsBlockSkips) {
  class SkippingEngine : public FakeEngine {
   public:
    SkippingEngine() : FakeEngine(1, 100, 64) {}
    bool skip = true;
    int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                          PrefixPrefill* plan) override {
      if (!skip) return FakeEngine::prefill_cached(req, prompt, plan);
      skip = false;
      auto without_snapshots = *plan;
      without_snapshots.snap_slot = without_snapshots.body_snap_slot =
          without_snapshots.head_snap_slot = without_snapshots.tools_snap_slot = -1;
      return FakeEngine::prefill_cached(req, prompt, &without_snapshots);
    }
  } engine;
  engine.set_prefix_arena(2, 4, 8);
  engine.arm(0, {10}, 1);
  engine.arm(0, {20}, 1);
  Scheduler sched(&engine, {});
  for (const auto* id : {"skip", "reuse"}) {
    sched.submit(make_cached_request(id, counted_prompt(39), {36}, 1));
    sched.run_to_completion();
    if (std::string(id) == "skip")
      require(sched.meters().prefix_entries == 0 && sched.meters().prefix_skipped_no_block == 2 &&
                  engine.pinned_blocks() == 0,
              "both skipped cuts leave no cache entry or block reference");
  }
  require(sched.meters().prefix_snapshots == 2 && sched.meters().prefix_skipped_no_block == 2,
          "both arena slots returned after skips; successes do not count as skips");
}

DGPP_TEST(scheduler_prefixCache_admissionCountsTheSnapshotCopiesAgainstThePool) {
  // The prefix-cache curve sweep of 2026-09-05 (43 slots, eight
  // conversations, a 4,096-token pool) killed the service:
  // session_reserve_blocks found the pool one block short after the prefill.
  // An entry's snapshot takes a private copy of its partial block, and so
  // does a request's rolling snapshot; the admission counted neither. It now
  // counts the cut entry's copy and one block of headroom for the rolling
  // copy (a position aligned to kpool but not to the block), and a rolling
  // snapshot that finds no block evicts an unattached entry or skips.
  // GIVEN a 5-block pool of 8-token blocks at kpool 4, and a 17-token
  // prompt with a boundary at 13 (the cut at 12: a partial block) and six
  // steps (23 tokens: 3 blocks reserved): the admission needs 3 + 1 (the
  // cut's copy) + 1 (headroom) = 5 blocks — exactly the pool.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/5, /*block_tokens=*/8);
  engine.set_partial_pins(true);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
  engine.arm(0, {31, 32, 33, 34, 35, 36}, 6);
  Scheduler sched(&engine, {kEos});
  const std::vector<int64_t> prompt = counted_prompt(17);
  sched.submit(make_cached_request("a", prompt, {5, 13}, 6));
  sched.run_to_completion();
  // Committed 17..22: the rolling snapshot at 20 (a partial block) took the
  // headroom block; nothing overdrew the pool (the fake would have thrown).
  const std::string expected_a =
      "P:0:17 N:0:12@0 S:0:31 S:0:32 S:0:33 RS:0:20@1 S:0:34 S:0:35 C:0";
  require(engine.op_stream() == expected_a,
          "the admission left room for both copies:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected_a);
  require(sched.meters().prefix_close_entries == 1 &&
              sched.meters().prefix_skipped_no_block == 0,
          "the close entry at 20, no snapshot skipped for blocks");
  // AND a different prompt while a's two entries pin two blocks: the
  // admission needs 5 free of 3 — both entries give way (the cut entry
  // first, the older), then the same sequence in the same slots.
  engine.arm(0, {31, 32, 33, 34, 35, 36}, 6);
  sched.submit(make_cached_request("c", counted_prompt(17, 300), {5, 13}, 6));
  sched.run_to_completion();
  const std::string expected_c =
      expected_a + " F:0 F:1 P:0:17 N:0:12@0 S:0:31 S:0:32 S:0:33 RS:0:20@1 S:0:34 S:0:35 C:0";
  require(engine.op_stream() == expected_c,
          "entries give their blocks to an admission that needs them:\n  got:      " +
              engine.op_stream() + "\n  expected: " + expected_c);
  require(sched.meters().prefix_evictions == 2, "two evictions for the blocks");
  // AND a 4-block pool: the one-step request (3 blocks + the cache's 2 = 5)
  // cannot carry the cache; it admits without it.
  FakeEngine tight(/*slots=*/2, /*total_blocks=*/4, /*block_tokens=*/8);
  tight.set_partial_pins(true);
  tight.set_prefix_arena(/*slots=*/4, /*align=*/4);
  tight.arm(0, {41}, 1);
  Scheduler sched2(&tight, {kEos});
  sched2.submit(make_cached_request("d", prompt, {5, 13}, 1));
  sched2.run_to_completion();
  // (Three blocks of reservation plus the cache's two exceed the pool, so
  // the request runs without the cache — never a deadlock, never an
  // overdraw.)
  require(tight.op_stream() == "P:0:17 C:0",
          "a pool too small for the cache's blocks admits the request cache-less: " +
              tight.op_stream());
}

DGPP_TEST(scheduler_prefixCache_theAttachTargetSurvivesTheSnapshotSlotsEviction) {
  // The curve sweep's find (2026-09-05, "PrefixArena: slot 25 is empty"):
  // with the arena full, an admission that attaches to one entry and takes
  // a new entry at a deeper cut acquired the snapshot slot by evicting the
  // LRU unattached entry — its own attach target when that was the oldest —
  // and then prefilled from an empty slot. The attach now happens before
  // the acquisition, so the target is protected and the other entry gives
  // way. GIVEN a two-slot arena filled by a's cut entry (12, the older) and
  // its close entry (24), and b sharing a's prompt but not its answer, so it
  // attaches at 12 and snapshots at 24:
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/2, /*align=*/4);
  engine.arm(0, {31, 32, 33, 34}, 4);
  engine.arm(0, {41}, 1);
  Scheduler sched(&engine, {kEos});
  const std::vector<int64_t> prompt = counted_prompt(21);
  sched.submit(make_cached_request("a", prompt, {5, 13}, 4));
  sched.run_to_completion();
  const std::string expected_a = "P:0:21 N:0:12@0 S:0:31 S:0:32 S:0:33 RS:0:24@1 C:0";
  require(engine.op_stream() == expected_a, "a fills the arena: " + engine.op_stream());
  std::vector<int64_t> other = prompt;
  other.insert(other.end(), {200, 201, 202, 203, 204, 205, 206, 207});
  sched.submit(make_cached_request("b", other, {5, 13, 25}, 1));
  sched.run_to_completion();
  // The close entry (slot 1) is evicted for b's snapshot; the attach at 12
  // (slot 0) stands.
  const std::string expected_b = expected_a + " F:1 X:0:12@0 P:0:29 N:0:24@1 C:0";
  require(engine.op_stream() == expected_b,
          "the attach target survives:\n  got:      " + engine.op_stream() +
              "\n  expected: " + expected_b);
  require(sched.meters().prefix_hits == 1 && sched.meters().prefix_evictions == 1,
          "one hit, one eviction");
}

DGPP_TEST(scheduler_prefixCache_optOutAndNoArenaKeepThePlainOpStream) {
  const auto run = [](bool arena, bool no_cache) {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    if (arena) engine.set_prefix_arena(2, 4);
    engine.arm(0, {1, 2}, 2);
    engine.arm(0, {1, 2}, 2);
    Scheduler sched(&engine, {kEos});
    SchedulerRequest a = make_cached_request("a", counted_prompt(21), {5, 13}, 2);
    SchedulerRequest b = make_cached_request("b", counted_prompt(21), {5, 13}, 2);
    a.no_cache = no_cache;
    b.no_cache = no_cache;
    sched.submit(a);
    sched.submit(b);
    sched.run_to_completion();
    return engine.op_stream();
  };
  const std::string plain = "P:0:21 S:0:1 C:0 P:0:21 S:0:1 C:0";
  require(run(false, false) == plain, "no arena: the plain op stream");
  require(run(true, true) == plain, "opted out: the plain op stream");
  require(run(true, false) != plain, "the cache on changes the stream (the control)");
}

DGPP_TEST(scheduler_prefixCache_evictsTheLeastRecentlyUsedUnattachedEntry) {
  // GIVEN a one-slot arena and three prompts with different first tokens:
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  for (int i = 0; i < 4; ++i) engine.arm(0, {1}, 1);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_cached_request("a", counted_prompt(21, 100), {5, 13}, 1));
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 1));
  sched.submit(make_cached_request("a2", counted_prompt(21, 100), {5, 13}, 1));
  sched.submit(make_cached_request("b2", counted_prompt(21, 300), {5, 13}, 1));
  sched.run_to_completion();
  // THEN each new prompt evicts the other's entry (LRU, unattached — the
  // previous request retired) before its own snapshot; a2 misses (a's
  // entry went), b2 misses (b's entry went).
  const std::string expected =
      "P:0:21 N:0:12@0 C:0 F:0 P:0:21 N:0:12@0 C:0 F:0 P:0:21 N:0:12@0 C:0 "
      "F:0 P:0:21 N:0:12@0 C:0";
  require(engine.op_stream() == expected,
          "eviction:\n  got:      " + engine.op_stream() + "\n  expected: " + expected);
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_evictions == 3 && m.prefix_hits == 0 && m.prefix_misses == 4 &&
              m.prefix_entries == 1,
          "three evictions, no hits, one entry live");
}

DGPP_TEST(scheduler_prefixCache_entriesGiveTheirBlocksToARequestThatNeedsThem) {
  // GIVEN a pool of 12 blocks (48 tokens): a's entry pins 3 blocks; a
  // request needing 10 blocks (37 tokens + 3 steps) cannot fit beside it
  // (12 - 3 = 9 free) — the entry is evicted for it, deterministically.
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/12, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/2, /*align=*/4);
  engine.arm(0, {1}, 1);
  engine.arm(0, {2, 3, 4}, 3);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_blocks_pinned == 3, "a's entry pins 3 blocks");
  sched.submit(make_cached_request("big", counted_prompt(37, 500), {}, 3));
  sched.run_to_completion();
  const std::string expected = "P:0:21 N:0:12@0 C:0 F:0 P:0:37 S:0:2 S:0:3 C:0";
  require(engine.op_stream() == expected,
          "block pressure:\n  got:      " + engine.op_stream() + "\n  expected: " + expected);
  require(sched.meters().prefix_evictions == 1 && sched.meters().prefix_blocks_pinned == 0,
          "the entry gave its blocks");
}

DGPP_TEST(scheduler_prefixCache_attachedEntriesAreNeverEvicted) {
  // GIVEN a one-slot arena: a's entry is attached by b (live, cap 4) when
  // c (a different prompt) wants a slot for its own snapshot — none is
  // evictable, so c's snapshot is skipped and counted; b's answer is
  // unaffected. When b itself retires at an aligned position (24), its
  // reference has returned first, so a's entry is evictable for b's own
  // close entry — and is evicted.
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.arm(0, {1}, 1);
  engine.arm(0, {5, 6, 7, 8}, 4);
  engine.arm(1, {9}, 1);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 1));
  sched.run_to_completion();
  sched.submit(make_cached_request("b", counted_prompt(21), {5, 13}, 4));
  sched.submit(make_cached_request("c", counted_prompt(21, 300), {5, 13}, 1));
  sched.run_to_completion();
  const std::string expected =
      "P:0:21 N:0:12@0 C:0 X:0:12@0 P:0:21 S:0:5 P:1:21 C:1 S:0:6 S:0:7 F:0 RS:0:24@0 C:0";
  require(engine.op_stream() == expected,
          "attached entry:\n  got:      " + engine.op_stream() + "\n  expected: " + expected);
  require(sched.meters().prefix_skipped == 1 && sched.meters().prefix_evictions == 1 &&
              sched.meters().prefix_close_entries == 1,
          "c's snapshot skipped while b was attached; a's entry gave way to b's close entry");
}

DGPP_TEST(scheduler_prefixCache_entriesGiveTheirBlocksToABeginJoiningTheWalk) {
  // GIVEN a walk-advancing engine, an 11-block pool (4 tokens/block), and
  // two retired sessions pinning one block each (cut 4): two co-arrivals
  // begin in the SAME walk — r0 (prompt 13, a four-block reservation) fits
  // the nine free blocks, r1 (prompt 25, seven blocks) does not (nine - 4 =
  // five, net of r0's own reservation in the same walk). The pinned entries
  // must give way — both of them: r1 fits only after evicting TWO, and the
  // fit check must net r0's four blocks against the pool the walk will fill
  // (the 2026-10-20 d8192 crash over-fit by ignoring the co-begin and hit
  // session_reserve_blocks "cannot cover"). r2 — which cannot fit even
  // after every remaining eviction — stays queued rather than admitted.
  const auto run = [] {
    ChunkSharedPrefixEngine engine(/*slots=*/2, /*blocks=*/11, /*arena_slots=*/8);
    engine.arm(0, {1}, 1);   // s0
    engine.arm(0, {2}, 1);   // s1
    engine.arm(0, {10}, 1);  // r0
    engine.arm(1, {20}, 1);  // r1
    engine.arm(0, {30}, 1);  // r2
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    GrowLog log;
    sched.set_observer(&log);
    for (int i = 0; i < 2; ++i) {
      sched.submit(make_cached_request("s" + std::to_string(i),
                                       counted_prompt(13, 100 + i * 200), {4}, 1));
      sched.run_to_completion();
    }
    require(sched.meters().prefix_entries == 2 && engine.pool_blocks_in_use() == 2,
            "two retired sessions pin two of eleven blocks");
    // The prompts are unaligned on purpose: a block-aligned end would take
    // a rolling snapshot at prefill's end and pin the whole reservation.
    sched.submit(make_cached_request("r0", counted_prompt(13, 1000), {4}, 1));
    sched.submit(make_cached_request("r1", counted_prompt(25, 2000), {4}, 1));
    sched.tick();
    require(sched.meters().prefilling == 2,
            "r1 joins r0's walk: its blocks came from the pinned entries, not a wait");
    require(std::count(engine.ops().begin(), engine.ops().end(), "GA:4:4") == 1,
            "the co-beginning pair shares one fair walk");
    require(sched.meters().prefix_evictions == 2 && engine.pool_blocks_in_use() == 11,
            "both entries evicted (netting r0's reservation), pool exactly full — no overdraw");
    sched.submit(make_cached_request("r2", counted_prompt(25, 3000), {4}, 1));
    sched.tick();
    require(sched.meters().prefilling == 2 && sched.meters().queued == 1 &&
                sched.meters().prefix_evictions == 2,
            "r2 waits the walk's cap with the pool full, evicting nothing yet");
    sched.run_to_completion();
    require(sched.find("r0")->generated == std::vector<int64_t>({10}) &&
                sched.find("r1")->generated == std::vector<int64_t>({20}) &&
                sched.find("r2")->generated == std::vector<int64_t>({30}),
            "co-beginners and the deferred all complete their transcripts");
    // r1 (the joiner) reclaims the two seed entries; r2, which can never
    // fit, later drains r0's own cut entry (on the arena slot r1's evictions
    // freed) while staying queued.
    require(log.evictions == std::vector<std::string>{"r1:0", "r1:1", "r2:0"},
            "the joiner is credited for the two entries it reclaimed; r2's failed fit drains r0's entry");
    require(sched.meters().prefix_evictions == 3 && sched.meters().prefix_entries == 2 &&
                engine.pool_blocks_in_use() == 2,
            "no reservation leak: only the two surviving requests' own entries remain");
    return std::make_pair(engine.op_stream(), sched.prefix_digest());
  };
  require(run() == run(), "replicated requests produce identical engine operations and cache digests");
}

DGPP_TEST(scheduler_prefixCache_plannedAttachSurvivesLaterFitEvictions) {
  const auto run = [] {
    ChunkSharedPrefixEngine engine(/*slots=*/2, /*blocks=*/10, /*arena_slots=*/8);
    engine.arm(0, {1}, 1);
    engine.arm(0, {10}, 1);
    engine.arm(0, {20}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_cached_request("seed", counted_prompt(25), {24}, 1));
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == 6, "seed pins six of ten blocks");

    // first needs four new blocks because it can share seed's six. second
    // cannot fit: evicting seed would invalidate first's already-counted
    // savings and admit thirteen blocks into a ten-block pool.
    sched.submit(make_cached_request("first", counted_prompt(37), {24}, 1));
    sched.submit(make_cached_request("second", counted_prompt(9, 2000), {4}, 1));
    sched.tick();
    require(sched.meters().prefilling == 1 && sched.meters().queued == 1,
            "the later request waits instead of evicting the earlier begin's prefix");
    require(sched.meters().prefix_hits == 1 && sched.meters().prefix_tokens_saved == 24 &&
                sched.meters().prefix_evictions == 0 && engine.pool_blocks_in_use() == 10,
            "planning protects the prefix without adding hits or reservations");
    sched.run_to_completion();
    require(sched.find("first")->generated == std::vector<int64_t>{10} &&
                sched.find("second")->generated == std::vector<int64_t>{20},
            "both requests finish after the deferred admission");
    return std::make_pair(engine.op_stream(), sched.prefix_digest());
  };
  require(run() == run(), "planned prefix protection preserves replicated decisions");
}

DGPP_TEST(scheduler_prefixCache_plannedAttachSurvivesEarlierBeginSnapshot) {
  ChunkSharedPrefixEngine engine(/*slots=*/2, /*blocks=*/14, /*arena_slots=*/1);
  engine.arm(0, {1}, 1);
  engine.arm(0, {10}, 1);
  engine.arm(1, {20}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 8;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_cached_request("seed", counted_prompt(25), {24}, 1));
  sched.run_to_completion();

  // Both begins fit. The first one's new snapshot must not evict the only
  // arena entry before the second begin gets to attach to it.
  sched.submit(make_cached_request("cold", counted_prompt(13, 2000), {4}, 1));
  sched.submit(make_cached_request("cached", counted_prompt(37), {24}, 1));
  sched.tick();
  require(sched.meters().prefilling == 2 && sched.meters().prefix_hits == 1 &&
              sched.meters().prefix_tokens_saved == 24 && sched.meters().prefix_evictions == 0,
          "the later begin keeps its planned hit while the earlier snapshot skips");
  sched.run_to_completion();
  require(sched.find("cold")->generated == std::vector<int64_t>{10} &&
              sched.find("cached")->generated == std::vector<int64_t>{20},
          "both co-beginners finish");
  // A new cold request can reclaim the entry after the real attach and the
  // planning hold have both ended; no temporary reference leaks.
  engine.arm(0, {30}, 1);
  const auto evictions = sched.meters().prefix_evictions;
  sched.submit(make_cached_request("replacement", counted_prompt(13, 3000), {4}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_evictions > evictions, "planning holds release after begin");
}

// ---- the NVMe cold tier (issue #26) -------------------------------------------
// The commits ride the journal in production; here the driver hands the
// fake's completions straight back to the scheduler before each tick, the
// way a world of one does, until nothing is pending on either side.
void settle(Scheduler& sched, FakeEngine& engine, int max_ticks = 1000) {
  for (int i = 0; i < max_ticks; ++i) {
    std::vector<Scheduler::DiskCommit> commits;
    for (const auto& c : sched.poll_disk_completions()) commits.push_back({c.op, c.ok});
    sched.apply_disk_commits(commits);
    const bool more = sched.tick();
    if (!more && !sched.has_pending() && sched.disk_ops_pending() == 0) return;
  }
  (void)engine;
  throw std::runtime_error("settle: the scheduler did not drain in " + std::to_string(max_ticks) + " ticks");
}

DGPP_TEST(scheduler_nvmeCache_cancelledSnapshotYieldsToLiveGrowthWithoutASpill) {
  for (bool disk_enabled : {false, true}) {
    for (int arena_slots : {1, 2, 3}) {
      SharedPrefixEngine engine(2, 6, arena_slots);
      if (disk_enabled) engine.set_disk(100, 1, 0, 100);
      dgpp::sched::AdmissionPolicy policy;
      policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
      policy.window_tokens = 4;
      Scheduler sched(&engine, {kEos}, 0, policy);
      engine.arm(0, long_script(20), 20);
      engine.arm(1, long_script(16), 16);
      // No prompt cut: the only entry will be the cancelled answer's
      // rolling snapshot. Its three blocks share the live reservation.
      sched.submit(make_cached_request("cancel", counted_prompt(9), {}, 20));
      auto live = make_request("live", 4, 16);
      live.no_cache = true;
      sched.submit(live);
      for (int tick = 0; tick < 20 && sched.meters().prefix_rolling == 0; ++tick) sched.tick();
      require(sched.meters().prefix_rolling > 0, "cancel with a rolling snapshot");
      require(sched.cancel("cancel"), "cancel the active request");
      settle(sched, engine);
      require(sched.find("cancel")->reason == Scheduler::Result::Reason::kCancelled,
              "the interrupted request is cancelled");
      require(sched.find("live")->steps_done == 16 && sched.meters().requests_shed_pool == 0,
              "cancelled history gives way when the surviving request grows");
      require(sched.meters().prefix_close_entries == 1 && sched.meters().prefix_evictions == 1,
              "the cancelled snapshot was retained, then evicted for live work");
      require(engine.disk_ops_begun() == 0 && sched.disk_ops_pending() == 0,
              "cancellation must not pin retained blocks for a new spill");
      require(engine.pool_blocks_in_use() == 0 && sched.meters().prefix_entries == 0,
              "the shared blocks and arena slot are reclaimed");
    }
  }
}

DGPP_TEST(scheduler_nvmeCache_cancelledSnapshotReusesInMemoryAndCompletionStillSpills) {
  SharedPrefixEngine engine(1, 32, 3);
  engine.set_disk(100, 1, 0, 3);
  Scheduler sched(&engine, {kEos});
  engine.arm(0, long_script(12), 12);
  const auto prompt = counted_prompt(9);
  auto first = make_cached_request("cancel", prompt, {}, 12);
  first.cancel_after = 5;
  sched.submit(first);
  settle(sched, engine);
  require(sched.meters().prefix_entries == 1 && engine.disk_ops_begun() == 0,
          "cancellation keeps its eligible snapshot in memory only");
  auto next = prompt;
  const auto& generated = sched.find("cancel")->generated;
  next.insert(next.end(), generated.begin(), generated.end());
  next.push_back(9000);
  engine.arm(0, long_script(4), 4);
  sched.submit(make_cached_request("reuse", next, {14}, 4));
  settle(sched, engine);
  require(sched.meters().prefix_tokens_saved == 12,
          "the cancelled snapshot can still serve the next turn");
  require(engine.disk_ops_begun() > 0 && sched.meters().disk_spilled > 0,
          "normal completion still spills its new eligible snapshot");
}

DGPP_TEST(scheduler_nvmeCache_spillsAnEvictedEntryAndRestoresItForALaterRequest) {
  // GIVEN a one-slot arena over a slab of 16 pages, a 21-token prompt
  // whose deepest cut is 12:
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.set_disk(/*pages=*/16);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(0, {4, 5}, 2);
  engine.arm(0, {6, 7, 8}, 3);
  Scheduler sched(&engine, {kEos});
  require(sched.disk_enabled(), "the tier is on");
  // a: a cold prefill takes the entry at 12 and the tier copies it out.
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  Scheduler::Meters m = sched.meters();
  require(m.disk_spills == 1 && m.disk_spilled == 1 && m.disk_entries == 1 && m.prefix_entries == 1,
          "a's entry spilled and committed; memory keeps it too");
  require(engine.op_stream().find("N:0:12@0") != std::string::npos &&
              engine.op_stream().find("DS:1:0") != std::string::npos,
          "the snapshot, then its spill: " + engine.op_stream());
  // b: another prompt wants the only slot — a's memory entry goes, its
  // cold copy stays.
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
  settle(sched, engine);
  m = sched.meters();
  require(m.prefix_evictions == 1 && m.disk_entries == 2 && m.disk_spilled == 2,
          "a evicted from memory, b spilled too");
  // c: a's prompt again — no memory entry, a cold copy at its cut: the
  // restore runs, then c attaches at 12 and prefills the suffix.
  sched.submit(make_cached_request("c", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  m = sched.meters();
  require(m.disk_restores == 1 && m.disk_restored == 1 && m.disk_restore_failed == 0,
          "one restore, committed");
  require(m.prefix_hits == 1 && m.prefix_tokens_saved == 12 && m.disk_tokens_restored == 12,
          "c attached to the restored entry at 12");
  const std::string ops = engine.op_stream();
  const size_t dr = ops.find("DR:");
  const size_t attach = ops.find("X:0:12@0");
  require(dr != std::string::npos && attach != std::string::npos && dr < attach,
          "the restore precedes the attach: " + ops);
  require(ids_joined(sched.results()[2].generated) == "6,7,8", "c's ids");
  require(m.disk_pages_used <= m.disk_pages_total, "within capacity");
}

// The cold tier under random streams (the fuzz): random geometry, prompts
// that share prefixes, pins, opt-outs, cancels mid-flight, injected op
// failures and restarts that adopt the persisted index — on two replicas
// fed the same actions, which must stay identical (the fabric's rank
// identity), with the disk index's invariants and the pool's accounting
// recomputed after every round. A seed that breaks is named.
namespace {
struct FuzzReplica {
  std::unique_ptr<FakeEngine> engine;
  std::unique_ptr<Scheduler> sched;
};
struct FuzzGeometry {
  int slots, arena_slots;
  int64_t total_blocks, disk_pages, blob_pages, min_tokens;
  int latency, max_ops;
};
std::unique_ptr<FakeEngine> fuzz_engine(const FuzzGeometry& g, const FakeEngine* previous) {
  auto e = std::make_unique<FakeEngine>(g.slots, g.total_blocks, /*block_tokens=*/4);
  e->set_prefix_arena(g.arena_slots, /*align=*/4);
  e->set_disk(g.disk_pages, g.blob_pages, g.min_tokens, g.latency);
  e->set_disk_max_ops(g.max_ops);
  e->set_disk_persist(true);
  if (previous != nullptr) e->adopt_from(*previous);
  for (int s = 0; s < g.slots; ++s)
    for (int i = 0; i < 400; ++i) e->arm(s, {1, 2, 3, 4}, 3);
  return e;
}
}  // namespace

DGPP_TEST(scheduler_nvmeCache_fuzz_randomStreamsHoldInvariantsOnTwoReplicas) {
  int64_t restores = 0, adopted = 0, hits = 0, failures = 0;
  for (uint64_t seed = 1; seed <= 48; ++seed) {
    std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ull);
    const auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint64_t>(hi - lo + 1)); };
    const FuzzGeometry g{pick(1, 3), pick(1, 4), static_cast<int64_t>(pick(24, 64)), static_cast<int64_t>(pick(8, 64)),
                         static_cast<int64_t>(pick(1, 2)), static_cast<int64_t>(pick(0, 2) * 4), pick(1, 3), pick(1, 4)};
    FuzzReplica reps[2];
    for (FuzzReplica& r : reps) {
      r.engine = fuzz_engine(g, nullptr);
      r.sched = std::make_unique<Scheduler>(r.engine.get(), std::vector<int64_t>{kEos});
    }
    int next_id = 0;
    const std::string where = "seed " + std::to_string(seed);
    try {
      for (int round = 0; round < 24; ++round) {
        // The round's actions, drawn once and applied to both replicas.
        struct Action {
          std::vector<int64_t> prompt;
          std::vector<int64_t> boundaries;
          int max_steps;
          std::string key;
          bool no_cache;
        };
        std::vector<Action> actions;
        const int n = pick(1, 3);
        for (int i = 0; i < n; ++i) {
          const int family = pick(0, 2);
          const int length = 4 * pick(2, 6);  // 8..24 tokens on the block grid
          std::vector<int64_t> prompt = counted_prompt(length, 1000 * (family + 1));
          if (pick(0, 3) == 0) prompt.back() += 50000;  // a changed tail: the body cut still shares
          std::vector<int64_t> boundaries;
          if (pick(0, 1)) boundaries.push_back(5);
          if (length > 13 && pick(0, 1)) boundaries.push_back(13);
          const int key = pick(0, 3);
          actions.push_back({prompt, boundaries, pick(1, 3), key < 2 ? "k" + std::to_string(key) : "", pick(0, 7) == 0});
        }
        const bool fail_op = pick(0, 4) == 0;
        const int cancel_at = pick(0, 2) == 0 ? pick(1, 6) : -1;  // a tick at which the youngest request is cancelled
        const bool restart = round > 0 && pick(0, 5) == 0;
        std::vector<std::string> ids;
        for (int i = 0; i < n; ++i) ids.push_back("r" + std::to_string(next_id++));
        for (FuzzReplica& r : reps) {
          if (fail_op) r.engine->fail_next_disk_op();
          for (int i = 0; i < n; ++i) {
            auto req = make_cached_request(ids[static_cast<size_t>(i)], actions[static_cast<size_t>(i)].prompt,
                                           actions[static_cast<size_t>(i)].boundaries,
                                           actions[static_cast<size_t>(i)].max_steps);
            req.cache_key = actions[static_cast<size_t>(i)].key;
            req.no_cache = actions[static_cast<size_t>(i)].no_cache;
            r.sched->submit(req);
          }
          for (int tick = 0; tick < 1000; ++tick) {
            if (tick == cancel_at) r.sched->cancel(ids.back());
            std::vector<Scheduler::DiskCommit> commits;
            for (const auto& c : r.sched->poll_disk_completions()) commits.push_back({c.op, c.ok});
            r.sched->apply_disk_commits(commits);
            const bool more = r.sched->tick();
            if (!more && !r.sched->has_pending() && r.sched->disk_ops_pending() == 0) break;
            if (tick == 999) throw std::runtime_error("the round did not drain");
          }
          std::string why;
          if (!r.sched->disk_cache().consistent(&why)) throw std::runtime_error("disk index: " + why);
          if (r.engine->pool_blocks_in_use() != r.engine->pinned_blocks())
            throw std::runtime_error("pool blocks in use " + std::to_string(r.engine->pool_blocks_in_use()) +
                                     " against " + std::to_string(r.engine->pinned_blocks()) + " pinned");
          const Scheduler::Meters m = r.sched->meters();
          if (m.disk_pages_used > m.disk_pages_total) throw std::runtime_error("disk pages past the capacity");
        }
        if (reps[0].engine->op_stream() != reps[1].engine->op_stream())
          throw std::runtime_error("the replicas' op streams differ:\n" + reps[0].engine->op_stream() + "\n" +
                                   reps[1].engine->op_stream());
        if (reps[0].sched->prefix_digest() != reps[1].sched->prefix_digest())
          throw std::runtime_error("the replicas' prefix digests differ");
        if (restart) {
          // Both replicas restart on their own persisted index: the bytes
          // must be the same (the world's adoption agreement) and the
          // adopted entries identical.
          if (reps[0].engine->persisted_index() != reps[1].engine->persisted_index())
            throw std::runtime_error("the replicas' persisted indexes differ");
          for (FuzzReplica& r : reps) {
            auto fresh = fuzz_engine(g, r.engine.get());
            r.sched.reset();
            r.engine = std::move(fresh);
            r.sched = std::make_unique<Scheduler>(r.engine.get(), std::vector<int64_t>{kEos});
            std::string why;
            if (!r.sched->disk_cache().consistent(&why)) throw std::runtime_error("adopted index: " + why);
          }
          if (reps[0].sched->meters().disk_adopted != reps[1].sched->meters().disk_adopted)
            throw std::runtime_error("the replicas adopted different counts");
          adopted += reps[0].sched->meters().disk_adopted;
        }
      }
      const Scheduler::Meters m = reps[0].sched->meters();
      restores += m.disk_restored;
      hits += m.prefix_hits;
      failures += m.disk_spill_failed + m.disk_restore_failed;
    } catch (const std::exception& e) {
      throw std::runtime_error(where + ": " + e.what());
    }
  }
  require(restores > 0 && adopted > 0 && hits > 0 && failures > 0,
          "the fuzz exercised restores, adoptions, hits and failures: " + std::to_string(restores) + " / " +
              std::to_string(adopted) + " / " + std::to_string(hits) + " / " + std::to_string(failures));
}

DGPP_TEST(scheduler_nvmeCache_adoptsThePersistedIndexAfterARestart) {
  // Run one: a keyed entry spills; the scheduler hands the committed index
  // to the engine after every change. Run two, a fresh scheduler on an
  // engine holding that index and the slab's ids runs: the entry is
  // resident from the start, still pinned, and a request restores from it.
  FakeEngine first(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  first.set_prefix_arena(/*slots=*/1, /*align=*/4);
  first.set_disk(/*pages=*/64);
  first.set_disk_persist(true);
  first.arm(0, {1, 2, 3}, 3);
  {
    Scheduler sched(&first, {kEos});
    auto a = make_cached_request("a", counted_prompt(21), {5, 13}, 3);
    a.cache_key = "agent-7";
    sched.submit(a);
    settle(sched, first);
    require(sched.meters().disk_spilled >= 1 && first.index_writes() >= 1,
            "the index was handed over: " + first.op_stream());
  }
  FakeEngine second(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  second.set_prefix_arena(/*slots=*/1, /*align=*/4);
  second.set_disk(/*pages=*/64);
  second.set_disk_persist(true);
  second.adopt_from(first);
  second.arm(0, {1, 2, 3}, 3);
  Scheduler sched(&second, {kEos});
  Scheduler::Meters m = sched.meters();
  require(m.disk_adopted >= 1 && m.disk_entries == m.disk_adopted && m.disk_pinned >= 1,
          "the entries came back, pinned: adopted " + std::to_string(m.disk_adopted));
  sched.submit(make_cached_request("b", counted_prompt(21), {5, 13}, 3));
  settle(sched, second);
  m = sched.meters();
  require(m.disk_restores == 1 && m.disk_restored == 1 && m.prefix_hits == 1 && m.prefix_tokens_saved == 12,
          "b restored the adopted entry and attached at 12: " + second.op_stream());
  require(ids_joined(sched.results()[0].generated) == "1,2,3", "b's ids");
}

DGPP_TEST(scheduler_prefixCache_promptCacheKeyPinsEntries) {
  // A two-slot arena: a keyed request's entry outlives two unkeyed
  // newcomers (LRU alone would have evicted it first), in memory and, with
  // the tier on, in its spilled copy.
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/2, /*align=*/4);
  engine.set_disk(/*pages=*/64);
  for (int i = 0; i < 4; ++i) engine.arm(0, {1}, 1);
  Scheduler sched(&engine, {kEos});
  auto keyed = make_cached_request("a", counted_prompt(21), {5, 13}, 1);
  keyed.cache_key = "agent-7";
  sched.submit(keyed);
  settle(sched, engine);
  require(sched.meters().prefix_pinned == 1 && sched.meters().disk_pinned == 1,
          "the keyed request's entry is pinned in memory and on disk: " + engine.op_stream());
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 1));
  settle(sched, engine);
  sched.submit(make_cached_request("c", counted_prompt(21, 600), {5, 13}, 1));
  settle(sched, engine);
  Scheduler::Meters m = sched.meters();
  require(m.prefix_evictions == 1 && m.prefix_pinned == 1, "c evicted b, not the pinned entry");
  sched.submit(make_cached_request("a2", counted_prompt(21), {5, 13}, 1));
  settle(sched, engine);
  m = sched.meters();
  require(m.prefix_hits == 1 && m.prefix_tokens_saved == 12, "a's prompt attaches to the pinned entry at 12");
}

DGPP_TEST(scheduler_nvmeCache_restoreBeforeAChunkedPrefill) {
  // The chunked begin admits a long prompt without next_admissible (the
  // fabric smoke of 2026-10-27: a 25K-token document came back cold with
  // its entry on disk). The restore is decided at the tick's top, so the
  // prompt waits on it and then begins on the restored entry.
  ChunkFakeEngine engine;  // 2-token blocks, 2-token chunk alignment
  // Three slots: the prefill's deepest and body entries (18, 16) and the
  // live request's rolling snapshot, so the entry at 18 stands until its
  // spill has started; a slab with room for both prompts' entries.
  engine.set_prefix_arena(/*slots=*/3, /*align=*/2, /*chunk_tokens=*/4);
  engine.set_disk(/*pages=*/128);
  engine.arm(0, {10}, 1);
  engine.arm(0, {11}, 1);
  engine.arm(0, {12}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;  // a 20-token prompt is read in chunks
  Scheduler sched(&engine, {}, 0, policy);
  require(sched.disk_enabled(), "the tier is on");
  // a: cold and chunked; its entry at the deepest cut (18) spills.
  sched.submit(make_cached_request("a", counted_prompt(20), {6, 19}, 1));
  settle(sched, engine);
  Scheduler::Meters m = sched.meters();
  require(m.disk_spilled >= 1 && m.prefix_entries >= 1, "a's entries spilled: " + engine.op_stream());
  // b: another prompt's entries take the slots; a's memory entries go.
  sched.submit(make_cached_request("b", counted_prompt(20, 300), {6, 19}, 1));
  settle(sched, engine);
  m = sched.meters();
  require(m.prefix_evictions >= 1, "a evicted from memory");
  // c: a's prompt again — chunked, so next_admissible never sees it; the
  // restore still comes first and c attaches at 18 before its suffix.
  sched.submit(make_cached_request("c", counted_prompt(20), {6, 19}, 1));
  settle(sched, engine);
  m = sched.meters();
  require(m.disk_restores == 1 && m.disk_restored == 1 && m.disk_restore_failed == 0,
          "one restore, committed: " + engine.op_stream());
  require(m.prefix_hits == 1 && m.prefix_tokens_saved == 18 && m.disk_tokens_restored == 18,
          "c attached to the restored entry at 18: saved " + std::to_string(m.prefix_tokens_saved));
  const std::string ops = engine.op_stream();
  const size_t dr = ops.find("DR:");
  const size_t attach = ops.find("X:0:18@");
  require(dr != std::string::npos && attach != std::string::npos && dr < attach,
          "the restore precedes the chunked begin's attach: " + ops);
  require(ids_joined(sched.results()[2].generated) == "12", "c's ids");
}

DGPP_TEST(scheduler_nvmeCache_restoreWaitsOutABusySlot) {
  // A one-slot arena whose only entry is still spilling (busy, never
  // evicted) when a request wants a restore: the request waits for that
  // spill to commit instead of prefilling cold, then restores and attaches
  // (the one-Spark drafter smoke of 2026-10-27: three slots all busy on a
  // slow NVMe sent a 31K-token prompt cold).
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.set_disk(/*pages=*/64, /*blob_pages=*/1, /*min_tokens=*/0, /*latency=*/6);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(0, {4, 5}, 2);
  engine.arm(0, {6, 7, 8}, 3);
  Scheduler sched(&engine, {kEos});
  // a: its entry at 12 spills and commits.
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  // b: takes the slot (a's memory entry goes; its disk copy stays) and its
  // own entry starts a six-tick spill — the slot is busy.
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
  for (int i = 0; i < 3; ++i) {  // b admits and prefills; its spill is in flight
    std::vector<Scheduler::DiskCommit> commits;
    for (const auto& c : sched.poll_disk_completions()) commits.push_back({c.op, c.ok});
    sched.apply_disk_commits(commits);
    sched.tick();
  }
  Scheduler::Meters m = sched.meters();
  require(m.disk_pending >= 1 && m.prefix_entries == 1, "b's spill is in flight: " + engine.op_stream());
  // c: a's prompt — the restore needs the only slot, which is busy: c
  // waits, the spill commits, the restore runs, c attaches at 12.
  sched.submit(make_cached_request("c", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  m = sched.meters();
  require(m.disk_restores == 1 && m.disk_restored == 1, "one restore after the spill: " + engine.op_stream());
  require(m.prefix_hits == 1 && m.prefix_tokens_saved == 12, "c attached to the restored entry at 12");
  const std::string ops = engine.op_stream();
  require(ops.find("P:0:21") == std::string::npos || ops.find("P:0:21") < ops.find("DS:2:"),
          "c never prefilled cold: " + ops);
  require(ids_joined(sched.results()[2].generated) == "6,7,8", "c's ids");
}

DGPP_TEST(scheduler_nvmeCache_aFailedRestoreIsAColdMissAndDropsTheEntry) {
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.set_disk(/*pages=*/16);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(0, {4, 5}, 2);
  engine.arm(0, {6, 7, 8}, 3);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
  settle(sched, engine);
  require(sched.meters().disk_entries == 2, "two cold copies");
  // The restore's read fails (a checksum, a device error): the world's
  // verdict is a failure, c prefills cold, the entry is gone from disk.
  engine.fail_next_disk_op();
  sched.submit(make_cached_request("c", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  const Scheduler::Meters m = sched.meters();
  require(m.disk_restores == 1 && m.disk_restored == 0 && m.disk_restore_failed == 1, "the restore failed");
  require(m.prefix_hits == 0 && m.prefix_misses == 3, "c was a miss");
  require(m.disk_entries == 2 && m.disk_spilled == 3,
          "the suspect entry was dropped; b's stays and c's own cold prefill spilled");
  require(m.prefix_entries == 1, "c's own entry is in memory now");
  require(engine.op_stream().find("P:0:21 ") != std::string::npos ||
              engine.op_stream().rfind("P:0:21") != std::string::npos,
          "c prefilled its whole prompt: " + engine.op_stream());
  require(ids_joined(sched.results()[2].generated) == "6,7,8", "c's ids");
  require(m.pool_blocks_in_use == m.prefix_blocks_pinned, "the failed restore's blocks were released");
}

DGPP_TEST(scheduler_nvmeCache_aFailedSpillLeavesTheMemoryEntry) {
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/2, /*align=*/4);
  engine.set_disk(/*pages=*/16);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(0, {6, 7, 8}, 3);
  Scheduler sched(&engine, {kEos});
  engine.fail_next_disk_op();
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  Scheduler::Meters m = sched.meters();
  require(m.disk_spills == 1 && m.disk_spilled == 0 && m.disk_spill_failed == 1 && m.disk_entries == 0,
          "the spill failed and left no cold copy");
  require(m.prefix_entries == 1, "the memory entry stands");
  // A repeat hits in memory as before; the entry is not spilled again
  // (nothing asks for it), and nothing is restored.
  sched.submit(make_cached_request("b", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  m = sched.meters();
  require(m.prefix_hits == 1 && m.disk_restores == 0, "a memory hit, no restore");
}

DGPP_TEST(scheduler_nvmeCache_retentionHoldsTheCapacityAndEvictsLru) {
  // A slab of 6 pages with one-page blobs: an entry at 12 tokens takes 3
  // block pages + 1, so one fits; every later spill evicts the oldest.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.set_disk(/*pages=*/6);
  Scheduler sched(&engine, {kEos});
  for (int i = 0; i < 4; ++i) {
    engine.arm(0, {1}, 1);
    sched.submit(make_cached_request(std::to_string(i), counted_prompt(21, 1000 * (i + 1)), {5, 13}, 1));
    settle(sched, engine);
    const Scheduler::Meters m = sched.meters();
    require(m.disk_pages_used <= m.disk_pages_total, "never past the capacity");
    require(m.disk_entries == 1, "one entry fits at a time");
  }
  const Scheduler::Meters m = sched.meters();
  require(m.disk_spilled == 4 && m.disk_evictions == 3, "each spill evicted its predecessor");
  // An entry too large for the slab is skipped, not squeezed in.
  engine.arm(0, {1}, 1);
  sched.submit(make_cached_request("big", counted_prompt(41, 9000), {5, 13, 39}, 1));
  settle(sched, engine);
  require(sched.meters().disk_spill_skipped == 1 && sched.meters().disk_entries == 1,
          "an entry past the capacity is skipped and the slab keeps what it held");
}

DGPP_TEST(scheduler_nvmeCache_twoRequestsWaitOnOneRestore) {
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.set_disk(/*pages=*/16, /*blob_pages=*/1, /*min_tokens=*/0, /*latency=*/3);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(0, {4, 5}, 2);
  engine.arm(0, {6, 7}, 2);
  engine.arm(0, {8, 9}, 2);  // c retires within its admission tick; d takes slot 0 next
  Scheduler sched(&engine, {kEos});
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
  settle(sched, engine);
  // c and d want a's state: one restore serves both.
  sched.submit(make_cached_request("c", counted_prompt(21), {5, 13}, 2));
  sched.submit(make_cached_request("d", counted_prompt(21), {5, 13}, 2));
  settle(sched, engine);
  const Scheduler::Meters m = sched.meters();
  require(m.disk_restores == 1 && m.disk_restored == 1, "one restore");
  require(m.prefix_hits == 2 && m.prefix_tokens_saved == 24, "both attached at 12");
  require(ids_joined(sched.results()[2].generated) == "6,7" && ids_joined(sched.results()[3].generated) == "8,9",
          "both answers");
}

DGPP_TEST(scheduler_nvmeCache_aCancelWhileRestoringKeepsTheRestoredEntry) {
  FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.set_disk(/*pages=*/16, /*blob_pages=*/1, /*min_tokens=*/0, /*latency=*/4);
  engine.arm(0, {1, 2, 3}, 3);
  engine.arm(0, {4, 5}, 2);
  engine.arm(0, {6, 7}, 2);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
  settle(sched, engine);
  sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
  settle(sched, engine);
  sched.submit(make_cached_request("c", counted_prompt(21), {5, 13}, 2));
  // The tick starts the restore and does no engine work while it runs
  // (it reports nothing pending for the pass; the request waits).
  (void)sched.tick();
  require(sched.disk_ops_pending() == 1, "c's restore begins at its first tick");
  require(sched.cancel("c"), "c leaves while waiting");
  settle(sched, engine);
  Scheduler::Meters m = sched.meters();
  require(m.disk_restored == 1 && m.prefix_entries == 1, "the restore landed anyway");
  require(sched.results()[2].status == Scheduler::Result::Status::kCancelled, "c cancelled");
  // The next request with a's prompt hits the restored entry in memory.
  sched.submit(make_cached_request("d", counted_prompt(21), {5, 13}, 2));
  settle(sched, engine);
  m = sched.meters();
  require(m.prefix_hits == 1 && m.disk_restores == 1, "a memory hit, no second restore");
}

DGPP_TEST(scheduler_nvmeCache_sameStreamTwice_identicalOpsAndDigests) {
  const auto run = [](bool fail_restore) {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
    engine.set_disk(/*pages=*/16, /*blob_pages=*/1, /*min_tokens=*/0, /*latency=*/2);
    engine.arm(0, {1, 2, 3}, 3);
    engine.arm(0, {4, 5}, 2);
    engine.arm(0, {6, 7, 8}, 3);
    Scheduler sched(&engine, {kEos});
    sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 3));
    settle(sched, engine);
    sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
    settle(sched, engine);
    if (fail_restore) engine.fail_next_disk_op();
    sched.submit(make_cached_request("c", counted_prompt(21), {5, 13}, 3));
    settle(sched, engine);
    return std::make_pair(engine.op_stream(), sched.prefix_digest());
  };
  const auto one = run(false), two = run(false), three = run(true);
  require(one.first == two.first && one.second == two.second, "identical streams: identical ops and digests");
  require(one.second != three.second, "a failed restore: a different digest");
  require(one.first.find("DR:") != std::string::npos, "the base run restored: " + one.first);
}

DGPP_TEST(scheduler_prefixCache_sameStreamTwice_identicalOpsAndDigests) {
  // Rank identity in miniature: two schedulers over two fakes, fed the same
  // requests, produce the same op streams and digests; a third whose last
  // prompt differs (a miss where the others hit) produces another digest.
  const auto run = [](bool variant) {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/3, /*align=*/4);
    engine.arm(0, {1, 2, 3, 4, 5, kEos}, 8);
    engine.arm(1, {6, 7}, 2);
    engine.arm(1, {8}, 1);  // c lands on slot 1, freed first (b's two steps)
    Scheduler sched(&engine, {kEos});
    sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 8));
    sched.submit(make_cached_request("b", counted_prompt(21, 300), {5, 13}, 2));
    sched.submit(make_cached_request("c", counted_prompt(21, variant ? 500 : 100),
                                     {5, 13}, 1));
    sched.run_to_completion();
    return std::make_pair(engine.op_stream(), sched.prefix_digest());
  };
  const auto one = run(false), two = run(false), three = run(true);
  require(one.first == two.first && one.second == two.second,
          "identical streams: identical ops and digests");
  require(one.second != three.second, "a different stream: a different digest");
  require(one.first.find("X:1:12@0") != std::string::npos,
          "c attached to a's entry in the base run: " + one.first);
}

DGPP_TEST(scheduler_stop_retiresAtTheNextSweepAsDoneWithReasonStop) {
  // GIVEN a request generating four tokens over a one-slot engine,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.arm(0, {10, 11, 12, 13}, /*max_steps=*/4);
  Scheduler sched(&engine, {kEos});
  sched.submit(make_request("a", 5, 4));
  require(sched.tick(), "tick 1: the prefill pick and one step");
  require(sched.meters().decode_steps == 1 && sched.meters().tokens_generated == 2,
          "two tokens after tick 1");
  // WHEN the service's stop lands between ticks (the stop string matched
  // on rank 0; a peer applies the same one from the journal),
  require(sched.stop("a"), "a live request takes the stop");
  require(!sched.stop("nobody"), "an unknown id does not");
  // THEN the next tick's sweep retires it before any engine op: Done with
  // Reason::kStop, two tokens, no further step; a late stop is a no-op.
  require(!sched.tick(), "tick 2: the sweep retires it, nothing remains");
  const Scheduler::Result& res = sched.results()[0];
  require(res.status == Scheduler::Result::Status::kDone &&
              res.reason == Scheduler::Result::Reason::kStop && res.steps_done == 2,
          "Done with Reason::kStop after two tokens");
  require(sched.meters().decode_steps == 1, "no step ran in the retiring tick");
  require(!sched.stop("a"), "a late stop is a no-op");
  // A cancel that arrives with the stop wins (the client is gone).
  FakeEngine engine2(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine2.arm(0, {20, 21, 22}, /*max_steps=*/3);
  Scheduler sched2(&engine2, {kEos});
  sched2.submit(make_request("b", 5, 3));
  require(sched2.tick(), "b: tick 1");
  require(sched2.stop("b") && sched2.cancel("b"), "both land");
  require(!sched2.tick(), "b: retired at the sweep");
  require(sched2.results()[0].status == Scheduler::Result::Status::kCancelled &&
              sched2.results()[0].reason == Scheduler::Result::Reason::kCancelled,
          "the cancel wins");
}

DGPP_TEST(scheduler_logitBias_armsTheEngineAfterTheGrammarAndIsRefusedWithoutSupport) {
  // GIVEN a sampling-capable engine and a request carrying a logit_bias,
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4,
                    /*batch_capacity=*/1, /*can_sample=*/true);
  engine.arm(0, {10, 11}, /*max_steps=*/2);
  Scheduler sched(&engine, {kEos});
  SchedulerRequest r = make_request("a", 5, 2);
  r.logit_bias = {{3, -100.0f}, {7, 1.5f}};
  sched.submit(r);
  sched.run_to_completion();
  // THEN the engine was armed with the two entries before the prefill (the
  // op stream pins the position; a greedy request arms no sampling spec),
  std::string ops;
  for (const std::string& op : engine.ops()) ops += op + " ";
  const size_t b = ops.find("B:0:2 "), p = ops.find("P:0:");
  require(b != std::string::npos && p != std::string::npos && b < p,
          "the bias arming precedes the prefill: " + ops);
  // A greedy-only engine refuses the request at submit; so does an entry
  // with a negative token id.
  FakeEngine greedy(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  Scheduler s2(&greedy, {kEos});
  const auto refused = [](Scheduler& s, const SchedulerRequest& req) {
    try {
      s.submit(req);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  require(refused(s2, r), "a greedy-only engine refuses a logit_bias");
  SchedulerRequest bad = make_request("c", 5, 2);
  bad.logit_bias = {{-1, 1.0f}};
  require(refused(sched, bad), "a negative token id is refused");
}

DGPP_TEST(scheduler_prefixCache_entryFloorKeepsShortPromptsOutOfTheArena) {
  // GIVEN two identical 21-token prompts whose answers run eight tokens
  // (committed 24 is aligned: a rolling snapshot; the retire at 28 the
  // close entry) WHEN the entry floor sits above the prompt (32) THEN
  // nothing takes a slot — no prefill cut, no rolling snapshot, no close
  // entry — and the second prefills cold like the first; under a floor
  // the prompt clears (8) the run is the cached one.
  for (const int floor : {32, 8}) {
    FakeEngine engine(/*slots=*/2, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
    engine.arm(0, {1, 2, 3, 4, 5, 6, 7, 8}, 8);
    engine.arm(0, {1, 2, 3, 4, 5, 6, 7, 8}, 8);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_min_tokens = floor;
    Scheduler sched(&engine, {kEos}, 0, policy);
    sched.submit(make_cached_request("a", counted_prompt(21), {5, 13}, 8));
    sched.run_to_completion();
    sched.submit(make_cached_request("b", counted_prompt(21), {5, 13}, 8));
    sched.run_to_completion();
    const Scheduler::Meters m = sched.meters();
    const std::string ops = engine.op_stream();
    if (floor == 32) {
      require(m.prefix_snapshots == 0 && m.prefix_rolling == 0 && m.prefix_close_entries == 0 &&
                  m.prefix_entries == 0 && m.prefix_hits == 0 && m.prefix_misses == 2,
              "under the floor no entry of any kind exists and both prompts run cold");
      require(ops.find("N:") == std::string::npos && ops.find("RS:") == std::string::npos,
              "under the floor the engine takes no snapshot: " + ops);
    } else {
      require(m.prefix_snapshots == 1 && m.prefix_rolling >= 1 && m.prefix_close_entries == 1 &&
                  m.prefix_hits == 1 && m.prefix_misses == 1 && m.prefix_tokens_saved == 12,
              "above the floor the cached run is unchanged: " + ops);
    }
  }
}

DGPP_TEST(scheduler_prefixCache_headCutServesTheNextConversationUnderTheSameSystemPrompt) {
  // GIVEN a 41-token prompt whose first structural boundary sits at 12 (a
  // twelve-token system prompt), a user turn at 29 and the header at 40,
  // WHEN a second conversation shares the first 12 tokens and nothing else
  // THEN with the head cut on it attaches at 12 (the entry the cold
  // prefill took beside its deepest cut); off, it prefills cold; and a
  // floor above the head (16) keeps the cut from taking a slot.
  struct Case {
    bool head;
    int floor;
    int64_t saved;
    int64_t head_snaps;
  };
  for (const Case c : {Case{true, 0, 12, 1}, Case{false, 0, 0, 0}, Case{true, 16, 0, 0}}) {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
    engine.arm(0, {10}, 1);
    engine.arm(0, {10}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_head_snapshots = c.head;
    policy.prefix_min_tokens = c.floor;
    Scheduler sched(&engine, {kEos}, 0, policy);
    const auto first = counted_prompt(41);
    auto second = first;
    for (size_t i = 12; i < second.size(); ++i) second[i] += 100000;
    sched.submit(make_cached_request("a", first, {12, 29, 40}, 1));
    sched.run_to_completion();
    sched.submit(make_cached_request("b", second, {12, 29, 40}, 1));
    sched.run_to_completion();
    const Scheduler::Meters m = sched.meters();
    const std::string label =
        " (head " + std::string(c.head ? "on" : "off") + ", floor " + std::to_string(c.floor) + ")";
    require(m.prefix_tokens_saved == c.saved && m.prefix_head_snapshots == c.head_snaps,
            "the head cut's reuse" + label + ": saved " + std::to_string(m.prefix_tokens_saved) +
                ", head snapshots " + std::to_string(m.prefix_head_snapshots) + ": " +
                engine.op_stream());
    if (c.head && c.floor == 0)
      require(engine.op_stream().find("H:0:12@1") != std::string::npos &&
                  engine.op_stream().find("X:0:12@1") != std::string::npos,
              "the head entry at 12 in slot 1, attached by the next conversation: " +
                  engine.op_stream());
  }
}

DGPP_TEST(scheduler_prefixCache_headCutPassesAShortBlockBelowTheFloor) {
  // Qwen4's template opens with a short reasoning-effort block (boundary 5)
  // ahead of the system prompt (ends at 20). With the floor at 16 the head
  // cut stands at 20, and the next conversation attaches there.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
  engine.arm(0, {10}, 1);
  engine.arm(0, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefix_head_snapshots = true;
  policy.prefix_min_tokens = 16;
  Scheduler sched(&engine, {kEos}, 0, policy);
  const auto first = counted_prompt(41);
  auto second = first;
  for (size_t i = 20; i < second.size(); ++i) second[i] += 100000;
  auto a = make_cached_request("a", first, {5, 20, 40}, 1);
  auto b = make_cached_request("b", second, {5, 20, 40}, 1);
  a.head_boundary = b.head_boundary = 20;
  sched.submit(a);
  sched.run_to_completion();
  sched.submit(b);
  sched.run_to_completion();
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_head_snapshots == 1 && m.prefix_hits == 1 && m.prefix_tokens_saved == 20,
          "the system prompt behind a short block is reused: " + engine.op_stream());
}

DGPP_TEST(scheduler_prefixCache_headCutStandsAtTheRequestsOpening) {
  // The tools (ending at 16, above the floor) come before the system prompt
  // (ending at 28). The request names 28, so the next conversation reuses the
  // system prompt too. A prompt with no opening (0), or one that cannot be
  // told (-1), keeps its first boundary (8) when that is above the floor. An
  // opening below the floor (8) keeps none.
  struct Case {
    int64_t head;
    int floor;
    int snapshots;
    int64_t saved;
  };
  for (const Case& c : {Case{28, 16, 2, 28}, Case{8, 16, 0, 0}, Case{-1, 16, 0, 0},
                        Case{0, 16, 0, 0}, Case{-1, 4, 1, 8}, Case{0, 4, 1, 8}}) {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    engine.set_prefix_arena(/*slots=*/4, /*align=*/4);
    engine.arm(0, {10}, 1);
    engine.arm(0, {10}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_head_snapshots = true;
    policy.prefix_min_tokens = c.floor;
    Scheduler sched(&engine, {kEos}, 0, policy);
    const auto first = counted_prompt(41);
    auto second = first;
    for (size_t i = 28; i < second.size(); ++i) second[i] += 100000;
    auto a = make_cached_request("a", first, {8, 16, 28, 40}, 1);
    auto b = make_cached_request("b", second, {8, 16, 28, 40}, 1);
    a.head_boundary = b.head_boundary = c.head;
    sched.submit(a);
    sched.run_to_completion();
    const Scheduler::Meters m1 = sched.meters();
    require(m1.prefix_head_snapshots == c.snapshots, "head snapshots at " + std::to_string(c.head));
    sched.submit(b);
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == c.saved,
            "tokens reused at " + std::to_string(c.head) + ": " + engine.op_stream());
  }
  for (const int64_t bad : {int64_t{-2}, int64_t{9}, int64_t{41}}) {
    FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
    Scheduler sched(&engine, {kEos}, 0);
    auto r = make_cached_request("bad", counted_prompt(41), {8, 16}, 1);
    r.head_boundary = bad;
    bool refused = false;
    try {
      sched.submit(r);
    } catch (const std::invalid_argument& e) {
      refused = std::string(e.what()).find("head_boundary") != std::string::npos;
    }
    require(refused, "a head boundary outside the boundaries is refused by name");
  }
}

DGPP_TEST(scheduler_prefixCache_headCutYieldsToTheDeepestCutWhenSlotsAreScarce) {
  // A one-slot arena: the deepest cut takes the slot first; the head cut
  // finds nothing free or evictable, is skipped and counted.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/100, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/1, /*align=*/4);
  engine.arm(0, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefix_head_snapshots = true;
  Scheduler sched(&engine, {kEos}, 0, policy);
  sched.submit(make_cached_request("a", counted_prompt(41), {12, 29, 40}, 1));
  sched.run_to_completion();
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_snapshots == 1 && m.prefix_head_snapshots == 0 && m.prefix_skipped == 1 &&
              engine.op_stream().find("N:0:40@0") != std::string::npos &&
              engine.op_stream().find("H:") == std::string::npos,
          "one slot: the deepest cut taken, the head cut skipped: " + engine.op_stream());
}

DGPP_TEST(scheduler_prefixCache_headCutThroughChunkedPrefill) {
  // The resumable prefill takes the head cut too: a 20-token prompt whose
  // system prompt ends at 6 and header sits at 19, read in 4-token chunks
  // (the deepest cut 18, the body cut 16, the head 6); the next
  // conversation under the same system prompt attaches at 6.
  ChunkFakeEngine engine;
  engine.set_prefix_arena(4, 2, 4);
  engine.arm(0, {10}, 1);
  engine.arm(0, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  policy.prefix_head_snapshots = true;
  Scheduler sched(&engine, {}, 0, policy);
  const auto first = counted_prompt(20);
  auto second = first;
  for (size_t i = 6; i < second.size(); ++i) second[i] += 100000;
  sched.submit(make_cached_request("a", first, {6, 19}, 1));
  sched.run_to_completion();
  sched.submit(make_cached_request("b", second, {6, 19}, 1));
  sched.run_to_completion();
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_head_snapshots == 1 && m.prefix_hits == 1 && m.prefix_tokens_saved == 6 &&
              engine.op_stream().find("H:0:6@") != std::string::npos,
          "the chunked prefill's head cut serves the next conversation: saved " +
              std::to_string(m.prefix_tokens_saved) + ", head " +
              std::to_string(m.prefix_head_snapshots) + ": " + engine.op_stream());
}

DGPP_TEST(scheduler_prefixCache_sparseCutsStopWhereASnapshotCanBeSaved) {
  // The tools end at 12, the system prompt at 20, messages every 4 tokens up
  // to 60. The next turn holds the same messages and four more.
  std::vector<int64_t> marks = {12, 20};
  for (int64_t b = 24; b <= 60; b += 4) marks.push_back(b);
  auto more = marks;
  for (int64_t b = 64; b <= 76; b += 4) more.push_back(b);
  struct Case {
    bool sparse, heads;
    std::vector<int64_t> cold, next;
  };
  for (const Case& c :
       {Case{false, true, marks, more}, Case{true, true, {12, 20, 60}, {12, 20, 76}},
        Case{true, false, {60}, {76}}}) {
    for (const bool opted_out : {false, true}) {
      ChunkFakeEngine engine;
      engine.set_prefix_arena(/*slots=*/12, /*align=*/4);
      for (int i = 0; i < 2; ++i) engine.arm(0, {10}, 1);
      dgpp::sched::AdmissionPolicy policy;
      policy.prefill_budget_tokens = 16;
      policy.prefix_head_snapshots = c.heads;
      policy.prefix_min_tokens = 8;
      policy.prefill_sparse_cuts = c.sparse;
      Scheduler sched(&engine, {kEos}, 0, policy);
      const auto run = [&](const std::string& id, int64_t tokens, const std::vector<int64_t>& at) {
        auto r = make_cached_request(id, counted_prompt(tokens), at, 1);
        r.head_boundary = 20;
        r.no_cache = opted_out;
        sched.submit(r);
        sched.run_to_completion();
        return engine.last_boundaries;
      };
      const std::string what =
          std::string(c.sparse ? "sparse" : "every boundary") + (c.heads ? "" : ", no head cuts") +
          (opted_out ? ", opted out" : "");
      require(run("a", 62, marks) == c.cold, what + ": the cold walk's stops");
      require(run("b", 78, more) == c.next, what + ": the next turn's stops");
      // 60 is no stop of the second walk, and the turn attaches there.
      if (!opted_out)
        require(sched.meters().prefix_tokens_saved == 60,
                what + ": the reuse: " + engine.op_stream());
    }
  }
}

DGPP_TEST(scheduler_prefixCache_budgetedOptOutKeepsOneShotStops) {
  for (const bool sparse : {false, true}) {
    // Each prompt fits the tick, and both fit a group. The group API would
    // discard the boundaries even though the cold cached reads need them.
    ChunkFakeEngine engine;
    engine.set_prefix_arena(4, 2);
    engine.arm(0, {10}, 1);
    engine.arm(0, {11}, 1);
    engine.arm(1, {11}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 16;
    policy.prefill_sparse_cuts = sparse;
    Scheduler sched(&engine, {kEos}, 0, policy);
    auto request = make_cached_request("one", counted_prompt(8), {2, 4, 6}, 1);
    request.no_cache = true;
    sched.submit(request);
    request.id = "two";
    sched.submit(request);
    sched.run_to_completion();
    const std::vector<int64_t> want = sparse ? std::vector<int64_t>{6} : std::vector<int64_t>{2, 4, 6};
    require(engine.last_boundaries == want && sched.meters().prefix_entries == 0,
            "an opt-out keeps one-shot cuts without publishing entries");
  }
}

DGPP_TEST(scheduler_prefixCache_sparseCutsIndependentOfArena) {
  // Relative-budget engines keep the supplied boundaries and add allocated
  // snapshot positions. Every interior snapshot must already be a stop,
  // even if the arena is full or the request bypasses the cache.
  struct Engine : ChunkFakeEngine {
    Engine() : ChunkFakeEngine(4096) {}
    bool wide = false, endpoint = false;
    PrefixInfo prefix_info() const override {
      auto info = ChunkFakeEngine::prefix_info();
      info.cache_chunk_tokens = info.chunk_tokens;
      if (wide) info.chunk_tokens *= 4;
      info.prompt_endpoint = endpoint;
      return info;
    }
    int64_t prefill_chunk_limit() const override { return 2048; }
    void check(const PrefixPrefill& plan, int64_t end) const {
      for (auto at : {plan.snap_position, plan.body_snap_position, plan.head_snap_position,
                      plan.tools_snap_position})
        if (at > 0 && at < end)
          require(std::binary_search(plan.boundaries->begin(), plan.boundaries->end(), at),
                  "missing sparse stop at " + std::to_string(at));
    }
    void begin_prefill(int slot, const std::vector<int64_t>& prompt, int64_t reserved,
                       int64_t budget, const PrefixPrefill& plan) override {
      check(plan, prompt.size());
      ChunkFakeEngine::begin_prefill(slot, prompt, reserved, budget, plan);
    }
    int32_t prefill_cached(int slot, const std::vector<int64_t>& prompt, PrefixPrefill* plan) override {
      check(*plan, prompt.size());
      return ChunkFakeEngine::prefill_cached(slot, prompt, plan);
    }
  };
  std::mt19937 rng(271);
  for (int trial = 0; trial < 1000; ++trial) {
    const int align = 1 << (rng() % 4);
    const int chunk = align * (2 << (rng() % 6));
    const bool endpoint = rng() % 2, wide = rng() % 2, body = rng() % 2;
    const int n = trial % 5 == 0 ? 1024 : 1 + rng() % (7 * chunk);
    std::vector<int64_t> marks;
    for (int b = 1; b < n; ++b)
      if (trial % 7 && rng() % 13 == 0) marks.push_back(b);
    auto r = make_cached_request("sparse", counted_prompt(n), marks, 1);
    if (!marks.empty() && rng() % 2) r.head_boundary = marks[rng() % marks.size()];
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_sparse_cuts = true;
    policy.prefix_min_tokens = trial % 3 ? rng() % (n + 1) : 0;
    policy.prefix_head_snapshots = rng() % 2;
    policy.prefix_shared_read = policy.prefix_head_snapshots && rng() % 2;
    policy.prefill_budget_tokens = trial % 2 ? 2048 : 16;
    const auto read = [&](int slots, bool opt_out) {
      Engine engine;
      engine.wide = wide;
      engine.endpoint = endpoint;
      engine.set_body_snapshots(body);
      engine.set_prefix_arena(slots, align, chunk);
      engine.arm(0, {10}, 1);
      Scheduler sched(&engine, {}, 0, policy);
      r.no_cache = opt_out;
      sched.submit(r);
      sched.run_to_completion();
      if (opt_out) require(sched.meters().prefix_entries == 0, "opt-out saved an entry");
      return engine.last_boundaries;
    };
    const auto cold = read(8, false);
    require(cold == read(1, false) && cold == read(8, true),
            "sparse stops depend on cache state in trial " + std::to_string(trial));
  }
}

DGPP_TEST(scheduler_prefixCache_sparseCutsEdgeCasesAndSharedRead) {
  // 1) prefix_min_tokens == 0 with sub-alignment boundary b < align and no
  //    opening (head_boundary <= 0): at == 0 must not match opening == 0.
  {
    ChunkFakeEngine engine;
    engine.set_prefix_arena(/*slots=*/8, /*align=*/4);
    engine.arm(0, {10}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 16;
    policy.prefix_head_snapshots = true;
    policy.prefix_min_tokens = 0;
    policy.prefill_sparse_cuts = true;
    Scheduler sched(&engine, {kEos}, 0, policy);
    auto r = make_cached_request("sub", counted_prompt(62), {2, 12, 24, 36, 60}, 1);
    r.head_boundary = -1;
    sched.submit(r);
    sched.run_to_completion();
    require(engine.last_boundaries == std::vector<int64_t>({12, 60}),
            "sub-alignment boundary 2 dropped when head_boundary <= 0");
  }
  // 2) body_snapshots == false (bounded prefill): head/tools stops are dropped
  //    even when prefix_head_snapshots == true, leaving only the last stop.
  {
    ChunkFakeEngine engine;
    engine.set_prefix_arena(/*slots=*/8, /*align=*/4);
    engine.set_body_snapshots(false);
    engine.arm(0, {10}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 16;
    policy.prefix_head_snapshots = true;
    policy.prefix_min_tokens = 8;
    policy.prefill_sparse_cuts = true;
    Scheduler sched(&engine, {kEos}, 0, policy);
    auto r = make_cached_request("bounded", counted_prompt(62), {12, 20, 32, 60}, 1);
    r.head_boundary = 20;
    sched.submit(r);
    sched.run_to_completion();
    require(engine.last_boundaries == std::vector<int64_t>({60}),
            "bounded prefill drops opening/tools stops under sparse cuts");
  }
  // 3) Deterministic sparse cuts + prefix_shared_read: two concurrent chats
  //    sharing an opening let the peer attach at the opening once saved while
  //    both walk sparse stops.
  {
    ChunkFakeEngine engine(/*total_blocks=*/200, /*slots=*/2);
    engine.set_prefix_arena(/*slots=*/8, /*align=*/4);
    engine.arm(0, {10}, 1);
    engine.arm(1, {11}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 16;
    policy.prefix_head_snapshots = true;
    policy.prefix_shared_read = true;
    policy.prefix_min_tokens = 8;
    policy.prefill_sparse_cuts = true;
    Scheduler sched(&engine, {kEos}, 0, policy);
    const auto base = counted_prompt(62);
    auto p2 = base;
    for (size_t i = 20; i < p2.size(); ++i) p2[i] += 10000;
    auto r1 = make_cached_request("r1", base, {12, 20, 28, 36, 44, 60}, 1);
    auto r2 = make_cached_request("r2", p2, {12, 20, 28, 36, 44, 60}, 1);
    r1.head_boundary = r2.head_boundary = 20;
    sched.submit(r1);
    sched.submit(r2);
    sched.run_to_completion();
    require(sched.meters().prefix_hits == 1 &&
                sched.meters().prefix_tokens_saved == 20 &&
                sched.meters().prefix_head_snapshots >= 1,
            "shared opening works with sparse cuts: " + engine.op_stream());
  }
}

DGPP_TEST(scheduler_prefixCache_sameToolsUnderAnotherSystemPromptAreReused) {
  // The tools end at 16, the system prompt at 28. The second conversation has
  // the same tools and another system prompt (a changed folder or date, or a
  // subagent's): it attaches at 16. The third shares both with the first and
  // attaches at 28.
  FakeEngine engine(/*slots=*/1, /*total_blocks=*/200, /*block_tokens=*/4);
  engine.set_prefix_arena(/*slots=*/12, /*align=*/4);
  for (int i = 0; i < 3; ++i) engine.arm(0, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefix_head_snapshots = true;
  policy.prefix_min_tokens = 16;
  Scheduler sched(&engine, {kEos}, 0, policy);
  const auto first = counted_prompt(41);
  auto second = first, third = first;
  for (size_t i = 16; i < second.size(); ++i) second[i] += 100000;
  for (size_t i = 28; i < third.size(); ++i) third[i] += 200000;
  int64_t saved = 0;
  const std::vector<int64_t> want = {0, 16, 28};
  const std::vector<std::vector<int64_t>> prompts = {first, second, third};
  for (size_t i = 0; i < prompts.size(); ++i) {
    auto r = make_cached_request(std::string(1, static_cast<char>('a' + i)), prompts[i],
                                 {8, 16, 28, 40}, 1);
    r.head_boundary = 28;
    sched.submit(r);
    sched.run_to_completion();
    const int64_t now = sched.meters().prefix_tokens_saved;
    require(now - saved == want[i], "conversation " + std::to_string(i) + " reuses " +
                                        std::to_string(now - saved) +
                                        " tokens: " + engine.op_stream());
    saved = now;
  }
}

static SchedulerRequest opening_request(const std::string& id, int length, int opening, int suffix) {
  auto prompt = counted_prompt(length);
  for (int i = opening; i < length; ++i) prompt[static_cast<size_t>(i)] += suffix * 1000;
  auto r = make_cached_request(id, std::move(prompt), {opening, length - 1}, 1);
  r.head_boundary = opening;
  return r;
}

static dgpp::sched::AdmissionPolicy shared_read_policy() {
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 16;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  return policy;
}

DGPP_TEST(scheduler_prefixCache_sharedOpeningOnDocumentCut) {
  // At 68 tokens with 16-token chunks the regular document cut is 48.
  // Keep one copy and make it available before the reader reaches 68.
  ChunkSharedPrefixEngine engine(2, 2000, 8);
  engine.set_prefix_arena(8, 4, 16);
  for (int slot = 0; slot < 2; ++slot) engine.arm(slot, {10}, 1);
  Scheduler sched(&engine, {}, 0, shared_read_policy());
  sched.submit(opening_request("a", 68, 48, 1));
  sched.submit(opening_request("b", 68, 48, 2));
  for (int t = 0; t < 4; ++t) sched.tick();
  const auto m = sched.meters();
  require(m.prefix_head_snapshots == 1 && m.prefix_tokens_saved == 48 && m.prefilling == 2,
          "the document cut is shared as soon as the opening is ready: " + engine.op_stream());
  sched.run_to_completion();
  require(sched.meters().prompt_tokens_computed == 88, "the opening is read only once");
}

DGPP_TEST(scheduler_prefixCache_sharedOpeningChecksLookahead) {
  for (bool match : {false, true}) {
    ChunkSharedPrefixEngine engine(2, 2000, 8);
    engine.prefill_lookahead_ = true;
    for (int slot = 0; slot < 2; ++slot) engine.arm(slot, {10}, 1);
    Scheduler sched(&engine, {}, 0, shared_read_policy());
    auto a = opening_request("a", 112, 80, 1);
    auto b = opening_request("b", 112, 80, 2);
    if (match) b.prompt[80] = a.prompt[80];
    sched.submit(a);
    sched.submit(b);
    sched.tick();
    require(sched.meters().queued == (match ? 1 : 0), "only a compatible draft can wait");
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == (match ? 80 : 0), "the wait predicts reuse");
  }
}

DGPP_TEST(scheduler_prefixCache_sharedOpeningNeedsAnArenaSlot) {
  // With one slot the deepest snapshot takes it. With three, an earlier
  // unrelated reader takes two of them before the matching pair begins.
  for (int arena : {1, 3, 4}) {
    ChunkSharedPrefixEngine engine(4, 2000, arena);
    for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {10}, 1);
    Scheduler sched(&engine, {}, 0, shared_read_policy());
    if (arena > 1) {
      auto other = opening_request("other", 112, 80, 0);
      other.prompt[0] += 1;
      sched.submit(other);
    }
    for (int i = arena > 1 ? 1 : 0; i < 4; ++i)
      sched.submit(opening_request("r" + std::to_string(i), 112, 80, i));
    sched.tick();
    require(sched.meters().queued == (arena == 4 ? 2 : 0),
            "wait only when a reader can claim the opening: " + engine.op_stream());
    sched.run_to_completion();
    require(sched.meters().prefix_hits == (arena == 4 ? 2 : 0), "every waiting request attaches");
  }
}

DGPP_TEST(scheduler_prefixCache_sharedOpeningCountsTheFirstWalk) {
  // Leveling gives the first 16 tokens to C. At three slots the 4-token
  // opening's wait has expired, and at four it has reached the exact limit.
  for (int slots : {3, 4}) {
    ChunkSharedPrefixEngine engine(slots, 2000, 16);
    for (int slot = 0; slot < slots; ++slot) engine.arm(slot, {10}, 1);
    Scheduler sched(&engine, {}, 0, shared_read_policy());
    sched.submit(opening_request("a", 9, 4, 1));
    sched.submit(opening_request("b", 9, 4, 2));
    sched.submit(make_request("c", 23, 1));
    sched.tick();
    require(sched.meters().queued == 1 && sched.meters().prompt_tokens_computed == 16,
            "the second request waited through the first walk");
    sched.tick();
    require(sched.meters().queued == 0, "the second request joins the next walk");
    sched.run_to_completion();
  }
}

DGPP_TEST(scheduler_prefixCache_sharedOpeningKeepsItsSlotWhenTheBudgetGrows) {
  ChunkFakeEngine engine(4000, 2);
  engine.set_prefix_arena(16, 2);
  for (int slot = 0; slot < 2; ++slot)
    for (int round = 0; round < 2; ++round) engine.arm(slot, {10}, 1);
  auto policy = shared_read_policy();
  policy.prefill_budget_automatic = true;
  policy.first_token_target_ms = 200;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(opening_request("a", 64, 12, 1));
  sched.submit(opening_request("b", 16, 12, 2));
  sched.submit(make_request("later", 128, 1));
  sched.tick(4);
  sched.tick(8);
  require(sched.meters().queued == 2, "the waiter holds the only free slot");
  sched.tick(16);  // B now fits a one-shot, while the later prompt still needs chunks.
  require(sched.meters().prefix_tokens_saved == 12 && sched.meters().queued == 1,
          "B attaches before the later reader starts: " + engine.op_stream());
  sched.run_to_completion();
}

DGPP_TEST(scheduler_prefixCache_sharedOpeningKeepsItsSlotBesideAGroupAfterCancellation) {
  ChunkFakeEngine engine(4000, 3);
  engine.set_prefix_arena(8, 2);
  for (int slot = 0; slot < 3; ++slot)
    for (int round = 0; round < 2; ++round) engine.arm(slot, long_script(10), 10);
  auto policy = shared_read_policy();
  policy.prefill_budget_automatic = true;
  policy.first_token_target_ms = 200;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(opening_request("reader", 64, 4, 1));
  sched.submit(make_request("first", 1, 10));
  sched.submit(opening_request("waiter", 8, 4, 2));
  sched.submit(make_request("later1", 1, 10));
  sched.submit(make_request("later2", 1, 10));
  sched.tick(4);
  sched.cancel("reader");  // the published head survives the cancelled reader
  sched.tick(16);
  require(sched.meters().prefix_tokens_saved == 4 && sched.find("waiter")->steps_done == 1,
          "the group leaves room to attach after the reader retires: " + engine.op_stream());
  sched.run_to_completion();
}

DGPP_TEST(scheduler_prefixCache_conversationsArrivingTogetherReadTheirOpeningOnce) {
  // Two 20-token prompts share a 6-token opening and arrive together, read in
  // 4-token chunks. The second waits for the head snapshot, which is published
  // two chunks in, and attaches there while the first is still reading. With
  // the opening unknown (-1) or the setting off nobody waits. A cancelled reader ends the wait.
  enum class Mode { kShared, kUnknown, kCancelled, kOff };
  for (const Mode mode : {Mode::kShared, Mode::kUnknown, Mode::kCancelled, Mode::kOff}) {
    ChunkFakeEngine engine;
    engine.set_prefix_arena(6, 2, 4);
    engine.arm(0, {10}, 1);
    engine.arm(1, {10}, 1);
    engine.arm(0, {10}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4;
    policy.prefix_head_snapshots = true;
    policy.prefix_shared_read = mode != Mode::kOff;
    Scheduler sched(&engine, {}, 0, policy);
    const auto first = counted_prompt(20);
    auto second = first;
    for (size_t i = 6; i < second.size(); ++i) second[i] += 100000;
    auto a = make_cached_request("a", first, {6, 19}, 1);
    auto b = make_cached_request("b", second, {6, 19}, 1);
    if (mode != Mode::kUnknown) a.head_boundary = b.head_boundary = 6;
    sched.submit(a);
    sched.submit(b);
    if (mode == Mode::kCancelled) {
      sched.tick();
      require(engine.op_stream().find("PF:1:") == std::string::npos, "the second one waits");
      sched.cancel("a");
      sched.tick();
      sched.tick();
      require(sched.meters().queued == 0, "it starts when the reader is cancelled");
    }
    sched.run_to_completion();
    const Scheduler::Meters m = sched.meters();
    const std::string ops = engine.op_stream();
    if (mode == Mode::kShared) {
      const size_t attach =
          ops.find(":6@", ops.find(" X:") == std::string::npos ? 0 : ops.find(" X:"));
      require(m.prefix_hits == 1 && m.prefix_tokens_saved == 6 && attach != std::string::npos,
              "the second conversation reuses the opening: " + ops);
      size_t reads = 0;  // the first prompt's chunks after the attach
      for (size_t at = ops.find("PF:0:", attach); at != std::string::npos;
           at = ops.find("PF:0:", at + 1))
        ++reads;
      require(reads > 0, "it attaches before the first prompt is read to its end: " + ops);
    } else {
      require(m.prefix_hits == 0 && m.prefix_tokens_saved == 0, "nothing to reuse: " + ops);
    }
    require(sched.results().size() == 2, "both requests finish");
  }
}

DGPP_TEST(scheduler_prefixCache_nobodyWaitsPastAnOpeningWhoseSnapshotWasNotTaken) {
  // The model leaves the head snapshot untaken (no block for its copy). The
  // second conversation starts once the first has passed the opening, not
  // when the wait runs out of tokens (200 here).
  class NoHead : public ChunkFakeEngine {
   public:
    using ChunkFakeEngine::ChunkFakeEngine;
    PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
      auto p = ChunkFakeEngine::advance_prefill(req, budget);
      p.head_snap_taken = false;
      return p;
    }
  } engine(/*total_blocks=*/1000);
  engine.set_prefix_arena(6, 2, 4);
  engine.arm(0, {10}, 1);
  engine.arm(1, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  const auto first = counted_prompt(300);
  auto second = first;
  for (size_t i = 100; i < second.size(); ++i) second[i] += 100000;
  auto a = make_cached_request("a", first, {100, 299}, 1);
  auto b = make_cached_request("b", second, {100, 299}, 1);
  a.head_boundary = b.head_boundary = 100;
  sched.submit(a);
  sched.submit(b);
  sched.run_to_completion();
  const std::string ops = engine.op_stream();
  const size_t start = ops.find("PF:1:");
  require(start != std::string::npos, "the second prompt is read");
  int64_t before = 0;  // the first prompt's tokens when the second one starts
  for (size_t at = ops.find("PF:0:"); at < start; at = ops.find("PF:0:", at + 1))
    before += std::stoll(ops.substr(at + 5));
  require(before >= 100 && before < 120,
          "the wait ends with the opening: after " + std::to_string(before) + " tokens");
}

DGPP_TEST(scheduler_prefixCache_theWaitOutlastsALongOpening) {
  // A 1200-token opening read four tokens a tick takes 300 ticks. The second
  // conversation waits for all of it: the reader never stops getting its share.
  ChunkFakeEngine engine(/*total_blocks=*/4000);
  engine.set_prefix_arena(6, 2, 4);
  engine.arm(0, {10}, 1);
  engine.arm(1, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  const auto first = counted_prompt(1300);
  auto second = first;
  for (size_t i = 1200; i < second.size(); ++i) second[i] += 100000;
  auto a = make_cached_request("a", first, {1200, 1299}, 1);
  auto b = make_cached_request("b", second, {1200, 1299}, 1);
  a.head_boundary = b.head_boundary = 1200;
  sched.submit(a);
  sched.submit(b);
  int64_t before = 0;  // the first prompt's tokens when the second one starts
  sched.run_to_completion();
  const std::string ops = engine.op_stream();
  const size_t start = ops.find("PF:1:");
  require(start != std::string::npos, "the second prompt is read");
  for (size_t at = ops.find("PF:0:"); at < start; at = ops.find("PF:0:", at + 1))
    before += std::stoll(ops.substr(at + 5));
  require(before >= 1200 && before < 1300,
          "the wait lasts until the opening is read: after " + std::to_string(before) + " tokens");
}

DGPP_TEST(scheduler_prefixCache_theWaitOutlastsABusyServer) {
  // Two unrelated prompts share the budget with the reader. It gets a third of
  // the walks, and the fourth conversation still waits for the whole opening.
  ChunkFakeEngine engine(/*total_blocks=*/8000, /*slots=*/4);
  engine.set_prefix_arena(12, 2, 4);
  for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 8;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  for (int k = 0; k < 2; ++k) {
    auto other = counted_prompt(900);
    for (auto& id : other) id += 200000 * (k + 1);
    sched.submit(make_cached_request("other" + std::to_string(k), other, {899}, 1));
  }
  const auto first = counted_prompt(500);
  auto second = first;
  for (size_t i = 400; i < second.size(); ++i) second[i] += 100000;
  auto a = make_cached_request("a", first, {400, 499}, 1);
  auto b = make_cached_request("b", second, {400, 499}, 1);
  a.head_boundary = b.head_boundary = 400;
  sched.submit(a);
  sched.submit(b);
  sched.run_to_completion();
  const std::string ops = engine.op_stream();
  const size_t start = ops.find("PF:3:");
  require(start != std::string::npos, "the waiting prompt is read");
  int64_t reader = 0, others = 0;
  for (size_t at = ops.find("PF:"); at < start; at = ops.find("PF:", at + 1))
    (ops[at + 3] == '2' ? reader : others) += std::stoll(ops.substr(at + 5));
  require(reader >= 400 && reader < 500 && others > 400,
          "the wait lasts until the opening is read beside " + std::to_string(others) +
              " other tokens, after " + std::to_string(reader));
}

DGPP_TEST(scheduler_prefixCache_aWaitingRequestKeepsItsSlot) {
  // A reads a 400-token opening and B waits for it. C, D and E arrive later
  // with other prompts and one slot too few: B still gets the last one, with
  // the opening's snapshot, and E waits for a peer to retire.
  ChunkFakeEngine engine(/*total_blocks=*/8000, /*slots=*/4);
  engine.set_prefix_arena(16, 2, 4);
  for (int round = 0; round < 2; ++round)
    for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 8;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  const auto first = counted_prompt(500);
  auto second = first;
  for (size_t i = 400; i < second.size(); ++i) second[i] += 100000;
  auto a = make_cached_request("a", first, {400, 499}, 1);
  auto b = make_cached_request("b", second, {400, 499}, 1);
  a.head_boundary = b.head_boundary = 400;
  sched.submit(a);
  sched.submit(b);
  for (int k = 0; k < 3; ++k) {
    auto other = counted_prompt(900);
    for (auto& id : other) id += 200000 * (k + 1);
    sched.submit(make_cached_request("other" + std::to_string(k), other, {899}, 1));
  }
  sched.run_to_completion();
  const std::string ops = engine.op_stream();
  require(ops.find("X:3:400@") != std::string::npos,
          "the waiting request starts in the slot kept for it: " + ops.substr(0, 2000));
  require(sched.results().size() == 5, "every request finishes");
}

DGPP_TEST(scheduler_prefixCache_aGroupLeavesTheWaitingRequestItsSlot) {
  // Two prompts are read side by side and B waits for the opening of the first.
  // Two one-token prompts then fit the rest of the budget as one group, but
  // only one of them starts: the last slot is B's.
  ChunkFakeEngine engine(/*total_blocks=*/8000, /*slots=*/4);
  engine.set_prefix_arena(16, 2, 4);
  for (int round = 0; round < 2; ++round)
    for (int slot = 0; slot < 4; ++slot) engine.arm(slot, std::vector<int32_t>(600, 10), 600);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 10;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  const auto first = counted_prompt(500);
  auto second = first;
  for (size_t i = 400; i < second.size(); ++i) second[i] += 100000;
  auto other = counted_prompt(900);
  for (auto& id : other) id += 200000;
  auto a = make_cached_request("a", first, {400, 499}, 1);
  auto b = make_cached_request("b", second, {400, 499}, 1);
  a.head_boundary = b.head_boundary = 400;
  sched.submit(a);
  sched.submit(make_cached_request("other", other, {899}, 1));
  sched.tick();
  sched.tick();
  sched.submit(b);
  for (const char* id : {"short1", "short2"}) {
    auto r = make_cached_request(id, {7}, {}, 600);
    r.no_cache = true;
    sched.submit(r);
  }
  sched.run_to_completion();
  const std::string ops = engine.op_stream();
  require(ops.find("X:3:400@") != std::string::npos,
          "the waiting request starts in the slot kept for it: " + ops.substr(0, 2000));
}

DGPP_TEST(scheduler_prefixCache_aSharedWalkBeginsOneReaderPerOpening) {
  // An engine that reads several prompts in one walk begins them on one tick.
  // Of A, B and C under one opening only A begins. D, unrelated, begins too;
  // E does not, because B and C keep the last two slots.
  ChunkSharedPrefixEngine engine(/*slots=*/4, /*blocks=*/2000, /*arena_slots=*/16);
  for (int round = 0; round < 2; ++round)
    for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 16;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  for (int k = 0; k < 5; ++k) {
    auto prompt = counted_prompt(60);
    for (size_t i = 0; i < prompt.size(); ++i)
      prompt[i] += k > 2 ? 200000 * k : i >= 40 ? 100000 * k : 0;
    auto r = make_cached_request(std::string(1, static_cast<char>('a' + k)), prompt, {40, 59}, 1);
    r.head_boundary = 40;
    sched.submit(r);
  }
  sched.tick();
  std::string ops = engine.op_stream();
  require(ops.find("PF:0:") != std::string::npos && ops.find("PF:1:") != std::string::npos &&
              ops.find("PF:2:") == std::string::npos && sched.meters().queued == 3,
          "A and D begin: " + ops);
  sched.run_to_completion();
  ops = engine.op_stream();
  require(ops.find("X:2:40@") != std::string::npos && ops.find("X:3:40@") != std::string::npos,
          "B and C start in the kept slots behind the opening: " + ops);
  require(sched.results().size() == 5, "every request finishes");
}

DGPP_TEST(scheduler_prefixCache_waitingRequestsAddNothingToTheBudget) {
  // Beside a decoder the budget grows by one share for each reader. Two
  // requests waiting for an opening are not readers.
  ChunkSharedPrefixEngine engine(/*slots=*/4, /*blocks=*/2000, /*arena_slots=*/16);
  engine.arm(0, std::vector<int32_t>(64, 10), 64);
  for (int slot = 1; slot < 4; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("decoder", 4, 64));
  sched.tick();
  sched.tick();
  require(sched.meters().active == 1 && sched.meters().prefilling == 0, "the decoder runs");
  for (int k = 0; k < 3; ++k) {
    auto prompt = counted_prompt(60);
    for (size_t i = 40; i < prompt.size(); ++i) prompt[i] += 100000 * k;
    auto r = make_cached_request("r" + std::to_string(k), prompt, {40, 59}, 1);
    r.head_boundary = 40;
    sched.submit(r);
  }
  sched.tick();
  sched.tick();
  const std::string ops = engine.op_stream();
  require(ops.find("PF:1:4") != std::string::npos && ops.find("PF:1:8") == std::string::npos &&
              ops.find("PF:1:12") == std::string::npos && ops.find("PF:1:16") == std::string::npos,
          "one reader gets one share: " + ops);
  require(sched.meters().queued == 2, "the other two wait");
}

DGPP_TEST(scheduler_prefixCache_anArrivalWithoutASlotLeavesTheChunkAlone) {
  // An arrival that can start halves the first-token allowance. One that
  // finds only a slot kept for a waiting request cannot start, so it does not.
  struct MeasuredEngine : ChunkFakeEngine {
    MeasuredEngine() : ChunkFakeEngine(/*total_blocks=*/20000, /*slots=*/2) {}
    int64_t prefill_chunk_limit() const override { return 1024; }
    PrefillProgress advance_prefill(int req, int64_t budget) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      return ChunkFakeEngine::advance_prefill(req, budget);
    }
  } engine;
  engine.set_prefix_arena(16, 2, 4);
  for (int round = 0; round < 2; ++round)
    for (int slot = 0; slot < 2; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 128;
  policy.prefill_idle_budget_tokens = 1024;
  policy.prefill_budget_automatic = true;
  policy.first_token_target_ms = 20;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("calibrate", 512, 1));
  sched.tick(128);
  sched.cancel("calibrate");
  sched.tick();
  for (int k = 0; k < 2; ++k) {
    auto prompt = counted_prompt(5000);
    for (size_t i = 4000; i < prompt.size(); ++i) prompt[i] += 100000 * k;
    auto r = make_cached_request("r" + std::to_string(k), prompt, {4000, 4999}, 1);
    r.head_boundary = 4000;
    sched.submit(r);
  }
  sched.tick();
  require(sched.meters().prefilling == 1 && sched.meters().queued == 1, "one reads, one waits");
  const auto limit = sched.next_prefill_budget();
  sched.submit(make_request("arrival", 2, 1));
  require(limit && sched.next_prefill_budget() == limit, "the arrival cannot start yet");
  sched.cancel("r1");
  const auto arrival_limit = sched.next_prefill_budget();
  sched.submit(opening_request("later", 5000, 4000, 2));
  require(arrival_limit < limit && sched.next_prefill_budget() == arrival_limit,
          "a later waiter cannot claim the earlier arrival's free slot or change its budget");
  sched.cancel("later");
  sched.tick(2);
  const auto halved = sched.next_prefill_budget();
  sched.cancel("arrival");
  require(halved < sched.next_prefill_budget(), "with the wait gone the arrival counts again");
}

DGPP_TEST(scheduler_prefixCache_eachOpeningHasItsOwnReader) {
  // Two pairs arrive together under two openings. Each opening is read once.
  ChunkFakeEngine engine(/*total_blocks=*/8000, /*slots=*/4);
  engine.set_prefix_arena(16, 2, 4);
  for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 8;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  for (int k = 0; k < 4; ++k) {
    auto prompt = counted_prompt(200);
    for (size_t i = 0; i < prompt.size(); ++i)
      prompt[i] += (k % 2) * 100000 + (i >= 100 ? (k + 1) * 1000000 : 0);
    auto r = make_cached_request("r" + std::to_string(k), prompt, {100, 199}, 1);
    r.head_boundary = 100;
    sched.submit(r);
  }
  sched.run_to_completion();
  const Scheduler::Meters m = sched.meters();
  require(m.prefix_hits == 2 && m.prefix_tokens_saved == 200,
          "one reader for each opening: saved " + std::to_string(m.prefix_tokens_saved));
  const std::string ops = engine.op_stream();
  int64_t before = 0;  // the first opening's tokens when the second one's reader starts
  for (size_t at = ops.find("PF:0:"); at < ops.find("PF:1:"); at = ops.find("PF:0:", at + 1))
    before += std::stoll(ops.substr(at + 5));
  require(before < 100, "the second opening's reader does not wait for the first: " + ops);
}

DGPP_TEST(scheduler_prefixCache_theWaitEndsBeforeAStarvedReaderIsDone) {
  // The reader gets one token a tick while an unrelated prompt gets its full
  // share. The second conversation gives up once the walks have read the
  // opening (100 tokens) once for each of the three slots.
  class SlowReader : public ChunkFakeEngine {
   public:
    using ChunkFakeEngine::ChunkFakeEngine;
    PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
      return ChunkFakeEngine::advance_prefill(req, req == 0 ? 1 : budget);
    }
  } engine(/*total_blocks=*/8000, /*slots=*/3);
  engine.set_prefix_arena(12, 2, 4);
  for (int slot = 0; slot < 3; ++slot) engine.arm(slot, {10}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 16;
  policy.prefix_head_snapshots = true;
  policy.prefix_shared_read = true;
  Scheduler sched(&engine, {}, 0, policy);
  const auto first = counted_prompt(200);
  auto second = first;
  for (size_t i = 100; i < second.size(); ++i) second[i] += 100000;
  auto a = make_cached_request("a", first, {100, 199}, 1);
  auto b = make_cached_request("b", second, {100, 199}, 1);
  a.head_boundary = b.head_boundary = 100;
  auto other = counted_prompt(3000);
  for (auto& id : other) id += 200000;
  sched.submit(a);
  sched.submit(make_cached_request("other", other, {2999}, 1));
  sched.submit(b);
  sched.run_to_completion();
  const std::string ops = engine.op_stream();
  const size_t start = ops.find("PF:2:");
  require(start != std::string::npos, "the second conversation is read");
  int64_t reader = 0, all = 0;
  for (size_t at = ops.find("PF:"); at < start; at = ops.find("PF:", at + 1)) {
    const int64_t n = std::stoll(ops.substr(at + 5));
    all += n;
    if (ops[at + 3] == '0') reader += n;
  }
  require(reader < 100 && all > 300 && all < 360, "the wait ends after " + std::to_string(all) +
                                                      " tokens, the reader's " +
                                                      std::to_string(reader) + " among them");
}

DGPP_TEST(scheduler_prefixCache_randomArrivalsUnderSharedOpeningsAllFinish) {
  // Bursts under new and earlier openings of random length, unrelated prompts, cancels at any tick,
  // one to four slots, small pools and arenas, on an engine that reads one prompt per tick and on
  // one that reads several in a walk. Every request retires, no slot, block or snapshot is lost, a
  // replay makes the same decisions, and over the seeds the shared read saves tokens.
  struct Outcome {
    std::string ops;
    uint64_t digest = 0;
    int64_t computed = 0;
  };
  const auto run = [](uint32_t seed, bool shared) {
    std::mt19937 rng(seed);
    const auto pick = [&](int lo, int hi) {
      return lo + static_cast<int>(rng() % static_cast<uint32_t>(hi - lo + 1));
    };
    const int kSteps = 6;
    const bool walk = rng() % 2 != 0;
    const int slots = pick(walk ? 1 : 2, 4);
    const int64_t blocks = slots * 36 + pick(0, 80);
    const int arena = pick(1, 12);
    std::unique_ptr<FakeEngine> engine;
    if (walk) {
      engine = std::make_unique<ChunkSharedPrefixEngine>(slots, blocks, arena);
    } else {
      engine = std::make_unique<ChunkFakeEngine>(blocks, slots);
    }
    engine->set_prefix_arena(arena, 4, pick(0, 1) ? 16 : 2048);
    engine->prefill_lookahead_ = pick(0, 1);
    for (int s = 0; s < slots; ++s)
      for (int e = 0; e < 60; ++e) engine->arm(s, std::vector<int32_t>(kSteps, 10), kSteps);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4 * pick(1, 4);
    policy.prefill_early_admission = rng() % 2 != 0;
    policy.prefix_head_snapshots = true;
    policy.prefix_shared_read = shared;
    policy.prefill_sparse_cuts = seed % 3 != 0;
    policy.prefix_min_tokens = rng() % 2 != 0 ? 8 : 0;
    policy.prefill_budget_automatic = pick(0, 1);
    if (policy.prefill_budget_automatic) {
      policy.prefill_idle_budget_tokens = 16;
      policy.first_token_target_ms = 200;
    }
    Scheduler sched(engine.get(), {kEos}, 0, policy);
    // Replay the same changing limits independently of prompt generation
    // and local execution time, as if supplied by the rank-zero journal.
    std::mt19937 budgets(seed + 1000000);
    const auto tick = [&] {
      if (policy.prefill_budget_automatic) sched.tick(4 * (1 + budgets() % 4));
      else sched.tick();
    };
    std::vector<int64_t> openings;
    std::vector<std::string> sent;
    int left = 0, k = 0;  // of the burst, and its opening
    for (int n = 0; n < 30; ++n) {
      if (left-- == 0) {
        left = pick(0, 4);
        if (openings.empty() || rng() % 3 != 0) openings.push_back(4 * pick(3, 20));
        k = static_cast<int>(rng() % openings.size());
        if (rng() % 3 != 0) k = static_cast<int>(openings.size()) - 1;
      }
      const int64_t opening = openings[static_cast<size_t>(k)];
      auto prompt = counted_prompt(opening, 100000 * (k + 1));
      for (int i = pick(1, 24); i > 0; --i) prompt.push_back(5000000 + 100 * n + i);
      if (pick(0, 2)) prompt[static_cast<size_t>(opening)] = 42;  // compatible draft lookahead
      std::vector<int64_t> boundaries;
      if (opening > 12 && rng() % 2 != 0) boundaries.push_back(8);  // the tools' end
      boundaries.push_back(opening);
      if (static_cast<int64_t>(prompt.size()) > opening + 4)
        boundaries.push_back(static_cast<int64_t>(prompt.size()) - 1);
      const std::string id = "r" + std::to_string(n);
      auto request = make_cached_request(id, prompt, boundaries, pick(1, kSteps));
      if (rng() % 8 != 0) request.head_boundary = opening;
      if (rng() % 12 == 0) request.no_cache = true;
      sched.submit(request);
      sent.push_back(id);
      if (rng() % 5 == 0) sched.cancel(sent[rng() % sent.size()]);
      if (rng() % 4 == 0)
        for (int t = pick(1, 30); t > 0; --t) tick();
    }
    int ticks = 0;
    while (sched.has_pending()) {
      tick();
      require(++ticks < 20000, "the workload drains");
    }
    for (const std::string& id : sent) {
      const Scheduler::Result* r = sched.find(id);
      require(r != nullptr && (r->status == Scheduler::Result::Status::kDone ||
                               r->status == Scheduler::Result::Status::kCancelled),
              "every request retires: " + id);
    }
    const Scheduler::Meters m = sched.meters();
    require(m.active == 0 && m.prefilling == 0 && m.queued == 0, "nothing is left behind");
    require(m.prefix_entries <= arena, "no more entries than slots");
    return Outcome{engine->op_stream(), sched.prefix_digest(), m.prompt_tokens_computed};
  };
  int64_t with = 0, without = 0, differ = 0;
  const char* count = std::getenv("DGPP_TEST_SHARED_READ_SEEDS");
  const uint32_t seeds = count && *count ? std::max(400, std::stoi(count)) : 400;
  for (uint32_t seed = 1; seed <= seeds; ++seed) {
    try {
      const Outcome on = run(seed, true), again = run(seed, true), off = run(seed, false);
      require(on.ops == again.ops && on.digest == again.digest, "a replay makes other decisions");
      with += on.computed;
      without += off.computed;
      differ += on.ops != off.ops;
    } catch (const std::exception& e) {
      throw std::runtime_error("seed " + std::to_string(seed) + ": " + e.what());
    }
  }
  require(differ > seeds / 2 && with < without,
          "over the seeds the shared read saves tokens: " + std::to_string(with) +
              " computed against " + std::to_string(without) + ", " + std::to_string(differ) +
              " seeds decided otherwise");
  std::printf(
      "[ .. ] %u random bursts: %lld tokens computed (%lld with the key off), %lld seeds "
      "decided otherwise\n",
      seeds, static_cast<long long>(with), static_cast<long long>(without),
      static_cast<long long>(differ));
}

DGPP_TEST(scheduler_prefixCache_sharedReadNeedsHeadSnapshotsAndABudget) {
  for (const bool head : {false, true}) {
    ChunkFakeEngine engine;
    engine.set_prefix_arena(6, 2, 4);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_head_snapshots = head;
    policy.prefill_budget_tokens = head ? 0 : 4;
    policy.prefix_shared_read = true;
    bool refused = false;
    try {
      Scheduler sched(&engine, {}, 0, policy);
    } catch (const std::invalid_argument& e) {
      refused = std::string(e.what()).find("prefix_shared_read") != std::string::npos;
    }
    require(refused, "a setting that could not take effect is refused by name");
  }
}

// ---- the hit inside an entry (2026-11-13) ----------------------------------------
namespace {
// The arena slot of the "X:req:position@slot" attach op, -1 without one.
int attach_slot_of(const std::string& ops, const std::string& head) {
  const size_t at = ops.rfind(head);
  return at == std::string::npos ? -1 : std::stoi(ops.substr(at + head.size()));
}
// `first` with every token from `from` on replaced: a prompt that shares
// exactly `from` tokens with it.
std::vector<int64_t> parting_at(std::vector<int64_t> prompt, size_t from) {
  for (size_t i = from; i < prompt.size(); ++i) prompt[i] += 100000;
  return prompt;
}
struct WithinWorld {
  FakeEngine engine;
  dgpp::sched::AdmissionPolicy policy;
  std::unique_ptr<Scheduler> sched;
  explicit WithinWorld(bool key = true, bool engine_can = true, int64_t align = 1, int64_t blocks = 400)
      : engine(/*slots=*/1, blocks, /*block_tokens=*/4) {
    engine.set_prefix_arena(/*slots=*/16, align);
    engine.set_attach_within(engine_can);
    policy.prefix_partial_hits = key;
    sched = std::make_unique<Scheduler>(&engine, std::vector<int64_t>{kEos}, 0, policy);
  }
  void run(const std::string& id, std::vector<int64_t> prompt, std::vector<int64_t> boundaries) {
    engine.arm(0, {10}, 1);
    sched->submit(make_cached_request(id, std::move(prompt), std::move(boundaries), 1));
    sched->run_to_completion();
  }
};
}  // namespace

DGPP_TEST(scheduler_prefixCache_aPromptOpensOnTheTokensItSharesInsideAnEntry) {
  // The entry stands at the first prompt's deepest cut, 40. The second
  // prompt shares 23 tokens with it and has no cut below them: it opens at
  // 22 (the token at the attach position is shared too), inside the entry.
  WithinWorld w;
  const auto first = counted_prompt(41);
  w.run("a", first, {40});
  w.run("b", parting_at(first, 23), {40});
  const Scheduler::Meters m = w.sched->meters();
  const std::string ops = w.engine.op_stream();
  const int slot = attach_slot_of(ops, "X:0:22@");
  require(slot >= 0 && w.engine.prefix_position(slot) > 22, "the second prompt opens at 22 inside an entry: " + ops);
  require(m.prefix_hits == 1 && m.prefix_partial_hits == 1 && m.prefix_misses == 1 && m.prefix_tokens_saved == 22,
          "one hit, inside an entry, 22 tokens saved: hits " + std::to_string(m.prefix_hits) + " partial " +
              std::to_string(m.prefix_partial_hits) + " misses " + std::to_string(m.prefix_misses) + " saved " +
              std::to_string(m.prefix_tokens_saved));
  require(w.sched->find("b")->status == Scheduler::Result::Status::kDone, "the second request completes");
}

DGPP_TEST(scheduler_prefixCache_theHitInsideAnEntryNeedsTheKeyAndTheEngine) {
  // The same two prompts with the key off, and on an engine that opens a
  // slot at an entry's own position only: the second prefills cold.
  for (const bool key : {false, true}) {
    WithinWorld w(key, /*engine_can=*/!key);
    const auto first = counted_prompt(41);
    w.run("a", first, {40});
    w.run("b", parting_at(first, 23), {40});
    const Scheduler::Meters m = w.sched->meters();
    require(m.prefix_hits == 0 && m.prefix_partial_hits == 0 && m.prefix_misses == 2 &&
                w.engine.op_stream().find("X:") == std::string::npos,
            std::string(key ? "an engine without the attach" : "the key off") + ": both prompts prefill cold: " +
                w.engine.op_stream());
  }
}

DGPP_TEST(scheduler_prefixCache_theDeeperOfTheCutAndTheSharedTokensWins) {
  // Entries at the head cut 12 and the deepest cut 40 of the first prompt.
  // A prompt that shares 13 tokens opens at the cut's entry, whole (the
  // shared tokens reach no deeper); one that shares 30 opens at 29 inside
  // the deeper entry, past the cut.
  WithinWorld w;
  w.policy.prefix_head_snapshots = true;
  w.sched = std::make_unique<Scheduler>(&w.engine, std::vector<int64_t>{kEos}, 0, w.policy);
  const auto first = counted_prompt(41);
  w.run("a", first, {12, 40});
  w.run("b", parting_at(first, 13), {12, 40});
  std::string ops = w.engine.op_stream();
  int slot = attach_slot_of(ops, "X:0:12@");
  require(slot >= 0 && w.engine.prefix_position(slot) == 12 && w.sched->meters().prefix_partial_hits == 0,
          "13 shared tokens: the whole entry at the cut 12: " + ops);
  w.run("c", parting_at(first, 30), {12, 40});
  ops = w.engine.op_stream();
  slot = attach_slot_of(ops, "X:0:29@");
  require(slot >= 0 && w.engine.prefix_position(slot) > 29 && w.sched->meters().prefix_partial_hits == 1,
          "30 shared tokens: 29 inside a deeper entry, past the cut at 12: " + ops);
}

DGPP_TEST(scheduler_prefixCache_aPromptThatIsAPrefixOfAnEntryPrefillsItsLastToken) {
  // The whole prompt is the head of a cached one and none of its cuts holds
  // an entry: it opens one token short of its end.
  WithinWorld w;
  const auto first = counted_prompt(41);
  w.run("a", first, {40});
  w.run("b", std::vector<int64_t>(first.begin(), first.begin() + 30), {});
  const std::string ops = w.engine.op_stream();
  require(attach_slot_of(ops, "X:0:29@") >= 0 && w.sched->meters().prefix_tokens_saved == 29,
          "a 30-token head of the cached prompt opens at 29: " + ops);
}

DGPP_TEST(scheduler_prefixCache_theHitInsideAnEntryNeedsAWholeBlockAndKeepsTheAlignment) {
  // Fewer shared tokens than a block bring nothing by reference: a miss.
  {
    WithinWorld w;
    const auto first = counted_prompt(41);
    w.run("a", first, {40});
    w.run("b", parting_at(first, 4), {40});  // opens at 3 at best, under the 4-token block
    require(w.sched->meters().prefix_hits == 0, "four shared tokens stay a miss: " + w.engine.op_stream());
    w.run("c", parting_at(first, 5), {40});  // 4: one whole block
    require(attach_slot_of(w.engine.op_stream(), "X:0:4@") >= 0, "five shared tokens open at 4: " + w.engine.op_stream());
  }
  // An aligned family opens at the aligned image below the shared tokens.
  {
    WithinWorld w(/*key=*/true, /*engine_can=*/true, /*align=*/4);
    const auto first = counted_prompt(41);
    w.run("a", first, {40});
    w.run("b", parting_at(first, 23), {40});
    require(attach_slot_of(w.engine.op_stream(), "X:0:20@") >= 0, "23 shared tokens at align 4 open at 20: " + w.engine.op_stream());
  }
}

DGPP_TEST(scheduler_prefixCache_amongEqualsTheShallowestEntryIsOpened) {
  // The deeper prompt first, so its entries are the older records; then a
  // shorter one sharing 15 tokens with it. A third prompt shares the same
  // 15 with all of them: it opens inside the shallowest entry, which pins
  // the fewest blocks while the request lives.
  WithinWorld w;
  const auto deep = counted_prompt(41);
  auto shallow = parting_at(deep, 15);
  shallow.resize(21);
  w.run("a", deep, {40});
  w.run("b", shallow, {20});
  auto third = parting_at(deep, 15);
  for (size_t i = 15; i < third.size(); ++i) third[i] += 100000;  // parts from `shallow` at 15 as well
  w.run("c", third, {40});
  const std::string ops = w.engine.op_stream();
  const int slot = attach_slot_of(ops, "X:0:14@");
  require(slot >= 0 && w.engine.prefix_position(slot) == 20,
          "the third prompt opens at 14 inside the entry at 20, the shallowest that holds it: slot " +
              std::to_string(slot) + " at " + std::to_string(slot >= 0 ? w.engine.prefix_position(slot) : -1) + ": " + ops);
}

DGPP_TEST(scheduler_prefixCache_roomIsMadeAroundTheEntryARequestOpensInside) {
  // Two cached prompts fill the pool: each holds its cut's entry at 40 (ten
  // blocks) and its close entry at 41 (eleven). A third prompt shares 23
  // tokens with the first. Room for it comes from the least recently used
  // entry that is not the one it opens inside, and the answer in hand
  // stands through that eviction.
  const auto world = [](int64_t blocks, int steps) {
    auto w = std::make_unique<WithinWorld>(/*key=*/true, /*engine_can=*/true, /*align=*/1, blocks);
    const auto first = counted_prompt(41);
    w->run("a", first, {40});
    w->run("x", counted_prompt(41, 5000), {40});
    w->engine.arm(0, {10, kEos}, steps);
    w->sched->submit(make_cached_request("c", parting_at(first, 23), {40}, steps));
    w->sched->run_to_completion();
    return w;
  };
  {
    const auto w = world(/*blocks=*/46, /*steps=*/1);
    const Scheduler::Meters m = w->sched->meters();
    const std::string ops = w->engine.op_stream();
    const int slot = attach_slot_of(ops, "X:0:22@");
    require(slot >= 0 && w->engine.prefix_position(slot) == 40 && m.prefix_partial_hits == 1 &&
                m.prefix_evictions >= 1,
            "the third prompt opens at 22 inside the first's entry at 40 after an eviction made room: evictions " +
                std::to_string(m.prefix_evictions) + ", slot " + std::to_string(slot) + ": " + ops);
  }
  // A reservation the pool covers only with every entry gone: the entry the
  // request would have opened inside goes last, and the request prefills cold.
  {
    const auto w = world(/*blocks=*/46, /*steps=*/135);
    const Scheduler::Meters m = w->sched->meters();
    require(m.prefix_partial_hits == 0 && m.prefix_hits == 0 && m.prefix_misses == 3 &&
                w->engine.op_stream().find("X:") == std::string::npos &&
                w->sched->find("c")->status == Scheduler::Result::Status::kDone,
            "with its entry evicted for room the third prompt prefills cold: evictions " +
                std::to_string(m.prefix_evictions) + ": " + w->engine.op_stream());
  }
}

// ---- the hit on a whole entry that ends at no cut (2026-12-28) -------------------
namespace {
// An engine that opens an entry at its own position only. The first request
// reads 41 tokens and answers `answer`; its entry stands at the answer's end.
struct WholeWorld : WithinWorld {
  explicit WholeWorld(bool key = true) : WithinWorld(key, /*engine_can=*/false) {}
  std::vector<int64_t> answered() {
    engine.arm(0, {10, 11, 12, kEos}, 8);
    sched->submit(make_cached_request("a", counted_prompt(41), {40}, 8));
    sched->run_to_completion();
    auto next = counted_prompt(41);
    next.insert(next.end(), {10, 11, 12, kEos});
    return next;
  }
};
}  // namespace

DGPP_TEST(scheduler_prefixCache_aNextTurnOpensBehindAnAnswerThatEndsAtNoCut) {
  // The template writes no marker behind the answer, so no cut of the next
  // prompt stands there. The answer's entry still holds the prompt's first
  // 44 tokens: the turn opens on it. The walk stops where it did before.
  for (const bool key : {true, false}) {
    WholeWorld w(key);
    auto next = w.answered();
    for (int64_t i = 0; i < 20; ++i) next.push_back(500 + i);
    w.run("b", next, {40});
    const Scheduler::Meters m = w.sched->meters();
    const std::string ops = w.engine.op_stream();
    require(attach_slot_of(ops, key ? "X:0:44@" : "X:0:40@") >= 0 &&
                m.prefix_tokens_saved == (key ? 44 : 40) && m.prefix_hits == 1 &&
                m.prefix_partial_hits == 0,
            std::string(key ? "the turn opens behind the answer" : "the key off: at the cut") +
                ": " + ops);
    require(w.engine.last_boundaries == std::vector<int64_t>{40},
            "the lookup adds no stop to the walk");
  }
}

DGPP_TEST(scheduler_prefixCache_aWholeEntryIsOpenedOnlyWhenThePromptHoldsAllOfIt) {
  // An answer the client changed, or one it cut short, leaves the cut.
  for (const bool edited : {true, false}) {
    WholeWorld w;
    auto next = w.answered();
    if (edited)
      next[42] += 100000;
    else
      next.resize(43);
    for (int64_t i = 0; i < 20; ++i) next.push_back(500 + i);
    w.run("b", next, {40});
    require(attach_slot_of(w.engine.op_stream(), "X:0:40@") >= 0 &&
                w.sched->meters().prefix_tokens_saved == 40,
            std::string(edited ? "a changed" : "a shortened") +
                " answer opens at the cut: " + w.engine.op_stream());
  }
  // A prompt that ends where the entry does has no token left to read.
  WholeWorld w;
  auto same = w.answered();
  same.resize(44);
  w.run("b", same, {40});
  require(attach_slot_of(w.engine.op_stream(), "X:0:40@") >= 0,
          "an entry as long as the prompt is passed over");
}

DGPP_TEST(scheduler_prefixCache_aWholeEntryNeedsNeitherACutNorAFullBlock) {
  // Three tokens of four-token blocks, and no cut to fall back to.
  WholeWorld w;
  w.engine.arm(0, {10, kEos}, 8);
  w.sched->submit(make_cached_request("a", counted_prompt(2), {}, 8));
  w.sched->run_to_completion();
  auto next = counted_prompt(2);
  next.insert(next.end(), {10, kEos, 500, 501});
  w.run("b", next, {});
  require(attach_slot_of(w.engine.op_stream(), "X:0:3@") >= 0 &&
              w.sched->meters().prefix_tokens_saved == 3,
          "the turn opens on the short entry: " + w.engine.op_stream());
}

DGPP_TEST(prefix_cache_whole_takes_the_deepest_entry_the_prompt_starts_with) {
  using dgpp::sched::PrefixCache;
  PrefixCache cache({8, 1, 64});
  const auto ids = counted_prompt(60);
  const auto add = [&](const std::vector<int64_t>& of, int64_t position, int64_t next = -1) {
    const int e = cache.insert(of.data(), position, cache.take_free_slot(), 1, {}, next);
    require(e >= 0, "the entry is new");
    return e;
  };
  require(cache.whole(ids).entry < 0, "an empty cache holds nothing");
  const int shallow = add(ids, 10);
  const int deep = add(ids, 30);
  add(parting_at(ids, 35), 40);  // parts from the prompt inside the entry
  add(ids, 45, /*next=*/7);      // its draft consumed another token
  add(ids, 60);                  // the whole prompt
  require(cache.whole(ids).entry == deep && cache.whole(ids).position == 30,
          "the deepest that fits");
  const int matching = add(ids, 50, /*next=*/ids[50]);
  require(cache.whole(ids).entry == matching && cache.whole(ids).position == 50,
          "the draft's token agrees");
  require(cache.whole(counted_prompt(20)).entry == shallow,
          "a shorter prompt takes the shallower entry");
}

DGPP_TEST(prefix_cache_whole_matches_lookup_with_every_position_marked) {
  // An independent oracle for the memory scan, including ties after
  // eviction and reuse of a slot. The indexed lookup already knows how
  // to check image identity, shifted draft tokens and endpoint tags.
  using Cache = dgpp::sched::PrefixCache;
  Cache cache({12, 1, 64});
  std::mt19937 rng(269);
  for (int round = 0; round < 5000; ++round) {
    auto ids = counted_prompt(2 + rng() % 48);
    if (rng() % 2) ++ids[rng() % ids.size()];
    Cache::Images images;
    if (rng() % 2) {
      const int offset = rng() % ids.size();
      images = cache.image_keys({{offset, 1, 1, 1, std::vector<uint8_t>(3, rng() % 2)}});
    }
    std::vector<int64_t> cuts;
    std::vector<uint64_t> hashes;
    uint64_t hash = Cache::kSeed;
    for (int64_t i = 1; i < static_cast<int64_t>(ids.size()); ++i) {
      hash = Cache::extend_hash(hash, ids[i - 1]);
      cuts.push_back(i);
      hashes.push_back(Cache::with_images(hash, i, images));
    }
    const int expected = cache.lookup(ids, cuts, hashes, images);
    const auto hit = cache.whole(ids, images);
    require(hit.entry == expected && hit.position == (expected < 0 ? 0 : cache.entry(expected).position),
            "whole lookup diverged at round " + std::to_string(round));

    const int64_t pos = 1 + rng() % (ids.size() - 1);
    const int64_t tags[] = {Cache::kPromptEnd, -1, ids[pos], ids[pos] + 1};
    const int slot = cache.acquire_slot();
    if (cache.insert(ids.data(), pos, slot, round, images, tags[rng() % 4]) < 0)
      cache.give_back_slot(slot);
  }
}

DGPP_TEST(scheduler_prefixCache_wholeEntryCompetesWithDiskByDepth) {
  // Memory whole-entry lookup and NVMe disk cut lookup compete purely by
  // depth: a deeper disk cut beats a shallower memory whole entry, and a
  // deeper memory whole entry beats a shallower disk cut.
  auto make_disk_world = [&]() {
    auto engine = std::make_unique<FakeEngine>(/*slots=*/1, /*total_blocks=*/400, /*block_tokens=*/4);
    engine->set_prefix_arena(/*slots=*/2, /*align=*/1);
    engine->set_attach_within(false);
    engine->set_disk(/*pages=*/128, /*blob_pages=*/1, /*min_tokens=*/0, /*latency=*/1);
    dgpp::sched::AdmissionPolicy pol;
    pol.prefix_partial_hits = true;
    pol.prefix_min_tokens = 0;
    auto sched = std::make_unique<Scheduler>(engine.get(), std::vector<int64_t>{kEos}, 0, pol);
    return std::pair(std::move(engine), std::move(sched));
  };
  // Case 1: disk holds a deeper cut (60) than memory's whole entry (44) -> disk restore wins.
  {
    auto [engine, sched] = make_disk_world();
    auto short_prompt = counted_prompt(41);
    auto both = short_prompt;
    both.insert(both.end(), {10, 11, 12, kEos});
    while (both.size() < 65) both.push_back(900 + static_cast<int64_t>(both.size()));
    engine->arm(0, {10}, 1);
    sched->submit(make_cached_request("seed60", both, {60}, 1));
    settle(*sched, *engine);
    // Evict seed60 from the 2-slot memory arena while keeping its disk copy,
    // and populate memory with the 44-token whole entry (cut at 40 + answer to 44).
    engine->arm(0, {10, 11, 12, kEos}, 8);
    sched->submit(make_cached_request("mem44", short_prompt, {40}, 8));
    settle(*sched, *engine);
    auto probe = both;
    probe.push_back(7777);
    const int64_t restores_before = sched->meters().disk_restores;
    engine->arm(0, {10}, 1);
    sched->submit(make_cached_request("probe_disk", probe, {60}, 1));
    settle(*sched, *engine);
    require(sched->meters().disk_restores > restores_before &&
                attach_slot_of(engine->op_stream(), "X:0:60@") >= 0,
            "a deeper disk cut beats a shallower memory whole entry: " + engine->op_stream());
  }
  // Case 2: memory holds a deeper whole entry (44) than disk's cut (20) -> memory whole entry wins.
  {
    auto [engine, sched] = make_disk_world();
    auto short_prompt = counted_prompt(41);
    engine->arm(0, {10}, 1);
    sched->submit(make_cached_request("seed20", short_prompt, {20}, 1));
    settle(*sched, *engine);
    // Evict seed20 from memory while keeping its disk copy, leaving mem44 in memory.
    engine->arm(0, {10, 11, 12, kEos}, 8);
    sched->submit(make_cached_request("mem44", short_prompt, {40}, 8));
    settle(*sched, *engine);
    auto probe = short_prompt;
    probe.insert(probe.end(), {10, 11, 12, kEos, 500, 501});
    const int64_t restores_before = sched->meters().disk_restores;
    engine->arm(0, {10}, 1);
    sched->submit(make_cached_request("probe_mem", probe, {20}, 1));
    settle(*sched, *engine);
    require(sched->meters().disk_restores == restores_before &&
                attach_slot_of(engine->op_stream(), "X:0:44@") >= 0,
            "a deeper memory whole entry beats a shallower disk cut: " + engine->op_stream());
  }
}

// ---- randomized workloads on a fake with the real pool's bookkeeping (2026-11-13) ----
namespace {
// Every arena slot's token ids and blocks, every open request's ids and
// blocks, the blocks by identity with reference counts. The fake refuses
// what the real engine would compute wrongly or could not hold: an attach
// whose tokens are not the slot's (the token AT an attach inside an entry
// included: the draft block's last row embeds it), a lookahead token that
// changed at an entry's own position, a snapshot past what the request has
// committed, a pool overdrawn.
class LedgerEngine : public FakeEngine {
 public:
  static constexpr int64_t kBlock = 4;
  LedgerEngine(int slots, int64_t blocks, int arena_slots, bool lookahead, int step_tokens,
               bool attach_within = true, int behind_rows = 0)
      : FakeEngine(slots, blocks, kBlock), total_(blocks), lookahead_(lookahead) {
    set_prefix_arena(arena_slots, /*align=*/1);
    set_attach_within(attach_within);
    set_step_tokens_max(step_tokens);
    set_snapshot_behind_rows(behind_rows);
    prefill_lookahead_ = lookahead;
  }
  int64_t behind_snapshots = 0;
  int64_t attaches = 0, within_attaches = 0;
  int64_t pool_blocks_in_use() const override { return in_use_; }
  int64_t prefix_mtp_position(int slot) const override {
    if (!lookahead_) return -1;
    const Snapshot& s = arena_.at(slot);
    return s.position - (s.next < 0);
  }

  int32_t prefill(int req, const std::vector<int64_t>& prompt) override {
    const int32_t token = FakeEngine::prefill(req, prompt);
    Row& row = rows_[req];  // opened by an attach, or fresh
    row.ids = prompt;
    row.prompt = static_cast<int64_t>(prompt.size());
    row.ids.push_back(token);
    grow(row, blocks_for_tokens(row.prompt), "a prompt's blocks");
    return token;
  }
  int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                         dgpp::sched::SchedulerEngine::PrefixPrefill* plan) override {
    require(rows_.count(req) == 0, "ledger: prefill on an open slot");
    if (plan->attach_slot >= 0) {
      require(arena_.count(plan->attach_slot) != 0, "ledger: attach from an empty arena slot");
      const Snapshot& s = arena_.at(plan->attach_slot);
      const int64_t p = plan->attach_position;
      require(p > 0 && p <= s.position && p < static_cast<int64_t>(prompt.size()),
              "ledger: attach at " + std::to_string(p) + " of a slot at " + std::to_string(s.position) +
                  " for a prompt of " + std::to_string(prompt.size()));
      require(std::equal(s.ids.begin(), s.ids.begin() + p, prompt.begin()),
              "ledger: an attach at " + std::to_string(p) + " whose tokens are not the slot's");
      if (p < s.position) {
        ++within_attaches;
        require(prompt[static_cast<size_t>(p)] == s.ids[static_cast<size_t>(p)],
                "ledger: the token at an attach inside an entry (" + std::to_string(p) + ") is not the entry's");
      } else if (s.next >= 0) {
        require(prompt[static_cast<size_t>(p)] == s.next, "ledger: the lookahead token at the entry's cut changed");
      }
      ++attaches;
      Row row;
      const bool catchup = lookahead_ && p == s.position && s.next < 0;
      for (int64_t i = 0; i < (p - catchup) / kBlock; ++i)
        row.blocks.push_back(share(s.blocks[static_cast<size_t>(i)]));
      if (p % kBlock != 0 || catchup) row.blocks.push_back(acquire("an attach's writable block"));
      rows_[req] = std::move(row);
    }
    const int32_t token = FakeEngine::prefill_cached(req, prompt, plan);
    if (plan->snap_taken) take(req, plan->snap_slot, plan->snap_position, /*consumed_next=*/true);
    if (plan->body_snap_taken) take(req, plan->body_snap_slot, plan->body_snap_position, /*consumed_next=*/true);
    if (plan->head_snap_taken) take(req, plan->head_snap_slot, plan->head_snap_position, /*consumed_next=*/true);
    if (plan->tools_snap_taken)
      take(req, plan->tools_snap_slot, plan->tools_snap_position, /*consumed_next=*/true);
    return token;
  }
  void reserve(int req, int64_t tokens) override {
    FakeEngine::reserve(req, tokens);
    grow(rows_.at(req), blocks_for_tokens(tokens), "a reservation");
  }
  std::vector<int32_t> step(int req) override {
    const bool armed = hop_armed_.count(req) != 0;
    const std::pair<int, int64_t> hop = armed ? hop_armed_.at(req) : std::pair<int, int64_t>{-1, 0};
    const std::vector<int32_t> out = FakeEngine::step(req);
    Row& row = rows_.at(req);
    row.ids.insert(row.ids.end(), out.begin(), out.end());
    const auto result = hop_results_.find(req);
    if (armed && result != hop_results_.end() && result->second.status == PrefixHopStatus::kStored)
      take(req, hop.first, hop.second, /*consumed_next=*/false);
    return out;
  }
  void prefix_snapshot(int req, int slot, int64_t position) override {
    FakeEngine::prefix_snapshot(req, slot, position);
    // A normal graph step embeds the pending token. Leave the snapshot
    // before the first step one row behind, as for a one-token completion.
    take(req, slot, position, /*consumed_next=*/position > rows_.at(req).prompt);
  }
  // Behind the position: the entry's tokens are the request's first
  // `position` (the ledger's row holds every token the steps returned, the
  // ones the scheduler dropped included, so a wrong position shows as an
  // attach whose tokens are not the slot's).
  bool prefix_snapshot_behind(int req, int slot, int64_t position, int rows_behind) override {
    drop(slot);
    if (!FakeEngine::prefix_snapshot_behind(req, slot, position, rows_behind)) return false;
    take(req, slot, position, /*consumed_next=*/false);
    ++behind_snapshots;
    return true;
  }
  void prefix_release(int slot) override {
    FakeEngine::prefix_release(slot);
    drop(slot);
  }
  void close(int req) override {
    FakeEngine::close(req);
    for (const int b : rows_.at(req).blocks) unref(b);
    rows_.erase(req);
  }
  bool idle() const { return rows_.empty(); }
  // Every block in use is one an arena slot or an open request holds.
  void audit() const {
    std::set<int> held;
    for (const auto& [req, row] : rows_) held.insert(row.blocks.begin(), row.blocks.end());
    for (const auto& [slot, s] : arena_) {
      held.insert(s.blocks.begin(), s.blocks.end());
      if (s.partial >= 0) held.insert(s.partial);
    }
    require(static_cast<int64_t>(held.size()) == in_use_ && in_use_ <= total_,
            "ledger: " + std::to_string(in_use_) + " blocks in use, " + std::to_string(held.size()) + " held");
  }

 private:
  struct Row {
    std::vector<int64_t> ids;  // the prompt, then every token returned
    std::vector<int> blocks;
    int64_t prompt = 0;
  };
  struct Snapshot {
    std::vector<int64_t> ids;
    std::vector<int> blocks;  // the whole blocks, by reference
    int partial = -1;         // its own copy
    int64_t position = 0;
    int64_t next = -1;        // the token the snapshot's draft row consumed
  };
  int acquire(const char* what) {
    require(in_use_ < total_, std::string("ledger: the pool is overdrawn by ") + what);
    ref_[next_] = 1;
    ++in_use_;
    return next_++;
  }
  int share(int b) {
    require(ref_.count(b) != 0, "ledger: sharing a block that is not live");
    ++ref_[b];
    return b;
  }
  void unref(int b) {
    if (--ref_.at(b) == 0) {
      ref_.erase(b);
      --in_use_;
    }
  }
  void grow(Row& row, int64_t blocks, const char* what) {
    while (static_cast<int64_t>(row.blocks.size()) < blocks) row.blocks.push_back(acquire(what));
  }
  void drop(int slot) {
    const auto it = arena_.find(slot);
    if (it == arena_.end()) return;
    for (const int b : it->second.blocks) unref(b);
    if (it->second.partial >= 0) unref(it->second.partial);
    arena_.erase(it);
  }
  void take(int req, int slot, int64_t position, bool consumed_next) {
    const Row& row = rows_.at(req);
    require(position > 0 && position < static_cast<int64_t>(row.ids.size()),
            "ledger: a snapshot at " + std::to_string(position) + " past the request's committed tokens");
    require(static_cast<int64_t>(row.blocks.size()) * kBlock >= position, "ledger: a snapshot past the request's blocks");
    drop(slot);
    Snapshot s;
    s.position = position;
    s.ids.assign(row.ids.begin(), row.ids.begin() + position);
    if (consumed_next && lookahead_) s.next = row.ids[static_cast<size_t>(position)];
    for (int64_t i = 0; i < position / kBlock; ++i) s.blocks.push_back(share(row.blocks[static_cast<size_t>(i)]));
    if (position % kBlock != 0) s.partial = acquire("a snapshot's copy of its partial block");
    arena_[slot] = std::move(s);
  }
  int64_t total_, in_use_ = 0;
  bool lookahead_;
  int next_ = 0;
  std::map<int, int> ref_;
  std::map<int, Row> rows_;
  std::map<int, Snapshot> arena_;
};
}  // namespace

DGPP_TEST(scheduler_prefixCache_rollingDraftChecksThePendingTokenAtAndBetweenCuts) {
  for (bool cut : {false, true}) {
    for (bool match : {false, true}) {
      LedgerEngine engine(1, 64, 6, /*lookahead=*/true, 1, /*attach_within=*/false);
      dgpp::sched::AdmissionPolicy policy;
      policy.prefix_partial_hits = true;
      Scheduler sched(&engine, {}, 0, policy);
      auto prompt = counted_prompt(17);
      engine.arm(0, {10, 11, 12, 13}, 4);
      sched.submit(make_cached_request("seed", prompt, {16}, 4));
      sched.run_to_completion();
      prompt.insert(prompt.end(), {10, 11, 12, match ? 13 : 14, 15});
      std::vector<int64_t> cuts{16};
      if (cut) cuts.push_back(20);
      engine.arm(0, {16}, 1);
      sched.submit(make_cached_request("follow", prompt, cuts, 1));
      sched.run_to_completion();
      require(sched.meters().prefix_tokens_saved == (match ? 20 : 16),
              "only the saved draft's pending token can resume at 20: " + engine.op_stream());
      engine.audit();
    }
  }
}

DGPP_TEST(scheduler_prefixCache_admissionChargesTheAlignedDraftCopy) {
  // The seed pins two blocks. The continuation reserves three, sharing
  // only the first, and needs one rolling block. At four we must evict.
  for (int blocks : {4, 5}) {
    LedgerEngine engine(1, blocks, 4, /*lookahead=*/true, 1, /*attach_within=*/false);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_partial_hits = true;
    Scheduler sched(&engine, {}, 0, policy);
    engine.arm(0, {10}, 1);
    sched.submit(make_cached_request("seed", counted_prompt(8), {}, 1));
    sched.run_to_completion();
    engine.arm(0, {11}, 1);
    sched.submit(make_cached_request("follow", counted_prompt(10), {}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_tokens_saved == (blocks == 4 ? 0 : 8),
            "only attach when the private draft block fits: " + engine.op_stream());
    engine.audit();
  }
}

DGPP_TEST(scheduler_prefixCache_rechecksCapacityAfterEvictingTheTools) {
  // Seven blocks for the request, two partial copies at 17 and 21, and one
  // rolling block. The tools share one full block, but the entry holding it
  // also occupies that block. Losing the attach raises the quote from 9 to 10.
  for (const int blocks : {9, 10}) {
    LedgerEngine engine(1, blocks, 6, /*lookahead=*/true, 1, /*attach_within=*/false);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_head_snapshots = true;
    Scheduler sched(&engine, {}, 0, policy);
    engine.arm(0, {10}, 1);
    auto warm = make_cached_request("warm", counted_prompt(6), {4}, 1);
    warm.head_boundary = 4;
    warm.prompt[5] += 100;
    sched.submit(warm);
    sched.run_to_completion();

    engine.arm(0, {11}, 1);
    auto next = make_cached_request("next", counted_prompt(25), {4, 17, 21}, 1);
    next.head_boundary = 17;
    sched.submit(next);
    sched.run_to_completion();
    engine.audit();
    require(engine.idle() && sched.find("next")->generated == std::vector<int64_t>{11},
            "the second request completes at either capacity");
    if (blocks == 9)
      require(engine.attaches == 0 && engine.pool_blocks_in_use() == 0,
              "after eviction the request fits without caching: " + engine.op_stream());
    else
      require(sched.meters().prefix_tokens_saved == 4 && sched.meters().prefix_head_snapshots == 1,
              "with room for both copies keep the tools and the new opening: " + engine.op_stream());
  }
}

DGPP_TEST(scheduler_prefixCache_randomWorkloadsNeverAttachPastTheSharedTokens) {
  // Prompts that share heads of random length with three long texts and with
  // each other (repeats, next turns over what was generated, edits), random
  // boundaries and openings, cancels and opt-outs, one to three slots, small arenas and
  // pools, one- and two-token steps, with and without the draft's lookahead.
  // The ledger refuses a wrong attach or an overdrawn pool. A replay makes
  // the same decisions, the key off attaches inside no entry, and over the
  // seeds the attaches inside entries save tokens.
  struct Outcome {
    std::string ops;
    uint64_t digest = 0;
    int64_t saved = 0, within = 0;
  };
  const auto run = [](uint32_t seed, bool partial) {
    std::mt19937 rng(seed), openings(seed + 1000000);
    const auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
    const int kSteps = 12, kPrompt = 120;
    const int slots = pick(1, 3);
    const bool lookahead = rng() % 2 != 0, two = rng() % 2 != 0;
    LedgerEngine engine(slots, slots * 40 + pick(0, 60), pick(3, 12), lookahead, two ? 2 : 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_partial_hits = partial;
    policy.prefix_head_snapshots = rng() % 2 != 0;
    policy.prefix_min_tokens = rng() % 2 != 0 ? 8 : 0;
    policy.prefill_sparse_cuts = seed % 3 != 0;
    Scheduler sched(&engine, {kEos}, 0, policy);
    int32_t token = 2000;
    for (int s = 0; s < slots; ++s)
      for (int e = 0; e < 40; ++e) {
        std::vector<std::vector<int32_t>> steps;
        const int eos_at = rng() % 3 == 0 ? pick(1, kSteps) : -1;
        for (int n = 0; n < kSteps + 2;) {
          std::vector<int32_t> batch;
          for (int i = two ? pick(1, 2) : 1; i > 0; --i) batch.push_back(++n == eos_at ? kEos : token++);
          steps.push_back(std::move(batch));
        }
        engine.arm_batches(s, token++, std::move(steps), kSteps + 4);
      }
    std::vector<std::vector<int64_t>> texts;
    for (int b = 0; b < 3; ++b) texts.push_back(counted_prompt(110, 100000 * (b + 1)));
    std::vector<std::pair<std::string, std::vector<int64_t>>> sent;
    int64_t fresh = 900000;
    for (int n = 0; n < 28; ++n) {
      std::vector<int64_t> prompt;
      const int kind = sent.empty() ? 0 : static_cast<int>(rng() % 10);
      if (kind < 5) {  // a text's head
        const auto& text = texts[rng() % texts.size()];
        prompt.assign(text.begin(), text.begin() + pick(0, 100));
      } else {  // an earlier prompt: again as it was, or with some of its answer
        const auto& [id, earlier] = sent[rng() % sent.size()];
        prompt = earlier;
        if (const Scheduler::Result* r = sched.find(id); kind >= 7 && r != nullptr && !r->generated.empty())
          prompt.insert(prompt.end(), r->generated.begin(),
                        r->generated.begin() + static_cast<long>(rng() % (r->generated.size() + 1)));
      }
      if (kind != 5 && kind != 6)  // its own tail, unless it is a repeat
        for (int i = pick(1, 16); i > 0; --i) prompt.push_back(fresh++);
      if (kind == 9 && prompt.size() > 8) prompt[rng() % prompt.size()] += 7;  // an edit somewhere
      if (prompt.size() > static_cast<size_t>(kPrompt)) prompt.resize(static_cast<size_t>(kPrompt));
      std::vector<int64_t> boundaries;
      for (int64_t b = pick(1, 12); b < static_cast<int64_t>(prompt.size()); b += pick(3, 40)) boundaries.push_back(b);
      const std::string id = "r" + std::to_string(n);
      auto request = make_cached_request(id, prompt, boundaries, pick(1, kSteps));
      if (rng() % 6 == 0) request.cancel_after = pick(1, request.max_steps);
      if (rng() % 12 == 0) request.no_cache = true;
      if (openings() % 2 == 0 && !boundaries.empty())  // it names its opening
        request.head_boundary = boundaries[openings() % boundaries.size()];
      sched.submit(request);
      sent.emplace_back(id, std::move(prompt));
      if (rng() % 3 != 0)
        for (int t = pick(1, 30); t > 0; --t) sched.tick();
    }
    sched.run_to_completion();
    for (const auto& [id, prompt] : sent) {
      const Scheduler::Result* r = sched.find(id);
      require(r != nullptr && (r->status == Scheduler::Result::Status::kDone ||
                               r->status == Scheduler::Result::Status::kCancelled),
              "every request retires: " + id);
    }
    require(engine.idle(), "every slot closed");
    engine.audit();
    const Scheduler::Meters m = sched.meters();
    require(partial || engine.within_attaches == 0, "the key off attaches inside no entry");
    require(m.prefix_partial_hits == engine.within_attaches && m.prefix_hits == engine.attaches,
            "the meters count the engine's attaches: " + std::to_string(m.prefix_hits) + "/" +
                std::to_string(m.prefix_partial_hits) + " against " + std::to_string(engine.attaches) + "/" +
                std::to_string(engine.within_attaches));
    return Outcome{engine.op_stream(), sched.prefix_digest(), m.prefix_tokens_saved, engine.within_attaches};
  };
  int64_t saved_on = 0, saved_off = 0, within = 0;
  for (uint32_t seed = 1; seed <= 400; ++seed) {
    try {
      const Outcome on = run(seed, true), again = run(seed, true), off = run(seed, false);
      require(on.ops == again.ops && on.digest == again.digest, "a replay makes other decisions");
      saved_on += on.saved;
      saved_off += off.saved;
      within += on.within;
    } catch (const std::exception& e) {
      throw std::runtime_error("seed " + std::to_string(seed) + ": " + e.what());
    }
  }
  require(within > 400 && saved_on > saved_off,
          "over the seeds the attaches inside entries save tokens: " + std::to_string(saved_on) + " against " +
              std::to_string(saved_off) + " with the key off, " + std::to_string(within) + " inside entries");
  std::printf("[ .. ] 400 random workloads: %lld tokens saved (%lld with the key off), %lld attaches inside entries\n",
              static_cast<long long>(saved_on), static_cast<long long>(saved_off), static_cast<long long>(within));
}

DGPP_TEST(scheduler_prefixCache_randomConversationsWhoseAnswersEndInsideSteps) {
  // Conversations on an engine that opens an entry at its own position only
  // (no attach inside one) and whose steps return one to four tokens: the
  // EOS falls anywhere in a step, with tokens behind it that the scheduler
  // drops. A next turn carries the earlier answer through its EOS (the
  // marker most templates write there, a boundary of the new prompt) and a new
  // tail. Beside them repeats, edits, cancels, opt-outs, capped answers,
  // one to three slots, small arenas and pools. The ledger holds every
  // token the steps returned, so a snapshot behind a step at the wrong
  // position shows as an attach whose tokens are not the slot's. A replay
  // makes the same decisions, the key off or an engine that declares no
  // rows takes no snapshot behind a step and decides exactly alike, and
  // over the seeds the snapshots behind steps save tokens.
  struct Outcome {
    std::string ops;
    uint64_t digest = 0;
    int64_t saved = 0, tails = 0, ended_inside = 0;
  };
  const auto run = [](uint32_t seed, bool key, bool declared) {
    std::mt19937 rng(seed);
    const auto pick = [&](int lo, int hi) { return lo + static_cast<int>(rng() % static_cast<uint32_t>(hi - lo + 1)); };
    const int kSteps = 12, kPrompt = 200;
    const int slots = pick(1, 3);
    const bool lookahead = rng() % 2 != 0;
    const int step_tokens = pick(1, 4);
    const bool marks_answers =
        seed % 2 != 0;             // else the template writes no marker behind an answer
    const int reach = pick(1, 3);  // the rows behind its position the engine reaches when it declares any
    LedgerEngine engine(slots, slots * 70 + pick(0, 60), pick(4, 12), lookahead, step_tokens, /*attach_within=*/false,
                        declared ? reach : 0);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefix_tail_snapshots = key;
    policy.prefix_partial_hits = rng() % 2 != 0;  // whole entries only
    policy.prefix_head_snapshots = rng() % 2 != 0;
    policy.prefix_min_tokens = rng() % 2 != 0 ? 8 : 0;
    policy.prefill_sparse_cuts = seed % 3 != 0;
    Scheduler sched(&engine, {kEos}, 0, policy);
    int32_t token = 2000;
    for (int s = 0; s < slots; ++s)
      for (int e = 0; e < 40; ++e) {
        std::vector<std::vector<int32_t>> steps;
        const int eos_at = rng() % 4 != 0 ? pick(1, kSteps) : -1;
        for (int n = 0; n < kSteps + 4;) {
          std::vector<int32_t> batch;
          for (int i = pick(1, step_tokens); i > 0; --i) batch.push_back(++n == eos_at ? kEos : token++);
          steps.push_back(std::move(batch));
        }
        engine.arm_batches(s, token++, std::move(steps), kSteps + 8);
      }
    struct Sent {
      std::string id;
      std::vector<int64_t> prompt;
      std::vector<int64_t> boundaries;
    };
    std::vector<std::vector<int64_t>> texts;
    for (int b = 0; b < 3; ++b) texts.push_back(counted_prompt(110, 100000 * (b + 1)));
    std::vector<Sent> sent;
    int64_t fresh = 900000;
    for (int n = 0; n < 30; ++n) {
      std::vector<int64_t> prompt, boundaries;
      const int kind = sent.empty() ? 0 : static_cast<int>(rng() % 10);
      if (kind < 3) {  // a new conversation on a text's head
        const auto& text = texts[rng() % texts.size()];
        prompt.assign(text.begin(), text.begin() + pick(0, 100));
        for (int64_t b = pick(1, 12); b < static_cast<int64_t>(prompt.size()); b += pick(3, 40)) boundaries.push_back(b);
      } else {  // an earlier request: again as it was, or its next turn
        const Sent& earlier = sent[rng() % sent.size()];
        prompt = earlier.prompt;
        boundaries = earlier.boundaries;
        const Scheduler::Result* r = sched.find(earlier.id);
        if (kind >= 5 && r != nullptr && !r->generated.empty()) {
          // The answer as a template writes it back: its tokens, then the
          // turn's end where the EOS stood (a capped answer gets one too), on
          // half the seeds without a cut there.
          // Now and then the client returns only a part of it.
          size_t take = r->generated.size();
          if (rng() % 8 == 0) take = rng() % (r->generated.size() + 1);
          prompt.insert(prompt.end(), r->generated.begin(), r->generated.begin() + static_cast<long>(take));
          if (take == r->generated.size()) {
            if (prompt.back() != kEos) prompt.push_back(kEos);
            if (marks_answers) boundaries.push_back(static_cast<int64_t>(prompt.size()) - 1);
          }
        }
      }
      if (kind != 3 && kind != 4)  // its own tail, unless it is a repeat
        for (int i = pick(1, 16); i > 0; --i) prompt.push_back(fresh++);
      if (kind == 9 && prompt.size() > 8) prompt[rng() % prompt.size()] += 7;  // an edit somewhere
      if (prompt.size() > static_cast<size_t>(kPrompt)) prompt.resize(static_cast<size_t>(kPrompt));
      while (!boundaries.empty() && boundaries.back() >= static_cast<int64_t>(prompt.size())) boundaries.pop_back();
      const std::string id = "r" + std::to_string(n);
      auto request = make_cached_request(id, prompt, boundaries, pick(1, kSteps));
      if (rng() % 8 == 0) request.cancel_after = pick(1, request.max_steps);
      if (rng() % 14 == 0) request.no_cache = true;
      sched.submit(request);
      sent.push_back({id, std::move(prompt), std::move(boundaries)});
      if (rng() % 4 != 0)
        for (int t = pick(1, 40); t > 0; --t) sched.tick();
    }
    sched.run_to_completion();
    for (const Sent& one : sent) {
      const Scheduler::Result* r = sched.find(one.id);
      require(r != nullptr && (r->status == Scheduler::Result::Status::kDone ||
                               r->status == Scheduler::Result::Status::kCancelled),
              "every request retires: " + one.id);
    }
    require(engine.idle(), "every slot closed");
    engine.audit();
    const Scheduler::Meters m = sched.meters();
    require(engine.within_attaches == 0 && m.prefix_partial_hits == 0, "nothing opens inside an entry");
    require(m.prefix_hits == engine.attaches, "the meters count the engine's attaches");
    require(m.prefix_tails == engine.behind_snapshots, "the meters count the snapshots behind steps");
    require((key && declared) || engine.behind_snapshots == 0,
            "the key off, or an engine that declares no rows, takes no snapshot behind a step");
    return Outcome{engine.op_stream(), sched.prefix_digest(), m.prefix_tokens_saved, m.prefix_tails, 0};
  };
  int64_t saved_on = 0, saved_off = 0, tails = 0;
  for (uint32_t seed = 1; seed <= 400; ++seed) {
    try {
      const Outcome on = run(seed, true, true), again = run(seed, true, true);
      const Outcome off = run(seed, false, true), undeclared = run(seed, true, false);
      require(on.ops == again.ops && on.digest == again.digest, "a replay makes other decisions");
      require(off.ops == undeclared.ops && off.digest == undeclared.digest,
              "the key without the engine's rows decides like the key off");
      saved_on += on.saved;
      saved_off += off.saved;
      tails += on.tails;
    } catch (const std::exception& e) {
      throw std::runtime_error("seed " + std::to_string(seed) + ": " + e.what());
    }
  }
  require(tails > 300 && saved_on > saved_off,
          "over the seeds the snapshots behind steps save tokens: " + std::to_string(saved_on) + " against " +
              std::to_string(saved_off) + " with the key off, " + std::to_string(tails) + " snapshots behind steps");
  std::printf("[ .. ] 400 random conversations: %lld tokens saved (%lld with the key off), %lld snapshots behind steps\n",
              static_cast<long long>(saved_on), static_cast<long long>(saved_off), static_cast<long long>(tails));
}

int main() {
  dgpp::set_log_level_from_env("DGPP_LOG_LEVEL");
  return dgpp::test::run_all();
}

DGPP_TEST(scheduler_images_bypass_token_cache_and_grouping) {
  class ImageEngine : public GroupFakeEngine {
   public:
    ImageEngine() : GroupFakeEngine(2, 100, 4, 32, 64) {}
    int calls = 0;
    bool supports_images() const override { return true; }
    int32_t prefill_images(int req, const std::vector<int64_t>& p,
                           const std::vector<dgpp::ImageInput>& images) override {
      require(images.size() == 1 && images[0].rgb[0] == 123, "image reaches prefill intact");
      ++calls;
      return FakeEngine::prefill(req, p);
    }
  } engine;
  engine.set_prefix_arena(4, 1, 2);
  engine.arm(0, {10}, 1);
  engine.arm(0, {11}, 1);
  Scheduler sched(&engine, {});
  SchedulerRequest r;
  r.id = "image-one";
  r.prompt = {1, 2, 3, 4, 5, 6};
  r.images.push_back({1, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 123)});
  sched.submit(r);
  r.id = "image-two";
  sched.submit(r);
  while (sched.tick()) {
  }
  require(engine.calls == 2, "both images take their own prefill");
  require(engine.op_stream().find("PG:") == std::string::npos,
          "images excluded from grouped text prefill");
  require(engine.op_stream().find("N:") == std::string::npos &&
              engine.op_stream().find("X:") == std::string::npos &&
              engine.op_stream().find("RS:") == std::string::npos,
          "no image state stored or attached in token-only cache");
  FakeEngine text(1, 100, 4);
  Scheduler text_sched(&text, {});
  bool threw = false;
  try {
    text_sched.submit(r);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "text engine cannot silently discard image data");
}

DGPP_TEST(prefix_cache_image_identity_and_partial_prefixes) {
  using Cache = dgpp::sched::PrefixCache;
  Cache cache({8, 1, 4});
  const std::vector<int64_t> ids(24, 154854);
  std::vector<dgpp::ImageInput> images{{8, 2, 28, 56, std::vector<uint8_t>(28 * 56 * 3, 123)}};
  auto red = cache.image_keys(images);
  const auto hash = [&](int64_t n, const Cache::Images& keys) {
    return Cache::with_images(Cache::hash_prefix(ids.data(), n), n, keys);
  };
  const int before = cache.insert(ids.data(), 4, cache.take_free_slot(), 1, red);
  const int at = cache.insert(ids.data(), 8, cache.take_free_slot(), 2, red);
  const int inside = cache.insert(ids.data(), 9, cache.take_free_slot(), 3, red);
  const int after = cache.insert(ids.data(), 16, cache.take_free_slot(), 4, red);
  auto repeated = cache.image_keys(images);
  require(repeated[0].input == red[0].input, "repeated pixels share immutable storage");
  require(cache.lookup(ids, {4, 8, 9, 16}, {hash(4, red), hash(8, red), hash(9, red), hash(16, red)},
                       repeated) == after, "identical image attaches after its span");
  require(cache.find_exact(ids.data(), 4, hash(4, {})) == before, "text before image is reusable");
  require(cache.find_exact(ids.data(), 8, hash(8, {})) < 0, "MTP lookahead at image start is keyed");
  require(cache.find_exact(ids.data(), 9, hash(9, repeated), repeated) == inside,
          "a snapshot inside an image retains its whole identity");
  require(cache.find_exact(ids.data(), 8, hash(8, repeated), repeated) == at, "image-start hit");
  require(cache.whole(ids, repeated).entry == after, "a whole entry holds the same image");
  require(cache.whole(ids).entry == before, "a whole entry with an image needs the image");
  // An image starting at the entry's exact position participates in whole() identity.
  const std::vector<int64_t> to_nine(ids.begin(), ids.begin() + 9);
  require(cache.whole(to_nine, repeated).entry == at,
          "a whole entry ending at an image start matches with the same image");
  require(cache.whole(to_nine).entry == before,
          "a whole entry ending at an image start misses without the image");
  const int plain_at = cache.insert(ids.data(), 8, cache.take_free_slot(), 5, {});
  require(plain_at >= 0, "text-only entry at image start is distinct");
  require(cache.whole(to_nine).entry == plain_at,
          "a prompt without an image matches the text-only entry at 8");
  require(cache.whole(to_nine, repeated).entry == at,
          "a prompt with an image at 8 matches the image entry, not the text-only entry");
  images[0].rgb.back() ^= 1;
  auto changed = cache.image_keys(images);
  require(cache.lookup(ids, {4, 8, 9, 16}, {hash(4, changed), hash(8, changed), hash(9, changed), hash(16, changed)},
                       changed) == before, "changed pixels reuse only the earlier text prefix");
  require(cache.whole(ids, changed).entry == before,
          "changed pixels at an entry's end are not the entry's");
  // Deliberately collide the image hashes: byte comparison must still refuse.
  changed[0].hash = red[0].hash;
  require(cache.find_exact(ids.data(), 16, hash(16, changed), changed) < 0,
          "image hash collisions cannot produce a cache hit");
  require(cache.whole(ids, changed).entry == before,
          "image hash collisions cannot produce a whole-entry hit");
  images[0].rgb.back() ^= 1;
  std::swap(images[0].width, images[0].height);
  auto reshaped = cache.image_keys(images);
  require(cache.find_exact(ids.data(), 16, hash(16, reshaped), reshaped) < 0,
          "identical RGB bytes with changed geometry must miss");
  images = {*red[0].input};
  images.push_back({20, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 45)});
  auto appended = cache.image_keys(images);
  require(cache.find_exact(ids.data(), 16, hash(16, appended), appended) == after,
          "a new suffix image preserves the cached prefix");
  images[0].offset = 7;
  auto moved = cache.image_keys(images);
  require(cache.find_exact(ids.data(), 16, hash(16, moved), moved) < 0,
          "image position participates in identity");
  require(cache.nearest(ids, moved).common == 7, "miss diagnostics account for image changes");
  const int occupied = cache.take_free_slot();
  require(cache.insert(ids.data(), 16, occupied, 5, repeated) < 0, "same image entry deduplicates");
  cache.give_back_slot(occupied);
  for (int i = 0; i < 5; ++i) require(cache.evict_lru() >= 0, "image entries remain evictable");
  require(cache.live_entries() == 0 && red[0].input->rgb.back() == 123,
          "eviction releases entries without invalidating a request's image key");
}

DGPP_TEST(prefix_cache_image_content_region_is_part_of_the_identity) {
  using Cache = dgpp::sched::PrefixCache;
  Cache cache({8, 1, 4});
  const std::vector<int64_t> ids(24, 200054);
  // An Inkling canvas: 53 x 31 pixels of content on 80 x 40.
  dgpp::ImageInput padded;
  padded.offset = 8;
  padded.tokens = 2;
  padded.width = 80;
  padded.height = 40;
  padded.grid = dgpp::kInklingImageGrid;
  padded.rgb.assign(80 * 40 * 3, 123);
  padded.valid_width = 53;
  padded.valid_height = 31;
  std::vector<dgpp::ImageInput> images{padded};
  const auto keys = cache.image_keys(images);
  const auto hash = [&](int64_t n, const Cache::Images& with) {
    return Cache::with_images(Cache::hash_prefix(ids.data(), n), n, with);
  };
  const int after = cache.insert(ids.data(), 16, cache.take_free_slot(), 1, keys);
  const auto repeated = cache.image_keys(images);
  require(repeated[0].input == keys[0].input && cache.find_exact(ids.data(), 16, hash(16, repeated), repeated) == after,
          "an identical padded image attaches");
  // The same canvas bytes with the content ending elsewhere, or with no
  // padding at all, are other inputs to the tower.
  images[0].valid_width = 54;
  auto wider = cache.image_keys(images);
  require(wider[0].hash != keys[0].hash && cache.find_exact(ids.data(), 16, hash(16, wider), wider) < 0,
          "the content region participates in the image key");
  images[0].valid_width = images[0].valid_height = 0;
  const auto whole = cache.image_keys(images);
  require(whole[0].hash != keys[0].hash && cache.find_exact(ids.data(), 16, hash(16, whole), whole) < 0,
          "a canvas read whole is not the padded image");
  // A forced hash collision: the comparison of the regions still refuses.
  wider[0].hash = keys[0].hash;
  require(cache.find_exact(ids.data(), 16, hash(16, wider), wider) < 0,
          "a hash collision cannot attach another content region");
}

DGPP_TEST(prefix_cache_video_future_frames_key_every_segment_token) {
  using Cache = dgpp::sched::PrefixCache;
  Cache cache({8, 1, 4});
  const std::vector<int64_t> ids(40, 200026);
  std::vector<dgpp::ImageInput> segments{
      {8, 8, 56, 56, std::vector<uint8_t>(56 * 56 * 3 * 4, 123), 28, 4, {8, 24}}};
  const auto original = cache.image_keys(segments);
  const auto hash = [&](const Cache::Images& keys) {
    return Cache::with_images(Cache::hash_prefix(ids.data(), 9), 9, keys);
  };
  const int entry = cache.insert(ids.data(), 9, cache.take_free_slot(), 1, original);
  require(cache.find_exact(ids.data(), 9, hash(original), original) == entry,
          "snapshot within first video span can attach");
  segments[0].rgb.back() ^= 1;
  auto changed = cache.image_keys(segments);
  require(cache.find_exact(ids.data(), 9, hash(changed), changed) < 0,
          "future video frames change the first span's cache identity");
  changed[0].hash = original[0].hash;
  require(cache.find_exact(ids.data(), 9, hash(changed), changed) < 0,
          "video pixel comparison guards a hash collision");
  segments[0].rgb.back() ^= 1;
  segments[0].frame_offsets[1] = 25;
  changed = cache.image_keys(segments);
  require(cache.find_exact(ids.data(), 9, hash(changed), changed) < 0,
          "video span layout participates in cache identity");
}

DGPP_TEST(scheduler_images_reuse_prefill_and_generated_continuations) {
  class CachedImages : public FakeEngine {
   public:
    CachedImages() : FakeEngine(1, 1000, 4) {}
    bool supports_images() const override { return true; }
    bool supports_image_prefix_cache() const override { return true; }
    std::vector<int64_t> attaches;
    int32_t prefill_cached(int req, const std::vector<int64_t>& prompt, PrefixPrefill* plan) override {
      require(plan->images && plan->images->size() == 1, "cached prefill receives image embeddings' inputs");
      attaches.push_back(plan->attach_position);
      return FakeEngine::prefill_cached(req, prompt, plan);
    }
  } engine;
  engine.set_prefix_arena(12, 4, 2048);
  for (int i = 0; i < 4; ++i) engine.arm(0, {30, 31, 32, 33}, 4);
  Scheduler sched(&engine, {});
  auto first = make_cached_request("image-first", counted_prompt(21), {5, 13}, 4);
  first.images.push_back({2, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 123)});
  sched.submit(first);
  while (sched.tick()) {}
  auto next = first;
  next.id = "image-continuation";
  next.prompt.insert(next.prompt.end(), {30, 31, 32, 33, 40, 41});
  next.boundaries.push_back(25);
  sched.submit(next);
  while (sched.tick()) {}
  require(engine.attaches == std::vector<int64_t>({0, 24}),
          "generated continuation survives retirement and attaches on the next turn");
  next.id = "image-changed";
  next.images[0].rgb[0] = 45;
  sched.submit(next);
  while (sched.tick()) {}
  require(engine.attaches.back() == 0, "same token ids with different pixels cannot attach");
  first.id = "image-repeated";
  sched.submit(first);
  while (sched.tick()) {}
  require(engine.attaches.back() == 12, "the earlier image's snapshot remains reusable");
}

DGPP_TEST(prefix_cache_image_byte_budget_shares_identity_and_preserves_entries) {
  using Cache = dgpp::sched::PrefixCache;
  Cache::Config config;
  config.slots = 4;
  config.image_bytes = 28 * 28 * 3;
  Cache cache(config);
  std::vector<int64_t> tokens(12, 7);
  std::vector<dgpp::ImageInput> images{{1, 1, 28, 28, std::vector<uint8_t>(config.image_bytes, 123)}};
  const auto first = cache.image_keys(images);
  const int a = cache.insert(tokens.data(), 4, cache.take_free_slot(), 1, first);
  require(a >= 0, "first image fits byte budget");
  cache.attach(a, 2);
  const auto repeat = cache.image_keys(images);
  require(first[0].input == repeat[0].input, "shared image identity");
  const int b = cache.insert(tokens.data(), 8, cache.take_free_slot(), 3, repeat);
  require(b >= 0 && cache.image_bytes() == config.image_bytes, "second prefix does not double count pixels");
  images[0].rgb[0] ^= 1;
  const auto changed = cache.image_keys(images);
  const int spare = cache.take_free_slot();
  require(cache.insert(tokens.data(), 12, spare, 4, changed) < 0, "new pixels exceed the byte budget");
  cache.give_back_slot(spare);
  require(cache.entry(a).live && cache.entry(b).live && cache.entry(a).attached == 1,
          "image storage pressure preserves existing and attached prefixes");
  require(cache.stats().skipped_image_bytes == 1, "image storage pressure is observable");
  require(cache.evict_lru() >= 0 && cache.image_bytes() == config.image_bytes,
          "shared pixels stay while an entry references them");
  cache.detach(a);
  require(cache.evict_lru() >= 0 && cache.image_bytes() == 0, "last eviction releases image identity");
}

DGPP_TEST(scheduler_multiAdmission_admitsFittingOneShotsInOneTick) {
  // GIVEN two queued image requests (images never group) and one slot each
  // on a 2-slot engine with a positive prefill budget:
  class ImageMultiEngine : public GroupFakeEngine {
   public:
    ImageMultiEngine() : GroupFakeEngine(2, 100, 4, 32, 64) {}
    int calls = 0;
    bool supports_images() const override { return true; }
    int64_t prefill_chunk_alignment() const override { return 2; }
    int64_t prefill_chunk_limit() const override { return 64; }
    int32_t prefill_images(int req, const std::vector<int64_t>& p,
                           const std::vector<dgpp::ImageInput>& images) override {
      require(images.size() == 1, "one image reaches each admission");
      ++calls;
      return FakeEngine::prefill(req, p);
    }
  } engine;
  engine.arm(0, {10, 11}, 2);
  engine.arm(1, {20, 21}, 2);
  engine.arm(0, {30, 31}, 2);  // the deferred third prompt reuses the lowest free slot
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 64;
  Scheduler sched(&engine, {}, 0, policy);
  auto image_request = [](const std::string& id) {
    SchedulerRequest r = make_request(id, 6, 2);
    r.images.push_back({1, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 123)});
    return r;
  };
  sched.submit(image_request("a"));
  sched.submit(image_request("b"));
  sched.submit(image_request("c"));

  // WHEN one tick runs,
  sched.tick();

  // THEN both fitting one-shots admitted in that tick (never grouped), and
  // the third deferred for lack of a free slot:
  require(engine.calls == 2, "both fitting one-shots prefill in the first tick");
  require(engine.op_stream().find("PG:") == std::string::npos, "images never group");
  require(sched.meters().prompts_prefilled == 2, "two admissions in one tick");
  require(sched.meters().queued == 1, "the slotless third request waits");

  // WHEN the run completes,
  sched.run_to_completion();

  // THEN all three transcripts are intact and the deferred request reused
  // slot 0:
  require(sched.results().size() == 3, "three results");
  require(ids_joined(sched.results()[0].generated) == "10,11", "a ids");
  require(ids_joined(sched.results()[1].generated) == "20,21", "b ids");
  require(ids_joined(sched.results()[2].generated) == "30,31", "c ids");
  require(sched.meters().pool_blocks_in_use == 0, "no reservation leak");
}

DGPP_TEST(scheduler_fairShare_interleavesConcurrentChunkedPrefills) {
  // GIVEN two over-budget prompts (11 and 9 tokens, budget 4) on a 2-slot
  // chunked engine:
  ChunkFakeEngine engine;
  engine.arm(0, {10, 11}, 2);
  engine.arm(1, {20, 21}, 2);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("long-a", 11, 2));
  sched.submit(make_request("long-b", 9, 2));

  // WHEN the first tick runs, the head begins with the full tick budget
  // (chunked read-ins stay one at a time);
  sched.tick();
  require(sched.meters().prefilling == 1 && sched.meters().prompt_tokens_computed == 4,
          "first tick begins one chunked prefill with the full budget");

  // WHEN the second tick runs, the second read-in begins and both advance
  // on equal shares;
  sched.tick();
  require(sched.meters().prefilling == 2 && sched.meters().prompt_tokens_computed == 8,
          "second tick interleaves: both prefills advance 2+2");

  // WHEN the run completes,
  sched.run_to_completion();

  // THEN both transcripts are intact, every token counted once, and nothing
  // leaks:
  require(sched.find("long-a")->generated == std::vector<int64_t>({10, 11}), "a transcript");
  require(sched.find("long-b")->generated == std::vector<int64_t>({20, 21}), "b transcript");
  require(sched.meters().prompt_tokens_computed == 20, "no double counting");
  require(sched.meters().pool_blocks_in_use == 0, "no reservation leak");
}

DGPP_TEST(scheduler_multiAdmission_stops_groups_at_exhausted_budget) {
  for (const int budget : {0, 4}) for (const int steps : {1, 3}) {
    struct Engine : GroupFakeEngine {
      Engine() : GroupFakeEngine(4, 100, 2, 16, 32) {}
      int64_t prefill_chunk_alignment() const override { return 2; }
      int64_t prefill_chunk_limit() const override { return 16; }
    } engine;
    for (int slot = 0; slot < 4; ++slot)
      for (int episode = 0; episode < 4; ++episode)
        engine.arm(slot, steps == 1 ? std::vector<int32_t>{10} : std::vector<int32_t>{10, 11, 12}, steps);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = budget;
    Scheduler sched(&engine, {}, 0, policy);
    for (int i = 0; i < 4; ++i) sched.submit(make_request("r" + std::to_string(i), 2, steps));
    sched.tick();
    require(sched.meters().prompts_prefilled == (budget == 0 ? 4 : 2),
            "only the first fitting group admits; zero budget retains a full group");
    while (sched.has_pending()) {
      const auto before = sched.meters().prompt_tokens_computed;
      sched.tick();
      require(budget == 0 || sched.meters().prompt_tokens_computed - before <= budget,
              "group admissions respect every tick's cap even when slots retire immediately");
    }
    for (const auto& result : sched.results())
      require(result.steps_done == steps && result.generated.front() == 10, "all group transcripts complete");
    require(sched.meters().prompt_tokens_computed == 8 && sched.meters().pool_blocks_in_use == 0,
            "all prompts counted once and reservations released");
  }
}

DGPP_TEST(scheduler_multiAdmission_defers_chunked_start_after_one_shot) {
  for (const int short_length : {2, 4}) {
    ChunkFakeEngine engine;
    engine.arm(0, {10, 11, 12}, 3);
    engine.arm(1, {20, 21, 22}, 3);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("short", short_length, 3));
    sched.submit(make_request("long", 11, 3));
    sched.tick();
    require(sched.meters().prompt_tokens_computed == short_length && sched.meters().prefilling == 0,
            "a chunked start waits even when a one-shot leaves a partial budget");
    while (sched.has_pending()) {
      const auto before = sched.meters().prompt_tokens_computed;
      sched.tick();
      require(sched.meters().prompt_tokens_computed - before <= 4, "every tick respects the prefill cap");
    }
    require(sched.find("short")->generated == std::vector<int64_t>({10, 11, 12}) &&
                sched.find("long")->generated == std::vector<int64_t>({20, 21, 22}), "both transcripts intact");
    require(sched.meters().pool_blocks_in_use == 0, "no reservation leak");
  }
}

DGPP_TEST(scheduler_multiAdmission_oversized_images_keep_one_monolithic_prefill_per_tick) {
  for (const bool leading_text : {false, true}) {
    struct Engine : ChunkFakeEngine {
      int calls = 0;
      int max_concurrent_requests() const override { return 3; }
      int decode_batch_capacity() const override { return 3; }
      bool supports_images() const override { return true; }
      int32_t prefill_images(int req, const std::vector<int64_t>& prompt,
                            const std::vector<dgpp::ImageInput>& images) override {
        require(images.size() == 1 && images[0].rgb[0] == 123, "image input intact");
        ++calls;
        return FakeEngine::prefill(req, prompt);
      }
    } engine;
    if (leading_text) engine.arm(0, {10, 11, 12, 13, 14, 15, 16, 17}, 8);
    for (int i = 0; i < 2; ++i) engine.arm(i + leading_text, {20, 21, 22}, 3);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4;
    Scheduler sched(&engine, {}, 0, policy);
    if (leading_text) sched.submit(make_request("text", 2, 8));
    for (int i = 0; i < 2; ++i) {
      auto request = make_request("image" + std::to_string(i), 6, 3);
      request.images.push_back({1, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 123)});
      sched.submit(request);
    }
    if (leading_text) {
      sched.tick();
      require(engine.calls == 0, "oversized image waits after partial text prefill work");
    }
    for (int i = 1; i <= 2; ++i) {
      const auto before = sched.meters().prompt_tokens_computed;
      sched.tick();
      require(engine.calls == i && sched.meters().prompt_tokens_computed - before == 6,
              "one oversized image admits as the tick's only prefill work");
    }
    sched.run_to_completion();
    for (int i = 0; i < 2; ++i)
      require(sched.find("image" + std::to_string(i))->generated == std::vector<int64_t>({20, 21, 22}),
              "monolithic image transcript intact");
    require(sched.meters().pool_blocks_in_use == 0, "image reservations released");
  }
}

DGPP_TEST(scheduler_multiAdmission_no_group_after_inflight_exhausts_budget) {
  struct Engine : ChunkFakeEngine {
    int max_concurrent_requests() const override { return 4; }
    int decode_batch_capacity() const override { return 4; }
  } engine;
  engine.arm(0, {10, 11, 12}, 3);
  engine.arm(1, {20, 21, 22}, 3);
  engine.arm(2, {30, 31, 32}, 3);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 4;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("long", 15, 3));
  sched.tick();
  sched.submit(make_request("short-a", 2, 3));
  sched.submit(make_request("short-b", 2, 3));
  const auto before = sched.meters().prompt_tokens_computed;
  sched.tick();
  require(sched.meters().prompt_tokens_computed - before == 4 && sched.meters().queued == 1,
          "one short reader joins fair shares; zero leftover cannot admit the remaining group");
  sched.run_to_completion();
  require(sched.find("short-a")->generated == std::vector<int64_t>({20, 21, 22}) &&
              sched.find("short-b")->generated == std::vector<int64_t>({30, 31, 32}), "deferred group transcripts");
  require(sched.meters().prompt_tokens_computed == 19 && sched.meters().pool_blocks_in_use == 0,
          "inflight and grouped work complete without leaks");
}

// Record the allocated shares as well as computed tails: unused tail capacity
// must not silently turn into a second prefill budget.
class AdmissionFairEngine : public ChunkFakeEngine {
 public:
  explicit AdmissionFairEngine(int64_t blocks = 1000, int slots = 4)
      : ChunkFakeEngine(blocks, slots) {}
  int decode_batch_capacity() const override { return max_concurrent_requests(); }
  int64_t prefill_chunk_alignment() const override { return 4; }
  int64_t prefill_chunk_limit() const override { return 2048; }
  std::vector<int> begins;
  std::map<int, int64_t> advanced, reserved;
  std::map<int, int> decoded;
  int64_t allocated = 0;
  int fail_slot = -1;
  std::vector<int32_t> step(int req) override {
    ++decoded[req];
    return ChunkFakeEngine::step(req);
  }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t tokens, int64_t budget,
                     const PrefixPrefill& plan) override {
    begins.push_back(req);
    reserved[req] = tokens;
    ChunkFakeEngine::begin_prefill(req, prompt, tokens, budget, plan);
  }
  PrefillProgress advance_prefill(int req, int64_t budget) override {
    require(budget >= 4 && budget % 4 == 0, "supported aligned share");
    allocated += budget;
    if (req == fail_slot) throw std::runtime_error("injected joined-prefill failure");
    auto progress = ChunkFakeEngine::advance_prefill(req, budget);
    advanced[req] += progress.computed_tokens;
    return progress;
  }
  void reset_tick() {
    begins.clear();
    advanced.clear();
    allocated = 0;
  }
};

DGPP_TEST(scheduler_group_advance_late_short_reader_is_not_held_for_an_older_reader) {
  struct GroupEngine : AdmissionFairEngine {
    bool prefill_group_advance() const override { return true; }
    bool prefill_budget_per_reader() const override { return false; }
  };
  for (const bool incumbent : {false, true}) {
    GroupEngine engine;
    const int long_slot = incumbent ? 1 : 0;
    const int short_slot = long_slot + 1;
    if (incumbent) engine.arm(0, std::vector<int32_t>(16, 10), 16);
    engine.arm(long_slot, {20, 21, 22}, 3);
    engine.arm(short_slot, {30, 31, 32}, 3);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = policy.prefill_idle_budget_tokens = 32;
    Scheduler sched(&engine, {}, 0, policy);
    RecordingObserver observer;
    sched.set_observer(&observer);
    if (incumbent) {
      sched.submit(make_request("decoder", 1, 16));
      sched.tick();
    }
    sched.submit(make_request("long", 95, 3));
    sched.tick();
    // The older reader has 63 tokens left. Together with the new one-token
    // reader this is exactly two budgets, but they did not begin together.
    // Leveling their remainders would give the new reader no work this tick.
    sched.submit(make_request("short", 1, 3));
    engine.reset_tick();
    const auto computed = sched.meters().prompt_tokens_computed;
    sched.tick();
    require(count_kind(observer, "tok", "short") >= 1 && count_kind(observer, "tok", "long") == 0,
            "a later short reader must produce output before the older reader finishes");
    require(engine.allocated == 32 && engine.advanced.at(long_slot) == 28 &&
                engine.advanced.at(short_slot) == 1 &&
                sched.meters().prompt_tokens_computed - computed == 29,
            "the late short tail receives one aligned unit and donates the rest within the cap");
    sched.run_to_completion();
    require(sched.find("long")->generated == std::vector<int64_t>({20, 21, 22}) &&
                sched.find("short")->generated == std::vector<int64_t>({30, 31, 32}) &&
                engine.pool_blocks_in_use() == 0,
            "late grouped admission preserves transcripts and releases reservations");
  }
}

DGPP_TEST(scheduler_mixed_prefill_decodes_each_live_request_once_per_tick) {
  struct MixedEngine : AdmissionFairEngine {
    std::map<int, int> tick_steps;
    int mixed = 0, completed_while_mixed = 0;
    bool can_mix_prefill(int, const std::vector<int>& reqs) const override { return !reqs.empty(); }
    std::vector<int32_t> step(int req) override {
      require(++tick_steps[req] == 1, "a request decoded twice in one scheduler quantum");
      return AdmissionFairEngine::step(req);
    }
    MixedProgress advance_prefill_and_step(int req, int64_t budget, const std::vector<int>& reqs) override {
      ++mixed;
      MixedProgress result;
      result.prefill = advance_prefill(req, budget);
      completed_while_mixed += result.prefill.first_token >= 0;
      result.decoded = step_batch(reqs);
      return result;
    }
  } engine;
  engine.arm(0, std::vector<int32_t>(32, 10), 32);
  engine.arm(1, std::vector<int32_t>(4, 20), 4);
  engine.arm(2, std::vector<int32_t>(4, 30), 4);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 32;
  Scheduler sched(&engine, {}, 0, policy);
  const auto tick = [&] {
    engine.tick_steps.clear();
    const auto before = sched.meters().prompt_tokens_computed;
    sched.tick();
    require(sched.meters().prompt_tokens_computed - before <= 32, "mixed walk exceeds the prefill cap");
  };
  sched.submit(make_request("decoder", 5, 32));
  tick();
  sched.submit(make_request("long", 95, 4));
  tick();
  sched.submit(make_request("short", 5, 4));
  tick();
  require(sched.meters().prefilling == 1 && sched.meters().queued == 0,
          "short request produces its first token during the long prefill");
  while (sched.has_pending()) tick();
  require(engine.mixed > 0 && engine.completed_while_mixed > 0, "exercise completion during a mixed pass");
  require(sched.meters().mixed_steps == engine.mixed &&
              sched.meters().mixed_ms <= sched.meters().prefill_ms &&
              sched.meters().mixed_ms <= sched.meters().step_ms,
          "mixed time is exposed as the overlap of prefill and decode time");
  require(sched.find("decoder")->generated == std::vector<int64_t>(32, 10) &&
              sched.find("long")->generated == std::vector<int64_t>(4, 20) &&
              sched.find("short")->generated == std::vector<int64_t>(4, 30), "mixed transcripts");
  require(sched.meters().prompt_tokens_computed == 105 && engine.pool_blocks_in_use() == 0,
          "mixed requests finish all work and release reservations");
}

DGPP_TEST(scheduler_mixed_group_shares_one_decode_step_and_preserves_all_prefills) {
  struct MixedEngine : AdmissionFairEngine {
    std::map<int, int> tick_steps;
    int mixed_groups = 0;
    bool prefill_group_advance() const override { return true; }
    bool prefill_budget_per_reader() const override { return false; }
    bool can_mix_prefill_group(const std::vector<int>& readers, const std::vector<int>& decoders) const override {
      return readers.size() >= 2 && !decoders.empty();
    }
    std::vector<int32_t> step(int req) override {
      require(++tick_steps[req] == 1, "mixed group decoded a slot twice");
      return AdmissionFairEngine::step(req);
    }
    MixedGroupProgress advance_prefill_group_and_step(const std::vector<int>& readers,
        const std::vector<int64_t>& budgets, const std::vector<int>& decoders) override {
      ++mixed_groups;
      return {advance_prefill_group(readers, budgets), step_batch(decoders)};
    }
  } engine;
  for (int q = 0; q < 4; ++q) engine.arm(q, std::vector<int32_t>(24, 10 + q), 24);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 32;
  Scheduler sched(&engine, {}, 0, policy);
  const auto tick = [&] {
    engine.tick_steps.clear();
    const auto before = sched.meters().prompt_tokens_computed;
    sched.tick();
    require(sched.meters().prompt_tokens_computed - before <= 32, "mixed group exceeded the global prefill cap");
  };
  sched.submit(make_request("decoder", 1, 24));
  tick();
  sched.submit(make_request("long", 95, 24));
  sched.submit(make_request("short", 1, 24));
  sched.submit(make_request("medium", 47, 24));
  tick();
  require(engine.mixed_groups == 1 && sched.meters().prefilling == 2 && sched.meters().queued == 0,
          "three readers and the decoder share the admission tick");
  while (sched.has_pending()) tick();
  for (const auto& [name, token] : std::vector<std::pair<std::string, int>>{
           {"decoder", 10}, {"long", 11}, {"short", 12}, {"medium", 13}})
    require(sched.find(name)->generated == std::vector<int64_t>(24, token), "mixed group transcript");
  require(sched.meters().mixed_steps == engine.mixed_groups &&
              sched.meters().prompt_tokens_computed == 144 && engine.pool_blocks_in_use() == 0,
          "mixed group completed every prompt and released its reservations");
}

DGPP_TEST(scheduler_mixed_budget_protects_incumbents_and_preserves_reader_progress) {
  struct MixedEngine : AdmissionFairEngine {
    MixedEngine() : AdmissionFairEngine(10000) {}
    bool can_mix_prefill(int, const std::vector<int>& reqs) const override { return !reqs.empty(); }
    MixedProgress advance_prefill_and_step(int req, int64_t budget, const std::vector<int>& reqs) override {
      const auto progress = advance_prefill(req, budget);
      return {progress, step_batch(reqs)};
    }
  };
  for (const bool incumbent : {false, true}) {
    MixedEngine engine;
    if (incumbent) engine.arm(0, std::vector<int32_t>(32, 10), 32);
    engine.arm(incumbent ? 1 : 0, {20}, 1);
    engine.arm(incumbent ? 2 : 1, std::vector<int32_t>(32, 30), 32);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 32;
    policy.prefill_idle_budget_tokens = 128;
    Scheduler sched(&engine, {}, 0, policy);
    const auto tick = [&] { engine.reset_tick(); sched.tick(); };
    if (incumbent) { sched.submit(make_request("incumbent", 5, 32)); tick(); }
    sched.submit(make_request("long", 1025, 1));
    tick();
    sched.submit(make_request("short", 5, 32));
    tick();
    tick();
    require(engine.allocated == (incumbent ? 32 : 128),
            "existing decoders keep the busy bound; an early decoder shares the reader's idle budget");
    if (incumbent) {
      sched.cancel("incumbent");
      tick();
      require(engine.allocated == 128,
              "reader recovers the idle budget after the incumbent retires, despite the early decoder");
    }
    // A reader admitted after the short request started decoding must
    // protect that request too, even though it joined the earlier reader.
    engine.arm(incumbent ? 0 : 2, {40}, 1);
    sched.submit(make_request("later-long", 1025, 1));
    tick();
    tick();
    require(engine.allocated == 32, "new readers protect every decoder already running when they begin");
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == 0 && sched.find("short")->steps_done == 32 &&
                sched.find("long")->steps_done == 1 && sched.find("later-long")->steps_done == 1,
            "both reader generations and early decoding finish without reservation leaks");
  }
}

DGPP_TEST(scheduler_early_admission_is_opt_in) {
  require(!dgpp::sched::AdmissionPolicy{}.prefill_early_admission,
          "default admission preserves throughput-oriented batching");
  for (const bool early : {false, true}) {
    AdmissionFairEngine engine(10000);
    engine.arm(0, {10, 11}, 2);
    engine.arm(early ? 1 : 0, std::vector<int32_t>(128, 20), 128);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 256;
    policy.prefill_early_admission = early;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("long", 8192, 2));
    sched.tick();
    sched.submit(make_request("arrival", 23, 128));
    const auto computed = sched.meters().prompt_tokens_computed;
    sched.tick();
    require((sched.meters().tokens_generated > 0) == early,
            "only explicit early admission starts the arriving decoder during prefill");
    require(sched.meters().prompt_tokens_computed - computed == (early ? 255 : 256),
            "default keeps the full long-reader share; opt-in donation stays within the cap");
    sched.run_to_completion();
    require(sched.find("arrival")->steps_done == 128 &&
                sched.meters().prompt_tokens_computed == 8215 && engine.pool_blocks_in_use() == 0,
            "both admission modes finish the same work and release reservations");
  }
}

DGPP_TEST(scheduler_lone_prefill_preserves_global_grid_at_the_final_tail) {
  struct GridEngine : AdmissionFairEngine {
    std::map<int, int64_t> positions;
    std::map<int, int> advances;
    PrefillProgress advance_prefill(int req, int64_t budget) override {
      ++advances[req];
      // Match the real non-group cursor's next global budget boundary.
      const auto progress = AdmissionFairEngine::advance_prefill(req, budget - positions[req] % budget);
      positions[req] += progress.computed_tokens;
      return progress;
    }
  };
  for (const bool paired : {false, true}) {
    GridEngine engine;
    engine.arm(0, {10, 11}, 2);
    if (paired) engine.arm(1, {20, 21}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 32;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("first", 155, 2));
    if (paired) {
      sched.tick();
      sched.submit(make_request("second", 123, 2));
    }
    sched.run_to_completion();
    require(engine.advances[0] == (paired ? 9 : 5) && engine.positions[0] == 155,
            "a tail with no recipient keeps its grid and requires no extra prefill walks");
    if (paired)
      require(engine.advances[1] == 8 && engine.positions[1] == 123,
              "two simultaneous tails preserve both global grids");
    require(engine.pool_blocks_in_use() == 0, "tail reservations released");
  }
}

DGPP_TEST(scheduler_queuedText_boundary_sizes_join_busy_and_idle_fair_shares) {
  // No short-prompt threshold: below/at/above alignment, common short
  // lengths and both busy/idle budget boundaries all join the same path.
  for (const bool decoding : {false, true}) {
    for (const int length : {1, 3, 4, 5, 23, 32, 33, 64, 128, 255, 256, 257, 2048, 2049}) {
      AdmissionFairEngine engine(10000);
      const int long_slot = decoding ? 1 : 0;
      const int peer_slot = long_slot + 1;
      if (decoding) engine.arm(0, std::vector<int32_t>(100, 10), 100);
      engine.arm(long_slot, {20, 21}, 2);
      engine.arm(peer_slot, {30, 31}, 2);
      dgpp::sched::AdmissionPolicy policy;
      policy.prefill_early_admission = true;
      policy.prefill_budget_tokens = 256;
      policy.prefill_idle_budget_tokens = 2048;
      Scheduler sched(&engine, {}, 0, policy);
      if (decoding) {
        sched.submit(make_request("decode", 1, 100));
        sched.tick();
      }
      sched.submit(make_request("long", 8192, 2));
      sched.tick();
      sched.submit(make_request("peer", length, 2));
      engine.reset_tick();
      const auto before = sched.meters();
      sched.tick();
      const int cap = decoding ? 256 : 2048;
      require(engine.begins == std::vector<int>{peer_slot},
              "queued text joins at length " + std::to_string(length));
      const int peer_share = std::min((length + 3) / 4 * 4, cap / 2);
      require(engine.allocated == cap && engine.advanced.at(long_slot) == cap - peer_share &&
                  engine.advanced.at(peer_slot) == std::min(length, cap / 2),
              "short aligned tails donate unused capacity to the long reader");
      require(sched.meters().prompt_tokens_computed - before.prompt_tokens_computed <= cap,
              "computed work respects the same tick cap");
      if (decoding) require(engine.decoded[0] == 3, "existing decoder advances");
      for (int ticks = 0; sched.has_pending() && ticks < 200; ++ticks) {
        const auto meters = sched.meters();
        const int tick_cap = meters.active > meters.prefilling ? 256 : 2048;
        engine.reset_tick();
        sched.tick();
        require(
            engine.allocated <= tick_cap &&
                sched.meters().prompt_tokens_computed - meters.prompt_tokens_computed <= tick_cap,
            "busy/idle transitions retain both allocated and computed caps");
      }
      require(!sched.has_pending() && sched.meters().pool_blocks_in_use == 0,
              "all requests drain and release reservations");
      require(sched.find("peer")->generated == std::vector<int64_t>({30, 31}) &&
                  sched.find("long")->generated == std::vector<int64_t>({20, 21}),
              "both transcripts survive interleaving");
    }
  }
}

DGPP_TEST(scheduler_queuedText_redistributes_multiple_aligned_tails) {
  AdmissionFairEngine engine(10000);
  for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {10 + slot, 20 + slot}, 2);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 32;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("long", 4096, 2));
  sched.tick();
  sched.submit(make_request("medium", 49, 2));
  sched.tick();
  sched.submit(make_request("tail", 17, 2));
  sched.tick();
  sched.tick();
  sched.submit(make_request("tiny", 1, 2));
  engine.reset_tick();
  sched.tick();
  require(engine.advanced == std::map<int, int64_t>{{0, 12}, {1, 12}, {2, 1}, {3, 1}} &&
              engine.allocated == 32,
          "two rounded tails donate equally to both unfinished readers within the original cap");
  engine.reset_tick();
  sched.tick();
  require(engine.advanced == std::map<int, int64_t>{{0, 24}, {1, 5}} && engine.allocated == 32,
          "the next partial tail returns its aligned capacity to the long prompt");
  require(sched.cancel("long"), "cancel the remaining long reader");
  sched.run_to_completion();
  require(engine.pool_blocks_in_use() == 0, "all four reservations released");
}

DGPP_TEST(scheduler_queuedText_short_stream_preserves_long_and_decode_progress) {
  AdmissionFairEngine engine(10000);
  engine.arm(0, std::vector<int32_t>(100, 10), 100);
  engine.arm(1, {20, 21}, 2);
  for (int i = 0; i < 20; ++i) engine.arm(2, {30, 31}, 2);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 256;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("decoder", 1, 100));
  sched.tick();
  sched.submit(make_request("long", 8192, 2));
  sched.tick();
  for (int i = 0; i < 20; ++i) {
    const auto id = "short-" + std::to_string(i);
    sched.submit(make_request(id, 23, 2));
    engine.reset_tick();
    const int decoded = engine.decoded[0];
    sched.tick();
    require(engine.advanced.at(1) == 232 && engine.advanced.at(2) == 23 && engine.allocated == 256,
            "every short arrival costs 24 aligned tokens rather than half the long reader's quantum");
    require(engine.decoded[0] == decoded + 1 && sched.find(id)->steps_done == 2,
            "existing decode and newly admitted short requests progress every tick");
  }
  sched.run_to_completion();
  require(sched.find("long")->steps_done == 2 && sched.find("decoder")->steps_done == 100 &&
              engine.pool_blocks_in_use() == 0, "finite mixed load completes without leaks");
}

DGPP_TEST(scheduler_queuedText_all_short_tails_finish_without_extra_admission) {
  AdmissionFairEngine engine;
  engine.arm(0, {10, 11}, 2);
  engine.arm(1, {20, 21}, 2);
  engine.arm(0, {30, 31}, 2);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 32;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("tail", 33, 2));
  sched.tick();
  sched.submit(make_request("first", 1, 2));
  sched.submit(make_request("second", 1, 2));
  engine.reset_tick();
  sched.tick();
  require(engine.allocated == 32 && engine.advanced.at(0) == 1 && engine.advanced.at(1) == 1 &&
              sched.meters().queued == 1,
          "with no unfinished recipient, tail donation stops and preserves the one-begin policy");
  sched.run_to_completion();
  require(engine.pool_blocks_in_use() == 0, "all-tail completion drains");
}

DGPP_TEST(scheduler_queuedText_oldest_first_one_begin_with_four_requests) {
  AdmissionFairEngine engine;
  engine.arm(0, std::vector<int32_t>(40, 10), 40);
  engine.arm(1, {20, 21}, 2);
  engine.arm(2, std::vector<int32_t>(40, 30), 40);
  engine.arm(3, std::vector<int32_t>(40, 40), 40);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 16;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("decode", 1, 40));
  sched.tick();
  sched.submit(make_request("long", 127, 2));
  sched.tick();
  sched.submit(make_request("older", 16, 40));
  sched.submit(make_request("newer", 1, 40));
  engine.reset_tick();
  sched.tick();
  require(engine.begins == std::vector<int>{2} && sched.meters().queued == 1,
          "oldest fitting text begins first, not the shortest");
  require(engine.advanced.at(1) == 8 && engine.advanced.at(2) == 8 && engine.allocated == 16,
          "the new reader shares rather than adding a budget");
  engine.reset_tick();
  sched.tick();
  require(engine.begins == std::vector<int>{3} && sched.meters().active == 4,
          "at most one new reader each tick; four requests can coexist");
  require(engine.advanced.at(1) == 4 && engine.advanced.at(2) == 4 && engine.advanced.at(3) == 1,
          "three readers get aligned equal shares without reclaiming the tiny tail");
  require(engine.decoded[0] == 4 && engine.decoded[3] == 1,
          "existing decode progresses while the short prompt begins its long completion");
  int ticks = 0;
  while (sched.has_pending() && ++ticks < 100) {
    const auto before = sched.meters();
    const int decoded = engine.decoded[0];
    engine.reset_tick();
    sched.tick();
    require(engine.allocated <= 16 &&
                sched.meters().prompt_tokens_computed - before.prompt_tokens_computed <= 16,
            "four-request drain stays bounded");
    if (decoded < 39) require(engine.decoded[0] == decoded + 1, "decoder never starves");
  }
  require(!sched.has_pending() && sched.meters().pool_blocks_in_use == 0,
          "finite drain without leaks");
  require(sched.find("older")->steps_done == 40 && sched.find("newer")->steps_done == 40 &&
              sched.find("long")->generated == std::vector<int64_t>({20, 21}),
          "long completions retain their full output budgets");
}

DGPP_TEST(scheduler_queuedText_full_reservation_slot_and_aligned_share_guards) {
  for (const int slots : {1, 2})
    for (const int blocks : {18, 19, 20})
      for (const int budget : {4, 8}) {
        AdmissionFairEngine engine(blocks, slots);
        engine.arm(0, {10, 11}, 2);
        engine.arm(1, {20, 21, 22}, 3);
        dgpp::sched::AdmissionPolicy policy;
        policy.prefill_early_admission = true;
        policy.prefill_budget_tokens = budget;
        Scheduler sched(&engine, {}, 0, policy);
        sched.submit(make_request("long", 31, 2));  // 17 blocks, full lifetime
        sched.tick();
        sched.submit(make_request("peer", 3, 3));  // 3 blocks, not just its 2-block prompt
        engine.reset_tick();
        sched.tick();
        const bool fits = slots == 2 && blocks == 20 && budget == 8;
        require(engine.begins.size() == (fits ? 1u : 0u) && sched.meters().queued == (fits ? 0 : 1),
                "admission requires a slot, a full lifetime reservation and an aligned share");
        require(engine.pool_blocks_in_use() <= blocks && engine.allocated <= budget,
                "both budgets hold");
        require(sched.cancel("peer") && sched.cancel("long"), "cancel queued or joined requests");
        sched.run_to_completion();
        require(engine.pool_blocks_in_use() == 0, "guard cases leave no reservation behind");
      }
  // Oldest-fitting, not strict head of line: a short prompt with a large
  // completion cannot take the single free block, but the next request can.
  AdmissionFairEngine engine(18);
  engine.arm(0, {10, 11}, 2);
  engine.arm(1, {30}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 8;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("long", 31, 2));
  sched.tick();
  sched.submit(make_request("blocked", 1, 20));
  sched.submit(make_request("fits", 1, 1));
  engine.reset_tick();
  sched.tick();
  require(engine.begins == std::vector<int>{1} && sched.find("fits")->steps_done == 1 &&
              sched.find("blocked")->steps_done == 0,
          "skip a non-fitting full-output reservation");
  require(sched.cancel("blocked") && sched.cancel("long"), "cancel the remaining requests");
  sched.run_to_completion();
  require(engine.pool_blocks_in_use() == 0, "skip-fit cleanup");
}

DGPP_TEST(scheduler_queuedText_cached_small_total_and_long_history_attach) {
  for (const int length : {7, 39}) {
    AdmissionFairEngine engine;
    engine.set_prefix_arena(8, 2);
    engine.arm(0, {10}, 1);
    engine.arm(0, {20, 21}, 2);
    engine.arm(1, {30, 31}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    auto cached = make_cached_request("seed", counted_prompt(length), {length - 1}, 1);
    sched.submit(cached);
    sched.run_to_completion();
    sched.submit(make_request("long", 127, 2));
    sched.tick();
    cached.id = "cached";
    cached.max_steps = 2;
    sched.submit(cached);
    engine.reset_tick();
    const auto before = sched.meters();
    sched.tick();
    require(engine.begins == std::vector<int>{1} && engine.advanced.at(1) == 1,
            "both small total prompt and long cached history join with only their suffix computed");
    require(sched.meters().prefix_hits == before.prefix_hits + 1 &&
                sched.meters().prefix_tokens_saved == before.prefix_tokens_saved + length - 1 &&
                sched.meters().prompt_tokens_computed == before.prompt_tokens_computed + 5,
            "attach accounting and the existing reader's fair share are preserved");
    sched.run_to_completion();
    require(sched.find("cached")->generated == std::vector<int64_t>({30, 31}), "cached transcript");
    require(engine.pool_blocks_in_use() == engine.pinned_blocks(),
            "only retained cache blocks remain");
  }
}

DGPP_TEST(scheduler_queuedText_admits_subalignment_groups_and_keeps_image_eligibility) {
  struct Engine : AdmissionFairEngine {
    bool group = false;
    bool supports_images() const override { return true; }
    bool prefill_group_advance() const override { return group; }
  };
  for (const bool group : {false, true}) {
    Engine engine;
    engine.group = group;
    engine.arm(0, {10, 11}, 2);
    engine.arm(1, {20, 21}, 2);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("long", 127, 2));
    sched.tick();
    auto peer = make_request("peer", 1, 2);
    if (!group) peer.images.push_back({0, 1, 28, 28, std::vector<uint8_t>(28 * 28 * 3, 123)});
    sched.submit(peer);
    engine.reset_tick();
    sched.tick();
    if (group) {
      require(engine.begins == std::vector<int>{1} && sched.meters().queued == 0 &&
                  engine.advanced.at(0) > 0 && engine.advanced.at(1) == 1,
              "a one-token text request joins a grouped prefill while the long reader progresses");
    } else {
      require(engine.begins.empty() && sched.meters().queued == 1 && engine.advanced.at(0) == 8,
              "short images retain their original eligibility");
      require(sched.cancel("peer"), "cancel image guard fixture");
    }
    require(sched.cancel("long"), "cancel long guard fixture");
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == 0, "guard fixtures release reservations");
  }
}

// Adapter-contract fixture, not GPU execution. Enforce the physical footprint
// on BOTH admission paths; the quote must prevent overdraw, not catch it later.
class ReservationEngine : public AdmissionFairEngine {
 public:
  explicit ReservationEngine(int64_t blocks, int depth = 3, int64_t context = 1000,
                             bool block_draft = false)
      : AdmissionFairEngine(blocks), depth_(depth), context_(context), block_(block_draft) {}
  int64_t reservation_blocks(int64_t tokens) const override {
    return blocks_for_tokens(std::min<int64_t>(
        tokens + (block_ ? depth_ + 1 : std::max(0, depth_ - 1)), context_));
  }
  void set_pool(int64_t blocks) { total_blocks_ = blocks; }
  void set_block_tokens(int64_t tokens) { block_tokens_ = tokens; }
  int fail_begin = -1;
  std::map<int, int64_t> shared;
  void reserve(int req, int64_t tokens) override {
    // Keep allocation independent of the quote so a logical-only quote is
    // caught by the scheduler tests, rather than weakening the allocator.
    const int64_t tail = block_ ? depth_ + 1 : std::max(0, depth_ - 1);
    live_.at(req).held_blocks = blocks_for_tokens(std::min(tokens + tail, context_)) - shared[req];
    require(pool_blocks_in_use() <= pool_blocks_total(), "physical MTP reservation cannot fit");
  }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t tokens,
                     int64_t budget, const PrefixPrefill& plan) override {
    AdmissionFairEngine::begin_prefill(req, prompt, tokens, budget, plan);
    shared[req] = plan.attach_position / block_tokens_;
    try {
      reserve(req, tokens);
      if (req == fail_begin) throw std::runtime_error("injected begin failure after reservation");
    } catch (...) {
      close(req);
      throw;
    }
  }
  void close(int req) override {
    shared.erase(req);
    AdmissionFairEngine::close(req);
  }
 private:
  int depth_;
  int64_t context_;
  bool block_;
};

DGPP_TEST(scheduler_queuedText_mtp_physical_boundary_must_complete) {
  // The reviewer's exact sequence: 18 blocks held by the long request,
  // three logical versus four physical blocks for the newly eligible peer.
  for (const int blocks : {21, 22}) {
    ReservationEngine engine(blocks);
    engine.arm(0, {10, 11}, 2);
    engine.arm(0, {20, 21, 22}, 3);  // deferred until slot 0 retires
    engine.arm(1, {20, 21, 22}, 3);  // sufficient physical headroom
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("long", 31, 2));
    sched.tick();
    require(engine.pool_blocks_in_use() == 18, "long physical reservation");
    sched.submit(make_request("peer", 3, 3));
    engine.reset_tick();
    sched.tick();  // MUST NOT throw at either boundary
    require(engine.begins.size() == (blocks == 22 ? 1u : 0u) &&
                sched.meters().queued == (blocks == 21 ? 1 : 0),
            "21 blocks defers; 22 admits into fair shares");
    if (blocks == 22) require(engine.reserved.at(1) == 6, "engine receives logical lifetime tokens");
    for (int i = 0; sched.has_pending() && i < 40; ++i) sched.tick();
    require(!sched.has_pending(), "both requests complete without exception or manual cancellation");
    require(sched.find("long")->generated == std::vector<int64_t>({10, 11}) &&
                sched.find("peer")->generated == std::vector<int64_t>({20, 21, 22}),
            "both transcripts intact");
    require(engine.pool_blocks_in_use() == 0 && engine.prefill_monitor()->snapshot().empty(),
            "all reservations and monitor entries released");
  }
}

DGPP_TEST(scheduler_reservation_depth_clamp_and_synchronous_admission) {
  for (const int depth : {0, 1, 2, 3, 5})
    for (const bool block : {false, true})
      for (const int context : {34, 1000})
        for (const int budget : {0, 8})
          for (const int slack : {-1, 0}) {
            ReservationEngine engine(1000, depth, context, block);
            const int steps = context == 34 ? 31 : 3;
            // Clamp case: both reservations reach the context ceiling. The
            // quote must not over-defer by rounding the unclamped extra rows.
            const int64_t need = engine.reservation_blocks(33) + engine.reservation_blocks(3 + steps);
            engine.set_pool(need + slack);
            engine.arm(0, {10, 11, 12, 13}, 4);
            engine.arm(0, std::vector<int32_t>(steps, 20), steps);
            engine.arm(1, std::vector<int32_t>(steps, 20), steps);
            dgpp::sched::AdmissionPolicy policy;
            policy.prefill_early_admission = true;
            policy.prefill_budget_tokens = budget;
            Scheduler sched(&engine, {}, 0, policy);
            sched.submit(make_request("long", 29, 4));
            sched.tick();
            sched.submit(make_request("peer", 3, steps));
            sched.tick();
            require(sched.meters().queued == (slack < 0 ? 1 : 0),
                    "physical quote applies to chunked and synchronous admission at every depth/clamp");
            for (int i = 0; sched.has_pending() && i < 80; ++i) sched.tick();
            require(!sched.has_pending() && engine.pool_blocks_in_use() == 0,
                    "depth/clamp cases drain without overdraw");
            require(sched.find("peer")->generated == std::vector<int64_t>(steps, 20), "peer transcript");
          }
}

DGPP_TEST(scheduler_reservation_grow_uses_physical_deltas) {
  ReservationEngine engine(4, 2);
  engine.arm(0, {10, 11, 12, 13, 14, 15}, 6);
  engine.arm(1, {20, 21, 22, 23, 24, 25}, 6);
  dgpp::sched::AdmissionPolicy policy;
  policy.mode = dgpp::sched::AdmissionPolicy::Mode::kGrowOnDemand;
  policy.window_tokens = 2;
  policy.prefill_budget_tokens = 8;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("older", 1, 6));
  sched.submit(make_request("younger", 1, 6));
  sched.tick();
  require(sched.meters().active == 2 && engine.pool_blocks_in_use() == 4,
          "both initial three-token windows fit with one trailing row each");
  // Growing 3 -> 4 logical tokens costs zero raw blocks but one physical
  // block. The minimum growth must shed the younger request, not overdraw.
  for (int i = 0; sched.has_pending() && i < 20; ++i) sched.tick();
  require(!sched.has_pending() && sched.meters().requests_shed_pool == 1 &&
              sched.find("younger")->reason == Scheduler::Result::Reason::kPoolExhausted,
          "growth checks use the same physical quote as initial admission");
  require(sched.find("older")->generated == std::vector<int64_t>({10, 11, 12, 13, 14, 15}) &&
              engine.pool_blocks_in_use() == 0, "older completes and all reservations return");
}

DGPP_TEST(scheduler_queuedText_mtp_cached_attach_and_clamp_fit) {
  for (const int context : {34, 1000}) for (const int slack : {-1, 0}) {
    ReservationEngine engine(1000, 3, context);
    engine.set_prefix_arena(8, 1);
    engine.arm(0, {9}, 1);
    engine.arm(0, {10, 11}, 2);
    const int steps = context == 34 ? 26 : 3;
    engine.arm(1, std::vector<int32_t>(steps, 20), steps);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    auto cached = make_cached_request("seed", counted_prompt(4), {3}, 1);
    sched.submit(cached);
    sched.run_to_completion();
    const auto pinned = engine.pinned_blocks();
    require(pinned > 0, "seed retained in prefix arena");
    // One full attached block is shared; one rolling partial-copy block
    // remains reserved. The existing cached partial block is NOT subtracted.
    const int64_t private_need = engine.reservation_blocks(8 + steps) - 1 + 1;
    engine.set_pool(pinned + engine.reservation_blocks(33) + private_need + slack);
    sched.submit(make_request("long", 31, 2));
    sched.tick();
    cached.id = "cached";
    cached.max_steps = steps;
    cached.prompt = counted_prompt(8);
    sched.submit(cached);
    engine.reset_tick();
    const auto before = sched.meters();
    sched.tick();
    // A begin one physical block short joins by evicting the cache's LRU
    // unattached entry — never the entry it is about to attach (touched
    // first), so the join keeps its hit. Exactly-fitting pools admit with
    // no eviction, which is what pins the fit arithmetic at the boundary.
    require(engine.begins.size() == 1,
            "a begin one block short joins by evicting the non-attach LRU entry");
    require(sched.meters().prefix_evictions == (slack == 0 ? 0 : 1),
            "exactly-fitting pools admit without eviction");
    require(engine.shared.at(1) == 1 && engine.advanced.at(1) == 4 &&
                sched.meters().prefix_hits == before.prefix_hits + 1 &&
                sched.meters().prefix_tokens_saved == before.prefix_tokens_saved + 3,
            "attach and suffix computation preserved at the physical boundary");
    require(engine.pool_blocks_in_use() <= engine.pool_blocks_total(), "cache fit does not overdraw");
    require(sched.cancel("cached") && sched.cancel("long"), "cancel cache boundary fixtures");
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == engine.pinned_blocks() &&
                engine.prefill_monitor()->snapshot().empty(), "only retained cache blocks remain");
  }
}

DGPP_TEST(scheduler_queuedText_mtp_snapshot_copy_headroom) {
  for (const int blocks : {13, 14}) {
    ReservationEngine engine(blocks);
    engine.set_block_tokens(4);
    engine.set_prefix_arena(4, 2);
    engine.set_partial_pins(true);  // live full blocks shared; snapshots cost their partial copy
    engine.arm(0, {10, 11}, 2);
    engine.arm(1, {20}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("long", 31, 2));
    sched.tick();
    require(engine.pool_blocks_in_use() == 9, "long physical reservation with four-row blocks");
    sched.submit(make_cached_request("peer", counted_prompt(7), {6}, 1));
    engine.reset_tick();
    sched.tick();
    require(engine.begins.size() == (blocks == 14 ? 1u : 0u),
            "three physical blocks plus cut-copy and rolling-copy headroom required");
    require(sched.cancel("peer") && sched.cancel("long"), "cancel unfinished snapshots");
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == 0 && engine.pinned_blocks() == 0 &&
                engine.prefill_monitor()->snapshot().empty(), "private snapshots and reservations released");
  }
}

DGPP_TEST(scheduler_queuedText_injected_begin_failure_cleanup) {
  ReservationEngine engine(1000);
  engine.set_prefix_arena(2, 2);
  engine.arm(0, {10, 11}, 2);
  engine.arm(1, {20, 21}, 2);
  engine.arm(0, {30}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 8;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("long", 127, 2));
  sched.tick();
  const auto held = engine.pool_blocks_in_use();
  sched.submit(make_cached_request("joined", counted_prompt(7), {6}, 2));
  engine.fail_begin = 1;  // Explicit fault with ample physical headroom, NOT a fit failure.
  bool threw = false;
  try { sched.tick(); }
  catch (const std::runtime_error& e) {
    require(std::string(e.what()) == "injected begin failure after reservation", "original exception propagates");
    threw = true;
  }
  require(threw && engine.pool_blocks_in_use() == held && engine.pinned_blocks() == 0,
          "adapter and scheduler unwind reservation and private snapshot; failure is not swallowed");
  require(sched.cancel("joined") && sched.cancel("long"), "cancel failed and existing requests");
  sched.run_to_completion();
  require(engine.pool_blocks_in_use() == 0 && engine.prefill_monitor()->snapshot().empty(), "failure cleanup");
  engine.fail_begin = -1;
  sched.submit(make_cached_request("reuse", counted_prompt(7), {6}, 1));
  sched.run_to_completion();
  require(sched.find("reuse")->generated == std::vector<int64_t>({30}), "slot and arena reusable after explicit fault");
}

DGPP_TEST(scheduler_queuedText_failed_begin_releases_head_snapshot_immediately) {
  ReservationEngine engine(1000);
  engine.set_prefix_arena(3, 2);
  engine.arm(0, {10, 11}, 2);
  engine.arm(1, {20, 21}, 2);
  engine.arm(0, {30}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 8;
  policy.prefix_head_snapshots = true;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("long", 127, 2));
  sched.tick();
  const auto held = engine.pool_blocks_in_use();
  sched.submit(make_cached_request("joined", counted_prompt(7), {2, 6}, 2));
  engine.fail_begin = 1;
  bool threw = false;
  try { sched.tick(); }
  catch (const std::runtime_error& e) {
    require(std::string(e.what()) == "injected begin failure after reservation", "original fault propagates");
    threw = true;
  }
  require(threw && engine.op_stream().find("H:1:2@") != std::string::npos,
          "failure occurred after acquiring the head snapshot");
  require(engine.pool_blocks_in_use() == held && engine.pinned_blocks() == 0,
          "failed begin must unwind the head snapshot before cancellation or retry");
  require(sched.cancel("joined") && sched.cancel("long"), "cancel both requests");
  sched.run_to_completion();
  engine.fail_begin = -1;
  sched.submit(make_cached_request("reuse", counted_prompt(7), {2, 6}, 1));
  sched.run_to_completion();
  require(sched.meters().prefix_head_snapshots == 1 && sched.find("reuse")->steps_done == 1,
          "the failed begin's head arena slot can be reused");
}

DGPP_TEST(scheduler_queuedText_cancel_and_advance_failure_release_joined_snapshot) {
  for (const bool fail : {false, true}) {
    AdmissionFairEngine engine;
    engine.set_prefix_arena(2, 2);
    engine.arm(0, {10, 11}, 2);
    engine.arm(1, {20, 21}, 2);
    engine.arm(0, {30}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_early_admission = true;
    policy.prefill_budget_tokens = 8;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("long", 127, 2));
    sched.tick();
    sched.submit(make_cached_request("joined", counted_prompt(7), {6}, 2));
    if (fail) engine.fail_slot = 1;
    bool threw = false;
    try {
      sched.tick();
    } catch (const std::runtime_error& e) {
      require(std::string(e.what()) == "injected joined-prefill failure",
              "expected engine failure only");
      threw = true;
    }
    require(threw == fail && engine.reserved.contains(1),
            "newly joined prefill reached the engine");
    require(sched.meters().prefix_entries == 0, "unfinished joined snapshot is private");
    require(sched.cancel("joined") && sched.cancel("long"), "cancel joined and original readers");
    sched.run_to_completion();
    require(engine.pool_blocks_in_use() == 0 && engine.pinned_blocks() == 0 &&
                engine.prefill_monitor()->snapshot().empty(),
            "failure/cancellation releases all private state");
    engine.fail_slot = -1;
    sched.submit(make_cached_request("reuse", counted_prompt(7), {6}, 1));
    sched.run_to_completion();
    require(sched.meters().prefix_snapshots == 1 && sched.find("reuse")->steps_done == 1,
            "released slot and snapshot arena can be reused");
  }
}

DGPP_TEST(scheduler_fairShare_busy_budget_rotates_and_survives_compaction) {
  for (const int busy_budget : {2, 4}) for (const bool cancel_cursor : {false, true}) {
    const auto run = [&](bool keep_retired) {
      struct Engine : ChunkFakeEngine {
        std::vector<int> advanced;
        int max_concurrent_requests() const override { return 4; }
        int decode_batch_capacity() const override { return 4; }
        PrefillProgress advance_prefill(int req, int64_t budget) override {
          require(budget >= 2 && budget % 2 == 0, "each share is a supported aligned chunk");
          advanced.push_back(req);
          return ChunkFakeEngine::advance_prefill(req, budget);
        }
      } engine;
      engine.arm(0, {10, 11, 12, 13, 14, 15, 16, 17}, 8);
      for (int slot = 1; slot < 4; ++slot) engine.arm(slot, {20, 21}, 2);
      for (int slot = 0; slot < 4; ++slot) engine.arm(slot, {90, 91}, 2);
      dgpp::sched::AdmissionPolicy policy;
      policy.prefill_early_admission = true;
      policy.prefill_budget_tokens = busy_budget;
      policy.prefill_idle_budget_tokens = 8;
      Scheduler sched(&engine, {}, 0, policy);
      RecordingObserver observer;
      sched.set_observer(&observer);
      sched.set_keep_retired(keep_retired);
      sched.submit(make_request("first", 18, 8));
      for (int i = 1; i < 4; ++i) sched.submit(make_request("long" + std::to_string(i), 31, 2));
      const auto tick = [&] {
        const auto before = sched.meters();
        const auto cap = before.active > before.prefilling ? busy_budget : 8;
        engine.advanced.clear();
        sched.tick();
        require(sched.meters().prompt_tokens_computed - before.prompt_tokens_computed <= cap,
                "prefill work stays within the current busy or idle budget");
      };
      for (int i = 0; i < 5; ++i) tick();
      require(sched.meters().prefilling == 3 && sched.meters().active == 4,
              "idle admissions leave three prefills when the first prompt starts decoding");
      std::vector<int> visited;
      for (int i = 0; i < 3; ++i) {
        const auto before = sched.meters().tokens_generated;
        tick();
        require(sched.meters().tokens_generated == before + 1, "decode advances between bounded prefill slices");
        visited.insert(visited.end(), engine.advanced.begin(), engine.advanced.end());
      }
      for (int slot = 1; slot < 4; ++slot)
        require(std::count(visited.begin(), visited.end(), slot) == busy_budget / 2,
                "all three in-flight prefills receive equal turns without starvation");
      if (cancel_cursor) {
        // Move off the last arrival before cancelling: compaction must
        // remap an interior cursor, not merely wrap at the end of the list.
        tick();
        const int victim = engine.advanced.back();
        require(sched.cancel("long" + std::to_string(victim)), "cancel the last-advanced cursor's request");
        sched.submit(make_request("replacement", 31, 2));
      }
      int remaining_ticks = 100;
      while (sched.has_pending() && --remaining_ticks > 0) tick();
      require(!sched.has_pending() && sched.meters().pool_blocks_in_use == 0,
              "every request finishes or cancels and releases its reservation");
      if (keep_retired) {
        require(sched.find("first")->generated == std::vector<int64_t>({10, 11, 12, 13, 14, 15, 16, 17}),
                "decode transcript intact across the budget transition");
        if (cancel_cursor)
          require(sched.find("replacement")->generated == std::vector<int64_t>({90, 91}),
                  "replacement transcript intact after slot reuse");
      } else require(sched.meters().records == 0, "all retired records compacted");
      return std::make_pair(engine.op_stream(), observer.replay());
    };
    require(run(true) == run(false), "compaction preserves every engine op and observer event");
  }
}

DGPP_TEST(row_groups_isolate_readers_without_splitting_ordinary_mixed_batches) {
  dgpp::RowRun run;
  const int32_t lengths[] = {4, 4, 248, 6, 17, 4};
  run.T = 283;
  run.span_lens = lengths;
  run.num_spans = 6;
  run.decode_spans = 2;
  std::vector<std::vector<int>> groups;
  const auto collect = [&](int row0, int rows, bool decode, int first) {
    groups.push_back({row0, rows, decode ? 1 : 0, first});
  };
  run.for_each_isolated_reader_group([](int span) { return span == 3 || span == 5; }, collect);
  require(groups == std::vector<std::vector<int>>{{0, 256, 0, 0}, {256, 6, 0, 3},
                                                 {262, 17, 0, 4}, {279, 4, 0, 5}},
          "isolated readers retain original offsets and leave the wide mixed prefix together");
  groups.clear();
  run.for_each_isolated_reader_group([](int) { return false; }, collect);
  require(groups == std::vector<std::vector<int>>{{0, 283, 0, 0}}, "ordinary mixed batch remains one group");
  groups.clear();
  run.num_spans = 2;
  run.T = 8;
  run.for_each_isolated_reader_group([](int) { return false; }, collect);
  require(groups == std::vector<std::vector<int>>{{0, 8, 1, 0}}, "decoder-only prefix retains native decode");
}

DGPP_TEST(prefill_latency_controller_learns_cost_without_cross_rank_clocks) {
  dgpp::sched::PrefillLatencyController controller;
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0) == 256, "unknown load starts conservatively");
  controller.observe(1, 0, 256, 256, 100);
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0) == 512, "cheap work grows at most twice an observed quantum");
  controller.observe(1, 0, 512, 512, 200);
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0) == 1024, "sustained headroom grows useful work");
  require(controller.limit(4, 0, 500, 256, 4096, 16, 0, 0) == 1024,
          "an unmeasured decoder load borrows a measured cost rather than restarting at 256");
  controller.observe(4, 0, 1024, 1024, 6000);
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0) == 1024,
          "a measured load retains its own estimate when another load gets expensive");
  require(controller.limit(2, 0, 500, 256, 4096, 16, 0, 0) == 64,
          "a new load borrows the most conservative measured cost");
  controller.observe(1, 0, 512, 512, 1000);
  const auto slow = controller.limit(1, 0, 500, 256, 4096, 16, 0, 0);
  require(slow >= 16 && slow <= 224 && slow % 16 == 0, "slowdowns reduce work immediately within alignment");
  controller.observe(1, 0, 6, 512, 1000);
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0) == slow, "short final tails do not poison full-quantum estimates");
  require(controller.limit(1, 0, 1, 256, 4096, 16, 0, 0) == 16, "an infeasible target still allows forward progress");
  require(controller.limit(1, 0, 0, 256, 4096, 16, 0, 0) == 4096, "no target retains capacity");
}

DGPP_TEST(scheduler_adaptive_budget_replays_and_preserves_progress_and_explicit_caps) {
  for (bool automatic : {false, true}) {
    ChunkFakeEngine leader, peer;
    for (auto* engine : {&leader, &peer}) {
      engine->arm(0, {10, 11, 12}, 3);
      engine->arm(1, {20, 21}, 2);
    }
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 4;
    policy.prefill_idle_budget_tokens = 16;
    policy.prefill_budget_automatic = automatic;
    policy.decode_gap_target_ms = 500;
    policy.first_token_target_ms = 2000;
    Scheduler a(&leader, {}, 0, policy), b(&peer, {}, 0, policy);
    for (auto* sched : {&a, &b}) {
      sched->submit(make_request("decoder", 2, 3));
      sched->tick(4);
      sched->submit(make_request("reader", 23, 2));
      sched->tick(12);
    }
    require(a.meters().prompt_tokens_computed == (automatic ? 14 : 6),
            "automatic work may grow; an explicit busy budget stays a cap");
    for (int tick = 0; tick < 30; ++tick) {
      // Arbitrary but valid leader decisions: peer timing has no influence.
      const int64_t selected = tick % 2 ? 2 : 16;
      const bool more = a.tick(selected);
      require(b.tick(selected) == more && leader.ops() == peer.ops(), "journaled budgets replay identical engine operations");
      if (!more) break;
    }
    require(a.meters().pool_blocks_in_use == 0 && b.meters().pool_blocks_in_use == 0 &&
                a.find("reader")->generated == std::vector<int64_t>({20, 21}),
            "changing budgets preserves completion and resource release");
    for (int64_t invalid : {0, 3, 18}) {
      bool rejected = false;
      try { a.tick(invalid); } catch (const std::invalid_argument&) { rejected = true; }
      require(rejected, "invalid leader budgets fail before executing any work");
    }
  }
}

DGPP_TEST(prefill_latency_tuning_changes_headroom_growth_and_recovery) {
  dgpp::sched::PrefillLatencyController controller;
  controller.observe(1, 0, 256, 256, 100);
  dgpp::sched::PrefillLatencyTuning tuning{15, 4, 100};
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0, tuning) == 1024, "growth setting permits a larger probe");
  tuning.headroom_pct = 50;
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0, tuning) == 512, "extra latency headroom reduces offered work");
  controller.observe(1, 0, 256, 256, 1000, tuning);
  controller.observe(1, 0, 256, 256, 100, tuning);
  require(controller.limit(1, 0, 500, 256, 4096, 16, 0, 0, tuning) == 512, "full recovery weight immediately accepts cheaper work");
  for (const auto invalid : {dgpp::sched::PrefillLatencyTuning{-1, 2, 25}, {15, 1, 25}, {15, 2, 0}, {15, 2, 25, 256, -1}})
    require(!invalid.valid(), "invalid tuning has no valid controller interpretation");
}

DGPP_TEST(prefill_latency_controller_keys_cost_by_context_and_floors_idle_quanta) {
  dgpp::sched::PrefillLatencyController c;
  c.observe(0, 0, 4096, 4096, 4096);     // 1 ms a token at the start of a prompt
  c.observe(0, 400000, 256, 256, 1792);  // 7 ms a token at 400K, the same prompt's tail
  require(c.limit(0, 500000, 3000, 256, 4096, 16, 0, 0) == 256, "the deep range sizes its chunks from its own rate");
  require(c.limit(0, 0, 3000, 256, 4096, 16, 0, 0) == 2048, "a short prompt after it keeps the shallow range's rate");
  require(c.limit(0, 100000, 3000, 256, 4096, 16, 0, 0) == 2048,
          "an unmeasured middle range borrows the deepest shallower context, not the tail");
  require(c.limit(1, 0, 3000, 256, 4096, 16, 0, 0) == 2048, "another load at a measured context borrows that context's rate");
  require(c.limit(0, 500000, 3000, 256, 4096, 16, 1024, 0) == 1024, "the idle floor keeps the deep range at the engine's efficient chunk");
  require(c.limit(0, 500000, 3000, 256, 4096, 16, 8192, 0) == 4096, "a floor above the capacity is the capacity");
  require(c.limit(0, 500000, 3000, 256, 4096, 16, 1000, 0) == 992, "the floor is aligned down");
  dgpp::sched::PrefillLatencyController fresh;
  require(fresh.limit(0, 0, 3000, 256, 4096, 16, 1024, 0) == 256, "an unmeasured reader keeps the cautious initial quantum; the floor applies once a cost is measured");
  require(fresh.limit(0, 0, 0, 256, 4096, 16, 1024, 0) == 4096, "no target retains capacity");
  // The attention grid's wave: a quantum below the cap rounds up to whole waves.
  require(c.limit(0, 0, 3000, 256, 4096, 16, 0, 192) == 2112, "2048 rounds up to eleven 192-row waves");
  require(c.limit(0, 500000, 3000, 256, 4096, 16, 1024, 192) == 1152, "the floor rounds up to six waves");
  require(c.limit(0, 500000, 3000, 256, 4096, 16, 1024, 0) == 1024, "no wave leaves the quantum alone");
  require(c.limit(0, 0, 0, 256, 4096, 16, 0, 192) == 4096, "the cap is never exceeded (21.3 waves stay the cap)");
  require(fresh.limit(0, 0, 3000, 256, 4096, 16, 0, 192) == 384, "the cold start rounds up too");
  dgpp::sched::PrefillLatencyTuning tuning;
  require(tuning.initial_budget(128, true) == 128, "default idle start respects the busy budget");
  tuning.idle_initial_tokens = 4100;
  require(tuning.initial_budget(128, false) == 128, "decoders and eligible waiters keep the busy budget");
  const auto start = tuning.initial_budget(128, true);
  require(fresh.limit(0, 0, 3000, start, 4096, 16, 0, 0, tuning) == 4096, "idle start respects capacity");
  require(fresh.limit(0, 0, 3000, start, 8192, 16, 0, 0, tuning) == 4096, "idle start rounds down");
  fresh.observe(0, 0, 128, 128, 1000);
  require(fresh.limit(0, 0, 3000, start, 4096, 16, 0, 0, tuning) == 256, "learned cost supersedes idle start");
  tuning.idle_floor_tokens = -1;
  require(!tuning.valid(), "a negative floor has no interpretation");
}

DGPP_TEST(prefill_latency_controller_charges_the_chunk_only_for_what_it_adds) {
  // Five decoders step in 400 ms, a chunk adds 0.5 ms a token, the decode-gap
  // target is 1000 ms: 850 ms of allowance, 450 ms of it left for tokens.
  dgpp::sched::PrefillLatencyController charged;
  charged.observe(5, 0, 128, 128, 464);
  require(charged.limit(5, 0, 1000, 256, 4096, 16, 0, 0) == 128,
          "charged for the decoders' pass, a 128-token chunk (464 ms: 3.6 ms a token) is an absorbing state");
  dgpp::sched::PrefillLatencyController c;
  c.observe_decode(5, 400);
  require(c.decode_pass(5) == 400 && c.decode_pass(8) == 400 && c.decode_pass(2) == 400 && c.decode_pass(0) == 0,
          "an unmeasured load borrows the nearest measured pass; no decoders, no pass");
  c.observe(5, 0, 128, 128, 464);
  require(c.limit(5, 0, 1000, 256, 4096, 16, 0, 0) == 256,
          "net of the decoders' pass the chunk costs 0.5 ms a token; growth stays bounded at twice the quantum");
  c.observe(5, 0, 256, 256, 528);
  require(c.limit(5, 0, 1000, 256, 4096, 16, 0, 0) == 512, "the ladder climbs");
  c.observe(5, 0, 512, 512, 656);
  require(c.limit(5, 0, 1000, 256, 4096, 16, 0, 0) == 512, "450 ms of room at 0.5 ms a token holds 512 tokens, not 1024");
  require(c.limit(0, 0, 3000, 256, 4096, 16, 0, 0) == 1024,
          "a lone reader is charged no decoders' pass: the first-token allowance at the borrowed rate, growth-bounded");
  c.observe_decode(5, 100);
  require(c.limit(5, 0, 1000, 256, 4096, 16, 0, 0) == 1024, "a cheaper decoders' pass widens the room at once");
  c.observe_decode(5, 800);
  require(c.limit(5, 0, 1000, 256, 4096, 16, 0, 0) == 1024,
          "a dearer one is learned gradually (275 ms after one observation; 800 at once would leave 64)");
  dgpp::sched::PrefillLatencyController alone;
  alone.observe_decode(1, 900);
  alone.observe(1, 0, 256, 256, 1000);
  require(alone.limit(1, 0, 1000, 256, 4096, 16, 0, 0) == 16,
          "decoders that alone miss the target leave the chunk at the alignment");
  alone.observe_decode(1, -1);
  alone.observe_decode(0, 50);
  require(alone.decode_pass(1) == 900, "no pass is learned from a bad duration or from no decoders");
}

DGPP_TEST(scheduler_learns_the_decoders_pass_from_decode_only_ticks) {
  // The engine steps in 30 ms and a chunk adds 20 ms: under a 100 ms decode-gap
  // target the whole 50 ms pass charged to 256 tokens (0.2 ms a token) holds
  // the limit at 256; charged only its own 20 ms (0.08) it may double.
  struct MixedEngine : AdmissionFairEngine {
    bool can_mix_prefill(int, const std::vector<int>& reqs) const override { return !reqs.empty(); }
    std::vector<std::vector<int32_t>> step_batch(const std::vector<int>& reqs) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      return AdmissionFairEngine::step_batch(reqs);
    }
    MixedProgress advance_prefill_and_step(int req, int64_t budget, const std::vector<int>& reqs) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      MixedProgress result;
      result.prefill = advance_prefill(req, budget);
      result.decoded = step_batch(reqs);
      return result;
    }
  } engine;
  engine.arm(0, std::vector<int32_t>(16, 10), 16);
  engine.arm(1, std::vector<int32_t>(2, 20), 2);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_early_admission = true;
  policy.prefill_budget_tokens = 256;
  policy.prefill_idle_budget_tokens = 2048;
  policy.prefill_budget_automatic = true;
  policy.decode_gap_target_ms = 100;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("decoder", 5, 16));
  sched.tick();
  require(sched.meters().prefill_decode_pass_ms == 0, "a tick that admitted is not a decode-only tick");
  sched.tick();
  const double learned = sched.meters().prefill_decode_pass_ms;
  require(learned >= 30 && learned < 45, "a decode-only tick teaches the controller the decoders' pass");
  sched.submit(make_request("reader", 600, 2));
  require(sched.next_prefill_budget() == 256, "the first chunk beside a decoder is the busy budget");
  sched.tick();
  require(sched.meters().prefilling == 1, "the reader is in flight after its first chunk");
  require(sched.meters().prefill_decode_pass_ms == learned, "a mixed tick does not retrain the decoders' pass");
  require(sched.next_prefill_budget() == 512,
          "the chunk is charged what it added (20 ms), not the decoders' 30 ms: the limit doubles");
  sched.cancel("decoder");
  sched.cancel("reader");
  sched.tick();
  require(!sched.has_pending() && engine.pool_blocks_in_use() == 0, "the readers release their resources");
}

DGPP_TEST(scheduler_adaptive_short_group_does_not_replace_full_quantum_estimate) {
  struct GroupEngine : AdmissionFairEngine {
    bool prefill_group_advance() const override { return true; }
    bool prefill_budget_per_reader() const override { return false; }
  };
  for (const int64_t selected : {32, 1024}) {
    GroupEngine engine;
    engine.arm(0, {10}, 1);
    engine.arm(1, {20}, 1);
    dgpp::sched::AdmissionPolicy policy;
    policy.prefill_budget_tokens = 256;
    policy.prefill_idle_budget_tokens = 1024;
    policy.prefill_budget_automatic = true;
    policy.prefill_early_admission = true;
    policy.first_token_target_ms = 3000;
    Scheduler sched(&engine, {}, 0, policy);
    sched.submit(make_request("short-a", 8, 1));
    sched.submit(make_request("short-b", 8, 1));
    sched.tick(selected);
    require(sched.meters().prefill_chunk_computed_tokens == 16 &&
                sched.meters().prefill_chunk_budget_tokens == 16,
            "group trims the offered budget to the prompts' remaining work");
    require(sched.next_prefill_budget() == 256,
            "small completions leave the full-quantum estimate unmeasured, rather than reducing it to 32 tokens");
    require(sched.meters().pool_blocks_in_use == 0, "short group releases its slots and KV");
  }
}

DGPP_TEST(scheduler_adaptive_idle_arrival_keeps_the_full_first_token_allowance) {
  struct MeasuredEngine : ChunkFakeEngine {
    MeasuredEngine() : ChunkFakeEngine(4096) {}
    int64_t prefill_chunk_limit() const override { return 1024; }
    PrefillProgress advance_prefill(int req, int64_t budget) override {
      // Keep the learned limit below the capacity/growth caps so halving
      // the allowance is observable. Compare decisions, not exact timings.
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      return ChunkFakeEngine::advance_prefill(req, budget);
    }
  } engine;
  engine.arm(0, {10}, 1);
  engine.arm(0, {20}, 1);
  dgpp::sched::AdmissionPolicy policy;
  policy.prefill_budget_tokens = 128;
  policy.prefill_idle_budget_tokens = 1024;
  policy.prefill_budget_automatic = true;
  policy.first_token_target_ms = 20;
  Scheduler sched(&engine, {}, 0, policy);
  sched.submit(make_request("calibrate", 512, 1));
  sched.tick(128);
  sched.cancel("calibrate");
  sched.tick();
  const auto idle_limit = sched.next_prefill_budget();
  require(idle_limit && *idle_limit > 2, "calibrated limit leaves room to observe a reduction");
  // Longer than the idle floor keeps the reader in flight after one tick.
  sched.submit(make_request("fresh", 4096, 1));
  require(sched.next_prefill_budget() == idle_limit,
          "an arrival on an idle engine has no previous prefill yield to wait behind");
  sched.tick();
  const auto reading_limit = sched.next_prefill_budget();
  sched.submit(make_request("arrival", 2, 1));
  require(sched.next_prefill_budget() < reading_limit,
          "a queued arrival during prefill still reserves time for its previous yield wait");
  sched.cancel("fresh");
  sched.cancel("arrival");
  sched.tick();
  require(!sched.has_pending() && sched.meters().pool_blocks_in_use == 0,
          "calibration and unfinished readers release resources");
}
