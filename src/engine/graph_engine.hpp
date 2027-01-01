#pragma once
// Graph-based scheduler adapter shared by serving and diagnostic tools.
// It coordinates model capture/replay, distributed picks, speculative
// state, sampling fallbacks and prefix snapshots. All ranks must select
// the same graph variant and execute collectives in the same order.
//
// This header depends on CUDA and bus/verbs types. Host-only service tests
// use a fake engine instead.
#include <algorithm>
#include "engine/graph_pdl.hpp"
#include <array>
#include <deque>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/cpu_wait.hpp"
#include "common/log.hpp"
#include "common/process_memory.hpp"
#include "engine/decode_outputs.hpp"
#include "engine/eager_engine.hpp"
#include "engine/graph_check.hpp"
#include "engine/image_prefill.hpp"
#include "engine/lookup_draft.hpp"
#include "engine/mixed_prefill.hpp"
#include "engine/nvme_tier.hpp"
#include "engine/prefix_arena.hpp"
#include "engine/prefill_cursor.hpp"
#include "engine/prefill_task.hpp"
#include "engine/speculative.hpp"
#include "engine/step_timing.hpp"
#include "engine/tp_bus.hpp"
#include "engine/verify_schedule.hpp"
#include "kernels/device_copy.hpp"
#include "kernels/spec_step.hpp"
#include "net/bus_kernel.hpp"
#include "net/collective_bus.hpp"
#ifdef DGPP_HY41_POSITIONS
#include "spec_positions.hpp"
#endif

namespace dgpp {

// Pins the process's current pages BEFORE the model is constructed — the
// decode loop's host state (tokenizer tables, the bus, this binary) once
// had to survive a load phase that drove every box to its memory
// watermark and had the kernel swapping exactly those pages out
// (2026-09-02: a ~10 ms swap-in fault per shared token, in lockstep across
// ranks). The one-pass loader removed that pressure, and a 1000-step run
// with the pin OFF was indistinguishable (p99 46, 0 stalls, no swap
// traffic) — so this is a belt-and-braces safety net, not a requirement:
// a box whose RLIMIT_MEMLOCK refuses it serves exactly as well, and the
// refusal is informational. Before construction on purpose: the loader's
// checkpoint mmaps do not exist yet, so MCL_CURRENT cannot try to pin
// them. DGPP_MLOCK=off skips the attempt.
inline void pin_serving_process(int rank) {
  if (const char* m = std::getenv("DGPP_MLOCK"); m && std::string(m) == "off") {
    DGPP_LOG_INFO("rank {}: process memory not locked (DGPP_MLOCK=off)", rank);
    return;
  }
  std::string why;
  size_t locked = 0;
  if (lock_process_memory(&why, &locked))
    DGPP_LOG_INFO("rank {}: process memory locked (mlockall MCL_CURRENT, "
                  "{:.0f} MiB)",
                  rank, static_cast<double>(locked) / (1024.0 * 1024.0));
  else
    DGPP_LOG_INFO("rank {}: process memory not locked ({}); serving "
                  "proceeds — the pin is optional",
                  rank, why);
}

// Real-mesh budgets, not loopback budgets (found by the first fabric
// gate run, 2026-08-30: a cold peer's first boundary waits behind
// seconds of cold NVMe weight streaming). The lane watchdog arms from
// each POST, so these bounds measure genuine in-flight stalls only.
// launch_consumers=false: the app drives every collective itself.
// `lat_slot_bytes`: the latency slot sized for the model's widest decode
// boundary — the decode-row ceiling's bf16 rows of its boundary width (GLM: 4096; a
// model whose boundary carries more than the hidden row says so here).
inline net::BusOptions fabric_bus_options(int rank, int world, uint16_t port,
                                          const std::string& peer,
                                          int rendezvous_timeout_ms,
                                          size_t lat_slot_bytes) {
  net::BusOptions o;
  o.world_size = world;
  o.my_rank = rank;
  o.rendezvous_port = port;
  o.rendezvous_host = rank == 0 ? "" : peer;
  o.rendezvous_timeout_ms = rendezvous_timeout_ms;
  o.lat_slots = 8;
  // Phase 2 folds the full fixed row batch in one collective (GLM: eight
  // bf16 hidden-4096 rows = 64 KiB). This is only a transport sizing knob;
  // the latency protocol and element-driven kernels are unchanged.
  o.lat_slot_bytes = lat_slot_bytes;
  // A default bulk segment is bulk_slots x lanes stripes, and each costs the bulk
  // kernel its grid barriers and the wait for the first stripe: 32 slots a
  // lane make a segment of the 64 stripes the kernel's masks hold. A queue
  // pair carries a segment's share of them before any credit returns (the
  // acks ride at the segment's end), so the window is that share.
  o.bulk_slots = 32;
  o.bulk_inflight_per_lane = (o.bulk_slots + world - 1) / std::max(world, 1);
  o.bulk_slot_bytes = 262144;
  o.qp_depth = 1024;
  o.completion_timeout_ms = 120000;
  o.consumer_deadline_s = 60.0;
  o.launch_consumers = false;
  return o;
}

// The fabric pick: this rank's vocab-slice argmax, then the winner
// through bus_greedy_pick — the collective every rank joins in the
// same tick, with the readback invariant that makes a corrupt
// broadcast loud on the exact rank. The float row is hoisted inside
// the returned closure (no per-token device-adjacent allocation; the
// pick scratch is caller-pinned BEFORE the world forms).
inline DecodePick make_fabric_pick(net::CollectiveBus* bus,
                                               int rank, int world,
                                               uint16_t* pick_scratch,
                                               int64_t vocab,
                                               int pick_timeout_ms = 60000) {
  return [bus, rank, world, pick_scratch, vocab, pick_timeout_ms](
             const DecodeOutputs& out) -> int32_t {
    const sample::Candidate local = sample::local_max(
        out.logits.data(), static_cast<int>(out.lm_vocab_count),
        out.lm_vocab_begin);
    const int32_t t = bus_greedy_pick(*bus, rank, world, local,
                                      pick_scratch, pick_timeout_ms);
    if (t < 0 || t >= vocab)
      throw std::runtime_error("fabric pick out of range: " +
                               std::to_string(t));
    return t;
  };
}

// The fabric SAMPLER (M6 6b, the eager engines): the request's penalized
// slice through the exact candidate/LSE fold (bus_sampling_prefix at
// kSamplingCandidates per rank); when the prefix cannot decide, the exact
// fallback — the penalized slices gathered as one bulk collective and the
// same decision over the complete list under the transported normalizer,
// with the same draw — and rank 0's digest echoed either way. Both scratch
// buffers are caller-pinned BEFORE the world forms:
// fabric_sampling_prefix_scratch_elems(world) and
// sampling_gather_scratch_elems(vocab) words.
inline size_t fabric_sampling_prefix_scratch_elems(int world) {
  return sampling_prefix_scratch_elems(world, kSamplingCandidates);
}

inline DecodeSample make_fabric_sample(
    net::CollectiveBus* bus, int rank, int world, uint16_t* prefix_scratch,
    uint16_t* gather_scratch, int64_t vocab, int pick_timeout_ms = 60000) {
  if (bus == nullptr || prefix_scratch == nullptr || gather_scratch == nullptr)
    throw std::invalid_argument("fabric sample: null bus/scratch");
  auto gather_buffer = std::make_shared<std::vector<float>>();
  return [bus, rank, world, prefix_scratch, gather_scratch, vocab,
          pick_timeout_ms, gather_buffer](
             const DecodeOutputs& out,
             const sample::Params& p, sample::Rng& rng,
             const std::vector<int32_t>& context,
             const text::TokenMask* mask, const float* bias) -> sample::Result {
    step_timing::Scope tick(step_timing::kPick);
    const sample::Result r = bus_sample_row(
        *bus, rank, world, out.logits.data(),
        static_cast<int>(out.lm_vocab_count), out.lm_vocab_begin,
        static_cast<int>(vocab), p, rng, context, kSamplingCandidates,
        prefix_scratch, gather_scratch, pick_timeout_ms, gather_buffer.get(),
        mask, bias);
    if (r.token < 0 || r.token >= vocab)
      throw std::runtime_error("fabric sample out of range: " +
                               std::to_string(r.token));
    return r;
  };
}

// The fabric row deciders of the eager SAMPLED speculator (glm_speculative.hpp
// SampledSpeculator): row 0's accept/residual and row 1's sample, each one
// fold plus the gather fallback plus rank 0's digest, in the same order on
// every rank.
inline SpecRow0 make_fabric_spec_row0(
    net::CollectiveBus* bus, int rank, int world, uint16_t* prefix_scratch,
    uint16_t* gather_scratch, int64_t vocab, int pick_timeout_ms = 60000) {
  auto gather_buffer = std::make_shared<std::vector<float>>();
  return [bus, rank, world, prefix_scratch, gather_scratch, vocab,
          pick_timeout_ms, gather_buffer](
             const DecodeOutputs& row0, int32_t draft,
             const sample::Params& p, sample::Rng& rng,
             const std::vector<int32_t>& context)
             -> sample::SpecPrefixDecision {
    step_timing::Scope tick(step_timing::kPick);
    return bus_spec_accept(*bus, rank, world, row0.logits.data(),
                           static_cast<int>(row0.lm_vocab_count),
                           row0.lm_vocab_begin, static_cast<int>(vocab), draft,
                           p, rng, context, kSamplingCandidates,
                           prefix_scratch, gather_scratch, pick_timeout_ms,
                           gather_buffer.get());
  };
}

// M6.6a Phase 2: adaptive scalar/row-batched graphs. Each physical request
// slot lazily gets the exact Phase-1 scalar capture; a fixed batch covers a
// prefix of the slots, with rows [slot, speculative-row] (T=1 plain, T=2
// MTP). Below the crossover the adapter replays each live scalar variant;
// at and above it, one batch replay advances them all. Closed batch slots
// derive position -1 and remain padding. Both paths return one independently
// judged token vector per live slot.
// THE BATCH FAMILY. The 8-row batch at two live requests
// stepped in 96.5 ms against 83 for two scalar replays (41.5 solo): the
// original padding rows paid the fixed graph's stateless compute, expert reads and
// collective width, which is why the crossover sat at four. So the batch
// is recorded per occupancy — 2 slots, 3 slots, and every slot — and the
// smallest family whose slots cover the live ones replays. The scheduler
// fills the lowest free slot, so two live requests usually sit in 0 and
// 1 and pay four rows; a hole from churn (slots 0 and 2) falls to the next
// family up. Each family has its own two parities, end events, stage and
// verdict indices (slots_ + family) and a bus ID per executable.
// Ordinary single-request decode uses its scalar graph;
// mixed prefill may use a one-request compact batch for the decoder tail.
// SAMPLING (M6 6b, the device path): with both sampler scratch tables the
// plain (T=1) graphs carry the on-device sampling pick
// (kernels/glm_sample_pick.hpp) — per-slot device specs and count tables,
// the exact local top-k + slice normalizer, and the verdict that decides
// bit for bit what the host oracle decides or flags a fallback. The
// candidate width is the widest that fits the fixed batch's rows in one
// latency slot (at most kSamplingCandidates). A fallback is served between
// windows exactly as the eager engine's: the penalized row to the host, the
// bulk gather, the complete decision under the transported normalizer with
// the reserved draw, rank 0's digest — and the true token overrides the
// provisional one in the graph's token feed before the next replay. The
// MTP graphs sample too (the T=2 verify's accept test and row-1 sample on
// the device); a fallback there rolls the in-graph draft back to its ring
// snapshot, decides on the host (re-running the verify's second row eagerly
// when a provisionally rejected draft turns out to stand), re-drafts
// eagerly on the true rows and reseeds the [next, draft] feed.
template <class Model>
class GraphEngineAdapter final : public sched::SchedulerEngine {
 private:
  // A replay in flight (2026-09-06, the pipelined replay): launched, its
  // end not yet settled.
  struct Replay {
    int req = -1;             // the scalar slot, or -1 for the batch
    bool batched = false;
    bool mixed = false;       // verify ran eagerly with a prefill; replay its pick/draft tail
    int family = -1;          // the batch family (batched only)
    int parity = 0;          // end event and compact batch map
    int variant = -1;        // physical graph and its bus cells
    std::vector<int> reqs;    // the live slots the replay decided for
    std::vector<int> redrafted;  // slots the host re-drafted: skip their draft verdicts
    uint64_t verdict_seq = 0; // the pinned sequence its verdict node publishes
    // The scheduled verify depth (scalar MTP replays only): the option
    // replayed (-1: the full-depth variant, every replay before 2026-09-14)
    // and the rows its verify decided (1 + the drafts verified).
    int depth_option = -1;
    bool hold_depth = false;  // verify and regenerate the packed width on a scalar replay
    int rows = 0;
    // A batch at per-request depths: the family's total option (-1: none)
    // and the pass's rows over all its slots.
    int rows_option = -1;
    int rows_total = 0;
  };

 public:
  // `grammar_vocab` (optional, M6 6g): the tokenizer's token table; with
  // it and the device sampler the adapter constrains the pick per slot
  // (configure_constraint) — the masks live in a device table the captures
  // bake in, staged before every replay.
  GraphEngineAdapter(Model* model, net::CollectiveBus* bus, int rank, int world,
                     uint16_t* pick_scratch, int64_t vocab, int pick_timeout_ms = 60000,
                     int batch_min_live = 4, uint16_t* sample_prefix_scratch = nullptr,
                     uint16_t* sample_gather_scratch = nullptr,
                     int sampling_candidates_cap = kSamplingCandidates,
                     const text::GrammarVocab* grammar_vocab = nullptr, int prefix_slots = 0,
                     int mtp_depth = 1, bool compact_batches = false, int lookup_tail = 0)
      : compact_batches_(compact_batches),
        model_(model),
        bus_(bus),
        rank_(rank),
        world_(world),
        vocab_(vocab),
        pick_timeout_ms_(pick_timeout_ms),
        sample_prefix_scratch_(sample_prefix_scratch),
        sample_gather_scratch_(sample_gather_scratch),
        grammar_vocab_(grammar_vocab),
        arena_(model, model == nullptr ? 0 : prefix_slots) {
    if (model_ == nullptr || bus_ == nullptr || pick_scratch == nullptr)
      throw std::invalid_argument("graph engine: null model/bus/pick scratch");
    if constexpr (requires { model_->set_prefill_monitor(prefill_monitor()); })
      model_->set_prefill_monitor(prefill_monitor());
    static_assert(kPickMaxRequests <= sched::SchedulerEngine::DecodeBatchStats::kMaxSlots);
    slots_ = model_->max_session_requests();
    // The verify's rows: the pending token plus `mtp_depth` drafts
    // (2026-09-06; depth 1 is the two-row step as built), plus the
    // context-lookup tail (engine.lookup_tail): extra verify rows past the
    // MTP block (a pinned serving mode — fewer batch slots for a longer
    // block while copying). The device chain spans the full width as
    // deeper MTP drafts; a strong lookup match fuses over it instead. Capped
    // by the device picker's kSlots (one slot per draft).
    if (mtp_depth < 1 || 1 + mtp_depth > kSpecRows)
      throw std::invalid_argument("graph engine: mtp depth must be in [1, " +
                                  std::to_string(kSpecRows - 1) + "]");
    if (lookup_tail < 0 || 1 + mtp_depth + lookup_tail > kSpecRows)
      throw std::invalid_argument("graph engine: lookup tail must satisfy 1 + mtp_depth + tail <= " +
                                  std::to_string(kSpecRows));
    // The device picker arms one slot per chain row (slot 0 = the main verdict,
    // 1..depth_ = each draft); DevicePicker::kSlots caps the chain at kSlots-1.
    // The tail positions ride the host feed (lookup history), so only mtp_depth
    // device picks are needed when lookup is on — but the capture loop still
    // arms one slot per draft. Cap the total to keep both paths safe.
    if (!block_ && model_->mtp_enabled() &&
        1 + mtp_depth + lookup_tail > DevicePicker::kSlots)
      throw std::invalid_argument("graph engine: the verify block (1 + mtp_depth + lookup_tail) must fit the " +
                                  std::to_string(DevicePicker::kSlots) + "-slot device picker");
    // The DFlash2 block drafter (2026-10-04): every step verifies the
    // pending token plus the block's drafts, one recorded block forward
    // proposing them all (no draft picks); mtp_depth does not apply.
    int block_drafts = 0;
    if constexpr (requires { model_->dflash2_enabled(); model_->dflash2_drafts(); }) {
      block_ = model_->dflash2_enabled();
      block_drafts = model_->dflash2_drafts();
    }
    if (block_ && model_->mtp_enabled())
      throw std::invalid_argument("graph engine: the block drafter replaces the MTP draft");
    if (block_ && (block_drafts < 1 || 1 + block_drafts > kSpecRows))
      throw std::invalid_argument("graph engine: the drafter's block exceeds the verify rows");
    if (block_ && lookup_tail > 0)
      throw std::invalid_argument("graph engine: the lookup tail needs the MTP block, not the block drafter");
    tail_ = (!block_ && model_->mtp_enabled()) ? lookup_tail : 0;
    if (lookup_tail > 0 && tail_ == 0)
      throw std::invalid_argument("graph engine: the lookup tail needs MTP speculation");
    rows_per_request_ = block_ ? 1 + block_drafts : (model_->mtp_enabled() ? 1 + mtp_depth + tail_ : 1);
    depth_ = rows_per_request_ - 1;  // every verify draft: the MTP block, then the lookup tail
    if constexpr (requires { model_->block_candidates(); }) {
      if (block_) block_cands_ = model_->block_candidates();
    }
    if (slots_ < 1)
      throw std::invalid_argument("graph engine: no request slots");
    prefills_.resize(static_cast<size_t>(slots_));
    drafts_cands_.assign(static_cast<size_t>(slots_), {});
    fed_cands_.assign(static_cast<size_t>(slots_), {});
    // Build the fitting slot prefixes even when the configured capacity
    // exceeds one verify pass. Sparse live sets beyond those prefixes use
    // scalar replays; a family must cover every live physical slot.
    // Past depth 1 the batch needs the family's batched draft chain.
    max_rows_ = model_->max_decode_rows();
    if (slots_ > kPickMaxRequests || rows_per_request_ > max_rows_)
      throw std::invalid_argument("graph engine: request or verify capacity exceeds the model/picker limit");
    const int batch_slots = std::min(slots_, max_rows_ / rows_per_request_);
    batch_unavailable_ =
        batch_slots < 2 ||
        (depth_ > 1 && !Model::kBatchedDraftChain);
    if (!batch_unavailable_) {
      // 2 and 3 slots, then 4 and 6 for the wider recipes (the full GLM-5.3's
      // sixteen-row batch, 2026-09-13: eight slots at depth 1 replayed four
      // live requests on the sixteen-row family — 26–28 tok/s aggregate
      // against the four-slot template's 38–43 — until the 4-slot family
      // covered them), then every slot. The bus bounds the variants:
      // 2 x slots + 2 x families (x the scheduled depth options) <= kBusMaxGraphVariants.
      for (const int k : {2, 3, 4, 6, 8, 12})
        if (k < batch_slots) {
          BatchFamily f;
          f.requests = k;
          families_.push_back(f);
        }
      BatchFamily full;
      full.requests = batch_slots;
      families_.push_back(full);
      // Every slot at a reduced depth (2026-10-02): a block-draft recipe
      // whose slots times the full block exceed the decode batch — six
      // DeepSeek-V4-Flash slots at depth 5 are 36 rows of 32 — still
      // batches all of them at the scheduled depths that fit (five rows
      // each: four drafts). Used under the scheduled verify depth only;
      // verifying fewer drafts than the policy asked is exact. The block-
      // draft families (a confidence head) alone: the shape their recipes
      // reach, and the one measured on the fabric.
      if (Model::kVerifyConfidence && batch_slots < slots_ && depth_ > 1 && max_rows_ / slots_ >= 2) {
        BatchFamily capped;
        capped.requests = slots_;
        capped.max_rows = max_rows_ / slots_;
        families_.push_back(capped);
      }
      // A mixed walk can have just one decoder. Give compatible compact
      // mappings a one-request family so that its native layer and draft
      // work do not include an empty second request. Preserve the number
      // of scheduled depths that fit the bus's variant capacity.
      bool singleton = this->compact_batches();
      if constexpr (requires { Model::compact_batch_compatible(0, 0); })
        singleton = singleton && Model::compact_batch_compatible(2 * rows_per_request_, rows_per_request_);
      const int families_and_slots = slots_ + static_cast<int>(families_.size());
      if (singleton &&
          std::min(depth_, net::kBusMaxGraphVariants / (2 * families_and_slots)) ==
              std::min(depth_, net::kBusMaxGraphVariants / (2 * (families_and_slots + 1)))) {
        BatchFamily one;
        one.requests = 1;
        families_.insert(families_.begin(), one);
      }
      family_steps_.assign(families_.size(), 0);
    }
    slot_mtp_attempts_.assign(static_cast<size_t>(slots_), {});
    slot_mtp_accepts_.assign(static_cast<size_t>(slots_), {});
    prefill_pick_ = make_fabric_pick(bus_, rank_, world, pick_scratch, vocab_,
                                     pick_timeout_ms_);
    if (sample_prefix_scratch_ != nullptr && sample_gather_scratch_ != nullptr) {
      // The planned width, or a lower cap (the loopback gates narrow it so
      // the tiny fixture vocabulary still exercises the fallback).
      if (sampling_candidates_cap < 1 ||
          sampling_candidates_cap > kSampleMaxCandidates)
        throw std::invalid_argument("graph engine: sampling candidates cap");
      candidates_ = device_sample_candidates_that_fit(
          slots_ * rows_per_request_, world_,
          bus_->slot_bytes(net::BusMessageClass::kLatency),
          sampling_candidates_cap);
      if (candidates_ > 0) {
        sampling_ = true;
        prefill_sample_ = make_fabric_sample(
            bus_, rank_, world_, sample_prefix_scratch_,
            sample_gather_scratch_, vocab_, pick_timeout_ms_);
        DGPP_CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&h_specs_),
                                    sizeof(SampleSpec) * slots_));
        for (int i = 0; i < slots_; ++i) h_specs_[i] = SampleSpec{};
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_specs_),
                                sizeof(SampleSpec) * slots_));
        DGPP_CUDA_OK(cudaMemcpy(d_specs_, h_specs_, sizeof(SampleSpec) * slots_,
                                cudaMemcpyHostToDevice));
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_draft_specs_),
                                sizeof(SampleSpec) * slots_));
        DGPP_CUDA_OK(cudaMemcpy(d_draft_specs_, h_specs_, sizeof(SampleSpec) * slots_,
                                cudaMemcpyHostToDevice));
        // The argmax-only head flags (kernels/packq_head.hpp): a slot whose
        // verify (resp. draft) rows need only the argmax, written with the
        // specs; a family without a plane head ignores the setter.
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_head_greedy_), static_cast<size_t>(slots_) * 2));
        DGPP_CUDA_OK(cudaMemset(d_head_greedy_, 0, static_cast<size_t>(slots_) * 2));
        if constexpr (requires { model_->set_head_greedy_flags(d_head_greedy_, d_head_greedy_ + slots_); })
          model_->set_head_greedy_flags(d_head_greedy_, d_head_greedy_ + slots_);
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_counts_),
                                sizeof(int32_t) * slots_ * vocab_));
        DGPP_CUDA_OK(cudaMemset(d_counts_, 0, sizeof(int32_t) * slots_ * vocab_));
        // The logit bias table: one dense row per slot.
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_bias_),
                                sizeof(float) * slots_ * vocab_));
        DGPP_CUDA_OK(cudaMemset(d_bias_, 0, sizeof(float) * slots_ * vocab_));
        DGPP_CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&h_bias_row_),
                                    sizeof(float) * vocab_));
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_prompt_ids_),
                                sizeof(int64_t) * model_->max_context()));
        DGPP_CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&h_prompt_ids_),
                                    sizeof(int64_t) * model_->max_context()));
        DGPP_CUDA_OK(cudaMallocHost(
            reinterpret_cast<void**>(&h_fallback_row_),
            sizeof(float) * model_->lm_vocab_count()));
        // The drafts' proposals: what distribution each draft
        // was drawn from, written by the draft pick and read by the next
        // step's verify (kernels/sample_pick.hpp). The pinned mirror is the
        // host fallback's copy.
        if (spec_enabled()) {
          const size_t n = static_cast<size_t>(slots_) * kSampleProposalSlots;
          DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_proposals_),
                                  sizeof(DraftProposal) * n));
          DGPP_CUDA_OK(cudaMemset(d_proposals_, 0, sizeof(DraftProposal) * n));
          DGPP_CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&h_proposals_),
                                      sizeof(DraftProposal) * n));
          for (size_t i = 0; i < n; ++i) h_proposals_[i] = DraftProposal{};
          // A block drafter's drafts are point masses unless its recorded
          // walk draws them (arm_block_proposals, set_proposal_drafts): the
          // MTP draft pick's own drawing stays off for the block.
          draft_sampled_ = !block_ && proposal_drafts_enabled();
          arm_block_proposals();
        }
        // The verify rows as the pick left them (penalized, masked), kept
        // for the host's MTP fallback: the in-graph draft's head reuses the
        // logits buffer, so after a replay the buffer holds the DRAFT's
        // rows — a fallback deciding over those decides over the wrong
        // distribution. A copy kernel node after the verify pick, before
        // the draft, preserves them ([slots][rows_per_request][count]).
        if (spec_enabled())
          DGPP_CUDA_OK(cudaMalloc(
              reinterpret_cast<void**>(&d_verify_logits_),
              sizeof(float) * static_cast<size_t>(slots_) * rows_per_request_ *
                  model_->lm_vocab_count()));
        // The token masks: one row per physical decode row, the header
        // word 0 (unconstrained) until a grammar stages one.
        mask_stride_ = device_sample_mask_words(static_cast<int>(vocab_));
        const size_t mask_words =
            static_cast<size_t>(slots_) * rows_per_request_ * mask_stride_;
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_masks_),
                                sizeof(uint32_t) * mask_words));
        DGPP_CUDA_OK(cudaMemset(d_masks_, 0, sizeof(uint32_t) * mask_words));
        DGPP_CUDA_OK(cudaMallocHost(reinterpret_cast<void**>(&h_masks_),
                                    sizeof(uint32_t) * mask_words));
        std::fill_n(h_masks_, mask_words, 0u);
        DGPP_LOG_INFO(
            "rank {}: graph engine samples on the device — {} candidates per "
            "rank ({} rows x {} ranks in a {}-byte latency slot; the planned "
            "width is {}); constrained decoding {}",
            rank_, candidates_, slots_ * rows_per_request_, world_,
            bus_->slot_bytes(net::BusMessageClass::kLatency),
            sampling_candidates_cap,
            grammar_vocab_ != nullptr && grammar_vocab_->usable()
                ? "available"
                : "unavailable (no grammar vocabulary)");
      } else {
        DGPP_LOG_WARN(
            "rank {}: graph engine cannot sample — not even one candidate per "
            "rank fits the latency slot for {} rows; greedy only",
            rank_, slots_ * rows_per_request_);
      }
    }
    picker_ = std::make_unique<DevicePicker>(*bus_, rank_, world,
                                                pick_timeout_ms_, candidates_,
                                                max_rows_);
    params_.assign(static_cast<size_t>(slots_), sample::greedy_params());
    rng_.assign(static_cast<size_t>(slots_), sample::Rng{});
    grammar_.resize(static_cast<size_t>(slots_));
    bias_.resize(static_cast<size_t>(slots_));
    masks_.assign(static_cast<size_t>(slots_) * rows_per_request_,
                  text::TokenMask{});
    context_.assign(static_cast<size_t>(slots_), {});
    report_.assign(static_cast<size_t>(slots_), false);
    pending_logprobs_.assign(static_cast<size_t>(slots_), {});
    slot_sampled_.assign(static_cast<size_t>(slots_), 0);
    slot_fallbacks_.assign(static_cast<size_t>(slots_), 0);
    pending_.assign(static_cast<size_t>(slots_), -1);
#ifdef DGPP_HY41_POSITIONS
    replay_tokens_.init(vocab_);
#endif
    drafts_.assign(static_cast<size_t>(slots_),
                   std::vector<int32_t>(static_cast<size_t>(depth_), -1));
    fed_drafts_ = drafts_;
    fed_frozen_.assign(static_cast<size_t>(slots_), 0);
    hop_slot_.assign(static_cast<size_t>(slots_), -1);
    hop_position_.assign(static_cast<size_t>(slots_), 0);
    hop_results_.resize(static_cast<size_t>(slots_));
    live_.assign(static_cast<size_t>(slots_), false);
    prefill_only_.assign(static_cast<size_t>(slots_), false);
    reserved_.assign(static_cast<size_t>(slots_), false);
    scalar_execs_.assign(static_cast<size_t>(slots_), {{nullptr, nullptr}});
    scalar_parity_.assign(static_cast<size_t>(slots_), 0);
    end_events_.assign(static_cast<size_t>(slots_), {{nullptr, nullptr}});
    for (int req = 0; req < slots_; ++req)
      for (int p = 0; p < 2; ++p)
        DGPP_CUDA_OK(cudaEventCreateWithFlags(
            &end_events_[static_cast<size_t>(req)][static_cast<size_t>(p)],
            cudaEventDisableTiming));
    for (BatchFamily& f : families_)
      for (int p = 0; p < 2; ++p)
        DGPP_CUDA_OK(cudaEventCreateWithFlags(
            &f.end_events[static_cast<size_t>(p)], cudaEventDisableTiming));
    {
      // Per slot, and per batch family at slots_ + family.
      const size_t n = static_cast<size_t>(slots_) +
                       std::max<size_t>(families_.size(), 1);
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_verdict_seq_),
                                 sizeof(uint64_t) * n, cudaHostAllocMapped));
      for (size_t i = 0; i < n; ++i) h_verdict_seq_[i] = 0;
      DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_verdict_seq_),
                              sizeof(uint64_t) * n));
      DGPP_CUDA_OK(cudaMemset(d_verdict_seq_, 0, sizeof(uint64_t) * n));
      verdict_seq_.assign(n, 0);
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_stage_seq_),
                                 sizeof(uint64_t) * n, cudaHostAllocMapped));
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_stage_late_),
                                 sizeof(uint32_t) * n, cudaHostAllocMapped));
      for (size_t i = 0; i < n; ++i) {
        h_stage_seq_[i] = 0;
        h_stage_late_[i] = 0;
      }
      DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_stage_seq_),
                              sizeof(uint64_t) * n));
      DGPP_CUDA_OK(cudaMemset(d_stage_seq_, 0, sizeof(uint64_t) * n));
      stage_seq_.assign(n, 0);
    }
    batch_min_live_ = slots_ == 1
                          ? 1
                          : std::clamp(batch_min_live, 1, slots_);
    if (batch_unavailable_) {
      // Never reached by the live count: every step replays a scalar graph.
      batch_min_live_ = slots_ + 1;
      if (depth_ > 1 && !Model::kBatchedDraftChain)
        DGPP_LOG_INFO(
            "rank {}: graph row batch unavailable at mtp depth {} (this "
            "family has no batched chain); every step replays a scalar graph",
            rank_, depth_);
      else
        DGPP_LOG_INFO(
            "rank {}: graph row batch unavailable — {} slot{} x {} rows "
            "exceed the {}-row decode ceiling; every step replays a scalar "
            "graph",
            rank_, slots_, slots_ == 1 ? "" : "s", rows_per_request_,
            max_rows_);
    } else if (batch_min_live_ != batch_min_live)
      DGPP_LOG_INFO(
          "rank {}: graph batch crossover {} clamped to {} — the fixed batch "
          "has {} slot{}, so the batch is selected only at full occupancy",
          rank_, batch_min_live, batch_min_live_, slots_,
          slots_ == 1 ? "" : "s");
    if constexpr (requires { model_->set_graph_batch_min_live(batch_min_live_); })
      model_->set_graph_batch_min_live(batch_min_live_);
  }

  ~GraphEngineAdapter() override {
    if (sampling_)
      DGPP_LOG_INFO(
          "rank {}: graph engine sampling summary — {} sampled decode steps, "
          "{} served by the exact gather fallback ({:.1f}%), {} candidates "
          "per rank",
          rank_, sampled_steps_, fallbacks_,
          sampled_steps_ ? 100.0 * static_cast<double>(fallbacks_) /
                               static_cast<double>(sampled_steps_)
                         : 0.0,
          candidates_);
    try {
      drain();
    } catch (const std::exception& e) {
      DGPP_LOG_WARN("rank {}: graph engine drain at teardown: {}", rank_,
                    e.what());
    }
    if (schedule_) {
      // The narrow option (index 0 when on) verifies and drafts the minimum depth: "1n".
      // The refill option behind it verifies that depth and drafts the block: "1r".
      const auto label = [&](size_t i) {
        return std::format("{}{}", depth_options_[i],
                           sched_narrow_ && i == 0 ? "n" : sched_refill_ && i == 1 ? "r" : "");
      };
      std::string hist;
      for (size_t i = 0; i < depth_options_.size(); ++i)
        hist += std::format("{}{}:{}", i ? " " : "", label(i), sched_hist_[i]);
      std::string bhist;
      for (const BatchFamily& f : families_) {
        bhist += std::format("{}{}-slot batch [", bhist.empty() ? "; " : ", ", f.requests);
        for (size_t i = 0; i < f.sched_hist.size(); ++i)
          bhist += std::format("{}{}:{}", i ? " " : "", label(i), f.sched_hist[i]);
        bhist += "]";
      }
      if (sched_rows_) {
        std::string rhist;
        for (const BatchFamily& f : families_) {
          if (f.rows_totals.empty()) continue;
          rhist += std::format("{}{}-slot batch [", rhist.empty() ? "" : ", ", f.requests);
          bool first = true;
          for (size_t i = 0; i < f.rows_hist.size(); ++i)
            if (f.rows_hist[i] != 0) {
              rhist += std::format("{}{}:{}", first ? "" : " ", f.rows_totals[i], f.rows_hist[i]);
              first = false;
            }
          rhist += "]";
        }
        DGPP_LOG_INFO("rank {}: per-request verify depth summary — batched replays per total of verify rows: {}", rank_,
                      rhist);
      }
      DGPP_LOG_INFO(
          "rank {}: scheduled verify depth summary — scalar replays per depth [{}] "
          "({} steps held at the full block: a fresh or sampled slot{}){}{}",
          rank_, hist, sched_full_forced_,
          sched_narrow_ ? std::format("; {} choices past {} live request(s) took the narrow option", sched_live_forced_,
                                      sched_max_live_)
                        : std::string(),
          bhist,
          sched_adapt_ ? std::format("; lambda ended at {:.4f} tok/ms after {} steps (floor {:.4f})",
                                     lambda_now(), sched_lambda_steps_, sched_lambda_)
                       : std::string());
      DGPP_LOG_INFO("rank {}: {} graph variants recorded, {} of them while serving; {} batched replays of one reduced "
                    "depth",
                    rank_, graph_captures_, late_graph_captures_, reduced_batch_replays_);
      if (lookup_on_ && block_)
        DGPP_LOG_INFO("rank {}: the lookup beyond the draft's reach fed {} passes: the target accepted {} of their {} "
                      "proposals",
                      rank_, lookup_block_fed_, lookup_block_accepted_, lookup_block_rows_);
    }
    for (std::array<cudaGraphExec_t, 2>& execs : scalar_execs_)
      for (cudaGraphExec_t exec : execs)
        if (exec != nullptr) cudaGraphExecDestroy(exec);
    for (std::vector<std::array<cudaGraphExec_t, 2>>& per_slot : sched_execs_)
      for (std::array<cudaGraphExec_t, 2>& execs : per_slot)
        for (cudaGraphExec_t exec : execs)
          if (exec != nullptr) cudaGraphExecDestroy(exec);
    for (BatchFamily& f : families_)
      for (std::array<cudaGraphExec_t, 2>& execs : f.sched_execs)
        for (cudaGraphExec_t exec : execs)
          if (exec != nullptr) cudaGraphExecDestroy(exec);
    for (BatchFamily& f : families_)
      for (std::array<cudaGraphExec_t, 2>& execs : f.rows_execs)
        for (cudaGraphExec_t exec : execs)
          if (exec != nullptr) cudaGraphExecDestroy(exec);
    for (BatchFamily& f : families_)
      for (cudaGraphExec_t exec : f.execs)
        if (exec != nullptr) cudaGraphExecDestroy(exec);
    for (BatchFamily& f : families_)
      for (const auto& execs : f.mixed_execs)
        for (cudaGraphExec_t exec : execs)
          if (exec != nullptr) cudaGraphExecDestroy(exec);
    for (std::array<cudaEvent_t, 2>& events : end_events_)
      for (cudaEvent_t ev : events)
        if (ev != nullptr) cudaEventDestroy(ev);
    for (BatchFamily& f : families_)
      for (cudaEvent_t ev : f.end_events)
        if (ev != nullptr) cudaEventDestroy(ev);
    for (auto& f : families_)
      for (auto* map : f.request_maps)
        if (map) cudaFreeHost(map);
    if (h_verdict_seq_) cudaFreeHost(h_verdict_seq_);
    if (d_verdict_seq_) cudaFree(d_verdict_seq_);
    if (h_stage_seq_) cudaFreeHost(h_stage_seq_);
    if (h_stage_late_) cudaFreeHost(h_stage_late_);
    if (d_stage_seq_) cudaFree(d_stage_seq_);
    if (d_proposals_) cudaFree(d_proposals_);
    if (h_proposals_) cudaFreeHost(h_proposals_);
    if (d_specs_) cudaFree(d_specs_);
    if (h_specs_) cudaFreeHost(h_specs_);
    if (d_counts_) cudaFree(d_counts_);
    if (d_bias_) cudaFree(d_bias_);
    if (h_bias_row_) cudaFreeHost(h_bias_row_);
    if (d_prompt_ids_) cudaFree(d_prompt_ids_);
    if (h_prompt_ids_) cudaFreeHost(h_prompt_ids_);
    if (h_fallback_row_) cudaFreeHost(h_fallback_row_);
    if (d_masks_) cudaFree(d_masks_);
    if (h_masks_) cudaFreeHost(h_masks_);
    if (d_verify_logits_) cudaFree(d_verify_logits_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_margins_) cudaFreeHost(h_margins_);
    if (h_conf_seq_) cudaFreeHost(h_conf_seq_);
    if (d_conf_seq_) cudaFree(d_conf_seq_);
    if (d_draft_specs_) cudaFree(d_draft_specs_);
    if (d_head_greedy_) cudaFree(d_head_greedy_);
    if (d_draft_conf_) cudaFree(d_draft_conf_);
  }
  GraphEngineAdapter(const GraphEngineAdapter&) = delete;
  GraphEngineAdapter& operator=(const GraphEngineAdapter&) = delete;

  int max_concurrent_requests() const override { return slots_; }
  int decode_batch_capacity() const override { return slots_; }
  // The MTP verify writes two rows per step (next and the draft).
  int max_tokens_per_step() const override { return rows_per_request_; }
  MtpAcceptance mtp_acceptance() const override {
    MtpAcceptance a;
    a.depth = rows_per_request_ - 1;
    for (int r = 0; r <= MtpAcceptance::kMissRanks; ++r) a.miss_rank[r] = miss_rank_[r];
    for (int p = 0; p < a.depth; ++p) {
      a.attempts[p] = mtp_attempts_[static_cast<size_t>(p)];
      a.accepts[p] = mtp_accepts_[static_cast<size_t>(p)];
    }
    a.lookup_fused = lookup_fused_steps_;
    a.lookup_agree_fused = lookup_agree_fused_steps_;
    a.lookup_sampled_fused = lookup_sampled_fused_steps_;
    return a;
  }
  MtpAcceptance mtp_acceptance(int req) const override {
    MtpAcceptance a;
    if (req < 0 || req >= slots_) return a;
    a.depth = rows_per_request_ - 1;
    for (int p = 0; p < a.depth; ++p) {
      a.attempts[p] = slot_mtp_attempts_[static_cast<size_t>(req)][static_cast<size_t>(p)];
      a.accepts[p] = slot_mtp_accepts_[static_cast<size_t>(req)][static_cast<size_t>(p)];
    }
    return a;
  }
  sched::SchedulerEngine::DecodeBatchStats decode_batch_stats() const override {
    return decode_batch_stats_;
  }
  int batch_min_live() const { return batch_min_live_; }
  // The batch families' slot counts, ascending (empty: scalar only), and
  // the steps each replayed — the gates' evidence that a family ran.
  std::vector<int> batch_families() const {
    std::vector<int> out;
    for (const BatchFamily& f : families_) out.push_back(f.requests);
    return out;
  }
  uint64_t batch_family_steps(int family) const {
    return family_steps_.at(static_cast<size_t>(family));
  }
  int sampling_candidates() const { return candidates_; }

  // ---- confidence-scheduled verify depth (2026-09-14) -----------------------
  // engine/verify_schedule.hpp over the family's confidence head
  // (Model::kVerifyConfidence): a scalar MTP replay verifies only the
  // leading drafts whose prefix survival beats the value of a verify row,
  // on a variant captured at that depth; the block still drafts its full
  // width and the committed transcript is the plain greedy one at every
  // depth (a draft not verified is decoded next step). OFF unless
  // configured here — every existing configuration keeps its captures and
  // its replay path unchanged — and only for greedy slots (a sampled slot
  // verifies its whole block; its fallback machinery is untouched). Call
  // before the first capture (warm_captures). `row_ms` is the cost of one
  // verify row, `lambda_tok_per_ms` the value of decode time (the achieved
  // throughput; the reservation rate verify_reservation_lambda(base, row)
  // before it is measured) — the same constants on every rank, so every
  // rank derives the same depth from the replicated confidence.
  // `min_depth`: block drafters and native DSpark can verify the pending
  // token alone and draft the next block when the first draft costs too much.
  // The depth options: every depth in [min_depth, depth] when the bus's
  // graph-variant budget (kBusMaxGraphVariants: two per slot per option
  // plus two per batch family) holds them — and `max_options`
  // (engine.mtp_schedule_options, 0 = the budget's count) caps them — else
  // an even spread that always keeps the full block; a policy depth rounds
  // UP to the next option (never fewer drafts than the policy asked —
  // exact either way).
  // base_ms + adapt: lambda follows the modeled throughput (an EWMA of
  // committed / (base + rows.row) over the MTP steps, floored at
  // lambda_tok_per_ms; verify_schedule.hpp) instead of standing at the
  // configured constant — the fixed point differs per concurrency.
  // The sampled requests' draft rule (engine.mtp_draft): draws from the
  // draft's distribution under the ratio verify, or the draft's argmax under
  // the P(draft) accept. Both preserve the target distribution; which commits
  // more tokens per pass is the draft head's calibration (a DSpark block's
  // argmax is the better proposal: 2.45 against 2.17 tokens per pass at
  // temperature 1, 2026-10-01). Before the first capture.
  void set_proposal_drafts(bool on) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error("graph engine: set_proposal_drafts after a capture");
    proposal_drafts_ = on;
    draft_sampled_ = d_proposals_ != nullptr && !block_ && proposal_drafts_enabled();
    arm_block_proposals();
  }
  // engine.lookup_draft (context-lookup drafting): fuse a
  // prompt-history match into the MTP drafts. A strong
  // match (match_len >= nstrong) is taken on its own; a weak one only
  // when its first `agree` tokens equal the device's own picks (see
  // maybe_fuse_lookup). Same verify rows — throughput only, never the
  // output on greedy slots. Sampled lookup is model opt-in and uses
  // complete strong matches chosen independently of the neural draws.
  // A firing step reseeds the
  // slot's persistent feed (stream-ordered, no drain); silent steps cost
  // one index lookup. May be set any time before serving (drains first).
  //
  // A block drafter takes the lookup only for text its draft cannot read
  // (maybe_feed_lookup_block). A draft model reads a window of the context
  // behind its block, and where an answer repeats text from further back
  // its proposals fail though the text is there to copy: Ergo's DSpark
  // draft reads 32,768 positions and the target accepts 4.8 of its 7
  // proposals on a file it repeats from 39,000 tokens back, against 7.0 of
  // 7 when the file is in the draft's sight (2026-12-09). Inside the
  // window the draft is the better proposer, a lookup there loses 4 to 8 %
  // on diffs and quoted text, so the lookup stands in only beyond it.
  // `block_reach` (tests): the positions the draft reads, in place of the
  // drafter's own (-1).
  void set_lookup_drafts(bool on, int nmin = 6, int nstrong = 8, int agree = 2, int64_t block_reach = -1) {
    drain();
    if (nmin < 1 || nstrong < nmin || agree < 0)
      throw std::invalid_argument("graph engine: lookup thresholds must satisfy 1 <= nmin <= nstrong");
    lookup_on_ = on;
    lookup_nmin_ = nmin;
    lookup_nstrong_ = nstrong;
    lookup_agree_ = agree;
    lookup_block_reach_ = block_reach;
    lookup_hist_.assign(on ? static_cast<size_t>(slots_) : 0, {});
    lookup_fused_steps_ = 0;
    lookup_agree_fused_steps_ = 0;
    lookup_sampled_fused_steps_ = 0;
    lookup_block_fed_ = lookup_block_rows_ = lookup_block_accepted_ = 0;
  }
  uint64_t lookup_fused_steps() const { return lookup_fused_steps_; }
  // The passes a block drafter's lookup fed, and what the target accepted of them.
  uint64_t lookup_block_fed() const { return lookup_block_fed_; }
  uint64_t lookup_block_accepted() const { return lookup_block_accepted_; }
  // The block drafter's sampled proposals: the model's recorded walk reads
  // the slots' specs and writes the drawn-from sets to the proposal rows
  // the next verify tests against (the ratio rule); off, the walk is the
  // argmax and the plain P(draft) rule applies.
  void arm_block_proposals() {
    if (!block_) return;
    const bool on = sampling_ && d_proposals_ != nullptr && d_specs_ != nullptr && proposal_drafts_enabled();
    if constexpr (requires { model_->dflash2_arm_proposals(d_specs_, d_proposals_, h_proposals_, int{}); }) {
      model_->dflash2_arm_proposals(on ? d_specs_ : nullptr, on ? d_proposals_ : nullptr,
                                    on ? h_proposals_ : nullptr, kSampleProposalSlots);
    }
  }
  // engine.dflash_batch_rows (2026-10-05): the verify rows a row-batched
  // step of the block drafter may hold. A family whose slots times the
  // block exceed it verifies the first floor(budget / slots) - 1 drafts of
  // every slot's block (the reduced-depth variants the scheduled verify
  // depth uses: the persistent feed keeps the whole block, the variant
  // reads it compacted); verifying fewer drafts than proposed is exact.
  // Eight drafter slots at eight rows cost 142 ms a step on four Sparks
  // against the MTP depth-3 template's 84 at 32 rows; the budget trades
  // the deep block for a short step when many slots are live. 0: every
  // family verifies the whole block. Before the first capture.
  void configure_block_rows_budget(int budget) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error("graph engine: configure_block_rows_budget after a capture");
    if (budget < 0) throw std::invalid_argument("graph engine: the block rows budget must be >= 0");
    block_rows_budget_ = 0;
    if (!block_ || budget == 0 || families_.empty()) return;
    if (schedule_)
      throw std::invalid_argument("engine.dflash_batch_rows and engine.mtp_schedule are exclusive (the schedule sets the rows)");
    // The depth options: every family's rows under the budget, and the full block.
    std::vector<int> depths;
    for (const BatchFamily& f : families_) {
      const int rows = std::max(2, std::min(rows_per_request_, budget / std::max(1, f.requests)));
      depths.push_back(rows - 1);
    }
    depths.push_back(depth_);
    std::sort(depths.begin(), depths.end());
    depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
    const int variants_per_depth = 2 * (slots_ + static_cast<int>(families_.size()));
    if (variants_per_depth * static_cast<int>(depths.size()) > net::kBusMaxGraphVariants)
      throw std::invalid_argument(
          "engine.dflash_batch_rows: " + std::to_string(depths.size()) + " verify depths over " +
          std::to_string(families_.size()) + " batch families need " +
          std::to_string(variants_per_depth * static_cast<int>(depths.size())) +
          " graph variants, exceeding the bus's " + std::to_string(net::kBusMaxGraphVariants));
    depth_options_ = depths;
    sched_execs_.assign(static_cast<size_t>(slots_),
                        std::vector<std::array<cudaGraphExec_t, 2>>(depth_options_.size() - 1, {{nullptr, nullptr}}));
    sched_hist_.assign(depth_options_.size(), 0);
    for (BatchFamily& f : families_) {
      f.sched_execs.assign(depth_options_.size() - 1, {{nullptr, nullptr}});
      f.sched_hist.assign(depth_options_.size(), 0);
    }
    block_rows_budget_ = budget;
    std::string opts;
    for (const int d : depth_options_) opts += (opts.empty() ? "" : ",") + std::to_string(d);
    DGPP_LOG_INFO("rank {}: the block drafter's batches verify within {} rows a step (depth options {}; "
                  "a family past the budget verifies the first drafts of every slot's block)",
                  rank_, budget, opts);
  }
  int block_rows_budget() const { return block_rows_budget_; }
  // engine.mtp_verify: the sampled chain's rule — block verification
  // (sample::block_verify, the drafts decided jointly; exact, never fewer
  // tokens in expectation) or the token-by-token test. Before the first
  // capture (the verdict node bakes it in).
  // engine.decode_pdl: the decode graph's kernel edges programmatic (graph_pdl.hpp), set before the first capture.
  void set_decode_pdl(bool on) { decode_pdl_ = on; }
  bool decode_pdl() const { return decode_pdl_; }
  bool decode_pdl_ = true;
  void set_block_verify(bool on) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error("graph engine: set_block_verify after a capture");
    block_verify_ = on;
  }
  bool block_verify() const { return block_verify_; }
  // engine.mtp_draft_temperature: the drawn drafts' temperature as a
  // fraction of the request's, for the MTP draft pick and the block
  // drafter's walk alike. Takes effect at the next configure_sampling.
  void set_proposal_temperature_scale(float scale) {
    if (!(scale > 0.f && scale <= 4.f))
      throw std::invalid_argument("graph engine: the proposal temperature scale must be in (0, 4]");
    proposal_temp_scale_ = scale;
  }
  // engine.mtp_schedule_sampled_scale: a sampled slot follows the schedule
  // too, its acceptance per position this fraction of the confidence
  // head's (0, the engine's default: it verifies the whole block). Takes
  // effect with argmax drafts (set_proposal_drafts(false)), and with drawn
  // ones under set_sampled_schedule_drawn. Before the first capture.
  // engine.mtp_schedule_per_request: a batched step verifies each request's
  // own depth in the one pass (verify_schedule.hpp,
  // scheduled_verify_rows_batch) on a graph captured for the pass's total
  // rows, where the schedule otherwise takes one depth for the batch. After
  // configure_verify_schedule and before the first capture. For a family
  // that declares kRaggedVerify and schedules from depth 0.
  // On the sampling picker the pass records the sampling verdict over the
  // requests' spans. A fresh slot, or a sampled one the schedule does not
  // cover, verifies its whole block beside the others' own depths. A step
  // with a prefill group or on a depth-capped family keeps the one-depth
  // replay.
  // A scheduled step normally waits for the previous draft's confidence
  // near the end of its graph. Reuse one executable per shape when that
  // overlap is worth less than the memory of a second copy. A mapped
  // replay reads its pinned map once at the start, before its verdict.
  void configure_schedule_per_request(bool on, bool reuse_graphs = false, bool adapt_scalar = false) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error("graph engine: configure_schedule_per_request after a capture");
    sched_rows_ = false;
    hold_variant0_ = -1;
    verify_progress_.clear();
    verify_burst_ = {};
    if (h_margins_) {
      DGPP_CUDA_OK(cudaFreeHost(h_margins_));
      h_margins_ = nullptr;
    }
    graph_copies_ = 2;
    for (BatchFamily& f : families_) {
      f.rows_totals.clear();
      f.rows_execs.clear();
      f.rows_hist.clear();
    }
    if (!on) return;
    if (!schedule_ || (!block_ && !Model::kVerifyConfidence && !ragged_chain()) ||
        sched_min_depth_ != 0 || sched_narrow_)
      throw std::invalid_argument("engine.mtp_schedule_per_request needs engine.mtp_schedule with a supported drafter and "
                                  "engine.mtp_schedule_min_depth 0");
    if (!ragged_verify())
      throw std::invalid_argument("engine.mtp_schedule_per_request: this family keeps equal rows a request in a pass");
    // Packed graphs follow the fixed and mixed executables.
    const int copies = reuse_graphs ? 1 : 2;
    const int depths = std::max(1, static_cast<int>(depth_options_.size()));
    const int family_count = static_cast<int>(families_.size());
    int variant = VerifyGraphIds{slots_, family_count, depths, copies}.packed_begin();
    std::string shape;
    for (BatchFamily& f : families_) {
      if (f.max_rows > 0) continue;
      f.rows_totals = verify_rows_totals(f.requests, packed_depth(), max_rows_);
      f.rows_variant0 = variant;
      variant += copies * static_cast<int>(f.rows_totals.size());
      f.rows_execs.assign(f.rows_totals.size(), {{nullptr, nullptr}});
      f.rows_hist.assign(f.rows_totals.size(), 0);
      shape += std::format("{}{} slots up to {} rows", shape.empty() ? "" : ", ", f.requests, f.rows_totals.back());
    }
    if (variant > net::kBusMaxGraphVariants)
      throw std::invalid_argument(std::format(
          "engine.mtp_schedule_per_request needs {} graph variants and the bus holds {}: lower "
          "engine.mtp_schedule_options",
          variant, net::kBusMaxGraphVariants));
    sched_certain_.assign(static_cast<size_t>(std::max(1, depth_)), 30.0f);  // a logit of 30: survival 1
    sched_rows_ = true;
    if constexpr (requires { Model::balance_verify(depth_); })
      if (Model::balance_verify(packed_depth())) verify_progress_.resize(slots_);
    if constexpr (requires { typename Model::BatchVerifyPolicy; })
      if (sched_adapt_ && Model::BatchVerifyPolicy::enabled(world_, slots_, depth_))
        verify_progress_.resize(slots_);
    // Keep margins separate so sampled requests, eager drafts and
    // scheduling hooks still see the original confidence.
    if (adapt_scalar && Model::kVerifyConfidence && !verify_progress_.empty() && conf_rows_ == depth_ && !block_ &&
        sched_adapt_ && !proposal_drafts_enabled()) {
      const size_t entries = static_cast<size_t>(slots_) * conf_rows_;
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_margins_), sizeof(float) * entries,
                                 cudaHostAllocMapped));
      std::fill_n(h_margins_, entries, -1.f);
      DGPP_LOG_INFO("rank {}: adaptive DSpark verification with draft margins", rank_);
    }
    // Reserve a scalar graph per slot after all packed IDs. A sparse
    // option set may omit the transition depth. Keep the existing
    // growth rule in that case or if the extra graphs would not fit.
    if constexpr (requires { Model::grow_solo_chain(false, 0, 0, 0); }) {
      if (wide_chain() && std::binary_search(depth_options_.begin(), depth_options_.end(), packed_depth()) &&
          variant + slots_ * copies <= net::kBusMaxGraphVariants) {
        hold_variant0_ = variant;
        variant += slots_ * copies;
        for (auto& slot : sched_execs_) slot.resize(depth_options_.size(), {{nullptr, nullptr}});
      }
    }
    graph_copies_ = copies;
    DGPP_LOG_INFO("rank {}: scheduled verify depth by request in a batch ({}; {} bus IDs, {} graph copies per shape)",
                  rank_, shape, variant, graph_copies_);
  }

  // engine.mtp_schedule_best_option: between the recorded depths, the one
  // of the largest expected gain in place of the next deeper one
  // (verify_schedule.hpp, scheduled_verify_best_option). Throughput only:
  // a slot commits its greedy prefix at any depth.
  void set_schedule_best_option(bool on) { sched_best_option_ = on; }
  void set_sampled_schedule_scale(float scale) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error("graph engine: set_sampled_schedule_scale after a capture");
    if (!(scale >= 0.f && scale <= 1.f))
      throw std::invalid_argument("graph engine: the sampled schedule scale must be in [0, 1]");
    sched_sampled_scale_ = scale;
  }
  // engine.mtp_schedule_drawn: a sampled slot whose drafts are draws follows
  // the schedule as well, at the same scale of the head's acceptance. The
  // head scored the block's argmax, so the scale stands in for the draw's
  // own acceptance (Ergo's DSpark at a draft temperature of 0.5: 0.68 of
  // first draws accepted where the head says 0.70, 2026-12-09). The ratio
  // test needs the decision to be independent of the draw. A chain
  // without a confidence head uses past acceptances instead of the
  // current sample's probability. Configure before the first capture.
  void set_sampled_schedule_drawn(bool on) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error("graph engine: set_sampled_schedule_drawn after a capture");
    sched_sampled_drawn_ = on;
  }
  void configure_verify_schedule(bool on, float row_ms, float lambda_tok_per_ms,
                                 int min_depth = 1, float base_ms = 0.f, bool adapt = false,
                                 int max_options = 0, int max_live = 0) {
    drain();
    for (const std::array<cudaGraphExec_t, 2>& e : scalar_execs_)
      if (e[0] != nullptr)
        throw std::logic_error(
            "graph engine: configure_verify_schedule after a capture");
    sched_narrow_ = false;
    sched_refill_ = false;
    draft_full_path_ = false;
    sched_max_live_ = 0;
    record_drafts_ = 0;
    solo_rates_.clear();
    if (!on) {
      schedule_ = false;
      depth_options_.clear();
      return;
    }
    if (max_live < 0)
      throw std::invalid_argument("graph engine: the scheduled verify depth's max_live must be >= 0");
    if (max_live > 0 && block_)
      throw std::invalid_argument(
          "engine.mtp_schedule_max_live is for a chained drafter: a block drafter writes its block in one "
          "forward, so a step that verifies fewer drafts saves no drafting");
    if (tail_ > 0)
      throw std::invalid_argument(
          "graph engine: the scheduled verify depth needs the MTP block alone (confidence covers no lookup tail); "
          "run the tail pinned or the schedule without it");
    {
      if (!spec_enabled() || depth_ < 1)
        throw std::invalid_argument(
            "graph engine: the scheduled verify depth needs MTP or the block drafter");
      if (!(row_ms > 0.f) || !(lambda_tok_per_ms > 0.f))
        throw std::invalid_argument(
            "graph engine: the scheduled verify depth needs row_ms > 0 and "
            "lambda > 0");
      const bool allow_zero = block_ || (ragged_verify() && (Model::kVerifyConfidence || ragged_chain()) && max_live == 0);
      if (min_depth < (allow_zero ? 0 : 1) || min_depth > depth_)
        throw std::invalid_argument(
            allow_zero ? "graph engine: the scheduled verify depth's min_depth must be in [0, depth]"
                       : "graph engine: the scheduled verify depth's min_depth must be in [1, depth]");
      // Validate capacity before allocating confidence buffers or changing
      // draft reporting: a rejected schedule leaves ordinary MTP usable.
      const int variants_per_depth = 2 * (slots_ + static_cast<int>(families_.size()));
      // The narrow option (max_live > 0) is one more set of variants.
      const int fit = net::kBusMaxGraphVariants / variants_per_depth - (max_live > 0 ? 1 : 0);
      const int span = depth_ - min_depth + 1;
      if (fit < 2)
        throw std::invalid_argument(
            "engine.mtp_schedule=true is unsupported with engine.max_concurrency=" +
            std::to_string(slots_) + " and engine.mtp_depth=" + std::to_string(depth_) + ": " +
            std::to_string(families_.size()) + " batch families require " +
            std::to_string(2 * variants_per_depth) +
            " graph variants for two verify depths, exceeding the limit of " +
            std::to_string(net::kBusMaxGraphVariants) +
            ". Set engine.mtp_schedule=false to keep this concurrency and MTP depth, "
            "or reduce engine.max_concurrency.");
      if (span < 2)
        throw std::invalid_argument(
            "engine.mtp_schedule=true requires engine.mtp_schedule_min_depth < engine.mtp_depth; "
            "set engine.mtp_schedule=false to use a fixed verify depth.");
      // engine.mtp_schedule_options (2026-10-23): at most this many
      // options, the same spread — a budget raised for sixteen slots made
      // every depth an option, and the depth-2 option on the DSpark block
      // cost the C1 code class 8 % of its tokens a step (the confidence
      // under-reads the third row there; the three-option set rounds a
      // policy depth of 2 up to 3).
      const int options = std::max(1, max_options > 0 ? std::min({span, fit, max_options}) : std::min(span, fit));
      VerifyDepthOptions set = verify_depth_option_set(depth_, min_depth, options, max_live > 0);
      sched_refill_ = set.refill();
      if (block_) {
        if constexpr (requires { model_->dflash2_confidence(); }) {
          if (model_->dflash2_confidence() == nullptr)
            throw std::invalid_argument("engine.mtp_schedule requires a drafter with confidence scores; DFlash v1 has none");
        }
        // The block drafter: the selector walk writes every draft's
        // confidence (the model's [slot][drafts] table, read by
        // record_confidence_publish); no draft-head path.
        conf_rows_ = depth_;
      } else if constexpr (Model::kVerifyConfidence) {
        conf_rows_ = model_->confidence_rows();
      } else if (live_only_schedule()) {
        // A single policy depth leaves only the live limit and the
        // available drafts to decide. Keep the ordinary draft picker.
        conf_rows_ = depth_;
      } else {
        // No confidence head: the draft head's own probability of its
        // pick, off the sampler's full path (needs the device sampler).
        if (!sampling_)
          throw std::invalid_argument(
              "graph engine: this family has no confidence head; the "
              "scheduled verify depth takes the draft head's probabilities "
              "from the device sampler, which this engine has not");
        conf_rows_ = depth_;
        draft_full_path_ = true;
        if (d_draft_conf_ == nullptr)
          DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_draft_conf_),
                                  sizeof(float) * static_cast<size_t>(slots_) * conf_rows_));
        // The draft picks' spec table: every slot's spec reporting logprobs.
        for (int req = 0; req < slots_; ++req) push_spec(req, h_specs_[req]);
      }
      if (conf_rows_ < depth_ || conf_rows_ > 32)
        throw std::invalid_argument(
            "graph engine: the confidence covers " +
            std::to_string(conf_rows_) + " positions, the verify depth is " +
            std::to_string(depth_));
      // engine.mtp_schedule_max_live (2026-11-15): past that many live
      // requests a step takes the NARROW option, index 0 — the minimum
      // depth verified and the minimum depth drafted, the graph a fixed
      // depth of min_depth would replay. A reduced option still drafts the
      // whole block (the next step may verify all of it), and a chained
      // draft is a forward of the draft layer and its head: 2.0-2.2 ms a
      // pass on GLM-5.3 at one request, paid by every step that then
      // verifies one draft. With several requests sharing a pass the
      // deeper verify measured level to -6 % (two live) against one draft,
      // so those steps keep the fixed minimum's cost exactly.
      // A slot leaves a narrow step holding min_depth drafts, and its next
      // step verifies within them and drafts the block again: the policy's
      // minimum-depth option, or the REFILL option the set carries when the
      // policy has none (one option, the full block). The refill option
      // stands only beside that single option, so the set stays within the
      // two options and the narrow one that `fit` was checked to hold
      // (verify_schedule.hpp).
      depth_options_ = std::move(set.depths);
      if (max_live > 0) {
        sched_narrow_ = true;
        sched_max_live_ = max_live;
      }
      drafts_avail_.assign(static_cast<size_t>(slots_), depth_);
      sched_live_forced_ = 0;
      step_live_ = 0;
      if (adapt && !(base_ms >= 0.f))
        throw std::invalid_argument("graph engine: the adaptive lambda needs base_ms >= 0");
      schedule_ = true;
      sched_row_ms_ = row_ms;
      sched_lambda_ = lambda_tok_per_ms;
      sched_min_depth_ = min_depth;
      sched_base_ms_ = base_ms;
      sched_adapt_ = adapt && !live_only_schedule();
      sched_lambda_live_ = lambda_tok_per_ms;
      verify_burst_ = {};
      sched_lambda_steps_ = 0;
      if constexpr (requires { model_->solo_verify_calibration(depth_options_); }) {
        if (block_ && sched_adapt_ && first_policy_option() == 0) {
          solo_calibration_ = model_->solo_verify_calibration(depth_options_);
          if (solo_calibration_.context_limit > 0) solo_rates_.resize(slots_);
        }
      }
      if (!live_only_schedule() && h_conf_ == nullptr) {
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_conf_),
                                   sizeof(float) * static_cast<size_t>(slots_) * conf_rows_,
                                   cudaHostAllocMapped));
        std::fill_n(h_conf_, static_cast<size_t>(slots_) * conf_rows_, 0.f);
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&h_conf_seq_),
                                   sizeof(uint64_t) * slots_, cudaHostAllocMapped));
        for (int i = 0; i < slots_; ++i) h_conf_seq_[i] = 0;
        DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_conf_seq_),
                                sizeof(uint64_t) * slots_));
        DGPP_CUDA_OK(cudaMemset(d_conf_seq_, 0, sizeof(uint64_t) * slots_));
      }
      conf_seq_.assign(static_cast<size_t>(slots_), 0);
      conf_stale_.assign(static_cast<size_t>(slots_), true);
      sched_execs_.assign(
          static_cast<size_t>(slots_),
          std::vector<std::array<cudaGraphExec_t, 2>>(
              depth_options_.size() - 1, {{nullptr, nullptr}}));
      sched_hist_.assign(depth_options_.size(), 0);
      for (BatchFamily& f : families_) {
        // A block drafter may need more rows of feed storage than the
        // target's fast verification kernels handle. Use the existing
        // depth-capped family only when the schedule has a fitting option.
        if constexpr (requires { model_->preferred_verify_rows(); }) {
          if (block_ && !f.max_rows) {
            const int cap = model_->preferred_verify_rows() / f.requests;
            if (cap >= 1 + depth_options_[first_sched_option()] && cap < rows_per_request_)
              f.max_rows = cap;
          }
        }
        f.sched_execs.assign(depth_options_.size() - 1, {{nullptr, nullptr}});
        f.sched_hist.assign(depth_options_.size(), 0);
      }
      sched_full_forced_ = 0;
      if (live_only_schedule()) {
        DGPP_LOG_INFO("rank {}: verify and draft {} above {} live requests, otherwise refill and resume depth {}",
                      rank_, sched_min_depth_, sched_max_live_, depth_);
        return;
      }
      std::string opts;
      for (size_t i = static_cast<size_t>(first_policy_option()); i < depth_options_.size(); ++i)
        opts += (opts.empty() ? "" : ",") + std::to_string(depth_options_[i]);
      DGPP_LOG_INFO(
          "rank {}: scheduled verify depth on — options [{}] of the {}-draft "
          "block{} (threshold: prefix survival > {:.3f} = {:.4f} tok/ms x {:.2f} "
          "ms/row{}), {}; the confidence is {}",
          rank_, opts, depth_,
          sched_narrow_ ? std::format(", and past {} live request(s) a step verifies and drafts {} only{}", sched_max_live_,
                                      sched_min_depth_,
                                      sched_refill_ ? std::format(", after which a request's next step verifies {} and "
                                                                  "drafts the block again",
                                                                  sched_min_depth_)
                                                    : std::string())
                        : std::string(),
          sched_lambda_ * sched_row_ms_, sched_lambda_,
          sched_row_ms_,
          sched_adapt_ ? std::format("; lambda adaptive over base {:.1f} + rows x row ms, floored there",
                                     sched_base_ms_)
                       : std::string(),
          sampled_slots_scheduled()
              ? std::format("greedy slots, and sampled slots at {:.2f} of {}", sched_sampled_scale_,
                            draft_full_path_ && proposal_drafts_enabled() ? "prior prefix acceptance"
                                                                          : "the head's acceptance")
              : std::string("greedy slots only"),
          draft_full_path_ ? "the draft head's own probabilities"
                           : "the model's confidence head");
    }
  }
  // Per option, the batched replays of family `family` at that depth.
  std::vector<uint64_t> verify_depth_histogram_batch(int family) const {
    return families_.at(static_cast<size_t>(family)).sched_hist;
  }
  bool verify_schedule() const { return schedule_; }
  const std::vector<int>& verify_depth_options() const { return depth_options_; }
  // Per option, the scalar replays that verified at that depth.
  std::vector<uint64_t> verify_depth_histogram() const { return sched_hist_; }
  // Tests: replaces the policy's depth (req, the policy's depth, the slot's
  // confidence logits, their count) -> the depth to verify (clamped to
  // [min_depth, depth] and to the drafts the slot holds, then rounded up to
  // an option within them).
  void set_verify_depth_hook(
      std::function<int(int, int, const float*, int)> hook) {
    depth_hook_ = std::move(hook);
  }

  bool supports_sampling() const override { return sampling_; }
  void configure_output_budget(int req, int tokens) override {
    check_req(req);
    prefill_only_[req] = tokens == 1;
    if (!solo_rates_.empty())
      solo_rates_[req] = {tokens > 0 ? tokens - 1 : 0, solo_calibration_.initial_row_price / sched_row_ms_};
    if (!verify_progress_.empty()) verify_progress_[req] = {tokens > 0 ? tokens - 1 : 0};
  }
  bool supports_logprobs() const override { return sampling_; }
  bool supports_loop_guidance() const override {
    if constexpr (requires { model_->loop_guidance(); }) return model_->loop_guidance();
    return false;
  }
  void configure_sampling(int req, const sample::Params& sampling,
                          uint64_t seed) override {
    check_req(req);
    sample::validate_params(sampling);
    // A looped family's guidance strength reaches the slot with the spec,
    // before the prefill: the model applies it to the logits every pick reads.
    if constexpr (requires { model_->configure_loop_guidance(req, 0.0f); })
      model_->configure_loop_guidance(
          req, sampling.loop_guidance < 0.0f ? model_->loop_guidance_default() : sampling.loop_guidance);
    else if (sampling.loop_guidance > 0.0f)
      throw std::logic_error("graph engine: this family has no loop guidance");
    if (sampling.temperature > 0.0f && !sampling_)
      throw std::logic_error(
          "graph engine: no device sampler (engines without the sampler "
          "scratch are greedy-only)");
    params_[static_cast<size_t>(req)] = sampling;
    rng_[static_cast<size_t>(req)] = sample::Rng{seed, 0};
    context_[static_cast<size_t>(req)].clear();
    report_[static_cast<size_t>(req)] = false;
    pending_logprobs_[static_cast<size_t>(req)].clear();
    if (!sampling_) return;
    SampleSpec spec;
    spec.temperature = sampling.temperature;
    spec.top_p = sampling.top_p;
    spec.min_p = sampling.min_p;
    spec.repetition_penalty = sampling.repetition_penalty;
    spec.frequency_penalty = sampling.frequency_penalty;
    spec.presence_penalty = sampling.presence_penalty;
    spec.top_k = sampling.top_k;
    spec.logprobs = -1;
    spec.seed = seed;
    spec.counter = 0;
    spec.draft_temperature = sampling.temperature * proposal_temp_scale_;
    push_spec(req, spec);
    // A fresh context: the prompt's counts arrive with the prefill.
    DGPP_CUDA_OK(cudaMemsetAsync(d_counts_ + static_cast<size_t>(req) * vocab_,
                                 0, sizeof(int32_t) * vocab_,
                                 model_->stream()));
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
  }
  void configure_logprobs(int req, int logprobs) override {
    check_req(req);
    if (logprobs >= 0 && !sampling_)
      throw std::logic_error("graph engine: no device sampler — no logprobs");
    report_[static_cast<size_t>(req)] = logprobs >= 0;
    pending_logprobs_[static_cast<size_t>(req)].clear();
    if (!sampling_) return;
    SampleSpec spec = h_specs_[req];
    spec.logprobs = logprobs;
    push_spec(req, spec);
  }
  std::vector<sample::Result> take_logprobs(int req) override {
    check_req(req);
    std::vector<sample::Result> out;
    out.swap(pending_logprobs_[static_cast<size_t>(req)]);
    return out;
  }
  // The logit bias (OpenAI's logit_bias, 2026-09-06): the slot's dense row
  // on the device (the pick kernels add it after the penalties, in place,
  // for the rows whose spec says biased — the graphs carry the table's
  // pointer, the spec flag turns a row on) and on the host (the prefill's
  // decision and the MTP fallback's row-1 sample go through the host
  // sampler). Needs the device sampler: a biased slot takes the full path.
  bool supports_logit_bias() const override { return sampling_; }
  void configure_logit_bias(int req,
                            const std::vector<sched::LogitBias>& bias) override {
    check_req(req);
    std::vector<float>& row = bias_[static_cast<size_t>(req)];
    if (bias.empty()) {
      if (row.empty()) return;
      row.clear();
      clear_bias_row(req);
      return;
    }
    if (!sampling_)
      throw std::logic_error(
          "graph engine: no device sampler — this engine cannot bias the pick");
    row.assign(static_cast<size_t>(vocab_), 0.0f);
    for (const sched::LogitBias& b : bias) {
      if (b.token < 0 || b.token >= vocab_)
        throw std::invalid_argument(
            "graph engine: logit_bias token outside the vocabulary");
      row[static_cast<size_t>(b.token)] = b.bias;
    }
    std::copy(row.begin(), row.end(), h_bias_row_);
    DGPP_CUDA_OK(cudaMemcpyAsync(d_bias_ + static_cast<size_t>(req) * vocab_,
                                 h_bias_row_, sizeof(float) * vocab_,
                                 cudaMemcpyHostToDevice, model_->stream()));
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
    SampleSpec spec = h_specs_[req];
    spec.biased = 1;
    push_spec(req, spec);
  }
  void clear_bias_row(int req) {
    if (!sampling_ || d_bias_ == nullptr) return;
    DGPP_CUDA_OK(cudaMemsetAsync(d_bias_ + static_cast<size_t>(req) * vocab_, 0,
                                 sizeof(float) * vocab_, model_->stream()));
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
    SampleSpec spec = h_specs_[req];
    spec.biased = 0;
    push_spec(req, spec);
  }
  const float* bias_row(int req) const {
    const std::vector<float>& row = bias_[static_cast<size_t>(req)];
    return row.empty() ? nullptr : row.data();
  }
  bool supports_constraints() const override {
    return sampling_ && grammar_vocab_ != nullptr && grammar_vocab_->usable();
  }
  void configure_constraint(int req, const text::GrammarSpec& grammar) override {
    check_req(req);
    grammar_[static_cast<size_t>(req)].reset();
    if (sampling_) clear_masks(req);
    if (!grammar.active()) return;
    if (!supports_constraints())
      throw std::logic_error(
          "graph engine: no grammar vocabulary — this engine cannot "
          "constrain the pick");
    // The opening state is re-derived at the prefill from the prompt.
    grammar_[static_cast<size_t>(req)] = std::make_unique<text::GrammarState>(
        grammar_vocab_, grammar, /*prompt_opens_thinking=*/true);
  }

  // Startup warm-up: records every scalar variant and, above one slot, the
  // row batch BEFORE the first client request, so no capture (record +
  // instantiate, ~10 ms each, up to slots+1 of them) lands on a live
  // stream. Opens one throwaway session at a time — slot by slot, with
  // `warm_prompt` (eager prefill: collectives on the bus, so every rank must
  // call this at the same point) — captures that slot's scalar variant (and
  // the row batch while the first slot is open; a capture bakes addresses,
  // occupancy is derived at replay), then closes it. One live warm session
  // keeps the pool footprint at a single prompt. Nothing of the warm
  // sessions survives: close pushes position 0 to the device and releases
  // the blocks, and a slot's next prefill rewrites its state. Requires an
  // idle engine.
  void warm_captures(const std::vector<int64_t>& warm_prompt) {
    if (warm_prompt.empty())
      throw std::invalid_argument("graph engine: warm prompt must not be empty");
    for (int req = 0; req < slots_; ++req)
      if (live_[static_cast<size_t>(req)])
        throw std::logic_error("graph engine: warm_captures needs an idle "
                               "engine");
    int warm_mixed = 0;            // the graphs of steps that also prefill
    int64_t warm_mixed_bytes = 0;  // what they took of the device
    for (int req = 0; req < slots_; ++req) {
      (void)prefill(req, warm_prompt);
      try {
        ensure_scalar_graph(req);
        if (schedule_)
          for (int di = 0; di < full_depth_option(); ++di) {
            ensure_sched_graph(req, di);
            if (hold_variant0_ >= 0 && depth_options_[di] == packed_depth()) ensure_sched_graph(req, di, true);
          }
        if (req == 0)
          for (size_t f = 0; f < families_.size(); ++f) {
            // The singleton is added before the schedule is configured.
            // family_for() cannot select it once the schedule disables
            // compact mappings. Skip its fixed, ragged and mixed graphs.
            if (families_[f].requests == 1 && !compact_batches()) continue;
            const int cap = families_[f].max_rows;  // > 0: no full-block variant, the options that fit
            if (cap > 0 && !family_usable(f)) continue;
            if (cap == 0) {
              const int di = fixed_block_option(families_[f].requests);
              if (di >= 0) ensure_sched_batch_graph(static_cast<int>(f), di);
              else ensure_batch_graph(static_cast<int>(f));
            }
            // A family's graph of one reduced depth for the batch. With the
            // per-request depths on, a family that holds the whole block has
            // no step for it: its batch replays the graph of its total of
            // verify rows whatever depths the requests take, a step that
            // also prefills replays the mixed graph of its depth, and a
            // request without a confidence gets its whole block within the
            // totals (the multiples of the block are among them), failing
            // which the batch verifies the full block. So the warm-up leaves
            // those out, and the memory plan with it
            // (scheduled_graph_variants). A depth-capped family keeps them.
            if (schedule_ && spec_enabled() && !(sched_rows_ && cap == 0))
              for (size_t di = 0; di + 1 < depth_options_.size(); ++di)
                if (cap == 0 || 1 + depth_options_[di] <= cap)
                  ensure_sched_batch_graph(static_cast<int>(f), static_cast<int>(di));
            // The per-request depths' graphs, one for each total of verify rows.
            if (sched_rows_ && spec_enabled())
              for (size_t ti = 0; ti < families_[f].rows_totals.size(); ++ti)
                ensure_rows_batch_graph(static_cast<int>(f), static_cast<int>(ti));
            // A step that also prefills replays a graph of its own, the tail
            // of a verify that ran beside the prefill.
            if (cap == 0) {
              size_t free_before = 0, free_after = 0, total = 0;
              DGPP_CUDA_OK(cudaMemGetInfo(&free_before, &total));
              const int recorded = warm_mixed_batch_graphs(static_cast<int>(f));
              DGPP_CUDA_OK(cudaMemGetInfo(&free_after, &total));
              warm_mixed += recorded;
              if (recorded > 0) warm_mixed_bytes += static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after);
            }
          }
      } catch (...) {
        close(req);
        throw;
      }
      close(req);
    }
    std::string batches;
    for (const BatchFamily& f : families_) {
      if (f.requests == 1 && !compact_batches()) continue;
      batches += (batches.empty() ? " and the row batches for " : ", ") +
                 std::to_string(f.requests) + " slots";
    }
    if (schedule_)
      batches += std::format(" and {} reduced-depth variant{} per slot",
                             depth_options_.size() - 1,
                             depth_options_.size() == 2 ? "" : "s");
    if (warm_mixed > 0)
      batches += std::format(" and {} variants for steps that also prefill ({:.1f} MiB)", warm_mixed,
                             static_cast<double>(warm_mixed_bytes) / (1024.0 * 1024.0));
    DGPP_LOG_INFO(
        "rank {}: warm capture complete — {} scalar variant{}{} recorded "
        "before the first request",
        rank_, slots_, slots_ == 1 ? "" : "s", batches);
    warm_done_ = true;
  }
  // Every graph recorded so far, those recorded after warm_captures
  // returned, and the batched replays of a family's graph of one reduced
  // depth (none under the per-request depths on a family that holds the
  // whole block).
  uint64_t graph_captures() const { return graph_captures_; }
  uint64_t late_graph_captures() const { return late_graph_captures_; }
  uint64_t reduced_batch_replays() const { return reduced_batch_replays_; }
  int64_t pool_blocks_total() const override {
    return model_->kv_blocks_total();
  }
  int64_t pool_blocks_in_use() const override {
    return model_->kv_blocks_in_use();
  }
  int64_t blocks_for_tokens(int64_t tokens) const override {
    return model_->kv_blocks_for_tokens(tokens);
  }
  int64_t reservation_blocks(int64_t tokens) const override {
    return blocks_for_tokens(physical_reserve_tokens(tokens));
  }

  int32_t prefill(int req, const std::vector<int64_t>& prompt) override {
    return open_slot(req, prompt, [&] { return model_->session_prefill(req, prompt); });
  }
  bool supports_video() const override {
    if constexpr (requires { model_->supports_video(); }) return model_->supports_video();
    return false;
  }
  bool supports_images() const override {
    if constexpr (requires { model_->supports_images(); }) return model_->supports_images();
    return false;
  }
  ImageTokens image_token_ids() const override {
    if constexpr (requires { model_->image_tokens(); }) return model_->image_tokens();
    return {};
  }
  bool supports_image_prefix_cache() const override {
    return supports_images() && kImagePrefixCache<Model>;
  }
  int32_t prefill_images(int req, const std::vector<int64_t>& prompt,
                         const std::vector<ImageInput>& images) override {
    if constexpr (requires { model_->session_prefill_images(req, prompt, images); })
      return open_slot(req, prompt,
                       [&] { return model_->session_prefill_images(req, prompt, images); });
    return sched::SchedulerEngine::prefill_images(req, prompt, images);
  }

  int64_t prefill_chunk_alignment() const override {
    if constexpr (requires { Model::kResumablePrefill; }) {
      if constexpr (Model::kResumablePrefill) return model_->session_snapshot_align();
    }
    return 0;
  }
  int64_t prefill_wave_rows() const override {
    if constexpr (requires { model_->prefill_wave_rows(); }) return model_->prefill_wave_rows();
    return 0;
  }
  int64_t prefill_chunk_limit() const override {
    if constexpr (requires { Model::kResumablePrefill; }) {
      if constexpr (Model::kResumablePrefill) return model_->max_tokens();
    }
    return 0;
  }
  bool supports_image_chunked_prefill() const override {
    if constexpr (requires { typename Model::PrefillCursor; }) {
      if constexpr (requires(int req, const std::vector<int64_t>& prompt,
                              const std::vector<ImageInput>* images) {
        model_->session_prefill_begin(req, prompt, int64_t{}, int64_t{}, prompt,
                                      nullptr, int64_t{}, images);
      }) return supports_images() && prefill_chunk_alignment() > 0;
    }
    return false;
  }
  void begin_prefill(int req, const std::vector<int64_t>& prompt, int64_t reserve_tokens,
                     int64_t chunk_tokens, const sched::SchedulerEngine::PrefixPrefill& plan) override {
    if constexpr (requires { typename Model::PrefillCursor; }) {
      if (prefill_chunk_alignment() == 0)
        throw std::logic_error("graph engine: this family cannot yield prefill");
      drain();
      check_req(req);
      if (live_[static_cast<size_t>(req)] || prefills_[static_cast<size_t>(req)])
        throw std::logic_error("graph engine: prefill on an open request");
      try {
        open_slot_grammar(req, prompt);
        prefills_[static_cast<size_t>(req)] = PendingPrefill::begin(
            *model_, arena_, req, prompt, physical_reserve_tokens(reserve_tokens), chunk_tokens, plan,
            [this, req](const auto& ids, const auto& out) { return open_slot_finish(req, ids, out); });
      } catch (...) {
        close_failed_slot(req);
        throw;
      }
    } else {
      throw std::logic_error("graph engine: this family cannot yield prefill");
    }
  }
  sched::SchedulerEngine::PrefillProgress advance_prefill(int req, int64_t budget = 0) override {
    drain();
    check_req(req);
    auto& task = prefills_[static_cast<size_t>(req)];
    if (!task) throw std::logic_error("graph engine: no pending prefill");
    try {
      auto progress = task->advance(budget);
      reseed_live_feeds();
      if (progress.first_token >= 0) task.reset();
      return progress;
    } catch (...) {
      cleanup_failed_prefill(req);
      throw;
    }
  }
  bool supports_mixed_prefill() const override {
    return MixedPrefillModel<Model> && prefill_chunk_alignment() > 0;
  }
  bool can_mix_prefill(int req, const std::vector<int>& decoders) const override {
    if constexpr (MixedPrefillModel<Model>) {
      if (!supports_mixed_prefill() || req < 0 || req >= slots_ || decoders.empty()) return false;
      const auto& task = prefills_[static_cast<size_t>(req)];
      if (!task || !task->images.empty()) return false;
      for (const int decoder : decoders)
        if (model_->session_position(decoder) + rows_per_request_ > model_->max_context()) return false;
      const int family = family_for(decoders);
      return family >= 0 && families_[family].max_rows == 0 &&
             families_[family].requests * rows_per_request_ + prefill_chunk_alignment() <= model_->max_tokens() &&
             mixed_variant(family, std::max(0, full_depth_option()), graph_copies_ - 1) < net::kBusMaxGraphVariants;
    }
    return false;
  }

  bool can_mix_prefill_group(const std::vector<int>& readers, const std::vector<int>& decoders) const override {
    if (readers.empty() || decoders.empty()) return false;
    for (const int req : readers) if (!can_mix_prefill(req, decoders)) return false;
    const int family = family_for(decoders);
    if constexpr (requires { model_->max_mixed_prefill_readers(0); })
      if (readers.size() > static_cast<size_t>(model_->max_mixed_prefill_readers(
              families_[family].requests * rows_per_request_))) return false;
    return families_[family].requests * rows_per_request_ +
               static_cast<int64_t>(readers.size()) * prefill_chunk_alignment() <= model_->max_tokens();
  }
  sched::SchedulerEngine::MixedProgress advance_prefill_and_step(
      int req, int64_t budget, const std::vector<int>& decoders) override {
    auto result = advance_prefill_group_and_step({req}, {budget}, decoders);
    return {result.prefills.front(), std::move(result.decoded)};
  }
  sched::SchedulerEngine::MixedGroupProgress advance_prefill_group_and_step(
      const std::vector<int>& readers, const std::vector<int64_t>& budgets,
      const std::vector<int>& decoders) override {
    if constexpr (MixedPrefillModel<Model>) {
      if (readers.size() != budgets.size() || !can_mix_prefill_group(readers, decoders))
        throw std::logic_error("graph engine: unsupported mixed walk");
      validate_batch(decoders);
      drain();
      std::vector<int64_t> starts;
      for (const int req : readers)
        starts.push_back(static_cast<typename Model::PrefillCursor*>(prefills_[req]->cursor.get())->next);
      try {
        sched::SchedulerEngine::MixedGroupProgress result;
        step_live_ = static_cast<int>(decoders.size() + readers.size());  // a prefilling request is live
        result.decoded = step_family(decoders, family_for(decoders), readers, budgets);
        drain();
        for (size_t i = 0; i < readers.size(); ++i) {
          auto& task = prefills_[readers[i]];
          auto* cursor = static_cast<typename Model::PrefillCursor*>(task->cursor.get());
          model_->finish_mixed_prefill(*cursor);
          result.prefills.push_back(task->after(starts[i], cursor->next == cursor->end));
        }
        reseed_live_feeds();
        for (size_t i = 0; i < readers.size(); ++i)
          if (result.prefills[i].first_token >= 0) prefills_[readers[i]].reset();
        return result;
      } catch (...) {
        for (const int req : readers) cleanup_failed_prefill(req);
        throw;
      }
    }
    throw std::logic_error("graph engine: this model has no mixed walk");
  }

  // Several unfinished prefills' next chunks as one walk (a family
  // advertising kPrefillGroupAdvance); otherwise one advance per request.
  bool prefill_group_advance() const override {
    if constexpr (requires { Model::kPrefillGroupAdvance; }) {
      if constexpr (Model::kPrefillGroupAdvance) return prefill_chunk_alignment() > 0;
    }
    return false;
  }
  bool prefill_budget_per_reader() const override {
    // Mixed executors share one reader budget, with verification rows
    // consuming spare physical capacity. Other executors retain a per-reader limit.
    return !MixedPrefillModel<Model>;
  }
  std::vector<sched::SchedulerEngine::PrefillProgress> advance_prefill_group(
      const std::vector<int>& reqs, const std::vector<int64_t>& budgets) override {
    if (budgets.size() != reqs.size())
      throw std::invalid_argument("graph engine: advance_prefill_group takes one budget per request");
    if constexpr (requires { Model::kPrefillGroupAdvance; }) {
      if constexpr (Model::kPrefillGroupAdvance) {
        if (reqs.size() >= 2) {
          drain();
          std::vector<typename Model::PrefillCursor*> cursors;
          std::vector<int64_t> starts;
          for (const int req : reqs) {
            check_req(req);
            auto& task = prefills_[static_cast<size_t>(req)];
            if (!task || !task->cursor) throw std::logic_error("graph engine: no pending prefill");
            cursors.push_back(static_cast<typename Model::PrefillCursor*>(task->cursor.get()));
            starts.push_back(cursors.back()->next);
          }
          try {
            const std::vector<bool> done = model_->session_prefill_advance_group(cursors, budgets);
            std::vector<sched::SchedulerEngine::PrefillProgress> out;
            for (size_t i = 0; i < reqs.size(); ++i)
              out.push_back(prefills_[static_cast<size_t>(reqs[i])]->after(starts[i], done[i]));
            reseed_live_feeds();
            for (size_t i = 0; i < reqs.size(); ++i)
              if (out[i].first_token >= 0) prefills_[static_cast<size_t>(reqs[i])].reset();
            return out;
          } catch (...) {
            // One physical walk: its failure closes every member.
            for (const int req : reqs) {
              auto& task = prefills_[static_cast<size_t>(req)];
              if (!task) continue;
              task->commit(arena_);
              task.reset();
              close_failed_slot(req);
            }
            reseed_live_feeds();
            throw;
          }
        }
      }
    }
    return sched::SchedulerEngine::advance_prefill_group(reqs, budgets);
  }
  // The group prefill: several cold prompts as the spans of one forward
  // (session_prefill_group), each slot's opening work per request around
  // it. A family without span support prefills them one by one.
  // engine.prefill_group: off, the scheduler prefills one cold prompt per
  // walk (the span limit reads 0), so a prompt's prefill never rides a
  // walk whose row count another prompt set.
  void set_prefill_group(bool on) { prefill_group_ = on; }
  int64_t prefill_group_span_limit() const override {
    if (!prefill_group_) return 0;
    if constexpr (requires { model_->prefill_group_span_limit(); })
      return model_->prefill_group_span_limit();
    else
      return 0;
  }
  int64_t prefill_group_total_limit() const override {
    if constexpr (requires { model_->max_tokens(); })
      return model_->max_tokens();
    else
      return 0;
  }
  std::vector<int32_t> prefill_group(const std::vector<int>& reqs,
                                     const std::vector<const std::vector<int64_t>*>& prompts) override {
    if constexpr (requires { model_->session_prefill_group(reqs, prompts); }) {
      if (reqs.size() != prompts.size() || reqs.empty())
        throw std::invalid_argument("graph engine: prefill_group takes one prompt per request");
      if (reqs.size() == 1 || prefill_group_span_limit() <= 0)
        return sched::SchedulerEngine::prefill_group(reqs, prompts);
      drain();
      for (size_t i = 0; i < reqs.size(); ++i) {
        check_req(reqs[i]);
        if (live_[static_cast<size_t>(reqs[i])])
          throw std::logic_error("graph engine: prefill on a live request");
      }
      std::vector<int32_t> firsts(reqs.size(), -1);
      size_t opened = 0;
      try {
        for (size_t i = 0; i < reqs.size(); ++i) open_slot_grammar(reqs[i], *prompts[i]);
        const std::vector<typename Model::Outputs> outs = model_->session_prefill_group(reqs, prompts);
        opened = reqs.size();  // every slot is open on the model from here
        for (size_t i = 0; i < reqs.size(); ++i)
          firsts[i] = open_slot_finish(reqs[i], *prompts[i], outs[i]);
        reseed_live_feeds();
        return firsts;
      } catch (...) {
        // A failed group admission closes every member (session_prefill_group
        // opens every slot before the walk, so the closes are always due).
        for (size_t i = 0; i < reqs.size(); ++i) close_failed_slot(reqs[i]);
        (void)opened;
        throw;
      }
    } else {
      return sched::SchedulerEngine::prefill_group(reqs, prompts);
    }
  }

  // ---- prefix cache (M7) --------------------------------------------------
  sched::SchedulerEngine::PrefixInfo prefix_info() const override {
    sched::SchedulerEngine::PrefixInfo info;
    info.arena_slots = arena_.slots();
    info.step_tokens_max = rows_per_request_;
    info.align = model_->session_snapshot_align();
    info.block_tokens = model_->kv_block_tokens();
    info.chunk_tokens = prefill_chunk_for(*model_);
    info.prefill_lookahead = spec_enabled();
    if constexpr (requires { Model::prefix_chunk_tokens(); })
      info.cache_chunk_tokens = Model::prefix_chunk_tokens();
    if constexpr (requires { model_->supports_prompt_endpoint(); model_->resume_prompt_logits(0); })
      info.prompt_endpoint = spec_enabled() && model_->supports_prompt_endpoint();
    if constexpr (requires { model_->prefill_bounded(); })
      info.body_snapshots = !model_->prefill_bounded();
    if constexpr (requires { model_->attaches_within_snapshot(); })
      info.attach_within = model_->attaches_within_snapshot() && info.block_tokens > 0;
    // A step runs at most rows_per_request_ rows for a request, so an
    // answer's last token sits at most that many less one behind.
    if constexpr (requires { model_->snapshots_behind(); })
      if (model_->snapshots_behind())
        info.snapshot_behind_rows = std::max(0, std::min(rows_per_request_, kSpecRows) - 1);
    return info;
  }
  int32_t prefill_cached(int req, const std::vector<int64_t>& prompt,
                         sched::SchedulerEngine::PrefixPrefill* plan) override {
    if (plan == nullptr || plan->boundaries == nullptr)
      throw std::invalid_argument("graph engine: prefill_cached without a plan");
    return open_slot(req, prompt, [&] {
      typename Model::SnapshotRequest snap, body_snap, head_snap, tools_snap;
      typename Model::SnapshotRequest* snap_ptr = nullptr;
      if (plan->snap_slot >= 0) {
        snap = arena_.request(plan->snap_slot, plan->snap_position);
        snap_ptr = &snap;
      }
      if (plan->body_snap_slot >= 0) {
        body_snap = arena_.request(plan->body_snap_slot, plan->body_snap_position);
        body_snap.next = snap_ptr;
        snap_ptr = &body_snap;
      }
      if (plan->head_snap_slot >= 0) {
        head_snap = arena_.request(plan->head_snap_slot, plan->head_snap_position);
        head_snap.next = snap_ptr;
        snap_ptr = &head_snap;
      }
      if (plan->tools_snap_slot >= 0) {
        tools_snap = arena_.request(plan->tools_snap_slot, plan->tools_snap_position);
        tools_snap.next = snap_ptr;
        snap_ptr = &tools_snap;
      }
      const auto commit = [&] {
        if (plan->snap_slot >= 0) {
          arena_.commit(plan->snap_slot, snap);
          plan->snap_taken = snap.taken;
        }
        if (plan->body_snap_slot >= 0) {
          arena_.commit(plan->body_snap_slot, body_snap);
          plan->body_snap_taken = body_snap.taken;
        }
        if (plan->head_snap_slot >= 0) {
          arena_.commit(plan->head_snap_slot, head_snap);
          plan->head_snap_taken = head_snap.taken;
        }
        if (plan->tools_snap_slot >= 0) {
          arena_.commit(plan->tools_snap_slot, tools_snap);
          plan->tools_snap_taken = tools_snap.taken;
        }
      };
      typename Model::Outputs out;
      try {
        if (plan->attach_slot >= 0) {
          arena_.attach(req, plan->attach_slot, plan->attach_position);
          if constexpr (requires { model_->resume_prompt_logits(req); }) {
            if (plan->attach_position == static_cast<int64_t>(prompt.size()))
              return model_->resume_prompt_logits(req);
          }
          const std::vector<int64_t> suffix(prompt.begin() + plan->attach_position, prompt.end());
          out = cached_model_prefill(model_, req, suffix, *plan->boundaries, snap_ptr, plan->images,
                                     true);
        } else {
          out = cached_model_prefill(model_, req, prompt, *plan->boundaries, snap_ptr, plan->images,
                                     false);
        }
      } catch (...) {
        commit();  // a completed earlier snapshot still owns its pinned blocks
        throw;
      }
      commit();
      return out;
    });
  }
  bool prefix_reserve_window(int slot, int64_t pos) override {
    return arena_.reserve_window(slot, pos);
  }
  void prefix_snapshot(int req, int slot, int64_t position) override {
    check_live(req, "prefix_snapshot");
    arena_.snapshot(req, slot, position);
  }
  bool prefix_snapshot_behind(int req, int slot, int64_t position, int rows_behind) override {
    check_live(req, "prefix_snapshot_behind");
    if constexpr (requires { model_->session_snapshot_behind(req, static_cast<void*>(nullptr), rows_behind); }) {
      return arena_.snapshot_behind(req, slot, position, rows_behind);
    } else {
      (void)slot;
      (void)position;
      (void)rows_behind;
      throw std::logic_error("graph engine: this family takes no snapshot behind a slot's position");
    }
  }
  void prefix_arm_hop(int req, int slot, int64_t position) override {
    check_live(req, "prefix_arm_hop");
    hop_slot_[static_cast<size_t>(req)] = slot;
    hop_position_[static_cast<size_t>(req)] = position;
    hop_results_[static_cast<size_t>(req)] = {PrefixHopStatus::kNone, slot, position};
  }
  PrefixHopResult take_prefix_hop_result(int req) override {
    check_req(req);
    return std::exchange(hop_results_[static_cast<size_t>(req)], PrefixHopResult{});
  }
  void prefix_release(int slot) override { arena_.release(slot); }
  int64_t prefix_position(int slot) const override {
    return arena_.filled(slot) ? arena_.position(slot) : -1;
  }
  int64_t prefix_mtp_position(int slot) const override { return arena_.mtp_position(slot); }
  sched::SchedulerEngine::PrefixEngineStats prefix_engine_stats() const override {
    sched::SchedulerEngine::PrefixEngineStats st;
    st.snapshots = arena_.snapshots();
    st.snapshot_ms = arena_.snapshot_ms();
    st.attaches = arena_.attaches();
    st.attach_ms = arena_.attach_ms();
    st.snapshot_bytes = static_cast<int64_t>(arena_.bytes());
    return st;
  }

  // ---- the NVMe cold tier (issue #26) --------------------------------------
  void disk_enable(const sched::SchedulerEngine::DiskEnable& enable) override {
    if (tier_) throw std::logic_error("graph engine: the cold tier is already open");
    if (arena_.slots() <= 0) throw std::invalid_argument("graph engine: the cold tier needs a prefix arena");
    tier_ = std::make_unique<NvmeTier<Model>>(model_, &arena_, enable);
  }
  sched::SchedulerEngine::DiskInfo disk_info() const override {
    return tier_ ? tier_->info() : sched::SchedulerEngine::DiskInfo{};
  }
  sched::SchedulerEngine::DiskBlocks disk_entry_blocks(int slot) const override {
    if (!tier_) throw std::logic_error("graph engine: no cold tier");
    return tier_->entry_blocks(slot);
  }
  void disk_spill_begin(const sched::SchedulerEngine::DiskSpill& spill) override {
    if (!tier_) throw std::logic_error("graph engine: no cold tier");
    tier_->spill_begin(spill);
  }
  sched::SchedulerEngine::DiskBlocks disk_restore_begin(const sched::SchedulerEngine::DiskRestore& restore) override {
    if (!tier_) throw std::logic_error("graph engine: no cold tier");
    return tier_->restore_begin(restore);
  }
  void disk_pump() override {
    if (tier_) tier_->pump();
  }
  std::vector<sched::SchedulerEngine::DiskCompletion> disk_poll() override {
    return tier_ ? tier_->poll() : std::vector<sched::SchedulerEngine::DiskCompletion>{};
  }
  sched::SchedulerEngine::DiskEngineStats disk_engine_stats() const override {
    return tier_ ? tier_->stats() : sched::SchedulerEngine::DiskEngineStats{};
  }
  std::vector<uint8_t> disk_adopted_index() const override {
    return tier_ ? tier_->candidate_index() : std::vector<uint8_t>{};
  }
  bool disk_read_pages(int64_t page, int64_t count, void* dst) override {
    return tier_ && tier_->read_pages(page, count, dst);
  }
  void disk_persist_index(const std::vector<uint8_t>& bytes, const std::vector<uint64_t>& digests) override {
    if (tier_) tier_->persist_index(bytes, digests);
  }
  uint64_t disk_pages_digest(const std::vector<int64_t>& pages, uint64_t position) const override {
    return tier_ ? tier_->pages_digest(pages, position) : 0;
  }
  std::vector<uint64_t> disk_adopted_digests() const override {
    return tier_ ? tier_->adopted_digests() : std::vector<uint64_t>{};
  }
  std::string disk_candidate_digest() const override { return tier_ ? tier_->candidate_digest() : "0"; }
  void disk_adopt(bool keep) override {
    if (tier_) tier_->adopt(keep);
  }

 private:
  // The prefill's slot-side work around the model call that yields the
  // last row's logits (a cold prefill, or an attach + resume): the grammar's
  // opening state, the pick or the sampled draw, the sampled context and
  // its device count table, the draft block's first proposal, the batch
  // feeds. `run` opens the slot on the model; a failure after it closes
  // the slot again (a failed admission must not leak its blocks).
  template <typename Run>
  int32_t open_slot(int req, const std::vector<int64_t>& prompt, Run&& run) {
    // Eager work ahead (the prefill's folds, the draft's picks): every
    // replay in flight settles first — the bus's eager gate opens only
    // once their windows are finished.
    drain();
    check_req(req);
    if (live_[static_cast<size_t>(req)] || prefills_[static_cast<size_t>(req)])
      throw std::logic_error("graph engine: prefill on a live request");
    try {
      open_slot_grammar(req, prompt);
      const typename Model::Outputs out = run();
      const int32_t first = open_slot_finish(req, prompt, out);
      // The prefill wrote its chunks over the device token rows, the feeds
      // included: restore every live slot's persistent feed (the scalar
      // variants and the batch read the same rows).
      reseed_live_feeds();
      return first;
    } catch (...) {
      close_failed_slot(req);
      throw;
    }
  }
  // The grammar's opening state: thinking iff the prompt ends in <think>
  // (the template's generation prompt does).
  void open_slot_grammar(int req, const std::vector<int64_t>& prompt) {
    std::unique_ptr<text::GrammarState>& grammar = grammar_[static_cast<size_t>(req)];
    if (grammar) {
      const text::ChatMarkers& m = grammar_vocab_->markers();
      const bool opens = m.prompt_opens_thinking(prompt);
      grammar = std::make_unique<text::GrammarState>(grammar_vocab_, grammar->spec(), opens,
                                                     m.prompt_leaves_thinking_to_model(prompt));
    }
  }
  void cleanup_failed_prefill(int req) {
    auto& task = prefills_[static_cast<size_t>(req)];
    task->commit(arena_);
    task.reset();
    close_failed_slot(req);
    reseed_live_feeds();
  }
  // session_prefill opens the slot before any later pick/draft can fail:
  // a failed admission is made recoverable rather than leaking its blocks.
  void close_failed_slot(int req) {
    model_->session_close(req);
    pending_[static_cast<size_t>(req)] = -1;
    drafts_[static_cast<size_t>(req)].assign(static_cast<size_t>(depth_), -1);
    if (!lookup_hist_.empty()) lookup_hist_[static_cast<size_t>(req)].clear();
    if (!fed_frozen_.empty()) fed_frozen_[static_cast<size_t>(req)] = 0;
    live_[static_cast<size_t>(req)] = false;
    prefill_only_[req] = false;
    reserved_[static_cast<size_t>(req)] = false;
  }
  // A one-token completion retires on its prefill pick. Keep the
  // prompt available for a prefix snapshot, including its normal one-row
  // draft lag. No replay will consume a proposal or a device count table.
  int32_t open_slot_finish(int req, const std::vector<int64_t>& prompt, const typename Model::Outputs& out) {
    auto& grammar = grammar_[req];
    const bool sampled = full_path_slot(req);
    int32_t first = -1;
    if (sampled) {
      auto& context = context_[req];
      context.assign(prompt.begin(), prompt.end());
      const text::TokenMask* mask = nullptr;
      if (grammar && grammar->active()) {
        auto& m0 = masks_[static_cast<size_t>(req) * rows_per_request_];
        grammar->mask(&m0);
        if (m0.constrained()) mask = &m0;
      }
      const auto r = prefill_sample_(out, params_[req], rng_[req], context, mask, bias_row(req));
      first = r.token;
      if (report_[req]) pending_logprobs_[req].push_back(r);
    } else {
      first = prefill_pick_(out);
    }
    if (grammar) grammar->advance(first);
    pending_[req] = first;
    if (!prefill_only_[req]) prepare_decode(req, prompt, first, sampled);
    reserved_[req] = false;
    live_[req] = true;
    return first;
  }

  void prepare_decode(int req, const std::vector<int64_t>& prompt, int32_t first, bool sampled) {
    if (sampled) {
      // The host fallback sees the first token now. The device counts
      // it when the first replay consumes it, after the prompt.
      context_[req].push_back(first);
      const int n = static_cast<int>(prompt.size());
      if (n > model_->max_context())
        throw std::invalid_argument("graph engine: prompt exceeds the context bound");
      std::copy(prompt.begin(), prompt.end(), h_prompt_ids_);
      DGPP_CUDA_OK(cudaMemcpyAsync(d_prompt_ids_, h_prompt_ids_, sizeof(int64_t) * n,
                                   cudaMemcpyHostToDevice, model_->stream()));
      device_sample_count_tokens(d_counts_ + static_cast<size_t>(req) * vocab_,
                                 d_prompt_ids_, n, static_cast<int>(vocab_), model_->stream());
      DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
      push_counter(req);
    }
    // Prefix hits supply the whole prompt. Keep its first generated
    // token too, so that the next verdict extends a contiguous history.
    if (lookup_on_) lookup_hist_[static_cast<size_t>(req)].reset(prompt, first);
    if (block_) {
      // The first block off the prefill's pick, eagerly (the drafter's
      // planes hold the prompt's features); argmax drafts, so the slot's
      // proposals (a previous occupant's) say "none".
      block_draft_eagerly(req, first);
      invalidate_proposal(req);
      refresh_confidence_eagerly(req);
    } else if (spec_enabled()) {
      // session_prefill filled the draft cache through the prompt. Advance
      // its one-row lag over the first generated token and pick the initial
      // proposal directly from device logits (decode mirrors may already be
      // disabled after this graph's first capture).
      (void)model_->session_draft(req, {first});
      auto& drafts = drafts_[static_cast<size_t>(req)];
      const auto lu = mtp_lookup(req);
      // A complete strong match needs no tentative MTP chain. The
      // committed draft state above still advances. A scheduled pass
      // needs the neural confidence, so keep its ordinary draft.
      if (!schedule_ && lu.covers(depth_)) {
        drafts = lu.drafts;
        if (sampled_slot(req)) {
          invalidate_proposal(req);
          ++lookup_sampled_fused_steps_;
        }
        ++lookup_fused_steps_;
      } else {
        drafts.assign(static_cast<size_t>(depth_), -1);
        DevicePicker::Inputs first_draft = scalar_pick_inputs(1);
        arm_draft_sampling(first_draft, req, /*draft_index=*/0);
        drafts[0] = picker_->run(model_->stream(), first_draft).next;
        chain_drafts_eagerly(req);
        refresh_confidence_eagerly(req);
        maybe_fuse_lookup(req, lu);
      }
    }
  }

  int64_t physical_reserve_tokens(int64_t tokens) const {
    // The chained drafts write depth - 1 rows past the verify's last row;
    // a block starts after the last accepted row and writes all its query
    // rows, which can exceed the verify cap. Past the context ceiling,
    // position kernels stage padding. Clamp before adding to avoid overflow.
    const int64_t ceiling = model_->max_context();
    int64_t tail = block_ ? depth_ + 1 : std::max(0, depth_ - 1);
    if constexpr (requires { model_->block_draft_rows(); }) {
      if (block_) tail = std::max<int64_t>(tail, model_->block_draft_rows());
    }
    return tokens >= ceiling ? ceiling : tokens + std::min(tail, ceiling - tokens);
  }

 public:
  void reserve(int req, int64_t tokens) override {
    check_live(req, "reserve");
    model_->session_reserve_blocks(req, physical_reserve_tokens(tokens));
    reserved_[static_cast<size_t>(req)] = true;
  }

  std::vector<int32_t> step(int req) override {
    std::vector<std::vector<int32_t>> out = step_batch({req});
    return std::move(out[0]);
  }

  std::vector<std::vector<int32_t>> step_batch(
      const std::vector<int>& reqs) override {
    validate_batch(reqs);
    step_live_ = static_cast<int>(reqs.size());
    const int family = reqs.size() >= static_cast<size_t>(batch_min_live_)
                           ? family_for(reqs) : -1;
    // A live set past the widest family at a FIXED depth (a block-draft
    // recipe whose slots times the full block exceed the decode batch, the
    // schedule off — under it the depth-capped family takes every slot):
    // the slots the widest family covers ride it and the rest step alone —
    // one batched replay and a few scalar ones instead of a scalar replay
    // per live slot (2026-10-02: six live requests otherwise ran at one
    // stream's aggregate rate). The block-draft families alone, as the
    // depth-capped family.
    if (Model::kVerifyConfidence && family < 0 && full_family() >= 0 &&
        reqs.size() >= static_cast<size_t>(batch_min_live_)) {
      const int widest = families_[static_cast<size_t>(full_family())].requests;
      std::vector<int> head, tail;
      for (const int req : reqs) (req < widest ? head : tail).push_back(req);
      const int head_family =
          !tail.empty() && head.size() >= static_cast<size_t>(std::max(2, batch_min_live_)) ? family_for(head) : -1;
      if (head_family >= 0) {
        log_mode_change(true, reqs.size(), head_family);
        std::vector<std::vector<int32_t>> head_out = step_family(head, head_family);
        std::vector<std::vector<int32_t>> batches;
        batches.reserve(reqs.size());
        size_t h = 0;
        for (const int req : reqs)
          batches.push_back(req < widest ? std::move(head_out[h++]) : step_scalar(req));
        return batches;
      }
    }
    const bool batched = family >= 0;
    log_mode_change(batched, reqs.size(), family);
    if (!batched) {
      std::vector<std::vector<int32_t>> batches;
      batches.reserve(reqs.size());
      for (const int req : reqs) batches.push_back(step_scalar(req));
      return batches;
    }
    return step_family(reqs, family);
  }

  // One row-batched replay of `reqs` on batch family `family` (every slot
  // of `reqs` under the family's width; a live slot past it is the
  // caller's to step alone).
  std::vector<std::vector<int32_t>> step_family(const std::vector<int>& reqs, int family,
                                               const std::vector<int>& prefill_reqs = {},
                                               const std::vector<int64_t>& prefill_budgets = {}) {
    BatchFamily& fam = families_[static_cast<size_t>(family)];
    const bool capped = fam.max_rows > 0;
    if (!capped && fixed_block_option(fam.requests) < 0) ensure_batch_graph(family);
    ++family_steps_[static_cast<size_t>(family)];
    if (guard_verify_bursts()) verify_burst_.batch(sched_lambda_live_);
    // Each request's own depth, when the family and the step allow it.
    if (sched_rows_ && schedule_ && spec_enabled() && !capped && prefill_reqs.empty() && !fam.rows_totals.empty()) {
      std::vector<int> depths;
      const int ti = choose_batch_rows(reqs, family, &depths);
      if (ti >= 0) return step_family_rows(reqs, family, ti, depths);
    }
    // The scheduled verify depth: one depth for the batch — the mean-
    // survival rule over the live slots (verify_schedule.hpp; a slot
    // verifying more or fewer drafts than its own policy would is exact
    // either way); the whole block when any of them is fresh or sampled.
    int di = -1;
    int rows = rows_per_request_;
    if (schedule_ && spec_enabled()) {
      di = choose_batch_depth_option(reqs);
      // A depth-capped family: the deepest option its rows hold.
      while (capped && di > first_sched_option() && 1 + depth_options_[static_cast<size_t>(di)] > fam.max_rows) --di;
      rows = 1 + depth_options_[static_cast<size_t>(di)];
      // The family's graph of this one depth, unless the step also prefills:
      // that step replays the mixed graph of the depth (launch), and by
      // request it is the only one-depth step an uncapped family takes.
      if (di < full_depth_option() && !(sched_rows_ && !prefill_reqs.empty())) ensure_sched_batch_graph(family, di);
      ++fam.sched_hist[static_cast<size_t>(di)];
      if (sched_narrow_ || h_margins_ || adapt_chain())
        for (const int req : reqs) drafts_avail_[static_cast<size_t>(req)] = draft_width(di);
      publish_draft_floor(reqs.data(), static_cast<int>(reqs.size()));
    }
    if (!(schedule_ && spec_enabled()) && block_ && block_rows_budget_ > 0 && !depth_options_.empty()) {
      // The block drafter's rows budget: the family's static depth.
      di = block_depth_option(fam.requests);
      rows = 1 + depth_options_[static_cast<size_t>(di)];
      if (di < full_depth_option()) ensure_sched_batch_graph(family, di);
      ++fam.sched_hist[static_cast<size_t>(di)];
    }
    if (capped && rows > fam.max_rows)
      throw std::logic_error("graph engine: a depth-capped batch family selected past its rows");
    // The warm-up recorded this graph. A depth it did not foresee is recorded here.
    if (!prefill_reqs.empty()) ensure_mixed_batch_graph(family, di, rows);
    stage_batch_map(family, reqs);
    model_->session_graph_use_batch_contract(rows, fam.requests);
    model_->session_graph_stage_batch();
    if (!prefill_reqs.empty()) {
      if constexpr (MixedPrefillModel<Model>) {
        drain();
        std::vector<int> physical;
        std::vector<std::vector<int64_t>> feeds;
        for (int q = 0; q < fam.requests; ++q) {
          const int req = compact_batches() ? (q < static_cast<int>(reqs.size()) ? reqs[q] : -1) : q;
          physical.push_back(req);
          feeds.push_back(std::find(reqs.begin(), reqs.end(), req) != reqs.end() ? feed_of(req) : std::vector<int64_t>{});
          if (!feeds.back().empty()) feeds.back().resize(static_cast<size_t>(rows));
        }
        set_batch_map_source(compact_batches() ? fam.request_maps[graph_copies_ == 1 ? 0 : fam.parity] : nullptr);
        // The eager head may inspect the compact request map (the packed
        // argmax head). Publish it before the shared walk, too.
        model_->session_graph_capture_batch_inputs(rows, fam.requests, rows != rows_per_request_ ? rows_per_request_ : 0);
        std::vector<typename Model::PrefillCursor*> cursors;
        for (const int req : prefill_reqs)
          cursors.push_back(static_cast<typename Model::PrefillCursor*>(prefills_[req]->cursor.get()));
        (void)model_->session_prefill_verify_group(cursors, prefill_budgets, physical, feeds, rows);
        model_->session_graph_use_batch_contract(rows, fam.requests);
        // Eager prefill uses the token buffer as scratch. Restore the
        // persistent feeds before the tail reads them and produces drafts.
        reseed_live_feeds();
      }
    }
    // Launch first (the window armed behind whatever runs), settle the
    // older replay while this one runs, stage the pick's masks for it,
    // then wait for its verdict.
    Replay r;
    r.batched = true;
    r.mixed = !prefill_reqs.empty();
    r.family = family;
    r.parity = fam.parity;
    fam.parity ^= 1;
    r.reqs = reqs;
    r.depth_option = di;
    r.rows = rows;
    launch(std::move(r));
    settle_older();
    // A fallback drains the whole batch and publishes its new drafts.
    // Preserve every slot's verified drafts before collecting any verdict.
    // A lookup-fused slot keeps the fused rows its seed published instead:
    // the mirror holds the device's own picks by now, one step stale.
    for (const int req : reqs) {
      if (fed_frozen_[static_cast<size_t>(req)])
        fed_frozen_[static_cast<size_t>(req)] = 0;
      else
        fed_drafts_[static_cast<size_t>(req)] = drafts_[static_cast<size_t>(req)];
      if (block_cands_ > 0) fed_cands_[static_cast<size_t>(req)] = drafts_cands_[static_cast<size_t>(req)];
    }
    if (rows < rows_per_request_ || compact_batches())
      stage_masks_compact(fam.requests, rows, compact_batches() ? &reqs : nullptr);
    else
      for (const int req : reqs) stage_masks(req);
    publish_stage(batch_index(family));
    wait_verdict(inflight_.back());
    if (!pipeline_) drain();  // after the publish: the replay's gate waits on it

    std::vector<std::vector<int32_t>> batches;
    batches.reserve(reqs.size());
    int committed = 0;
    for (size_t q = 0; q < reqs.size(); ++q) {
      const int req = reqs[q];
      batches.push_back(collect_verdict(req, compact_batches() ? static_cast<int>(q) : req,
                                        /*batched=*/true, rows));
      committed += static_cast<int>(batches.back().size());
    }
    if (schedule_ && spec_enabled())
      note_step_for_lambda(committed, rows * static_cast<int>(reqs.size()));
    return batches;
  }

  // A batched replay at per-request depths: request reqs[i] verifies
  // depths[i] drafts, a family slot that is not live holds its one row, and
  // the pass is the family's graph for that total. The host stages the rows'
  // request table before the launch.
  std::vector<std::vector<int32_t>> step_family_rows(const std::vector<int>& reqs, int family, int ti,
                                                     const std::vector<int>& depths) {
    const auto& fam = families_[family];
    const int k = fam.requests;
    const int total = k + fam.rows_totals[ti];
    const int tail = last_chain_requests(k, total);
    if (tail >= static_cast<int>(reqs.size()))
      return replay_family_rows(reqs, family, ti, depths);

    // Place the strongest prefixes first. Prioritize a slot that was
    // limited by the preceding graph on ties so it can regain full depth.
    std::vector<int> order(reqs.size());
    for (int i = 0; i < static_cast<int>(reqs.size()); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      if (depths[a] != depths[b]) return depths[a] > depths[b];
      return drafts_available(reqs[a]) < drafts_available(reqs[b]);
    });
    std::vector<int> packed, widths;
    for (int i : order) {
      packed.push_back(reqs[i]);
      widths.push_back(depths[i]);
    }
    auto result = replay_family_rows(packed, family, ti, widths);
    std::vector<std::vector<int32_t>> batches(reqs.size());
    for (size_t q = 0; q < order.size(); ++q) batches[order[q]] = std::move(result[q]);
    return batches;
  }

  std::vector<std::vector<int32_t>> replay_family_rows(const std::vector<int>& reqs, int family, int ti,
                                                       const std::vector<int>& depths) {
    BatchFamily& fam = families_[static_cast<size_t>(family)];
    const int k = fam.requests;
    const int total = k + fam.rows_totals[static_cast<size_t>(ti)];
    ensure_rows_batch_graph(family, ti);
    ++fam.rows_hist[static_cast<size_t>(ti)];
    // The input depths already account for the proposals left by the
    // previous graph. Publish the next limit by physical slot.
    if (h_margins_ || adapt_chain())
      for (int q = 0; q < static_cast<int>(reqs.size()); ++q)
        drafts_avail_[reqs[q]] = packed_draft_width(k, total, q);
    std::vector<int> rows_of(static_cast<size_t>(k), 1), row0_of(static_cast<size_t>(k), 0);
    stage_batch_map(family, reqs);
    for (size_t i = 0; i < reqs.size(); ++i)
      rows_of[compact_batches() ? i : static_cast<size_t>(reqs[i])] = 1 + depths[i];
    for (int q = 1; q < k; ++q)
      row0_of[static_cast<size_t>(q)] = row0_of[static_cast<size_t>(q) - 1] + rows_of[static_cast<size_t>(q) - 1];
    publish_draft_floor(reqs.data(), static_cast<int>(reqs.size()));
    if constexpr (requires { model_->session_graph_stage_batch_rows(rows_of.data(), k); }) {
      model_->session_graph_use_batch_rows_contract(total, k, rows_per_request_);
      model_->session_graph_stage_batch_rows(rows_of.data(), k);
    } else {
      throw std::logic_error("graph engine: this family has no ragged batch");
    }
    Replay r;
    r.batched = true;
    r.family = family;
    r.parity = fam.parity;
    fam.parity ^= 1;
    r.reqs = reqs;
    r.rows_option = ti;
    r.rows_total = total;
    r.rows = rows_per_request_;
    launch(std::move(r));
    settle_older();
    for (const int req : reqs) {
      if (fed_frozen_[static_cast<size_t>(req)])
        fed_frozen_[static_cast<size_t>(req)] = 0;
      else
        fed_drafts_[static_cast<size_t>(req)] = drafts_[static_cast<size_t>(req)];
      if (block_cands_ > 0) fed_cands_[static_cast<size_t>(req)] = drafts_cands_[static_cast<size_t>(req)];
    }
    // The stage gate uploads the pass's mask rows, by pass row: a
    // constrained request's rows at its span, a zero header on every other
    // row (an unconstrained request, a slot that is not live).
    if (sampling_)
      for (int q = 0; q < k; ++q) {
        uint32_t* h = h_masks_ + static_cast<size_t>(row0_of[static_cast<size_t>(q)]) * mask_stride_;
        const int req = compact_batches() ? (q < static_cast<int>(reqs.size()) ? reqs[q] : -1) : q;
        const bool live = compact_batches() ? req >= 0 : std::find(reqs.begin(), reqs.end(), q) != reqs.end();
        if (live && grammar_[static_cast<size_t>(req)])
          stage_mask_rows(req, rows_of[static_cast<size_t>(q)], h);
        else
          for (int t = 0; t < rows_of[static_cast<size_t>(q)]; ++t) h[static_cast<size_t>(t) * mask_stride_] = 0u;
      }
    publish_stage(batch_index(family));
    wait_verdict(inflight_.back());
    if (!pipeline_) drain();

    std::vector<std::vector<int32_t>> batches;
    batches.reserve(reqs.size());
    int committed = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
      const int req = reqs[i], q = compact_batches() ? static_cast<int>(i) : req;
      batches.push_back(collect_verdict(req, q, /*batched=*/true, rows_of[q], row0_of[q]));
      committed += static_cast<int>(batches.back().size());
    }
    note_step_for_lambda(committed, total);
    return batches;
  }

  // The per-request depths of a batched step and the family's total they
  // sum to (its index), or -1 when the step keeps the one-depth replay (a
  // whole block that does not fit the family's totals). A test hook
  // forces each request's depth: a sum between two totals takes the next
  // total up, the spare rows going to requests with drafts left.
  int choose_batch_rows(const std::vector<int>& reqs, int family, std::vector<int>* depths) {
    const auto& fam = families_[static_cast<size_t>(family)];
    std::vector<const float*> confs;
    std::array<const float*, kPickMaxRequests> margins{};
    std::vector<int> avail;
    std::vector<double> scales;
    confs.reserve(reqs.size());
    avail.reserve(reqs.size());
    scales.reserve(reqs.size());
    std::vector<char> whole(reqs.size(), 0);
    bool any_whole = false;
    for (size_t i = 0; i < reqs.size(); ++i) {
      const int req = reqs[i];
      // No confidence to schedule by (a fresh slot, or a sampled one the
      // schedule does not cover): that request verifies its whole block,
      // as the one-depth batch would for every request beside it. Its rows
      // enter the rule as certain, so they are the first the batch takes.
      const float* conf = wait_confidence(req);
      if (conf == nullptr) {
        conf = sched_certain_.data();
        whole[i] = 1;
        any_whole = true;
      }
      if (h_margins_ && !whole[i] && !sampled_slot(req) && !depth_hook_) {
        const float* gaps = h_margins_ + static_cast<size_t>(req) * conf_rows_;
        if (gaps[0] >= 0.f) margins[i] = gaps;
      }
      confs.push_back(conf);
      avail.push_back(std::min(drafts_available(req), packed_depth()));
      scales.push_back(!whole[i] && sampled_slot(req) ? static_cast<double>(sched_sampled_scale_) : 1.0);
    }
    if (any_whole) ++sched_full_forced_;
    const int n = static_cast<int>(reqs.size());
    std::vector<double> priority;
    bool use_progress = !verify_progress_.empty() && !any_whole;
    if constexpr (requires { typename Model::BatchVerifyPolicy; })
      use_progress = use_progress && !depth_hook_ &&
                     std::none_of(reqs.begin(), reqs.end(), [&](int req) { return sampled_slot(req); });
    if (use_progress) {
      bool burst_only = false;
      if constexpr (requires { Model::balance_verify_bursts_only(world_); })
        burst_only = Model::balance_verify_bursts_only(world_);
      priority = verify_row_priorities(verify_progress_, reqs, avail, guard_verify_bursts() ? packed_depth() : 0,
                                       static_cast<double>(lambda_now()) * sched_row_ms_, burst_only);
    }
    depths->assign(reqs.size(), 0);
    if constexpr (requires { typename Model::BatchVerifyPolicy; }) {
      using Policy = typename Model::BatchVerifyPolicy;
      if (!priority.empty() && fam.requests <= Policy::kMaxFamily)
        return Policy::choose(fam.requests, fam.rows_totals, confs, avail, priority, sched_base_ms_,
                              sched_row_ms_, sched_lambda_, *depths);
      // Larger families keep the original confidence rule with the
      // remaining output budget already applied to available drafts.
      priority.clear();
    }
    int total = scheduled_verify_rows_batch(confs.data(), n, depth_, avail.data(), sched_row_ms_, lambda_now(),
                                            scales.data(), fam.rows_totals.data(),
                                            static_cast<int>(fam.rows_totals.size()), depths->data(),
                                            priority.empty() ? nullptr : priority.data(),
                                            h_margins_ ? margins.data() : nullptr);
    if (depth_hook_) {
      total = 0;
      for (int i = 0; i < n; ++i) {
        if (!whole[static_cast<size_t>(i)])
          (*depths)[static_cast<size_t>(i)] =
              std::clamp(depth_hook_(reqs[static_cast<size_t>(i)], (*depths)[static_cast<size_t>(i)],
                                     confs[static_cast<size_t>(i)], depth_),
                         0, avail[static_cast<size_t>(i)]);
        total += (*depths)[static_cast<size_t>(i)];
      }
      const auto up = std::lower_bound(fam.rows_totals.begin(), fam.rows_totals.end(), total);
      const int target = up != fam.rows_totals.end() ? *up : fam.rows_totals.back();
      for (bool moved = true; total < target && moved;) {
        moved = false;
        for (int i = 0; i < n && total < target; ++i)
          if ((*depths)[static_cast<size_t>(i)] < avail[static_cast<size_t>(i)]) {
            ++(*depths)[static_cast<size_t>(i)];
            ++total;
            moved = true;
          }
      }
      // No drafts left to fill with, or past the last total: down to the total below.
      const auto at = std::upper_bound(fam.rows_totals.begin(), fam.rows_totals.end(), total);
      const int below = *(at - 1);
      while (total > below) {
        const auto deepest = std::max_element(depths->begin(), depths->end());
        --*deepest;
        --total;
      }
    }
    // A request that must verify its whole block and could not (the totals
    // or the trim cut it): the one-depth replay takes the step.
    for (int i = 0; i < n; ++i)
      if (whole[static_cast<size_t>(i)] && (*depths)[static_cast<size_t>(i)] != avail[static_cast<size_t>(i)]) return -1;
    const auto it = std::lower_bound(fam.rows_totals.begin(), fam.rows_totals.end(), total);
    if (it == fam.rows_totals.end() || *it != total)
      throw std::logic_error("graph engine: the batch's rows are not one of the family's totals");
    return static_cast<int>(it - fam.rows_totals.begin());
  }

  // A family says so itself (kRaggedVerify): its pass may hold a different
  // number of rows for each request.
  static constexpr bool ragged_verify() {
    if constexpr (requires { Model::kRaggedVerify; }) return Model::kRaggedVerify;
    else return false;
  }

  // This chain uses the sampler's per-position probabilities. A packed
  // verify commits the state at each span's accepted row and then stages
  // the draft cache update at the persistent feed stride.
  static constexpr bool ragged_chain() {
    return ragged_verify() && Model::kBatchedDraftChain && requires { Model::next_chain_depth(1, 1); };
  }

  int rows_variant(int family, int ti, int parity) const {
    return families_[static_cast<size_t>(family)].rows_variant0 + graph_copies_ * ti + parity;
  }

  // The verify pick of a ragged batch: `total` rows, each request's span of
  // them in the walk's device spans, the tokens the gathered copy.
  DevicePicker::Inputs rows_pick_inputs(int requests, int total) const {
    DevicePicker::Inputs in = scalar_pick_inputs(/*slot=*/0);
    in.rows = total;
    in.requests = requests;
    in.rows_per_request = rows_per_request_;
    in.fed = model_->device_tokens();
    in.positions = model_->device_positions();
    if constexpr (requires { model_->device_request_spans(); }) in.spans = model_->device_request_spans();
    if (compact_batches()) in.request_map = batch_request_map();
    if (sampling_) {
      // The sampling verdict, as verify_pick_inputs: the request tables are
      // by request, the masks by pass row.
      in.specs = d_specs_;
      in.counts = d_counts_;
      in.vocab_size = static_cast<int>(vocab_);
      in.masks = d_masks_;
      in.mask_stride = mask_stride_;
      in.bias = d_bias_;
      in.proposals_in = d_proposals_;
      in.block_verify = block_verify_ ? 1 : 0;
    }
    return in;
  }

  void ensure_rows_batch_graph(int family, int ti) {
    BatchFamily& fam = families_.at(static_cast<size_t>(family));
    std::array<cudaGraphExec_t, 2>& execs = fam.rows_execs.at(static_cast<size_t>(ti));
    if (execs[0] != nullptr) return;
    if constexpr (ragged_verify()) {
      const int k = fam.requests;
      const int total = k + fam.rows_totals[static_cast<size_t>(ti)];
      const int index = batch_index(family);
      record_drafts_ = packed_draft_width(k, total);
      for (int parity = 0; parity < graph_copies_; ++parity)
        execs[static_cast<size_t>(parity)] = capture_variant(rows_variant(family, ti, parity), [&] {
          set_batch_map_source(compact_batches() ? fam.request_maps[parity] : nullptr);
          model_->session_graph_capture_batch_rows(total, k, rows_per_request_);
          record_stage_gate(index, 0, total);
          picker_->record(model_->stream(), rows_pick_inputs(k, total));
          spec_publish_seq(d_verdict_seq_ + index, h_verdict_seq_ + index, model_->stream());
          snapshot_verify_rows(/*req=*/0, total, /*first_row=*/0);
          model_->session_graph_capture_commit_batch_rows(picker_->device_verdict(0));
          record_batch_drafts(k, rows_per_request_, last_chain_requests(k, total));
        });
      record_drafts_ = 0;
      DGPP_LOG_INFO("rank {}: serving row-batched graph IDs {} captured for {} slots and {} verify rows "
                    "shared by request",
                    rank_, graph_ids(rows_variant(family, ti, 0)), k, total - k);
    } else {
      throw std::logic_error("graph engine: this family has no ragged batch capture");
    }
  }

  void close(int req) override {
    drain();
    check_req(req);
    if (prefills_[static_cast<size_t>(req)]) prefills_[static_cast<size_t>(req)].reset();
    else check_live(req, "close");
    // The slot's sampling tally, for the width sweep and the record: how
    // many of its stochastic steps the exact gather fallback served.
    if (sampling_ && slot_sampled_[static_cast<size_t>(req)] > 0)
      DGPP_LOG_INFO(
          "rank {}: slot {} closed: {} sampled decode steps, {} fallbacks",
          rank_, req, slot_sampled_[static_cast<size_t>(req)],
          slot_fallbacks_[static_cast<size_t>(req)]);
    slot_sampled_[static_cast<size_t>(req)] = 0;
    slot_fallbacks_[static_cast<size_t>(req)] = 0;
    slot_mtp_attempts_[static_cast<size_t>(req)] = {};
    slot_mtp_accepts_[static_cast<size_t>(req)] = {};
    prefill_only_[req] = false;
    if (!verify_progress_.empty()) verify_progress_[req] = {};
    if (!solo_rates_.empty()) solo_rates_[req] = {};
    // The model reports its own slot diagnostics on close (GLM: the listed
    // attention's guarded gather and the select's short fills).
    model_->session_close(req);
    live_[static_cast<size_t>(req)] = false;
    reserved_[static_cast<size_t>(req)] = false;
    pending_[static_cast<size_t>(req)] = -1;
    drafts_[static_cast<size_t>(req)].assign(static_cast<size_t>(depth_), -1);
    if (!lookup_hist_.empty()) lookup_hist_[static_cast<size_t>(req)].clear();
    if (!fed_frozen_.empty()) fed_frozen_[static_cast<size_t>(req)] = 0;
    hop_slot_[static_cast<size_t>(req)] = -1;
    hop_results_[static_cast<size_t>(req)] = {};
    if (schedule_) {
      conf_stale_[static_cast<size_t>(req)] = true;
      drafts_avail_[static_cast<size_t>(req)] = depth_;  // the eager first drafts are the block
    }
    // A reopened slot is greedy until the scheduler arms it again — on the
    // device too, so a padded replay of this slot never draws.
    params_[static_cast<size_t>(req)] = sample::greedy_params();
    rng_[static_cast<size_t>(req)] = sample::Rng{};
    context_[static_cast<size_t>(req)].clear();
    report_[static_cast<size_t>(req)] = false;
    pending_logprobs_[static_cast<size_t>(req)].clear();
    grammar_[static_cast<size_t>(req)].reset();
    if (sampling_) {
      push_spec(req, SampleSpec{});
      clear_masks(req);
    }
    if (!bias_[static_cast<size_t>(req)].empty()) {
      bias_[static_cast<size_t>(req)].clear();
      if (sampling_ && d_bias_ != nullptr) {
        DGPP_CUDA_OK(cudaMemsetAsync(d_bias_ + static_cast<size_t>(req) * vocab_,
                                     0, sizeof(float) * vocab_, model_->stream()));
        DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
      }
    }
  }

  // The slot's RNG state — the audit's view of the draws consumed.
  const sample::Rng& rng(int req) const {
    check_req(req);
    return rng_[static_cast<size_t>(req)];
  }

 private:
  using PendingPrefill = PrefillTask<Model>;
  std::vector<std::unique_ptr<PendingPrefill>> prefills_;

  void check_req(int req) const {
    if (req < 0 || req >= slots_)
      throw std::out_of_range("graph engine: request slot " +
                              std::to_string(req));
  }
  void check_live(int req, const char* op) const {
    check_req(req);
    if (!live_[static_cast<size_t>(req)])
      throw std::logic_error(std::string("graph engine: ") + op +
                             " on a closed request");
  }

  DevicePicker::Inputs scalar_pick_inputs(int slot) const {
    DevicePicker::Inputs in;
    in.logits = model_->device_logits();
    in.rows = 1;
    in.vocab_count = model_->lm_vocab_count();
    in.vocab_begin = model_->lm_vocab_begin();
    in.fed = model_->device_tokens();
    in.slot = slot;
    return in;
  }

  // The scalar variant of request slot `req`: its own spec and count table
  // are baked into the recorded nodes (the verdict indexes request 0).
  DevicePicker::Inputs scalar_sampling_inputs(int req, int rows = 1) const {
    DevicePicker::Inputs in = scalar_pick_inputs(/*slot=*/0);
    in.rows = rows;
    in.fed = model_->device_feed(req, rows_per_request_);
    if (sampling_) {
      in.specs = d_specs_ + req;
      in.counts = d_counts_ + static_cast<size_t>(req) * vocab_;
      in.vocab_size = static_cast<int>(vocab_);
      in.masks = d_masks_ + static_cast<size_t>(req) * rows_per_request_ *
                                mask_stride_;
      in.mask_stride = mask_stride_;
      in.bias = d_bias_ + static_cast<size_t>(req) * vocab_;
      in.proposals_in =
          d_proposals_ ? d_proposals_ + static_cast<size_t>(req) * kSampleProposalSlots
                       : nullptr;
      in.block_verify = block_verify_ ? 1 : 0;
    }
    return in;
  }

  // `rows`: the verify's rows per request (rows_per_request_, or a reduced-
  // depth batch's; then the fed tokens are the compacted copy in the
  // front scratch, spec_gather_feed).
  DevicePicker::Inputs verify_pick_inputs(int requests, int rows = -1) const {
    if (rows < 0) rows = rows_per_request_;
    DevicePicker::Inputs in = scalar_pick_inputs(/*slot=*/0);
    in.rows = requests * rows;
    in.requests = requests;
    in.rows_per_request = rows;
    if (compact_batches()) in.request_map = batch_request_map();
    in.fed = rows == rows_per_request_ && !compact_batches()
                 ? model_->device_feed(0, rows_per_request_)
                 : model_->device_tokens();
    in.positions = model_->device_positions();
    in.position_stride = rows;
    if (sampling_) {
      in.specs = d_specs_;
      in.counts = d_counts_;
      in.vocab_size = static_cast<int>(vocab_);
      in.masks = d_masks_;
      in.mask_stride = mask_stride_;
      in.bias = d_bias_;
      in.proposals_in = d_proposals_;
      in.block_verify = block_verify_ ? 1 : 0;
    }
    return in;
  }

  // A draft pick draws from the draft head's own distribution instead of
  // taking its argmax, and keeps the final set it drew from
  // for the next step's verify: with a proposal in hand the accept test is
  // min(1, P/Q), whose rate is 1 - TV(P, Q) rather than the deterministic
  // rule's ceiling of P(mode). No count table — a draft commits no context,
  // and no mask or bias: any proposal is exact, so the cheapest one that
  // resembles P is the right one. A greedy request (temperature 0) takes
  // the same path and writes no proposal, so its rule is unchanged.
  bool draft_sampled_ = false;  // the draft pick draws (and proposes)
  bool block_ = false;  // the DFlash2 block drafter proposes every step's drafts
  // The block's candidate tables (per slot: the drafts the replay just
  // produced, then the ones its verify is judging) and the first-miss rank
  // histogram (MtpAcceptance::miss_rank): how often the correction was the
  // drafter's 2nd / 3rd / ... candidate at the rejected position — the
  // tokens a wider (tree) verify would have kept.
  std::vector<std::vector<int32_t>> drafts_cands_, fed_cands_;
  int block_cands_ = 0;
  uint64_t miss_rank_[sched::SchedulerEngine::MtpAcceptance::kMissRanks + 1] = {};
  // Speculative rows: the MTP draft chain or the block drafter.
  bool spec_enabled() const { return block_ || model_->mtp_enabled(); }
  // set_proposal_drafts: a sampled request's drafts are draws from the draft's
  // own distribution, verified by the ratio rule (true, the default), or the
  // draft's argmax, accepted with probability P(draft) — exact either way.
  bool proposal_drafts_ = true;
  // engine.mtp_draft_temperature: the draft's temperature as a multiple of
  // the request's (default 1). Exact at any value; the calibration of the
  // draft's overlap with the target (set_proposal_temperature_scale).
  float proposal_temp_scale_ = 1.0f;
  bool block_verify_ = false;  // engine.mtp_verify block
  int block_rows_budget_ = 0;  // engine.dflash_batch_rows (0: the whole block for every family)
  bool prefill_group_ = true;  // engine.prefill_group
  // The deepest option whose rows times the family's slots fit the budget.
  int block_depth_option(int requests) const {
    int di = 0;
    for (size_t i = 0; i < depth_options_.size(); ++i)
      if ((1 + depth_options_[i]) * requests <= block_rows_budget_) di = static_cast<int>(i);
    return di;
  }
  // With a fixed verification budget a block drafter never launches the
  // wider graph. Capture just the selected option, including during warmup.
  int fixed_block_option(int requests) const {
    if (!block_ || schedule_ || !spec_enabled() || block_rows_budget_ <= 0 || depth_options_.empty()) return -1;
    const int di = block_depth_option(requests);
    return di < full_depth_option() ? di : -1;
  }
  bool proposal_drafts_enabled() const {
    static const bool env_on = [] {
      const char* v = std::getenv("DGPP_SPEC_PROPOSAL");
      return !(v != nullptr && std::string(v) == "off");
    }();
    return proposal_drafts_ && env_on;
  }
  void arm_draft_sampling(DevicePicker::Inputs& in, int req,
                          int draft_index) const {
    if (!sampling_ || d_proposals_ == nullptr || (!proposal_drafts_enabled() && !draft_full_path_))
      return;
    in.specs = (draft_full_path_ ? d_draft_specs_ : d_specs_) + req;
    in.counts = nullptr;
    in.vocab_size = static_cast<int>(vocab_);
    in.proposals_out =
        d_proposals_ + static_cast<size_t>(req) * kSampleProposalSlots;
    in.proposals_out_host =
        h_proposals_ + static_cast<size_t>(req) * kSampleProposalSlots;
    in.draft_index = draft_index;
  }
  void arm_draft_sampling_batch(DevicePicker::Inputs& in, int draft_index) const {
    if (compact_batches()) in.request_map = batch_request_map();
    if (!sampling_ || d_proposals_ == nullptr || (!proposal_drafts_enabled() && !draft_full_path_))
      return;
    in.specs = draft_full_path_ ? d_draft_specs_ : d_specs_;
    in.counts = nullptr;
    in.vocab_size = static_cast<int>(vocab_);
    in.proposals_out = d_proposals_;
    in.proposals_out_host = h_proposals_;
    in.draft_index = draft_index;
  }

  DevicePicker::Inputs draft_pick_inputs(
      const PickVerdict* verify_verdicts, int requests, int rows = -1) const {
    if (rows < 0) rows = rows_per_request_;
    DevicePicker::Inputs in = scalar_pick_inputs(/*slot=*/1);
    in.rows = requests;
    in.requests = requests;
    in.rows_per_request = 1;
    in.positions = model_->device_positions();
    in.position_stride = rows;
    in.row_select = verify_verdicts;
    in.source_row_stride = rows;
    return in;
  }

  // The batched chain rows' pick (depth >= 2, 2026-09-10): one candidate
  // per request at rows 0 .. k-1 of the chain run's head, in slot order.
  // No occupancy positions, as the scalar chain pick: a padding row's
  // verdict is some valid id (a closed slot's feed is zeroed off the first
  // draft's inactive verdict; a live slot's row past the context cannot
  // stand).
  DevicePicker::Inputs chain_pick_inputs(int requests, int slot) const {
    DevicePicker::Inputs in = scalar_pick_inputs(slot);
    in.rows = requests;
    in.requests = requests;
    in.rows_per_request = 1;
    return in;
  }

  void validate_batch(const std::vector<int>& reqs) const {
    if (reqs.empty() || reqs.size() > static_cast<size_t>(slots_))
      throw std::invalid_argument("graph engine: invalid decode batch size");
    std::vector<bool> seen(static_cast<size_t>(slots_), false);
    for (const int req : reqs) {
      check_live(req, "step");
      if (prefill_only_[req]) throw std::logic_error("graph engine: step after the final prefill pick");
      if (!reserved_[static_cast<size_t>(req)])
        throw std::logic_error(
            "graph engine: step before lifetime reservation on slot " +
            std::to_string(req));
      if (seen[static_cast<size_t>(req)])
        throw std::invalid_argument("graph engine: duplicate request slot");
      seen[static_cast<size_t>(req)] = true;
    }
    for (int req = 0; req < slots_; ++req) {
      if (live_[static_cast<size_t>(req)] != seen[static_cast<size_t>(req)])
        throw std::logic_error(
            "graph engine: a physical replay must include every live slot");
    }
  }


  // Every live slot's persistent feed rows from the host's pending token
  // and drafts (after eager work wrote over the device token rows).
  void reseed_live_feeds() {
    for (int req = 0; req < slots_; ++req) {
      if (!live_[static_cast<size_t>(req)] || prefill_only_[req]) continue;
      model_->session_graph_seed_feed(req, feed_of(req));
    }
  }

  void ensure_capture_resources() {
    if (recorder_ != nullptr) return;
    model_->set_decode_route_traces(false);
    model_->set_decode_tail_mirrors(false);
    model_->session_graph_prepare();
    recorder_ =
        std::make_unique<GraphRecordReducer>(*bus_, model_->stream());
  }

  template <typename Build>
  cudaGraphExec_t capture_variant(int variant, Build&& build) {
    drain();  // recording needs a quiet bus: no window live
    ensure_capture_resources();
    ++graph_captures_;
    if (warm_done_) {
      // A family whose graphs are in the memory plan records them all at the
      // warm-up, so one recorded here is outside that plan.
      ++late_graph_captures_;
      DGPP_LOG_INFO("rank {}: graph variant {} recorded while serving ({} since the warm-up)", rank_, variant,
                    late_graph_captures_);
    }
    BoundaryReducer* eager = model_->set_boundary(recorder_.get());
    bool record_open = false;
    bool capture_open = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    try {
      std::string err;
      if (!bus_->graph_record_begin(&err, variant))
        throw std::runtime_error("graph engine record begin: " + err);
      record_open = true;
      std::vector<cudaGraphNode_t> empty;
      auto* completion = &empty;
      if constexpr (requires { model_->graph_completion_nodes(); }) {
        completion = &model_->graph_completion_nodes();
        completion->clear();
      }
      DGPP_CUDA_OK(cudaStreamBeginCapture(model_->stream(),
                                          cudaStreamCaptureModeThreadLocal));
      capture_open = true;
      build();
      const cudaError_t capture_status =
          cudaStreamEndCapture(model_->stream(), &graph);
      capture_open = false;
      DGPP_CUDA_OK(capture_status);
      if (graph == nullptr)
        throw std::runtime_error("graph engine capture produced no graph");
      if (!bus_->graph_record_end(&err))
        throw std::runtime_error("graph engine record end: " + err);
      record_open = false;
      model_->set_boundary(eager);
      eager = nullptr;
      check_decode_graph(graph, rank_,
                             "graph variant " + std::to_string(variant), model_->session_graph_host_nodes());
      // The executable's device memory (the residual ledger, 2026-09-13):
      // ~45 KB per node on this driver, so a 2,500-node variant costs
      // ~110 MB and fourteen of them 1.5 GiB — the largest item the memory
      // plan did not name.
      size_t free_before = 0, free_after = 0, total = 0;
      (void)cudaMemGetInfo(&free_before, &total);
      if (decode_pdl_) {
        const pdl::EdgeStats st = pdl::programmatic_edges(graph, *completion);
        std::string unlisted;
        for (const std::string& u : st.unlisted) unlisted += (unlisted.empty() ? "" : ", ") + u.substr(0, 48);
        DGPP_LOG_INFO("rank {}: graph variant {} programmatic edges: {} of {} edges over {} kernel nodes; plain: {}", rank_,
                      variant, st.converted, st.edges, st.kernel_nodes, unlisted.empty() ? "none" : unlisted);
      }
      DGPP_CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      cudaGraphDestroy(graph);
      (void)cudaMemGetInfo(&free_after, &total);
      // Free memory can increase during instantiation on unified-memory
      // systems. Convert before subtracting to preserve that signed delta.
      DGPP_LOG_INFO("rank {}: graph variant {} instantiated — {:.1f} MiB device-memory delta ({:.1f} GiB free)", rank_,
                    variant, (static_cast<double>(free_before) - static_cast<double>(free_after)) / (1024.0 * 1024.0),
                    static_cast<double>(free_after) / (1024.0 * 1024.0 * 1024.0));
      return exec;
    } catch (...) {
      if (capture_open) {
        cudaGraph_t abandoned = nullptr;
        (void)cudaStreamEndCapture(model_->stream(), &abandoned);
        if (abandoned != nullptr) cudaGraphDestroy(abandoned);
      }
      if (record_open) {
        std::string ignored;
        (void)bus_->graph_record_end(&ignored);
      }
      if (eager != nullptr) model_->set_boundary(eager);
      if (graph != nullptr) cudaGraphDestroy(graph);
      if (exec != nullptr) cudaGraphExecDestroy(exec);
      throw;
    }
  }

  std::string graph_ids(int first) const {
    return graph_copies_ == 1 ? std::to_string(first) : std::format("{}/{}", first, first + 1);
  }
  VerifyGraphIds variant_ids() const {
    return {slots_, static_cast<int>(families_.size()), std::max(1, static_cast<int>(depth_options_.size())),
            graph_copies_};
  }
  int scalar_variant(int req, int copy) const { return variant_ids().full(req, copy); }
  int batch_variant(int family, int copy) const { return variant_ids().full(batch_index(family), copy); }
  int mixed_variant(int family, int depth_option, int copy) const {
    return variant_ids().mixed(family, depth_option, copy);
  }
  int sched_variant(int req, int di, int copy) const {
    // The full-depth graph lives in scalar_execs_, leaving its index
    // available in sched_execs_ for the hold-width replay.
    if (di == full_depth_option()) return hold_variant0_ + req * graph_copies_ + copy;
    return variant_ids().reduced(req, di, copy);
  }
  int full_depth_option() const { return static_cast<int>(depth_options_.size()) - 1; }
  int sched_batch_variant(int family, int di, int copy) const {
    return variant_ids().reduced(batch_index(family), di, copy);
  }
  // The stage handshake's and the verdict's index of a family.
  int batch_index(int family) const { return slots_ + family; }
  bool batch_captured(int family) const {
    const auto& fam = families_[static_cast<size_t>(family)];
    if (fam.execs[0]) return true;
    for (const auto& pair : fam.sched_execs)
      if (pair[0]) return true;
    return false;
  }
  bool any_batch_captured() const {
    for (size_t f = 0; f < families_.size(); ++f)
      if (batch_captured(static_cast<int>(f))) return true;
    return false;
  }
  // The smallest family whose slots [0, requests) cover every live slot.
  const int32_t* batch_request_map() const {
    if constexpr (requires { model_->device_batch_map(); }) return model_->device_batch_map();
    return nullptr;
  }
  void set_batch_map_source(const int32_t* map) {
    if constexpr (requires { model_->session_graph_batch_map_source(map); })
      model_->session_graph_batch_map_source(map);
  }
  void stage_batch_map(int family, const std::vector<int>& reqs) {
    if (!compact_batches()) return;
    auto& fam = families_[family];
    auto* map = fam.request_maps[graph_copies_ == 1 ? 0 : fam.parity];
    for (int q = 0; q < fam.requests; ++q)
      map[q] = q < static_cast<int>(reqs.size()) ? reqs[q] : -1;
  }
  bool compact_batches() const {
    if constexpr (requires { Model::kCompactBatches; }) {
      return Model::kCompactBatches && compact_batches_ && slots_ > 1 && !block_ &&
             (!schedule_ || (sched_rows_ && ragged_chain()));
    }
    return false;
  }
  // A depth-capped family replays only under the schedule, at an option
  // that fits its rows.
  bool family_usable(size_t f) const {
    const BatchFamily& fam = families_[f];
    if (fam.max_rows == 0) return true;
    return schedule_ && spec_enabled() && !depth_options_.empty() &&
           1 + depth_options_.front() <= fam.max_rows;
  }
  // The widest family that holds the full block.
  int full_family() const {
    int best = -1;
    for (size_t f = 0; f < families_.size(); ++f)
      if (families_[f].max_rows == 0) best = static_cast<int>(f);
    return best;
  }
  int family_for(const std::vector<int>& reqs) const {
    int top = 0;
    for (const int req : reqs) top = std::max(top, req);
    int physical = -1;
    // The singleton is only for compact mappings. Keep the original
    // physical-prefix shape as the numerical compatibility reference.
    for (size_t f = 0; f < families_.size(); ++f)
      if (families_[f].requests > 1 && families_[f].requests > top && family_usable(f)) {
        physical = static_cast<int>(f);
        break;
      }
    if (!compact_batches()) return physical;
    for (size_t f = 0; f < families_.size(); ++f) {
      if (families_[f].requests < static_cast<int>(reqs.size())) continue;
      if constexpr (requires { Model::compact_batch_compatible(0, 0); }) {
        if (physical < 0 ||
            !Model::compact_batch_compatible(families_[physical].requests * rows_per_request_,
                                             families_[f].requests * rows_per_request_))
          continue;
      }
      return static_cast<int>(f);
    }
    return physical;
  }

  // The stage handshake and the masks' upload, recorded ahead of the
  // pick: the wait node bumps the replay counter of `index` (a slot, or
  // slots_ for the batch) and spins until the host published that many
  // stages; the upload copies the pinned mask rows [row0, row0 + rows) to
  // the device table. Only a sampling engine has masks.
  void record_stage_gate(int index, int row0, int rows) {
    if (!sampling_) return;
    spec_stage_wait(h_stage_seq_ + index, d_stage_seq_ + index,
                   h_stage_late_ + index, /*timeout_ns=*/30'000'000'000ll,
                   model_->stream());
    const size_t words = static_cast<size_t>(rows) * mask_stride_;
    const size_t off = static_cast<size_t>(row0) * mask_stride_;
    spec_upload_words(h_masks_ + off, d_masks_ + off, words, model_->stream());
  }
  void publish_stage(int index) {
    if (!sampling_) return;
    const size_t i = static_cast<size_t>(index);
    ++stage_seq_[i];
    __atomic_store_n(h_stage_seq_ + i, stage_seq_[i], __ATOMIC_RELEASE);
  }

  void ensure_scalar_graph(int req) {
    std::array<cudaGraphExec_t, 2>& execs = scalar_execs_[static_cast<size_t>(req)];
    if (execs[0] != nullptr) return;
    const bool mtp = spec_enabled();
    const auto build = [&](int parity) {
      if (mtp) {
        (void)parity;
        record_scalar_mtp(req, rows_per_request_);
      } else {
        model_->session_graph_capture_step(
            req, std::vector<int64_t>{pending_[static_cast<size_t>(req)]},
            /*device_positions=*/true, /*device_tokens=*/false);
        record_stage_gate(req, req * rows_per_request_, rows_per_request_);
        picker_->record(model_->stream(), scalar_sampling_inputs(req));
        (void)parity;
        spec_publish_seq(d_verdict_seq_ + req, h_verdict_seq_ + req,
                        model_->stream());
        model_->session_graph_capture_commit(
            req, picker_->device_verdict(0), /*rows=*/1);
      }
    };
    for (int parity = 0; parity < graph_copies_; ++parity)
      execs[static_cast<size_t>(parity)] =
          capture_variant(scalar_variant(req, parity), [&] { build(parity); });
    if (any_batch_captured())
      model_->session_graph_use_batch_contract(rows_per_request_,
                                               families_[static_cast<size_t>(full_family())].requests);
    DGPP_LOG_INFO(
        "rank {}: serving scalar graph IDs {} captured for request "
        "slot {} ({} rows{})",
        rank_, graph_ids(scalar_variant(req, 0)), req,
        rows_per_request_, mtp ? ", MTP" : "");
  }

  // The scalar MTP replay of slot `req` verifying `rows` rows (the pending
  // token and rows - 1 drafts; rows_per_request_ for the full block, fewer
  // for a reduced-depth variant): the T-row verify, the verdict, the
  // commit, the draft block off the verdict with its pick at the last
  // accepted row, then — depth >= 2 — the chained rows, one pick each, the
  // feed of every draft (the block's full width, whatever the verify's
  // rows: the slot's persistent feed keeps rows_per_request_ rows and a
  // reduced variant reads its prefix), and — scheduling — the block
  // confidence published to the host for the next step's depth.
  void record_scalar_mtp(int req, int rows) {
    const bool reduced = rows != rows_per_request_;
    std::vector<int64_t> feed = feed_of(req);
    if (reduced) feed.resize(static_cast<size_t>(rows));
#ifdef DGPP_HY41_POSITIONS
    replay_tokens_.capture_feed(model_->device_feed(req, rows_per_request_), model_->stream());
#endif
    model_->session_graph_capture_step(req, feed,
                                       /*device_positions=*/true,
                                       /*device_tokens=*/true,
                                       /*feed_rows=*/reduced ? rows_per_request_ : 0);
    record_stage_gate(req, req * rows_per_request_, rows);
    picker_->record(model_->stream(), scalar_sampling_inputs(req, rows));
#ifdef DGPP_HY41_POSITIONS
    replay_tokens_.capture_pick(picker_->device_verdict(0), model_->stream());
#endif
    spec_publish_seq(d_verdict_seq_ + req, h_verdict_seq_ + req,
                    model_->stream());
    snapshot_verify_rows(req, rows, /*first_row=*/0);
    model_->session_graph_capture_commit(req, picker_->device_verdict(0), rows);
    if (block_) {
      // The block proposal: one recorded block forward off the verdict
      // writes the slot's next feed [next, drafts] and the drafts' mirror.
      if constexpr (requires { model_->session_graph_capture_block_draft(req, picker_->device_verdict(0)); })
        model_->session_graph_capture_block_draft(req, picker_->device_verdict(0));
      record_confidence_publish(req, /*request=*/0);  // the walk's confidence for the next step's depth
      return;
    }
    const int width = record_drafts_ > 0 ? record_drafts_ : depth_;
    if constexpr (requires { model_->set_next_draft_width(width); })
      if (h_margins_) model_->set_next_draft_width(width);
    model_->session_graph_capture_draft(req, picker_->device_verdict(0));
    DevicePicker::Inputs draft = scalar_pick_inputs(/*slot=*/1);
    draft.report_margin = h_margins_ && !proposal_drafts_enabled();
    draft.row_select = picker_->device_verdict(0);
    draft.source_row_stride = rows;
    arm_draft_sampling(draft, req, /*draft_index=*/0);
    picker_->record(model_->stream(), draft);
    std::vector<const PickVerdict*> drafts{picker_->device_verdict(1)};
    for (int c = 1; c < width; ++c) {
      model_->session_graph_capture_draft_chain(
          req, picker_->device_verdict(0), picker_->device_verdict(c),
          /*index=*/c - 1, /*first=*/c == 1, /*last=*/c == width - 1);
      DevicePicker::Inputs chain = scalar_pick_inputs(1 + c);
      chain.report_margin = draft.report_margin;
      arm_draft_sampling(chain, req, /*draft_index=*/c);
      picker_->record(model_->stream(), chain);
      drafts.push_back(picker_->device_verdict(1 + c));
    }
    model_->session_graph_capture_next_tokens(req, drafts);
    record_confidence_publish(req, /*request=*/0, draft.report_margin ? width : 0);
  }

  // The reduced-depth scalar variant `di` of slot `req` (the scheduled
  // verify depth): the same replay as the slot's scalar variant over
  // 1 + depth_options_[di] rows, its own bus variant and executable.
  void ensure_sched_graph(int req, int di, bool hold = false) {
    const int index = hold ? full_depth_option() : di;
    std::array<cudaGraphExec_t, 2>& execs =
        sched_execs_.at(static_cast<size_t>(req)).at(static_cast<size_t>(index));
    if (execs[0] != nullptr) return;
    const int rows = 1 + depth_options_.at(static_cast<size_t>(di));
    record_drafts_ = hold ? packed_depth() : scalar_draft_width(di);
    for (int parity = 0; parity < graph_copies_; ++parity)
      execs[static_cast<size_t>(parity)] = capture_variant(
          sched_variant(req, index, parity), [&] { record_scalar_mtp(req, rows); });
    record_drafts_ = 0;
    if (any_batch_captured())
      model_->session_graph_use_batch_contract(rows_per_request_,
                                               families_[static_cast<size_t>(full_family())].requests);
    DGPP_LOG_INFO(
        "rank {}: serving reduced-depth graph IDs {} captured for "
        "request slot {} ({} rows: {} of the {} drafts)",
        rank_, graph_ids(sched_variant(req, index, 0)), req,
        rows, rows - 1, depth_);
  }

  // Scheduling: the slot's block confidence to its pinned mirror at the
  // replay's tail (a kernel node; the decode graph is kernels-only).
  // `request`: the picker request index the replay decided slot `req` at
  // (0 for a scalar replay, the slot for a batch).
  void record_confidence_publish(int req, int request, int margin_rows = 0,
                                 const int32_t* mapped_slot = nullptr, int draft_count = 0) {
    if (!schedule_ || live_only_schedule()) return;
    const float* src = nullptr;
    int count = margin_rows ? margin_rows : conf_rows_;
    if (block_) {
      // The block drafter: the selector's confidence the walk wrote at the
      // slot's row (the batched walk writes slot q's at request q).
      if constexpr (requires { model_->dflash2_confidence(); })
        src = model_->dflash2_confidence() + static_cast<size_t>(req) * conf_rows_;
      if (src == nullptr) throw std::logic_error("graph engine: the block drafter publishes no confidence");
    } else if constexpr (Model::kVerifyConfidence) {
      src = model_->device_confidence() + static_cast<size_t>(req) * conf_rows_;
    } else {
      // The draft picks' outcomes (slots 1 .. depth) -> the logits.
      float* dst = d_draft_conf_ + static_cast<size_t>(req) * conf_rows_;
      if (draft_count > 0) count = draft_count;
      else if (record_drafts_ > 0) count = record_drafts_;
      device_sample_draft_confidence(picker_->outcomes_table(),
                                     DevicePicker::outcomes_slot_stride(),
                                     request, count, dst, model_->stream());
      src = dst;
    }
    // The picker produces rows in graph order. Publish to the physical
    // slot so the next graph can change both order and batch size.
    const int dst = mapped_slot ? 0 : req;
    const size_t offset = static_cast<size_t>(dst) * conf_rows_;
    spec_publish_f32(src, h_conf_ + offset, count, d_conf_seq_ + dst, h_conf_seq_ + dst, model_->stream(),
                     h_margins_ ? h_margins_ + offset : nullptr,
                     margin_rows ? picker_->device_verdict(1) + request : nullptr, mapped_slot, conf_rows_);
  }
  // The eager draft's confidence (a slot's open, or a host re-draft): no
  // replay of the slot is in flight, so the mirror is simply copied.
  void refresh_confidence_eagerly(int req) {
    if (!schedule_) return;
    if (h_margins_) std::fill_n(h_margins_ + static_cast<size_t>(req) * conf_rows_, conf_rows_, -1.f);
    drafts_avail_[static_cast<size_t>(req)] = eager_chain_width();
    if (block_) {
      // The eager block draft wrote the slot's confidence: copy it.
      if constexpr (requires { model_->dflash2_confidence(); }) {
        DGPP_CUDA_OK(cudaMemcpyAsync(
            h_conf_ + static_cast<size_t>(req) * conf_rows_,
            model_->dflash2_confidence() + static_cast<size_t>(req) * conf_rows_,
            sizeof(float) * static_cast<size_t>(conf_rows_), cudaMemcpyDeviceToHost, model_->stream()));
        DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
        conf_stale_[static_cast<size_t>(req)] = false;
        return;
      }
    }
    if constexpr (Model::kVerifyConfidence) {
      DGPP_CUDA_OK(cudaMemcpyAsync(
          h_conf_ + static_cast<size_t>(req) * conf_rows_,
          model_->device_confidence() + static_cast<size_t>(req) * conf_rows_,
          sizeof(float) * static_cast<size_t>(conf_rows_), cudaMemcpyDeviceToHost,
          model_->stream()));
      DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
      conf_stale_[static_cast<size_t>(req)] = false;
    } else {
      // The eager chain picks reuse one picker slot: no per-position
      // outcomes to read. The next replay publishes; this step verifies
      // the whole block.
      conf_stale_[static_cast<size_t>(req)] = true;
    }
  }
  // The depth option the next scalar replay of `req` verifies at: the
  // full block for a slot whose drafts no publication describes (fresh
  // after a host re-draft, or sampled), else the policy over the block
  // confidence the slot's last replay published — waited for here, at its
  // tail, so this step's launch follows that replay's end (the scheduled
  // path gives up the launch-ahead of the pipelined replay: the graph to
  // launch is not known until the confidence is).
  // The slot's published block confidence for the coming step, or null
  // when the slot must verify the whole block (fresh, re-drafted eagerly,
  // or sampled: no confidence stands for its drafts). Waits for the last
  // replay's publication (the pinned sequence).
  const float* wait_confidence(int req) {
    if (conf_stale_[static_cast<size_t>(req)]) return nullptr;
    if (sampled_slot(req)) {
      if (!sampled_slots_scheduled()) return nullptr;
      if (draft_full_path_ && proposal_drafts_enabled()) {
        // The counters are updated after a verdict, before the next
        // proposal is examined. Keep one buffer per physical slot so
        // packed decisions can read them all without waiting on the GPU.
        if (!slot_mtp_attempts_[req][0]) return nullptr;
        sampled_history_[req] = sampled_history_logits(slot_mtp_attempts_[req], slot_mtp_accepts_[req]);
        return sampled_history_[req].data();
      }
    }
    if (!cpu_wait::wait_until_at_least(h_conf_seq_ + req, conf_seq_[static_cast<size_t>(req)],
                                       std::chrono::milliseconds(pick_timeout_ms_)))
      throw std::runtime_error(
          "graph engine: the replay's confidence did not publish within "
          "the pick timeout");
    const float* conf = h_conf_ + static_cast<size_t>(req) * conf_rows_;
    // A block that is not finite proposes nothing the target accepts and
    // schedules no row: the draft then costs its time and gives none back,
    // with a correct transcript and no other sign. Say so once.
    if (!std::isfinite(conf[0]) && sched_nonfinite_++ == 0)
      DGPP_LOG_ERROR("rank {}: the draft's confidence is not finite, so its block overflowed or its weights are "
                     "corrupt and its proposals will fail. An EXL3 draft pack's products need their inputs within "
                     "fp16 range (the pack's input shifts).",
                     rank_);
    return conf;
  }
  // The option index a step replays: the policy's lowest option covering k
  // drafts (rounding up), and never an option deeper than the `avail`
  // drafts the slot holds (verify_schedule.hpp). A row past them carries an
  // older step's token and proposal: a greedy verify would spend the row for
  // nothing, a sampled one would test a draft that no draw of this step
  // stands behind.
  int depth_option_for(int k, int avail) const {
    const int di = verify_depth_option(depth_options_, first_sched_option(), first_policy_option(),
                                       std::clamp(k, sched_min_depth_, depth_), avail);
    if (depth_options_[static_cast<size_t>(di)] > avail)
      throw std::logic_error("graph engine: no scheduled verify depth fits the " + std::to_string(avail) +
                             " drafts a slot holds");
    return di;
  }
  // The narrow option (engine.mtp_schedule_max_live): index 0 when on. Its
  // replay drafts what it verifies; every other option drafts the whole
  // block. The refill option follows it when the policy has no option at the
  // minimum depth, and the policy's options come last.
  int first_sched_option() const { return sched_narrow_ ? 1 : 0; }
  int first_policy_option() const { return first_sched_option() + (sched_refill_ ? 1 : 0); }
  int draft_width(int di) const {
    return verify_depth_option_drafts(depth_options_, first_sched_option(), di, depth_);
  }
  bool adapt_chain() const { return ragged_chain() && sched_rows_ && sched_adapt_; }
  int packed_depth() const {
    if constexpr (requires { model_->batch_chain_limit(depth_); })
      if (sched_adapt_) return model_->batch_chain_limit(depth_);
    return depth_;
  }
  int eager_chain_width() const {
    // A fresh chain has no observations yet. Start at the batch limit
    // and grow on scalar replays. A lookup can require the whole feed.
    return adapt_chain() && !lookup_on_ && !depth_hook_ ? packed_depth() : depth_;
  }
  int last_chain_requests(int requests, int total) const {
    if constexpr (requires { Model::last_chain_requests(depth_, requests, total); })
      if (compact_batches() && adapt_chain()) return Model::last_chain_requests(packed_depth(), requests, total);
    return requests;
  }
  int packed_draft_width(int requests, int total, int q = 0) const {
    if constexpr (ragged_chain())
      if (adapt_chain())
        return Model::next_chain_depth(packed_depth(), (total - requests) / requests) -
               (q >= last_chain_requests(requests, total));
    if constexpr (requires { model_->batch_draft_width(depth_, requests, total); })
      if (h_margins_) return model_->batch_draft_width(depth_, requests, total);
    return depth_;
  }
  int scalar_draft_width(int di) const {
    if constexpr (ragged_chain()) {
      if (adapt_chain()) {
        const int verified = depth_options_[static_cast<size_t>(di)];
        if constexpr (requires { Model::next_solo_depth(depth_, verified); }) {
          if (packed_depth() < depth_) {
            // A pending-only pass often finishes the request. Keep one
            // proposal for recovery if a one-draft replay is available.
            if (verified == 0 && std::binary_search(depth_options_.begin(), depth_options_.end(), 1))
              return 1;
            return Model::next_solo_depth(depth_, verified);
          }
        }
        return Model::next_chain_depth(depth_, verified);
      }
    }
    if constexpr (requires { model_->scalar_draft_width(1); })
      if (h_margins_ && di < full_depth_option())
        return model_->scalar_draft_width(1 + depth_options_[static_cast<size_t>(di)]);
    return draft_width(di);
  }
  bool live_gated() const { return sched_narrow_ && step_live_ > sched_max_live_; }
  // Only the single-option chained schedule has a refill variant.
  // It verifies the deepest available drafts at or below the limit.
  bool live_only_schedule() const { return sched_refill_ && !Model::kVerifyConfidence; }
  int live_depth_option(int available) {
    if (live_gated()) {
      ++sched_live_forced_;
      return 0;
    }
    return depth_option_for(available, available);
  }
  // The drafts the slot's last replay left for this step: the block, or
  // the narrow option's width (what lies past it in the feed and in the
  // published confidence is an older step's).
  int drafts_available(int req) const {
    return drafts_avail_[static_cast<size_t>(req)];
  }

  // A block drafter that can stop drafting early (Inkling 2's recurrent
  // head) reads a floor per request: the survival below which no later
  // proposal of the block this pass drafts can be verified by the next
  // pass. That pass verifies proposal i while the mean survival through i
  // is above lambda x row, and lambda moves a little between two passes, so
  // the floor sits a quarter under the threshold in force. Written before
  // the pass is launched and read only by that pass: a request's passes
  // never overlap. A depth hook (tests) may verify any depth, so it gets
  // every proposal.
  static constexpr float kDraftFloorMargin = 0.75f;
  void publish_draft_floor(const int* reqs, int count) {
    if constexpr (requires { model_->dflash2_stop_floor(); }) {
      float* floor = model_->dflash2_stop_floor();
      if (floor == nullptr) return;
      const float value = depth_hook_ ? 0.0f : kDraftFloorMargin * lambda_now() * sched_row_ms_;
      for (int i = 0; i < count; ++i) floor[reqs[i]] = value;
    }
  }

  bool guard_verify_bursts() const {
    if constexpr (requires { Model::guard_verify_bursts(world_, depth_); })
      return Model::guard_verify_bursts(world_, packed_depth()) && sched_adapt_ && !verify_progress_.empty();
    return false;
  }

  // The lambda in force: the configured constant, or the adaptive EWMA
  // floored at it.
  float lambda_now() const {
    return sched_adapt_ ? std::max(sched_lambda_, static_cast<float>(sched_lambda_live_))
                        : sched_lambda_;
  }
  // After an MTP step (scalar or batched, any depth): fold its committed
  // tokens over its modeled time into the adaptive lambda. `rows` is the
  // step's verify rows over all its slots. Replicated inputs, one fixed
  // arithmetic: every rank derives the same value.
  void note_step_for_lambda(int committed, int rows) {
    if (!sched_adapt_) return;
    sched_lambda_live_ = verify_lambda_update(sched_lambda_live_, committed, rows, sched_base_ms_,
                                              sched_row_ms_, kSchedLambdaAlpha);
    ++sched_lambda_steps_;
  }

  bool wide_chain() const {
    return adapt_chain() && packed_depth() < depth_ && !verify_progress_.empty();
  }
  bool wide_sampled_chain(int req) const {
    return wide_chain() && sampled_slot(req) && proposal_drafts_enabled();
  }

  int choose_depth_option(int req, std::span<VerifyPrediction> forecast) {
    if (live_only_schedule()) return live_depth_option(drafts_available(req));
    const float* conf = wait_confidence(req);  // also orders the step after the slot's last replay
    if (live_gated()) {
      ++sched_live_forced_;
      return 0;  // the narrow option
    }
    int avail = drafts_available(req);
    // A wider chain cannot earn tokens past the output limit. Keep the
    // cheapest graph that can finish, including the mandatory target row.
    if (wide_chain() && !depth_hook_)
      avail = verify_finish_limit(std::span(depth_options_).subspan(first_policy_option()), avail,
                                  verify_progress_[req].remaining);
    if (conf == nullptr) {
      ++sched_full_forced_;
      return depth_option_for(avail, avail);
    }
    if constexpr (requires { model_->block_gaps_host(req); typename Model::BatchVerifyPolicy; }) {
      if (block_ && sched_adapt_ && !verify_progress_.empty() && !sampled_slot(req) &&
          !depth_hook_ && !sched_best_option_) {
        // wait_confidence above also orders the physical slot's score gaps.
        using Policy = typename Model::BatchVerifyPolicy;
        const float* gaps = model_->block_gaps_host(req);
        const auto& progress = verify_progress_[req];
        int k = -1;
        if constexpr (requires { model_->block_evidence_host(req); }) {
          const auto* evidence = model_->block_evidence_host(req);
          if (evidence && gaps && gaps[0] >= 0.f)
            k = Policy::scalar_with_evidence(conf, evidence, model_->block_drafts_host(req), avail, progress,
                                             sched_base_ms_, sched_row_ms_, sched_lambda_, forecast);
        }
        if (k < 0)
          k = Policy::scalar(conf, gaps, avail, progress.remaining, sched_base_ms_, sched_row_ms_, sched_lambda_);
#ifdef DGPP_HY41_POSITIONS
        k = hy41::positions::decide(rank_, progress.passes, progress.remaining, avail, conf, gaps,
                                    model_->block_drafts_host(req), k, progress.logit_offset,
                                    forecast.front().id >= 0 ? model_->block_evidence_host(req) : nullptr);
        k = replay_tokens_.stage(rank_, progress.passes, progress.remaining, pending_[req], k);
#endif
        if (k >= 0) return depth_option_for(k, avail);
      }
    }
    if (h_margins_ && !sampled_slot(req) && !depth_hook_ && !sched_best_option_) {
      const float* margins = h_margins_ + static_cast<size_t>(req) * conf_rows_;
      if (margins[0] >= 0.f) return depth_option_for(dspark_greedy_depth(conf, margins, avail), avail);
    }
    const double scale = sampled_slot(req) ? static_cast<double>(sched_sampled_scale_) : 1.0;
    float price = lambda_now();
    if constexpr (requires { Model::sampled_chain_limit(avail, slot_mtp_attempts_[req], slot_mtp_accepts_[req]); }) {
      if (wide_sampled_chain(req) && !depth_hook_) {
        avail = Model::sampled_chain_limit(avail, slot_mtp_attempts_[req], slot_mtp_accepts_[req]);
        // A previous request's acceptance rate must not change how many
        // draws a new seeded request consumes.
        price = std::max(sched_lambda_, static_cast<float>(verify_progress_[req].sampled_rate));
      }
    }
    if (sched_best_option_ && !depth_hook_) {
      if (!solo_rates_.empty() && step_live_ == 1 && !full_path_slot(req)) {
        std::array<float, kSpecRows> scratch;
        const int solo = solo_rates_[req].option(solo_calibration_, model_->session_position(req), conf, avail,
                                                 sched_row_ms_, sched_lambda_, depth_options_, scratch);
        if (solo >= 0) return solo;
      }
      // The per-request batch rule already limits drafts to the output
      // budget. A lone greedy Ergo request has a sparse set of graphs.
      int limit = avail;
      if (block_ && step_live_ == 1 && guard_verify_bursts() && !full_path_slot(req))
        limit = verify_finish_limit(std::span(depth_options_).subspan(first_policy_option()), avail,
                                    verify_progress_[req].remaining);
      const int best = scheduled_verify_best_option(&conf, 1, avail, sched_row_ms_, price, &scale, depth_options_,
                                                    first_policy_option(), limit);
      if (best >= 0) return best;
    }
    float row_ms = sched_row_ms_;
    if constexpr (requires { Model::greedy_row_ms(model_->session_position(req), row_ms); }) {
      if (wide_chain() && !sampled_slot(req) && !depth_hook_ && !lookup_on_)
        row_ms = Model::greedy_row_ms(model_->session_position(req), row_ms);
    }
    int k = scheduled_verify_depth(conf, avail, row_ms, price, scale);
    if (depth_hook_) k = depth_hook_(req, k, conf, depth_);
    return depth_option_for(std::min(k, avail), avail);
  }

  // The batch's one depth (verify_schedule.hpp, the mean-survival rule over
  // the live slots): the whole block when any slot must verify it; a test
  // hook forces per slot, the batch taking the deepest.
  int choose_batch_depth_option(const std::vector<int>& reqs) {
    if (live_only_schedule()) {
      int available = depth_;
      for (const int req : reqs) available = std::min(available, drafts_available(req));
      return live_depth_option(available);
    }
    std::vector<const float*> confs;
    std::vector<double> scales;
    confs.reserve(reqs.size());
    scales.reserve(reqs.size());
    int avail = adapt_chain() ? packed_depth() : depth_;
    bool whole = false;
    for (const int req : reqs) {
      const float* conf = wait_confidence(req);
      avail = std::min(avail, drafts_available(req));
      if (conf == nullptr) whole = true;
      confs.push_back(conf);
      scales.push_back(sampled_slot(req) ? static_cast<double>(sched_sampled_scale_) : 1.0);
    }
    if (live_gated()) {
      ++sched_live_forced_;
      return 0;  // the narrow option
    }
    if (whole) {
      ++sched_full_forced_;
      return depth_option_for(avail, avail);
    }
    if (sched_best_option_ && !depth_hook_) {
      const int best = scheduled_verify_best_option(confs.data(), static_cast<int>(confs.size()), avail, sched_row_ms_,
                                                    lambda_now(), scales.data(), depth_options_, first_policy_option(),
                                                    avail);
      if (best >= 0) return best;
    }
    int k = scheduled_verify_depth_batch(confs.data(), static_cast<int>(confs.size()), avail,
                                         sched_row_ms_, lambda_now(), scales.data());
    if (depth_hook_) {
      int forced = 0;
      for (size_t i = 0; i < reqs.size(); ++i)
        forced = std::max(forced, depth_hook_(reqs[i], k, confs[i], depth_));
      k = forced;
    }
    return depth_option_for(std::min(k, avail), avail);
  }

  // The MTP replay of batch family `family` verifying `rows` rows per
  // slot (rows_per_request_ for the full block, fewer for a reduced-depth
  // variant: the feeds compacted, the draft over those rows, the block's
  // full width drafted and fed back, every slot's confidence published).
  void record_batch_mtp(int family, int rows, bool verify = true) {
    BatchFamily& fam = families_.at(static_cast<size_t>(family));
    const int k = fam.requests;
    const int index = batch_index(family);
    const bool reduced = rows != rows_per_request_;
    const int total = k * rows;
    if (verify) model_->session_graph_capture_batch(rows, k, reduced ? rows_per_request_ : 0);
    else if constexpr (requires { model_->session_graph_capture_batch_inputs(rows, k, 0); })
      model_->session_graph_capture_batch_inputs(rows, k, reduced ? rows_per_request_ : 0);
    else throw std::logic_error("graph engine: mixed verify has no batch inputs");
    record_stage_gate(index, 0, total);
    picker_->record(model_->stream(), verify_pick_inputs(k, rows));
    spec_publish_seq(d_verdict_seq_ + index, h_verdict_seq_ + index,
                    model_->stream());
    snapshot_verify_rows(/*req=*/0, total, /*first_row=*/0);
    model_->session_graph_capture_commit_batch(picker_->device_verdict(0));
    record_batch_drafts(k, rows);
  }

  void record_batch_drafts(int k, int rows, int tail = 0) {
    if (!tail) tail = k;
    if (block_) {
      // The block proposal for every slot: one stacked block forward off
      // the verdicts writes the slots' feeds and mirrors.
      if constexpr (requires { model_->session_graph_capture_block_draft_batch(picker_->device_verdict(0), k); })
        model_->session_graph_capture_block_draft_batch(picker_->device_verdict(0), k);
      for (int q = 0; q < k; ++q) record_confidence_publish(q, q);  // slot q's walk wrote request q's row
      return;
    }
    if constexpr (requires { model_->set_next_draft_width(record_drafts_); })
      if (h_margins_ && record_drafts_ > 0 && record_drafts_ < depth_) model_->set_next_draft_width(record_drafts_);
    model_->session_graph_capture_draft_batch(picker_->device_verdict(0));
    DevicePicker::Inputs draft_b =
        draft_pick_inputs(picker_->device_verdict(0), k, rows);
    draft_b.report_margin = h_margins_ && !proposal_drafts_enabled();
    arm_draft_sampling_batch(draft_b, /*draft_index=*/0);
    picker_->record(model_->stream(), draft_b);
    if constexpr (Model::kBatchedDraftChain) {
      // Depth >= 2: every slot's chain rows, one pick each, and the
      // feed of every draft per request.
      std::vector<const PickVerdict*> drafts{picker_->device_verdict(1)};
      const int width = record_drafts_ > 0 ? record_drafts_ : depth_;  // the narrow variant drafts what it verifies
      for (int c = 1; c < width; ++c) {
        const bool last = c == width - 1;
        const int active = last ? tail : k;
        const auto* verify = picker_->device_verdict(0);
        const auto* prev = picker_->device_verdict(c);
        if constexpr (requires { Model::last_chain_requests(depth_, k, rows); })
          model_->session_graph_capture_draft_chain_batch(verify, prev, c - 1, c == 1, last, active);
        else
          model_->session_graph_capture_draft_chain_batch(verify, prev, c - 1, c == 1, last);
        DevicePicker::Inputs chain_b = chain_pick_inputs(active, 1 + c);
        chain_b.report_margin = draft_b.report_margin;
        arm_draft_sampling_batch(chain_b, /*draft_index=*/c);
        picker_->record(model_->stream(), chain_b);
        drafts.push_back(picker_->device_verdict(1 + c));
      }
      if constexpr (requires { Model::last_chain_requests(depth_, k, rows); })
        model_->session_graph_capture_next_tokens_batch(drafts, tail);
      else
        model_->session_graph_capture_next_tokens_batch(drafts);
    } else {
      model_->session_graph_capture_next_tokens_batch(
          picker_->device_verdict(1));
    }
    // Scheduling: every slot of the batch publishes its block confidence
    // (the next replay of any of them, scalar or batched, is scheduled).
    const int margin_rows = draft_b.report_margin ? (record_drafts_ > 0 ? record_drafts_ : depth_) : 0;
    for (int q = 0; q < k; ++q) {
      const int width = record_drafts_ - (q >= tail);
      record_confidence_publish(q, q, margin_rows ? margin_rows - (q >= tail) : 0,
                                compact_batches() ? batch_request_map() + q : nullptr, width);
    }
  }

  // The reduced-depth variant `di` of batch family `family`.
  // The graph a step replays when it also prefills. Its verify ran eagerly
  // beside the prefill group, so the graph is the pick and draft tail: one
  // for each verify depth the family replays (`di`, -1 without a schedule).
  void ensure_mixed_batch_graph(int family, int di, int rows) {
    if constexpr (MixedPrefillModel<Model>) {
      BatchFamily& fam = families_.at(static_cast<size_t>(family));
      fam.mixed_execs.resize(std::max<size_t>(1, depth_options_.size()));
      auto& execs = fam.mixed_execs[static_cast<size_t>(std::max(0, di))];
      if (execs[0] != nullptr) return;
      model_->prepare_mixed_verify(rows);
      record_drafts_ = schedule_ && di >= 0 ? draft_width(di) : 0;
      for (int parity = 0; parity < graph_copies_; ++parity) {
        set_batch_map_source(compact_batches() ? fam.request_maps[parity] : nullptr);
        execs[parity] = capture_variant(mixed_variant(family, std::max(0, di), parity),
            [&] {
              if (spec_enabled()) record_batch_mtp(family, rows, false);
              else record_batch_plain(family, false);
            });
      }
      record_drafts_ = 0;
    }
  }
  // Every graph of that kind a family can replay (can_mix_prefill: a family
  // that holds the whole block), recorded at the warm-up so that a step
  // which also prefills records nothing while serving. Returns how many.
  int warm_mixed_batch_graphs(int family) {
    int recorded = 0;
    if constexpr (MixedPrefillModel<Model>) {
      BatchFamily& fam = families_.at(static_cast<size_t>(family));
      if (!supports_mixed_prefill() || fam.max_rows != 0 ||
          mixed_variant(family, std::max(0, full_depth_option()), graph_copies_ - 1) >= net::kBusMaxGraphVariants)
        return 0;
      if (schedule_ && spec_enabled()) {
        // A step with a prefill group takes one depth for the batch, any of the options.
        for (int di = first_sched_option(); di <= full_depth_option(); ++di) {
          ensure_mixed_batch_graph(family, di, 1 + depth_options_[static_cast<size_t>(di)]);
          recorded += graph_copies_;
        }
      } else if (block_ && block_rows_budget_ > 0 && !depth_options_.empty()) {
        const int di = block_depth_option(fam.requests);
        ensure_mixed_batch_graph(family, di, 1 + depth_options_[static_cast<size_t>(di)]);
        recorded += graph_copies_;
      } else {
        ensure_mixed_batch_graph(family, -1, rows_per_request_);
        recorded += graph_copies_;
      }
      model_->session_graph_use_batch_contract(rows_per_request_, fam.requests);
    }
    return recorded;
  }
  void ensure_sched_batch_graph(int family, int di) {
    BatchFamily& fam = families_.at(static_cast<size_t>(family));
    std::array<cudaGraphExec_t, 2>& execs = fam.sched_execs.at(static_cast<size_t>(di));
    if (execs[0] != nullptr) return;
    const int rows = 1 + depth_options_.at(static_cast<size_t>(di));
    record_drafts_ = draft_width(di);
    for (int parity = 0; parity < graph_copies_; ++parity)
      execs[static_cast<size_t>(parity)] = capture_variant(
          sched_batch_variant(family, di, parity),
          [&] {
            set_batch_map_source(compact_batches() ? fam.request_maps[parity] : nullptr);
            record_batch_mtp(family, rows);
          });
    record_drafts_ = 0;
    model_->session_graph_use_batch_contract(fam.max_rows > 0 ? rows : rows_per_request_, fam.requests);
    DGPP_LOG_INFO(
        "rank {}: serving reduced-depth row-batched graph IDs {} "
        "captured for {} slots x {} rows ({} of the {} drafts)",
        rank_, graph_ids(sched_batch_variant(family, di, 0)),
        fam.requests, rows, rows - 1, depth_);
  }

  void record_batch_plain(int family, bool verify = true) {
    const int k = families_.at(static_cast<size_t>(family)).requests;
    const int rows = k * rows_per_request_;
    const int index = batch_index(family);
    if (verify) model_->session_graph_capture_batch(rows_per_request_, k);
    else if constexpr (requires { model_->session_graph_capture_batch_inputs(rows_per_request_, k); })
      model_->session_graph_capture_batch_inputs(rows_per_request_, k);
    else throw std::logic_error("graph engine: mixed verify has no batch inputs");
    record_stage_gate(index, 0, rows);
    picker_->record(model_->stream(), verify_pick_inputs(k));
    spec_publish_seq(d_verdict_seq_ + index, h_verdict_seq_ + index, model_->stream());
    model_->session_graph_capture_commit_batch(picker_->device_verdict(0));
    model_->session_graph_capture_verify_next_tokens_batch(picker_->device_verdict(0));
  }

  void ensure_batch_graph(int family) {
    BatchFamily& fam = families_.at(static_cast<size_t>(family));
    if (fam.execs[0] != nullptr) return;
    const bool mtp = spec_enabled();
    const int k = fam.requests;
    const int rows = k * rows_per_request_;
    if (compact_batches()) {
      for (auto*& map : fam.request_maps) {
        DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&map), k * sizeof(int32_t),
                                   cudaHostAllocDefault));
        for (int q = 0; q < k; ++q) map[q] = q;
      }
    }
    const auto build = [&](int parity) {
      set_batch_map_source(compact_batches() ? fam.request_maps[static_cast<size_t>(parity)]
                                             : nullptr);
      if (mtp) {
        record_batch_mtp(family, rows_per_request_);
        return;
      }
      record_batch_plain(family);
    };
    for (int parity = 0; parity < graph_copies_; ++parity)
      fam.execs[static_cast<size_t>(parity)] = capture_variant(
          batch_variant(family, parity), [&] { build(parity); });
    model_->session_graph_use_batch_contract(rows_per_request_, k);
    DGPP_LOG_INFO(
        "rank {}: serving row-batched graph IDs {} captured for {} "
        "slots x {} rows = {} fixed rows{} (a batch is selected at {}+ live "
        "requests, the smallest that covers the live slots)",
        rank_, graph_ids(batch_variant(family, 0)), k,
        rows_per_request_, rows, mtp ? ", MTP" : "", batch_min_live_);
  }

  // Waits on the slot's pinned verdict sequence until the replay's verdict
  // node published it (the verify's pick is done; the tail runs on). The
  // thread parks on the sequence where the CPU can (cpu_wait.hpp).
  void wait_verdict(const Replay& r) const {
    const size_t index =
        static_cast<size_t>(r.batched ? batch_index(r.family) : r.req);
    if (!cpu_wait::wait_until_at_least(h_verdict_seq_ + index, r.verdict_seq,
                                       std::chrono::milliseconds(pick_timeout_ms_)))
      throw std::runtime_error(
          "graph engine: the replay's verdict did not publish within the "
          "pick timeout");
  }
  cudaEvent_t end_event(const Replay& r) const {
    return r.batched ? families_[static_cast<size_t>(r.family)]
                           .end_events[static_cast<size_t>(r.parity)]
                     : end_events_[static_cast<size_t>(r.req)]
                                  [static_cast<size_t>(r.parity)];
  }

  // Arms the replay's bus window and enqueues its graph behind whatever
  // runs on the model stream; its end event follows. At most one older
  // replay stays in flight (the bus holds two windows).
  void launch(Replay r) {
    while (inflight_.size() >= 2) settle_front();
    const bool reduced =
        r.depth_option >= 0 && r.depth_option < full_depth_option();
    if (reduced && r.batched && !r.mixed && r.rows_option < 0) ++reduced_batch_replays_;
    const int copy = graph_copies_ == 1 ? 0 : r.parity;
    const size_t idx = static_cast<size_t>(copy);
    cudaGraphExec_t exec;
    if (r.batched) {
      const BatchFamily& fam = families_[static_cast<size_t>(r.family)];
      if (r.rows_option >= 0) {
        r.variant = rows_variant(r.family, r.rows_option, copy);
        exec = fam.rows_execs[static_cast<size_t>(r.rows_option)][idx];
      } else if (r.mixed) {
        const int di = std::max(0, r.depth_option);
        r.variant = mixed_variant(r.family, di, copy);
        exec = fam.mixed_execs[static_cast<size_t>(di)][idx];
      } else if (reduced) {
        r.variant = sched_batch_variant(r.family, r.depth_option, copy);
        exec = fam.sched_execs[static_cast<size_t>(r.depth_option)][idx];
      } else {
        r.variant = batch_variant(r.family, copy);
        exec = fam.execs[idx];
      }
    } else if (reduced) {
      const int index = r.hold_depth ? full_depth_option() : r.depth_option;
      r.variant = sched_variant(r.req, index, copy);
      exec = sched_execs_[static_cast<size_t>(r.req)][static_cast<size_t>(index)][idx];
    } else {
      r.variant = scalar_variant(r.req, copy);
      exec = scalar_execs_[static_cast<size_t>(r.req)][idx];
    }
    // At most one older replay remains. Its bus cells cannot be rearmed
    // until its end event and graph_replay_finish. Different shapes keep
    // overlapping, each with its own cells and alternating end events.
    if (!inflight_.empty() && inflight_.front().variant == r.variant) settle_front();
    r.verdict_seq = ++verdict_seq_[static_cast<size_t>(
        r.batched ? batch_index(r.family) : r.req)];
    if (schedule_ && !live_only_schedule() && spec_enabled()) {
      // Every MTP replay publishes the block confidence of the slots it
      // drafts for; the next scalar step of such a slot waits for it.
      if (r.batched) {
        const int k = compact_batches() ? static_cast<int>(r.reqs.size()) : families_[r.family].requests;
        for (int q = 0; q < k; ++q) {
          const int req = compact_batches() ? r.reqs[q] : q;
          ++conf_seq_[req];
          conf_stale_[req] = false;
        }
      } else {
        ++conf_seq_[static_cast<size_t>(r.req)];
        conf_stale_[static_cast<size_t>(r.req)] = false;
      }
    }
    std::string err;
    if (!bus_->graph_replay_arm(&err, r.variant))
      throw std::runtime_error("graph engine replay arm: " + err);
    if (trace_)
      DGPP_LOG_INFO("rank {}: pipeline launch slot {} parity {} variant {} "
                    "(inflight {})",
                    rank_, r.req, r.parity, r.variant, inflight_.size());
    DGPP_CUDA_OK(cudaGraphLaunch(exec, model_->stream()));
    DGPP_CUDA_OK(cudaEventRecord(end_event(r), model_->stream()));
    const int slots = r.batched ? families_.at(static_cast<size_t>(r.family)).requests : 1;
    decode_batch_stats_.slots = slots;
    decode_batch_stats_.active = static_cast<int>(r.reqs.size());
    decode_batch_stats_.rows_per_request = r.rows;
    ++decode_batch_stats_.replays;
    ++decode_batch_stats_.replays_by_slots[slots];
    if (r.rows_option >= 0) {
      // Per-request depths: the pass's own rows, one of them a slot that is not live.
      decode_batch_stats_.rows += r.rows_total;
      decode_batch_stats_.padded_rows += slots - static_cast<int>(r.reqs.size());
    } else {
      decode_batch_stats_.rows += slots * r.rows;
      decode_batch_stats_.padded_rows += (slots - static_cast<int>(r.reqs.size())) * r.rows;
    }

    if (trace_)
      DGPP_LOG_INFO("rank {}: pipeline launched slot {} parity {}", rank_,
                    r.req, r.parity);
    // (TRIED 2026-09-09 and removed: cudaGraphUpload of the other parity's
    // exec on a side stream while this replay runs, to leave the next
    // launch only its enqueue. The fabric read no gain on Qwen T=1
    // (22.0–22.1 ms off vs 22.1–22.2 on) and GLM slipped — T=1 29.9 → 30.4,
    // MTP 40.4 → 41.5 ms per step — so the upload contends with the running
    // replay rather than hiding behind it.)
    inflight_.push_back(std::move(r));
  }
  // The oldest replay in flight: its end, its bus window (finished in arm
  // order), the stage handshake's verdict, and its draft verdicts (the
  // block's picks at its tail) into the slots' drafts.
  void settle_front() {
    Replay r = std::move(inflight_.front());
    inflight_.pop_front();
    if (trace_)
      DGPP_LOG_INFO("rank {}: pipeline settle slot {} parity {}: waiting end",
                    rank_, r.req, r.parity);
    DGPP_CUDA_OK(cudaEventSynchronize(end_event(r)));
    if (trace_)
      DGPP_LOG_INFO("rank {}: pipeline settle slot {} parity {}: ended", rank_,
                    r.req, r.parity);
    std::string err;
    if (!bus_->graph_replay_finish(pick_timeout_ms_, &err)) {
      bus_->dump_graph_cells("engine finish");
      throw std::runtime_error("graph engine replay finish: " + err);
    }
    if (sampling_) {
      const size_t index =
          static_cast<size_t>(r.batched ? batch_index(r.family) : r.req);
      if (__atomic_load_n(h_stage_late_ + index, __ATOMIC_ACQUIRE) != 0u)
        throw std::runtime_error(
            "graph engine: the stage handshake timed out — the replay's "
            "pick ran before the host staged its masks");
    }
    if (spec_enabled()) {
      for (size_t q = 0; q < r.reqs.size(); ++q) {
        const int req = r.reqs[q];
        // A slot the host re-drafted (its sampled fallback) carries the
        // true drafts already; the replay's provisional picks are its
        // alone — the other slots' picks stand (2026-09-10: one slot's
        // fallback used to drop every slot's drafts of a batched replay).
        if (std::find(r.redrafted.begin(), r.redrafted.end(), req) !=
            r.redrafted.end())
          continue;
        std::vector<int32_t>& drafts = drafts_[static_cast<size_t>(req)];
        if (block_) {
          // The recorded block draft's mirror (published by the replay's
          // last kernels, complete at its end event).
          if constexpr (requires { model_->block_drafts_host(req); }) {
            const int32_t* d = model_->block_drafts_host(req);
            for (int c = 0; c < depth_; ++c) {
              if (d[c] < 0 || d[c] >= vocab_)
                throw std::runtime_error("graph engine: invalid block draft " + std::to_string(c + 1) +
                                         " for slot " + std::to_string(req));
              drafts[static_cast<size_t>(c)] = d[c];
            }
          }
          if constexpr (requires { model_->block_candidates_host(req); }) {
            if (block_cands_ > 0) {
              const int32_t* cands = model_->block_candidates_host(req);
              drafts_cands_[static_cast<size_t>(req)].assign(
                  cands, cands + static_cast<size_t>(depth_) * static_cast<size_t>(block_cands_));
            }
          }
          continue;
        }
        // A narrow replay drafted its width: the mirror past it follows the
        // device feed (a batch zeroes those rows, a scalar replay leaves the
        // older step's), and the next step does not verify them.
        int width = depth_;
        if (r.rows_option >= 0)
          width = packed_draft_width(families_[r.family].requests, r.rows_total, static_cast<int>(q));
        else if (r.hold_depth)
          width = packed_depth();
        else if (schedule_ && r.depth_option >= 0)
          width = r.batched ? draft_width(r.depth_option) : scalar_draft_width(r.depth_option);
        if (r.batched)
          for (int c = width; c < depth_; ++c) drafts[static_cast<size_t>(c)] = 0;
        for (int c = 0; c < width; ++c) {
          const PickVerdict draft = picker_->verdict(
              1 + c, r.batched ? (compact_batches() ? static_cast<int>(q) : req) : 0);
          if (draft.rows != 1 || draft.accepted != 1 || draft.next < 0 ||
              draft.next >= vocab_)
            throw std::runtime_error(
                "graph engine: invalid draft verdict " + std::to_string(c + 1) +
                " for slot " + std::to_string(req));
          drafts[static_cast<size_t>(c)] = draft.next;
        }
      }
    }
  }
  void settle_older() {
    while (inflight_.size() > 1) settle_front();
  }

 public:
  // Settles every replay in flight: the bus's eager gate is open after
  // this, and every slot's drafts are the block's latest. Any eager use
  // of the bus (a prefill, an eager verify or draft, the host's fallback
  // gathers) must follow a drain; the gates' eager oracles call it.
  void drain() {
    while (!inflight_.empty()) settle_front();
  }

 private:

  // The step's fed rows for slot `req`: the pending token and its drafts.
  std::vector<int64_t> feed_of(int req) const {
    std::vector<int64_t> feed{pending_[static_cast<size_t>(req)]};
    for (const int32_t d : drafts_[static_cast<size_t>(req)]) feed.push_back(d);
    return feed;
  }

  // Drafts 2..depth eagerly off the block's recursion (the open, and the
  // sampled fallback's re-draft), each a greedy pick of the chain row's
  // head. A chain row past the context is skipped: its draft repeats the
  // previous one (any valid id; it cannot stand).
  // Every draft row's proposal for slot `req` says "none" from here on
  // (n = 0): the host re-drafts the whole chain.
  void invalidate_proposal(int req) {
    if (d_proposals_ == nullptr) return;
    for (int t = 0; t < kSampleProposalSlots; ++t) {
      DraftProposal* d = d_proposals_ + static_cast<size_t>(req) * kSampleProposalSlots + t;
      DGPP_CUDA_OK(cudaMemsetAsync(&d->n, 0, sizeof(int32_t), model_->stream()));
      if (h_proposals_ != nullptr)
        h_proposals_[static_cast<size_t>(req) * kSampleProposalSlots + t].n = 0;
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
  }

  // The block drafter's eager draft (the open, and the sampled fallback's
  // re-draft) off `anchor`, the slot's pending token: the whole block in
  // one forward on every rank (identical by construction: replicated
  // layers, the folded top-K). A block that cannot run (the context's
  // tail, the pool) repeats the anchor — any valid ids; the verify judges.
  void block_draft_eagerly(int req, int32_t anchor) {
    std::vector<int32_t>& drafts = drafts_[static_cast<size_t>(req)];
    drafts.assign(static_cast<size_t>(depth_), anchor);
    if constexpr (requires { model_->dflash2_draft(req, int64_t{}, &drafts); }) {
      std::vector<int32_t> block;
      if (model_->dflash2_draft(req, anchor, &block) && static_cast<int>(block.size()) == depth_)
        drafts = block;
    }
  }

  void chain_drafts_eagerly(int req) {
    if (block_) return;  // the block is proposed whole
    std::vector<int32_t>& drafts = drafts_[static_cast<size_t>(req)];
    int runs = 0;
    const int width = eager_chain_width();
    for (int c = 1; c < width; ++c)
      if (model_->session_draft_chain_fits(req, c - 1)) runs = c;
    for (int c = 1; c < depth_; ++c) {
      if (c > runs) {
        drafts[static_cast<size_t>(c)] = drafts[static_cast<size_t>(c - 1)];
        continue;
      }
      (void)model_->session_draft_chain(req, drafts[static_cast<size_t>(c - 1)],
                                        /*index=*/c - 1, /*first=*/c == 1,
                                        /*last=*/c == runs);
      drafts[static_cast<size_t>(c)] =
          picker_->run(model_->stream(), scalar_pick_inputs(1)).next;
    }
    // These chain rows are argmax drafts: no proposal describes them.
    if (depth_ > 1) invalidate_chain_proposals(req);
  }

  void invalidate_chain_proposals(int req) {
    if (d_proposals_ == nullptr) return;
    for (int t = 1; t < kSampleProposalSlots; ++t) {
      DraftProposal* d = d_proposals_ + static_cast<size_t>(req) * kSampleProposalSlots + t;
      DGPP_CUDA_OK(cudaMemsetAsync(&d->n, 0, sizeof(int32_t), model_->stream()));
      if (h_proposals_ != nullptr)
        h_proposals_[static_cast<size_t>(req) * kSampleProposalSlots + t].n = 0;
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
  }

  // The history ends at the pending token, both at open and after a
  // verdict. A sampled proposal must be selected before looking at the
  // draft draws. Only greedy MTP may use agreement or splice a suffix.
  LookupDraft mtp_lookup(int req) const {
    if (!lookup_on_ || block_ || !model_->mtp_enabled()) return {};
    if (grammar_[static_cast<size_t>(req)] && grammar_[static_cast<size_t>(req)]->active()) return {};
    if (depth_ < 1 || pending_[static_cast<size_t>(req)] < 0) return {};
    const auto& history = lookup_hist_[static_cast<size_t>(req)];
    if (sampled_slot(req)) {
      if constexpr (requires { Model::kSampledLookup; })
        if (Model::kSampledLookup) return history.sampled_block(depth_, lookup_nstrong_);
      return {};
    }
    return history.propose(depth_, lookup_nmin_, lookup_nstrong_);
  }

  // The device-pick base is fresh here: settle_older runs before every
  // collect, so drafts_ holds the tail picks of the replay just decided.
  // Silent steps check the history index. A firing step reseeds the slot's
  // persistent feed so the next replay (scalar or batch) verifies the
  // fused rows, and fed_drafts_ follows so the next collect's mirror sees
  // what was actually fed. No drain: the seed rides the model stream
  // behind the in-flight tail (stream-ordered, synced inside the seed),
  // and the pipeline's settle cadence is unchanged. Point masses only —
  // the commit rule never sees the draft source.
  void maybe_fuse_lookup(int req, const LookupDraft& lu) {
    if (lu.drafts.empty()) return;
    std::vector<int32_t>& drafts = drafts_[static_cast<size_t>(req)];
    const bool sampled = sampled_slot(req);
    const auto fused = sampled ? lu.drafts : lookup_fuse(drafts, lu, lookup_nstrong_, lookup_agree_).drafts;
    if (!sampled && fused == drafts) return;
    DGPP_LOG_DEBUG("rank {}: lookup slot {} fires (match {} at {}, {} drafts{})", rank_, req, lu.match_len,
                   lu.match_end, lu.drafts.size(), lu.strong ? "" : " on agree");
    drafts = fused;
    fed_drafts_[static_cast<size_t>(req)] = drafts;
    fed_frozen_[static_cast<size_t>(req)] = 1;
    model_->session_graph_seed_feed(req, feed_of(req));
    // Discard the replay's picks even if a prefill drains the graph and
    // reseeds this feed before verification.
    if (!inflight_.empty()) inflight_.back().redrafted.push_back(req);
    if (sampled) {
      // Even an identical neural draw has a different proposal law.
      // Clear both mirrors after the graph tail. The device verifier and
      // its host fallback now see a point mass on every replacement row.
      invalidate_proposal(req);
      ++lookup_sampled_fused_steps_;
    }
    ++lookup_fused_steps_;
    if (!lu.strong) ++lookup_agree_fused_steps_;
  }

  // The block drafter's lookup, for a request decoding alone: when the
  // request's last tokens repeat text whose continuation lies wholly beyond
  // the draft's reach, the pass verifies that continuation in place of the
  // draft's block. Called before the pass is staged. It seeds the slot's
  // feed behind the last replay's tail, whose draft the seed replaces, and
  // the pass then verifies the whole block: the confidence published for
  // the slot describes the draft's block, not these rows. The proposals are
  // point masses, so a sampled slot's rows say "none" and the verify takes
  // each with the target's own probability of it, as it takes an argmax
  // draft. Exact either way: the target decides every token.
  // Only earlier occurrences outside the draft's reach are eligible.
  bool maybe_feed_lookup_block(int req) {
    if (!lookup_on_ || !block_ || depth_ < 1 || pending_[static_cast<size_t>(req)] < 0) return false;
    if (grammar_[static_cast<size_t>(req)] && grammar_[static_cast<size_t>(req)]->active())
      return false;  // staged grammar masks follow the draft's rows
    int64_t reach = lookup_block_reach_;
    if (reach < 0) {
      reach = INT64_MAX;
      if constexpr (requires { model_->dflash2_context_reach(); }) reach = model_->dflash2_context_reach();
    }
    const auto& hist = lookup_hist_[static_cast<size_t>(req)];
    const int64_t n = hist.size();
    // The last index an occurrence may end at: its `depth_` continuation
    // tokens all lie more than `reach` positions behind the pending token.
    if (reach == INT64_MAX || n - 1 - reach - depth_ < 0) return false;
    if (hist.back() != pending_[static_cast<size_t>(req)]) return false;  // the mirror is not at the pending token
    const auto lu = hist.propose(depth_, lookup_nstrong_, lookup_nstrong_, n - 1 - reach - depth_);
    if (!lu.covers(depth_)) return false;
    std::vector<int64_t> feed{pending_[static_cast<size_t>(req)]};
    for (const int32_t d : lu.drafts) {
      if (d < 0 || d >= vocab_) return false;
      feed.push_back(d);
    }
    DGPP_LOG_DEBUG("rank {}: lookup slot {} feeds a match of {} ending {} positions back", rank_, req, lu.match_len,
                   n - 1 - lu.match_end);
    // Behind the last replay's tail on the model stream, and synced: the
    // tail's own rows and proposals are written before these replace them.
    model_->session_graph_seed_feed(req, feed);
    if (sampled_slot(req)) invalidate_proposal(req);
    fed_drafts_[static_cast<size_t>(req)] = lu.drafts;
    fed_frozen_[static_cast<size_t>(req)] = 1;
    ++lookup_block_fed_;
    return true;
  }

  // `rows`: the verify's rows this replay decided (rows_per_request_, or a
  // scheduled scalar replay's 1 + verified drafts).
  // `row0`: the request's first row of a ragged batch (-1: the uniform
  // layout, verdict_request * rows).
  std::vector<int32_t> collect_verdict(int req, int verdict_request,
                                       bool batched, int rows = -1, int row0 = -1) {
    if (rows < 0) rows = rows_per_request_;
#ifdef DGPP_HY41_POSITIONS
    PickVerdict verify = picker_->verdict(0, verdict_request);
    replay_tokens_.settle(verify);
#else
    const PickVerdict verify = picker_->verdict(0, verdict_request);
#endif
    if (verify.rows != rows || verify.accepted < 1 ||
        verify.accepted > rows)
      throw std::runtime_error(
          "graph engine: invalid verdict for slot " + std::to_string(req) +
          " (rows " + std::to_string(verify.rows) + ", accepted " +
          std::to_string(verify.accepted) + ")");
    model_->session_graph_settle(req, verify.accepted, rows);
    // The prefix cache's hop snapshot (M7 under the multi-row step): armed
    // by the scheduler for the aligned position row 1 sat on; taken from
    // the state after row 0 when row 1 stood — here, before another slot's
    // scalar step can reuse the spec snapshot rows. A one-row provisional
    // verdict skips capture; sampled fallback below can still pass the hop.
    if (hop_slot_[static_cast<size_t>(req)] >= 0) {
      const int slot = hop_slot_[static_cast<size_t>(req)];
      const int64_t hop = hop_position_[static_cast<size_t>(req)];
      hop_slot_[static_cast<size_t>(req)] = -1;
      auto& result = hop_results_[static_cast<size_t>(req)];
      result.status = PrefixHopStatus::kNotTaken;
      if (verify.accepted >= 2) {
        const int rows_after = verify.accepted - 1;
        if (model_->session_position(req) != hop + rows_after)
          throw std::runtime_error(
              "graph engine: slot " + std::to_string(req) + " sits at " +
              std::to_string(model_->session_position(req)) + " after a " +
              std::to_string(verify.accepted) + "-row step, the armed hop expects " +
              std::to_string(hop + rows_after));
        const bool stored = arena_.snapshot_post_row0(
            req, slot, hop, batched ? (row0 >= 0 ? row0 : verdict_request * rows) : 0, rows_after);
        result.status = stored ? PrefixHopStatus::kStored : PrefixHopStatus::kNoBlock;
      }
    }

    std::vector<int32_t> decided;
    decided.reserve(static_cast<size_t>(verify.accepted));
    for (int row = 0; row < verify.accepted; ++row) {
      const int32_t token = verify.winners[row];
      if (token < 0 || token >= vocab_)
        throw std::runtime_error(
            "graph engine pick out of range for slot " +
            std::to_string(req) + ": " + std::to_string(token));
      decided.push_back(token);
    }
    int32_t next = verify.next;
    // The drafts this step fed (the verify's rows after the first); the
    // slot's drafts are replaced below by the block's new ones.
    const std::vector<int32_t>& fed_drafts = fed_drafts_[static_cast<size_t>(req)];
    DGPP_LOG_DEBUG("rank {}: slot {} verdict: rows {} accepted {} next {} fed drafts {}/{} (batched {})", rank_, req,
                   rows, verify.accepted, verify.next, fed_drafts.empty() ? -1 : fed_drafts[0],
                   fed_drafts.size() > 1 ? fed_drafts[1] : -1, batched);
    if (block_cands_ > 0 && verify.accepted < rows && next >= 0) {
      // The first rejected draft: where does the target's correction sit
      // among the candidates the walk scored at that position?
      const std::vector<int32_t>& cands = fed_cands_[static_cast<size_t>(req)];
      const int miss = verify.accepted - 1;
      const size_t base = static_cast<size_t>(miss) * static_cast<size_t>(block_cands_);
      int rank = sched::SchedulerEngine::MtpAcceptance::kMissRanks;
      if (miss >= 0 && base + static_cast<size_t>(block_cands_) <= cands.size())
        for (int c = 0; c < block_cands_ && c < sched::SchedulerEngine::MtpAcceptance::kMissRanks; ++c)
          if (cands[base + static_cast<size_t>(c)] == next) { rank = c; break; }
      ++miss_rank_[rank];
    }
    const bool stochastic = sampled_slot(req);
    const bool full_path = full_path_slot(req);
    if (stochastic) {
      ++sampled_steps_;
      ++slot_sampled_[static_cast<size_t>(req)];
    }
    std::vector<sample::Result>& report =
        pending_logprobs_[static_cast<size_t>(req)];
    if (full_path && !stochastic) {
      // The greedy request through the full path (logprobs or penalties):
      // the device decided the argmax rows under the raw normalizer; the
      // context mirror and the report follow.
      const SampleOutcome& o = picker_->outcome(0, verdict_request);
      std::vector<int32_t>& context = context_[static_cast<size_t>(req)];
      for (int t = 1; t < verify.accepted; ++t)
        context.push_back(fed_drafts[static_cast<size_t>(t - 1)]);
      context.push_back(next);
      if (report_[static_cast<size_t>(req)])
        for (int row = 0; row < verify.accepted; ++row)
          report.push_back(device_result(o, row, verify.winners[row]));
    }
    if (stochastic && spec_enabled()) {
      // The T-row verify's sampled verdict. The context mirror follows the
      // device count table: a draft joins it only when it stands.
      const SampleOutcome& o = picker_->outcome(0, verdict_request);
      sample::Rng& rng = rng_[static_cast<size_t>(req)];
      std::vector<int32_t>& context = context_[static_cast<size_t>(req)];
      if (!o.sampled)
        throw std::runtime_error(
            "graph engine: the device made no stochastic decision for a "
            "sampled MTP slot " + std::to_string(req));
      DGPP_LOG_DEBUG(
          "rank {}: slot {} device MTP sampling outcome: fallback_row {} "
          "accepted_draft {} counter {} winners {}/{} accepted {} of {}",
          rank_, req, o.fallback_row, o.accepted_draft, o.counter,
          verify.winners[0], verify.winners[1], verify.accepted,
          rows);
      if (o.fallback_row < 0) {
        // The device's draws: one per draft that stood, two for the reject
        // that ended the chain (the test and the residual), one for the
        // last row's plain sample when every draft stood; under block
        // verification the block's rows - 1 uniforms and one final draw.
        const uint64_t draws = o.block != 0 ? static_cast<uint64_t>(rows)
                               : verify.accepted < rows
                                   ? static_cast<uint64_t>(verify.accepted) + 1
                                   : static_cast<uint64_t>(rows);
        if (o.counter != rng.counter + draws)
          throw std::runtime_error(
              "graph engine: the device consumed " +
              std::to_string(o.counter - rng.counter) + " draws for a " +
              std::to_string(rows) + "-row step that committed " +
              std::to_string(verify.accepted) + " (expected " +
              std::to_string(draws) + ")");
        rng.counter = o.counter;  // the draft pick draws on its own stream
        for (int t = 1; t < verify.accepted; ++t)
          context.push_back(fed_drafts[static_cast<size_t>(t - 1)]);
        context.push_back(next);
        if (report_[static_cast<size_t>(req)])
          for (int row = 0; row < verify.accepted; ++row)
            report.push_back(device_result(o, row, verify.winners[row]));
      } else {
        // The host decides between windows: the replay in flight (this
        // one) ends first — its window finished, its provisional draft
        // picks skipped (the host re-drafts below).
        if (!inflight_.empty()) inflight_.back().redrafted.push_back(req);
        drain();
        next = serve_mtp_fallback(req, verdict_request, o, verify, fed_drafts,
                                  &decided, batched, &report, rows, row0);
      }
    } else if (stochastic) {
      const SampleOutcome& o = picker_->outcome(0, verdict_request);
      sample::Rng& rng = rng_[static_cast<size_t>(req)];
      if (!o.sampled)
        throw std::runtime_error(
            "graph engine: the device made no stochastic decision for a "
            "sampled slot " + std::to_string(req));
      DGPP_LOG_DEBUG(
          "rank {}: slot {} device sampling outcome: fallback {} counter {} "
          "normalizer {:.6f} covered {:.6f} next {} logprob {:.4f}",
          rank_, req, o.fallback, o.counter, o.normalizer[0], o.covered_mass[0],
          verify.next, o.logprob[0]);
      if (o.fallback) {
        if (o.counter != rng.counter)
          throw std::runtime_error(
              "graph engine: the device's counter drifted from the host's "
              "on a fallback");
        drain();
        const sample::Result r = serve_fallback(req, verdict_request, o);
        next = r.token;
        decided.back() = next;
        if (report_[static_cast<size_t>(req)]) report.push_back(r);
        // The graph fed itself the provisional token; the true one replaces
        // it in the slot's persistent feed before the next replay.
        model_->session_graph_seed_feed(req, {next});
      } else {
        if (o.counter != rng.counter + 1)
          throw std::runtime_error(
              "graph engine: the device consumed " +
              std::to_string(o.counter - rng.counter) +
              " draws for one T=1 step");
        rng.counter = o.counter;
        if (report_[static_cast<size_t>(req)])
          report.push_back(device_result(o, 0, next));
      }
      context_[static_cast<size_t>(req)].push_back(next);
    }
    // Count the final verdict: a sampled fallback can accept drafts that
    // the device provisionally rejected. The decided block contains one
    // non-speculative token plus its accepted draft prefix. Attempts still
    // cover only the positions verified by this scheduled replay.
    for (int p = 0; p + 1 < rows; ++p) {
      const size_t pi = static_cast<size_t>(p);
      ++mtp_attempts_[pi];
      ++slot_mtp_attempts_[static_cast<size_t>(req)][pi];
      if (decided.size() > static_cast<size_t>(p + 1)) {
        ++mtp_accepts_[pi];
        ++slot_mtp_accepts_[static_cast<size_t>(req)][pi];
      }
    }
    pending_[static_cast<size_t>(req)] = next;
    if (!solo_rates_.empty())
      solo_rates_[req].record(!batched && step_live_ == 1, static_cast<int>(decided.size()), rows,
                              sched_base_ms_, sched_row_ms_, solo_calibration_.alpha);
    if (!verify_progress_.empty())
      verify_progress_[req].record(static_cast<int>(decided.size()));
    if (lookup_on_) {
      // The mirror follows the decided transcript, whose last entry is the
      // new pending (verify.next reads the same row) — fused against it in
      // place, no extra append. Every slot's mirror stays complete so the
      // gate cannot desynchronize ranks.
      // A block drafter's slot is fed at its next pass (maybe_feed_lookup_block).
      auto& lh = lookup_hist_[static_cast<size_t>(req)];
      for (int32_t t : decided) lh.append(t);
      if (!block_ && rows > 1) maybe_fuse_lookup(req, mtp_lookup(req));
    }
    if (std::unique_ptr<text::GrammarState>& grammar =
            grammar_[static_cast<size_t>(req)]) {
      // The committed tokens advance the grammar in transcript order; the
      // sampler never produced one outside its mask, so the state stays
      // live (a dead state would mean a contract breach upstream).
      for (const int32_t token : decided) grammar->advance(token);
      if (!grammar->active() && grammar->spec().active())
        DGPP_LOG_WARN(
            "rank {}: slot {} grammar died on a committed token — the pick "
            "left its mask (state {})",
            rank_, req, grammar->state_name());
    }
    // The block's new drafts land when the replay's tail settles
    // (settle_front), unless the host re-drafted.
    mtp_redrafted_ = false;
    return decided;
  }

  // The sampled MTP step's fallback (DESIGN §9/§10) at row t = the outcome's
  // fallback_row: the device committed rows [0, t] (the consumed token and
  // the drafts before row t, which stood), and the in-graph draft ran on
  // those provisional rows, so the block rolls back to its ring snapshot
  // first. The host gathers row t from the verify snapshot and decides it
  // under the device's normalizer: a row before the last tests its draft —
  // a reject is the residual token; a stand means the draft joins the
  // count table and the context, and the verify's next row re-runs eagerly
  // and is decided the same way (the chain continues on the host exactly
  // as the device would have, draw for draw); the last row is sampled
  // plainly. Then the true rows re-draft eagerly (the chain included), the
  // feed is reseeded, the counter is pushed. Returns the new next token
  // and rewrites `decided`.
  int32_t serve_mtp_fallback(int req, int verdict_request,
                             const SampleOutcome& o,
                             const PickVerdict& verify,
                             const std::vector<int32_t>& fed_drafts,
                             std::vector<int32_t>* decided, bool batched,
                             std::vector<sample::Result>* report, int replay_rows, int replay_row0 = -1) {
    const bool reporting = report_[static_cast<size_t>(req)];
    sample::Rng& rng = rng_[static_cast<size_t>(req)];
    std::vector<int32_t>& context = context_[static_cast<size_t>(req)];
    const sample::Params& p = params_[static_cast<size_t>(req)];
    const int count = model_->lm_vocab_count();
    const int begin = model_->lm_vocab_begin();
    // The fallback finishes only the rows this replay verified. The full
    // draft width still determines storage strides and the next draft, but
    // a reduced replay has fewer block draws and an earlier plain last row.
    const int T = replay_rows;
    const int t0 = o.fallback_row;

    // The device's draws: one per draft that stood before row t0 (the
    // fallback row's own draw is the host's); under block verification
    // the whole block's T - 1 uniforms.
    const uint64_t device_draws = o.block != 0 ? static_cast<uint64_t>(T - 1) : static_cast<uint64_t>(t0);
    if (t0 < 0 || t0 >= T || verify.accepted != t0 + 1 ||
        o.counter != rng.counter + device_draws)
      throw std::runtime_error(
          "graph engine: a row-" + std::to_string(t0) +
          " fallback must commit the rows before it (" +
          std::to_string(verify.accepted) + " committed) with their draws "
          "consumed (" + std::to_string(o.counter - rng.counter) +
          ", expected " + std::to_string(device_draws) + " for " +
          std::to_string(T) + " replay rows)");
    rng.counter = o.counter;
    // The draft block ran on the provisional rows: back to its snapshot (a
    // block drafter keeps no state: its planes are overwritten by position).
    if (!block_) model_->session_draft_rollback(req, verify.accepted);
    // The drafts the device accepted before row t0 joined its count table;
    // the mirror and the report follow.
    std::vector<int32_t> rows;  // the rows' tokens: the block's next inputs
    for (int t = 0; t < t0; ++t) {
      const int32_t d = fed_drafts[static_cast<size_t>(t)];
      context.push_back(d);
      rows.push_back(d);
      if (reporting) report->push_back(device_result(o, t, d));
    }
    // The verify rows from the snapshot the graph took before its draft
    // (the logits buffer itself holds the draft head's rows now). A scalar
    // replay snapshots into its slot's rows at the full block's stride; a
    // batched one copies its k x rows walk as it stands, so a slot's rows
    // sit at the REPLAY's rows per request — the full block's only at full
    // depth. (Until 2026-10-02 the batch was read at the full stride too:
    // a sampled slot past the first of a reduced-depth batch gathered
    // another slot's row, which check_gathered_row refuses.)
    const auto gather_row = [&](size_t t) {
      // (A ragged batch: the request's own first row of the pass.)
      const size_t slot_row0 =
          batched ? (replay_row0 >= 0 ? static_cast<size_t>(replay_row0)
                                      : static_cast<size_t>(compact_batches() ? verdict_request : req) *
                                            static_cast<size_t>(replay_rows))
                  : static_cast<size_t>(req) * rows_per_request_;
      const float* src = d_verify_logits_ + (slot_row0 + t) * count;
      DGPP_CUDA_OK(cudaMemcpyAsync(h_fallback_row_, src, sizeof(float) * count,
                                   cudaMemcpyDeviceToHost, model_->stream()));
      DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
      bus_gather_logits(*bus_, rank_, world_, h_fallback_row_, count, begin,
                        static_cast<int>(vocab_), sample_gather_scratch_,
                        pick_timeout_ms_, &fallback_full_);
    };
    gather_row(static_cast<size_t>(t0));
    check_gathered_row(o.covered_mass[t0], o.normalizer[t0], p,
                       t0 == 0 ? "row 0" : "row");
    int32_t next = -1;
    int t = t0;
    bool gathered = true;  // row t is the gathered snapshot row
    typename Model::Outputs eager;  // else the eagerly re-run row t
    for (;;) {
      // The mask staged for row t, which only a slot with a grammar has.
      const text::TokenMask& m =
          masks_[static_cast<size_t>(req) * rows_per_request_ + t];
      const text::TokenMask* mask =
          grammar_[static_cast<size_t>(req)] != nullptr && m.constrained() ? &m : nullptr;
      if (t + 1 < T && o.block != 0) {
        // Block verification rejected the block at row t0 = tau and its
        // residual lay in the unseen tail: the host draws (p_tau P - Q)+
        // over the complete row (the pure regime; a materialized final set
        // never falls back), then the chain ends on that token.
        if (!gathered || t != t0)
          throw std::runtime_error("graph engine: a block fallback decides its own row only");
        const int32_t draft = fed_drafts[static_cast<size_t>(t)];
        sample::Proposal q;
        if (h_proposals_ != nullptr) {
          const DraftProposal& dp = h_proposals_[static_cast<size_t>(req) * kSampleProposalSlots + t];
          if (dp.n > 0 && dp.token == draft)
            for (int e = 0; e < dp.n; ++e) q.mass.emplace_back(dp.ids[e], dp.mass[e]);
        }
        const sample::Result r = sample::block_residual_complete(
            fallback_full_.data(), static_cast<int>(vocab_), o.normalizer[t], o.block_p, draft,
            q.empty() ? nullptr : &q, p, rng);
        bus_check_decision_digest(*bus_, rank_, false, r, o.normalizer[t], sample_prefix_scratch_,
                                  pick_timeout_ms_, "graph block-verify fallback row");
        if (reporting) report->push_back(r);
        next = r.token;
        rows.push_back(next);
        break;
      }
      if (t + 1 < T) {
        const int32_t draft = fed_drafts[static_cast<size_t>(t)];
        sample::SpecPrefixDecision d;
        if (gathered) {
          d = sample::spec_accept_complete(fallback_full_.data(),
                                               static_cast<int>(vocab_),
                                               o.normalizer[t], draft, p, rng);
          bus_check_decision_digest(*bus_, rank_, d.accepted, d.result,
                                    o.normalizer[t], sample_prefix_scratch_,
                                    pick_timeout_ms_, "graph MTP fallback row");
        } else {
          // Row t under the mask staged for it (the grammar advanced by
          // the drafts), the bias, and the context as it stands.
          step_timing::Scope tick(step_timing::kPick);
          d = bus_spec_accept(*bus_, rank_, world_, eager.logits.data(),
                              static_cast<int>(eager.lm_vocab_count),
                              eager.lm_vocab_begin, static_cast<int>(vocab_),
                              draft, p, rng, context, kSamplingCandidates,
                              sample_prefix_scratch_, sample_gather_scratch_,
                              pick_timeout_ms_, &fallback_full_, mask,
                              bias_row(req));
          if (!d.resolved)
            throw std::runtime_error(
                "graph engine: the eager fallback row did not resolve");
        }
        if (reporting) report->push_back(d.result);
        if (!d.accepted) {
          next = d.result.token;
          rows.push_back(next);
          break;
        }
        // The draft stood after all: it joins the device count table (the
        // verdict committed only the rows before it), the context and the
        // rows, then the verify's next row runs eagerly.
        device_sample_adjust_count(d_counts_ + static_cast<size_t>(req) * vocab_,
                                draft, +1, static_cast<int>(vocab_),
                                model_->stream());
        DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
        context.push_back(draft);
        rows.push_back(draft);
        eager = model_->session_verify(req, std::vector<int64_t>{draft});
        gathered = false;
        ++t;
      } else {
        sample::Result r;
        if (gathered) {
          r = sample::sample_complete_logits(fallback_full_.data(),
                                             static_cast<int>(vocab_),
                                             o.normalizer[t], p, rng);
          bus_check_decision_digest(*bus_, rank_, true, r, o.normalizer[t],
                                    sample_prefix_scratch_, pick_timeout_ms_,
                                    "graph MTP fallback last row");
        } else {
          r = prefill_sample_(eager, p, rng, context, mask, bias_row(req));
        }
        if (reporting) report->push_back(r);
        next = r.token;
        rows.push_back(next);
        break;
      }
    }
    if (next < 0 || next >= vocab_)
      throw std::runtime_error("graph engine MTP fallback token out of range");
    context.push_back(next);
    *decided = rows;
    // The true rows through the draft block, eagerly; the greedy draft
    // picks, the chain included.
    std::vector<int32_t>& drafts = drafts_[static_cast<size_t>(req)];
    if (block_) {
      block_draft_eagerly(req, next);
    } else {
      drafts[0] = prefill_pick_(model_->session_draft(
          req, std::vector<int64_t>(rows.begin(), rows.end())));
    }
    // This draft is the host's argmax, not a draw from the draft head's
    // distribution, so the proposal the graph's draft pick left behind no
    // longer describes it: clear it and let the next verify use the plain
    // rule (2026-09-10; the ratio rule is only exact for a draft actually
    // drawn from the proposal it is tested against).
    invalidate_proposal(req);
    chain_drafts_eagerly(req);
    // The graph published the provisional drafts' confidence; the true
    // drafts' is on the device only. Copy it (no replay of this slot is
    // in flight: the fallback drained).
    refresh_confidence_eagerly(req);
    mtp_redrafted_ = true;
    {
      std::vector<int64_t> feed{next};
      for (const int32_t d : drafts) feed.push_back(d);
      model_->session_graph_seed_feed(req, feed);
    }
    (void)batched;
    push_counter(req);
    ++fallbacks_;
    ++slot_fallbacks_[static_cast<size_t>(req)];
    return next;
  }

  std::vector<int32_t> step_scalar(int req) {
    ensure_scalar_graph(req);
    if (step_live_ == 1 && guard_verify_bursts()) verify_burst_.scalar(verify_progress_[req], sched_lambda_live_);
    // The scheduled verify depth: the option (and its rows) this replay
    // verifies at; the full block when scheduling is off.
    int di = -1;
    int rows = rows_per_request_;
    // A lookup beyond the draft's reach takes the pass: its rows are in the
    // slot's feed and the pass verifies the whole block.
    const bool looked = spec_enabled() && maybe_feed_lookup_block(req);
    bool hold = false;
    std::array<VerifyPrediction, kSpecRows> forecast{};
    if (schedule_ && spec_enabled()) {
      di = looked ? full_depth_option() : choose_depth_option(req, forecast);
      rows = 1 + depth_options_[static_cast<size_t>(di)];
      if constexpr (requires { Model::grow_solo_chain(false, 0, 0, 0); }) {
        if (hold_variant0_ >= 0 && !depth_hook_ && !lookup_on_ && rows == 1 + packed_depth()) {
          const int p = packed_depth() - 1;
          const int64_t position = sampled_slot(req) ? 0 : model_->session_position(req);
          hold = !Model::grow_solo_chain(wide_sampled_chain(req), slot_mtp_attempts_[req][p],
                                         slot_mtp_accepts_[req][p], position);
        }
      }
      if (di < full_depth_option()) ensure_sched_graph(req, di, hold);
      ++sched_hist_[static_cast<size_t>(di)];
      if (sched_narrow_ || h_margins_ || adapt_chain())
        drafts_avail_[static_cast<size_t>(req)] = hold ? packed_depth() : scalar_draft_width(di);
      publish_draft_floor(&req, 1);
    }
    // The pinned row metadata (the MTP feed itself is device-resident; a
    // plain T=1 graph uploads the staged token at its start).
    if (spec_enabled()) {
      std::vector<int64_t> feed = feed_of(req);
      if (looked)
        for (int c = 0; c < depth_; ++c)
          feed[static_cast<size_t>(1 + c)] = fed_drafts_[static_cast<size_t>(req)][static_cast<size_t>(c)];
      if (rows < static_cast<int>(feed.size())) feed.resize(static_cast<size_t>(rows));
      model_->session_graph_stage(req, feed);
    } else {
      model_->session_graph_stage(req, pending_[static_cast<size_t>(req)]);
    }
    // Launch first: the window armed and the graph enqueued behind the
    // previous replay's tail. Then settle that tail (its drafts are this
    // replay's fed rows, already on the device; the masks need them),
    // stage the masks for this replay's pick and publish, and wait for
    // the verdict — the draft block's tail runs on while the host works.
    Replay r;
    r.req = req;
    r.parity = scalar_parity_[static_cast<size_t>(req)];
    scalar_parity_[static_cast<size_t>(req)] ^= 1;
    r.reqs = {req};
    r.depth_option = di;
    r.hold_depth = hold;
    r.rows = rows;
    launch(std::move(r));
    settle_older();
    // A lookup-fused slot keeps the fused rows its seed published instead
    // (same staleness note as the batch path above).
    if (fed_frozen_[static_cast<size_t>(req)])
      fed_frozen_[static_cast<size_t>(req)] = 0;
    else
      fed_drafts_[static_cast<size_t>(req)] = drafts_[static_cast<size_t>(req)];
    if (block_cands_ > 0) fed_cands_[static_cast<size_t>(req)] = drafts_cands_[static_cast<size_t>(req)];
    stage_masks(req, rows);
    publish_stage(req);
    wait_verdict(inflight_.back());
    if (!pipeline_) drain();  // after the publish: the replay's gate waits on it
    std::vector<int32_t> out = collect_verdict(req, /*verdict_request=*/0, /*batched=*/false, rows);
    if constexpr (requires { model_->block_evidence_host(req); typename Model::BatchVerifyPolicy; }) {
      if (forecast.front().id >= 0)
        Model::BatchVerifyPolicy::observe(forecast, out, verify_progress_[req].logit_offset);
    }
#ifdef DGPP_HY41_POSITIONS
    hy41::positions::verdict(rows, out);
    replay_tokens_.commit(out, pending_[req]);
#endif
    if (schedule_ && spec_enabled()) {
      const int committed = static_cast<int>(out.size());
      note_step_for_lambda(committed, rows);
      if (wide_sampled_chain(req)) {
        auto& rate = verify_progress_[req].sampled_rate;
        rate = verify_lambda_update(rate > 0. ? rate : sched_lambda_, committed, rows, sched_base_ms_,
                                    sched_row_ms_, kSchedLambdaAlpha);
      }
    }
    if (looked) {
      lookup_block_rows_ += static_cast<uint64_t>(rows - 1);
      lookup_block_accepted_ += out.empty() ? 0 : static_cast<uint64_t>(out.size() - 1);
    }
    return out;
  }

  // The slot's masks for the coming replay (M6 6g): row 0 under the
  // grammar's current state, row 1 (MTP) under the state advanced by the
  // pending draft (row 1 is used only when the draft stands, in which case
  // that is exactly its position; a draft outside the mask kills the copy
  // and leaves row 1 unconstrained — it is discarded either way). Written
  // to the device table on the model stream ahead of the graph launch; an
  // unconstrained position writes a zero header.
  void stage_masks(int req, int rows = -1) {
    if (!sampling_) return;
    const int n = rows > 0 ? rows : rows_per_request_;
    std::unique_ptr<text::GrammarState>& grammar = grammar_[static_cast<size_t>(req)];
    uint32_t* h = h_masks_ + static_cast<size_t>(req) * rows_per_request_ * mask_stride_;
    if (!grammar) {
      // An unconstrained slot says so in its own rows every replay. A
      // batch stages its masks by position (stage_masks_compact), so the
      // rows of this slot may hold the mask of whichever request last sat
      // at that position, and that request may have retired since.
      for (int t = 0; t < n; ++t) h[static_cast<size_t>(t) * mask_stride_] = 0u;
      return;
    }
    stage_mask_rows(req, n, h);
    // The device table takes the rows through the replay's upload node,
    // behind the stage handshake (record_stage_gate).
  }
  // Slot `req`'s masks for `rows` rows into the pinned rows at `h`: row 0
  // under the grammar's current state, row t under the state advanced by
  // the drafts before it (a draft outside its mask kills the copy: the
  // rows after stay unconstrained and are discarded with it).
  void stage_mask_rows(int req, int rows, uint32_t* h) {
    std::unique_ptr<text::GrammarState>& grammar = grammar_[static_cast<size_t>(req)];
    text::TokenMask* m = &masks_[static_cast<size_t>(req) * rows_per_request_];
    grammar->mask(&m[0]);
    if (rows > 1) {
      text::GrammarState after = *grammar;
      const std::vector<int32_t>& drafts = drafts_[static_cast<size_t>(req)];
      for (int t = 1; t < rows; ++t) {
        after.advance(drafts[static_cast<size_t>(t - 1)]);
        after.mask(&m[t]);
      }
    }
    for (int t = 0; t < rows; ++t) {
      uint32_t* row = h + static_cast<size_t>(t) * mask_stride_;
      row[0] = m[t].constrained() ? static_cast<uint32_t>(m[t].allowed) : 0u;
      if (m[t].constrained())
        std::copy(m[t].words.begin(), m[t].words.end(), row + 1);
    }
  }
  // The reduced-depth batch's masks: the k slots' rows compacted at
  // `rows` per slot (the pick's row r is mask row r), every header
  // written (zero for an unconstrained or closed slot).
  void stage_masks_compact(int k, int rows, const std::vector<int>* map = nullptr) {
    if (!sampling_) return;
    for (int q = 0; q < k; ++q) {
      const int req = map ? (q < static_cast<int>(map->size()) ? (*map)[q] : -1) : q;
      uint32_t* h = h_masks_ + static_cast<size_t>(q) * rows * mask_stride_;
      if (req >= 0 && live_[static_cast<size_t>(req)] && grammar_[static_cast<size_t>(req)]) {
        stage_mask_rows(req, rows, h);
      } else {
        for (int t = 0; t < rows; ++t) h[static_cast<size_t>(t) * mask_stride_] = 0u;
      }
    }
  }
  // The gathered row is the row the device decided over iff its prefix's
  // covered mass under the device's normalizer is the device's, bit for
  // bit (the same candidates, the same masses, the same order) — the
  // invariant a wrong row breaks (the draft head's row did, silently,
  // until the verify snapshot). Loud, never papered over.
  void check_gathered_row(double device_covered, double normalizer,
                          const sample::Params& p, const char* what) const {
    const std::vector<sample::Candidate> top = sample::local_topk(
        fallback_full_.data(), static_cast<int>(vocab_), 0, candidates_);
    double covered = 0.0;
    for (const sample::Candidate& c : top)
      covered += detmath::exp_d(
          static_cast<double>(c.logit / p.temperature) - normalizer);
    if (std::memcmp(&covered, &device_covered, sizeof(double)) != 0)
      throw std::runtime_error(std::format(
          "graph engine: the gathered fallback {} is not the row the device "
          "decided over (covered mass {:.9g} vs the device's {:.9g}) — the "
          "verify snapshot and the pick disagree",
          what, covered, device_covered));
  }

  // Records the copy of the verify's logits rows [first_row, first_row +
  // rows) — as the pick left them — into the snapshot at slot `req`'s
  // rows, before the draft block overwrites the buffer (a kernel node:
  // the decode graph is kernels-only).
  void snapshot_verify_rows(int req, int rows, int first_row) {
    if (d_verify_logits_ == nullptr) return;
    const size_t count = static_cast<size_t>(model_->lm_vocab_count());
    device_copy(d_verify_logits_ + static_cast<size_t>(req) * rows_per_request_ * count,
                model_->device_logits() + static_cast<size_t>(first_row) * count,
                sizeof(float) * static_cast<size_t>(rows) * count, model_->stream());
  }
  // Zero headers for the slot's rows: unconstrained until staged again. The
  // host's copies go with them: the fallback's eagerly re-run rows read
  // those, and a previous occupant's mask must not outlive its grammar.
  void clear_masks(int req) {
    if (!sampling_ || d_masks_ == nullptr) return;
    for (int t = 0; t < rows_per_request_; ++t)
      masks_[static_cast<size_t>(req) * rows_per_request_ + t].allowed = 0;
    uint32_t* h = h_masks_ + static_cast<size_t>(req) * rows_per_request_ * mask_stride_;
    for (int t = 0; t < rows_per_request_; ++t) h[static_cast<size_t>(t) * mask_stride_] = 0u;
    for (int t = 0; t < rows_per_request_; ++t) {
      const size_t off =
          (static_cast<size_t>(req) * rows_per_request_ + t) * mask_stride_;
      DGPP_CUDA_OK(cudaMemcpyAsync(d_masks_ + off, h_masks_ + off,
                                   sizeof(uint32_t), cudaMemcpyHostToDevice,
                                   model_->stream()));
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
  }

  bool sampled_slot(int req) const {
    return sampling_ && params_[static_cast<size_t>(req)].temperature > 0.0f;
  }
  // The device outcome's report for one decided row, as the host's Result.
  static sample::Result device_result(const SampleOutcome& o, int row,
                                          int32_t token) {
    sample::Result r;
    r.token = token;
    r.logprob = o.logprob[row];
    for (int i = 0; i < o.top_count[row]; ++i)
      r.top_logprobs.emplace_back(o.top_ids[row][i], o.top_logprobs[row][i]);
    return r;
  }
  // Slots that take the full sampling path on the device and the host
  // sampler at the prefill: stochastic ones, and greedy ones that report
  // logprobs or carry penalties (decided as the argmax under the raw
  // distribution, bitwise the greedy pick's token).
  bool full_path_slot(int req) const {
    if (!sampling_) return false;
    const sample::Params& p = params_[static_cast<size_t>(req)];
    return p.temperature > 0.0f || report_[static_cast<size_t>(req)] ||
           p.repetition_penalty != 1.0f || p.frequency_penalty != 0.0f ||
           p.presence_penalty != 0.0f ||
           grammar_[static_cast<size_t>(req)] != nullptr ||
           !bias_[static_cast<size_t>(req)].empty();
  }

  void push_spec(int req, const SampleSpec& spec) {
    h_specs_[req] = spec;
    DGPP_CUDA_OK(cudaMemcpyAsync(d_specs_ + req, h_specs_ + req,
                                 sizeof(SampleSpec), cudaMemcpyHostToDevice,
                                 model_->stream()));
    if (d_head_greedy_ != nullptr) {
      // Plain greedy: no temperature, logprobs, penalties, bias or grammar
      // (full_path_slot's complement); the draft additionally when the
      // scheduled verify depth does not read the draft's probabilities.
      const uint8_t g = full_path_slot(req) ? 0 : 1;
      const uint8_t gd = (g != 0 && !draft_full_path_) ? 1 : 0;
      DGPP_CUDA_OK(cudaMemcpyAsync(d_head_greedy_ + req, &g, 1, cudaMemcpyHostToDevice, model_->stream()));
      DGPP_CUDA_OK(cudaMemcpyAsync(d_head_greedy_ + slots_ + req, &gd, 1, cudaMemcpyHostToDevice, model_->stream()));
    }
    if (d_draft_specs_ != nullptr) {
      // The draft picks' spec: the slot's, reporting logprobs when the
      // scheduled verify depth reads the draft head's probabilities (the
      // full path decides the same argmax under the raw normalizer).
      SampleSpec draft = spec;
      // An explicitly greedy drafter still needs a fresh logprob at
      // every position. Its picks remain raw argmaxes even when the
      // target request samples with temperature or penalties.
      if (draft_full_path_ && !proposal_drafts_enabled()) draft = SampleSpec{};
      if (draft_full_path_) draft.logprobs = std::max(0, draft.logprobs);
      DGPP_CUDA_OK(cudaMemcpyAsync(d_draft_specs_ + req, &draft,
                                   sizeof(SampleSpec), cudaMemcpyHostToDevice,
                                   model_->stream()));
    }
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
  }
  void push_counter(int req) {
    SampleSpec spec = h_specs_[req];
    spec.counter = rng_[static_cast<size_t>(req)].counter;
    push_spec(req, spec);
  }

  // The exact fallback between windows (DESIGN §10): the device penalized
  // the request's logits row in place and folded the normalizer; the host
  // gathers the row from every rank, decides over the complete list with
  // the reserved draw, echoes rank 0's digest, and pushes the advanced
  // counter back to the device spec.
  sample::Result serve_fallback(int req, int verdict_request,
                                    const SampleOutcome& o) {
    const int count = model_->lm_vocab_count();
    const int begin = model_->lm_vocab_begin();
    const size_t row = static_cast<size_t>(verdict_request) * rows_per_request_;
    DGPP_CUDA_OK(cudaMemcpyAsync(h_fallback_row_,
                                 model_->device_logits() + row * count,
                                 sizeof(float) * count, cudaMemcpyDeviceToHost,
                                 model_->stream()));
    DGPP_CUDA_OK(cudaStreamSynchronize(model_->stream()));
    bus_gather_logits(*bus_, rank_, world_, h_fallback_row_, count, begin,
                      static_cast<int>(vocab_), sample_gather_scratch_,
                      pick_timeout_ms_, &fallback_full_);
    sample::Rng& rng = rng_[static_cast<size_t>(req)];
    check_gathered_row(o.covered_mass[0], o.normalizer[0],
                       params_[static_cast<size_t>(req)], "row");
    const sample::Result r = sample::sample_complete_logits(
        fallback_full_.data(), static_cast<int>(vocab_), o.normalizer[0],
        params_[static_cast<size_t>(req)], rng);
    bus_check_decision_digest(*bus_, rank_, /*resolved=*/true, r,
                              o.normalizer[0], sample_prefix_scratch_,
                              pick_timeout_ms_, "graph sample fallback");
    if (r.token < 0 || r.token >= vocab_)
      throw std::runtime_error("graph engine fallback token out of range: " +
                               std::to_string(r.token));
    push_counter(req);
    ++fallbacks_;
    ++slot_fallbacks_[static_cast<size_t>(req)];
    return r;
  }

 public:
  // Fallbacks served so far (the measurement record's fallback rate).
  uint64_t fallbacks() const { return fallbacks_; }

 private:

  void log_mode_change(bool batched, size_t live, int family) {
    const int mode = batched ? 1 + family : 0;
    if (last_mode_ == mode) return;
    last_mode_ = mode;
    const int rows = batched ? families_[static_cast<size_t>(family)].requests *
                                   rows_per_request_
                             : rows_per_request_;
    DGPP_LOG_DEBUG(
        "rank {}: adaptive decode selected {} graph ({} rows) at {} live "
        "request{} (batch crossover {})",
        rank_, batched ? "row-batched" : "scalar", rows, live,
        live == 1 ? "" : "s", batch_min_live_);
  }

  const bool compact_batches_;
  Model* model_ = nullptr;
  net::CollectiveBus* bus_ = nullptr;
  int rank_ = 0;
  int world_ = 1;
  int64_t vocab_ = 0;
  int pick_timeout_ms_ = 60000;
  uint16_t* sample_prefix_scratch_ = nullptr;
  uint16_t* sample_gather_scratch_ = nullptr;
  bool sampling_ = false;
  int candidates_ = 0;
  DraftProposal* d_proposals_ = nullptr;  // device [slots][proposal slots]
  DraftProposal* h_proposals_ = nullptr;  // pinned mirror, the fallback's
  SampleSpec* d_specs_ = nullptr;   // device [slots]
  SampleSpec* h_specs_ = nullptr;   // pinned mirror
  int32_t* d_counts_ = nullptr;        // device [slots][vocab]
  int64_t* d_prompt_ids_ = nullptr;    // device [max_context]
  int64_t* h_prompt_ids_ = nullptr;    // pinned [max_context]
  float* h_fallback_row_ = nullptr;    // pinned [lm_vocab_count]
  std::vector<float> fallback_full_;
  // Constrained decoding (M6 6g): the grammar per slot, the two staged
  // masks per slot, the device/pinned mask table [slots*rows][stride].
  const text::GrammarVocab* grammar_vocab_ = nullptr;
  std::vector<std::unique_ptr<text::GrammarState>> grammar_;
  std::vector<text::TokenMask> masks_;
  uint32_t* d_masks_ = nullptr;
  uint32_t* h_masks_ = nullptr;
  int mask_stride_ = 0;
  // The logit bias: the device table [slots][vocab] the pick
  // reads for the rows whose spec says biased, a pinned row for uploads,
  // and the host copy per slot for the host-side decisions.
  float* d_bias_ = nullptr;
  float* h_bias_row_ = nullptr;
  std::vector<std::vector<float>> bias_;
  float* d_verify_logits_ = nullptr;  // device [slots][rows][count]: the
                                      // verify rows the MTP fallback decides over
  std::vector<sample::Params> params_;
  std::vector<sample::Rng> rng_;
  std::vector<std::vector<int32_t>> context_;  // prompt + decided, per slot
  std::vector<bool> report_;                    // logprobs asked, per slot
  std::vector<std::vector<sample::Result>> pending_logprobs_;
  DecodeSample prefill_sample_;
  uint64_t fallbacks_ = 0;
  uint64_t sampled_steps_ = 0;  // stochastic collects (the fallback rate's base)
  std::vector<uint64_t> slot_sampled_, slot_fallbacks_;  // per slot, reset at close
  bool mtp_redrafted_ = false;  // this collect re-drafted on the host
  int slots_ = 0;
  int rows_per_request_ = 1;
  int max_rows_ = kDecodeRows;      // the model's decode-row ceiling
  bool batch_unavailable_ = false;  // slots * rows past it (or no batched chain): scalar only
  // Per-position draft acceptance: engine-wide and per slot.
  std::array<uint64_t, 8> mtp_attempts_{}, mtp_accepts_{};
  std::vector<std::array<uint64_t, 8>> slot_mtp_attempts_, slot_mtp_accepts_;
  std::array<std::array<float, 8>, kPickMaxRequests> sampled_history_{};
  // Context-lookup drafting (engine.lookup_draft): per-slot token history
  // (the prefill prompt + every decided token, whose last entry is the new
  // pending). Sized on set_lookup_drafts; empty unless on.
  bool lookup_on_ = false;
  int lookup_nmin_ = 6, lookup_nstrong_ = 8, lookup_agree_ = 2;
  std::vector<LookupHistory> lookup_hist_;
  uint64_t lookup_fused_steps_ = 0;
  uint64_t lookup_agree_fused_steps_ = 0;  // the fused steps taken below nstrong, on agreement
  // A block drafter's lookup (maybe_feed_lookup_block): the positions its
  // draft reads when a test sets them (-1: the drafter's own), the passes
  // fed, their draft rows and how many of those the target accepted.
  int64_t lookup_block_reach_ = -1;
  uint64_t lookup_block_fed_ = 0, lookup_block_rows_ = 0, lookup_block_accepted_ = 0;
  uint64_t lookup_sampled_fused_steps_ = 0;
  // A fused slot's fed_drafts_ holds its seeded rows until the next
  // snapshot point, which consumes (clears) the flag instead of copying
  // the mirror's one-step-stale picks over them.
  std::vector<char> fed_frozen_;
  std::vector<int> hop_slot_;          // per slot: the armed hop's arena slot, -1 none
  std::vector<int64_t> hop_position_;  // per slot: the armed hop's position
  std::vector<PrefixHopResult> hop_results_;  // consumed once, independently of final token counts
  int batch_min_live_ = 1;
  int last_mode_ = -1;  // 0 scalar variants, 1 + family for a row batch
  DecodePick prefill_pick_;
  std::unique_ptr<DevicePicker> picker_;
  // Recorder storage is referenced by graph nodes and must outlive the exec.
  std::unique_ptr<GraphRecordReducer> recorder_;
  // Pipelined replay alternates end events. The verdict arrives at the
  // verify pick, so the next launch can overlap the previous draft tail.
  // Two executables per shape give repeated launches independent bus cells.
  // With one executable, launch() first settles any replay using those
  // cells. Its end event still follows the slot's own parity clock.
  std::vector<std::array<cudaGraphExec_t, 2>> scalar_execs_;
  std::vector<int> scalar_parity_;
  std::vector<std::array<cudaEvent_t, 2>> end_events_;
  // Batch families in ascending slot count. Each has its own parity clock,
  // end events and one or two executables per shape, just like scalar slots.
  struct BatchFamily {
    int requests = 0;
    // > 0: a depth-capped family — its slots times the full block exceed
    // the decode batch, so it replays only at scheduled depths of at most
    // max_rows - 1 drafts (max_rows rows per request) and has no full-block
    // variant. 0: the full block fits.
    int max_rows = 0;
    std::array<cudaGraphExec_t, 2> execs{{nullptr, nullptr}};
    std::vector<std::array<cudaGraphExec_t, 2>> mixed_execs;  // [verify depth][parity]
    std::array<cudaEvent_t, 2> end_events{{nullptr, nullptr}};
    std::array<int32_t*, 2> request_maps{};
    int parity = 0;
    // The scheduled verify depth: the family's reduced-depth variants
    // [option] (the last option is `execs`) and its replays per option.
    std::vector<std::array<cudaGraphExec_t, 2>> sched_execs;
    std::vector<uint64_t> sched_hist;
    // The per-request verify depth (engine.mtp_schedule_per_request): the
    // totals of verify rows the family holds a graph for (ascending from 0),
    // those graphs [total][parity], the first of their variants and the
    // replays per total.
    std::vector<int> rows_totals;
    std::vector<std::array<cudaGraphExec_t, 2>> rows_execs;
    std::vector<uint64_t> rows_hist;
    int rows_variant0 = 0;
  };
  sched::SchedulerEngine::DecodeBatchStats decode_batch_stats_;
  std::vector<BatchFamily> families_;
  std::vector<uint64_t> family_steps_;
  // The verdict's publication: per slot (and per batch family, at index
  // slots_ + family)
  // the device replay counter the verdict node bumps, its pinned mirror
  // the host polls, and the host's expected count.
  uint64_t* h_verdict_seq_ = nullptr;
  uint64_t* d_verdict_seq_ = nullptr;
  std::vector<uint64_t> verdict_seq_;
  std::deque<Replay> inflight_;  // launched, end not yet settled (<= 2)
  // DGPP_PIPELINE=0 settles every replay right after its launch (no
  // overlap): the bisecting knob and the operational escape hatch.
  bool pipeline_ = [] {
    const char* v = std::getenv("DGPP_PIPELINE");
    return v == nullptr || std::string(v) != "0";
  }();

  bool trace_ = std::getenv("DGPP_PIPELINE_TRACE") != nullptr;

  // The stage handshake: per slot (and per batch family, at slots_ + f) the
  // host's published stage sequence (pinned), the device's replay counter,
  // and the late flag the wait node sets on a timeout.
  uint64_t* h_stage_seq_ = nullptr;
  uint64_t* d_stage_seq_ = nullptr;
  uint32_t* h_stage_late_ = nullptr;
  std::vector<uint64_t> stage_seq_;
  std::vector<int64_t> pending_;
#ifdef DGPP_HY41_POSITIONS
  hy41::positions::ReplayTokens replay_tokens_;
#endif
  // Per slot: the drafts fed with the pending token, one per position
  // (depth_ of them; depth 1 is the two-row step as built).
  std::vector<std::vector<int32_t>> drafts_;
  // The current verify's inputs, frozen after the older replay settles and
  // before this replay can publish new drafts (including another slot's fallback).
  std::vector<std::vector<int32_t>> fed_drafts_;
  int depth_ = 0;
  int tail_ = 0;       // engine.lookup_tail: extra verify rows past the MTP block. The device chain
                       // spans them like any drafts (deeper MTP); a strong lookup match fuses over the
                       // whole width instead. A pinned mode: fewer batch slots for a longer block.
  // ---- the confidence-scheduled verify depth (configure_verify_schedule) ----
  bool schedule_ = false;
  float sched_row_ms_ = 0.f;
  float sched_lambda_ = 0.f;          // the configured lambda (the floor when adaptive)
  float sched_base_ms_ = 0.f;         // the modeled step's fixed part (adaptive lambda)
  bool sched_adapt_ = false;          // lambda follows the modeled throughput
  double sched_lambda_live_ = 0.0;    // the EWMA (replicated arithmetic)
  uint64_t sched_lambda_steps_ = 0;
  static constexpr double kSchedLambdaAlpha = 1.0 / 64.0;
  int sched_min_depth_ = 1;
  // A sampled slot's acceptance per position as a fraction of the confidence
  // head's (verify_schedule.hpp: accept_scale); 0: a sampled slot verifies
  // the whole block. With argmax drafts (set_proposal_drafts(false)), and
  // with draws only under set_sampled_schedule_drawn: a draw is not the
  // token the head scored. The rows left unverified change the pace, never
  // the distribution: the accept test is per row.
  float sched_sampled_scale_ = 0.f;  // set_sampled_schedule_scale (engine.mtp_schedule_sampled_scale)
  bool sched_best_option_ = false;   // set_schedule_best_option (engine.mtp_schedule_best_option)
  bool sched_sampled_drawn_ = false;  // set_sampled_schedule_drawn
  bool sampled_slots_scheduled() const {
    return sched_sampled_scale_ > 0.f && (sched_sampled_drawn_ || !proposal_drafts_enabled());
  }
  std::vector<int> depth_options_;  // ascending; the last is depth_ (the full block)
  // engine.mtp_schedule_max_live: with the limit on, option 0 is the NARROW
  // one (the minimum depth verified and drafted), taken by every step with
  // more live requests than the limit.
  bool sched_narrow_ = false;
  int hold_variant0_ = -1;
  int graph_copies_ = 2;  // executables per shape, independent of event parity
  bool sched_rows_ = false;  // engine.mtp_schedule_per_request: a batch verifies each request's own depth
  std::vector<VerifyProgress> verify_progress_;
  SoloVerifyCalibration solo_calibration_;
  std::vector<SoloVerifyRate> solo_rates_;
  VerifyBurstRate verify_burst_;
  uint64_t graph_captures_ = 0;       // capture_variant calls
  uint64_t late_graph_captures_ = 0;  // those after warm_captures returned
  uint64_t reduced_batch_replays_ = 0;  // launches of a family's graph of one reduced depth
  bool warm_done_ = false;
  std::vector<float> sched_certain_;  // the confidence of a request that verifies its whole block
  // The REFILL option, index 1 behind the narrow one when the policy has no
  // option at the minimum depth: that depth verified, the block drafted, for
  // the step that follows a narrow one.
  bool sched_refill_ = false;
  int sched_max_live_ = 0;
  int step_live_ = 0;                // the live requests of the step being issued (decoders and prefill readers)
  uint64_t sched_live_forced_ = 0;   // depth choices the limit sent to the narrow option
  std::vector<int> drafts_avail_;    // per slot: the drafts its last replay wrote (the block, or the narrow width)
  int record_drafts_ = 0;            // the chain width of the capture in progress (0: the block)
  int conf_rows_ = 0;               // confidence entries per slot (the block)
  float* h_conf_ = nullptr;         // pinned, mapped [slots][conf_rows_]: the published logits
  float* h_margins_ = nullptr;      // same shape, optional greedy draft margins
  uint64_t* h_conf_seq_ = nullptr;  // pinned, mapped [slots]: the publication counter
  uint64_t* d_conf_seq_ = nullptr;  // device [slots]
  std::vector<uint64_t> conf_seq_;  // per slot: the publications the host expects
  std::vector<bool> conf_stale_;    // per slot: no publication describes its drafts
  // The reduced-depth scalar variants [slot][option] (the last option is
  // the slot's scalar variant in scalar_execs_).
  std::vector<std::vector<std::array<cudaGraphExec_t, 2>>> sched_execs_;
  std::vector<uint64_t> sched_hist_;  // per option: the scalar replays at that depth
  uint64_t sched_full_forced_ = 0;    // steps held at the full block (fresh/sampled slot)
  uint64_t sched_nonfinite_ = 0;      // confidence reads of a block that was not finite
  std::function<int(int, int, const float*, int)> depth_hook_;  // tests
  // A family without a confidence head takes the draft-probability
  // confidence (device_sample_draft_confidence): its draft picks run the
  // sampler's full path so their outcomes carry the draft's log-probability
  // — the picks read a spec table whose rows report logprobs.
  bool draft_full_path_ = false;
  SampleSpec* d_draft_specs_ = nullptr;  // device [slots]: the draft picks' specs
  uint8_t* d_head_greedy_ = nullptr;     // device [2][slots]: the verify's and the draft's argmax-only flags
  float* d_draft_conf_ = nullptr;        // device [slots][conf_rows_]: the gathered logits
  std::vector<bool> live_;
  std::vector<bool> prefill_only_;  // the prefill pick exhausts this admission's output budget
  std::vector<bool> reserved_;
  PrefixArena<Model> arena_;  // the prefix cache's snapshot slots (M7)
  std::unique_ptr<NvmeTier<Model>> tier_;  // the NVMe cold tier (issue #26); after the arena
};

}  // namespace dgpp
