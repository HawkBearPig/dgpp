// ergo_forward_check: Amazon Ergo's diagnostic forward and decode over a
// real checkpoint, one process per rank (docs/ergo_plan.md §6). Token ids
// only: the tool reads no tokenizer.
//
//   ergo_forward_check --model ORG/NAME | --checkpoint-dir DIR
//                      --ids 1,2,3,... | --ids-file FILE
//                      [--topk K] [--dump-states FILE]
//                      [--decode-steps N]   greedy steps on the eager engine, ms a step
//                      [--tune-prefetch medium/light,light/full]  offline attention/FFN pairs between controls
//                      [--tune-exl3-slots 3/8,8/3,3/3]  EXL3 slot up/down pipeline caps between 8/8 controls
//                      [--tune-exl3-groups 0,96]  wide expert thresholds between --moe-wide-min-rows controls
//                      [--tune-decode light/light/medium/12/4/8]  attention/ffn/layer/boundary_MiB/up/down
//                      [--discovery-rounds N]  rotate the listed policies or "grid", with no implicit baseline
//                      [--graph-steps N]    greedy steps on the graph engine (the serving
//                                           path's replays), ms a step; instead of the forward
//                      [--max-concurrency N]  provision the serving slot count even for a smaller live set
//                      [--requests N[,M...]] with --graph-steps: N requests live at once, each
//                                           on the prompt with its body rotated (different
//                                           texts), stepped as one batch. A list runs each
//                                           count in turn on the one boot.
//                      [--draft-probe P,P,...]   an eager draft block behind the first P ids with the
//                                           anchor ids[P], its proposals printed
//                      [--forward-split N] [--dump-taps PREFIX] [--tap-layers L,L,...]
//                                           the forward over each N-token slice of the ids as
//                                           its own sequence, the residual stream after the tap
//                                           layers written a slice (PREFIX_n.taps): the draft's
//                                           calibration inputs
//                      [--context TOKENS] [--max-tokens ROWS]
//                      [--prefill-chunk-tokens N]  engine.prefill_chunk_tokens: the engine's prefill chunk
//                      [--moe-wide-min-rows N]  a 128-row block for a segment with N rows left (0: none; default 65)
//                      [--moe-exchange-batch-rows N]  the rows the exchange's grouped form multiplies at a time
//                      [--no-decode-attention-runs]  engine.decode_attention_runs false: every decode row walks its keys alone
//                      [--no-draft-attention-runs]  the draft's rows alone on their own walk (a measurement's switch)
//                      [--world W --rank R --peer HOST --port N] [--streaming]
//                      [--image-dir DIR|off]  the resident image cache (default: the site's
//                                           DGPP_RESIDENT_CACHE_DIR, else off)
//                      [--draft-dir DIR]    Amazon's DSpark draft: a pass proposes a block of
//                                           tokens and the target verifies them
//                      [--draft-weights bf16|fp8]  engine.dflash_weights: the draft's matrices
//                      [--kv-dtype bf16|fp8]  engine.kv_dtype: the full layers' key/value rows
//                      [--bf16-weights checkpoint|bf12|bf12+bf16]  engine.bf16_weights
//                      [--verify-replay K,K,...]  cycle recorded verify depths on warm greedy
//                                           passes, checking the actual graph after each step
//                      [--decode-rows N]    engine.decode_rows: a pass's row ceiling (requests with
//                                           the draft share a pass when each has its eight rows)
//                      [--mtp-schedule]     with --draft-dir and --graph-steps: the verify depth
//                                           follows the draft's confidence (engine.mtp_schedule)
//                      [--schedule-row-ms X] [--schedule-base-ms X] [--schedule-lambda X]
//                      [--schedule-min-depth N] [--schedule-fixed]  its constants
//                      [--schedule-best-option]  engine.mtp_schedule_best_option: between the recorded
//                                           depths, the one of the largest expected gain
//                      [--schedule-per-request]  engine.mtp_schedule_per_request: a batch verifies
//                                           each request's own depth
//                      [--sampling-picker] [--temperature X]  with --graph-steps: the engine on the
//                                           sampling picker, as dgpp-serve builds it, the
//                                           requests greedy or sampling at X with top-k 16
//                      [--schedule-options N]  engine.mtp_schedule_options: at most N scheduled depths
//                      [--lookup-draft N]   engine.lookup_draft with engine.lookup_nstrong N: a request
//                                           decoding alone verifies the continuation of a match of N
//                                           tokens from beyond the draft's reach
//                      [--warm-captures]    record every graph variant before the first request, as
//                                           dgpp-serve does, and print the device memory they hold
//                      [--mtp-draft sampled|greedy] [--schedule-sampled-scale X]  engine.mtp_draft and
//                                           engine.mtp_schedule_sampled_scale for sampled requests
//                      [--mtp-draft-temperature X] [--top-p X] [--top-k N]  engine.mtp_draft_temperature
//                                           and the sampling requests' nucleus and top-k (16, 0: off)
//                      [--schedule-drawn] [--seed N]  drawn drafts follow the schedule; request r draws
//                                           with seed N + r (1234)
//                                           (engine.mtp_schedule_*; --schedule-fixed: adapt off)
//                      [--bulk-slots N] [--bulk-inflight N] [--bulk-pace-gbps X] [--bulk-slot-tokens N]
//                                           the bus's bulk geometry for the prefill folds: slots a
//                                           lane, stripes in flight a lane, the pace of a queue pair
//                                           (0: unpaced), a slot of N tokens' route rows
//                      [--no-prefetch] [--prefetch-window-mib N] [--prefetch-rate off|light|medium|full]
//                                           the L2 prefetch windows off, their budget, their rate
//                      [--no-layer-windows] the windows inside the attention layer off
//                      [--layer-rate off|light|medium|full]  their rate
//                      [--collective-transport write|flag|send]  the bus's latency transport
//                      [--ergo-token-owned-decode] opt in to token-owned concurrent graphs
//                                           (default write, as dgpp-serve)
//                      [--lanes N]          the bus on the first N of the site's lane devices
//                      [--bulk-slot-tokens N]  the bus's bulk slot sized to N tokens' route rows
//                      [--more-ids FILE[,FILE...]]  with --requests: request 1, 2, ... read these
//                                           prompts (without one a request reads the first
//                                           prompt with its body rotated, which is not text)
//                      [--draft-trace | --draft-trace-full]  with --mtp-schedule: a line a request a
//                                           pass (the proposals' confidence logits, the depth
//                                           chosen, the tokens committed); -full verifies the
//                                           whole block every pass, -sweep holds each depth
//                                           from 0 to the block for ten passes
//                      [--fold-bench KIB[,KIB...]] [--fold-iters N] [--fold-eager]
//                                           no model: the world forms and every rank runs the
//                                           same loop of stream-ordered folds at each payload
//                                           size (KiB a rank), timed per fold
//                      [--build-image]      load this rank's resident layers, write its
//                                           resident image and exit (no bus, no forward)
//
// The forward prints, per layer, the residual's rms and the digest of its
// fp32 bits after each branch (bitwise identical across ranks by
// contract), then every position's top-k of this rank's vocabulary slice.
// --dump-states writes the embedded rows, both states of every layer
// (fp32 [T, hidden] each) and every MoE layer's routes, for the comparison
// with the release's own forward (tools/ergo_reference_dump.py).
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/bf16_residency.hpp"
#include "common/cuda_check.hpp"
#include "common/log.hpp"
#include "engine/memory_plan.hpp"
#include "engine/eager_engine.hpp"
#include "engine/graph_engine.hpp"
#include "engine/tp_bus.hpp"
#include "kernels/l2_prefetch.hpp"
#include "loaders/architecture.hpp"
#include "loaders/hf_cache.hpp"
#include "models/ergo/config.hpp"
#include "kernels/exl3_gemv.hpp"
#include "kernel_sweep.hpp"
#include "models/ergo/forward.hpp"
#include "net/collective_bus.hpp"

namespace {

using dgpp::tuning::Policy;
using dgpp::tuning::Sweep;
using dgpp::tuning::policy_number;

uint64_t digest(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  for (float x : v) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    h ^= b;
    h *= 1099511628211ull;
  }
  return h;
}

double rms(const std::vector<float>& v) {
  double s = 0;
  for (float x : v) s += static_cast<double>(x) * x;
  return std::sqrt(s / static_cast<double>(std::max<size_t>(v.size(), 1)));
}

void write_floats(std::ofstream& f, const std::vector<float>& v) {
  f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_id, ckpt, ids_text, dump_states, peer, image_dir;
  // The draft's calibration inputs: the residual stream after the tap layers
  // of each --forward-split slice of the ids, a file a slice (PREFIX_n.taps).
  std::string dump_taps;
  int forward_split = 0;
  // --draft-probe P,P,...: for each P, the first P ids prefilled and one
  // eager draft block behind the anchor ids[P] (what a reference forward of
  // the draft gives for the same context and anchor).
  std::vector<int> draft_probe;
  std::vector<int> tap_layers{1, 16, 31, 46, 61};
  int decode_steps = 0, graph_steps = 0, topk = 5, world = 1, rank = 0, port = 29950, max_tokens = 0, requests = 1;
  int max_concurrency = 0;
  std::vector<int> request_counts{1};
  int64_t context = 0;
  std::string draft_dir;
  std::string draft_weights = "bf16";  // engine.dflash_weights: bf16 or fp8
  int decode_rows = 0;  // engine.decode_rows (0: the engine's eight)
  std::string kv_dtype = "bf16";  // engine.kv_dtype: bf16 or fp8
  // The scheduled verify depth (engine.mtp_schedule and its constants).
  bool schedule = false, schedule_adapt = true;
  float schedule_row_ms = 5.0f, schedule_base_ms = 90.0f, schedule_lambda = 0.0f;
  int schedule_min_depth = 0;
  bool resident = true, build_image = false, prefetch = true, layer_windows = true;
  int prefetch_window_mib = -1;
  std::string prefetch_rate, ffn_rate, layer_rate, collective_transport = "write";
  Sweep sweep = Sweep::None;
  int discovery_rounds = 0;
  std::string policies;
  Policy control;
  std::vector<int> fold_bench_kib;
  int bulk_slot_tokens = 0;  // 0: the bus's own bulk slot
  int bulk_slots = 0;        // 0: the bus's own count of bulk slots a lane
  double bulk_pace_gbps = -1.0;  // < 0: the bus derives the pace
  int bulk_inflight = 0;     // 0: the bus's own window of stripes in flight a lane
  int fold_iters = 2000, lanes = 0;
  bool fold_eager = false;  // the fold bench on the host-driven reducer (a short prefill's folds)
  bool schedule_per_request = false;  // engine.mtp_schedule_per_request
  bool schedule_best_option = false;  // engine.mtp_schedule_best_option
  bool sampling_picker = false;       // the graph engine on the sampling picker, as dgpp-serve builds it
  bool warm_captures = false;         // record every graph variant before the first request, as dgpp-serve does
  bool ergo_token_owned_decode = false;
  bool ergo_activation_gather = false;
  int schedule_options = 0;           // engine.mtp_schedule_options (0: every depth the bus's variants hold)
  int lookup_nstrong = 0;             // --lookup-draft N: engine.lookup_draft with engine.lookup_nstrong N (0: off)
  float temperature = 0.0f;           // --temperature: the graph requests sample (top-k 16) where above 0
  std::string mtp_draft = "sampled";  // engine.mtp_draft for sampled requests: sampled (this drafter's auto) | greedy
  float schedule_sampled_scale = 0.93f;  // engine.mtp_schedule_sampled_scale
  float mtp_draft_temperature = 1.0f;    // engine.mtp_draft_temperature: the drawn drafts' share of the temperature
  float top_p = 1.0f;                    // --top-p: the graph requests' nucleus (1: off)
  int top_k = 16;                        // --top-k: the graph requests' top-k (0: off)
  bool schedule_drawn = false;           // --schedule-drawn: drawn drafts follow the schedule
  uint64_t sample_seed = 1234;           // --seed: request r draws with seed + r
  int draft_trace = 0;      // 1: a line a request a pass (confidence, depth, committed); 2: and the whole block verified
  std::vector<int> replay_depths;
  std::vector<std::vector<int64_t>> more_ids;  // --more-ids: request r > 0 reads more_ids[r - 1] where one is given
  auto next = [&](int& i) -> std::string {
    if (i + 1 >= argc) throw std::runtime_error("missing value after " + std::string(argv[i]));
    return argv[++i];
  };
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--model") model_id = next(i);
      else if (a == "--checkpoint-dir") ckpt = next(i);
      else if (a == "--ids") ids_text = next(i);
      else if (a == "--ids-file") {
        std::ifstream f(next(i));
        if (!f) throw std::runtime_error("cannot read the ids file");
        std::stringstream ss;
        ss << f.rdbuf();
        ids_text = ss.str();
      }
      else if (a == "--decode-steps") decode_steps = std::stoi(next(i));
      else if (a == "--graph-steps") graph_steps = std::stoi(next(i));
      else if (a == "--verify-replay") {
        const std::string list = next(i);
        if (!replay_depths.empty() || list.empty() || list.back() == ',')
          throw std::invalid_argument("--verify-replay needs one nonempty list of depths");
        std::stringstream values(list);
        std::string item;
        while (std::getline(values, item, ',')) {
          int k = 0;
          const auto end = item.data() + item.size();
          const auto parsed = std::from_chars(item.data(), end, k);
          if (parsed.ec != std::errc{} || parsed.ptr != end || k < 0)
            throw std::invalid_argument("invalid --verify-replay depth");
          replay_depths.push_back(k);
        }
      }
      else if (a == "--requests") {
        request_counts.clear();
        std::stringstream ss(next(i));
        std::string item;
        while (std::getline(ss, item, ',')) request_counts.push_back(std::stoi(item));
        if (request_counts.empty()) throw std::runtime_error("--requests needs a count");
        requests = *std::max_element(request_counts.begin(), request_counts.end());
        if (*std::min_element(request_counts.begin(), request_counts.end()) < 1)
          throw std::runtime_error("--requests is 1 to 64");
      }
      else if (a == "--topk") topk = std::stoi(next(i));
      else if (a == "--dump-states") dump_states = next(i);
      else if (a == "--dump-taps") dump_taps = next(i);
      else if (a == "--draft-probe") {
        std::stringstream ss(next(i));
        std::string item;
        while (std::getline(ss, item, ',')) draft_probe.push_back(std::stoi(item));
      }
      else if (a == "--forward-split") forward_split = std::stoi(next(i));
      else if (a == "--tap-layers") {
        tap_layers.clear();
        std::stringstream ss(next(i));
        std::string item;
        while (std::getline(ss, item, ',')) tap_layers.push_back(std::stoi(item));
      }
      else if (a == "--context") context = std::stoll(next(i));
      else if (a == "--max-tokens") max_tokens = std::stoi(next(i));
      else if (a == "--prefill-chunk-tokens") dgpp::ErgoModel::set_prefill_chunk_tokens(std::stoi(next(i)));
      else if (a == "--moe-wide-min-rows") {
        control.exl3.wide_min_rows = policy_number(next(i));
        dgpp::ErgoMoeLayer::set_wide_min_rows(control.exl3.wide_min_rows);
      }
      else if (a == "--moe-exchange-batch-rows") dgpp::ErgoMoeLayer::set_exchange_batch_rows(std::stoi(next(i)));
      else if (a == "--expert-parallel") dgpp::ErgoModel::set_expert_parallel(true);
      else if (a == "--no-decode-attention-runs") {
        dgpp::ErgoAttentionLayer::set_decode_runs(false);
        dgpp::DFlash2Drafter::set_causal_runs(false);
      } else if (a == "--no-draft-attention-runs") {
        dgpp::DFlash2Drafter::set_causal_runs(false);
      }
      else if (a == "--world") world = std::stoi(next(i));
      else if (a == "--rank") rank = std::stoi(next(i));
      else if (a == "--peer") peer = next(i);
      else if (a == "--port") port = std::stoi(next(i));
      else if (a == "--streaming") resident = false;
      else if (a == "--build-image") build_image = true;
      else if (a == "--no-prefetch") prefetch = false;
      else if (a == "--no-layer-windows") layer_windows = false;
      else if (a == "--prefetch-window-mib") prefetch_window_mib = std::stoi(next(i));
      else if (a == "--prefetch-rate") prefetch_rate = next(i);
      else if (a == "--ffn-prefetch-rate") ffn_rate = next(i);
      else if (a == "--discovery-rounds") {
        if (discovery_rounds) throw std::invalid_argument("duplicate --discovery-rounds");
        discovery_rounds = policy_number(next(i));
        if (!discovery_rounds) throw std::invalid_argument("--discovery-rounds needs a count in 3..16");
      }
      else if (a == "--tune-prefetch" || a == "--tune-exl3-slots" || a == "--tune-exl3-groups" || a == "--tune-decode") {
        if (sweep != Sweep::None) throw std::invalid_argument("choose only one tuning sweep");
        if (a == "--tune-prefetch") sweep = Sweep::Prefetch;
        else if (a == "--tune-exl3-slots") sweep = Sweep::Exl3Slots;
        else if (a == "--tune-exl3-groups") sweep = Sweep::Exl3Groups;
        else sweep = Sweep::Decode;
        policies = next(i);
      }
      else if (a == "--layer-rate") layer_rate = next(i);
      else if (a == "--collective-transport") collective_transport = next(i);
      else if (a == "--bulk-slot-tokens") bulk_slot_tokens = std::stoi(next(i));
      else if (a == "--bulk-slots") bulk_slots = std::stoi(next(i));
      else if (a == "--bulk-pace-gbps") bulk_pace_gbps = std::stod(next(i));
      else if (a == "--bulk-inflight") bulk_inflight = std::stoi(next(i));
      else if (a == "--fold-bench") {
        std::stringstream ss(next(i));
        std::string item;
        while (std::getline(ss, item, ',')) fold_bench_kib.push_back(std::stoi(item));
      }
      else if (a == "--fold-iters") fold_iters = std::stoi(next(i));
      else if (a == "--fold-eager") fold_eager = true;
      else if (a == "--more-ids") {
        // A prompt of its own for request 1, 2, ...: FILE[,FILE...]
        std::stringstream files(next(i));
        std::string file;
        while (std::getline(files, file, ',')) {
          std::ifstream in(file);
          if (!in) throw std::runtime_error("--more-ids: cannot read " + file);
          std::vector<int64_t> v;
          std::string item;
          while (std::getline(in, item, ','))
            if (!item.empty() && item != "\n") v.push_back(std::stoll(item));
          if (v.empty()) throw std::runtime_error("--more-ids: no ids in " + file);
          more_ids.push_back(std::move(v));
        }
      }
      else if (a == "--schedule-per-request") schedule_per_request = true;
      else if (a == "--schedule-best-option") schedule_best_option = true;
      else if (a == "--sampling-picker") sampling_picker = true;
      else if (a == "--warm-captures") warm_captures = true;
      else if (a == "--ergo-token-owned-decode") ergo_token_owned_decode = true;
      else if (a == "--ergo-activation-gather") {
        // engine.ergo_activation_gather: the experts' down projections by output rows (a resident image of its own).
        ergo_activation_gather = true;
        dgpp::ErgoPlacement::set_down_by_rows(true);
      }
      else if (a == "--schedule-options") schedule_options = std::stoi(next(i));
      else if (a == "--lookup-draft") lookup_nstrong = std::stoi(next(i));
      else if (a == "--mtp-draft") mtp_draft = next(i);
      else if (a == "--schedule-sampled-scale") schedule_sampled_scale = std::stof(next(i));
      else if (a == "--mtp-draft-temperature") mtp_draft_temperature = std::stof(next(i));
      else if (a == "--top-p") top_p = std::stof(next(i));
      else if (a == "--top-k") top_k = std::stoi(next(i));
      else if (a == "--schedule-drawn") schedule_drawn = true;
      else if (a == "--seed") sample_seed = std::stoull(next(i));
      else if (a == "--temperature") {
        temperature = std::stof(next(i));
        sampling_picker = true;
      }
      else if (a == "--draft-trace") draft_trace = 1;
      else if (a == "--draft-trace-full") draft_trace = 2;
      else if (a == "--draft-trace-sweep") draft_trace = 3;
      else if (a == "--lanes") lanes = std::stoi(next(i));
      else if (a == "--image-dir") image_dir = next(i);
      else if (a == "--draft-dir") draft_dir = next(i);
      else if (a == "--draft-weights") draft_weights = next(i);
      else if (a == "--decode-rows") decode_rows = std::stoi(next(i));
      else if (a == "--max-concurrency") max_concurrency = std::stoi(next(i));
      else if (a == "--kv-dtype") kv_dtype = next(i);
      else if (a == "--bf16-weights") {
        dgpp::Bf16Residency mode;
        if (!dgpp::parse_bf16_residency(next(i), &mode))
          throw std::invalid_argument("--bf16-weights is checkpoint, bf12 or bf12+bf16");
        dgpp::set_bf16_residency(mode);
      }
      else if (a == "--mtp-schedule") schedule = true;
      else if (a == "--schedule-row-ms") schedule_row_ms = std::stof(next(i));
      else if (a == "--schedule-base-ms") schedule_base_ms = std::stof(next(i));
      else if (a == "--schedule-lambda") schedule_lambda = std::stof(next(i));
      else if (a == "--schedule-min-depth") schedule_min_depth = std::stoi(next(i));
      else if (a == "--schedule-fixed") schedule_adapt = false;
      else throw std::runtime_error("unknown argument " + a);
    }
    if (!replay_depths.empty() &&
        (!schedule || draft_dir.empty() || !warm_captures || graph_steps <= 0 || draft_trace ||
         sampling_picker || lookup_nstrong || schedule_per_request || sweep != Sweep::None ||
         !draft_probe.empty() || decode_steps || !fold_bench_kib.empty() || build_image || !resident))
      throw std::invalid_argument("--verify-replay requires --graph-steps, --warm-captures, --draft-dir and "
                                  "--mtp-schedule on a greedy run with a common depth and no lookup or sweep");
    if (max_concurrency) {
      if (max_concurrency < requests || max_concurrency > 64 || graph_steps <= 0)
        throw std::invalid_argument("--max-concurrency must cover all live requests on a graph run");
      requests = max_concurrency;
    }
    if (!prefetch_rate.empty()) control.attention = dgpp::l2_prefetch_rate(prefetch_rate);
    control.ffn = ffn_rate.empty() ? control.attention : dgpp::l2_prefetch_rate(ffn_rate);
    if (!layer_rate.empty()) control.layer = dgpp::l2_prefetch_rate(layer_rate);
    if (prefetch_window_mib >= 0) control.boundary_mib = prefetch_window_mib;
    if (sweep == Sweep::Decode && (!prefetch || !layer_windows))
      throw std::invalid_argument("--tune-decode requires boundary and in-layer windows");
    const auto candidates = dgpp::tuning::sweep_policies(sweep, policies, control, discovery_rounds);
    if (dgpp::ErgoModel::expert_parallel() && (world < 2 || ergo_activation_gather))
      throw std::invalid_argument("--expert-parallel requires a multi-rank world without --ergo-activation-gather");
    const char* tag = dgpp::tuning::sweep_tag(sweep);
    if (!candidates.empty()) {
      if ((world != 2 && world != 4) || graph_steps <= 0 || (sweep == Sweep::Prefetch && !prefetch) ||
          !resident || build_image || !fold_bench_kib.empty() ||
          !draft_probe.empty() || decode_steps || draft_trace)
        throw std::runtime_error("tuning requires a resident two- or four-rank --graph-steps run and the selected feature");
      if (sweep == Sweep::Exl3Groups && !ergo_activation_gather)
        throw std::invalid_argument("--tune-exl3-groups requires --ergo-activation-gather");
      // Match dgpp-serve's row capacity before sizing the bus and the model.
      // A block draft can fit one slot in the default eight rows. Using that
      // default for C4 silently serializes the entire measurement.
      const int per_slot = draft_dir.empty() ? 1 : dgpp::kSpecRows;
      const int needed = std::max(dgpp::kDecodeRows, requests * per_slot);
      if (!decode_rows) decode_rows = std::min(needed, dgpp::ErgoModel::decode_rows_cap());
      if (decode_rows < *std::max_element(request_counts.begin(), request_counts.end()) * per_slot)
        throw std::invalid_argument("insufficient --decode-rows for a batched tuning run");
      warm_captures = true;  // keep graph recording out of timed steps
    }
    if (ckpt.empty()) {
      if (model_id.empty()) throw std::runtime_error("--model or --checkpoint-dir is required");
      std::string err;
      ckpt = dgpp::hf::model_dir(model_id, &err);
      if (ckpt.empty()) throw std::runtime_error("cannot resolve " + model_id + ": " + err);
    }
    if (ids_text.empty() && !build_image && fold_bench_kib.empty())
      throw std::runtime_error("--ids or --ids-file is required");
    std::vector<int64_t> ids;
    {
      std::stringstream ss(ids_text);
      std::string item;
      while (std::getline(ss, item, ','))
        if (item.find_first_not_of(" \n\r\t") != std::string::npos) ids.push_back(std::stoll(item));
    }
    const std::string cfg_path = (std::filesystem::path(ckpt) / "config.json").string();
    if (dgpp::detect_architecture_file(cfg_path) != dgpp::ModelArchitecture::Ergo)
      throw std::runtime_error("not an Ergo checkpoint: " + ckpt);
    const dgpp::ErgoConfig cfg = dgpp::ErgoConfig::from_json_file(cfg_path);
    if (image_dir.empty()) {
      const char* site = std::getenv("DGPP_RESIDENT_CACHE_DIR");
      image_dir = site && *site ? site : "off";
    }
    dgpp::ErgoLayerStream::set_resident_image_dir(image_dir == "off" ? "" : image_dir);
    if (build_image) {
      if (image_dir == "off") throw std::runtime_error("--build-image needs an image directory");
      const auto b0 = std::chrono::steady_clock::now();
      dgpp::ErgoLayerStream loader(cfg, ckpt, rank, world, dgpp::ErgoResidency::Resident,
                                   world > 1 ? dgpp::ErgoHeadSharding::VocabSharded : dgpp::ErgoHeadSharding::Full);
      (void)loader.load_globals();
      for (int l = 0; l < cfg.num_hidden_layers; ++l) (void)loader.load_layer(l);
      loader.release_sources();
      std::printf("resident image: rank %d of %d, %d layers restored from an image, %d captured, %.1f s\n", rank, world,
                  loader.image_layers_restored(), loader.image_layers_captured(),
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count());
      return 0;
    }
    // --forward-split N: the forward runs each N-token slice of the ids as
    // its own sequence from position 0, so the model is sized for a slice.
    const int T = forward_split > 0 ? std::min<int>(forward_split, static_cast<int>(ids.size()))
                                    : static_cast<int>(ids.size());
    const int H = cfg.hidden_size;
    const int steps = std::max(decode_steps, graph_steps);
    // A walk's rows: the whole prompt for the diagnostic forward, the
    // engine's prefill chunk when an engine runs the prompt.
    if (max_tokens <= 0)
      max_tokens = graph_steps > 0 ? std::min(std::max(T, 8), dgpp::ErgoModel::prefill_chunk_tokens()) : std::max(T, 8);
    if (requests < 1 || requests > 64) throw std::runtime_error("--requests is 1 to 64");
    if (sweep == Sweep::Exl3Groups &&
        std::min({T, max_tokens, dgpp::ErgoModel::prefill_chunk_tokens()}) <= dgpp::ErgoMoeLayer::kGroupTokens)
      throw std::invalid_argument("--tune-exl3-groups needs a prompt and chunk of more than 64 tokens");
    // A pass with the draft commits up to kSpecRows tokens.
    const int64_t pass_tokens = draft_dir.empty() ? 1 : dgpp::kSpecRows;
    if (context <= 0) context = (static_cast<int64_t>(T) + (steps + 1) * pass_tokens + 64 + 63) / 64 * 64 * requests;
    const dgpp::ErgoResidency residency = resident ? dgpp::ErgoResidency::Resident : dgpp::ErgoResidency::Streaming;
    DGPP_LOG_INFO("ergo_forward_check: {} — {} tokens, {} layers ({} sliding / {} full), {} world {} rank {}", ckpt, T,
                  cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
                  resident ? "resident" : "streaming", world, rank);
    std::unique_ptr<dgpp::net::CollectiveBus> bus;
    std::unique_ptr<dgpp::BusBoundaryReducer> reducer;
    if (world > 1) {
      if (peer.empty() && rank != 0) throw std::runtime_error("--peer is required on ranks > 0");
      // The widest decode fold: every route's row of a MoE layer in TP mode,
      // or the sharded embedding's 3-bf16-term fold in EP mode.
      const size_t fold_mult = dgpp::ErgoModel::expert_parallel()
                                   ? size_t{3}
                                   : static_cast<size_t>(cfg.num_experts_per_tok + 1);
      size_t lat_slot_bytes = static_cast<size_t>(std::max(dgpp::kDecodeRows, decode_rows)) *
                              fold_mult * static_cast<size_t>(H) * 2 + 4096;
      for (const int kib : fold_bench_kib) lat_slot_bytes = std::max(lat_slot_bytes, (static_cast<size_t>(kib) << 10) + 4096);
      // The serve app's bus: the write transport for the latency collectives
      // unless the caller asks for the send form.
      dgpp::net::BusOptions bus_options =
          dgpp::fabric_bus_options(rank, world, static_cast<uint16_t>(port), peer, 1800000, lat_slot_bytes);
      // A bulk slot that holds this many tokens' route rows, so a prefill
      // fold's reduce-scatter moves that many tokens a stripe.
      if (bulk_slot_tokens > 0)
        bus_options.bulk_slot_bytes = static_cast<size_t>(bulk_slot_tokens) * (cfg.num_experts_per_tok + 1) *
                                      static_cast<size_t>(cfg.hidden_size) * 2;
      if (bulk_slots > 0) bus_options.bulk_slots = bulk_slots;
      if (bulk_pace_gbps >= 0) bus_options.bulk_pace_gbps = bulk_pace_gbps;
      if (bulk_inflight > 0) bus_options.bulk_inflight_per_lane = bulk_inflight;
      if (collective_transport != "write" && collective_transport != "send" && collective_transport != "flag")
        throw std::runtime_error("--collective-transport is write, flag or send");
      bus_options.latency_transport = collective_transport == "write"  ? dgpp::net::BusLatencyTransport::kWrite
                                      : collective_transport == "flag" ? dgpp::net::BusLatencyTransport::kFlag
                                                                       : dgpp::net::BusLatencyTransport::kSend;
      if (lanes > 0 && static_cast<size_t>(lanes) < bus_options.lane_devices.size())
        bus_options.lane_devices.resize(static_cast<size_t>(lanes));
      bus_options.pair_bulk_segments = collective_transport == "flag";
      const bool partitioned = world == 4 && bus_options.lane_devices.size() == 2 && bus_options.pair_bulk_segments;
      bus_options.token_owned_graphs = partitioned && !dgpp::ErgoModel::expert_parallel() &&
                                       (ergo_activation_gather || ergo_token_owned_decode);
      // Match the server. Even when a gather uses a zero-padded fold, the
      // exchange still records three collectives in place of one per layer.
      if (graph_steps > 0 && ergo_activation_gather)
        bus_options.graph_nodes_per_variant += 2 * cfg.num_moe_layers();
      else if (graph_steps > 0 && requests > 1 && bus_options.token_owned_graphs)
        bus_options.graph_nodes_per_variant += cfg.num_moe_layers();
      bus = std::make_unique<dgpp::net::CollectiveBus>(bus_options);
      reducer = std::make_unique<dgpp::BusBoundaryReducer>(*bus, 3600000);
    }
    // The model constructor needs the reducer's geometry and binds its
    // stream, but issues no collectives. Rendezvous after loading so a
    // faster disk cannot run the first GPU receive into its inactivity
    // deadline while another rank is still writing the resident image.
    const auto start_bus = [&] {
      if (!bus) return;
      std::string err;
      if (!bus->start(&err)) throw std::runtime_error("rank " + std::to_string(rank) + " bus start: " + err);
    };
    {
      dgpp::L2PrefetchSettings s = dgpp::l2_prefetch_settings();
      s.enabled = prefetch;
      if (prefetch_window_mib >= 0) s.boundary_window_bytes = static_cast<size_t>(prefetch_window_mib) << 20;
      if (!prefetch_rate.empty()) s.boundary_rate = control.attention;
      if (!layer_rate.empty()) s.layer_rate = control.layer;
      if (!ffn_rate.empty()) s.ffn_rate = control.ffn;
      dgpp::l2_prefetch_configure(s);
    }
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    if (!fold_bench_kib.empty()) {
      // The fold alone: stream-ordered collectives back to back on one
      // stream, the form a decode step records, with nothing else running.
      if (world < 2) throw std::runtime_error("--fold-bench needs a world of two or more");
      start_bus();
      cudaStream_t stream = nullptr;
      DGPP_CUDA_OK(cudaStreamCreate(&stream));
      dgpp::BusStreamReducer stream_folds(*bus, 600000);
      stream_folds.bind_stream(stream);
      dgpp::BusBoundaryReducer eager_folds(*bus, 600000);
      dgpp::BoundaryReducer& folds = fold_eager ? static_cast<dgpp::BoundaryReducer&>(eager_folds) : stream_folds;
      size_t max_elems = 0;
      for (const int kib : fold_bench_kib) max_elems = std::max(max_elems, (static_cast<size_t>(kib) << 10) / 2);
      uint16_t* buf = nullptr;
      DGPP_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&buf), max_elems * 2));
      DGPP_CUDA_OK(cudaMemset(buf, 0, max_elems * 2));
      for (const int kib : fold_bench_kib) {
        const int elems = static_cast<int>((static_cast<size_t>(kib) << 10) / 2);
        const auto run = [&](int n) {
          const auto a = std::chrono::steady_clock::now();
          for (int it = 0; it < n; ++it) folds.reduce(buf, 1, elems);
          folds.settle();
          DGPP_CUDA_OK(cudaStreamSynchronize(stream));
          return ms(a, std::chrono::steady_clock::now()) * 1000.0 / n;
        };
        (void)run(200);
        double best = 1e30, sum = 0;
        const int rounds = 5;
        for (int r = 0; r < rounds; ++r) {
          const double us = run(fold_iters / rounds);
          best = std::min(best, us);
          sum += us;
        }
        std::printf("fold bench: %4d KiB a rank, world %d, %s: %.1f us a fold (best round %.1f)\n", kib, world,
                    fold_eager ? "host-driven reducer" : (collective_transport + " transport").c_str(), sum / rounds, best);
        std::fflush(stdout);
      }
      cudaFree(buf);
      cudaStreamDestroy(stream);
      return 0;
    }
    const std::optional<dgpp::LatentFormat> kv_parsed = dgpp::latent_format_from_string(kv_dtype);
    if (!kv_parsed) throw std::runtime_error("--kv-dtype is bf16 or fp8");
    const dgpp::LatentFormat kv_format = *kv_parsed;
    const auto t0 = std::chrono::steady_clock::now();
    dgpp::ErgoModel model(cfg, ckpt, max_tokens, context, residency, reducer.get(), rank, world,
                          /*max_requests=*/requests, /*mtp=*/false, decode_rows,
                          /*serving_logits=*/graph_steps > 0, draft_dir, kv_format, draft_weights == "fp8");
    model.set_layer_windows(layer_windows);
    start_bus();
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("boot %.1f s\n", ms(t0, t1) / 1000.0);
    std::fflush(stdout);

    uint16_t* scratch = nullptr;
    if (steps > 0 || !draft_probe.empty())
      DGPP_CUDA_OK(cudaHostAlloc(reinterpret_cast<void**>(&scratch),
                                 sizeof(uint16_t) * dgpp::kPickScratchElems(std::max(world, 1)), cudaHostAllocDefault));
    // The sampling picker's host scratch (the prefix exchange and the
    // fallback's logits gather).
    void* sample_prefix = nullptr;
    void* sample_gather = nullptr;
    if (sampling_picker && graph_steps > 0) {
      DGPP_CUDA_OK(cudaHostAlloc(&sample_prefix, 2 * dgpp::fabric_sampling_prefix_scratch_elems(std::max(world, 1)),
                                 cudaHostAllocDefault));
      DGPP_CUDA_OK(cudaHostAlloc(&sample_gather, 2 * dgpp::sampling_gather_scratch_elems(cfg.vocab_size),
                                 cudaHostAllocDefault));
    }
    const auto report_steps = [&](const char* name, const std::vector<double>& step_ms, const std::vector<int64_t>& gen,
                                  double prefill_ms) {
      std::vector<double> sorted(step_ms);
      std::sort(sorted.begin(), sorted.end());
      double sum = 0;
      for (double v : step_ms) sum += v;
      const double mean = sum / static_cast<double>(step_ms.size());
      std::printf("%s decode: prefill of %d tokens %.1f ms; %zu steps, ms a step mean %.2f median %.2f min %.2f max %.2f "
                  "(%.1f tok/s)\n",
                  name, T, prefill_ms, step_ms.size(), mean, sorted[sorted.size() / 2], sorted.front(), sorted.back(),
                  1000.0 / mean);
      if (step_ms.size() >= 16) {
        double steady = 0;
        for (size_t s = 8; s < step_ms.size(); ++s) steady += step_ms[s];
        steady /= static_cast<double>(step_ms.size() - 8);
        std::printf("%s decode steady (after eight steps): %.2f ms a step, %.1f tok/s\n", name, steady, 1000.0 / steady);
      }
      if (model.dflash2_enabled() && gen.size() > 1)
        std::printf("%s decode with the draft: %zu tokens in %zu passes (%.2f a pass), %.1f tok/s\n", name,
                    gen.size() - 1, step_ms.size(), static_cast<double>(gen.size() - 1) / step_ms.size(),
                    1000.0 * static_cast<double>(gen.size() - 1) / sum);
      std::printf("%s tokens:", name);
      for (const int64_t g : gen) std::printf(" %lld", static_cast<long long>(g));
      std::printf("\n");
      std::fflush(stdout);
    };

    // Rebuild the adapter and its graph execs for each policy, retaining
    // the model, KV allocation and fabric. All ranks execute the same
    // finite schedule. A local timer must never decide what to run next.
    using Outputs = std::vector<std::vector<int64_t>>;
    std::vector<Outputs> reference;
    const auto run_graph = [&](size_t trial) {
      if (world < 2) throw std::runtime_error("--graph-steps needs a world of two or more (the graph engine's bus)");
      dgpp::GraphEngineAdapter<dgpp::ErgoModel> eng(&model, bus.get(), rank, world, scratch, cfg.vocab_size, 600000,
                                                   /*batch_min_live=*/2, static_cast<uint16_t*>(sample_prefix),
                                                   static_cast<uint16_t*>(sample_gather));
      if (mtp_draft != "sampled" && mtp_draft != "greedy") throw std::runtime_error("--mtp-draft is sampled or greedy");
      if (sampling_picker && model.dflash2_enabled()) eng.set_proposal_drafts(mtp_draft == "sampled");
      if (sampling_picker) eng.set_proposal_temperature_scale(mtp_draft_temperature);
      if (schedule) {
        if (!model.dflash2_enabled()) throw std::runtime_error("--mtp-schedule needs --draft-dir");
        if (sampling_picker) eng.set_sampled_schedule_scale(schedule_sampled_scale);
        if (sampling_picker && schedule_drawn) eng.set_sampled_schedule_drawn(true);
        // No lambda given: the rate of a pass that verifies one row, as the serve app derives it.
        const float lambda = schedule_lambda > 0 ? schedule_lambda
                                                 : dgpp::verify_reservation_lambda(schedule_base_ms, schedule_row_ms);
        eng.configure_verify_schedule(true, schedule_row_ms, lambda, schedule_min_depth, schedule_base_ms,
                                      schedule_adapt, schedule_options);
        if (schedule_per_request) eng.configure_schedule_per_request(true);
        eng.set_schedule_best_option(schedule_best_option);
        if (lookup_nstrong > 0) eng.set_lookup_drafts(true, lookup_nstrong, lookup_nstrong, 0);
      }
      // The draft trace: what the schedule saw and chose for each request of
      // the pass being issued, printed beside what the pass committed.
      struct DraftTraceRow {
        int req, k;
        std::vector<float> conf;
      };
      std::vector<DraftTraceRow> trace_rows;
      int trace_pass = 0;  // the pass being issued
      if (draft_trace != 0 && schedule)
        eng.set_verify_depth_hook([&trace_rows, &trace_pass, draft_trace](int req, int k, const float* conf, int depth) {
          // The sweep holds each depth for ten passes, 0 to the block.
          const int forced = draft_trace == 2 ? depth : draft_trace == 3 ? (trace_pass / 10) % (depth + 1) : k;
          trace_rows.push_back({req, forced, std::vector<float>(conf, conf + depth)});
          return forced;
        });
      if (warm_captures) {
        // What the recorded graphs hold of the device, as a serving boot pays it.
        size_t free0 = 0, free1 = 0, total_bytes = 0;
        DGPP_CUDA_OK(cudaMemGetInfo(&free0, &total_bytes));
        const auto w0 = std::chrono::steady_clock::now();
        dgpp::log_memory_ledger("before the warm captures");
        // Match the server's throwaway sessions during a sweep. Passing a
        // long test prompt here would prefill it once per provisioned slot
        // on every visit before timing the real request.
        if (candidates.empty() && replay_depths.empty()) eng.warm_captures(ids);
        else eng.warm_captures(std::vector<int64_t>(4, 0));
        eng.drain();
        dgpp::log_memory_ledger("after the warm captures");
        DGPP_CUDA_OK(cudaMemGetInfo(&free1, &total_bytes));
        std::printf("warm captures: %.2f GiB of device memory in %.1f s\n",
                    static_cast<double>(free0 > free1 ? free0 - free1 : 0) / (1024.0 * 1024.0 * 1024.0),
                    ms(w0, std::chrono::steady_clock::now()) / 1000.0);
        std::fflush(stdout);
      }
      const auto& options = eng.verify_depth_options();
      if (!replay_depths.empty()) {
        for (int k : replay_depths)
          if (std::find(options.begin(), options.end(), k) == options.end())
            throw std::invalid_argument("--verify-replay depth " + std::to_string(k) + " is not a recorded option");
        // Force only the graph choice. Verification still decides the committed
        // tokens. Installing the hook after warm-up keeps captures out of the trace.
        eng.set_verify_depth_hook([&](int, int, const float*, int) {
          return replay_depths[static_cast<size_t>(trace_pass) % replay_depths.size()];
        });
      }
      size_t sample = 0;
      for (const int live_count : request_counts) {
        std::vector<std::vector<int64_t>> gen(static_cast<size_t>(live_count));
        std::vector<int> live;
        double prefill_ms = 0;
        for (int r = 0; r < live_count; ++r) {
          // Request r reads the prompt with its body turned r * 13 places,
          // so the live requests are different texts that route to
          // different experts (the head and the last six tokens stay).
          std::vector<int64_t> prompt(ids);
          if (r > 0 && static_cast<size_t>(r) <= more_ids.size()) prompt = more_ids[static_cast<size_t>(r) - 1];
          else if (r > 0 && T > 16) std::rotate(prompt.begin() + 2, prompt.begin() + 2 + (r * 13) % (T - 8), prompt.end() - 6);
          if (sampling_picker) {
            dgpp::sample::Params params;
            params.temperature = temperature;
            params.top_k = top_k;
            params.top_p = top_p;
            eng.configure_sampling(r, params, sample_seed + static_cast<uint64_t>(r));
          }
          const auto p0 = std::chrono::steady_clock::now();
          gen[static_cast<size_t>(r)].push_back(eng.prefill(r, prompt));
          prefill_ms += ms(p0, std::chrono::steady_clock::now());
          eng.reserve(r, static_cast<int64_t>(prompt.size()) + (static_cast<int64_t>(graph_steps) + 1) * pass_tokens + 1);
          live.push_back(r);
        }
        const auto before = eng.decode_batch_stats();
        auto expected = eng.verify_depth_histogram();
        auto batches = before.replays;
        std::vector<double> step_ms;
        std::vector<int> step_tokens;  // every request's tokens a pass
        for (int s = 0; s < graph_steps; ++s) {
          trace_pass = s;
          const auto a = std::chrono::steady_clock::now();
          const std::vector<std::vector<int32_t>> t = eng.step_batch(live);
          step_ms.push_back(ms(a, std::chrono::steady_clock::now()));
          int committed = 0;
          for (const auto& row : t) committed += static_cast<int>(row.size());
          step_tokens.push_back(committed);
          if (!replay_depths.empty()) {
            const int k = replay_depths[static_cast<size_t>(s) % replay_depths.size()];
            const auto stats = eng.decode_batch_stats();
            if (live_count == 1) {
              ++expected[std::find(options.begin(), options.end(), k) - options.begin()];
              if (eng.verify_depth_histogram() != expected)
                throw std::runtime_error("scalar replay used a different verify depth");
            } else if (stats.replays != ++batches || stats.active != live_count || stats.rows_per_request != 1 + k) {
              throw std::runtime_error("batch replay used a different graph");
            }
            if (eng.late_graph_captures()) throw std::runtime_error("graph capture during replay");
            std::printf("verify replay live %d pass %d depth %d rows %d committed %d ms %.4f\n", live_count,
                        s, k, (live_count == 1 ? 1 : stats.slots) * (1 + k), committed, step_ms.back());
          }
          for (const DraftTraceRow& row : trace_rows) {
            std::printf("dtrace live %d pass %d req %d k %d committed %zu ms %.2f conf", live_count, s, row.req, row.k,
                        t[static_cast<size_t>(row.req)].size(), step_ms.back());
            for (const float c : row.conf) std::printf(" %.3f", c);
            std::printf("\n");
          }
          // A request the schedule does not cover (drawn drafts verify the
          // whole block) never reaches the hook: its pass still prints.
          if (draft_trace != 0 && trace_rows.empty())
            for (int r = 0; r < live_count; ++r)
              std::printf("dpass live %d pass %d req %d committed %zu ms %.2f\n", live_count, s, r,
                          t[static_cast<size_t>(r)].size(), step_ms.back());
          trace_rows.clear();
          for (int r = 0; r < live_count; ++r)
            for (const int32_t x : t[static_cast<size_t>(r)]) gen[static_cast<size_t>(r)].push_back(x);
        }
        for (int r = 0; r < live_count; ++r) eng.close(r);
        eng.drain();
        if (!candidates.empty()) {
          // Use existing engine counters outside the timers. A scalar
          // fallback or graph capture invalidates the entire comparison.
          const auto after = eng.decode_batch_stats();
          const auto replays = after.replays - before.replays;
          const auto rows = after.rows - before.rows;
          if (after.slots < live_count || after.active != live_count ||
              replays != static_cast<uint64_t>(graph_steps) ||
              after.replays_by_slots[after.slots] - before.replays_by_slots[after.slots] != replays ||
              eng.late_graph_captures() != 0)
            throw std::runtime_error("tuning requires one warm graph replay covering every live slot per step");
          if (!trial) reference.push_back(gen);
          if (gen != reference.at(sample))
            throw std::runtime_error("tuning sweep generated different tokens at trial " + std::to_string(trial));
          double decode_ms = 0;
          int64_t committed = 0;
          for (size_t step = 0; step < step_ms.size(); ++step) {
            decode_ms += step_ms[step];
            committed += step_tokens[step];
          }
          // Also compare the ranks in the offline report. Delimit the
          // requests so moving a token between slots changes the digest.
          uint64_t digest = 14695981039346656037ull;
          for (const auto& output : gen) {
            digest = (digest ^ output.size()) * 1099511628211ull;
            for (const auto token : output)
              digest = (digest ^ static_cast<uint64_t>(token)) * 1099511628211ull;
          }
          std::printf("%s_TRIAL %zu %s %zu %d %d %lld %d %d %d %llu %llu %.6f %.6f %016llx\n", tag, trial,
                      candidates[trial].fields(sweep).c_str(), sample++,
                      live_count, graph_steps, static_cast<long long>(committed), requests, model.max_decode_rows(),
                      after.slots, static_cast<unsigned long long>(replays), static_cast<unsigned long long>(rows),
                      decode_ms, prefill_ms,
                      static_cast<unsigned long long>(digest));
          std::fflush(stdout);
          continue;
        }
        std::printf("== %d live\n", live_count);
        std::printf("prefill: %d tokens in %.1f ms a request (%.1f tok/s)\n", T, prefill_ms / live_count,
                    1000.0 * T * live_count / prefill_ms);
        report_steps("graph", step_ms, gen[0], prefill_ms / live_count);
        // A trace reads every request's text against its passes.
        if (draft_trace != 0)
          for (int r = 1; r < live_count; ++r) {
            std::printf("graph request %d tokens:", r);
            for (const int64_t g : gen[static_cast<size_t>(r)]) std::printf(" %lld", static_cast<long long>(g));
            std::printf("\n");
          }
        // A draft's rate past the passes that record a graph: a scheduled
        // run records one for each verify depth it uses.
        if (model.dflash2_enabled() && step_ms.size() > 16) {
          double t_ms = 0;
          int tokens = 0;
          for (size_t s = 16; s < step_ms.size(); ++s) {
            t_ms += step_ms[s];
            tokens += step_tokens[s];
          }
          const size_t passes = step_ms.size() - 16;
          std::printf("graph draft steady (after sixteen passes), %d live: %d tokens in %zu passes (%.2f a pass, %.2f ms a "
                      "pass), %.1f tok/s aggregate\n",
                      live_count, tokens, passes, static_cast<double>(tokens) / passes, t_ms / passes,
                      1000.0 * tokens / t_ms);
        }
        // The steady rate: the steps after the first eight (the graph
        // variants' captures land in the first steps of a new batch shape).
        double sum = 0;
        int n = 0;
        for (size_t s = std::min<size_t>(8, step_ms.size() / 2); s < step_ms.size(); ++s, ++n) sum += step_ms[s];
        if (lookup_nstrong > 0)
          std::printf("lookup beyond the draft's reach: %llu passes fed, %llu proposals accepted\n",
                      static_cast<unsigned long long>(eng.lookup_block_fed()),
                      static_cast<unsigned long long>(eng.lookup_block_accepted()));
        std::printf("graph batch of %d: steady %.2f ms a step, %.1f tok/s aggregate\n", live_count, sum / n,
                    1000.0 * live_count * n / sum);
        for (int r = 1; r < live_count; ++r) {
          std::printf("graph tokens of request %d:", r);
          for (const int64_t g : gen[static_cast<size_t>(r)]) std::printf(" %lld", static_cast<long long>(g));
          std::printf("\n");
        }
        std::fflush(stdout);
      }
    };
    if (graph_steps > 0) {
      if (candidates.empty()) {
        run_graph(0);
      } else {
        for (size_t i = 0; i < candidates.size(); ++i) {
          if (i) {
            std::string error;
            if (!bus->graph_release_recordings(&error)) throw std::runtime_error(error);
          }
          const auto& p = candidates[i];
          if (sweep == Sweep::Prefetch || sweep == Sweep::Decode)
            model.set_prefetch_windows(p.attention, p.ffn, p.layer, static_cast<size_t>(p.boundary_mib) << 20);
          if (sweep != Sweep::Prefetch) model.set_exl3_policy(p.exl3);
          run_graph(i);
        }
        if (discovery_rounds)
          std::printf("%s_DISCOVERY_COMPLETE %d %d %zu %zu %d\n", tag, rank, world, candidates.size(),
                      request_counts.size(), discovery_rounds);
        else
          std::printf("%s_COMPLETE %d %d %zu %zu\n", tag, rank, world, candidates.size(), request_counts.size());
        std::fflush(stdout);
      }
      if (sample_gather) cudaFreeHost(sample_gather);
      if (sample_prefix) cudaFreeHost(sample_prefix);
      cudaFreeHost(scratch);
      return 0;
    }

    if (forward_split > 0) {
      const int slices = static_cast<int>(ids.size()) / forward_split;
      for (int n = 0; n < slices; ++n) {
        const std::vector<int64_t> slice(ids.begin() + static_cast<ptrdiff_t>(n) * forward_split,
                                         ids.begin() + static_cast<ptrdiff_t>(n + 1) * forward_split);
        const auto f0 = std::chrono::steady_clock::now();
        (void)model.forward(slice, true);
        const auto& st = model.captured_states();
        if (rank == 0 && !dump_taps.empty()) {
          // int32 [T, hidden, taps, 0], the tap layers (int32), the ids
          // (int64), then each tap layer's state [T, hidden] fp32.
          std::ofstream f(dump_taps + "_" + std::to_string(n) + ".taps", std::ios::binary);
          const int32_t head[4] = {forward_split, H, static_cast<int32_t>(tap_layers.size()), 0};
          f.write(reinterpret_cast<const char*>(head), sizeof head);
          f.write(reinterpret_cast<const char*>(tap_layers.data()), static_cast<std::streamsize>(tap_layers.size() * 4));
          f.write(reinterpret_cast<const char*>(slice.data()), static_cast<std::streamsize>(slice.size() * 8));
          for (const int l : tap_layers) write_floats(f, st.at(static_cast<size_t>(l)));
          if (!f) throw std::runtime_error("--dump-taps: write failed");
        }
        std::printf("slice %d of %d: forward of %d tokens %.1f ms\n", n, slices, forward_split,
                    ms(f0, std::chrono::steady_clock::now()));
        std::fflush(stdout);
      }
      return 0;
    }
    const auto t2 = std::chrono::steady_clock::now();
    const dgpp::ErgoModel::Outputs out = model.forward(ids, true);
    const auto t3 = std::chrono::steady_clock::now();
    const auto& mids = model.captured_mid_states();
    const auto& states = model.captured_states();
    if (rank == 0 && !dump_taps.empty()) {
      // The whole ids as one sequence: PREFIX_0.taps, the --forward-split form.
      std::ofstream f(dump_taps + "_0.taps", std::ios::binary);
      const int32_t head[4] = {T, H, static_cast<int32_t>(tap_layers.size()), 0};
      f.write(reinterpret_cast<const char*>(head), sizeof head);
      f.write(reinterpret_cast<const char*>(tap_layers.data()), static_cast<std::streamsize>(tap_layers.size() * 4));
      f.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 8));
      for (const int l : tap_layers) write_floats(f, states.at(static_cast<size_t>(l)));
      if (!f) throw std::runtime_error("--dump-taps: write failed");
    }
    std::printf("embedding: rms %.4g digest %016llx\n", rms(model.captured_embedding()),
                static_cast<unsigned long long>(digest(model.captured_embedding())));
    for (size_t l = 0; l < states.size(); ++l)
      std::printf("layer %2zu: after attention rms %.4g digest %016llx; after the layer rms %.4g digest %016llx\n", l,
                  rms(mids[l]), static_cast<unsigned long long>(digest(mids[l])), rms(states[l]),
                  static_cast<unsigned long long>(digest(states[l])));
    {
      uint64_t h = 1469598103934665603ull;
      for (uint16_t x : out.final_hidden_bits) {
        h ^= x;
        h *= 1099511628211ull;
      }
      std::printf("final hidden digest %016llx\n", static_cast<unsigned long long>(h));
    }
    // This rank's vocabulary slice: the top-k with GLOBAL ids and the logits.
    // On an ep_only rank (hybrid 4+1 EP=5), V == 0 so skip local top-k/argmax
    // reporting and continue into any requested collectives (--draft-probe,
    // --decode-steps).
    const int V = out.lm_vocab_count;
    if (V > 0) {
      std::string argmax_ids = "argmax ids:", argmax_logits = "argmax logits:";
      for (int t = 0; t < T; ++t) {
        const float* row = out.logits.data() + static_cast<size_t>(t) * V;
        std::vector<int> order(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) order[static_cast<size_t>(i)] = i;
        const int k = std::min(topk, V);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) { return row[a] > row[b]; });
        if (T <= 64 || t >= T - 8) {
          std::printf("pos %4d id %7lld ->", t, static_cast<long long>(ids[static_cast<size_t>(t)]));
          for (int i = 0; i < k; ++i) std::printf(" %d(%.3f)", order[static_cast<size_t>(i)] + out.lm_vocab_begin, row[order[static_cast<size_t>(i)]]);
          std::printf("\n");
        }
        char buf[48];
        std::snprintf(buf, sizeof buf, "%s%d", t ? "," : " ", order[0] + out.lm_vocab_begin);
        argmax_ids += buf;
        std::snprintf(buf, sizeof buf, "%s%.4f", t ? "," : " ", row[order[0]]);
        argmax_logits += buf;
      }
      std::printf("%s\n%s\n", argmax_ids.c_str(), argmax_logits.c_str());
    } else {
      std::printf("rank %d: ep_only (0 vocab rows)\n", rank);
    }
    std::printf("forward of %d tokens %.1f ms\n", T, ms(t2, t3));
    if (!dump_states.empty()) {
      // int32 header [T, hidden, layers, moe layers, top_k], the ids as
      // int64, the embedded rows, per layer the two states, then per MoE
      // layer the route ids (int32) and weights (fp32).
      std::ofstream f(dump_states, std::ios::binary);
      const int32_t head[5] = {T, H, cfg.num_hidden_layers, cfg.num_moe_layers(), cfg.num_experts_per_tok};
      f.write(reinterpret_cast<const char*>(head), sizeof head);
      f.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(ids.size() * 8));
      write_floats(f, model.captured_embedding());
      for (size_t l = 0; l < states.size(); ++l) {
        write_floats(f, mids[l]);
        write_floats(f, states[l]);
      }
      for (size_t m = 0; m < out.route_ids.size(); ++m) {
        f.write(reinterpret_cast<const char*>(out.route_ids[m].data()), static_cast<std::streamsize>(out.route_ids[m].size() * 4));
        write_floats(f, out.route_weights[m]);
      }
      std::printf("wrote %s\n", dump_states.c_str());
    }
    std::fflush(stdout);

    if (!draft_probe.empty()) {
      if (draft_dir.empty()) throw std::runtime_error("--draft-probe needs --draft-dir");
      dgpp::DecodePick pick = world > 1
          ? dgpp::make_fabric_pick(bus.get(), rank, world, scratch, cfg.vocab_size, 600000)
          : dgpp::make_w1_pick(cfg.vocab_size);
      dgpp::EagerEngineAdapter<dgpp::ErgoModel> eng(&model, 1, std::move(pick));
      for (const int at : draft_probe) {
        if (at < 1 || at >= T) throw std::runtime_error("--draft-probe: a position inside the ids, past the first");
        const std::vector<int64_t> prefix(ids.begin(), ids.begin() + at);
        (void)eng.prefill(0, prefix);
        eng.reserve(0, static_cast<int64_t>(at) + pass_tokens + 1);
        std::vector<int32_t> drafts;
        if (!model.dflash2_draft(0, ids[static_cast<size_t>(at)], &drafts))
          throw std::runtime_error("--draft-probe: the draft declined the block");
        std::printf("draft probe at %d: anchor %lld proposals", at, static_cast<long long>(ids[static_cast<size_t>(at)]));
        for (const int32_t d : drafts) std::printf(" %d", d);
        std::printf("\n");
        if (rank == 0 && !dump_taps.empty()) {
          // The block's rows after the final norm, and the context rows of
          // the prefix (bf16): PREFIX_probe_P.hid and .ctx.
          const dgpp::DFlash2Drafter& df = model.dspark_drafter();
          const int QR = df.query_rows();
          DGPP_CUDA_OK(cudaDeviceSynchronize());
          std::vector<uint16_t> rows(static_cast<size_t>(QR) * H), ctx(static_cast<size_t>(at) * H);
          DGPP_CUDA_OK(cudaMemcpy(rows.data(), df.block_hidden(), rows.size() * 2, cudaMemcpyDeviceToHost));
          DGPP_CUDA_OK(cudaMemcpy(ctx.data(), df.context_norm(), ctx.size() * 2, cudaMemcpyDeviceToHost));
          std::ofstream fh(dump_taps + "_probe_" + std::to_string(at) + ".hid", std::ios::binary);
          fh.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * 2));
          std::ofstream fc(dump_taps + "_probe_" + std::to_string(at) + ".ctx", std::ios::binary);
          fc.write(reinterpret_cast<const char*>(ctx.data()), static_cast<std::streamsize>(ctx.size() * 2));
        }
        std::fflush(stdout);
        eng.close(0);
      }
      if (decode_steps == 0) cudaFreeHost(scratch);
    }
    if (decode_steps > 0) {
      dgpp::DecodePick pick = world > 1
          ? dgpp::make_fabric_pick(bus.get(), rank, world, scratch, cfg.vocab_size, 600000)
          : dgpp::make_w1_pick(cfg.vocab_size);
      dgpp::EagerEngineAdapter<dgpp::ErgoModel> eng(&model, 1, std::move(pick));
      std::vector<int64_t> gen;
      const auto p0 = std::chrono::steady_clock::now();
      gen.push_back(eng.prefill(0, ids));
      const auto p1 = std::chrono::steady_clock::now();
      eng.reserve(0, static_cast<int64_t>(T) + (static_cast<int64_t>(decode_steps) + 1) * pass_tokens + 1);
      std::vector<double> step_ms;
      for (int s = 0; s < decode_steps; ++s) {
        const auto a = std::chrono::steady_clock::now();
        const std::vector<int32_t> t = eng.step(0);
        step_ms.push_back(ms(a, std::chrono::steady_clock::now()));
        for (const int32_t x : t) gen.push_back(x);
      }
      eng.close(0);
      report_steps("eager", step_ms, gen, ms(p0, p1));
      cudaFreeHost(scratch);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ergo_forward_check: %s\n", e.what());
    return 1;
  }
}
