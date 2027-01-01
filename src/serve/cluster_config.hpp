// Resolved runtime configuration shared by the launcher and server.
//
// The launcher combines a deployment JSON (model, world_size, engine options)
// with site settings from .env. This loader reads the resulting JSON, with
// explicit nodes, ports and paths. nodes[0] is rank 0, which serves HTTP and sends
// effective model/engine settings to peers through the admission journal.
// Peers read bootstrap addresses and local paths from their own files.
//
// Flags after --config override the file. Unknown keys and invalid types
// are errors. Engine defaults match the binary's defaults; deployment
// templates set serving values explicitly. Each rank hashes its effective
// shared configuration, and the warm record checks those hashes before
// serving. See docs/configuration.md for the schema and deploy/*.example.json for
// templates. Multi-node deployment templates must be resolved before this loader
// reads them. A single-node template may use world_size: 1 directly (localhost);
// nodes and world_size are mutually exclusive.
#pragma once
#include "serve/file_inputs.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "kernels/exl3_moe_policy.hpp"
#include "kernels/rope_scaling.hpp"
#include "serve/http_limits.hpp"
#include "sched/prefill_latency.hpp"

namespace dgpp::serve {

struct ClusterConfig {
  std::string model;
  std::vector<std::string> nodes;  // rank = index; nodes[0] is the head
  std::string ssh_user;            // empty: the launcher's own user
  std::string release;             // the installed release the launcher runs (launcher-only; empty: the development binary)
  size_t tokenizer_word_cache_entries = 0;
  int http_port = 18080;
  std::string http_bind = "0.0.0.0";
  int64_t http_max_body_bytes = kDefaultHttpMaxBodyBytes;
  int sse_ping_interval = kDefaultSsePingInterval;
  std::string stream_flush = "pass";
  // Local paths and device names may differ by rank; no credentials belong here.
  std::vector<std::map<std::string, std::string>> node_env;
  int fabric_port = 29970;
  int journal_port = 29971;
  // Each peer rank's metrics listener (rank_metrics.hpp), on its own node
  // address; 0 = off. Rank-local: not part of the config digest.
  int metrics_port = 0;
  struct Engine {
    // Opt in to the separate research tools. Ordinary serving does
    // not allocate capture/adapter buffers or change its execution path.
    bool research_tools = false;
    bool runtime_adapters = false;
    bool runtime_adapter_verify_weights = false;
    std::string runtime_adapter_path;
    int max_concurrency = 8;
    int64_t kv_capacity = 8192;
    // The cache format: GLM-5.3's latent cache bf16 | fp8 | fp4; MiMo's
    // K/V bf16 | fp8; Qwen3.5's K/V bf16 | fp8 (the e4m3 storage form at
    // the mixed NVFP4 release's shipped k_scale / v_scale, 2026-10-16; the
    // attention's arithmetic on it is prefill_attention below).
    std::string kv_dtype = "bf16";
    // The full GLM-5.3's embedding table: "replicated" on every rank, or
    // "vocab" — each rank holds its lm-head slice of the rows, gathered
    // per token and summed by one fold (bitwise the same numbers, one
    // small collective per lookup, −1.33 GiB per rank at world 4).
    std::string embed_sharding = "replicated";
    // The full GLM-5.3 draft block's head (2026-10-09): "checkpoint" reads
    // the lm head as the main step does (its 12-bit form under
    // bf16_weights); "fp8" reads a block-FP8 copy encoded at load (e4m3,
    // 128 x 128 fp32 scales — the FP8 releases' recipe; +0.23 GiB per rank
    // at world 4). The verifier keeps the main head, so the served
    // distribution is unchanged; only the draft's proposals (acceptance)
    // can move. Other families ignore it.
    std::string mtp_head = "checkpoint";
    // The DeepSeek-V4.1 indexer's budget (2026-10-18; the deepseek_v41
    // family alone): how many compressed entries a query attends
    // (index_topk; the release trained at 512, the select networks serve
    // up to 2048) out of a candidate pool of candidate_topk_blocks blocks
    // of candidate_block_size entries (2048 x 8 as shipped). 0 keeps the
    // checkpoint's value. Widening the budget changes the model's output
    // (more context visible to every query), not just its speed.
    int index_topk = 0;
    int candidate_topk_blocks = 0;
    int candidate_block_size = 0;
    // The full GLM-5.3 attention projections' resident form (2026-10-09):
    // "checkpoint" as shipped (int8 g64); "int4" re-encoded to int4 g64 at
    // load (RTN) — −2.1 GB per MTP pass per rank, NOT lossless. Other
    // families ignore it.
    std::string attention_weights = "checkpoint";
    // The Qwen n-gram table's residency: "resident" copies it
    // to the device (the default; 47.7 GiB at world 1), "mmap" leaves it
    // on the NVMe behind the page cache and gathers each step's rows on
    // the host — the single-Spark deployment.
    std::string ngram_table = "resident";
    // Where the Qwen n-gram table's shards live when the checkpoint does not
    // carry them (the AutoRound hybrid, docs/qwen38_autoround_int4_plan.md
    // D6): a Hugging Face repository id resolved through the model cache
    // like `model` — the FP8 release (`Qwen/Qwen3.8-Flash-Next-FP8`, whose
    // shards hold the table) or the extracted table repo. Only the table's
    // tensors are taken from it. Empty: the checkpoint's own shards.
    std::string ngram_table_model;
    // The DeepSeek-V4.1 Engram tables' source (2026-10-22, the EXL3 pack
    // ships none): a Hugging Face repository id resolved through the model
    // cache like `model` — the base release whose shards hold the tables
    // (`deepseek-ai/DeepSeek-V4.1-Flash-1017`). Only the table tensors are
    // taken from it; its Engram sidecar serves when the checkpoint has
    // none. Empty: the checkpoint's own shards. Refused for any other family.
    std::string engram_source;
    // The Qwen dense stack's form: "checkpoint" (the default:
    // the BF16 the checkpoint ships) or "fp8" (every dense projection
    // encoded to block FP8 at load — the same recipe as the FP8 releases;
    // docs/qwen38_single_spark.md).
    std::string dense_weights = "checkpoint";
    bool qwen4_fp8_batch_parity = false;
    std::string fp8_head = "gemv";  // Qwen head: gemv | mma (opt-in)
    // The MTP draft head's read (2026-10-13; kernels/head_screen.hpp):
    // "exact" streams the whole head per draft token; "screen" finds the
    // candidate 128-row blocks through a 2-bit rotated copy and computes
    // only those exactly — output-exact, only which token is drafted can
    // differ. draft_head_blocks: the candidate cap, 1..64.
    std::string draft_head = "exact";
    int draft_head_blocks = 32;
    // The MTP draft layer's routed-expert layout: "fp8" (the default:
    // per-expert FP8 tensors as the NVIDIA release ships) or "bf16_fused"
    // (the RadixArk release: all 512 experts stacked as fused BF16
    // gate_up_proj and down_proj, encoded to FP8 at load). Applies to the
    // Qwen family only.
    std::string mtp_expert_format = "fp8";
    // The resident form of the bf16 weights the decode GEMV reads (the
    // attention / linear-attention projections, the lm head):
    // "checkpoint" (the default: the bf16 bytes alone), "bf12" — a lossless
    // 12-bit form of each matrix ALONE (kernels/bf12_gemv.hpp: the
    // sign+mantissa byte and a 4-bit exponent code, bitwise the bf16 GEMV,
    // 0.75 of the bytes a decode step streams and 0.75 of the memory; a
    // prefill GEMM expands the rows it reads into a small scratch) — or
    // "bf12+bf16": both forms resident (the same decode, prefill reads the
    // bf16 bytes in place, +0.75 of those matrices' memory). The memory
    // plan carries either (common/bf16_residency.hpp).
    std::string bf16_weights = "checkpoint";
    // The opt-in draft vocabulary slice (2026-09-29, the Qwen3.8 hybrid;
    // docs/qwen38_autoround_int4_plan.md §6.7): a .npy of token ids (int32
    // or int64, one dimension) — the MTP draft head scores only those rows
    // of the lm head (every other id is -inf for the draft), so a draft
    // step reads that slice instead of the whole head. The target verifies
    // every draft, so outputs are unchanged; only the draft acceptance can
    // move (a token outside the set is never proposed). Empty (the
    // default): the draft scores the whole vocabulary. Never counted toward
    // a headline number; tools/build_draft_vocab.py builds a set.
    std::string draft_vocab;
    // The opt-in prefill speed levers (2026-09-30, the Qwen3.8 hybrid;
    // docs/qwen38_autoround_int4_plan.md §6.15). Each changes the
    // prefill's arithmetic within the quantized model's tolerance — the
    // served transcripts can differ from the default chain's — so each is
    // off unless the deployment's config turns it on (the AutoRound
    // template turns on the first and the third, measured within the
    // default chain's eval band; the benchmarks list both rows).
    //   prefill_bf16_partials: the packed expert chain's down projection
    //     written in bf16 and its per-expert partials summed from bf16
    //     (half the bytes a chunk writes and reads back; the reference
    //     stack's form). Default: fp32 partials in the ordered chain.
    //     DeepSeek-V4.1 under prefill_activations native takes the same
    //     form on its block-scaled expert chain, the shared expert's rows
    //     included (the release's projections return bf16).
    //   prefill_fold_scales: the wide packed expert GEMM with each
    //     group's scale folded into the bf16 weight values and one fp32
    //     accumulator across K (Marlin's form; no per-group fma).
    //   prefill_fp8_gemm: the block-FP8 dense stack's prefill GEMMs on
    //     the fp8 tensor cores (per-token 1 x 128 e4m3 activations, the
    //     checkpoint's 128 x 128 weight scales, fp32 promotion per group —
    //     the reference stack's cutlass blockwise GEMM) instead of the
    //     dequantized bf16 GEMM. Requires engine.dense_weights = fp8.
    //   prefill_fp8_experts (2026-12-08, the Qwen4 family): the routed
    //     experts' block-FP8 triples re-encoded at load so every 128 x 128
    //     block's scale is a power of two (loaders/fp8_ue8m0.hpp — the
    //     reference stack's DeepGEMM E8M0 recipe on this platform), and the
    //     prefill's routed multiplies run on the block-scaled tensor cores
    //     (kernels/moe_a8w4's a8w8 instruction) against per-32 E8M0
    //     activation codes instead of decoding the weights to BF16. NOT
    //     bitwise: the weights' scales lose their mantissas and the
    //     activations quantize, the reference's own perturbations; the
    //     decode GEMV reads the re-encoded weights through the same core.
    //     A no-op for a release whose routed experts are not the plain
    //     block-FP8 triples.
    //   prefill_fp8_per_tensor: the Qwen3.8-27B prefill recipe — every FP8
    //     projection's prefill GEMM (rows above the decode GEMV band, and
    //     every resumed chunk) on cuBLASLt's per-tensor-scale e4m3 kernels
    //     from boot-requantized per-tensor weights and per-call per-tensor
    //     activations: ~2x the dequantized bf16 GEMM's rate, +23 GiB
    //     resident at the 27B's shape, and not transcript-preserving at
    //     long context. Default: the dequantized bf16 GEMM (exact).
    //   prefill_activations: "bf16" (the default: activations stay bf16 and
    //     quantized weights are decoded to bf16 for the products) or
    //     "native" (the checkpoint's own activation recipe on every
    //     prefill row — 2026-10-15: the Qwen3.8-27B NVFP4 release's MLP
    //     inputs quantized to NVFP4 per row with its shipped input globals,
    //     the products on the block-scaled fp4 tensor cores, and its
    //     channel-FP8 projections and late MLPs from per-token e4m3 rows on
    //     the e4m3 tensor cores; the FP8 release's blockwise product; decode
    //     rows keep bf16 activations. DeepSeek-V4.1's release: the input of
    //     every fp8 and fp4 multiply quantized to fp8 e4m3 with an e8m0
    //     scale per 32 values as its inference/model.py linear() does, and
    //     the SwiGLU product weighted by its route before the down
    //     projection; an EXL3 pack is refused).
    //   prefill_attention: "bf16" (the default: the attention products in
    //     bf16 — on an fp8 K/V pool the codes widened exactly) or "fp8"
    //     (2026-10-16, the Qwen3.5 family on engine.kv_dtype fp8: the
    //     prefill attention on the fp8 tensor cores — Q and the
    //     probabilities quantized to e4m3 per row, S and O on
    //     mma.e4m3 at twice the bf16 rate; decode rows keep the exact
    //     widened walk). Also supported for Flash-Next QSA, with its
    //     per-token/head cache scales. Both require kv_dtype fp8.
    bool prefill_bf16_partials = false;
    bool prefill_fold_scales = false;
    bool prefill_fp8_gemm = false;
    bool prefill_fp8_experts = false;
    bool prefill_fp8_per_tensor = false;
    std::string prefill_activations = "bf16";
    // MiniMax and Inkling 2: the activation recipe on every target row,
    // including decode ("native" is the checkpoint's own expert input
    // recipe). Independent of kv_dtype, so both precision controls can be
    // measured.
    std::string activations = "bf16";
    // Inkling 2: loop guidance (models/inkling2/config.hpp). The layers after
    // the core run a second time on the first pass's states and a request's
    // logits move away from that readout's by its strength.
    // loop_guidance_strength is the strength of a request that names none.
    bool windowed_kv = false;  // bound local K/V by the trained attention mask
    int window_prefix_histories = 0;  // target full windows, zero estimates from request slots and cuts
    bool loop_guidance = false;
    double loop_guidance_strength = 0.0;
    std::string prefill_attention = "bf16";
    // Flash-Next QSA decode arithmetic over its fp8 pool. Independent of
    // prefill_attention so either phase can retain bf16 compute.
    std::string decode_attention = "bf16";
    // Hy4.1 derives both phases from the KV format after CLI overrides.
    // Preserve explicit choices so a conflicting request gets a diagnostic.
    bool prefill_attention_set = false;
    bool decode_attention_set = false;
    // The packed expert GEMM's form and companions (2026-09-30; every
    // serving switch is a config key — no environment variable selects a
    // kernel). All bitwise the default chain.
    //   expert_gemm: "wide" (the default: the 64 x 128 tensor-core tile,
    //     eight warps, the codes decoded once per step), "wide3" (register
    //     decode, three stages), "wide4" / "wide4r" (the four-warp forms),
    //     "narrow" (the 32 x 64 kernel).
    //   expert_gemm_prefetch: the L2 prefetch distance in k-steps (0 off).
    //   expert_tile_list: the compact tile list over the routed segments
    //     (off: the grid over the longest segment).
    //   expert_gemm_pair: gate and up as one launch (measured level).
    //   ngram_prestage (Qwen): the next chunk's n-gram rows gathered while
    //     this chunk runs (off: the one-channel staging).
    std::string expert_gemm = "wide";
    int expert_gemm_prefetch = 3;
    bool expert_tile_list = true;
    bool expert_gemm_pair = false;
    bool ngram_prestage = true;
    int ngram_cache_keep_mib = 0;
    // The DeepSeek-V4.1 prefill mode (docs/deepseek_v41_flash_plan.md
    // §1.8): "bounded" (the default: the encoder over every prompt row,
    // the decoder over the last window rows — the model's own serving
    // recipe, half the prefill work) or "exact" (every layer over every
    // row, the parity mode).
    std::string prefill = "bounded";
    // The Dory1.0-4B loop (docs/dory_plan.md D1, D2). Applies to the Dory
    // family only; every other family refuses them (serve, by name).
    //   dory_loops: the recurrent block's loop count. Absent (0) is the
    //     exact path: the checkpoint's own `n_recurrent_loops` (2 in the
    //     release). Naming one changes what the engine computes.
    //   dory_kv_cache: "per_loop" (the default, exact: every loop of the
    //     recurrent block gets its own K/V planes) or "last_loop" (one
    //     plane per layer, only the last loop's rows kept — the pool at
    //     half the planes, the loops past the last one's history gone).
    int dory_loops = 0;
    std::string dory_kv_cache = "per_loop";
    std::string prefill_dense = "auto";  // family default | tile | streaming
    std::string prefill_window = "flash";  // the DeepSeek-V4.1 prefill's window attention: flash | scalar
    std::string decode_window = "flash";   // the DeepSeek-V4.1 decode's window attention: flash | scalar
    // The fabric's latency-class collective transport for the decode
    // step's folds and the pick (2026-10-19): "write" = rows RDMA-written
    // into the peers' write rings as self-describing chunks, folded by a
    // grid of warps as they prove; "send" = payload + doorbell SEND pairs
    // claimed through door cells by one block, hash-gated, acked, credited.
    std::string collective_transport = "write";
    Exl3MoePolicy exl3_moe;  // expert stage caps and wide tile threshold
    std::string profiling = "off";
    bool ergo_token_owned_decode = false;
    // Ergo at world > 1: a rank holds every expert's down projection by its
    // output rows, and the ranks exchange activation slices, sums of squares
    // and combined columns in place of nine partial rows a token
    // (models/ergo/loader.hpp, ErgoPlacement). A resident image of its own.
    bool ergo_activation_gather = false;
    bool prefill_fold_overlap = true;
    bool prefill_replicate_attention = false;  // Keep all encoder head shards for TP4 prefill
    // The decode graph's kernel edges programmatic (2026-10-20): a kernel's
    // blocks scheduled as its predecessor drains, each waiting for the
    // predecessor's completion before its first read (engine/graph_pdl.hpp).
    bool decode_pdl = true;    // the DeepSeek-V4.1 prefill's boundary folds under the other row block's compute
    // The opt-in YaRN rope ramp (2026-09-18, the Qwen3.8-Flash-Next 512K
    // recipe): absent is the default and leaves every table and every
    // kernel argument exactly as they were; present builds the Qwen QSA
    // rope from the YaRN inverse frequencies, scales its cos/sin by the
    // vLLM attention factor (yarn_get_mscale(factor) * attn_factor) and
    // lifts the context cap from max_position_embeddings to
    // original_max_position_embeddings x factor. The checkpoint's own
    // config never carries it — the NVFP4 release declares no scaling and
    // the A/B target applies YaRN from the launcher's --hf-overrides.
    std::optional<dgpp::RopeScaling> rope_scaling;
    int default_max_tokens = 256;
    FileInputConfig file_inputs;
    int queue_limit = 64;
    // Rank 0 holds the first arrival at an idle engine this long for the
    // rest of its burst (requests sent together land a few ms apart), so
    // they are read in together. 0: tick at once.
    int admission_gather_ms = 3;
    int max_connections = 64;
    bool no_eos = false;
    bool compact_batches = true;
    bool decode_graph = false;
    bool mtp = false;
    int mtp_depth = 1;  // draft tokens per step (1..7); family-specific limits apply
    bool mtp_depth_set =
        false;  // the file named it (else a family may default it from its checkpoint)
    // The DFlash2 block drafter (Qwen3.5-family, eager path only): a
    // checkpoint directory or HF id whose config.json names the drafter.
    // Replaces mtp (mutually exclusive); the draft width is the
    // checkpoint's block_size - 1.
    std::string dflash_model = "";
    // The drafter's block matrices as served: "checkpoint" (bf16, packed
    // lossless 12-bit under bf16_weights bf12) or "fp8" (block-128 E4M3 —
    // lossy for the proposals only; the target's verify is exact).
    std::string dflash_weights = "checkpoint";
    // Its serving options: the multi-slot verify replayed as a captured
    // graph (the measured best), the redrafts stacked across slots, and a
    // verify-depth cap (0 = the whole block; transcripts are exact at any
    // value — unverified drafts re-draft next step).
    bool dflash_attention_mix = false;  // learned HC mix at the next attention site
    bool dflash_verify_graph = true;
    // Several cold prompts prefilled as the spans of one walk (the graph
    // worlds' admission). false: one prompt per walk — a prompt's prefill
    // then never depends on who arrived with it (the walk's row count
    // selects the GEMM lowering above 128 rows; a prompt shorter than that
    // started together with others can otherwise read differently from the
    // same prompt alone), at the cost of a burst's prefill throughput.
    bool prefill_group = true;
    // The L2 weight prefetcher (kernels/l2_prefetch.hpp; environment
    // variables until 2026-10-05): on/off, the form (load the bytes; one
    // L2 prefetch per 128-byte line; or touch one line per 64 KB for the
    // page walks alone), the window budget
    // in MiB, the boundary windows' budget (0: the window budget), the
    // rates (off | light | medium | full) of the windows beside a collective and
    // inside the attention layers, and whether adjacent ranges merge.
    bool l2_prefetch = true;
    std::string l2_prefetch_form = "load";
    std::string l2_prefetch_full_form = "16x8";
    int l2_prefetch_window_mib = 12;
    int l2_prefetch_boundary_window_mib = 20;
    std::string l2_prefetch_boundary_rate = "light";
    std::string l2_prefetch_ffn_rate;  // empty inherits l2_prefetch_boundary_rate
    std::string l2_prefetch_layer_rate = "light";
    bool l2_prefetch_merge = true;
    bool dflash_draft_batch = true;
    int dflash_depth = 0;
    // The confidence-scheduled verify depth (engine/verify_schedule.hpp,
    // 2026-09-14; needs mtp and a family with a confidence head — DSpark):
    // a step verifies only the leading drafts whose prefix survival beats
    // the value of a verify row. The cost curve and the value of time are
    // the world's (every rank takes rank 0's): `row_ms` one verify row,
    // `base_ms` the step's fixed cost (the draft included), `lambda` the
    // value of decode time in tokens/ms (0: the reservation rate
    // 1 / (base + row)); `min_depth` the fewest drafts a step verifies.
    bool mtp_schedule = false;
    double mtp_schedule_row_ms = 8.0;
    double mtp_schedule_base_ms = 28.0;
    double mtp_schedule_lambda = 0.0;
    int mtp_schedule_min_depth = 1;
    int mtp_schedule_options = 0;  // at most this many scheduled depths (0: as many as the graph-variant budget holds)
    int mtp_schedule_max_live = 0;  // past this many live requests a step verifies and drafts the minimum depth only (0: no limit)
    bool mtp_schedule_adapt = true;  // lambda follows the modeled throughput, floored at mtp_schedule_lambda
    // A batched pass verifies each request's own depth, where it otherwise
    // takes one depth for the batch. Block drafters scheduled from depth 0,
    // in a family whose pass may hold different rows a request.
    bool mtp_schedule_per_request = false;
    bool mtp_schedule_best_option = false;
    // A sampled request's acceptance per position as a fraction of the
    // confidence head's, when its drafts are the draft's argmax
    // (mtp_draft greedy); 0: sampled requests verify the whole block.
    double mtp_schedule_sampled_scale = 0.93;
    // A sampled request whose drafts are draws (mtp_draft sampled) follows
    // the schedule too, at the scale above. Without a confidence head
    // the estimate comes from the request's completed passes. Off, it
    // verifies the available block.
    bool mtp_schedule_drawn = false;
    // A sampled request's drafts: "sampled" (draws from the draft's own
    // distribution, the ratio verify), "greedy" (the draft's argmax, accepted
    // with probability P(draft)) or "auto" (the family's measured better
    // rule: greedy for a DSpark block, sampled elsewhere). Exact either way.
    std::string mtp_draft = "auto";
    // The drawn drafts' temperature as a fraction of the request's (the
    // proposal is the draft's distribution at THIS temperature; any value is
    // exact — it only moves the overlap with the target, i.e. the acceptance
    // rate: a sharper draft keeps the argmax's rate on sharp distributions,
    // the request's keeps the overlap on flat ones). 1: the request's.
    double mtp_draft_temperature = 1.0;
    // Context-lookup drafting (engine/lookup_draft.hpp): fuse a strong
    // prompt-history match into the MTP drafts on greedy slots. Same
    // verify rows — throughput only, never the output. Off by default;
    // every rank must agree (journal + digest carry it).
    bool lookup_draft = false;
    int lookup_nmin = 6;     // minimum suffix-match length to propose
    int lookup_nstrong = 8;  // a match this long is taken on its own
    int lookup_agree = 2;    // shorter matches need this many leading MTP agreements (v1: unused)
    // Extra verify rows past the MTP block, filled from the prompt history
    // (a pinned serving mode: fewer batch slots for a longer block while
    // copying). 0: the MTP block alone.
    int lookup_tail = 0;
    // The sampled chain's verify rule: "block" (block verification — the
    // drafts decided jointly; exact, never fewer tokens in expectation
    // than the token rule) or "token" (the token-by-token test).
    std::string mtp_verify = "token";
    // The block drafter's batched verify rows budget: a batch family whose
    // slots times the block exceed it verifies the first drafts of every
    // slot's block (exact; the drafter proposes the whole block either
    // way). 0: every family verifies the whole block.
    int dflash_batch_rows = 0;
    int graph_batch_min_live = 0;  // 0 = min(2, max_concurrency) (the batch family, 2026-09-07)
    int sampling_candidates = 128;
    // Omitted fields inherit the checkpoint/neutral defaults. Process flags
    // override these defaults; each request can override them again.
    std::optional<float> repetition_penalty;
    std::optional<float> frequency_penalty;
    std::optional<float> presence_penalty;
    double prefix_cache_gib = 1.5;
    // What the memory plan check keeps free beyond the plan on each node.
    double memory_headroom_gib = 0.0;
    int prefix_min_tokens = 1024;       // no prefix snapshot below this position (0: every cut)
    bool prefill_sparse_cuts = false;   // end chunks only at boundaries a snapshot can use
    bool prefix_head_snapshots =
        true;  // a cold prompt also keeps the cut where its opening ends (tools and system prompt)
    bool prefix_partial_hits = true;    // a prompt opens on the tokens it shares with a deeper entry
    bool prefix_shared_read = false;    // conversations arriving together read their opening once
    bool prefix_tail_snapshots = true;  // an answer that ended inside a multi-token step keeps its entry at its last token
    // prompt_cache_key pins protect their entries while the pinned entries
    // hold at most this share of the arena's slots and the NVMe slab's
    // pages; past it a pin protects nothing (100: always).
    int prefix_pin_max_pct = 50;
    std::string admission = "full";
    int admission_window = 256;
    int prefill_budget_tokens = -1;  // automatic: 256 tokens, adjusted to engine geometry
    std::string model_alias = "";  // the served model name: listed, reported and required of requests (empty: the model id)
    int prefill_idle_budget_tokens = 0;  // auto busy: up to 4096 for grouped prefill; explicit busy: same budget
    int prefill_chunk_tokens = 0;        // the most prompt tokens one forward takes; 0: the family's own
    bool nemochonk_prefill_checkpoint = false;  // keep a 4K cut inside the last Flash TP4 pass
    bool nemochonk_prefill_wy = false;
    bool nemochonk_prefill_mxfp8 = false;
    bool decode_attention_runs = true;   // a request's decode rows walk its keys together (the families with that form)
    bool expert_parallel = false;        // whole routed experts per rank (Ergo EP mode)
    int decode_gap_target_ms = sched::kDefaultDecodeGapTargetMs;
    int first_token_target_ms = sched::kDefaultFirstTokenTargetMs;
    sched::PrefillLatencyTuning prefill_latency;
    // Omitted: resolve from the constructed engine's mixed-execution support.
    // Settings retain auto/on/off; the warm journal carries the resolved bool.
    std::optional<bool> prefill_early_admission;
    double bulk_pace_gbps = -1.0;  // derived from the port rate
    int bulk_inflight = -1;
    int rendezvous_timeout_ms = 120000;
    double stats_interval_s = 10.0;
    bool reasoning_in_content = false;
    bool model_call_text = true;  // a tool call the model wrote goes back into a prompt as the model wrote it
  } engine;
  // The NVMe cold tier for the prefix cache (issue #26): a preallocated
  // slab per rank under `path`, sized to `capacity_gib`, that evicted
  // entries spill to and later requests restore from. Top-level, so a
  // deployment turns the tier on with one value; `enabled` requires a
  // positive capacity. Startup checks the path, the free space and the
  // minimum size before anything is allocated. `min_tokens` (0: one
  // prefill chunk) is the shortest entry worth keeping cold.
  struct NvmeCache {
    bool enabled = false;
    std::string path = "~/dgpp/nvme-cache";
    // Local placement assertion, independent of cache identity and rank 0's
    // numerical settings. Empty disables it; otherwise an absolute mountpoint.
    std::string required_mount;
    double capacity_gib = 0.0;
    int64_t min_tokens = 0;
    // One staging slice in MiB: two slices of device work move per tick, so
    // the chunk paces spills and restores against the decode step and
    // sizes the staging (4 x chunk + 8 MiB) in the memory plan.
    int64_t chunk_mib = 64;
    // Spills and restores started but not yet committed by the world: a
    // started entry is busy (never evicted) until its commit.
    int64_t max_ops = 4;
    // Free space the pre-flight leaves on the slab's filesystem, in GiB.
    double reserve_gib = 1.0;
    // The slab outlives the process: a start with the same checkpoint,
    // settings and slab geometry adopts its entries (when every rank holds
    // the same index). False recreates the slab at every start.
    bool persist = true;
    // Select an existing binding across build/settings changes. This is
    // the operator's compatibility assertion; structural checks still run.
    std::string reuse_binding;
    // Tests/experiments only: permits RAM-backed storage and filesystems that
    // refuse direct I/O. Neither is suitable for the normal memory budget.
    bool allow_buffered = false;
    // An op without progress for this long fails, so a request waiting on
    // its restore admits cold instead of never (0: never).
    int64_t op_timeout_s = 120;
  } nvme_cache;
  struct Paths {
    std::string log_dir = "~/dgpp/log";
    std::string stage_dir = "/tmp/bus4";     // where the launcher puts the peers' binary and config
    std::string release_dir = "~/dgpp/releases";
    std::string resident_cache;              // empty: the binary's default (~/.cache/dgpp/resident)
  } paths;

  int world() const { return static_cast<int>(nodes.size()); }
};

// Parses the JSON text; `what` names it in errors. Throws
// std::runtime_error naming the offending key.
ClusterConfig parse_cluster_config(const std::string& json, const std::string& what);
// Reads and parses the file.
ClusterConfig load_cluster_config(const std::string& path);

// "~" and "~/..." to $HOME; anything else unchanged.
std::string expand_home(const std::string& path);

// The 64-bit FNV-1a of a canonical configuration string, as 16 hex digits.
std::string config_digest(const std::string& canonical);

}  // namespace dgpp::serve
