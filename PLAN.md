# DGPP implementation status

## Tencent Hy4.1-flash

The [port plan](docs/hy41_flash_plan.md) covers checkpoint geometry,
correctness gates and optimization evidence. The [model card](docs/model_cards/Hy4.1-flash.md)
describes the four-rank deployment, resident weight formats and request contract.

## Four-rank Ergo collectives

The two-lane flag transport pairs cooperative segments for long prefill.
Ergo uses replicated decode by default. Concurrent deployments can enable
`engine.ergo_token_owned_decode` to assign eligible MoE rows to ranks.
Single-request graphs retain the replicated route fold at every depth. The selection
and its numerical contract are described in [the design](DESIGN.md).

## Runtime adapters and research inference

The opt-in inspection command describes GLM-5.3's modifiable
projections and their input-column partitions without loading weights.
The versioned catalog describes attention, dense MLP and shared-expert
capture targets. A separate worker provides baseline logits, greedy
generation, and last-token residual/projection capture on worlds 1, 2 and 4,
with native int8/Mixed346 fixture checks and a four-node full-checkpoint probe.
Protocol v2 supplies bounded weight reads, likelihood scoring and atomic
low-rank candidate activation/reset. Ordinary serving loads checkpoint-bound
adapter bundles behind `engine.runtime_adapters`, using the existing eager and
graph serving paths, MTP, prefix caching and grouped/mixed model walks;
the adapter does not impose a separate request-slot limit. The fitting worker
evaluates one candidate request at a time. Serving checks checkpoint metadata
and adapter factors by default; full base-weight hashing requires the separate
`engine.runtime_adapter_verify_weights` flag. Bounded fitting trials and
ordinary-serving adapter reload pass on the full four-node checkpoint; adapter quality needs
representative training and held-out evaluation.
See [runtime adapters and research inference](docs/runtime-adapters.md) for
configuration, capability limits,
and the default-off feature gates.

## Serving status

Load-client JSON reports preserve solo and batched isolation responses and
effective request bodies before a mismatch exits. Local HTTP fixture tests
cover text and token-count mismatches and successful comparisons. This
diagnostic coverage does not establish model-level batching equivalence.

MiniMax M3.1 Flash is implemented on the shared engine with its published
NVFP4/MXFP8 weights, native activations and Q8KV4 attention, seven-proposal
DSpark, recursive tools, images and native video. BF16 activations and caches
remain independently selectable. Both recipes pass their six-corpus,
28,329-position independent TP4 references with zero argmax changes. Native
decode pages run in parallel, and generated conversation prefixes remain
reusable. The selected four-node template has sixteen slots, a 2M shared
NVFP4 pool and a 2,048-token idle prefill cap. The complete load sweep passes
all 465 requests and 385 exact repeat/batch comparisons. The native campaign
passes API, isolation and context/cache checks through 512K; quality scores
are 151/164 HumanEval, 294/300 GSM8K and 99/100 extraction at standard caps.
Native media, tools, cancellation and NVMe integration pass. Full-seven
DSpark preserves the measured plain transcripts but is slower on these C1
classes. Native 1M retrieval quality and full upstream runtime parity are
not certified. See the
[implementation record](docs/minimax_m31_flash_plan.md) and
[deployment notes](docs/model_cards/MiniMax-M3.1-Flash.md).

Qwen4-35B-A3B-FP8 (`qwen4_moe`) runs on the Qwen4 text stack the engine
serves as Qwen3.8-Flash-Next, with its published block-FP8 experts and BF16
rest, on one or two Sparks, with the MTP draft and optionally the DFlash2
drafter. See the [port record](docs/qwen4_35b_a3b_plan.md) and the
[model card](docs/model_cards/Qwen4-35B-A3B-FP8.md).

NVMe slab startup acquires its exclusive lock before truncation. Duplicate-open
regressions check size and content preservation for fresh persistent and
nonpersistent slabs, then verify that both modes clear stale contents after
ownership is released. The aligned adoption buffer is released on constructor
failure. Qwen's BF16/FP8-head fixtures and the NVMe family fixture pass on idle
GB10 hardware; host sanitizer checks cover duplicate-open cleanup.

HTTP framing validates complete decimal request lengths and matching repeated
fields before dispatch. Host regressions cover malformed/overflowing lengths,
keep-alive compatibility, canonical handler-visible headers, connection closure
and generic replies for exceptions escaping HTTP dispatch. Parser refusals and
handler exceptions preserve earlier pipelined replies under backpressure; closure
and disconnect notification wait for queued output to drain.

Request preparation uses one persistent worker per configured engine request
slot, with bounded request/payload queues and completion-order admission.
HTTP retains socket ownership; preparation completion always notifies it.

HTTP output supports opt-in `http.stream_flush: "wake"` notifications. The
default `pass` mode retains the 25 ms poll; HTTP/service/fabric host gates
cover both modes. See [operations](docs/operations.md) for configuration.

Qwen C16/MTP3 supports 64 decode rows with scheduled verification disabled. Review fixes keep wide BF16 projections kernel-only while preserving existing small MTP walks. All 131 native checks are clear after a targeted rerun, and real four-node BF16, FP8-dense/MMA-head and BF12 serving each pass through sixteen concurrent requests with clean graphs and matching rank operation streams.

The first local MiMo migration onto upstream `c6ca191` adds a compact-tool
grammar repair and two default-off prefill work reductions. On two Sparks,
the combined ports reduced cold TTFT by 3.55–4.39% versus the repeated
same-source control; decode was essentially unchanged. One concurrent code
output differed and its cause remains unassigned. That first panel used
upstream MTP1 and a shared 128K pool, not our native MTP3/256K-per-request
capacity.

The native MiMo MTP follow-up adds opt-in blocks 0/1/2 with correctly offset
backbone inputs and paged KV history. On the two-Spark panel this improves
code, JSON and maths decode relative to MTP1, while prose remains slower.
The native MTP record
separates native heads from recursive block-0 MTP3 and records acceptance,
validation failures/fixes, final gates and the deployed configuration. Capacity remains the
upstream shared 128K pool in this experiment.
The integrated review
checks the grammar repair, native heads and both prefill switches together,
records broader family regressions and arrival-dependent output diagnostics,
and links the portable reproduction tools.

This page summarizes the implemented features and remaining work as of
2026-09-21. [DESIGN.md](DESIGN.md) describes the architecture;
[CHANGELOG.md](CHANGELOG.md) contains implementation history, and
[serving measurements](docs/benchmarks.md) summarize performance. Performance figures apply to the configurations and
revisions recorded with them.

## Checkpoint reader

Safetensors metadata is checked before exposing mapped tensor views, including
header length, integer dimensions/offsets, range order and shape/dtype byte size.
Native unit tests cover rejected metadata and scalar, empty, padded-header and
dtype-alias compatibility. Global tensor overlap/coverage validation remains
outside this reader change.
Resident-image metadata validation rejects offsets inside the header/table,
unaligned offsets, overflowing ranges and truncated blobs before restoration.
Payload verification is enabled by default with an explicit environment opt-out.
Rejected layers rebuild from their checkpoint, with native metadata/policy tests
and GPU recovery coverage for both resident loader implementations.

## Serving support

Chat-template reference generation uses an immutable Jinja sandbox, with
host Python regressions for private-attribute access, input mutation and
valid rendering behavior. This change affects the golden generator;
serving continues to use the native C++ template interpreter.

Native templates have source, expression-token and parser-depth limits, plus
per-render depth, dispatch, emitted-byte and selected string/range growth limits.
Native tests cover refusal boundaries, file loading and repeat/concurrent render
recovery. HTTP tests check refusal before tokenization and successful requests
afterwards; six-family checkpoint goldens cover rendered bytes and token IDs.
Shared-object cycle prevention and cumulative allocation/helper-work accounting
remain deferred; these guards do not provide complete resource containment.

Host sampling automatically omits neutral penalty preparation using the
effective request parameters. Deployment defaults and request overrides
are covered by config, sampler, HTTP and journal regressions, including
greedy penalties without logprobs. This is a host-work reduction; serving
throughput gains require deployment measurements.

Completion requests validate JSON number syntax and complete document boundaries
before preparation or file normalization. String-encoded function arguments use
the same boundary check; parser, file-input and HTTP regressions cover invalid
syntax, trailing input and valid numeric representations.

The mixed `unsloth/Qwen3.8-27B-NVFP4` checkpoint runs at TP 1/2/4
with the shipped DFlash2 recipes. Its dense FP4 prefill kernel reuses
activation fragments across wider warp tiles while preserving the original
FP32 dot order. Small-row dense products use a 16-row decode tile, a combined
gate/up launch and bounded gate prefetching with the same dot products.
Disabled MTP layers stay unmaterialized. Context-lookup
fusion applies only to greedy MTP requests; sampled requests retain their
original proposals.

Completion responses expose llama.cpp-style `timings`, including final stream
chunks without usage opt-in. The response calculations preserve existing usage,
JSON metrics, Prometheus and log semantics. See the
[API contract](docs/openai-compatibility.md#completion-timings-dgpp-extension).

Assistant history accepts Anthropic-style thinking parts forwarded through
LiteLLM, folding their text into `reasoning_content` and dropping redacted
payloads. Explicit reasoning strings take precedence. Host regressions cover
normalization, tool-call history, role validation and string ownership; see
the [API profile](docs/openai-compatibility.md#assistant-thinking-history-dgpp-extension).

Completion streams delay their preamble until output is available, with a
terminal fallback for empty responses. Host regressions cover both endpoints,
multiple choices, UTF-8 tails and keep-alive compatibility.

Issue #49 adds SSE keep-alive comments during admission, prefill and gaps in
stream output. The interval defaults to 30 seconds and is configurable through
cluster JSON, CLI and each streaming request; `-1` disables it. Optional prompt
progress events remain separate work.

The engine watchdog observes successful collective completions inside model
chunks, preventing a false timeout while tensor-parallel prefill is still
advancing. Controlled TP2 regression and genuine-stall tests pass; a full
261,120-token Qwen request also completes with the fix. The reporter's exact
full-model failure remains unreproduced.

Serving keeps generation stop IDs separate from the model's trained EOS,
preserving Qwen PLE padding and segmentation. The correction passes host tests
and was exercised in a real TP2 replay. It does not resolve the near-limit
retrieval failure in issue #4.

The server uses a shared scheduler, text frontend and decode engine across
the model families below. Rank 0 accepts HTTP requests and journals scheduler
operations to its peers. Every rank checks the operation-stream digest.

| family | implemented paths | deployment constraints |
|---|---|---|
| MiniMax M3.1 Flash | Native NVFP4 experts and MXFP8 dense weights, native MXFP8/NVFP4 activations, Q8KV4 attention and BF16 controls, FP32 routers, block-sparse attention with an exact per-token index, seven-proposal DSpark, graph decode, prefix cache, recursive tools, images and MP4/WebM video | Four nodes, sixteen request slots with plain decoding and a 2M shared token pool (1M request ceiling). Optional DSpark supports eight slots, with seven proposals and potentially fewer verification rows. Native timing/cache validation reaches 512K; the 1M ceiling is not retrieval-certified. See [the model card](docs/model_cards/MiniMax-M3.1-Flash.md) for measurements and accuracy evidence. |
| [Ling 3.3 Flash](docs/ling33_flash_plan.md) | KDA, compressed sparse attention, NVFP4 routed experts, thinking, tools, images and video | Four ranks with BF16 KV and scheduled DSpark decoding |
| GLM-5.3-Flash | KDA and DSA attention, mHC, FP8 and hybrid NVFP4 experts, resident loading, graph decode, prefix cache and MTP | The full model needs four Sparks for resident serving. Batched decode has an eight-row limit; MTP depths 2–3 use scalar graphs |
| Qwen3.8-Flash-Next | GDN, QSA, gated residuals, PLE n-gram embeddings, FP8, NVFP4 and AutoRound int4 (GPTQ g128) experts with the int8 g128 head, optional FP8 dense projections, graph decode, prefix cache and MTP | FP8 deployment templates use two or four nodes. Single-node NVFP4 serving maps the n-gram table from NVMe. Batched decode supports 64 rows, including sixteen slots at MTP depth 3 with scheduled verification disabled; default fixed-depth compaction reduces wide graphs within their numerical dispatch range, with scalar fallback when no physical family fits. Shared prefill continuation gives decode a turn between chunks, with early text admission enabled by default |
| GLM-4.7 | Paged GQA, partial RoPE, NVFP4 dense and expert weights, draft-layer requantization, graph decode, prefix cache and MTP | Four-node serving is measured. The engine supports up to 32 batched decode rows, including deeper MTP; the supplied default recipe uses depth 1 |
| GLM-5.3 (full) | MLA with decoupled RoPE and per-token DSA selection shared across layers, int4/int8 pack-quantized experts and attention, draft-layer requantization, graph decode, prefix cache and MTP | Four nodes at 99.3 GiB of weights per rank (48K bf16 / 96K fp8 latent cache at four slots); served 2026-09-12: T=1 51 ms/step, MTP 68–76 ms/pass at 1.8–2.0 tokens/pass, gsm8k 59/60, HumanEval 40/40. Batched decode up to sixteen rows (eight request slots at MTP depth 1, five at depth 2; the select in row groups of eight); packed experts and attention use tensor-core prefill from 128 rows; shorter prompts retain GEMV to preserve measured C1/MTP behavior |
| DeepSeek-V4.1-Flash | CED encoder/decoder, CSA2 sliding-window + compressed-KV attention with a two-level indexer, single-pass hyper-connections, Engram n-gram tables mapped from NVMe, the DSpark block draft (five drafts per pass), the MXFP4/FP8 checkpoint as shipped, graph decode, prefix cache and a bounded (SWA-replay) prefill | Four nodes at 72.94 GiB of weights per rank (128K context at two slots); served 2026-09-14: 76 ms/pass at 2.33 tokens/pass (32.5 ms/token), bounded prefill 1.6–2.4 ms/token, gsm8k 60/60, HumanEval 40/40, extract 30/30. `engine.prefill` chooses bounded (the default) or the exact 40-layer parity mode. Prefix caching is whole-block, so prompts shorter than 128 tokens are not cached yet |
| MiMo-V2.6-Flash | Hybrid sliding-window (128, sink-biased) / global GQA attention over 192/128-wide heads with partial RoPE, the fused pre-sharded fp8 qkv projection read in the checkpoint's chunk layout, MXFP4 routed experts without a shared expert, BF16 o_proj / head / eh_proj as 12-bit companions, one MTP draft layer, a per-layer-width paged K/V pool in BF16 or the fp8 row form, graph decode and prefix cache | Served 2026-09-22 on four nodes (50.06 GiB per rank at 128K: C1 71.0–84.4 tok/s at 23 ms/pass, cold prefill 1.83 / 7.42 / 36.6 s at 2K / 8K / 32K, HumanEval 151/164, GSM8K 294/300, extraction 100/100) and two nodes (97.2 GiB per rank with a 256K fp8 pool: C1 42–48 tok/s). The vision and audio encoders are not served; the sliding-window layers keep their full history in the paged cache (a 128-token ring is the recorded memory lever); the one-split prefill attention is the recorded prefill lever past 8K |
| Flint | Hybrid sliding-window (513, sink-biased, full-head RoPE) / full-attention (no RoPE) GQA over 128-wide heads with per-head q / k norms, BF16 projections and MLPs in their 12-bit decode form, the routed experts in the export's per-projection FP8 / NVFP4 formats (one decode kernel per pair form), the ungated BF16 shared expert, graph decode and the prefix cache | No draft head: the family serves at T=1 only. One, two or four nodes (the kv heads divide the world). See [the Flint plan](docs/flint_plan.md). |
| [Muse Glimmer 1.5 30B](docs/muse_glimmer_plan.md) | Meta NVFP4 and NVFP4A16 Hybrid with lossless BF12 vocabulary weights, gated GQA, DFlash2 and a two-bit draft screen | One, two or four ranks, text, tools, images and video |
| [NemoChonk Flash Preview](docs/nemochonk_plan.md) | Wide residuals, GDP, sparse MQA, shortcut MoE, adaptive MTP (up to three proposals on three ranks or seven on four) and Tekken v15 | Three or four ranks, text, tools and Pixtral |
| [NemoChonk Nano Preview](docs/nemochonk_nano_plan.md) | Native MXFP4 experts, MXFP8 projections, score-space routing and shortcut MTP | One, two or four ranks, text, tools and Pixtral |
| Inkling 2 Mini | A looped transformer: 24 layers of weights with layers 6 to 17 walked three times (48 visits a token), attention residuals over blocks of six in place of a residual stream, loop messages blended by low-rank controllers, GQA over 128-wide heads with a learned relative bias, a sink column and a gated output, short causal convolutions on four streams a visit, NVFP4 and MXFP8 routed experts under the checkpoint's activation recipe (`engine.activations`), BF16 projections in their 12-bit decode form, graph decode and the prefix cache | The bundled draft model and the vision tower are not served: plain decode, text only. One, two or four nodes (the kv heads divide the world). See [the Inkling 2 Mini plan](docs/inkling2_mini_plan.md). |
| DeepSeek-V4-Flash | 128-token sliding-window attention over one shared 512-wide latent with ratio-4 (64-head indexer, 512 entries per query) and ratio-128 compressed caches, two-pass hyper-connections over four streams, token-table routing on layers 0–2, MXFP4 routed experts with an FP8 shared expert, the DSpark block draft, graph decode, prefix cache, chunk-invariant prefill | Two or four nodes at the full 1M-token context (95.4 / 63.0 GiB per rank). The templates schedule the verify depth over the five-draft block; sampled requests draft greedily (`engine.mtp_draft`) and follow the schedule. Text only. |
| Dory1.0-4B | Looped normalized GPT (nGPT): a 16-layer input block, a 40-layer recurrent block walked twice with the input re-injected and the state re-normalized per loop, a 16-layer output block; every sublayer a slerp residual behind `justnorm`, sliding/full GQA (window 1024, two thetas) with the nGPT qk-norm after RoPE, NVFP4 W4A16 as shipped, a paged BF16 K/V pool (one plane per attention layer per loop), graph decode and prefix cache; no draft layer and one rank (the release refuses TP) | One Spark, resident (the 2.98 GiB image plus the pool: ≈ 56 GiB of planes at the full 256K pool under `per_loop`). The loop keys `engine.dory_loops` / `engine.dory_kv_cache` are opt-in overrides of the exact path |

World size comes from the configuration's node list. A single-node graph
world uses resident weights and identity collectives. A single-node run
without graph decode uses the eager streaming path. Memory planning at
startup checks whether the selected model and request capacity fit.

The text API supports streaming, tools, supported JSON schemas, reasoning
output, sampling controls, generated-token logprobs, stop strings and
multiple chat choices.
Prompt-token scoring remains pending; non-null `prompt_logprobs` requests
are rejected explicitly on both completion endpoints.
Unsupported fields are rejected by name. GLM-5.3-Flash, Qwen3.8-Flash-Next,
Qwen3.8-27B and MiniMax M3.1 Flash support PNG/JPEG/WebP image inputs with native vision encoders, journaled RGB
pixels, streaming and MTP. Image requests support prefix caching and
resumable prefill, and bypass grouped prefill; see
[image inputs](docs/vision.md). MiniMax also accepts native MP4/WebM video.
Audio inputs are unsupported.
Vision arithmetic now follows the CUDA BF16 eager reference, with fixed
full-encoder and isolated-operation gates. The
numerical investigation
records the reduction, bias, rotary, attention-layout and LayerNorm fixes,
with bitwise matching embeddings across the 30-case regression corpus.

## Original milestones

M0–M9 were completed for version 0.1.0. The
[v1 sign-off](docs/signoff_v1.md) records the measured workloads and
limitations, including the one-hour soak used for that release.

| milestone | delivered capability | validation |
|---|---|---|
| M0 — platform and transport | Memory, compute and RoCE probes; registered host memory consumed by the GPU | Dated platform measurements, two-lane bandwidth and NIC/GPU visibility checks |
| M1 — runtime | Arenas, streams, graphs, tracing and a synthetic model | Unit tests and synthetic eager/graph parity |
| M2 — KDA | Recurrent attention, convolution state, snapshots and head sharding | Host-reference, chunking, graph replay and reference-dump comparisons |
| M3 — DSA/MLA | Pooled sparse selection, latent caches, tail rings and paged state | Selection fuzzing, attention oracles, continuation and snapshot tests |
| M4 — assembled GLM | Config/binding validation, layer loading, full forward and reference tools | Synthetic and real-checkpoint layer/forward comparisons |
| M5 — tensor parallelism | Roster, CollectiveBus, sliced loading, resident images and transport regression tools | Loopback protocol tests, shard parity and four-node forward checks |
| M6 — generation and API | Decode sessions, tokenizer with bounded merge scans and optional word caching, templates, scheduler, journal, HTTP/SSE, sampling and constrained output | Host service tests, [tokenizer work bounds](docs/tokenization.md), template integer/replacement boundary tests, tokenizer/template goldens and fabric API checks |
| M7 — prefix cache | Pool-aligned snapshots, an earlier long-document cut for changed tails, shared cache blocks, deterministic lookup and LRU eviction; MTP lookahead identity | Cached/cold target and draft parity, continuation cleanup, small-arena retention and [recipe sizing](docs/prefix-cache.md). Cancellation retention has deterministic host fuzzing, shared-block/NVMe pressure coverage, real HTTP history replay on Qwen and four-node GLM, and matching fabric operation streams. Reuse still requires a valid matching cut; DSA transcript comparisons retain the [chunk-shape limitation](docs/numerics.md#greedy-transcripts-and-chunk-shape) |
| M8 — MTP | Transactional verification, rollback and on-device speculative steps | Greedy equality with plain decode, sampled-oracle comparisons and forced rejections |
| M9 — optimization and hardening | Kernel and collective optimizations, memory planning, failure handling and drift detection | Numerical regression checks, failure drills, fuzzing and the mixed-workload soak |

## Additional model work

The shared engine and loader interfaces support both additional families.
Their implementation and evaluation records are maintained separately:

- [Qwen architecture and port](docs/qwen38_flash_next_plan.md): tensor
  placement, GDN/QSA/GR/PLE operators, reference comparisons, sessions,
  tensor parallelism and serving.
- [Qwen optimization study](docs/qwen38_optimization_plan.md): measured
  decode and prefill changes, sampled drafting, and remaining experiments.
- [Qwen on one Spark](docs/qwen38_single_spark.md): NVFP4 experts, mapped
  n-gram storage, optional FP8 dense weights and measured quality.
- [GLM-4.7 architecture and port](docs/glm47_plan.md): modelopt NVFP4
  handling, GQA, draft preparation and serving validation.
- [Full GLM-5.3 architecture and port](docs/glm53_plan.md): the
  pack-quantized weight format, the DSA changes (RoPE, per-token
  selection, sharing), placement and cost, the gates and their status.
- [GLM-5.3 NVFP4 study](docs/nvfp4_plan.md): checkpoint composition,
  quantized kernels, numerical comparisons and optimization results.
- [DeepSeek-V4.1-Flash architecture and port](docs/deepseek_v41_flash_plan.md):
  the CED/CSA2/Engram/DSpark operators, the quantization decision (serve
  as shipped), the reference and torch cross-checks, the bounded prefill,
  the tokenizer and DSML tool grammar. [Flash-1214](docs/model_cards/DeepSeek-V4.1-Flash-1214.md)
  uses the same loader and kernels with a release-specific chat encoder
  and a four-node deployment.
- [MiMo-V2.6-Flash architecture and port](docs/mimo_v26_flash_plan.md):
  the hybrid SWA/GA attention with sinks, the pre-sharded fused projection,
  the MXFP4/fp8 checkpoint as shipped, the fp8 K/V form, the fixture
  ladder, the two defects met only on the real checkpoint.
- [Flint architecture and port](docs/flint_plan.md): the sink-attention
  kernels generalized to 128-wide heads with q / k norms and full-head RoPE,
  the MoE executor's per-projection FP8 / NVFP4 form, the one-rounding norm,
  the three-stage o200k tokenizer, the fixture ladder and the campaign.
- [Inkling 2 Mini architecture and port](docs/inkling2_mini_plan.md): the
  looped block stack with attention residuals, the per-visit K/V planes and
  convolution rings, the attention kernels with the relative bias and the
  sink column, the experts under both activation recipes, the typed-block
  reply dialect, the reference ladder and the open levers.

## Qwen NVFP4 expert prefill

Qwen NVFP4 experts use W4A16 by default. `DGPP_MOE_W4A4=1` opts into
W4A4 for eligible grouped prefills and reserves the quantized activation
buffers. The host reference supports both output formats. Decode retains
W4A16. Issue #68 tracks the paired static/dynamic-scale teacher-forced and
task-evaluation gate required before revisiting this default; passing
kernel tests or a single BFCL comparison does not complete that gate. The
PR #50 follow-up records the
regression coverage.

## Qwen FP8 vocabulary head

Compact serving logits now cover all six model families, including BF16 and
packed Qwen heads. The implementation keeps decode and MTP verification rows
and projects only prefill tails. The
validation record
documents memory savings, numerical error, real GLM-4.7 scoring, and the
unchanged strict cache and speculative-decoding contracts.

The NVFP4 deployment templates now select streaming MMA with
`engine.fp8_head: "mma"`. Matched real-checkpoint teacher-forced comparisons
passed on one and two Sparks, including the native eight-row recipe boundaries,
the sixteen-row deeper-MTP envelope and the factor-2 YaRN recipe. The
numerical record
retains per-case results, exact repeat controls, short-prefill coverage and
serving checks. Configurations that omit the setting retain GEMV.

Plain FP8 prefills compute only their final vocabulary row while preserving
the full chunk's kernel selection and accumulation order. The
prefill-head follow-up
covers the GEMV/tensor-core boundary and the full-head comparison switch.

The earlier Release-build ABBA workload measured 11.26% higher C4/MTP3
throughput with C1 effectively unchanged; its
results and transcript limits
remain historical performance evidence. The numerical campaign does not
establish broad model-quality equivalence or long-context retrieval quality.

## Remaining work

The [Docker cross-build](docs/cross-compiling.md) provides x86-to-ARM64/GB10
compilation and install staging. Its validation record
tracks host checks separately from target execution on idle Spark hardware.
Compiler versions are printed at build time. The follow-up based on upstream
`c5a6913` passed the two-Spark API and operation-stream checks recorded there;
four-node and full-suite hardware coverage remain separate gates.

Eager and graph serving share resumable prefill and mixed execution across
all eight layer executors, including Qwen35 with DFlash. Automatic budgets
select the aligned native work limit; explicit smaller budgets retain their
decode-interruption bound. Early text admission resolves from the execution
contract and is enabled with automatic budgets on every serving family.
Queued readers share physical rows with decoder verification. Request-owned
continuations, snapshots, draft state and compact graph mappings use common
components described in [continuous batching](docs/continuous-batching.md).

[PR #112](https://github.com/HawkBearPig/dgpp/pull/112) tracks consolidation
throughput, cache lifecycle checks and numerical output differences. It compares against the pre-consolidation master, which already
includes earlier admission work. The earlier admission investigation is in
[PR #105](https://github.com/HawkBearPig/dgpp/pull/105). Larger automatic chunks trade
longer decode pauses for fewer layer walks; explicit deployed budgets remain
unchanged. Prefix entries are process-local, and grow-on-demand admission
ends the youngest request when the pool is exhausted; it does not preempt
and recompute it.

The Qwen expert prefill investigation
tested smaller tiles, compact grids and persistent blocks without finding a
production improvement. Those variants remain in a standalone benchmark;
serving kernels are unchanged. The
full-GLM packed prefill implementation
adds int4/int8 tensor-core tiles, FP64 arithmetic checks and prefill likelihood
scoring. Qwen QSA tile reuse
then reduces measured cold TP2 prefill time by 8–14%, preserving the existing
partial arithmetic and decode kernels. The
QSA warp-prefill kernel
now handles larger prefills with tolerance-based comparison against the
one-, three- and eight-split references, including model-level dispatch checks. The
long-context QSA selector
uses exact radix selection above 2048 pools, retaining the score arithmetic,
tie order and workspace. QSA scoring storage follows the per-request context
rather than the shared pool (2026-09-28), and no decode row is staged past the
positional ceiling. Prefill scoring launches follow the visible history, and
rows that select every pool bypass scoring and sorting. This shared Qwen path
has NVFP4 coverage with BF16 and FP8 dense projections; a bounded decode-grid
experiment was rejected after regressions on wider batches.
Long prefills now reuse key loads across query pairs and merge partition
candidates in the existing workspace. The [Qwen4 measurements](docs/model_cards/Qwen4-35B-A3B-FP8.md#measurements)
cover one and two Sparks through 512K tokens.

Group admission is bitwise the prefills alone (2026-09-28:
cuts only where a snapshot can stand, the prefill head over the mirrored rows).
Grouped Qwen continuation and
GLM-Flash row expansion are the next targets in the
[performance plan](docs/performance_improvement_plan.md#10-next-priorities-after-the-first-delivery).

The metrics endpoints expose existing engine-lifetime MTP verification counters
under `scheduler.spec_decode`, including separate round and draft-token totals
and per-position attempts and accepts, including sampled exact-fallback
acceptance. See the
[metrics contract](docs/openai-compatibility.md#speculative-decoding-counters).

Sampled MTP now preserves the drafts each request verified before settling
another request's fallback. Live observer-based oracle checks cover grouped
and staggered admission, reused slots, final transcripts and counters, with
pipelining enabled and disabled.
Reduced-depth fallbacks use the scheduled replay's width for RNG accounting
and the final sample. Scalar and batched oracle checks cover both token
and block verification at one draft within a maximum-depth-three graph.

Other work includes request-level observability, additional API fields,
silent-node-loss detection, wider batching for GLM-5.3-Flash, arbitrary
slot subsets for oversized batches, and
model-specific performance experiments. See
[next steps](docs/next_steps.md) for the scope and validation needed for
each. Failover, data-parallel routing, cross-instance prefix sharing, additional
vision backends and audio execution remain future work.

The DeepSeek inference study
adds payload-dependent graph consumer widths and uses 4,096-token
bounded-prefill chunks. It records matched serving measurements and rejected
receive-cache, verification-depth and scheduling-policy experiments; weight and KV precision are unchanged.

## Validation for further changes

Run a full build before the relevant test suites. Kernel and state changes
need reference oracles and the applicable session/graph comparisons;
multi-rank changes also need fabric checks with matching operation streams.
Greedy MTP must match plain decode. Numerical changes across builds are
evaluated by logit margins and teacher-forced loss as described in
[numerics](docs/numerics.md).

Record benchmark conditions, commands, revisions and results with each
measurement. [Testing](docs/testing.md), [operations](docs/operations.md)
and [the benchmark procedures](docs/benchmarks.md) describe the available
checks. Proposed performance targets remain estimates until measured.

## Decode batch observability

Implemented graph launch, verification-row and padding counters with a capacity
histogram and retained last-launch shape in the JSON metrics snapshot. Host
contract tests, the native Spark suite and live two-rank metrics/API checks
passed; the physical four-node and unavailable checkpoint cases remain
untested.
