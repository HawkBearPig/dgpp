# Ling 3.3 Flash NVFP4 implementation record

## 2026-12-29 — checkpoint and plan

Target [Xylolabs/Ling-3.3-flash-NVFP4](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4/tree/9a343b5141d6b432f25f52dc97b1983a8b080189)
at `9a343b5141d6b432f25f52dc97b1983a8b080189`. The reference is
`modeling_bailing_moe_v3_3.py` from the same snapshot. Use the supplied
`tokenizer.json`, `chat_template.jinja` and `generation_config.json`.
The DSpark directory contains configuration for a separate download.
There are no bundled next-token prediction layers. Initial validation used plain decoding.

The index agrees with all 419,587 tensor headers. The weights occupy
341,745,538,528 bytes before file headers. The routed experts alone rule
out resident inference on either one or two 123 GiB nodes.

| Payload | Bytes |
|---|---:|
| Routed packed E2M1 | 273,804,165,120 |
| Routed E4M3 scales, groups of 16 | 34,225,520,640 |
| Routed FP32 scales | 835,584 |
| Other text BF16 | 32,809,690,368 |
| Other text FP32 | 2,219,776 |
| Vision BF16 | 903,107,040 |

The closest implementation is GLM-5.3-Flash. The 72 layers repeat seven
Kimi Delta Attention (KDA) layers and one compressed sparse attention
(CSA) layer. Check the direct KDA gate projections, safe decay, causal
convolution and recurrent state. CSA needs interleaved rotary positions,
a head gate and a weighted index pooling four positions at a time.
The first four MLPs are dense. Each remaining MLP combines one shared
expert with eight of 512 routed experts, selected by grouped sigmoid
scores with correction bias. Check clipping on both branches in the
final eight layers. Preserve the native weight formats and the untied
embedding and output head.

| Nodes | Placement | Minimum text GiB per rank | Candidate KV tokens / slots | Constraint |
|---:|---|---:|---|---|
| 1 | All weights | 317.43 | — | Exceeds memory before state |
| 2 | Even split | 158.71 | — | Exceeds memory before state |
| 4 | Tensor parallel | 79.36 | 131072 / 8 | Check replication, scratch and recurrent snapshots at boot |

TP4 gives 16 attention heads, 320 expert intermediate channels and
2,560 dense intermediate channels per rank. The expert slices align
with the 16-element scale groups. Use BF16 KV. Verify actual peak
placement and admission with the server before treating these candidate
settings as supported.

## Validation plan

* Check the serialized forward against an independent reference, including
  routed scales and TP offsets. Compare recurrent and attention state after
  splitting a prompt and after resuming from a snapshot.
* Match token IDs and rendered turns against the pinned Bailing template,
  including thinking on and off, tools and reordered results. Both 156892
  and 156895 end generation. Verify unsupported input types fail explicitly.
* Check the template, resolve the shared cache on each rank, and run the
  eager and graph paths on an idle fabric. Check operation streams on
  teardown. Keep generated records out of the checkout's tracked files.
* Establish correctness before measuring decode and cold prefill. Check
  weight traffic, state and cache reads, MoE padding, reductions, graph
  capture and load costs with the [optimization guide](model_optimization.md).

## 2026-12-29 — implementation and placement

The loader checks `bailing_moe_v3_vl` and ModelOpt `W4A16_NVFP4`. Each
byte holds the even E2M1 code in its low nibble. For each group of 16,
the reconstructed weight is the code times the E4M3 group scale times
`weight_scale_2`. The resident loader takes the reciprocal of that last
factor because the shared kernel divides by the global scale. The input
scale is validated as metadata. Activations stay BF16.

Each rank stores a quarter of every routed projection, including the
corresponding scale columns on the down projection. The ranks replicate
the embedding, router, low-rank query and KV projections, indexer and
vision tower. They split the output vocabulary. The loader interleaves
each local key matrix with its transposed value matrix for the shared
latent-attention kernels. It writes one resident image per rank with
73 independently reusable records. The final record contains the
embedding, norm and head.

The four-node deployment uses both RoCE links on each GB10. All four
ranks resolved the same 318.3 GiB snapshot. The tightest initial host
had 117.9 GiB available. The measured checkpoint geometry fits the full
1,048,576-position pool, up from the conservative 131,072-position
initial plan. This is a shared capacity. Individual prompts also need
space for generated tokens.

| Original rank allocation at eight slots and a 2,048-row prefill chunk | GiB |
|---|---:|
| Text weights | 80.71 |
| Checkpoint staging | 1.50 |
| Nine CSA layers, including pooled keys and shared position metadata | 10.70 |
| KDA scratch, request states, snapshots and transformer scratch | 1.66 |
| Routed experts, session and engine scratch | 0.46 |
| Vision weights, projection and workspace | 1.14 |
| 31 prefix snapshots | 1.97 |
| Subtotal with checkpoint matrices and pinned buffers | 98.15 |
| Lossless BF12 copies for KDA decode | 4.64 |
| Planned total for the original four-node control without a drafter | 102.79 |
| Driver page records in addition | 1.39 |

The total comes from the planner before rounding components. Rank zero
had 14.04 GiB available when the server began listening. The four-way
split uses 86,662,209,808 bytes of text weights per rank, including
replication and alignment. The 63 recurrent layers maintain separate
state per live slot. A compressed attention layer keeps a 512-channel
latent vector and 64 rotary channels per token, then adds a 128-channel
pooled index key every four tokens. The incomplete final group remains
visible. With 512 retained groups, the first selection that can discard
a complete group occurs at 2,052 visible positions.

## Numerical and request checks

The reduced, serialized checkpoint exercises dense, routed, recurrent
and compressed attention layers. Run the independent full-sequence
reference, graph replay, grouped routing, tensor slicing and prompt tests
with the repository's CI build.

```bash
ctest --test-dir build-ci -j 1 -R '^(ling33_.*|shared_prefill_test|qwen_vision_test)$' --output-on-failure
```

The NumPy reference reads packed weights directly and recomputes the
sequence with the greedy token appended. On GB10, the worst row relative
L2 errors were 0.00506, 0.00802 and 0.00818 at the three layer outputs,
0.00951 at the prefill logits and 0.00664 at the next decode logits
(rounded up). Both paths selected token 196. The test bounds each row
at 0.02. Keep the separate 512-expert router test because the reduced
fixture has fewer experts. It checks both sides of the 16-row dispatch
boundary. Splitting short prompts originally changed projection rounding.
Using the same tensor-core path across short chunks restored replay
agreement.

The prompt fixture checks seven Hugging Face renders and token sequences,
including parallel calls, duplicate IDs, reordered results and reasoning
history. Inline media checks cover the minimum still canvas, MP4 and
WebM timestamp text, and padding the last temporal pair. The shared
Qwen3-VL encoder uses Ling's CLIP constants, BF16 interpolation products
and external GELU projector. The projected rows matched the BF16 CUDA
PyTorch reference bit for bit on 64×96 and 160×224 RGB ramps and a 96×64
video pair. The existing Qwen FP8 checkpoint also matched on the smaller ramp. CPU BF16
matmul rounded differently from the first patch projection onward, so
the CUDA comparison is the precision check. For a processed Ling video
pair, give `qwen_vision_check` two consecutive RGB frames and use the
same file with `tools/qwen_vision_reference.py --rgb`.

## Optimization checks before a campaign

The controls below are engineering checks. Published serving rows require
the isolated procedure in [Benchmarks](benchmarks.md#workload-and-timing).

* **Weight reads.** A local two-layer probe used rank zero's real layers
  4 and 7 with the original embeddings and no collectives. It compared
  the checkpoint matrices with lossless BF12 copies of the merged KDA
  Q/K/V/beta matrix and the f, g and o projections. With 64, 4,096 and
  32,768 prior positions, the KDA stage fell from 507–521 to 449–451 µs
  for one row and from 565–581 to 510–517 µs for eight rows. Hidden
  checksums agreed. The extra copies cost 4.64 GiB per rank, bringing
  the plan to 102.79 GiB plus 1.39 GiB for the driver. The BF16
  originals remain available to large prefill products. Packing the
  small shared MLP as well added about 37 µs per layer and was dropped.
* **Serving control.** Saving roughly 60 µs on each of 63 layers could
  recover about 3.8 ms per pass before communication and scheduling.
  Compare the same release with `engine.bf16_weights` set to
  `checkpoint` and `bf12+bf16`, holding the pool, graph, prompt order,
  sampling and concurrency fixed. Require identical greedy choices and
  a repeatable decode improvement above 3% without a cold-prefill
  regression to prefer the extra storage.
* **Expert padding.** At 2,048 prefill rows the two local routed stages
  took roughly 11–12 ms each. Moving to GPU segment tiles of 16 or 64
  rows did not consistently help. At 2,048 rows the trial took roughly
  12–14 ms. Keep the existing dispatch.
* **State, attention and fusion.** Preserve FP32 KDA state and BF16
  convolution history. The merged KDA input saves separate hidden reads.
  CSA stores one weighted key per four tokens. Score only complete
  groups and bypass ranking when all are visible. Run long prompts that
  cross both the 2,048-row chunk and the 2,052-token selection boundary.
* **I/O and speculation.** The entire native checkpoint fits TP4.
  No expert fetches from the source shards are required while serving.
  The [DSpark deployment](model_cards/Ling-3.3-flash.md#speculative-decoding)
  runs on four ranks with the separate BF16 MLA checkpoint.

## 2026-12-29 — four-Spark validation

The control used the release build from the local port on
`327227c42a1ff9b4cd34273076c235a787528720`. All ranks ran the same binary
with SHA-256 `a95fd16891ec7a2455b85dc151857a89f1561fd268faad1833d7589b9abe5d74`.
The reference run used eager decoding and checkpoint weights. The second
run enabled CUDA graphs. The third enabled the lossless copies as well.
Each captured variant recorded 145 collectives, including sampling.

The three runs agreed on the assistant messages and usage of all 23
greedy requests after excluding generated tool call IDs. They covered
English and Chinese, arithmetic, code, eight concurrent requests, a
strict named function and its result, reasoning, images, MP4 and WebM.
A 4,460-token recall request returned the same answer cold, with 4,452
cached tokens and with the prefix cache disabled.

The graph runs compared the two weight settings on the same prose and
code prompts, twice each at one and eight requests, with 48 output tokens.
All responses and completion counts agreed. The lossless copies cleared
the 3% decode threshold in both repetitions at both concurrencies.
Median cold prefill changed by less than 1% at both the 512- and
4,096-token targets. The cold probes reported zero cached tokens.
The template therefore enables `bf12+bf16`. The loader packed 252
matrices per rank. The extra copies are built from the resident image
at startup and leave its format unchanged.

The deployed template recovered the unique two-word phrase from a
33,074-token inventory log cold and on replay with 33,066 cached tokens.
This checks retrieval at that length. The 1,048,576-position limit is
the allocated pool and model ceiling. Retrieval at that ceiling remains
untested.

The HTTP checks covered streaming, stop strings, two choices, token
bias and usage reporting. After normal completion and after cancellation,
exact replays, shortened histories and follow-up turns matched fresh
requests. Editing the prompt produced a cold run.

The image checks covered concurrent uploads and images on both sides of
a prefill cut. Replacing a red image with blue pixels of the same size
changed the answer and invalidated the cached image. In an 8,506-token
video prompt, changing only the last two temporal pairs kept the
6,144-token snapshot inside the unchanged second pair. The answer
changed from blue to green. A streaming continuation of the original
clip recovered blue. The video check also exercised odd sample counts,
mixed image and video input and malformed clips.

Run the media checks against a local server on port 18080 with
`python3 scripts/vision_api_check.py` and
`python3 scripts/minimax_video_api_check.py --output "$OUTPUT"`, setting
`OUTPUT` to a temporary JSON file. Both use direct answers for Ling.
The separate reasoning check verifies that the server returns reasoning
tokens when enabled.

Each deployment ran alone on the four nodes. Every rank reported zero
process swap before and after each run. All four operation streams
matched at each shutdown. The cluster was idle before and after the checks.

## 2026-12-29 — decode and prefill tuning

### Arithmetic and dispatch

* **KDA prefill.** All 128 value rows of a head use the same normalized
  queries, keys, decay and beta. The new kernel forms them once in FP32
  in 256-token tiles with the original 16-lane reduction tree and fused
  multiply-add order. The tile uses 6,307,840 bytes of existing GEMM
  scratch. This path handles contiguous direct-gate prefills of at least
  16 tokens with 16 local heads and 128 by 128 state. Snapshots,
  request-indexed decode and other layouts retain the prior kernel.
  A seeded live-state test compares every BF16 output and every FP32
  state bit after lengths 1, 15, 16, 255, 256, 257 and 513.
* **Sparse attention.** With 512 four-token pools retained, every key
  through position 2,050 is visible. The selector writes the ordered IDs,
  tail and padding directly. It skips the unused index query while keeping
  the compressed keys and unfinished pool current. The device checks the
  cutoff on every graph replay. A single longer row needs the normal
  projection for its batch. The reduced graph fixture crosses the same
  boundary with two pools and checks every step against eager execution.
* **Layer boundaries.** The next normalization now includes the residual
  addition. For up to 32 rows, one unsplit matrix product handles
  adjacent gate and up weights. Both BF16 activation roundings remain.
  Decode folds the eight routed contributions in order and rounds the
  sum before adding the shared expert. Prefill fuses the last two
  operations. Tests compare both to the unfused kernels with padding
  and a finite clamp. With prefetch enabled, decode reads up to 5 MiB
  of gate and up weights and 6 MiB of the next attention input projection
  alongside the respective TP reductions. The prefetcher reads the
  same weight representation as the consumer.

### Sensitivity to rounding

A separate diagnostic ran the 72-layer checkpoint in eager mode on four
ranks. It used greedy, uncached completions of nine tokens each, with
24 prefixes from the prose, math, code and chat corpora at lengths from
16 through 1,023. Each comparison joined the four 39,296-column
vocabulary shards. The prefill probe projected the last 16 hidden rows
of each prompt. The decode probe used the actual step logits up to
the first divergence, including the step that produced it. Generated
token counts cover all nine tokens, including downstream effects.
KL(reference ‖ trial) uses FP64 log-softmax and is reported in nats.

The original Ling forward with generic KDA and the first optimized
forward shared the selector implementation in the diagnostic. All
90,537,984 sampled FP32 values matched bit for bit across 384 prefill
and 192 decode rows. A fresh capture with the combined optimizations
also reproduced those values and all 24 answers. The service comparison
separately checked the two complete binaries. These tests measure
agreement with the original model. They leave task accuracy unscored.

| Experiment vs first optimized forward | Phase | Top choice changed / aligned positions | Mean KL | p99 KL | Maximum KL | Largest absolute logit change |
|---|---|---:|---:|---:|---:|---:|
| BF16 normalized Q, K and decay | Prefill | 21 / 384 | 0.0213433 | 0.144160 | 0.642322 | 7.78060 |
| BF16 normalized Q, K and decay | Decode | 8 / 153 | 0.0128006 | 0.109709 | 0.156574 | 6.41703 |
| Split-K for eligible small projections | Prefill | 16 / 384 | 0.0148651 | 0.184544 | 0.396417 | 4.95028 |
| Split-K for eligible small projections | Decode | 6 / 164 | 0.0142306 | 0.132362 | 0.242334 | 5.81851 |

Rounding the prepared terms changed 9 of 24 completions and 39 of 216
generated token IDs. Split-K changed 6 of 24 completions and 33 of
216 generated IDs. Its prefill differences all occurred on prompts
of at most 32 tokens, the small-matrix dispatch limit. The engine
retains FP32 prepared terms and unsplit matrix products.

The first BF16 trial at length 257 crossed two diagnostic modes when
the scheduler split the prompt at 256. A separate boot repeated that
prompt with the same probe executable. The three other modes reproduced
their original scores bit for bit. Only the missing single-pass BF16
sample entered the comparison. GPU Lab independently checked mean, p99
and maximum KL and the top choices on the saved distributions.

On the reduced three-layer model, the same two changes had mean prefill
KL of 5.02e-6 and 4.94e-8, respectively. Split-K changed no top choices
on that fixture. The full checkpoint exposed larger deviations.

### Follow-up measurements

A separate rank-zero CUDA graph trace of the first accepted build
isolated kernels by active name. With one client, matrix-vector kernels
alone occupied 27.26 ms of a 45.14 ms step. With eight clients they
occupied 30.24 ms of a 77.25 ms step, and the two routed FP4 kernels
occupied another 30.54 ms. Mixed intervals were 6.01 and 7.05 ms.
These figures cover 45 complete decode intervals per batch width.
Profiling changes timing.

The 4K probe spent 980 ms with only the grouped FP4 kernel active,
442 ms in bulk collectives, 261 ms in router dot products and 181 ms
in ordered accumulation over a 3,038 ms trace. That motivated two
additional changes.

* **Weight traffic.** A rank-zero CUDA event sweep used the actual
  sharded checkpoint matrices and seeded BF16 activations. Rotating
  through at least 96 MiB of raw weights limited cache reuse. All
  tested companion products matched the BF16 control bit for bit at
  one and eight rows. For one row, packing the vocabulary projection
  cut the median from 1,394 to 1,027 µs. Packing a dense gate/up pair
  cut it from 187 to 148 µs. Packing a shared expert pair increased it
  from 28 to 41 µs. The new companions cover the output head, the four
  dense gate/up pairs and both input and output projections in the nine
  sparse layers. Shared experts retain BF16. Decode prefetches up to
  3 MiB of the KDA output projection alongside convolution, recurrence
  and normalization.
* **Routed experts.** For the 4,096-wide, 512-expert grouped sigmoid
  router, the warp kernel sweeps eight-token bands with the original
  FP32 multiply-add sequence and reduction order per lane. At 2,048
  rows, the 8-by-4 warp tile took 1.01 ms versus 1.93 ms for the former
  tiled dispatch in a separate seeded test. For pure prefill, the ordered
  accumulation kernel rounds the routed sum and adds the shared
  branch. This saves 64 MiB of FP32 writes and reads
  per 2,048-row layer. Mixed prefill retains the separate addition.

The extra copies increase planned memory by 1.08 GiB per rank. Rank
zero packed 275 matrices into 5.00 GiB, up from 252 in 4.45 GiB.
The device plan grew from 99.12 to 99.69 GiB and pinned memory from
3.67 to 4.18 GiB. The total grew from 102.79 to 103.87 GiB, plus
driver page records of 1.40 GiB compared with 1.39 GiB originally.

All seven release checks and all 21 selected CI checks passed. They
cover the Ling loader, forward pass, graph replay, independent numerical
references, shared prefill, GLM and Qwen routing and attention. In a
separate copy of the performance evidence, GPU Lab rejected an altered
answer, a missing measurement and a slowed cached replay. Each control
preserved the accepted report.

### Scoped paired service comparison

The engineering suite used the original four-node deployment without a drafter,
with graph decode, eight slots, greedy generation, BF16 KV and the existing
lossless KDA weight copies. The four GB10 ranks used driver 580.173.02,
CUDA 13.0.88 and dual RoCE. The checkpoint and tokenizer used revision
`9a343b5141d6b432f25f52dc97b1983a8b080189` throughout.
Each arm booted a fresh, isolated loopback service in the order reference,
candidate, candidate, reference. All four boots matched the same frozen
54 completions, 2,372 generated token IDs, rendered answers, prompt
hashes, usage and finish conditions. All ranks reported zero process
swap, matching binary hashes before and after, and identical operation
streams. A 32-token warmup, a prose C8 burst of eight tokens per client
and one 64-token load warmup preceded the measurements.

The input snapshot was the working copy at `327227c42a1f` including
local Ling changes. The release executable SHA-256 hashes were
`a95fd16891ec7a2455b85dc151857a89f1561fd268faad1833d7589b9abe5d74` (reference) and
`cc73f3e4f5248d2939ace01c82a712b124e154c3ca75107abf0a92a223e337ca` (candidate).
The GPU Lab suite fingerprint was
`16bcd77082b4ba3d2b3deb4a3c956519b4f9aae6dd26f924c33a57dd72583ece`.
The goal required at least 1% gain on each target in each pair.
The other metrics had a 4% regression budget. The reference drift
limit was 5%. The verdict was
**improved**. The previous best was the first accepted build
`5db08337d9c68ac5c264d7614b0a1978624e0e23daafda75b2b2913eeedb1ce1`.
It gained 6.08–8.53% on the four decode targets and cut cold prefill by
5.66% and 8.16%. GPU Lab required the combined build to beat that
accepted result on all six targets in both fresh pairs. The smallest
additional target gain was 1.19% on `prose8.tokens_per_s`. The smallest
protected gain was 0.64% on `replay1.wall_per_s`. The largest absolute
change between the two reference boots was 1.02% on `code1.wall_per_s`.

#### Decode targets

The prose and code cases used two 48-token completions per client. Each
repetition recorded 47 decode steps and exactly 47 rows per client.
The rate is aggregate decode tokens divided by engine decode seconds.
The tables report arm medians, the gain versus the original server and
the additional gain versus the previous accepted measurement. GPU Lab
checks both relative gains and absolute limits. The last column gives
the weakest incremental result. A positive gain means improvement.

| Workload | Reference (tokens/s) | Candidate (tokens/s) | Gain vs original | Gain vs prior best | Weakest vs prior best |
|---|---:|---:|---:|---:|---:|
| Prose C1 | 20.7070 | 22.9131 | +10.65% | +1.85% | +1.47% |
| Code C1 | 20.6663 | 22.8602 | +10.62% | +1.81% | +1.47% |
| Prose C8 | 99.1555 | 106.6140 | +7.52% | +1.33% | +1.19% |
| Code C8 | 102.7436 | 110.9532 | +7.99% | +1.67% | +1.34% |

#### Cold prefill targets

The two distinct seed-7 probes per target computed 528 and 511 tokens,
then 4,098 and 4,071 tokens. Each produced one token with zero cache hits.
The cold metric is engine prefill time.

| Workload | Reference (s) | Candidate (s) | Gain vs original | Gain vs prior best | Weakest vs prior best |
|---|---:|---:|---:|---:|---:|
| 512 target | 0.6273 | 0.5674 | +9.55% | +3.43% | +3.31% |
| 4,096 target | 3.3779 | 2.9407 | +12.94% | +4.34% | +4.18% |

#### Protected decode cases

Prose at C2 and C4 used the same output cap. The long prompt and replay
each generated 32 tokens once per arm.

| Workload | Reference (tokens/s) | Candidate (tokens/s) | Gain vs original | Gain vs prior best | Weakest vs prior best |
|---|---:|---:|---:|---:|---:|
| Prose C2 | 36.9070 | 40.4537 | +9.61% | +1.83% | +1.47% |
| Prose C4 | 61.9757 | 67.5026 | +8.92% | +1.32% | +1.09% |
| 4,241 prompt tokens C1 | 20.0720 | 21.6802 | +8.01% | +1.81% | +1.50% |
| 4,233 cached tokens C1 | 20.1725 | 21.7938 | +8.04% | +1.85% | +1.52% |

#### Service-level metrics

Wall rates include queueing and prompt processing. Cold request times
include the first output token.

| Workload | Reference (tokens/s) | Candidate (tokens/s) | Gain vs original | Gain vs prior best | Weakest vs prior best |
|---|---:|---:|---:|---:|---:|
| Prose C1 | 19.1281 | 21.0664 | +10.13% | +2.01% | +1.62% |
| Code C1 | 18.9267 | 20.7547 | +9.66% | +1.30% | +1.25% |
| Prose C8 | 82.3107 | 87.9625 | +6.87% | +1.27% | +1.12% |
| Code C8 | 83.6931 | 89.7566 | +7.25% | +1.53% | +1.23% |
| Prose C2 | 33.3093 | 36.2765 | +8.91% | +1.79% | +1.47% |
| Prose C4 | 54.0143 | 58.4488 | +8.21% | +1.51% | +1.49% |
| 4,241 prompt tokens C1 | 6.3079 | 7.0668 | +12.03% | +3.63% | +3.31% |
| 4,233 cached tokens C1 | 19.4328 | 20.8638 | +7.36% | +1.51% | +0.64% |

| Workload | Reference (s) | Candidate (s) | Gain vs original | Gain vs prior best | Weakest vs prior best |
|---|---:|---:|---:|---:|---:|
| 512 target | 0.6451 | 0.5891 | +8.68% | +2.74% | +2.07% |
| 4,096 target | 3.3987 | 2.9699 | +12.62% | +4.15% | +4.14% |

#### Startup sensitivity

A separate pair of boots omitted the warmup burst. With matching
per-slot prompt lengths, the original and combined servers agreed on
all 18 requests and all 864 generated tokens. The first C8 burst used
32 prefill tokens per slot per tick. The repeat used 256, and all
eight answers changed on both servers. Across two boots of the original
server with different slot orders, four of the eight first-burst answers
differed. The steady-state cases all agreed. Comparisons across schedules
need their own controls.

These short engineering cases measure the combined changes. The
[four-node DSpark campaign](benchmarks.md#ling-33-flash-dspark) covers
serving and context timing through 512K. Individual contributions,
million-token inference, media throughput and sampled decoding remain
unmeasured.
