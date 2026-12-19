# NemoChonk Flash Preview on four GB10 nodes

The [four-rank template](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json)
serves text and images from [Mistral's consolidated checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
It reads the 13 shards, `tekken.json` and `params.json` directly. Use a
local NVMe resident cache on each node. The target, Pixtral encoder
and draft have independent caches so a plain launch can reuse the target
and encoder.

```sh
cfg=deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json
scripts/dgpp-cluster doctor --config "$cfg"
scripts/dgpp-cluster up --config "$cfg"
```

The checkpoint takes 240.5 GiB across the cluster. Replication and
partitioning give each rank 61.06 GiB of target weights and 1.56 GiB for
the optional draft, plus 3.16 GiB for Pixtral. Allow 66 GiB per rank on
local disk. The 1,048,576-token pool is shared by eight slots.
Each cached token occupies 528 bytes of K/V and 132 bytes of index data
per sparse layer, with 12 target layers and one additional draft layer.
The 40 recurrent layers also keep fixed-size state per active slot and
verification row. Budget separately for prefix snapshots, workspaces,
graph storage and staging. Check the memory plan on the intended nodes.

The four-rank template sets `engine.bulk_pace_gbps` to 28 Gb/s per queue pair
for prefill on the two-rail GB10 cluster. On a different fabric, omit
the override to derive the rate from the port speed and topology.
The initial prefill budget is 1,024 tokens. With no active decode the
template allows chunks of 4,096 tokens. Set `engine.prefill_chunk_tokens`
and `engine.prefill_idle_floor_tokens` together to use a smaller chunk.
The supported sizes are 1,024, 2,048, 3,072 and 4,096.

## Numerical behavior

The [reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
uses a BF16 backbone for Flash. The routed experts use the checkpoint's
packed E2M1 codes and one E8M0 scale per 32 values. Both routed products
use E4M3 activations with dynamic per-32 E8M0 scales and FP32 accumulation.
The GDP state uses FP32. Sparse attention uses BF16 queries, a native
FP8 indexer and an FP8 K/V cache with independent power-of-two scales
for each half of each key and value. BF16 attention products use the
expanded values, with FP32 softmax and accumulation. The output projection
produces FP32 logits. No additional quantization is required.

The template keeps the original BF16 matrices for prefill and enables
`bf12+bf16` for decode. This is a second, lossless representation. Each
row stores its sign and mantissa bits, an exponent window, and any
outliers needed to recover the original BF16 bits. The routed experts
stay in MXFP4. The draft uses the same FP8 cache as the target, following
the reference server's global cache setting.

## Speculative decoding

The template proposes up to three tokens in sequence. The first uses
the target's normalized hidden state and the next token's embedding.
Each later proposal uses the preceding draft's normalized hidden state.
The target checks the proposals in one pass. With greedy sampling the
engine keeps the matching prefix and emits the target's correction or
bonus token. A pass can deliver one to four tokens per request.

For greedy decoding the scheduler chooses how many proposals to check
for each request. It uses the draft probabilities, recent throughput and
remaining token budgets. Weak prefixes can also shorten the next chain
to two proposals. A stronger prefix can restore the third.

For sampled requests, the template sets `engine.mtp_draft` to `sampled`
and `engine.mtp_draft_temperature` to `0.85`. The draft draws at 85% of
the request temperature. The target uses the requested temperature and
the verifier corrects for the difference between the two distributions.
This setting favors small batches. A full batch or a math-heavy workload
can benefit from setting the multiplier to `1.0`.

With `engine.mtp_verify` set to `block`, the verifier decides the accepted
prefix jointly. Set it to `token` for sequential probability ratio tests.

The template enables `engine.mtp_schedule_drawn`. The scheduler uses
acceptance counts from the request's completed passes to choose how many
sampled proposals to verify. Using the current draw's probability to
decide whether to check it would bias the result. Set the option to
`false` to verify the whole available chain for sampled requests.

To use a fixed depth, set `engine.mtp_schedule` and
`engine.mtp_schedule_per_request` to `false` and choose the depth with
`engine.mtp_depth`.

The template sets `engine.draft_head` to `screen`. Each rank builds a
2-bit search index of its output weights at load time, adding about
0.09 GiB per rank. The search uses BF16 activations and FP32 accumulation.
With `engine.draft_head_blocks` set to 16, the draft rescores at most
2,048 of the rank's 65,536 tokens with the original BF16 weights. Set
`engine.draft_head` to `exact` for full draft scoring.

The shortlist can change proposals and acceptance. Target verification
always scores the full vocabulary. Greedy decoding keeps the target's
choices. Sampling uses the probabilities of the actual proposals, so
a different shortlist can change a fixed seed's transcript while
preserving the target distribution.

## Requests

Use an optional system message followed by alternating user and assistant
messages. End with a user message or tool result. Set `reasoning_effort` to
`low`, `high` or `max`. The default follows the model card (`high`).
The reference server README uses `low`, so set it explicitly for comparisons.
The sampling defaults are temperature 1, top-p 1 and min-p 0.005. Set
temperature to zero for greedy validation.

Use `/v1/chat/completions` for function tools, including named, required
and automatic tool choice, parallel calls and structured arguments. Keep
tool results in call order. A user message can interleave text with inline
PNG, JPEG or WebP images. Follow the [image API](../vision.md) for the
data URI format. Pixtral supports up to 3,025 visual tokens per image
plus one delimiter per row.

For how the projections, residuals and reductions fit together, see the
[implementation notes](../nemochonk_plan.md).

## Four-node serving results at `acc5ff83`

One [serving campaign](../benchmarks.md#workload-and-timing) ran on four
DGX Spark GB10 nodes with two RoCE rails on 2026-12-19 from
01:37 to 01:54 UTC. These historical numbers use the template and
binary from the revision below. That template used eight slots,
adaptive MTP with up to three proposals and the exact draft head.
The campaign predates the BF16 vocabulary screen and additional
collective overlap. To reproduce it, use that revision's template and
release build. The probe tag reuses the original cold prompts.

```sh
python3 scripts/serve_campaign.py run --config "$cfg" \
  --phases serving,prefill,api,transcripts,plain \
  --probe-tag cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4-2026-12-18T23:58:54 \
  --out benchmarks/results/nemochonk-four
```

| Build and weights | Revision or SHA-256 |
|---|---|
| dgpp source | `acc5ff831b6df14b4a9c95a39d8f5c74e3f93f8d` |
| Release server binary | `11595d6468f6595f5e72dd6b8cdd647ac82e3452bb579fb97f208c62ff99822b` |
| Checkpoint | `5941d164b2d55751022d52304750b9878eafac29` |

The timed decode probes all used temperature zero.

### Decode

Each cell gives the median aggregate tokens per second over three greedy
repetitions. Only engine decode steps count. The timer excludes queueing,
prefill and the first token generated during prefill. All 225 requests
reached the 256-token cap.

The classes describe the input prompts. In this run every prose and code
request spent its entire budget in reasoning. Neither class reached the
visible answer. To interpret a new run, check
`usage.completion_tokens_details.reasoning_tokens` alongside the output
count. The per-phase `engine.spec_decode` arrays in `timed_load.py`
give attempts and accepts by position. Each accepted third draft implies
two earlier matches. A final verification pass may cross the output cap,
so use `decode_tokens / decode_rows` for tokens delivered per active
request-step.

| Concurrent requests | Prose | Code | JSON | Math | Chat |
|---:|---:|---:|---:|---:|---:|
| 1 | 41.93 | 39.20 | 38.97 | 48.71 | 32.50 |
| 2 | 68.70 | 65.11 | 62.09 | 82.24 | 61.29 |
| 4 | 111.47 | 106.49 | 107.96 | 109.60 | 94.59 |
| 8 | 167.01 | 156.79 | 157.13 | 170.49 | 143.72 |

### Verification cost

Each row combines five classes and three repetitions. The proposal and
token counts are averages per active request in a decode step. The
target also processes one mandatory row per request. Mean step time
covers the entire batch, including drafting and collectives.

| Concurrent requests | Proposals checked per request-step | Tokens delivered per request-step | Mean ms per step |
|---:|---:|---:|---:|
| 1 | 2.78 | 2.43 | 61.35 |
| 2 | 2.63 | 2.55 | 70.93 |
| 4 | 2.32 | 2.41 | 84.64 |
| 8 | 1.79 | 2.21 | 104.36 |

With one request, the prose prompt delivered 2.55 tokens per step and
the code prompt delivered 2.43. Prose took 100 steps at 60.8 ms each
to produce 255 decode tokens. Code took 105 steps at 62.0 ms each.

### Cold prefill

Each median covers three distinct prompts submitted one at a time.
All twelve probes reported zero cached tokens.

| Target tokens | Actual prompt tokens | Median seconds |
|---:|---:|---:|
| 512 | 511–530 | 0.374 |
| 2,048 | 2,062–2,085 | 1.187 |
| 8,192 | 8,307–8,318 | 4.601 |
| 32,768 | 33,309–33,441 | 19.248 |

Both the default and plain launches ran the recorded binary with zero
process swap on every rank. Rank operation streams matched within each
launch. The fabric was otherwise idle. Production was already stopped
and remained stopped. Rank 0 had 17.17 GiB of device memory free after
graph capture on the default launch. All 128 variants were recorded
before serving began.

All nine API checks passed. Greedy transcripts matched with and without
the draft layer in all five classes. The isolation probe produced the
same 256 tokens alone and alongside seven other requests.
