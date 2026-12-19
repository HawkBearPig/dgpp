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

The template proposes three tokens in sequence. The first proposal uses
the target's normalized hidden state and the next token's embedding.
Each later proposal uses the preceding draft's normalized hidden state.
The target checks the proposals in one pass. With greedy sampling the
engine keeps the matching prefix and emits the target's correction or
bonus token. A pass can deliver one to four tokens per request.

The default `engine.draft_head` is `exact`. To try the optional vocabulary
filter, set `engine.draft_head` to `screen` and `engine.draft_head_blocks`
to 16. A separate 2-bit copy of the vocabulary matrix and an INT8 copy
of the rotated draft hidden state select candidate blocks of 128 tokens per rank.
The draft scores those candidates using the original BF16 values. This
can change proposals and acceptance. Target verification always scores
the full vocabulary. The attention, cache and expert formats stay the same.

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

## Four-node serving results

One [serving campaign](../benchmarks.md#workload-and-timing) ran on four
DGX Spark GB10 nodes with two RoCE rails from 2026-12-18 23:58 to
2026-12-19 00:17 UTC. It used the template above as shipped, including
three draft tokens per step and eight slots. To repeat the campaign with
the same `cfg`, run

```sh
python3 scripts/serve_campaign.py run --config "$cfg" \
  --phases serving,prefill,api,transcripts,plain \
  --out benchmarks/results/nemochonk-four
```

| Build and weights | Revision or SHA-256 |
|---|---|
| dgpp source | `7b2c9ef133b70cc2c1bcaa7e7251655b0f3a3391` |
| Release server binary | `01c30e4d998fdc6979aef95cd8ae44a66e22047d6c7baaa7cd9a869d67096b8d` |
| Checkpoint | `5941d164b2d55751022d52304750b9878eafac29` |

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
| 1 | 40.65 | 37.64 | 37.46 | 47.70 | 30.84 |
| 2 | 66.30 | 63.02 | 59.36 | 79.74 | 57.93 |
| 4 | 105.67 | 100.85 | 101.93 | 106.53 | 86.58 |
| 8 | 156.59 | 142.93 | 145.85 | 160.77 | 129.58 |

### Cold prefill

Each median covers three distinct prompts submitted one at a time.
All twelve probes reported zero cached tokens.

| Target tokens | Actual prompt tokens | Median seconds |
|---:|---:|---:|
| 512 | 511–530 | 0.375 |
| 2,048 | 2,062–2,085 | 1.210 |
| 8,192 | 8,307–8,318 | 4.689 |
| 32,768 | 33,309–33,441 | 19.605 |

Both the default and plain launches ran the recorded binary with zero
process swap on every rank. Rank operation streams matched within each
launch. The fabric was otherwise idle. Production was already stopped
and remained stopped. Rank 0 had 18.78 GiB of device memory free after
graph capture on the default launch.

All nine API checks passed. Greedy transcripts matched with and without
the draft layer in all five classes. The isolation probe produced the
same 256 tokens alone and alongside seven other requests.
