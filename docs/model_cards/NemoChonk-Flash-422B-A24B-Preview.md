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
[implementation notes](https://github.com/HawkBearPig/dgpp/blob/3a83eef83a0f864a5964c8e30afaa26c7e334944/docs/nemochonk_plan.md).

## Four-node performance

On 2026-12-19, the shipped eight-slot template ran on four GB10 nodes
with two RoCE rails. It used adaptive MTP up to three proposals, the
2-bit draft vocabulary screen, native activations and 4,096-token idle
prefill chunks. The earlier build used the exact draft head and 2,048-token
idle chunks with the same weights and output limits. The scheduler,
kernels and collective overlap also changed.

| Run | Source | Server SHA-256 |
|---|---|---|
| Earlier | [`acc5ff831b6d`](https://github.com/HawkBearPig/dgpp/commit/acc5ff831b6df14b4a9c95a39d8f5c74e3f93f8d) | `11595d6468f6595f5e72dd6b8cdd647ac82e3452bb579fb97f208c62ff99822b` |
| Current | [`3a83eef83a0f`](https://github.com/HawkBearPig/dgpp/commit/3a83eef83a0f864a5964c8e30afaa26c7e334944) | `04ff61c6f67317c57171a9da5d5139c7f523eec3127cdc63432dbf43c89581ec` |

Both runs used [checkpoint revision `5941d164b2d5`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29).
The December 19 campaign ran from 07:57 to 08:06 UTC on an otherwise idle
fabric. All four ranks ran the recorded binary with swap disabled. Process
swap was zero at both checks and the operation streams matched at
shutdown. Production was already stopped and remained stopped.

### Decode

Each cell is the median aggregate engine decode rate in tokens/s over
three greedy repetitions. Timing excludes queueing, prefill and the
first output token. All 225 requests reached the 256-token cap.
All 180 replies outside the code class matched the earlier run in prompt
hash, output text, token count and finish reason.

| Clients | Prose | Code | JSON | Math | Chat |
|---:|---:|---:|---:|---:|---:|
| 1 | 52.99 | 58.42 | 49.05 | 61.32 | 40.92 |
| 2 | 84.42 | 107.07 | 76.53 | 100.93 | 74.91 |
| 4 | 133.63 | 156.26 | 128.65 | 130.45 | 112.36 |
| 8 | 193.61 | 218.07 | 181.65 | 194.60 | 167.78 |

**Code measures Python source completion.** The chat template has no
switch to disable reasoning. For these 15 tasks, even `low` used all 256
tokens on reasoning in a separate check. The benchmark sends the original
task as a module docstring followed by `from __future__ import annotations`
to `/v1/completions`. Only the generated continuation contributes to decode
timing, starting after the first output token. All 45 replies contained
a Python function or class and reported zero reasoning tokens. These are
partial modules. The benchmark does not execute them.

The other four classes describe the input prompts. They used the default
`high` effort. In 177 of 180 requests, including every prose request,
the entire budget went to reasoning.

### Comparison with the earlier build

All 16 comparable medians rose compared with `acc5ff83`. Each rate below is the
geometric mean of the prose, JSON, math and chat medians. The previous
code requests generated only reasoning, so the comparison excludes code
from both runs.

| Clients | Earlier decode tokens/s | Current decode tokens/s | Change |
|---:|---:|---:|---:|
| 1 | 40.10 | 50.53 | +26.0% |
| 2 | 68.10 | 83.60 | +22.8% |
| 4 | 105.69 | 125.99 | +19.2% |
| 8 | 159.24 | 184.08 | +15.6% |

### Verification cost

Each row combines all five classes and three repetitions. Each active
request in a step counts once in the first two averages. A final
verification pass can cross the output cap. Mean step time includes
drafting, verification and collectives for the whole batch.

| Clients | Proposals checked per request-step | Tokens delivered per request-step | Mean ms per step |
|---:|---:|---:|---:|
| 1 | 2.81 | 2.50 | 48.67 |
| 2 | 2.67 | 2.68 | 58.24 |
| 4 | 2.32 | 2.51 | 71.54 |
| 8 | 1.77 | 2.28 | 90.83 |

At one client, reasoning on prose prompts averaged 2.55 tokens per step in 48.1 ms.
Python completion averaged 2.87 tokens per step in 49.1 ms.

### Cold prefill

Each time is the median engine prefill duration for three distinct prompts
sent one at a time. The twelve prompts matched the previous campaign by
SHA-256 and all reported zero cached tokens.

| Target tokens | Actual prompt tokens | Earlier seconds | Current seconds | Change |
|---:|---:|---:|---:|---:|
| 512 | 511–530 | 0.374 | 0.359 | -4.0% |
| 2,048 | 2,062–2,085 | 1.187 | 0.956 | -19.4% |
| 8,192 | 8,307–8,318 | 4.601 | 3.532 | -23.2% |
| 32,768 | 33,309–33,441 | 19.248 | 13.690 | -28.9% |

### Reproduction

From the source checkout at the measured revision, build the release
preset and use the four-rank `cfg` from the launch example above.

```sh
CUDA_DEVICE_MAX_CONNECTIONS=32 python3 scripts/serve_campaign.py run \
  --config "$cfg" --phases serving,prefill \
  --probe-tag cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4-2026-12-18T23:58:54 \
  --out benchmarks/results/nemochonk-four
```

The [benchmark method](https://github.com/HawkBearPig/dgpp/blob/v0.4.9/docs/benchmarks.md#workload-and-timing)
defines the timing scopes. The [earlier run](https://github.com/HawkBearPig/dgpp/blob/bd80f1f71852ccfc2f6796add96974a85b5d1dec/docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
also passed all nine API checks, matched greedy default and plain responses
in five classes and passed isolation. This refresh covered serving and
cold prefill only.
