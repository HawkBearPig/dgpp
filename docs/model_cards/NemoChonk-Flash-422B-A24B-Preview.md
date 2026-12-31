# NemoChonk Flash Preview on three or four GB10 nodes

Both templates serve text, tools and images from [Mistral's consolidated checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
Each Spark reads the 13 shards, `tekken.json` and `params.json` directly.
The checkpoint contains 240.52 GiB of weights. Allow additional space on
local NVMe for each deployment's resident cache. A launch with `--no-mtp`
can reuse the target and Pixtral images for the same world size.

| Template | Target per rank | MTP per rank | Pixtral per rank | Resident cache per rank | FP8 pool shared by eight slots |
|---|---:|---:|---:|---:|---:|
| [Three Sparks](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w3.example.json) | 81.46 GiB | 2.09–2.12 GiB | 3.16 GiB | 87 GiB | 262,144 tokens |
| [Four Sparks](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json) | 61.06 GiB | 1.56 GiB | 3.16 GiB | 66 GiB | 1,048,576 tokens |

To launch on three Sparks, run the commands below. For four Sparks,
replace `w3` with `w4` in the filename.

```sh
cfg=deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w3.example.json
scripts/dgpp-cluster doctor --config "$cfg"
scripts/dgpp-cluster up --config "$cfg"
```

Each cached token occupies 528 bytes of K/V and 132 bytes of index data
per sparse layer, with 12 target layers and one additional draft layer.
With MTP enabled the pools cost 2.09 GiB per rank on three Sparks and
8.38 GiB on four. The default output limits are 32,768 and 131,072 tokens
respectively. The 40 recurrent layers keep fixed-size state per active slot and
verification row. Budget separately for prefix snapshots, workspaces,
graph storage and staging. Check the memory plan on the intended nodes.

The three-rank template derives bulk prefill pacing from the fabric.
On the switched 200 Gb/s setup with two rails, each receiver has four
incoming queue pairs. The bus budgets 85% of the port rate, or 42.5 Gb/s
per pair. Check the resolved rate in the bus startup log. The four-rank
template sets `engine.bulk_pace_gbps` to 28 Gb/s for six incoming pairs.
Omit that override to derive the rate on another fabric.

Both templates start prefill at 1,024 tokens when busy and 4,096 when
idle, before learning the first chunk cost. A new arrival can wait
for that chunk. Set `engine.prefill_idle_initial_tokens` to zero to inherit
the busy start. Set `engine.prefill_chunk_tokens` and
`engine.prefill_idle_floor_tokens` together to use a smaller chunk.
The supported sizes are 1,024, 2,048, 3,072 and 4,096.

The four-rank template sets `engine.decode_gap_target_ms` to 800.
Once the scheduler has timing samples, this soft target favors shorter
prefill chunks during generation. It can help a running stream at the
cost of a longer wait for a new prompt. Set it to 1,000 to restore the
default target.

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

Both templates use `engine.bf16_weights=bf12+bf16`. Prefill keeps the
checkpoint matrices. Eligible decode projections use a second, lossless
representation. Each row stores its sign and mantissa bits, an exponent
window, and any outliers needed to recover the original BF16 bits.

On three ranks the copies and packing workspace add 10.14 GiB per rank
plus about 0.14 GiB of driver page records. To save that memory, set
`engine.bf16_weights` to `checkpoint`. Both settings use the same on-disk
cache. The routed experts stay in MXFP4. The draft uses the same FP8
cache as the target, following the reference server's global cache setting.

## Speculative decoding

Both templates propose up to three tokens in sequence. The first uses
the target's normalized hidden state and the next token's embedding.
Each later proposal uses the preceding draft's normalized hidden state.
The target checks the proposals in one pass. With greedy sampling the
engine keeps the matching prefix and emits the target's correction or
bonus token. A pass can deliver one to four tokens per request.

For greedy decoding the scheduler chooses how many proposals to check
for each request. It uses the draft probabilities, recent throughput and
remaining token budgets. Weak prefixes can also shorten the next chain
to two proposals. A stronger prefix can restore the third.

For sampled requests, both templates set `engine.mtp_draft` to `sampled`
and `engine.mtp_draft_temperature` to `0.85`. The draft draws at 85% of
the request temperature. The target uses the requested temperature and
the verifier corrects for the difference between the two distributions.
This setting favors small batches. A full batch or a math-heavy workload
can benefit from setting the multiplier to `1.0`.

With `engine.mtp_verify` set to `block`, the verifier decides the accepted
prefix jointly. Set it to `token` for sequential probability ratio tests.

Both templates enable `engine.mtp_schedule_drawn`. The scheduler uses
acceptance counts from the request's completed passes to choose how many
sampled proposals to verify. Using the current draw's probability to
decide whether to check it would bias the result. Set the option to
`false` to verify the whole available chain for sampled requests.

To use a fixed depth, set `engine.mtp_schedule` and
`engine.mtp_schedule_per_request` to `false` and choose the depth with
`engine.mtp_depth`.

Both templates set `engine.draft_head` to `screen`. Each rank builds a
2-bit search index of its output weights at load time. The search uses
BF16 activations and FP32 accumulation.
With `engine.draft_head_blocks` set to 16, the draft rescores at most
2,048 tokens per rank with the original BF16 weights. Set
`engine.draft_head` to `exact` for full draft scoring.

The shortlist can change proposals and acceptance. Target verification
always scores the full vocabulary. Greedy decoding keeps the target's
choices. Sampling uses the probabilities of the actual proposals, so
a different shortlist can change a fixed seed's transcript while
preserving the target distribution.

## Requests

Start with an optional system message and a user message. End with a user
message or tool result. To steer the next reply, send a user message
directly after the last tool result. DGPP groups consecutive user messages
into one instruction and separates their text with a blank line.

Return each assistant message with its `reasoning_content`. The prompt then
keeps the model's reasoning, as Mistral's tokenizer library does.

Set `reasoning_effort` to `low`, `high` or `max`. The default is `high`.
The reference server README uses `low`, so set it explicitly for comparisons.
The sampling defaults are temperature 1, top-p 1 and min-p 0.005. Set
temperature to zero for greedy validation.

Use `/v1/chat/completions` for function tools, including named, required
and automatic tool choice, parallel calls and structured arguments. Return
one result for each call in the order the calls appeared. A user message
can interleave text with inline PNG, JPEG or WebP images. Follow the
[image API](../vision.md) for the data URI format. Pixtral supports up to
3,025 visual tokens per image plus one delimiter per row.

Small color swatches can give unreliable answers. For a single 112 × 112
image, the three-rank deployment reported a blue square as white and the
four-rank deployment reported a red square as white. Both identified
the two colors in order when shown together, and both identified red,
green and blue individually at 224 × 224.

For how the projections, residuals and reductions fit together, see the
[implementation notes](https://github.com/HawkBearPig/dgpp/blob/3a83eef83a0f864a5964c8e30afaa26c7e334944/docs/nemochonk_plan.md).

## Four-node performance

On 2026-12-19 from 16:41 to 16:50 UTC, the shipped eight-slot template ran
on four GB10 nodes with two RoCE rails. It used adaptive MTP up to three
proposals, the 2-bit draft vocabulary screen, native activations and
4,096-token idle prefill chunks.

| Run | Source | Server SHA-256 |
|---|---|---|
| Earlier cold prefill | [`acc5ff831b6d`](https://github.com/HawkBearPig/dgpp/commit/acc5ff831b6df14b4a9c95a39d8f5c74e3f93f8d) | `11595d6468f6595f5e72dd6b8cdd647ac82e3452bb579fb97f208c62ff99822b` |
| Visible decode and cold prefill | [`53b103d77cf0`](https://github.com/HawkBearPig/dgpp/commit/53b103d77cf0741c50f0375825a022eb4e5fadb6) | `83645623bc6734c17f1deceb2712c0f2c0732d9bb78affa69b0cb637dafb9b7a` |

Both runs used [checkpoint revision `5941d164b2d5`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29).
All four ranks ran the recorded binary with swap disabled. Process
swap was zero at both checks and the operation streams matched at
shutdown. The fabric was otherwise idle. Production was already stopped
and remained stopped.

### Decode

Each cell is the median aggregate engine decode rate in tokens/s over
three greedy repetitions. Timing excludes queueing, prefill and the
first output token. All 225 requests generated 256 tokens with zero
reasoning tokens. Each response contained visible output.

| Clients | Prose | Code | JSON | Math | Chat |
|---:|---:|---:|---:|---:|---:|
| 1 | 55.84 | 58.43 | 73.27 | 58.64 | 40.76 |
| 2 | 87.28 | 106.96 | 121.08 | 106.73 | 74.07 |
| 4 | 124.43 | 156.22 | 174.62 | 141.91 | 119.37 |
| 8 | 192.63 | 218.60 | 259.30 | 207.21 | 182.68 |

The chat template has no switch to disable reasoning, so this sweep
uses `/v1/completions` for all five classes. The Python prompt starts a
module with the task in a docstring. The JSON prompt opens a Markdown
code fence and leaves the entire array to the model. Prose, math and
chat request a single answer of at least 500 words. The headers belong
to prefill. Each JSON response contained 5–11 complete objects, 348 in
total. All complete objects had the requested field names. The token
cap can truncate the last object or Python statement.
The benchmark measures throughput and does not execute generated code.

The previous run at `3a83eef83a0f` measured reasoning on the prose, math
and chat prompts. Only three JSON responses reached visible output and
none completed a single object. Only Python used the same decode workload
as this run. All 45 Python continuations matched that run exactly. The
measured server has the same CPU and CUDA code as the v0.4.9 package.

### Verification cost

Each row combines the three single-client repetitions. Only delivered
decode tokens count toward tokens per step. Each acceptance percentage
uses only the proposals checked at that position.
Step time includes drafting, verification and collectives.

| Prompt class | Tokens per step | Mean ms per step | First accepted | Second accepted | Third accepted |
|---|---:|---:|---:|---:|---:|
| Prose | 2.68 | 48.12 | 78.9% | 55.8% | 35.5% |
| Code | 2.87 | 49.04 | 76.4% | 66.7% | 53.1% |
| JSON | 3.70 | 50.46 | 100.0% | 91.3% | 82.6% |
| Math | 2.93 | 49.99 | 81.6% | 67.3% | 50.2% |
| Chat | 2.01 | 49.26 | 63.0% | 28.1% | 12.1% |

At one client, JSON took 50.46 ms per step and prose took 48.12 ms.
Higher draft acceptance let the JSON request deliver 3.70 tokens per
step compared with 2.68 for prose. The rates apply to these prompts
and this concurrency.

Across all five classes, each active request in a step counts once
in the first two averages below. Step time covers the entire batch.

| Clients | Proposals checked per request per step | Tokens delivered per request per step | Mean ms per step |
|---:|---:|---:|---:|
| 1 | 2.91 | 2.73 | 49.30 |
| 2 | 2.82 | 2.97 | 59.56 |
| 4 | 2.53 | 2.76 | 74.16 |
| 8 | 2.12 | 2.67 | 96.16 |

### Cold prefill

Each time is the median engine prefill duration for three distinct prompts
sent one at a time. All twelve prompts matched the earlier run by SHA-256
and reported zero cached tokens. The earlier configuration used 2,048-token
idle chunks and exact draft vocabulary scoring.

| Target tokens | Actual prompt tokens | Earlier seconds | Current seconds | Change |
|---:|---:|---:|---:|---:|
| 512 | 511–530 | 0.374 | 0.357 | -4.5% |
| 2,048 | 2,062–2,085 | 1.187 | 0.952 | -19.8% |
| 8,192 | 8,307–8,318 | 4.601 | 3.531 | -23.2% |
| 32,768 | 33,309–33,441 | 19.248 | 13.677 | -28.9% |

### Reproduction

From the source checkout at the measured revision, build the release
preset and run the four-rank template.

```sh
cfg=deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json
CUDA_DEVICE_MAX_CONNECTIONS=32 python3 scripts/serve_campaign.py run \
  --config "$cfg" --phases serving,prefill \
  --probe-tag cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4-2026-12-18T23:58:54 \
  --out benchmarks/results/nemochonk-four
```

The [benchmark method](https://github.com/HawkBearPig/dgpp/blob/master/docs/benchmarks.md#workload-and-timing)
defines the timing scopes. The [earlier run](https://github.com/HawkBearPig/dgpp/blob/bd80f1f71852ccfc2f6796add96974a85b5d1dec/docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
also passed all nine API checks, matched greedy default and plain responses
in five classes and passed isolation. This refresh covered serving and
cold prefill only.
