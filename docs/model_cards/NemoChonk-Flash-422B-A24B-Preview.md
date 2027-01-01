# NemoChonk Flash Preview on three or four GB10 nodes

All three templates serve text, tools and images from [Mistral's consolidated checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview).
Each Spark reads the 13 shards, `tekken.json` and `params.json` directly.
The checkpoint contains 240.52 GiB of weights. Allow additional space on
local NVMe for each deployment's resident cache. A launch with `--no-mtp`
can reuse the target and Pixtral images for the same world size.

| Template | Target per rank | MTP per rank | Pixtral per rank | Resident cache per rank | FP8 pool shared by eight slots |
|---|---:|---:|---:|---:|---:|
| [Three Sparks](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w3.example.json) | 81.46 GiB | 2.09–2.12 GiB | 3.16 GiB | 87 GiB | 262,144 tokens |
| [Four Sparks, standard](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4.example.json) | 61.06 GiB | 1.56 GiB | 3.16 GiB | 66 GiB | 1,048,576 tokens |
| [Four Sparks, fast](../../deploy/cluster_nemochonk-flash-422b-a24b-preview_mxfp4-bf16_w4_fast.example.json) | 61.06 GiB | 1.56 GiB | 3.16 GiB | 66 GiB | 1,048,576 tokens |

Choose **standard** for the checkpoint's native precision. **Fast** adds
two lossy optimizations for long text prefill. They can change answers
and slow decode when fewer drafts match the new continuation. Allow
about 3.88 GiB of extra device memory per rank for MXFP8 projections.
The table lists the original weights and disk cache. Both four-node
templates use the same decode kernels, draft policy and cache formats.

To launch on three Sparks, run the commands below. For four Sparks,
replace `w3` with `w4` for standard or `w4_fast` for fast. Fast requires
the [optional WY build](../nemochonk_plan.md#building-the-optional-wy-kernels).
Pass `--bin build/dgpp-serve` to `up` to deploy that build.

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
per pair. Check the resolved rate in the bus startup log. Each four-rank
template sets `engine.bulk_pace_gbps` to 28 Gb/s for six incoming pairs.
Omit that override to derive the rate on another fabric.

All three templates start prefill at 1,024 tokens when busy. The
three-node template starts at 4,096 tokens when idle. Both four-node
templates start at 16,384. With `engine.nemochonk_prefill_checkpoint`
enabled on four nodes, the last reusable 4,096-token boundary can be
saved inside a long pass. The pass can then finish without a break to
save state.

On four nodes the scheduler gathers new requests for up to 6 ms and
wakes the HTTP writer as output becomes available. The 800 ms decode
gap target helps limit pauses for active readers. A new request may
still have to wait for a long pass already in flight. For latency-sensitive
traffic, see the [chunk size and checkpoint settings](../configuration.md#prefill-scheduling).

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

All three templates use `engine.bf16_weights=bf12+bf16`. Standard prefill
keeps the checkpoint matrices. Eligible decode projections use a second, lossless
representation. Each row stores its sign and mantissa bits, an exponent
window, and any outliers needed to recover the original BF16 bits.

On three ranks the copies and packing workspace add 10.14 GiB per rank
plus about 0.14 GiB of driver page records. To save that memory, set
`engine.bf16_weights` to `checkpoint`. Both settings use the same on-disk
cache. The routed experts stay in MXFP4. The draft uses the same FP8
cache as the target, following the reference server's global cache setting.

### Fast prefill

The fast template sets two independent options under `engine`. Each
defaults to `false`.

* `nemochonk_prefill_wy` computes the GDP recurrence in 16-token blocks
  using BF16 tensor products with FP32 state. The rounding order changes.
* `nemochonk_prefill_mxfp8` quantizes selected projection weights and
  activations to MXFP8. The router, routed experts, vocabulary head and
  draft model retain their usual precision. MXFP8 alone works without
  the WY build.

The [dispatch rules](../nemochonk_plan.md#optional-precision-for-long-text-prefill)
apply to individual passes of 4,096, 8,192, 12,288 or 16,384 rows from
one text sequence. Other sizes, images and mixed passes use native
arithmetic. A prompt can take both paths. The resulting state can
affect subsequent decode and cached continuations. To restore native
precision, restart with the standard template.

In a separate precision test, we held the history fixed at the last
64 positions of eight 8,192-token code and documentation prompts.
We compared the full 262,144-token distributions with standard prefill.
Perplexity uses the 504 positions with a known next token. The final
column compares greedy eight-token continuations.

| Prefill | Changed top predictions | Mean KL from standard (nats) | Perplexity | Changed replies |
|---|---:|---:|---:|---:|
| Standard repeat | 0/512 | 0 | 6.251 | 0/8 |
| WY only | 16/512 | 0.00470 | 6.267 | 2/8 |
| MXFP8 only | 25/512 | 0.01151 | 6.427 | 3/8 |
| Fast (both) | 28/512 | 0.01195 | 6.434 | 3/8 |

All 315 positions with a lead above one logit kept their top prediction.
In a separate prefix test, two 16-token continuations changed after
8,192 tokens with fast enabled. Computing the same requests from scratch
reproduced both changes. These small samples illustrate why the two
settings are opt-in.

## Speculative decoding

The three-node template uses up to three proposals per request. On four nodes
a single request can grow from three to seven proposals. Packed batches
retain a limit of three per request. The first proposal uses the target's
normalized hidden state and the next token's embedding. Each later
proposal uses the preceding draft's normalized hidden state.

The target checks the proposals in one pass. With greedy sampling the
engine keeps the matching prefix and emits the target's correction or
bonus token. The [adaptive scheduler](../nemochonk_plan.md#adaptive-verification)
uses draft probabilities, past acceptance, recent throughput and
remaining token budgets to decide how many proposals to verify.

For sampled requests, all three templates set `engine.mtp_draft` to `sampled`
and `engine.mtp_draft_temperature` to `0.85`. The draft draws at 85% of
the request temperature. The target uses the requested temperature and
the verifier corrects for the difference between the two distributions.
This setting favors small batches. A full batch or a math-heavy workload
can benefit from setting the multiplier to `1.0`.

With `engine.mtp_verify` set to `block`, the verifier decides the accepted
prefix jointly. Set it to `token` for sequential probability ratio tests.

All three templates enable `engine.mtp_schedule_drawn`. The scheduler uses
acceptance counts from the request's completed passes to choose how many
sampled proposals to verify. Using the current draw's probability to
decide whether to check it would bias the result. Set the option to
`false` to verify the whole available chain for sampled requests.

For a fixed depth of three, set `engine.mtp_depth` to `3` and turn off
`engine.mtp_schedule` and `engine.mtp_schedule_per_request`. Depths
six and seven require adaptive per-request scheduling on four ranks.

All three templates set `engine.draft_head` to `screen`. Each rank builds a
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
[implementation notes](../nemochonk_plan.md).

## Four-node performance

On January 1, 2027 we ran the complete [benchmark campaign](../benchmarks.md#workload-and-timing)
on four GB10 nodes with two RoCE rails. Standard ran 06:56–07:29 UTC
and fast 06:23–06:56 UTC. We used the same
[checkpoint](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29)
and [engine source](https://github.com/HawkBearPig/dgpp/commit/be32b1578389ce23b8919f5f5b15df2e66332bfa)
with optional WY kernels for both templates. The measured server
reported `1d1da2af2ad1`. Only documentation changed between that
tree and the published source. The server SHA-256 was
`dd4e1e016ee60bff8483c577fda0503e009f3dd5b0a83cbabf631b56362a1a56`.
The four ranks ran that binary with zero process swap in each of
the four launches, including the two plain controls. Each launch
had matching operation streams.
The fabric was otherwise idle.

### Decode

Each cell gives median aggregate engine decode tokens/s over three
greedy repetitions. Timing excludes queueing, prefill and the first
token. All five classes used `/v1/completions` for visible output.
Each template produced 225 responses of 256 tokens with no reasoning
tokens. The two runs produced identical text for these short prompts.
Small rate differences here give no evidence of a decode benefit
from the prefill switches. The largest absolute difference between
the two profiles across all 20 class and concurrency combinations was
1.0%.

| Template | Clients | Prose | Code | JSON | Math | Chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 1 | 55.70 | 58.03 | 87.35 | 57.71 | 41.24 |
| Standard | 2 | 86.97 | 106.74 | 122.18 | 106.65 | 74.07 |
| Standard | 4 | 124.15 | 155.92 | 174.92 | 142.55 | 119.20 |
| Standard | 8 | 190.09 | 215.72 | 256.80 | 205.43 | 180.03 |
| Fast | 1 | 55.95 | 58.01 | 87.37 | 57.70 | 41.24 |
| Fast | 2 | 87.21 | 106.95 | 122.09 | 106.51 | 74.19 |
| Fast | 4 | 124.50 | 155.98 | 175.43 | 142.49 | 119.01 |
| Fast | 8 | 190.09 | 215.85 | 257.53 | 203.33 | 180.15 |

### Verification cost

These figures combine the three single-client repetitions. The
percentages give accepted proposals divided by proposals checked at
each position. A dash means the scheduler never checked that position.
Step time includes drafting, verification and collectives.

| Template | Prompt | Tokens/step | ms/step | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | Prose | 2.68 | 48.20 | 78.9% | 55.8% | 34.8% | — | — | — | — |
| Standard | Code | 3.15 | 54.26 | 77.5% | 67.9% | 46.6% | 30.8% | 24.1% | 18.8% | 14.0% |
| Standard | JSON | 5.35 | 61.11 | 100.0% | 87.4% | 85.3% | 79.2% | 75.5% | 56.6% | 29.5% |
| Standard | Math | 3.12 | 54.07 | 82.6% | 65.2% | 48.4% | 33.0% | 30.4% | 16.7% | 11.4% |
| Standard | Chat | 2.03 | 49.35 | 63.8% | 28.5% | 12.4% | 50.0% | 0.0% | — | — |
| Fast | Prose | 2.68 | 48.03 | 78.9% | 55.8% | 34.8% | — | — | — | — |
| Fast | Code | 3.15 | 54.22 | 77.5% | 67.9% | 46.6% | 30.8% | 24.1% | 18.8% | 14.0% |
| Fast | JSON | 5.35 | 61.15 | 100.0% | 87.4% | 85.3% | 79.2% | 75.5% | 56.6% | 29.5% |
| Fast | Math | 3.12 | 54.06 | 82.6% | 65.2% | 48.4% | 33.0% | 30.4% | 16.7% | 11.4% |
| Fast | Chat | 2.03 | 49.37 | 63.8% | 28.5% | 12.4% | 50.0% | 0.0% | — | — |

### Cold prefill

Each time is the median engine prefill duration of three distinct
uncached prompts sent individually. The twelve input hashes matched
between deployments. Time change is relative to standard.

| Target tokens | Actual prompt tokens | Standard (s) | Fast (s) | Time change |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 510–529 | 0.351 | 0.351 | +0.1% |
| 2,048 | 2,061–2,089 | 0.896 | 0.898 | +0.2% |
| 8,192 | 8,310–8,316 | 2.826 | 2.819 | -0.3% |
| 32,768 | 33,309–33,440 | 11.264 | 9.379 | -16.7% |

Fast reduced median prefill time by 16.7% on the 32K probes, which
include full 16,384-token passes. The 8K probes have 8,310–8,316 tokens
and fit in a single pass outside the eligible sizes. Their medians
differed by 0.3%. These results cover one campaign per template.

### Long context

The separate context sweep uses parcel prompts. Each prefill time
comes from one cold request. Decode tokens/s is the median of that
request and two repeats. Both deployments advertised a 1,048,576-token
limit. This sweep stops at 512K.

| Target | Prompt tokens | Standard prefill (s) | Fast prefill (s) | Time change | Standard decode (tok/s) | Fast decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimal | 36 | 0.145 | 0.147 | +1.8% | 53.87 | 53.88 |
| 32K | 32,256 | 10.700 | 9.748 | -8.9% | 56.81 | 57.28 |
| 64K | 65,010 | 21.976 | 19.160 | -12.8% | 55.79 | 56.39 |
| 128K | 130,561 | 45.944 | 39.346 | -14.4% | 49.67 | 51.51 |
| 256K | 261,625 | 98.116 | 83.830 | -14.6% | 52.40 | 50.40 |
| 512K | 523,773 | 217.700 | 188.405 | -13.5% | 49.03 | 46.82 |

In all five long buckets, the server used the full 256-token budget
for reasoning. The three repetitions within each template produced the
same text, but the two templates differed at every long length. These
timings do not measure the accuracy of a completed answer.

At 512K, fast saved 29.3 seconds of prefill.
The two continuations led to different draft acceptance rates. Standard
used a median of 91 steps at 57.15 ms/step for 255 decode tokens.
Fast used 95 steps at 57.31 ms/step and decoded 4.5% more slowly
at 512K. For this prompt that amounts to about 0.25 seconds of extra
engine decode time. The comparison below holds each template's
continuation fixed across builds.

### Investigating long-context decode

In the [first campaigns](https://github.com/HawkBearPig/dgpp/commit/a9fe5f12ea0f8e098f66f2e78c07c58ac1dd134e)
on January 1, the fast profile frequently verified deep chains with
few accepted proposals on the 512K prompt. The earlier server reported
`94644fbf1605` and had SHA-256
`5b6e72151eaf267e2233ec88bdf3b791ef0ca1a16d03d5d9a4eb784ad2c7efab`.
The linked source differs from that build only in documentation. The
table compares median engine decode rates in tokens/s with the same
parcel inputs on the same machines.

| Template | Target | Earlier | Current | Change |
| --- | ---: | ---: | ---: | ---: |
| Standard | 128K | 50.20 | 49.67 | -1.0% |
| Standard | 256K | 50.51 | 52.40 | +3.8% |
| Standard | 512K | 46.77 | 49.03 | +4.8% |
| Fast | 128K | 51.87 | 51.51 | -0.7% |
| Fast | 256K | 47.78 | 50.40 | +5.5% |
| Fast | 512K | 41.81 | 46.82 | +12.0% |

In a separate instrumented replay of the earlier policy at 512K, fast
checked a fourth draft token 45 times and accepted it five times.
Standard checked it six times and accepted it twice. The initial run
and the first cached repeat gave the same counts. Steps checking
three proposals took about 61 ms in both profiles. Spending extra time
on a fourth proposal rarely paid off for the fast continuation.

The new [verification policy](../nemochonk_plan.md#adaptive-verification)
requires more evidence before growing a long greedy chain. The GPU
also [shares index reads and filters candidates](../nemochonk_plan.md#attention-state-and-images)
before selecting the same attention positions. These changes apply to
both templates. Neither requires an additional change in precision.

A separate paired check compared both repeats of each prompt against
the earlier build. It covered both templates from minimal input through
512K and required identical greedy output within each template. All
long repeats reused their full prefixes. The 36-token control had no
cache hits. For each template the first pair ran the earlier build
first and the second pair reversed the order. We used two launches of
the earlier build and one shared launch of the new build.

At 512K, fast improved engine decode by 11.76% and 14.07% against
the earlier fast build, exceeding the 1% target in each pair.
Across the other engine rates and all end-to-end rates, the largest
decline was 1.11% in fast wall throughput at 128K, within the 4%
budget. This check covers warm decode only.

### Quality and correctness

Both templates used greedy sampling, low reasoning effort and eight
slots. The scores use a 2,048-token cap for HumanEval and GSM8K and
512 for extraction. Capped responses got one retry at 8,192 tokens.
The retry columns are separate from the scores. Generated Python ran
in isolated containers with networking disabled.

| Template | HumanEval | GSM8K | Extraction | Capped | Finished on retry | Passed on retry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 163/164 | 297/300 | 100/100 | 1 | 1 | 0 |
| Fast | 163/164 | 297/300 | 100/100 | 1 | 1 | 0 |

Each template passed all nine API checks. The three greedy repetitions
in each of five classes matched plain decoding with MTP disabled.
The isolation reply also matched alone and alongside seven other requests.
The longest quality prompt had just 438 tokens, below the 4,096 rows
needed for either lossy kernel. See [fast prefill](#fast-prefill) for
the separate tests of numerical changes on long prompts.

### Reproduction

Follow the [campaign commands](../benchmarks.md#reproduce) with the
[optional WY build](../nemochonk_plan.md#building-the-optional-wy-kernels)
at `be32b1578389`. Use the same probe tag on two fresh deployments.
The [December 19 measurements](https://github.com/HawkBearPig/dgpp/blob/4552114f39c34422e97839e3ed9d42d220efba88/docs/model_cards/NemoChonk-Flash-422B-A24B-Preview.md#four-node-performance)
used three proposals and 4,096-token idle chunks.
