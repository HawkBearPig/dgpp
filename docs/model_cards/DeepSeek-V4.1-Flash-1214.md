# DeepSeek-V4.1-Flash-1214 on four Sparks

The [four-node template](../../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json)
serves text and tool calls from
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
Eight request slots share 1,048,576 KV tokens. Each query selects up
to 512 index entries. The template reserves 1 GiB per rank for prefix
snapshots and uses bounded prefill with native activations.

## Four-node prefill

The template starts with a 1,024-token prefill budget and lets an
idle server process up to 33,792 tokens in one pass. This leaves
room for formatting and tokenization around a 32K prompt. An active
decode batch uses the smaller busy budget. The HTTP server wakes
when streamed output is ready (`http.stream_flush` set to `wake`).

With `engine.prefill_replicate_attention` enabled, each rank holds all
encoder head shards for prefill and computes the attention outputs
for its own query rows. Decode continues to partition the heads
across ranks. The extra weights and the larger prefill workspace
leave less memory for prefix snapshots. The KV pool is unchanged.

The template sets `engine.bulk_pace_gbps` to 30 per queue pair on
the two-rail deployment. Omit this setting to derive the rate from
the port speed and cluster topology.

## DSpark verification

The template enables `engine.mtp_schedule_per_request` and allows
zero to seven draft tokens per step. One request can verify all
seven drafts while another verifies just its pending token. The
greedy scheduler uses the confidence prediction and the gap between
the two highest draft scores. A single request or a batch of four
or more requests can shorten the next draft block. The batch shares
one draft width but each request can verify a different number of
tokens. Steps that also prefill prompts use one depth for the batch.

Use the server and template from the same release on all four ranks.
The v0.4.6 template used five draft tokens and a 14 GiB prefix cache.
Existing deployments can retain those settings. The resident images
and Engram files are unchanged. See the [four-node measurements](#four-node-performance)
for the workload and timing comparisons.

## Prepare the checkpoint

Cache the same revision on each node. The
[verified snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
contains 48 shards (about 475 GiB). All 96,085 tensor names, shapes and
dtypes match the V4.1 loader. The config and tokenizer match 1017 byte
for byte. The index moves 256 vision tensors to other shards. DGPP loads
the BF16 vision tower and aligner from the 1214 snapshot automatically.
The [image input guide](../vision.md#deepseek-v41-flash-1214) covers the
request format, per-image token budget and memory use.

With a shared Hugging Face cache, set
`DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"` in `.env` to place the
[Engram tables on local NVMe](../configuration.md#local-n-gram-tables).
The first start copies about 47.2 GiB of rows and scales to each node.
Later starts verify and reuse those files. Without this setting each
rank maps both tables directly from the checkpoint, so a page fault on
NFS can put network I/O on the request path.

The template sets `engine.ngram_cache_keep_mib` to 4,096. After staging
or verifying the first local table, each rank leaves its last 4 GiB
available in the OS page cache for early lookups. The OS can reclaim
those pages. Set the value to zero to request eviction at startup. Changing
the budget reuses the same Engram files and resident images.

Before the first start, generate `dgpp_engram_tables.json` beside the
1214 weights. Both Engram tables are in the checkpoint. This small file
provides the token map and hash constants for looking up their rows.
From the repository or extracted package root on rank 0, with
[site settings](../configuration.md) configured and the downloader's
virtual environment ready, run the following once per snapshot.

```sh
config=deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json
.venv/bin/python -m pip install 'tokenizers>=0.22,<0.24' numpy
.venv/bin/python tools/dsv41_engram_tables.py --model deepseek-ai/DeepSeek-V4.1-Flash-1214
python3 scripts/download_model.py --config "$config" --sync-only
```

A shared cache needs one copy. With separate caches, `--sync-only`
copies the generated file with the snapshot. Add `--check` to the
Engram command to verify an existing file without writing it.

## Serve

For a packaged release, follow the install and start commands in the
package's `README.md` with this template. For a source build, run the
following commands.

```sh
python3 scripts/dgpp-cluster doctor --config "$config"
python3 scripts/dgpp-cluster up --config "$config"
python3 scripts/dgpp-cluster status --config "$config"
```

Use `python3 scripts/dgpp-cluster down --config "$config"` to stop this
deployment. The first launch builds a resident image on each node when
the resident cache is enabled. Allow about 73 GiB per node for that image.

The [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#minimal-inference)
recommends `temperature` and `top_p` of 1.0 and at least 256K output
tokens. To use those settings, pass `"temperature": 1.0`, `"top_p": 1.0`
and `"max_tokens": 262144` in the request. The template keeps the
32,768-token default from 1017. Full admission reserves the prompt and
output together, so large budgets reduce the number of concurrent requests
that fit.

## Chat encoding

DGPP follows the checkpoint's
[reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py).
For example, a user quoting `<think>` or `<｜Assistant｜>` sends those
characters as ordinary text. Only the renderer emits role, reasoning and
DSML control tokens. In assistant replies, reasoning and tool arguments,
the opening and closing markers for `polygon`, `point`, `box` and `ref`
also keep their token IDs. For a standalone `--checkpoint-dir` copy, keep
`encoding/encoding.py` so the server can identify this format. DGPP reads
the file to detect `tokenize_prompt` and runs the encoder in C++.

## Four-node performance

The [December 22 comparison with Spark-DS41F](../experiments/flash-1214-spark-ds41f.md)
replays the release's Sonar workloads alongside these five prompt classes.
It reports engine decode, cold prefill and client timing separately.

All 20 decode medians improved on December 17 compared with December 16.
Both campaigns ran the [same workload][timing] on four GB10 nodes with
eight slots. The December 17 build used revision `21bfd49b998c` and
server SHA-256
`cc85f2509d54765ecd12c58ef49f325f3f4467a8f2ed4bef1b1cc4043625d331`.
All ten launches used that binary on every rank, with zero process
swap and matching operation streams.

### December 17 decode throughput

Each cell shows December 16 → December 17 in aggregate engine decode
tokens/s. Each median covers three repetitions with a 256-token cap.
The 225 requests matched by prompt hash and input length.

| Prompt | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Prose | 68.1 → 73.7 | 93.3 → 107.1 | 127.9 → 143.7 | 160.9 → 193.4 |
| Code | 104.2 → 116.4 | 133.8 → 157.7 | 170.7 → 191.7 | 203.5 → 289.7 |
| JSON | 119.2 → 143.9 | 167.5 → 210.2 | 179.5 → 237.5 | 219.2 → 330.5 |
| Math | 94.9 → 124.7 | 152.2 → 185.6 | 165.5 → 212.1 | 201.8 → 285.2 |
| Chat | 66.1 → 76.5 | 99.1 → 111.6 | 135.8 → 152.6 | 170.4 → 215.1 |
| Geometric mean | 88.08 → 103.32 | 125.81 → 149.04 | 154.52 → 184.16 | 189.89 → 257.69 |
| Change | +17.29% | +18.47% | +19.18% | +35.70% |

On one client the adaptive scheduler reached 76.5 tokens/s on chat.
The fastest fixed depth for chat was two at 70.3 tokens/s. JSON favored
six drafts at 147.1 tokens/s, compared with 143.9 for the scheduler.

### December 17 cold prefill

The same 12 uncached prompts ran on each build. The table gives median
engine prefill seconds over three prompts per length. The separate
long-context test took 78.5 seconds for the first 512K request.

| Build | 512 | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| December 16 | 0.348 | 0.879 | 2.498 | 10.731 |
| December 17 | 0.299 | 0.512 | 1.056 | 3.444 |

### December 17 correctness

Each build reproduced its answers across all three repetitions at each
concurrency. Only 24 of 225 answers matched across the two builds in
text, token count and finish reason. Changes to floating-point reductions
can change the selected token. The source tree records individual kernel
comparisons against FP64 in `docs/experiments/flash-1214-decode.md`. On the new build, plain and
scheduled decoding agreed on all five single-client transcripts. The
isolation check and all nine API checks passed.

HumanEval rose from 157 to 160 of 164. GSM8K rose from 293 to 294 of
300, with two new passes and one previously correct answer missed.
Schema extraction stayed at 100 of 100. Five responses hit the token
cap. Three completed at the longer retry limit and two passed. The
scores above exclude retries.

## December 16 comparison with December 15

On 2026-12-16, we reran the [serving workload][timing]
on four GB10 nodes. The six-slot build from December 15
(`47149cbe0aaa`, binary SHA-256 prefix `90acfa116988ffc7`) and the
eight-slot build (`719572f06d5c`, `63e0786e84634b24`) used the same checkpoint,
KV capacity and DSpark policy. Each measurement used one binary
across the ranks, with zero swap and matching operation streams.

The eight-slot build shares an MXFP4 weight load across pairs of
routes to the same expert, keeps the down projection prefetched and
uses the generation at the end of each part to reduce RoCE polling
for writes of at least 32 KiB on two rails.
It gives each shared graph executable one bus ID, so all six draft
depth choices fit with eight active requests. See the [Hyperflare
comparison and experiments][experiments].

### Decode throughput

Each cell shows six slots → eight slots in aggregate engine decode
tokens/s. We took the median of three runs of 256 output tokens per
request. At eight clients, the previous template queued two requests.

| Prompt | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Prose | 66.9 → 68.1 | 91.7 → 93.3 | 125.2 → 127.9 | 120.6 → 160.9 |
| Code | 102.8 → 104.2 | 127.7 → 133.8 | 158.9 → 170.7 | 161.4 → 203.5 |
| JSON | 114.6 → 119.2 | 159.2 → 167.5 | 168.4 → 179.5 | 182.3 → 219.2 |
| Math | 92.9 → 94.9 | 143.7 → 152.2 | 156.4 → 165.5 | 165.9 → 201.8 |
| Chat | 67.2 → 66.1 | 96.0 → 99.1 | 131.5 → 135.8 | 133.6 → 170.4 |

| Geometric mean of class medians | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Six slots | 86.80 | 120.78 | 147.11 | 151.05 |
| Eight slots | 88.08 | 125.81 | 154.52 | 189.89 |
| Change | +1.48% | +4.16% | +5.04% | +25.71% |

The geometric mean across all 20 medians increased by 8.69%.
All 225 greedy responses matched in text, token count and finish reason.

### Cold prefill

Medians in seconds over three prompts per length, all with zero
cached tokens.

| Template | 512 | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| Six slots | 0.347 | 0.886 | 2.505 | 10.270 |
| Eight slots | 0.348 | 0.879 | 2.498 | 10.731 |

### Follow-up checks

Single-client chat was the one decode median that fell. It went from
67.2 to 66.1 tokens/s. The longer 32K cold prefill also warranted a
repeat. We left the full campaign measurements above and repeated the
two workloads on fresh boots in reverse order. We used the new build
first, then the shipped six-slot v0.4.5 server (`c871d60b78c6`,
binary SHA-256 prefix `6f348b3739723152`). Each boot ran three eight-client
math bursts, six single-client chat generations and the same cold
prefill prompts. All four ranks had zero swap and matching operation
streams. The repeat medians were 69.14 versus 68.60 chat tokens/s
and 9.665 versus 9.646 seconds at 32K. All cold probes again computed
the full prompt.

In the main campaign HumanEval scored 157/164 versus 160/164,
GSM8K 293/300 versus 292/300 and extraction 100/100 in both runs.
HumanEval used the deployment's full concurrency in each case.
Of the three additional misses, problems 32 and 36 reached the
2,048-token cap and problem 91 failed its tests. We repeated these
three at one client on both fresh boots with the same original cap.
The two servers returned identical text, token counts and finish
reasons. Problem 32 reached the cap on both, 36 passed on both and
91 failed on both. This check does not explain the difference at
full concurrency. Generated programs ran in isolation.

## December 15 comparison with v0.4.3

On 2026-12-15 we compared the [serving workload][timing]
on four GB10 nodes with the template from each revision. The v0.4.3
baseline (`7973f9134d7d`, binary SHA-256 prefix `ba8689d246af8db3`)
scheduled one depth per batch. The tuned build (`47149cbe0aaa`,
`90acfa116988ffc7`) combined per-request DSpark with the grouped mHC
kernel. Each run used a single binary across the four ranks with zero
swap and matching operation streams.

### December 15 decode throughput

Each cell shows baseline → tuned aggregate tokens/s during the engine's
decode steps. Each number is the median of three runs of 256 tokens
per request. At eight clients the six slots admit queued requests as
earlier requests finish.

| Prompt | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Prose | 66.9 → 66.9 | 87.4 → 91.7 | 117.7 → 125.2 | 113.0 → 120.6 |
| Code | 98.2 → 102.8 | 123.1 → 127.7 | 147.7 → 158.9 | 137.9 → 161.4 |
| JSON | 113.4 → 114.6 | 151.1 → 159.2 | 161.6 → 168.4 | 154.8 → 182.3 |
| Math | 92.3 → 92.9 | 139.5 → 143.7 | 150.0 → 156.4 | 151.2 → 165.9 |
| Chat | 65.4 → 67.2 | 91.3 → 96.0 | 126.2 → 131.5 | 118.2 → 133.6 |

The geometric mean of the five class medians increased by 1.85%, 4.42%,
5.32% and 12.78% at one, two, four and eight clients. At eight clients
code gained 17.0% and JSON gained 17.8%. All 225 greedy responses
matched v0.4.3 in text, token count and finish reason. All 15 greedy
transcripts also matched a separate boot with drafting disabled.

A separate run with only the scheduler changes in `52d48694` gained
1.2%, 3.2%, 2.7% and 8.3% over the same baseline. The profile below
isolates the effect of changing the kernel with that scheduler in place.

### December 15 cold prefill

These medians are in seconds for three distinct prompts per target
length. The inputs matched across runs. Every probe reported zero
cached tokens.

| Template | 512 | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| v0.4.3 | 0.347 | 0.917 | 2.509 | 9.654 |
| Tuned | 0.347 | 0.886 | 2.505 | 10.270 |

The 32K median rose by 0.616 seconds (6.4%) after the serving sweep.
Both builds used 4,096-token chunks. The gap did not repeat when we
reversed the build order and reran serving followed by prefill. Those
32K medians were 9.667 seconds tuned and 9.725 seconds on v0.4.3.
Eight-client decode gained 13.7% in that repeat, with all 225 responses
matching again. Running just the cold probes on fresh boots gave
32K medians of 9.603 seconds tuned and 9.624 seconds on v0.4.3.
The table retains the full campaign's measurements.

See the [full campaign][campaign] for the command
that also measures quality, long contexts, plain decoding and each
fixed draft depth.

## Where decode time goes

The small-batch residual mixing kernel (mHC) computed the same RMS
normalization once per coefficient, 24 times per token.
The prefill kernel shared that work but launched only four blocks at
16 rows. The new decode kernel groups two coefficients per block for
3–8 rows. For 9–64 rows it groups six coefficients and reuses their
weights across pairs of tokens. This keeps the dot products and reductions
in the original order. Other row counts and prefill keep their existing
kernels.

We traced rank 0 on four Sparks with Nsight Systems, with per-request
DSpark enabled in both runs. The first build used the scheduler changes
in `52d48694` (binary SHA-256 prefix `b822653640f4c7b3`). The second added
the grouped kernel in `47149cbe` (profiled binary `2bde17c1698bc3fa`).
All eight greedy responses matched. These are mean GPU times in
milliseconds per decode step from separate traces. One step can
generate several tokens.

| Workload | Steps per trace | mHC before | mHC after | Whole step before | Whole step after |
|---|---:|---:|---:|---:|---:|
| Prose, one client | 77 | 0.947 | 0.781 | 31.271 | 30.628 |
| Code, one client | 38 | 1.282 | 0.861 | 38.790 | 37.850 |
| Code, six clients | 40 | 5.834 | 1.943 | 119.405 | 114.143 |

Use `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none
--cpuctxsw=none` via the launcher's `--head-wrap`. After warmup,
run `scripts/serve_load.py` once per workload with the indicated class
and concurrency, `--repeat 1 --max-tokens 160`. Measure intervals
between successive `publish_seq_kernel` starts, skipping the client's
warmup request, the first three intervals and the tail. For six clients,
keep only steps with all six active. The mHC columns sum the dot-product
kernels with their fused finish and exclude the deferred combination.
Kernels on different streams overlap, so their times do not add up to
the step time.

The largest remaining cost in the six-client trace was the routed
experts. The MXFP4 gate/up and SwiGLU kernel averaged 48.13 ms per step
and the down projection 25.37 ms. A useful next measurement is how
often neighboring rows select the same expert after sorting. Those
rows could share weight loads. The 94 all-reduce writes averaged
13.76 ms in total per step, including waits for other ranks. Compare
arrival times across ranks before attributing that time to the network.

[timing]: https://github.com/HawkBearPig/dgpp/blob/d73492fe76a3bbacf3029ddf17a6b7aa5b25a9b3/docs/benchmarks.md#workload-and-timing
[campaign]: https://github.com/HawkBearPig/dgpp/blob/d73492fe76a3bbacf3029ddf17a6b7aa5b25a9b3/docs/benchmarks.md#reproduce
[experiments]: https://github.com/HawkBearPig/dgpp/blob/d73492fe76a3bbacf3029ddf17a6b7aa5b25a9b3/docs/experiments/hyperflare-flash-1214.md#four-node-follow-up
