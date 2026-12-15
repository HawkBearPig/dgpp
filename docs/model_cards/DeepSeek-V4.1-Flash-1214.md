# DeepSeek-V4.1-Flash-1214 on four Sparks

The [four-node template](../../deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json)
serves text and tool calls from
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
It uses the 1017 release's native MXFP4
expert and FP8 projection kernels. Six request slots share 1,048,576 KV
tokens. The template keeps bounded prefill with native activations,
512 index selections per query and a 14 GiB prefix cache on each rank.

## DSpark verification

The checkpoint drafts five tokens per step. The template enables
`engine.mtp_schedule_per_request` with `engine.mtp_schedule_min_depth` set
to 0. Within a decode batch, one request can verify all five drafts
while another verifies just its pending token. The scheduler uses the
checkpoint's confidence predictions and the 1017 timing estimates to
decide which draft rows to verify. Steps that also prefill prompts use
one depth for the batch.

Use a server built with per-request verification for DeepSeek V4.1.
For v0.4.3, use the template supplied with that release. It checks up
to four drafts at one depth per batch.

## Prepare the checkpoint

Cache the same revision on each node. The
[verified snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
contains 48 shards (about 475 GiB). All 96,085 tensor names, shapes and
dtypes match the V4.1 loader. The config and tokenizer match 1017 byte
for byte. The index moves 256 vision tensors to other shards. DGPP skips
the vision tower and serves text only.

With a shared Hugging Face cache, set
`DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"` in `.env` to place the
[Engram tables on local NVMe](../configuration.md#local-n-gram-tables).
The first start copies about 47.2 GiB of rows and scales to each node.
Later starts verify and reuse those files. Without this setting each
rank maps both tables directly from the checkpoint, so a page fault on
NFS can put network I/O on the request path.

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

On 2026-12-15 we compared the [serving workload](../benchmarks.md#workload-and-timing)
on four GB10 nodes with the template from each revision. The v0.4.3
baseline (`7973f9134d7d`, binary SHA-256 prefix `ba8689d246af8db3`)
scheduled one depth per batch. The tuned build (`47149cbe0aaa`,
`90acfa116988ffc7`) combined per-request DSpark with the grouped mHC
kernel. Each run used a single binary across the four ranks with zero
swap and matching operation streams.

### Decode throughput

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

### Cold prefill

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

See the [full campaign](../benchmarks.md#reproduce) for the command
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
