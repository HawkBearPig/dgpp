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

## Four-node DSpark comparison

On 2026-12-15 the [serving workload](../benchmarks.md#workload-and-timing)
ran once per template on four GB10 nodes. The baseline used v0.4.3
(`7973f9134d7d`, binary SHA-256 prefix `ba8689d246af8db3`). The tuned
build used that revision with per-request verification (Git trees
`src` at `d59edfe487a0` and `apps` at `d9fc3a733376`, binary
`b822653640f4c7b3`). All ranks ran the same binary within each run,
used zero swap and recorded matching operation streams.

### Decode throughput

Each cell shows baseline → tuned aggregate tokens/s for the engine's
decode steps only. Each number is the median of three runs of 256
tokens per request. At eight clients the six slots admit queued
requests as earlier requests finish.

| Prompt | 1 client | 2 clients | 4 clients | 8 clients |
|---|---:|---:|---:|---:|
| Prose | 66.9 → 67.4 | 87.4 → 91.0 | 117.7 → 122.2 | 113.0 → 116.9 |
| Code | 98.2 → 102.6 | 123.1 → 125.3 | 147.7 → 154.3 | 137.9 → 156.8 |
| JSON | 113.4 → 112.8 | 151.1 → 156.6 | 161.6 → 163.3 | 154.8 → 173.9 |
| Math | 92.3 → 91.4 | 139.5 → 142.8 | 150.0 → 151.9 | 151.2 → 157.1 |
| Chat | 65.4 → 66.9 | 91.3 → 95.2 | 126.2 → 129.9 | 118.2 → 128.4 |

Across the five classes, the geometric mean increased by 1.2%, 3.2%,
2.7% and 8.3% at one, two, four and eight clients. The largest gains
were in code and JSON with eight clients. With one client, JSON and
math each fell by less than 1%. All 225 greedy responses matched
the baseline text, token counts and finish reasons. Both runs passed
all nine API checks. The tuned server also matched all 15 responses
from a separate boot with drafting disabled. The isolation probe
returned identical text for a prompt alone and with five peers.

### Cold prefill

These medians are in seconds for three distinct prompts at each
target length. The inputs matched between runs. Every probe reported
zero cached tokens.

| Template | 512 | 2K | 8K | 32K |
|---|---:|---:|---:|---:|
| v0.4.3 | 0.347 | 0.917 | 2.509 | 9.654 |
| Per-request DSpark | 0.348 | 0.882 | 2.510 | 10.344 |

The 32K increase did not repeat. On two fresh boots in reverse order,
the same cold prompts took a median 9.615 seconds with per-request
DSpark and 9.624 seconds with v0.4.3. These prefill-only checks ran
separately from the serving measurements above.

To reproduce the tuned serving, cold-prefill and transcript checks,
run the following from the repository root on an idle cluster with
the release build available.

```sh
python3 scripts/serve_campaign.py run \
  --config deploy/cluster_deepseek-v4.1-flash-1214_mxfp4-fp8_w4.example.json \
  --phases serving,prefill,api,transcripts,plain --probe-tag flash1214-ds4-dec \
  --out "benchmarks/results/flash-1214-$(date -u +%Y%m%d-%H%M%S)"
```
