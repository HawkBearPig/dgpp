# DeepSeek-V4.1-Flash-1214 EXL3 2.8 bpw on DGPP

DGPP loads [Avifenesh's published checkpoint](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw/tree/982bd4a31a1f1bab6176c9b9981d126b7b95acb8)
directly. Both deployments serve text, [images](../vision.md#deepseek-v41-flash-1214)
and tool calls with the [1214 prompt format](DeepSeek-V4.1-Flash-1214.md).
The pack supplies the BF16 vision tower and aligner. Each deployment
shares a 1,048,576-token KV pool
across requests. The two-Spark schedule allows up to seven DSpark
proposals per request and the four-Spark schedule allows up to five.
On two Sparks a single greedy request can vary both how many tokens
DSpark proposes and how many the target checks. In a batch the
verification depth varies by request. The target verifies every
accepted token.

The pack omits `generation_config.json`. DGPP defaults to greedy decoding.
Set `temperature` and `top_p` in the request for sampling.

| Deployment | Request slots | Local Engram cache per node |
|---|---:|---:|
| [Two Sparks](../../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w2.example.json) | 4 | 94.4 GiB |
| [Four Sparks](../../deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w4.example.json) | 16 | 47.2 GiB |

The routed experts alone exceed a single Spark's memory. For a shared Hub
cache, set `DGPP_NGRAM_CACHE_DIR="~/.cache/dgpp/ngram"` in `.env` to
[keep each rank's Engram rows on local NVMe](../configuration.md#local-n-gram-tables).
Allow separate space for resident weight images. The first start builds the
local files. Later starts verify and reuse them.

On two Sparks, large prefill chunks use asynchronous direct reads from
the local Engram files when the filesystem supports them. This keeps
random reads from displacing other data in the OS page cache. Scale
pages already in memory can be reused. Small chunks and decode use the
ordinary memory mapping. No cache rebuild or extra setting is required.

## Prepare the checkpoint

The Hub cache needs about 378.8 GiB of weights. The quant supplies 89 shards
(189.7 GiB). The template's `engine.engram_source` supplies another two
(189.1 GiB) from [DeepSeek's 1214 release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
The 1017 release has a matching tokenizer but different learned Engram weights.

On a fresh install, the download step in `setup.sh` prepares the Engram
metadata before syncing peers. For manual setup, [configure the cluster](../getting-started.md)
and run these commands on rank 0. For four nodes use the `w4` template in the
table above.

```bash
CONFIG=deploy/cluster_deepseek-v4.1-flash-1214_exl3-2.8bpw_w2.example.json
.venv/bin/python scripts/download_model.py --config "$CONFIG"
.venv/bin/python tools/dsv41_engram_tables.py --model deepseek-ai/DeepSeek-V4.1-Flash-1214
python3 scripts/download_model.py --config "$CONFIG" --sync-only
python3 scripts/dgpp-cluster doctor --config "$CONFIG"
python3 scripts/dgpp-cluster up --config "$CONFIG"
```

The downloader selects only shards 47 and 48 and the supporting metadata
from the base model. For a standalone download with `--model`, pass
`--engram-source deepseek-ai/DeepSeek-V4.1-Flash-1214` as well.
The Engram tool needs NumPy and tokenizers. It writes
`dgpp_engram_tables.json` in the base snapshot. If the file already exists,
add `--check` to verify it. With separate caches, `--sync-only` distributes
that file to peers. With a shared cache it verifies the snapshots in place.
Use `python3 scripts/dgpp-cluster down --config "$CONFIG"` to stop this deployment.

## How the weights are loaded

The loader reads `exl3_moe_plan.json` beside the model config. A routed
expert uses 2 to 5 bits for gate and up. In 4,774 of the 15,360 trunk experts
the down projection uses one additional bit. The two stored halves of each
routed gate and up matrix are retiled for the selected tensor-parallel
split. Decode and prefill use the bit width of the individual projection.
The shared experts use 5 bits and the draft's routed experts use 3 bits.

The index names 12 tensors in the base snapshot. They include the tables,
scales and projections for Engram layers 1 and 14. The engine maps the
tables and keeps the projections resident. See the [port plan](../deepseek_v41_avifenesh_plan.md)
for tensor layouts and validation details.

## Measured performance

The December 20 campaigns used the templates above at source `a83eed38a513`.
The [benchmark tables](../benchmarks.md#serving-performance) record the
server hash, wall rates and long-context measurements.

The table shows aggregate decode tokens per second, counting engine
decode steps only. Each cell is the median of three runs with a 256-token
output cap. Code uses the shared Python completion format. Prose, JSON,
math and chat use the chat endpoint with thinking disabled. C counts
clients. At C8 on two nodes, four requests can decode at once and four
wait for a slot.

| Nodes | Class | C1 | C2 | C4 | C8 | C16 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | Prose | 54.1 | 72.9 | 96.6 | 95.5 | — |
| 2 | Code | 90.7 | 119.4 | 159.4 | 155.3 | — |
| 2 | JSON | 98.6 | 150.5 | 168.0 | 171.9 | — |
| 2 | Math | 85.5 | 132.5 | 145.8 | 145.2 | — |
| 2 | Chat | 57.7 | 78.6 | 107.9 | 108.4 | — |
| 4 | Prose | 84.2 | 121.5 | 167.0 | 224.7 | 279.7 |
| 4 | Code | 136.2 | 190.7 | 275.5 | 319.0 | 421.4 |
| 4 | JSON | 163.3 | 230.5 | 256.8 | 351.4 | 410.2 |
| 4 | Math | 144.7 | 213.9 | 227.0 | 294.1 | 398.9 |
| 4 | Chat | 84.1 | 124.0 | 180.6 | 233.1 | 299.6 |

Cold engine prefill in seconds, median of three uncached prompts at
each approximate target length.

| Nodes | 512 | 2K | 8K | 32K |
|---:|---:|---:|---:|---:|
| 2 | 0.482 | 1.075 | 3.352 | 11.746 |
| 4 | 0.361 | 0.745 | 2.549 | 9.623 |

Each template also ran the [quality evaluation](../benchmarks.md#quality-and-correctness)
with temperature zero and low reasoning effort. The scores count passes
within the standard output cap. The longer retries are reported separately
in the benchmark tables.

| Nodes | HumanEval | GSM8K | Schema extraction |
|---:|---:|---:|---:|
| 2 | 157/164 | 291/300 | 100/100 |
| 4 | 158/164 | 293/300 | 100/100 |

All nine API checks passed on each deployment. The greedy replies
matched plain decoding on three repetitions of each of the five
classes. The isolation probe returned the same reply alone and with
the other slots occupied.

## Validation on DGX Spark

On 2026-12-20 the initial two- and four-node templates served the revisions
linked above. All 91 weight files matched their published SHA-256 hashes. On each
deployment, all nine API checks passed. The server made a tool call and
used its result on the following turn. Cancelled and resumed conversations
matched cold replays. Cold prompts of 519, 2,097, 8,320 and 33,186 tokens
each reported zero cached tokens. The 1M-token setting is the configured
capacity.

Within each deployment, DSpark and plain greedy decoding returned identical
text and token counts on three repetitions of the prose, code, JSON, math
and chat prompts. The two node counts produced different continuations.
A separate 256-token reply was identical alone and with every slot busy.
All six launches had matching operation streams and zero process swap on
every rank.

The two-Spark build uses compensated attention during staged prefill.
It keeps the original expert selection rule, checkpoint precision
and full target verification. Floating-point rounding changes can
produce different greedy continuations across builds. The
[numerical comparison](../deepseek_v41_avifenesh_plan.md#two-spark-numerical-check)
covers full-vocabulary KL, next-token loss and agreement with a
higher-precision main attention calculation.

The [two-Spark campaign](../deepseek_v41_avifenesh_plan.md#adaptive-proposal-width-on-two-sparks)
passed the standard 256-token checks for all five prompt classes.
All 15 greedy replies matched plain decoding. All nine API checks
passed, and the 12 cold prompts reported zero cached tokens.
