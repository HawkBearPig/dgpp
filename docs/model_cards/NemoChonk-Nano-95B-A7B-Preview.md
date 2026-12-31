# NemoChonk Nano 95B A7B Preview on GB10

DGPP reads [Mistral's consolidated checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)
directly. The snapshot contains four safetensors shards, their index,
`params.json` and `tekken.json`. The draft layer and Pixtral encoder
are part of the same checkpoint.

## Choose a deployment

Each template provides eight request slots sharing a 1,048,576-token
pool. Choose the file for the number of available Sparks. All ranks
need access to the 58.94 GiB checkpoint. Put the resident cache on
local NVMe even when sharing the checkpoint over the network.

| Nodes | Deployment | Resident images per rank | Recurrent state per slot per rank |
|---:|---|---:|---:|
| 1 | [Single Spark](../../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w1.example.json) | 57.61 GiB | 27.09 MiB |
| 2 | [Two Sparks](../../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w2.example.json) | 31.30 GiB | 13.55 MiB |
| 4 | [Four Sparks](../../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w4.example.json) | 18.14 GiB | 6.77 MiB |

The disk figures include the target, draft and vision weights. The
running model also needs memory for the lossless BF12 decode copies,
the draft vocabulary screen, 5.80 GiB of sparse K/V and index data,
recurrent rollback state, prefix snapshots, graphs and scratch.
The first load builds the three resident images for that world size
and rank. Later launches reuse them.

After configuring the site, verify the existing snapshot and start
the one-node template with the following commands.

```sh
cfg=deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w1.example.json
python3 scripts/download_model.py --config "$cfg" --verify-only
scripts/dgpp-cluster doctor --config "$cfg"
scripts/dgpp-cluster up --config "$cfg"
```

Use `scripts/dgpp-cluster down --config "$cfg"` to stop it. For the
plain target, add `--knobs=--no-mtp` to the launch command.

## Requests

Use `/v1/chat/completions` for text, [inline images](../vision.md)
and function tools. Set `reasoning_effort` to `low`, `high` or `max`.
The default is `high`. The sampling defaults are temperature 1, top-p 1
and min-p 0.005. Temperature zero gives greedy decoding.

Return each assistant message with its `reasoning_content`. The prompt then
keeps the model's reasoning, as Mistral's tokenizer library does.

Nano can spend its [output budget](../optimizing_performance.md#output-and-reasoning)
on reasoning before producing a visible answer. In a one-node greedy
image test, repeating `Context.` 1,200 times led to repeated text during
reasoning even at low effort, with drafting both on and off.

```sh
curl -sS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistralai/NemoChonk-Nano-95B-A7B-Preview",
       "messages":[{"role":"user","content":"Name the capital of France."}],
       "reasoning_effort":"low","temperature":0,"max_tokens":128}'
```

Use the site's configured host and port if they differ. A user message
can interleave text and PNG, JPEG or WebP data URIs. The Tekken v15
frontend supports parallel function calls. Return one result for each
call in the order the calls appeared. To steer the next reply, send a
user message directly after the last tool result. DGPP groups consecutive
user messages into one instruction and separates their text with a blank line.

## Parallel agent capacity

Consider five overlapping calls on the two-node template with
[`full` admission](../optimizing_performance.md#context-and-admission).
The table holds the prompts and reasoning effort constant and varies only
the output limit each client sends.

| Output limit per call | Space reserved for five outputs | Share of the template's pool |
|---:|---:|---:|
| 131,072 tokens | 655,360 tokens | 62.5% |
| 32,768 tokens | 163,840 tokens | 15.625% |

The smaller limit leaves 491,520 more tokens for prompts and cached
histories. It also gives each call less room for reasoning and the final
answer. These figures describe reservations before block rounding and
snapshot overhead. Actual completion lengths and speed depend on the
workload.

With Nano's bundled draft, each additional 1,048,576 tokens of shared
KV capacity costs about 5.8 GiB per node. Nano's individual context
limit stays at 1,048,576 tokens. The [memory plan by node count](../nemochonk_nano_plan.md#placement)
also shows how many snapshots the same prefix budget buys on one, two
and four nodes. See [prefix caching](../optimizing_performance.md#prefix-caching)
for how those snapshots and the pool work together.

## Precision and drafting

Keep `engine.activations` at `native` and `engine.kv_dtype` at `fp8`.
The router selects ten experts by adding the bias to sigmoid scores.
The mixture weights use the unbiased scores. Each routed expert uses
the checkpoint's packed MXFP4 weights and dynamic MXFP8 inputs. The
loader converts only matrices paired with `qscale_weight` to MXFP8
using the supplied power-of-two scales. GDP, the embeddings, output
head and vision tower retain BF16 weights.

The templates enable the bundled three-step draft. Its two-bit
vocabulary screen shortlists candidates for rescoring with original
weights. The target verifies proposals with the full vocabulary.
Use `engine.draft_head` set to `exact` to score the full vocabulary
on the draft as well. See the [implementation notes](../nemochonk_nano_plan.md)
for weight placement and the differences between Nano and Flash.

## Measurements

Each deployment ran the full
[benchmark campaign](../benchmarks.md#workload-and-timing) during
December 21–22, 2026 UTC. The release build used base `693b1783d986` plus
the port and optimizations in tree `65455e35370395fee18d70c73e7dee83bef2d14c`.
The server SHA-256 was
`1b27b53ce423088614c58bb7f4958a924098fc27e7bc5541823f4c297dac41ef`.

### Decode

Engine tokens per second exclude prefill and queueing. Each range
spans five class medians, with three repetitions per class at the
256-token output budget.

| Sparks | C1 | C2 | C4 | C8 |
|---:|---:|---:|---:|---:|
| 1 | 39.9–69.7 | 65.9–114.8 | 102.0–156.6 | 140.9–220.3 |
| 2 | 65.4–114.1 | 109.7–197.4 | 167.2–262.6 | 257.2–394.5 |
| 4 | 113.9–189.4 | 193.6–345.7 | 296.4–479.2 | 445.7–679.3 |

### Cold prefill

These are median engine seconds for three distinct prompts per target
length. Each prompt started with zero cached tokens.

| Sparks | 512 | 2K | 8K | 32K |
|---:|---:|---:|---:|---:|
| 1 | 0.275 | 0.654 | 2.347 | 9.083 |
| 2 | 0.175 | 0.460 | 1.687 | 6.530 |
| 4 | 0.125 | 0.363 | 1.367 | 5.274 |

For the effect of each optimization on identical prompts, see the
[paired tests](../nemochonk_nano_plan.md#release-comparison-before-the-campaigns).
The [mixed serving tests](../nemochonk_nano_plan.md#mixed-serving)
also measured the pause in an active stream when a new prompt arrived.

The [quality and transcript tables](../benchmarks.md#quality-and-correctness)
include all 564 evaluation items per deployment. The five classes matched
plain greedy decoding, the isolation check matched at one and eight clients,
and each deployment passed all nine API checks. The
[context matrix](../benchmarks.md#long-context) covers up to 512K tokens.
The longest prompt contained 523,768 tokens. The full 1,048,576-token
pool was allocated on each rank but was not filled in this test.
