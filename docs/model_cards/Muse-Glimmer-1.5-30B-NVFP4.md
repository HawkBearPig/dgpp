# Muse Glimmer 1.5 30B NVFP4

For the weight-only checkpoint with Meta's BF16 vocabulary matrices,
see [NVFP4A16 Hybrid](#nvfp4a16-hybrid).

## Meta NVFP4

Cache both the [ModelOpt target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
and its [NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on every rank. Select the [one-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w1.example.json),
[two-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w2.example.json)
or [four-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json)
template. From rank 0, prepare the [downloader](https://github.com/HawkBearPig/dgpp/blob/master/docs/release-install.md#4-prepare-the-checkpoint)
and run it with that template. It prepares both checkpoints. Use
`--verify-only` if both are already present on every node. The first
launch writes a local image of the text layers.

```sh
cfg=deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json
.venv/bin/python scripts/download_model.py --config "$cfg"
scripts/dgpp-cluster doctor --config "$cfg"
scripts/dgpp-cluster up --config "$cfg"
```

The examples share 524,288 BF16 KV positions across eight requests. The
model's positional ceiling is 1,048,576. All layers retain paged keys and
values, including those that read only the latest 2,048 tokens. Set
`engine.activations` to `native` for the checkpoint's static input scales
on the MLP. Attention and the vocabulary head use BF16 inputs. With four
ranks, adjacent ranks share a KV head and compute different query heads.
See the [checkpoint and execution notes](../muse_glimmer_plan.md).

## NVFP4A16 Hybrid

The [hybrid target](https://huggingface.co/HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid)
pairs [Xylolabs' NVFP4 projections](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-NVFP4)
with the untied embedding and output head from
[Meta's BF16 release](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
Use the [one-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w1.example.json),
[two-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w2.example.json)
or [four-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w4.example.json)
template. The download command prepares the hybrid and Meta's NVFP4
assistant. Serving needs only these two snapshots.

```sh
cfg=deploy/cluster_muse-glimmer-1.5-30b_nvfp4a16-hybrid_w4.example.json
.venv/bin/python scripts/download_model.py --config "$cfg"
scripts/dgpp-cluster doctor --config "$cfg"
scripts/dgpp-cluster up --config "$cfg"
```

Set the request's `model` to
`HawkBearPig/Muse-Glimmer-1.5-30B-NVFP4A16-Hybrid`. The templates retain
eight slots and the shared 524,288-token BF16 KV pool. The idle prefill
floor is 4,096 tokens. All text projections
take BF16 activations. The loader reads the precision map from the
checkpoint, preserving each projection's scale.

The templates use `engine.bf16_weights: "bf12"`. DGPP losslessly packs
the embedding and output head during startup. Both target and assistant
read those packed weights. Together they use 4.04 GB on one node, down
from 5.38 GB. The embedding is replicated and the head is split by
vocabulary row across nodes. To keep the original BF16 representation,
use `engine.bf16_weights: "checkpoint"`. The
[execution notes](../muse_glimmer_plan.md#nvfp4a16-hybrid) describe the
kernel and memory choices.

## Requests

Use `/v1/chat/completions` with the model ID from the selected template.
The native chat template accepts
`reasoning_effort` values `low`, `medium`, `high` and `xhigh` (default).
It has no thinking-off switch. The service routes private messages to
`reasoning_content`, visible commentary and replies to `content`, and
ATEM invocations to `tool_calls`. Automatic, `none`, `required`, named
`tool_choice`, `parallel_tool_calls`, custom tool grammars, and
`response_format` (`json_object` and `json_schema`) are enforced through
constrained decoding. The raw completion endpoint accepts unformatted prompts.

Send images as inline PNG, JPEG or WebP data URIs in `image_url` parts.
The server limits an image to 1,024 merged visual tokens (256 at low
detail), below the checkpoint processor's 4,096-token maximum. With
native video enabled, send inline MP4 or WebM in `video_url`. The
processor samples at two frames per second by default, up to 600 frames,
and uses up to 256 visual tokens per temporal pair. The request byte
limits in the [configuration guide](../configuration.md) also apply.

## Speculative decoding

The [Muse reference](https://github.com/meta-models/muse-inference)
uses a block assistant. DGPP projects five target states into the
assistant's context, shares the raw target embedding, and selects draft
candidates with a two-bit copy of the head. The target verifies proposed
tokens with its full output head, NVFP4 for Meta's target and losslessly
encoded BF16 for the hybrid. The assistant advertises a 16-row
block. The engine runs an anchor and seven masks within its eight-row
rollback capacity. The screen rescores up to eight blocks of 128
candidates per rank. One and two nodes verify the full proposal block.
Four nodes adapt verification depth from one to seven proposals.
To compare with plain decoding, use
`--knobs=--no-dflash` on the same template.

## Measured performance

The figures below cover Meta’s NVFP4 target. Each [campaign](../benchmarks.md#workload-and-timing) ran the corresponding
shipped template on the GB10 cluster on 2026-12-19 UTC. All three used
[source `0277e24d1a9a`](https://github.com/HawkBearPig/dgpp/commit/0277e24d1a9a1f77668a57ce3e485313faafd464) and server SHA-256
`2e11fda6bb5d36c95fc93992ef96c08c161385df05bb6a3ed7f61f6a1cc82699`. The [execution notes](../muse_glimmer_plan.md) identify
the target and assistant revisions.

### Decode

These are median engine tokens per second over three repetitions of each
class, counting only decode steps. The completion endpoint generated
visible text at temperature zero with a 256-token cap. C is concurrent
requests. Each deployment returned 225 visible replies with zero reasoning
tokens. [Service-level wall rates](../benchmarks.md#serving-performance)
include prefill and queueing.

| Nodes | Class | C1 | C2 | C4 | C8 |
|---:|---|---:|---:|---:|---:|
| 1 | Prose | 21.4 | 46.7 | 80.5 | 131.4 |
| 1 | Code | 60.6 | 92.9 | 185.8 | 239.6 |
| 1 | JSON | 62.0 | 119.4 | 148.0 | 296.8 |
| 1 | Math | 38.9 | 84.5 | 119.4 | 220.3 |
| 1 | Chat | 23.1 | 48.8 | 92.5 | 154.9 |
| 2 | Prose | 40.5 | 73.2 | 130.8 | 203.4 |
| 2 | Code | 94.5 | 157.4 | 267.5 | 421.9 |
| 2 | JSON | 109.7 | 184.1 | 259.1 | 503.9 |
| 2 | Math | 81.6 | 139.9 | 208.1 | 333.1 |
| 2 | Chat | 40.5 | 88.4 | 156.9 | 243.6 |
| 4 | Prose | 71.9 | 122.8 | 195.9 | 316.3 |
| 4 | Code | 147.9 | 253.1 | 358.4 | 552.7 |
| 4 | JSON | 185.9 | 346.5 | 358.0 | 648.3 |
| 4 | Math | 148.0 | 209.3 | 329.1 | 513.1 |
| 4 | Chat | 72.1 | 129.3 | 230.1 | 369.9 |

The two-node C1 measurements illustrate how acceptance affects throughput.
Across the three repetitions, mean time per pass varied from 52.89 to
52.97 ms across classes. Prose and chat each committed 2.14 tokens per
pass, math 4.32, code 5.00 and JSON 5.80. These averages divide total
decode tokens or elapsed decode time by total passes for each class.

### Cold prefill

Median seconds over three distinct prompts per target length. The chat
endpoint used the template's default reasoning setting. Every measured
prompt reported zero cached tokens.

| Nodes | ~512 | ~2K | ~8K | ~32K |
|---:|---:|---:|---:|---:|
| 1 | 0.223 | 0.948 | 4.993 | 19.933 |
| 2 | 0.177 | 0.712 | 3.427 | 14.333 |
| 4 | 0.156 | 0.583 | 2.642 | 10.491 |

### Checks

The JSON count covers complete objects across 45 responses. The greedy
comparison requires all three repetitions of a class to agree in text
and token count in both the shipped and plain configurations. Isolation
compares the first prompt alone and alongside seven other requests.

| Nodes | Campaign UTC | JSON objects | Greedy classes matching plain | Isolation |
|---:|---|---:|---:|---|
| 1 | 20:57–22:13 | 345 | 5/5 | identical |
| 2 | 20:12–20:57 | 345 | 5/5 | identical |
| 4 | 19:43–20:12 | 348 | 5/5 | identical |
