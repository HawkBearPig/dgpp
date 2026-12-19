# Muse Glimmer 1.5 30B NVFP4

Cache both the [ModelOpt target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
and its [NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on every rank. Select the [one-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w1.example.json),
[two-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w2.example.json)
or [four-node](../../deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json)
template. The first launch writes a local image of the text layers.

```sh
cfg=deploy/cluster_muse-glimmer-1.5-30b_nvfp4_w4.example.json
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

## Requests

Use `/v1/chat/completions` with the model ID
`meta-models/Muse-Glimmer-1.5-30B-NVFP4`. The native template accepts
`reasoning_effort` values `low`, `medium`, `high` and `xhigh` (default).
It has no thinking-off switch. The service routes private messages to
`reasoning_content`, visible commentary and replies to `content`, and
ATEM invocations to `tool_calls`. Automatic tool choice is available.
Forced calls and schema-constrained generation are unavailable.
The raw completion endpoint accepts unformatted prompts.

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
tokens with its original NVFP4 head. The assistant advertises a 16-row
block. The engine runs an anchor and seven masks within its eight-row
rollback capacity. The screen rescores up to eight blocks of 128
candidates per rank. One and two nodes verify the full proposal block.
Four nodes adapt verification depth from one to seven proposals.
To compare with plain decoding, use
`--knobs=--no-dflash` on the same template.
