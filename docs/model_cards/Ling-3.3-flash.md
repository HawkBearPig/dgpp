# Ling 3.3 Flash NVFP4

The [Xylolabs checkpoint](https://huggingface.co/Xylolabs/Ling-3.3-flash-NVFP4/tree/9a343b5141d6b432f25f52dc97b1983a8b080189)
uses packed NVFP4 for its routed experts and BF16 for the other projections.
DGPP reads the original safetensors, tokenizer and chat template. Keep
the entire snapshot together, including the index and the global shard.

## Run on four Sparks

Use the [four-node configuration](../../deploy/cluster_ling-3.3-flash_nvfp4_w4.example.json)
with the site settings from [Getting started](../getting-started.md).
The 318.3 GiB checkpoint exceeds the memory of one or two Sparks.
The example shares 1,048,576 BF16 KV positions across eight requests
and reserves up to 8,192 output tokens per request by default. Retrieval
has been checked through 33,074 prompt tokens. For a populated Hugging
Face cache, run

```bash
cfg=deploy/cluster_ling-3.3-flash_nvfp4_w4.example.json
python3 scripts/download_model.py --config "$cfg" --verify-only
scripts/dgpp-cluster up --config "$cfg" --bin build-release/dgpp-serve
```

Use the same configuration and binary with `dgpp-cluster down` to stop it.
Allow space in the resident cache for about 81 GiB per rank at first boot.
The launcher extends its startup wait to one hour when it detects an
incomplete cache. On slower shared storage, pass `--ready-timeout` in
seconds to allow more time.

The template uses `engine.bf16_weights=bf12+bf16` to accelerate decoding.
It keeps the BF16 matrices for prefill and builds lossless packed copies
of the combined KDA input and the KDA output, the input and output
projections of sparse attention, the dense feed-forward gate and up
projections, and the vocabulary projection. Setting this key to
`checkpoint` reduces the four-node example's memory plan by 5.72 GiB
per rank, including 0.60 GiB of pinned staging. Both settings keep the
routed experts in NVFP4.

The plain template leaves the drafter unloaded. Its KDA decode projection
reads the adjacent query, key, value, beta, decay and output gate rows in
one pass. Prefill retains the individual BF16 projections.

On four ranks the W4A16 routed expert path builds its work list on
the GPU. For prefill chunks of 128 through 512 tokens, it divides
each expert's rows into 32-row tiles. Above 512 tokens it uses
64-row tiles and computes gate, up and SwiGLU together. The fused
kernel retains the separate projections' BF16 rounding and writes
FP32 down-projection partials for the ordered sum. To compare with
the original grouped grid, set `engine.expert_tile_list=false`.

In captured decode steps with up to eight rows, residual normalization
can read its weights while the tensor-parallel reduction runs. It waits
for the reduction before reading either activation. The reduction order
and the normalization sum in double precision stay the same.

## Speculative decoding

The [DSpark template](../../deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json)
adds the [separate BF16 drafter](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/75169994ab632375fed7c84011b090390ab04abc).
The target snapshot includes the draft configuration alone. Each rank
needs the separate bundle with `config.json` and `draft_model.safetensors`
in its model cache. Use the same launch commands with
`cfg=deploy/cluster_ling-3.3-flash_nvfp4_w4_dspark.example.json`.
Select `engine.dflash_model` and keep `engine.mtp=false`. This is the
Ling MLA architecture on four ranks with checkpoint precision.

The three-layer drafter reads the target residuals after layers 55, 63
and 71 (zero-based), projects them into context features and stores
a BF16 latent per layer in the paged cache. It attends to up to 2,048
prior positions plus the current five-row block. Temporary queries
use their own page. Prefix reuse copies all three latent planes.
The draft shares target embeddings and the sharded vocabulary head.
Its Markov head conditions proposals on their predecessors. Confidence
scores choose the verification depth. Each target pass commits only the
accepted prefix and supplies the correction or bonus token. The default
greedy proposal uses the target probability for sampled verification.
A sampled completion can consume different random draws from plain decode.
For greedy comparisons, hold request order and prefill budgets fixed.
Concurrent arrivals can change prefill batch shapes and the greedy result,
even with the plain template.

Eight feeds require space for 48 tokens. The scheduled verifier limits
batches to 32 target rows to keep the short-context kernels available.
The full KV pool alone adds 3.375 GiB per node for draft latents.
The weights, recurrent rollback snapshots and graphs require additional
space. Check memory on each node before starting. The first load builds
rank-local draft images when the resident cache is enabled. Use the
plain template to recover memory and avoid speculation overhead for
workloads with little proposal reuse.

## Chat

The Bailing template enables thinking by default. All nonzero reasoning
effort levels enable the same thinking mode. Reasoning tokens count
toward `max_tokens`, so a short limit can leave no visible answer.
For a direct response,
use `"reasoning_effort": "none"` or send the template switch to
`/v1/chat/completions` as shown below.

```json
{
  "model": "Xylolabs/Ling-3.3-flash-NVFP4",
  "messages": [{"role": "user", "content": "What is the capital of France?"}],
  "chat_template_kwargs": {"enable_thinking": false},
  "temperature": 0,
  "max_tokens": 32
}
```

Use the OpenAI tool schema and carry the call IDs into the matching tool
results. The template preserves earlier reasoning by default. Set
`chat_template_kwargs.preserve_thinking` to false to drop it on earlier turns.
Both the end-of-text and end-of-role tokens stop generation.

## Images and video

Attach inline PNG, JPEG or WebP images with `image_url`. The default build
also accepts MP4 and WebM clips with `video_url`. Check `input_modalities`
on `/v1/models` for the active build. The encoder processes video frames
in pairs. A brief change in the last frame can be hard to distinguish
from the frame paired with it. See [media inputs](../vision.md) for the
data URI format, visual token budgets and sample selection.

See the [implementation record](../ling33_flash_plan.md) for placement and validation.
