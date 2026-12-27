# Hy4.1-flash

DGPP runs [Tencent's BF16 checkpoint](https://huggingface.co/tencent/Hy4.1-flash/tree/0db369642c550cab91645d0c4a6bc1739da2ac0c)
and [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4/tree/1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9)
in the same native `hy_v4_flash` engine. Both include the vision tower,
tokenizer, chat template and DFly2.1. No Python model code is loaded at serving time.

| Checkpoint | Sparks and deployment template | Shared KV tokens | Engram tables |
| --- | --- | ---: | --- |
| RadixArk NVFP4 | [1](../../deploy/cluster_hy4.1-flash_nvfp4_w1.example.json) | 311,296 | File-backed, preferably on local NVMe |
| RadixArk NVFP4 | [2](../../deploy/cluster_hy4.1-flash_nvfp4_w2.example.json) | 262,144 | Eight resident heads per rank |
| RadixArk NVFP4 | [4](../../deploy/cluster_hy4.1-flash_nvfp4_w4.example.json) | 942,080 | Four resident heads per rank |
| Tencent BF16 | [4](../../deploy/cluster_hy4.1-flash_bf16_w4.example.json) | 262,144 | Four resident heads per rank |

## Start the service

Use the [setup guide](../getting-started.md) to set the site environment.
Select a template above. For example, to serve RadixArk on two nodes,
run these commands from the primary checkout.

```bash
config=deploy/cluster_hy4.1-flash_nvfp4_w2.example.json
.venv/bin/python scripts/download_model.py --config "$config"
.venv/bin/python scripts/download_model.py --config "$config" --verify-only
scripts/dgpp-cluster doctor --config "$config"
scripts/dgpp-cluster up --config "$config" --ready-timeout 3600
```

Each independent Hugging Face cache needs about 212 GiB for RadixArk or
411 GiB for Tencent. Set `DGPP_RESIDENT_CACHE_DIR` to a local SSD on each
node. Use a separate allowance for the resident weight image on each node.

## RadixArk NVFP4

Allow 92 GiB for the resident image on one node, 96 GiB per node on two,
or 51 GiB per node on four. The one-node template also uses
`engine.ngram_table=mmap`. Set [`DGPP_NGRAM_CACHE_DIR`](../configuration.md#local-n-gram-tables)
to a local SSD with another 119 GiB free. The first start copies the four
BF16 Engram tables. Subsequent starts reuse the files. With this setting
unset, reads go to the checkpoint files directly. Random reads from
network storage can dominate generation time. On two and four nodes
leave `engine.ngram_table` at `resident`.

DGPP detects the ModelOpt configuration and uses NVFP4 matrix products
for the 41 routed layers. Keep `engine.dense_weights=checkpoint`
and `engine.bf16_weights=bf12`. Lossless BF12
applies to eligible BF16 weights. The packed expert codes, E4M3 block
scales and FP32 calibration values come directly from the checkpoint.
All ranks share the work of each selected expert. Each rank owns 1,536,
768 or 384 intermediate channels on one, two or four nodes respectively.
See [NVFP4 placement and validation](../hy41_nvfp4_plan.md).

## Tencent BF16

Allow at least 110 GiB per rank for the
original weight form or 90 GiB for BF12. Keeping both images needs their
combined space. The initial load reads strided slices of the expert
matrices, so shared network storage can make that load much slower than a
restart. Look for the image chunk count and the actual resident bytes in
each rank log.

The Tencent template sets `engine.bf16_weights` to `bf12`. Each packed row keeps
the BF16 sign and fraction and represents its exponents relative to a
local window. Exceptions and fallback rows retain all original bits.
The loader packs the routed experts, Engram tables, vocabulary head and
eligible projections directly in bounded chunks. Set the key to
`checkpoint` to use original BF16 throughout. The file on disk stays
unchanged. Both modes keep the router, token embedding, direct KV
projection, first dense MLP down projection and vision tower in
their checkpoint formats. Every row of that single dense down
projection needs the codec's original-row fallback. The dual
`bf12+bf16` mode would exceed node memory.

All four nodes participate in each selected expert. Each GPU has 384 of
the 1,536 intermediate channels and owns four entire Engram hash heads per
table. One and two GB10s cannot hold the resident model even with BF12.
See the [placement and validation notes](../hy41_flash_plan.md).

The template reserves 262,144 BF16 latent cache positions shared by
up to eight requests. If you switch to original BF16 weights, also
reduce `engine.kv_capacity` to 65,536 or less and check the rank plans.
Keep `engine.dense_weights` at `checkpoint` and `engine.ngram_table` at
`resident`.

## KV cache

All four templates use `engine.kv_dtype=bf16`. The pool is shared across
eight slots. Admission reserves space for the prompt and response together.
Each request is also limited to 1,048,576 positions. The RadixArk pools
use most of the memory on otherwise idle 128 GB Sparks. Check available
memory on every rank and reduce `engine.kv_capacity` if other processes
need room. One Spark has more space for KV than two because it reads the
Engram tables from disk. Those reads can slow down prefill and decode.

For FP8 set `engine.kv_dtype` to `fp8` in a copy of the template. To try
it at the same pool size without editing the file, run

```bash
scripts/dgpp-cluster up --config "$config" --knobs="--kv-dtype fp8" --ready-timeout 3600
```

Check for `kvdt=fp8`, `pfattn=fp8` and `dcattn=fp8` in every rank's
startup log. The server selects native FP8 attention for prefill, decode,
DFly proposals and verification. If you set `engine.prefill_attention`
or `engine.decode_attention` explicitly, each must match the KV format.
Both attention products use E4M3 tensor cores directly on the cached
latents. Rotary channels and sparse index keys stay BF16. With vision and
DFly enabled, the per-rank cache payload falls from 67,840 to 46,504 bytes
per token. This saves about 31% of cache memory at fixed capacity. Increase
`engine.kv_capacity` separately to use the savings for longer contexts.
Changing precision can change token choices and draft acceptance.

## DFly2.1

All four templates enable the five-layer assistant embedded in the checkpoint.
It proposes three tokens. Each request can verify zero to three proposals
on the next step, depending on their confidence and the observed tokens
committed per step. To use plain decoding, set `engine.mtp` to `false`
and remove `mtp_depth` and the `mtp_schedule*` settings.

The [batch policy](../hy41_projection.md#scheduling-dfly-across-a-batch)
applies to adaptive, per-request greedy verification on four nodes
with depth three and up to eight configured slots. Once every request
has confidence scores and a known output budget, the scheduler caps
each prefix so the target can still emit its final token. At graph
widths two through four it compares the expected progress per
millisecond of the captured batch sizes. Wider graphs keep the
adaptive row price. Sampled requests keep the regular scheduler.

For a single greedy request under the same settings, the
[scalar policy](../hy41_speculative.md#scalar-verification-using-the-existing-shard-winners)
uses the confidence head and the gap between the two best vocabulary
shard winners to choose how many drafts to verify. Both scores are
already available after a scalar draft. The regular scheduler handles
the initial draft and transitions from a batch until those scores
are available.

Use `engine.decode_graph=true`, `engine.mtp=true` and an explicit
`engine.mtp_depth` between 1 and 7 for drafting. A depth of three verifies up to
four rows per request, so eight slots fit the 32-row decode batch.
For depth seven use at most four slots. The draft reads the last
accepted target hidden state and selected groups from five target
layers. The target verifier commits the accepted prefix and discards
the rest. Prefix entries include the draft's input state.

Keep `engine.draft_head=exact` and `engine.mtp_head=checkpoint`. Each
draft position applies a learned correction conditioned on the preceding
token. Screening before the correction can discard the winning token.
DFly proposes greedily, including when sampling from the target. The
token verifier then accepts the proposal with its target probability
and draws from the residual distribution on rejection. A sampled draft
distribution and lookup tail are unsupported.

The [four-rank verification study](../hy41_speculative.md) traces the
attention reads, target exchanges and sequential draft corrections
at the widths the adaptive scheduler chooses for a single request.
In the four-rank templates, captured single-request decode prepares
the [output weights](../hy41_speculative.md#keep-the-head-in-registers)
while the GPUs sum the latent activations. The verifier and the
two weight readers stay in place. Prefill and multi-request graphs
retain their previous projection paths.

### Sixteen simultaneous requests

For sustained batches on Tencent BF16, copy the four-node template and change
`engine.max_concurrency` and `engine.queue_limit` to 16. Keep
`engine.mtp=true`, set `engine.mtp_depth=1` and remove the
`mtp_schedule` key and all `mtp_schedule_*` keys. This reserves
two verification rows per request. The same 262,144-token pool
now serves twice as many clients. With even sharing, the average
prompt plus output budget is 16,384 tokens per request, before
rounding to cache blocks. Check the admission limits and outstanding
requests before sending long histories.

Use this setting when total throughput matters most. With only
one active request, three proposals yielded faster code and math
completions in the [scheduling controls](../hy41_flash_plan.md#scheduling-against-the-revised-pass-cost).
The one-proposal setting handled chat well even with few clients.
The [fixed-corpus comparison](../hy41_projection.md#width-sweep-on-the-release-build)
covers both plain and one-proposal decode through sixteen clients.
Those diagnostics extend the idle admission wait to keep each
burst together. Keep the default wait for interactive use.

## Measured performance

The [Tencent BF16 four-node campaign](../benchmarks.md#serving-performance) used the
shipped eight-slot template with adaptive DFly2.1. Across five prompt
classes, median engine decode ranged from 53.2 to 84.6 tokens/s with
one client and from 136.9 to 184.8 tokens/s with eight. Median cold
prefill was 1.034 seconds at 2K, 3.490 seconds at 8K and 13.304 seconds
at 32K. The [long-context test](../benchmarks.md#long-context) reached
59.5 decode tokens/s at the 256K bucket.

The serving sweep disabled thinking. The [quality evaluation](../benchmarks.md#quality-and-correctness)
used high reasoning effort. On 75 of 164 HumanEval tasks the model used
the entire 2,048-token allowance before emitting visible code.

## Requests

Use the served model ID on `/v1/chat/completions`, either
`RadixArk/Hy4.1-flash-NVFP4` or `tencent/Hy4.1-flash`.
The template supports reasoning, tool calls, images and video. For a direct
answer set `reasoning_effort` to `no_think`. The default thinking setting is
`high`. The API accepts `none` as an alias for `no_think` and maps
`chat_template_kwargs.enable_thinking` to the same two levels. An explicit temperature of zero selects greedy generation. The
checkpoint defaults to sampling at temperature 0.9 with no top-k cutoff.

```bash
curl -sS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"RadixArk/Hy4.1-flash-NVFP4","messages":[{"role":"user","content":"What is 17 times 19?"}],"reasoning_effort":"no_think","temperature":0,"max_tokens":64}'
```

### Images and video

Both checkpoints accept a mix of text, `image_url` and `video_url` in a
user message. The default build decodes inline MP4 and WebM with FFmpeg.
Check for `video` in `GET /v1/models` under `input_modalities`. The
following example reads a local file on the client.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

api = "http://127.0.0.1:18080/v1"
model = json.load(urlopen(api + "/models"))["data"][0]["id"]
data = base64.b64encode(Path("clip.mp4").read_bytes()).decode("ascii")
parts = [
    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + data, "fps": 2}},
    {"type": "text", "text": "What changes from the first frame to the last?"},
]
body = {"model": model, "messages": [{"role": "user", "content": parts}],
        "reasoning_effort": "no_think", "temperature": 0, "max_tokens": 256}
req = Request(api + "/chat/completions", data=json.dumps(body).encode(),
              headers={"Content-Type": "application/json"})
print(json.load(urlopen(req))["choices"][0]["message"]["content"])
```

The default is 2 fps. Lower `fps` to spend fewer prompt tokens on a long
clip. DGPP samples the full time span, with up to 2,048 frames and 60,000
visual tokens per clip. The request also needs room for the surrounding
text and the response. Only visual content enters the model. See
[video limits and cache behavior](../vision.md#hy41-flash) for details.

The processor assigns a newline token after each merged patch row. Its
three rotary coordinates and the following text position survive prompt
splits and cache reuse. See the
[processor and tool contract](../hy41_flash_text.md),
[native forward](../hy41_flash_native.md) and
[attention details](../hy41_attention.md).
