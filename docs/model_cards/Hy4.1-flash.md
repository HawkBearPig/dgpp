# Tencent Hy4.1-flash

The [four-node template](../../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
uses [Tencent's BF16 checkpoint](https://huggingface.co/tencent/Hy4.1-flash/tree/0db369642c550cab91645d0c4a6bc1739da2ac0c)
with the included vision tower, tokenizer and chat template. It uses the
native `hy_v4_flash` engine. No Python model code is loaded at serving time.

## Start the service

Use the [setup guide](../getting-started.md) to set the site environment.
Point the launcher at the template from the primary checkout.

```bash
config=deploy/cluster_hy4.1-flash_bf16_w4.example.json
.venv/bin/python scripts/download_model.py --config "$config"
.venv/bin/python scripts/download_model.py --config "$config" --verify-only
scripts/dgpp-cluster doctor --config "$config"
scripts/dgpp-cluster up --config "$config" --ready-timeout 3600
```

Allow about 411 GiB for the checkpoint at each independent Hugging Face
cache. Each rank builds a separate local resident image. Use a local SSD
for `DGPP_RESIDENT_CACHE_DIR`. Allow at least 110 GiB per rank for the
original weight form or 90 GiB for BF12. Keeping both images needs their
combined space. The initial load reads strided slices of the expert
matrices, so shared network storage can make that load much slower than a
restart. Look for the image chunk count and the actual resident bytes in
each rank log.

## Weight and cache settings

The template sets `engine.bf16_weights` to `bf12`. Each packed row keeps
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
Admission reserves prompt and output space. Reduce the response limit
when sending multiple long requests together. The checkpoint's
1,048,576 position limit is separate from this pool. Keep
`engine.kv_dtype` at `bf16`, `engine.dense_weights` at `checkpoint` and
`engine.ngram_table` at `resident`.

## DFly2.1

The template enables the five-layer assistant embedded in the checkpoint.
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
In the four-rank template, captured single-request decode prepares
the [output weights](../hy41_speculative.md#keep-the-head-in-registers)
while the GPUs sum the latent activations. The verifier and the
two weight readers stay in place. Prefill and multi-request graphs
retain their previous projection paths.

### Sixteen simultaneous requests

For sustained batches, copy the four-node template and change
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

The [four-node campaign](../benchmarks.md#serving-performance) used the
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

Use `tencent/Hy4.1-flash` as the model ID on `/v1/chat/completions`.
The template supports reasoning, tool calls and images. For a direct
answer set `reasoning_effort` to `no_think`. The default thinking setting is
`high`. The API accepts `none` as an alias for `no_think` and maps
`chat_template_kwargs.enable_thinking` to the same two levels. An explicit temperature of zero selects greedy generation. The
checkpoint defaults to sampling at temperature 0.9 with no top-k cutoff.

```bash
curl -sS http://127.0.0.1:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tencent/Hy4.1-flash","messages":[{"role":"user","content":"What is 17 times 19?"}],"reasoning_effort":"no_think","temperature":0,"max_tokens":64}'
```

Send still images as supported image content parts in user messages.
The processor assigns a newline token after each merged patch row. Its
three rotary coordinates and the following text position survive prompt
splits and cache reuse. Video inputs are unsupported. See the
[processor and tool contract](../hy41_flash_text.md),
[native forward](../hy41_flash_native.md) and
[attention details](../hy41_attention.md).
