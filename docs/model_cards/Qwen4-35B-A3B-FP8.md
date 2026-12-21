# Qwen4-35B-A3B-FP8 on DGPP

This documents how DGPP, a C++/CUDA inference engine for DGX Spark, serves
[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
It is not a republished checkpoint. The engine loads the release as shipped,
with no conversion pass.

## The checkpoint, as loaded

The release is 56 GiB in 33 shards. The routed experts are E4M3 codes with
one F32 scale for each 128 × 128 block. The n-gram embedding table is E4M3
with one scale. Every other tensor is BF16: the Gated DeltaNet and attention
projections, the shared experts, the routers, the gated residual, the
embedding, the output head, the draft layer and the vision tower.

The engine decodes every expert code exactly. The templates serve the BF16
decode weights from a lossless 12-bit packing (`bf16_weights`). The one-Spark
template also requantizes the dense projections and the output head to block
FP8 at load (`dense_weights`, `fp8_head`), as the one-Spark Qwen3.8-Flash-Next
templates do. The two-Spark template keeps them BF16.

The release keeps its `tokenizer.json` and its Jinja chat template under
`tokenizer-compat/`. The server and the launcher read them from there.

## Architecture

Qwen4-35B-A3B is the Qwen4 text stack at a hidden width of 2,048 with a
native context of 1,048,576 tokens. It has 40 layers in ten groups of four:
three Gated DeltaNet layers and one sparse attention layer. Every layer ends
in a mixture of experts.

**Gated DeltaNet.** A linear-attention layer with a recurrent state: 16 key
heads and 32 value heads of width 128 behind a causal convolution over four
positions. Its cost per token does not grow with the context.

**Sparse attention.** 16 query heads over 2 key and value heads of width
256. An indexer of four query heads scores compressed keys, one for every
four tokens, and each row attends over the 2,048 tokens it selects.

**Experts.** Each token takes 8 of 256 routed experts and one shared expert,
all 512 wide.

**Gated residual.** Four parallel residual branches are mixed through a
rank-256 projection before and after each sublayer.

**N-gram embedding.** The second layer adds an embedding of the last two and
three tokens, gathered from a table of 160 million rows. On one Spark the
table stays on disk and the server maps it.

**Draft layer.** One extra layer predicts the tokens after the next one from
the last hidden state. The engine verifies its drafts in the next pass.

The vision tower has 27 blocks of width 1,152 and writes image rows at the
text width.

## Serving

| Template | Nodes | Draft | K/V pool | Slots | Memory plan |
|---|---|---|---|---|---|
| [`cluster_qwen4-35b-a3b_fp8_w1`](../../deploy/cluster_qwen4-35b-a3b_fp8_w1.example.json) | 1 | MTP depth 2 | 1,048,576 tokens, FP8 | 8 | 66.4 GiB |
| [`cluster_qwen4-35b-a3b_fp8_w2`](../../deploy/cluster_qwen4-35b-a3b_fp8_w2.example.json) | 2 | MTP depth 3 | 1,048,576 tokens, BF16 | 8 | 61.1 GiB a rank |

The pool is shared. One request can take all of it, or eight requests can
hold 128K tokens each. Both templates name the model `Qwen4-35B-A3B`, which
is what `/v1/models` reports and what a request sends.

On two Sparks the ranks split the experts, the attention heads and the
Gated DeltaNet heads, and each rank holds one of the two key and value heads.

The draft depth is the number of tokens the draft layer proposes for each
pass to verify. A deeper draft commits more tokens when the proposals hold
and costs a row of the pass for each one. On one Spark depth 2 is faster
than depth 3 on prose and chat and slower on JSON, math and code, and the
template takes depth 2. On two Sparks a row costs less: depth 3 is faster
on code, JSON and math and within 2 % of depth 2 on prose and chat, and
the template takes depth 3. `--mtp-depth` changes it at start-up. The
engine's adaptive verify depth (`engine.mtp_schedule`) gains nothing over
these fixed depths on this model.

### Repeatable greedy decoding on one Spark

Set `"qwen4_fp8_batch_parity": true` in the one-Spark template's `engine`
object or pass `--qwen4-fp8-batch-parity` to the server. Both templates
leave the option off. It requires one rank and FP8 dense weights.

This option keeps the solo reduction order for wide decode batches and
processes each prefill request at its own width. It also disables early
prefill admission unless you explicitly enable it. Early admission can
change how a prompt splits into chunks. For the closest match to a solo
request, leave `prefill_early_admission` unset.

The trade-off is lower throughput at higher concurrency. The parity tests
check for repeatable results on the same deployment. They do not measure
accuracy against an independent reference.

## Requests

**Reasoning.** The model thinks by default. Its template takes three effort
levels, `low`, `high` and `xhigh`, and `off` for no reasoning. `high` is the
default. A request names a level in `reasoning_effort`, at the top level or
in `chat_template_kwargs`, and gets that level. `none` and
`enable_thinking: false` also turn reasoning off. The model has no other
level, so the server refuses `minimal`, `medium` and `max` with an error that
lists the levels. `preserve_thinking: false` drops the reasoning of turns
before the last user message.

**Tools.** The model writes a call as a function tag with one parameter tag
for each argument. The server parses calls into `tool_calls`, and
`tool_choice` and strict schemas constrain them. Tool results are rendered in
the order of the calls they answer.

**Images.** The checkpoint's own vision tower reads image parts, and an
image becomes one row for each 32 × 32 pixels of its resized form. See
[vision](../vision.md).

**Sampling.** Without request settings the server uses the checkpoint's
defaults: temperature 1.0, top-p 0.95 and top-k 20.

## The expert re-encode

`engine.prefill_fp8_experts` is an optional second form of the routed
experts. It exists because the block-scaled tensor-core multiply takes
power-of-two scales, and the checkpoint's block scales are arbitrary. With
the setting on, the loader re-encodes each 128 × 128 block under the smallest
power-of-two scale that holds it, and the prefill's routed multiplies run on
that instruction against activations rounded to FP8.

The second rounding moves a weight by up to about 6 % of its value, and the
decode step reads the re-encoded weights as well. In the earlier one-Spark
comparison with `engine.prefill_bf16_partials`, the setting shortened a cold
prefill of 8K tokens from 2.71 s to 2.44 s and of 32K tokens from 10.7 s to
9.82 s, with similar decode speed. It also changes what the model
writes. Greedy answers part from the default's within the first tokens, and
in one of five probes the model with the setting wrote 15 in a list of
primes where the default gives 17 a probability above 0.99. The quality set
does not tell the two apart: with the setting it scores 154 of 164 on
HumanEval, 293 of 300 on GSM8K and 100 of 100 on schema extraction, against
152, 294 and 100 without it.

The templates leave the setting off. The one-Spark template lists
`prefill_fp8_experts` and `prefill_bf16_partials` at `false`, so a deployment
that wants the trade sets both to `true` in the file.

## The DFlash2 drafter

[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
is a block drafter for this model. It proposes seven tokens from one anchor
and the engine verifies them in the next pass, so the answers are those of
plain decoding. `--dflash-model incoai/Qwen4-35B-A3B-DFlash2 --mtp-schedule`
runs it in place of the checkpoint's draft layer.

In the earlier one-Spark comparison, a single request decoded at
54.9–93.3 tokens/s across the five prompt classes with scheduled DFlash2,
75.5–108.4 with the shipped draft layer and 51 without a draft. DFlash2
matched the draft layer on math and trailed it on the other four classes.
The drafter's rows have not been compared with its reference implementation.

## Validation

The text stack is the one the engine serves as Qwen3.8-Flash-Next, and the
two releases' configs have the same keys. What is specific to this model is
tested here.

- A small model of this type runs through the loader and the forward against
  the Python reference (`qwen_qwen4moe` in the test suite), and unit tests pin
  the release config, its n-gram geometry and the F32 expert scales.
- The chat template is checked against Jinja2 and the release's tokenizer on a
  corpus of 31 conversations (`qwen4_chat_template_test`), tool calls
  included. The release's reference chat encoder gives the same text on all of
  them, and 2,800 random conversations render and tokenize the same in the
  engine and in Jinja2.
- With eight slots, one Spark scored 151/164 on HumanEval, 293/300 on
  GSM8K and 100/100 on schema extraction. Two Sparks scored 155/164,
  296/300 and 100/100 respectively.
- On both templates the campaign's 15 greedy transcripts are the same with
  the draft layer and without it, and the API check passes.
- An earlier one-Spark retrieval test used 1,048,068 prompt tokens.
  Prefill took 18 minutes and decode ran at 57 tokens/s. The answer
  correctly listed the cities from all 16 records at the start of the
  document. The December 21 campaigns reached 523,780 prompt tokens on
  both templates.
- On both templates every rank stays at zero swap and the ranks' operation
  streams are identical at shutdown.

The full checkpoint has not been compared with the Python reference, which
is pure Python. Two ranks sum some products in another order than one rank,
so their greedy answers part at near ties, as they do between the exact BF16
settings and the one-Spark template's FP8 projections. In the isolation
check, a request alone and the same request beside seven others produced
different text at equal token counts. Both responses on each deployment
matched the respective December 10 responses.

## Measurements

Both templates ran as shipped on December 21 at `2b086d740187`. C is
the number of concurrent requests. Decode rates count only engine decode
steps and span five class medians. The [benchmark tables](../benchmarks.md)
give the full method and the controls.

| | One Spark | Two Sparks |
|---|---|---|
| C1 decode, tokens/s | 76.4–109.9 | 95.2–170.6 |
| C2 decode, tokens/s | 97.6–150.4 | 122.3–235.1 |
| C4 decode, tokens/s | 155.6–215.9 | 205.4–324.8 |
| C8 decode, tokens/s | 209.4–293.6 | 232.1–403.1 |
| C1 plain decode, tokens/s | 51.0–51.1 | 65.5–65.8 |
| Cold prefill at 2K / 8K / 32K, seconds | 0.726 / 2.680 / 10.643 | 0.519 / 1.990 / 8.018 |
| Cold prefill at 256K, seconds | 108.212 | 86.990 |
| Cold prefill at 512K, seconds | 259.275 | 225.406 |
| C1 decode after 512K, tokens/s | 73.6 | 105.6 |

Compared with the December 17 measurements, cold prefill at 512K took
26.2% less time on one Spark and 28.4% less on two. The prompt hashes,
token counts and answers matched at every measured context length.
