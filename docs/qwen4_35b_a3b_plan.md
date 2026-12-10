# Qwen4-35B-A3B on DGPP: architecture and port

The checkpoint is [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
Its architecture is the Qwen4 text stack that the engine serves as
Qwen3.8-Flash-Next, at a smaller scale and with a longer native context. This
page says what the model is, what the engine reuses for it and what is
specific to this release. The [model card](model_cards/Qwen4-35B-A3B-FP8.md)
has the deployment, the measurements and the request settings.

## The model

The facts below come from the release's model card and its `config.json`.
The two configs have the same keys. Only sizes and the model type differ.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| layers | 48 (36 Gated DeltaNet, 12 sparse attention) | 40 (30 Gated DeltaNet, 10 sparse attention) |
| hidden width | 2560 | 2048 |
| gated residual | 4 branches, rank 320 | 4 branches, rank 256 |
| sparse attention | 24 query heads, 2 key and value heads, width 256 | 16 query heads, 2 key and value heads, width 256 |
| Gated DeltaNet | 16 key heads, 48 value heads, width 128 | 16 key heads, 32 value heads, width 128 |
| indexer | 4 query heads of 128, 1 key head, 2,048 tokens | the same |
| experts | 512, 10 routed and 1 shared a token, 640 wide | 256, 8 routed and 1 shared a token, 512 wide |
| n-gram table | 20 M base rows | 10 M base rows |
| vocabulary | 248,320 | 248,320 |
| native context | 262,144 | 1,048,576 |

Every fourth layer is a sparse attention layer and the other three are Gated
DeltaNet layers. Each layer ends in a mixture of experts. The n-gram
embedding enters at the second layer. One draft layer, a sparse attention
layer with its own experts, predicts further tokens from the last hidden
state. The vision tower has 27 blocks of width 1152 and projects to the text
width.

Most of the 35 billion parameters are storage. A token reads 8 of 256 experts
in each layer, about 24 MB of expert weights a layer, and one row set of the
n-gram table.

## The checkpoint

The release is 56 GiB in 33 shards. The routed experts are E4M3 codes with
one scale for each 128 × 128 block, and the n-gram table is E4M3 with one
scale. Everything else is BF16. This is the storage recipe of
Qwen3.8-Flash-Next with one difference: the expert block scales are stored
as F32 where Flash-Next stores BF16. The loader reads either and keeps an
F32 grid.

The release's own tokenizer is a tiktoken encoder with a reference chat
encoder in Python. For engines that render Jinja templates it also ships
`tokenizer-compat/`, which holds a `tokenizer.json` and a chat template that
produce the same text. The server and the launcher read a checkpoint's
`tokenizer.json` and `chat_template.jinja` from the top level when they are
there and from `tokenizer-compat/` otherwise.

## What the engine reuses

The text stack is the one in `src/models/qwen`. The port adds no kernel and
no layer.

- **Detection.** `Qwen4MoeForConditionalGeneration` and `qwen4_moe` select
  `ModelArchitecture::Qwen4Moe`. The config parser accepts the text type
  `qwen4_moe_text` and reads every size from the config.
- **Serving.** `QwenFamily` serves both architectures and reports the one it
  was built from. Settings written for this text stack, such as the FP8
  K/V pool, the FP8 dense projections and head, the n-gram table mapping
  and the YaRN ramp, accept either.
- **Requests.** The template takes the reasoning efforts `low`, `high` and
  `xhigh`, and `off` for no reasoning. The serve family declares these
  levels, so a request gets the level it names and the server refuses any
  other name. Tool calls use the function and parameter tags that
  Qwen3.8-Flash-Next uses, and the same parser and grammar read them.
- **Tools.** `qwen_load_check`, `qwen_forward_check` and
  `serving_head_check` accept the architecture. `tools/checkpoint_audit.py`
  labels its report for this checkpoint.

The geometry decides a few things by itself. Two ranks hold one key and value
head each. The expert width of 512 splits into whole 128-wide blocks at two
and at four ranks. A token of context costs about 12 KB of FP8 K/V on one
rank, with the compressed index keys included, so the full 1,048,576-token
pool is 11.9 GiB.

## The DFlash2 drafter

[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
is a block drafter for this target: five decoder layers with a 2,048-token
window that read the target's residual and propose a block of seven tokens
from one anchor. Its config sets `is_causal`, so a row of the block reads the rows
before it and itself. The Qwen block forward passes that to the split-key
block attention, which already has the causal form for the DSpark draft. The
templates ship the checkpoint's own MTP layer as the draft. The drafter is an
option on the command line, and the model card has its measurements.

## The optional expert re-encode

`engine.prefill_fp8_experts` gives the routed experts a second resident
form. The block-scaled tensor-core instruction takes one power-of-two scale
for each 32 values of each operand, and the checkpoint's block scales are
arbitrary F32 values. The loader therefore re-encodes each 128 × 128 block
(`loaders/fp8_ue8m0.hpp`): it decodes the block, picks the smallest
power-of-two scale that holds its largest value, and rounds every weight to
E4M3 again under that scale. The prefill's routed multiplies then run on the
instruction against activations rounded to E4M3 with a power-of-two scale
per 32 values.

The second rounding moves a weight by up to about 6 % of its value, and the
decode step reads the re-encoded weights as well. The setting therefore
changes what the model computes in prefill and in decode, and the templates
leave it off. The model card has what it buys and what it costs.

## Tests

- `unit_tests` pins the release config, its n-gram geometry, the vision
  width rule, the detection, the F32 scale binding, the re-encode against a
  scalar reference, and the checkpoint asset lookup.
- The `qwen_qwen4moe` fixture chain builds a small model of this type, runs
  the loader with the re-encode on, and compares the engine's forward with
  the Python reference of `tools/qwen_reference_dump.py`.
- `qwen4_chat_template_test` renders and tokenizes a corpus of conversations
  with the engine and compares text and ids with Jinja2 and the release's
  tokenizer. It also round-trips the tool calls through the parser and the
  grammar, and checks the effort levels. The release's reference chat
  encoder produces the same text on every case of the corpus.
- `moe_a8w4_test` covers the block-scaled kernels against a host reference.

The Python reference is pure Python and has not been run over the full
checkpoint. The model card's validation section has what was run on it.
