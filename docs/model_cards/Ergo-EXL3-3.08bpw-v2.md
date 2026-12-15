# Ergo EXL3 v2 on four nodes

Use the [four-node deployment template](../../deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json) with
[HawkBearPig/Ergo-EXL3-3.08bpw-v2](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2/tree/4e6532c07de6f25e4cf09ac5fd71e66265c87825).
The repository name identifies the original 3.08 bpw size class. This
revision uses 3.1158 bits per weight across the routed, dense, attention
and output projections. The 65 weight files occupy 407.02 GiB per node.

## Before starting

Cache the same revision of the target on each node. Keep the config,
tokenizer, top file and all 64 layer files together. Check them against
the release's `SHA256SUMS`. The template also requires
`HawkBearPig/Ergo-dspark-EXL3-4bit-english-code` on each node. Leave room
for a separate resident image of about 101 GiB per rank if the resident
cache is enabled.

Build the server from the same revision as the template. The larger pool
depends on changes to CUDA graph reuse and collective buffers made after
v0.4.1. With v0.4.1, use its 327,680-token template. Run the following
commands from the repository root with the cluster environment configured.
Stage the same binary on all ranks. Bus protocol version 6 changes how
peers split an equal-size gather across network links.

```sh
config=deploy/cluster_ergo_exl3-3.08bpw-v2_w4.example.json
python3 scripts/dgpp-cluster doctor --config "$config"
python3 scripts/dgpp-cluster up --config "$config" --ready-timeout 3600
python3 scripts/dgpp-cluster status --config "$config"
```

Use `--bin /path/to/dgpp-serve` with each command if the binary lives
outside the configured build directory. The first start builds the weight
image. Subsequent starts can reuse it.

## What changes in memory

The loader reconstructs the original FP32 embedding and BF16 output matrix
for each rank's vocabulary slice. Both tables use lossless exponent coding
on disk. The template sets `engine.bf16_weights` to `bf12`. Each rank packs
its 65,536 × 8,192 output matrix into about 769 MiB and releases the 1 GiB
BF16 copy. The projection kernel reconstructs the exact BF16 values in
registers and preserves the FP32 accumulation order during both ordinary
decoding and draft verification. Set `engine.bf16_weights` to `checkpoint`
to use the unpacked head.

Each routed up and down matrix can use 2, 3 or 4 bits independently.
Uniform projections use the existing fixed-width kernels. Mixed projections
select the width for each expert on the GPU during prefill and decode.
Attention and shared projections use 6 bits in layers 0–6 and 5 bits
thereafter.

The four-way memory plan budgets 103.26 GiB of target weights per node,
including room for the unpacked head if packing fails.
Four request slots share a 589,824-token pool. Each rank uses 7.45 GiB
for the target's full-attention FP8 K/V rows and DSpark's BF16 rows.
That is 13,568 bytes per cached token per rank, comprising 8,448 bytes
for the target including scales and 5,120 for DSpark. A plain decode
step also uses about 7.31 GB of target matrix weights per rank, estimated
from expert usage during calibration.

The prefill chunk is 2,048 tokens. Full admission counts the prompt and
requested generation budget together. A 458,752-token prompt including
chat formatting leaves room for the full 131,072-token default. For a
longer prompt the service reduces the default to the remaining space.
An explicit Chat Completions limit must fit in full.

The 576 MiB prefix cache holds 24 snapshots per rank. A conversation can
use several snapshots. Their K/V blocks come from the same pool as live
requests. A request that needs every block can run without caching its
prefix. Check each rank's startup memory plan and reduce
`engine.kv_capacity` if other processes need room. The template asks for
no extra reserve beyond the plan and the driver's page records.

The [release evaluation](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2/blob/4e6532c07de6f25e4cf09ac5fd71e66265c87825/README.md)
measures next-token distributions on fixed prefixes. Serving precision,
cache format and decoding choices can affect generated text.

## Checking Hermes tool replay

Keep reasoning echo enabled. A tool call with no reasoning must return
with an empty `reasoning_content`. Adding even one space changes the
prefix. Preserve any whitespace that the model actually generated.
For Hermes installations with the local `reasoning_echo_verbatim`
extension, set it to `true` and set `supports_vision` to `false` on
the custom provider's model entry for this text-only checkpoint.

Run the following against an isolated test deployment. The client
sorts the tool arguments as Hermes does and supplies synthetic results.

```sh
python3 scripts/serve_agentic_streams.py "$host" "$port" \
  --streams 1 --turns 4 --hermes-replay verbatim --require-tool-close \
  --reasoning-effort none --seed 3100 --tool-words 80 --max-tokens 180 \
  --out "$(mktemp -d)"
```

Each unchanged follow-up must reuse at least the previous prompt and
all but the final unconsumed completion token. To compare with clients
that insert a space, use `--hermes-replay padded` and omit
`--require-tool-close`. A partial hit can still mean the server had to
read the previous answer again. If a verbatim replay falls short, compare
the generated token IDs with the IDs after re-encoding the same text.
For example, the tokenizer can merge a space and a following apostrophe
that the model emitted separately. Reuse requires identical token IDs.

## Four-node execution

With adaptive DSpark verification, each graph shape shares one CUDA
executable across two alternating completion events. The engine captures
52 verify graphs and 12 tails for steps that also prefill. Each rank
uses 2.5 MiB per latency slot for the largest activation exchange at
32 decode rows.

During graph decode each rank splits its own run of activation and
output data across both links. Peers verify the generation, chunk index
and payload hash before placing the received data. Small batches keep
the separate normalization kernels. At 128 rows and above, the 8,192-wide
path fuses the attention residual update with the following normalization
and reads the gathered expert output directly into the residual update.

For bulk prefill of at least 384 tokens, each sender can pack eight
tokens of squared ReLU activations together. A bit mask identifies
zeros. All other BF16 bit patterns are copied exactly. The ranks vote on
overflow before exchanging the packets. If any packet would overflow,
every rank sends the original dense activations for that layer. This
uses the existing route buffer until the down projection needs it.
