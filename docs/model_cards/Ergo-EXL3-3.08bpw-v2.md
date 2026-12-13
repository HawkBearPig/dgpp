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

Build the server with `ergoq-2` support and run the following commands
from the repository root with the cluster environment configured. Stage
the same binary on all ranks. Bus protocol version 6 changes how peers
split an equal-size gather across network links.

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
on disk. The BF16 output matrix is shared by ordinary decoding and draft
verification. Projection results accumulate in FP32.

Each routed up and down matrix can use 2, 3 or 4 bits independently.
Uniform projections use the existing fixed-width kernels. Mixed projections
select the width for each expert on the GPU during prefill and decode.
Attention and shared projections use 6 bits in layers 0–6 and 5 bits
thereafter.

The four-way split places 103.26 GiB of target weights on each node.
The template reserves 327,680 shared FP8 K/V tokens across four request
slots, with a default generation limit of 131,072 tokens per request.
Full admission counts prompt and generation tokens against the shared
budget. A 1 GiB prefix cache and a 2,048-token prefill chunk are enabled.
The [release evaluation](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2/blob/4e6532c07de6f25e4cf09ac5fd71e66265c87825/README.md)
measures next-token distributions on fixed prefixes. Serving precision,
cache format and decoding choices can affect generated text.

## Four-node execution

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
