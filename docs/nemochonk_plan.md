# NemoChonk Flash 422B A24B Preview

The [release](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29)
uses Mistral's consolidated layout. The [reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3)
is the Mistral Large 5 implementation in Mistral’s vLLM fork.

## Checkpoint census and placement

The index records 258,257,436,246 payload bytes in 13 shards. The 240.5 GiB
image already includes packed routed experts. Keep the original codes and
one E8M0 scale per 32 weights. Four GB10 ranks leave room for the model,
recurrent state, a paged attention cache, and the engine. Two ranks would
start at 120.3 GiB each before any replicated tensors or workspaces.

| Component | Layout |
|---|---|
| Embedding and independent output | BF16, 262144 by 5632, FP32 logits |
| Wide residual | Three streams, learned read, write and retention coefficients |
| 40 GDP layers | 40 heads of 128 by 64, three updates per token, width-four Q/K/V convolutions |
| 12 sparse layers | 32 query heads, one 256-wide K/V head, no RoPE, eight 128-wide index heads, causal top 2048 |
| Four dense FFNs | Width 22528, squared ReLU with a tanh clamp |
| 36 shortcut MoEs | 512 experts, top ten, 1536-wide latent, width 7168, one BF16 shared branch |
| Other checkpoint components | Pixtral encoder and adapter, one three-step prediction layer |

The 92 positions in `hybrid_layer_pattern` are individual sublayers.
An E uses the preceding attention position's shortcut weights. Keep the
shortcut input alive across that attention update. The normal FFN read
and shortcut read have independent weights. Partition GDP heads, sparse
queries, FFN intermediate channels and output vocabulary over four ranks.
Keep single-head K/V and the indexer on each rank. Use the session engine
for row staging, prefix ownership, positions and graph capture.

## Bring-up record

2026-12-18. Inspected params.json, tekken.json, the consolidated index and
shard headers. Target the native four-rank text path first. Validate the
recurrence, routing, tokenizer and packed matrices independently, then check
a real prompt and profile the deployed kernels. Keep diagnostic timings
separate from serving campaign results.

## Implementation

Each rank owns ten recurrent heads, eight sparse query heads, one quarter
of each expert's intermediate width and one quarter of the output
vocabulary. All ranks see the same router inputs. The load-balancing bias
affects the selected expert IDs. The ten weights use the unbiased sigmoid
scores, normalized and multiplied by 3.16. The shared branch and unnormalized
routed latent travel in adjacent regions of one reduction. This gives
one reduction per sublayer. Long prefills can submit the mixer reduction
while the independent shortcut expert kernels execute.

The paged pool holds K, V, the two scales of each and one 128-wide index
key with its scale. Prefill through 2,048 tokens uses every causal key.
Rows beyond that threshold use the sparse selector. The eight index heads
are padded to the 32-head selector's input with zeros. Decode uses split
attention. A long prefill uses a warp per query to share the K/V reads
among its eight local heads. Recurrence snapshots contain the convolution
history and FP32 matrices. An MTP proposal consumes the previous normalized
hidden and the next input embedding. A prefill of this single draft layer
ends after its K/V and index append.

The prompt fixtures use mistral-common 2.0.0rc1 with the revision above.
Run the `nemochonk_test` and `nemochonk_kernel_test` CTest cases for
prompt IDs, routing, the first GDP update, chunked versus stepped state,
FP8 cache scaling and bitwise equivalence of the two expert matrix layouts.
The [deployment notes](model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
cover launch and request defaults.
