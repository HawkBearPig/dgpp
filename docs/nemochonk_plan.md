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

## Implementation

Each rank owns ten recurrent heads, eight sparse query heads, one quarter
of each expert's intermediate width and one quarter of the output
vocabulary. All ranks see the same router inputs. The load-balancing bias
affects the selected expert IDs. The ten weights use the unbiased sigmoid
scores, normalized and multiplied by 3.16. The shared branch and unnormalized
routed latent travel in adjacent regions of one reduction. This gives
one reduction per sublayer. Each rank combines its local ten routes into
a 1,536-wide partial sum before communicating. Keeping the shared output
beside it saves a second reduction on each of the 36 target MoEs and each
draft pass.

## Collectives and compute

The four-rank template uses the write transport over two rails. Like
DeepSeek-V4.1-Flash-1214 it can wait on the message trailer and switch
wide reductions to reduce-scatter followed by a gather. The bulk path
pairs segments across rails as in the DeepSeek and Ergo deployments.
The stream-ordered reducer can start a prefill transfer as soon as the
mixer records its event. The independent shortcut experts run while that
transfer is in flight.

Captured decode forks a second CUDA stream at the mixer output. With
up to 16 rows each rank computes one quarter of the router and latent
input projections, then the four ranks gather both in one message. The
FP32 logits travel as pairs of 16-bit words. A second gather assembles
the latent output projection. Both use the bus's existing partition
exchange. Wider passes use local projections and overlap the full
routed branch with the mixer reduction. Graph events join the streams
before the shared branch reuses scratch.

The expert kernels use a 16 by 64 weight layout and 32-row tiles for
the 1,536 and 1,792 inner dimensions. The GDP path groups the query,
key, value and output-gate projections and precomputes the convolution
and update coefficients before the recurrence. The lossless packed GEMV
handles the 1,792-column shared output and 2,816-column draft fusion by
reusing the first two partial steps' registers for the last 256 columns.
The `mma_gemv_test` checks both widths against the original BF16 weights
with FP32 and BF16 outputs.

## Attention, state and images

The paged pool holds K, V, the two scales of each and one 128-wide index
key with its scale. Prefill through 2,048 tokens uses every causal key.
Rows beyond that threshold use the sparse selector. The eight index heads
are padded to the 32-head selector's input with zeros. Decode uses split
attention. A prefill span of at least 128 rows uses a warp per query to
share K/V reads among its eight local heads. Select this path for each
request before coalescing neighbors so the batch's total length cannot
change the softmax reduction order for a short prompt.

Recurrence snapshots contain the convolution
history and FP32 matrices. An MTP proposal consumes the previous normalized
hidden and the next input embedding. A prefill of this single draft layer
ends after its K/V and index append.

Pixtral receives normalized BF16 patches on every rank. All 30 layers use
two-dimensional rotary attention over one image, with a 256-query tile to
bound the score workspace. The merger puts each channel's four neighboring
patches together before the learned projection. The adapter supplies rows
to the target embedding and the shifted draft embedding. Pixel data and
geometry are part of the prefix key.

## Validation

The prompt fixtures use mistral-common 2.0.0rc1 with the revision above.
Run the `nemochonk_test` and `nemochonk_kernel_test` CTest cases for
prompt IDs, routing, the first GDP update, chunked versus stepped state,
FP8 cache scaling, patch ordering, projection gathers and bitwise
equivalence of the two expert matrix layouts.
The [deployment notes](model_cards/NemoChonk-Flash-422B-A24B-Preview.md)
cover launch and request defaults.
