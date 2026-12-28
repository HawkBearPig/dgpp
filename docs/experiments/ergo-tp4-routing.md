# Ergo TP4 routing and activation exchange

## What should stay identical

For the Ergo EXL3 v2 model, the gate consumes 8,192 BF16 features and
chooses eight of 256 experts. Compare the unbiased sigmoid scores, biased
scores, selected IDs and normalized FP32 weights separately. Comparing
only generated text can miss an expert substitution.

The tiled router in `src/kernels/moe.cu` sweeps the experts over a
small band of tokens. The shortest batches use one expert per warp.
Larger tiles reuse the gate across tokens and the inputs across experts.
Each lane still visits the same elements in the same order, with the
same FMA and shuffle reductions. The selector holds eight keys per lane,
takes the lowest ID on ties, sorts the winners by ID and accumulates
their unbiased scores in that order. The 512-expert path uses the same
selection rule with sixteen keys per lane.

In the four-way output projection each rank has 2,048 columns. The four
lanes that encode a route's FP32 sum of squares can each add the eight
warp partials directly. Keep the original warp and rank order. For fewer
than 512 rows the combine uses 128 threads per block, doubling the number
of blocks per row. The shared expert still follows the eight routed
experts. The BF16 conversions on each branch matter.

## Sizing the prefill gather

A rank produces 10,240 squared ReLU elements per token. For a full
packet of eight rows, a bitmap costs 5,120 16-bit words and the 640
offsets cost another 640 words. This leaves 27,008 payload words in the
32,768-word allocation. Count **nonzero bit patterns** so negative zero,
subnormals and NaNs survive. A short last packet counts only live rows.

At 384 prefill rows or more, if the reducer deals both layouts and
scratch fits, each rank computes the largest packet it needs. Round the
length up to a multiple of 128 words. One BF16 word per rank in the
existing eight-word sum carries this bound. The other ranks contribute
zeros there. The first length over the limit would round back down in
BF16, so encode overflow as 65,536. All ranks read the same four votes
and choose their maximum. A vote above 32,768 sends everyone through the
dense gather before any packing.

The packed gather must keep the original units per stripe and stripe
owners. Recomputing ownership for the smaller width would change which
rank is responsible for each token. The transport copies mask and offset
bytes verbatim. The input stays intact through packing in case the
reducer declines the shorter representation. Decode, capture and other
geometries retain their existing exchange.

The tradeoff is another local read of the activation pieces. To estimate
potential savings, count nonzero words in each group of eight, take the
maximum over **all four ranks** for each layer and chunk, add the header,
round up, and multiply by the actual number of dealt units, including
stripe padding. This estimates packed buffer size. Measure cold prefill
separately because the read, synchronization and transport have costs.

## Checks to repeat

- Run `glm_moe_test` for routing against the scalar and host references.
  Include the transitions at 8, 20, 32 and 64 rows and a tie across lanes
  for eighth place. Exercise the 512-expert path as well.
- Run `ergo_kernels_test` for the host-ordered combine, skipped rows,
  contiguous and mapped layouts, partial packets, signed zero, the
  exact packet bound and one value beyond it. Run the forward reference,
  decode, draft, engine and TP tests before serving.
- For a router that changes the dot order, run both calculations on the
  same hidden rows and gates first. Count ID-set changes separately from
  weight errors on matched sets. Compare individual FP32 values and
  their BF16 roundings. Then run the alternative through all affected
  layers, comparing the full next-token distributions at identical
  prefixes. Keep timing instrumentation out of both serving binaries.
- Compare decode steps per concurrency and cold prefill seconds on
  fresh worlds with identical prompts. Track the draft schedule and
  number of passes because the same reply can require different work.
  Keep client wall rates separate. Use the full deployment and the
  [campaign procedure](../benchmarks.md) for benchmark rows.

## Why keep the gate's dot order

A diagnostic on four GB10s used the EXL3 v2 weights at revision
`4e6532c07de6`, the DSpark draft at `9fc9ead0bbf8` and dgpp base
`8b13e0984e13`. Both sides used the same 327,680-token KV reservation
and 2,048-token chunks. The experiment replaced the scalar dot order
with BF16 tensor-core products, paired FP32 partial sums and a final
FP64 sum across warps. The alternative stayed in a separate test build.

On identical layer inputs, rank zero compared 186,262,272 sigmoid
scores at 727,587 token-layer positions from warm-up, calibration and
three cold prompts. Mean absolute score error was 1.217e-8, with a
maximum of 8.047e-7. Only one selected expert set changed, at layer
58. On the remaining positions, 2,569,653 of 5,820,688 FP32 weights
changed. After the combine's BF16 rounding, 83 changed, each by one
representable step.

To measure propagation, enable the alternative for at least 65 rows
per invocation. The cold prompts used the prefill probe with seed 7,
tag `ergoShadow`, one repetition and targets 512, 2048, 8192, 128, 256,
384, 768, 1024, 1536, 3072, 4096 and 640 in that order. Then use the
first two prompts of each of chat, JSON, math, code and prose from
`serve_load.py`, prefixed with `Reference ergoShadow-{class}-{index}. `
and a zero-based index. Use greedy one-token completions with thinking
disabled. Concatenate the four FP32 logit shards by vocabulary offset
at the end of each prompt. Match hashes, lengths and projected positions
before scoring KL from the original distribution to each alternative.

The tensor-core experiment changed the top choice on the 404- and
763-token prompts. Mean KL across the 22 positions was 0.03940 nats
and the maximum was 0.14148. The ordered router with compact activation
exchange and the revised output kernels matched all 5,767,168 original
logits bit for bit. These observations apply to those prefixes. They
give no bound on future generations.
