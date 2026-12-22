# NemoChonk Nano 95B A7B Preview

## Port plan, 2026-12-21

Use the [consolidated release](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07)
including the bundled MTP, Pixtral and Tekken assets. The
[reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia)
is Mistral's vLLM fork. Nano shares the
[Flash](model_cards/NemoChonk-Flash-422B-A24B-Preview.md) session,
vision encoder, tokenizer and request contract. The loader selects
geometry and arithmetic from the checkpoint before allocating any rank.
Flash retains its four-rank constraint and its existing arithmetic.

### Checkpoint census

The four shard headers agree with the index on all 60,861 tensors and
63,283,851,710 payload bytes. The target has 72 individually numbered
sublayers with three residual streams of width 3,072. The 262,144-row
BF16 embedding and output matrices are independent.

| Component | Checkpoint and execution |
|---|---|
| 32 gated delta product mixers | 24 heads, 128 by 64 state, width-four convolution and three updates. Softplus decay has no lower bound. Keep BF16 projections. |
| Eight sparse mixers | 16 query heads, one replicated 256-wide KV head, no RoPE. Four replicated 128-wide index heads select up to 2,048 causal positions. |
| Four dense FFNs | Width 12,288, squared ReLU with tanh clamp at 16. |
| 28 shortcut MoEs | Select ten of 512 experts by sigmoid score plus bias. Normalize the unbiased scores and scale by 3.16. Keep latent projections in BF16. |
| Routed experts | Width 4,096, latent width 768. The two packed E2M1 matrices and their E8M0 scales per group of 32 occupy 49,627,004,928 bytes including MTP. |
| MTP | One layer, three proposals. Fuse normalized embeddings and hidden states. Its routed input uses a separate norm on the pre-attention residual. |
| Vision | Replicate the 30-layer Pixtral tower with its 3,072-wide adapter. |

Apply the reference's MXFP8 conversion only to the projections accompanied
by `qscale_weight`. Divide each group of 32 BF16 values by its supplied
FP32 power of two, clamp to ±448 and round to E4M3. Keep the exponent as
E8M0. This covers sparse Q/K/V/O, the index query, dense and shared FFNs
and MTP fusion. Use dynamic MXFP8 activations for those products. The
index key and head weights, GDP, router, latent projections, vocabulary
and vision remain BF16. Tensor-parallel boundaries align to whole groups
of 32 and whole 64-element expert tiles in both directions.

### Placement

Split GDP heads, sparse queries, dense and expert intermediate channels
and output vocabulary evenly. Each rank stores all routes, embedding,
index, vision and latent projections. All ranks have equal weight and
state budgets. The resident image sizes include converted MXFP8 weights,
MTP, vision and alignment. The runtime adds expert tables and decode copies.
Each token costs 660 bytes per sparse layer including the index, so a
1,048,576-token pool with the ninth plane for MTP takes 5.80 GiB per rank.
Use eight slots and a 2 GiB prefix budget. Verify load staging, graph
pools, scratch and runtime headroom against each node's actual memory.

| Nodes | GDP / sparse heads per rank | Expert width | Weights GiB | State MiB per slot | KV tokens / slots | Template |
|---:|---:|---:|---:|---:|---|---|
| 1 | 24 / 16 | 4096 | 57.61 | 27.09 | 1048576 / 8 | [TP1](../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w1.example.json) |
| 2 | 12 / 8 | 2048 | 31.30 | 13.55 | 1048576 / 8 | [TP2](../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w2.example.json) |
| 4 | 6 / 4 | 1024 | 18.14 | 6.77 | 1048576 / 8 | [TP4](../deploy/cluster_nemochonk-nano-95b-a7b-preview_mxfp4-mxfp8_w4.example.json) |

The templates reserve up to 4,096 rows for prefill and 32 for verification.
The 2 GiB prefix arena fits 75, 151 or 302 snapshots respectively. Each
snapshot holds the GDP state and the previous hidden vector. All templates
keep BF16 weights alongside lossless BF12 copies of eligible projections
and use a two-bit draft screen with up to 16 candidate blocks.

The memory plans include driver page records. The load figure includes
the full serving plan, the largest checkpoint layer and the host buffers
for BF12 packing. Those two staging allocations go away before serving.
Rank zero had the smallest margin at startup in each of the three
validation runs. The margin depends on the memory available at launch.

| Nodes | Load / serve GiB | Checkpoint / BF12 staging GiB | Tightest rank available / spare GiB |
|---:|---:|---:|---:|
| 1 | 82.14 / 76.14 | 3.00 / 3.00 | 117.22 / 35.07 |
| 2 | 49.63 / 45.88 | 2.25 / 1.50 | 116.99 / 67.35 |
| 4 | 33.38 / 30.75 | 1.88 / 0.75 | 117.04 / 83.65 |

### Performance model

Across all ranks the target's 28 routed banks occupy 44.625 GiB. One
token selects 10 of 512 experts at each MoE, or 0.872 GiB across the
world. Counting one embedding row, the output matrix, the selected
experts and the other target weights gives approximately 7.57, 3.96
and 2.16 GiB per rank for one target pass at batch one. These figures
use the resident representation before BF12 compression. Actual memory
traffic also depends on projection gathers, index length, KV reads,
state writes, speculative width and the number of distinct experts.

Use flag transport on two ranks and write on four. Each rank
contributes a 3,072-wide BF16 mixer update. The MoE reduction carries
the shared update and a 768-wide routed latent. The four-rank decode
graph can also gather quarter projections of the router, latent input
and latent output. TP1 computes all projections locally. Its draft
fusion reads the two normalized hidden-width inputs directly into one
MXFP8 conversion. TP2 consumes one vector per rank and TP4 consumes
half a vector per rank.

The four-head indexer uses the eight-head layout, with zero codes and
weights for the unused heads. Its score multiplier uses the four actual
heads. Long prefill scores two queries together. The sparse attention
kernel consumes four, eight or sixteen local query heads without
padding the cache.

### Validation

The forward reference in `tests/python/nemochonk_nano_oracle.py` reads
the original shards on CPU. On one Spark, the first four positions of the Tekken
low-effort prompt produced the same top tokens on CPU and GPU
(`1468, 1032, 4803, 1322`). Each row of 262,144 logits had cosine
similarity above 0.9995. This prefix exercises every target layer but
fits inside the 2,048-token sparse attention budget.

The real-checkpoint session test compares scalar decoding with four-row
verification and a two-token rollback. It also compares a mixed prefill
and decode pass with a standalone decoder, then restores a snapshot
in another slot and checks both target and draft logits. The miniature
FFN test checks the serialized weight and scale slices against a scalar
calculation for each rank at all three world sizes.

On one, two and four Sparks, each template produced the same greedy
text and token counts as its own plain target for prose, Python, JSON,
math and chat, one 256-token response per class. Tensor-parallel splits
can change rounding, so compare runs at the same world size. Every rank
used the tested binary with zero swap at the start and end of each run.
The graph runs had matching operation streams at shutdown. The one-node
eager reference, which has no operation recorder, also matched all five
one-node responses.

Each deployment handled concurrent requests at two, four and eight
slots, a weather function call and an 8,444-token recall prompt. The
repeat attached 8,443 cached tokens and returned the same answer.
The vision checks covered single and paired images, streaming, multiple
choices and concurrent requests. A 4,386-token prompt placed an image
after the first 4,096-token chunk. A 4,657-token prompt split a larger
image across the boundary. See the [model card](model_cards/NemoChonk-Nano-95B-A7B-Preview.md#requests)
for the behavior of highly repetitive inputs.

## Optimization on GB10, 2026-12-21

These experiments used the local release build on base `693b1783d986`
with the Nano port applied. The initial source tree was
`750d1d9edec22784896682d3571e0a5d1f027147` and the server SHA-256 was
`896bb6b70a58343188f1f70dd2bc99cd0888d9fac632af422c2a7b5adab3d3a2`.
The prefill change used tree `3111e5a9caaf8b21363f802121f82ccd63e72cf2`
and server SHA-256
`323054e3bdf597490c86923f164223875e98c92a9e9ffcd549277da476ef06d0`.
Each run used one world with swap disabled. Every rank passed the
before and after binary and swap checks and agreed on the operation stream.
The following diagnostics use shorter runs than the
[serving campaign](benchmarks.md#workload-and-timing).

### Where decode time goes

After unprofiled runs at one and eight clients, Nsight Systems recorded
CUDA graph nodes on every rank. The table shows the longest rank median
for full graphs at each width. The expert column sums the two routed
products on the rank with the most expert time. The communication column
counts the union of bus intervals without concurrent model computation,
including intervals that overlap only L2 prefetch. The columns can overlap.

| Sparks | Clients | Rows | Graph ms | Expert ms | Exposed communication ms across ranks |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 4 | 48.74 | 12.61 | 0 |
| 1 | 8 | 32 | 104.02 | 50.34 | 0 |
| 2 | 1 | 4 | 29.42 | 6.48 | 0.97–1.42 |
| 2 | 8 | 32 | 59.01 | 26.07 | 2.27–3.05 |
| 4 | 1 | 4 | 17.41 | 3.39 | 2.02–2.41 |
| 4 | 8 | 32 | 34.97 | 14.06 | 3.97–4.72 |

Rank zero spent the most time in the routed products on both distributed
worlds. The other ranks spent longer waiting on the bus. At eight clients
the slowest and fastest ranks' median graph times differed by less than
0.03 ms. The trace counted about 27 expert tiles per target layer for
four rows and 112–113 for 32 rows. Multiplying the measured tile counts
by the two matrices and scales per tile, including the draft, gives
197–221 GB/s of modeled reads. The one-GiB streaming read test measured
236.1 GB/s on the head. Even reaching that rate would save at most about
1–4 ms per busy pass under this model. Actual DRAM traffic can differ
because of caching and activation reads.

### Drafting controls

Two repetitions of prose and JSON at 128 output tokens compared plain
decoding, the full draft head and the two-bit screen with exact rescore.
Both draft modes generated and verified three proposals. The cells show
mean milliseconds per engine pass across the two classes, counting each
packed pass once. The last column divides the screened run's committed
decode tokens by the number of logical request steps.

| Sparks | Clients | Plain ms | Full head ms | Screen ms | Tokens per request step |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 34.36 | 59.31 | 48.33 | 2.44 |
| 1 | 8 | 57.32 | 111.76 | 102.20 | 2.45 |
| 2 | 1 | 21.40 | 34.28 | 29.02 | 2.29 |
| 2 | 8 | 33.60 | 60.57 | 56.64 | 2.41 |
| 4 | 1 | 12.14 | 19.53 | 16.80 | 2.47 |
| 4 | 8 | 19.03 | 35.19 | 33.41 | 2.42 |

The full head and the screen committed the same tokens per request step
to two decimal places on these prompts. All matched the plain target.
Third-position acceptance on a 256-token single request ranged from
5–12% on prose to 56–65% on JSON. This made skipping low-confidence
rows a better prospect for prose.

For each world, estimate the marginal row cost from the difference
between the five-class median times per pass at eight and one clients,
divided by 28 additional physical rows. This estimate includes the cost
of wider drafts and partial batches. Set the price floor to the median
single-client rate in tokens per millisecond. Test per-request verification
with all three proposals generated, then enable the rate update and
shorter next drafts with room to recover to three.

| Sparks | Base ms | Row ms | Price floor | Adaptive change in C1 decode time | Adaptive change in C8 decode time |
|---:|---:|---:|---:|---:|---:|
| 1 | 41.0 | 1.98 | 0.057 | +0.3% | −1.8% |
| 2 | 25.1 | 1.03 | 0.088 | −0.4% | −1.3% |
| 4 | 14.5 | 0.62 | 0.152 | +0.2% | −1.6% |

The time changes compare the adaptive and fixed schedules on the same
updated binary across all five classes at 256 tokens. Verification alone
changed the shorter eight-client runs by −1.6%, −1.3% and +2.9% in
world-size order. Adapting generation too reduced the cost per busy pass
but also reduced committed tokens per request step. Repeated short
eight-client phases varied by up to 5.2%. The longer runs favored
adaptive drafting on prose but consistently favored fixed drafting on JSON.
Keep fixed depth three and the screened head. All 45 replies per world
in each of the two longer runs matched the original by text and token count.

### Cold prefill

The large prefill trace used an 8,322-token prompt with chunks of
1,024, 4,096, 3,201 and one token. The last row produces the reply.
The baseline routes products in nonempty 32-row tiles. A 4,096-row
chunk has 40,960 routes and at most one partial tile per expert.
Blocks beyond the device's tile count exit before the first barrier.
The sparse prefill warp shares one cache walk between all 4, 8 or 16
local query heads. There is no file-backed expert or embedding gather
in the resident path.

MXFP8 projections consumed 20% of the single-Spark prefill trace.
At the measured shapes this is about 37 useful TFLOP/s. The head's
large dense matrix controls reached 94–95 TFLOP/s in BF16 and
206–210 TFLOP/s in FP8. Those controls use different dimensions
and omit block scaling. The direct comparison used the model's
actual MXFP8 widths and rotated at least 64 MiB of weights.

Reusing one 64-row activation tile across 128 output columns instead
of 64 cut the time for a 4,096 × 3,072 by 3,072 × 4,096 product from
2.14 to 1.63 ms. A 522 × 3,072 by 3,072 × 256 product regressed from
23 to 33 µs with the wider tile. Keep the original dispatch below 512
rows or 1,024 output columns. This leaves decode and the narrow K/V
and index projections unchanged. Changing the shared-memory loads and
pairing scale reads gave little additional benefit on most shapes.
The larger tile alone preserves the order of all 32-wide products.
The CUDA test compares FP32 and BF16 outputs bit for bit across tiles
including tail rows, tail columns and a padded stride.

| Sparks | Rank-zero MXFP8 time at 8,322 tokens, before → after (ms) | Unprofiled reduction at 8,287 tokens | Unprofiled reduction at 33,174 tokens |
|---:|---:|---:|---:|
| 1 | 561.7 → 416.1 | 5.4–6.5% | 5.9–6.1% |
| 2 | 251.6 → 211.2 | 2.3–3.0% | 2.1–2.7% |
| 4 | 139.7 → 125.8 | 0.8–1.6% | 0.6–1.5% |

The ranges cover two pairs of fresh boots with matching prompt hashes,
zero cached tokens and the same fixed draft settings. The 522-token
probe varied from 1% slower to 2% faster. There is no consistent gain
at that size. After the change the routed products still took 788, 415
and 232 ms of the 8,322-token rank-zero traces. On four Sparks about
175 ms of bulk communication was exposed. The remaining costs include
the recurrent state updates and sparse attention. The four-node
projection change accounts for only about 1% of total prefill time.

## Second optimization pass, 2026-12-21

Use the coarser MXFP8 tiling above as the control. Keep the checkpoint,
placement, precision, scheduler and draft screen fixed. Compare every
intermediate changed by a kernel with its original representation, then
measure paired runs on the same prompts with tracing disabled. Separate
kernel experiments from the serving result. The opportunities overlap.

### Latency collectives

A full reduction in a four-rank verification pass has 3,072 or 3,840
BF16 elements per row. If link bandwidth were limiting these shapes,
reducing to one owner per quarter and gathering its result could beat a
single all-reduce at 32 rows. Test the same eight latency slots, two RoCE
rails and producer buffers as the server. Capture 48 operations per graph,
warm up six times, then time 60 replays and check every output word
against a host rank-order sum rounded to BF16. The gather control checks
each owner's quarter directly.

| Ranks | Rows | Width | Write µs | Flag µs | Two stages µs |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 3072 | 19.12 | 15.76 | — |
| 2 | 4 | 3840 | 22.22 | 16.37 | — |
| 2 | 32 | 3072 | 39.35 | 31.99 | — |
| 2 | 32 | 3840 | 40.48 | 36.12 | — |
| 4 | 4 | 3072 | 18.18 | 20.65 | 29.74 |
| 4 | 4 | 3840 | 19.70 | 21.87 | 29.56 |
| 4 | 32 | 3072 | 47.95 | 50.83 | 52.47 |
| 4 | 32 | 3840 | 55.29 | 57.81 | 57.47 |

These are medians on the head including graph launch and host completion
amortized over 48 nodes. The isolated price omits useful work on other
streams. With four ranks the extra synchronization outweighs the reduction
in payload. Retain a single stage. At 32 rows the 44 ordinary and 28 wide
target folds alone cost about 3.66 ms at these rates. Some of that work
already overlaps the shortcut projections and the later shared expert.

A four-rank quarter gather of the paired 1,792-wide projections took
12.37 µs at four rows and 20.85 µs at 32. The 3,072-wide output gather
took 13.35 and 25.62 µs. Streaming the remaining three quarters of the
output matrix locally would take about 15 µs at 236.1 GB/s in BF16.
Measure the local alternative in the graph, accounting for the concurrent
prefetch of the next mixer and the transition back to one client after
each burst.

### Expert work and fusion

Count the actual routed segment lengths on a separate diagnostic build.
The table gives per-layer means for one cold 522-token prompt and 280
layer calls on full prefill chunks. The 32-row column is the device's
tile count, cross-checked against the sum of rounded lengths. The 16-
and 64-row columns apply the alternative tile heights to the same lists.

| Rows | Routes | Active experts | Hottest expert | 16-row tiles | 32-row tiles | 64-row tiles | Useful rows at 32 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 522 | 5220 | 337 | 305 | 542 | 412 | 361 | 40% |
| 1024 | 10240 | 375 | 596 | 861 | 572 | 445 | 56% |
| 4096 | 40960 | 416 | 2380 | 2784 | 1525 | 908 | 84% |

Padding all 512 experts to the longest segment would use only about
4.5% of the rows. A 16-row tile would save some arithmetic but reread
more weights. At 4,096 rows a 64-row tile needs 40% fewer weight tiles
for 19% more padded arithmetic. Give each warp two 16-row fragments,
including the squared ReLU and E4M3 epilogue. Keep the order of each
dot product, both BF16 rounding points, and the scale and code bytes.
The second projection consumes the same tile list. Tests cover reversed
source rows, a zero block, incomplete last tiles, both pipeline depths
and all three expert widths.

On three matched 8K prompts, widening the expert tiles alone reduced
cold prefill by 2.6–3.0% on one Spark and 1.2–1.5% on four. At 522 rows
the four-node result varied in both directions. Use 64 rows from the
1,024-row initial chunk up and preserve the smaller tile for short spans
and decode. The tile list allocation already accommodates the finer grid.

The dense and shared expert paths also wrote an activated BF16 tensor
only to read it for quantization. Fuse the activation and packing while
rounding exactly as before. The serialized FFN test checks the BF16
up projection, every packed code and scale against a scalar calculation,
and the final shard. This change alone saved 1.0–1.4% on one Spark
and 0.4–0.6% on four at 8K. Neither trial changed the weight format.

### Recurrent state

At 8,322 tokens the state updates took 382 ms on one Spark. Each of
64 value columns per head reads the same query, three keys and update
strengths. Let a warp advance two columns independently while looking
two tokens ahead. This reduces input loads and interleaves independent
dot products, preserving the three ordered corrections and the warp
reduction tree. The control checked output and final state bit for bit.

| Heads per rank | Original ms | Two columns per warp ms |
|---:|---:|---:|
| 24 | 5.72 | 3.59 |
| 12 | 2.79 | 2.71 |
| 6 | 2.58 | 2.70 |

The times are median CUDA event measurements over eleven trials of the
prototype on a single 4,096-token span, eight warps per block. With 24
heads this leaves 96 blocks. With six it leaves only 24.

The initial integration unpacked the pair as soon as it arrived.
Reprofiling showed that this gave up part of the gain. Keep the pair
in one register through the two-token lookahead and extract each BF16
value only when applying the correction. Two sets of 17 trials at 24
heads took 3.53–3.65 ms with late unpacking versus 4.61 ms with early
unpacking. Extending to four columns cost 4.68–4.73 ms. At 12 heads
late unpacking took 2.74 ms versus 2.89 ms for the original single
column. Use two columns for 12- and 24-head prefill without rollback
snapshots. Keep one column for six heads and for decode. Check prefill
output and state against stepping one token at a time.

The serving control used the early unpack at 24 heads and one column
at 12. On three cold prompts per length the one-node median fell from
2.393 to 2.315 seconds at 8K and 9.271 to 8.974 at 33K. The two-node
median fell from 1.687 to 1.677 and 6.532 to 6.493 seconds. The smaller
two-node gain held on all twelve matched probes from 512 to 33K.
Both worlds returned identical replies to their respective controls.

Changing the pinned cuBLASLt plan from 2,048 to 4,096 rows also looked
plausible for full chunks. Some projections sped up and others slowed
down. All six narrow decay and beta widths changed BF16 outputs on the
same 4,096 input rows. Discard that plan before any serving trial.

### Sparse attention

In the 8,322-token trace, each layer visited 14,945,280 selected rows
across three chunks. The three visible prefixes together held just
14,465 rows. Across eight layers this is about 63 GB of logical K/V
reads at 528 bytes per row. The implied rate exceeds the streaming
measurement, so the cache already serves many repeated reads. Repeated
FP8 unpacking and multiplication by the two scales per plane still cost
time. Convert the visible pages once per eligible request span and let
each warp gather BF16 rows in the original logical order. Reuse the
existing split-attention buffer after its previous consumer finishes.
Each span keeps its own request ID and page table.

The table includes conversion time and uses the same ordered, dispersed
selections in both kernels. The ranges cover 4, 8 and 16 local query
heads and compare every FP32 output bit with the paged FP8 path.

| Query rows | Visible tokens | Time change with staging |
|---:|---:|---:|
| 4096 | 5120 | −53% |
| 3201 | 8321 | −51% |
| 512 | 65536 | −41% |
| 4096 | 131072 | −20% to −30% |
| 4096 | 262144 | +34% to +45% |
| 4096 | 1048576 | +80% to +89% |

Concentrated lists were still faster with staging at 262,144. Bound
the path for dispersed lists. Use at most 128 visible tokens per query
and 65,536 total, extending to 131,072 for chunks of at least 4,096
queries. Require room for both BF16 planes and the page map. Keep the
original path for decode, smaller groups than 128 and insufficient
scratch. Unpacking a pair inside the FP8 warp instead regressed 29 of
30 shapes. It removed some FP8 instructions but added scalar BF16
conversions. The staged kernel also passed Compute Sanitizer with
noncontiguous pages, empty lists, tails and the 2,048-token boundary.

### Communication and overlap in serving

Three repetitions of 128-token prose and JSON prompts compared the
default light L2 prefetch with prefetch disabled. With one client,
disabling prefetch increased decode time by 1.0%, 2.3% and 3.5% on
one, two and four ranks. With eight clients the changes were −0.6%,
+0.1% and +1.6%. Preserve the overlap with the recurrent update and
the distributed folds. The prefill residual transition already keeps
the three rounded streams in registers through both readers. Counting
the unavoidable reads and writes of those streams, the updates and
the normalized destinations gives 212–214 GB/s at 8,322 rows.

In the same live comparison, two-rank flag transport shortened single
and eight-client decode by 0.5% and 1.7% relative to write. Reversing
the order with all five classes gave a 2.6% saving at four clients and
3.0% at eight. All 120 responses matched, including both repetitions.
Use flag on two ranks. On four ranks, flag was 1.1% faster in the first
one-client test but 0.4% slower under load. The four-rank write
reduction was also faster in isolation. Keep write there.

On four ranks, keep the paired gate and latent input gather. Repeat the
smaller output projection locally starting at 16 graph rows. The first
prose and JSON comparisons at eight clients saved 0.5–1.0% in decode
time. Reversing the order and including all five classes gave 1.1% at
four clients and 1.7% at eight. All ten class and concurrency combinations
improved, and all 120 replies matched by text and token count. At four
rows the 13.35 µs gather is already below the estimated 15 µs cost of
the extra weight reads. Keep the existing path there.

For cold prefill, compare a four-rank single-segment transport at the
same 16-stripe window with the existing paired segments. Sending a
single segment per launch increased engine time by 1.5–1.8% across
8K, 33K and 66K. Keep the paired transfer. Separately, compare scoring
all index rows on every rank with splitting queries and gathering the
selected logical IDs. With the split, the two-rank 66,620-token probe
fell from 13.992 to 13.392 seconds. The four-rank result fell from
11.451 to 10.643 seconds. At about 33K the reductions were 1.6% and
2.1%. At about 8K the two mechanisms issued the same local scores
because no chunk started beyond the 8,192-token cutoff. Their times
differed by at most 0.8%. Both sides agreed on the replies, including
the transition from 16-bit to 32-bit IDs.

### First integrated prefill check

The following table compares interim server `fdb9c50b29b8` with server
`323054e3bdf5`. It includes the expert, activation and attention changes
and the initial 24-head recurrence with early unpacking. It predates the
paired index scores, two-rank flag transport and local four-rank output
projection. Cold engine seconds are the medians of two different prompts
per length. Each pair used identical prompt hashes, no KV reuse and
separate boots. Run order alternated by world. The 2K measurements
include a first-use cost on the first prompt.

| Sparks | 509–522 tokens | 2,069–2,082 | 8,313–8,446 | 33,281–33,307 |
|---:|---:|---:|---:|---:|
| 1 | 0.277 → 0.272 | 0.779 → 0.728 | 2.654 → 2.402 | 10.277 → 9.275 |
| 2 | 0.171 → 0.171 | 0.509 → 0.496 | 1.811 → 1.707 | 7.032 → 6.578 |
| 4 | 0.125 → 0.124 | 0.394 → 0.377 | 1.446 → 1.360 | 5.629 → 5.249 |

In the same boots, 45 responses per world across the five classes at
one and eight clients matched the control at 256 tokens. Total decode
step time by concurrency changed by at most 0.5%. On every rank the
process storage read count and major fault count stayed unchanged from
startup through warmup, decode and the longest cold request. Available
host memory after the runs was at least 40, 71 and 85 GiB respectively.
Keep the resident gathers. There were no demand reads to prefetch.

### Four-head index scoring at long context

The 8K trace spent only about 13 ms scoring index entries. At 512K
the single-node cold time grew much faster than an extrapolation from
32K. Four of the eight head positions in Nano's matrix instruction
were always zero. Put a second query from the same request in those
positions, sharing each key between eight queries. Keep separate weights,
visible lengths and histograms for both queries. Keep the order of the
four-head sum and the logical IDs used for selection.

For 96 queries at 524,288 positions the original scan took 2.839 ms.
Pairing queries while keeping shared-memory tiles took 2.841 or 2.889 ms
with four or eight warps per block. Caching already hides some of the
repeated loads. In a second test, load the key fragments into registers
in the same order as the shared-memory matrix load. At that length the
control took 2.857 ms. Direct loads alone took 2.640 ms, asynchronous
copies with prefetch took 2.580 ms, and direct loads with paired queries
took 1.812 ms. The last variant also improved 131,072 positions from
715 to 462 µs and 1,048,576 positions from 5.683 to 3.562 ms.

For four queries at 524,288 positions the same change increased time
from 337 to 473 µs. At 32 queries it reduced time from 978 to 777 µs.
Use the paired path for Nano prefill with at least 32 scored queries.
Check every score and histogram bin, including partial groups, mixed
request IDs, empty rows, signed FP8 inputs and power-of-two scales.
Compare the final selections with the padded 32-head reference.

Keep the transport fixed to isolate scoring. The unprofiled probes
matched by prompt hash, length and response with zero cached tokens.
The 8K difference was below 0.5% on every world. Longer prompts show
the effect of sharing the scan across ranks and within a warp.

| Sparks | Cold seconds at 64,836 tokens | Cold seconds at 129,510 tokens |
|---:|---:|---:|
| 1 | 18.485 → 18.166 | 41.001 → 39.647 |
| 2 | 13.029 → 12.851 | 28.213 → 27.490 |
| 4 | 10.313 → 10.275 | 21.758 → 21.527 |

In a separate 129,552-token single-node profile, index scoring fell
from 3.856 to 2.422 seconds. Selection took 2.268 and 2.335 seconds.
The eight layers produce about 67 billion score keys past the first
2,048 tokens. One radix refinement and one gather over 32-bit keys read
about 537 GB, or 2.27 seconds at 236.1 GB/s. More passes and cache reuse
can both change that estimate. Reducing it substantially would require
avoiding a scan while preserving exact selection and tie order.

### Final profiles and remaining costs

The final release server SHA-256 was
`1b27b53ce423088614c58bb7f4958a924098fc27e7bc5541823f4c297dac41ef`.
These Nsight traces use the same graph widths and interval accounting
as the first pass. The last column estimates the difference between the
slowest expert time and streaming the measured tiles once at 236.1 GB/s.
The estimate assumes unchanged routing and no change in cache reuse.

| Sparks | Clients | Graph ms | Longest expert time ms | Exposed communication ms | Estimated expert saving ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 48.91 | 12.85 | 0 | 1.62 |
| 1 | 8 | 104.88 | 50.65 | 0 | 3.55 |
| 2 | 1 | 29.14 | 6.45 | 0.97–1.22 | 0.84 |
| 2 | 8 | 58.02 | 26.03 | 2.14–2.39 | 2.27 |
| 4 | 1 | 17.24 | 3.34 | 1.87–2.51 | 0.51 |
| 4 | 8 | 34.10 | 14.15 | 2.93–4.02 | 2.19 |

Single-client decode reads the lossless BF12 projections for 32
recurrent layers and the target vocabulary. The modeled 3.94 GB divided
across ranks took 16.89, 8.72 and 4.29 ms in representative rank-zero
graphs, or 233, 226 and 230 GB/s. The busiest expert products reached
200–220 GB/s at eight clients. Graph gaps were under 0.42 ms per pass.
At four ranks the rank with the most expert work had 2.98 ms exposed
communication at eight clients. Peers finishing that work sooner spent
up to 4.02 ms waiting. Adding the two largest costs across ranks would
overstate the opportunity. The median within-class range over three
short control repetitions was 0.13–1.21% of the median pass time. It
reached 1.91% in the first four-rank projection trial.

The next table uses rank zero, which finished the long prefill last
in both distributed runs. Times are milliseconds within the cold engine
interval. The attention column includes staging. Communication with
concurrent computation is shown separately from exposed communication.

| Sparks | Tokens | Span | Experts | MXFP8 products | Recurrence | Attention | Exposed communication | Overlapped communication |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8322 | 2335 | 717 | 419 | 238 | 72 | 0 | 0 |
| 2 | 8322 | 1673 | 385 | 212 | 183 | 72 | 130 | 192 |
| 4 | 8322 | 1329 | 218 | 124 | 177 | 72 | 178 | 224 |

At 522 tokens the 337 active experts per layer imply 134, 67 and 33 ms
to stream each selected pair of matrices once at the calibrated rate.
The products took 153, 77 and 41 ms. The larger tiles waste too much
work on these short segments. At 8,322 tokens the routed products
delivered 34–41 useful TFLOP/s and the block-scaled MXFP8 products
45–50. Useful work excludes padding. The unscaled dense peak omits
the quantization, scale application and gathers these shapes require.

Both distributed worlds used two RoCE rails paced at 85 Gb/s per rail
across peers. For 72 folds of width 3,072 with 28 extra 768-wide
latents, the BF16 payload per token is 485,376 bytes. Reduce-scatter
and all-gather send one payload per rank on two nodes and 1.5 on four.
The ideal paced transfer times for the large probe are 190 and 285 ms.
The actual intervals also include synchronization, other transfers and
waiting for producers. The bulk test above regressed when splitting the
paired transfers. The shared residual update already streams at about
210 GB/s. The six-head recurrence remains limited by its small number
of independent columns and the ordered corrections across tokens.

### Mixed serving

Start a 256-token prose response, then inject a cold 4,302-token
recall request after the third streaming update. Repeat with a distinct
prompt. On every template the incumbent text matched the solo response,
both requests matched the control and both recall answers were correct.
Single and paired images, streaming, multiple choices, concurrent
images and images crossing chunk boundaries also passed.

| Sparks | Recall prefill ms, control → final | Longest gap between stream updates ms, control → final |
|---:|---:|---:|
| 1 | 1659–1661 → 1571–1578 | 705–710 → 632–662 |
| 2 | 1262–1268 → 1190–1194 | 552–555 → 507–509 |
| 4 | 1046–1059 → 953–972 | 453–482 → 428–831 |

The last four-node request started at 4,096 tokens per tick after
the quicker first prefill. Its control started at 2,048. The adaptive
scheduler traded a longer pause for earlier completion, within its
1,000 ms decode-gap target. These two trials show the effect of
chunk size on the stream. They cannot estimate tail latency.

### Release comparison before the campaigns

Use the same two cold prompts per length as in the first integrated
check, with profiling off and the final settings on each world. The
following are diagnostic engine seconds, comparing `323054e3bdf5` with
`1b27b53ce423`. Prompt hashes, computed counts, replies and finish
reasons matched in all 24 pairs. Every probe started cold.

| Sparks | 509–522 tokens | 2,069–2,082 | 8,313–8,446 | 33,281–33,307 |
|---:|---:|---:|---:|---:|
| 1 | 0.277 → 0.268 | 0.779 → 0.712 | 2.654 → 2.337 | 10.277 → 8.970 |
| 2 | 0.171 → 0.170 | 0.509 → 0.488 | 1.811 → 1.699 | 7.032 → 6.506 |
| 4 | 0.125 → 0.123 | 0.394 → 0.376 | 1.446 → 1.350 | 5.629 → 5.204 |

At the 256-token cap all 135 greedy replies at one and eight clients
matched the interim binary by prompt, text and token count. All 15
single-client replies matched a separate plain boot of the final binary.
The sampled runs at one and eight clients exercised acceptance and
rejection on all worlds. At eight clients the five-class decode step
time changed by +0.2%, −1.7% and −1.4% versus the interim build.
On one Spark the single-client change of +0.9% was within the short
control spread. No retained change targets one-node decode.

After the tests, the tightest rank on each world still had 40.4, 71.2
and 85.9 GiB available respectively. There were no additional storage
reads or major faults after startup on any rank. The larger tiles use
the existing workspaces. Neither the placement nor the supported pool
or slot counts changed. Use the [campaign tables](benchmarks.md#serving-performance)
for the deployment comparison.
