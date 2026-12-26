# Hy4.1 Flash native target

## 2026-12-24 design and controls

Use [Tencent's checkpoint](https://huggingface.co/tencent/Hy4.1-flash/tree/0db369642c550cab91645d0c4a6bc1739da2ac0c)
and the [Transformers forward](https://github.com/huggingface/transformers/blob/aac86b4686cb8d29465a21ff9fb40c3c08b82098/src/transformers/models/hy_v4_flash/modeling_hy_v4_flash.py).
The 132 shard headers contain 1,968 tensors and agree with the index's
440,533,691,524 bytes. The language target uses 1,436 tensors comprising
437,896,202,324 bytes. Vision and DFly have separate parameters. All target
matrices are BF16 except the FP32 hyper-connection and index pooling
matrices. Index pooling bias and output norm, sink logits, expert selection
bias and all remaining hyper-connection parameters are FP32. The four
120,818-element Engram vocabulary maps are signed 32-bit integers.

The plan uses the session and paged block protocol with one token-ID plane
alongside the latent and index planes. This makes a partial-page copy carry
the last two tokens for Engram plus the unfinished four-token index group.
A prefix cut in a group must allow a new continuation to finish it. Keep
the complete group key in the fourth slot and earlier keys untouched.
Keep the current partial group visible even once a prefix passes the 2,048 token selection budget. Use all 512 positions in
the sliding window, including the current position, and per-head sinks.

The dense first layer splits gate and up rows and down columns. Every
routed expert splits on the 1,536 intermediate axis, including independent
slices of both halves of the fused gate/up tensor. This balances all 16
routes on every rank. Replicate the 1,536-wide latent adapters, shared
expert, first Q/KV projections, indexer and token embeddings. Split the
second attention projections, gate and sink by head, output by columns and
the untied output head by vocabulary. Split the 16 hash heads by head
count, honoring unequal primes. Reduce the gathered rows over disjoint
ownership before the five Engram projections. All table entries stay
resident. Use bounded staging for both cold slicing and warm image reads.

| Ranks | Largest language-only rank before alignment | Decision |
|---:|---:|---|
| 1 | 407.82 GiB | Exceeds GB10 unified memory |
| 2 | 205.55 GiB | Exceeds GB10 unified memory |
| 4 | 104.41 GiB on rank 3 | Budget 51,460 bytes per token plus block tables and workspace |

Measure decode and cold prefill independently on an isolated deployment.
The first prediction is that explicit lists of nonempty expert tiles
reduce prefill padding without changing route order or reductions. Compare
the grouped kernels to an independent BF16 host forward at short, repeated
and uneven routes. At decode, compare grouping against a single-row path,
checking the same token alone, batched and with a reader. Check iHC output
before and after the sandwich norms, Engram's training-time E4M3 round
trip and cache movement at partial cuts. Reject candidates that lose
numerical agreement, cost more than the control or cannot demonstrate a
win above the measured noise. Collectives, attention, residency, drafting
and longer-context effects require integrated traces before a performance
claim.

### Lossless BF12 and the first operation controls

The BF12 option selects the shared row-window codec. Pack every routed
matrix, Engram table and projection, attention GEMM, dense and shared
projection, latent adapter and the untied output head. Keep the token
embedding, first dense down projection, direct router, absorbed KV
projection, ViT and the small
unpacked vectors in their original storage. The engine
loads native BF16 unless the deployment selects the packed format. Rank-local slices precede encoding, important for down columns
of K=384 and dense down at K=3456. Packed-only loading has no resident
raw copies of these matrices. Build self-contained chunks of at most
32 MiB input in 128 MiB of pinned memory, then rebase row and escape
indices while streaming to the device. Warm image reads bypass encoding.
The following conservative bounds include the vision stack, alignment,
row offsets, one exceptional weight per thousand and one raw row in
64. They exclude the KV pool and workspaces.

| Ranks | BF16 bytes | BF12 bytes | Both forms together, bytes |
|---:|---:|---:|---:|
| 1 | 438,829,509,888 | 343,604,409,344 | 779,533,795,584 |
| 2 | 221,635,430,144 | 173,854,060,032 | 393,117,848,832 |
| 4 | 113,037,995,520 | 88,978,560,256 | 199,909,155,584 |

These are the maximum ranks from counting the actual bindings. The
1,877 target and vision names, shapes, dtypes and sizes agree with the
serialized headers. Four ranks in packed mode also budget 485,907,352
host bytes for encoding, released before serving. The other world sizes
and four ranks with both copies exceed unified memory even without KV.
The per-token total with the four-int image-position plane is 51,476
bytes before page tables.

The expert kernels clamp gate and up and round SiLU before the product.
They accumulate each down projection and the ordered weighted sum of
local contributions in FP32, then round the sum for the TP fold. This
is the DGPP ordered reduction. The Transformers eager implementation
also rounds each down row and its weighted addition to BF16. The
difference is covered by numerical tolerance against the CPU reference.
The same executable and route IDs must give identical bits across
tile sizes and packed/native paths.

On 2026-12-24, the first isolated GB10 measurements used rank 3 of
layer 29, 512 real experts, 16 distinct deterministic routes per row,
1536 activation columns and 384 local intermediate columns. Slice the
fused gate/up tensor independently on each half of each expert, then
the down tensor on its last axis and pass both raw BF16 files to
`DGPP_BF12=on hy41_kernels_test --bench gate_up.bin down.bin`. Warm each arm twice, use CUDA events on
the kernels from route grouping to ordered sum, and compare every BF16
result bit. These are kernel timings only. The actual resident matrices
were 1,811,939,328 bytes BF16 and 1,368,873,056 bytes BF12. The first
one-row sample, 316 versus 304 us, suggests a 43 MB BF12 stream running
at only 141 GB/s. The 16-row samples reached 171 GB/s packed and 189
GB/s BF16. Test replacing per-element expansion on the common no-escape
path with packed pair arithmetic to reduce integer issue pressure.
Reject on any bit mismatch or if single-client and busy costs fail to
improve above repeat noise. Compare the two tile heights separately
under repeated routes and uniform spread.

Pairwise exponent expansion was bitwise but inconclusive at one row
(297 vs 301–304 us) and lost at 8 and 16 rows, so it was removed.
For iHC, the first 2,048-row control took 1,433 us for one complete
collapse/expand. The eight gating dots redundantly read the same BF16
residual and compute eight identical norms. Test doing all eight at
once for prefill while retaining the same per-thread FMA chain. Keep
decode on the parallel output grid if fusing the dots exposes too few
blocks there. Compare the full output and every FP32 gate bit.

At 128, 512 and 2,048 rows with 3,072 channels the first fused iHC
measurements were 44, 134 and 1,164 us against 56, 223 and 1,433 us.
The one-row grid still costs 23 us. Test unrolling that dot by eight
to overlap loads and retain its FMA order. Test the placement of the
64-row transition with both kernel variants active. For packed routed
weights, specialize K=1536 and K=384 to remove repeated runtime tail
selection and stride math in the hot loop. Keep 16-row tile control
comparisons and reject bit mismatches.

The narrow loop unroll left iHC at 22.5 us on one row. The 64-row
fused block cost 38.9 us against the 63-row narrow control's 34.8 us.
Move the cutoff to 96. Specializing the expert widths failed to give
a consistent improvement (e.g. 300.6 vs 298.3 us on one row and 4,021
vs 4,020 us on 16) and was removed. The 64-row expert tile wins once
the mean reaches 16 rows, e.g. 7,986 vs 9,590 us on skewed 512 and
11,918 vs 18,927 us on spread 2,048. Below that the arms are close,
and the smaller tile wins on one row. Test retaining the 12 residual
elements per thread in registers across the iHC norm to save redundant
global stores and reads. Reject a bit discrepancy or a slowdown.

Retaining row values across both sandwich norms lowered one-row iHC
from 22.6 to 18.4 us and eight rows from 24.6 to 20.4 us. To test
whether decode still serializes on weight fetch latency, expose all
48 terms of each gating dot as compile-time offsets in the 3,072-wide
path. Preserve accumulators and reductions bitwise. Test paired narrow
and 96-row crossing measurements.

The compile-time narrow dot cost 20.5 us instead of 18.4 us on the
one-row shape and was removed. The register reuse and fused prefill
controls remain. Three repetitions of `DGPP_BF12=on hy41_kernels_test --ihc`
on a single GB10 gave the following results. Each point uses two warmups
and 20 iterations between CUDA events. The iHC column includes collapse,
the two sandwich norms and expansion. Engram injection starts with the
five FP32 products in memory. The lookup control uses small prime tables
to measure the hash and vector work in isolation. The results exclude
TP folds and need a serving trace to establish their integrated effect.

| Rows | Initial iHC, µs | Final iHC median, µs | Final range, µs | Engram injection, µs | Lookup, µs |
|---:|---:|---:|---:|---:|---:|
| 1 | 22.6 | 18.4 | 18.4–18.4 | 2.9 | 4.2 |
| 8 | 24.6 | 20.6 | 20.5–20.8 | 8.2 | 4.2 |
| 16 | 25.8 | 20.7 | 20.5–22.2 | 8.3 | 4.2 |
| 95 | | 41.2 | 41.0–41.4 | 23.0 | 4.2 |
| 96 | | 35.7 | 35.7–37.0 | 22.5 | 4.2 |
| 128 | 55.5 | 36.9 | 36.9–38.9 | 28.6 | 4.6 |
| 512 | 223.0 | 125.8 | 123.9–127.3 | 238.2 | 10.3 |
| 2,048 | 1,433.0 | 1,153.8 | 1,152.0–1,167.3 | 1,338.2 | 28.6 |

One actual layer's 16 routed experts occupy 42.78 MB in packed form
on this rank. Reading those bytes once at 189 GB/s, the fastest
observed native arm at 16 rows, would take 226 µs. The measured one-row
packed path at roughly 300 µs thus leaves about 74 µs per routed layer
relative to that reference rate, or 3 ms over 41 layers. This includes
activation, routing and epilogue work. At 16 rows, 254 distinct experts
require 679 MB, or 3.59 ms at the same rate, versus about 4.1 ms measured.
At 2,048 rows the skewed sample issues 848 large tiles against 2,274
small ones. Reissued weights may hit L2. Multiplying the tile count by
bytes per expert measures requested traffic and can exceed DRAM bandwidth.

The CPU-only `hy41_kernels_test --host` checks rank-local tensor slices
at world sizes one, two and four, including odd byte boundaries. The
device test covers asymmetric SwiGLU clipping, skewed experts, padding
and interrupted pages. Routed output relative L2 against an independent
host product was zero on the 128 by 32 control and 3.44e-6 on the actual
1,536 by 384 geometry. Forced tile sizes agreed bitwise, as did each
compared FP32 gate and the normalized residual on the fused path. Further
whole-model validation, I/O, graph, collective, load and draft measurements
belong to the [integrated plan](hy41_flash_plan.md).

### DFly2.1 placement

Enabling proposals adds all 91 DFly tensors. With this option the 1,968
bindings exactly match the shard census. The five 32-head layers split
heads and 9,216-wide MLPs over the same rank groups as the target. Their
sink vectors are BF16. Replicate fusion, the two 6,144-input correction
projections and the 128-output down projection, then split the vocabulary
correction rows like the main output head. This saves a collective on
each sequential proposal. A one-row confidence projection and all
seven slot scales remain raw. Packed modes use the same matrix dispatch
for draft and target.

| Ranks | BF16 weights with draft, bytes | BF12 weights with draft, bytes |
|---:|---:|---:|
| 1 | 440,533,741,824 | 344,932,848,384 |
| 2 | 222,569,220,864 | 174,581,293,568 |
| 4 | 113,586,565,632 | 89,405,191,424 |

DFly adds 426,631,168 planned bytes per packed rank on four nodes.
The per-token record adds 6,144 bytes of final hidden state and 10,220
bytes of selected group IDs, for a total 67,840 bytes with vision
positions. Each image key covers the selected bindings and residency.
Enabling the draft reuses the same target file and adds a second file
for the draft tensors.

### Loader startup controls

The initial key included the optional DFly placement. Toggling the draft
would invalidate the complete target image and repeat the rank's NFS
read. Separate its 91 optional tensors into an additional file, keeping
the existing plain target key. The prediction is zero target misses
after building once, for any depth including disabled. Test cold plain,
draft enabled, depth change and plain again on a synthetic checkpoint.
Require separate target and draft counts and reject a mismatched payload
or shape. Measure the cost of gathering strided expert rows
on the 10 Gb/s storage network before changing their I/O.

The independent GB10 loader probe produced 0 of 4 target hits cold,
then 4 of 4 at depth two while the new draft missed once. Depth seven
reused all five entries. Plain loading again reused the same four
entries. Revising the first source value invalidated both images.
To populate a rank without standing up a server, run
`DGPP_BF12=on hy41_kernels_test --load CHECKPOINT RESIDENT_DIR RANK 4 DEPTH`.
The probe uses the production loader. The sampling probes on NFS
overlapped a download and four simultaneous staging readers. This
prevents attributing differences to the I/O mode. Keep the standard
mapping and use local staging in the integrated test.

### Further decode controls

The packed shared gate and up each stream 7.08 MB per layer. Neither
matrix alone triggers the large packed product, but together they
exceed its launch threshold. Test one paired tensor-core launch
versus two independent products. Require identical outputs at each
batch width and compare both sides of the supported row limit.
For the short expert segments, test replacing block-wide barriers
and asynchronous activation copies with independent warp staging of
both operands. Reject any loss above repeat noise or changed BF16
output on real layer-29 routes.

Warp-only staging of the activation and weights slowed the routed
one-row path from 301 to 311 µs and eight rows from 2,118 to 2,308 µs.
It duplicated activation traffic and lost the asynchronous pipeline.
Remove it. The narrow gate grid is 192 blocks on 48 SMs. Test halving
the per-block output width for twice the independent blocks and the
same number of active warps while retaining the ordered arithmetic.

Doubling the number of independent narrow blocks regressed the one-row
expert from 302 to 350 µs and the eight-row case from 2,087 to 2,156 µs.
Remove it. Grouping two shared gate/up projections or the four Engram
keys won across 1–32 rows with no changed outputs. The two latent
adapter shapes and the shared down projection have the same 7.08 MB
payload as one Engram key. Test using the multi-product kernel on
those matrices singly. It can overlap activation staging. Keep the
existing single-product form wherever wins are within repeat noise.

For single projections at 7.08 MB the two launches traded places
between repetitions, for instance 49.6 vs 47.1 µs then 44.8 vs
46.9 µs at one row with 1,536 outputs. Retain the common single
dispatch. Packed expert tiles synchronously decode their weights,
so only activations use asynchronous copies. Test two staging slots
in place of three to increase the number of resident blocks. Require
identical outputs from the same gates through the ordered sum, keep
the three-stage path if latency wins fail to repeat at neighboring
shapes.

Shortening the packed pipeline regressed 306.5 to 321.5 µs on one
row and 4,120 to 4,511 µs on 16. At prefill the improvement was under
one percent. Reject this change. The latency sensitivity motivates
the opposite control, keeping one extra activation copy in flight on
the narrow tile. This fits the short shape's static memory budget.

Four stages cost 323 µs versus 302 µs on one row. With four rows,
three tests of the spread routes gave 1,087–1,106 µs versus
1,154–1,158 µs. Tests at 3, 5, 6, 7, 8, 9, 12 and 16 rows also favored
the extra copy. Keep four stages on 3–16 packed rows at the TP4
production widths. The one-row and two-row arms keep the smaller
shared-memory allocation. Beyond 16 rows the results reversed across
replicates. The final dispatch was tested against the three-stage
16-row tile and the larger prefill tile. These are CUDA event means
over 18 iterations. The skewed route fixture repeats one set of 16
experts on two of every three rows.

| Rows | Spread control, µs | Spread selected, µs | Skewed control, µs | Skewed selected, µs |
|---:|---:|---:|---:|---:|
| 2 | 632.5 | 628.4 | | |
| 3 | 891.0 | 822.9 | 572.6 | 551.1 |
| 4 | 1,158.1 | 1,112.2 | 859.6 | 782.2 |
| 8 | 2,125.1 | 2,016.0 | 1,157.8 | 1,059.6 |
| 16 | 3,979.1 | 3,930.4 | 1,800.1 | 1,759.6 |
| 17 | 4,438.6 | 4,340.6 | 1,829.9 | 1,827.1 |

Two and 17 rows use the same kernel as their controls. The differences
at those sizes illustrate run variation. The 64-row tile took 558.5 µs
at two spread rows, a candidate for a future test with measured routes.
No serving conclusion follows from the synthetic selection pattern.

### Grouping projections at the packed launch threshold

Use `DGPP_BF12=on hy41_kernels_test --gate-up` for this check. Keep
the common unsplit tensor-core sequence, change only how independent
projections with the same input shape share a kernel, and require
identical output bits. Cycle through eight independent gate/up pairs
and four sets of Engram key weights to exceed L2 capacity. These
controls use deterministic synthetic matrices of the TP4 production
dimensions. Two warmups precede 80 measured iterations per gate pair
and 32 iterations per group of four keys. Each table cell gives
microseconds for the separate products followed by the grouped path.

| Rows | Shared gate/up, 1,536 outputs | Dense gate/up, 3,456 outputs | Four FP32 Engram keys, 3,072 outputs |
|---:|---:|---:|---:|
| 1 | 89.66 → 70.75 | 175.11 → 150.99 | 155.87 → 130.77 |
| 8 | 98.75 → 72.71 | 188.12 → 151.15 | 168.55 → 136.25 |
| 16 | 101.37 → 76.73 | 182.63 → 152.52 | 176.06 → 131.99 |
| 32 | 103.55 → 76.94 | 199.01 → 166.35 | 181.62 → 138.60 |
| 33 | 179.94 → 180.64 | 471.57 → 457.52 | 362.72 → 349.02 |

At 33 rows the two arms use the same prefill path. The first 32
rows benefit from combining small grids. Each shared projection's
7.08 MB falls below the common 8 MiB heuristic until the products
are combined. This saves one launch in each of 42 MLPs and three in
each of four Engram layers. The one-row times imply about 0.9 ms of
potential savings per pass before overlap. The integrated graph,
fabric delays, cache behavior and draft schedule determine how much
of that reduction is visible.

### Longer expert segments

A TP4 prefill chunk can have 2,048 tokens and therefore 32,768
expert assignments. Even when the mean fills a 64-row tile, a
slightly popular expert has to issue its weights twice. Test a
128-row tile with two pipeline stages (40 KiB of shared memory)
and a second masked activation gather per block. Keep the inner
product order, SwiGLU and ordered sum intact. As a second control,
move the 16-to-64 transition earlier to reduce reissues on smaller
skewed chunks. The 32-row intermediate tile did worse than 64
rows with concentrated routes, losing 6% at 512 tokens and 17% at
1,024. It was removed.

The layer-29 rank-3 controls alternated tile heights on the same
input, checking output bits after each arm. Two CUDA event samples
per arm used eight iterations each at prefill widths. In addition
to the fixed patterns, draw distinct IDs per token with MT19937
seed 474747, uniformly across 512, then with one draw in three
restricted to the first 64 experts. These are controlled route
patterns using trained weights. Live requests can have different
reuse. Durations below include routing and ordered accumulation.

| Tokens | Distribution | Earlier tile | New tile | Earlier µs | New µs |
|---:|---|---:|---:|---:|---:|
| 384 | Random, concentrated | 16 | 64 | 9,310 | 8,799 |
| 511 | Random, concentrated | 16 | 64 | 9,925 | 9,034 |
| 2,048 | Random, uniform | 64 | 128 | 12,315 | 11,827 |
| 2,048 | Random, concentrated | 64 | 128 | 13,028 | 12,213 |
| 2,048 | Two of three repeated | 64 | 128 | 14,224 | 13,024 |

At 128 tokens both random samples were within 1.2% for the first
transition. At 256 tokens they favored 64 rows by 1.3–1.5%, rising
to 13% with two of three repeated. At 1,024 tokens the second
transition was within 1.5% for both random samples. At 1,280 and
1,536 tokens it saved 3.8% and 4.9% on the concentrated sample and
was within 2% on uniform inputs. Use mean segment sizes of 8 and
40 to dispatch the two larger tiles at the production TP4 widths.
Test the second gather at 63, 64, 65, 127, 128 and 129 rows, as
well as partial tails with repeated experts and padding.


### First real load

The first load stopped at `model.layers.0.mlp.down_proj.weight`. On
all four 3,072 × 3,456 rank slices, every row needed more than the
64 allowed exceptions. The mean per row ranged from 729 to 776.
Use the native projection for this matrix. Packing it would retain
an unused packed payload alongside every original row. This changes
the storage plan by about 4.7 MiB per rank compared with estimating
a typical packed matrix. The resident image layout version changes
with the placement. The loader test checks for just one native copy
on both initial loads and restores.

The first routed layer exposed a second loader issue. On rank 2 a
43,690-row portion of the down projection had 6,040 exceptional
rows, or 13.8%. Over the complete 786,432-row matrix, 17,014 rows
needed the fallback (2.16%). Rank 1 showed the same concentration.
The shared encoder's one-eighth limit describes a whole matrix.
Apply it to that matrix across chunk boundaries and on image restores.
Keep the fixed per-chunk staging bound, bound the matrix's host side
vectors separately and enforce the aggregate rank budget. The image
test places a cluster of 200 exceptional rows at the end of a table
that crosses the encoder's 32 MiB input boundary. It checks the last
index after loading and after reusing the resident image.

### 2026-12-24 · Routed expert bandwidth on short batches

The selected TP4 path takes about 300 µs for the first 16 experts.
An ideal pass at 200 GB/s would read their 42.8 MB in 214 µs.
The current path synchronizes a block and runs its unpack twice for
every 32 columns. Test longer contiguous weight windows with the row
metadata retained in registers. Stage all active input rows once and
reuse them for each warp's output. Keep the warp's arithmetic in the
same 16-element order. Check each output bit against the current
pipeline using the same rank-three expert slices, concentrating on
1–4 rows and eight-row decode. Measure prefill independently with the
128-row control. Discard a shape where repeated time fails to improve.

#### Coalescing the short expert product

One warp owns eight output columns. For each weight row, four
adjacent lanes fetch a 64-byte run from each gate/up plane. Issue the
first 1,024 columns or the entire 384-column down row before waiting
for asynchronous activation copies. Transpose the expanded fragments
in warp-local shared memory. The MMA instructions still see ascending
groups of 16 input columns. Two warps share the same staged activation
for a corresponding pair of gate and up outputs. The short path uses
four warps per block for one to four tokens and two warps above four.
It stages up to one, four or eight rows and splits segments longer than
eight. The tile list needs at most 2 KiB more scratch per rank and
uses the existing allocation for a full 2,048-row prefill.

For the comparison, the control selects the former three-stage
16-row kernel, including its four-stage override at 3–16 tokens.
Both arms retain the 64- and 128-row tile thresholds. The new large
tiles reuse row metadata and load adjacent down fragments as a
16-byte significand vector plus an eight-byte exponent vector.
The 512 real expert matrices on the same layer-29 rank-3 slice
occupied 1,368,873,056 packed bytes. Run the two paths in one
release binary on an isolated GB10. Alternate their order over
three repetitions with two warmups before each arm. Use CUDA events
from route grouping through ordered accumulation. Each sample is a
mean of 60 iterations at one and two tokens, 25 up to eight, eight
up to 32, and four thereafter. The table gives sample medians.
The repeated pattern fixes two tokens in three to the same 16
experts. Both patterns use synthetic inputs and route IDs.

| Tokens | Spread control, µs | Spread selected, µs | Repeated control, µs | Repeated selected, µs |
|---:|---:|---:|---:|---:|
| 1 | 315.8 | 229.9 | | |
| 2 | 602.4 | 429.8 | 597.5 | 430.0 |
| 3 | 799.5 | 627.2 | 564.0 | 418.0 |
| 4 | 1,123.2 | 807.3 | 832.3 | 627.1 |
| 5 | 1,348.7 | 970.8 | 797.0 | 592.3 |
| 8 | 2,096.7 | 1,553.8 | 1,108.6 | 787.4 |
| 9 | 2,389.9 | 1,732.3 | 1,187.7 | 806.6 |
| 16 | 4,078.7 | 3,104.2 | 1,854.2 | 1,465.5 |
| 32 | 6,355.6 | 4,782.8 | 3,204.2 | 2,482.0 |
| 128 | 8,406 | 6,501 | 6,636 | 5,494 |
| 255 | 8,737 | 7,014 | 7,638 | 6,905 |
| 256 | 8,551 | 8,669 | 6,890 | 6,726 |
| 512 | 9,186 | 8,895 | 8,154 | 7,782 |
| 1,024 | 10,064 | 9,930 | 10,075 | 9,636 |
| 1,280 | 10,312 | 10,223 | 10,811 | 10,468 |
| 2,048 | 11,647 | 11,634 | 13,068 | 12,797 |

The 31 pairs agreed on gate activations, FP32 down values and ordered
outputs. The persistent fixture uses byte comparisons on both live
intermediates across the dispatch boundaries and includes padding.
The maximum relative L2 error against the host product remained
3.44 × 10⁻⁶. The original command with the two slices exercises these
shapes with forced tile sizes and automatic dispatch. The earlier
four-stage override was removed after the paired run.

Fetching just 128 columns at a time cost 257 µs at one token and
1,747 µs at eight. Preloading the gate after waiting on activations
still took 259 µs and 1,720 µs. Moving both projection fetches ahead
of that wait gave 217 µs and 1,595 µs with four warps. The two-warp
variant cut the latter to 1,509 µs and lost at one token. Eight
warps incurred register spills in the gate projection. On the large
tiles, using two shared matrix loads per weight fragment instead of
the direct words gave mixed results, including a 1.1% regression at
512 random uniform tokens. Keep the direct loads.

The eight-row path wins on short prefills too. A second experiment
selected distinct random IDs per token, either uniformly or with
70% of draws restricted to the first 128 experts. At 128 tokens the
median times fell from 8.18 to 6.24 ms uniform and from 6.89 to
5.51 ms concentrated. At 256, a forced eight-row tile still won on
random inputs but tied the earlier 64-row tile on the repeated
pattern. At 512 the small tile lost 3% on spread and 18% on repeated
routes. Start the 64-row tile at eight assignments per expert and the
128-row tile at 40. With these tile sizes the vector loads on random
concentrated inputs reduced 1,024 tokens from 10.61 to 9.97 ms and
2,048 from 12.33 to 11.79 ms. Uniform results at the two transitions
varied by about 1–2% in either direction.

A single pass through 16 distinct experts implies 42.78 MB and
186 GB/s at the paired median. The 128 distinct experts at eight
tokens give 220 GB/s. These estimates reach 80% and 94% of the
[234 GB/s sustained read reference](model_optimization.md#eliminate-copies-and-reuse-values-while-they-are-live).
At that reference rate, the remaining difference for one token is
47 µs per layer, or 1.9 ms across 41 layers, including the price
of grouping, decoding, activation traffic and accumulation. The
measured gain at one token would save 3.5 ms over 41 isolated
layers. These are per-pass estimates. A serving trace must establish
exposed time and tokens committed per pass. For large prefills the
same bandwidth ratio overstates headroom because of activation reads,
extra partial writes and reuse of hot weights across tiles.

#### Second pass over the remaining expert work

The 16-slot, 1,536-wide output falls through to the generic per-column
insertion sort. Test the existing vectorized sum which orders the
routes once per block and reads four FP32 values at a time. Compare
sorted IDs, reversed IDs, ties and masked tokens against the same
ascending FMA chain. Check the sum alone, then the whole routed path.
For one-token decode try eliminating the grouping launch by using each
slot's input ID directly. Test issuing the gate tail two 256-column
steps earlier and keeping four gate/up pairs inside a single warp
to eliminate their block rendezvous. Compare exact outputs on the
same inputs. Reject changes within run variation or any mismatch.

The existing vector sum won on all tested token counts. Keep the
specialization for FP32 partials, BF16 output, sixteen choices, 1,536
outputs and no shared row, subject to the common alignment checks.
Retain the stable order for ties. A host test independently sorts
the IDs and checks every output bit using FP32 fused multiply-adds.
For the isolated sum, alternate the generic scalar kernel, the
128-thread vector kernel, a 32-thread vector variant and a warp
shuffle variant. The latter two saved at most 1.1% over the existing
vector implementation at 2,048 rows. Use the existing implementation.
The sum reuses a warm input where it fits L2. Each point gives the
median of three CUDA event means, with two warmups and 160 repetitions
through 32 tokens, 20 through 512 and eight at 2,048.

| Tokens | Sorted scalar, µs | Sorted vector, µs | Unsorted scalar, µs | Unsorted vector, µs |
|---:|---:|---:|---:|---:|
| 1 | 6.1 | 4.1 | 6.1 | 4.1 |
| 8 | 6.1 | 4.1 | 12.3 | 4.1 |
| 32 | 12.3 | 4.1 | 32.0 | 4.1 |
| 128 | 36.8 | 11.6 | 104.7 | 10.2 |
| 512 | 281.5 | 227.3 | 386.3 | 215.4 |
| 2,048 | 1,068.0 | 903.4 | 1,535.9 | 851.5 |

The sorted inputs model the real router. The stress case also
includes padding. The unsorted advantage therefore includes some
skipped work. At 2,048 tokens the sorted full expert pass dropped
from 11.40 to 11.23 ms with spread routes, and 12.03 to 11.88 ms
with repeated routes. Shorter passes moved in either direction by
a few percent. The isolated sum accounts for only a few microseconds
there. Eliding grouping on a single token initially saved 3 µs but
lost 6 µs on a second sample. Issuing the gate tail early and using
warp shuffles each changed spread costs by less than 1% at one to
16 tokens. Fetching a single activation row directly into registers
cost 243 µs versus 217 µs with staged input. Skipping zero copies
of wholly absent row groups gave under 1% at 2,048 tokens and lost
roughly 3% at 256. Discard these alternatives.

#### Rolling the activation window for prefill

The first eight-row kernel reached 220 GB/s on 128 distinct experts,
but the 64-row prefill tile stepped back to roughly 160 GB/s. Test
the same coalesced warp loads for 16 and 32 expert rows. Stage two
halves of the input. As the second half feeds the MMA loop, refill
the first half with asynchronous copies. A 16-row block can stage
1,024 activation columns. A 32-row block stages 512, and reuses
each weight fragment in two independent 16-row MMA groups. The
down product's 384 columns fit in one stage for either height.
At 256 uniform random tokens, 16 rows with four warps reached
6.70 ms and 32 rows reached 6.27 ms. At 512 the same comparison
gave 7.29 and 6.74 ms. Keep the 32-row implementation.

Each pair below compares the prior automatic tile with the chosen
32-row product. Both use the same ordered vector sum. The timings
include grouping, both products and the weighted sum on layer 29.
Use the median of three alternating CUDA event samples after two
warmups, with four iterations per sample. These measured gains
supersede the earlier 64-row crossover.

| Tokens | Warps | Spread earlier → new, µs | Repeated earlier → new, µs |
|---:|---:|---:|---:|
| 32 | 4 | 4,689 → 4,406 | 2,403 → 2,194 |
| 128 | 4 | 6,254 → 5,994 | 5,306 → 4,443 |
| 256 | 4 | 8,274 → 6,406 | 6,407 → 5,358 |
| 512 | 4 | 8,908 → 6,903 | 7,532 → 6,385 |
| 768 | 8 | 9,298 → 7,441 | 8,286 → 7,503 |
| 1,024 | 8 | 9,723 → 7,950 | 9,409 → 8,460 |
| 1,279 | 8 | 10,236 → 8,765 | 10,361 → 9,552 |

Four warps have no register spills. Eight warps spill 32 bytes per
thread in the gate projection but reuse each activation copy across
twice as many outputs. The larger block lost 4.8% at 512 spread
tokens, then gained 11.9% at 1,279. At 768, repeated and concentrated
routes favored eight warps by 1.7% and 2.1%, while spread favored
four by 2%. At 2,048, the eight-warp product still saved 7% on the
spread control, but lost 1% on repeated and 7% on random concentrated
routes. Keep the earlier 128-row transition at an average of 40
assignments per expert for long chunks.

The final TP4 packed dispatch uses eight-row tiles below a mean of
one assignment, 32-row tiles from one through just below 40 and
128-row tiles thereafter. Change from four to eight warps on the
middle tile at a mean of 24. The production token boundaries are
32, 768 and 1,280. The original 16- and 64-row controls remain
available for testing. A release fixture with the updated common
sum passed 46 real-weight shape and route-pattern combinations.
The forced tests include both sides of the second MMA group, partial
tiles, exact live FP32 down values, reversed selection IDs and
negative positions. Compute Sanitizer memcheck reported zero errors
for the coalesced expert kernels.

For a last bandwidth check, the merged fixture processed distinct
expert payload at 196.5, 220.5 and 234.0 GB/s on the one-, eight-
and 32-token spread cases. At 2,048 spread tokens the 128-row
product took 11.06 ms. Six gate activation reads and twelve down
activation reads per token/expert assignment request about 906 MB.
The partials add 403 MB for a full write and read. Including the
weights and other outputs yields about 2.71 GB of requests. L2 can
serve repeated activations. Counting a single read of each instead
gives about 1.93 GB and a lower-bound time around 8.2 ms at 234 GB/s
before overlap, compute and grouping. These bounds explain why a
weight-only bandwidth ratio is misleading for a long prefill.

#### Large route tables and expert occupancy

At 8,192 tokens the old grouping code visits up to 134 million
selection slots. It scans the 131,072 slots separately for each of
512 experts during counting and again when placing rows. Extend the
common tiny-batch mask idea to 32-token groups. One bit per token
and expert is sufficient because a token's sixteen expert IDs are
distinct. Scan the popcounts along the token axis, then scan 512
experts once for row and tile offsets. Each slot computes its own
destination with one popcount of lower bits. Include an extra mask
for padding, preserving the stable order of skipped rows. Reuse the
FP32 down buffer for the two mask and offset planes until the next
product. At most 1,050,624 temporary bytes are live.

| Tokens | Earlier grouping, µs | New grouping, µs |
|---:|---:|---:|
| 8 | 4.1 | 12.2 |
| 9 | 22.5 | 12.4 |
| 32 | 4.1 | 13.6 |
| 33 | 26.1 | 13.5 |
| 128 | 32.0 | 13.5 |
| 512 | 59.4 | 13.7 |
| 2,048 | 175.5 | 17.9 |
| 6,144 | 483.7 | 28.7 |
| 8,192 | 638.7 | 34.8 |

Use the common single-block path when the token count fits both
one tile and its 64-token mask. Retain the generic fallback above
8,192 tokens, on geometries other than 512 experts and sixteen
choices, and for explicitly forced tiles. These grouping measurements
use unpadded synthetic selections and a median of three alternating
CUDA event samples. The persistent fixture compares every live
entry of the segment, gather, slot and tile arrays and all output
bits against forced tiles at 16 through 8,192 tokens, including
uneven lengths and padding. Compute Sanitizer memcheck and racecheck
reported zero errors and zero hazards on the four new kernels.

For the product itself the hypothesis was that a minority of short
expert segments spend too much work on the 128-row tile. A diagnostic
rank-zero capture recorded the actual sixteen IDs per token at each
of the 41 MoE layers. Use all 41 layers of the first 2,048 rows of a
2,076-token chunk, both 6,144-token chunks and all 41 layers at 8,192
to estimate tile occupancy. The mean fraction of tiles with 1–32
residual rows was 46%, 20% and 15% respectively. For each length,
replay the layers with the lowest, median and highest such fraction.
Use their exact selected IDs, fixed synthetic inputs and coefficients,
and the existing packed layer-29 rank-three slices. The capture and
the replays were separate from service timing.

Simply launching a 32-row grid for short tails saved 4–6% at 2,048,
but lost up to 8.6% at 8,192. A partial tile from a long expert pulls
its weights back into cache after the rest of that expert's rows
have finished. Instead place each entire expert with at most 64 rows
on a separate 32-row grid with eight warps per block. Keep every row
of larger experts in the 128-row grid. The row scan accumulates both
tile indices. Starting at 1,280 tokens, the existing 16-row scratch
reservation can also hold two lists plus the two counts. This changes
the packed four-rank dispatch from 1,280 through 8,192 tokens.
The earlier fixed 128-row result remains the control.

| Tokens | Selection source | Earlier total, ms | Both changes, ms | Saved |
|---:|---|---:|---:|---:|
| 2,048 | Layer 3 | 10.79 | 9.66 | 10.5% |
| 2,048 | Layer 39 | 10.48 | 9.26 | 11.6% |
| 2,048 | Layer 16 | 10.09 | 8.96 | 11.2% |
| 6,144 | Layer 1 | 18.12 | 17.40 | 4.0% |
| 6,144 | Layer 2 | 18.45 | 17.35 | 6.0% |
| 6,144 | Layer 16 | 18.65 | 17.49 | 6.2% |
| 8,192 | Layer 1 | 22.23 | 21.15 | 4.8% |
| 8,192 | Layer 21 | 21.91 | 21.18 | 3.3% |
| 8,192 | Layer 16 | 22.71 | 21.43 | 5.7% |

These are isolated GB10 CUDA event medians including grouping, both
products and the ordered sum. Alternate the two paths seven times
in one release executable. Use two warmups before each sample and
time five repetitions at 2,048 tokens or two at the larger sizes.
The gate activation bytes, FP32 partial bytes and ordered BF16 outputs
agreed in all nine pairs. The release fixture with forced tiles and
automatic dispatch also passed with real slices on both sides of the
1,280 transition. At 8,192 tokens the two dense products perform
about 464 GFLOP of useful matmul work per layer and rank. The 21.18 ms
sample delivers about 21.9 TFLOP/s including all the surrounding work.
An ideal single read of all 1.37 GB of weights plus just the 1.61 GB
for writing and reading FP32 partials would take 12.7 ms at 234 GB/s.
That estimate assumes all experts active and excludes activations,
extra tiles, unpacking and reductions. It describes the scale of the
traffic. It does not establish that the remaining 8.5 ms is recoverable.

The 64-row cutoff saved 8.1–9.7% over the 128-row-only grid at 2,048
when both variants used the mask builder. It was less effective on
the longer synthetic concentrated and repeated selections, losing
up to 2.1% by itself at 8,192. Widening the 128-row product to 256
columns to halve activation reads saved at most 1.1% on the real long
routes and regressed up to 0.9%. Adding a third stage to that product
lost 3–9%. Reducing tile height to 96 rows lost up to 7.4% even with
two stages. Forcing adjacent pairs of FP32 stores ranged from a 1.9%
gain to a 5.0% loss. Discard these changes.

### 2026-12-24 · Prefill residual traffic

A 27K-token profile spent approximately 1.25 s of 12.6 s in expansion,
the eight hyper-connection dot products and collapse. An 8,192-token
chunk holds 201 MB of BF16 residuals. Test updating each residual,
retaining it in the producing thread, and computing all eight mixer
values followed by the normalized next input in the same 256-thread
block. This would remove two whole residual reads per update.
Compare keeping 48 residual values per thread in registers against
packing pairs into 24 registers or using shared memory. Preserve
the order of all FP32 sums, FMA chains and BF16 round trips, including
the case where the prior and next post-gate arrays coincide. Compare
all intermediate bytes and time both the attention and MLP update
forms. Reject any mismatch or a crossover without a reproducible
gain. Keep the Engram injection and final readout boundaries separate.

#### Retaining the four updated streams

Keep one 256-thread block per row. Each thread holds 48 updated values,
observing the BF16 conversion after expansion. Each thread then feeds
eight FP32 dot products and one sum of squares. Each warp reduces its
own coefficient across eight partials. The first reduction barrier
also ensures the old post-gates have all been read before they are
overwritten. Preserve the old order of the four-input FMA chain,
BF16 conversions and RMS reduction. The resulting kernel uses 80
registers per thread and 336 bytes of shared storage, with no spills.

Apply this for width 3,072 and at least 64 rows when an eight-gate
read follows the expansion directly. This includes all attention
outputs and MLP outputs followed by a plain attention input. Engram
injection must run before its attention input, and the final readout
has four gates. Keep those boundaries separate. With 42 attention
outputs and 37 eligible MLP outputs, this removes 158 whole residual
reads in one forward pass. At 8,192 rows those reads total 31.8 GB
per rank, before cache effects.

Measure the three original kernels and the selected fused kernel
using synthetic nonzero weights and distinct streams. Vary the mixer
and both norm weights over 128 sets. Set the optional shared input
only for the MLP case. Compare residuals, both gate arrays and the
normalized output bit for bit after three dependent updates, then
alternate seven CUDA event samples with two warmups per sample.
Each sample contains 90 iterations below 128 rows, 32 through 512,
eight through 2,048 and three above that. These are release medians
on a single GB10 without a profiler.

| Rows | Attention update, µs | MLP update, µs |
|---:|---:|---:|
| 64 | 32.6 → 25.5 | 32.9 → 25.6 |
| 65 | 33.0 → 25.6 | 33.1 → 25.5 |
| 95 | 43.5 → 26.3 | 43.5 → 26.2 |
| 96 | 43.1 → 26.5 | 43.0 → 26.5 |
| 128 | 44.0 → 27.1 | 43.8 → 27.0 |
| 256 | 55.7 → 48.9 | 55.5 → 50.0 |
| 512 | 141.1 → 118.1 | 148.8 → 131.2 |
| 1,024 | 454.8 → 355.2 | 499.3 → 394.5 |
| 2,048 | 1,138.4 → 696.5 | 1,204.5 → 761.9 |
| 6,144 | 3,328.3 → 2,035.3 | 3,542.5 → 2,231.0 |
| 8,192 | 4,437.9 → 2,705.7 | 4,802.7 → 2,993.7 |

The regular fixture checks decline at 63, then bitwise comparisons
at 64, 65 and 1,025 with and without the second input. The forced
63-row probe saved 19–20%. The conservative 64-row transition
keeps the small decode graph unchanged. The register version was
flat at four and eight and slower at one in the eager probe. Shared
memory improved small eager calls but was 41% slower than the first
register prototype at 8,192 attention rows. Explicitly packing pairs
into registers gave the same register count and no consistent gain.
Sharing coefficient loads across two rows pushed the register count
to 170 and lost 45% at 128 rows against the original kernels.

At 8,192 rows a single read and write of the residual, a read of
the sublayer output and a write of the next input request about
503 MB, or 553 MB with the optional shared input. At 234 GB/s these
payloads take approximately 2.15 and 2.37 ms. The remaining 0.55
and 0.62 ms include the reused 393 KB coefficient array, all norm
weights, eight projections and four-stream arithmetic. These payload
bounds assume a streaming read rate even for writes.

### 2026-12-24 · Remaining short expert traffic

These controls describe the intermediate down projection. The
subsequent [paired weight loads](hy41_projection.md#pair-the-routed-down-projection-loads)
supersede its load and exchange schedule on the short tiles. The
resident weight layout and ordered accumulation stay unchanged.

The down projection has just 384 input columns. At low occupancy its
warp transposes execute often enough to matter. Test two ways to
deliver the same fragments directly to the existing K-ordered MMA
instructions. The first exchanges pairs of BF16 values between four
neighboring lanes in two shuffle stages. The second stages four
consecutive 32-column groups in independent shared arrays between one
pair of warp barriers. Include controls for gate alone, down alone,
both projections, and changing the number of warps. Check gate BF16,
down FP32 and ordered output bytes against the original at each size.

Use shuffles for the four-row down tile, which serves two through four
tokens. Stage four groups per warp exchange in the eight-row down tile,
serving five through 31 tokens. Preserve the original exchange for a
single row, larger tiles and gate/up. These choices change neither
residency nor row packing. Compare the projection-specific controls
in one release executable on the real layer-29 slices. Rotate the order
each pass and use a median of five CUDA event samples at one, two and
four tokens or three samples at eight. Each sample follows two warmups
and times 60 calls through two tokens or 25 thereafter.

| Tokens | Route pattern | Original, µs | Down alone, µs | Saved |
|---:|---|---:|---:|---:|
| 2 | Spread | 424.4 | 404.3 | 4.7% |
| 4 | Spread | 816.8 | 774.2 | 5.2% |
| 4 | Repeated | 606.7 | 577.3 | 4.8% |
| 8 | Spread | 1,550.1 | 1,502.9 | 3.0% |
| 8 | Repeated | 786.6 | 764.1 | 2.9% |

Gate-only changes stayed within 0.1% here. Applying shuffles to both
projections cost 1.1% at eight tokens, and staging four groups in both
cost 5.3% at one token. The best single-token control differed by
0.2%, below the observed run variation. A separate pre-permutation
control arranged each eight-value step as the two consecutive MMA
fragments needed by one lane. This saved 3.9% at one token and 5–6.5%
at two through four. It lost 2.4–3.6% on all three captured 8,192-row
patterns. A resident-image transform would also read and rewrite
about 56 GB per rank, at least 0.48 s at the read reference rate
for 112 GB of traffic, or require a separate image layout. Reject
the permutation.

#### Selected kernel versus the measured read rate

Each distinct expert contributes about 2.674 MB of packed rows and
metadata. For each route set, divide the unique expert bytes by
[234 GB/s](model_optimization.md#eliminate-copies-and-reuse-values-while-they-are-live)
to estimate the minimum time to fetch them once. The gap is the
measured full pass less that estimate. The final column expresses
unique bytes per second as a share of the read reference. These
figures use the merged real-slice fixture's CUDA event mean over
18 calls through 31 tokens and six above that, after two warmups.
The earlier paired medians isolate the code change.

| Tokens | Distinct experts | MB | Measured, µs | Read estimate, µs | Gap, µs | Read rate share |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 42.78 | 229.1 | 182.8 | 46.3 | 79.8% |
| 2 | 32 | 85.55 | 407.5 | 365.6 | 41.9 | 89.7% |
| 3 | 48 | 128.33 | 614.3 | 548.4 | 65.9 | 89.3% |
| 4 | 64 | 171.11 | 800.0 | 731.2 | 68.8 | 91.4% |
| 5 | 80 | 213.89 | 943.3 | 914.0 | 29.3 | 96.9% |
| 8 | 128 | 342.22 | 1,516.0 | 1,462.5 | 53.5 | 96.5% |
| 16 | 254 | 679.09 | 2,942.0 | 2,902.1 | 39.9 | 98.6% |
| 32 | 392 | 1,048.04 | 4,519.9 | 4,478.8 | 41.1 | 99.1% |
| 128 | 512 | 1,368.87 | 5,957.6 | 5,849.9 | 107.7 | 98.2% |
| 3 repeated | 31 | 82.88 | 427.6 | 354.2 | 73.4 | 82.8% |
| 4 repeated | 47 | 125.66 | 576.8 | 537.0 | 39.8 | 93.1% |
| 8 repeated | 63 | 168.44 | 757.6 | 719.8 | 37.8 | 95.0% |
| 16 repeated | 109 | 291.42 | 1,373.5 | 1,245.4 | 128.1 | 90.7% |

Count experts once even when their assignments cross a tile boundary.
At 16 repeated tokens, 109 distinct experts occupy 125 tiles. Counting
each tile as a fresh read would imply 243 GB/s and obscure cache reuse.
The one-token samples varied from 217 to 229 µs, leaving a read gap
of 34–46 µs per layer, at most about 1.4–1.9 ms across 41 layers
under this bandwidth model. Extra traffic, issue and synchronization,
unpacking, the ordered sum and mandatory arithmetic all consume part
of that gap. The four-row spread gap corresponds to about 2.8 ms
per verification pass before accounting for those costs. Only a
serving trace can establish how much time is exposed or how many
tokens commit per pass.

Residual risks include route skew between prompts, variation in
escape rates between layers, and competition for cache and memory
when communication overlaps the products. The release fixture
passed both supported control paths and automatically selected tiles
with real weights. Compute Sanitizer memcheck reported zero errors
for the merged short expert and fused iHC kernels. The weight traffic
estimates remain model-based and the timing samples are local kernel
diagnostics, separate from a deployment measurement.

## 2026-12-24 · Pair gate and up loads and reuse repeated experts

The [paired down product](hy41_projection.md#pair-the-routed-down-projection-loads)
left gate and up using a shared-memory transpose. In
[`short_expert`](../src/models/hy41/kernels.cu), each lane now takes two
neighboring vectors in both the first 1,024 columns and the 512-column
tail. Four lanes exchange pairs of BF16 values in registers across 64
columns. The MMA instructions still consume 16 consecutive columns at a
time in the same order. Eight-warp prefill blocks keep the shared exchange.

At five through fifteen input rows, two warps share the 1,536-column
gate and up input. Four can share the smaller 384-column down input.
For TP4 with 16 choices from 512 experts, switch to 32-row tiles at
16 input rows. An expert chosen more than eight times then fits in
one tile. At 24 rows with repeated routes the previous kernel took
1,667 µs, pairing with eight-row tiles took 1,634 µs and switching
to 32-row tiles took 1,570 µs. The corresponding spread control took
3,798, 3,717 and 3,735 µs. These are four-sample medians.

### Whole routed product

Use one GB10 and the pinned layer-29 rank-three BF16 slices, encoded
losslessly. Replay CUDA graphs with programmatic edges from route grouping
through gate and up, clipped SwiGLU, down and ordered accumulation. The
[fixture](../tests/cuda/hy41_kernels_test.cu) supplies deterministic
activations and synthetic expert IDs. The repeated pattern sends two
rows of each three to the same 16 experts. The control has paired down
loads. Each cell gives control → selected µs, median of seven CUDA event
means, rotating arm order. Each mean follows two warmups and times
`max(4, floor(112 / rows))` replays. This excludes router scoring, the
fabric and the rest of the model.

| Rows | Spread | Repeated |
|---:|---:|---:|
| 1 | 195.6 → 193.1 | |
| 4 | 779.5 → 736.7 | 580.3 → 550.7 |
| 5 | 930.3 → 911.0 | 551.5 → 554.7 |
| 8 | 1,449.4 → 1,412.0 | 756.1 → 744.1 |
| 15 | 2,673.4 → 2,669.9 | 1,151.3 → 1,111.9 |
| 16 | 2,845.8 → 2,852.6 | 1,314.3 → 1,277.2 |
| 24 | 3,814.3 → 3,746.2 | 1,741.7 → 1,640.3 |
| 31 | 4,388.9 → 4,309.2 | 2,366.8 → 2,143.5 |
| 32 | 4,382.8 → 4,333.7 | 2,149.0 → 2,116.5 |

Small changes can reverse. Five repeated rows lost 0.6% here and gained
2.2% in the tile comparison. At 33–767 rows, spread results ranged
from a 1.3% gain to a 1.1% loss in a separate four-sample check. Loading
activations directly, issuing all tail reads up front, interleaving
gate and up columns within a warp, and replacing the one-row grouping
kernel with per-warp ballots each lost on some shapes. None replaced
the common path.

### Read-rate check

In separate spread runs sample CUPTI L2 read misses every millisecond.
Use two passes in opposite orders, dropping the first and last 5 ms
of each timed arm. Average the two rates. Per-rank decimal GB/s went
from 205 to 209 at one row, 220 to 226 at four, 231 to 235 at eight,
233 to 236 at sixteen and 234 to 237 at 32. A separate four-pass
48 GiB streaming control gave 232.9–233.4 GB/s. Miss bytes changed
by under 0.5% at each shape. The small excess over the stream control
illustrates the limit of L2 misses as an off-chip traffic proxy.
At eight or more spread rows this product is near the measured read
rate. One row still leaves about 20 µs per layer relative to that
reference, including grouping, arithmetic and ordered accumulation.

All live BF16 activations, FP32 partials and BF16 outputs matched the
control bitwise, including a separate 27-case check through 767 rows
with padding. Compute Sanitizer memcheck on the selected short kernels
reported zero errors with forced raw rows and escapes. On base
`064b9fbd65436732`, SHA-256 prefixes were `d5160e25a91eeb04` for the
control source, `1ac3ebe715d37f55` and `890664de6634f730` for comparison
kernel and driver, `d0f1f6395bb68ab6` for their binary, `b7524b4cd67dff29`
for the integrated kernel source and `faba2ba42fd8f521` for its check
binary.
