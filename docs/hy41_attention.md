# Hy4.1-flash attention on GB10

## 2026-12-24 · Baseline and test plan

The [port plan](hy41_flash_plan.md) pins the checkpoint and reference.
Each rank owns eight sparse or sixteen sliding heads at TP4. Headers show
the native BF16 interleaved K/V expansion weights, FP32 sink per head,
BF16 token key projection and RMSNorm, and an FP32 group compressor
(value, gate, slot bias and final norm). The indexer's 16 queries, head
weights and 128-wide keys are replicated.

Use the existing MLA absorption and value projection contracts. A cached
row has 512 normalized BF16 channels and a 64-channel interleaved rotary
key. The 12 sparse layers add one 128-channel BF16 index slot per row.
Stash raw normalized token keys in the first three slots of each group
of four. Once the fourth arrives, put the rotated pooled key in its
slot. A fork in the middle of a group can therefore append new rows and
recompute the key without recovering overwritten input. A 64-token
physical page boundary never splits a group. The attention pool costs 51,456
bytes per token across all 42 layers. Image support adds one shared
16-byte position record per token. Enabling all five DFly taps adds
10,220 bytes for groups and 6,144 bytes for the target hidden vector. A sliding layer reads at most
512 rows and allocates all pages for shared prefix snapshots.

Score in FP32 using ReLU and the signed head projections. Use DGPP's
deterministic composite-key selector as a control for prior
group IDs. Reserve one entire
group of the 2,048-token budget for the query's own group even on its
fourth token. Before position 2,048 skip score work while still
compressing every complete group. Expand each selected group into its four
tokens and accept only causal positions. Use a single paged MLA path
for both kinds of selection. Include the learned sink exactly once when
normalizing and multiply each expanded value by its own sigmoid gate.
Keep projection, attention and output arithmetic independent of row
count and local request order.

Verify against a separate host calculation with mixed requests,
shuffled physical blocks, padding, clipped windows, untied and tied
groups, short and long prefixes and a fork between group members.
Compare one-shot and split calls byte for byte. Exercise graph replay
with new positions. Compare FP32 intermediates and BF16 outputs under
the project's [numerical checks](numerics.md).

Profile narrow and wide attention separately. The initial hypotheses are
that reading a latent row once for both QK and PV cuts traffic, that
padding projection tiles wastes time at C1 and that indexer scans will
matter most beyond 32K. Control against fixed rows and contexts, preserve
the selected IDs, and reject a change if it fails the numerical checks,
loses mixed-batch invariance or falls within the repeat noise. Keep the
kernel and service evidence separate.

## Controls for the attention kernels

At TP4, the dense projection payload per rank for one indexed layer
is 45.72 MiB in BF16 or 35.16 MiB of packed and native values. The
sliding layer reads 72.38 MiB or 56.03 MiB. These estimates include
the interleaved 3.5 and 7 MiB BF16 expansion matrices, respectively.
They exclude norms, the occasional group compressor, escape metadata
and cache traffic. The two uses of the expansion matrix read disjoint
parts of each head. All remaining projection matrices can use lossless
BF12. Test a packed output matrix with escapes and no native fallback
against the same raw BF16 matrix across both decode and prefill sizes.

Measure graphs of one complete attention block, including projections
through the rank-local output. Use production TP4 shapes, four-value
rotary positions, randomized physical pages, one or eight independent
decode requests and single-request prefills. The sparse score and select
path should turn on after the first 2,048 tokens. Compare short, 8K
and 32K contexts. Warm graphs before recording seven groups of CUDA
event timings, and collect kernel traces separately. Require identical
output and group-ID checksums on the same inputs for dispatch changes.
These isolated timings exclude collectives, feed-forward layers, other
ranks and scheduling.

For narrow requests the shared projection kernels stage a 128-row
output tile. Test matching the 16-row MMA directly to one warp and
retaining exactly the same K order. Credit latency saved against both
the projection time and the complete layer. For wide prefills the
baseline sends up to 512 KiB of partial centers per row through
scratch in each direction. Check the profile for merge and repeated
latent-read cost before trying to reduce that traffic.

### Partial centers and cache capacity

On the first trace for a 1,024-row prefill after 8,192 tokens, writing
and reducing 64-row tiles involved 32 MiB of partial centers per tile.
The merge alone used 20% of indexed and 22% of sliding layer time.
First test an eight-row tile for MLA only, trading extra launches for
a 4 MiB working set and cache hits. Preserve the same splits and the
same addition order. Reject if 128-row or 1,024-row prefills regress
beyond the repeated control range. Decode remains a single tile up to
eight requests.

The eight-row tiles cut the merge trace from 2.16 to 0.50 ms for
1,024 indexed rows after 8K, but an empty-prefix 128-row pass grew
from 671 to 704 µs. Test 16 rows to halve the extra launches while
keeping 8 MiB of partials resident. The packed C1 trace also spends
115 µs on the four input projections and 46 µs on two queries. These
use just 7.66 and 6.00 MiB of weights. Test the shared BF12 multi-GEMV
at each dependency boundary and require a measured complete-layer gain.

Sixteen rows took 8.37 ms after 8K on the indexed 1,024-row pass,
against 8.63 ms at eight and 10.54 ms at 64. CUDA reports a 24 MiB L2
and 48 SMs. Test 24 rows next. The 12 MiB of partials leave half the
cache for keys and queries. With 32 CTAs per row and two resident CTAs
per SM, this is eight full waves. Use BF16 to isolate this change and
compare packed and native hashes at identical positions.

The 24-row indexed prefill took 8.63 ms after 8K. Sliding grew from
6.87 at 16 rows to 7.22 ms at 24. Retain 16 rows. Grouping packed
projections lowered a C1 indexed pass after 8K from 366 to 296 µs,
and sliding from 365 to 325 µs. Both are candidates for a paired run.

The original value projection took 33 µs indexed and 38 µs sliding
at C1. The useful weight reads are 2 and 4 MiB, about 9 and 18 µs
at the [guide's measured streaming rate](model_optimization.md).
For up to sixteen queries, try one warp per eight output channels.
Skip empty rows, keep the FP32 center as three BF16 terms and reuse
the exact low, middle, high accumulation of the prefill kernel.
Test the query product on the same geometry, using a warp transpose.

A warp per eight channels lowered C1 indexed value projection from
33 to 21 µs. Check whether splitting FP32 into BF16 terms once in
the merge saves more time than it costs to reload three terms per
output warp. Fold the gate into the final store and compare against
both narrow and shared kernels. Require unchanged checksums and check
C8 and C16 as well as C1 for increased L2 traffic.

Splitting once reduced the narrow value trace from 21 to 19 µs. The
grouped packed indexed C1 pass took 267 µs in this experiment.

### Wider products with the same reduction order

At 1,024 rows
the largest remaining prefill cost is the dense projections. Replaying
the 128-row streaming kernel eight times took roughly 3.6 ms. Test a
double-buffered 128 by 64 tile that shares activation reads across 64
columns and uses contiguous k16 MMA in the same order. Require unchanged
BF16 output and group IDs across dispatch boundaries and a gain outside
repeat noise at both 128 and 1,024 rows before adopting the route.

The natural 32-deep tile ran faster at 1,024 rows and changed output
hashes. Reject it. DGPP's MMA GEMV remaps each group of 64 physical
channels onto the four MMA steps, giving each lane a consecutive
16-element run. Mirror that mapping in a 64-deep tile, keep the launch
for larger groups only and retest exactly.

The corrected 64-channel permutation matched the complete output and
ID checksums. At a 1,024-row prefill after 8K the indexed layer fell
from 8.37 to 5.94 ms, and sliding from 6.87 to 4.51 ms. The 16-wide
index head score weights still took 467 µs in the streaming kernel.
Test masking the final 64-column tile and checking the row count at
128, 256 and 512. Compare unsplit GEMV at K=1,536, 3,072 and 3,456 for
both output types. Keep the same kernel after lossless weight expansion.

The common projection launch matched 72 shape and output-stride probes,
including FP32 and BF16 results, odd row counts, 734 output channels
and K of 1,536, 3,072 and 3,456. At K 3,072 and 16 output columns
the tile took 37.1 µs at 64 rows against the stream's 33.2 µs. The
stream rises to 72.8 µs at 65 and the tile takes 38.2 µs. At 4,096
columns the same change took 102.4 to 66.1 µs at 65 and 1,038.5 to
543.7 µs at 1,024. Start tiling at 65 rows. Keep the streaming path
on incompatible strides, offsets and partial 64-channel runs.

## DFly2.1 attention contract

The draft's five attention blocks each reuse one target sparse layer.
The [SGLang DFly request state](https://github.com/sgl-project/sglang/blob/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/speculative/dfly_utils.py)
retains the last accepted target selection, and the
[draft layers](https://github.com/sgl-project/sglang/blob/fcde9ef1921cc97766d78ec0750712a6bb995dc8/python/sglang/srt/models/hunyuan_v4_flash_dfly.py)
address that layer's latents. Page each target query's selected logical
groups next to the existing page planes. Rolling back inside a verified
block can then select an earlier history row with no reconstruction.

Use the anchor minus one to recover both the committed causal tail and
the position of its next text token. Every query also reads its causal
part of up to seven local draft keys. Keep draft KVs in private
workspace and accept only read-only pointers for target pages. Headers
store the draft sink in BF16. Keep its exponential in FP32, as for the
target sink. Check mixed request slots, non-contiguous pages, image
offsets, negative anchors, mid-block rollback, complete long selections
and all seven depths against explicit history plus visible draft rows.

## Additional attention experiments

With the dense prefill kernel enabled the 1,024-row, 8K-prefix layer
trace spends 54% indexed and 40% sliding in MLA. The sliding layer
currently reads each set of latents twice for 16 local heads. Try a
16-head CTA for eight or more rows. Reuse each global read, QK key
fragment and transposed value fragment across both groups of eight.
Keep C1 on two independent groups so each SM can see useful work.
Require matching output checksums, no spills and a gain larger than
run noise for both an empty prefix and 8K at 1,024 rows. Check C8 and
C16 explicitly for throughput regressions.

The shared 16-head path reduced a sliding MLA trace from 2.01 to
1.68 ms at 8K but its 1,024-row empty-prefix time was flat to 1%
slower in two pairs. Reject the change. The 576-channel latent row is
nine 128-byte transactions. Test mapping each eight-lane group to one
row so it resolves a single physical address per tile, instead of
dividing and looking up a different row for each asynchronous copy.
This applies to both indexed and sliding layers, including drafts.
Keep the change only if it helps the complete prefill and does not
regress narrow requests beyond repeat noise.

The eight-lane row mapping cut the target register count from 144 to
110. Its 8K-prefix times were flat or slightly slower. Revert it.

### Exact selection at long prefixes

At 32K the indexed decode trace spent 33 µs selecting prior groups
and 24 µs scoring. The current selector sorts 511 retained IDs even
when scores fit a small scratch allocation. Try an exact score-only
radix boundary followed by an ordered ballot gather. The stable
low-ID tie rule must match the existing composite-key path, including
ties larger than the budget. Test short contexts and 32K, 64K and
128K, where the score cache can overflow. Keep only if complete
prefill and decode timings improve beyond repeat noise.

The first ordered gather saved 3–4% through 32K and regressed by 12%
at 131K. Above 8,192 groups the selector repeatedly read the entire
global array. Test compacting the remaining boundary bin into shared
memory once it fits. Save gather ballots so only one final read of
the full score array is needed. Retest every long case, including ties.

Compaction alone left a 9% penalty at 131K for a single decoder.
Test 512 threads to increase concurrent loads on the lone long row
and halve the ballot gather iterations. If that still regresses at
long prefixes, retain the common selector there.

The 512-thread version improved indexed C1 layer time by 9.0% at
8,195 tokens, 9.5% at 32,771, 6.8% at 65,539 and 5.8% at 131,075
against the common selector in paired runs. The 1,024-row gain
after 8K was 1.9%, close to prefill repeat variation. Keep it for
decode and the simpler shared dispatch. Each score now uses 32 bits.
A 64-query score tile at the one-million-token position limit takes
64 MiB instead of 128 MiB. That is a scratch bound, independent of
how much context fits on a given deployment.

## Isolated attention measurements

The control and final synthetic graphs used the same losslessly packed
weights, one GB10 and the local tensor shapes of a four-rank deployment.
Layer 0 supplied indexed dimensions and layer 2 supplied sliding
dimensions. The 42-layer stack, DFly and the distributed reductions are
outside these timings. A graph wrote its new KVs, computed the attention
and returned the local output projection. Prefill reused the same
positions on each replay. Decode at the selected positions completes
a group, so each indexed replay includes the compressor. The two
binaries ran in control, final, final, control order. Each value is the
mean of two medians, each taken over seven groups of unprofiled
replays after five warmups. Group sizes were 40, 25 and 15 replays
for one, eight and sixteen decode requests, eight or seven for short
prefill and five for long prefill. The largest difference between the
two medians was 6.3% of the lower time. Every output and selected-ID
checksum agreed. These are development measurements of individual
layers. Serving throughput and cold-request timings require a separate
[campaign](benchmarks.md).

| Decode requests | Prior tokens per request | Indexed control → final (µs) | Sliding control → final (µs) |
|---:|---:|---:|---:|
| 1 | 8,195 | 366.8 → 262.3 | 384.4 → 324.1 |
| 8 | 8,195 | 498.9 → 394.2 | 429.5 → 380.1 |
| 16 | 4,095 | 629.6 → 516.4 | 489.2 → 451.4 |

| Prefill rows | Prior tokens | Indexed control → final (ms) | Sliding control → final (ms) |
|---:|---:|---:|---:|
| 128 | 0 | 0.853 → 0.672 | 1.101 → 0.929 |
| 128 | 8,192 | 1.549 → 1.141 | 1.484 → 1.136 |
| 1,024 | 0 | 6.647 → 2.956 | 8.035 → 4.435 |
| 1,024 | 8,192 | 10.982 → 5.462 | 8.740 → 5.018 |

### Remaining costs

Separate Nsight Systems traces of C1 at 8,195 tokens attributed 72%
of indexed kernel time and 80% of sliding time to projection GEMVs,
excluding the absorbed products. Input through output projection bytes
alone imply about 142 and 220 µs at the [guide's 234 GB/s streaming
rate](model_optimization.md), compared with 198 and 268 µs measured.
This comparison omits metadata and scale work. At eight requests the
indexed MLA and score scans reached 105 and 44 µs, 25% and 10% of the
layer. Those scans read up to 18 MiB of latents and 4 MiB of pooled
keys with no cross-request reuse in this probe.

After 8K the 1,024-row prefill spent 54% of indexed and 40% of sliding
kernel time in MLA. The merge accounted for another 8% and 11%.
Packed weight expansion used 5% and 9%. The shared dense kernel handled
roughly 60 and 56 TFLOP/s of useful BF16 products on these two shapes,
counting two operations per multiply-add. The projection and MLA
changes preserve arithmetic across row counts. Further changes to
the split or probability arithmetic require independent numerical
checks. The isolated tests do not establish any improvements for the
experts, interconnect, sampling or draft acceptance.

### Validation

The [CUDA test](../tests/cuda/hy41_attention_test.cu) expands keys and
values explicitly on the host. Across five target fixtures the relative
L2 error was 0.00210–0.00224. For the draft it was 0.00221–0.00227.
The checks covered the 512-row and 2,048-row limits, the complete
2,048 plus seven draft history, causal invariance across depths, graph
rollback and exact preservation of target pages. The target replay
checks every graph node, all prior IDs, live and padded outputs and
the entire cache including partially compressed groups. A standalone
selector stress test matched a host partial sort for 770 combinations
of score pattern, visible count and quota through 262,143 groups.
The checked-in test includes ties at 8,192, 8,193 and 16,400 groups.
Compute Sanitizer reported zero errors for memcheck, initcheck and
synccheck on the full test, and zero hazards on a 32-launch racecheck
sample of the MLA, selector, pooling and tiled projection kernels.

## 2026-12-24 · Narrow batches with checkpoint weights

Use the actual TP4 rank-zero weights of layers 0 and 2 from the pinned
checkpoint. Feed fixed synthetic activations and randomized page contents
to isolate projection and attention traffic. Compare graph replays in
ABBA order for one and eight independent requests and four consecutive
queries for one request, both near position 128 and after 8K. Check a
32-row verification and short prefill for regressions. Time unprofiled
replays with CUDA events, profile kernels separately and require matching
output and group-ID checksums. These timings exclude TP communication.

The 2.21 GB projection payload across all layers costs at least 9.4 ms
at 234 GB/s. Previous isolated timings suggest roughly 13 ms including
attention at C1. The sliding query's 6 MiB falls below the shared packed
dispatch threshold. Test the grouped kernel here and try eliminating
activation staging for up to eight rows at whole 1,024-channel K steps.
An indexed query below position 2,048 can skip its 3 MiB of score-query
weights in a graph if no other row needs selection. The narrow value
projection reads three center planes per warp. Check the effect of
specializing live rows and combining contiguous latent loads. Retain
changes only if they improve complete layer timings beyond the variation
in paired controls and preserve long-prefix and mixed-batch behavior.

### Packed projection results

The shared kernel already reads each packed row once. A direct activation
load from global memory for every warp regressed sliding C1 by 9–11%.
Staging live activation rows in alternating 256-channel buffers was
better. Decode two BF16 values per integer exponent addition and keep
the escape and raw-row paths. For at most eight rows with complete
1,024-channel K steps, one warp computes eight outputs and leaves the
unused half of the MMA input zero. Four warps per CTA balanced the
latency of the short indexed products against the register cost on long
products. Fully unrolling the four steps regressed indexed layers by
1–8%. The sliding Q dispatch on its own saved less than 1% at C1.

Include the indexed gate in the first projection launch, saving one
additional launch and 3–5% on an indexed layer. Guard the index query
with a warp vote over device positions. Every replay computes the full
query if even one row is at position 2,048 or later. Cache the low-rank
norm inputs and weights through the existing 128-thread reduction.
Indexed C1 norm time fell from 5.95 to 2.69 µs. The analogous sliding
step took 3.48 µs after the change. Narrowing the value product or
transposing its operands to put more columns in one warp did not show
a consistent complete-layer improvement.

Complete rank-local block times in µs, before and after the change,
are medians of two runs in each direction. Each run takes the median of
seven groups of 32 replays.

| Query rows | Prefix | Indexed control | Indexed new | Sliding control | Sliding new |
|---|---:|---:|---:|---:|---:|
| One | 124 | 225.25 | 183.27 | 316.21 | 307.46 |
| Four, one request | 124 | 238.86 | 193.44 | 326.02 | 315.42 |
| Eight requests | 124 | 243.01 | 198.28 | 338.04 | 327.04 |
| One | 8,195 | 258.04 | 232.25 | 320.23 | 310.04 |
| Four, one request | 8,192 | 291.04 | 264.48 | 336.96 | 324.77 |
| Eight requests | 8,195 | 398.94 | 368.20 | 382.57 | 369.58 |
| One | 32,771 | 283.58 | 261.02 | 334.02 | 326.03 |

All 32 cases matched the previous output and selected-ID checksums.
These included positions 2,047 and 2,048, a verification straddling that
boundary, nine and 32 rows and a 128-row prefill. The last three shapes
were within 1.1% of control. The independent CUDA fixture passed.
A filtered initcheck omitted writes from kernels outside its filter.
Repeating with all writers enabled found no uninitialized reads on a
mixed 2,045–2,048 verification or on a short decode. Sampled memcheck,
synccheck and racecheck found no errors in the new projection kernel.

With a short prefix, packed products alone read about 28.66 MiB in
149 µs indexed and 49.03 MiB in 257 µs sliding. These correspond to
202 and 200 GB/s, about 86% of the guide's stream rate. The read-only
limit would save roughly 21 and 37 µs per layer. This bound ignores
the cost of metadata, activation loads, arithmetic and stores.

## 2026-12-24 · Wide prefill under cache pressure

The integrated 8K trace attributed about 0.9 s of 4.66 s to MLA and
the reduction of partial centers across 22,852 MLA launches. Removing
launches alone saves only 23 ms at 1 µs per launch. The isolated
512-row, 4K-prefix trace measured 45.5 µs MLA and 6.8 µs merge per
16 indexed rows, and 32.4 and 8.95 µs for sliding. Each 16-row tile
writes and reads 8 MiB of partial vectors. Moving to 64 rows without
changing that dataflow demands a 32 MiB working set on a 24 MiB L2.

Test a 64-row grid with the last split of each group of heads reducing
its own row, before the full tile has evicted its partials. Compare a
separate QK and PV path for sliding prefill. Sharing the latent reads
across 16 heads in each pass and storing only probabilities and scales
should avoid most of the 1 MiB of partial traffic per row. A 10% gain
in the combined kernels would save about 90 ms at 8K if fully exposed.
Keep the same query positions, masks, 16-key updates, fixed split order,
BF16 rounding, FP32 gains, sink and final scale. Compare complete layers,
empty through 16K contexts, mixed requests and the independent CUDA
fixture. Require exact checksums and gains beyond control noise.

The same 512-row sliding trace spent 445 µs on packed weight expansion
and 642 µs in dense tiles. Each of the gate and output matrices expands
to 24 MiB, leaving no L2 room for activations or the packed source.
Try two 12 MiB output-channel blocks per matrix, and an 8 MiB cap if
eviction persists. The control retains the full expansion workspace.
A gain requires more reuse of the expanded weights than the added
launch and underfilled tile costs. Keep the arithmetic and row strides
identical. Reject on empty-prefix or mixed-token regressions.

For the sliding control, each split spans at most 32 consecutive
positions. Test issuing both 16-key tile loads up front, using one
physical address per group of eight lanes. Sharing them across the two
groups of eight heads should halve latent reads and allow the first MMA
to overlap the second copy. Test unrolling the existing merge separately
to see whether its L2 reads are limited by dependent loads. Compare these
against the in-grid and two-pass alternatives at equal positions.

As a control without new synchronization, map consecutive sliding
CTAs to the two groups of heads for one query. This shortens the time
between reads of the same latent page. For a 32-row tile, reverse the
merge's row order so that the last partials written are the first read.
The 16 MiB of centers leave about 8 MiB for the other working data.
Compare against interleaving the heads alone to separate the two effects.

After a gain at 64 sliding rows, check whether 17–63 rows also contain
enough independent work. The new PV phase schedules four CTAs per row
and traverses every visible tile in order. At 17 rows this provides
only 68 CTAs for 48 SMs. Require a gain on cold and full windows and
check 32-row verification. Rows below 17 retain their separate BF16
center planes.

### Wide sliding attention results

The last split's in-grid reduction lengthened the 1,024-row,
8K-context sliding control from 5.00 to 5.76 ms. Sharing both halves
of a 32-key split in advance was also flat to slower. Reversing the
merge and widening to 32 rows cost 14% sliding and 15% indexed at 8K.
Unrolling the original merge and interleaving head groups showed no
consistent gain. Separating QK from PV increased the indexed block
time by 20% at 8K. The indexed layer has only eight heads and would
read the same scattered history again for PV. Keep the original
indexed implementation.

For sliding layers, separate QK and PV and process both eight-head groups
together from 17 rows. The [window kernels](../src/models/hy41/attention.cu)
stage the complete row's BF16 probabilities in MMA operand order. Preserve
the FP32 renormalization gains, fixed splits and the exact order of the
final reduction. QK reads the 576-channel cache row once for all 16 heads.
PV reads the 512 latent channels once more across four CTAs, reusing each
fragment for all heads. The previous path read 576 channels twice and
wrote 512 KiB of FP32 partials per query. A record now takes 20 KiB per
query, or 2.5 MiB for 128 queries, reusing the existing 8 MiB scratch.
The extra eligibility checks require 16 local heads, latent width 512
and a sliding window of at most 512 tokens. Decode with up to 16 rows
and draft queries retain their original layouts.

Capping sliding projection expansion at 12 MiB cut the 1,024-row
8K-context candidate from 4.08 to 3.75 ms in a separate paired test.
The 8 MiB cap increased the original time by 28% at that size. It
creates additional launches and partially filled output-column tiles.
Use 12 MiB only on wide sliding projections at the checkpoint geometry.

The final paired replay used the same real layer 2 weights, TP4 geometry,
synthetic activations and randomized pages as the decode experiment.
Mixed inputs contain a prefill, one decode on a different request and
one padded row. All rows below matched the control's output checksum.

| Rows | Prefix | Workload | Control ms | New ms |
|---:|---:|---|---:|---:|
| 128 | 0 | Prefill | 0.926 | 0.859 |
| 512 | 0 | Prefill | 2.187 | 1.813 |
| 512 | 4,096 | Prefill | 2.654 | 2.108 |
| 1,024 | 0 | Prefill | 4.577 | 3.256 |
| 1,024 | 7,168 | Prefill | 4.916 | 3.583 |
| 1,024 | 15,360 | Prefill | 4.886 | 3.610 |
| 512 | 7,680 | Mixed | 2.674 | 2.042 |
| 512 | 15,872 | Mixed | 2.740 | 2.071 |
| 8,192 | 0 | Single prefill | 36.019 | 24.593 |
| 16,384 | 0 | Single prefill | 75.857 | 48.883 |

The 8,192-row layer graph dropped from 1,039 to 147 nodes. The 16,384-row
case dropped from 2,063 to 275. These are single-layer graphs. Serving's
prefill chunks and other work change the exposed saving. Separate paired
probes from 17 through 63 rows gained 1.6–3.9% at an empty prefix and
6.5–12.5% after 8K. Four queries on eight requests at 8K fell from 473
to 419 µs. The fixture now interleaves requests and padding across
16/17/18, 63/64/65 and 127/129-row chunks. It verifies the full cache,
per-row output, selected IDs and the paged IDs for draft rollback.

The largest spread between the two run medians was 8.2% on the
16,384-row control. The revised path's worst spread was 5.1% on
128 rows. At 1,024 rows and a 7,168-token prefix, separate traces
attributed 0.86 ms to QK, 0.62 ms to PV, 1.05 ms to dense tiles and
0.46 ms to expansion. At 512 rows and a 4,096-token prefix the new
QK plus PV path took 0.75 ms, down from 1.32 ms for MLA plus merge.
The two window kernels used 110 and 63 registers per thread with no
spills. Compute Sanitizer found no errors in memcheck, initcheck or
synccheck on mixed 17-row and 129-row workloads. A racecheck sample
of four window launches reported zero hazards.
