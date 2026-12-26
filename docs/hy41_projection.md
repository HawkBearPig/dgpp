# Hy4.1 Flash projection and routing costs

## What limits a complete decode step?

Base optimization decisions on the [speculative deployment](hy41_flash_plan.md#measure-the-speculative-deployment).
The [full trace](#trace-the-deployed-speculative-graph) records
239 exchanges per pass, including the verifier and the next DFly
proposal block. One client used four target rows on about seven
steps in ten. Use the actual number of committed tokens to compare
throughput. The [table of verification widths](#account-for-all-239-exchanges-with-adaptive-drafting)
explains changes in cost per step. The
[attention timeline and controlled replay](hy41_speculative.md)
isolate which reads can move earlier in those steps.
The [output projection study](hy41_speculative.md#track-the-last-output-to-finish)
tracks all 96 blocks through the latent reduction. For captured
one-request TP4 verification the winning implementation expands
1,024 columns in registers and stages the final 512 in shared
memory. The earlier 48 KiB version delayed the last blocks.

The earlier [plain controls](hy41_flash_plan.md#measure-one-client-across-four-ranks)
help isolate the dependence of a single target row on its peers.
Over eight cold code bursts per width, plain decode averaged
24.50 ms per step with one
client and 58.85 ms with eight. Two paired profiles per width measured
4.449 and 11.646 GB of L2 read misses per GPU per step. Reading that
volume at 234 GB/s would take 19.01 and 49.77 ms. The remaining
5.49 and 9.08 ms include arithmetic, cache behavior, synchronization
and distributed dependencies. L2 read misses exclude writes.
These costs overlap. Check every proposed change on the live
speculative workload.

* [Check the address stream](#fixed-weights-and-dependency-costs).
  The actual addresses and selected experts can feed a flat reader
  at the calibration rate. Keeping 42 layer boundaries has little
  effect by itself.
* [Replay the full set of distributed exchanges](#separate-kernel-admission-from-network-latency).
  Reducing gather block size allows communication during a persistent
  read of the matrices. Requested matrix payload reaches 237.9 and
  239.6 GB/s per GPU with saved routes and messages.
* [Retest in live inference](#check-the-live-model-before-changing-transport).
  The gather change had no corresponding benefit. Replacing the
  [entire prefetch schedule](#rescheduling-all-fixed-weight-prefetches)
  also failed to improve decode across both widths. Reading earlier
  can increase the measured rate while slowing down every request.
* [Trace the deployment transport](#locate-waits-on-the-four-ranks).
  The first gather waited for late peers. Changing how the peers
  received their next scheduler tick brought all four ranks through
  it in about 0.17 ms from sampler completion, down from 0.55 ms.
* [Rank the waits by their effect on the full graph](#measure-the-cost-of-waiting-for-each-group-of-exchanges).
  At one client, releasing every consumer saved 2.05 ms in the
  controlled replay. The largest individual effects came from
  the low query and KV gather and the attention output reduction.
  [Loading selected experts](#read-the-selected-experts-while-their-inputs-travel)
  improved the graph at all four tested row counts, even when the
  input gather itself took longer.
* [Isolate the graph edges](#isolate-the-graph-edges-on-the-two-readers).
  During the attention gather and reduction, read the high-query and
  router weights on independent branches. Reusing the existing streams
  for the same reads cost time. Separating the branches and keeping
  ordinary completion edges saved time in replay and serving.

The first [10 and 20 µs traces](#trace-a-complete-decode-step)
locate most of the difference outside the routed expert interval.
At eight clients, exchanges, attention, the low projections and
the input and output work around the experts together account for
7.42 of the estimated 10.26 ms. The time between graphs accounts
for 0.18 ms.

[Releasing all 216 consumer waits](#let-consumers-proceed-before-delivery)
while keeping the actual computation and transfers saved 2.81 ms
at eight clients against a control with identical checking costs.
The experiment supplied previously recorded answers to the consumers.
It isolates a scheduling effect without predicting a serving speedup.

The [new layer boundaries](#replace-the-layer-boundaries) eliminate
277 launches per short decode step. The [updated trace](#trace-the-changed-graph)
measured a difference from streaming of 6.63 and 9.37 ms per step
before [overlapping consumers with transfers](#start-live-consumers-during-a-transfer).
[Changing dependencies and replacing the products together](#test-interacting-causes-on-the-same-positions)
shows how much the effects overlap on the same tokens. The largest
single change was releasing waits at one client and substituting
packed reads for expert computation at eight.

The remaining sections record the experiments in order. Report
engine decode throughput separately from cold prefill. Compare
effective bandwidth only at matched prompt, output and graph
shapes and distinguish counter traffic from matrix payload.

## 2026-12-24 · Four-rank control

The plain target streams five replicated BF12 projections at each of
41 routed layers. The shared gate, shared up and latent down each
produce 1,536 channels from 3,072. Shared down and latent up reverse
those dimensions. Each matrix has 7,077,888 bytes of packed values
before row tables and exceptions. That adds up to 1.451 GB per rank
on every one-row pass.

In a rank-zero Nsight Systems trace of the release build on base
`064b9fbd6543` with local source manifest SHA-256 `158963f4eda619a9`
and binary SHA-256 `30ba38a518b512f8`, the latent down product took
43 µs, the pair of shared inputs about 73 µs, and each output about
39 µs. Together these cost about 8 ms per single-client decode pass.
These are kernel measurements from the short code probe, using six
steady graph replays. The profile is separate from unprofiled serving
measurements. The [native target](hy41_flash_native.md) describes
the original single and grouped product controls.

The baseline estimate of 5.92 GB of weight and row metadata per rank
per pass gives about 144 GB/s at 41 ms. This counts each active
expert's weights once. It omits actual fallback rows, KV reads, cache
hits, staging, traffic between ranks and the rest of the runtime.
Use measured time per step to compare placements. Eliminating
replicated reads can lower the estimated byte rate even when it
speeds up inference.

## Split complete output channels

Assign one quarter of each projection's output channels to each
rank for captured decode. A rank can compute a complete dot product
without changing the reduction tree. Gather the latent input and the
shared activation before the expert products. Keep the existing ordered
reduction across the routed intermediates. The two final products can
use the same ownership and add their results locally with the original
BF16 rounding before a second gather. The maximum saving in packed
matrix payload is 1.088 GB per rank, about 4.65 ms at the
[measured streaming rate](model_optimization.md), before the cost of
82 additional exchanges and rearranging the results.

The [projection test](../tests/cuda/hy41_projections_test.cpp) compares
the four concatenated parts with unsplit BF16 results. It checks every
bit of the latent input, activated shared input and combined output,
including rare exponents, entire raw rows and uneven batches. One rank
sends 384 latent values followed by 384 activated shared values per
row in the first exchange and 768 combined values in the second. The
messages use different storage from the routed sum. Eager runs, larger
inputs and graphs without quarter gathers retain the replicated path.

An isolated one-GPU test rotated eight independent synthetic sets
of the five packed matrices to exceed L2 capacity. Each matrix had
one raw row per quarter and sparse exceptions. Two warmups preceded
40 timed iterations per arm, then 128 iterations in reverse order.
The grouped control shares a launch across all three input products
and one across both output products. Both controls leave the final
addition to the following normalization. The split version includes
the BF16 addition and both unpack kernels. All three omit the network
and normalization. The two values per cell are CUDA event means in µs.

| Rows | Replicated | Replicated, grouped | Quarter per rank |
|---:|---:|---:|---:|
| 1 | 250.10 / 252.76 | 202.43 / 193.70 | 93.51 / 89.57 |
| 8 | 253.17 / 245.10 | 201.31 / 195.91 | 93.12 / 89.74 |
| 32 | 271.42 / 261.59 | 211.24 / 206.21 | 97.94 / 94.65 |

## Measured traffic

The updated release on the same base revision had source manifest
SHA-256 `d6591a3e76745aa6` and binary SHA-256 `2714631e6ca42ede`.
Its plain decode graphs recorded 171 collectives, up from 89. This
build also changed the expert products and attention projections.
Both boots had zero process swap and matching operation streams on
all four ranks. The unprofiled greedy chat, code and math checks at
one, four and eight clients produced identical responses. The
single-client step took 31.2–31.5 ms, down from 41.2–41.5 ms with
the same 8K idle prefill settings. These are development probes of
the combined changes.

In separate rank-zero profiles, CUPTI sampled L2 sectors every
100 µs. Multiply the read and read-miss sector sums by 32 bytes.
A 192 GiB streaming read returned 192.002 GiB of read misses at
about 239 GB/s. Tally the samples between the first and last streamed
updates of the same code request. Both builds had 79 decode steps
at one client and 35 at eight. All counters are per rank, in decimal
GB. L2 misses approximate external reads and exclude writes.

| Clients | L2 reads, GB/step | L2 read misses, GB/step | Read misses, GB/s |
|---:|---:|---:|---:|
| 1 | 12.569 → 5.252 | 5.935 → 4.793 | 141.1 → 148.5 |
| 8 | 43.790 → 15.988 | 12.652 → 11.522 | 144.3 → 171.6 |

The one-client step avoided 1.142 GB of misses, close to the
predicted 1.088 GB saving in the shared and latent maps. It also
dropped 7.317 GB of L2 read requests. The two counters measure
different levels of the cache hierarchy. A read-only lower bound
for 4.793 GB is 20.1 ms. The measured 32.3 ms in this profile also
includes arithmetic, communication and waits between dependent
operations. Only a separate control can isolate each change.

## Exact router

Across the two long chunks of an 8,323-token prompt, the 512-way
router dots and selection cost about 261 and 12 ms of rank-zero
device time in the original profile. At one row, scanning for the
16 winners took about 10 µs per routed layer on top of about 16 µs
for the dots.

In the [router](../src/kernels/moe.cu), one warp now computes two
rows against one expert for batches through 16 rows. Beyond that,
it computes four rows against four experts. A naive traversal of
all token groups per expert took 41 ms at 8,192 rows. The 48 MiB
activation matrix exceeded L2 capacity. Visiting all 512 experts
in bands of eight rows bounds the active input to 48 KiB, allowing
the 3 MiB gate to stay hot too. Both paths keep the original sequence
of BF16 pairs, FP32 fused multiply-adds and shuffle reductions.

One warp per row keeps 16 biased score keys per lane in registers.
Each round finds the maximum key, then the lowest expert ID with
that key. The winning lanes count smaller IDs to store unbiased
scores in expert order for normalization. The exported score arrays
remain intact. The [router tests](../tests/cuda/glm_moe_test.cu)
check the scalar path, an independent CPU oracle, negative ties
across warp lanes and partial tiles on either side of the cutoff.

The isolated comparison on GB10 used the same base revision, router
source SHA-256 `ee1a344d514d14df` and test binary SHA-256
`1238fca973f004d7`. Both arms rotated the 41 trained gates and
correction vectors, using uniform BF16 inputs in [−1, 1] from
MT19937 seed 3423. Two warmups per arm preceded four CUDA event
measurements in alternating order. Each started nine layers later
than the last and covered 123 calls through 64 rows, 41 through
256, 12 through 1,024 and six thereafter. The table shows median
time per call, including selection, in µs. All 29 sizes improved.

| Rows | Original | Banded dots and warp selection |
|---:|---:|---:|
| 1 | 34.56 | 27.59 |
| 8 | 38.08 | 27.45 |
| 16 | 39.84 | 28.08 |
| 17 | 41.70 | 29.54 |
| 32 | 47.45 | 29.89 |
| 64 | 74.44 | 41.41 |
| 128 | 126.20 | 65.67 |
| 1,024 | 818.09 | 429.91 |
| 2,048 | 1,658.01 | 833.02 |
| 6,144 | 4,805.74 | 2,718.21 |
| 8,192 | 6,334.65 | 3,667.36 |

Every score, biased score, ID and normalized weight matched bitwise
at the end of each timed pair. A separate check compared every gate
at 1, 16, 17, 129 and 521 rows, then constructed equal, negative
and single-lane ties. All matched. Network overlap and downstream
expert scheduling affect how much of this saving reaches serving.

## Narrow input products on trained layers

For one through eight rows, the three 3,072-channel inputs can use
[attention's packed kernel](../src/models/hy41/attention.cu).
Each warp computes eight output channels, keeps 1,024 packed weights
per channel in registers and stages only the live activation rows.
The [projection dispatch](../src/models/hy41/projections.cu) uses
the generic grouped kernel at nine through 32 rows and for both
1,536-channel output products. A separate output specialization for
the last 512 weights saved about 1.5 µs on layer 29 but regressed
on layer 1 at four rows. Three warps per block also lost to four at
eight rows on every layer tested.

These single-GB10 CUDA event measurements use all five BF16 matrices
from each indicated layer of the [pinned checkpoint](hy41_flash_plan.md),
repacked losslessly. Each arm rotated eight allocations of the same
weights and used deterministic BF16 activations from
[`pattern`](../tests/cuda/hy41_kernels_test.cu) with seed 292.
Each cell gives grouped → narrow time in µs for rank 1's input quarter,
SwiGLU and unpack. The values average two 128-call runs in opposite
order, each after two warmups. The network, router, prefetch and
output products are outside the timing.

| Layer | One row | Eight rows |
|---:|---:|---:|
| 1 | 46.47 → 41.37 | 46.90 → 41.14 |
| 16 | 46.75 → 41.00 | 47.07 → 40.89 |
| 29 | 46.32 → 40.90 | 47.32 → 40.84 |
| 41 | 47.23 → 42.10 | 48.31 → 41.84 |

All four quarters together matched the unsplit packed results bitwise.
The [integrated dispatch test](../tests/cuda/hy41_projections_test.cpp)
also matched raw BF16 products at 8 and 9 rows, with forced raw rows
and sparse escapes. These local probes use base `064b9fbd6543`. The
trained-layer probe's SHA-256 prefixes are `4e8f3cf41ee06134` for
the driver, `7adb7c30b2b42541` for the variants and `211356e5d1a1b4a3`
for the binary. The integrated test binary was `43c783a1273d362f`.

## Reuse of sliding projection weights during prefill

Each large sliding projection occupies 24 MiB after expansion, the
size of the GB10 L2. Two approaches limit eviction. Split the output
channels into halves, expanding and consuming 12 MiB at a time with
the original output stride. Alternatively, visit eight adjacent
128-row input tiles per 64 output channels before moving to the
next set of columns. The table gives µs for BF12 expansion and the
[dense product](../src/models/hy41/prefill.cu) together.

| Rows | Output × input | Original | Split | Group eight | Both |
|---:|---:|---:|---:|---:|---:|
| 6,144 | 3,072 × 4,096 | 3,245 | 2,209 | 2,231 | 2,318 |
| 6,144 | 4,096 × 3,072 | 3,553 | 2,250 | 2,301 | 2,236 |
| 8,192 | 3,072 × 4,096 | 4,477 | 2,853 | 3,000 | 2,989 |
| 8,192 | 4,096 × 3,072 | 4,665 | 2,932 | 2,944 | 2,983 |

Keep the 12 MiB split alone. Grouping added no consistent gain.
The split can cost time on shorter inputs. At 256 rows with 3,072
outputs, the original took 297 µs and the split took 309 µs. This
single-GPU probe used synthetic BF16 activations and weights (seeds
300 and 900), two warmups and seven calls per arm in forward and
reverse order. All 11 sizes per shape matched the unsplit output
bitwise. These are local means, excluding the rest of attention and
the server. On the same base revision the probe source and binary
had SHA-256 prefixes `869fb5877c402d2a` and `ec331136c446a949`.

## Split the attention inputs and run the gate during the gather

Each of 42 layers reads 1,024 query rows and 576 KV rows of length
3,072 on all four ranks. The twelve indexed layers also read 128
token-key rows. [Assigning complete rows](../src/models/hy41/projections.cu)
to the four owners removes 237.55 MB of packed weights per rank per
step, worth 0.99 ms at 239 GB/s. Each owner contributes 256 query
and 144 KV channels, plus 32 token-key channels on indexed layers.
The 16 index head weights stay replicated. Splitting after the dot
preserves every BF16 rounding point. The extra 42 graph collectives
increase the plain step from 171 to 213 nodes on this transport.

The gate only feeds the value projection. Compute the owner's low-rank
products first, then fork the gate onto the existing side stream while
the other stream gathers, normalizes, projects the high query and runs
attention. Join just before consuming the gate. Starting both products
at once can delay the exchange. This matters most when the network
takes longer.

The first controls used layer 0 (indexed) and layer 2 (sliding) of
the pinned model on a single GB10. Reuse the
[attention probe's](hy41_attention.md) rank-zero weights, seeded
activations and shuffled pages. Replay complete attention graphs
with programmatic dependent launches. For the gather, one CUDA block
copies three precomputed peer results and waits for a minimum duration
using the device timer. This models latency only. Network contention,
rank skew and transport resource usage require the four-node test.

The table gives median time **saved** per layer in µs across 1, 4 and
8 queries after 124 and 8,192 tokens. Four queries share one request.
The other cases use one query per request. Each point averages two
24-replay runs in reverse order after four warmups, with no weight
prefetch. The control groups the gate with all low-rank products.
The gate-only change retains the replicated products and needs no
extra exchange.

| Layer | Simulated gather | Gate alone | Split, fork before low products | Split, fork after low products |
|---|---:|---:|---:|---:|
| Indexed | 15 µs | 0.4 | 24.6 | 30.6 |
| Indexed | 30 µs | 0.6 | 6.7 | 30.6 |
| Sliding | 15 µs | 7.7 | 14.8 | 23.1 |
| Sliding | 30 µs | 11.6 | −1.3 | 22.7 |

Filling the first 48 blocks with extra gate channels saved 25.7 µs
on sliding layers but only 17.8 µs on indexed layers at 30 µs.
Keep the single gate launch after the low products. On
owner 3, retaining the original 4 MiB query prefetch saved
only 6.8 µs on sliding and 4.5 µs on indexed layers versus the
prefetched control. Most prefetched channels belonged to peers.
Redirecting those reads to the gate raised the savings to 22.3 and
25.9 µs respectively. These figures use the same 30 µs simulation
and medians of four alternating 48-replay runs.

## Fetch the output projection during attention

The first 8 MiB of output weights can stream into L2 during query
absorption and MLA. With the split, gate prefetch and
[staged value projection](#stage-the-value-projection-by-channel) enabled, another sweep
tested every row count from one to eight at 124, 8,192 and 32,768
tokens. The trial used owner 3, four alternating groups of 40 replays
after four warmups and averaged the two delay settings' median gains.
At one through four rows, the output prefetch saved 6.7–15.2 µs
indexed and 6.8–16.3 µs sliding. At 32,768 tokens the indexed gain
shrank to 1.8 µs at six rows, then turned into losses of 1.8 and
11.9 µs at seven and eight rows. The sliding gain also reversed at
eight rows after 8,192 tokens. This control led to a four-row limit.
After changing the earlier prefetch window, the [follow-up sweep](hy41_flash_plan.md#prefetch-rates)
extended target lookahead to eight rows and to 17–32 rows on sliding
layers. The draft still limits output prefetch to four rows.

The final local controls below use a 30 µs simulated gather for
the split, rank 0, four warmups and four alternating groups of 48
replays. All timings include a 42 µs interval to model the preceding
exchange and residual updates. The control prefetches the query during
that interval, and the split prefetches the gate. The final column
includes the new value projection and the output prefetch through four
rows. At nine rows all arms of this experiment used the original schedule.
The [wide verification test](hy41_flash_plan.md#wider-attention-groups-and-lookahead)
subsequently extended the split through 32 rows.

| Layer | Rows | Prefix | Control µs | New value projection alone µs | Combined µs |
|---|---:|---:|---:|---:|---:|
| Indexed | 1 | 124 | 226.21 | 219.31 | 186.14 |
| Indexed | 4 | 8,192 | 303.42 | 297.34 | 273.39 |
| Indexed | 5 | 8,192 | 354.27 | 348.51 | 333.47 |
| Indexed | 8 | 8,192 | 411.01 | 404.75 | 386.83 |
| Sliding | 1 | 124 | 337.44 | 328.36 | 300.61 |
| Sliding | 4 | 8,192 | 358.79 | 349.59 | 317.93 |
| Sliding | 5 | 8,192 | 389.13 | 378.81 | 357.13 |
| Sliding | 8 | 8,192 | 404.40 | 397.37 | 371.66 |

The payload, output, selected group IDs and cache agreed bitwise.
The [projection fixture](../tests/cuda/hy41_projections_test.cpp)
compares all four owner slices against raw BF16 at the 8/9 boundary.
Memcheck and initcheck reported zero errors on this fixture. The
four-row graph also passed memcheck on both layers. SHA-256 prefixes
on base `064b9fbd6543` identify the scheduling probe source and
binary (`8d2eea1ea3b88aaa`, `1ce2f7e97b141cbf`), the output sweep
(`d52dfb6afc2f7616`, `b4d4699489f8ffca`) and the combined probe
(`a07e60097502149f`, `d4c20c61b4ad631a`). The combined probe links
[projections.cu](../src/models/hy41/projections.cu) at
`67116e4bfe31443d` and uses
[attention.cu](../src/models/hy41/attention.cu) at `9b2344d358142d9e`.

## Stage the value projection by channel

At one row the sliding value product read 4.19 MB of KV-B weights
in 35.8 µs in the previous graph. Four lanes requested eight BF16
values at a time, then went back for the next half of each sector.
Other warps reloaded the same centers. The new
[value kernel](../src/models/hy41/attention.cu) copies 128 contiguous
channels per row into shared memory. Two warps share the three planes
of the attention center and compute 16 output channels. A second
buffer accepts the following tile while the tensor cores consume
the current one. Each matrix load supplies two consecutive K=16
fragments. Keeping the low, middle and high components in order for
each fragment preserves the original FP32 accumulators. The path
applies at latent width 512 and one through eight rows.

In a sweep of eight grid and staging choices, two warps, two buffers
and 128 channels improved both indexed and sliding attention. A
second pass tested the trained weights of layers 0 and 2, with
synthetic activations and pages. It covered every width from one
to eight, including verification across position 2,048, and prefixes
through 32,771. All 24 comparisons matched the control outputs and
selected groups bit for bit. Each graph used five warmups and seven
groups of 32 replays. Comparing the medians of four interleaved
runs per arm gave savings of 5.5–6.8 µs indexed and 6.5–7.8 µs
sliding. The test binary SHA-256 starts with `15e9f7c2c67afade`
and the kernel source with `e82d44c8293eb817`, on base `064b9fbd6543`.

An independent test of the final kernel compared every output bit
against the previous kernel across 40 combinations of 1–8 rows
and 1, 8, 16, 32 or 64 heads. Compute Sanitizer reported no memory,
initialization, synchronization or race errors on the one-head
cases at one, five and eight rows. The kernel source SHA-256 was
`e55532fdb33e6ccf` at this check and the executable `f147a8e6e55474a3`.

To isolate the bandwidth effect from sharding, keep the original
unsplit projections, real rank-zero sliding weights, a 124-token
prefix and one query. Instrument the whole local attention graph
on a GB10 with a 236.4 GB/s streaming control. Use the same 100 µs
L2 samples as above, trimming 5 ms at either edge of each run.
Two runs in opposite order each used 1,085 replays per arm after
five warmups. The local graph times include launch overhead. The
counter probe source and binary SHA-256 prefixes were
`288fa8b97a34856a` and `086923e2a776d6c1`.

| Sliding attention | µs per replay | Read misses, MB per replay | Read misses, GB/s |
|---|---:|---:|---:|
| Original | 310.47 | 59.13 | 190.47 |
| Staged value projection | 299.37 | 59.04 | 197.22 |
| Staged with 8 MiB output prefetch | 288.80 | 59.27 | 205.24 |

These measurements exclude communication and the rest of the model.
The integrated comparison above includes the separate gate stream
and the gather. Their savings overlap.

## Split the Engram gates and value projection

Each of four Engram layers projects the same 1,536-wide embedding
into four keys and one value of width 3,072. Only a scalar gate per
key reaches the residual update. On TP4 each rank computes one key,
its gate and 760 value channels. It sends the biased BF16 values,
the BF16 gate and seven padding elements together. Recomputing the
last 32 values on each rank keeps the largest message at 49,152
bytes per sender for 32 rows. This cuts the packed projection payload
by 105.95 MB per rank per pass at the cost of four gathers. Eager
execution and inputs larger than 32 rows keep the original products.

A GB10 probe used trained layers 1, 11, 21 and 31 from checkpoint
`0db369642c55`, with synthetic activations and residuals. Each CUDA
graph replay reset the residuals and ran all four sites, omitting the
unchanged embedding lookup and reduction. A kernel copied the other
owners' staged messages and waited for at least 15 or 30 µs. These
local times in µs per site model a delay and exclude real transport
and rank skew. Each pair gives the medians at 15 and 30 µs, with
no added delay for the control. The four arms ran in forward and
reverse order, three warmups and 36 replays per arm for rank zero,
30 for each other rank.

| Rows | Replicated | One key, full value | One key, 736 values | One key, 760 values |
|---:|---:|---:|---:|---:|
| 1 | 192 / 190 | 98 / 112 | 79 / 94 | 78 / 95 |
| 4 | 193 / 192 | 97 / 112 | 79 / 94 | 80 / 95 |
| 8 | 194 / 196 | 98 / 112 | 80 / 96 | 79 / 95 |
| 16 | 199 / 200 | 98 / 113 | 82 / 95 | 82 / 95 |
| 32 | 219 / 218 | 103 / 117 | 105 / 106 | 108 / 105 |

Both value splits use the same message width. The 736-channel
version recomputes 128 tail channels. They traded places within a
few microseconds, so keep the smaller replicated tail. At 32 rows
the full value and smaller message also won at the shorter delay.
The crossover reversed at the longer delay.

All four owners matched the original residual bits at 1–5, 7–9,
16, 17, 24 and 32 rows. The [projection fixture](../tests/cuda/hy41_projections_test.cpp)
checks raw BF16 products, media and padding masks, absent positions
and the 32/33 boundary. Compute Sanitizer found no memory, race or
synchronization errors on the new kernels. Unfiltered initcheck
passed the full fixture. Filtering out the producers omits their
writes from initialization tracking. On base `064b9fbd6543`, SHA-256
prefixes identify the probe source `64b6d12ef6a514a0`, binary
`34a9e0f91c792d9f` and fixture binary `5f45bbdeacdce9c4`.

The four-rank Nsight Systems traces include real communication.
Across 100 sites per width on rank zero, the median from the first
projection launch through the last injection kernel dropped from
187.26 to 77.38 µs at one row and from 193.58 to 85.10 µs at eight.
The new gather took 13.14 and 17.60 µs respectively. The two builds
also differ outside this interval. Their source manifest and server
SHA-256 prefixes were `1ece1660a6a86a76` and `288d9c0843264817`
for the control, `6d7b23de774f1f13` and `433503b45983c8c9` for
the split.

## Use the draft attention exchange to compute the gate

The five [DFly layers](../src/models/hy41/dfly.cu) have the same
1,024 query and 576 KV channels as the target. They reuse the target's
group decisions. Each rank needs just 400 new channels per row in the
gather. The split saves 27.65 MB of replicated packed reads per rank
per draft pass. Five new exchanges carry the results. The gate runs
on the side stream while the main stream gathers the activations and
computes attention. Both streams rejoin before the value projection.

The draft borrows the [target's streams and events](../src/models/hy41/overlap.hpp)
after verification has joined them. Its gate scratch is free from the
end of embedding fusion through the attention fold. Each attention
fold also starts reading the local MLP gate. The following fold starts
reading the next layer's attention gate or the shared LM head, with
a limit of 4 MiB per window. Through eight rows, use the packed
attention kernel for compatible MLP, fusion and correction products,
including the 6,144-channel concatenation. Preserve the original dot
order, the sequential corrections, and the full-vocabulary decision.

Local controls used the TP4 dimensions on one GB10, zero-filled
packed weights and a synthetic paged history. A GPU timer simulated
a fixed delay per collective. This isolates scheduling. It cannot
model peer skew or validate the transferred values. Each arm used
four warmups followed by 21 or 23 CUDA event timings, then repeated
in reverse order. Times below average the two medians. The control
already includes the [fusion and correction split](hy41_flash_text.md#four-way-column-gather).

| Requests | Depth | Prefix | Simulated delay per exchange, µs | Control, ms | All changes, ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 124 | 20 | 3.172 | 2.813 |
| 1 | 3 | 4,096 | 20 | 3.330 | 2.956 |
| 1 | 7 | 4,096 | 20 | 3.971 | 3.614 |
| 4 | 3 | 4,096 | 30 | 3.929 | 3.593 |
| 8 | 3 | 4,096 | 30 | 4.457 | 4.100 |

At one request, depth three and prefix 124, changing just the narrow
products saved 55 µs. Splitting attention alone saved 137 µs and the
fold prefetches alone saved 161 µs. At 24 draft rows, enabling the
split in addition to the products and prefetches saved a further
91 µs. The 20 and 30 µs controls used binaries with SHA-256 prefixes
`0cd92d3da0837662` and `3831488e116866d3`, built from base
`064b9fbd6543` with draft probe sources `3f13482c14e316ab` and
`af84146bf461f13e`. A separate graph built with the shared stream
implementation (`a0a8b69ceb833b88`) passed Compute Sanitizer memcheck,
initcheck and synccheck at one and eight requests, depth three.
The [projection fixture](../tests/cuda/hy41_projections_test.cpp)
also compares the local draft shapes against BF16 directly. It
checks 768 × 6,144 and 2,304 × 3,072 pairs and a 128 × 3,072
correction projection at one, three, seven and eight rows, with
escape values and raw rows. Nine rows must fall back.

## Pair the routed down projection loads

The [earlier short expert schedule](hy41_flash_native.md#2026-12-24--remaining-short-expert-traffic)
uses register shuffles at two through four rows and shared memory
elsewhere. With that schedule, 1,025 one-row calls in a rank-zero
trace averaged 137.08 µs for gate and up and 80.26 µs for down. The
down matrix has half the packed payload. In each of 12 steps, four
neighboring lanes load 32 bytes of sign and mantissa data but only
16 bytes of exponent codes per weight row. Each exponent instruction
touches half a 32-byte sector.

Read two steps together. Each lane loads one 16-byte vector and one
eight-byte vector, so the four requests together cover two whole
sign and mantissa sectors and one exponent sector. A two-stage
shuffle transposes the expanded word pairs across those four lanes.
Interleaving the low and high halves restores the four consecutive
K=16 fragments in the original order. Keep the same storage, escape
indices and raw rows. Use this in the two- and four-warp down blocks,
including 32-row tiles at 32–767 input rows. Eight-warp prefill
blocks and gate/up keep their original schedules.

On the [trained layer 29, rank 3 fixture](hy41_flash_native.md#coalescing-the-short-expert-product)
compare both paths in one GB10 release binary, with deterministic
inputs and the same spread and repeated route patterns. The complete
path includes grouping, gate/up, down and ordered accumulation.
To isolate down, hold the activation fixed and cycle four sets of
expert IDs offset by 97 modulo 512, exceeding L2 capacity. Each CUDA
graph used two warmups per group and six groups in varying order.
The table shows median CUDA event times in µs for spread routes. Each
group replayed the graph 72 divided by the number of rows, rounded
down with a minimum of four. The isolated times divide the four
calls per replay back out.

| Rows | Down control | Down paired | Complete control | Complete paired |
|---:|---:|---:|---:|---:|
| 1 | 81.86 | 68.86 | 220.52 | 209.89 |
| 2 | 147.31 | 128.45 | 435.24 | 415.64 |
| 4 | 284.18 | 251.30 | 833.57 | 801.83 |
| 8 | 613.47 | 512.72 | 1,629.51 | 1,538.47 |
| 16 | 1,204.47 | 1,031.04 | 3,231.44 | 3,054.65 |
| 32 | 1,664.95 | 1,521.45 | 4,775.46 | 4,615.97 |

The complete path saved 3.1–5.3% at 2–32 rows with repeated routes.
A second run at 32, 33, 64, 128, 256, 512 and 767 rows compared four
groups of four replays for both patterns. The paired median improved
by 0.6–4.8%, with the smallest differences inside timing variation.
In the initial five-group comparison, four shared-memory variants
with the same vector loads took 273–280 µs for four-row down against
250 µs for shuffles. Separate two-at-a-time BF12 expansion alone
saved 3% on four-row down and lost 3% on eight. Drop both alternatives.

A separate CUPTI run used the three L2 counters above at 1 ms,
discarding 5 ms at both ends. Average two groups in opposite order
per arm, 800, 200 and 100 replays for one, four and eight rows. The
L2 read miss rates are proxies for off-chip traffic. L2 reads changed
by less than 0.5%. The benefit came from getting through the same
bytes faster.

| Rows | Down control miss MB | Down paired miss MB | Control GB/s | Paired GB/s |
|---:|---:|---:|---:|---:|
| 1 | 13.89 | 13.85 | 182 | 213 |
| 4 | 57.52 | 57.46 | 202 | 224 |
| 8 | 113.56 | 113.30 | 186 | 219 |

All live BF16 gate activations, FP32 down partials and BF16 ordered
outputs matched. The [kernel fixture](../tests/cuda/hy41_kernels_test.cu)
includes raw rows, escapes and padding. Memcheck reported zero
errors on the selected short kernels. A second check of the final
source against the 16-row product covered 26 trained cases through
32 rows. SHA-256 prefixes on base `064b9fbd6543` were
`d1c65615bbabcc49` for the control kernel source, `4fcf762e3a9c8615`
for the comparison source and `7ac15f0105906f37` for its executable.
The wider harness used binary `04556df109f0b9b5`. The final
[kernel source](../src/models/hy41/kernels.cu) was `d5160e25a91eeb04`
and the check binary `39e741353e26777e`.

## Issue activation reads in groups of eight

In the four-rank target graph the low attention products filled only
13 or 15 blocks on 48 SMs. A block of four warps waited for twelve
successive 256-channel activation tiles at K = 3,072. Test one, two
and four warps per block and compare three ways of reading the input.
The control shares two activation buffers per block. Loading one
fragment directly at each use removed barriers but stalled the
consumer. Issuing eight reads from each live lane ahead of the first
use gave each warp independent work. Keep four warps per block.
The [projection kernel](../src/models/hy41/attention.cu) uses the
register path through four rows with input width at most 3,072.
Larger tiles keep sharing activations. The 6,144-channel DFly
projection therefore keeps the shared path even at one row.

Run the two schedules alternately with the same trained attention
weights, synthetic history and simulated gather used above. Preload
the owner's query and KV weights, index keys where present and the
start of the gate with a 12 MiB budget during a 42 µs lead time.
Use the output prefetch through four rows. Each group has four
warmups followed by 55 graph replays. Differences below use the
median of eight groups per arm in µs. Positive numbers are time
saved on the whole local attention graph. The first owner used
a 15 µs gather and the last used 30 µs.

| Layer | Rows | Owner 0 at 124 | Owner 0 at 8,192 | Owner 3 at 124 | Owner 3 at 8,192 |
|---|---:|---:|---:|---:|---:|
| Indexed | 1 | 9.41 | 7.22 | 5.12 | 5.14 |
| Indexed | 2 | 7.17 | 5.99 | 6.54 | 3.63 |
| Indexed | 3 | 9.12 | 5.24 | 4.01 | 3.28 |
| Indexed | 4 | 5.35 | 3.91 | 5.71 | 2.40 |
| Sliding | 1 | 11.56 | 6.50 | 4.78 | 4.56 |
| Sliding | 2 | 2.01 | −0.35 | 4.56 | 4.03 |
| Sliding | 3 | 0.29 | −0.46 | 3.78 | 2.92 |
| Sliding | 4 | 0.08 | −1.21 | 3.39 | 5.80 |

All four owners reproduced the output, gather payload and selected
groups exactly. The final owner also checked the entire cache. The
separate eight-row comparison lost 4.2 µs in one indexed 8K case.
On base `064b9fbd6543`, SHA-256 prefixes identify the search source
`fe977cd25cdebd78`, executable `1b8e29976b945018`, paired source
`d906bc781930d15e` and executable `ec6fcd00d76ea37f`. The projection
fixture with the new kernel (`4d6f1fdeba9f60d1`) passed memcheck,
initcheck and synccheck.

## Separate transfer time from dependent work

Take a plain decode trace on rank zero. For each start and end
timestamp, charge the interval up to the next event once. Keep the
active kernel names so concurrent transfers and prefetches retain
their overlap. Count the interval between the end of one graph and
the start of the next separately. This also catches a delay between
requests that a sum of kernel durations would miss.

A trace on source manifest `6d7b23de774f1f13`, executable
`433503b45983c8c9`, covers 25 steps each at one and eight clients.
The graph has 217 collectives. Transfers were active for 4.58 and
5.30 ms per step. Only 0.39 and 0.56 ms respectively elapsed with
no other kernel active during a transfer. A competing read can still
stretch the collective or its consumer. Summing the kernel durations
would overstate what eliminating the transfers can recover.

The expert input and output dependencies deserve separate accounting.
Start at the end of the attention output projection. Stop the first
interval at the start of the routed gate. The next interval covers
the gate, up and down products. The final interval ends when the
rank's shared and latent outputs have been added, before the next
gather. Each step has 41 such triples. A span includes all concurrent
work between its endpoints.

| Span | One client, ms/step | Eight clients, ms/step |
|---|---:|---:|
| Attention fold, hyper-connection, input projections, router and gather | 3.852 | 4.389 |
| Routed products | 8.918 | 37.505 |
| Ordered accumulation, latent fold, output projections and addition | 1.734 | 2.076 |

At one client the two outer spans move about 493 MB of shared,
latent and router weights. At 237 GB/s that payload alone takes
2.08 ms. The spans take 5.59 ms, including normalization, routing,
communication and synchronization. By comparison, the 1.75 GB of
active expert weights and row tables require 7.40 ms in the middle
span even at the same peak. The paired down projection addresses
part of this second gap. For further single-client work, time the
two outer spans together and check the cost of the next gather.
Moving a load across a timing boundary can make one span faster
without shortening the graph.

### Compare matched profiled and unprofiled steps

Use the same greedy code prompts and compare all response bytes,
prompt lengths, committed token counts, decode rows and step counts.
Check the four process hashes and swap usage before and after each
pair. Sample read, read-miss and write sectors at 1 ms on every rank.
Count 32 bytes per sector in the interval between the first and last
streamed updates. The reference on these machines is 235–238 GB/s
for four 48 GiB reads per rank. The counters returned 192.13 GiB.
Read misses are a proxy for off-chip reads. Some L2 writes may stay
in cache. Neither L2 requests nor the sum of read misses and writes
gives a direct DRAM counter.

On the build with paired loads and direct activation reads, the code
controls used 99 single-client steps and 47 eight-client steps with
376 committed tokens. Each rank saw approximately 4.48 and 11.69 GB
of read misses per step. The profiler added 9.2% and 7.9% to the
engine step durations. The eight-client counter read 177.5 GB/s.
Dividing the measured bytes by the matching unprofiled engine time
instead gives an estimated 192.2 GB/s. Keep those figures separate.
Both runs used base `064b9fbd6543`, source manifest `581477f398a670cd`
and binary `e51d4dba0f1dbf27`. All four processes had zero swap
and identical operation streams.

One way to try to hide the remaining dependencies would be to
stagger two independent four-request batches on the same GPUs.
The packed weight inventory at short context is about 4.44 GB
per rank for a single row. Subtracting the 1.75 GB of routed
products leaves about 2.69 GB read once per batch. Even assuming
zero extra routed traffic and no contention, an extra pass through
the fixed weights brings the eight-client estimate to 14.38 GB.
That takes 60.7 ms at 237 GB/s, close to the measured unprofiled
60.8 ms for all eight clients together. Any such interleaving
would have to share a significant part of the weight reads to pay.

## Replaying a live TP4 step

The optional [graph replay executable](../tools/hy41/graph_replay.cu)
instruments CUDA graph instantiation and launch in a separate Linux
binary. Use the packed four-rank checkpoint, disable drafting and
reserve fewer KV pages to leave space for the graph copies. Use a
quiet fabric and a fresh log directory. These runs answer questions
about the device critical path. Their request rates include the extra
passes and have no serving interpretation.

```bash
cmake --build build-hy-release --target hy41_graph_replay -j6
work=$(mktemp -d)
python3 - "$work/diagnostic.json" <<'PY'
import json, sys
with open("deploy/cluster_hy4.1-flash_bf16_w4.example.json") as f:
    plan = json.load(f)
engine = plan["engine"]
for name in list(engine):
    if name.startswith("mtp_"):
        del engine[name]
engine.update(mtp=False, kv_capacity=65536)
with open(sys.argv[1], "w") as f:
    json.dump(plan, f)
PY
export DGPP_HTTP_BIND=127.0.0.1 DGPP_HTTP_PORT=18741 DGPP_NO_SWAP=1
args=(--config "$work/diagnostic.json" --log-dir "$work/log"
      --bin "$PWD/build-hy-release/hy41_graph_replay")
scripts/dgpp-cluster up "${args[@]}"
python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 --repeat 8 \
    --concurrency 1 --max-tokens 100 --json-out "$work/one.json"
python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 --repeat 8 \
    --concurrency 8 --max-tokens 48 --json-out "$work/eight.json"
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/replay_report.py "$work/log"
```

Compare response bytes, prompt tokens, decode rows, steps and
committed tokens against the same inputs on the normal binary.
Verify zero cached tokens, rank binary hashes and swap before and
after each run. The [report](../tools/hy41/replay_report.py) checks
the operation streams, replay order, active tile totals and local
contribution checks across all four processes. To pair positions,
pass `--matched <eight-repeats.json> <normal.json>` once per width.
Use the matching single repetition from an ordinary server as the
second file. The report rejects a different prompt mix, response
text, active width, tile count or number of launches. Eight repeats
of an odd number of steps give every position four calls of each
kind. Take the median by position before averaging across positions.
The first use of each parity is excluded from the control.

Each graph parity alternates two instrumented calls with two ordinary
calls. The diagnostic runs the live step once, including the sampler.
It saves the initial residual and the local contribution and delivered
result for each of 216 model collectives. Only the sending rank's
quarter is live before a gather. A validation replay recomputes the
contributions and compares every active 16-byte group before restoring
the delivered result. A difference aborts the run. Replays overwrite
the current token's KV entries in place. They stop before sampling,
so only the live step advances the requests. A single parent launch
lets the host publish the sampler mask while the device is running.

Time four local replays with the GPU global timer, reversing
their order on alternate instrumented calls. All four use the same recorded
residual and replace exchanges with copies of recorded results.
*Local* runs the original products. *NoPrefetch* removes the weight
prefetches. *NoExperts* removes the 41 routed gate and up products,
41 down products and 41 ordered sums. *ReadOnly* replaces both
products with vector reads from the packed matrices selected by the
actual router and tile lists. The next recorded reduction supplies
the missing product result. Empty kernels retain graph dependencies.
Six further passes [vary the graph around identical weight reads](#fixed-weights-and-dependency-costs).
These restrict the workload to short contexts before sparse selection starts.

Use paired differences. The read-only increment over *NoExperts*
charges the same split into layers and expert selections. Each TP4
expert tile streams three 1,536 × 384 matrices at 12 bits per weight.
The payload rate omits escape tables, activations and writes. The
difference between *Local* and *ReadOnly* includes all of those
costs as well as unpacking, math and the different read pattern.
*Control* includes the sampler. *Record* also includes saving inputs
and outputs. Neither minus *Local* measures pure network latency.

## Profiling effects on the four-rank path

At base `064b9fbd65436732`, a second diagnostic used the bus cells'
existing GPU timestamps. It paired positions from two runs of the
same code prompts on one server, with and without CUPTI sampling
at 1 ms on all four ranks. Drop two positions at each end and any
position with missing or inconsistent timestamps on any rank in
either run. The first interval runs from the end of the preceding
sampler exchange to entry to the second model exchange. Split the
rest of the step at entry and completion of each of the remaining
215 model exchanges. Stop at entry to the sampler exchange.

| Rows | Matched positions | First interval, ms | Other exchanges, ms | Between exchanges, ms |
|---:|---:|---:|---:|---:|
| 1 | 93 | 1.054 → 1.020 | 3.991 → 5.763 | 22.507 → 23.025 |
| 8 | 33 | 0.997 → 1.079 | 4.932 → 8.447 | 55.791 → 57.140 |

These are means over paired positions and ranks, unprofiled → profiled
on source manifest `5eac246a146ef446`, binary `f4a95312232dce70`.
Concurrent prefetch or math can fall inside a collective interval.
The timestamps locate the added time without attributing it to a
specific device. Changing only the counter period to 5 or 20 ms on
a separate uninstrumented build (`7de987c120dd5fd5`, `e38b55673bd654cc`)
left the profiled eight-client time at 3.096–3.100 seconds and the
matched control at 2.856–2.871 seconds for 47 steps.

### Isolating the first exchange

To avoid formatting hundreds of timestamps on the launch thread,
read only the previous step's first two bus entries and the sampler
completion. Rotate the worker's wait policy in mirror order over ten
identical requests at each width. Check every prompt, cached-token
count, response and decode shape. Compare the paired mean engine
times including all steps. At one row the normal blocking wait cost
27.03 ms per step. Zero-timeout polling for at most 1.5 ms reduced
it to 26.66 ms. Parking on-core for up to 10 µs between checks took
26.61 ms. At eight rows the corresponding times were 60.69, 60.36
and 60.32 ms. On-core parking required a median 12–39 socket checks
per worker across the two widths. These controls used source manifest
`cd18ecae4f59492c` and binary `612210449d7ce10a`. Socket busy polling
alone did not reproduce the savings in an earlier experiment with
full timestamp logging (`f8cf08e2380208dc`, `976a118e526803e6`).

## Expert reads on the actual route list

The replay on source manifest `19a73d4e790896df`, executable
`12c645426e5048fc` checked 396 one-row and 188 eight-row replays
per GPU on the workload above. Across the four GPUs all 504,576
local contributions matched before replacing an exchange. All eight
runs at both widths matched the plain server's response text, prompt
tokens, zero cached tokens, committed tokens, decode steps and active
rows. Both boots used identical rank binaries within the boot, zero
process swap and matching operation streams.

| Rows | Packed GB per rank | Local ms | NoExperts ms | ReadOnly ms | Routed GB/s | Read-only GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.7412 | 24.08–24.41 | 15.50–15.97 | 22.98–23.29 | 203–207 | 229–240 |
| 8 | 8.7604 | 57.22–57.64 | 17.04–17.22 | 54.08–54.78 | 216–219 | 233–238 |

The ranges span the four rank means after matching by position.
The numerator counts packed tile payload, once per use. The routed
denominator is *Local* less *NoExperts* on the same rank. Use
*ReadOnly* less *NoExperts* for the last column. These differences
also include changes in cache state and overlapping work. A small
overshoot of the standalone streaming rate can result. Inspection of
the read kernel's machine code confirmed eight 128-bit global loads
per thread.

Subtracting *ReadOnly* from *Local* gives 1.00–1.17 ms at one row
and 2.86–3.29 ms at eight. This is the effect of replacing all
routed products and sums with a payload reader in this replay.
A change confined to the routed products has limited scope to
improve the full step. The non-routed part still costs 15.5–17.2 ms
even when each exchange is just a local copy. Removing prefetch
also made the complete local path slower on every rank.

### Discarded changes

A separate eight-gate residual update used four cooperating blocks
per row, kept the input and output streams disjoint and issued
immutable coefficient reads during the preceding collective. A
delayed producer exposed early reads of the mutable input in a
first implementation. After correcting those reads, enabling early
launch saved 0.22 and 0.25 ms at one and eight rows within that
design. The complete fused graph still took 27.30 and 61.26 ms
per step. Removing it brought the times down to 26.88 and 60.62 ms
with the same expert products. These runs used manifest and binary
prefixes `db1c97fe9e483c51` and `f43bd9b7c7d09abd`, followed by
`335e2d1242aeef9a` and `32107143cbaaa5cf`. Keep the separate steps
in decode. The wide prefill fusion has a different layout.

Rotating graph variants at identical token positions also tested
splitting the low-rank projection into six K slices, keeping the low
weights in native BF16 and reordering the feed-forward input reads.
The fastest alternative saved only 0.12 ms on the eight-row graph
and lost at one row. Combining 367 prefetch launches into 161 saved
under 0.05 ms at both widths. The two experiments used
`ead13778932d192e` and `69b5455bdb5dbedd`, then
`5ead00b381a61e27` and `d0fb043e2fd13ee2`. Both used ten repetitions
on the smaller KV pool and identical cold outputs.

## Scheduling the router against the input projections

The router reads the same normalized hidden vector as the shared and
latent input projections. It can begin on a second stream as soon as
the vector is ready. Its tile-list builder needs only selected IDs
and input positions. The first expert product needs both that list
and the result of the input gather. Moving only one edge can make the
combined path slower.

Clone each graph at capture, then change the incoming dependency of
the scoring kernel, the join before the tile-list builder or both.
Run the original and four rewrites on the same server. Rotate the
choice at each token and change the initial choice on each repeat.
Reverse the order of the five repetitions and run them again. Use the
existing GPU timestamps between entry to the second collective and
entry to the sampler collective. This excludes the wait for the
next step's journal instruction. Drop the first and last position,
average across ranks, then pair the same position under each rewrite
with the control. Average its two paired changes before taking the
median over positions.

| Rows | Positions | Earlier scoring only, ms | Earlier scoring and tile list, ms |
|---:|---:|---:|---:|
| 1 | 97 | −0.078 | −0.170 |
| 2 | 29 | −0.057 | −0.158 |
| 3 | 29 | +0.005 | −0.108 |
| 4 | 29 | +0.032 | −0.060 |
| 8 | 45 | +0.109 | +0.017 |

At one row both halves saved 0.17 ms together. At eight rows the
paired change for the combined rewrite crossed zero in a bootstrap
over positions. Keep the earlier fork and later join for one to four
rows only. The four-rank diagnostics used the same code probes as the
replay at one and eight rows. At two through four rows use 32 tokens
and precede the ten repetitions with an unmodified control. All
responses and step counts matched. Source and binary prefixes were
`a369ed36fd029443` and `1485ef8f8df882aa` at the endpoints, then
`b3e1dc4e237e1332` and `837b75ea371da80a` at intermediate widths.

## Reusing the first BF12 sign plane

In the [short expert](../src/models/hy41/kernels.cu), the first
1,024 columns of a gate or up row use two sign and mantissa planes
and one exponent plane. After 512 columns the first sign plane
and the first two words of every exponent vector are dead. Reuse
those registers to fetch the final 512 columns. Preserve words two
and three until the original second plane has been consumed. The
MMA accumulation order is unchanged.

On the long code controls, repeating the unchanged expert kernel
from a separate compilation gave paired changes of −0.005 and
−0.007 ms at one and eight rows, both within run variation. Moving
the tail loads ahead by 512 columns and unrolling two iterations
cost 0.035 ms at one row and saved 0.229 ms at eight. Unrolling
the down projection cost 0.032 and 0.179 ms. These measurements
used the router experiment's timing endpoints and 12 repetitions
on manifest `5f4120a77b8efb8d`, binary `a943202519ee4bdd`.

The follow-up used a 32-token control, then twelve rotations of
six schedules per width. All thirteen runs at each width matched.
At six rows, moving the reads saved 0.073 ms, unrolling four
iterations saved 0.121 ms and doing both saved 0.219 ms. At eight
rows the savings were 0.141, 0.206 and 0.334 ms respectively.
The combined change cost 0.134, 0.116 and 0.084 ms at two, three
and four rows. Use it only for the two-warp gate and up block that
stages eight rows. The four-warp path and the long prefill tiles
keep their original load schedule. The source and executable were
`b8bb386e1e8c2586` and `b166343290b30338` on the same base.

## What can overlapping entire branches save?

The [pipeline diagnostic](../tools/hy41/pipeline_replay.cu) gives the
expert branch all its future inputs. This is an experiment on the
critical path. A server answering a new prompt does not have these
inputs. The executable is separate from both the normal server and
the local graph replay above.

Use the same diagnostic configuration and launch procedure as in
[the local replay](#replaying-a-live-tp4-step). Build and launch
`hy41_pipeline_replay` in place of `hy41_graph_replay`. Keep drafting
off. Use a single fresh process per rank, no warmups, and exactly
eleven repeats for each measured width. The diagnostic expects 99
one-row or 47 eight-row decode steps per repeat. Only send the fixed
test workload to this binary. For the comparison, save one run of
each workload from the ordinary server as `ref1.json` and `ref8.json`.

```bash
for c in 1 8; do
  n=100
  if [[ $c == 8 ]]; then n=48; fi
  python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 --repeat 11 \
    --concurrency "$c" --max-tokens "$n" --json-out "$work/run$c.json"
done
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/pipeline_report.py "$work/log" \
  --matched "$work/run1.json" "$work/ref1.json" \
  --matched "$work/run8.json" "$work/ref8.json"
```

The first run records the input and ordered sum at each of the 41
routed layers. On subsequent runs the live router, residual path,
217 real collectives, sampler and commit still execute. A separate
activation and partial buffer lets the expert lane advance without
racing the main graph. Only the three expert nodes move. Their original
predecessors now feed a join just before the latent reduction. The
join checks the complete latent input, position, selected IDs, FP32
weight bits, both routing maps, live tiles and segments. It matches
requests by content because the service can admit the same prompts
in a different order. It requires a bijection. Each computed local
sum must match every BF16 bit before its use. A diagnostic mismatch
invalidates the run.

* **Original** keeps all live inputs and dependencies.
* **Unrestricted** lets all 41 expert triplets run in order from the
  start of the graph.
* **Paced** requires the exchange five positions before the layer's
  latent reduction to finish first. This is usually the preceding
  latent reduction. Engram introduces extra exchanges.
* **Late** starts the products after the layer's attention reduction.
* **Omit** skips the products and ordered sum, and supplies the saved
  local contribution. It checks inputs only.

The same device copy loads the saved step before each timed launch.
Use the complete CUDA event interval through sampling. Average the
four device durations, compare each token position with the original
in the same sweep, average the changes over both sweep directions,
then take the median over interior positions. The two sweeps rotate
the schedule by token position and use opposite repetition orders.
The [report](../tools/hy41/pipeline_report.py) also shows an inner
interval to detect work that moves outside narrower timing boundaries.
Check the normal binary, prompt and reply match, swap and stream rules
as for the local diagnostic. These measurements include instrumentation
and do not give serving throughput.

On base `064b9fbd6543` two runs reproduced the following paired
changes in full GPU time. The prototype used manifest and executable
prefixes `23d8062e587a0d1f` and `e5e5723bcc97b11c`. The separate
CMake target used `9b149f5eabc75899` and `c0973a6d5e920c0f`. All
99 responses in each boot matched the cold controls, the ranks agreed
on the full sequence of router IDs, and both boots passed the rank
hash, swap and operation-stream checks.

| Rows | Run | Unrestricted, ms | Paced, ms | Late, ms | Omit, ms |
|---:|---|---:|---:|---:|---:|
| 1 | Prototype | −0.381 | −1.150 | −0.829 | −8.714 |
| 1 | CMake target | −0.410 | −1.185 | −0.743 | −8.666 |
| 8 | Prototype | −1.346 | −1.432 | −1.833 | −44.333 |
| 8 | CMake target | −1.415 | −1.439 | −1.740 | −44.103 |

At eight rows, beginning the unrestricted timer at the second exchange
showed a spurious 5.14 ms improvement. Expert products already ran
before that point. Even the best measured schedule with perfect
foreknowledge saved under 2 ms across the full graph. These experiments
do not establish a bound on every possible schedule.

Two controls preceded this test. In a local replay without the network,
the eight-row expert and remaining branches overlapped for almost the
entire expert interval. Letting them run independently saved only
0.17–0.43 ms across rank means. Keeping them within one layer saved
0.60–0.65 ms across rank medians. In a separate live experiment,
streaming an extra 4 MiB per routed layer immediately before the
attention reduction cost 1.23 ms. Starting the same reads in parallel
with the final feed-forward gather cost 0.31 ms. An empty launch at
each layer cost 0.007 ms. The latter measurements used the interior
network interval and launched no extra reads ahead of it. The source
and binary prefixes were `e80a421e187322c6` / `500f0e5d493f22f8`,
`e5e487d0df313873` / `279ac32a8495c449` and
`d7c1b3835c5fa8fe` / `58c3bb2275185855`, respectively.

### Repartitioning the experts

For a placement across two or four equal groups, charge a layer once
for each distinct expert on its busiest group. Multiply by the group
count because each owner now reads a larger fraction of the expert.
Sum across layers. This compares synchronous per-layer read volumes
before transfer and compute. It assumes no replication or work stealing.
Fit a separate capacity-constrained assignment for each layer on even
positions by minimizing incremental squared group load. Evaluate on
odd positions in the same continuations. The ideal column permits a
fresh optimal assignment at every layer and position.

| Rows | Groups | Ideal / TP4 | Striped / TP4 | Contiguous / TP4 | Fitted / TP4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 1.000 | 1.192 | 1.197 | 1.147 |
| 1 | 4 | 1.000 | 1.531 | 1.529 | 1.391 |
| 8 | 2 | 1.006 | 1.078 | 1.078 | 1.063 |
| 8 | 4 | 1.018 | 1.203 | 1.219 | 1.161 |

The fitted four-group placement incurs 6.06 ms of additional packed
reads at 234 GB/s for the eight-row case. This is a modeled cost on the
measured routes. It does not time an expert-parallel implementation.
The original layout keeps each rank's share identical for each layer.

### Reducing the expert payload

A live counterfactual kept the same five-way rotation and recording
procedure. Three arms streamed the selected expert payload with
vectorized global loads. Each TP4 expert has 108 gate/up and 54 down
blocks of 16 KiB. Omitting 5 and 3 blocks respectively reads 95.06%
of the payload. The saved sums let the rest of the model and the
network proceed unchanged. This tests a byte reduction before paying
any new unpacking cost.

A separate scan of the resident weights counted, per row, the most
populated seven consecutive ordinary exponent codes of the existing
15-code format. Count each other exponent as a literal, including
escapes, and charge a literal for every element of a raw row. On the
eight-row routes the literal fractions among packed values were
2.27% for gate/up and 2.65% for down. A hypothetical 11-bit base
with one literal byte per exception and a four-byte descriptor per
128 weights would occupy roughly 8.35 GB per rank per step, compared
with about 8.84 GB including the existing row tables and exceptions.
These numbers exclude padding and assume direct access to the descriptors.
No deployment uses this encoding.

The first experiment measured a 4.16 ms paired saving at eight rows
for 4.94% fewer payload reads. A follow-up isolated the grid dimensions
from the count of active blocks. Two variants with the reduced payload
saved 1.83 and 1.88 ms. Assigning the missing blocks to other threads
to restore the original byte count cost 0.14 ms. Rotating the block
order at full payload cost 0.03 ms. Both reduced variants saved
0.35 ms at one row. The large first result did not reproduce and
should not be used to project a speedup. The experiments used source
and binary prefixes `ccc170e6f1d7feb2` / `eed40241e2cf49e9` and
`aa85e4814f02c8fc` / `1fb7d94bbc1a7a37` on the same base revision.

## Scheduling DFly across a batch

A verified row consumes bandwidth whether or not its draft survives.
Measure both the probability of committing that row and the cost
of including it in the complete graph. The results below are
development diagnostics on four nodes at base `064b9fbd6543`.
They use the [eight-slot deployment](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
and greedy requests. No prompts had cached tokens. The four ranks
agreed on decisions and operation streams and had zero process swap.

### Estimate the reward and cost

In the first experiment the graph produced three proposals at every
position and verified zero optional rows. Save the three proposed
IDs, confidence logits and the target continuation separately for
each request. Look ahead along that continuation and check the
whole prefix at each possible length. This also tests proposals
that a scheduler would have declined to verify. Only include prefixes
whose full target continuation is available.

Across chat, code and math at four and eight clients, 36 responses
of 32 tokens gave 3,240 prefix observations. At eight clients, the
product of three sigmoid probabilities predicted 40.3%, 66.2% and
84.0% survival respectively. Observed survival was 16.8%, 37.9%
and 66.8%. Raising each prefix probability to a power of 3.6 reduced
the mean squared probability error from 0.2045 to 0.1467. The fit
tested powers from 1 to 6 in increments of 0.1. This is an in-sample
estimate. The best power varied from 3.2 to 4.3 across the classes.

In the same boot vary the total number of optional rows over legal
graph sizes during four repeated bursts per width and class. All
144 responses matched their controls. Time from one rank-zero
confidence decision to the next while the width stays constant.
Exclude intervals longer than 190 ms. Fit the medians by width and
extra rows. At eight clients the median was 63.08 ms for no extras,
77.66 ms for ten and 116.03 ms for 24. A linear fit to width and
extra rows had 3.59 ms root mean square error. Adding a cost to
start verifying, an interaction with width and a quadratic term
reduced this to 2.83 ms. The squared term contributed 0.0016 ms
times the square of the extra rows. Drop it and round the remaining
coefficients for the scheduler. The source and executable SHA-256
prefixes were `4cc1ddc16561d73c` and `59a57f2c506128cd`.

For graph width `k` and `d` extra rows, the
[policy](../src/models/hy41/verify.hpp) uses the following estimate
at the template's 26 ms base and 8 ms row settings.

```text
time_ms = 28.8 + 4.31 k + 3.78 [d > 0] + (3.68 - 0.22 k) d
```

A configured change to base time shifts the intercept. The configured
row time scales the variable part relative to 8 ms. That setting was
a scheduling penalty. It does not measure the cost of a marginal row.

### Compare policies in the same process

Each arm ran twice on each of prose, JSON, chat, code and math at
each width, with 48 tokens per request. The first two classes were
held out of the fit. Reverse the order of the four arms for the
second sweep. The adaptive estimate persists across bursts. Divide
total committed decode tokens by total engine decode time within
each arm. Each arm processed 1,880 decode tokens at four requests
and 3,760 at eight. All 480 responses matched. The source and
executable SHA-256 prefixes were `46c491c77d54b4d8` and
`e9b4bfa828fc11db`.

| Concurrent requests | Original, tok/s | Cap only, tok/s | Batch estimate with progress, tok/s | Batch estimate without progress, tok/s |
|---:|---:|---:|---:|---:|
| 4 | 121.42 | 123.06 | 126.38 | 126.00 |
| 8 | 166.93 | 169.85 | 168.71 | 167.31 |

The cap reserves one remaining output token for the target after
the verified prefix. At eight clients this alone cut attempts from
3,338 to 3,185 over 254 passes and improved all five classes. Using
the new estimate throughout the eight-client run reduced math
throughput by 3.1%. At four clients the estimate with progress
cut attempts from 1,745 to 1,384 and took 230 passes in place of
223. Reducing verification work outweighed those seven extra passes.

The [engine](../src/engine/graph_engine.hpp) therefore uses the
batch estimate only for captured families of up to four requests.
Rank prefixes by calibrated survival weighted by the request's
remaining work and recent speed. Compare feasible captured totals
including zero by expected weighted progress per millisecond,
respecting the configured minimum rate. The normalized priorities
leave the total value of the mandatory target rows unchanged. Wider
families keep the adaptive allocator and apply the output cap.
A burst can move between families as requests finish.

This policy requires adaptive per-request verification on TP4,
depth three, at most eight configured slots and a known remaining
output budget for every active request. It leaves the scalar path,
sampled batches, forced depths and batches awaiting confidence on
the existing schedule. Target verification and token selection
are unchanged. Widths two and three use the same fit as width four.
The fit has only been tested on short bursts and their tails.
Later work added a separate
[scalar policy](hy41_speculative.md#scalar-verification-using-the-existing-shard-winners)
for single greedy requests.

## Fixed weights and dependency costs

The [graph replay](#replaying-a-live-tp4-step) also extracts a list
of 16 KiB strips from the **actual matrix addresses** of the captured
product nodes. The validation pass saves the selected expert ID for
each live tile and checks the context limit of all twelve conditional
attention groups. Use one thread block per strip. Each of the 128
threads loads up to eight 16-byte vectors. All six passes use the same
captured graph and routes. Five read the same payload. One checks
the cost of retaining the graph without those reads.

| Fixed matrix group | Bytes per rank per step |
|---|---:|
| Narrow packed products | 1,883,160,576 |
| Other grouped BF12 products, including the vocabulary shard | 351,756,288 |
| Attention key and value maps | 264,241,152 |
| BF16 routers | 128,974,848 |
| Total | 2,628,132,864 |

Add 2,654,208 bytes per live TP4 expert tile. The inventory excludes
row descriptors, exponent exceptions, raw fallbacks, normalization,
activation traffic, cache history and writes. Its byte rate measures
matrix payload per second. It can exceed an independent off-chip
streaming measurement if some lines hit in cache.

* **Flat** streams all the strips in one grid.
* **Layer** streams 42 successive groups. End each group at a routed
  sum and include the remaining projections in the last group.
* **Serial** launches one grid per matrix product node, preserving
  grouped products. A single chain orders these launches.
* **Shaped** restores the original graph edges and replaces the
  other kernels, including exchanges, with one-thread waits.
* **Prefetched** also keeps the graph's 367 weight prefetch nodes.
* **Bare** replaces every node with a one-thread wait.

On base `064b9fbd6543`, source manifest `6624de27a386ccc5` and
binary `376ebe9c195a1fc5`, eight repetitions per width matched
the [plain control](hy41_flash_plan.md#release-checks-with-batch-verification).
Every rank checked 396 single-row and 188 eight-row replays.
All 504,576 local contributions matched and all ranks agreed on
tile counts by position. Rank hashes and operation streams matched
and process swap stayed zero. Times are in milliseconds. Each range
spans the four rank means of the per-position medians.

| Rows | Matrix GB | Flat | Layer | Serial | Shaped | Prefetched | Bare | Local |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.3693 | 18.08–18.25 | 18.45–18.65 | 19.75–19.98 | 20.37–20.50 | 21.96–22.74 | 1.29–1.30 | 24.03–24.33 |
| 8 | 11.3885 | 48.50–49.12 | 48.50–49.00 | 49.68–50.31 | 50.56–51.11 | 50.79–51.40 | 1.37–1.37 | 57.33–57.66 |

At eight rows, *Flat* delivered 231.9–234.8 GB/s per GPU and
*Layer* took nearly the same time. On each rank *Shaped* cost
1.99–2.20 ms more than *Flat*. At one row, the corresponding values
were 239.4–241.7 GB/s and 2.23–2.32 ms. The addresses selected
on real inference steps support a streaming read at the calibration
rate. Layer boundaries alone explain very little of the difference.
A comparison of the two read schedules does not predict the effect
of fusing kernels that also compute and communicate.

At eight rows, executing the local forward in place of *Shaped*
added 6.54–7.01 ms. Replacing just the expert arithmetic, routing
output accumulation and associated traffic with packed reads saved
3.65–3.89 ms in this run. These are overlapping interventions.
Removing prefetch slowed the actual local forward even though its
presence slowed the synthetic read. A read that can overlap compute
has a different cost in a graph with the computation removed.

## Separate request width from prompt mix

The [decode sweep](../tools/hy41/decode_sweep.py) uses all sixteen
distinct code prompts at each concurrency. It sends sixteen individual
requests, eight pairs, four groups of four, two groups of eight and one
full group. Every width must produce the same sixteen 48-token answers.
The sixteen first tokens belong to prefill. The remaining 752 tokens
enter the decode rate. This changes the prompt mix from the one- and
eight-request controls above.

Use the [four-node template](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
with both `max_concurrency` and `queue_limit` at 16. Remove all
`mtp_schedule*` keys. For the plain control turn off `mtp` and
remove `mtp_depth`. For a separate boot enable `mtp` and set depth
one. Set `engine.admission_gather_ms` to 40 in both diagnostic
configurations. Keep the same KV pool and idle prefill budget.
Record the resolved configuration, source revision and hashes of
the server and all four running processes. Check for zero process
swap before and after loading, then verify the operation streams at
shutdown. Keep each boot exclusive.

The initial experiment used the default 3 ms idle admission wait.
An eight-client control took 49 passes instead of 47 and the first
updates arrived 229 ms apart. In the sixteen-client counter run the
spread was 332 ms. These spans can include another prefill. Discard
both. The report rejects first updates more than 10 ms apart and
plain bursts with a pass count other than 47. The longer idle wait
is outside engine decode time and adds to service latency.

On an idle server listening on the local diagnostic port, run three
sweeps in order. Collect counters only during the middle sweep.
Keep the four raw counter files in the same scratch directory.
Use the endpoint flags `--host` and `--port` if needed.

```bash
python3 tools/hy41/decode_sweep.py run "$work/before.json"
# Start the four PM samplers. Wait until all four are collecting.
python3 tools/hy41/decode_sweep.py run "$work/counters.json" --reverse
# Stop all four samplers and save their timestamped intervals.
python3 tools/hy41/decode_sweep.py run "$work/after.json"
python3 tools/hy41/decode_sweep.py report \
  "$work/before.json" "$work/counters.json" "$work/after.json" \
  "$work/rank0.raw" "$work/rank1.raw" "$work/rank2.raw" "$work/rank3.raw"
```

The standalone [counter collector](../tools/hy41/collect_l2.cpp)
uses CUPTI PM sampling on device zero. It defaults to 1 ms GPU
time intervals. A second argument selects 10–1000 µs intervals.
Compile it before starting the server. Run it once on each node
with access to performance counters. The argument is the duration
in milliseconds. Allow time to start all ranks before the sweep and
finish all requests before the collectors stop. The collector prints
its start message to standard error and writes the samples at the end.
Check its exit status and the continuity of the returned intervals
before using the data. The collector reserves sample storage based
on both the requested duration and the period. This avoids copying
millions of records during fine sampling.

```bash
cuda=/usr/local/cuda
c++ -O2 -std=c++20 -I"$cuda/include" tools/hy41/collect_l2.cpp \
  -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcupti -lcuda -o "$work/collect_l2"
# On each rank during the counter sweep
"$work/collect_l2" 90000 > "$work/rank$rank.raw"
```

The file contains start and end timestamps of each decoded range in
nanoseconds and metric name/value pairs separated by whitespace.
The program requires the read-miss sector sum. For example, this
synthetic one-millisecond interval represents 32 MB of read misses.

```text
1700000000000000000 1700000000001000000 lts__t_sectors_op_read_lookup_miss_realtime.sum=1000000
```

The report clips the first and last samples at each burst's first
and last streamed updates. It weights them by overlap and checks
coverage. Use synchronized rank clocks. The two offsets in the
sweep JSON convert the client performance clock to wall time.
The report checks their stability. It also checks cold inputs,
prompt sets, replies and completed tokens. For an unprofiled
bandwidth estimate, every corresponding burst must also match
decode steps, rows, attempts and accepts. An unmatched run still
gives a separate profiled measurement. Timing and byte estimates
use sums over the same workload before division.

### Width sweep on the release build

The two boots used the [release source and binary](hy41_flash_plan.md#release-checks-with-batch-verification).
The collection process was adapted from the CUDA PM sampling
example with the example workload removed. The standalone collector
above was verified separately. Its source and executable SHA-256
prefixes were `576153cce6bb3286` and `11ababdda8e70d0e`. Across
three boots of the collector on the head, four reads of 48 GiB
per run produced 192.414–192.425 GiB of read misses over the whole
sample window, including buffer setup and other device traffic.
The streaming executable was `dd30a059394129fe`.

The plain and depth-one sweeps produced identical responses on all
480 requests, with no cached prompt tokens. All four processes ran
the recorded binary with zero swap. Operation streams were identical
across ranks. First updates within a burst differed by at most
2.8 ms on plain decode and 3.6 ms with DFly. All three repetitions
at every width matched in decode steps, live rows, tokens, attempts
and accepts. These are diagnostic changes to the template, including
the longer admission wait. Timing uses engine decode steps only.

| Clients | Draft depth | Decode steps per sweep | Decode tok/s | ms/step | Profiled read misses GB/s | GB/token | Estimated unprofiled GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 752 | 38.05 | 26.28 | 156.03 | 4.450 | 169.31 |
| 2 | 0 | 376 | 62.98 | 31.76 | 162.99 | 2.824 | 177.82 |
| 4 | 0 | 188 | 95.96 | 41.68 | 172.50 | 1.948 | 186.96 |
| 8 | 0 | 94 | 139.21 | 57.47 | 178.71 | 1.383 | 192.59 |
| 16 | 0 | 47 | 199.30 | 80.28 | 177.07 | 0.966 | 192.60 |
| 1 | 1 | 425 | 52.44 | 33.74 | 163.60 | 3.381 | 177.29 |
| 2 | 1 | 217 | 82.30 | 42.11 | 170.49 | 2.237 | 184.13 |
| 4 | 1 | 111 | 120.22 | 56.35 | 175.63 | 1.583 | 190.26 |
| 8 | 1 | 56 | 171.62 | 78.24 | 174.21 | 1.104 | 189.43 |
| 16 | 1 | 28 | 251.99 | 106.58 | 176.05 | 0.764 | 192.59 |

At sixteen clients the plain controls delivered 199.17 and 199.43
tokens/s. The DFly controls delivered 251.98 and 251.99. The draft
verified 425 proposals and accepted 336. A full pass was 33%
slower with drafting. The number of passes dropped from 47 to 28
and the engine spent 21% less time on the same replies. At this
width the change in decode rate tracks the reduction in read misses
per committed token almost exactly.

Plain decode at eight and sixteen clients and DFly at sixteen all
reached about 82% of a 234 GB/s read stream by the paired estimate.
Changing width and draft use did not close the gap. At sixteen
clients L2 writes per pass were 464 MB without drafting and 804 MB
with it. Even charging each L2 write as an external write would
add only 5.8 and 7.5 GB/s respectively. That is a sensitivity
calculation. Dirty lines can stay in cache and the counters do not
give a full DRAM traffic measurement.

### Where the sampled time goes

Add `--stream-gbps 234` to the report command to group counter
intervals by their average read-miss rate relative to the measured
read stream. Use each interval's actual duration. Charge the time
overlapping streamed decode and multiply that time by one minus
the ratio of read-miss rate to streaming rate. Retain negative
contributions from above-reference samples. Dividing the sum by
the number of passes gives the difference from streaming in
**profiled** ms per pass, averaged over ranks.

For the plain release sweep the share of profiled time in each
band was as follows. The counter requested 1 ms samples. On a
single request, many layers can fit inside one interval.

| Clients | Below 50% | 50 to 85% | 85 to 100% | At or above 100% |
|---:|---:|---:|---:|---:|
| 1 | 2.62% | 97.12% | 0.26% | <0.01% |
| 8 | 2.52% | 73.03% | 24.36% | 0.09% |
| 16 | 8.32% | 57.68% | 30.50% | 3.50% |

At eight clients the 50–85% band accounts for 12.13 of 14.63 ms
of the profiled difference. Long pauses visible at this resolution
explain little. Shorter pauses and full-rate reads can average
together within a sample. The counter changes step time and
especially the duration of the exchanges. These fractions do
not describe the distribution on an uninstrumented server.

## Replay the weight stream with real communication

Can the recorded TP4 exchanges run entirely in the time it takes
to read the matrices? A development build extended the local replay
with four more complete sets of bus generations. Each variant had
1,085 collective nodes, five times the normal count. The first set
carried the live inference including sampling. Each of the remaining
sets carried the **same 216 model messages** from saved sender buffers
into separate result buffers. A final zero message retained the shape
of the sampler exchange. Only the original sampler committed tokens.
After timing the passes, compare every delivered model message with
the original bit for bit. Check the live forward with the existing
local validation as well. This experiment requires the extra bus
registrations and scratch memory. The optional local replay binary
uses ordinary registration and leaves out the extra real exchanges.

For each real step capture the routed IDs and matrix strips in the
live graph. In four child graphs retain the model's bus kernels with
their own pre-recorded generation cells, and give each graph one
of these workloads.

* **Empty** retains just the exchanges and one-thread waits.
* **Shaped** reads the matrices at the original product nodes.
* **Prefetched** also performs the original weight lookahead.
* **Independent** streams 42 groups of matrices on a separate
  dependency chain. The recorded routes remove every dependency
  between this chain and the exchanges. The wait nodes remain.

Use a separate set of four local controls on each step with the
same read schedule and message kernels replaced by waits. Record
GPU time across the complete child graph. Rotate the four network
passes through orders 0132, 1203, 2310 and 3021 by position and
repetition. Every arm runs once in each position in this order.
Reverse the local controls on two repetitions. Take the median
per token position, then the mean over positions and ranks.

On the same base, source and executable prefixes `48d19214c5c190d8`
and `2b1f05e3ad7b2c34`, all four repetitions at both widths matched
the plain release. All ranks passed hash, swap and operation-stream
checks. They checked 2,018,304 duplicated deliveries in all. Each
cell gives local time followed by time with real communication in ms.

| Rows | Empty | Shaped | Prefetched | Independent |
|---:|---:|---:|---:|---:|
| 1 | 1.31 → 4.17 | 20.23 → 23.84 | 22.87 → 22.42 | 19.31 → 22.32 |
| 8 | 1.39 → 5.51 | 50.99 → 56.75 | 50.88 → 54.48 | 50.00 → 54.40 |

The eight-row read-only schedule with prefetch reached 209.0 GB/s
of matrix payload per GPU in the presence of real communication.
Removing the dependency between the two chains gave 209.4 GB/s.
At one row the prefetch effect changed sign with communication.
The network cost cannot be determined by subtracting a universal
constant from a forward pass. A separate graph branch does not
guarantee concurrent execution on the device.

### Let a persistent grid issue all the reads

The next diagnostic replaced the 42 sequential groups with one
independent grid of 96, 192 or 384 blocks. Distribute the same strips
by block index modulo grid size. The device reported capacity for
twelve such blocks per SM. The three grids requested two, four and
eight blocks per SM on average. Keep the original 42-group schedule
as the fourth control. Use the same four orderings, checks on every
returned message, real sampler, control output and averaging as above.

Each cell gives the time in ms without and with communication.
The source and binary prefixes were `f958f7e0c079a998` and
`0fcf0f2a92d89f40`. Each of the four ranks passed the response,
message, operation stream, hash and swap checks.

| Rows | 42 groups | 96 blocks | 192 blocks | 384 blocks |
|---:|---:|---:|---:|---:|
| 1 | 19.60 → 22.21 | 18.53 → 22.34 | 18.33 → 22.19 | 18.41 → 22.95 |
| 8 | 50.04 → 54.54 | 48.22 → 54.44 | 46.54 → 52.98 | 47.91 → 54.12 |

At eight rows the 192-block reader achieved 244.7 GB/s of requested
matrix payload locally and 215.0 GB/s with exchanges. The matrix
inventory counts each weight even if it hits in cache. No sector
counter ran during this experiment. At one row an improvement of
1.27 ms locally left the distributed time essentially unchanged.

Measure the span of a reader from the earliest block entry to the
last block exit. Use GPU markers on the graph before the first
exchange and after the final exchange. An earlier attempt to read
transport timestamps after the pass failed its bounds check and
was discarded. Across individual eight-row launches and ranks,
the 192-block reader's median last block entry was about 1 µs after
the opening marker. Its median final exit was 49.73 ms. The median
exchange interval ran from 0.03 to 56.01 ms. These are pooled medians,
so they differ from the position-weighted means in the table. The
overlapping spans alone do not establish how much communication made
progress during the reads.

### Measure intermediate completions

Add markers after model exchanges 1, 2, 3, 4, 8, 16, 32, 64, 96,
128, 160, 192 and 216. Order each marker before the next exchange.
Use the same 192-block reader for all four arms. First keep the
original dependency edges. Next convert programmatic edges to
ordinary completion dependencies. Then simplify the graph to a
single chain of exchanges and the independent reader. Finally,
launch the reader after the first exchange in that chain. Retain
the checks on all the real messages and the control replies.

On source and binary prefixes `c22ac98d188a5321` and
`af418f8bb6abc816` all 584 calls per GPU passed. The four ranks
agreed on operation streams and binary and had zero swap. The
following times in ms are medians across launches and ranks at
eight rows, measured from the opening marker of each pass.

| Schedule | Last reader exit | Exchange 1 marker | Exchange 4 marker | Exchange 8 marker | End |
|---|---:|---:|---:|---:|---:|
| Captured edges | 49.74 | 50.16 | 50.29 | 50.35 | 55.65 |
| Completion edges | 49.86 | 50.35 | 50.46 | 50.55 | 56.00 |
| Chain | 49.73 | 50.31 | 50.39 | 50.47 | 54.68 |
| Chain with head start | 49.75 | 0.02 | 0.28 | 50.53 | 54.57 |

The first exchange could be ready to launch within 36 µs and
its completion marker could still occur more than 50 ms into the
pass. Changing the edges had little effect. At one row with the head
start the fourth and eighth markers appeared at 0.19 and 18.36 ms.
Each marker is itself a scheduled kernel. To isolate the mechanism
one must also check when the transport kernels actually ran.

### Separate kernel admission from network latency

Read the bus cell's entry, staging, peer-zero arrival and completion
timestamps on the device after the exchange. Entry records block zero after its dependency wait and generation
load. Staging and completion take the latest block. Keep the marker
after the exchange as a fifth timestamp. Check the timestamps against the
opening and closing markers of the same pass. Compare a real 192-block
reader against 192, 48 or one block executing the same kernel with
the memory loop replaced by a timed sleep. The sleep lasts 18 ms at
one row and 48 ms at eight. Keep the registers allocated in the sleep
arm. One block per SM keeps the register pressure of at least one
reader on each SM without the competing weight loads.

The original first exchange launches a block of 512 threads using
122 registers per thread. The reader uses 128 threads and 38 registers.
Even before allocation rounding the two blocks need 67,328 registers.
A GB10 SM has 65,536. In a second build, change just the single-run
flag gather specialization to 256 threads, leaving the reduction,
message, handoff and reader unchanged. It still used 122 registers per
thread. A 256-thread gather and four reader blocks together request
50,688 registers before rounding.

These are pooled median times in ms from the opening marker at eight
rows. Each timestamp has 752 observations across the four ranks.

| Reader | Gather threads | First entry | Staged | Peer zero | Done |
|---|---:|---:|---:|---:|---:|
| Real reads | 512 | 49.616 | 49.621 | 50.162 | 50.168 |
| Sleep on 192 blocks | 512 | 48.002 | 48.004 | 48.014 | 48.017 |
| Sleep on 48 blocks | 512 | 48.002 | 48.004 | 48.013 | 48.017 |
| Sleep on one block | 512 | 0.011 | 0.012 | 0.021 | 0.025 |
| Real reads | 256 | 0.048 | 0.063 | 0.102 | 0.115 |
| Sleep on 192 blocks | 256 | 0.012 | 0.014 | 0.027 | 0.031 |
| Sleep on 48 blocks | 256 | 0.012 | 0.015 | 0.027 | 0.030 |
| Sleep on one block | 256 | 0.011 | 0.014 | 0.026 | 0.029 |

With 512 threads almost the entire delay preceded the gather entry
timestamp. With 256 threads, the median final exchange marker moved
from 55.82 ms to 19.12 ms while the last reader block moved from
49.62 ms to 50.27 ms. There is still contention once both are running.
The 36.7 ms shift in median exchange completion includes time when
the reader was still busy. The full replay became 5.46 ms faster on
the position-weighted measure below.

For a pass cost, take medians by position and then average positions
and ranks, as in the persistent grid test. Both binaries passed the
same cold response checks, 504,576 contribution checks and 2,018,304
delivery checks apiece. Ranks agreed on hashes and operations with
zero swap. The source and binary SHA-256 prefixes were
`a54674479e015293` / `c31e22dbe8d4a42f` and
`b2b99f150b76bff2` / `5d4c3e584073b3e6`.

| Rows | Matrix GB | 512 threads, ms | 256 threads, ms | Matrix GB/s per GPU |
|---:|---:|---:|---:|---:|
| 1 | 4.3693 | 22.016 | 18.370 | 198.5 → 237.9 |
| 8 | 11.3885 | 52.981 | 47.526 | 215.0 → 239.6 |

This shows that the address stream and the distributed transfers
can run together at the streaming calibration rate. The future routes
and messages were already known. A live forward has to produce them
and also uses many short grids in place of the persistent reader.

### Reproduce the register limit on one GPU

The [standalone diagnostic](../tools/hy41/dispatch_overlap.cu)
needs a GB10 with at least 4 GiB free plus runtime space. It does
not load a checkpoint or use the network.

```bash
nvcc -std=c++20 -O3 -arch=sm_121a tools/hy41/dispatch_overlap.cu -o /tmp/hy41-dispatch
/tmp/hy41-dispatch
```

The first lines report the hardware limits and compiled register,
local and shared memory use. Check these for each build. The worker
launches 192 blocks and either sleeps or reads 4 GiB. A separate
chain runs 217 one-block kernels. Vary the block size and number of
live values independently, add or remove a system fence, and divide
the worker into one or sixteen launches. Strategy 0 uses independent
branches of a graph. Strategy 1 starts the worker after the first
small kernel. Strategy 2 uses separate graphs on nonblocking streams.
Times are in ms relative to the earliest recorded entry. The final
column counts completions before the last worker exit.

On GB10, source `e132d560bbfa70a1`, executable `8e61c7a8f1305026`,
the worker used 38 registers and the two probes used 14 and 120
with zero local and shared bytes. Each of the 96 configurations
ran one warmup and five timed iterations. For a single worker grid,
independent branches and a system fence, these are the medians.

| Worker | Registers | Threads | First entry, ms | Chain end, ms | Completions before exit |
|---|---:|---:|---:|---:|---:|
| Sleep | 14 | 512 | <0.001 | 2.72 | 217 |
| Sleep | 120 | 512 | 18.000 | 20.75 | 0 |
| Sleep | 120 | 256 | <0.001 | 2.75 | 217 |
| Read | 14 | 512 | <0.001 | 8.50 | 217 |
| Read | 120 | 512 | 18.075 | 20.83 | 4 |
| Read | 120 | 256 | <0.001 | 5.47 | 217 |

The sleep controls reproduce the wait with no weight traffic.
Halving the block size in the same compiled kernel or freeing
registers at the original block size independently restored progress.

### Check the live model before changing transport

Keep the original application and the normal number of bus cells.
Clone both graph parities for one and eight clients. Replace the
kernel and block dimension of all 128 single-run flag gathers per
pass. Retain the message partition, sampler and dependency edges.
Use plain greedy decode and the code prompts above with a 40 ms
admission window for the diagnostic. Rotate the four sizes in
blocks of four runs so each size occurs once per block and once
at each position within a block. Compare total decode tokens over
total engine decode time per size. Each one-client run has 99 steps
and each eight-client run has 47.

All 144 replies, cold prompt counts, steps and active rows matched
the release control. Every rank recorded the expected schedule,
identical operations, matching executable and zero process swap.
The source and executable were `8c45bd893d394261` and
`3bfcaf425fde8b0e`.

| Gather threads | One client, decode tok/s | Eight clients, decode tok/s |
|---:|---:|---:|
| 512 | 37.704 | 132.838 |
| 256 | 37.580 | 132.908 |
| 128 | 37.556 | 131.849 |
| 384 | 37.552 | 132.850 |

At one client every paired comparison favored 512 threads. At eight,
the paired changes with 256 threads ranged from −0.06% to +0.28%.
The production graph has no persistent grid occupying all 48 SMs
during its gathers. The diagnostic recovered several milliseconds
in a different schedule and gave no corresponding benefit in live
inference. Keep the existing transport.

## Rescheduling all fixed weight prefetches

The live graph has 367 weight prefetches in a single side stream.
They read 1,124,556,800 bytes per GPU per pass. There are 161
dependencies from the main graph into that stream and a single
join back. The forward pass can reach a consumer before a prefetch
has finished. Each prefetch reads immutable data so this is safe.

Reuse the [live comparison](#check-the-live-model-before-changing-transport)
with four schedules per boot. Run a second boot per binary with the
same order. This time collect 1 ms counters on all ranks for the
middle eight runs per width. That leaves two unprofiled controls
per schedule, one before and one after profiling. Compare the same
steps and replies and check the recorded sequence on every rank.
Keep binary, swap and operation checks for each boot. Both diagnostics
linked the same release objects. The checkout
had advanced to `a629f38ec83f` with documentation changes only.
The first pair used source and binary SHA-256 prefixes `58e9f706a8af3a29` and
`20a96f33e53ed97d`.

### Keep a reader resident

Remove all 367 prefetch nodes. Place a progress counter update at
each of the 161 forks, in order. Start one 16-block reader with
256 threads per block on the first update. Each block follows the
counter and issues the same reads over the same range list. Test
both waiting for each window and admitting the next one early.
Check completion counters and a bounded wait in each reader. In
a third arm, launch a separate grid at each fork to read all its
ranges together. Neither the resident grid nor the grouped grids
issue any network operations. Keep the same final join.

No block timed out. In the first boot the readers starting one
window early observed the current window's signal still pending
in 99.38% of block-window pairs at both widths. The first window
cannot start early, so the maximum possible fraction is 160/161.
The schedule achieved its intended lead.

The decode rates below are from the first boot. Miss volume in
decimal GB per step per GPU is from the second boot. Both compare
the same 99 or 47 positions. The four ranks completed all 144
responses per boot with zero cached tokens, matching outputs,
identical operation streams and zero swap.

| Schedule | One client, tok/s | Eight clients, tok/s | One client, miss GB | Eight clients, miss GB |
|---|---:|---:|---:|---:|
| Original | 38.36 | 133.77 | 4.497 | 11.641 |
| Resident | 38.44 | 129.12 | 4.497 | 11.649 |
| Resident one window early | 35.71 | 124.57 | 5.180 | 12.462 |
| One grid per window | 38.54 | 133.90 | 4.481 | 11.650 |

At one client the early schedule raised the profiled read-miss
rate from 154.9 to 167.8 GB/s. The paired estimate rose from
169.3 to 182.2 GB/s. Engine decode in the bracketing controls fell
from 37.64 to 35.17 tokens/s. The extra 683 MB of misses per GPU
per step made a higher bandwidth number a worse serving result.
At eight clients the resident schedule without the lead lost
3.6% in the bracketing controls despite nearly identical miss
volume. Keeping blocks resident changes the resources available
to the live work.

### Change the distribution of reads across the whole model

A separate build matched all 367 prefetch base addresses to the
381 nodes in the fixed matrix inventory. Remove all prefetches,
or construct a chain with one window per fixed product node.
For an existing prefetch, start the window at its original fork.
For uncovered products go up two levels in the graph, choosing
the latest non-prefetch predecessor in topological order at each
level. Limit each product to the first 12 MiB, half the L2 capacity.
This gives 2,104,762,368 bytes per rank. Use this budget in one arm.
In another, prorate the capped sizes to the exact 1,124,556,800
bytes of the original schedule. Only the read-ahead work changes.
Every product still computes all of its outputs.

The source and binary prefixes were `571ef809748b0eb2` and
`58e32ff3ce2d5ff9`. Both boots passed the same checks.
As above the rates come from
the unprofiled boot. Miss volumes are per pass from the second boot.

| Schedule | One client, tok/s | Eight clients, tok/s | One client, miss GB | Eight clients, miss GB |
|---|---:|---:|---:|---:|
| Original | 37.68 | 132.79 | 4.499 | 11.648 |
| No prefetch | 35.46 | 129.07 | 4.482 | 11.639 |
| Redistribute 1.125 GB | 37.88 | 132.21 | 4.471 | 11.671 |
| Distribute 2.105 GB | 37.74 | 132.46 | 4.508 | 11.695 |

Removing prefetch reduced total L2 reads from 7.240 to 4.975 GB
at one client while barely changing L2 misses. The bracketing
controls slowed from 26.35 to 28.07 ms. Almost the same number
of bytes still had to reach the GPU through L2. The larger prefetch
budget also had little effect on throughput. At eight clients the
larger budget raised L2 reads from 17.45 to 19.40 GB and changed
the paired estimate from 194.21 to 194.29 GB/s. All four paired
eight-client comparisons for the equal-budget redistribution were
slower than the original. Keep the existing windows.

## Trace a complete decode step

The [trace binary](../tools/hy41/phase_trace.cu) runs the ordinary
plain graph, including sampling and all 217 exchanges. It records
the GPU clock just before and after launch execution. The final
kernel saves the entry and completion timestamps of all exchanges
before the next use of their generation cells. It takes the last
block completion when there is one record per block. Text formatting
happens during shutdown.

### Run the trace

Use a dedicated four-node fabric and cold code requests. Before
launching the server, build the diagnostic and the [CUPTI collector](#separate-request-width-from-prompt-mix).
The collector accepts the duration in milliseconds followed by an
optional sampling period in microseconds, default 1,000. Use the
[local replay setup](#replaying-a-live-tp4-step) to create a fresh
diagnostic config and set the environment. For this trace replace
the engine update in that example with the following line.

```python
engine.update(mtp=False, kv_capacity=262144, admission_gather_ms=40)
```

Build and start the diagnostic. Use this exact workload, with no
other requests or warmups. The trace expects two runs of each width.

```bash
cmake --build build-hy-release --target hy41_phase_trace -j6
args=(--config "$work/diagnostic.json" --log-dir "$work/log"
      --bin "$PWD/build-hy-release/hy41_phase_trace")
scripts/dgpp-cluster up "${args[@]}"
function hy41_trace_pair() {
    local prefix=$1 c n
    for c in 1 8; do
        n=100
        if [[ $c == 8 ]]; then n=48; fi
        python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 --repeat 1 \
          --concurrency "$c" --max-tokens "$n" --json-out "$work/log/$prefix$c.json"
    done
}
hy41_trace_pair free
# Start one collector on each GPU. Wait for all four start messages.
# Example on each node, with a rank-specific local output path
# "$work/collect_l2" 20000 10 > "$work/rank$rank.raw"
hy41_trace_pair pm
# Wait for successful collector exits. Gather the four files in rank order.
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/phase_report.py --stream-gbps 234 "$work/log" \
  "$work/rank0.raw" "$work/rank1.raw" "$work/rank2.raw" "$work/rank3.raw"
```

Check the binary and process swap on all ranks before and after
each run. The [report](../tools/hy41/phase_report.py) checks the
four operation streams, parity layouts, response identity, cold
prompts, steps, active rows, timestamps and counter coverage. Use
the streaming rate measured on the machine under test. The
example uses decimal GB/s.

### Match GPU and counter time

For each burst the binary brackets a device timestamp with two
wall clock samples twelve times. Intersect those bounds for an
initial offset. Emit a calibration train before the first graph
and after the last graph. Each train contains eight reads of
64 MiB separated by increasing idle intervals. Fit the offset
independently at either end using only the measured contrast between
the reads and the previous 200 µs. Interpolate between those offsets.
On rank zero the estimated correction changed by 34 µs over the
eight-client burst in the 10 µs trace. A fixed offset would have
misplaced multiple samples near its end.

Use the preceding end time for small counter timestamp discontinuities
and preserve every sector count. Reject adjustments above 2 µs or
one fifth of a sample, aggregate adjustments above 0.1% of the file,
or any measured sample longer than 50 µs. The 10 µs capture required
471–997 ns of total absolute adjustment per rank across the entire
file. Split a sample spanning two phases in proportion to its time
in each. Repeat with the boundaries shifted by ±5 µs. The shift measures
sensitivity to alignment. It does not give a confidence interval.

Exclude the first and last launches and measure complete intervals
between consecutive remaining starts. This leaves 96 of 99 steps
at one client and 44 of 47 at eight. Include the time between the end
of one graph and the start of the next. The pulse trains and requests
containing them are unsuitable for serving-rate measurements.

### Account for the difference from streaming

Both traces ran on base `a629f38ec83f`. The 20 µs diagnostic used
source manifest and executable SHA-256 prefixes `ffeb760ee89440ef`
and `198742ed5635d386`. The 10 µs build used `f42d0b588fc4d2a2`
and `b2f6051dfcc68569`, with collector `23a564d5d53dd672`.
Both passed all four rank checks. All cold responses matched each
other and the plain release controls.

At 10 µs the directly profiled L2 read-miss rate over the interior
intervals was 157.5 GB/s per GPU at one client and 181.4 at eight.
The paired estimates using the same positions in the unprofiled
trace were 168.3 and 194.2 GB/s. For each interval subtract the
time to read its measured misses at 234 GB/s from the corresponding
unprofiled duration. These differences add to the overall estimate.

| Interval | 1 client, ms | Difference, ms | 8 clients, ms | Difference, ms | 8 clients, profiled ms below 117 GB/s |
|---|---:|---:|---:|---:|---:|
| All model exchanges | 3.884 | 1.632 | 5.102 | 2.194 | 5.527 |
| Attention after the low projection gather | 6.967 | 1.475 | 7.790 | 1.975 | 1.640 |
| Work leading to the next low projection gather | 2.155 | 0.710 | 2.331 | 0.797 | 0.590 |
| Feed-forward input | 2.262 | 1.133 | 2.003 | 1.493 | 1.874 |
| Routed experts | 8.706 | 1.225 | 40.280 | 2.210 | 2.617 |
| Feed-forward output | 1.050 | 0.775 | 1.152 | 0.961 | 0.950 |
| Start, other layers, head and sampler | 1.345 | 0.319 | 1.486 | 0.452 | 0.536 |
| Between graphs | 0.182 | 0.182 | 0.177 | 0.177 | 0.107 |
| Total | 26.551 | 7.450 | 60.322 | 10.259 | 13.842 |

Use the signed message sizes to locate each phase. Negative sizes
are gathers. After the first dense layer, a low projection gather
is followed by the attention reduction, feed-forward input gather,
latent reduction and feed-forward output gather. The expert interval
starts at the end of the input gather and stops at entry to the
latent reduction. Keep Engram messages separate. Exchange intervals
include concurrent prefetch and math. Bytes read during an exchange
may be consumed later. A small difference for a consumer can reflect
work already paid for by a producer. These rows partition time.
They do not predict the gain from removing any operation.

The coarser 20 µs trace gave 7.354 and 10.202 ms total differences
and 1.265 and 2.154 ms in the routed intervals. In the 10 µs trace
moving the boundaries by 5 µs in either direction changed the
eight-client exchange estimate by at most 0.21 ms. The larger
uncertainty is observer overhead. Profiling added 4.26 ms to the
eight-client step, including 3.03 ms inside the exchanges. Combining
profiled bytes with ordinary durations assumes that the short-term
distribution of reads stays similar. Only the times in each run and
the aggregate counters during profiling are direct observations.

The 10 and 20 µs captures put 21.4% and 21.7% of the eight-client
profiled interval below half the reference rate. That time accounts
for 11.25 of 14.52 ms and 10.82 of 14.77 ms of the respective
**profiled** differences. At one client the corresponding shares of
time are 31.3% and 31.5%. The fine samples expose short periods of
low traffic that the [millisecond sweep](#where-the-sampled-time-goes)
averages together with fast reads. The two workloads also use
different prompt sets.

The routed interval occupies 67% of an eight-client step and
accounts for about 22% of its estimated difference from streaming.
The two sides of the feed-forward block, low projections, attention
and exchanges together account for 7.42 ms. A replacement for the
routed kernels alone leaves most of the opportunity outside its
scope. A useful change to the layer schedule has to shorten the
complete forward and keep read misses per committed token in view.

## Let consumers proceed before delivery

The trace attributes time to each interval. To measure the effect
of a dependency, run the complete TP4 decode graph twice with the
same work and change which consumers must wait for the wire.
Record all 216 model messages at each position in a cold control.
Keep the sampler live. In the experimental graphs, check every
local contribution, supply the saved result to the model and run
the real exchanges in order into separate buffers. Require the
last exchange to finish before the sampler exchange. Check every
delivered BF16 word against the recording. For a gather, check only
the producing rank's quarter on send and all four quarters on receipt.
This procedure requires a known continuation and cannot serve new input.

The **original** graph gives a direct comparison with ordinary
execution. The **locked** graph includes the extra checks and buffer
traffic and keeps all consumer waits. The remaining variants differ
from locked in which waits they remove. The attention group contains
42 low projection gathers and 42 output reductions. Its complement
contains 132 messages, including the routed layers, Engram and dense
work. Grouping by operation instead gives 128 gathers and 88 reductions.

Use CUDA events around the full graph through sampling. Stage the
same recording before each timed launch and check the real deliveries
after the end event. Local checks are inside the interval. Run seven
variants twice per position in opposite orders, rotating the starting
variant with position. Exclude the first and last positions. Average
over both orders, four ranks and 97 or 45 interior positions. The
times below are developer diagnostics in ms per graph. They exclude
prefill, host submission and time between graphs.

Two builds on `a629f38ec83f` varied the producer side of the experiment.
The first sent saved contributions when their ordinary producers
finished. It also tested starting one message early and making the
whole ordered transport chain eligible at graph start. The second
copied the current producer's contribution into the send buffer during
the check and required that copy to finish before the transfer.
The source manifest and executable SHA-256 prefixes were
`5b9ec9c942fc4a9b` / `35dec4bf2f4bef90` and
`83816c7ba6579c99` / `b896a66befec0539`, respectively.
Each boot matched all 135 cold replies to the ordinary control with
drafting off. Each checked 1,513,728 local contributions and as many
deliveries across the four ranks with no mismatches. Binary hashes
and operation streams agreed and all ranks had zero process swap.

| Graph | Saved sends, 1 | Saved sends, 8 | Current sends, 1 | Current sends, 8 |
|---|---:|---:|---:|---:|
| Original | 26.399 | 60.718 | 26.373 | 60.408 |
| Locked | 27.193 | 61.995 | 27.313 | 61.744 |
| Release attention waits | 26.032 | 60.510 | 26.195 | 60.621 |
| Release other waits | 25.850 | 59.953 | 25.967 | 59.974 |
| Release all waits | 24.463 | 58.920 | 24.685 | 58.933 |
| Release all, start one send early | 24.491 | 60.271 | — | — |
| Release all, start chain immediately | 24.489 | 60.563 | — | — |
| Release gathers | — | — | 25.848 | 60.224 |
| Release reductions | — | — | 26.408 | 60.562 |

With current sends at eight clients, releasing all waits beat locked
at all 45 positions. The two sweep means improved by 2.75 and 2.87 ms.
The average improvement was 2.81 ms against locked and 1.48 ms against
original. The difference between those comparisons measures the cost
of the changed graph and its checks with the waits in place. With
saved sends, starting the chain immediately cost 1.64 ms compared with
starting each send after its producer, with all consumers released in
both cases. Earlier eligibility alone did not reproduce the improvement.

Neither experiment sets a limit on a different layer implementation.
They leave the local computation and most of its dependencies intact.
To test a replacement, keep the routed products, selected experts,
payload and transfers fixed. Vary how the projections, normalization
and residual operations around those products execute. Measure full
graph time and read misses per committed token against the original.

## Replace the layer boundaries

Measure what changes with the same prompt, token position and real TP4
transfers. Start with the plain code control above. At each model
exchange, record the local contribution and its delivery. Keep routing,
the 41 sets of selected experts, KV writes, the sampler and all 217
exchanges live. For the first experiment only, replace a group of
producers with reads from the same packed matrices. Supply saved
contributions for those producers. Check the other producers. A read
of the packed values omits row tables, escapes, activation loads and
instruction work, and may change caching. It preserves the nominal
matrix payload. It does not fix external memory traffic.

The first experiment read 1,929,756,672 bytes per GPU for attention
and 362,741,760 for the input and output projections surrounding the
routed experts. Replacing attention also skipped rotary and MLA work.
The comparisons below give reductions in **whole graph milliseconds**
relative to the corresponding locked control. Each used two sweeps in
opposite orders at 97 or 45 interior positions and a recording pass.
All 135 replies per experiment matched the plain server.

| Work replaced | 1 client | 8 clients |
|---|---:|---:|
| Attention with packed reads | 1.693 | 2.055 |
| Both sides of the routed block with packed reads | 1.142 | 1.413 |
| Both sets with packed reads | 2.771 | 3.491 |
| Both sets, grouping attention reads into one launch per layer | 2.548 | 3.077 |
| Live paired projections | 0.209 | 0.509 |
| Live fused residual update and normalization | 0.328 | 0.712 |
| Both live changes together | 0.682 | 1.173 |

For the last three rows all producers did the actual computation.
Check every BF16 local contribution before continuing. The combined
change beat its control at each position. In a second boot it saved
0.633 and 1.139 ms. Reading the gathered output directly increased
the savings to 0.684 and 1.187 ms. Combining the attention input
unpack with normalization in a separate variant lost 0.135 ms at
eight clients relative to the two live changes. Leave that unpack
alone. The three experiments used base `a629f38ec83f` with source
manifest / executable SHA-256 prefixes `6c8d3e7427d030bf` /
`bc7074f9a7579beb`, `a86255b63dd952da` / `5992eb0e9022e18d` and
`e320a9fb435294fa` / `44d9ee74861bd0ea`. Check the change on the
ordinary server separately. The checks themselves affect scheduling.

### Execute the new forward pass

* For one through 32 decode rows, including
  [verification batches](hy41_flash_plan.md#count-all-rows-in-a-verification-pass),
  a block per row updates the four residual streams and computes
  the next eight mixing coefficients, collapse and normalization
  while the values are still local. This applies at 79 boundaries.
  At 37 of them the source is the gathered
  feed-forward output in rank order. Address each 768-channel slice
  directly. Preserve the original BF16 rounding points, FP32 reduction
  order and standalone paths around Engram and the final readout.
* At each of the 41 routed layers with up to eight rows, assign the
  same eight channels to two or three warps in one block. On input
  write the latent projection and SwiGLU of the rounded gate and up
  products. On output add the rounded latent and shared products.
  Exchange the partner's result in 128 bytes of shared memory.
  Both kernels write straight into the
  local quarter of the gather. The conventional paths still handle
  larger batches and other layouts.
* Release the next dependent grid during the residual work. For up to
  eight rows the paired projections can fetch immutable weight tiles
  before waiting for the input. Access the activations only after the
  wait. The existing prefetch stream continues to run alongside the
  transfers.

The captured graph for one to eight plain decode rows went from 1,863
to 1,586 kernels, with all 217 exchanges retained. The first change
eliminates two launches per boundary and 37 output unpacks.
The second eliminates two more launches per routed layer.
The projection tests compare against the unsplit
products, including raw rows and exceptions. The hyper-connection
tests compare both layouts bit for bit and exercise fallback cases.

### Trace the changed graph

Repeat the [10 µs trace](#trace-a-complete-decode-step) on this path
with source and binary prefixes `78fd9370f6c7f6c1` and
`d7e233516e0b2717`. The graph intervals include any work overlapping
each exchange. The last two columns subtract measured L2 read misses
divided by 234 GB/s from the new unprofiled time. All values are ms
per step except the row labels.

| Interval | Before, 1 | After, 1 | Before, 8 | After, 8 | Difference from streaming, 1 | Difference from streaming, 8 |
|---|---:|---:|---:|---:|---:|---:|
| Exchanges | 3.884 | 3.960 | 5.102 | 5.069 | 1.514 | 2.077 |
| Attention | 6.967 | 7.080 | 7.790 | 7.988 | 1.508 | 1.972 |
| Before low projection gather | 2.155 | 1.695 | 2.331 | 1.876 | 0.503 | 0.597 |
| Feed-forward input | 2.262 | 1.830 | 2.003 | 1.477 | 0.732 | 0.973 |
| Experts | 8.706 | 8.718 | 40.280 | 40.430 | 1.231 | 2.368 |
| Feed-forward output | 1.050 | 0.871 | 1.152 | 0.948 | 0.591 | 0.762 |
| Remaining work and time between graphs | 1.527 | 1.580 | 1.663 | 1.652 | 0.554 | 0.617 |
| Total | 26.551 | 25.734 | 60.322 | 59.440 | 6.632 | 9.366 |

At eight clients the three intervals containing the changed kernels
fell by 1.185 ms in total. The complete step improved by 0.882 ms.
The new trace measured 4.470 and 11.717 GB per GPU per step. Taking
the counters added 2.064 and 4.388 ms, mostly during exchanges. The
remaining expert interval accounts for about a quarter of the
estimated difference at eight clients. The trace alone cannot tell
how much time another redesign could save.

### Test interacting causes on the same positions

Build the [layer replay](../tools/hy41/layer_replay.cu) against the
changed forward pass. Use a private endpoint. The diagnostic reuses
recorded answers and accepts only this fixed sequence of bursts. Prepare
a fresh directory and a copy of the example configuration as in the
[graph replay](#replaying-a-live-tp4-step). Remove the `mtp_*` options,
set `mtp` to false, keep `kv_capacity` at 262144 and set
`admission_gather_ms` to 120 for the staggered replay clients. Run the
ordinary server with drafting off first, with no warmups or other load.
Save one code burst at each width as the reference. Stop each world
before starting the next and check swaps, hashes and operation streams.

```bash
cmake --build build-hy-release --target dgpp_serve_app hy41_layer_replay -j6
export DGPP_HTTP_BIND=127.0.0.1 DGPP_HTTP_PORT=18741 DGPP_NO_SWAP=1
mkdir "$work/control"
args=(--config "$work/diagnostic.json" --log-dir "$work/baseline"
      --bin "$PWD/build-hy-release/dgpp-serve")
scripts/dgpp-cluster up "${args[@]}"
for c in 1 8; do
  n=100
  if [[ $c == 8 ]]; then n=48; fi
  python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 --repeat 1 \
    --concurrency "$c" --max-tokens "$n" --json-out "$work/control/free$c.json"
done
scripts/dgpp-cluster down "${args[@]}"
args=(--config "$work/diagnostic.json" --log-dir "$work/log"
      --bin "$PWD/build-hy-release/hy41_layer_replay")
scripts/dgpp-cluster up "${args[@]}"
python3 tools/hy41/layer_report.py "$work/log" --collect
scripts/dgpp-cluster down "${args[@]}"
python3 tools/hy41/layer_report.py "$work/log" --reference "$work/control"
```

The first burst records contributions and deliveries. Repeat the
original graph and all eight combinations of the following changes
twice. The **locked** combination makes none of the changes and
retains the extra checks, separate receive buffers and consumer waits.

* **Fixed** substitutes packed reads at 334 sites for the attention
  and feed-forward products described above. Keep the short-context
  condition on the indexed query and check it on the recording.
* **Experts** substitutes reads of the packed matrices chosen by the
  current router for the 82 expert products and omits the 41 ordered
  sums. Both substitutions use recorded sends for the skipped producers
  and omit those local comparisons. They retain the actual exchanges.
* **Release** supplies the recorded answer to the consumers immediately
  while the transfers still run in order. Keep the final dependency
  into the sampler. For every combination, compare each live send
  and the complete result delivered by the wire to the recording.

Time each graph from launch through sampling with device events.
Staging and final delivery checks lie outside the interval. Reverse
the second sweep at every position. Increase the rotation by the
position number at each step so that every graph follows each of
the nine graphs once per nine positions. Drop the first and last
positions and any incomplete cycle. Average over the two sweeps
and four ranks at 90 or 45 matched positions. Verify all positions,
including those omitted from the timing.

The first run used a constant rotation. At eight clients the original
graph averaged 63.352 ms against 62.212 for locked. Each variant had
exactly one predecessor. That comparison cannot separate the two.
The balanced run below changed the sign of the difference, with the
original faster by 1.47 ms in one sweep and 1.12 in the other. The
build and boot also changed, so the reversal alone does not identify
the cause. Use the balanced comparison for the effects within the
diagnostic. Use ordinary serving runs for deployment decisions.

| Graph | 1 client, ms | Saved vs locked, ms | 8 clients, ms | Saved vs locked, ms |
|---|---:|---:|---:|---:|
| Original | 26.340 | 0.678 | 61.432 | 1.293 |
| Locked | 27.018 | 0 | 62.724 | 0 |
| Fixed | 24.669 | 2.349 | 59.983 | 2.741 |
| Experts | 25.857 | 1.161 | 58.960 | 3.764 |
| Fixed + Experts | 23.992 | 3.027 | 56.757 | 5.967 |
| Release | 24.376 | 2.643 | 60.570 | 2.155 |
| Fixed + Release | 22.604 | 4.415 | 58.424 | 4.300 |
| Experts + Release | 23.101 | 3.917 | 55.993 | 6.731 |
| All three | 21.678 | 5.341 | 54.280 | 8.444 |

At eight clients replacing both sets of products saved 0.54 ms
less than adding the separate effects. Releasing waits after the
expert substitution saved 2.97 ms, compared with 2.15 ms before
it. At one client the single largest effect was releasing waits.
Using all three substitutions beat locked at every measured position.
All three together still cost 21.68 and 54.28 ms per graph. They
leave routing, hyper-connections, real transport and the replay
overheads in place. These effects cannot be subtracted directly
from the serving time or interpreted as independent gains.

The constant and balanced builds used base `a629f38ec83f` with
source / executable prefixes `9d4a292b19943064` / `c2f647cceb077c35`
and `aa8db25b07e5f426` / `29185b67bbdc3958`. Each matched all 171
cold replies and 2,018,304 checked deliveries. All four rank binary
hashes agreed, every process had zero swap and the operation streams
matched on every boot.

### Start live consumers during a transfer

Separate the advantage of using a saved activation from the advantage
of starting independent work on an ordinary graph. For the second
test clone the serving graph for both parities. Each clone computes
every activation and uses the live exchange result. Vary the bus
kernel's programmatic release after its staging stores, the preamble
of the following residual kernel, and the 82 side-stream reads of
the two output matrices per routed layer. In the preamble issue one
L2 prefetch per 128-byte line of the 384 KiB FP32 coefficient matrix,
distributing the lines over the entire batch. Keep the wait before
every mutable input read. The output products already preload the
first packed weight block before their wait.

On `a629f38ec83f` the diagnostic used source manifest and binary
prefixes `4cc77a75758105c0` and `224417f05708df47`. Use the same
two code bursts and staggered admissions as above. Rotate eight
variants, with one complete set of predecessors per eight positions,
then reverse the sweep. All 144 cold replies matched, with equal
operations and zero process swap on the four ranks. No recording,
saved answers or validation transfers ran inside these graphs.
Pair event durations by position and average the two orders and four
ranks before taking the median. Positive values mean ms saved over
the original. There were 96 and 40 complete interior positions.

| Eligible transfers | Preload coefficients | Separate output prefetch | 1 client | 8 clients |
|---|---|---|---:|---:|
| All 216 | No | Yes | 0.213 | 0.069 |
| 41 latent reductions | No | Yes | 0.114 | 0.018 |
| 79 before fused updates | No | Yes | 0.037 | 0.014 |
| 79 before fused updates | Yes | Yes | 0.153 | 0.148 |
| All 216 | Yes | Yes | 0.338 | 0.190 |
| 41 latent reductions | No | No | 0.022 | −0.084 |
| All 216 | Yes | No | 0.240 | 0.154 |

The fastest combination won at 92 of 96 and 32 of 40 positions.
At one client it saved 0.503 ms on average. In two original launches
the difference between rank event durations reached 11.15 and
33.38 ms, both on a single sweep. The four rank medians showed
savings of 0.331–0.336 ms. The [report](../tools/hy41/layer_report.py)
includes the rank spread and range of paired medians to expose
this effect. The events alone do not locate the cause of a rank
starting late.

A serving kernel can issue independent loads here. It must still
wait to multiply by the actual input. This explains the limited
scope of this schedule compared with supplying every consumer its
future answer. Retain the separate output prefetch. Test releases
in serving only for the 79 fused updates and 41 paired output
projections whose preambles use the time. The other consumers
would occupy GPU resources waiting for their inputs.

## Locate waits on the four ranks

Preserve the deployment's `write` transport for this trace. Switching
to `flag` to get per-peer timestamps also disabled the quarter gathers
and changed the number of collectives from 217 to 89. At one client
that build delivered 29.40 decode tokens/s and at eight it delivered
119.31. That comparison includes changes to the matrix products.

Build the [dependency trace](../tools/hy41/dependency_trace.hpp)
and [route replay](../tools/hy41/route_replay.cu) separately from the
ordinary server. Use the [two cold code bursts](#test-interacting-causes-on-the-same-positions)
with drafting off. Collect an ordinary reference first. Repeat the
same two commands for the trace, once at each width in order, writing
`free1.json` and `free8.json` into the trace log directory. Shut down
the trace world to flush its data before running the report.

```bash
cmake --build build-hy-release --target dgpp_serve_app hy41_dependency_trace hy41_route_replay -j6
python3 tools/hy41/dependency_report.py "$trace" --reference "$control"
```

Only the diagnostic target compiles the additional CPU timestamps
into the bus. The progress thread samples the local monotonic raw
clock on seeing the GPU's ready signal and after posting to each
peer and rail. The GPU records start, staging, receipt and completion.
For a gather, observe both rails of each peer on block zero. A small
reduction reports the last verified chunk per peer. A wider reduction
can expose just one barrier on block zero. In that case the report
cannot distinguish senders.

Use 64 ordered CPU/GPU handshakes at each calibration. Interpolate
the local clock offset between calibrations. The maximum observed
half-width of a calibration interval was 0.528 µs in the first boot.
For the mean post-to-observation interval, sum incoming observations
and subtract outgoing post completions on each rank, then average over
all four. Each directed edge occurs once on each side of this sum.
The clock origins cancel. This interval includes observation latency,
any verification up to the observation and work concurrent with the
transfer. It cannot give a one-way network latency for a specific peer.

The [report](../tools/hy41/dependency_report.py) checks 31,682
collectives per rank, including the sampler, against the 99 and 47
decode steps. It verifies generations, message order, coverage,
operation streams, cold requests and output parity. Drop the first
and last steps of each burst for timing. Separate the first gather
from the other 215 model exchanges and the final sampler. On base
`a629f38ec83f`, source manifest and binary prefixes `7e46869f14c1a670`
and `ee505c6d3f7bed5e`, the 215 exchanges took 4.004 and 5.020 ms
per step. Timings include overlapping computation.

| Mean µs per interior exchange | 1 client | 8 clients |
|---|---:|---:|
| Start through staging | 2.118 | 2.576 |
| Stage to progress thread ready | 2.187 | 2.888 |
| Ready to mean post completion | 0.750 | 0.815 |
| Mean post completion to mean receipt | 8.476 | 10.767 |
| Mean to last receipt | 2.376 | 1.891 |
| Last receipt through completion | 2.716 | 4.411 |
| Total | 18.624 | 23.348 |

### Isolate the first gather

At one client ranks 0 and 1 appeared to spend 420 and 400 µs in
the first gather. Ranks 2 and 3 spent only 42 and 41 µs there.
Time the gap from the **previous sampler's completion on the same
GPU** to see where those ranks were. The first two entered at
132 and 150 µs. The others entered at 506 and 507 µs. All four
finished at 548–552 µs. The late entry was delaying the entire
world before layer zero.

Instrument the scheduler journal's TCP receive between ticks and
connect those timestamps to consecutive GPU records. In a single
test executable, vary the socket's `SO_BUSY_POLL` setting and the
readiness probe independently while retaining the same 10 µs
timed waits on the CPU. All three peers select the same arm on each
active tick, using the triangular number of the tick modulo four.
There were 98 gaps at one client and 46 at eight. Each arm sees
different token positions. The table gives median waits per peer at
one client, then the median over positions of the three peers' mean
time from sampler completion through the first gather, all in µs.

| Socket budget | Probe | Rank 1 | Rank 2 | Rank 3 | Through gather, 1 | Through gather, 8 |
|---|---|---:|---:|---:|---:|---:|
| Off | poll(0) | 379.0 | 413.7 | 366.8 | 555.5 | 573.5 |
| Off | recv with peek | 374.4 | 405.2 | 364.8 | 550.5 | 581.8 |
| 10 µs | poll(0) | 377.1 | 406.2 | 367.0 | 552.4 | 582.0 |
| 10 µs | recv with peek | 13.8 | 17.9 | 19.6 | 166.4 | 187.7 |

Both changes were required on this fabric. The test used source and
binary prefixes `33f8c84e3e691473` and `e73f0cf9cc984046`. The serving
change applies to journal peers across models. On CPUs with timed
event waits the reader requests a 10 µs socket budget once. During
the first 500 µs of an expected tick, a nonblocking peek permits
receive processing without consuming journal bytes. If setup fails,
keep the zero-timeout poll. Idle peers and partial records retain the
blocking poll. The protocol, ordering and shutdown checks are unchanged.

### Test whether the slowest gather delays decode

At one client the small low-QKV gathers averaged 33.37 µs. Larger
feed-forward input gathers took 11.75 µs. Across gathers the two
rails of the same peer differed by only 0.138 µs on average, against
5.684 µs between the first and last observations. Test whether the
concurrent attention gate accounts for the long small gathers by
moving that work to either side in clones of the live graph.

On 96 paired positions in 16 cold repetitions, moving the gate after
the gather shortened the 41 routed layers' low-QKV gathers by a
total of 0.831 ms per step. The **complete graph** improved by just
0.046 ms on average and 0.029 ms at the median. Finishing the gate
before the gather shortened those gathers by 0.904 ms and slowed
the graph by 1.063 ms. Keep the overlap.

A second intervention assigned independent warps to each peer and
512-byte chunk, waiting on its own trailer and retaining the payload
checks. Restricting the change to the 86 larger gathers saved a
median 0.090 ms against the original 25.142 ms mean graph. Applying
it to all gathers saved 0.089 ms at the median. Keep the existing
transport. These tests used source and binary prefixes
`14fe85ffea730903` and `133e492956d5c6ed`. Every rank checked the
15,360 final BF16 words for every position.

In the trace of the updated serving code (source and binary prefixes
`06ce24d0eeb10189` and `ab2dfcd31061f21e`), one-client entry times
were 142, 144, 157 and 146 µs. All ranks completed the first gather
at 169–174 µs. At eight clients completion moved from 563–570 to
195–202 µs. The other 215 exchanges occupied 4.023 and 4.968 ms.
The change was concentrated at the first exchange.

## Read the selected experts while their inputs travel

The router and input projections can start from the same normalized
row. The selected expert weights become known once the router has
built the sorted tile list. Their addresses are independent of the
gathered latent values. Add a branch at that point and let the first
gate and up products start without waiting for this branch. Join it
at the down projection to protect the tile list against reuse.

Use the [route replay](../tools/hy41/route_replay.cu) with a cold
100-token request, then ordered 48-token requests at two, three
and four clients. Repeat each burst 16 times with the 120 ms window and
9 ms spacing as the layer replay. Save one ordinary burst per
width, with the same ordering, in the control directory first.

```bash
# While the route replay world is up
python3 tools/hy41/route_report.py "$log" --collect
# After shutdown
for c in 1 2 3 4; do
  python3 tools/hy41/route_report.py "$log" --reference "$control" --rows "$c"
done
```

Time through the sampler with CUDA events. The original arm omits the
new reader. The empty arm checks the routes and times a branch with
no weight reads. Compare with touching each selected expert every
64 KiB, issuing L2 hints for the first one, two or four selected
experts, and issuing demand loads for one or two. All three kinds
use 16 blocks of 256 threads. Check all final hidden and residual
words outside the events. In every instrumented arm verify the actual
ordered assignments, including which rows used a common expert, and
the sorted tile list for each layer. No saved values feed the model.

The first one-row experiment used source and binary prefixes
`28b0c197305f8a82` and `8c819add82f93ba4`. Across 96 matched
positions the original graph averaged 25.196 ms and the empty
branch 25.177 ms. Loading the first two selected experts took
24.852 ms. It beat the empty branch at 93 positions with average
savings of 0.330 and 0.320 ms on the two sweeps. At each layer
the gather lengthened from 11.88 to 14.82 µs, while the interval
from its end to the next reduction fell from 212.60 to 200.64 µs.
The reader started 4.59 µs into the gather and finished 19.79 µs
after it. A dependency from the reader to the gate would have
prevented most of this overlap.

A second boot used source and binary prefixes `8eb8256202314805`
and `3e2b1ba8a840b2f0`. At one row the same two-expert reader beat
the empty branch at 96 of 96 positions. The mean graph time fell
from 25.557 ms without the branch to 25.203 ms. At four rows the
64 assignments selected 16 to 64 distinct experts per layer, averaging
47.98. The corresponding times fell from 41.506 to 41.070 ms.
The empty branch had a 9.655 ms outlier in rank spread at four
rows. The two-expert reader beat that control on both sweeps and
at all 40 positions, with a median improvement of 0.425 ms.

Use `--rows` with `--collect` to test individual widths. A third boot
with prefixes `a85f80371f2562e0` and `cdde89a7ba640203` tested two
and three rows. At two, 32 assignments selected 27.98 distinct
experts on average. At three, 48 selected 37.53. Mean graph time
fell from 31.153 to 30.783 ms and from 36.242 to 35.840 ms. The
reader beat the empty branch at 38 and 37 of 40 positions.
Touching a small subset of every expert's lines instead slowed
the graph by 0.439, 0.720 and 0.941 ms at two to four rows.

Use the two-expert demand loads for one to four rows of the TP4
packed target with the light boundary reader and a window of at
least 3,538,944 bytes. Check the live tile count before accessing
the prefix. Padding may leave no live tiles. The new path adds
41 launches per eligible graph. The [local replay](../tools/hy41/graph_replay.cu)
removes them from the substitutions so dropping the experts really
omits their reads. The [pipeline replay](../tools/hy41/pipeline_replay.cu)
moves their join to publication when products run ahead of routing.
These products can read their weights before the live reader.

## Measure the cost of waiting for each group of exchanges

Use the [layer replay](../tools/hy41/layer_replay.cu) compiled for
one client and six groups of waits. Repeat one identical cold
100-token burst 31 times. Start a private TP4 diagnostic world
with drafting disabled and the usual write transport. Use a fresh
log directory. As in the [earlier release experiment](#let-consumers-proceed-before-delivery),
this requires a known continuation and can only run this workload.

```bash
cmake --build build-hy-release --target hy41_wait_replay -j6
# With the diagnostic world running
python3 tools/hy41/layer_report.py "$log" --waits --collect
# After shutdown
python3 tools/hy41/layer_report.py "$log" --waits --reference "$control"
```

The first burst records contributions and results. Each subsequent
sweep includes the original graph and 14 alternatives. In those
alternatives all local products and all real transfers run. Send
the current contribution after checking it. Write the recorded
result into model storage and check each real delivery in a separate
buffer. The locked control keeps the wait for that delivery before
the consumer. The released control removes all 216 consumer waits
but still requires all transfers before sampling. Remove each group
alone, then remove every group except that one. This tests both the
effect of removing the group **first** and its effect **last**. Rotate
the order by the triangular number of the position, reverse the second
sweep and pair the four ranks over 90 complete interior positions.

The test on `a629f38ec83f` used source and binary prefixes
`7bbc90a489b9c1b4` and `eb005adf7f9ca8c0`. On the path with the
journal and reader changes, the original graph averaged 24.756 ms,
locked took 25.809 ms and released took 23.763 ms. Releasing all
waits saved 2.046 ms against locked and won at every paired position.
This measures the effect in the presence of the extra checks and
buffer copies. The difference from the original graph was 0.993 ms.
All 31 replies matched and all 2,395,008 delivery checks passed.

| Group | Count | Mean saved first, ms | First, wins / 90 | Mean saved last, ms | Median saved last, ms |
|---|---:|---:|---:|---:|---:|
| Low-QKV gather, including the first | 42 | 0.607 | 90 | 0.724 | 0.729 |
| Attention output reduction | 42 | 0.504 | 88 | 0.676 | 0.620 |
| Feed-forward input gather | 41 | 0.118 | 82 | 0.296 | 0.226 |
| Routed latent reduction | 41 | 0.262 | 83 | 0.392 | 0.398 |
| Feed-forward output gather | 41 | 0.213 | 87 | 0.388 | 0.323 |
| Remaining messages | 9 | 0.119 | 85 | 0.170 | 0.165 |

The two attention groups led in both contexts. With all other waits
present, the separate sweep improvements were 0.622 and 0.592 ms for
low-QKV and 0.507 and 0.502 ms for attention output. The sums of
the six first and six last effects are 1.823 and 2.646 ms. Neither
sum predicts the joint change. In particular, the 4.023 ms occupied
by the interior exchanges in the trace includes considerable work
that continues even if the consumer already has its input.

### Change both attention boundaries in live inference

Test three changes on the same one-row graph after identifying
the two most expensive groups. Run all eight combinations on
16 identical cold continuations. The control executes the original
graph, with the journal and route changes. Every combination still
uses the actual inputs. Validate all 15,360 hidden and residual
words at the end of each position on each rank. Pair the two
orders at 96 complete interior positions. Use positive values for
time saved over the control, which averaged 24.719 ms.

* In the fused path the normalization reads each query, latent and
  index channel directly from the four gathered contributions. Keep
  the same reduction order, rotation and cache stores. This removes
  42 unpack kernels.
* Read the packed high-query matrix after the owner computes its low
  projections. The query product still needs the normalized result
  of the gather. This read can overlap the gather and the gate.
* Read the router's 512 × 3,072 BF16 matrix after the attention
  output projection. Keep the existing reads of shared and latent
  input weights running independently. The actual router still
  consumes the updated residual.

| Fused | High query | Router | Mean saved, ms | Median saved, ms | Wins / 96 |
|---|---|---|---:|---:|---:|
| Yes | No | No | −0.014 | −0.023 | 39 |
| No | Yes | No | 0.060 | 0.116 | 86 |
| Yes | Yes | No | 0.052 | 0.075 | 80 |
| No | No | Yes | 0.057 | 0.067 | 73 |
| Yes | No | Yes | 0.028 | 0.053 | 73 |
| No | Yes | Yes | 0.207 | 0.201 | 89 |
| Yes | Yes | Yes | 0.113 | 0.170 | 90 |

The build used source and executable prefixes `5e71086edde8aa80`
and `7dfbacdde9e4b57b`. Both readers together shortened the span
from the second exchange through sampler entry by 0.207 and 0.216 ms
in the two sweeps, even though the accumulated time inside the
attention reductions grew by 0.255 ms. The fused normalization lost
time in all four pairwise comparisons. Keep the unpack operation.
Check both reads together with the existing serving streams and
compare the resulting miss volume and decode rate.

### Isolate the graph edges on the two readers

The first serving implementation reused the weight stream for the
query and the gate stream for the router. It delivered 40.41 plain
decode tokens/s at one client, down from 40.64. All four bursts
were slower than the slowest earlier burst. The two builds also
differed in how they handled more than one row. To isolate the
cause, take the actual one-row capture of the new build and change
only the two extra readers. The serving source and executable
prefixes were `4220680356e062f0` and `eea1c2ed452e4ff3`.

For the control, remove both readers and reconnect their previous
neighbors on the stream. For the independent variants, fork from
the low projection and the attention output respectively. Join
at the attention reduction and the feed-forward input gather.
Use ordinary CUDA completion edges for both ends, then repeat with
both edges changed to programmatic dependencies. The main path
retains early launch in both cases. The standard reader is the
existing 16-block light prefetch. A second implementation uses a
fixed pair of 16-byte loads per lane and a shared-memory sink.

Use the same 16 bursts, rotations, reversed order, four ranks and
bit checks as above. The diagnostic used prefixes `0d08fc31fbece52d`
and `ad47808f60268cf6`. Compare each arm to the control with
both readers removed. The interior column measures from the
second exchange to sampler entry, avoiding variation in the first
gather. Positive numbers mean time saved.

| Branches | Reader | Median graph, ms | Median interior, ms | Graph wins / 96 |
|---|---|---:|---:|---:|
| Reused streams | Empty | 0.008 | 0.006 | 53 |
| Reused streams | Standard | −0.066 | −0.075 | 25 |
| Reused streams | Fixed pair | 0.095 | 0.092 | 80 |
| Independent, completion | Standard | **0.266** | **0.265** | **92** |
| Independent, completion | Fixed pair | 0.175 | 0.173 | 87 |
| Independent, programmatic | Standard | 0.041 | 0.030 | 67 |
| Independent, programmatic | Fixed pair | −0.155 | −0.161 | 11 |

On independent branches the standard reader saved a mean 0.360
and 0.285 ms on successive sweeps with completion dependencies.
Programmatic edges gave 0.257 and −0.073 ms. This identifies an
effect of scheduling at fixed addresses, reader, input and output.
It does not distinguish the GPU's choice of which blocks to admit
from contention between the blocks it admits.

Remove the per-step instrumentation and install just the independent
completion schedule at graph instantiation. With source and binary
prefixes `d1f0b5083aa49461` and `4f4b31df2dc020d0`, four bursts
delivered 40.84–40.89 decode tokens/s at one client, averaging
40.85. Eight clients averaged 136.68. Only the one-row graph
received the new edges.

[BoundaryRead](../src/models/hy41/overlap.hpp) now records each
independent branch directly at capture. Copy the current dependency,
launch the light read and restore the dependency so the next kernel
can run concurrently. Add the read to the main dependencies only at
the designated join. The capture supplies the exact CUDA node handles
to the [edge pass](../src/engine/graph_pdl.hpp). Clear the list
before the next capture. Other models keep the default policy.
With one row, count 1,993 programmatic edges out of 2,159 on the
plain graph on all four ranks. The 166 exceptions are the two
sides of the 42 query and 41 router reads. The log field `plain`
lists only unrecognized kernel names, so check the counts. The
[kernel test](../tests/cuda/hy41_kernels_test.cu) executes a graph
with overlapping reads and checks the endpoints and edge kinds
of the main path and both branches.

### Recheck expert computation and scheduling

Repeat both replays on the same one-row continuation after changing
the branches. The source prefix was `10a90b577418f593`, with
`49bdaeeff6462806` for the local replay and `5ce5a47f5d9f8da1`
for the pipeline. Both boots matched the release replies. The local
replay checked 49 positions on each GPU. Replacing the routed
products with packed reads of the same tiles shortened the local
graph by median amounts of 1.011, 1.347, 1.504 and 1.354 ms across
the four ranks. Subtracting two local graph times estimates the
incremental cost of a reader. The resulting 241–244 GB/s measures
requested packed payload, including cache hits.

The [pipeline replay](../tools/hy41/pipeline_replay.cu) used the
actual products with advance knowledge of the inputs and checked
the resulting local sums. Over eleven bursts of 99 steps, starting
every layer's experts as soon as possible saved a median 0.434 ms
inside the second-exchange-to-sampler interval but **cost 0.136 ms**
over the full graph. Pacing each start behind the exchange five
positions before its latent sum saved 0.579 ms over the full graph.
Starting after the attention sum saved 0.139 ms but changed sign
between sweeps. Omitting the products entirely saved 8.203 ms.
Only the original path has its inputs at the time a live deployment
gets them. Compare the small change from moving the products with
the much larger change from skipping them when deciding how much
expert work could be hidden behind other layers.

## Trace the deployed speculative graph

One request often verifies four target rows. It then generates all
three proposals for the next step, even if the previous verification
used fewer than four rows. Use the shipped TP4 template and build
the [speculative trace](../tools/hy41/spec_trace.cu) and the
[branch experiment](../tools/hy41/spec_branches.cuh) separately
from the release executable.

```bash
cmake --build build-hy-release --target hy41_spec_trace hy41_spec_replay -j6
```

Use a separate four-rank boot for each executable. Start with an
ordinary release reference with the same configuration. Use the
[cluster launch and shutdown procedure](#replaying-a-live-tp4-step)
with the shipped example, leaving MTP and adaptive scheduling enabled.
For the release collect just the last two requests below. For the
two diagnostics run all three commands in the given order. Do not
include any other decoding in the trace. The recorder holds up to
4,096 decode launches. The length of a burst in steps depends on
the accepted drafts.

```bash
function hy41_code_burst() {
    python3 scripts/timed_load.py 127.0.0.1 18741 --classes code --warm 0 \
        --repeat "$1" --concurrency "$2" --max-tokens "$3" --json-out "$log/$4.json"
}
hy41_code_burst 28 1 100 repeated1
hy41_code_burst 1 1 100 free1
hy41_code_burst 1 8 48 free8
# After shutdown, run once for each diagnostic directory
python3 tools/hy41/spec_report.py "$trace" --reference "$release" \
    --files repeated1.json free1.json free8.json
python3 tools/hy41/spec_report.py "$replay" --reference "$release" --replay \
    --files repeated1.json free1.json free8.json
```

To pair a scalar profile with an ordinary trace, run the two short
bursts once more with the counters enabled **between** the free1 and
free8 requests. The resulting order is free1, pm1, pm8, free8.
The report excludes these instrumented bursts from phase timing.

```bash
python3 tools/hy41/spec_report.py "$trace" --reference "$release" \
    --files repeated1.json free1.json pm1.json pm8.json free8.json --profiled pm1.json pm8.json
```

The recorder keeps the GPU start, final block completion and signed
width of every exchange. It also reads the scalar request cursor at
graph entry and exit. The [report](../tools/hy41/spec_report.py)
checks identical operation streams, matching captures and all
ordered step identities on the four ranks. It matches the cold
prompts and replies against the release, reconstructs scalar attempts
and accepts by position, then checks them against the engine.
Subtract timestamps on the same GPU before averaging across ranks.
Keep intervals between launches inside a burst. The trace excludes
the separate prefill sampler. Use the ordinary release for throughput.

| Exchange indices, starting at zero | Role |
|---|---|
| 0–215 | Target model at the actual packed verification width |
| 216 | Target verification and sampling |
| 217 | Draft input fusion |
| 218–232 | Five DFly blocks with a low projection gather and two reductions each |
| 233–238 | Three correction gathers and three global winner reductions |

The interval after the last draft block includes the vocabulary
projection and preparation of the first correction. The last two
corrections depend on the preceding global winners. Measure the
whole graph through publication. For the older plain trace,
`phase_report.py --detail` splits the exchanges by role and
separates indexed and sliding attention using the presence of the
128-channel token key.

### Isolate the reads at the depths in use

The first experiment took the deployed graph after the one-row
change. Fork ordinary completion branches for the high query, the
router or both on single-request steps with two to four target
rows. Also run the original graph. A deterministic mix of the
launch index chooses the arm on every rank. Use the same position,
number of rows and next position in each comparison. Average
repeated observations within each arm and position, then weight
the matched positions equally. Each comparison includes all target
products, verification, communication and subsequent drafting.

On base `a629f38ec83f`, manifest and executable prefixes
`9ca38b179156ec0c` and `5dbd7abe30acbdd9`, query reads saved
0.218, 0.123 and 0.171 ms on average at two, three and four rows.
The router alone saved 0.118 ms at two rows and cost 0.010
and 0.036 ms at three and four. The two-row sample covered
just three distinct matched positions. Extend only the query
read to the additional widths.

Rebuild the diagnostic on the resulting server. Now arm zero keeps
the actual query read, and the other arms remove it, add the router
or do both. This reverses the assignment of the query treatment to
the launch indices. The diagnostic used prefixes `c52904839f0a1509`
and `0ac2815f8254cc03`. All 1,185 steps matched across ranks.
Both diagnostics used 29 identical single requests and one
eight-client burst. The following numbers are mean milliseconds
saved over reading neither matrix early.

| Target rows | Matched positions | Query | Router | Both | Query wins |
|---|---:|---:|---:|---:|---:|
| 2 | 3 | 0.215 | 0.065 | 0.331 | 3 |
| 3 | 9 | 0.170 | 0.037 | 0.192 | 9 |
| 4 | 28 | 0.150 | 0.028 | 0.184 | 25 |

The query gain repeated at every width. The sign of the router
change at three and four rows depended on the run. Adding the
router to the query at four rows cost 0.022 ms in the first run
and saved 0.034 ms in the second. Keep the independent router read
limited to one row.

### Account for all 239 exchanges with adaptive drafting

The trace of the final build used source and executable prefixes
`c52904839f0a1509` and `f211245c6faa23ce` on `a629f38ec83f`.
All 1,250 launches passed the four-rank checks. The 29 unprofiled
single-client bursts accounted for 1,160 steps. The times below
are means in milliseconds for those steps. The target includes
all 216 model exchanges. The expert interval is part of the
target. The verifier column measures the sampling exchange.
Drafting starts immediately afterward and ends after publication.
The graph time excludes the gap before the next launch.

| Target rows | Steps | Graph | Target | Of which experts | Verifier | Draft | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 86 | 32.816 | 29.880 | 13.319 | 0.023 | 2.913 | 0.012 |
| 3 | 262 | 37.086 | 34.139 | 17.207 | 0.024 | 2.923 | 0.015 |
| 4 | 812 | 41.280 | 38.321 | 20.962 | 0.023 | 2.936 | 0.020 |

The fourth row was associated with 4.194 ms more graph time, of
which 3.754 ms fell between the feed-forward input gather and
the routed latent reduction. At four rows the indexed and sliding
attention intervals totaled 7.656 ms. The low gathers, including
the first, occupied 1.183 ms and attention reductions occupied
0.937 ms. The 2.936 ms draft included a 0.641 ms vocabulary head
interval. The three sequential corrections after that interval
took about 0.35 ms together. The extra target cost is concentrated
in routed expert work. The scheduler chose different positions for
each width, so these means do not isolate a causal effect of forcing
one more row. A follow-up should hold position, expert selection
and output fixed while changing the execution of the routed products.

The dedicated counter and free single-client bursts matched through
all 40 steps, including the same cursor transitions, 40, 37 and
28 attempts and 29, 20 and 11 accepts. Only 99 decode tokens counted
toward throughput. CUPTI sampled 7.517 GB of L2 read misses per step
per GPU, or 3.037 GB per committed decode token. The profiled rate
was 175.98 GB/s. Sampling increased engine decode time from 1.5864
to 1.7046 seconds. Dividing sampled volume by matching unprofiled
time gives **189.54 GB/s per GPU**, 81.0% of the calibrated 234 GB/s
read stream. This assumes the same miss volume without sampling.
The hardware counter measures L2 misses directly. Inferring memory
traffic from these misses omits writes and other memory-system traffic.

The paired GPU timestamp intervals explain why the counter run needs
its own control. Graph time increased by 2.968 ms per step. Of
that increase 2.454 ms, or 83%, occurred inside the model exchange
intervals. They grew from 4.252 to 6.706 ms. Work can run during
these intervals, so this difference alone cannot attribute the
slowdown to the network. At eight clients the two bursts had 159
and 163 live request rows and different proposals. Discard the
paired estimate for that width.

### Measure read misses in each speculative interval

Use the speculative trace with the same shipped TP4 template and
a separate release reply as above. The [clock recorder](../tools/hy41/trace_clock.cuh)
allocates one 64 MiB buffer per rank when `DGPP_HY41_TRACE_STEPS`
is set on this diagnostic. Set it to the number of engine decode
steps in the reference burst, including verification steps that
advance several positions. The pulse train brackets each whole
burst even when the selected graph changes on every step. Leave
the variable unset for ordinary timing or branch comparisons.

The first cold request after startup took 40 steps and committed
99 tokens, as did the next one. At position 100 the first request
ran three target rows and the second ran two. Both advanced one
position. This happened in both initial boots. Exclude those pairs.
Run a separate conditioning request, keeping the prompt cache cold
on all three requests. The report checks the conditioning reply
and excludes the whole conditioning burst.

Use the earlier `hy41_code_burst` function with a fresh log directory.
Set the environment variable before launching the diagnostic.
The example uses the original 40-step schedule. Check the
[current step count](hy41_speculative.md#running-the-experiments-after-a-scheduling-change)
when comparing different policies.

```bash
export DGPP_HY41_TRACE_STEPS=40
args=(--config deploy/cluster_hy4.1-flash_bf16_w4.example.json
      --bin "$PWD/build-hy-release/hy41_spec_trace" --log-dir "$log")
scripts/dgpp-cluster up "${args[@]}"
hy41_code_burst 1 1 100 condition
hy41_code_burst 1 1 100 free1
# Run collect_l2 7600 10 on each GPU and wait for all four start messages.
hy41_code_burst 1 1 100 pm1
# Wait for the collectors to finish. Collect the four files in rank order.
scripts/dgpp-cluster down "${args[@]}"
unset DGPP_HY41_TRACE_STEPS
python3 tools/hy41/spec_counters.py --stream-gbps 234 "$log" "$release/free1.json" \
    "$work/rank0.raw" "$work/rank1.raw" "$work/rank2.raw" "$work/rank3.raw"
```

Repeat on a separate boot at 20 µs. Check process swap, binary
hashes and operation streams as for the speculative trace. The
[analysis](../tools/hy41/spec_counters.py) rejects different
verification widths or advances at any position, even if aggregate
draft statistics agree. It uses the [same pulse calibration and
integration](#match-gpu-and-counter-time) as the plain diagnostic.
After excluding both edge launches, the 38 interior launches give
37 complete start-to-start intervals. Use `--detail` to separate
the exchange types, attention variants and draft stages.

Both conditioned boots used base `a629f38ec83f` with source manifest
and executable SHA-256 prefixes `1e7fac8afd3c5b77` and
`700976ea913518b5`, and collector `23a564d5d53dd672`. Each matched
all 40 steps, including the 40, 37 and 28 proposal attempts and
29, 20 and 11 accepts. Every rank passed the hash, swap and operation
checks. The following table uses the 37 interior intervals per rank.
The differences subtract the sampled L2 read misses divided by
234 GB/s from the time without counters. All times are ms per step.
Volume is decimal GB per GPU at 10 µs sampling.

| Interval | Time without counters | Sampled GB | Difference at 10 µs | Difference at 20 µs |
|---|---:|---:|---:|---:|
| Target exchanges | 4.335 | 0.7123 | 1.290 | 1.219 |
| Attention after the low gather | 7.596 | 1.3649 | 1.763 | 1.636 |
| Work leading to the low gather | 1.411 | 0.2097 | 0.515 | 0.556 |
| Feed-forward input | 1.889 | 0.2446 | 0.844 | 0.909 |
| Routed experts | 19.589 | 4.2692 | 1.345 | 1.314 |
| Feed-forward output | 0.666 | 0.0230 | 0.568 | 0.527 |
| Start, other layers and head | 1.356 | 0.2398 | 0.331 | 0.323 |
| Verifier exchange | 0.027 | 0.0009 | 0.023 | 0.013 |
| DFly through publication | 2.935 | 0.4740 | 0.910 | 0.873 |
| Between graphs | 0.020 | 0.0000 | 0.019 | 0.019 |
| Total | 39.823 | 7.5384 | 7.608 | 7.390 |

At 10 and 20 µs the profiled rates were 177.12 and 176.67 GB/s.
Using the same interior intervals without counters gave estimates
of 189.3 and 190.5 GB/s per GPU. These estimates share the assumptions
about traffic and observer overhead above. Moving every 10 µs trace
boundary by ±5 µs changed the attention difference by at most
0.16 ms and the expert difference by at most 0.06 ms. At 10 µs,
23.75% of profiled time fell below half the stream rate. Those
samples contributed 8.110 ms of the 10.346 ms profiled difference.

Routed work used 49% of elapsed time but accounted for only 18% of
the estimated difference in both captures. Attention and its input
projections accounted for 30%. At 10 µs the sliding attention
interval contributed 1.226 ms and indexed attention contributed
0.537 ms. The earlier width comparison locates where the fourth
row spends time. This comparison locates where traffic falls short
of continuous streaming. The two questions give different priorities.
A test of changing attention should cover the preceding projection
and both exchanges to detect moving work across boundaries. Transfer
overlap, cache residency and counter overhead all affect these
intervals. No individual difference is a prediction of time saved.
