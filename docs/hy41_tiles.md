# Can real Hy4.1 projections fill the time between experts?

**This implementation missed the target.** At the selected interval the
native graph took 364.91 µs. Combining earlier tiled reads and smaller
gathers took 384.78 µs. At all 28 matching sites the combined change
increased the engine's time per speculative step by 0.752 ms. The
[read-only experiment](hy41_critical.md#price-the-order-of-reads-and-transfers)
uses known messages. This experiment has to produce them on time.
In a [separate comparison](#add-the-gate-last), adding the tiled
gate last caused 91% of the interval slowdown. Keeping the original
gate recovered most of the regression. The remainder still lost.

## Test fixed in advance

* Use the [TP4 configuration](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
  with one client and adaptive depth-three DFly. Keep the native expert
  handoff, actual matrix arithmetic, all 239 exchanges, verification and
  drafting. Change only the Hy4.1 diagnostic executable.
* Start at exchange 100, the middle [five-exchange interval](hy41_interval.md#what-counts-as-an-interval).
  Stop when the last block of exchange 104 finishes. For the 65,216,512
  bytes of principal weights per GPU, 95% of the measured 234 GB/s
  continuous read rate requires **293.37 µs** or less. This is a test of
  useful matrix bytes per elapsed time. Physical DRAM utilization would
  require a different measurement.
* Compare the sent and delivered values, intermediate gate and query,
  router IDs, FP32 routing weights, ordered expert lists and full reply.
  Require identical speculation and cursor advances. Look for displaced
  time in the wider span enclosing both adjacent expert scans and in the
  complete speculative step. Repeat at all 28 matching sites. Wider
  spans overlap, so use the engine clock for the total.
* Pair complete cold code replies within each rotation. Each commits 99
  decode tokens in 43 steps. The timings below exclude prefill. The
  sample unit for a comparison is the rotation. Ranks, blocks and layers
  within a step share dependencies.

## Give each warp its next weight tile

One warp computes eight output columns in the original dot product order.
Keep a 1,024-channel block in registers. Copy the next 12 KiB per warp
to shared memory asynchronously, reuse that buffer after the warp has
read it and retain the original BF16 rounding before SwiGLU. The high
query has only one block of channels. The low projection uses 50
independently scheduled warps. Gate, high query and attention output
use four warps per block. Feed-forward input uses three. Leave the
paired expert output on the native path.

Allow launches along the residual and normalization chains before the
producer finishes. Each consumer reads only immutable weights and
descriptors before its activation wait. It runs as soon as that wait
and its own tile permit. There is still a whole-grid dependency on the
activation producer. The test does not exchange partial activations
between GPUs.

Independently change the three gathers from 512 to 256 threads per
block. Keep the same block count, chunks, cells, generation, senders
and deadlines. The gather uses 122 registers per thread. Its nominal
register demand drops from 62,464 to 31,232. A tiled gate block uses
23,808. The smaller pair fits the register budget together. This
capacity calculation does not show which blocks the GPU ran together.

## Live measurements

Changing only interval 100 gave the following means over four rotations.
The combined change cost 20.27, 19.21, 19.27 and 20.71 µs. The effect
of changing just one site on the entire step was smaller than the
variation between rotations.

| Schedule | Interval µs | With experts µs | Matrix GB/s | Engine ms/step |
|---|---:|---:|---:|---:|
| Native | 364.91 | 1173.14 | 178.72 | 34.774 |
| Smaller gathers | 365.20 | 1173.88 | 178.58 | 34.791 |
| Tiled projections | 383.32 | 1196.92 | 170.14 | 34.792 |
| Both | 384.78 | 1197.92 | 169.49 | 34.778 |

Changing all 28 sites together gave a consistent full-step effect.
The combined change cost 0.721, 0.681, 0.795 and 0.809 ms per step.
The 24.73 µs mean increase across 28 intervals accounts for 0.692 ms
of the 0.752 ms increase. The rest of the step also got slightly slower.

| Schedule | Interval µs | With experts µs | Matrix GB/s | Engine ms/step |
|---|---:|---:|---:|---:|
| Native | 365.78 | 1169.98 | 178.29 | 34.856 |
| Smaller gathers | 363.82 | 1167.34 | 179.25 | 34.787 |
| Tiled projections | 390.06 | 1198.27 | 167.20 | 35.612 |
| Both | 390.51 | 1198.19 | 167.00 | 35.608 |

The same diagnostic boot gives the following engine rates. Each arm
committed 396 tokens in 172 decode steps after conditioning. The rates
divide those tokens by the sum of the step times. The cold prefill
column gives the median of four uncached 62-token prompts per arm.

| Schedule | Clients | Decode tokens/s | Cold prefill s |
|---|---:|---:|---:|
| Native | 1 | 66.05 | 0.19870 |
| Smaller gathers | 1 | 66.18 | 0.19970 |
| Tiled projections | 1 | 64.65 | 0.20015 |
| Both | 1 | 64.66 | 0.20020 |

The low gather illustrates why the surrounding work matters. Smaller
gathers alone increased its duration from 29.42 to 50.55 µs, while the
following attention fell from 184.54 to 161.97 µs. Together those phases
saved 1.44 µs. With both changes the low gather fell to 15.44 µs and
attention grew to 217.14 µs, a combined **loss of 18.62 µs**. The
attention reduction and following input cost another 5.72 µs together.

## Measure the traffic and the start of each block

A separate four-rank counter run used 20 µs L2 read-miss samples,
independent pulse alignment per rank and reply, and the 40 interior
steps. The sampled native interval took 425.11 µs, compared with 365.78
without sampling. Use the sampled figures only to compare traffic within
this run.

| Schedule | MB per complete step | MB per interval | MB from low gather to attention reduction | Same span µs |
|---|---:|---:|---:|---:|
| Native | 6874.60 | 68.388 | 47.12 | 217.69 |
| Smaller gathers | 6873.74 | 68.399 | 46.96 | 216.69 |
| Tiled projections | 6886.73 | 68.329 | 47.24 | 238.55 |
| Both | 6886.47 | 68.365 | 47.05 | 238.79 |

The 21.10 µs slowdown within the sampled attention span came with
0.07 MB fewer misses. Moving the interval boundaries by ±5 µs keeps
the difference in interval volume within 0.06 MB. The full step has
11.87 MB more read misses, about 0.17%. These counters cannot attribute
a miss to a specific kernel or account for writes.

The numerical observer adds ordinary dependencies to save delivered
values before reuse. An initial trace with this observer found zero
low and feed-forward input blocks starting before delivery. Removing
the observer changed the counts to 50 and 47.48. Discard the first trace
for scheduling conclusions. The tool now forbids enabling both modes.

In the separate clock run, each block leader recorded entry, issue
of the first weight loads, return from the activation wait and exit
after the block finished. Issue says when instructions ran. It does
not guarantee that the data had arrived. The following means cover
the combined schedule at exchange 100 on all four ranks. The gate
runs alongside the low gather and does not require its result.

| Product | Reference exchange | Blocks | Started before delivery | Issued before delivery | Mean activation wait µs |
|---|---:|---:|---:|---:|---:|
| Low | 101 | 50 | 50.00 | 50.00 | 23.60 |
| Gate | 102 | 128 | 49.09 | 47.95 | 0.00 |
| High query | 102 | 128 | 0.83 | 0.74 | 6.72 |
| Output | 102 | 96 | 0.00 | 0.00 | 5.18 |
| Feed-forward input | 103 | 48 | 47.48 | 46.09 | 33.71 |

The output depends on later attention work, so its zero is expected.
The high query also waits on unpack and normalization. The clocks show
that enabling early issue does not ensure its use. Clocked functions
use extra registers. Their reported resident block limits matched the
unclocked versions. Use the unclocked runs to assess performance.

## Can the gate's resource reservation cause a loss this large?

Change **only** the 128-block gate at each of the 28 sites. Keep the native
512-thread gathers, original graph edges and all independent readers.
In each pair the padded arm executes the same compiled function, same
addresses and same instructions. Only the dynamic shared memory requested
at launch changes. The second gate stages two planes and reads the
exponent plane directly. It needs 32 KiB instead of 48 KiB per block.

| Gate | Registers per thread | Reserved KiB | Block limit per SM | Gather and attention µs | Interval µs | Engine ms/step |
|---|---:|---:|---:|---:|---:|---:|
| Native | 159 | 0 | 3 | 214.83 | 365.86 | 34.854 |
| Native, padded | 159 | 48 | 2 | 241.68 | 400.92 | 35.834 |
| Two planes | 166 | 32 | 3 | 223.72 | 382.45 | 35.314 |
| Two planes, padded | 166 | 48 | 2 | 242.14 | 401.64 | 35.873 |

On 48 SMs the three-block limit allows up to 144 blocks at once.
At two per SM the entire GPU has room for only 96. At least 32
of the 128 gate blocks must wait for a slot even if the gate gets
the entire device. The higher limit allows a single wave without
guaranteeing one when other kernels are active.

The native reservation alone cost 34.64–35.62 µs per interval in the
four rotations. Its 35.06 µs mean multiplied by 28 gives 0.982 ms,
close to the 0.980 ms full-step increase. Padding the two-plane version
cost 17.48–22.16 µs, or 0.559 ms per step on average. Both controls
had zero reported local memory. These results establish that requesting
additional space can cause a loss of this size. They do not separate
changes in block residency from cache capacity or placement. The
two-plane version still lost 16.59 µs against native when both could
fit three blocks. The occupancy limit alone cannot predict performance.

## Are the background reads redundant?

At all 28 sites remove the readers that target the same packed weight
ranges as the six projections, including the existing paired output.
Preserve the other reader dependencies. This removes 34,996,224 bytes
of scheduled reads per site, including possible cache hits. Repeat
the original comparison with these removals on the two tiled arms only.

| Schedule | Interval µs | With experts µs | Engine ms/step |
|---|---:|---:|---:|
| Native | 365.92 | 1170.54 | 34.871 |
| Smaller gathers | 364.89 | 1170.04 | 34.867 |
| Tiled, readers removed | 441.18 | 1243.53 | 36.934 |
| Both, readers removed | 442.56 | 1245.40 | 36.980 |

The combined schedule lost 2.049–2.226 ms per step across rotations.
The native-relative difference increased from 0.752 to 2.109 ms
between boots. The background work remains useful in this design.
The smaller gather by itself saved only 0.004 ms per step in this
second boot. The evidence for shipping it on its own is weak.

## Add the gate last

Use the original 512-thread gathers and keep all background readers.
Start with just the two products whose blocks usually issued before
their input arrived. Add query and output, then switch the gate. Keep
the same real senders, readers and message order. Each additional
product uses its corresponding early launch edges. The last change
switches only the gate function and its shared memory allocation.

| Products tiled | Interval µs | With experts µs | Engine ms/step | Change from preceding row, ms/step |
|---|---:|---:|---:|---:|
| None | 365.27 | 1169.61 | 34.874 | |
| Low and feed-forward input | 363.98 | 1173.65 | 34.938 | +0.064 |
| Also query and output | 367.50 | 1177.41 | 35.031 | +0.093 |
| Also gate | 390.17 | 1200.59 | 35.703 | +0.672 |

The two early reads saved 0.68–2.10 µs inside the interval in every
rotation. Including the adjacent experts turned the mean 1.29 µs
saving into a 4.04 µs loss. In particular, the feed-forward input
shrank by 5.73 µs while the preceding attention reduction grew by
5.81 µs. Ending a measurement at that reduction would miss the trade.

Adding the gate last cost 23.55, 23.14, 21.71 and 22.26 µs. Its mean
22.67 µs accounts for 91% of the 24.90 µs difference inside the interval,
and its 0.672 ms accounts for 81% of the 0.829 ms full-step change.
These are conditional effects for this order of changes. The 35.06 µs
cost of padding the native gate came from a different comparison and
cannot be added to them.

No timing rotation reached 293.37 µs. This rules out this implementation
as a way to recover the full gap. It leaves open whether a different
schedule can recover more. The native graph already forks a 6 MiB
high query reader after the low projections. The [follow-up
investigation](hy41_issue.md) checks that dependency, moves the reader,
accounts for traffic across the five exchanges and tests how much
waiting for the real activations matters to the complete step.

## Reproduce the diagnostics

Build the two opt-in targets. The fixture shares the compiled tile
functions with the graph diagnostic. It compares the five products and
the two-plane gate with uncompressed BF16 products at each width from
one to four. It includes raw rows and sparse exceptions.
All 24 fixture comparisons passed. Compute Sanitizer reported zero
memory errors, synchronization errors and race hazards for the tiled
functions. The 11 selected Hy4.1 CTest cases, staged projection fixture
and 164 Python analysis tests passed. Rebuilding the normal server
reproduced its original SHA-256 prefix `a6eb8c1ea6227c79`.

```sh
cmake --build "$build" --target hy41_tile_test hy41_spec_tiles
"$build/hy41_tile_test"
for tool in memcheck synccheck racecheck
do
  compute-sanitizer --tool "$tool" --kernel-name kns=tiled_interval \
    --error-exitcode 1 "$build/hy41_tile_test"
done
python3 -B -m unittest discover -s tools/hy41
```

Use the [scalar diagnostic procedure](hy41_speculative.md#running-the-experiments-after-a-scheduling-change)
and the [recorded 512-thread wire control](hy41_execution.md#reproduce-the-diagnostics).
Record the release response and step count first. For this case set
`DGPP_HY41_BURST_STEPS=43` on every rank. Run the same TP4 configuration
with the diagnostic executable and a fresh log directory per boot.
Only the fixed single-client, 100-token cold code sequence is supported.
Use `scripts/timed_load.py` with zero warm requests, saving `series.json`.
Preserve the [process snapshots and operation logs](hy41_critical.md#reproduce-the-checks).
Use the same mode for numerical and timing boots.

| Optional variable set to 1 | Arms 0, 1, 2, 3 |
|---|---|
| None | Native, smaller gathers, tiled projections, both |
| `DGPP_HY41_TILE_OWN` | Same, removing matching background readers in arms 2 and 3 |
| `DGPP_HY41_TILE_GATE` | Native gate, padded native, two planes, padded two planes |
| `DGPP_HY41_TILE_PARTS` | Native, low and input, add query and output, add gate |

1. Set `DGPP_HY41_INTERVAL_ALL=1` and `DGPP_HY41_INTERVAL_CHECK=1`
   for six replies. After two conditioning replies, capture a reference
   and compare all three interventions. In each of the four numerical
   boots, all 1,140,384,000 checked 16-bit words agreed. All 41 layers'
   ordered expert lists matched the recorded workload at every step.
2. Unset the check variable. For the separate six-reply block clocks
   set `DGPP_HY41_TILE_CLOCK=1` in the default mode. Clock only the
   selected interval for the two tiled arms. Remove this variable
   before the timing run.
3. Time 18 replies including two for conditioning. Rotate whole replies
   in orders 0132, 1203, 2310 and 3021. Leave the all-interval variable
   set except when testing a single site. An audit covering all sites
   can validate that subset with the same binary and schedule.
4. For a separate counter boot set `DGPP_HY41_TRACE_STEPS=43` and
   repeat the 18 replies with [pulse-aligned sampling](hy41_projection.md#measure-read-misses-in-each-speculative-interval).
   Pass the four counter files in rank order using `--counters`.

```sh
python3 -B tools/hy41/spec_tiles.py "$audit" --wire "$wire" --reference "$release"
python3 -B tools/hy41/spec_tiles.py "$clocks" --wire "$wire" --reference "$release" --clock
python3 -B tools/hy41/spec_interval.py "$timing" --wire "$wire" \
  --reference "$release" --audit "$audit"
```

The source revision was `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. Each pair below gives SHA-256 prefixes of the
source manifest and executable. The manifest includes non-ignored
tracked and untracked sources, tests, build definitions, deployment
files and Hy4.1 tools. Each world ran alone with no concurrent builds
or benchmark traffic. All ranks matched their executable hash, had
zero process swap at both checks and emitted identical operation
streams. These are development measurements outside the published
campaign. The worlds were shut down and production was left stopped.

| Experiment | Sources | Executable |
|---|---|---|
| Release response | `4f1ecdbdb6860c51` | `3359577c7414a07d` |
| Wire reference | `89a0abd96b8330ce` | `9c5879cd0bcfa8b2` |
| One and 28 sites, traffic | `23e4fb9de01abd72` | `ae228d2003acfe17` |
| Independent clocks, background reader removal | `c2f4af77c5e95f18` | `d6cb8205e35e66b8` |
| Gate reservations | `a97fff592f5912d0` | `bbd63785b5fa1efa` |
| Cumulative changes | `5b97bdd63e84d900` | `be0fc4f395798281` |
| Standalone GPU fixture | `5b97bdd63e84d900` | `3b3414f6be786e45` |
