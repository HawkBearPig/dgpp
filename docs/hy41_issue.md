# Where can Hy4.1 Flash hide work between experts?

**The opening and closing account for about four fifths of the gap
in the 28 sliding-attention intervals.** The middle already reaches
an estimated 217–218 GB/s of L2 read misses. The query reader
finished earlier in the changed schedule and the step took longer.
A [controlled delivery experiment](#compare-at-the-same-speculative-position)
found that giving the residual update the attention sum early saved
0.263 ms per graph. Giving it the output gather early cost 0.068 ms.
These two tests use verified recorded activations. Neither change is
a live inference implementation. The [live follow-up](hy41_fold.md)
tests both incremental consumption of arriving chunks and a split
residual calculation using the ordinary exchange.

The [whole-step accounting](hy41_critical.md#what-remains-across-the-complete-step)
put about 60% of the 5.8 ms difference from a continuous read at 234 GB/s
between expert layers. This investigation covers the **28 ordinary
sliding-attention intervals**, about 2.16 ms of that difference. It
excludes indexed attention and the longer intervals with extra work.
The [tiled implementation](hy41_tiles.md) missed its 293.37 µs target.

Use the [TP4 deployment](../deploy/cluster_hy4.1-flash_bf16_w4.example.json)
on four GB10s. Keep one client, adaptive depth-three DFly, the native
early expert schedule and all 239 exchanges. One cold code reply
generates 100 tokens, with 99 committed during 43 decode steps. Require
the same reply, graph widths, cursor advances, proposals and accepts.
Each step includes verification and the next draft. A paired observation
is a rotation of complete replies. GPUs, layers and steps share work.

## Locate the difference before changing the graph

Use native GPU exchange stamps to cut the [five-exchange interval](hy41_interval.md#what-counts-as-an-interval)
into three disjoint parts. For each period, time a complete unsampled
reply and integrate **L2 read misses** over the corresponding parts of a
second, sampled reply on the same process. Calibrate each device clock
with pulse trains. The accounting uses all 43 steps, 28 sites and four
ranks, or 4,816 intervals per period. Values are per GPU. For each part
subtract the time to read its measured bytes at 234 GB/s from its
unsampled duration. Traffic can cross boundaries. This estimate assumes
the sampled workload moves the same bytes in each part. It excludes
writes and does not measure utilization at the memory pins.

| Part | Start inclusive | Stop exclusive | Unsampled µs | Sampled µs | Miss MB | Difference µs |
|---|---|---|---:|---:|---:|---:|
| Opening | Latent sum entry | Low gather entry | 79.23 | 102.52 | 11.24 | 31.19 |
| Attention | Low gather entry | Attention sum entry | 214.52 | 217.37 | 46.62 | 15.28 |
| Closing | Attention sum entry | Input gather completion | 74.08 | 97.27 | 10.21 | 30.47 |
| Total, 10 µs sampling | | | 367.83 | 417.16 | 68.07 | 76.95 |
| Total, 20 µs sampling | | | 370.34 | 425.08 | 68.52 | 77.52 |

The opening and closing account for **1.73 and 1.76 ms per step**
at the two periods, or 80–81% of the difference in these intervals.
With all boundaries moved by ±5 µs their combined contribution ranges
from 1.61 to 1.83 ms. Excluding the first and last two steps gives
1.70 and 1.73 ms at the nominal boundaries. The sampler itself adds
49–55 µs per interval, almost all at the ends. Using its raw elapsed
time would overstate the opportunity.

## Identify what the readers already do

Follow the native CUDA graph, mapping weight pointers and edges to
consumers. The [query fork](../src/models/hy41/projections.cu) already
starts a separate 6 MiB read after the low projections. It can proceed
in parallel with the low gather and gate. The high query product still
needs the normalized activation.

The CUPTI run collected 235,257 kernel activities per rank. Require
every node once per launch and match the two replies after conditioning.
Each transfer's two internal stamps must fit inside its CUPTI kernel.
Intersect the 239 resulting ranges for the clock offset per graph. Use
the midpoint, rejecting an empty range or a width above 5 µs. The
maximum observed width was 1.80 µs. The table uses CUPTI without
counter sampling. Read spans include overlap, scheduling and any waits.

| Reader | Span µs | How early it starts before consumer entry, µs | Consumer exit minus reader exit, µs | Reader ends after consumer |
|---|---:|---:|---:|---:|
| Paired expert output | 23.95 | 4.26 | 7.02 | 0.01% |
| Low query and KV | 18.02 | 18.95 | 29.91 | 0.00% |
| Gate prefix | 109.79 | 31.58 | 8.64 | 34.48% |
| High query | 70.19 | 31.77 | −3.74 | 88.11% |
| KV through key absorption | 96.41 | 61.06 | −27.80 | 99.27% |
| Same KV read through value projection | 96.41 | 81.97 | 0.19 | 45.38% |
| Attention output | 108.61 | 52.98 | 13.17 | 0.02% |
| Feed-forward input | 35.14 | 27.91 | 26.58 | 0.02% |

The high query reader ended 37.26 µs after normalization finished
on average. A grid can still be running after serving useful tiles.
The KV reader, for example, visits keys before values. These are grid
envelopes. They cannot establish when a particular cache line became
available. Combining CUPTI and counters in a separate boot gave
223–227 GB/s from low gather through context, about 198 GB/s in the
output projection and 77–94 GB/s inside the four outer exchanges.
The combined run cost 418.53 µs per interval, versus 368.04 µs with
CUPTI alone. Use the matched native pairs above for the time budget.

## Test whether earlier reads help

Clone the graph and change only reader dependencies or replace a reader
with an empty grid retaining the dependency wait, dimensions and joins.
The compute kernels still fetch every required operand. Match four
balanced sweeps in orders 0132, 1203, 2310 and 3021 after two conditioning
replies. Each row combines four replies. Cold prefill is the median. The two
native rows belong to separate boots. Durations and decode rates exclude prefill. The
traffic difference comes from repeating the rotations with 20 µs
counter sampling on all four GPUs. It includes changes anywhere in the
step and is measured per GPU.

| Native arithmetic, one client | Interval µs | Engine ms/step | Decode tokens/s | Cold prefill s | Miss MB/step vs native |
|---|---:|---:|---:|---:|---:|
| Query control | 364.51 | 34.797 | 66.17 | 0.1999 | 0 |
| Start the query reader after the paired output, before the output gather | 376.83 | 35.119 | 65.56 | 0.1995 | +136.05 |
| Defer it until after the low gather | 365.59 | 34.845 | 66.07 | 0.1990 | +0.84 |
| Empty query reader | 367.21 | 34.905 | 65.96 | 0.1993 | −3.26 |
| Group control | 364.21 | 34.790 | 66.18 | 0.1982 | 0 |
| Empty five initial readers | 393.02 | 35.608 | 64.66 | 0.1994 | +5.22 |
| Empty attention readers | 395.90 | 35.687 | 64.51 | 0.1980 | −13.29 |
| Empty feed-forward input readers | 376.58 | 35.123 | 65.55 | 0.1986 | +0.61 |

A separate intervention trace confirms the earlier launch worked.
In the native graph the reader started 36.82 µs after the low product
finished, despite being eligible at that point. In the earlier schedule
it started 53.89 µs before that product finished. The reader went from
ending 38.13 µs after normalization to ending 62.93 µs before it. Low
product duration increased from 29.39 to 33.99 µs and gate duration
from 88.00 to 96.93 µs. These are overlapping grids in one instrumented
rotation, so use the separate timing experiment for the net effect.

Advancing the query reader cost **12.40, 11.97, 12.68 and 12.24 µs**
per interval. The additional full-step misses were 136.07, 137.01,
135.27 and 135.85 MB. The interior 40 steps added 4.88 MB per changed
interval, including 4.39 MB before the low gather. The corresponding
full-step increase divided by 28 is 4.86 MB. Advancing a 6 MiB read
increased total traffic by about 77% of the amount moved. The extra
misses can include displaced work from other readers. The counters
cannot identify the displaced cache lines. This rejects the proposed
earlier fork for this schedule.

The initial readers cover 16,121,856 bytes, including the paired output,
the low projections and part of the gate. Emptying them removed 5.33 MB
from the opening and added 5.55 MB in the middle. This pushed traffic
into the busiest part. Emptying the attention readers saved a small
amount of traffic and **cost** 0.897 ms in the complete step. Emptying
the input readers made the attention sum look 3.08 µs faster, then
lengthened the following work before the input gather by 14.82 µs.
These are conditional effects. Adding the three costs together would
double count overlapping work.

## Let the consumer proceed before delivery

Record the actual sender and delivery for each request position during
the second conditioning reply. The live producers still calculate and
transmit their actual data. Save and check the real local contributions
and all delivered words, including the local run of every gather. Give
the first activation consumer the recorded delivery. Compare waiting
for the real exchange with allowing that consumer to proceed. The
exchange order on the fabric stays fixed. For the low gather the KV
reader keeps its original dependency. Verification runs after the
GPU graph timestamps. **These experiments cannot serve requests or
estimate a serving rate.** They test a dependency given a known answer.

The initial control places a preparation grid before each of the 140
exchanges. It copies the live sender to a private slot and restores the
recorded activation in the original buffer. One variant releases one
consumer at each site, cycling through the five positions. Shift the
assignment by two positions on the second boot. Another variant
releases all five at every site.

| Earlier consumer | Local change, first boot µs | Local change, rotated µs | First boot through next expert µs | Rotated through next expert µs |
|---|---:|---:|---:|---:|
| After latent sum | +5.51 | +7.23 | +8.13 | +20.71 |
| After output gather | −14.26 | −12.68 | −3.20 | +7.99 |
| After low gather | −3.85 | −2.90 | −3.31 | +8.33 |
| After attention sum | −13.05 | −13.25 | −13.00 | −1.40 |
| After input gather | −2.65 | −1.78 | −2.50 | +6.94 |

Local time runs from preparation to the next preparation, or the
next latent sum for the final gather. The wider window starts at the
first preparation and ends at that next latent sum. Negative means
faster. The output gather and attention sum showed local savings in
all eight rotations. Releasing everything saved 0.237 and 0.041 ms per
graph in the two boots. The second boot's fastest and slowest native
replies differed by 2.02 ms per graph, including 1.70 ms within the
exchanges. All rotations are retained.

There is a second problem. Even with every wait intact, the preparation
grids moved the time from output delivery to low gather entry from
32.94 to 88.31 µs in the first boot. The attention phase got shorter
as a result. The control cost 0.459 ms per graph. These figures warrant
an independent check of the two local effects.

## Remove the preparation grids

Change the two projection writers to send directly from private
buffers and give the real transfers separate destinations. Copy the
recorded inputs before starting the GPU clock. Keep the same storage
and work for all three controls. The first waits at both residual
updates. The second releases the residual after attention as soon as
all the sum's prerequisites are satisfied. The third does the same
for the residual following the output gather. In each case the next
exchange still waits for the physical predecessor. The real arithmetic,
normalizations, routing and expert processing remain in the graph.

The control removed the earlier disturbance. Output delivery to low
gather entry took 33.19 µs in the waiting control and 33.34 µs in its
native partner. CUPTI recorded 480,146 activities per GPU including
the two conditioning replies. In one traced rotation the residual
finished 13.87 µs after attention sum delivery in the waiting control.
When released it finished **25.69 µs before delivery** on average,
with 94.81% finishing before the internal completion stamp. The
exchange itself stretched from 29.04 to 40.55 µs. At the output
gather, residual completion changed from 13.77 µs after delivery to
3.60 µs before, with 67.01% finishing early. Classification uses
the midpoint of the feasible clock range, at most 1.80 µs wide.

With a whole reply per schedule, the local saving to the next transfer
was 13.15 µs for the attention sum and 13.22 µs for the output gather.
Start that measurement at the preceding delivery so advancing the
consumer past the transfer's start cannot shorten the clock. For the
output gather the next low gather and attention then cost 14.86 µs
extra. For the attention sum, 7.69 µs of savings remained through
the next expert. These 28 disjoint windows saved 0.215 ms but the
rest of the graph cost 0.441 ms more. Within this boot the four
unmodified replies alone spanned 1.237 ms per graph, 1.215 ms of
it inside exchanges. A difference that large could reverse the
whole-graph comparison.

The trace also shows where a lead was lost. Releasing the residual
after the output gather reduced the gate reader's lead over its
consumer from 34.76 to 16.01 µs. The low gather took 5.12 µs longer,
the interval from low delivery to normalization exit grew 5.38 µs, and
output projection took 5.65 µs longer. Query and context together
saved 3.74 µs. At the other boundary, releasing the residual after
the attention sum reduced the input reader's lead from 34.40 to
1.72 µs. Releasing a consumer changes how much of its data can
arrive in advance. These observations identify the timing changes.
They do not establish the hit rate of a particular tile.

## Compare at the same speculative position

To reduce sensitivity to variations between replies, switch graphs
on every step. Give each aligned block of four steps one of each
schedule. At a given position in four consecutive replies, run each
schedule once with identical inputs. Rotate the order between blocks
and repeat with the order reversed in a fresh process. Compare only
the interval from graph start to graph end on the same GPU. No
timestamps cross a step boundary. The four rotations per boot are
still the units of comparison. Retain all steps, including long
exchanges and the final partial block.

| Change from matched wait | Attention sum | Sum, reverse order | Output gather | Gather, reverse order |
|---|---:|---:|---:|---:|
| To next exchange entry, µs/site | −12.48 | −12.63 | −12.58 | −12.94 |
| Low gather and attention, µs/site | — | — | +15.18 | +15.30 |
| Remaining time to input delivery, µs/site | +2.44 | +2.11 | +0.75 | +0.54 |
| Next expert, µs/site | +0.34 | +0.37 | −0.24 | −0.16 |
| Total through next expert, µs/site | −9.70 | −10.15 | +3.12 | +2.75 |
| All 28 windows, ms/step | −0.272 | −0.284 | +0.087 | +0.077 |
| Rest of graph, ms/step | +0.019 | +0.010 | −0.011 | −0.017 |
| **Whole GPU graph, ms/step** | **−0.252** | **−0.274** | **+0.076** | **+0.060** |

Both comparisons have the same local benefit and opposite overall
effects. The eight attention-sum changes range from −0.316 to −0.220
ms per graph. All eight output-gather changes fall between +0.023
and +0.105 ms. The matched waiting graph cost 0.024 and 0.065 ms
more than the native graph in the two boots. The outside-window
changes are now small relative to the attention-sum effect. Each
boot compared 1,677,312,000 live sender and delivery words against
the recording with zero differences. Figures are rounded separately.

### What a live implementation would have to prove

The mean **0.263 ms** attention-sum saving is about 12% of the
2.16 ms difference in these 28 intervals and 4.5% of the full
5.8 ms difference. This gives the scale of the effect under this
intervention. It is neither a bound on other schedules nor a measured
production speedup. It includes changes in competition for the GPU
and still pays for the entire real exchange.

The most promising of these two dependencies is the attention sum
feeding the [residual update](../src/models/hy41/kernels.cu). A live
test could expose completed portions of the sum to that update,
beginning its input loads and partial norm calculation as soon as
each portion is valid. The full norm still needs all 3,072 channels.
The current implementation already prefetches mixer coefficients.
Keep the BF16 rounding and reduction order, measure the cost of
publishing progress, and reject any version that loses the saving
by the next expert or the full speculative step. The output-gather
result also shows why any earlier work needs a separate check on the
gate reader's lead. None of these tests justifies generalizing the
implementation across models yet.

## Reproduce the investigation

Use the [scalar diagnostic procedure](hy41_speculative.md#running-the-experiments-after-a-scheduling-change),
a matching cold release response and the [recorded wire reference](hy41_execution.md#reproduce-the-diagnostics).
These are opt-in development targets. Start each world separately on
the same four GPUs. Set the same experiment variables on every rank.
Use the release step count for `DGPP_HY41_BURST_STEPS`, 43 here, and
record process snapshots before and after. For each new world use a
fresh log directory. Use the original one-client code request with
100 output tokens and no warm requests. Require zero cached tokens.

```sh
cmake --build "$build" --target hy41_spec_trace hy41_spec_timeline \
  hy41_spec_issue hy41_spec_issue_trace
python3 -B -m unittest discover -s tools/hy41
```

* For the three-part accounting use the
  [pulse-aligned pair](hy41_projection.md#measure-read-misses-in-each-speculative-interval)
  from `hy41_spec_trace` at each sampling period. Save conditioning,
  unsampled and sampled replies in `condition.json`, `free1.json` and
  `pm1.json`. Supply the four counter paths in rank order. Add
  `--interior` to exclude the three edge steps.
* For the native timeline use `hy41_spec_timeline` with three replies
  in `series.json`. Repeat with counter sampling if desired.
  Set `DGPP_HY41_TRACE_STEPS` to the step count only for counter runs.
* For the graph controls use `hy41_spec_issue` with
  `DGPP_HY41_INTERVAL_ALL=1`. Select one mode from the table. Run six
  replies with `DGPP_HY41_INTERVAL_CHECK=1` and 18 without it, both
  using `series.json`. Use the same binary in both boots. The numerical
  run checks the sends, deliveries, gate, high query, router IDs,
  routing weights and ordered expert lists at every position. Every
  numerical boot matched all 1,140,384,000 checked 16-bit words and
  all 41 layers' expert lists. Timing runs with recorded activations
  also check each intervened send and delivery against the recording.
* Use `hy41_spec_issue_trace` for six-reply CUPTI runs in the query and
  residual modes. Keep the all-interval flag, with no check or step
  rotation variable. These runs explain the timing. Exclude them from
  the comparisons across sweeps.

| `DGPP_HY41_ISSUE` | Arms 0, 1, 2, 3 |
|---|---|
| `query` | Native, earlier, deferred, empty query read |
| `groups` | Native, empty opening, empty attention, empty input reads |
| `delivery` | Native, wait, one earlier consumer per site, all earlier |
| `rotated` | Same, shifting the single earlier consumer by two positions |
| `residual` | Native, wait, release at attention sum, release at output gather |

For the step comparison set `DGPP_HY41_ISSUE_CROSS=1` or `-1` only
in the residual timing runs. The numerical and timing checks use
the same graph variants. For per-reply counter runs in the first
two modes, pass the paths with `--counters`. Do not sample the
mixed schedules for per-reply attribution.

```sh
python3 -B tools/hy41/spec_issue_bands.py "$pair" "$release" "$wire" \
  --gbps 234 --counters "${counters[@]}"
python3 -B tools/hy41/spec_issue.py "$timeline" "$release" "$wire"
python3 -B tools/hy41/spec_interval.py "$timing" --reference "$release" \
  --wire "$wire" --audit "$audit"
python3 -B tools/hy41/spec_issue_trace.py "$trace" "$release" "$wire"
```

All runs used revision `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`
with local changes. The SHA-256 prefixes below identify the source
manifest and executable for each diagnostic. The manifest includes
tracked and non-ignored untracked sources, build files, tests,
deployment definitions and Hy4.1 tools. No builds or other worlds ran
during measurements. Each rank had zero process swap and the same
binary hash at both checks. All four operation streams matched. These
diagnostics are outside the published benchmark campaign. Production
remained stopped.

| Experiment | Sources | Executable |
|---|---|---|
| Release reference | `4f1ecdbdb6860c51` | `3359577c7414a07d` |
| Wire reference | `89a0abd96b8330ce` | `9c5879cd0bcfa8b2` |
| Native sampler pairs | `654a62f401f254e3` | `da3214808883882b` |
| Native CUPTI | `5b97bdd63e84d900` | `304de49b2ac21743` |
| Query and reader groups | `dcef081eb5bcede8` | `69e8156a0fbfa39a` |
| Prepared deliveries | `f1fc2e333eac6b08` | `aa4db63362a357bd` |
| Direct residual inputs | `43225ab86224a5c7` | `12a05e1ed98b2230` |
| Intervention CUPTI | `a94904c6e9651043` | `158d0dd409617589` |
| Step rotations | `736c1f8e119c633d` | `788e148dcccdb178` |
