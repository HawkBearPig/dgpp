# Starting the next attention layer after the expert output

**The fastest schedule improved one-client speculative decode from
65.93 to 66.66 tokens/s on four GB10s.** It starts two small weight
reads in parallel with the previous layer's weight reads and splits
the residual update after the attention sum. It leaves the mixer
after expert output delivery intact. The extra overlap slowed the
start of the interval. It paid for itself in the following attention
work. The table of [whole replies](#measure-parallel-on-whole-replies)
includes the cost of both effects. On a fixed read volume the
[bandwidth estimate](#account-for-the-read-traffic) rose from 196.87
to 199.05 GB/s per GPU. The experiment closed 6.9% of the time gap
to the continuous-read reference on this one repeated prompt.
The [distributed follow-up](hy41_distributed.md) measures how much
earlier the next layer can start while the expert is still running.

## Test the dependency directly

The [recorded-delivery test](hy41_issue.md#compare-at-the-same-speculative-position)
let the residual update use an expert output before its gather finished.
The next gather started about 13 µs sooner, but the following gather
and attention cost an extra 15 µs. The gate weight reader lost almost
19 µs of lead over its consumer in the separate kernel trace.

The live test asks whether the [split mixer](hy41_fold.md#keep-the-exchange-and-split-the-mixer)
can shorten this side of the interval if the gate weights get an
earlier start. Require the lead to move in a trace and the improvement
to survive through the next expert and the complete speculative step.
Test reader and mixer separately as well as together. Keep all 239
real exchanges, the existing expert schedule and all arithmetic.

| Schedule | After the expert output gather | When the low query, key/value and gate weight reads can begin |
|---|---|---|
| Native | Original mixer | After the paired output projection and the preceding reader |
| Gathered | Split mixer | Same as native |
| HeadStart | Original mixer | After the preceding reader |
| Together | Split mixer | After the preceding reader |

The [graph change](../tools/hy41/issue_schedule.cuh) drops one dependency
per site. The three reads still run in order, and all subsequent joins
are intact. The readers fetch 1,179,648 bytes of query weights, 663,552
bytes of key/value weights and the first 10,739,712 bytes of the gate
matrix. Only this 12 MiB chain advances. The separate high query reader
keeps its original dependency.

The [split calculation](../tools/hy41/split_mixer.cuh) reads directly
from the gathered layout. The four ranks each contribute 768 channels
per row. Read in rank order even though the physical order is rank,
row, channel. Each of the eight blocks assigned to a row loads only
immutable weights before its programmatic wait. Keep activation,
residual and post-gate reads behind the wait. The last block publishes
the updated streams. The low projections can then reuse the gather
buffer. Check the new layout on widths one to four. At one row the
two layouts coincide, so a check at that width alone misses an
incorrect stride.

## Count the full cost

Use the 28 ordinary sliding-attention intervals on four GB10s with
one client and adaptive depth-three DFly. For each site start at entry
to the latent sum. Include the paired projection, output gather,
residual, low projection, low gather, attention, attention sum,
feed-forward input, input gather and next expert. Stop at the next
latent sum entry. These windows are disjoint. Subtract their sum from
the full graph to measure the cost outside them. Include inter-graph
gaps in a separate calculation within each reply.

Compare the same speculative positions across four consecutive
replies. Rotate the assignments across steps and repeat four sweeps
in each direction in separate boots. Use a single schedule for an
entire reply when measuring engine decode speed. Use separate boots
for numerical checks, CUPTI and traffic counters. The kernel
trace locates movement of work. The runs without instrumentation
measure the resulting change in time.

### The early reader wins on its own

Each pair of numbers gives the two rotation directions. Negative is
faster. Times to each milestone start at the latent sum entry. The
last column includes the rest of the graph. Use GPU clocks local to
each rank.

| Change | To low gather µs/site | To attention sum µs/site | Through next expert µs/site | Full graph ms |
|---|---:|---:|---:|---:|
| Gathered vs native | −6.84 / −7.28 | +1.78 / +2.03 | +2.32 / +2.67 | +0.057 / +0.068 |
| HeadStart vs native | +0.45 / +0.56 | −3.55 / −3.34 | −3.54 / −3.20 | −0.115 / −0.085 |
| Together vs native | −5.81 / −5.93 | −2.94 / −2.73 | −2.28 / −1.97 | −0.070 / −0.067 |
| Together vs HeadStart | −6.26 / −6.49 | +0.61 / +0.61 | +1.26 / +1.23 | +0.045 / +0.018 |

Gathered reached the low gather 7.06 µs earlier per site on average.
The low gather and attention then took 8.97 µs longer. This reproduces
the direction of the recorded-delivery result with live activations.
HeadStart alone improved the full graph in eight of eight sweeps.
Together also beat native eight times, yet lost seven times against
HeadStart. With the reader already advanced, adding the split mixer
lost the entire initial saving by attention sum entry in every sweep.

### Where the time went

One separate CUPTI rotation had 470,514 activities per GPU. All mapped
to the captured graph. The widest feasible GPU clock offset range was
1.79 µs. Reader leads use CUPTI alone. A positive start lead means a
reader started before the named kernel. Compare the first low query
reader to the **exit** of the paired projection and the gate reader
to the **entry** of the gate product.

| Schedule | Low query start lead for 2 / 3 / 4 rows, µs | Gate start lead, µs | Gate reader ends after product for 2 / 3 / 4 rows |
|---|---:|---:|---:|
| Native | −0.54 / −0.53 / −0.54 | 31.61 | 22.77% / 42.20% / 38.93% |
| Gathered | −0.53 / −0.52 / −0.51 | 23.47 | 69.39% / 79.37% / 82.32% |
| HeadStart | +4.16 / +7.36 / +10.39 | 39.18 | 28.89% / 18.66% / 16.88% |
| Together | +4.70 / +7.53 / +7.11 | 31.10 | 64.86% / 49.30% / 54.38% |

In the earlier [input reader trace](hy41_fold.md#move-the-weight-reader-independently)
the native paired weight reader finished 16.57–23.20 µs before the
paired projection, by width, counting negative leads as zero. In this
trace the same statistic was 5.55–10.05 µs. Launch slack varies with
the duration of the latent sum. Use the within-boot changes for each
comparison.

The split mixer finished 6.13 µs after delivery against 13.35 µs
for native. The low product then finished 24.50 µs after delivery
against 31.33 µs. The gate product started with less time for its
weight reader to get ahead.
Advancing the reader restored the mean gate start lead only to about
the original level with the split mixer. Leaving the mixer alone gave
the gate the largest lead. These timings identify overlap and grid
completion. They cannot identify which individual loads missed cache.

### Hold the schedule for a whole reply

One cold code request has 62 input tokens and 100 output tokens, with
99 committed during 43 decode steps. Four replies per schedule supply
the decode rate. Cold prefill is the median in seconds. This repeated
workload tests timing stability with one client.

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Native | 66.032 | 0.20035 | 34.8669 |
| Gathered | 65.838 | 0.20005 | 34.9698 |
| HeadStart | 66.079 | 0.19910 | 34.8419 |
| Together | 66.062 | 0.19975 | 34.8512 |

HeadStart saved 2.335 µs through the next expert per site, 0.065 ms
across 28 windows. Outside those windows the remaining exchanges took
0.033 ms longer and other intervals took 0.007 ms longer. The four
graph changes were +0.060, −0.015, −0.070 and −0.076 ms. Keep all
four. The local benefit repeated in each sweep. The effect on the
whole reply was smaller than that in the step rotation.

### Did the reads actually move?

Sample the four GPUs separately at 20 µs. Use two pulse trains per
reply to map GPU time to sample time. Integrate L2 read misses within
each part of the interval. The table shows the change per site per
GPU compared with native. Shift all boundaries by the same amount.

| HeadStart | Unprofiled time µs | Sampled time µs | Miss MB | Miss MB at −5 µs | Miss MB at +5 µs |
|---|---:|---:|---:|---:|---:|
| Opening to low gather entry | +0.97 | +0.32 | +2.425 | +2.640 | +2.244 |
| Low gather to attention sum entry | −3.97 | −8.20 | −2.379 | −2.606 | −2.187 |
| Attention sum through input gather | +0.55 | +1.72 | +0.006 | −0.006 | +0.016 |

Moving a dependency for a 12 MiB chain moved roughly 2.4 MB of
counted reads across the low gather boundary. The whole step went
from 6,874.98 to 6,877.56 MB of counted misses, a 2.58 MB increase
across all sites and intervening work. A pure timing comparison would
miss the movement. The sampler also changed the size of the timing
effect. Use unprofiled elapsed time to judge the speedup.

## Test both ends in one graph

Keep the original mixer after the expert output. Cross HeadStart with
the split mixer **after the attention sum**. In this comparison
Closing is the [Streams schedule](hy41_fold.md#keep-the-exchange-and-split-the-mixer).
It won in both previous whole-reply comparisons. Leave the later
feed-forward reader alone because advancing it had no measured
advantage over Streams on whole replies. The Both schedule uses one
earlier reader chain and one split calculation per site. This test
checks whether the two separate gains survive together.

| Change vs native | To attention sum µs/site | Through next expert µs/site | Whole graph ms |
|---|---:|---:|---:|
| Closing | +0.60 / −0.03 | −3.31 / −4.46 | −0.079 / −0.132 |
| HeadStart | −3.41 / −3.75 | −3.28 / −3.91 | −0.102 / −0.115 |
| Both | −2.78 / −3.41 | −6.48 / −7.75 | −0.161 / −0.216 |

Both saved 7.11 µs through the next expert per site, 0.199 ms across
28 sites. The rest of the graph cost 0.011 ms more. The net saving
was 0.189 ms including the gaps between steps. Each figure is rounded
separately. Both beat native and Closing in eight of eight sweeps
and HeadStart in seven. All 28 site means through the next expert
improved against native in both orders. These sites share the same
steps and hardware.

The second CUPTI rotation confirmed that both changes reached the GPU.
The mean gate reader lead rose from 31.80 to 39.40 µs. The closing
mixer finished 6.87 µs after attention sum delivery, down from
13.84 µs. The following projection finished 31.37 µs after delivery,
down from 36.64 µs.

| Whole replies | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Native | 65.868 | 0.19835 | 34.9535 |
| Closing | 66.231 | 0.19925 | 34.7622 |
| HeadStart | 66.074 | 0.19995 | 34.8448 |
| Both | 66.352 | 0.19920 | 34.6988 |

Both saved 0.272, 0.212, 0.179 and 0.356 engine ms/step against
native across the four sweeps. The gain over Closing alone was
0.063 ms on average, with one 0.021 ms loss. The native baseline
in this boot was slower than in the opening comparison. Compare
within each boot.

The first counter capture had four discontinuities of 6.9–27.8 µs
on two ranks. Reject it and repeat the entire capture with the same
binary and the same continuity checks. Both moved 2.414 MB/site per
GPU into the opening interval and 2.295 MB out of the next interval.
The two changes still had opposite signs with either 5 µs shift.

| Schedule | L2 read misses MB/step per GPU | Miss MB / engine ms | Native MB / engine ms |
|---|---:|---:|---:|
| Native | 6,874.96 | 196.69 | 196.69 |
| Closing | 6,886.80 | 198.11 | 197.77 |
| HeadStart | 6,877.90 | 197.39 | 197.30 |
| Both | 6,889.23 | 198.54 | 198.13 |

The last two columns are estimates in GB/s, derived from separate
sampled and unprofiled runs. Use the last column to avoid credit for
extra counted reads. The [counter calibration](hy41_fold.md#calibrate-the-counter-on-known-traffic)
shows that replacing prefetches with demand loads can increase the
count even when reading the same data. At the continuous-read reference
of 234 GB/s the native bytes would take 29.380 ms. The gap to that
reference fell from 5.573 to 5.319 ms, a reduction of **4.6%**.
This assumes unchanged traffic. Neither the counter nor the continuous
read test establishes an attainable speed limit for a distributed
speculative step.

## Can we create more lead?

The first three sliding sites, at exchange indices 8, 13 and 18,
stood out in the opening trace. Check them separately in the second
experiment. Measure available lead as the time from the end of the
second paired weight read to the end of its projection, clipped at
zero on each observation. Both times come from the native schedule.

| Sites | Available lead µs | Gate reader lead, native → HeadStart µs | Time to attention sum, HeadStart minus native µs |
|---|---:|---:|---:|
| First three | 24.36 | 37.34 → 64.11 | −10.10 / −10.72 |
| Remaining 25 | 5.13 | 31.14 → 34.99 | −2.61 / −2.91 |

The last column uses the two unprofiled rotations. The other columns
use the same four schedules under CUPTI. On whole replies the first
three saved 10.8 µs/site to the attention sum and the rest saved
2.8 µs/site. The sites differ in the time taken by both the latent
sum and the paired projection. The association alone cannot tell us
what would happen if we created more lead elsewhere.

Keep Both as the control, called Serial here. Change only how early
the two small reads can start. The low query read is followed by the
low key/value read. The gate reader must wait for **both** these
reads and both paired reads in every variant.

| Schedule | Earliest start of the low query reader |
|---|---|
| Serial | After the second paired reader |
| AfterOne | After the first paired reader |
| Parallel | With the first paired reader, inheriting all its incoming dependencies and edge types |

The two small reads total 1,843,200 bytes per site. If overlap is
useful, the gate reader should get more lead and the saving should
remain at the next expert and in engine decode time. Earlier query
issue alone is insufficient. Check for any increase in the duration
of the paired projection and the preceding sum.

### Charge the overlap to the whole step

| Change | To low gather µs/site | To attention sum µs/site | Through next expert µs/site | Full graph ms |
|---|---:|---:|---:|---:|
| Serial vs native | +0.36 / +0.23 | −3.66 / −5.92 | −8.03 / −11.64 | −0.232 / −0.370 |
| AfterOne vs Serial | +2.35 / +2.97 | −2.15 / −0.41 | −1.89 / +0.75 | −0.043 / +0.075 |
| Parallel vs Serial | +7.71 / +5.90 | −5.43 / −4.80 | −5.86 / −7.16 | −0.158 / −0.243 |
| Parallel vs native | +8.07 / +6.14 | −9.08 / −10.72 | −13.90 / −18.79 | −0.389 / −0.613 |

In the forward rotation, Parallel cost 2.41 µs in the latent sum,
3.21 µs in the paired projection, 1.66 µs in the output gather
and 0.43 µs after delivery compared with Serial. The low gather
saved 1.73 µs and attention saved another 11.41 µs. Stopping at
the first gather would have rejected the best full-graph schedule.

The gain over Serial came mainly from the 25 sites with less
available lead. They saved 6.55 / 7.87 µs per site through the next
expert. The first three saved 0.16 / 1.20 µs. All 28 sites improved
against native in both directions. Parallel beat all three other
schedules in all eight full-graph sweeps.

The reverse rotation had much larger timing variation. Average the
four ranks for the same speculative position before comparing steps.

| Parallel vs | Faster positions out of 172, forward / reverse | Median change ms | Mean change ms |
|---|---:|---:|---:|
| Native | 158 / 137 | −0.403 / −0.413 | −0.389 / −0.613 |
| Serial | 146 / 120 | −0.183 / −0.195 | −0.158 / −0.243 |

In the third reverse sweep, 0.604 of the 1.196 ms saving vs native
occurred inside the 239 exchanges. The other three reverse sweeps
averaged 0.419 ms of total savings. Omitting any single reverse
sweep still gave a 0.188–0.302 ms mean gain over Serial. Keep all
sweeps, use the medians as a check on sensitivity to slow steps and
use the independent whole-reply run for the decode rate.

### Separate an earlier reader from a later consumer

Anchor the reader and its consumer to the start of the same latent
sum grid in the [kernel trace](../tools/hy41/spec_issue_trace.py).
Their difference gives the reader lead. The last column measures
the gate product's own duration, including any wait inside the grid.

| Schedule | Gate reader starts µs | Gate product starts µs | Lead µs | Product duration µs |
|---|---:|---:|---:|---:|
| Native | 49.80 | 81.46 | 31.66 | 87.39 |
| Serial | 43.24 | 81.17 | 37.93 | 83.18 |
| AfterOne | 39.47 | 85.14 | 45.67 | 77.70 |
| Parallel | 31.15 | 89.24 | 58.09 | 65.04 |

Parallel gained 20.16 µs of lead over Serial. The reader started
12.09 µs earlier and its consumer started 8.07 µs later. The
consumer then ran 18.14 µs faster, so it still finished about
10 µs earlier. The gate reader finished after its consumer in
29.97%, 20.86% and 17.59% of Serial observations at widths two,
three and four. It did so in zero of the 4,816 Parallel observations.
This measures the end of the reader grid. Completion of an individual
memory transaction is outside this trace.

### Measure Parallel on whole replies

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Native | 65.931 | 0.19855 | 34.9203 |
| Serial | 66.344 | 0.19865 | 34.7029 |
| AfterOne | 66.396 | 0.20025 | 34.6756 |
| Parallel | 66.661 | 0.20105 | 34.5378 |

Parallel saved 0.360, 0.412, 0.386 and 0.372 ms/step vs native
and 0.214, 0.116, 0.144 and 0.186 vs Serial. It also beat AfterOne
in every sweep. The decode gain was **1.11%** vs native and
**0.48%** vs Serial. Median cold prefill was 2.5 ms higher than
native in this small sample.

Against native, the 28 windows saved 0.384 ms and the rest of the
graph cost 0.002 ms. The time in the next expert changed by just
0.001 µs/site on average. Against Serial, the first three sites cost
2.02 µs/site on average and the remaining 25 saved 6.54 µs/site.
Every one of the latter improved on whole replies. The two sites
that lost were 13 and 18.

### Account for the read traffic

| Schedule | L2 read misses MB/step per GPU | Miss MB / engine ms | Native MB / engine ms |
|---|---:|---:|---:|
| Native | 6,874.73 | 196.87 | 196.87 |
| Serial | 6,887.93 | 198.48 | 198.10 |
| AfterOne | 6,888.74 | 198.66 | 198.26 |
| Parallel | 6,889.11 | 199.47 | 199.05 |

The change from Serial to Parallel added 1.18 MB of counted misses
over the whole step. It moved substantially more traffic in time.
The changes below are per site per GPU. Shift both ends of each
interval together in the last two columns.

| Parallel minus Serial | Unprofiled µs | Sampled µs | Miss MB | Miss MB at −5 µs | Miss MB at +5 µs |
|---|---:|---:|---:|---:|---:|
| Opening to low gather | +7.92 | +6.76 | +1.961 | +2.063 | +1.869 |
| Low gather to attention sum | −13.19 | −7.96 | −1.908 | −1.992 | −1.843 |
| Attention sum through input gather | −0.24 | −3.27 | −0.010 | +0.003 | −0.014 |

On the fixed native byte count Parallel reached **199.05 GB/s per
GPU**, 85.1% of the 234 GB/s reference. The gap fell from 5.541
to 5.159 ms per engine step. That closes **6.9%** of this boot's
gap. Most of the difference remains.

For a narrower estimate, sum all three intervals across the 28
sites, stopping at the input gather exit before the next expert.
This covers only the ordinary sliding layers. Native used 10.264 ms
and 1,914.75 MB of counted misses per GPU. At 234 GB/s that volume
would take 8.183 ms. Parallel used 9.880 ms, recovering about
18.5% of this narrower 2.081 ms difference at fixed volume.
The rest of the engine step took 24.657 ms for native and 24.658 ms
for Parallel. The regional estimate is sensitive to the placement of
prefetches across the outer boundaries and to sampling overhead.

## Why do the first three sites have more time?

A projection can start before its inputs arrive. Measure how long it
continues after the latent sum grid finishes. Use CUPTI end times
for both grids. The earlier disjoint tables use internal delivery
and gather entry stamps. Time before grid completion may include
both useful work and waiting for inputs.

| Native site | Layer | Grid end difference in the three traces, µs | Shared down exceptions per GPU |
|---|---:|---:|---:|
| 8 | 1 | 5.65 / 5.37 / 5.42 | 142–191 |
| 13 | 2 | 27.02 / 26.54 / 27.48 | 8,873–8,975 |
| 18 | 3 | 23.42 / 22.84 / 22.85 | 7,370–7,499 |
| Other 25 | — | 5.25 / 5.16 / 5.22 | At most 517 |

At site 8 the native latent sum itself took 33.10 / 29.69 / 30.32 µs.
The paired projection had little extra work left when it finished.
At sites 13 and 18 the long finish repeated on all ranks. In the
[projection kernel](../src/models/hy41/attention.cu) each lane
decodes eight weights at once. If one needs a literal outside the
row's packed exponent range, the lane scans **every** literal for
that row. This can happen repeatedly on different groups of eight.

The [isolated replay](../tools/hy41/paired_escapes.cpp) changes only
the shared down representation, with the paired up weights fixed.
Use the same compiled kernel, checkpoint slices, synthetic activations
and output address in all cases.

* Native uses the BF12 encoder from the model.
* Twice repeats each literal consecutively. Assigning the exact same
  bits a second time preserves the output. The same lanes enter the
  scan, with twice as many iterations and a larger side table.
* Raw uses the kernel's BF16 row path. It bypasses those scans and
  changes the read pattern.

For each of 28 layers, four rank slices and widths 2, 3 and 4,
check identical output bits before timing. Record 32 calls per graph.
Run the graph once before timing another launch with GPU events.
Balance all six orders twice and take the median per configuration.
Repeat in reverse layer order on the same idle GB10. This measures
repeated access to the same weights without network activity. Do
not add these times directly to a decode step.

```sh
cmake --build "$build" --target hy41_paired_escapes
layers=(1 2 3 5 6 7 9 11 13 14 15 17 18 19 21 22 23 25 26 27 29 31 33 34 35 37 38 39)
"$build/hy41_paired_escapes" "$snapshot" "${layers[@]}"
```

The values are means of the configuration medians in µs per
projection. Each cell gives forward / reverse layer order.

| Layer | Native | Twice | Raw |
|---|---:|---:|---:|
| 1 | 7.56 / 7.61 | 7.78 / 7.86 | 7.63 / 7.68 |
| 2 | 31.13 / 31.14 | 54.81 / 54.78 | 7.64 / 7.67 |
| 3 | 25.14 / 25.20 | 42.51 / 42.60 | 7.63 / 7.66 |
| Other 25 | 7.63 / 7.66 | 8.04 / 8.07 | 7.65 / 7.68 |

The exception path explains the two isolated outliers. On layers
2 and 3, doubling the table added 23.68 and 17.36 µs respectively
in forward order. Bypassing the scans saved 23.49 and 17.51 µs.
All 48 comparisons at those two layers across ranks, widths and
orders had the same direction for both interventions. All 672
configurations across the full set passed the bitwise check.

The isolated saving of about 41 µs across the two layers is small
beside the remaining 5.159 ms gap. It also overlaps the collective
and the readers in live execution. The raw representation would
change the weight traffic and possibly the reader lead. No live
rate in this experiment includes a representation change.

## Reproduce and check

Follow the [live diagnostic procedure](hy41_fold.md#reproduce-the-live-comparisons)
for the four-rank BF16 deployment with adaptive depth-three DFly.
Use `hy41_spec_fold` with `DGPP_HY41_INTERVAL_ALL=1` and
`DGPP_HY41_BURST_STEPS=43`. Set `DGPP_HY41_ISSUE` to one of
`opening`, `endpoints` or `fork` and keep it fixed for six boots.
Keep the internal block clocks off.

1. Check six replies with `DGPP_HY41_INTERVAL_CHECK=1`. Unset it
   for all other runs. This check adds dependencies.
2. Run 18 replies with `DGPP_HY41_ISSUE_CROSS=1`, then 18 with
   `DGPP_HY41_ISSUE_CROSS=-1` in a fresh boot. Unset it afterwards.
3. Use `hy41_spec_fold_trace` for six whole replies in a separate
   boot. The graph inventory identifies the original producers.
   The timeline reports actual execution of the changed graph.
4. Return to the timing binary for 18 whole replies. Measure the
   decode steps only and record cold prefill separately.
5. Repeat the whole replies with `DGPP_HY41_TRACE_STEPS=43` and the
   pulse-aligned 20 µs counters on all ranks. Use `spec_interval.py`
   with the four files in rank order and `--unsampled` pointing to
   step 4. Use the same wire and release references for all reports.

The [local check](../tools/hy41/fold_check.cpp) exercises gathered
inputs for each rank and width in the unclocked specialization.
Memcheck and Synccheck reported zero errors and Racecheck reported
zero hazards. The [instruction check](../tools/hy41/spec_fold_sass.py)
found identical encodings in the shared bus object across the builds.
The new gathered kernel has 74 unconditional global loads before the
wait, 64 more before the first block barrier and no local loads or
stores. It uses 179 registers per thread with one active block per SM.

The three numerical audits compared 1,786,512,000, 2,432,640,000
and 2,432,640,000 16-bit words, respectively. No bits differed.
The last two audits check both residual updates. All 41 ordered
expert lists matched at every checked step. The timed runs have
no numerical observers. Across the 18 accepted boots, all 252 cold
replies produced identical text with 33/43, 17/29 and 6/10 draft
acceptances at the three positions. All 62 input tokens were computed
every time. Every boot matched the expected binary and showed zero
process swap on all four ranks before and after the requests. The
operation streams were identical across ranks.

These are private diagnostic builds on base
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local changes.
The identifiers below are SHA-256 prefixes of the sorted source
manifest and binaries. Keep these results separate from the
[deployment benchmarks](benchmarks.md).

| Experiment | Sources | Timing | CUPTI |
|---|---|---|---|
| Opening | `765b03329a623e88` | `1de4b66f63fde4e3` | `c70afd1f7d3da886` |
| Endpoints | `ea6140cab3ffb503` | `9e1663ded515b28c` | `2407e5de00136ae6` |
| Fork | `ebe292231e27e32e` | `4f82504e63759591` | `66507b579d73c0aa` |
| Isolated projection | `6b277ff225c498cf` | `7ce4612882e0bcf2` | — |

The checkpoint for the isolated replay was the BF16 snapshot
`0db369642c550cab91645d0c4a6bc1739da2ac0c` of `tencent/Hy4.1-flash`.
Memcheck reported zero errors on the layer 2 replay across all
four slices and all three tested widths. The final build passed
11 Hy4.1 CTest cases, 185 Python diagnostic tests and the kernel
wait audit. After adding the isolated target and extending the trace
report, the timing and CUPTI executables still matched the two
measured Fork binaries byte for byte.
