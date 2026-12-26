# What if we knew which Hy4.1 experts to read ahead of time?

**Keep Drain for this workload.** With the shorter input projection,
an earlier read saved 0.109 ms per speculative step. The same
change on Drain cost 0.091 ms even with perfect expert IDs.
The read finished earlier in both cases. The time it added to
the work feeding the expert determined which schedule won.

The [residual experiments](hy41_residual_pair.md#what-remains-open)
found that a shorter input projection could delay the next expert.
The weights of the first two experts started loading too late to get
the same lead as before. Attempts to accelerate the router moved
the preceding attention work as well. This experiment removes uncertainty about
the next two expert IDs for the weight reader alone.

## Test a real head start

On four GB10s, run the same single-client speculative decode and
keep the real router, selection, table construction, input gather,
expert products and all 239 exchanges. Use the actual adaptive
depth-three DFly work. Test the shorter projection (ShortInput)
and the fastest prior schedule (Drain) separately.

The prediction has three parts.

1. The read should start sooner relative to a point **before**
   any changed dependency. It should also finish sooner. A longer
   lead caused by delaying the expert does not meet this condition.
2. The expert should finish sooner from that same point. Charge
   any added time to the attention reduction, router and gather.
3. The gain should persist to the next latent sum, the whole
   graph in both step rotations and complete unprofiled replies.

Use the first two expert tiles in the real table order. They are
the first ones consumed by the gate and up grid. At each of
28 sliding transitions the native 16-block reader requests
3,538,944 bytes per GPU. Starting it earlier moves 99.09 MB of
requests per step. Even with perfect foreknowledge these reads
compete with other traffic. Their size alone implies no saving.

| Case | Expert IDs used by the weight reader | Reader released by |
|---|---|---|
| Control | Live | Route table |
| AtTable | Recorded | Route table |
| AtMixer | Recorded | Residual update after the attention reduction |
| AtOutput | Recorded | Attention output projection before the reduction |

Compare AtTable with the control to measure the pointer change.
Compare AtMixer and AtOutput with AtTable for the effect of moving
the read. Finally compare both with the control for the net change.
The two table cases retain the native programmatic edge. The earlier
cases use a completion edge from their respective parent. These
comparisons test the resulting schedules, including any changes
in GPU launch order. The original reader still joins at the down
projection. Only the live route table can release the actual
expert calculation.

## Keep the answers independent of the recording

The [graph intervention](../tools/hy41/issue_oracle.cuh) records
two conditioning replies on each rank. The observer runs after
table construction and before the down projection, while the
descriptors are valid. Check the segment IDs, row offsets, tile
counts and speculative widths. For each subsequent step, copy
the second recording at that position to a stable device buffer.
All four cases, including the live control, do the same 672-byte
device copy before the graph timer starts. The engine step and
the GPU time including gaps still cover this work.

Only the two descriptor pointers on the reader can point into the
recording. Check that the packed-weight pointer, bounds, compiled
function, block count and threads per block are unchanged. The
expert kernels retain the live pointers. In a separate audit,
copy the staged descriptors back and compare them against both the
recording and the live expert lists. The [independent check](../tools/hy41/spec_oracle.py)
matches the site, next layer, width, step, count and two IDs in
order against the earlier wire replay. A missing or reordered
pair invalidates the trial.

## Does a head start help ShortInput?

Each row below gives the change from the live ShortInput control,
forward / reverse. A matched sweep uses all 43 speculative positions
and all four ranks. Negative changes save time. The reduction is the
attention sum. Input covers delivery of that sum to entry into the
feed-forward input gather. Expert covers gather exit through the
next latent sum entry. The graph column includes all work within
the step, including work outside the 28 sites.

| Case | Reduction µs/site | Input µs/site | Gather µs/site | Expert µs/site | Graph ms/step |
|---|---:|---:|---:|---:|---:|
| AtTable | 0.00 / −0.21 | 0.00 / 0.00 | +0.05 / −0.06 | +0.10 / +0.09 | +0.025 / −0.015 |
| AtMixer | −0.26 / −0.32 | +1.10 / +1.12 | +4.03 / +4.08 | −8.34 / −8.52 | −0.125 / −0.135 |
| AtOutput | +3.77 / +3.91 | +6.99 / +7.04 | +1.35 / +1.16 | −8.69 / −8.76 | +0.085 / +0.062 |

AtMixer saved time in **all eight** paired sweeps, including
against AtTable (−0.150 / −0.120 ms per step). The mean interval
through the next expert fell at all 28 sites in each rotation.
AtOutput lost all eight comparisons against both controls.
Releasing it earlier saved only another 0.25–0.35 µs in the expert.
The attention reduction and input projection paid several times
that amount.

| Rows verified together | Steps per reply | AtMixer through expert µs/site | AtOutput through expert µs/site |
|---|---:|---:|---:|
| 2 | 14 | −4.04 / −3.67 | +2.81 / +3.28 |
| 3 | 19 | −3.96 / −5.04 | +4.21 / +2.59 |
| 4 | 10 | −3.22 / −3.87 | +2.47 / +3.17 |

### Did the work finish earlier?

Use the end of the value computation as zero on each GPU. It
precedes the attention output projection and all three release
points. Each row averages 4,816 matched site observations in the
CUPTI capture. Times are µs since that fixed origin. The final
column is the fraction of reader grids that finished before the
gate and up grid started.

| Case | Reader starts | Reader ends | Table ready | Gather ends | Gate starts | Gate ends | Next sum starts | Reader done before gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ShortInput | 134.69 | 166.54 | 134.36 | 138.83 | 140.82 | 413.34 | 542.72 | 0.64% |
| AtTable | 133.69 | 165.37 | 133.36 | 137.74 | 139.70 | 412.24 | 541.64 | 0.52% |
| AtMixer | 116.71 | 145.61 | 140.66 | 143.65 | 145.75 | 409.52 | 539.11 | 52.80% |
| AtOutput | 71.06 | 117.97 | 143.81 | 149.70 | 151.55 | 415.23 | 544.73 | 100.00% |

AtMixer advanced reader start by 17.98 µs and finish by 20.93 µs
against ShortInput. The expert started 4.93 µs later. Its first
grid ran 8.74 µs faster and finished 3.82 µs earlier. At entry to
the next latent sum 3.61 µs remained. Against AtTable, the reader
started 16.98 µs sooner and the next sum started 2.53 µs sooner.

AtOutput finished the read 33.58 µs before the gate on average.
The gate itself took 263.69 µs, almost identical to the 263.78 µs
on AtMixer. The gate started 5.80 µs later than on AtMixer. More
lead did little for the consumer and delayed the work feeding it.

The time between the nominal release and actual reader start was
10.63 µs on AtMixer. AtTable and AtOutput took 0.33 and 1.47 µs.
The graph edge alone does not establish when a GPU issues work.
Reader grid completion also cannot establish whether a particular
weight remained resident in cache until the expert used it.

### Whole replies on ShortInput

Each row is four complete cold replies at concurrency one. Decode
uses the engine's decode steps only, including the real verifier
and next draft. The bandwidth estimate divides the fixed 6,890.71 MB
reference volume by the engine step time. It measures equal-work
progress. The recorded-ID cases are diagnostics that depend on
foreknowledge.

| Case | Decode tokens/s | Median cold prefill s | Engine ms/step | Fixed MB/time GB/s per GPU |
|---|---:|---:|---:|---:|
| ShortInput | 66.545 | 0.19985 | 34.5983 | 199.16 |
| AtTable | 66.486 | 0.19950 | 34.6285 | 198.99 |
| AtMixer | 66.755 | 0.19975 | 34.4890 | 199.79 |
| AtOutput | 66.414 | 0.20060 | 34.6663 | 198.77 |

AtMixer beat ShortInput on each comparison by 0.067 to 0.177 ms
per step, averaging 0.109 ms. It beat AtTable by 0.140 ms on
average. This is about the size of the penalty that ShortInput
had incurred against Drain in the previous experiment. Only a
comparison using Drain itself can establish whether the same
intervention helps the faster baseline.

### Where the time and traffic went

Use synchronized 20 µs counter samples on all four GPUs to estimate
L2 read misses per step. Use the separate whole-reply boot for GPU
durations, including gaps within each reply. These GPU boundaries
differ from the engine's accounting. The first two regions omit
other parts of the step such as drafting. Total covers everything.

| Case | Between experts ms | Between MB | Experts ms | Experts MB | Total ms | Total MB |
|---|---:|---:|---:|---:|---:|---:|
| ShortInput | 13.258 | 2,444.07 | 16.968 | 3,695.25 | 34.676 | 6,889.21 |
| AtTable | 13.288 | 2,444.05 | 16.970 | 3,695.28 | 34.706 | 6,889.12 |
| AtMixer | 13.387 | 2,493.10 | 16.732 | 3,646.06 | 34.567 | 6,889.12 |
| AtOutput | 13.576 | 2,524.08 | 16.720 | 3,616.06 | 34.744 | 6,890.00 |

AtMixer shifted about 49 MB of read misses per GPU step out of
the expert region. It spent 0.129 ms more between experts and
0.237 ms less in the experts. Total time fell by 0.109 ms with
0.09 MB fewer read misses. AtOutput moved about 79 MB out of
expert time. It saved 0.249 ms there and added 0.318 ms between
experts. These counters attribute traffic to a time interval.
They cannot identify a particular weight by its address.

## Does the same intervention help Drain?

### Repeat the timeline on one clock

Three captures each logged 472,922 kernel activities on each rank.
The full trace checks whether one clock offset per GPU step can
place all 239 internal exchange intervals inside their corresponding
CUPTI kernel intervals. One step on one rank in each capture had
inconsistent bounds. The conflicts were 3.638 µs on rank 0,
5.275 µs on rank 3 and 0.041 µs on rank 0. The upper bound came
from exchange zero in the first two cases. The third conflict was
between exchanges one and two. The cause remains unresolved.

Exclude every comparison requiring that alignment on Drain.
The [single-clock report](../tools/hy41/spec_issue_trace.py) uses
only CUPTI activity times for both endpoints of each interval.
It retains all ranks, sites and steps, the graph inventory checks
and the verification against the earlier expert lists. Running it
on the successful ShortInput capture reproduced every field of
the original reader report. Unprofiled step rotations and complete
replies use separate boots.

These are differences relative to Drain in µs since the end of
the value computation, with one mean per capture. Each mean uses
4,816 matched site observations per case. Negative is earlier.

| Placement | Capture | Reader starts | Reader ends | Gate starts | Gate ends | Next sum starts |
|---|---:|---:|---:|---:|---:|---:|
| AtMixer | 1 | −23.66 | −14.86 | +11.78 | +10.46 | +10.92 |
| AtMixer | 2 | −28.95 | −20.79 | +3.97 | +1.63 | +1.53 |
| AtMixer | 3 | −28.60 | −20.25 | +4.55 | +2.49 | +2.65 |
| AtOutput | 1 | −61.60 | −45.11 | +9.24 | +7.36 | +7.37 |
| AtOutput | 2 | −62.23 | −45.29 | +8.64 | +6.48 | +6.52 |
| AtOutput | 3 | −62.00 | −45.07 | +8.33 | +6.22 | +6.29 |

AtMixer finished the read before the first expert grid started
in 99.76% of observations, against 2.78% for Drain. The expert
started later by more than its own runtime fell in every capture.
Drain already had a 14.05 µs lead from reader start to gate start,
compared with 6.13 µs on ShortInput. The same read has less time
left to recover on Drain. AtMixer itself began reading about
2.15 µs after the mixer finished on Drain, against 10.63 µs on
ShortInput. The surrounding projection changed both the original
lead and how the new schedule ran.

### Whole replies on Drain

| Case | Decode tokens/s | Median cold prefill s | Engine ms/step | Fixed MB/time GB/s per GPU |
|---|---:|---:|---:|---:|
| Drain | 67.011 | 0.19820 | 34.3576 | 200.56 |
| AtTable | 66.973 | 0.19865 | 34.3767 | 200.45 |
| AtMixer | 66.834 | 0.19740 | 34.4483 | 200.03 |
| AtOutput | 66.579 | 0.19865 | 34.5802 | 199.27 |

AtMixer cost 0.060–0.121 ms per step over Drain and lost all
four comparisons against AtTable as well. AtOutput lost to both
controls in every sweep. In the unsampled whole-reply run, AtMixer
saved 3.26 µs in the expert per site but added 4.86 µs in the
preceding projection and 1.01 µs in the gather. AtOutput saved
3.17 µs in the expert, with 4.02 µs more in the reduction and
6.49 µs more in the input projection.

The 67.011 tokens/s result is a fresh diagnostic measurement of
the existing control. Absolute rates vary between boots. Use
within-boot changes to attribute an improvement to a schedule.

### Why the sign changed

The same four-rank counter analysis gives the following independent
accounting for the Drain experiment. Times and L2 read misses
use the same units and boundaries as for ShortInput.

| Case | Between experts ms | Between MB | Experts ms | Experts MB | Total ms | Total MB |
|---|---:|---:|---:|---:|---:|---:|
| Drain | 13.360 | 2,459.38 | 16.662 | 3,680.66 | 34.433 | 6,889.64 |
| AtTable | 13.369 | 2,460.70 | 16.666 | 3,679.50 | 34.453 | 6,889.84 |
| AtMixer | 13.540 | 2,515.86 | 16.572 | 3,624.04 | 34.524 | 6,889.71 |
| AtOutput | 13.667 | 2,524.41 | 16.574 | 3,615.71 | 34.657 | 6,889.87 |

AtMixer moved about 56.5 MB of read misses from expert time into
the preceding intervals. It saved 0.090 ms on the experts and
added 0.181 ms between them. ShortInput had saved 0.237 ms on
the experts for 0.129 ms of preceding work. On Drain there was
less time to recover and the earlier read cost more.

For the Drain control the difference from streaming 6,889.64 MB
at the 234 GB/s continuous-read reference was 4.991 ms. Of that,
2.849 ms was between experts. These two placements test only
one way of using that interval. They do not establish that the
remaining time is irrecoverable.

### Check the four-row result and run order

Two observations warranted a repeat. The reverse rotation gave
AtMixer a 0.014 ms advantage across the whole graph, and both
rotations favored AtMixer at width four. To isolate width, time
from entry into the attention reduction through entry into the
next latent sum. This starts before AtMixer can issue the read
and excludes the preceding attention computation. The width
columns give µs per site relative to Drain. The last two columns
cover all widths and use ms per step.

| Run | 2 rows | 3 rows | 4 rows | Outside the 28 sites | Whole graph |
|---|---:|---:|---:|---:|---:|
| Forward | +3.287 | +3.840 | −1.612 | −0.010 | +0.050 |
| Reverse | +1.663 | +3.980 | −1.450 | −0.039 | −0.014 |
| Reverse repeat | +2.987 | +3.430 | +0.045 | +0.006 | +0.076 |
| Complete replies | +3.535 | +3.234 | +0.942 | +0.004 | +0.091 |

In the first reverse run the four graph changes were −0.151,
−0.113, +0.046 and +0.161 ms. Time outside the 28 sites fell by
0.039 ms on average, enough to explain the apparent improvement.
In the repeat, the graph lost three of four sweeps against Drain
and all four against AtTable.

At width four alone, the change against AtTable was −0.353,
−2.407, +1.048 and +0.711 µs per site in the same run order.
Each of the four complete-reply sweeps lost against both controls
at that width. Only ten of the 43 steps use four rows. These
results leave the width effect uncertain and give no repeatable
case for a width-specific switch.

We also checked whether the average hid a set of layers that
consistently benefited. For each `Site` row, subtract the time to
the attention sum from the time through the next expert. This
gives the same interval as the width analysis. On ShortInput,
AtMixer saved time at all 28 sites against both controls in each
of three timing runs. On Drain, **no site** saved time in all four
runs against either control. At 25 of 28 sites it cost time in
all four runs against Drain. All sites changed together, so this
comparison cannot isolate the effect of changing one layer alone.

The [reader overlap study](hy41_reader_overlap.md) moves the
same read across the projection and gather boundaries with the
exact IDs and byte count fixed. It then tests a reader that gets
the IDs from the live router before the route table is complete.

## What would real prediction have to achieve?

The early schedules used the exact first pair. Score two simple
alternatives against the independent ordered route lists. Use
positions 2–43 for each of the 28 sites. Count each position once,
regardless of repetitions and rank. Previous reuses the first two
IDs from the last step. Frequent selects the two IDs that appeared
most often in the last eight steps at that site, using all past
steps if fewer than eight are available. Ties favor the most
recent appearance, then the earlier tile. Both use past data only.

| Predictor | IDs in first two slots out of 2,352 | Both in first two out of 1,176 | IDs anywhere in table | Both anywhere in table |
|---|---:|---:|---:|---:|
| Previous | 711 (30.2%) | 91 (7.7%) | 1,013 (43.1%) | 241 (20.5%) |
| Frequent | 217 (9.2%) | 6 (0.5%) | 1,746 (74.2%) | 692 (58.8%) |

These are prediction counts. No schedule using these predictors was
timed. Making the frequently selected experts the first two tiles
would require changing the execution order while preserving the
model's accumulation order. Even with that freedom the eight-step
predictor missed 606 of 2,352 IDs. At 1,769,472 bytes per expert,
the unmatched requests average 25.53 MB per GPU per step. At the
234 GB/s reference, reading that much data would take about
0.109 ms. This scale is comparable to the entire perfect-ID gain
on ShortInput. Actual extra traffic depends on cache behavior,
and any prediction and reordering work would also need timing.

## Reproduction and scope

Follow the [six-boot procedure](hy41_residual_pair.md#reproduction-and-validation)
with `DGPP_HY41_ISSUE=oracle-input` for ShortInput or
`DGPP_HY41_ISSUE=oracle` for Drain. Use the same four-GPU
deployment, checkpoint, cold code prompt, 43-step burst and
single client. Pass the timing binary for audits, both within-reply
step rotations, whole-reply timing and counter collection. Use the
trace binary only for CUPTI. The graph setup logs the actual
reader edges, grid dimensions, parent, layer and payload.

```sh
python3 tools/hy41/spec_issue_trace.py --oracle-only "$trace" "$reference" "$wire"
python3 tools/hy41/spec_interval.py "$rotation" --reference "$reference" --wire "$wire" --audit "$audit" --distributed
python3 tools/hy41/spec_interval.py "$sampled" --reference "$reference" --wire "$wire" --audit "$audit" --distributed --unsampled "$whole" --counters "$sampled"/pm{,12,13,14}.raw
```

The `KnownPair` rows use one clock, with width zero pooling all
speculative widths. The `History` rows use independent expert lists.
`MixerSweeps` groups the unsampled change by scalar graph ID. Read
width from `SPEC_SHAPE`. For the full cross-clock analysis use
`--route-windows` in place of `--oracle-only` and require the
registration check to pass. Treat a failure as invalidating every
result that combines the two clocks.

Both experiments used the same primary checkout with local changes
at `a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e`. The SHA-256 prefixes
are `611d3d127666fcff` for the source manifest at build time,
`85cf3d948a2ff033` for the timing binary and `c2360ece0d7b2996` for
the CUPTI binary. The extra reports and tests changed Python only.

The two audits compared 5,037,312,000 16-bit words with zero
differences. The routes of all 41 layers matched the independent
replay. All 38,528 staged pairs across the four cases, four ranks
and two audits agreed with the live lists. In 15 boots all 198
requests had zero cached prompt tokens and identical replies.
Each used 62 prompt tokens, 43 decode steps and 99 decode tokens.
Draft attempts were 43, 29 and 10 at successive depths, with 33,
17 and 6 accepted. Every boot passed the checks for matching
operation streams, zero swap and the expected binary on every rank.
Thermal slowdown and software power cap counters held steady
across all seven unprofiled timing boots.

Both diagnostic binaries rebuilt byte for byte. The native reader
had identical machine code in both. All 205 analysis tests, the
programmatic dependency wait audit, the folded residual check and
11 Hy4.1 native tests passed. Reprocessing the seven timing boots
with the width report preserved the earlier paired measurements.

These are private diagnostics on one short code prompt. The ranks
synchronize, and repeated steps use the same routing sequence.
Neither the observation count nor the number of boots measures
variation across prompts. No serving default changed.
