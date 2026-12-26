# Can the nine indexed layers read ahead too?

**Yes. Waiting until the preceding expert projection finished
gave the best pooled result.** Starting two independent reads
then saved 0.051 ms across the affected windows and 0.065 ms
per step on complete replies. The opening reached 220 GB/s,
but the whole step stayed near 200 GB/s per GPU, about 85.5%
of the continuous-read reference. Starting even earlier slowed
the preceding expert enough to give up much of the saving.

The [reader overlap study](hy41_reader_overlap.md#where-is-the-remaining-difference-concentrated)
found a repeatable schedule difference at the nine indexed
transitions that use five exchanges. The first read for the
next attention layer waited for the output projection of the
previous expert. At the 28 sliding transitions, a change to the
graph lets that read start before the previous expert finishes.

## A test that charges both sides

Use the same Hy4.1 checkpoint on four GB10s with a single client
and adaptive depth-three DFly. Keep Drain at all 28 sliding sites.
Leave the three intervening Engram lookups alone. Keep live routing,
the native projections, all 239 exchanges, verification and the
next draft. Change the nine indexed transitions together.

In each [experimental graph](../tools/hy41/issue_indexed.cuh)
two sequences of immutable reads can run together. The first
reads the pair of output matrices. The second reads the low query,
key/value and token-key matrices. The gate reader waits for both
sequences. The two first readers still depend on the previous
layer's last weight reader. No activation consumer loses a parent.

| Case | First output read | First query read |
|---|---|---|
| Drain | Ordered accumulation | Output product and second output read |
| AtAccum | Ordered accumulation | Ordered accumulation |
| AtDown | Last expert projection completes | Same |
| InDown | Last expert projection launches | Same |

All three interventions use the same two light readers. InDown
allows their immutable loads to run before the dependency wait.
The first comparison against Drain tests the combination of
the fork and the light readers. The other two release changes
can be compared holding the reader code fixed. Check the six
addresses and reader sizes in each clone. In particular the
indexed token-key read of 147,456 bytes remains between the
key/value and gate reads.

The hypothesis predicts an earlier query read and an earlier
finish to useful work. If only the traffic moves, or the previous
expert and following work absorb the saving, the shorter transition
alone gives no reason to adopt the change. Each of the nine sites
is separated from the next by at least one other transition.
This lets us time both neighboring experts without counting any
expert twice. Start at the input gather exit before the first
expert. End at latent sum entry after the following expert. Keep
all remaining graph time, including the draft, in a separate sum.
Measure engine decode on complete replies with no sampling.

## What changed on the GPU?

Follow the [native dependencies and clone activity](../tools/hy41/spec_issue_trace.py)
on each GPU. In a separate CUPTI boot there were 1,548 observations
per schedule across the four GPUs, nine sites and 43 positions.
All times in the next table are in µs from the start of the
preceding expert down projection. Negative shifts in an event
time mean that the event happened sooner from that common origin.

| Schedule | Down end | Accumulation end | First query read starts | Output gather ends | Gate read ends | Gate product ends | Q_B product ends |
|---|---:|---:|---:|---:|---:|---:|---:|
| Drain | 114.61 | 117.33 | 147.89 | 166.23 | 230.48 | 234.17 | 248.30 |
| AtAccum | 114.63 | 117.36 | 118.58 | 173.95 | 209.03 | 231.40 | 245.54 |
| AtDown | 114.77 | 118.04 | 115.86 | 174.53 | 205.48 | 231.80 | 245.55 |
| InDown | 116.36 | 122.66 | 109.62 | 174.68 | 199.45 | 231.23 | 244.47 |

InDown launched both first readers during down every time. It
also delayed ordered accumulation and output delivery. The
token-key reader finished before the low projection grid started
in 23.1% of control observations and 100% of observations in each
of the three interventions. The gate reader finished before the
gate grid started in 0.2%, 32.4%, 50.9% and 93.8% respectively.
Launch timestamps alone do not establish when a grid used a tile.

The second gather sends the low projections to all GPUs. Q_B
is the next query projection. Its weight reader and the attention
gate computation can run alongside that gather. The following
overlaps are intersections between pairs of grid lifetimes in µs.
They share time and cannot be added.

| Schedule | Low gather starts | Low gather ends | Duration | Overlap with gate read | Overlap with gate product | Overlap with Q_B read | Q_B reader duration |
|---|---:|---:|---:|---:|---:|---:|---:|
| Drain | 197.52 | 225.08 | 27.56 | 27.00 | 25.67 | 25.49 | 37.89 |
| AtAccum | 205.97 | 223.39 | 17.43 | 6.13 | 15.69 | 15.52 | 24.45 |
| AtDown | 206.56 | 223.13 | 16.58 | 3.63 | 15.14 | 14.98 | 24.12 |
| InDown | 206.28 | 221.97 | 15.69 | 0.28 | 14.60 | 14.47 | 24.11 |

InDown shortened the low gather grid by 11.87 µs. It started
8.76 µs later. It finished 3.11 µs earlier, and Q_B finished
3.83 µs earlier. The shortening coincided with a large drop in
overlap with the gate reader. More than one grid changed its
timing. These data cannot price the contribution of the gate read
alone. Use the separate runs without profiling to measure the gain.

## Did filling the opening close the gap?

Pair the separate counter run with the first unprofiled whole-reply
comparison. As in the [distributed study](hy41_distributed.md),
compute a gap by subtracting the time to read the measured L2
read misses at 234 GB/s from unsampled GPU time. This calculation
excludes writes. The opening runs from latent sum entry through
output gather exit. The last two columns extend the measurement to
the whole transition and the whole step including inter-step gaps.
All entries are totals over the nine indexed sites per GPU per step,
except for the last column which covers everything.

| Schedule | Opening ms | Opening miss MB | Opening gap ms | Indexed transition gap ms | Whole step gap ms |
|---|---:|---:|---:|---:|---:|
| Drain | 0.3966 | 52.10 | 0.1740 | 0.7322 | 5.1123 |
| AtAccum | 0.4612 | 99.73 | 0.0350 | 0.6942 | 5.0680 |
| AtDown | 0.4390 | 96.55 | 0.0264 | 0.6818 | 5.0809 |
| InDown | 0.4239 | 92.24 | 0.0298 | 0.7120 | 5.1089 |

AtDown closed 85% of the opening gap while making the opening
itself 0.0424 ms **longer**. Its opening rate rose from 131 to
220 GB/s because 44.45 MB moved into that interval. Moving the
boundaries by −5 and +5 µs left a gap of 0.0191 and 0.0348 ms
respectively, against 0.1686 and 0.1755 ms on Drain. This large
change is robust to both shifts.

AtDown moved 12.16 MB out of the low projection phase and
36.91 MB out of the low gather and attention phase. The latter
phase shortened by 0.112 ms even as its gap grew from 0.213
to 0.259 ms. At the earliest release, InDown, the preceding
expert itself gained 1.89 MB per site, or 1.58 / 2.23 MB
with shifted boundaries. Its longer duration consumed much
of the gain that would appear in a transition-only comparison.

Total measured read misses ranged from 6,890.95 to 6,891.27 MB
per step. Traffic largely moved between operations. Measuring
time and traffic at the same boundaries makes the redistribution
visible. To determine how much time was recovered, include
both experts and everything else in the step.

## How much of the savings survived?

Take the eight paired sweeps in the two complete-reply runs.
Each cell is the mean difference against Drain in ms/step.
Negative values represent savings. The two expert columns cover
only the experts immediately adjacent to the nine transitions.
The graph includes all work inside a step, including verification
and drafting. The engine also counts time between steps within
its decode timer.

| Schedule | Preceding experts | Nine transitions | Following experts | All nine windows | Rest of graph | Whole graph | Engine |
|---|---:|---:|---:|---:|---:|---:|---:|
| AtAccum | −0.0010 | −0.0356 | −0.0002 | −0.0368 | −0.0177 | −0.0545 | −0.0558 |
| AtDown | +0.0146 | −0.0682 | +0.0025 | −0.0512 | −0.0123 | −0.0635 | −0.0645 |
| InDown | +0.0575 | −0.0901 | +0.0029 | −0.0297 | +0.0071 | −0.0226 | −0.0238 |

The earliest release saved the most time between experts but
cost 0.058 ms in the preceding expert. Waiting for down to finish
kept a larger part of the gain. AtDown shortened the full windows
in every sweep. All nine sites improved on average in both runs.
The rest of the graph changed by +0.0192 ms in the first run and
−0.0437 ms in the second. Keep those differences visible when
comparing a local result with complete replies.

Eight complete, cold replies per schedule give the following
engine results. The read measure divides 6,890.71 MB per GPU by
the engine step time to credit equal work. Cold prefill is the
median in seconds.

| Schedule | Decode tokens/s | Cold prefill s | Engine ms/step | Fixed MB/time GB/s per GPU | Faster pairs vs Drain |
|---|---:|---:|---:|---:|---:|
| Drain | 66.727 | 0.19920 | 34.5035 | 199.71 | — |
| AtAccum | 66.835 | 0.19900 | 34.4477 | 200.03 | 6/8 |
| AtDown | 66.852 | 0.19885 | 34.4390 | 200.08 | 6/8 |
| InDown | 66.773 | 0.19955 | 34.4797 | 199.85 | 5/8 |

AtDown saved 0.033 and 0.097 ms/step against its own control
in the two runs. The median paired saving was 0.079 ms. AtAccum
was faster than AtDown in the first run and slower in the second.
Their pooled difference was only 0.009 ms. The previous
[Drain study](hy41_distributed.md) measured 66.856 tokens/s on
another build. This is evidence of a small gain within the paired
comparison. It does not establish a new speed record across builds.

One AtDown pair saved 0.302 ms, more than half the sum of the
eight paired savings. Recompute the mean eight times, omitting
one different pair each time. The savings range from 0.031 to
0.093 ms. This checks sensitivity to a single pair. It does not
give a confidence interval. Using 6,890.71 MB at 234 GB/s as a
fixed reference, the excess engine time fell from 5.056 to
4.991 ms/step. That recovers about **1.3% of the difference**.

## Why repeat the reverse rotation?

One reverse rotation ran 1.225 ms slower per step than the forward
rotation across the four schedules. The 216 target exchanges
accounted for 1.011 ms of this difference. Follow the
[late arrival analysis](hy41_distributed.md#how-much-time-coincides-with-one-late-gpu).
Count a GPU as late only when it passes the 25 µs screen and both
neighboring clock bounds. The matched excess compares the time from
one exchange exit to the next across other sweeps at the same
speculative position, exchange and schedule. This measures
association. It cannot assign every change to a single GPU.

Keep the original order of the 16 timed replies when examining
these counts. Each rotation mixes schedules within a reply. The
control and three interventions all saw a surge in late arrivals.
In the first measured reply 270 arrivals were on rank zero and
496 on rank two. Six replies later 470 were on rank one and 555
on rank two. Only 65 were late across all ranks in the final reply.
No increase in thermal slowdown or power cap counters occurred
during the run. The cause of this pattern remains unknown.

Repeat the same reverse order in an independent boot. The first
four columns of measurements pool all four schedules. The last
two are paired changes for AtDown relative to Drain. Times are
ms/step. Each row covers 688 timed steps, or 148,608 target
exchanges, each counted once across the cooperating GPUs.

| Run | Late arrivals | Graph | Target exchanges | Matched excess | Change in nine windows | Change in graph |
|---|---:|---:|---:|---:|---:|---:|
| Forward | 1,000 | 34.454 | 4.003 | 0.063 | −0.026 | −0.010 |
| Reverse | 7,808 | 35.679 | 5.014 | 0.658 | −0.059 | −0.167 |
| Reverse repeat | 980 | 34.530 | 4.005 | 0.063 | −0.047 | −0.041 |
| Complete replies 1 | 1,043 | 34.522 | 4.012 | 0.067 | −0.050 | −0.031 |
| Complete replies 2 | 1,001 | 34.533 | 4.004 | 0.068 | −0.052 | −0.096 |

The large whole-graph improvement in the first reverse run did
not repeat. Of its 0.167 ms, 0.107 ms occurred outside the changed
windows. Across all five runs AtDown won 20 of 20 sweeps in the
nine windows and 16 of 20 across the graph. Only complete replies
with a single schedule contribute to the engine table above.

In the first forward run, InDown reduced the low gather duration
by 10.300 µs/site but increased the time to reach that gather by
10.298 µs/site. Using an earlier starting point changes the apparent
effect of the exchange substantially. The next attention interval
saved 2.176 µs/site. This is why neither a short isolated exchange
nor a fast reader is sufficient evidence for an engine change.

## Reproduction

Use the [reader study procedure](hy41_reader_overlap.md#reproduction-and-checks)
and the same local changes for both diagnostics. Set
`DGPP_HY41_ISSUE=indexed`, `DGPP_HY41_INTERVAL_ALL=1` and
`DGPP_HY41_BURST_STEPS=43`. Keep all four cases in one binary.
Run the audit, the two within-reply rotations, CUPTI, a complete
unprofiled comparison, the counter run and a second unprofiled
comparison. For the independent repeat of the reverse rotation
use `DGPP_HY41_ISSUE_CROSS=-1` again in a fresh process.

Use the same `spec_interval.py --distributed` commands for all
timings and for the counter comparison with the first unprofiled
whole-reply run. The `IndexedCost` rows give paired changes
by sweep. The `ArrivalOrder` rows keep requests in physical
order. The `TransitionGroup` rows show disjoint counter integrals
by layer type. Use `spec_issue_trace.py --reader-only` on the
CUPTI boot to check `IndexedGrid` and `IndexedGather`. Width
zero pools all positions. No alignment between GPU clocks and
exchange clocks is needed for the grid measurements.

The primary checkout was at
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local changes.
SHA-256 prefixes were `37e8d72f31d43828` for the source manifest
at build time, `4ed2431e71f378b9` for the timing binary and
`9b15721b0c22a86b` for the CUPTI binary. Subsequent changes
were to Python analysis, tests and documentation.

The audit compared 2,775,912,000 16-bit words with zero differences.
This includes both ends of all five exchanges at each of the nine
indexed sites. All 41 expert lists matched the independent replay.
The trace contained 470,514 kernel activities per GPU. Across eight
boots, 120 cold requests produced the same response. Each computed
62 prompt tokens, then 99 decode tokens in 43 steps. Draft attempts
were 43, 29 and 10, with 33, 17 and 6 accepted. Every rank had
zero swap and the expected binary. Operation streams agreed.
Thermal slowdown and software power cap counters held steady
during all five unprofiled timing runs.

Both indexed diagnostics rebuilt byte for byte. The native and
replacement readers each had identical instructions in the timing
and trace builds. Both use the first and last 32-bit words of
each 16-byte vector. In the replacement kernel the six static
weight loads, including the predicated tail, precede the dependency
wait. All six follow it in the native kernel. The programmatic
dependency wait audit, folded residual check, 215 analysis tests
and 11 native Hy4.1 tests passed. Reprocessing the unprofiled
runs, CUPTI and counter data preserved the measurements.

These are private experiments on one short code prompt. The GPUs
share a synchronized workload. The large number of observations
cannot establish how well the result transfers to other prompts
or contexts. No serving default changed.
