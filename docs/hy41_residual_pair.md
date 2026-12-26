# Can the next two projections run during the residual updates?

**Keep Drain for the single-client workload tested here.** The
new kernels did overlap the residual updates. A shorter feed-forward
projection saved about 4.5 µs at each changed site, then cost about
10 µs in the next expert. Following that expert from a fixed
starting point caught a misleading improvement in a second test.
It ran 5.13 µs faster but started 5.12 µs later. The results
limit the schedules tested here. They leave open whether a
different dependency structure can move the finish time forward.

The [full-step accounting](hy41_distributed.md#which-parts-of-the-40-transitions-still-have-room)
identified two regions with a combined 1.41 ms difference from the
continuous-read reference. That estimate covers 40 transitions. It
includes concurrent work and gives no guarantee of a 1.41 ms saving.

This proof of concept changes the 28 ordinary sliding transitions
in Hy4.1 Flash. At both boundaries the residual update produces a
normalized row. The first consumer projects queries and keys/values.
The second produces the latent input for routed experts and the
gated input for shared experts. It shares its start window with the
router. Both consumers have 3,072 input channels.

## Mechanism and decision rule

Can all weight preparation for a projection finish while the previous
operation is still producing the input? If so, the consumer should
finish sooner after its input is ready. Check the start and end of
the producer as well. Earlier preparation can slow the producer or
compete with the reader for the next attention gate. Require the
saving to survive the following expert, both step rotations, and
complete replies with speculation enabled. Keep individual changes
separate so a loss on one path cannot mask a win on the other.

The [consumer kernel](../tools/hy41/relay_projection.cuh) assigns
three warps to each eight-channel output tile. Each warp loads and
expands one third of the lossless packed weights before waiting for
the activation. After the wait, warp zero runs the first 64 tensor
instructions and passes the four FP32 accumulator values per lane
through shared memory. The next two warps continue that exact sum.
This keeps all 192 instructions in order, including across the two
handoffs. The final warp rounds once. The gate and up pair retain
their separate BF16 rounding before the shared activation.

| Consumer | Blocks × threads | Registers/thread | Local bytes/thread | Resident blocks/SM |
|---|---:|---:|---:|---:|
| Original query and KV | 13 × 128 | 159 | 0 | 3 |
| Three warps per tile | 50 × 96 | 168 | 48 | 4 |
| Original feed-forward input | 48 × 96 | 156 | 0 | 4 |
| Two three-warp groups per block | 72 × 192 | 168 | 56 | 2 |

## Isolate the available overlap

The [local check](../tools/hy41/residual_pair_check.cpp) puts a
[controlled delay](../tools/hy41/residual_pair_check.cu) before
each consumer. Both kernels receive the same programmatic release
before the delay. The table includes the delay and uses hot weights.
Each entry uses checkpoint layers 2 and 21, all four TP4 slices and
widths one through four. Each of the 32 cases takes the median over
eight alternating measurements of 16 pairs each. The last column
is the median paired difference across cases, in microseconds.

| Consumer | Delay µs | Original µs | Three warps µs | Change µs |
|---|---:|---:|---:|---:|
| Query and KV | 0 | 15.862 | 18.806 | +2.949 |
| Query and KV | 7 | 22.614 | 18.934 | −3.645 |
| Query and KV | 14 | 29.628 | 25.404 | −4.212 |
| Feed-forward | 0 | 17.314 | 20.342 | +2.946 |
| Feed-forward | 7 | 23.156 | 20.340 | −2.857 |
| Feed-forward | 14 | 30.136 | 25.075 | −5.119 |

The dependency is essential. Both replacements cost about 3 µs
extra when the input is ready immediately. At 7 µs, direct
handoffs with named barriers removed the compiled local traffic
but changed the two savings to 1.91 µs and a **loss** of 1.54 µs.
Staging the successor warps' activations with asynchronous copies
gave a 2.08 µs saving and a 0.77 µs loss. Those versions changed
both the synchronization and load schedule, so these results do
not isolate the cost of local memory. Use the faster version with
block barriers for the distributed tests.

## Do the live kernels actually overlap?

Use the [Drain schedule](hy41_distributed.md#start-attention-while-the-preceding-experts-finish)
as the control. Keep the residual kernels, existing readers, all 239
exchanges and the complete adaptive depth-three DFly path fixed.
Change either consumer alone or both together. These are means over
4,816 observations per row in an independent CUPTI capture. Times
in µs use the end of the exchange as zero, except for the last column,
which starts at the end of the residual update.

| Consumer | Case | Residual ends | Projection starts | Projection ends | After residual |
|---|---|---:|---:|---:|---:|
| Query and KV | Drain | 14.10 | 2.41 | 31.98 | 17.87 |
| Query and KV | Low | 14.24 | 2.44 | 41.21 | 26.97 |
| Query and KV | Both | 14.32 | 2.51 | 41.45 | 27.13 |
| Feed-forward | Drain | 6.97 | 2.81 | 31.36 | 24.39 |
| Feed-forward | Input | 10.85 | 2.83 | 46.74 | 35.89 |
| Feed-forward | Both | 10.74 | 2.75 | 46.68 | 35.94 |

Both projections started before their producer finished in every
observation. These are grid starts, which say nothing about the last
block to run. Low had 11.80 µs of overlap. Its weight readers
finished 55.53 µs before the residual finished on average. Its own
grid still took 38.76 µs, up from 29.57. In Input, 3.88 µs of the
extra 15.38 µs elapsed **in the residual update itself**. The grid
started at nearly the same time after delivery. Its extra overlap
came from delaying the producer. The feed-forward weight reader
ended 4.89 µs after that producer on average.

## Does the next expert recover the cost?

Rotate the four cases at each position within replies in both
directions. Each cell shows forward / reverse against Drain in
the same boot. The first five columns of changes are µs per site.
The expert column includes everything from latent sum entry to the
next latent sum entry. The final column covers the entire GPU graph
in ms per speculative step. Each direction includes four sweeps.

| Change | After output delivery | Low gather | Attention | Feed-forward projection | Through next expert | Graph ms |
|---|---:|---:|---:|---:|---:|---:|
| Low | +9.56 / +9.48 | −1.25 / −1.28 | +2.56 / +2.90 | −0.28 / −0.17 | +11.89 / +11.55 | +0.350 / +0.305 |
| Input | +0.05 / +0.07 | +0.31 / +0.41 | −0.36 / −0.43 | +15.67 / +15.70 | +18.03 / +16.98 | +0.499 / +0.442 |
| Both | +9.60 / +9.55 | −1.35 / −1.59 | +2.58 / +3.09 | +15.48 / +15.67 | +29.22 / +28.13 | +0.810 / +0.757 |

Every change slowed the graph in every sweep. The combined penalty
differed from the sum of the individual penalties by −0.039 and
+0.010 ms. In the two directions, 28 times the measured changes
through the next expert account for 0.818 and 0.788 ms. The rest
of the graph returned only 0.008 and 0.031 ms respectively.

## Check complete replies

Keep one case for every step of the reply. Each row covers four cold
replies to the same 62-token code prompt in a balanced order after
two conditioning replies. The engine committed 99 decode tokens in
43 steps for every reply, attempting 43, 29 and 10 drafts at the
three depths and accepting 33, 17 and 6. Decode excludes prefill.
The bandwidth column divides the fixed 6,890.71 MB reference volume
by the engine step time. It is a useful comparison at equal work.

| Case | One-client decode tokens/s | Median cold prefill s | Engine ms/step | Fixed MB/time GB/s per GPU |
|---|---:|---:|---:|---:|
| Drain | 66.834 | 0.20065 | 34.4483 | 200.03 |
| Low | 66.242 | 0.19855 | 34.7564 | 198.26 |
| Input | 65.965 | 0.20000 | 34.9023 | 197.43 |
| Both | 65.334 | 0.19925 | 35.2395 | 195.54 |

Both added 0.702–0.900 ms per step across the four paired
comparisons. Thermal slowdown and software power cap counters did
not increase on any rank during the three timing boots.

In a separate synchronized 20 µs counter run, read misses rose
from 6,890.45 to 6,902.96 MB per GPU step. That difference costs
0.053 ms at 234 GB/s. GPU time including within-reply gaps rose
from 34.526 to 35.317 ms in the uninstrumented companion. Subtracting
the reference time for those bytes leaves **0.738 ms more** time
unaccounted for by volume. The GPU time between experts rose
0.778 ms. The two regions containing the changed consumers, including
the input gather, rose 0.754 ms across the 40 transitions.

## Why did the isolated result reverse?

The local benchmark had repeatedly executed one kernel on the same
addresses. The actual graph has over 1,800 kernels per step. The
[pressure test](../tools/hy41/residual_pair_check.cpp) measures
one delayed pair at a time. Before the timing event, run the same
pair, optionally scan 72 MiB of unrelated data on a GPU with 24 MiB
of L2, and optionally read selected arrays back. Finally run 4,096
dependent FMAs in one block per SM. The short version executes
eight compiled FMAs in a loop. The long version has 4,096 compiled
FMAs. Both store one float per block. The scan, reload and FMAs
are outside the event interval.

These are median changes against the original projection, in µs,
using the first decoder and register allocation. The query and KV
delay is 14 µs and the feed-forward delay is 7 µs. Each comparison
uses 32 layer, slice and width combinations and 12 balanced samples
per combination. Single-pair event times in this test cluster about
2 µs apart. Use them to distinguish large changes.

| Preparation | Query and KV, loop | Query and KV, long | Feed-forward, loop | Feed-forward, long |
|---|---:|---:|---:|---:|
| Repeat the same pair | −4.10 | −4.10 | −4.03 | −4.08 |
| Scan unrelated data | +6.50 | +10.14 | +19.38 | +20.55 |
| Scan, reload packed weights | +6.12 | +8.50 | +15.92 | +16.40 |

The third row reproduces most of the distributed penalty on one GPU.
The long instruction stream alone did little with hot data. The
data sweep alone reversed the sign. The sweep can also evict code,
local stack data and other inputs. It cannot identify an individual
cache miss.

## Try different resource limits at the two consumers

A [shorter decoder](../tools/hy41/relay_compact.cuh) keeps a loop
over the rare literal weights. In the first compile the two compact
kernels fell from around 15,000 to 3,200 static instructions. They
also used 182 and 186 registers and no local stack. That helped the
small grid but restricted the larger grid to one block per SM.

Give the long decoder space to use more registers, then require
two blocks of 192 threads or four blocks of 96 threads for the
short decoder. Apply both policies to both matrices in the local
test. The two policies change several aspects of the generated
code. A difference between them cannot be attributed solely to the
number of registers or to the number of instructions.

With the short decoder and two blocks per SM, try different reloads
of the feed-forward input with the 7 µs delay, the large instruction
stream and the unrelated scan. Median time in µs follows. All columns
hold the same weights and arithmetic fixed within each kernel.

| Data reloaded | Original | Short decoder |
|---|---:|---:|
| Packed weights | 26.84 | 30.50 |
| Plus row descriptors | 26.81 | 30.50 |
| Plus rare literals instead | 28.35 | 30.49 |
| Plus all auxiliary weight arrays | 27.99 | 30.72 |
| Plus activation alone | 26.38 | 20.22 |
| Plus activation and all auxiliary arrays | 26.34 | 20.48 |

Only the activation reload recovered the large reduction. This
experiment reuses a read-only input. The model writes a fresh one.
In the final local control, a single warp writes the activation
after the delay. Each call includes that copy. The preconditioner
can warm the copy source, but only the producer writes the buffer
used by the projection. The timing harness and the four-GPU build
share the same compiled projection object.

| Consumer | Reload | Original µs | Long, 226 registers µs | Short, 168 registers µs |
|---|---|---:|---:|---:|
| Query and KV | Packed | 46.86 | 34.84 | 40.86 |
| Query and KV | Packed and source | 38.66 | 26.55 | 31.59 |
| Feed-forward | Packed | 39.83 | 41.74 | 33.55 |
| Feed-forward | Packed and source | 30.58 | 40.70 | 25.35 |

Select the long decoder for query and KV and the short one for
feed-forward input. These are **WideLow** and **ShortInput** below.
Both allow two blocks per SM. WideLow has no local stack and
ShortInput uses 64 bytes per thread. Both access activations
only after the producer dependency wait. Test them individually
and jointly against the same Drain control.

## Follow the next expert to completion

The shorter input projection **did** speed up its own stage. It
also made the next expert slower at all 28 sites in both directions.
Numbers before the slash are forward rotations. The input column
starts at delivery of the attention reduction. The next expert
starts at input gather completion and ends at latent sum entry.

| Change | Low µs | Input µs | Input gather µs | Next expert µs | Whole graph ms |
|---|---:|---:|---:|---:|---:|
| WideLow | +0.78 / +0.98 | −0.18 / −0.26 | −0.06 / +0.04 | +0.01 / +0.23 | +0.045 / +0.096 |
| ShortInput | +0.04 / +0.05 | −4.40 / −4.62 | −0.53 / −0.82 | +10.19 / +10.69 | +0.131 / +0.150 |
| Joint | +0.76 / +1.03 | −4.50 / −4.77 | −0.48 / −0.68 | +10.25 / +10.43 | +0.195 / +0.177 |

The [kernel trace](../tools/hy41/spec_issue_trace.py) follows the
router through selection, table construction, the reader for the
first two experts, both expert products, and ordered accumulation.
The first product needs the unpacked input and route table. The
second needs the first product and the reader. Measure the last
parent at each join and keep negative launch gaps if kernels overlap.

| Mean per site in µs | Drain | ShortInput |
|---|---:|---:|
| Residual ends after attention delivery | 6.77 | 10.62 |
| Input projection ends after delivery | 31.29 | 26.29 |
| Router starts after residual | 0.78 | 1.55 |
| Table ready after residual | 30.13 | 28.39 |
| Reader starts before first expert grid | 17.69 | 9.00 |
| Gather exit to last parent of first expert grid | 1.77 | 1.79 |
| Last parent to first expert grid start | 0.39 | 0.27 |
| Gate and up grid | 262.36 | 272.37 |
| Gap to down grid | 0.19 | 0.20 |
| Down grid | 124.83 | 124.83 |
| Down exit to accumulation exit | 4.70 | 4.70 |
| Accumulation exit to next latent sum | 0.49 | 0.50 |
| Gather exit through next latent sum entry | 394.73 | 404.66 |

The first expert grid alone grew by 10.01 µs. The route table was
the last parent in 5.61% of observations versus 0.21%, but that
added little time before the first grid started. At widths 2, 3
and 4 the reader lost 7.73, 8.56 and 10.28 µs of lead. The first
grid grew by 9.37, 8.95 and 12.93 µs. The correspondence suggests
a useful intervention. Timing alone cannot establish causality.

| Case | One-client decode tokens/s | Median cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Drain | 66.750 | 0.19960 | 34.4919 |
| WideLow | 66.614 | 0.19885 | 34.5622 |
| ShortInput | 66.522 | 0.19995 | 34.6099 |
| Joint | 66.416 | 0.19955 | 34.6651 |

Joint cost 0.173 ms per step over Drain. The combined change lost
all four whole-reply sweeps. ShortInput alone lost three of four.

### Limit the accounting to the changed sites

The first 28-site control below is the Drain measurement in the
second executable. Its GPU time was 34.568 ms per step, including
within-reply gaps, with 6,890.90 MB of read misses. That gives a
5.120 ms difference from the 234 GB/s reference. In that same boot,
the two residual regions accounted for 1.399 ms across all 40
transitions. Only **0.945 ms** was at the 28 sites changed here,
18.5% of the whole difference. Moving the integration cuts 5 µs
each way gives 0.936–0.941 ms at those sites. Even if we recovered
all 0.945 ms, about 4.17 ms would remain elsewhere.

| Cost per GPU step | Drain | ShortInput | Change |
|---|---:|---:|---:|
| Two regions at 28 sites, ms | 2.246 | 2.100 | −0.146 |
| Same regions, read misses MB | 304.41 | 284.68 | −19.74 |
| All work between experts, ms | 13.418 | 13.262 | −0.156 |
| All work between experts, read misses MB | 2,460.89 | 2,444.75 | −16.14 |
| Experts, ms | 16.710 | 16.986 | +0.276 |
| Experts, read misses MB | 3,680.09 | 3,696.19 | +16.10 |
| Entire step, ms | 34.568 | 34.687 | +0.119 |
| Entire step, read misses MB | 6,890.90 | 6,890.74 | −0.16 |

The extra 16.10 MB during expert work costs only 0.069 ms at
the reference rate. Volume alone accounts for about one quarter
of the expert increase at that rate. Cutting the preceding stage
also changed when the first tiles could be read. Relative to the
end of the attention reduction, the reader started 2.13 µs later
while the first expert started 6.56 µs earlier in the trace.
Together these changes removed 8.69 µs of lead.

## Give the router part of the feed-forward read budget

The first two experts require 3.54 MB of gate and up weights per
GPU. Test whether an earlier routing decision lets their reader
recover the lost lead. Reassign the 1,769,472 bytes of the latent
projection in the existing 4 MiB window to the first 288 of the
512 router rows. This is 7.56 µs of reads at 234 GB/s. The latent
projection still needs its weights. It will have to read them
itself, so charge the time through the next expert and full step.

The [graph change](../tools/hy41/issue_projection.cuh) substitutes
one source pointer. Keep the same reader code, thread count, grid
size, other arguments, byte count, edges and joins. Width two has
a dedicated reader for this slice. Widths three and four interleave
the slice with the gate and up reads. Width one already has a
router reader and stays unchanged by this substitution. Cross
the pointer change with the ShortInput change on the same graph.

### Distinguish an earlier read from a later expert

The two directions of the uninstrumented step rotation compare
the pointer substitution against the same consumer without it.
Negative changes are faster.

| Consumer | Input projection µs/site | Next expert µs/site | Full graph ms/step |
|---|---:|---:|---:|
| Original | +2.73 / +2.31 | −2.42 / −2.27 | +0.046 / +0.054 |
| ShortInput | +5.20 / +5.31 | −4.90 / −4.82 | +0.004 / +0.038 |

The expert region recovered nearly 5 µs in the second row. Anchor
each grid to **the same preceding attention reduction exit** before
crediting that saving to the new read. The following trace uses
4,816 matched positions per case. All times are µs.

| Case | Residual ends | Router starts | Router ends | Expert reader starts | First expert starts | First expert ends |
|---|---:|---:|---:|---:|---:|---:|
| Drain | 7.12 | 7.97 | 30.58 | 37.67 | 51.59 | 313.13 |
| RouterRead | 6.90 | 7.92 | 28.85 | 36.01 | 54.35 | 314.34 |
| ShortInput | 10.90 | 12.59 | 32.82 | 39.71 | 46.12 | 318.90 |
| Combined | 14.31 | 16.64 | 32.05 | 39.13 | 51.24 | 318.89 |

On ShortInput the router itself ran 4.83 µs faster but started
4.06 µs later. The reader gained 5.70 µs of lead, with only
0.58 µs coming from starting earlier. The first expert started
5.12 µs later, ran 5.13 µs faster and finished within 0.02 µs of
its old time. The next latent sum started 448.58 µs after delivery
versus 448.63 µs. This intervention failed to advance the reader
by the intended amount.

| Case | One-client decode tokens/s | Median cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Drain | 66.725 | 0.19935 | 34.5047 |
| ShortInput | 66.404 | 0.20035 | 34.6715 |
| RouterRead | 66.708 | 0.20030 | 34.5134 |
| Combined | 66.374 | 0.19955 | 34.6872 |

RouterRead and Drain differed by just 0.009 ms per step. The
sign varied across sweeps. ShortInput and Combined each lost all
four comparisons with Drain.

The pointer change shifted work across the measurement boundary.
On ShortInput the counter run attributed 3,695.90 MB of read
misses per GPU step to the experts versus 3,682.10 MB on Combined.
The whole step differed by only 0.22 MB on a total of 6,889 MB.
In the unprofiled companion, time between experts grew 0.147 ms
while expert time fell 0.126 ms. Neither the local reader lead
nor the decrease in expert bytes predicted a whole-step saving.

## Preserve the input reads and give the router a separate branch

Keep ShortInput and all 4 MiB of the existing input reads. Add
a separate read of the same 288 router rows using the native
16-block light reader. Its only parent is the attention output
projection in AfterOutput and the preceding value computation in
AfterValue. The latter allows the reader and the attention output
projection to run together. The reader uses immutable data.
No computation has to wait for it. The entire graph still has
to finish every kernel. Keep width one unchanged.

This comparison tests whether the cost of giving up the original
latent read masked a useful earlier routing decision. Require the
reader for the selected experts to start sooner relative to the
end of the value computation, before either intervention. Then
check the absolute end of the first expert computation, the entry
to the next latent sum and the unprofiled step. A reader that
finishes before the router starts can still slow a concurrent
attention projection.

In both step rotations the first placement slowed the reduction
by almost exactly the time saved on the following expert. Moving
it earlier charged attention even more. The first five columns
compare against ShortInput in µs per site. The graph column is
ms per step. As before, values show forward / reverse.

| Extra reader | Attention | Reduction | Input projection | Next expert | Through next expert | Graph ms |
|---|---:|---:|---:|---:|---:|---:|
| AfterOutput | +0.04 / −0.06 | +4.21 / +4.14 | −0.35 / −0.25 | −4.28 / −4.29 | −0.07 / +0.56 | −0.008 / +0.035 |
| AfterValue | +9.18 / +9.03 | −0.35 / −0.37 | −1.63 / −1.54 | −3.30 / −3.28 | +3.52 / +4.06 | +0.093 / +0.129 |

Check for a narrow win hidden in the mix of speculative widths.
These changes through the next expert are against **Drain**, in
µs per site. Width comes from the executed graph. No changed
width beat Drain in either direction.

| Rows verified together | ShortInput | AfterOutput | AfterValue |
|---|---:|---:|---:|
| 2 | +4.83 / +5.70 | +6.04 / +6.47 | +8.41 / +9.15 |
| 3 | +4.68 / +6.64 | +4.44 / +5.82 | +7.76 / +9.79 |
| 4 | +4.61 / +5.10 | +3.08 / +8.02 | +8.88 / +11.73 |

The CUPTI trace captured 472,922 activities per rank. The extra
router read finished before the router began in 99.85% of cases
for AfterOutput and 100% for AfterValue. It finished on average
19.85 and 48.18 µs before the router began. In the same trace,
the router's own time fell from 20.14 µs on ShortInput to 14.27
and 14.88 µs. These timings do not establish cache residency.

The time origin changes the conclusion. Measured from the end
of the attention reduction, the selected experts' reader started
5.38 and 5.47 µs earlier than on ShortInput. The reduction itself
moved. Measured from **the end of the value computation**, the
reader started only 0.28 µs earlier on AfterOutput and 3.07 µs
later on AfterValue. Here are means in µs over all 4,816 matched
site observations per case using that earlier origin.

| Case | Output ends | Reduction ends | Expert reader starts | First expert starts | First expert ends | Next latent sum starts |
|---|---:|---:|---:|---:|---:|---:|
| Drain | 70.15 | 95.06 | 132.62 | 146.38 | 408.86 | 538.80 |
| ShortInput | 70.11 | 95.24 | 134.79 | 141.09 | 414.31 | 544.31 |
| AfterOutput | 70.06 | 100.34 | 134.51 | 145.67 | 414.05 | 543.75 |
| AfterValue | 79.28 | 103.79 | 137.86 | 147.71 | 417.00 | 546.73 |

Both variants gave the reader more time before the first expert
began. In each case the first expert **began later**. AfterOutput
gained 0.56 µs through the next latent sum in the single trace.
The sign changed between rotations in the separate timing runs.

| Case | One-client decode tokens/s | Median cold prefill s | Engine ms/step |
|---|---:|---:|---:|
| Drain | 66.705 | 0.19980 | 34.5151 |
| ShortInput | 66.431 | 0.19965 | 34.6576 |
| AfterOutput | 66.364 | 0.19965 | 34.6924 |
| AfterValue | 66.258 | 0.20075 | 34.7477 |

Each alternative lost all four whole-reply comparisons against
Drain. AfterOutput differed from ShortInput by +0.035 ms on
average, with both signs present across sweeps.

### Account for the extra reads

Both placements request an additional 49.55 MB per GPU per step
across all 28 sites. The actual change in L2 read misses depends
on where the read runs. In the following table, times are from
the companion without counters, in ms per GPU step. The MB
figures are from the separate 20 µs samples. The GPU step includes
within-reply gaps and has different boundaries from the engine step.

| Case | Attention ms | Reduction ms | Between experts ms | Experts ms | Total ms | Total MB |
|---|---:|---:|---:|---:|---:|---:|
| Drain | 7.093 | 0.843 | 13.442 | 16.701 | 34.594 | 6,890.79 |
| ShortInput | 7.093 | 0.843 | 13.293 | 16.995 | 34.736 | 6,890.48 |
| AfterOutput | 7.100 | 0.964 | 13.429 | 16.875 | 34.773 | 6,890.34 |
| AfterValue | 7.348 | 0.831 | 13.478 | 16.899 | 34.828 | 6,917.54 |

Attention and reduction are parts of the time between experts.
AfterOutput moved 37.12 MB into the reduction and removed 16.90 MB
from the experts relative to ShortInput. The step total fell only
0.14 MB. AfterValue added 55.56 MB during attention and 27.06 MB
overall. The earliest placement had a smaller difference from the
continuous-read time than AfterOutput, yet took longer to decode.
Increasing the bytes read can improve a bandwidth ratio without
advancing the result. Keep the fixed-volume rate and time to the
next usable result alongside the memory counters.

## Check whether the same variant wins anywhere

The [earlier opening study](hy41_opening.md#why-do-the-first-three-sites-have-more-time)
already distinguished the first three sites from the other 25.
They have unusually long upstream work. Check WideLow on those
groups separately. The columns below use paired changes in µs
per site against Drain, averaged within each timing boot. The
projection starts at output gather delivery. The longer interval
runs from latent sum entry through the next latent sum entry.

| Sites | Timing boot | Projection | Through next expert |
|---|---|---:|---:|
| First three | Forward | −2.75 | −0.40 |
| First three | Reverse | −2.78 | −0.07 |
| First three | Whole replies | −2.77 | −3.76 |
| Other 25 | Forward | +1.21 | +1.59 |
| Other 25 | Reverse | +1.43 | +3.55 |
| Other 25 | Whole replies | +1.35 | +3.02 |

Exchange 13 alone finished the longer interval earlier in 11 of
12 paired sweeps. It was the only site with a mean saving in
both step rotations. The three sites together saved time in
3 of 8 step rotation sweeps and 4 of 4 whole-reply sweeps.
This is an exploratory finding. The variant was enabled
on all 28 sites at once, so a per-site saving can include an
effect from an earlier layer. A test confined to the first three
would be needed to establish a selective dispatch benefit.

This is also a case where instrumentation matters. In the single
CUPTI capture the WideLow interval from output delivery to low
gather entry fell by 0.62 µs across all sites. In the three
unsampled boots it grew by 0.78, 0.98 and 0.91 µs. The trace
locates the grids and confirms that they overlapped. The repeated
unsampled comparisons decide whether to use the schedule.

## What remains open

The reader for the selected experts did not start substantially
earlier in either router experiment once we included the work
upstream. The [known expert pair experiment](hy41_expert_reads.md)
subsequently replayed the verified expert identities in the
reader alone. It kept the real router, selection, gather, products
and communication. Starting the read earlier recovered time on
ShortInput and increased latency on Drain. The open question is
how to schedule the read alongside the projection and gather.
Serving would also need a way to obtain the identities in time.

## Reproduction and validation

Use the Hy4.1-only diagnostic targets in a release build. The
[local check](../tools/hy41/residual_pair_check.cpp) reads BF16
checkpoint slices and packs them with the native encoder. Use
snapshot `0db369642c550cab91645d0c4a6bc1739da2ac0c` of
`tencent/Hy4.1-flash`. The two delayed variants use the same
64-bit global timer on the GPU.

```sh
cmake --build "$build" --target hy41_residual_pair_check hy41_spec_fold hy41_spec_fold_trace -j6
check="$build/hy41_residual_pair_check"
"$check" --check "$snapshot" 2 3 4 6 7 8 10 12 14 15 16 18 19 20 22 23 24 26 27 28 30 32 34 35 36 38 39 40
"$check" "$snapshot" 2 21 > "$tmp/hot"
"$check" --pressure "$snapshot" 2 21 > "$tmp/pressure"
"$check" --produced "$snapshot" 2 21 > "$tmp/produced"
for test in hot pressure produced
do
  python3 tools/hy41/spec_residual_pressure.py "$tmp/$test"
done
cuobjdump --dump-sass "$build/CMakeFiles/hy41_tile_attention.dir/src/models/hy41/attention.cu.o" > "$tmp/kernels"
python3 tools/hy41/spec_relay_sass.py "$tmp/kernels"
```

The current checker compares the native kernel, the long decoder
allowing 226 registers and the short decoder requiring two or four
blocks. The initial two-way measurements used the earlier object
with the compiler's default register policy. Keep that distinction
when comparing the tables. With `--check`, poison the destination
and the activation before launching the graph and write the
activation from the delay kernel. All 896 layer, slice, consumer
and width combinations matched bit for bit. Compute Sanitizer's
Memcheck, Synccheck and Racecheck reported zero errors or hazards
on layer 2. The [instruction check](../tools/hy41/spec_relay_sass.py)
counts static paths, including the alternative raw-weight path.
Each warp executes 24 packed vector loads or 32 raw ones, followed
by the wait, 32 activation vector loads and 64 tensor instructions.

In the pressure test, modes 0 and 1 mean repeated and scanned.
Mode 2 reloads packed weights and 3 reloads all inputs. Modes
4 and 5 repeat 2 and 3 after executing the same code on disjoint
copies. Modes 6–9 add row descriptors, literals, the activation
or all auxiliary weights to mode 2. With `--produced` the activation
reload warms the copy source. Wide 0 and 1 select the short and
long FMA streams respectively. The event interval excludes all
conditioning work. These tests do not measure service throughput.

For the [four-GPU diagnostic](hy41_opening.md#reproduce-and-check),
set `DGPP_HY41_INTERVAL_ALL=1` and `DGPP_HY41_BURST_STEPS=43`.
Set `DGPP_HY41_ISSUE` to `relay`, `compact`, `balance` or `supplement`.
Run six independent boots per experiment with the same deployment
and one client. Follow the [distributed analysis](hy41_distributed.md#reproduce-and-validate)
for synchronized PM sampling and the two fixed references.

1. Audit six cold replies with `DGPP_HY41_INTERVAL_CHECK=1`.
   Unset it afterwards. The observers add dependencies.
2. Time 18 replies with `DGPP_HY41_ISSUE_CROSS=1`. Repeat with
   `DGPP_HY41_ISSUE_CROSS=-1` and then unset it.
3. Capture six replies with the trace binary and run
   `spec_issue_trace.py --route-windows` for kernel attribution.
4. Time 18 whole replies with the original timing binary.
5. Repeat with `DGPP_HY41_TRACE_STEPS=43` and the four 20 µs
   counter files. Use `spec_interval.py --distributed` and pass
   step 4 as the unsampled companion. The `SlidingResidual` rows
   cover only the changed sites and require matching layer indices.

All runs used the primary checkout at
`a629f38ec83f09f49ba81f27b8e03bfd8fb46b9e` with local changes.
These are SHA-256 prefixes for the source manifest at build time
and the two executables used in each experiment.

| Experiment | Source manifest | Timing | CUPTI |
|---|---|---|---|
| Relay | `bd6bba7817e8e68d` | `c776ed73659694d1` | `1d3ee24c870aabda` |
| Compact | `164b59396e1b38fc` | `2f65b7f07747232a` | `e97d5800564a3e5a` |
| Balance | `64ccd9877812af77` | `a373c15aa0442122` | `7395ce54a3e0ef18` |
| Supplement | `2c214ac5c829a75d` | `223ee6d39113597e` | `991a463932ac74e4` |

Across the four experiments, all 336 cold requests in 24 boots
had zero cached prompt tokens, the same reply and the same draft
attempts and acceptances. The four numerical checks compared
9,902,592,000 16-bit words without a difference. Routes matched
at all 41 layers. On all four ranks, each boot passed the binary
hash, zero-swap and matching operation stream checks. Thermal
slowdown and software power cap counters were unchanged during
all 12 timing boots. The final timing and tracing binaries rebuilt
byte for byte. The projection instruction encodings matched across
the six Compact, Balance and Supplement binaries and the local
projection object.

The reporting tools retain the separate projection resources,
paired changes at each site (`ProjectionSweeps`), grid timing at
each site (`ProjectionSite`), and the two reference points
(`FromDelivery` and `FromValue`). Reprocessing all four traces
after adding the site reports preserved the earlier measurements.
The final source manifest starts with `7833c37a012c957f`. Only
`spec_fold.py`, `spec_issue_trace.py` and `test_spec_relay.py`
changed after the Supplement build. A repeat with the final
checker completed 192 hot comparisons, 1,280 pressure comparisons
and 1,280 fresh-input comparisons. With packed weights reloaded,
the fresh-input median paired savings were 12.04 µs for WideLow
and 6.14 µs for ShortInput on the single GPU.

The 200 analysis tests, the folded residual check and 11 native
Hy4.1 attention, DFly, kernel, projection and forward tests passed.

These are private diagnostics on one short code prompt, with
adaptive depth-three speculation and a fixed sequence of accepted
drafts. Repeated positions share a graph and ranks synchronize.
The 4,816 observations per case do not constitute independent
workloads. The results leave longer contexts, other routing
patterns and other models open. No serving default changed.
